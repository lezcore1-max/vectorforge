"""Exact brute-force nearest-neighbor baseline index."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import (
    BaseIndex,
    FilterFn,
    Metadata,
    Metric,
    SearchResult,
    VectorID,
    select_top_k_results,
    validate_k,
)
from vectorforge.storage import VectorStore


class BruteForceIndex(BaseIndex):
    """Exact linear-scan index backed by contiguous ``VectorStore`` storage.

    Time complexity:
    - ``build``: ``O(ND)`` (copies vectors + computes norms)
    - ``search``: ``O(ND + N + K log K)`` via vectorized BLAS ops and ``np.argpartition``
    - ``add``: amortized ``O(D)``
    - ``delete``: ``O(1)`` tombstone
    """

    def __init__(
        self,
        dim: int,
        metric: Metric,
        initial_capacity: int = 1024,
    ) -> None:
        super().__init__(dim=dim, metric=metric)
        self._store = VectorStore(
            dim=dim,
            metric=metric,
            initial_capacity=initial_capacity,
        )

    @property
    def store(self) -> VectorStore:
        """Underlying ``VectorStore`` holding vectors, norms, tombstones, and metadata."""
        return self._store

    @property
    def slot_count(self) -> int:
        """Total allocated slots (live + tombstoned)."""
        return self._store.slot_count

    @property
    def tombstone_count(self) -> int:
        """Number of tombstoned slots awaiting compaction."""
        return self._store.tombstone_count

    def __len__(self) -> int:
        """Return count of currently live vectors."""
        return len(self._store)

    def build(
        self,
        ids: Sequence[VectorID],
        vectors: np.ndarray,
        metadata: Sequence[Metadata | None] | None = None,
    ) -> None:
        """Atomically replace index contents with bulk-inserted vectors."""
        capacity = max(1, len(ids))
        new_store = VectorStore(
            dim=self.dim,
            metric=self.metric,
            initial_capacity=capacity,
        )
        new_store.add_batch(ids, vectors, metadata)
        self._store = new_store

    def add(
        self,
        vector_id: VectorID,
        vector: np.ndarray,
        metadata: Metadata | None = None,
    ) -> None:
        """Insert a single vector into the index."""
        self._store.add(vector_id, vector, metadata)

    def delete(self, vector_id: VectorID) -> bool:
        """Tombstone a vector by ID. Return True if present and previously live."""
        return self._store.delete(vector_id)

    def compact(self) -> dict[int, int]:
        """Physically remove tombstoned slots and return ``old_slot -> new_slot`` mapping."""
        return self._store.compact()

    def search(
        self,
        query: np.ndarray,
        k: int,
        filter_fn: FilterFn | None = None,
        **params: Any,
    ) -> list[SearchResult]:
        """Return up to ``k`` exact nearest live neighbors ordered best-first.

        When ``filter_fn`` is provided, vectors whose metadata is ``None`` are skipped
        and only live vectors satisfying ``filter_fn(metadata)`` are considered.
        """
        validate_k(k)
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise ValueError(
                f"Expected 1D query of shape ({self.dim},), got {q.shape}"
            )

        if len(self._store) == 0:
            return []

        if self._store.tombstone_count == 0 and filter_fn is None:
            candidate_slots: np.ndarray | None = None
            vecs = self._store.vectors_view()
            norms = self._store.norms_view()
        else:
            slots = self._store.live_slots()
            if filter_fn is not None:
                kept = [
                    int(slot)
                    for slot in slots.tolist()
                    if (meta := self._store.get_metadata(int(slot))) is not None
                    and filter_fn(meta)
                ]
                if not kept:
                    return []
                slots = np.asarray(kept, dtype=np.int64)
            candidate_slots = slots
            vecs = self._store.vectors_view()[slots]
            norms = self._store.norms_view()[slots]

        if self.metric == "euclidean":
            order_keys = metrics.squared_euclidean_distance(q, vecs)
            public_scores: np.ndarray | None = None
        elif self.metric == "cosine":
            public_scores = metrics.cosine_similarity(q, vecs, matrix_norms=norms)
            order_keys = (-public_scores).astype(np.float32, copy=False)
        else:  # dot
            public_scores = metrics.dot_product(q, vecs)
            order_keys = (-public_scores).astype(np.float32, copy=False)

        return select_top_k_results(
            order_keys=order_keys,
            candidate_slots=candidate_slots,
            k=k,
            get_id=self._store.get_id,
            get_metadata=self._store.get_metadata,
            public_scores=public_scores,
        )

    def save(self, path: Path) -> None:
        """Persist the index as an atomic directory bundle (no ``pickle``)."""
        from vectorforge.persistence import save_brute_force

        save_brute_force(self, path)

    @classmethod
    def load(cls, path: Path) -> BruteForceIndex:
        """Restore a persisted ``BruteForceIndex`` from a directory bundle."""
        from vectorforge.persistence import load_brute_force

        return load_brute_force(path)

    @classmethod
    def from_store(cls, store: VectorStore) -> BruteForceIndex:
        """Wrap an already-populated ``VectorStore`` in a ``BruteForceIndex``."""
        index = cls.__new__(cls)
        BaseIndex.__init__(index, dim=store.dim, metric=store.metric)
        index._store = store
        return index

    def memory_bytes(self) -> dict[str, int]:
        """Return byte breakdown: ``{'vectors': ..., 'index_overhead': ..., 'total': ...}``."""
        breakdown = self._store.memory_breakdown()
        vec_bytes = breakdown["vectors"]
        total = breakdown["total"]
        return {
            "vectors": vec_bytes,
            "index_overhead": total - vec_bytes,
            "total": total,
        }
