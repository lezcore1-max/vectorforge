"""Contiguous ``float32`` vector storage with ID mapping, tombstones, and metadata.

Design choices:
- Raw vectors are preserved in a growable contiguous ``(capacity, dim)`` ``float32``
  buffer so ``get_vector()`` returns exact input values without normalization drift.
- L2 norms are cached in a parallel ``(capacity,)`` ``float32`` array so cosine
  queries avoid recomputing row norms on every search.
- Deletes mark a slot tombstoned in ``O(1)`` and release metadata immediately.
  Deleted IDs may be re-inserted into fresh slots; ``compact()`` physically
  reclaims dead slots and returns ``old_slot -> new_slot`` for index rebuilding.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from vectorforge.indexes.base import Metadata, Metric, SUPPORTED_METRICS, VectorID


def _validate_vector_id(vector_id: VectorID) -> None:
    # Reject bool explicitly because isinstance(True, int) is True in Python.
    if isinstance(vector_id, bool) or not isinstance(vector_id, (str, int)):
        raise TypeError(
            f"vector_id must be str or int (not bool), got {type(vector_id).__name__}"
        )


def _copy_metadata(metadata: Metadata | None) -> Metadata | None:
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}")
    return dict(metadata)


class VectorStore:
    """Contiguous ``float32`` vector storage supporting tombstones and compaction."""

    def __init__(
        self,
        dim: int,
        metric: Metric,
        initial_capacity: int = 1024,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}"
            )
        if initial_capacity <= 0:
            raise ValueError(
                f"initial_capacity must be positive, got {initial_capacity}"
            )

        self.dim = dim
        self.metric = metric
        self.initial_capacity = initial_capacity

        self._capacity = initial_capacity
        self._size = 0
        self._live_count = 0

        self._vectors = np.empty((self._capacity, self.dim), dtype=np.float32)
        self._norms = np.empty(self._capacity, dtype=np.float32)
        self._alive = np.zeros(self._capacity, dtype=bool)

        self._slot_to_id: list[VectorID] = []
        self._id_to_slot: dict[VectorID, int] = {}
        self._metadata: list[Metadata | None] = []

    @property
    def capacity(self) -> int:
        """Current allocated row capacity of the backing buffer."""
        return self._capacity

    @property
    def slot_count(self) -> int:
        """Total allocated slots (live + tombstoned)."""
        return self._size

    @property
    def tombstone_count(self) -> int:
        """Number of currently tombstoned slots awaiting compaction."""
        return self._size - self._live_count

    def _check_slot(self, slot: int) -> None:
        if slot < 0 or slot >= self._size:
            raise IndexError(f"slot {slot} out of range [0, {self._size})")

    def _ensure_capacity(self, min_capacity: int) -> None:
        if min_capacity <= self._capacity:
            return
        new_capacity = self._capacity
        while new_capacity < min_capacity:
            new_capacity *= 2

        new_vectors = np.empty((new_capacity, self.dim), dtype=np.float32)
        new_norms = np.empty(new_capacity, dtype=np.float32)
        new_alive = np.zeros(new_capacity, dtype=bool)

        if self._size > 0:
            new_vectors[: self._size] = self._vectors[: self._size]
            new_norms[: self._size] = self._norms[: self._size]
            new_alive[: self._size] = self._alive[: self._size]

        self._vectors = new_vectors
        self._norms = new_norms
        self._alive = new_alive
        self._capacity = new_capacity

    def add(
        self,
        vector_id: VectorID,
        vector: np.ndarray,
        metadata: Metadata | None = None,
    ) -> int:
        """Insert one vector and return its assigned internal slot index."""
        _validate_vector_id(vector_id)
        if vector_id in self._id_to_slot:
            raise ValueError(f"Duplicate live vector ID: {vector_id!r}")

        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(
                f"Expected 1D vector of shape ({self.dim},), got {arr.shape}"
            )
        meta_copy = _copy_metadata(metadata)

        slot = self._size
        self._ensure_capacity(slot + 1)

        self._vectors[slot] = arr
        self._norms[slot] = np.float32(np.linalg.norm(arr))
        self._alive[slot] = True

        self._slot_to_id.append(vector_id)
        self._metadata.append(meta_copy)
        self._id_to_slot[vector_id] = slot
        self._size += 1
        self._live_count += 1
        return slot

    def add_batch(
        self,
        ids: Sequence[VectorID],
        vectors: np.ndarray,
        metadata: Sequence[Metadata | None] | None = None,
    ) -> np.ndarray:
        """Bulk-insert vectors atomically and return an array of assigned slot indices.

        All IDs, shapes, and metadata entries are validated before mutating state so
        a validation error leaves the store unchanged.
        """
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(
                f"Expected 2D matrix of shape (N, {self.dim}), got {arr.shape}"
            )

        id_list = list(ids)
        n = arr.shape[0]
        if len(id_list) != n:
            raise ValueError(
                f"Length mismatch: got {len(id_list)} ids for {n} vectors"
            )

        if metadata is None:
            meta_list: list[Metadata | None] = [None] * n
        else:
            raw_meta = list(metadata)
            if len(raw_meta) != n:
                raise ValueError(
                    f"Length mismatch: got {len(raw_meta)} metadata items for {n} vectors"
                )
            meta_list = [_copy_metadata(m) for m in raw_meta]

        seen: set[VectorID] = set()
        for vid in id_list:
            _validate_vector_id(vid)
            if vid in self._id_to_slot:
                raise ValueError(f"Duplicate live vector ID: {vid!r}")
            if vid in seen:
                raise ValueError(f"Duplicate vector ID within batch: {vid!r}")
            seen.add(vid)

        if n == 0:
            return np.empty(0, dtype=np.int64)

        start = self._size
        end = start + n
        self._ensure_capacity(end)

        self._vectors[start:end] = arr
        self._norms[start:end] = np.linalg.norm(arr, axis=1).astype(
            np.float32, copy=False
        )
        self._alive[start:end] = True

        self._slot_to_id.extend(id_list)
        self._metadata.extend(meta_list)
        for offset, vid in enumerate(id_list):
            self._id_to_slot[vid] = start + offset

        self._size = end
        self._live_count += n
        return np.arange(start, end, dtype=np.int64)

    def delete(self, vector_id: VectorID) -> bool:
        """Mark a vector's slot as deleted (tombstone). Return True if present and alive."""
        _validate_vector_id(vector_id)
        slot = self._id_to_slot.pop(vector_id, None)
        if slot is None:
            return False
        self._alive[slot] = False
        self._metadata[slot] = None
        self._live_count -= 1
        return True

    def get_vector(self, slot: int) -> np.ndarray:
        """Return a copy of the raw vector stored at internal slot ``slot``."""
        self._check_slot(slot)
        return self._vectors[slot].copy()

    def get_id(self, slot: int) -> VectorID:
        """Return the external ID stored at internal slot ``slot``."""
        self._check_slot(slot)
        return self._slot_to_id[slot]

    def get_slot(self, vector_id: VectorID) -> int | None:
        """Return the current live slot for ``vector_id``, or ``None`` if absent."""
        _validate_vector_id(vector_id)
        return self._id_to_slot.get(vector_id)

    def get_metadata(self, slot: int) -> Metadata | None:
        """Return a shallow copy of the metadata dict at ``slot``, or ``None``."""
        self._check_slot(slot)
        meta = self._metadata[slot]
        return dict(meta) if meta is not None else None

    def is_alive(self, slot: int) -> bool:
        """Return True if ``slot`` has not been tombstoned."""
        self._check_slot(slot)
        return bool(self._alive[slot])

    def vectors_view(self) -> np.ndarray:
        """Return a read-only ``(slot_count, dim)`` view of stored vectors."""
        view = self._vectors[: self._size].view()
        view.flags.writeable = False
        return view

    def norms_view(self) -> np.ndarray:
        """Return a read-only ``(slot_count,)`` view of cached L2 norms."""
        view = self._norms[: self._size].view()
        view.flags.writeable = False
        return view

    def alive_view(self) -> np.ndarray:
        """Return a read-only ``(slot_count,)`` boolean mask of live slots."""
        view = self._alive[: self._size].view()
        view.flags.writeable = False
        return view

    def live_slots(self) -> np.ndarray:
        """Return a 1D ``int64`` array of all currently live slot indices."""
        return np.flatnonzero(self._alive[: self._size])

    def compact(self) -> dict[int, int]:
        """Physically remove tombstoned slots and return ``old_slot -> new_slot`` mapping."""
        if self._live_count == self._size:
            return {i: i for i in range(self._size)}

        kept = np.flatnonzero(self._alive[: self._size])
        kept_list = kept.tolist()
        n_live = len(kept_list)

        new_capacity = max(self.initial_capacity, n_live)
        new_vectors = np.empty((new_capacity, self.dim), dtype=np.float32)
        new_norms = np.empty(new_capacity, dtype=np.float32)
        new_alive = np.zeros(new_capacity, dtype=bool)

        if n_live > 0:
            new_vectors[:n_live] = self._vectors[kept]
            new_norms[:n_live] = self._norms[kept]
            new_alive[:n_live] = True

        new_slot_to_id = [self._slot_to_id[old] for old in kept_list]
        new_metadata = [self._metadata[old] for old in kept_list]
        new_id_to_slot = {vid: new for new, vid in enumerate(new_slot_to_id)}
        mapping = {old: new for new, old in enumerate(kept_list)}

        self._vectors = new_vectors
        self._norms = new_norms
        self._alive = new_alive
        self._capacity = new_capacity
        self._slot_to_id = new_slot_to_id
        self._metadata = new_metadata
        self._id_to_slot = new_id_to_slot
        self._size = n_live
        self._live_count = n_live
        return mapping

    def memory_breakdown(self) -> dict[str, int]:
        """Return exact NumPy buffer bytes plus a shallow Python metadata estimate."""
        vec_bytes = int(self._vectors.nbytes)
        norm_bytes = int(self._norms.nbytes)
        alive_bytes = int(self._alive.nbytes)
        meta_bytes = (
            sys.getsizeof(self._slot_to_id)
            + sys.getsizeof(self._id_to_slot)
            + sys.getsizeof(self._metadata)
            + sum(sys.getsizeof(m) for m in self._metadata if m is not None)
        )
        total = vec_bytes + norm_bytes + alive_bytes + meta_bytes
        return {
            "vectors": vec_bytes,
            "norms": norm_bytes,
            "alive_mask": alive_bytes,
            "metadata_overhead": meta_bytes,
            "total": total,
        }

    def memory_bytes(self) -> int:
        """Return bytes occupied by stored vectors and metadata buffers."""
        return self.memory_breakdown()["total"]

    def __len__(self) -> int:
        """Return count of currently live (non-tombstoned) vectors."""
        return self._live_count

    def snapshot(self) -> dict[str, Any]:
        """Return copy-safe raw buffers needed by persistence (no ``pickle``)."""
        return {
            "dim": self.dim,
            "metric": self.metric,
            "initial_capacity": self.initial_capacity,
            "size": self._size,
            "vectors": self._vectors[: self._size].copy(),
            "norms": self._norms[: self._size].copy(),
            "alive": self._alive[: self._size].copy(),
            "ids": list(self._slot_to_id),
            "metadata": [
                dict(m) if m is not None else None for m in self._metadata
            ],
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> VectorStore:
        """Restore a ``VectorStore`` from raw snapshot buffers with validation."""
        dim = data["dim"]
        metric = data["metric"]
        initial_capacity = data.get("initial_capacity", 1024)
        size = data["size"]

        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"size must be a non-negative integer, got {size!r}")

        vectors = np.asarray(data["vectors"], dtype=np.float32)
        norms = np.asarray(data["norms"], dtype=np.float32)
        alive = np.asarray(data["alive"], dtype=bool)
        ids = list(data["ids"])
        metadata = list(data["metadata"])

        if vectors.shape != (size, dim):
            raise ValueError(
                f"Snapshot vectors shape mismatch: expected ({size}, {dim}), got {vectors.shape}"
            )
        if norms.shape != (size,):
            raise ValueError(
                f"Snapshot norms shape mismatch: expected ({size},), got {norms.shape}"
            )
        if alive.shape != (size,):
            raise ValueError(
                f"Snapshot alive mask shape mismatch: expected ({size},), got {alive.shape}"
            )
        if len(ids) != size:
            raise ValueError(f"Snapshot ids length mismatch: expected {size}, got {len(ids)}")
        if len(metadata) != size:
            raise ValueError(
                f"Snapshot metadata length mismatch: expected {size}, got {len(metadata)}"
            )

        store = cls(dim=dim, metric=metric, initial_capacity=max(initial_capacity, size, 1))
        meta_copies = [_copy_metadata(m) for m in metadata]
        id_to_slot: dict[VectorID, int] = {}
        live_count = 0
        for slot, vid in enumerate(ids):
            _validate_vector_id(vid)
            if alive[slot]:
                if vid in id_to_slot:
                    raise ValueError(f"Duplicate live vector ID in snapshot: {vid!r}")
                id_to_slot[vid] = slot
                live_count += 1
            else:
                meta_copies[slot] = None

        if size > 0:
            store._vectors[:size] = vectors
            store._norms[:size] = norms
            store._alive[:size] = alive

        store._slot_to_id = ids
        store._metadata = meta_copies
        store._id_to_slot = id_to_slot
        store._size = size
        store._live_count = live_count
        return store
