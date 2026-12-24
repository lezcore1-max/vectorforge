"""Core index abstractions and result types.

Score sign conventions are documented in ``docs/notes/score_conventions.md``:
- ``euclidean``: distance (lower is better; results returned ascending).
- ``cosine``: similarity in ``[-1, 1]`` (higher is better; results returned descending).
- ``dot``: inner product (higher is better; results returned descending).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

Metric = Literal["cosine", "euclidean", "dot"]
SUPPORTED_METRICS: tuple[Metric, ...] = ("cosine", "euclidean", "dot")
VectorID = str | int
Metadata = dict[str, Any]
FilterFn = Callable[[Metadata], bool]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Single nearest-neighbor hit returned by an index search."""

    id: VectorID
    score: float
    metadata: Metadata | None = None


def validate_k(k: int) -> None:
    """Validate that requested Top-K count is a positive integer."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def select_top_k_results(
    order_keys: np.ndarray,
    candidate_slots: np.ndarray | None,
    k: int,
    get_id: Callable[[int], VectorID],
    get_metadata: Callable[[int], Metadata | None],
    public_scores: np.ndarray | None = None,
) -> list[SearchResult]:
    """Select up to ``k`` smallest ``order_keys`` with deterministic ``str(id)`` tie-breaking.

    Args:
        order_keys: 1D ``float32`` array where lower values are better.
        candidate_slots: Optional 1D integer array mapping position -> storage slot.
            When ``None``, position ``i`` corresponds directly to slot ``i``.
        k: Maximum number of results to return (must be ``>= 1``).
        get_id: Callable returning external ID for a storage slot.
        get_metadata: Callable returning metadata dict (or ``None``) for a storage slot.
        public_scores: Optional 1D ``float32`` array of user-facing scores aligned with
            ``order_keys``. When ``None``, ``sqrt(max(order_key, 0))`` is used (L2).
    """
    validate_k(k)
    n = int(order_keys.shape[0])
    if n == 0:
        return []

    def _slot_at(pos: int) -> int:
        return pos if candidate_slots is None else int(candidate_slots[pos])

    if k >= n:
        chosen_positions = list(range(n))
    else:
        part = np.argpartition(order_keys, k - 1)
        threshold = order_keys[part[k - 1]]
        strict = np.flatnonzero(order_keys < threshold)
        tied = np.flatnonzero(order_keys == threshold)
        if int(tied.shape[0]) == 1:
            chosen_positions = part[:k].tolist()
        else:
            need = k - int(strict.shape[0])
            tied_list = tied.tolist()
            tied_list.sort(key=lambda pos: str(get_id(_slot_at(pos))))
            chosen_positions = strict.tolist() + tied_list[:need]

    chosen_positions.sort(
        key=lambda pos: (float(order_keys[pos]), str(get_id(_slot_at(pos))))
    )

    results: list[SearchResult] = []
    for pos in chosen_positions:
        slot = _slot_at(pos)
        if public_scores is None:
            score = float(np.sqrt(np.maximum(order_keys[pos], np.float32(0.0))))
        else:
            score = float(public_scores[pos])
        results.append(
            SearchResult(
                id=get_id(slot),
                score=score,
                metadata=get_metadata(slot),
            )
        )
    return results


class BaseIndex(ABC):
    """Abstract interface implemented by all VectorForge indexes."""

    def __init__(self, dim: int, metric: Metric) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}"
            )
        self.dim = dim
        self.metric = metric

    @property
    def is_higher_better(self) -> bool:
        """Return True for similarity metrics, False for distance metrics."""
        return self.metric in ("cosine", "dot")

    @abstractmethod
    def build(
        self,
        ids: Sequence[VectorID],
        vectors: np.ndarray,
        metadata: Sequence[Metadata | None] | None = None,
    ) -> None:
        """Bulk-insert vectors and construct the index."""

    @abstractmethod
    def add(
        self,
        vector_id: VectorID,
        vector: np.ndarray,
        metadata: Metadata | None = None,
    ) -> None:
        """Insert a single vector into the index."""

    @abstractmethod
    def delete(self, vector_id: VectorID) -> bool:
        """Delete a vector by ID (typically via tombstone). Return True if removed."""

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        k: int,
        filter_fn: FilterFn | None = None,
        **params: Any,
    ) -> list[SearchResult]:
        """Return up to ``k`` nearest live neighbors ranked by metric convention."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the index as a directory bundle (manifest + NumPy arrays)."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> BaseIndex:
        """Restore a persisted index from a directory bundle."""

    @abstractmethod
    def memory_bytes(self) -> dict[str, int]:
        """Return byte breakdown: ``{'vectors': ..., 'index_overhead': ..., 'total': ...}``."""
