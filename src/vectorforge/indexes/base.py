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
