"""Contiguous vector storage skeleton with ID mapping, tombstones, and metadata.

Implementation scheduled for Day 2 (20 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from vectorforge.indexes.base import Metric, Metadata, VectorID


class VectorStore:
    """Interface skeleton for contiguous ``float32`` vector storage."""

    def __init__(
        self,
        dim: int,
        metric: Metric,
        initial_capacity: int = 1024,
    ) -> None:
        self.dim = dim
        self.metric = metric
        self.initial_capacity = initial_capacity

    def add(
        self,
        vector_id: VectorID,
        vector: np.ndarray,
        metadata: Metadata | None = None,
    ) -> int:
        """Insert one vector and return its assigned internal slot index."""
        raise NotImplementedError("VectorStore.add will be implemented on Day 2.")

    def add_batch(
        self,
        ids: Sequence[VectorID],
        vectors: np.ndarray,
        metadata: Sequence[Metadata | None] | None = None,
    ) -> np.ndarray:
        """Bulk-insert vectors and return an array of assigned slot indices."""
        raise NotImplementedError("VectorStore.add_batch will be implemented on Day 2.")

    def delete(self, vector_id: VectorID) -> bool:
        """Mark a vector's slot as deleted (tombstone). Return True if present and alive."""
        raise NotImplementedError("VectorStore.delete will be implemented on Day 2.")

    def get_vector(self, slot: int) -> np.ndarray:
        """Return the vector stored at internal slot ``slot``."""
        raise NotImplementedError("VectorStore.get_vector will be implemented on Day 2.")

    def is_alive(self, slot: int) -> bool:
        """Return True if ``slot`` has not been tombstoned."""
        raise NotImplementedError("VectorStore.is_alive will be implemented on Day 2.")

    def compact(self) -> dict[int, int]:
        """Physically remove tombstoned slots and return ``old_slot -> new_slot`` mapping."""
        raise NotImplementedError("VectorStore.compact will be implemented on Day 2.")

    def memory_bytes(self) -> int:
        """Return bytes occupied by stored vectors and metadata buffers."""
        raise NotImplementedError("VectorStore.memory_bytes will be implemented on Day 2.")

    def __len__(self) -> int:
        """Return count of currently live (non-tombstoned) vectors."""
        raise NotImplementedError("VectorStore.__len__ will be implemented on Day 2.")

    def snapshot(self) -> dict[str, Any]:
        """Return raw buffers needed by persistence (implemented alongside Day 2/4)."""
        raise NotImplementedError("VectorStore.snapshot is not yet implemented.")
