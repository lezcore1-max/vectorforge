"""Similarity and distance metric function signatures (from scratch).

Implementation scheduled for Day 2 (20 Dec 2026).
No external ANN or distance library wrappers are allowed here.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized copy of 1D vector or 2D batch, guarding zero norms."""
    raise NotImplementedError("metrics.l2_normalize will be implemented on Day 2.")


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity in [-1, 1] between ``query`` (D,) and ``matrix`` (N, D).

    Higher values indicate closer vectors.
    """
    raise NotImplementedError("metrics.cosine_similarity will be implemented on Day 2.")


def euclidean_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute Euclidean (L2) distance >= 0 between ``query`` (D,) and ``matrix`` (N, D).

    Lower values indicate closer vectors.
    """
    raise NotImplementedError("metrics.euclidean_distance will be implemented on Day 2.")


def dot_product(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute dot (inner) product between ``query`` (D,) and ``matrix`` (N, D).

    Higher values indicate closer vectors.
    """
    raise NotImplementedError("metrics.dot_product will be implemented on Day 2.")
