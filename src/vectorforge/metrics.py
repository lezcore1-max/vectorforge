"""Similarity and distance metrics implemented from scratch in NumPy.

Score sign conventions (see ``docs/notes/score_conventions.md``):
- ``euclidean``: L2 distance ``>= 0`` (lower is better).
- ``cosine``: similarity in ``[-1, 1]`` (higher is better; zero vectors -> ``0.0``).
- ``dot``: inner product (higher is better).

Internal ANN helpers (``squared_euclidean_distance`` and ``compute_distances``)
return values where **lower is always better**, avoiding unnecessary ``sqrt``
calls inside hot loops.
"""

from __future__ import annotations

import numpy as np

from vectorforge.indexes.base import Metric, SUPPORTED_METRICS

DEFAULT_EPS: float = 1e-12


def _as_float32_1d(vector: np.ndarray, name: str = "vector") -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D with shape (D,), got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must have positive dimension, got shape {arr.shape}")
    return arr


def _as_float32_2d(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D with shape (N, D), got shape {arr.shape}")
    return arr


def _validate_query_and_matrix(
    query: np.ndarray,
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q = _as_float32_1d(query, name="query")
    m = _as_float32_2d(matrix, name="matrix")
    if m.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has dim {q.shape[0]}, matrix has dim {m.shape[1]}"
        )
    return q, m


def l2_normalize(vectors: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Return L2-normalized ``float32`` copy of a 1D vector or 2D batch.

    Vectors with norm ``<= eps`` are mapped to zero vectors (never ``NaN``/``inf``).
    The input array is never mutated.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    arr = np.asarray(vectors, dtype=np.float32)
    eps32 = np.float32(eps)

    if arr.ndim == 1:
        norm = np.float32(np.linalg.norm(arr))
        if norm <= eps32:
            return np.zeros(arr.shape, dtype=np.float32)
        return (arr / norm).astype(np.float32, copy=False)

    if arr.ndim == 2:
        if arr.shape[0] == 0:
            return np.empty(arr.shape, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1).astype(np.float32, copy=False)
        valid = norms > eps32
        out = np.zeros(arr.shape, dtype=np.float32)
        if np.any(valid):
            out[valid] = arr[valid] / norms[valid, np.newaxis]
        return out

    raise ValueError(f"vectors must be 1D or 2D, got shape {arr.shape}")


def dot_product(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute dot (inner) product between ``query`` (D,) and ``matrix`` (N, D).

    Higher values indicate closer vectors.
    """
    q, m = _validate_query_and_matrix(query, matrix)
    if m.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    return (m @ q).astype(np.float32, copy=False)


def squared_euclidean_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute squared L2 distance ``||x - q||^2 >= 0`` for each row in ``matrix``.

    Computes ``matrix - query`` directly rather than ``||x||^2 + ||q||^2 - 2 q.x``
    to avoid float32 catastrophic cancellation when vectors are close and large.
    """
    q, m = _validate_query_and_matrix(query, matrix)
    if m.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    diff = m - q
    sq_dists = np.einsum("ij,ij->i", diff, diff, optimize=False)
    np.maximum(sq_dists, np.float32(0.0), out=sq_dists)
    return sq_dists.astype(np.float32, copy=False)


def euclidean_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute Euclidean (L2) distance ``>= 0`` between ``query`` (D,) and ``matrix`` (N, D).

    Lower values indicate closer vectors.
    """
    sq_dists = squared_euclidean_distance(query, matrix)
    if sq_dists.shape[0] == 0:
        return sq_dists
    return np.sqrt(sq_dists, out=sq_dists)


def cosine_similarity(
    query: np.ndarray,
    matrix: np.ndarray,
    eps: float = DEFAULT_EPS,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cosine similarity in ``[-1, 1]`` between ``query`` (D,) and ``matrix`` (N, D).

    Higher values indicate closer vectors. If either ``query`` or a row in ``matrix``
    has L2 norm ``<= eps``, its similarity is defined as ``0.0``.

    Passing precomputed row ``matrix_norms`` (shape ``(N,)``) avoids recomputing norms
    on repeated queries against the same store.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    q, m = _validate_query_and_matrix(query, matrix)
    n = m.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)

    eps32 = np.float32(eps)
    q_norm = np.float32(np.linalg.norm(q))
    if q_norm <= eps32:
        return np.zeros(n, dtype=np.float32)

    if matrix_norms is None:
        norms = np.linalg.norm(m, axis=1).astype(np.float32, copy=False)
    else:
        norms = np.asarray(matrix_norms, dtype=np.float32)
        if norms.shape != (n,):
            raise ValueError(f"matrix_norms must have shape ({n},), got {norms.shape}")

    q_unit = (q / q_norm).astype(np.float32, copy=False)
    dots = (m @ q_unit).astype(np.float32, copy=False)

    valid = norms > eps32
    safe_norms = np.where(valid, norms, np.float32(1.0))
    sim = np.where(valid, dots / safe_norms, np.float32(0.0)).astype(np.float32, copy=False)
    np.clip(sim, np.float32(-1.0), np.float32(1.0), out=sim)
    return sim


def compute_scores(
    query: np.ndarray,
    matrix: np.ndarray,
    metric: Metric,
    eps: float = DEFAULT_EPS,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute public ``SearchResult.score`` values for ``metric``."""
    if metric == "cosine":
        return cosine_similarity(query, matrix, eps=eps, matrix_norms=matrix_norms)
    if metric == "euclidean":
        return euclidean_distance(query, matrix)
    if metric == "dot":
        return dot_product(query, matrix)
    raise ValueError(f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}")


def compute_distances(
    query: np.ndarray,
    matrix: np.ndarray,
    metric: Metric,
    eps: float = DEFAULT_EPS,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute internal distance values where **lower is always better**.

    - ``euclidean``: squared L2 distance (``sqrt`` deferred until final Top-K scores).
    - ``cosine``: ``1.0 - cosine_similarity``.
    - ``dot``: ``-dot_product``.
    """
    if metric == "cosine":
        sim = cosine_similarity(query, matrix, eps=eps, matrix_norms=matrix_norms)
        return (np.float32(1.0) - sim).astype(np.float32, copy=False)
    if metric == "euclidean":
        return squared_euclidean_distance(query, matrix)
    if metric == "dot":
        return (-dot_product(query, matrix)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}")
