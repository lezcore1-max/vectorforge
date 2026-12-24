"""Reproducible synthetic dataset generators for VectorForge benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vectorforge import metrics


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    """In-memory synthetic benchmark split with deterministic IDs."""

    name: str
    vectors: np.ndarray
    queries: np.ndarray
    ids: list[int]


def make_synthetic_uniform(
    n: int,
    dim: int,
    n_queries: int = 100,
    seed: int = 42,
    normalize: bool = False,
) -> SyntheticDataset:
    """Generate uniform ``float32`` vectors in ``[-1, 1]^D`` (or unit sphere)."""
    if n <= 0 or dim <= 0 or n_queries <= 0:
        raise ValueError("n, dim, and n_queries must all be positive")

    rng = np.random.default_rng(seed)
    vectors = rng.uniform(-1.0, 1.0, size=(n, dim)).astype(np.float32)
    queries = rng.uniform(-1.0, 1.0, size=(n_queries, dim)).astype(np.float32)
    if normalize:
        vectors = metrics.l2_normalize(vectors)
        queries = metrics.l2_normalize(queries)

    suffix = "sphere" if normalize else "box"
    return SyntheticDataset(
        name=f"synthetic_uniform_{suffix}_{n}x{dim}",
        vectors=vectors,
        queries=queries,
        ids=list(range(n)),
    )


def make_synthetic_clustered(
    n: int,
    dim: int,
    n_clusters: int = 64,
    n_queries: int = 100,
    cluster_std: float = 0.25,
    seed: int = 42,
    normalize: bool = False,
) -> SyntheticDataset:
    """Generate isotropic Gaussian clusters around random centers."""
    if n <= 0 or dim <= 0 or n_queries <= 0 or n_clusters <= 0:
        raise ValueError("n, dim, n_queries, and n_clusters must all be positive")
    if cluster_std <= 0:
        raise ValueError(f"cluster_std must be positive, got {cluster_std}")

    effective_clusters = min(n_clusters, n)
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((effective_clusters, dim)).astype(np.float32)
    centers = metrics.l2_normalize(centers) * np.float32(np.sqrt(dim))

    base_labels = rng.integers(0, effective_clusters, size=n)
    noise = rng.normal(0.0, cluster_std, size=(n, dim)).astype(np.float32)
    vectors = (centers[base_labels] + noise).astype(np.float32, copy=False)

    query_labels = rng.integers(0, effective_clusters, size=n_queries)
    query_noise = rng.normal(0.0, cluster_std, size=(n_queries, dim)).astype(np.float32)
    queries = (centers[query_labels] + query_noise).astype(np.float32, copy=False)

    if normalize:
        vectors = metrics.l2_normalize(vectors)
        queries = metrics.l2_normalize(queries)

    return SyntheticDataset(
        name=f"synthetic_clustered_{effective_clusters}c_{n}x{dim}",
        vectors=vectors,
        queries=queries,
        ids=list(range(n)),
    )
