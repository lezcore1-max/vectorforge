"""Unit tests for from-scratch similarity and distance metrics."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from vectorforge import metrics

ATOL = 1e-5


def test_l2_normalize_1d_and_2d_and_immutability() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    vec_orig = vec.copy()
    normed = metrics.l2_normalize(vec)
    assert normed.dtype == np.float32
    assert np.allclose(normed, [0.6, 0.8], atol=ATOL)
    assert np.array_equal(vec, vec_orig)

    mat = np.array([[3.0, 4.0], [0.0, 0.0], [0.0, -5.0]], dtype=np.float32)
    mat_orig = mat.copy()
    normed_mat = metrics.l2_normalize(mat)
    assert normed_mat.dtype == np.float32
    assert np.allclose(
        normed_mat,
        [[0.6, 0.8], [0.0, 0.0], [0.0, -1.0]],
        atol=ATOL,
    )
    assert np.array_equal(mat, mat_orig)
    assert np.all(np.isfinite(normed_mat))


def test_l2_normalize_empty_and_validation() -> None:
    empty = np.empty((0, 4), dtype=np.float32)
    out = metrics.l2_normalize(empty)
    assert out.shape == (0, 4)
    assert out.dtype == np.float32

    with pytest.raises(ValueError, match="eps"):
        metrics.l2_normalize(np.array([1.0, 2.0]), eps=0.0)
    with pytest.raises(ValueError, match="1D or 2D"):
        metrics.l2_normalize(np.zeros((2, 2, 2), dtype=np.float32))


def test_cosine_similarity_analytical_cases() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mat = np.array(
        [
            [1.0, 0.0, 0.0],      # identical -> 1.0
            [5.0, 0.0, 0.0],      # scaled identical -> 1.0
            [0.0, 2.0, 0.0],      # orthogonal -> 0.0
            [-3.0, 0.0, 0.0],     # opposite -> -1.0
            [1.0, 1.0, 0.0],      # 45 deg -> sqrt(2)/2
        ],
        dtype=np.float32,
    )
    sims = metrics.cosine_similarity(q, mat)
    assert sims.dtype == np.float32
    expected = np.array([1.0, 1.0, 0.0, -1.0, np.sqrt(0.5)], dtype=np.float32)
    assert np.allclose(sims, expected, atol=ATOL)
    assert np.all(sims >= -1.0) and np.all(sims <= 1.0)


def test_cosine_similarity_zero_vector_guards_no_warnings() -> None:
    mat = np.array([[1.0, 2.0], [0.0, 0.0], [1e-13, 0.0]], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sims_nonzero_q = metrics.cosine_similarity(np.array([1.0, 2.0], dtype=np.float32), mat)
        sims_zero_q = metrics.cosine_similarity(np.array([0.0, 0.0], dtype=np.float32), mat)
        sims_tiny_q = metrics.cosine_similarity(np.array([1e-13, 0.0], dtype=np.float32), mat)

    assert not caught
    assert np.allclose(sims_nonzero_q, [1.0, 0.0, 0.0], atol=ATOL)
    assert np.array_equal(sims_zero_q, np.zeros(3, dtype=np.float32))
    assert np.array_equal(sims_tiny_q, np.zeros(3, dtype=np.float32))


def test_cosine_similarity_matches_normalized_dot_and_cached_norms() -> None:
    rng = np.random.default_rng(7)
    q = rng.standard_normal(64).astype(np.float32)
    mat = rng.standard_normal((50, 64)).astype(np.float32)
    mat[12] = 0.0  # include a zero row

    norms = np.linalg.norm(mat, axis=1).astype(np.float32)
    direct = metrics.cosine_similarity(q, mat)
    cached = metrics.cosine_similarity(q, mat, matrix_norms=norms)
    norm_dot = metrics.dot_product(metrics.l2_normalize(q), metrics.l2_normalize(mat))

    assert np.allclose(direct, cached, atol=ATOL)
    assert np.allclose(direct, norm_dot, atol=ATOL)


def test_cosine_similarity_large_norms_do_not_overflow_product() -> None:
    # Magnitude 1.5e19 stays representable in np.linalg.norm (float32), while
    # normalizing q first avoids large intermediate dot products (m @ q ~ 2.25e38).
    q = np.array([1.5e19, 0.0], dtype=np.float32)
    mat = np.array([[1.5e19, 0.0], [0.0, 1.5e19]], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sims = metrics.cosine_similarity(q, mat)
    assert not caught
    assert np.all(np.isfinite(sims))
    assert np.allclose(sims, [1.0, 0.0], atol=ATOL)


def test_euclidean_and_squared_euclidean_analytical_and_stability() -> None:
    q = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    mat = np.array(
        [
            [1.0, 2.0, 3.0],  # 0
            [4.0, 6.0, 3.0],  # 5
            [1.0, 2.0, 5.0],  # 2
        ],
        dtype=np.float32,
    )
    sq = metrics.squared_euclidean_distance(q, mat)
    l2 = metrics.euclidean_distance(q, mat)
    assert sq.dtype == np.float32
    assert l2.dtype == np.float32
    assert np.allclose(sq, [0.0, 25.0, 4.0], atol=ATOL)
    assert np.allclose(l2, [0.0, 5.0, 2.0], atol=ATOL)

    # Large offset vectors: naive ||x||^2 + ||q||^2 - 2 q.x loses precision in float32.
    q_big = np.full(16, 1000.0, dtype=np.float32)
    mat_big = np.stack([q_big, q_big + np.float32(1.0)])
    sq_big = metrics.squared_euclidean_distance(q_big, mat_big)
    assert sq_big[0] == 0.0
    assert np.isclose(sq_big[1], 16.0, atol=ATOL)


def test_dot_product_and_empty_matrix() -> None:
    q = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    mat = np.array([[4.0, 5.0, 6.0], [-1.0, -1.0, -1.0]], dtype=np.float32)
    dots = metrics.dot_product(q, mat)
    assert dots.dtype == np.float32
    assert np.allclose(dots, [12.0, -2.0], atol=ATOL)

    empty = np.empty((0, 3), dtype=np.float32)
    assert metrics.dot_product(q, empty).shape == (0,)
    assert metrics.euclidean_distance(q, empty).shape == (0,)
    assert metrics.squared_euclidean_distance(q, empty).shape == (0,)
    assert metrics.cosine_similarity(q, empty).shape == (0,)


def test_compute_scores_and_compute_distances_conventions() -> None:
    rng = np.random.default_rng(99)
    q = rng.standard_normal(16).astype(np.float32)
    mat = rng.standard_normal((20, 16)).astype(np.float32)

    assert np.allclose(
        metrics.compute_distances(q, mat, "cosine"),
        1.0 - metrics.compute_scores(q, mat, "cosine"),
        atol=ATOL,
    )
    assert np.allclose(
        metrics.compute_distances(q, mat, "dot"),
        -metrics.compute_scores(q, mat, "dot"),
        atol=ATOL,
    )
    assert np.allclose(
        np.sqrt(metrics.compute_distances(q, mat, "euclidean")),
        metrics.compute_scores(q, mat, "euclidean"),
        atol=ATOL,
    )

    with pytest.raises(ValueError, match="Unsupported metric"):
        metrics.compute_scores(q, mat, "manhattan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported metric"):
        metrics.compute_distances(q, mat, "manhattan")  # type: ignore[arg-type]


def test_shape_and_dimension_validation() -> None:
    q = np.ones(4, dtype=np.float32)
    bad_mat = np.ones((2, 5), dtype=np.float32)

    for fn in (
        metrics.dot_product,
        metrics.squared_euclidean_distance,
        metrics.euclidean_distance,
        metrics.cosine_similarity,
    ):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            fn(q, bad_mat)
        with pytest.raises(ValueError, match="1D"):
            fn(np.ones((1, 4), dtype=np.float32), np.ones((2, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="2D"):
            fn(q, np.ones(4, dtype=np.float32))

    with pytest.raises(ValueError, match="matrix_norms"):
        metrics.cosine_similarity(q, np.ones((3, 4), dtype=np.float32), matrix_norms=np.ones(2))
    with pytest.raises(ValueError, match="positive dimension"):
        metrics.dot_product(np.empty(0, dtype=np.float32), np.empty((2, 0), dtype=np.float32))
