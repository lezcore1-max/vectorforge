"""Unit tests for BruteForceIndex exact baseline and CLI smoke path."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vectorforge.cli import app
from vectorforge.indexes import BruteForceIndex
from vectorforge.indexes.base import Metric

ATOL = 1e-5
runner = CliRunner()


def _naive_search(
    ids: list[str | int],
    vectors: np.ndarray,
    query: np.ndarray,
    k: int,
    metric: Metric,
) -> list[tuple[str | int, float]]:
    scored: list[tuple[float, str, str | int, float]] = []
    q = [float(x) for x in query]
    q_norm = math.sqrt(sum(x * x for x in q))

    for vid, row in zip(ids, vectors, strict=True):
        v = [float(x) for x in row]
        if metric == "euclidean":
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(q, v, strict=True)))
            order_key = dist
            public = dist
        elif metric == "cosine":
            v_norm = math.sqrt(sum(x * x for x in v))
            if q_norm <= 1e-12 or v_norm <= 1e-12:
                sim = 0.0
            else:
                dot = sum(a * b for a, b in zip(q, v, strict=True))
                sim = max(-1.0, min(1.0, dot / (q_norm * v_norm)))
            order_key = -sim
            public = sim
        else:  # dot
            dot = sum(a * b for a, b in zip(q, v, strict=True))
            order_key = -dot
            public = dot
        scored.append((order_key, str(vid), vid, public))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [(vid, public) for _, _, vid, public in scored[:k]]


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_matches_naive_scalar_loop(metric: Metric) -> None:
    rng = np.random.default_rng(123)
    vectors = rng.standard_normal((80, 16)).astype(np.float32)
    vectors[5] = 0.0  # exercise zero-norm cosine guard
    ids = [f"vec-{i:03d}" for i in range(80)]
    index = BruteForceIndex(dim=16, metric=metric)
    index.build(ids, vectors)

    for q_idx in range(5):
        query = rng.standard_normal(16).astype(np.float32)
        actual = index.search(query, k=10)
        expected = _naive_search(ids, vectors, query, k=10, metric=metric)
        assert [h.id for h in actual] == [vid for vid, _ in expected]
        for hit, (_, exp_score) in zip(actual, expected, strict=True):
            assert np.isclose(hit.score, exp_score, atol=ATOL)
        if q_idx == 0:
            scores = [h.score for h in actual]
            if index.is_higher_better:
                assert scores == sorted(scores, reverse=True)
            else:
                assert scores == sorted(scores)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_edge_cases_empty_k_bounds_and_validation(metric: Metric) -> None:
    index = BruteForceIndex(dim=4, metric=metric)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Empty index returns [] and still validates query dim and k.
    assert index.search(q, k=5) == []
    with pytest.raises(ValueError, match="shape"):
        index.search(np.ones(3, dtype=np.float32), k=1)
    with pytest.raises(ValueError, match="k must be"):
        index.search(q, k=0)
    with pytest.raises(ValueError, match="k must be"):
        index.search(q, k=True)  # type: ignore[arg-type]

    vecs = np.array(
        [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    index.build(["a", "b", "c"], vecs)

    assert len(index.search(q, k=1)) == 1
    assert len(index.search(q, k=3)) == 3
    assert len(index.search(q, k=10)) == 3  # K > N returns N items


def test_deterministic_tie_breaking_across_argpartition_boundary() -> None:
    # Five identical vectors force argpartition(k=2) to split inside a tie group.
    vecs = np.tile(np.array([[1.0, 2.0]], dtype=np.float32), (5, 1))
    ids = ["e", "b", "d", "a", "c"]
    index = BruteForceIndex(dim=2, metric="euclidean")
    index.build(ids, vecs)

    hits = index.search(np.array([1.0, 2.0], dtype=np.float32), k=2)
    assert [h.id for h in hits] == ["a", "b"]
    assert all(h.score == 0.0 for h in hits)


def test_delete_compact_filter_and_atomic_build_failure() -> None:
    index = BruteForceIndex(dim=2, metric="euclidean")
    vecs = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        dtype=np.float32,
    )
    metas = [
        {"year": 2020},
        {"year": 2024},
        None,
        {"year": 2025},
    ]
    index.build(["d0", "d1", "d2", "d3"], vecs, metas)

    # Failed build must preserve existing index state.
    with pytest.raises(ValueError):
        index.build(["x", "x"], np.zeros((2, 2), dtype=np.float32))
    assert len(index) == 4

    assert index.delete("d0") is True
    assert index.delete("d0") is False
    assert index.tombstone_count == 1
    hits = index.search(np.array([0.0, 0.0], dtype=np.float32), k=10)
    assert [h.id for h in hits] == ["d1", "d2", "d3"]

    filtered = index.search(
        np.array([0.0, 0.0], dtype=np.float32),
        k=10,
        filter_fn=lambda m: m["year"] >= 2024,
    )
    assert [h.id for h in filtered] == ["d1", "d3"]
    assert all(h.metadata is not None and h.metadata["year"] >= 2024 for h in filtered)

    assert index.search(
        np.array([0.0, 0.0], dtype=np.float32),
        k=5,
        filter_fn=lambda m: m["year"] > 2030,
    ) == []

    # Compact preserves identical search results and resets tombstone count.
    before = index.search(np.array([0.5, 0.0], dtype=np.float32), k=3)
    mapping = index.compact()
    assert mapping == {1: 0, 2: 1, 3: 2}
    assert index.tombstone_count == 0
    after = index.search(np.array([0.5, 0.0], dtype=np.float32), k=3)
    assert after == before

    mem = index.memory_bytes()
    assert set(mem.keys()) == {"vectors", "index_overhead", "total"}
    assert mem["total"] == mem["vectors"] + mem["index_overhead"]


def test_cli_brute_force_build_info_query_smoke(tmp_path: Path) -> None:
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    vecs_path = tmp_path / "vecs.npy"
    query_path = tmp_path / "query.npy"
    ids_path = tmp_path / "ids.json"
    meta_path = tmp_path / "meta.jsonl"
    bundle_dir = tmp_path / "idx.vfindex"

    np.save(vecs_path, vecs, allow_pickle=False)
    np.save(query_path, query, allow_pickle=False)
    ids_path.write_text(json.dumps(["p1", "p2", "p3"]), encoding="utf-8")
    meta_path.write_text(
        '\n'.join(json.dumps(m) for m in [{"year": 2021}, None, {"year": 2025}]) + "\n",
        encoding="utf-8",
    )

    res_build = runner.invoke(
        app,
        [
            "build",
            "--index", "brute_force",
            "--metric", "cosine",
            "--vectors", str(vecs_path),
            "--ids", str(ids_path),
            "--metadata", str(meta_path),
            "--out", str(bundle_dir),
        ],
    )
    assert res_build.exit_code == 0, res_build.output

    res_info = runner.invoke(app, ["info", "--index-dir", str(bundle_dir)])
    assert res_info.exit_code == 0, res_info.output
    info_data = json.loads(res_info.output)
    assert info_data["index_type"] == "brute_force"
    assert info_data["live_count"] == 3
    assert info_data["metric"] == "cosine"

    res_query = runner.invoke(
        app,
        ["query", "--index-dir", str(bundle_dir), "--query", str(query_path), "--k", "2"],
    )
    assert res_query.exit_code == 0, res_query.output
    query_data = json.loads(res_query.output)
    assert [r["id"] for r in query_data["results"]] == ["p1", "p3"]

    res_stub = runner.invoke(app, ["build", "--index", "hnsw", "--vectors", str(vecs_path)])
    assert res_stub.exit_code == 2
