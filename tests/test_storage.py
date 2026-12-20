"""Unit tests for VectorStore storage, tombstones, metadata, and compaction."""

from __future__ import annotations

import numpy as np
import pytest

from vectorforge.storage import VectorStore


def test_init_validation() -> None:
    with pytest.raises(ValueError, match="dim"):
        VectorStore(dim=0, metric="cosine")
    with pytest.raises(ValueError, match="Unsupported metric"):
        VectorStore(dim=4, metric="l1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_capacity"):
        VectorStore(dim=4, metric="euclidean", initial_capacity=0)


def test_add_get_and_defensive_copies() -> None:
    store = VectorStore(dim=3, metric="cosine", initial_capacity=2)
    vec = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    meta = {"year": 2025, "tag": "ml"}

    slot = store.add("p1", vec, meta)
    assert slot == 0
    assert len(store) == 1
    assert store.slot_count == 1
    assert store.tombstone_count == 0
    assert store.is_alive(0)
    assert store.get_id(0) == "p1"
    assert store.get_slot("p1") == 0

    # Caller mutation must not corrupt stored vector or metadata.
    vec[0] = 999.0
    meta["year"] = 1999
    got_vec = store.get_vector(0)
    got_meta = store.get_metadata(0)
    assert np.array_equal(got_vec, np.array([3.0, 4.0, 0.0], dtype=np.float32))
    assert np.isclose(store.norms_view()[0], 5.0, atol=1e-5)
    assert got_meta == {"year": 2025, "tag": "ml"}

    # Returned copies must also be isolated.
    got_vec[1] = -1.0
    assert store.get_vector(0)[1] == 4.0
    assert got_meta is not None
    got_meta["tag"] = "mutated"
    assert store.get_metadata(0) == {"year": 2025, "tag": "ml"}

    # Views are read-only.
    with pytest.raises(ValueError):
        store.vectors_view()[0, 0] = 0.0
    with pytest.raises(ValueError):
        store.norms_view()[0] = 0.0
    with pytest.raises(ValueError):
        store.alive_view()[0] = False


def test_duplicate_id_dim_mismatch_and_bool_id_rejection() -> None:
    store = VectorStore(dim=4, metric="dot", initial_capacity=4)
    store.add(1, np.ones(4, dtype=np.float32))

    with pytest.raises(ValueError, match="Duplicate"):
        store.add(1, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        store.add(2, np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        store.add(2, np.ones((1, 4), dtype=np.float32))
    with pytest.raises(TypeError, match="bool"):
        store.add(True, np.ones(4, dtype=np.float32))
    with pytest.raises(TypeError, match="bool"):
        store.delete(True)
    with pytest.raises(TypeError, match="bool"):
        store.get_slot(True)
    assert store.get_slot(1) == 0


def test_add_batch_and_dynamic_growth_and_atomicity() -> None:
    store = VectorStore(dim=4, metric="euclidean", initial_capacity=2)
    ids = [f"v{i}" for i in range(10)]
    vecs = np.arange(40, dtype=np.float32).reshape(10, 4)
    metas = [{"i": i} for i in range(10)]

    slots = store.add_batch(ids, vecs, metas)
    assert np.array_equal(slots, np.arange(10, dtype=np.int64))
    assert store.capacity >= 10
    assert len(store) == 10
    assert np.array_equal(store.vectors_view(), vecs)
    assert np.allclose(store.norms_view(), np.linalg.norm(vecs, axis=1), atol=1e-5)

    # Atomic failure: duplicate existing ID leaves store untouched.
    with pytest.raises(ValueError, match="Duplicate live"):
        store.add_batch(["new1", "v3"], np.zeros((2, 4), dtype=np.float32))
    assert len(store) == 10
    assert store.slot_count == 10
    assert store.get_slot("new1") is None

    # Atomic failure: duplicate ID within the batch itself.
    with pytest.raises(ValueError, match="within batch"):
        store.add_batch(["x", "x"], np.zeros((2, 4), dtype=np.float32))
    assert len(store) == 10

    # Atomic failure: bad metadata length or dim mismatch.
    with pytest.raises(ValueError, match="Length mismatch"):
        store.add_batch(["a", "b"], np.zeros((2, 4), dtype=np.float32), [{"a": 1}])
    with pytest.raises(ValueError, match="shape"):
        store.add_batch(["a"], np.zeros((1, 5), dtype=np.float32))
    assert len(store) == 10

    # Empty batch is a safe no-op.
    empty_slots = store.add_batch([], np.empty((0, 4), dtype=np.float32))
    assert empty_slots.shape == (0,)


def test_delete_reinsert_and_compact() -> None:
    store = VectorStore(dim=2, metric="euclidean", initial_capacity=2)
    vecs = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]], dtype=np.float32)
    store.add_batch(["a", "b", "c", "d"], vecs, [{"k": i} for i in range(4)])

    assert store.delete("b") is True
    assert store.delete("b") is False
    assert store.delete("missing") is False
    assert len(store) == 3
    assert store.slot_count == 4
    assert store.tombstone_count == 1
    assert not store.is_alive(1)
    assert store.get_metadata(1) is None
    assert store.get_slot("b") is None
    assert np.array_equal(store.live_slots(), np.array([0, 2, 3], dtype=np.int64))

    # Re-inserting a deleted ID allocates a new slot while preserving the old tombstone.
    new_b_slot = store.add("b", np.array([9.0, 9.0], dtype=np.float32), {"reborn": True})
    assert new_b_slot == 4
    assert len(store) == 4
    assert store.tombstone_count == 1
    assert store.get_slot("b") == 4

    mapping = store.compact()
    assert mapping == {0: 0, 2: 1, 3: 2, 4: 3}
    assert len(store) == 4
    assert store.slot_count == 4
    assert store.tombstone_count == 0
    assert np.array_equal(store.get_vector(0), [1.0, 0.0])
    assert np.array_equal(store.get_vector(1), [3.0, 0.0])
    assert np.array_equal(store.get_vector(2), [4.0, 0.0])
    assert np.array_equal(store.get_vector(3), [9.0, 9.0])
    assert store.get_metadata(3) == {"reborn": True}
    assert store.get_slot("c") == 1
    assert store.get_slot("b") == 3

    # Compact with no tombstones returns identity mapping.
    assert store.compact() == {0: 0, 1: 1, 2: 2, 3: 3}


def test_compact_all_deleted_reclaims_capacity() -> None:
    store = VectorStore(dim=8, metric="cosine", initial_capacity=2)
    store.add_batch([f"id{i}" for i in range(64)], np.ones((64, 8), dtype=np.float32))
    bytes_before = store.memory_bytes()
    for i in range(64):
        assert store.delete(f"id{i}") is True

    assert len(store) == 0
    mapping = store.compact()
    assert mapping == {}
    assert store.slot_count == 0
    assert store.capacity == 2
    assert store.memory_bytes() < bytes_before


def test_slot_bounds_memory_and_snapshot() -> None:
    store = VectorStore(dim=4, metric="cosine", initial_capacity=4)
    with pytest.raises(IndexError):
        store.get_vector(0)
    with pytest.raises(IndexError):
        store.get_id(-1)

    store.add("doc-1", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), {"year": 2026})
    store.add("doc-2", np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    store.delete("doc-2")

    breakdown = store.memory_breakdown()
    assert breakdown["vectors"] == 4 * 4 * 4
    assert breakdown["norms"] == 4 * 4
    assert breakdown["alive_mask"] == 4
    assert breakdown["total"] == store.memory_bytes()

    snap = store.snapshot()
    assert set(snap.keys()) == {
        "dim",
        "metric",
        "initial_capacity",
        "size",
        "vectors",
        "norms",
        "alive",
        "ids",
        "metadata",
    }
    assert snap["dim"] == 4
    assert snap["metric"] == "cosine"
    assert snap["size"] == 2
    assert snap["ids"] == ["doc-1", "doc-2"]
    assert snap["metadata"] == [{"year": 2026}, None]
    assert np.array_equal(snap["alive"], np.array([True, False]))

    # Snapshot arrays and metadata must be independent copies.
    snap["vectors"][0, 0] = -999.0
    snap["metadata"][0]["year"] = 1900
    assert store.get_vector(0)[0] == 1.0
    assert store.get_metadata(0) == {"year": 2026}
