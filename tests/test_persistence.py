"""Unit tests for atomic directory-bundle persistence without pickle."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from vectorforge import persistence
from vectorforge.indexes import BruteForceIndex
from vectorforge.indexes.base import Metric


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "dot"])
def test_brute_force_round_trip_with_tombstones_and_mixed_ids(
    tmp_path: Path,
    metric: Metric,
) -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((25, 12)).astype(np.float32)
    ids: list[str | int] = [i if i % 2 == 0 else str(i) for i in range(25)]
    metadata = [
        {"idx": i, "label": f"item-{i}"} if i % 3 != 0 else None
        for i in range(25)
    ]

    index = BruteForceIndex(dim=12, metric=metric)
    index.build(ids, vectors, metadata)
    assert index.delete(0) is True
    assert index.delete("5") is True

    bundle_dir = tmp_path / f"bf_{metric}.vfindex"
    index.save(bundle_dir)

    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "vectors.npy").is_file()
    assert (bundle_dir / "norms.npy").is_file()
    assert (bundle_dir / "alive.npy").is_file()
    assert (bundle_dir / "metadata.jsonl").is_file()

    reloaded = BruteForceIndex.load(bundle_dir)
    assert len(reloaded) == len(index)
    assert reloaded.slot_count == index.slot_count
    assert reloaded.tombstone_count == index.tombstone_count
    assert reloaded.dim == index.dim
    assert reloaded.metric == index.metric

    # Mixed int vs str ID types are preserved through JSONL.
    assert type(reloaded.store.get_id(2)) is int
    assert type(reloaded.store.get_id(1)) is str

    query = rng.standard_normal(12).astype(np.float32)
    assert reloaded.search(query, k=10) == index.search(query, k=10)

    # load_index dispatcher returns equivalent index.
    dispatched = persistence.load_index(bundle_dir)
    assert dispatched.search(query, k=10) == index.search(query, k=10)


def test_empty_index_round_trip(tmp_path: Path) -> None:
    index = BruteForceIndex(dim=8, metric="cosine")
    bundle_dir = tmp_path / "empty.vfindex"
    index.save(bundle_dir)

    reloaded = BruteForceIndex.load(bundle_dir)
    assert len(reloaded) == 0
    assert reloaded.slot_count == 0
    assert reloaded.search(np.ones(8, dtype=np.float32), k=5) == []


def test_atomic_overwrite_leaves_no_tmp_and_preserves_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "atomic.vfindex"

    idx1 = BruteForceIndex(dim=2, metric="euclidean")
    idx1.build(["old"], np.array([[1.0, 2.0]], dtype=np.float32))
    idx1.save(bundle_dir)

    idx2 = BruteForceIndex(dim=2, metric="euclidean")
    idx2.build(["new"], np.array([[9.0, 9.0]], dtype=np.float32))
    idx2.save(bundle_dir)

    entries = [p.name for p in tmp_path.iterdir()]
    assert entries == ["atomic.vfindex"]
    assert [h.id for h in BruteForceIndex.load(bundle_dir).search(np.zeros(2, dtype=np.float32), k=1)] == ["new"]

    # Simulate failure mid-save: existing bundle must stay intact and temp cleaned up.
    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full simulation")

    monkeypatch.setattr(persistence, "_write_json", _boom)
    with pytest.raises(OSError, match="disk full"):
        idx1.save(bundle_dir)

    assert [p.name for p in tmp_path.iterdir()] == ["atomic.vfindex"]
    assert [h.id for h in BruteForceIndex.load(bundle_dir).search(np.zeros(2, dtype=np.float32), k=1)] == ["new"]


def test_corrupt_manifest_version_missing_files_and_path_traversal(tmp_path: Path) -> None:
    idx = BruteForceIndex(dim=4, metric="dot")
    idx.build(["a", "b"], np.ones((2, 4), dtype=np.float32))
    bundle_dir = tmp_path / "check.vfindex"
    idx.save(bundle_dir)

    manifest_path = bundle_dir / "manifest.json"
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Bad schema version.
    bad_ver = dict(original_manifest, schema_version=99)
    manifest_path.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        BruteForceIndex.load(bundle_dir)

    # Wrong expected index type.
    bad_type = dict(original_manifest, index_type="hnsw")
    manifest_path.write_text(json.dumps(bad_type), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected index_type"):
        BruteForceIndex.load(bundle_dir)

    # Path traversal attempt in manifest file mapping.
    traversal = dict(original_manifest)
    traversal["files"] = dict(original_manifest["files"], vectors="../escape.npy")
    manifest_path.write_text(json.dumps(traversal), encoding="utf-8")
    with pytest.raises(ValueError, match="outside bundle directory"):
        BruteForceIndex.load(bundle_dir)

    # Corrupt JSON manifest.
    manifest_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        BruteForceIndex.load(bundle_dir)

    # Missing file after restoring manifest.
    manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
    (bundle_dir / "vectors.npy").unlink()
    with pytest.raises(FileNotFoundError, match="vectors.npy"):
        BruteForceIndex.load(bundle_dir)

    # Missing bundle directory altogether.
    with pytest.raises(FileNotFoundError):
        BruteForceIndex.load(tmp_path / "does_not_exist.vfindex")


def test_persistence_module_does_not_import_pickle() -> None:
    src = Path(persistence.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "pickle" not in imported
    assert "_pickle" not in imported
