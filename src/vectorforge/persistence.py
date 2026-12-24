"""Atomic directory-bundle persistence for VectorForge (no ``pickle``).

Bundle layout (``<path>.vfindex/``):
- ``manifest.json``: schema version, index type, dimensions, metric, counts, file map, params.
- ``vectors.npy``: contiguous ``(slot_count, dim)`` ``float32`` array.
- ``norms.npy``: cached ``(slot_count,)`` ``float32`` L2 norms.
- ``alive.npy``: ``(slot_count,)`` ``bool`` tombstone mask.
- ``metadata.jsonl``: one UTF-8 JSON line per slot ``{"id": ..., "meta": ...}``
  preserving exact ``str`` vs ``int`` ID types.
- Optional index-specific ``.npy`` arrays registered in ``manifest["files"]``.

Writes occur in a sibling temporary directory on the same filesystem and are
swapped into place using backup-and-rename so interrupted saves never corrupt
an existing bundle.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vectorforge.indexes.base import BaseIndex, Metadata, SUPPORTED_METRICS, VectorID
from vectorforge.storage import VectorStore

if TYPE_CHECKING:
    from vectorforge.indexes.brute_force import BruteForceIndex

SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
CORE_FILES = {
    "vectors": "vectors.npy",
    "norms": "norms.npy",
    "alive": "alive.npy",
    "metadata": "metadata.jsonl",
}


def _resolve_bundle_file(bundle_dir: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid manifest filename entry: {filename!r}")
    root = bundle_dir.resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise ValueError(f"Refusing path outside bundle directory: {filename!r}")
    return candidate


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_metadata_jsonl(
    path: Path,
    ids: list[VectorID],
    metadata: list[Metadata | None],
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for vid, meta in zip(ids, metadata, strict=True):
            line = json.dumps({"id": vid, "meta": meta}, ensure_ascii=False)
            fh.write(line + "\n")


def _read_metadata_jsonl(
    path: Path,
    expected_count: int,
) -> tuple[list[VectorID], list[Metadata | None]]:
    ids: list[VectorID] = []
    metadata: list[Metadata | None] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt metadata JSONL at line {line_no} in {path}: {exc}"
                ) from exc
            if not isinstance(record, dict) or "id" not in record or "meta" not in record:
                raise ValueError(
                    f"Invalid metadata record at line {line_no} in {path}: expected keys 'id' and 'meta'"
                )
            vid = record["id"]
            if isinstance(vid, bool) or not isinstance(vid, (str, int)):
                raise ValueError(
                    f"Invalid vector ID at line {line_no} in {path}: {vid!r}"
                )
            meta = record["meta"]
            if meta is not None and not isinstance(meta, dict):
                raise ValueError(
                    f"Invalid metadata value at line {line_no} in {path}: expected dict or null"
                )
            ids.append(vid)
            metadata.append(meta)

    if len(ids) != expected_count:
        raise ValueError(
            f"Metadata record count mismatch in {path}: expected {expected_count}, got {len(ids)}"
        )
    return ids, metadata


def _atomic_replace_dir(tmp_dir: Path, target_dir: Path) -> None:
    """Replace ``target_dir`` with ``tmp_dir`` while preserving old data on failure."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            if not target_dir.is_dir():
                raise ValueError(
                    f"Target path exists and is not a directory: {target_dir}"
                )
            backup_name = tempfile.mkdtemp(
                prefix=f".{target_dir.name}.bak.", dir=target_dir.parent
            )
            backup_dir = Path(backup_name)
            shutil.rmtree(backup_dir)
            target_dir.rename(backup_dir)

        tmp_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def save_bundle(
    path: Path,
    index_type: str,
    store: VectorStore,
    params: Mapping[str, Any] | None = None,
    extra_arrays: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Atomically write a directory bundle containing ``store`` and index arrays."""
    target = Path(path)
    if target.exists() and not target.is_dir():
        raise ValueError(f"Target path exists and is not a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    snap = store.snapshot()
    size: int = snap["size"]
    live_count = len(store)
    tombstone_count = size - live_count

    files_map: dict[str, str] = dict(CORE_FILES)
    if extra_arrays:
        for key in extra_arrays:
            if key in files_map:
                raise ValueError(f"Extra array key collides with core file: {key!r}")
            files_map[key] = f"{key}.npy"

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "index_type": index_type,
        "dim": snap["dim"],
        "metric": snap["metric"],
        "initial_capacity": snap["initial_capacity"],
        "slot_count": size,
        "live_count": live_count,
        "tombstone_count": tombstone_count,
        "files": files_map,
        "params": dict(params) if params is not None else {},
    }

    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    )
    try:
        np.save(tmp_dir / CORE_FILES["vectors"], snap["vectors"], allow_pickle=False)
        np.save(tmp_dir / CORE_FILES["norms"], snap["norms"], allow_pickle=False)
        np.save(tmp_dir / CORE_FILES["alive"], snap["alive"], allow_pickle=False)
        _write_metadata_jsonl(
            tmp_dir / CORE_FILES["metadata"],
            snap["ids"],
            snap["metadata"],
        )
        if extra_arrays:
            for key, arr in extra_arrays.items():
                np.save(
                    tmp_dir / files_map[key],
                    np.asarray(arr),
                    allow_pickle=False,
                )
        _write_json(tmp_dir / MANIFEST_FILENAME, manifest)
        _atomic_replace_dir(tmp_dir, target)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def inspect_bundle(path: Path) -> dict[str, Any]:
    """Read and validate only ``manifest.json`` from a saved bundle directory."""
    bundle_dir = Path(path)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Index bundle directory not found: {bundle_dir}")

    manifest_path = bundle_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST_FILENAME} in {bundle_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt {MANIFEST_FILENAME} in {bundle_dir}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"{MANIFEST_FILENAME} must contain a JSON object")

    version = manifest.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {version!r} in {bundle_dir}; expected {SCHEMA_VERSION}"
        )

    for key in (
        "index_type",
        "dim",
        "metric",
        "slot_count",
        "live_count",
        "tombstone_count",
        "files",
    ):
        if key not in manifest:
            raise ValueError(f"Missing required manifest field {key!r} in {bundle_dir}")

    if not isinstance(manifest["index_type"], str) or not manifest["index_type"]:
        raise ValueError(f"Invalid index_type in {bundle_dir}: {manifest['index_type']!r}")
    dim = manifest["dim"]
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"Invalid dim in {bundle_dir}: {dim!r}")
    if manifest["metric"] not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric {manifest['metric']!r} in {bundle_dir}; "
            f"expected one of {SUPPORTED_METRICS}"
        )
    slot_count = manifest["slot_count"]
    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 0:
        raise ValueError(f"Invalid slot_count in {bundle_dir}: {slot_count!r}")
    if not isinstance(manifest["files"], dict):
        raise ValueError(f"Manifest 'files' must be an object in {bundle_dir}")

    return manifest


def load_bundle(
    path: Path,
    expected_index_type: str | None = None,
) -> tuple[dict[str, Any], VectorStore, dict[str, np.ndarray]]:
    """Load and validate a directory bundle, returning ``(manifest, store, extra_arrays)``."""
    bundle_dir = Path(path)
    manifest = inspect_bundle(bundle_dir)

    actual_type = manifest["index_type"]
    if expected_index_type is not None and actual_type != expected_index_type:
        raise ValueError(
            f"Expected index_type {expected_index_type!r}, got {actual_type!r} in {bundle_dir}"
        )

    files_map: dict[str, str] = manifest["files"]
    for core_key in CORE_FILES:
        if core_key not in files_map:
            raise ValueError(
                f"Manifest missing required file entry {core_key!r} in {bundle_dir}"
            )

    def _load_npy(key: str) -> np.ndarray:
        file_path = _resolve_bundle_file(bundle_dir, files_map[key])
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing bundle file {file_path}")
        return np.load(file_path, allow_pickle=False)

    vectors = _load_npy("vectors")
    norms = _load_npy("norms")
    alive = _load_npy("alive")

    if vectors.dtype != np.float32:
        raise ValueError(f"vectors.npy must have dtype float32, got {vectors.dtype}")
    if norms.dtype != np.float32:
        raise ValueError(f"norms.npy must have dtype float32, got {norms.dtype}")
    if alive.dtype != np.bool_:
        raise ValueError(f"alive.npy must have dtype bool, got {alive.dtype}")

    meta_path = _resolve_bundle_file(bundle_dir, files_map["metadata"])
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle file {meta_path}")
    ids, metadata = _read_metadata_jsonl(meta_path, expected_count=manifest["slot_count"])

    store = VectorStore.from_snapshot(
        {
            "dim": manifest["dim"],
            "metric": manifest["metric"],
            "initial_capacity": manifest.get("initial_capacity", max(1, manifest["slot_count"])),
            "size": manifest["slot_count"],
            "vectors": vectors,
            "norms": norms,
            "alive": alive,
            "ids": ids,
            "metadata": metadata,
        }
    )

    if len(store) != manifest["live_count"] or store.tombstone_count != manifest["tombstone_count"]:
        raise ValueError(
            f"Manifest counts do not match loaded store in {bundle_dir}: "
            f"manifest live={manifest['live_count']}/tomb={manifest['tombstone_count']}, "
            f"actual live={len(store)}/tomb={store.tombstone_count}"
        )

    extra_arrays: dict[str, np.ndarray] = {}
    for key in files_map:
        if key not in CORE_FILES:
            extra_arrays[key] = _load_npy(key)

    return manifest, store, extra_arrays


def save_brute_force(index: BruteForceIndex, path: Path) -> None:
    """Persist a ``BruteForceIndex`` using the standard directory bundle format."""
    save_bundle(path=path, index_type="brute_force", store=index.store)


def load_brute_force(path: Path) -> BruteForceIndex:
    """Restore a ``BruteForceIndex`` from a saved directory bundle."""
    from vectorforge.indexes.brute_force import BruteForceIndex

    _, store, _ = load_bundle(path=path, expected_index_type="brute_force")
    return BruteForceIndex.from_store(store)


def load_index(path: Path) -> BaseIndex:
    """Load any supported VectorForge index based on its manifest ``index_type``."""
    manifest = inspect_bundle(path)
    index_type = manifest["index_type"]
    if index_type == "brute_force":
        return load_brute_force(path)
    raise ValueError(
        f"Unsupported or not-yet-implemented index_type {index_type!r} in {path}"
    )
