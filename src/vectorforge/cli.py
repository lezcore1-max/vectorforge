"""Command-line interface for VectorForge.

Day 3-4 scope: ``build`` (brute_force), ``query``, and ``info`` are wired to
``BruteForceIndex`` and directory-bundle persistence. ``add``, ``delete``, and
``compact`` are scheduled for full CLI wiring on Day 6.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from vectorforge.indexes import BruteForceIndex
from vectorforge.indexes.base import SUPPORTED_METRICS, Metadata, Metric, VectorID
from vectorforge.persistence import inspect_bundle, load_index

app = typer.Typer(
    name="vectorforge",
    help="VectorForge: build, query, and manage vector search indexes from scratch.",
    no_args_is_help=True,
)


def _not_implemented(command_name: str) -> None:
    typer.echo(f"[stub] 'vectorforge {command_name}' is not implemented yet.", err=True)
    raise typer.Exit(code=2)


def _load_ids(ids_path: Path | None, count: int) -> list[VectorID]:
    if ids_path is None:
        return list(range(count))
    raw = json.loads(ids_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"--ids file must contain a JSON array, got {type(raw).__name__}")
    return raw


def _load_metadata(metadata_path: Path | None, count: int) -> list[Metadata | None] | None:
    if metadata_path is None:
        return None
    items: list[Metadata | None] = []
    with metadata_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if value is not None and not isinstance(value, dict):
                raise ValueError("Each metadata JSONL line must be a JSON object or null")
            items.append(value)
    if len(items) != count:
        raise ValueError(f"Expected {count} metadata lines, got {len(items)}")
    return items


@app.command()
def build(
    index_type: Annotated[
        str,
        typer.Option("--index", "-i", help="Index algorithm: brute_force, ivf_flat, hnsw."),
    ] = "brute_force",
    metric: Annotated[
        str,
        typer.Option("--metric", "-m", help="Metric: cosine, euclidean, or dot."),
    ] = "cosine",
    vectors_path: Annotated[
        Path,
        typer.Option("--vectors", "-v", help="Path to input .npy matrix (N, D)."),
    ] = Path("vectors.npy"),
    output_dir: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination directory bundle for the saved index."),
    ] = Path("index.vfindex"),
    ids_path: Annotated[
        Path | None,
        typer.Option("--ids", help="Optional JSON array file of unique vector IDs."),
    ] = None,
    metadata_path: Annotated[
        Path | None,
        typer.Option("--metadata", help="Optional JSONL file of per-vector metadata dicts."),
    ] = None,
) -> None:
    """Build an index from vectors and save it to disk."""
    if index_type != "brute_force":
        typer.echo(
            f"Index type {index_type!r} is not implemented yet; currently supported: brute_force.",
            err=True,
        )
        raise typer.Exit(code=2)
    if metric not in SUPPORTED_METRICS:
        typer.echo(
            f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        vectors = np.load(vectors_path, allow_pickle=False)
        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D array in {vectors_path}, got shape {vectors.shape}")
        ids = _load_ids(ids_path, int(vectors.shape[0]))
        metadata = _load_metadata(metadata_path, int(vectors.shape[0]))

        typed_metric: Metric = metric  # type: ignore[assignment]
        index = BruteForceIndex(dim=int(vectors.shape[1]), metric=typed_metric)
        t0 = time.perf_counter()
        index.build(ids, vectors, metadata)
        build_ms = (time.perf_counter() - t0) * 1000.0
        index.save(output_dir)
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Built {index_type} index ({len(index)} vectors, dim={index.dim}, "
        f"metric={index.metric}) in {build_ms:.2f} ms -> {output_dir}"
    )


@app.command()
def query(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", "-d", help="Path to a saved VectorForge index bundle."),
    ] = Path("index.vfindex"),
    query_path: Annotated[
        Path,
        typer.Option("--query", "-q", help="Path to query vector (.npy)."),
    ] = Path("query.npy"),
    k: Annotated[
        int,
        typer.Option("--k", "-k", min=1, help="Number of nearest neighbors to return."),
    ] = 10,
) -> None:
    """Query a saved index for the Top-K nearest neighbors."""
    try:
        index = load_index(index_dir)
        q = np.load(query_path, allow_pickle=False)
        t0 = time.perf_counter()
        hits = index.search(q, k=k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    payload: dict[str, Any] = {
        "index_dir": str(index_dir),
        "metric": index.metric,
        "k": k,
        "latency_ms": round(elapsed_ms, 4),
        "results": [
            {"rank": rank, "id": hit.id, "score": hit.score, "metadata": hit.metadata}
            for rank, hit in enumerate(hits, start=1)
        ],
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def add(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", "-d", help="Path to a saved VectorForge index bundle."),
    ] = Path("index.vfindex"),
    vector_id: Annotated[
        str,
        typer.Option("--id", help="Unique identifier for the new vector."),
    ] = ...,
    vector_path: Annotated[
        Path,
        typer.Option("--vector", "-v", help="Path to 1D vector (.npy)."),
    ] = Path("vector.npy"),
) -> None:
    """Dynamically insert a single vector into a saved index."""
    _not_implemented("add")


@app.command()
def delete(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", "-d", help="Path to a saved VectorForge index bundle."),
    ] = Path("index.vfindex"),
    vector_id: Annotated[
        str,
        typer.Option("--id", help="Identifier of the vector to tombstone."),
    ] = ...,
) -> None:
    """Mark a vector as deleted (tombstone) in a saved index."""
    _not_implemented("delete")


@app.command()
def compact(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", "-d", help="Path to a saved VectorForge index bundle."),
    ] = Path("index.vfindex"),
) -> None:
    """Remove tombstoned vectors and rebuild compact index storage."""
    _not_implemented("compact")


@app.command()
def info(
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", "-d", help="Path to a saved VectorForge index bundle."),
    ] = Path("index.vfindex"),
) -> None:
    """Display metadata, counts, metric, and memory usage for a saved index."""
    try:
        manifest = inspect_bundle(index_dir)
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    disk_bytes = sum(
        p.stat().st_size for p in Path(index_dir).iterdir() if p.is_file()
    )
    summary = {
        "index_dir": str(index_dir),
        "schema_version": manifest["schema_version"],
        "index_type": manifest["index_type"],
        "dim": manifest["dim"],
        "metric": manifest["metric"],
        "live_count": manifest["live_count"],
        "tombstone_count": manifest["tombstone_count"],
        "slot_count": manifest["slot_count"],
        "disk_bytes": disk_bytes,
    }
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
