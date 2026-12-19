"""Command-line interface skeleton for VectorForge.

Commands are registered as stubs on Day 1 (19 Dec 2026) and wired to indexes
as each component is completed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="vectorforge",
    help="VectorForge: build, query, and manage vector search indexes from scratch.",
    no_args_is_help=True,
)


def _not_implemented(command_name: str) -> None:
    typer.echo(f"[stub] 'vectorforge {command_name}' is not implemented yet.", err=True)
    raise typer.Exit(code=2)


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
) -> None:
    """Build an index from vectors and save it to disk."""
    _not_implemented("build")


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
    _not_implemented("query")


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
    _not_implemented("info")


if __name__ == "__main__":
    app()
