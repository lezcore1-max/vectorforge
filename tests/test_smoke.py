"""Day 1 bootstrap smoke tests for packaging, skeletons, and CLI stubs."""

from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

import vectorforge
from vectorforge import metrics
from vectorforge.cli import app
from vectorforge.indexes import BaseIndex, SearchResult
from vectorforge.storage import VectorStore

runner = CliRunner()


def test_package_version() -> None:
    assert isinstance(vectorforge.__version__, str)
    assert vectorforge.__version__ == "0.1.0"


def test_base_index_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseIndex(dim=128, metric="cosine")  # type: ignore[abstract]


def test_search_result_is_frozen() -> None:
    hit = SearchResult(id="doc-1", score=0.95, metadata={"year": 2026})
    assert hit.id == "doc-1"
    assert hit.score == 0.95
    assert hit.metadata == {"year": 2026}
    with pytest.raises(AttributeError):
        hit.score = 0.5  # type: ignore[misc]


def test_skeletons_raise_not_implemented() -> None:
    vec = np.zeros(4, dtype=np.float32)
    mat = np.zeros((2, 4), dtype=np.float32)
    store = VectorStore(dim=4, metric="euclidean")

    with pytest.raises(NotImplementedError):
        store.add("v0", vec)
    with pytest.raises(NotImplementedError):
        metrics.cosine_similarity(vec, mat)
    with pytest.raises(NotImplementedError):
        metrics.euclidean_distance(vec, mat)
    with pytest.raises(NotImplementedError):
        metrics.dot_product(vec, mat)


def test_cli_root_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("build", "query", "add", "delete", "compact", "info"):
        assert cmd in result.output


@pytest.mark.parametrize("subcommand", ["build", "query", "add", "delete", "compact", "info"])
def test_cli_subcommand_help(subcommand: str) -> None:
    result = runner.invoke(app, [subcommand, "--help"])
    assert result.exit_code == 0
