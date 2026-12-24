"""AST guard ensuring src/ never imports forbidden ANN or clustering libraries."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {
    "faiss",
    "hnswlib",
    "annoy",
    "chromadb",
    "pymilvus",
    "pinecone",
    "scann",
    "nmslib",
    "usearch",
    "qdrant_client",
    "weaviate",
}

FORBIDDEN_PREFIXES = (
    "sklearn.neighbors",
    "sklearn.cluster",
    "scipy.spatial.KDTree",
    "scipy.spatial.cKDTree",
)


def _is_forbidden_module(name: str) -> bool:
    root = name.split(".")[0]
    if root in FORBIDDEN_ROOTS:
        return True
    return any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN_PREFIXES)


def find_forbidden_imports(source: str) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_module(alias.name):
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if _is_forbidden_module(node.module):
                violations.append(f"line {node.lineno}: from {node.module} import ...")
            else:
                for alias in node.names:
                    full = f"{node.module}.{alias.name}"
                    if _is_forbidden_module(full):
                        violations.append(f"line {node.lineno}: from {node.module} import {alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            is_dynamic = (
                (isinstance(func, ast.Name) and func.id == "__import__")
                or (isinstance(func, ast.Attribute) and func.attr == "import_module")
            )
            if is_dynamic and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _is_forbidden_module(arg0.value):
                        violations.append(f"line {node.lineno}: dynamic import {arg0.value!r}")

    return violations


def test_src_has_no_forbidden_imports() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    py_files = sorted(src_dir.rglob("*.py"))
    assert py_files, f"No Python files found under {src_dir}"

    all_violations: list[str] = []
    for path in py_files:
        violations = find_forbidden_imports(path.read_text(encoding="utf-8"))
        for item in violations:
            all_violations.append(f"{path.relative_to(repo_root)}: {item}")

    assert not all_violations, "Forbidden imports detected:\n" + "\n".join(all_violations)


def test_guard_catches_static_and_dynamic_forbidden_imports() -> None:
    assert find_forbidden_imports("import faiss")
    assert find_forbidden_imports("import sklearn.neighbors")
    assert find_forbidden_imports("from sklearn import neighbors")
    assert find_forbidden_imports("from sklearn.cluster import KMeans")
    assert find_forbidden_imports("from scipy.spatial import cKDTree")
    assert find_forbidden_imports('import importlib; importlib.import_module("hnswlib")')
    assert find_forbidden_imports('__import__("annoy")')
    assert not find_forbidden_imports("import numpy as np\nimport typer\nimport json\n")
