# VectorForge

A vector search engine built from scratch in Python + NumPy for the ACM Student Chapter IIT Roorkee competition.

No external ANN or clustering libraries (FAISS, Annoy, hnswlib, ChromaDB, Milvus, Pinecone, `sklearn.neighbors`, `sklearn.cluster`, `scipy.spatial.KDTree`/`cKDTree`) are used in `src/` — enforced automatically by `tests/test_no_forbidden_imports.py`.

## Status

**Checkpoint 1 (`v0.1-baseline`, Days 1–5):** Completed from-scratch `metrics.py`, `VectorStore` with tombstones and compaction, exact vectorized `BruteForceIndex` with deterministic tie-breaking, atomic directory-bundle persistence without `pickle`, CLI smoke path (`build` / `info` / `query`), synthetic dataset generators, forbidden-import AST guard, and baseline smoke timings.

## Setup

```bash
pip install -e ".[dev]"
```

Verify installation and compliance tests:

```bash
vectorforge --help
pytest
```

> **Windows / OneDrive note:** Store downloaded datasets (`SIFT-128D`, arXiv embeddings) and large local index bundles outside OneDrive by setting `VECTORFORGE_DATA_DIR` (e.g., `C:\vectorforge_data`). Keep `.venv` outside OneDrive if you create one.

## Quickstart (CLI Smoke Path)

```bash
vectorforge build --index brute_force --metric cosine --vectors vectors.npy --out index.vfindex
vectorforge info --index-dir index.vfindex
vectorforge query --index-dir index.vfindex --query query.npy --k 10
```

`add`, `delete`, and `compact` CLI commands are currently stubs scheduled for Day 6.

## Baseline Smoke Benchmark (`v0.1-baseline`)

Measured on synthetic clustered Gaussians (`D=128`, `K=10`, `Q=100`, 20 warm-up queries, single-threaded BLAS via `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, saved in [bf_baseline_smoke.json](results/bf_baseline_smoke.json)):

| N | Metric | Build (ms) | Mean Query (ms) | p95 Query (ms) | QPS | Total RAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | `euclidean` | 1.30 | 0.221 | 0.364 | 4,518.6 | 0.54 MiB |
| 1,000 | `cosine` | 0.70 | 0.152 | 0.157 | 6,569.0 | 0.54 MiB |
| 10,000 | `euclidean` | 8.63 | 4.322 | 8.190 | 231.4 | 5.36 MiB |
| 10,000 | `cosine` | 8.34 | 0.535 | 1.510 | 1,869.4 | 5.36 MiB |
| 100,000 | `euclidean` | 172.73 | 32.517 | 42.617 | 30.8 | 55.83 MiB |
| 100,000 | `cosine` | 113.64 | 8.993 | 13.730 | 111.2 | 55.83 MiB |

Reproduce (PowerShell):

```powershell
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
python -m benchmarks.smoke_bf
```

## Layout

```text
src/vectorforge/
├── metrics.py          # Cosine, Euclidean, L2², Dot (from scratch)
├── storage.py          # VectorStore with cached norms, tombstones, compaction
├── persistence.py      # Atomic directory-bundle save/load (no pickle)
├── cli.py              # CLI entry point (`vectorforge`)
└── indexes/
    ├── base.py         # SearchResult, BaseIndex ABC, tie-breaking top-K helper
    └── brute_force.py  # Exact vectorized BruteForceIndex baseline
benchmarks/
├── datasets.py         # Reproducible synthetic uniform & clustered generators
└── smoke_bf.py         # Checkpoint 1 BF baseline smoke timing script
results/                # Small committed JSON/CSV benchmark outputs
plots/                  # Final generated benchmark figures
docs/notes/             # Score conventions and algorithm design notes
tests/                  # Unit, persistence, CLI smoke, and compliance tests
```

## AI-Use Disclosure

Developed with AI assistance for planning, implementation, testing, debugging, and documentation in accordance with the updated competition AI-Assisted Development Policy. No forbidden ANN or clustering libraries are used in the core engine.
