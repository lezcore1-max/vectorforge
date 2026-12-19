# VectorForge

A vector search engine built from scratch in Python + NumPy for the ACM Student Chapter IIT Roorkee competition.

No external ANN or clustering libraries (FAISS, Annoy, hnswlib, ChromaDB, Milvus, Pinecone, `sklearn.neighbors`, `sklearn.cluster`) are used in the core engine.

## Status

**Day 1 (19 Dec 2026) — Bootstrap:** Repository layout, packaging, score sign conventions, interface skeletons, and CLI command stubs. Core algorithms are intentionally left unimplemented until their scheduled days.

## Setup

```bash
pip install -e ".[dev]"
```

Verify installation:

```bash
vectorforge --help
pytest
```

> **Windows / OneDrive note:** Store downloaded datasets (`SIFT-128D`, arXiv embeddings) and large local index bundles outside OneDrive by setting `VECTORFORGE_DATA_DIR` (e.g., `C:\vectorforge_data`). Keep `.venv` outside OneDrive if you create one.

## Planned Layout

```text
src/vectorforge/
├── metrics.py          # Cosine, Euclidean, Dot (from scratch)
├── storage.py          # VectorStore with tombstones and metadata
├── cli.py              # CLI entry point (`vectorforge`)
└── indexes/
    └── base.py         # SearchResult and BaseIndex ABC
docs/notes/             # Score conventions and algorithm design notes
scripts/                # Dataset download and embedding scripts
benchmarks/             # Evaluation harness, sweeps, and plotting
results/                # Small committed JSON/CSV benchmark outputs
plots/                  # Final generated benchmark figures
tests/                  # Unit, integration, and compliance tests
```

## AI-Use Disclosure

AI tooling is used strictly for concept discussion, planning, interface/boilerplate scaffolding, debugging, and code review. All core similarity metrics, storage, clustering, indexing, and retrieval algorithms are implemented independently.
