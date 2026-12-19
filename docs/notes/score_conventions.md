# Score Sign Conventions & Environment Notes

## Unified `SearchResult.score` Contract

Every index returns `SearchResult(id, score, metadata)` in **best-first** ranked order using the natural definition of the chosen metric:

| Metric | Definition | Range | Better | Return Order | Internal Heap / Ordering Key |
| --- | --- | --- | --- | --- | --- |
| `euclidean` | $\lVert q - x \rVert_2$ | `[0, +∞)` | **Lower** | Ascending | `distance` directly |
| `cosine` | $\frac{q \cdot x}{\max(\lVert q \rVert_2 \lVert x \rVert_2, \varepsilon)}$ | `[-1, 1]` | **Higher** | Descending | `1 - similarity` (cosine distance) or negated similarity |
| `dot` | $q \cdot x$ | `(-∞, +∞)` | **Higher** | Descending | `-dot(q, x)` |

### Tie-Breaking Rule

When two vectors produce equal scores (within exact `float32` equality), break ties deterministically by **ascending external `id` string representation** (or ascending insertion slot internally during exact baseline checks, documented in `DESIGN.md`).

### Zero-Vector Edge Case (`cosine`)

If either `query` or a stored vector has norm `<= eps` (`1e-12`), define cosine similarity as `0.0` (never `NaN` or `inf`) and document this explicitly in metric tests.

### Internal ANN Distance Representation

Graph/partition algorithms (`IVFFlatIndex`, `HNSWIndex`) minimize an internal **distance** `d(q, x)`:
- `euclidean`: squared L2 during comparisons (`np.sqrt` only on final returned Top-K scores so exact distances match BruteForce).
- `cosine`: `1.0 - cosine_similarity` (with L2-normalized vectors, minimizing `1 - (q · x)` gives the same ordering as minimizing Euclidean distance `||q - x||² = 2 - 2(q · x)`).
- `dot`: `-dot(q, x)` (note: dot product is not a metric and does not satisfy the triangle inequality; document implications for HNSW heuristic pruning).

## OneDrive & Local Data Storage

Because the repository directory sits inside OneDrive on Windows:
- Do **not** store `.venv/`, SIFT-128D archives, arXiv embedding caches, or large local index bundles inside the synced folder.
- Set `VECTORFORGE_DATA_DIR` to a local non-synced directory (for example `C:\vectorforge_data`).
- `.gitignore` excludes `data/`, `indexes_local/`, `.venv/`, and raw binary formats (`*.hdf5`, `*.fvecs`, `*.ivecs`, `*.npy`, `*.npz`).
