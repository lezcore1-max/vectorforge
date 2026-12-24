"""Day 5 (Checkpoint 1) BruteForce baseline smoke timing script.

Run with single-threaded BLAS for fair baseline comparison:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.smoke_bf
"""

from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.datasets import make_synthetic_clustered
from vectorforge.indexes import BruteForceIndex
from vectorforge.indexes.base import Metric

SIZES: tuple[int, ...] = (1_000, 10_000, 100_000)
DIM = 128
METRICS: tuple[Metric, ...] = ("euclidean", "cosine")
K = 10
N_QUERIES = 100
WARMUP = 20
SEED = 42


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _system_info() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }


def run_smoke() -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    for n in SIZES:
        dataset = make_synthetic_clustered(
            n=n,
            dim=DIM,
            n_clusters=64,
            n_queries=N_QUERIES,
            seed=SEED,
        )
        for metric in METRICS:
            gc.collect()
            index = BruteForceIndex(dim=DIM, metric=metric)
            t_build_0 = time.perf_counter()
            index.build(dataset.ids, dataset.vectors)
            build_ms = (time.perf_counter() - t_build_0) * 1000.0

            for i in range(WARMUP):
                index.search(dataset.queries[i % N_QUERIES], k=K)

            gc.collect()
            latencies_ms = np.empty(N_QUERIES, dtype=np.float64)
            for i in range(N_QUERIES):
                q = dataset.queries[i]
                t0 = time.perf_counter_ns()
                index.search(q, k=K)
                latencies_ms[i] = (time.perf_counter_ns() - t0) / 1e6

            mean_ms = float(np.mean(latencies_ms))
            mem = index.memory_bytes()
            row = {
                "dataset": dataset.name,
                "n": n,
                "dim": DIM,
                "metric": metric,
                "k": K,
                "n_queries": N_QUERIES,
                "warmup": WARMUP,
                "build_ms": round(build_ms, 3),
                "mean_ms": round(mean_ms, 4),
                "median_ms": round(float(np.median(latencies_ms)), 4),
                "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
                "p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
                "qps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else None,
                "memory_bytes": mem,
            }
            results.append(row)
            print(
                f"N={n:>6} D={DIM} {metric:<9} | build={row['build_ms']:>7.2f} ms "
                f"| mean={row['mean_ms']:>6.3f} ms | p95={row['p95_ms']:>6.3f} ms "
                f"| QPS={row['qps']:>8.1f}"
            )

    return {"system_info": _system_info(), "results": results}


def main() -> None:
    payload = run_smoke()
    out_path = Path("results") / "bf_baseline_smoke.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved baseline smoke results -> {out_path}")


if __name__ == "__main__":
    main()
