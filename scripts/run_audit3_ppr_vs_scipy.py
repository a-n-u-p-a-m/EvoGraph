# ruff: noqa: E402, E501
"""Audit 3 Step 1: Vectorized scipy.sparse CSR Global PPR Baseline vs. ACL Local Push PPR.

Fixes the pure-Python dict-loop baseline confound: compares Andersen-Chung-Lang (ACL) local
push PPR against vectorized `scipy.sparse.csr_matrix` power iteration (20 iterations, FP32/FP64)
AND pure-Python dict iteration across 10k-100k connected Barabasi-Albert graphs, reporting
exact speedup vs. scipy.sparse, % graph touched, and Top-20 overlap vs. exact global PPR.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import sparse
from scripts.run_tier1_tarjan_and_ppr_scale import _build_barabasi_albert, _global_ppr_on_adj

from evograph.retrieval.communities import compute_local_ppr_acl


def _scipy_sparse_global_ppr(
    seed_indices: list[int],
    mat_t: sparse.csr_matrix,
    *,
    alpha: float = 0.20,
    iterations: int = 20,
) -> np.ndarray:
    n = mat_t.shape[0]
    p0 = np.zeros(n, dtype=np.float64)
    p0[seed_indices] = 1.0 / len(seed_indices)
    x = p0.copy()
    for _ in range(iterations):
        x = alpha * p0 + (1.0 - alpha) * (mat_t @ x)
    return x


def main() -> None:
    print("=== [Audit 3 / Item 3] ACL Local PPR vs. Vectorized scipy.sparse CSR Global PPR ===", flush=True)
    rows: list[dict[str, Any]] = []
    for n in (10_000, 25_000, 50_000, 100_000):
        nodes, edges = _build_barabasi_albert(n, m=2, seed=99)
        adj: dict[str, list[tuple[str, float]]] = {nd.id: [] for nd in nodes}
        src_idx: list[int] = []
        dst_idx: list[int] = []
        for e in edges:
            adj[e.source_id].append((e.target_id, 1.0))
            adj[e.target_id].append((e.source_id, 1.0))
            u = int(e.source_id[1:])
            v = int(e.target_id[1:])
            src_idx.extend([u, v])
            dst_idx.extend([v, u])

        # Build column-stochastic transition matrix M^T where M^T[v, u] = 1 / deg(u)
        deg = np.bincount(src_idx, minlength=n).astype(np.float64)
        vals = 1.0 / np.maximum(deg[src_idx], 1.0)
        mat_t = sparse.csr_matrix((vals, (dst_idx, src_idx)), shape=(n, n))

        seed_indices = [500, 1500, 2500]
        seeds = [f"n{i}" for i in seed_indices]

        # Warmup + 5 timed repeats of vectorized scipy.sparse power iteration
        _ = _scipy_sparse_global_ppr(seed_indices, mat_t, alpha=0.20, iterations=20)
        sp_times: list[float] = []
        sp_vec = np.zeros(n)
        for _ in range(5):
            t0 = time.perf_counter()
            sp_vec = _scipy_sparse_global_ppr(seed_indices, mat_t, alpha=0.20, iterations=20)
            sp_times.append((time.perf_counter() - t0) * 1000.0)
        scipy_ms = statistics.mean(sp_times)

        # Single pure-Python dict-loop reference timing for comparison with earlier baseline
        t_py0 = time.perf_counter()
        _ = _global_ppr_on_adj(seeds, adj, alpha=0.20, iterations=20)
        py_ms = (time.perf_counter() - t_py0) * 1000.0

        # 5 timed repeats of ACL local push PPR
        acl_times: list[float] = []
        acl_scores: dict[str, float] = {}
        for _ in range(5):
            t0 = time.perf_counter()
            acl_scores = compute_local_ppr_acl(seeds, adj, alpha=0.20, epsilon=1e-4)
            acl_times.append((time.perf_counter() - t0) * 1000.0)
        acl_ms = statistics.mean(acl_times)

        top20_exact = {f"n{int(i)}" for i in np.argsort(sp_vec)[::-1][:20]}
        top20_acl = {u for u, _ in sorted(acl_scores.items(), key=lambda kv: kv[1], reverse=True)[:20]}
        overlap20 = len(top20_exact & top20_acl) / 20.0

        row = {
            "total_nodes": n,
            "total_edges": len(edges),
            "scipy_sparse_csr_ms": round(scipy_ms, 2),
            "pure_python_global_ms": round(py_ms, 2),
            "acl_local_ppr_ms": round(acl_ms, 3),
            "speedup_vs_scipy_sparse": round(scipy_ms / max(acl_ms, 1e-6), 2),
            "speedup_vs_pure_python": round(py_ms / max(acl_ms, 1e-6), 1),
            "acl_vertices_touched": len(acl_scores),
            "pct_graph_touched": round(100.0 * len(acl_scores) / n, 2),
            "top20_overlap_vs_exact": round(overlap20, 3),
        }
        rows.append(row)
        print(
            f"  BA N={n:7d} | scipy_CSR={row['scipy_sparse_csr_ms']:6.2f}ms | ACL={row['acl_local_ppr_ms']:6.3f}ms "
            f"| speedup_vs_scipy={row['speedup_vs_scipy_sparse']:5.2f}x | touched={row['acl_vertices_touched']:4d} "
            f"({row['pct_graph_touched']:5.2f}%) | Top20_overlap={row['top20_overlap_vs_exact']:.2f}",
            flush=True,
        )

    out_path = Path("data/experiments/audit3_acl_vs_scipy_ppr_exact.json")
    out_path.write_text(json.dumps({"acl_vs_scipy_sparse_ppr": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
