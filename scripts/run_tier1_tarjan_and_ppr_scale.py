# ruff: noqa: E501
"""Tier 1 + Tier 5.3: Realistic Connected Tarjan Scaling & ACL Local Push PPR Benchmark.

1. Evaluates `IncrementalTarjanIndex` on:
   (a) Connected Barabasi-Albert scale-free graphs (N = 10k, 50k, 100k; single giant component)
       — candidly quantifying the worst-case O(|V_giant| + |E_giant|) saturation regime!
   (b) Realistic multi-cluster citation graph (N = 50k nodes partitioned into power-law communities
       of varying size |V_comp| in {50, 250, 1000, 5000, 15000}) INCLUDING component-merging bridge
       edits, reporting update latency explicitly vs. affected component size |V_comp|.
2. Evaluates Andersen-Chung-Lang (ACL) push-based local PPR (`compute_local_ppr_acl`) vs.
   global power-iteration PPR on connected Barabasi-Albert graphs (N = 10k, 25k, 50k, 100k),
   reporting runtime (ms), vertices touched, speedup, and top-20 overlap vs. global PPR.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from evograph.graph.ontology import Domain, EntityType, EvolutionaryEdge, GraphNode, RelationType
from evograph.graph.tarjan import IncrementalTarjanIndex, TarjanStructuralEngine
from evograph.retrieval.communities import compute_local_ppr_acl


def _mk_node(nid: str) -> GraphNode:
    return GraphNode(
        id=nid,
        name=nid,
        entity_type=EntityType.CONCEPT,
        domain=Domain.GRAPH_ML,
        description="s",
    )


def _mk_edge(src: str, dst: str) -> EvolutionaryEdge:
    return EvolutionaryEdge(
        source_id=src,
        target_id=dst,
        relation_type=RelationType.EXTENDS_METHOD,
        evidence="e",
    )


def _build_barabasi_albert(n: int, m: int = 2, seed: int = 42) -> tuple[list[GraphNode], list[EvolutionaryEdge]]:
    """Build a connected Barabasi-Albert preferential-attachment scale-free graph."""
    rng = random.Random(seed)
    nodes = [_mk_node(f"n{i}") for i in range(n)]
    edges: list[EvolutionaryEdge] = []
    # Initial m+1 clique
    repeated_targets: list[int] = []
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            edges.append(_mk_edge(f"n{i}", f"n{j}"))
            repeated_targets.extend([i, j])

    for i in range(m + 1, n):
        targets: set[int] = set()
        while len(targets) < m:
            targets.add(repeated_targets[rng.randrange(len(repeated_targets))])
        for t in targets:
            edges.append(_mk_edge(f"n{i}", f"n{t}"))
            repeated_targets.extend([i, t])
    return nodes, edges


def _global_ppr_on_adj(
    seed_ids: list[str],
    adj: dict[str, list[tuple[str, float]]],
    *,
    alpha: float = 0.20,
    iterations: int = 20,
) -> dict[str, float]:
    nids = list(adj.keys())
    seed_set = set(seed_ids)
    sm = 1.0 / max(len(seed_set), 1)
    scores = {u: (sm if u in seed_set else 0.0) for u in nids}
    deg = {u: sum(w for _, w in nbrs) for u, nbrs in adj.items()}
    for _ in range(iterations):
        nxt = {u: (alpha * sm if u in seed_set else 0.0) for u in nids}
        for u, su in scores.items():
            if su == 0.0:
                continue
            du = deg[u]
            if du <= 0.0:
                continue
            factor = (1.0 - alpha) * su / du
            for v, w in adj[u]:
                nxt[v] += factor * w
        scores = nxt
    return scores


def benchmark_tarjan_realistic() -> dict[str, Any]:
    print("=== [1A] Tarjan Scaling: Connected Barabasi-Albert (Giant Component) ===", flush=True)
    ba_rows: list[dict[str, Any]] = []
    for n in (10_000, 50_000, 100_000):
        nodes, edges = _build_barabasi_albert(n, m=2, seed=42)
        engine = TarjanStructuralEngine()
        t_full0 = time.perf_counter()
        full_before = engine.analyze(nodes, edges)
        full_ms = (time.perf_counter() - t_full0) * 1000.0

        idx = IncrementalTarjanIndex(nodes, edges)
        # Measure 5 edge insertions inside the single giant component
        rng = random.Random(100 + n)
        inc_times: list[float] = []
        for _ in range(5):
            u = f"n{rng.randrange(n)}"
            v = f"n{rng.randrange(n)}"
            while v == u:
                v = f"n{rng.randrange(n)}"
            new_e = _mk_edge(u, v)
            edges.append(new_e)
            t0 = time.perf_counter()
            idx.update_delta(added_edges=[new_e])
            inc_times.append((time.perf_counter() - t0) * 1000.0)

        # Verify exact parity after mutations
        full_after = engine.analyze(nodes, edges)
        snap = idx.snapshot()
        parity = (
            snap.bridge_edge_ids == full_after.bridge_edge_ids
            and snap.articulation_node_ids == full_after.articulation_node_ids
        )
        mean_inc = statistics.mean(inc_times)
        row = {
            "topology": "connected_barabasi_albert",
            "total_nodes": n,
            "total_edges": len(edges),
            "affected_component_size": n,
            "full_recompute_ms": round(full_ms, 2),
            "incremental_mean_ms": round(mean_inc, 2),
            "speedup": round(full_ms / max(mean_inc, 1e-6), 2),
            "exact_parity": parity,
            "initial_bridges": len(full_before.bridge_edge_ids),
            "initial_articulations": len(full_before.articulation_node_ids),
        }
        ba_rows.append(row)
        print(
            f"  BA Connected N={n:7d} (|V_comp|={n:7d}) | full={row['full_recompute_ms']:7.2f}ms "
            f"| inc={row['incremental_mean_ms']:7.2f}ms | speedup={row['speedup']:5.2f}x | parity={parity}",
            flush=True,
        )

    print("\n=== [1B] Tarjan Scaling vs. Affected Component Size (50k Multi-Community + Merge Edits) ===", flush=True)
    # Build a 50k-node graph composed of communities of controlled sizes so we measure latency vs |V_comp|
    total_n = 50_000
    target_sizes = [50, 250, 1_000, 5_000, 15_000]
    nodes_mc: list[GraphNode] = []
    edges_mc: list[EvolutionaryEdge] = []
    comp_node_ranges: dict[int, list[str]] = {}
    cursor = 0
    rng = random.Random(77)

    # Create two communities per target size (so we can test BOTH intra-component edits AND component-merging edits!)
    pair_ranges: dict[int, tuple[list[str], list[str]]] = {}
    for sz in target_sizes:
        pair: list[list[str]] = []
        for _ in range(2):
            c_nodes = [f"mc_{cursor + j}" for j in range(sz)]
            cursor += sz
            nodes_mc.extend(_mk_node(nid) for nid in c_nodes)
            # Build connected preferential-attachment cluster inside c_nodes
            for j in range(1, sz):
                parent = c_nodes[rng.randrange(j)]
                edges_mc.append(_mk_edge(c_nodes[j], parent))
                if j >= 3 and rng.random() < 0.35:
                    other = c_nodes[rng.randrange(j)]
                    if other != parent:
                        edges_mc.append(_mk_edge(c_nodes[j], other))
            pair.append(c_nodes)
        pair_ranges[sz] = (pair[0], pair[1])
        comp_node_ranges[sz] = pair[0]

    # Fill remaining nodes up to 50,000 in 200-node background communities
    while cursor < total_n:
        sz = min(200, total_n - cursor)
        c_nodes = [f"mc_{cursor + j}" for j in range(sz)]
        cursor += sz
        nodes_mc.extend(_mk_node(nid) for nid in c_nodes)
        for j in range(1, sz):
            edges_mc.append(_mk_edge(c_nodes[j], c_nodes[rng.randrange(j)]))

    engine_mc = TarjanStructuralEngine()
    t_full0 = time.perf_counter()
    engine_mc.analyze(nodes_mc, edges_mc)
    full_50k_ms = (time.perf_counter() - t_full0) * 1000.0
    idx_mc = IncrementalTarjanIndex(nodes_mc, edges_mc)

    comp_rows: list[dict[str, Any]] = []
    for sz in target_sizes:
        c1, c2 = pair_ranges[sz]
        # Intra-component edit (5 trials)
        intra_times: list[float] = []
        for _ in range(5):
            u = c1[rng.randrange(len(c1))]
            v = c1[rng.randrange(len(c1))]
            while v == u:
                v = c1[rng.randrange(len(c1))]
            e = _mk_edge(u, v)
            edges_mc.append(e)
            t0 = time.perf_counter()
            idx_mc.update_delta(added_edges=[e])
            intra_times.append((time.perf_counter() - t0) * 1000.0)

        # Component-merging edit (bridges c1 and c2 -> merged size 2*sz!)
        merge_e = _mk_edge(c1[0], c2[0])
        edges_mc.append(merge_e)
        t_m0 = time.perf_counter()
        idx_mc.update_delta(added_edges=[merge_e])
        merge_ms = (time.perf_counter() - t_m0) * 1000.0

        row = {
            "total_graph_nodes": total_n,
            "full_recompute_ms": round(full_50k_ms, 2),
            "intra_component_size": sz,
            "intra_mean_ms": round(statistics.mean(intra_times), 3),
            "intra_speedup_vs_full": round(full_50k_ms / max(statistics.mean(intra_times), 1e-6), 1),
            "merge_result_component_size": 2 * sz,
            "merge_edit_ms": round(merge_ms, 3),
            "merge_speedup_vs_full": round(full_50k_ms / max(merge_ms, 1e-6), 1),
        }
        comp_rows.append(row)
        print(
            f"  50k Graph | |V_comp|={sz:6d} intra={row['intra_mean_ms']:7.3f}ms ({row['intra_speedup_vs_full']:6.1f}x) "
            f"| merge->{2*sz:6d} in {row['merge_edit_ms']:7.3f}ms ({row['merge_speedup_vs_full']:6.1f}x)",
            flush=True,
        )

    # Final exact parity verification after all intra + merge edits
    final_full = engine_mc.analyze(nodes_mc, edges_mc)
    final_snap = idx_mc.snapshot()
    mc_parity = (
        final_snap.bridge_edge_ids == final_full.bridge_edge_ids
        and final_snap.articulation_node_ids == final_full.articulation_node_ids
    )
    print(f"  Multi-community + merge final exact parity: {mc_parity}", flush=True)
    return {
        "connected_barabasi_albert": ba_rows,
        "component_size_and_merge_scaling": comp_rows,
        "multi_community_final_parity": mc_parity,
    }


def benchmark_acl_local_ppr() -> list[dict[str, Any]]:
    print("\n=== [5.3] ACL Push-Based Local PPR vs. Global Power-Iteration PPR (Connected BA Graphs) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for n in (10_000, 25_000, 50_000, 100_000):
        nodes, edges = _build_barabasi_albert(n, m=2, seed=99)
        adj: dict[str, list[tuple[str, float]]] = {nd.id: [] for nd in nodes}
        for e in edges:
            adj[e.source_id].append((e.target_id, 1.0))
            adj[e.target_id].append((e.source_id, 1.0))

        seeds = ["n500", "n1500", "n2500"]
        t_g0 = time.perf_counter()
        global_scores = _global_ppr_on_adj(seeds, adj, alpha=0.20, iterations=20)
        global_ms = (time.perf_counter() - t_g0) * 1000.0

        acl_times: list[float] = []
        acl_scores: dict[str, float] = {}
        for _ in range(5):
            t_l0 = time.perf_counter()
            acl_scores = compute_local_ppr_acl(seeds, adj, alpha=0.20, epsilon=1e-4)
            acl_times.append((time.perf_counter() - t_l0) * 1000.0)
        acl_ms = statistics.mean(acl_times)

        top20_global = [u for u, _ in sorted(global_scores.items(), key=lambda kv: kv[1], reverse=True)[:20]]
        top20_acl = [u for u, _ in sorted(acl_scores.items(), key=lambda kv: kv[1], reverse=True)[:20]]
        overlap20 = len(set(top20_global) & set(top20_acl)) / 20.0

        row = {
            "total_nodes": n,
            "total_edges": len(edges),
            "global_ppr_ms": round(global_ms, 2),
            "acl_local_ppr_ms": round(acl_ms, 3),
            "speedup": round(global_ms / max(acl_ms, 1e-6), 1),
            "acl_vertices_touched": len(acl_scores),
            "pct_graph_touched": round(100.0 * len(acl_scores) / n, 2),
            "top20_overlap_vs_global": round(overlap20, 3),
        }
        rows.append(row)
        print(
            f"  BA N={n:7d} | Global={row['global_ppr_ms']:7.2f}ms | ACL={row['acl_local_ppr_ms']:6.3f}ms "
            f"| speedup={row['speedup']:6.1f}x | touched={row['acl_vertices_touched']:4d} ({row['pct_graph_touched']:5.2f}%) "
            f"| Top20 overlap={row['top20_overlap_vs_global']:.2f}",
            flush=True,
        )
    return rows


def main() -> None:
    out = {
        "tarjan_realistic_scaling": benchmark_tarjan_realistic(),
        "acl_local_ppr_scaling": benchmark_acl_local_ppr(),
    }
    p = Path("data/experiments/tier1_tarjan_and_acl_ppr_exact.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {p}", flush=True)


if __name__ == "__main__":
    main()
