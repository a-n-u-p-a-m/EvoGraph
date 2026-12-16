# ruff: noqa: E501
"""Benchmark true IncrementalTarjanIndex vs full O(V + E) Tarjan on 10k-100k node graphs.

Constructs realistic multi-component research-cluster graphs (200-node research communities
with intra-community cycles + inter-community bridges) and measures exact mean/p95 wall-clock
time for incremental single-edge/node mutations vs full recomputation across 10k, 25k, 50k, 100k nodes.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    RelationType,
)
from evograph.graph.tarjan import IncrementalTarjanIndex, TarjanStructuralEngine


def _build_synthetic_research_graph(
    n_nodes: int,
    cluster_size: int = 200,
    seed: int = 42,
) -> tuple[list[GraphNode], list[EvolutionaryEdge]]:
    rng = random.Random(seed)
    domains = [Domain.MECHANISTIC_INTERPRETABILITY, Domain.GRAPH_ML, Domain.CAUSAL_AI]
    nodes = [
        GraphNode(
            id=f"v{i}",
            name=f"v{i}",
            entity_type=EntityType.CONCEPT,
            domain=domains[(i // cluster_size) % 3],
        )
        for i in range(n_nodes)
    ]
    edges: list[EvolutionaryEdge] = []
    eid = 0
    for start in range(0, n_nodes, cluster_size):
        end = min(start + cluster_size, n_nodes)
        # Spanning chain + sparse random chords inside each research component
        for i in range(start, end - 1):
            edges.append(
                EvolutionaryEdge(
                    id=f"e{eid}",
                    source_id=f"v{i}",
                    target_id=f"v{i + 1}",
                    relation_type=RelationType.EXTENDS_METHOD,
                )
            )
            eid += 1
        for _ in range(max(1, (end - start) // 4)):
            u = rng.randrange(start, end)
            v = rng.randrange(start, end)
            if u != v:
                edges.append(
                    EvolutionaryEdge(
                        id=f"e{eid}",
                        source_id=f"v{u}",
                        target_id=f"v{v}",
                        relation_type=RelationType.EXTENDS_METHOD,
                    )
                )
                eid += 1
    return nodes, edges


def main() -> None:
    sizes = [10_000, 25_000, 50_000, 100_000]
    engine = TarjanStructuralEngine()
    rows: list[dict[str, Any]] = []

    print("=== True IncrementalTarjanIndex vs Full Tarjan Scaling Benchmark ===", flush=True)
    for n in sizes:
        nodes, edges = _build_synthetic_research_graph(n, cluster_size=200, seed=42)
        t_init = time.perf_counter()
        inc = IncrementalTarjanIndex(nodes, edges)
        init_ms = (time.perf_counter() - t_init) * 1000.0

        # Measure full recomputation (3 repeats)
        full_times: list[float] = []
        full_res = None
        for _ in range(3):
            t0 = time.perf_counter()
            full_res = engine.analyze(nodes, edges)
            full_times.append((time.perf_counter() - t0) * 1000.0)
        assert full_res is not None
        snap0 = inc.snapshot()
        assert snap0.articulation_node_ids == full_res.articulation_node_ids
        assert snap0.bridge_edge_ids == full_res.bridge_edge_ids

        # Measure 25 incremental single-edge additions + deletions on touched clusters
        inc_times: list[float] = []
        rng = random.Random(100 + n)
        for step in range(25):
            cluster_idx = rng.randrange(0, n // 200)
            base = cluster_idx * 200
            u = f"v{base + rng.randrange(0, 100)}"
            v = f"v{base + rng.randrange(100, 200)}"
            new_e = EvolutionaryEdge(
                id=f"inc_e_{step}",
                source_id=u,
                target_id=v,
                relation_type=RelationType.BRIDGES_TO,
            )

            t0 = time.perf_counter()
            inc.update_delta(added_edges=[new_e])
            inc_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            inc.update_delta(removed_edge_ids={new_e.id})
            inc_times.append((time.perf_counter() - t0) * 1000.0)

        # Verify exact parity after 50 live mutations!
        snap_final = inc.snapshot()
        assert snap_final.articulation_node_ids == full_res.articulation_node_ids
        assert snap_final.bridge_edge_ids == full_res.bridge_edge_ids

        full_mean = statistics.mean(full_times)
        inc_mean = statistics.mean(inc_times)
        inc_p95 = sorted(inc_times)[int(0.95 * len(inc_times))]
        speedup = full_mean / max(inc_mean, 1e-6)
        row = {
            "num_nodes": n,
            "num_edges": len(edges),
            "cluster_size": 200,
            "initial_build_ms": round(init_ms, 2),
            "full_recompute_mean_ms": round(full_mean, 2),
            "incremental_mean_ms": round(inc_mean, 3),
            "incremental_p95_ms": round(inc_p95, 3),
            "speedup_x": round(speedup, 1),
            "parity_verified": True,
        }
        rows.append(row)
        print(
            f"  N={n:7d} (E={len(edges):7d}) | Full={full_mean:8.2f} ms "
            f"| Inc mean={inc_mean:6.3f} ms (p95={inc_p95:6.3f} ms) | Speedup={speedup:6.1f}x | Parity=OK",
            flush=True,
        )

    out = Path("data/experiments/tarjan_scaling_exact.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scaling": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
