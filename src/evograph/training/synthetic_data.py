"""Ray Data parallel synthetic multi-hop trajectory generator for Cold Path 2."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from evograph.graph.ontology import Domain, EvolutionaryEdge, GraphNode
from evograph.graph.repository import GraphRepository
from evograph.retrieval.retrievers import serialize_subgraph

ExpertDomainTag = Literal["mech_interp", "graph_ml", "causal_ai", "bridge_cypher"]


class SyntheticTrajectory(BaseModel):
    """Instruction-tuning trajectory pairing serialized subgraph context with grounded reasoning."""

    trajectory_id: str
    expert_tag: ExpertDomainTag
    hops: int = Field(..., ge=1, le=4)
    question: str
    subgraph_context: str
    target_cypher: str
    target_answer: str
    cited_node_ids: list[str]
    cited_edge_ids: list[str]


def _domain_to_expert_tag(domains: set[Domain]) -> ExpertDomainTag:
    if len(domains) >= 2:
        return "bridge_cypher"
    only = next(iter(domains), Domain.CROSS_DOMAIN)
    if only == Domain.MECHANISTIC_INTERPRETABILITY:
        return "mech_interp"
    if only == Domain.GRAPH_ML:
        return "graph_ml"
    if only == Domain.CAUSAL_AI:
        return "causal_ai"
    return "bridge_cypher"


def _sample_multihop_paths(
    nodes: dict[str, GraphNode],
    edges: list[EvolutionaryEdge],
    *,
    max_hops: int = 3,
    max_paths: int = 60,
) -> list[list[EvolutionaryEdge]]:
    adj: dict[str, list[EvolutionaryEdge]] = {}
    for edge in edges:
        adj.setdefault(edge.source_id, []).append(edge)

    paths: list[list[EvolutionaryEdge]] = []
    for start_id in sorted(nodes.keys()):
        queue: deque[tuple[str, list[EvolutionaryEdge], set[str]]] = deque(
            [(start_id, [], {start_id})]
        )
        while queue and len(paths) < max_paths:
            curr, path, seen = queue.popleft()
            if path:
                paths.append(path)
            if len(path) >= max_hops:
                continue
            for edge in sorted(adj.get(curr, []), key=lambda e: e.id):
                if edge.target_id not in seen:
                    queue.append((edge.target_id, [*path, edge], seen | {edge.target_id}))
    return paths


def _build_trajectory_from_path(
    idx: int,
    path: list[EvolutionaryEdge],
    node_map: dict[str, GraphNode],
) -> SyntheticTrajectory:
    involved_ids: list[str] = [path[0].source_id]
    for edge in path:
        if edge.target_id not in involved_ids:
            involved_ids.append(edge.target_id)

    sub_nodes = [node_map[nid] for nid in involved_ids if nid in node_map]
    domains = {n.domain for n in sub_nodes}
    expert_tag = _domain_to_expert_tag(domains)
    context = serialize_subgraph(sub_nodes, path)

    start_name = node_map[path[0].source_id].name
    end_name = node_map[path[-1].target_id].name
    hops = len(path)

    if len(domains) >= 2:
        question = (
            f"Trace the cross-domain intellectual evolution connecting {start_name} to "
            f"{end_name} across {hops} hop(s)."
        )
    else:
        question = (
            f"Explain how {start_name} evolves toward {end_name} through typed "
            f"research lineages ({hops} hop(s))."
        )

    chain_steps = [
        f"{node_map[e.source_id].name} --{e.relation_type.value}--> "
        f"{node_map[e.target_id].name} ({e.evidence})"
        for e in path
    ]
    target_answer = " -> ".join(chain_steps)
    target_cypher = (
        f"MATCH path = (s:Entity {{id: '{path[0].source_id}'}})-[*1..{hops}]->"
        f"(t:Entity {{id: '{path[-1].target_id}'}})\nRETURN path\nLIMIT 20"
    )

    return SyntheticTrajectory(
        trajectory_id=f"traj_{idx:04d}_{expert_tag}",
        expert_tag=expert_tag,
        hops=hops,
        question=question,
        subgraph_context=context,
        target_cypher=target_cypher,
        target_answer=target_answer,
        cited_node_ids=involved_ids,
        cited_edge_ids=[e.id for e in path],
    )


def generate_synthetic_trajectories(
    repo: GraphRepository,
    *,
    max_hops: int = 3,
    max_trajectories: int = 60,
    use_ray_data: bool = True,
) -> list[SyntheticTrajectory]:
    """Generate multi-hop training trajectories via Ray Data when installed, else locally."""
    nodes = repo.list_nodes()
    edges = repo.list_edges()
    node_map = {n.id: n for n in nodes}
    paths = _sample_multihop_paths(node_map, edges, max_hops=max_hops, max_paths=max_trajectories)

    if use_ray_data:
        try:
            import ray

            if not ray.is_initialized():
                ray.init(ignore_reinit_error=True, include_dashboard=False)
            items = [
                {"idx": i, "edge_dicts": [e.model_dump(mode="json") for e in p]}
                for i, p in enumerate(paths)
            ]
            node_dicts = {nid: n.model_dump(mode="json") for nid, n in node_map.items()}

            def _map_row(row: dict[str, Any]) -> dict[str, Any]:
                reconstructed_nodes = {
                    nid: GraphNode.model_validate(nd) for nid, nd in node_dicts.items()
                }
                reconstructed_edges = [
                    EvolutionaryEdge.model_validate(ed) for ed in row["edge_dicts"]
                ]
                traj = _build_trajectory_from_path(
                    int(row["idx"]),
                    reconstructed_edges,
                    reconstructed_nodes,
                )
                return {"trajectory": traj.model_dump(mode="json")}

            ds = ray.data.from_items(items).map(_map_row)
            return [SyntheticTrajectory.model_validate(r["trajectory"]) for r in ds.take_all()]
        except ImportError:
            pass

    return [_build_trajectory_from_path(i, path, node_map) for i, path in enumerate(paths)]


def export_trajectories_jsonl(trajectories: list[SyntheticTrajectory], path: str | Path) -> int:
    """Export trajectories in chat-SFT JSONL format ready for FSDP2 / MoLE training."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for traj in trajectories:
            record = {
                "trajectory_id": traj.trajectory_id,
                "expert_tag": traj.expert_tag,
                "messages": [
                    {
                        "role": "user",
                        "content": f"{traj.subgraph_context}\n\nQuestion: {traj.question}",
                    },
                    {"role": "assistant", "content": traj.target_answer},
                ],
                "target_cypher": traj.target_cypher,
            }
            handle.write(json.dumps(record) + "\n")
    return len(trajectories)
