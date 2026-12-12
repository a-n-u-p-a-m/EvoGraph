"""Iterative Tarjan structural engine for articulation nodes and bridge edges.

Computes exact articulation points (foundational ideas), topological bridge edges
(single-point interdisciplinary transfers), and cross-domain edges on the undirected
multigraph projection of EvoGraph, with incremental affected-component recomputation.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

from evograph.graph.ontology import (
    Domain,
    EvolutionaryEdge,
    GraphNode,
    StructuralAnalysisResult,
)


@dataclass(slots=True)
class _DFSFrame:
    node: str
    parent_edge_id: str | None
    next_idx: int = 0


class TarjanStructuralEngine:
    """Computes articulation nodes, topological bridges, and cross-domain bridges in O(V + E)."""

    @staticmethod
    def _build_adjacency(
        node_ids: set[str],
        edges: list[EvolutionaryEdge],
    ) -> dict[str, list[tuple[str, str]]]:
        """Build undirected multigraph adjacency list: node_id -> list[(neighbor_id, edge_id)]."""
        adj: dict[str, list[tuple[str, str]]] = {nid: [] for nid in node_ids}
        for edge in edges:
            if edge.source_id in node_ids and edge.target_id in node_ids:
                adj[edge.source_id].append((edge.target_id, edge.id))
                adj[edge.target_id].append((edge.source_id, edge.id))
        return adj

    @staticmethod
    def _tarjan_on_subset(
        subset_node_ids: set[str],
        adj: dict[str, list[tuple[str, str]]],
    ) -> tuple[set[str], set[str], list[set[str]]]:
        """Run iterative Tarjan's DFS on `subset_node_ids`.

        Tracks `parent_edge_id` (rather than only parent node) so parallel edges between
        two nodes are handled with exact multigraph bridge semantics.
        """
        disc: dict[str, int] = {}
        low: dict[str, int] = {}
        articulations: set[str] = set()
        bridges: set[str] = set()
        components: list[set[str]] = []
        timer = 0

        for start in sorted(subset_node_ids):
            if start in disc:
                continue

            component: set[str] = set()
            root_children = 0
            disc[start] = low[start] = timer
            timer += 1
            component.add(start)

            # Explicit DFS stack frames avoiding Python recursion depth limits.
            stack: list[_DFSFrame] = [_DFSFrame(node=start, parent_edge_id=None)]

            while stack:
                frame = stack[-1]
                u = frame.node
                parent_edge_id = frame.parent_edge_id
                idx = frame.next_idx
                neighbors = adj[u]

                if idx < len(neighbors):
                    frame.next_idx = idx + 1
                    v, edge_id = neighbors[idx]

                    if edge_id == parent_edge_id:
                        continue

                    if v not in disc:
                        if u == start:
                            root_children += 1
                        disc[v] = low[v] = timer
                        timer += 1
                        component.add(v)
                        stack.append(_DFSFrame(node=v, parent_edge_id=edge_id))
                    else:
                        # Back-edge or parallel edge to an already discovered node.
                        if disc[v] < low[u]:
                            low[u] = disc[v]
                else:
                    # Post-order pop of u back to its parent frame.
                    stack.pop()
                    if stack:
                        parent = stack[-1].node
                        incoming_edge_id = frame.parent_edge_id
                        if low[u] < low[parent]:
                            low[parent] = low[u]
                        if low[u] > disc[parent] and incoming_edge_id is not None:
                            bridges.add(incoming_edge_id)
                        if parent != start and low[u] >= disc[parent]:
                            articulations.add(parent)

            if root_children > 1:
                articulations.add(start)
            components.append(component)

        return articulations, bridges, components

    @staticmethod
    def _compute_cross_domain_edges(
        node_domains: dict[str, Domain],
        edges: list[EvolutionaryEdge],
    ) -> set[str]:
        cross_domain: set[str] = set()
        for edge in edges:
            src_dom = node_domains.get(edge.source_id)
            tgt_dom = node_domains.get(edge.target_id)
            if src_dom is not None and tgt_dom is not None and src_dom != tgt_dom:
                cross_domain.add(edge.id)
        return cross_domain

    @staticmethod
    def _assign_canonical_component_ids(components: list[set[str]]) -> dict[str, int]:
        """Assign deterministic component IDs ordered by lexicographically smallest member."""
        ordered = sorted(components, key=lambda comp: min(comp))
        comp_map: dict[str, int] = {}
        for comp_id, comp in enumerate(ordered):
            for nid in comp:
                comp_map[nid] = comp_id
        return comp_map

    def analyze(
        self,
        nodes: list[GraphNode],
        edges: list[EvolutionaryEdge],
    ) -> StructuralAnalysisResult:
        """Perform full O(V + E) Tarjan structural analysis over all nodes and edges."""
        node_domains = {n.id: n.domain for n in nodes}
        node_ids = set(node_domains.keys())
        valid_edges = [e for e in edges if e.source_id in node_ids and e.target_id in node_ids]

        adj = self._build_adjacency(node_ids, valid_edges)
        articulations, bridges, components = self._tarjan_on_subset(node_ids, adj)
        cross_domain = self._compute_cross_domain_edges(node_domains, valid_edges)
        component_by_node = self._assign_canonical_component_ids(components)

        return StructuralAnalysisResult(
            articulation_node_ids=articulations,
            bridge_edge_ids=bridges,
            cross_domain_edge_ids=cross_domain,
            component_by_node=component_by_node,
            component_count=len(components),
        )

    def recompute_incremental(
        self,
        previous: StructuralAnalysisResult,
        nodes: list[GraphNode],
        edges: list[EvolutionaryEdge],
        touched_node_ids: set[str],
    ) -> StructuralAnalysisResult:
        """Recompute Tarjan structures ONLY for connected components affected by graph mutations.

        Guarantees exact mathematical parity with `analyze(nodes, edges)` for arbitrary
        insertions, deletions, merges, and splits when `touched_node_ids` contains all
        endpoints of added/removed edges and any added/removed nodes.
        """
        node_domains = {n.id: n.domain for n in nodes}
        current_node_ids = set(node_domains.keys())
        valid_edges = [
            e for e in edges if e.source_id in current_node_ids and e.target_id in current_node_ids
        ]

        # Seed affected nodes from:
        # 1. Any currently existing node in touched_node_ids.
        # 2. Any node that previously shared a connected component with a touched node
        #    (handles component splits caused by node/edge deletions).
        affected_old_comp_ids = {
            previous.component_by_node[nid]
            for nid in touched_node_ids
            if nid in previous.component_by_node
        }
        seeds: set[str] = {nid for nid in touched_node_ids if nid in current_node_ids}
        for nid, old_cid in previous.component_by_node.items():
            if old_cid in affected_old_comp_ids and nid in current_node_ids:
                seeds.add(nid)
        # Also include any brand-new nodes absent from previous analysis.
        seeds.update(current_node_ids - set(previous.component_by_node.keys()))

        adj = self._build_adjacency(current_node_ids, valid_edges)

        # BFS in the current graph from seeds to capture merged components.
        affected_nodes: set[str] = set()
        queue: deque[str] = deque(seeds)
        while queue:
            curr = queue.popleft()
            if curr in affected_nodes:
                continue
            affected_nodes.add(curr)
            for nxt, _ in adj[curr]:
                if nxt not in affected_nodes:
                    queue.append(nxt)

        unaffected_nodes = current_node_ids - affected_nodes

        # Run Tarjan exclusively on affected components.
        new_articulations, new_bridges, affected_components = self._tarjan_on_subset(
            affected_nodes, adj
        )

        # Preserve unaffected results directly from previous analysis.
        preserved_articulations = {
            nid for nid in previous.articulation_node_ids if nid in unaffected_nodes
        }
        valid_edge_by_id = {e.id: e for e in valid_edges}
        preserved_bridges = {
            eid
            for eid in previous.bridge_edge_ids
            if eid in valid_edge_by_id
            and valid_edge_by_id[eid].source_id in unaffected_nodes
            and valid_edge_by_id[eid].target_id in unaffected_nodes
        }

        # Reconstruct unaffected components from previous mapping.
        unaffected_comp_groups: dict[int, set[str]] = defaultdict(set)
        for nid in unaffected_nodes:
            unaffected_comp_groups[previous.component_by_node[nid]].add(nid)

        all_components = list(unaffected_comp_groups.values()) + affected_components
        component_by_node = self._assign_canonical_component_ids(all_components)
        cross_domain = self._compute_cross_domain_edges(node_domains, valid_edges)

        return StructuralAnalysisResult(
            articulation_node_ids=preserved_articulations | new_articulations,
            bridge_edge_ids=preserved_bridges | new_bridges,
            cross_domain_edge_ids=cross_domain,
            component_by_node=component_by_node,
            component_count=len(all_components),
        )
