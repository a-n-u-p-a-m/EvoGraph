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


class IncrementalTarjanIndex:
    """True stateful incremental Tarjan engine maintaining live adjacency & component indexes.

    Unlike stateless `recompute_incremental()`, this index mutates adjacency lists and
    component memberships in place so each delta runs in O(|V_affected| + |E_affected|)
    rather than O(V + E), yielding large speedups on 10k-100k+ node multi-component graphs.
    """

    def __init__(
        self,
        nodes: list[GraphNode] | None = None,
        edges: list[EvolutionaryEdge] | None = None,
    ) -> None:
        self._node_domains: dict[str, Domain] = {}
        self._adj: dict[str, dict[str, str]] = {}  # node_id -> {edge_id: neighbor_id}
        self._edge_endpoints: dict[str, tuple[str, str]] = {}
        self._component_by_node: dict[str, int] = {}
        self._component_members: dict[int, set[str]] = {}
        self._next_comp_id: int = 0
        self._articulations: set[str] = set()
        self._bridges: set[str] = set()
        self._cross_domain: set[str] = set()
        self._engine = TarjanStructuralEngine()

        if nodes or edges:
            self.apply_delta(added_nodes=nodes or [], added_edges=edges or [])

    def snapshot(self, *, canonical_component_ids: bool = False) -> StructuralAnalysisResult:
        """Return the current structural analysis result."""
        if canonical_component_ids:
            ordered = sorted(
                (m for m in self._component_members.values() if m),
                key=lambda comp: min(comp),
            )
            comp_map: dict[str, int] = {}
            for cid, members in enumerate(ordered):
                for nid in members:
                    comp_map[nid] = cid
            comp_count = len(ordered)
        else:
            comp_map = dict(self._component_by_node)
            comp_count = len(self._component_members)
        return StructuralAnalysisResult(
            articulation_node_ids=set(self._articulations),
            bridge_edge_ids=set(self._bridges),
            cross_domain_edge_ids=set(self._cross_domain),
            component_by_node=comp_map,
            component_count=comp_count,
        )

    def apply_delta(
        self,
        *,
        added_nodes: list[GraphNode] | None = None,
        removed_node_ids: set[str] | None = None,
        added_edges: list[EvolutionaryEdge] | None = None,
        removed_edge_ids: set[str] | None = None,
    ) -> StructuralAnalysisResult:
        """Mutate graph state in place, rerun Tarjan on touched components, and return snapshot."""
        self.update_delta(
            added_nodes=added_nodes,
            removed_node_ids=removed_node_ids,
            added_edges=added_edges,
            removed_edge_ids=removed_edge_ids,
        )
        return self.snapshot()

    def update_delta(
        self,
        *,
        added_nodes: list[GraphNode] | None = None,
        removed_node_ids: set[str] | None = None,
        added_edges: list[EvolutionaryEdge] | None = None,
        removed_edge_ids: set[str] | None = None,
    ) -> int:
        """Mutate graph state in strict O(|V_affected| + |E_affected|) without full snapshot copy.

        Returns the number of nodes in the re-analyzed affected connected components.
        """
        touched_nodes: set[str] = set()
        affected_old_cids: set[int] = set()

        def _mark_old_comp(nid: str) -> None:
            cid = self._component_by_node.get(nid)
            if cid is not None:
                affected_old_cids.add(cid)

        # 1. Remove edges in O(|removed_edges|)
        for eid in removed_edge_ids or ():
            endpoints = self._edge_endpoints.pop(eid, None)
            if endpoints is None:
                continue
            u, v = endpoints
            _mark_old_comp(u)
            _mark_old_comp(v)
            if u in self._adj:
                self._adj[u].pop(eid, None)
            if v in self._adj:
                self._adj[v].pop(eid, None)
            self._bridges.discard(eid)
            self._cross_domain.discard(eid)
            touched_nodes.add(u)
            touched_nodes.add(v)

        # 2. Remove nodes (and any incident edges) in O(sum deg(removed))
        for nid in removed_node_ids or ():
            _mark_old_comp(nid)
            self._node_domains.pop(nid, None)
            self._articulations.discard(nid)
            incident = self._adj.pop(nid, {})
            for eid, nbr in incident.items():
                self._edge_endpoints.pop(eid, None)
                if nbr in self._adj:
                    self._adj[nbr].pop(eid, None)
                self._bridges.discard(eid)
                self._cross_domain.discard(eid)
                _mark_old_comp(nbr)
                touched_nodes.add(nbr)

        # 3. Add/update nodes in O(|added_nodes|)
        for node in added_nodes or ():
            old_dom = self._node_domains.get(node.id)
            self._node_domains[node.id] = node.domain
            if node.id not in self._adj:
                self._adj[node.id] = {}
            _mark_old_comp(node.id)
            touched_nodes.add(node.id)
            if old_dom is not None and old_dom != node.domain:
                for eid, nbr in self._adj[node.id].items():
                    nbr_dom = self._node_domains.get(nbr)
                    if nbr_dom is not None and nbr_dom != node.domain:
                        self._cross_domain.add(eid)
                    else:
                        self._cross_domain.discard(eid)

        # 4. Add edges in O(|added_edges|)
        for edge in added_edges or ():
            u, v = edge.source_id, edge.target_id
            if u not in self._adj or v not in self._adj:
                continue
            # If updating an existing edge ID, clean old endpoints first
            prev_ep = self._edge_endpoints.get(edge.id)
            if prev_ep is not None and prev_ep != (u, v):
                pu, pv = prev_ep
                _mark_old_comp(pu)
                _mark_old_comp(pv)
                if pu in self._adj:
                    self._adj[pu].pop(edge.id, None)
                if pv in self._adj:
                    self._adj[pv].pop(edge.id, None)
                touched_nodes.add(pu)
                touched_nodes.add(pv)
            self._edge_endpoints[edge.id] = (u, v)
            self._adj[u][edge.id] = v
            self._adj[v][edge.id] = u
            _mark_old_comp(u)
            _mark_old_comp(v)
            touched_nodes.add(u)
            touched_nodes.add(v)
            if self._node_domains[u] != self._node_domains[v]:
                self._cross_domain.add(edge.id)
            else:
                self._cross_domain.discard(edge.id)

        # 5. Collect ONLY nodes belonging to affected old components + new/touched nodes
        seeds: set[str] = set()
        for cid in affected_old_cids:
            old_members = self._component_members.pop(cid, set())
            for nid in old_members:
                self._component_by_node.pop(nid, None)
                if nid in self._adj:
                    seeds.add(nid)
        for nid in touched_nodes:
            if nid in self._adj:
                seeds.add(nid)

        if not seeds:
            return 0

        # 6. BFS from seeds over live adjacency to capture merged components (strictly local!)
        affected_nodes: set[str] = set()
        queue: deque[str] = deque(seeds)
        while queue:
            curr = queue.popleft()
            if curr in affected_nodes:
                continue
            affected_nodes.add(curr)
            old_cid = self._component_by_node.pop(curr, None)
            if old_cid is not None:
                extra = self._component_members.pop(old_cid, set())
                for m in extra:
                    if m in self._adj and m not in affected_nodes:
                        queue.append(m)
            for nbr in self._adj[curr].values():
                if nbr not in affected_nodes:
                    queue.append(nbr)

        # Clear old articulations & bridges ONLY inside affected_nodes
        self._articulations.difference_update(affected_nodes)
        for nid in affected_nodes:
            for eid in self._adj[nid]:
                self._bridges.discard(eid)

        # Build local adjacency view ONLY for affected_nodes and run iterative Tarjan
        local_adj: dict[str, list[tuple[str, str]]] = {
            nid: [(nbr, eid) for eid, nbr in self._adj[nid].items()] for nid in affected_nodes
        }
        new_artics, new_bridges, new_comps = self._engine._tarjan_on_subset(
            affected_nodes, local_adj
        )
        self._articulations.update(new_artics)
        self._bridges.update(new_bridges)
        for comp in new_comps:
            cid = self._next_comp_id
            self._next_comp_id += 1
            self._component_members[cid] = comp
            for nid in comp:
                self._component_by_node[nid] = cid

        return len(affected_nodes)
