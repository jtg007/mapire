"""Deterministic, transient graph representation of the gameplay layout."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from enum import Enum
from math import hypot

from ..layout import EndpointKind, Faction, Route
from ..project_state import ProjectState
from ..validation import ensure_valid


class GraphNodeKind(str, Enum):
    BASE = "BASE"
    RESOURCE = "RESOURCE"
    JUNCTION = "JUNCTION"
    ROUTE_POINT = "ROUTE_POINT"


@dataclass(frozen=True)
class GraphNode:
    """A deterministic graph node; it is never persisted as project state."""

    kind: GraphNodeKind
    node_id: str

    def sort_key(self) -> tuple[str, str]:
        return self.kind.value, self.node_id


@dataclass(frozen=True)
class GraphEdge:
    """An undirected route segment with its exact polyline length."""

    edge_id: str
    route_id: str
    segment_index: int
    start: GraphNode
    end: GraphNode
    length_hu: float


@dataclass(frozen=True)
class LayoutGraph:
    """Immutable analysis graph derived from one valid ``ProjectState``."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    def _adjacency(self) -> dict[GraphNode, tuple[tuple[GraphNode, GraphEdge], ...]]:
        adjacency: dict[GraphNode, list[tuple[GraphNode, GraphEdge]]] = {
            node: [] for node in self.nodes
        }
        for edge in self.edges:
            adjacency[edge.start].append((edge.end, edge))
            adjacency[edge.end].append((edge.start, edge))
        return {
            node: tuple(
                sorted(
                    neighbours,
                    key=lambda item: (item[1].edge_id, item[0].sort_key()),
                )
            )
            for node, neighbours in adjacency.items()
        }

    def connected_components(self) -> tuple[tuple[GraphNode, ...], ...]:
        adjacency = self._adjacency()
        remaining = set(self.nodes)
        components: list[tuple[GraphNode, ...]] = []
        for root in sorted(self.nodes, key=GraphNode.sort_key):
            if root not in remaining:
                continue
            queue = deque([root])
            remaining.remove(root)
            component: list[GraphNode] = []
            while queue:
                node = queue.popleft()
                component.append(node)
                for neighbour, _edge in adjacency[node]:
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        queue.append(neighbour)
            components.append(tuple(sorted(component, key=GraphNode.sort_key)))
        return tuple(components)

    def shortest_distances(self, source: GraphNode) -> dict[GraphNode, float]:
        """Return shortest HU distances over the explicit route segments."""

        if source not in self.nodes:
            return {}
        adjacency = self._adjacency()
        distances: dict[GraphNode, float] = {source: 0.0}
        queue: list[tuple[float, str, str, GraphNode]] = [(0.0, *source.sort_key(), source)]
        while queue:
            distance, _kind, _node_id, node = heapq.heappop(queue)
            if distance != distances.get(node):
                continue
            for neighbour, edge in adjacency[node]:
                candidate = distance + edge.length_hu
                if candidate < distances.get(neighbour, float("inf")):
                    distances[neighbour] = candidate
                    heapq.heappush(queue, (candidate, *neighbour.sort_key(), neighbour))
        return distances

    def edge_disjoint_path_count(self, source: GraphNode, target: GraphNode) -> int:
        """Return the maximum number of edge-disjoint paths between two nodes.

        Each undirected segment has unit capacity.  The small Edmonds-Karp
        implementation is sufficient for the typical layout graph sizes and
        keeps the core dependency-free.
        """

        if source not in self.nodes or target not in self.nodes or source == target:
            return 0
        capacity: dict[GraphNode, dict[GraphNode, int]] = {
            node: {} for node in self.nodes
        }
        for edge in self.edges:
            capacity[edge.start][edge.end] = capacity[edge.start].get(edge.end, 0) + 1
            capacity[edge.end][edge.start] = capacity[edge.end].get(edge.start, 0) + 1
        residual = {node: dict(neighbours) for node, neighbours in capacity.items()}
        flow = 0
        while True:
            parent: dict[GraphNode, GraphNode | None] = {source: None}
            queue = deque([source])
            while queue and target not in parent:
                node = queue.popleft()
                for neighbour in sorted(residual[node], key=GraphNode.sort_key):
                    if residual[node][neighbour] > 0 and neighbour not in parent:
                        parent[neighbour] = node
                        queue.append(neighbour)
                        if neighbour == target:
                            break
            if target not in parent:
                return flow
            path_flow = float("inf")
            node = target
            while parent[node] is not None:
                previous = parent[node]
                path_flow = min(path_flow, residual[previous][node])
                node = previous
            node = target
            while parent[node] is not None:
                previous = parent[node]
                residual[previous][node] -= int(path_flow)
                residual[node][previous] = residual[node].get(previous, 0) + int(path_flow)
                node = previous
            flow += int(path_flow)


def _endpoint_node(endpoint_kind: EndpointKind, node_id: str) -> GraphNode:
    return GraphNode(GraphNodeKind(endpoint_kind.value), node_id)


def _route_point_node(route: Route, point_index: int) -> GraphNode:
    return GraphNode(GraphNodeKind.ROUTE_POINT, f"{route.route_id}:{point_index}")


def build_layout_graph(state: ProjectState) -> LayoutGraph:
    """Build the graph without adding any implicit geometric connections."""

    ensure_valid(state)
    nodes: set[GraphNode] = set()
    edges: list[GraphEdge] = []
    if state.be_base is not None:
        nodes.add(GraphNode(GraphNodeKind.BASE, Faction.BE.value))
    if state.nf_base is not None:
        nodes.add(GraphNode(GraphNodeKind.BASE, Faction.NF.value))
    nodes.update(
        GraphNode(GraphNodeKind.RESOURCE, resource.resource_id)
        for resource in state.resources
    )
    nodes.update(
        GraphNode(GraphNodeKind.JUNCTION, junction.junction_id)
        for junction in state.junctions
    )

    for route in sorted(state.routes, key=lambda item: item.route_id):
        if route.start_endpoint is None:
            start_node = _route_point_node(route, 0)
        else:
            start_node = _endpoint_node(route.start_endpoint.kind, route.start_endpoint.node_id)
        if route.end_endpoint is None:
            end_node = _route_point_node(route, len(route.points) - 1)
        else:
            end_node = _endpoint_node(route.end_endpoint.kind, route.end_endpoint.node_id)
        route_nodes = [start_node]
        route_nodes.extend(_route_point_node(route, index) for index in range(1, len(route.points) - 1))
        route_nodes.append(end_node)
        nodes.update(route_nodes)
        for segment_index, (first, second) in enumerate(zip(route_nodes, route_nodes[1:])):
            first_point = route.points[segment_index]
            second_point = route.points[segment_index + 1]
            edges.append(
                GraphEdge(
                    edge_id=f"{route.route_id}:{segment_index}",
                    route_id=route.route_id,
                    segment_index=segment_index,
                    start=first,
                    end=second,
                    length_hu=hypot(second_point.x - first_point.x, second_point.y - first_point.y),
                )
            )
    return LayoutGraph(
        nodes=tuple(sorted(nodes, key=GraphNode.sort_key)),
        edges=tuple(sorted(edges, key=lambda edge: edge.edge_id)),
    )
