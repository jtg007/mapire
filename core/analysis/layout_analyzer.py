"""Pure, deterministic analysis of the abstract gameplay layout."""

from __future__ import annotations

from ..layout import Faction
from ..project_state import ProjectState
from ..validation import ensure_valid
from .graph import GraphNode, GraphNodeKind, LayoutGraph, build_layout_graph
from .results import (
    AnalysisWarning,
    ConnectivityResult,
    GraphComponentResult,
    LayoutAnalysisResult,
    ResourceAnalysis,
    RouteDistance,
    RouteRedundancyResult,
    WarningCode,
)


def _base_node(faction: Faction) -> GraphNode:
    return GraphNode(GraphNodeKind.BASE, faction.value)


def _resource_node(resource_id: str) -> GraphNode:
    return GraphNode(GraphNodeKind.RESOURCE, resource_id)


def _component_result(graph: LayoutGraph, nodes: tuple[GraphNode, ...]) -> GraphComponentResult:
    node_set = set(nodes)
    component_edges = tuple(edge for edge in graph.edges if edge.start in node_set or edge.end in node_set)
    route_ids = tuple(sorted({edge.route_id for edge in component_edges}))
    segment_ids = tuple(sorted(edge.edge_id for edge in component_edges))
    first_node = nodes[0]
    component_id = f"{first_node.kind.value}:{first_node.node_id}"
    return GraphComponentResult(component_id, nodes, route_ids, segment_ids)


class LayoutAnalyzer:
    """Analyze a valid ``ProjectState`` without changing it."""

    def analyze(self, state: ProjectState) -> LayoutAnalysisResult:
        ensure_valid(state)
        graph = build_layout_graph(state)
        return _analyze_graph(state, graph)


def _analyze_graph(state: ProjectState, graph: LayoutGraph) -> LayoutAnalysisResult:
    be_node = _base_node(Faction.BE)
    nf_node = _base_node(Faction.NF)
    has_be = state.be_base is not None
    has_nf = state.nf_base is not None
    be_distances = graph.shortest_distances(be_node) if has_be else {}
    nf_distances = graph.shortest_distances(nf_node) if has_nf else {}
    base_connectivity = has_be and has_nf and nf_node in be_distances

    components = tuple(
        _component_result(graph, nodes)
        for nodes in graph.connected_components()
    )
    isolated_components = tuple(
        component
        for component in components
        if component.route_ids
        and not any(node.kind is GraphNodeKind.BASE for node in component.nodes)
    )
    isolated_route_ids = tuple(
        sorted({route_id for component in isolated_components for route_id in component.route_ids})
    )
    isolated_segment_ids = tuple(
        sorted({segment_id for component in isolated_components for segment_id in component.segment_ids})
    )

    resource_ids = tuple(sorted(resource.resource_id for resource in state.resources))
    reachable_from_be = tuple(
        resource_id
        for resource_id in resource_ids
        if _resource_node(resource_id) in be_distances
    )
    reachable_from_nf = tuple(
        resource_id
        for resource_id in resource_ids
        if _resource_node(resource_id) in nf_distances
    )
    unreachable_resources = tuple(
        resource_id
        for resource_id in resource_ids
        if resource_id not in reachable_from_be and resource_id not in reachable_from_nf
    )
    connectivity = ConnectivityResult(
        base_connectivity=base_connectivity,
        reachable_from_be=reachable_from_be,
        reachable_from_nf=reachable_from_nf,
        unreachable_resources=unreachable_resources,
        components=components,
        isolated_components=isolated_components,
        isolated_route_ids=isolated_route_ids,
        isolated_segment_ids=isolated_segment_ids,
    )

    redundancy = (
        graph.edge_disjoint_path_count(be_node, nf_node)
        if has_be and has_nf
        else 0
    )
    redundancy_result = RouteRedundancyResult(redundancy)

    route_distances = tuple(
        RouteDistance(
            route_id=route.route_id,
            distance_hu=sum(
                graph_edge.length_hu
                for graph_edge in graph.edges
                if graph_edge.route_id == route.route_id
            ),
        )
        for route in sorted(state.routes, key=lambda item: item.route_id)
    )

    resource_results: list[ResourceAnalysis] = []
    for resource_id in resource_ids:
        be_distance = be_distances.get(_resource_node(resource_id))
        nf_distance = nf_distances.get(_resource_node(resource_id))
        if be_distance is not None and nf_distance is not None:
            absolute_delta = abs(be_distance - nf_distance)
            denominator = max(be_distance, nf_distance)
            relative_delta = absolute_delta / denominator if denominator > 0 else None
        else:
            absolute_delta = None
            relative_delta = None
        resource_results.append(
            ResourceAnalysis(
                resource_id=resource_id,
                be_distance_hu=be_distance,
                nf_distance_hu=nf_distance,
                absolute_delta_hu=absolute_delta,
                relative_delta=relative_delta,
            )
        )

    warnings: list[AnalysisWarning] = []
    if has_be and has_nf and not base_connectivity:
        warnings.append(AnalysisWarning(WarningCode.BASES_DISCONNECTED, "base_pair", "BE-NF"))
    for resource_id in unreachable_resources:
        warnings.append(AnalysisWarning(WarningCode.RESOURCE_UNREACHABLE, "resource", resource_id))
    for resource_id in resource_ids:
        reachable_sides = {
            faction
            for faction, distances in ((Faction.BE, be_distances), (Faction.NF, nf_distances))
            if _resource_node(resource_id) in distances
        }
        if reachable_sides and len(reachable_sides) == 1:
            warnings.append(AnalysisWarning(WarningCode.RESOURCE_ONE_SIDED, "resource", resource_id))
    for route_id in isolated_route_ids:
        warnings.append(AnalysisWarning(WarningCode.ISOLATED_ROUTE_COMPONENT, "route", route_id))
    if redundancy == 1:
        warnings.append(AnalysisWarning(WarningCode.SINGLE_ROUTE_DEPENDENCY, "base_pair", "BE-NF"))
    warnings.sort(key=lambda warning: (warning.code.value, warning.subject_kind, warning.subject_id or ""))

    return LayoutAnalysisResult(
        connectivity=connectivity,
        route_redundancy=redundancy_result,
        route_distances=route_distances,
        resources=tuple(resource_results),
        warnings=tuple(warnings),
    )


def analyze_layout(state: ProjectState) -> LayoutAnalysisResult:
    """Return deterministic measurements for the state's explicit layout."""

    return LayoutAnalyzer().analyze(state)
