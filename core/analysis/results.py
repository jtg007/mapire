"""Typed, GUI-independent results returned by the layout analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .graph import GraphNode


class WarningCode(str, Enum):
    BASES_DISCONNECTED = "bases_disconnected"
    RESOURCE_UNREACHABLE = "resource_unreachable"
    RESOURCE_ONE_SIDED = "resource_one_sided"
    ISOLATED_ROUTE_COMPONENT = "isolated_route_component"
    SINGLE_ROUTE_DEPENDENCY = "single_route_dependency"


@dataclass(frozen=True)
class AnalysisWarning:
    """An objectively derived issue without presentation-specific text."""

    code: WarningCode
    subject_kind: str
    subject_id: str | None = None


@dataclass(frozen=True)
class GraphComponentResult:
    component_id: str
    nodes: tuple[GraphNode, ...]
    route_ids: tuple[str, ...]
    segment_ids: tuple[str, ...]


@dataclass(frozen=True)
class ConnectivityResult:
    base_connectivity: bool
    reachable_from_be: tuple[str, ...]
    reachable_from_nf: tuple[str, ...]
    unreachable_resources: tuple[str, ...]
    components: tuple[GraphComponentResult, ...]
    isolated_components: tuple[GraphComponentResult, ...]
    isolated_route_ids: tuple[str, ...]
    isolated_segment_ids: tuple[str, ...]


@dataclass(frozen=True)
class RouteRedundancyResult:
    edge_disjoint_paths_be_nf: int

    @property
    def route_redundancy(self) -> int:
        return self.edge_disjoint_paths_be_nf


@dataclass(frozen=True)
class RouteDistance:
    route_id: str
    distance_hu: float


@dataclass(frozen=True)
class ResourceAnalysis:
    resource_id: str
    be_distance_hu: float | None
    nf_distance_hu: float | None
    absolute_delta_hu: float | None
    relative_delta: float | None

    @property
    def be_reachable(self) -> bool:
        return self.be_distance_hu is not None

    @property
    def nf_reachable(self) -> bool:
        return self.nf_distance_hu is not None


@dataclass(frozen=True)
class LayoutAnalysisResult:
    connectivity: ConnectivityResult
    route_redundancy: RouteRedundancyResult
    route_distances: tuple[RouteDistance, ...]
    resources: tuple[ResourceAnalysis, ...]
    warnings: tuple[AnalysisWarning, ...]
