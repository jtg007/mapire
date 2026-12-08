"""Pure-core Empires building footprint facade delegating to :mod:`core.empires_build_rules` (AP 12).

Preserves the public :mod:`core.analysis.building_visualizer` API while eliminating
all duplicate legacy placement rules.  Every placement check routes directly through
:func:`core.empires_build_rules.evaluate_placement_point` and
:class:`core.empires_build_rules.EmpiresBuildContext`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..empires_build_rules import (
    BUILDING_GROUND_LIFT_HU,
    BUILDING_KIND_ORDER,
    BUILDING_SPECS,
    BuildRuleProfile,
    BuildingIssueKind,
    BuildingKind,
    BuildingPlacementEvaluation,
    BuildingPlacementIssue,
    BuildingSpec,
    COMMANDER_COLLISION_RADIUS_HU,
    COMMANDER_STRICT_RADIUS_HU,
    ClipBoxObstacle,
    DEFAULT_STRICT_BUILD_SLOPE_DEGREES,
    DEFAULT_STRICT_CLEARANCE_HU,
    EMPIRES_BUILD_TRACE_MASK,
    EmpiresBuildContext,
    PinnedBuildingGhost,
    PropObstacle,
    REFINERY_MAX_DOWNWARD_DROP_HU,
    REFINERY_OCCUPIED_RADIUS_HU,
    REFINERY_RESOURCE_SNAP_RADIUS_HU,
    RESOURCE_NODE_RADIUS_HU,
    ResourceNodeObstacle,
    StarterObstacle,
    TURRET_GROUND_LIFT_HU,
    WATER_SUBMERSION_TOLERANCE_HU,
    building_obb_geometry,
    evaluate_placement_point,
    get_building_spec,
    list_building_specs,
)
from ..layout import Faction
from ..terrain.heightfield import HeightField

if TYPE_CHECKING:
    from ..project_state import ProjectState
    from ..scene.interfaces import SceneBackend
    from ..terrain.walkability import WalkabilityResult


COMMANDER_SPAWN_RADIUS_HU: float = COMMANDER_STRICT_RADIUS_HU
BuildingPlacementContext = EmpiresBuildContext


def evaluate_building_placement(
    context: BuildingPlacementContext,
    faction: Faction,
    kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    *,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    max_slope_degrees: float | None = None,
    clearance_hu: float | None = None,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
) -> BuildingPlacementEvaluation:
    """Evaluate whether an Empires building fits at ``(x_hu, y_hu, yaw_degrees)``."""
    return evaluate_placement_point(
        context,
        faction,
        kind,
        x_hu,
        y_hu,
        yaw_degrees,
        profile=profile,
        max_slope_degrees=max_slope_degrees,
        clearance_hu=clearance_hu,
        pinned_ghosts=pinned_ghosts,
    )


def check_building_placement(
    state: ProjectState,
    field: HeightField | None,
    faction: Faction,
    kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    *,
    water_level_hu: float | None = None,
    walkability: WalkabilityResult | None = None,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    max_slope_degrees: float | None = None,
    clearance_hu: float | None = None,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
    scene_backend: SceneBackend | None = None,
) -> BuildingPlacementEvaluation:
    """Stateless convenience wrapper around :class:`BuildingPlacementContext`."""
    ctx = BuildingPlacementContext(
        state,
        field,
        water_level_hu=water_level_hu,
        walkability=walkability,
        scene_backend=scene_backend,
    )
    return evaluate_placement_point(
        ctx,
        faction,
        kind,
        x_hu,
        y_hu,
        yaw_degrees,
        profile=profile,
        max_slope_degrees=max_slope_degrees,
        clearance_hu=clearance_hu,
        pinned_ghosts=pinned_ghosts,
    )


__all__ = [
    "BUILDING_GROUND_LIFT_HU",
    "BUILDING_KIND_ORDER",
    "BUILDING_SPECS",
    "BuildRuleProfile",
    "BuildingIssueKind",
    "BuildingKind",
    "BuildingPlacementContext",
    "BuildingPlacementEvaluation",
    "BuildingPlacementIssue",
    "BuildingSpec",
    "COMMANDER_COLLISION_RADIUS_HU",
    "COMMANDER_SPAWN_RADIUS_HU",
    "ClipBoxObstacle",
    "DEFAULT_STRICT_BUILD_SLOPE_DEGREES",
    "DEFAULT_STRICT_CLEARANCE_HU",
    "EMPIRES_BUILD_TRACE_MASK",
    "PinnedBuildingGhost",
    "PropObstacle",
    "REFINERY_MAX_DOWNWARD_DROP_HU",
    "REFINERY_OCCUPIED_RADIUS_HU",
    "REFINERY_RESOURCE_SNAP_RADIUS_HU",
    "RESOURCE_NODE_RADIUS_HU",
    "ResourceNodeObstacle",
    "StarterObstacle",
    "TURRET_GROUND_LIFT_HU",
    "WATER_SUBMERSION_TOLERANCE_HU",
    "building_obb_geometry",
    "check_building_placement",
    "evaluate_building_placement",
    "get_building_spec",
    "list_building_specs",
]
