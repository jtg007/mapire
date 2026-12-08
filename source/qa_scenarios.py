"""Data-driven, editor-owned Empires QA-map scenario definitions.

Scenario files describe map intent and expected native test capabilities. This
module creates an ordinary schema-v3 ProjectState and derives manifest spawn
origins from the existing Empires starter exporter. It does not issue native
building requests or claim that a candidate region is legally buildable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

from core.release_info import repository_root

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    ensure_valid,
)

from core.commands import ReplaceTerrain
from core.navigation import build_graph
from core.terrain.heightfield import HeightField
from core.terrain.road import RoadProfile, road_mask
from core.terrain import TerrainResult, generate_terrain

from .empires_starter import (
    EmpiresStarterBuildResult,
    EmpiresStarterProfile,
    build_empires_starter_document,
)


_SCENARIO_DIR = Path(__file__).with_name("qa_scenarios")


def _scenario_dir() -> Path:
    """Resolve bundled QA scenario directory in both source checkouts and frozen PyInstaller builds."""

    if getattr(sys, "frozen", False):
        candidate = repository_root() / "source" / "qa_scenarios"
        if candidate.is_dir():
            return candidate
    return _SCENARIO_DIR
_FACTIONS = {"BE": Faction.BE, "NF": Faction.NF}
_ROUTE_TYPES = {"main": RouteType.MAIN, "side": RouteType.SIDE}


@dataclass(frozen=True)
class QAScenarioDefinition:
    """Validated JSON scenario configuration and its editor ProjectState."""

    identifier: str
    config: dict[str, Any]
    project_state: ProjectState

    @property
    def map_name(self) -> str:
        return self.project_state.map_name


@dataclass(frozen=True)
class QAMapBuild:
    """Static generated map input and evidence for an optional native build."""

    definition: QAScenarioDefinition
    project_state: ProjectState
    terrain_result: TerrainResult
    starter: EmpiresStarterBuildResult
    intended_navigation: dict[str, Any]
    manifest: dict[str, Any]


def list_qa_scenarios() -> tuple[tuple[str, str], ...]:
    """Return configured scenario IDs and display labels in stable order."""

    entries = []
    for path in sorted(_scenario_dir().glob("*.json")):
        config = _read_config(path)
        entries.append((config["scenario_type"], config.get("display_name", config["scenario_type"])))
    return tuple(entries)


def load_qa_scenario(identifier: str) -> QAScenarioDefinition:
    """Load a configured scenario as a normal, valid V2 project state."""

    for path in sorted(_scenario_dir().glob("*.json")):
        config = _read_config(path)
        if config["scenario_type"] == identifier:
            return QAScenarioDefinition(identifier, config, _project_state(config))
    raise ValueError(f"unknown QA scenario: {identifier}")


def starter_profile(definition: QAScenarioDefinition) -> EmpiresStarterProfile:
    """Return the scenario-specific starter resource profile from its config."""

    return EmpiresStarterProfile(
        # +1 accounts for the dedicated starter resource point directly under each faction's pre-built refinery.
        max_resource_points_per_faction=int(definition.config["resource_profile"]["points_per_faction"]) + 1,
        resource_rate_per_second=float(definition.config["resource_profile"]["rate_per_second"]),
        terrain_material=str(definition.config.get("terrain_material", "dev/dev_measuregeneric01")),
        # The recorded QA routes and candidate regions were built around the
        # legacy side-by-side Barracks/Refinery coordinates (D-100); keep them.
        building_layout="across",
    )


def build_qa_map(definition: QAScenarioDefinition, *, grid_width: int = 129, grid_height: int = 129) -> QAMapBuild:
    """Generate flat terrain, the fixed Empires starter, intent graph and manifest."""

    terrain_result = generate_terrain(definition.project_state, grid_width=grid_width, grid_height=grid_height)
    state = ReplaceTerrain(terrain_result).apply(definition.project_state)
    profile = starter_profile(definition)
    alpha_mask = None
    if definition.config.get("terrain_material"):
        route_config = definition.config["route"]
        route = next(item for item in state.routes if item.route_id == route_config["id"])
        blend = definition.config["overview_road_preview"]
        mask = road_mask(
            terrain_result.heightfield,
            route,
            RoadProfile(
                shoulder_width_hu=float(blend["shoulder_width_hu"]),
                profile_sigma_hu=float(blend["profile_sigma_hu"]),
            ),
        )
        alpha_mask = HeightField(
            mask,
            terrain_result.heightfield.world_width_hu,
            terrain_result.heightfield.world_height_hu,
        )
    starter = build_empires_starter_document(state, terrain_result, profile, alpha_mask=alpha_mask)
    if not starter.success:
        details = "; ".join(f"{item.code}: {item.message}" for item in starter.diagnostics)
        raise ValueError(f"QA starter export failed: {details}")
    navigation = build_graph(state, terrain_result.heightfield, map_name=state.map_name)
    _validate_static_geometry(definition, state, terrain_result, navigation)
    manifest = scenario_manifest(definition, starter, navigation)
    validate_manifest_matches_map(manifest, definition, starter, navigation)
    return QAMapBuild(definition, state, terrain_result, starter, navigation, manifest)


def scenario_manifest(
    definition: QAScenarioDefinition,
    starter: EmpiresStarterBuildResult,
    navigation_graph: dict[str, Any],
) -> dict[str, Any]:
    """Create a small machine-readable manifest from scenario data and export."""

    if not starter.success or starter.document is None:
        raise ValueError("scenario manifest requires a successful Empires starter export")
    config = definition.config
    state = definition.project_state
    route = next((item for item in state.routes if item.route_id == config["route"]["id"]), None)
    if route is None:
        raise ValueError("scenario route is missing from ProjectState")
    placement_by_faction = {placement.faction.value: placement for placement in starter.placements}
    inventory = dict(starter.entity_inventory)
    candidate = config["candidate_build_region"]
    polygon = candidate["coordinates_hu"]
    _validate_candidate_region(polygon, state)
    route_midpoint = _point_on_route(route, 0.5)
    if not _point_in_polygon(route_midpoint, polygon):
        raise ValueError("candidate building region must cross the intended route")
    if len(state.routes) != 1 or route.route_type is not RouteType.MAIN:
        raise ValueError("dynamic obstruction scenario requires one isolated main route")
    if inventory.get(config["required_building_type"], 0) != 0:
        raise ValueError("required obstruction building must not be present in the initial map")
    connectivity = _route_connectivity(
        navigation_graph,
        route.route_id,
        config["intended_navigation_objective"]["start_spawn_region"],
        config["intended_navigation_objective"]["goal_spawn_region"],
    )
    bypass = _exterior_bypass_geometry(polygon, state.map_width_hu, state.map_height_hu, route.width_hu)
    bypass_regions = _validate_exterior_bypass_regions(
        config.get("exterior_bypass_regions", []),
        polygon,
        state.map_width_hu,
        state.map_height_hu,
        route.width_hu,
    )

    entities = {entity.classname: [] for entity in starter.document.entities}
    for entity in starter.document.entities:
        entities.setdefault(entity.classname, []).append(dict(entity.properties))
    spawn_regions = []
    for faction_name in ("BE", "NF"):
        faction_config = config["bases"][faction_name]
        placement = placement_by_faction.get(faction_name)
        if placement is None:
            raise ValueError(f"starter export has no {faction_name} spawn authority")
        if inventory.get(faction_config["spawn_entity_class"], 0) != 1:
            raise ValueError(f"starter export lacks exactly one {faction_name} Barracks")
        matching = [
            item for item in entities[faction_config["spawn_entity_class"]]
            if item.get("targetname") == faction_config["spawn_targetname"]
        ]
        if len(matching) != 1:
            raise ValueError(f"starter VMF has no unique {faction_name} Barracks spawn target")
        if matching[0].get("origin") != " ".join(f"{value:g}" for value in placement.barracks_origin):
            # The VMF writer uses a stable formatter; compare parsed coordinates
            # below to avoid depending on insignificant decimal formatting.
            try:
                exported_origin = tuple(float(value) for value in matching[0]["origin"].split())
            except (KeyError, ValueError) as error:
                raise ValueError(f"starter VMF has an invalid {faction_name} Barracks origin") from error
            if len(exported_origin) != 3 or any(
                abs(actual - expected) > 1e-6
                for actual, expected in zip(exported_origin, placement.barracks_origin)
            ):
                raise ValueError(f"starter VMF Barracks origin differs from the exported placement")
        spawn_regions.append(
            {
                "faction": faction_name,
                "authority": "classic_barracks",
                "entity_class": faction_config["spawn_entity_class"],
                "targetname": faction_config["spawn_targetname"],
                "origin_hu": list(placement.barracks_origin),
            }
        )
    spawn_by_faction = {item["faction"]: item for item in spawn_regions}
    objective = dict(config["intended_navigation_objective"])
    nf_spawn = spawn_by_faction[objective["start_spawn_region"]]
    be_spawn = spawn_by_faction[objective["goal_spawn_region"]]
    route_start = (route.points[0].x, route.points[0].y)
    route_end = (route.points[-1].x, route.points[-1].y)
    if any(abs(value - expected) > 1e-6 for value, expected in zip(route_start, nf_spawn["origin_hu"][:2])):
        raise ValueError("planned route must begin at the configured NF Barracks origin")
    if any(abs(value - expected) > 1e-6 for value, expected in zip(route_end, be_spawn["origin_hu"][:2])):
        raise ValueError("planned route must end at the configured BE Barracks origin")
    pre_obstruction_segment = objective["pre_obstruction_segment_hu"]
    if (
        len(pre_obstruction_segment) != 2
        or not all(_point_in_polygon(tuple(map(float, point)), polygon) for point in pre_obstruction_segment)
    ):
        raise ValueError("pre-obstruction travel segment must lie inside the candidate crossing")
    if not _point_in_polygon(_point_on_route(route, 0.5), polygon):
        raise ValueError("planned NF-to-BE route no longer crosses the Radar candidate region")
    resources_per_faction = int(config["resource_profile"]["points_per_faction"])
    if inventory.get("emp_resource_point", 0) != (resources_per_faction + 1) * 2:
        raise ValueError("starter resource inventory does not match the configured QA profile")
    expected_rate = float(config["resource_profile"]["rate_per_second"])
    for entity in entities.get("emp_resource_point", []):
        if entity.get("ResourcesSecond") != f"{expected_rate:g}" or entity.get("Enabled") != "1":
            raise ValueError("starter resource points differ from the configured QA resource profile")

    return {
        "schema_version": 1,
        "map_name": state.map_name,
        "scenario_type": config["scenario_type"],
        "spawn_regions": spawn_regions,
        "intended_navigation_objective": objective,
        "candidate_building_region": {
            **candidate,
            "coordinates_hu": [list(point) for point in polygon],
            "native_legality": "not_checked; native Empires placement is authoritative",
            "potential_exterior_bypass_space": "static open terrain exists outside candidate polygon; native traversal is unverified",
        },
        "required_faction": config["required_faction"],
        "required_building_type": config["required_building_type"],
        "expected_test_phases": list(config["expected_test_phases"]),
        "expected_dynamic_obstruction_transitions": [
            {**transition, "evidence_status": "NOT_RUN"}
            for transition in config["expected_dynamic_obstruction_transitions"]
        ],
        "required_native_setup_capabilities": list(config["required_native_setup_capabilities"]),
        "scenario_design": {
            "starting_faction": "NF",
            "starting_barracks": nf_spawn,
            "destination_region": {
                "faction": "BE",
                "authority": "classic_barracks",
                "entity_class": be_spawn["entity_class"],
                "targetname": objective["goal_barracks_targetname"],
                "center_hu": be_spawn["origin_hu"],
            },
            "primary_travel_corridor": {
                "route_id": route.route_id,
                "status": "planned static navigation/material corridor; active native route and bot movement are not observed",
                "points_hu": [[point.x, point.y] for point in route.points],
                "width_hu": route.width_hu,
                "pre_obstruction_segment_hu": [list(point) for point in pre_obstruction_segment],
                "surface_material": config.get("terrain_material"),
                "surface_effect": "displacement alpha blends grass to concrete; heightfield and collision shape remain unchanged",
            },
            "exterior_bypass_regions": bypass_regions,
            "required_native_verification": {
                "active_nf_to_be_route_confirmation": "required_before_build; not_run",
                "radar_placement_legality": "unverified; native Empires placement is authoritative",
                "bot_movement_and_dynamic_replan": "not_observed",
                "exterior_bypass_traversal": "not_verified",
            },
        },
        "scenario_visualization": {
            "planned_route_points_hu": [[point.x, point.y] for point in route.points],
            "pre_obstruction_segment_hu": [list(point) for point in pre_obstruction_segment],
            "candidate_region_hu": [list(point) for point in polygon],
            "exterior_bypass_regions": bypass_regions,
            "perspective_focus_center_hu": [0.0, 0.0],
            "perspective_focus_span_hu": [2800.0, 2800.0],
            "planned_route_label": "PLANNED NAV INTENT - NOT OBSERVED",
            "candidate_label": "RADAR CANDIDATE - LEGALITY UNVERIFIED",
        },
        "required_map_resources": [
            f"materials/maps/{state.map_name}.vtf",
            f"materials/maps/{state.map_name}.vmt",
            f"resource/maps/{state.map_name}.txt",
            "models/props_wasteland/rockcliff01b.mdl",
            *config.get("terrain_material_dependencies", []),
        ],
        "static_validation": {
            "route_id": route.route_id,
            "route_width_hu": route.width_hu,
            "intended_route_connectivity": connectivity,
            "initial_required_building_count": inventory.get(config["required_building_type"], 0),
            "resource_point_count": inventory.get("emp_resource_point", 0),
            "resource_rate_per_second": float(config["resource_profile"]["rate_per_second"]),
            "configured_starting_faction_resources": 100,
            "classic_barracks_spawn_authority_per_faction": True,
            "exterior_bypass_geometry": bypass,
            "exterior_bypass_regions": {
                "status": "PASS",
                "regions": bypass_regions,
                "native_traversal": "not_verified",
            },
            "vmf_material_corridor": {
                "status": "PASS" if _alpha_mask_material(config) else "NOT_CONFIGURED",
                "material": config.get("terrain_material"),
                "blend_mask": "displacement alpha mask along main route" if _alpha_mask_material(config) else "none",
                "route_width_hu": route.width_hu,
                "shoulder_width_hu": float(config.get("overview_road_preview", {}).get("shoulder_width_hu", 0.0)),
                "collision_geometry_changed": False,
            },
            "native_route_traversal": "not_run",
            "native_building_placement": "not_run",
        },
    }


def validate_manifest_matches_map(
    manifest: dict[str, Any],
    definition: QAScenarioDefinition,
    starter: EmpiresStarterBuildResult,
    navigation_graph: dict[str, Any],
) -> None:
    """Reject scenario metadata that diverges from the authored/exported map."""

    expected = scenario_manifest(definition, starter, navigation_graph)
    if manifest != expected:
        raise ValueError("scenario manifest does not match ProjectState and starter VMF")


def _read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid QA scenario configuration {path.name}: {error}") from error
    if config.get("schema_version") != 1 or not isinstance(config.get("scenario_type"), str):
        raise ValueError(f"unsupported QA scenario configuration: {path.name}")
    return config


def _project_state(config: dict[str, Any]) -> ProjectState:
    be = config["bases"]["BE"]
    nf = config["bases"]["NF"]
    route_config = config["route"]
    state = ProjectState(
        map_name=config["map_name"],
        map_width_hu=float(config["map_dimensions_hu"][0]),
        map_height_hu=float(config["map_dimensions_hu"][1]),
        seed=int(config["seed"]),
        be_base=Base(Faction.BE, float(be["x"]), float(be["y"])),
        nf_base=Base(Faction.NF, float(nf["x"]), float(nf["y"])),
        resources=tuple(Resource(item["id"], float(item["x"]), float(item["y"])) for item in config["resources"]),
        routes=(
            Route(
                route_id=route_config["id"],
                route_type=_ROUTE_TYPES[route_config["type"]],
                points=tuple(Point2D(float(x), float(y)) for x, y in route_config["points"]),
                width_hu=float(route_config["width_hu"]),
                start_endpoint=RouteEndpoint.base(_FACTIONS[route_config["start_faction"]]),
                end_endpoint=RouteEndpoint.base(_FACTIONS[route_config["end_faction"]]),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle(config["terrain"]["style"]),
            terrain_height_hu=float(config["terrain"]["height_hu"]),
        ),
    )
    return ensure_valid(state)


def _validate_static_geometry(definition: QAScenarioDefinition, state: ProjectState, terrain: TerrainResult, graph: dict[str, Any]) -> None:
    config = definition.config
    route = next(item for item in state.routes if item.route_id == config["route"]["id"])
    values = terrain.heightfield.values
    if float(values.max() - values.min()) > 1e-9:
        raise ValueError("QA scenario flat terrain profile generated non-flat terrain")
    objective = config["intended_navigation_objective"]
    if objective["route_id"] != route.route_id:
        raise ValueError("navigation objective does not reference the generated route")
    _route_connectivity(graph, route.route_id, objective["start_spawn_region"], objective["goal_spawn_region"])
    polygon = config["candidate_build_region"]["coordinates_hu"]
    if not _point_in_polygon(_point_on_route(route, 0.5), polygon):
        raise ValueError("candidate building region does not cross the generated route")
    _validate_candidate_region(polygon, state)
    _exterior_bypass_geometry(polygon, state.map_width_hu, state.map_height_hu, route.width_hu)
    _validate_exterior_bypass_regions(
        config.get("exterior_bypass_regions", []),
        polygon,
        state.map_width_hu,
        state.map_height_hu,
        route.width_hu,
    )


def _alpha_mask_material(config: dict[str, Any]) -> bool:
    """Return whether this scenario configures a blended VMF corridor surface."""

    return bool(config.get("terrain_material"))


def _route_connectivity(graph: dict[str, Any], route_id: str, start_faction: str, goal_faction: str) -> dict[str, Any]:
    route_nodes = {node["id"] for node in graph["nodes"] if node.get("source") == f"route:{route_id}" and "route" in node.get("anchors", [])}
    starts = {node["id"] for node in graph["nodes"] if node.get("kind") == f"{start_faction.lower()}_base"}
    goals = {node["id"] for node in graph["nodes"] if node.get("kind") == f"{goal_faction.lower()}_base"}
    if not route_nodes or not starts or not goals:
        raise ValueError("intended route graph is missing route or spawn nodes")
    adjacency = {node["id"]: set() for node in graph["nodes"]}
    for edge in graph["edges"]:
        adjacency[edge["from"]].add(edge["to"])
    reached = set(starts)
    pending = list(starts)
    while pending:
        for following in adjacency[pending.pop()] - reached:
            reached.add(following)
            pending.append(following)
    if not goals.intersection(reached) or not route_nodes.intersection(reached):
        raise ValueError("intended main route does not connect both configured spawn regions")
    return {
        "status": "PASS",
        "start_spawn_region": start_faction,
        "goal_spawn_region": goal_faction,
        "route_id": route_id,
        "route_node_count": len(route_nodes),
        "edge_count": len(graph["edges"]),
    }


def _exterior_bypass_geometry(polygon: list[list[float]], map_width_hu: float, map_height_hu: float, route_width_hu: float) -> dict[str, Any]:
    ys = [float(point[1]) for point in polygon]
    north_hu = map_height_hu / 2 - max(ys)
    south_hu = min(ys) + map_height_hu / 2
    if north_hu < route_width_hu or south_hu < route_width_hu:
        raise ValueError("candidate region leaves insufficient static exterior space for a route-width bypass")
    return {
        "status": "PASS",
        "north_clearance_hu": north_hu,
        "south_clearance_hu": south_hu,
        "minimum_clearance_hu": min(north_hu, south_hu),
        "route_width_hu": route_width_hu,
        "native_traversal": "not_verified",
    }


def _validate_exterior_bypass_regions(
    regions: list[dict[str, Any]],
    candidate_polygon: list[list[float]],
    map_width_hu: float,
    map_height_hu: float,
    route_width_hu: float,
) -> list[dict[str, Any]]:
    """Validate named open-space rectangles around the candidate polygon."""

    if not isinstance(regions, list) or not regions:
        raise ValueError("scenario must name at least one exterior bypass region")
    candidate_y = [float(point[1]) for point in candidate_polygon]
    candidate_min_y, candidate_max_y = min(candidate_y), max(candidate_y)
    validated = []
    sides: set[str] = set()
    for region in regions:
        coordinates = region.get("coordinates_hu")
        side = region.get("side")
        if side not in {"north", "south"} or side in sides:
            raise ValueError("bypass regions must name unique north/south sides")
        sides.add(side)
        if not isinstance(coordinates, list) or len(coordinates) < 4:
            raise ValueError("each exterior bypass region must be a polygon")
        xs = [float(point[0]) for point in coordinates]
        ys = [float(point[1]) for point in coordinates]
        if min(xs) <= -map_width_hu / 2 or max(xs) >= map_width_hu / 2:
            raise ValueError("exterior bypass region must lie within map east/west bounds")
        if min(ys) <= -map_height_hu / 2 or max(ys) >= map_height_hu / 2:
            raise ValueError("exterior bypass region must lie within map north/south bounds")
        span = min(max(xs) - min(xs), max(ys) - min(ys))
        if span < route_width_hu:
            raise ValueError("exterior bypass region is narrower than the intended route width")
        if side == "north" and min(ys) < candidate_max_y:
            raise ValueError("north bypass region overlaps the Radar candidate region")
        if side == "south" and max(ys) > candidate_min_y:
            raise ValueError("south bypass region overlaps the Radar candidate region")
        validated.append(
            {
                "id": str(region["id"]),
                "side": side,
                "coordinates_hu": [list(point) for point in coordinates],
                "minimum_clear_width_hu": span,
                "geometry_status": "flat open terrain; native traversal not verified",
            }
        )
    if sides != {"north", "south"}:
        raise ValueError("dynamic obstruction scenario requires both north and south bypass regions")
    return validated


def _validate_candidate_region(polygon: list[list[float]], state: ProjectState) -> None:
    if len(polygon) < 4 or any(len(point) != 2 for point in polygon):
        raise ValueError("candidate build region must be a polygon with at least four points")
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    if min(xs) <= -state.map_width_hu / 2 or max(xs) >= state.map_width_hu / 2:
        raise ValueError("candidate region must leave open map space to its east and west")
    if min(ys) <= -state.map_height_hu / 2 or max(ys) >= state.map_height_hu / 2:
        raise ValueError("candidate region must leave open map space to its north and south")


def _point_on_route(route: Route, t: float) -> tuple[float, float]:
    first, last = route.points[0], route.points[-1]
    return (first.x + (last.x - first.x) * t, first.y + (last.y - first.y) * t)


def _point_in_polygon(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = map(float, previous)
        x2, y2 = map(float, current)
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


__all__ = [
    "QAMapBuild",
    "QAScenarioDefinition",
    "list_qa_scenarios",
    "load_qa_scenario",
    "build_qa_map",
    "starter_profile",
    "scenario_manifest",
    "validate_manifest_matches_map",
]
