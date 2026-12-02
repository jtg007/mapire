#!/usr/bin/env python3
"""Generate one isolated, deterministic medium Classic candidate.

The output directory must be new.  The candidate uses the current V2 core
terrain generator and Empires starter exporter; it does not deploy or compile
anything into a game installation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402
    Base,
    Faction,
    GridSampling,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WallShape,
    analyze_layout,
    measure_build_areas,
    propose_build_plots,
    generate_terrain,
    save_project,
)
from source import (  # noqa: E402
    EmpiresStarterProfile,
    MEDIUM_CLASSIC_PROFILE,
    build_empires_starter_document,
    calculate_map_size_budget,
    write_vmf_file,
)
from source.smoke import add_smoke_enclosure  # noqa: E402
from source.vmf.writer import VMFWriter  # noqa: E402


MAP_WIDTH_HU = 28672.0
MAP_HEIGHT_HU = 20480.0
MAP_NAME = "tg_medium_classic_v2_20260922a"


def _route(
    route_id: str,
    route_type: RouteType,
    points: tuple[tuple[float, float], ...],
    width_hu: float,
    start: RouteEndpoint,
    end: RouteEndpoint,
) -> Route:
    return Route(
        route_id=route_id,
        route_type=route_type,
        points=tuple(Point2D(x, y) for x, y in points),
        width_hu=width_hu,
        start_endpoint=start,
        end_endpoint=end,
    )


def build_candidate_state() -> ProjectState:
    """Return the authored medium layout; no coordinates are scaled from the small fixture."""

    be = Base(Faction.BE, -11000.0, 0.0)
    nf = Base(Faction.NF, 11000.0, 0.0)
    junctions = (
        Junction("junction-west", -5500.0, 0.0),
        Junction("junction-center", 0.0, 0.0),
        Junction("junction-east", 5500.0, 0.0),
    )
    resources = (
        Resource("resource-01", -8000.0, -2200.0),
        Resource("resource-02", -7000.0, 2500.0),
        Resource("resource-03", -3200.0, -3200.0),
        Resource("resource-04", -2400.0, 3000.0),
        Resource("resource-05", 2600.0, -3000.0),
        Resource("resource-06", 3400.0, 3000.0),
        Resource("resource-07", 7600.0, -2200.0),
        Resource("resource-08", 8500.0, 2400.0),
    )
    routes = (
        _route(
            "main-west",
            RouteType.MAIN,
            ((-11000.0, 0.0), (-5500.0, 0.0)),
            1024.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.junction("junction-west"),
        ),
        _route(
            "main-center-west",
            RouteType.MAIN,
            ((-5500.0, 0.0), (0.0, 0.0)),
            1024.0,
            RouteEndpoint.junction("junction-west"),
            RouteEndpoint.junction("junction-center"),
        ),
        _route(
            "main-center-east",
            RouteType.MAIN,
            ((0.0, 0.0), (5500.0, 0.0)),
            1024.0,
            RouteEndpoint.junction("junction-center"),
            RouteEndpoint.junction("junction-east"),
        ),
        _route(
            "main-east",
            RouteType.MAIN,
            ((5500.0, 0.0), (11000.0, 0.0)),
            1024.0,
            RouteEndpoint.junction("junction-east"),
            RouteEndpoint.base(Faction.NF),
        ),
        _route(
            "alternative-north",
            RouteType.SIDE,
            ((-11000.0, 0.0), (-7000.0, 5200.0), (7000.0, 5200.0), (11000.0, 0.0)),
            768.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.base(Faction.NF),
        ),
        _route(
            "alternative-south",
            RouteType.SIDE,
            ((-11000.0, 0.0), (-7000.0, -5200.0), (7000.0, -5200.0), (11000.0, 0.0)),
            768.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.base(Faction.NF),
        ),
        _route("resource-01-branch", RouteType.SIDE, ((-5500.0, 0.0), (-8000.0, -2200.0)), 640.0, RouteEndpoint.junction("junction-west"), RouteEndpoint.resource("resource-01")),
        _route("resource-02-branch", RouteType.SIDE, ((-5500.0, 0.0), (-7000.0, 2500.0)), 640.0, RouteEndpoint.junction("junction-west"), RouteEndpoint.resource("resource-02")),
        _route("resource-03-branch", RouteType.SIDE, ((0.0, 0.0), (-3200.0, -3200.0)), 640.0, RouteEndpoint.junction("junction-center"), RouteEndpoint.resource("resource-03")),
        _route("resource-04-branch", RouteType.SIDE, ((0.0, 0.0), (-2400.0, 3000.0)), 640.0, RouteEndpoint.junction("junction-center"), RouteEndpoint.resource("resource-04")),
        _route("resource-05-branch", RouteType.SIDE, ((0.0, 0.0), (2600.0, -3000.0)), 640.0, RouteEndpoint.junction("junction-center"), RouteEndpoint.resource("resource-05")),
        _route("resource-06-branch", RouteType.SIDE, ((0.0, 0.0), (3400.0, 3000.0)), 640.0, RouteEndpoint.junction("junction-center"), RouteEndpoint.resource("resource-06")),
        _route("resource-07-branch", RouteType.SIDE, ((5500.0, 0.0), (7600.0, -2200.0)), 640.0, RouteEndpoint.junction("junction-east"), RouteEndpoint.resource("resource-07")),
        _route("resource-08-branch", RouteType.SIDE, ((5500.0, 0.0), (8500.0, 2400.0)), 640.0, RouteEndpoint.junction("junction-east"), RouteEndpoint.resource("resource-08")),
    )
    state = ProjectState(
        map_name=MAP_NAME,
        map_width_hu=MAP_WIDTH_HU,
        map_height_hu=MAP_HEIGHT_HU,
        seed=20260922,
        be_base=be,
        nf_base=nf,
        resources=resources,
        routes=routes,
        junctions=junctions,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1024.0,
            wall_shape=WallShape.CLIFF,
            variation=TerrainVariation.SMOOTH,
            default_route_width_hu=768.0,
            floor_relief_hu=128.0,  # D-116: swells on the corridor floors, peak slope ~7 degrees
            floor_relief_wavelength_hu=3072.0,
        ),
    )
    return replace(state, build_plots=propose_build_plots(state))  # fair, mirrored plots (D-112 stage 3)


def _analysis_json(analysis: object) -> dict[str, object]:
    return {
        "base_connectivity": analysis.connectivity.base_connectivity,
        "reachable_from_be": list(analysis.connectivity.reachable_from_be),
        "reachable_from_nf": list(analysis.connectivity.reachable_from_nf),
        "unreachable_resources": list(analysis.connectivity.unreachable_resources),
        "route_redundancy": analysis.route_redundancy.edge_disjoint_paths_be_nf,
        "warnings": [warning.code.value for warning in analysis.warnings],
        "resource_measurements": [asdict(item) for item in analysis.resources],
    }


def generate(output_directory: Path) -> dict[str, object]:
    if output_directory.exists():
        raise RuntimeError(f"refusing to overwrite existing output directory: {output_directory}")
    output_directory.mkdir(parents=True)

    authored = build_candidate_state()
    layout_analysis = analyze_layout(authored)
    terrain = generate_terrain(authored)  # route-resolving raster (D-101)
    committed = replace(authored, terrain_result=terrain)
    build_areas = measure_build_areas(authored, terrain.heightfield)
    planned_budget = calculate_map_size_budget(committed, MEDIUM_CLASSIC_PROFILE)
    starter = build_empires_starter_document(committed, terrain, EmpiresStarterProfile(), include_world_hull=False)
    document = starter.require_document()
    budget = starter.map_size_budget
    wrapper = add_smoke_enclosure(document, terrain.heightfield)

    save_project(authored, output_directory / f"{MAP_NAME}.project.json")  # terrain is deterministic: regenerated on build
    write_vmf_file(document, output_directory / f"{MAP_NAME}.vmf")
    write_vmf_file(wrapper, output_directory / f"{MAP_NAME}_compile_wrapper.vmf")

    resource_entities = sum(entity.classname == "emp_resource_point" for entity in document.entities)
    displacement_sides = sum(
        side.displacement is not None
        for solid in document.world.solids
        for side in solid.sides
    )
    report = {
        "map_name": MAP_NAME,
        "project_state": {
            "map_width_hu": authored.map_width_hu,
            "map_height_hu": authored.map_height_hu,
            "seed": authored.seed,
            "bases": {"BE": [authored.be_base.x, authored.be_base.y], "NF": [authored.nf_base.x, authored.nf_base.y]},
            "resource_count_in_layout": len(authored.resources),
            "route_count": len(authored.routes),
        },
        "layout_analysis": _analysis_json(layout_analysis),
        "build_areas": {
            "max_slope_degrees": build_areas.max_slope_degrees,
            "base_fairness": build_areas.base_fairness,
            "bases": {a.label: [round(a.side_hu), round(a.center_distance_hu)] for a in build_areas.bases},
            "resources": {a.label: [round(a.side_hu), round(a.center_distance_hu)] for a in build_areas.resources},
            "plots": {a.label: [round(a.side_hu), round(a.center_distance_hu)] for a in build_areas.plots},
            "plot_fairness": build_areas.plot_fairness,
        },
        "budget": asdict(budget),
        "planned_budget_unaligned": asdict(planned_budget),
        "computed_geometry": {
            "terrain_solids": len(document.world.solids),
            "terrain_displacement_sides": displacement_sides,
            "starter_entity_count": len(document.entities),
            "resource_point_entities": resource_entities,
            "compile_wrapper_solids": len(wrapper.world.solids),
        },
        "terrain": {
            "grid_width": terrain.heightfield.grid_width,
            "grid_height": terrain.heightfield.grid_height,
            "min_height_hu": terrain.min_height_hu,
            "max_height_hu": terrain.max_height_hu,
        },
        "artifacts": {
            "candidate_vmf": f"{MAP_NAME}.vmf",
            "compile_wrapper_vmf": f"{MAP_NAME}_compile_wrapper.vmf",
        },
        "compile": {"status": "not_run", "measured": False},
        "runtime": {"status": "not_run", "measured": False},
        "notes": [
            "Budget values are computed geometry, not compile-time or runtime measurements.",
            "The Classic starter profile exports every layout resource: one pre-built refinery resource per faction, the rest as buildable points (D-095).",
            "Terrain tiles are aligned to the core raster so every core node is an exported vertex (D-096); 'planned_budget_unaligned' is the previous target-width budget.",
            "The compile wrapper adds the existing smoke-only enclosure and is not gameplay geometry.",
        ],
    }
    (output_directory / "candidate_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_directory / "layout_state.json").write_text(json.dumps({"map_name": MAP_NAME, "layout_analysis": report["layout_analysis"]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="new isolated candidate output directory")
    args = parser.parse_args(argv)
    try:
        report = generate(args.output_dir)
    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    budget = report["budget"]
    geometry = report["computed_geometry"]
    print(
        f"{report['map_name']}: {budget['tiles_x']}x{budget['tiles_y']} tiles, "
        f"{geometry['terrain_solids']} terrain solids, "
        f"{geometry['resource_point_entities']} exported resource points"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
