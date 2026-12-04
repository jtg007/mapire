#!/usr/bin/env python3
"""Generate the isolated Graph-to-Road vehicle-test candidate.

The candidate reuses the current V2 core terrain generator, the
Graph-to-Road operator (``core/terrain/road.py``), the Empires starter
exporter with one explicitly named test profile, and the existing
``VBSPCompileService``.  It deploys nothing by default; ``--deploy``
copies exactly one BSP into the local Empires maps directory.

Vehicle factories (``emp_building_*_vehiclefactory``, FGD-verified
``EmpBuilding`` point classes) are appended by this tool only, after the
unchanged starter document is built.  They are a named test-map
extension, not a new product default: ``DEFAULT_EMPIRES_STARTER_PROFILE``
is never modified here.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402
    Base,
    Faction,
    GridSampling,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    analyze_layout,
    generate_terrain,
)
from core.commands import ReplaceTerrain  # noqa: E402
from core.terrain import HeightField, TerrainMetadata, TerrainResult  # noqa: E402
from core.terrain.road import (  # noqa: E402
    RoadProfile,
    apply_road,
    find_grade_violations,
    longitudinal_profile,
    road_mask,
)
from source import (  # noqa: E402
    EmpiresStarterProfile,
    VBSPCompileRequest,
    VBSPCompileService,
    build_empires_starter_document,
    write_vmf_file,
)
from source.displacement.fidelity import compare_points_to_export  # noqa: E402
from source.smoke import add_smoke_enclosure  # noqa: E402
from source.vmf.document import VMFDocument, VMFEntity  # noqa: E402
from source.vmf.ids import DeterministicIdAllocator  # noqa: E402
from source.vmf.writer import format_float  # noqa: E402


MAP_NAME = "tg_graph_road_test_v2_20260922a"
MAP_WIDTH_HU = 4096.0
MAP_HEIGHT_HU = 4096.0
MAP_SEED = 20260922
CORE_GRID = 129  # 32 HU core spacing, same resolution as the POC2 evidence

ROAD_WIDTH_HU = 256.0
ROAD_SHOULDER_HU = 128.0
ROAD_SIGMA_HU = 64.0
ROAD_GRADE_REPORT_DEGREES = 30.0  # report-only; never reshapes the profile

# Explicitly named test export profile (512 HU maximum tiles).  With
# core-grid alignment (D-096/D-098) the 129-node core raster is exported
# exactly: the chooser picks 8x8 Power-4 tiles (129 vertices per axis,
# ~32 HU spacing); previously 8x8 Power 2 (~128 HU, GFID-001, D-081).
ROAD_TEST_EXPORT_PROFILE = EmpiresStarterProfile(
    terrain_tiles_x=8,
    terrain_tiles_y=8,
    terrain_tile_target_width_hu=512.0,
    terrain_power=2,
)

# Test-map-only vehicle-factory extension (FGD: EmpBuilding point classes
# ``emp_building_imp/nf_vehiclefactory``; keys mirror the starter barracks).
FACTORY_HALF_EXTENT_HU = 192.0
FACTORY_CLEARANCE_HU = 64.0
FACTORY_SPACING_HU = 576.0
FACTORY_MIN_ROUTE_DISTANCE_HU = 512.0
FACTORY_OFFSETS_HU = (
    (576.0, 0.0),
    (-576.0, 0.0),
    (0.0, -576.0),
    (0.0, 576.0),
    (576.0, 576.0),
    (-576.0, 576.0),
    (576.0, -576.0),
    (-576.0, -576.0),
)

def _default_empires_root() -> Path:
    env = os.environ.get("TERRAIN_EMPIRES_ROOT")
    if env:
        return Path(env)
    try:
        from source.game_paths import find_empires_game_dir

        found = find_empires_game_dir()
        if found is not None:
            return found.parent
    except Exception:
        pass
    return Path("Empires")


EMPIRES_ROOT = _default_empires_root()
COMPILER_CANDIDATE = Path(os.environ.get("TERRAIN_VBSP", EMPIRES_ROOT / "bin" / "vbsp.exe"))
GAME_CANDIDATE = Path(os.environ.get("TERRAIN_EMPIRES_GAME", EMPIRES_ROOT / "empires"))
COMPILER_LAUNCHER = ("wine",)
COMPILE_TIMEOUT_SECONDS = 300.0


def build_candidate_state() -> ProjectState:
    """Return the authored road-test layout: two bases, one road route."""

    be = Base(Faction.BE, -1400.0, 1100.0)
    nf = Base(Faction.NF, 1400.0, 1100.0)
    resources = (
        Resource("res-be", -1000.0, 1500.0),
        Resource("res-nf", 1000.0, 1500.0),
    )
    routes = (
        Route(
            route_id="road-main",
            route_type=RouteType.MAIN,
            points=(Point2D(-1400.0, 0.0), Point2D(1400.0, 0.0)),
            width_hu=ROAD_WIDTH_HU,
            start_endpoint=RouteEndpoint.base(Faction.BE),
            end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
    )
    return ProjectState(
        map_name=MAP_NAME,
        map_width_hu=MAP_WIDTH_HU,
        map_height_hu=MAP_HEIGHT_HU,
        seed=MAP_SEED,
        be_base=be,
        nf_base=nf,
        resources=resources,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.CUSTOM_HEIGHTMAP),
    )


def base_heightmap_values(grid: int) -> np.ndarray:
    """Deterministic gentle base relief: cross-tilt plus short/long waves.

    The cross-tilt (0.06 HU/HU) gives the road operator a visible bench to
    cut (POC2 evidence); all waves stay gentle enough for the conservative
    starter placement hypotheses (128 HU delta, 25 degrees).
    """

    xs = np.linspace(-MAP_WIDTH_HU / 2.0, MAP_WIDTH_HU / 2.0, grid)
    ys = np.linspace(-MAP_HEIGHT_HU / 2.0, MAP_HEIGHT_HU / 2.0, grid)
    xx, yy = np.meshgrid(xs, ys)
    return (
        0.06 * yy
        + 45.0 * np.sin(xx / 500.0)
        + 12.0 * np.sin(xx / 160.0 + 1.7)
        + 8.0 * np.sin(yy / 150.0 + 0.4)
        + 0.02 * xx
    )


def _route_profile() -> RoadProfile:
    return RoadProfile(
        shoulder_width_hu=ROAD_SHOULDER_HU,
        profile_sigma_hu=ROAD_SIGMA_HU,
        max_grade_degrees=ROAD_GRADE_REPORT_DEGREES,
    )


def shape_road(state: ProjectState, terrain: TerrainResult) -> tuple[TerrainResult, dict[str, object]]:
    """Apply the Graph-to-Road operator and report geometry diagnostics."""

    route = next(item for item in state.routes if item.route_id == "road-main")
    profile = _route_profile()
    shaped = apply_road(terrain.heightfield, route, profile)
    mask = road_mask(terrain.heightfield, route, profile)
    stations, heights = longitudinal_profile(terrain.heightfield, route, profile)
    grades = np.abs(np.diff(heights)) / np.maximum(1e-9, np.diff(stations))
    violations = find_grade_violations(stations, heights, ROAD_GRADE_REPORT_DEGREES)
    shaped_result = TerrainResult(
        heightfield=shaped,
        style=terrain.style,
        metadata=TerrainMetadata(
            min_height_hu=float(shaped.values.min()),
            max_height_hu=float(shaped.values.max()),
            route_ids=terrain.metadata.route_ids,
        ),
    )
    shaping_delta_hu = float(np.abs(shaped.values - terrain.heightfield.values).max())
    report = {
        "route_id": route.route_id,
        "core_width_hu": ROAD_WIDTH_HU,
        "shoulder_width_hu": ROAD_SHOULDER_HU,
        "profile_sigma_hu": ROAD_SIGMA_HU,
        "mask_core_points": int((mask > 0.999).sum()),
        "mask_shoulder_points": int(((mask > 0.0) & (mask <= 0.999)).sum()),
        "max_shaping_delta_hu": shaping_delta_hu,
        "max_smoothed_grade_degrees": float(np.degrees(np.arctan(float(grades.max())))),
        "grade_violations_over_30_deg": len(violations),
        "worst_violation_degrees": max((item.grade_degrees for item in violations), default=0.0),
    }
    return shaped_result, report


def _point_to_route_distance(x: float, y: float, route: Route) -> float:
    best = math.inf
    points = route.points
    for first, second in zip(points[:-1], points[1:]):
        dx = float(second.x) - float(first.x)
        dy = float(second.y) - float(first.y)
        length_squared = dx * dx + dy * dy
        if length_squared <= 0.0:
            best = min(best, math.hypot(x - float(first.x), y - float(first.y)))
            continue
        local = ((x - float(first.x)) * dx + (y - float(first.y)) * dy) / length_squared
        local = min(1.0, max(0.0, local))
        best = min(best, math.hypot(x - (float(first.x) + local * dx), y - (float(first.y) + local * dy)))
    return best


def place_factories(
    field: HeightField,
    placements: tuple[object, ...],
    profile: EmpiresStarterProfile,
) -> dict[str, tuple[float, float, float]]:
    """Deterministically place one vehicle factory per faction.

    Candidates are world-axis offsets from the faction barracks; the first
    candidate that is in bounds, flat, clear of every starter box, and far
    from the road corridor wins.  A missing candidate is a loud failure,
    never a silent skip.
    """

    envelope = FACTORY_HALF_EXTENT_HU + FACTORY_CLEARANCE_HU
    boxes: list[tuple[float, float, float]] = []
    for placement in placements:  # type: ignore[union-attr]
        commander_radius = profile.commander_half_extent_hu + profile.placement_clearance_hu
        building_radius = profile.building_half_extent_hu + profile.placement_clearance_hu
        boxes.append((placement.commander_origin[0], placement.commander_origin[1], commander_radius))
        boxes.append((placement.barracks_origin[0], placement.barracks_origin[1], building_radius))
        boxes.append((placement.refinery_origin[0], placement.refinery_origin[1], building_radius))
    route_points = (
        Point2D(-1400.0, 0.0),
        Point2D(1400.0, 0.0),
    )
    chosen: dict[str, tuple[float, float, float]] = {}
    for placement in placements:  # type: ignore[union-attr]
        faction = placement.faction
        key = "be" if faction is Faction.BE else "nf"
        barracks = placement.barracks_origin
        selected: tuple[float, float, float] | None = None
        for offset_x, offset_y in FACTORY_OFFSETS_HU:
            candidate_x = float(barracks[0]) + offset_x
            candidate_y = float(barracks[1]) + offset_y
            if not (
                -field.world_width_hu / 2.0 + envelope <= candidate_x <= field.world_width_hu / 2.0 - envelope
                and -field.world_height_hu / 2.0 + envelope <= candidate_y <= field.world_height_hu / 2.0 - envelope
            ):
                continue
            if any(
                abs(candidate_x - box_x) < envelope + box_radius
                and abs(candidate_y - box_y) < envelope + box_radius
                for box_x, box_y, box_radius in boxes
            ):
                continue
            fake_route = Route(
                route_id="distance-probe",
                route_type=RouteType.MAIN,
                points=route_points,
                width_hu=ROAD_WIDTH_HU,
                start_endpoint=RouteEndpoint.base(Faction.BE),
                end_endpoint=RouteEndpoint.base(Faction.NF),
            )
            if _point_to_route_distance(candidate_x, candidate_y, fake_route) < FACTORY_MIN_ROUTE_DISTANCE_HU:
                continue
            samples = [
                field.sample_world(candidate_x + dx, candidate_y + dy)
                for dx, dy in (
                    (0.0, 0.0),
                    (-FACTORY_HALF_EXTENT_HU, -FACTORY_HALF_EXTENT_HU),
                    (-FACTORY_HALF_EXTENT_HU, FACTORY_HALF_EXTENT_HU),
                    (FACTORY_HALF_EXTENT_HU, -FACTORY_HALF_EXTENT_HU),
                    (FACTORY_HALF_EXTENT_HU, FACTORY_HALF_EXTENT_HU),
                )
            ]
            if max(samples) - min(samples) > profile.max_building_height_delta_hu:
                continue
            selected = (candidate_x, candidate_y, float(field.sample_world(candidate_x, candidate_y)))
            break
        if selected is None:
            raise RuntimeError(f"no valid vehicle-factory patch exists for faction {faction.value}")
        boxes.append((selected[0], selected[1], envelope))
        chosen[key] = selected
    return chosen


def _existing_max_id(document: VMFDocument) -> int:
    ids = [document.world.vmf_id]
    ids.extend(solid.vmf_id for solid in document.world.solids)
    ids.extend(side.vmf_id for solid in document.world.solids for side in solid.sides)
    ids.extend(entity.entity_id for entity in document.entities)
    return max(ids)


def append_factories(
    document: VMFDocument,
    field: HeightField,
    factories: dict[str, tuple[float, float, float]],
    yaw_by_faction: dict[str, float],
) -> VMFDocument:
    """Return a copy of the starter document with both factory entities."""

    allocator = DeterministicIdAllocator(first_id=_existing_max_id(document) + 1)
    entities = list(document.entities)
    for key, classname in (("be", "emp_building_imp_vehiclefactory"), ("nf", "emp_building_nf_vehiclefactory")):
        x, y, z = factories[key]
        entities.append(
            VMFEntity(
                entity_id=allocator.allocate(),
                classname=classname,
                properties=(
                    ("spawnflags", "0"),
                    ("origin", " ".join(format_float(value) for value in (x, y, z))),
                    ("targetname", f"tg_{key}_factory"),
                    ("angles", f"0 {format_float(yaw_by_faction[key])} 0"),
                    ("startBuilt", "1"),
                ),
            )
        )
    return replace(document, entities=tuple(entities))


def measure_fidelity(
    document: VMFDocument,
    shaped: HeightField,
    route: Route,
) -> dict[str, dict[str, float]]:
    """Regional export fidelity of the final document (GFID-001 method)."""

    profile = _route_profile()
    mask = road_mask(shaped, route, profile)
    rows, columns = np.nonzero(np.ones_like(mask, dtype=bool))
    world_x = -shaped.world_width_hu / 2.0 + columns * (shaped.world_width_hu / (shaped.grid_width - 1))
    world_y = -shaped.world_height_hu / 2.0 + rows * (shaped.world_height_hu / (shaped.grid_height - 1))
    groups: dict[str, list[tuple[float, float]]] = {"core": [], "shoulder": [], "outside": []}
    for x, y, value in zip(world_x.tolist(), world_y.tolist(), mask.ravel().tolist()):
        if value > 0.999:
            groups["core"].append((float(x), float(y)))
        elif value > 0.0:
            groups["shoulder"].append((float(x), float(y)))
        else:
            groups["outside"].append((float(x), float(y)))
    summary: dict[str, dict[str, float]] = {}
    for name, points in groups.items():
        deviations = compare_points_to_export(shaped, document, points)
        absolute = [float(item.abs_dev_hu) for item in deviations]
        summary[name] = {
            "points": float(len(deviations)),
            "max_abs_dev_hu": float(max(absolute)),
            "mean_abs_dev_hu": float(sum(absolute) / len(absolute)),
        }
    return summary


def _resolve_toolchain() -> tuple[Path, Path]:
    missing: list[str] = []
    if not COMPILER_CANDIDATE.is_file():
        missing.append(f"compiler executable not found: {COMPILER_CANDIDATE} (override with TERRAIN_VBSP)")
    if not (GAME_CANDIDATE / "gameinfo.txt").is_file():
        missing.append(f"game directory without gameinfo.txt: {GAME_CANDIDATE} (override with TERRAIN_EMPIRES_GAME)")
    if not shutil.which(COMPILER_LAUNCHER[0]):
        missing.append(f"launcher not on PATH: {COMPILER_LAUNCHER[0]}")
    if missing:
        raise RuntimeError("; ".join(missing))
    return COMPILER_CANDIDATE, GAME_CANDIDATE


def _compile_warnings(stdout: str) -> list[str]:
    markers = ("qhull precision error", "cannot convert", "**** leaked ****")
    found: list[str] = []
    for line in stdout.splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in markers) and line.strip() not in found:
            found.append(line.strip())
    return found[:20]


def generate(
    output_directory: Path,
    *,
    compile_vbsp: bool = False,
    deploy: bool = False,
) -> dict[str, object]:
    """Build the candidate VMF, optionally compile and deploy it."""

    if output_directory.exists():
        raise RuntimeError(f"refusing to overwrite existing output directory: {output_directory}")
    if deploy and not compile_vbsp:
        raise RuntimeError("deploy requires compile_vbsp so only a fresh BSP is deployed")
    # VBSP runs under Wine: the input path must be absolute, otherwise the
    # Windows-side process resolves the relative VMF path against its own
    # working directory and fails (proven by the earlier classic compiles,
    # which always passed absolute VMF paths).
    output_directory = output_directory.resolve()
    output_directory.mkdir(parents=True)

    authored = build_candidate_state()
    layout_analysis = analyze_layout(authored)
    source_field = HeightField(
        values=base_heightmap_values(CORE_GRID),
        world_width_hu=MAP_WIDTH_HU,
        world_height_hu=MAP_HEIGHT_HU,
        grid_width=CORE_GRID,
        grid_height=CORE_GRID,
    )
    base_terrain = generate_terrain(authored, heightmap=source_field, sampling=GridSampling(CORE_GRID, CORE_GRID))
    shaped_result, road_report = shape_road(authored, base_terrain)
    # D-077: the shaped snapshot becomes the one committed terrain via ReplaceTerrain.
    committed = ReplaceTerrain(shaped_result).apply(authored)
    starter = build_empires_starter_document(
        committed, shaped_result, ROAD_TEST_EXPORT_PROFILE, include_world_hull=False,
    )
    starter_document = starter.require_document()
    route = next(item for item in committed.routes if item.route_id == "road-main")
    factories = place_factories(shaped_result.heightfield, starter.placements, ROAD_TEST_EXPORT_PROFILE)
    yaw_by_faction = {
        ("be" if placement.faction is Faction.BE else "nf"): float(placement.yaw_degrees)  # type: ignore[union-attr]
        for placement in starter.placements
    }
    document = append_factories(starter_document, shaped_result.heightfield, factories, yaw_by_faction)
    fidelity = measure_fidelity(document, shaped_result.heightfield, route)
    wrapper = add_smoke_enclosure(document, shaped_result.heightfield)

    write_vmf_file(document, output_directory / f"{MAP_NAME}.vmf")
    write_vmf_file(wrapper, output_directory / f"{MAP_NAME}_compile_wrapper.vmf")

    displacement_sides = sum(
        side.displacement is not None for solid in document.world.solids for side in solid.sides
    )
    inventory = sorted((entity.classname, 1) for entity in document.entities)
    counts: dict[str, int] = {}
    for classname, _ in inventory:
        counts[classname] = counts.get(classname, 0) + 1
    report: dict[str, object] = {
        "map_name": MAP_NAME,
        "project_state": {
            "map_width_hu": authored.map_width_hu,
            "map_height_hu": authored.map_height_hu,
            "seed": authored.seed,
            "core_grid": CORE_GRID,
            "bases": {"BE": [authored.be_base.x, authored.be_base.y], "NF": [authored.nf_base.x, authored.nf_base.y]},
            "routes": [
                {
                    "route_id": item.route_id,
                    "width_hu": item.width_hu,
                    "points": [[point.x, point.y] for point in item.points],
                }
                for item in authored.routes
            ],
        },
        "layout_analysis": {
            "base_connectivity": layout_analysis.connectivity.base_connectivity,
            "warnings": [warning.code.value for warning in layout_analysis.warnings],
        },
        "budget": {
            "tiles_x": starter.map_size_budget.tiles_x if starter.map_size_budget else None,
            "tiles_y": starter.map_size_budget.tiles_y if starter.map_size_budget else None,
            "tile_width_hu": starter.map_size_budget.tile_width_hu if starter.map_size_budget else None,
            "power": starter.map_size_budget.power if starter.map_size_budget else None,
        },
        "road": road_report,
        "placements": {
            ("be" if placement.faction is Faction.BE else "nf"): {  # type: ignore[union-attr]
                "yaw_degrees": float(placement.yaw_degrees),  # type: ignore[union-attr]
                "commander": [float(value) for value in placement.commander_origin],  # type: ignore[union-attr]
                "barracks": [float(value) for value in placement.barracks_origin],  # type: ignore[union-attr]
                "refinery": [float(value) for value in placement.refinery_origin],  # type: ignore[union-attr]
                "factory": [float(value) for value in factories["be" if placement.faction is Faction.BE else "nf"]],  # type: ignore[union-attr]
            }
            for placement in starter.placements
        },
        "computed_geometry": {
            "terrain_solids": len(document.world.solids),
            "terrain_displacement_sides": displacement_sides,
            "entity_count": len(document.entities),
            "entity_inventory": counts,
            "compile_wrapper_solids": len(wrapper.world.solids),
        },
        "terrain": {
            "min_height_hu": shaped_result.min_height_hu,
            "max_height_hu": shaped_result.max_height_hu,
        },
        "fidelity": fidelity,
        "artifacts": {
            "candidate_vmf": f"{MAP_NAME}.vmf",
            "compile_wrapper_vmf": f"{MAP_NAME}_compile_wrapper.vmf",
        },
        "compile": {"status": "not_run", "measured": False},
        "runtime": {"status": "not_run", "measured": False},
        "notes": [
            "Road geometry comes exclusively from core/terrain/road.py apply_road(); the base relief is a deterministic analytic heightmap committed through generate_terrain.",
            "max_grade_degrees is a report-only diagnostic; it never reshapes the profile and proves no vehicle traversability.",
            "Vehicle factories are a tool-level test extension with FGD-verified Empires classes; the starter defaults are untouched.",
            "A successful VBSP return code proves no correct vehicle collision; only a manual drive test can confirm traversability.",
        ],
    }
    if compile_vbsp:
        compiler, game = _resolve_toolchain()
        service = VBSPCompileService()
        request = VBSPCompileRequest(
            input_vmf_path=output_directory / f"{MAP_NAME}_compile_wrapper.vmf",
            compiler_executable=compiler,
            game_path=game,
            launcher=COMPILER_LAUNCHER,
            timeout_seconds=COMPILE_TIMEOUT_SECONDS,
            working_directory=output_directory,
        )
        result = service.compile(request)
        compile_report: dict[str, object] = {
            "status": "success" if result.success else "failed",
            "measured": True,
            "command": [str(part) for part in result.command],
            "return_code": result.return_code,
            "stage": result.stage.value if hasattr(result.stage, "value") else str(result.stage),
            "duration_seconds": result.duration_seconds,
            "bsp_bytes": result.output_bsp_path.stat().st_size if result.output_bsp_path is not None else None,
            "bsp_path": str(result.output_bsp_path) if result.output_bsp_path is not None else None,
            "warnings": _compile_warnings(result.stdout),
            "diagnostics": [asdict(item) for item in result.diagnostics],
        }
        (output_directory / "vbsp.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        (output_directory / "vbsp_result.json").write_text(
            json.dumps(compile_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if result.success and result.output_bsp_path is not None:
            inspection = _inspect_bsp(result.output_bsp_path)
            compile_report["bsp_entities"] = inspection
            (output_directory / "vbsp_result.json").write_text(
                json.dumps(compile_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        report["compile"] = compile_report
        if not result.success:
            (output_directory / "candidate_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            raise RuntimeError(f"VBSP compile failed with return code {result.return_code}")
    if deploy:
        compile_report = report["compile"]
        assert isinstance(compile_report, dict) and compile_report.get("status") == "success"
        bsp_source = Path(str(compile_report["bsp_path"]))
        maps_directory = GAME_CANDIDATE / "maps"
        bsp_target = maps_directory / f"{MAP_NAME}.bsp"
        if bsp_target.exists():
            raise RuntimeError(f"refusing to overwrite existing deployed map: {bsp_target}")
        shutil.copyfile(bsp_source, bsp_target)
        report["deploy"] = {"status": "deployed", "bsp_path": str(bsp_target), "bsp_bytes": bsp_target.stat().st_size}
    (output_directory / "candidate_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _inspect_bsp(path: Path) -> dict[str, object]:
    """Read the compiled BSP entity lump with the existing offline inspector."""

    from tools.runtime_smoke import inspect_bsp_entities

    inspection = inspect_bsp_entities(path)
    return {
        "valid": inspection.valid,
        "entity_counts": [list(item) for item in inspection.entity_counts],
        "diagnostic": None
        if inspection.diagnostic is None
        else {"code": inspection.diagnostic.code, "message": inspection.diagnostic.message},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="new isolated candidate output directory")
    parser.add_argument("--compile", dest="compile_vbsp", action="store_true", help="compile the wrapper with the existing VBSP toolchain")
    parser.add_argument("--deploy", action="store_true", help="deploy the fresh BSP into the local Empires maps directory (requires --compile)")
    args = parser.parse_args(argv)
    try:
        report = generate(args.output_dir, compile_vbsp=args.compile_vbsp, deploy=args.deploy)
    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    geometry = report["computed_geometry"]
    assert isinstance(geometry, dict)
    print(f"{report['map_name']}: {geometry['terrain_solids']} terrain solids, {geometry['entity_count']} entities")
    compile_report = report["compile"]
    assert isinstance(compile_report, dict)
    if compile_report.get("measured"):
        print(f"compile: {compile_report['status']} rc={compile_report['return_code']} in {compile_report['duration_seconds']:.1f}s")
    deploy_report = report.get("deploy")
    if isinstance(deploy_report, dict):
        print(f"deployed: {deploy_report['bsp_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
