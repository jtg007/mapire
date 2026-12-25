#!/usr/bin/env python3
"""Deterministic headless laptop-performance baseline benchmark for Mapire.

Measures wall-clock latency (Median & P95 in ms, with ``tracemalloc`` disabled so
pure-Python loops are never distorted) and per-operation Peak-RAM delta (MB,
measured in a dedicated ``tracemalloc`` pass that also tracks NumPy allocations)
on realistic heavy-duty scenarios:

1. 22k x 16k HU (22528 x 16384, 257 x 193 grid) terrain generation + dense prop
   layout + tactical analyses (reachability/corridors, slope bands, sightlines,
   rush timing).
2. Scene-BVH construction (monolithic & split static/displacement CompositeBVH) +
   2,000 sequential 3D raycast / entity-pick / OBB / AABB / gizmo / ground queries.
3. Live sculpt / displacement updates including prop & prefab regrounding
   (procedural sculpt tick + 3D mesh/instance regrounding; VMF live displacement
   dab + commit with CompositeBVH Z-refit & automatic entity regrounding).
4. Large power-3 VMF import (``load_vmf_scene``), ``.mapire.json`` sidecar
   save/load/merge, non-destructive VMF merge-export (``export_vmf_with_overlay``),
   and pure-Python raw VMF syntax scan (``parse_vmf_text``).
5. Pure-Python/NumPy VTF v7.2 mipmap encoding (``encode_vtf_dxt1_mipmapped``,
   ``encode_vtf_bgra8888_mipmapped``, ``compute_ssbump_from_albedo``) at
   2048x2048 (+ 1024x1024 reference) for future ``.glb`` PBR asset imports.

Runs 100 % offline on Windows and Linux without external game installations.
"""

from __future__ import annotations

import os
import sys

# Pin BLAS / OpenMP to 1 thread by default BEFORE importing NumPy so measurements
# expose single-core laptop thermal-throttling pressure deterministically.
if "--allow-multithread" not in sys.argv:
    for _env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_env_key, "1")

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import platform
import tempfile
import time
import tracemalloc
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core import (  # noqa: E402
    AnalysisSettings,
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    GridSampling,
    HeightField,
    Junction,
    ManualProp,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from core.analysis.rush_timing import analyze_rush_timing  # noqa: E402
from core.analysis.sightlines import analyze_sightlines  # noqa: E402
from core.analysis.slope_band import measure_slope_band  # noqa: E402
from core.analysis.terrain_analyzer import analyze_terrain  # noqa: E402
from core.block_zones import VmfBlockVolume  # noqa: E402
from core.mprefab import (  # noqa: E402
    MprefabDefinition,
    MprefabInstance,
    VmfMprefabInstance,
    upsert_vmf_mprefab,
)
from core.props import PropSettings, manual_prop_placements, propose_props  # noqa: E402
from core.scene import (  # noqa: E402
    CompositeBVH,
    TriangleBVH,
    VmfOverlayDocument,
    VmfOverlaySceneBackend,
    get_entity_pick_index_3d,
    hit_test_transform_gizmo,
    hit_test_vmf_non_entity_3d,
    load_overlay_sidecar,
    save_overlay_sidecar,
)
from core.scene.overlay import AddedEntity, VmfOverlayRoute  # noqa: E402
from core.scene.vmf_reground import commit_displacement_preview_with_reground  # noqa: E402
from core.scene.vmf_structures import VmfBrushStructure, upsert_vmf_structure  # noqa: E402
from core.structures import StructureKind, create_structure  # noqa: E402
from core.terrain.sculpt import SculptKind, SculptStroke, apply_sculpt_strokes  # noqa: E402
from source.empires_starter import write_empires_starter_file  # noqa: E402
from source.preview_assets import reground_prop_instances_in_aabb, resolve_prop_instances  # noqa: E402
from source.procedural_textures import encode_vtf_bgra8888_mipmapped  # noqa: E402
from source.skybox_assets import gui_starter_profile  # noqa: E402
from source.texture_synthesis import compute_ssbump_from_albedo, encode_vtf_dxt1_mipmapped  # noqa: E402
from source.vmf.raw_parser import parse_vmf_text  # noqa: E402
from source.vmf_scene.exporter import export_vmf_with_overlay  # noqa: E402
from source.vmf_scene.loader import load_vmf_scene  # noqa: E402
from ui.gl_scene_3d import pack_prop_instance_buffer  # noqa: E402
from ui.mesh_3d import build_prop_mesh, build_terrain_mesh, reground_prop_mesh_in_aabb  # noqa: E402
from ui.sculpt_controller_3d import compute_strokes_aabb  # noqa: E402

MAP_WIDTH_HU = 22528.0
MAP_HEIGHT_HU = 16384.0
HEAVY_SAMPLING = GridSampling(grid_width=257, grid_height=193)
DEFAULT_SEED = 77
DEFAULT_QUERY_COUNT = 2000


@dataclass(frozen=True)
class BenchmarkEntry:
    """Single measured hotspot metric."""

    group: str
    name: str
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    peak_ram_mb: float
    iterations: int
    unit_note: str = ""
    per_op_us: float | None = None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _measure(
    group: str,
    name: str,
    fn: Callable[[], Any],
    *,
    iters: int,
    warmup: int,
    unit_note: str = "",
    op_divisor: int | None = None,
    prepare: Callable[[], None] | None = None,
) -> tuple[BenchmarkEntry, Any]:
    """Measure timing (without tracemalloc) and peak RAM delta (dedicated tracemalloc pass)."""

    last_result: Any = None
    for _ in range(max(0, int(warmup))):
        if prepare is not None:
            prepare()
        last_result = fn()

    samples_ms: list[float] = []
    for _ in range(max(1, int(iters))):
        if prepare is not None:
            prepare()
        t0 = time.perf_counter()
        last_result = fn()
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)

    samples_ms.sort()
    median_ms = _percentile(samples_ms, 50.0)
    p95_ms = _percentile(samples_ms, 95.0)

    if prepare is not None:
        prepare()
    gc.collect()
    tracemalloc.start()
    try:
        start_cur, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        last_result = fn()
        _end_cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_delta_mb = max(0.0, (peak_bytes - start_cur) / (1024.0 * 1024.0))

    per_op_us = (median_ms * 1000.0 / op_divisor) if (op_divisor and op_divisor > 0) else None
    entry = BenchmarkEntry(
        group=group,
        name=name,
        median_ms=round(median_ms, 3),
        p95_ms=round(p95_ms, 3),
        min_ms=round(samples_ms[0], 3),
        max_ms=round(samples_ms[-1], 3),
        peak_ram_mb=round(peak_delta_mb, 2),
        iterations=max(1, int(iters)),
        unit_note=unit_note,
        per_op_us=round(per_op_us, 2) if per_op_us is not None else None,
    )
    return entry, last_result


def build_heavy_project_state(seed: int = DEFAULT_SEED) -> ProjectState:
    """Build a deterministic 22528 x 16384 HU canyon map with dense props, brushes, and prefabs."""

    rng = np.random.default_rng(int(seed) + 101)
    be_base = Base(Faction.BE, -8600.0, 0.0)
    nf_base = Base(Faction.NF, 8600.0, 0.0)
    junctions = (
        Junction("junction-west", -4200.0, 2200.0),
        Junction("junction-center", 0.0, 0.0),
        Junction("junction-east", 4200.0, -2200.0),
    )
    resources = (
        Resource("resource-01", -6400.0, -2400.0), Resource("resource-02", -5800.0, 2600.0),
        Resource("resource-03", -2600.0, -2900.0), Resource("resource-04", -2100.0, 2700.0),
        Resource("resource-05", 2100.0, -2700.0), Resource("resource-06", 2600.0, 2900.0),
        Resource("resource-07", 5800.0, -2600.0), Resource("resource-08", 6400.0, 2400.0),
    )
    build_plots = (
        BuildPlot(plot_id="plot-be-1", x=-7800.0, y=2100.0, radius_hu=1408.0, faction=Faction.BE),
        BuildPlot(plot_id="plot-be-2", x=-5200.0, y=200.0, radius_hu=1408.0, faction=Faction.BE),
        BuildPlot(plot_id="plot-nf-1", x=7800.0, y=-2100.0, radius_hu=1408.0, faction=Faction.NF),
        BuildPlot(plot_id="plot-nf-2", x=5200.0, y=-200.0, radius_hu=1408.0, faction=Faction.NF),
    )
    ep = RouteEndpoint
    routes = (
        Route("main-west", RouteType.MAIN, (Point2D(-8600.0, 0.0), Point2D(-6500.0, 950.0), Point2D(-4200.0, 2200.0)), 1280.0, ep(EndpointKind.BASE, "BE"), ep(EndpointKind.JUNCTION, "junction-west")),
        Route("main-center-w", RouteType.MAIN, (Point2D(-4200.0, 2200.0), Point2D(-1900.0, 1450.0), Point2D(0.0, 0.0)), 1280.0, ep(EndpointKind.JUNCTION, "junction-west"), ep(EndpointKind.JUNCTION, "junction-center")),
        Route("main-center-e", RouteType.MAIN, (Point2D(0.0, 0.0), Point2D(1900.0, -1450.0), Point2D(4200.0, -2200.0)), 1280.0, ep(EndpointKind.JUNCTION, "junction-center"), ep(EndpointKind.JUNCTION, "junction-east")),
        Route("main-east", RouteType.MAIN, (Point2D(4200.0, -2200.0), Point2D(6500.0, -950.0), Point2D(8600.0, 0.0)), 1280.0, ep(EndpointKind.JUNCTION, "junction-east"), ep(EndpointKind.BASE, "NF")),
        Route("flank-north", RouteType.SIDE, (Point2D(-4200.0, 2200.0), Point2D(-1200.0, 4600.0), Point2D(2600.0, 2900.0), Point2D(6400.0, 2400.0), Point2D(8600.0, 0.0)), 640.0, ep(EndpointKind.JUNCTION, "junction-west"), ep(EndpointKind.BASE, "NF")),
        Route("flank-south", RouteType.SIDE, (Point2D(-8600.0, 0.0), Point2D(-6400.0, -2400.0), Point2D(-2600.0, -2900.0), Point2D(1200.0, -4600.0), Point2D(4200.0, -2200.0)), 640.0, ep(EndpointKind.BASE, "BE"), ep(EndpointKind.JUNCTION, "junction-east")),
    )
    struct_kinds = (StructureKind.BUNKER, StructureKind.RETAINING_WALL, StructureKind.BRIDGE)
    structures = tuple(
        create_structure(
            f"struct-{i + 1:02d}",
            struct_kinds[i % 3],
            float(-7600.0 + (i % 9) * 1900.0),
            float(-4800.0 + (i // 9) * 3200.0),
            yaw_degrees=float((i * 37) % 360),
            faction=Faction.BE if i % 2 == 0 else Faction.NF,
        )
        for i in range(36)
    )
    mprefab_defs = tuple(
        MprefabDefinition(
            asset_id=f"bench_fortress_piece_{k:02d}",
            bundle_path=f"prefabs/bench_fortress_piece_{k:02d}.mprefab",
            model_path=f"models/mapire_custom/bench_fortress_piece_{k:02d}/bench_fortress_piece_{k:02d}.mdl",
            bounds_min_hu=(-192.0, -128.0, 0.0),
            bounds_max_hu=(192.0, 128.0, 256.0),
        )
        for k in range(4)
    )
    mprefab_instances = tuple(
        MprefabInstance(
            instance_id=f"mp-{i + 1:03d}",
            asset_id=mprefab_defs[i % 4].asset_id,
            x=float(-7800.0 + (i % 8) * 2220.0),
            y=float(-5100.0 + (i // 8) * 3400.0),
            yaw_degrees=float((i * 45) % 360),
        )
        for i in range(32)
    )
    prop_kinds = ("tree", "tree_small", "rock_large", "rock_medium", "bush", "cliff_rock")
    manual_props = tuple(
        ManualProp(
            prop_id=f"mprop-{i + 1:03d}",
            kind_id=prop_kinds[i % 6],
            x=float(rng.uniform(-9600.0, 9600.0)),
            y=float(rng.uniform(-6600.0, 6600.0)),
            yaw_degrees=float(rng.uniform(0.0, 360.0)),
            variant=int(i % 3),
        )
        for i in range(450)
    )
    return ProjectState(
        map_name="bench_hotspot_22k16k",
        map_width_hu=MAP_WIDTH_HU,
        map_height_hu=MAP_HEIGHT_HU,
        seed=int(seed),
        be_base=be_base,
        nf_base=nf_base,
        resources=resources,
        junctions=junctions,
        build_plots=build_plots,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
        terrain_analysis_settings=AnalysisSettings(max_slope_degrees=32.0),
        manual_props=manual_props,
        structures=structures,
        mprefab_definitions=mprefab_defs,
        mprefab_instances=mprefab_instances,
    )


def _build_rich_vmf_overlay(backend: VmfOverlaySceneBackend, seed: int) -> VmfOverlayDocument:
    """Populate a realistic heavy VMF sidecar overlay (moves, KVs, added props, brushes, prefabs, zones)."""

    rng = np.random.default_rng(int(seed) + 303)
    doc = backend.overlay
    base_props = [o for o in backend.objects.active_objects() if o.hammer_id is not None and o.kind == "prop"]

    for idx, obj in enumerate(base_props[:60]):
        assert obj.hammer_id is not None
        doc = doc.with_entity_move(
            obj.hammer_id,
            origin=(round(obj.origin[0] + 16.0, 2), round(obj.origin[1] - 12.0, 2), round(obj.origin[2], 2)),
            angles=(0.0, round((obj.angles[1] + 22.5) % 360.0, 2), 0.0),
        )
        if idx < 30:
            doc = doc.with_entity_set_kv(obj.hammer_id, {"fademaxdist": "6500", "fademindist": "4800"})
    for obj in base_props[60:75]:
        assert obj.hammer_id is not None
        doc = doc.with_entity_delete(obj.hammer_id)

    bounds = backend.surface.bounds

    def _gz(x: float, y: float) -> float:
        hit = backend.surface.sample_ground(x, y)
        return float(hit.z) if hit is not None else float(bounds.center_z)

    for i in range(120):
        px = float(rng.uniform(bounds.min_x * 0.72, bounds.max_x * 0.72))
        py = float(rng.uniform(bounds.min_y * 0.72, bounds.max_y * 0.72))
        doc = doc.with_added_entity(
            AddedEntity(
                entity_id=f"bench_add_{i + 1:03d}",
                classname="prop_static",
                origin=(round(px, 2), round(py, 2), round(_gz(px, py), 2)),
                angles=(0.0, float((i * 29) % 360), 0.0),
                model="models/props_foliage/tree_pine04.mdl",
                keyvalues=(("solid", "6"), ("fademaxdist", "7200")),
                kind="prop",
            )
        )
    for i in range(24):
        sx, sy = float(-7200.0 + (i % 6) * 2880.0), float(-4500.0 + (i // 6) * 3000.0)
        doc = upsert_vmf_structure(
            doc,
            VmfBrushStructure(
                structure_id=f"vmf_struct_{i + 1:02d}",
                kind="bunker" if i % 2 == 0 else "retaining_wall",
                origin=(sx, sy, _gz(sx, sy)),
                yaw_degrees=float((i * 30) % 360),
                length_hu=384.0,
                width_hu=256.0,
                height_hu=192.0,
            ),
        )
    for i in range(32):
        mx, my = float(-7600.0 + (i % 8) * 2170.0), float(-4800.0 + (i // 8) * 3200.0)
        doc = upsert_vmf_mprefab(
            doc,
            VmfMprefabInstance(
                instance_id=f"vmf_mp_{i + 1:02d}",
                asset_id=f"bench_fortress_piece_{i % 4:02d}",
                bundle_path=f"prefabs/bench_fortress_piece_{i % 4:02d}.mprefab",
                model_path=f"models/mapire_custom/bench_fortress_piece_{i % 4:02d}/bench_fortress_piece_{i % 4:02d}.mdl",
                origin=(mx, my, _gz(mx, my)),
                angles=(0.0, float((i * 35) % 360), 0.0),
                bounds_min_hu=(-192.0, -128.0, 0.0),
                bounds_max_hu=(192.0, 128.0, 256.0),
            ),
        )
    vols = tuple(
        VmfBlockVolume(
            volume_id=f"block_{i + 1:03d}",
            bounds_min=(-6000.0 + i * 1100.0, -3000.0 + (i % 2) * 3000.0, float(bounds.min_z)),
            bounds_max=(-5300.0 + i * 1100.0, -2200.0 + (i % 2) * 3000.0, float(bounds.max_z) + 256.0),
            material="tools/toolsclip",
            label=f"Bench Clip {i + 1}",
        )
        for i in range(12)
    )
    doc = doc.with_block_volumes(vols)
    for r in range(4):
        y0 = -3600.0 + r * 2400.0
        doc = doc.with_route(
            VmfOverlayRoute(
                route_id=f"bench_route_{r + 1:02d}",
                points=((-7200.0, y0), (-2400.0, y0 + 600.0), (2400.0, y0 - 600.0), (7200.0, y0)),
                width_hu=512.0,
                add_decal=True,
                paint_blend_alpha=False,
            )
        )
    return doc


def _build_synthetic_texture_2048(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic high-frequency 2048x2048 RGB + RGBA PBR-like test textures."""

    rng = np.random.default_rng(int(seed) + 505)
    coords = np.linspace(0.0, 2.0 * math.pi, 2048, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    w1 = np.sin(xx * 7.0 + np.cos(yy * 5.0)) * 0.5 + 0.5
    w2 = np.cos(yy * 13.0 - xx * 9.0) * 0.5 + 0.5
    grain = rng.integers(-28, 29, size=(2048, 2048, 3), dtype=np.int16)
    rgb = np.stack((70.0 + 115.0 * w1 + 35.0 * w2, 80.0 + 95.0 * w2 + 40.0 * w1, 55.0 + 90.0 * (1.0 - w1) + 45.0 * w2), axis=-1)
    rgb_u8 = np.clip(np.round(rgb).astype(np.int16) + grain, 0, 255).astype(np.uint8)
    rgba_u8 = np.empty((2048, 2048, 4), dtype=np.uint8)
    rgba_u8[..., :3] = rgb_u8
    rgba_u8[..., 3] = np.clip(np.round((0.15 + 0.85 * w1 * w2) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb_u8), np.ascontiguousarray(rgba_u8)


def _cpu_model_string() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _build_query_rays(
    bounds: Any, query_count: int, seed: int
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], list[tuple[float, float]]]:
    q_rng = np.random.default_rng(int(seed) + 707)
    tx = q_rng.uniform(bounds.min_x * 0.80, bounds.max_x * 0.80, size=query_count)
    ty = q_rng.uniform(bounds.min_y * 0.80, bounds.max_y * 0.80, size=query_count)
    tz = np.full(query_count, float(bounds.min_z), dtype=np.float64)
    ox = tx + q_rng.uniform(-2200.0, 2200.0, size=query_count)
    oy = ty + q_rng.uniform(-2200.0, 2200.0, size=query_count)
    oz = np.full(query_count, float(bounds.max_z) + 2600.0, dtype=np.float64)
    dx, dy, dz = tx - ox, ty - oy, tz - oz
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv
    dy *= inv
    dz *= inv
    rays = [((float(ox[i]), float(oy[i]), float(oz[i])), (float(dx[i]), float(dy[i]), float(dz[i]))) for i in range(query_count)]
    xy_pts = [(float(tx[i]), float(ty[i])) for i in range(query_count)]
    return rays, xy_pts


def run_benchmark(
    *,
    iters: int = 5,
    warmup: int = 1,
    seed: int = DEFAULT_SEED,
    query_count: int = DEFAULT_QUERY_COUNT,
    selected_groups: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Execute the deterministic laptop hotspot suite and return structured results."""

    def want(group_id: str) -> bool:
        return selected_groups is None or group_id in selected_groups

    entries: list[BenchmarkEntry] = []

    def record(
        group: str,
        name: str,
        fn: Callable[[], Any],
        *,
        unit_note: str = "",
        op_divisor: int | None = None,
        prepare: Callable[[], None] | None = None,
    ) -> Any:
        entry, result = _measure(
            group, name, fn, iters=iters, warmup=warmup, unit_note=unit_note, op_divisor=op_divisor, prepare=prepare
        )
        entries.append(entry)
        return result

    scenario_meta: dict[str, Any] = {
        "map_width_hu": MAP_WIDTH_HU,
        "map_height_hu": MAP_HEIGHT_HU,
        "seed": int(seed),
        "query_count": int(query_count),
    }

    state = build_heavy_project_state(seed=seed)
    terrain_res = None
    proposed_props: tuple[Any, ...] = ()

    # Group 1: Terrain & Tactical Analysis
    if want("1") or want("2") or want("3") or want("4"):
        terrain_res = (
            record(
                "1_terrain_analysis",
                "1a. terrain_generate_22k16k",
                lambda: generate_terrain(state, sampling=HEAVY_SAMPLING),
                unit_note=f"22528x16384 ({HEAVY_SAMPLING.grid_width}x{HEAVY_SAMPLING.grid_height})",
            )
            if want("1")
            else generate_terrain(state, sampling=HEAVY_SAMPLING)
        )
        hf = terrain_res.heightfield
        scenario_meta["heightfield_grid"] = f"{hf.grid_width}x{hf.grid_height}"
        scenario_meta["heightfield_cells"] = int(hf.grid_width * hf.grid_height)
        prop_settings = PropSettings(density=1.0)
        if want("1"):
            proposed_props = record("1_terrain_analysis", "1b. prop_placement_dense", lambda: propose_props(state, hf, prop_settings), unit_note="density=1.0")
            record("1_terrain_analysis", "1c. analysis_reachability_corridors", lambda: analyze_terrain(state, terrain_res, settings=state.terrain_analysis_settings), unit_note="slope+BFS+corridors")
            record("1_terrain_analysis", "1d. analysis_slope_bands", lambda: measure_slope_band(state, hf), unit_note="reachable slope bands")
            record("1_terrain_analysis", "1e. analysis_sightlines", lambda: analyze_sightlines(state, terrain_res), unit_note="120 rays/observer")
            record("1_terrain_analysis", "1f. analysis_rush_timing", lambda: analyze_rush_timing(state, terrain=terrain_res), unit_note="graph+route reachability")
        else:
            proposed_props = propose_props(state, hf, prop_settings)

        scenario_meta.update(
            procedural_props_count=len(proposed_props),
            manual_props_count=len(state.manual_props),
            structures_count=len(state.structures),
            mprefabs_count=len(state.mprefab_instances),
        )

    # Groups 2, 3, 4: Heavy power-3 VMF fixture
    with tempfile.TemporaryDirectory(prefix="mapire_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if want("2") or want("3") or want("4"):
            assert terrain_res is not None
            state_committed = replace(state, terrain_result=terrain_res)
            heavy_profile = replace(
                gui_starter_profile(state_committed),
                terrain_power=3,
                terrain_tile_target_width_hu=1024.0,
                align_to_core_grid=True,
                prop_density=1.0,
            )
            vmf_path = tmp_dir / "bench_heavy_22k16k.vmf"
            write_empires_starter_file(state_committed, terrain_res, vmf_path, profile=heavy_profile, overwrite=True)
            vmf_size_mb = vmf_path.stat().st_size / (1024.0 * 1024.0)
            vmf_text = vmf_path.read_text(encoding="utf-8")

            backend = load_vmf_scene(vmf_path)
            base_scene = backend.base_data
            rich_overlay = _build_rich_vmf_overlay(backend, seed=seed)
            backend.replace_overlay(rich_overlay, reset_history=True)
            mesh = backend.surface.bvh.mesh
            scenario_meta.update(
                vmf_size_mb=round(vmf_size_mb, 2),
                vmf_triangles=int(mesh.triangle_count),
                vmf_vertices=int(mesh.vertices.shape[0]),
                vmf_displacements=int(base_scene.stats.displacements),
                vmf_solids=int(base_scene.stats.world_brushes + base_scene.stats.detail_brushes),
                vmf_entities=len(backend.objects.active_objects()),
            )

            # Group 2: BVH Build + 2,000 Queries
            if want("2"):
                record("2_bvh_queries", "2a. bvh_build_monolithic", lambda: TriangleBVH(mesh), unit_note=f"{mesh.triangle_count:,} tris")
                comp_bvh = record("2_bvh_queries", "2b. bvh_build_composite", lambda: CompositeBVH.from_mesh(mesh), unit_note="static+disp split")
                rays, xy_pts = _build_query_rays(comp_bvh.bounds, query_count, seed=seed)
                pick_idx = get_entity_pick_index_3d(backend)
                active_ov = backend.overlay
                mid_z = float(comp_bvh.bounds.center_z)
                gizmo_pivot = (0.0, 0.0, mid_z + 128.0)

                record("2_bvh_queries", f"2c. queries_{query_count}_bvh_raycast", lambda: sum(1 for ro, rd in rays if comp_bvh.raycast(ro, rd, 240000.0) is not None), unit_note=f"{query_count} 3D surface rays", op_divisor=query_count)
                record("2_bvh_queries", f"2d. queries_{query_count}_entity_pick_3d", lambda: sum(1 for ro, rd in rays if pick_idx.pick_ray(ro, rd, show_props=True) is not None), unit_note=f"{pick_idx.entity_count} entities sphere-pick", op_divisor=query_count)
                record("2_bvh_queries", f"2e. queries_{query_count}_non_entity_obb", lambda: sum(1 for ro, rd in rays if hit_test_vmf_non_entity_3d(active_ov, ro, rd) is not None), unit_note="24 structs + 32 mprefabs + 12 vols", op_divisor=query_count)
                record("2_bvh_queries", f"2f. queries_{query_count}_bvh_aabb_check", lambda: sum(1 for px, py in xy_pts if comp_bvh.query_aabb_obstructions(px - 96.0, py - 96.0, mid_z + 8.0, px + 96.0, py + 96.0, mid_z + 136.0, ground_z=mid_z, origin_x=px, origin_y=py)[0]), unit_note="collision ghost AABB/BVH", op_divisor=query_count)
                record("2_bvh_queries", f"2g. queries_{query_count}_gizmo_hit_test", lambda: sum(1 for ro, rd in rays if hit_test_transform_gizmo(ro, rd, gizmo_pivot, 280.0) is not None), unit_note="universal 3D gizmo hover", op_divisor=query_count)
                record("2_bvh_queries", f"2h. queries_{query_count}_bvh_sample_ground", lambda: sum(1 for px, py in xy_pts if comp_bvh.sample_ground(px, py) is not None), unit_note="vertical multi-level ground", op_divisor=query_count)

            # Group 3: Live Sculpt + Regrounding
            if want("3"):
                assert terrain_res is not None
                hf = terrain_res.heightfield
                placements = tuple(proposed_props) + manual_prop_placements(state_committed)
                prop_mesh = build_prop_mesh(hf, placements)
                prop_groups: dict[str, list[Any]] = {}
                for inst in resolve_prop_instances(state_committed, hf, heavy_profile, placements):
                    prop_groups.setdefault(inst.model_path, []).append(inst)

                stroke_pts = tuple(Point2D(-1800.0 + i * 190.0, -900.0 + math.sin(i * 0.35) * 450.0) for i in range(20))
                strokes = (SculptStroke(SculptKind.RAISE, stroke_pts, radius_hu=1152.0, strength=140.0),)
                aff_aabb = compute_strokes_aabb(strokes)

                def _run_proc_sculpt_tick() -> int:
                    new_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, strokes)
                    preview_hf = HeightField(new_vals, hf.world_width_hu, hf.world_height_hu, hf.grid_width, hf.grid_height, hf.origin_x_hu, hf.origin_y_hu, unsculpted_values=hf.unsculpted_values)
                    tmesh = build_terrain_mesh(preview_hf)
                    reground_prop_mesh_in_aabb(prop_mesh, preview_hf, placements, aff_aabb)
                    updated_groups, changed = reground_prop_instances_in_aabb(state_committed, preview_hf, heavy_profile, placements, prop_groups, aff_aabb)
                    packed = sum(pack_prop_instance_buffer(updated_groups[mp]).shape[0] for mp in changed if updated_groups.get(mp))
                    return tmesh.vertex_count + packed

                record("3_sculpt_reground", "3a. proc_sculpt_tick_mesh_reground", _run_proc_sculpt_tick, unit_note=f"20-pt stroke + mesh + {len(placements)} props")

                dab_backend = VmfOverlaySceneBackend(base_scene)
                dab_backend.replace_overlay(rich_overlay, reset_history=True)
                disp_eng = dab_backend.displacement_engine

                def _run_vmf_dab() -> int:
                    changed = disp_eng.apply_brush("raise", 0.0, 0.0, radius_hu=1280.0, strength=96.0, falloff="soft")
                    verts, _norms, _alphas = disp_eng.current_channels_readonly()
                    return int(verts.shape[0]) if changed else 0

                record("3_sculpt_reground", "3b. vmf_sculpt_live_dab_channels", _run_vmf_dab, prepare=lambda: disp_eng.load_overlay_deltas(()), unit_note="in-place brush + seam stitch")

                def _prepare_commit() -> None:
                    nonlocal dab_backend
                    dab_backend = VmfOverlaySceneBackend(base_scene)
                    dab_backend.replace_overlay(rich_overlay, reset_history=True)
                    for step in range(5):
                        dab_backend.preview_displacement_brush("raise", -1200.0 + step * 600.0, -400.0 + step * 200.0, radius_hu=1536.0, strength=96.0, falloff="soft")

                reground_cnt = record(
                    "3_sculpt_reground",
                    "3c. vmf_sculpt_commit_and_reground",
                    lambda: commit_displacement_preview_with_reground(dab_backend, reground_objects=True)[1].regrounded_count,
                    prepare=_prepare_commit,
                    unit_note="BVH Z-refit + HF patch + auto-reground",
                )
                scenario_meta["vmf_regrounded_entities"] = int(reground_cnt)

            # Group 4: VMF Import / Sidecar / Export
            if want("4"):
                record("4_vmf_io", "4a. vmf_import_load_scene", lambda: load_vmf_scene(vmf_path), unit_note=f"{vmf_size_mb:.1f} MB VMF -> BVH+HF")
                sidecar_path = tmp_dir / "bench_heavy_22k16k.mapire.json"
                merge_backend = VmfOverlaySceneBackend(base_scene)

                def _run_sidecar_roundtrip() -> int:
                    save_overlay_sidecar(rich_overlay, sidecar_path)
                    loaded_doc = load_overlay_sidecar(sidecar_path)
                    return len(merge_backend.replace_overlay(loaded_doc, reset_history=True).conflicts)

                record("4_vmf_io", "4b. vmf_sidecar_save_load_merge", _run_sidecar_roundtrip, unit_note=".mapire.json + reconcile")
                out_vmf_path = tmp_dir / "bench_heavy_22k16k_mapire.vmf"
                record("4_vmf_io", "4c. vmf_export_with_overlay", lambda: export_vmf_with_overlay(vmf_path, rich_overlay, output_vmf_path=out_vmf_path), unit_note="non-destructive merge+write")
                record("4_vmf_io", "4d. vmf_raw_parser_scan", lambda: parse_vmf_text(vmf_text), unit_note=f"pure-Py tokenizer ({vmf_size_mb:.1f} MB)")

    # Group 5: VTF Mipmap Encoding (2048x2048)
    if want("5"):
        rgb_2048, rgba_2048 = _build_synthetic_texture_2048(seed=seed)
        rgb_1024 = np.ascontiguousarray(rgb_2048[::2, ::2])
        scenario_meta["vtf_test_texture"] = "2048x2048 RGB/RGBA (+ 1024x1024 ref)"
        dxt1_bytes = record("5_vtf_encoding", "5a. vtf_dxt1_mipmapped_2048", lambda: encode_vtf_dxt1_mipmapped(rgb_2048), unit_note="2048x2048 DXT1 + 12 mips")
        bgra_bytes = record("5_vtf_encoding", "5b. vtf_bgra8888_mipmapped_2048", lambda: encode_vtf_bgra8888_mipmapped(rgba_2048), unit_note="2048x2048 BGRA8888 + premul mips")
        record("5_vtf_encoding", "5c. vtf_dxt1_mipmapped_1024", lambda: encode_vtf_dxt1_mipmapped(rgb_1024), unit_note="1024x1024 DXT1 (.glb cap ref)")
        record("5_vtf_encoding", "5d. vtf_ssbump_from_albedo_2048", lambda: compute_ssbump_from_albedo(rgb_2048, out_size=1024), unit_note="2048->1024 3-basis $ssbump")
        scenario_meta["vtf_dxt1_2048_out_mb"] = round(len(dxt1_bytes) / (1024.0 * 1024.0), 2)
        scenario_meta["vtf_bgra_2048_out_mb"] = round(len(bgra_bytes) / (1024.0 * 1024.0), 2)

    return {
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": _cpu_model_string(),
            "logical_cores": os.cpu_count() or 1,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        },
        "scenario": scenario_meta,
        "benchmarks": [asdict(e) for e in entries],
    }


def format_report(report: dict[str, Any]) -> str:
    """Format benchmark results into a crisp human-readable table."""

    env = report["environment"]
    sc = report["scenario"]
    lines: list[str] = [
        "=" * 108,
        "MAPIRE ETAPPE 1 — DETERMINISTIC HEADLESS LAPTOP HOTSPOT BASELINE",
        "=" * 108,
        (
            f"Host: {env['cpu']} ({env['logical_cores']} logical cores, {env['os']}) | "
            f"Python {env['python']} | NumPy {env['numpy']} | "
            f"OMP={env['omp_num_threads']} OPENBLAS={env['openblas_num_threads']}"
        ),
        (
            f"Scenario: {int(sc['map_width_hu'])}x{int(sc['map_height_hu'])} HU (seed={sc['seed']}) | "
            f"Grid={sc.get('heightfield_grid', 'n/a')} | "
            f"Props={sc.get('procedural_props_count', 0)} proc + {sc.get('manual_props_count', 0)} manual | "
            f"VMF={sc.get('vmf_size_mb', 'n/a')} MB ({sc.get('vmf_triangles', 0):,} tris, "
            f"{sc.get('vmf_displacements', 0)} disps, {sc.get('vmf_entities', 0)} ents)"
        ),
        "-" * 108,
        f"{'Benchmark':<40} {'Median ms':>10} {'P95 ms':>10} {'Peak RAM':>10} {'Per-Op':>11}  Notes",
        "-" * 108,
    ]
    last_group = ""
    for item in report["benchmarks"]:
        if item["group"] != last_group:
            if last_group:
                lines.append("-" * 108)
            last_group = item["group"]
        per_op = f"{item['per_op_us']:.1f} us" if item["per_op_us"] is not None else "-"
        lines.append(
            f"{item['name']:<40} {item['median_ms']:>10.2f} {item['p95_ms']:>10.2f} "
            f"{item['peak_ram_mb']:>7.2f} MB {per_op:>11}  {item['unit_note']}"
        )
    lines.append("=" * 108)
    lines.append(
        "Note: Weak-laptop single-core projection (15W ultrabook / thermal throttling vs modern desktop): "
        "multiply CPU ms by ~2.5x-4.0x; Peak RAM MB is identical and directly hits shared iGPU memory."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic headless hotspot benchmark for Mapire (Etappe 1 baseline)."
    )
    parser.add_argument("--iters", type=int, default=5, help="Timed iterations per benchmark (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before timing (default: 1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed (default: 77)")
    parser.add_argument("--queries", type=int, default=DEFAULT_QUERY_COUNT, help="Sequential query count (default: 2000)")
    parser.add_argument("--groups", type=str, default="", help="Comma-separated group IDs, e.g. '1,2,5'")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (--iters 2 --warmup 0)")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("--allow-multithread", action="store_true", help="Do not pin OMP/OpenBLAS to 1 thread")
    args = parser.parse_args(argv)

    iters = 2 if args.quick else max(1, int(args.iters))
    warmup = 0 if args.quick else max(0, int(args.warmup))
    groups = frozenset(p.strip() for p in args.groups.split(",") if p.strip()) if args.groups.strip() else None

    report = run_benchmark(
        iters=iters,
        warmup=warmup,
        seed=int(args.seed),
        query_count=max(1, int(args.queries)),
        selected_groups=groups,
    )
    print(format_report(report))

    if args.json is not None:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
