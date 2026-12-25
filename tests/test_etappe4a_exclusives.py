"""Dedicated Dual-Backend (native & python) + Real-Wine Acceptance Suite for Etappe 4a.

Covers all three Mapire-3.0 Exclusive Tools end-to-end:
1. Roof-Aware Outdoor Weather Generator (``func_precipitation``):
   - Single-edict multi-solid ``tools/toolstrigger`` entity,
   - Dry bunker + open-front avalanche gallery interiors (0 overlapping weather solids),
   - Continuous precipitation above roofs & open courtyard up to ``ceiling_z_hu``,
   - Tall mountain peaks protruding above ``ceiling_z_hu`` skipped (0 solids),
   - Idempotent refresh & clear in 1 Undo step, bit-identical under ``native`` == ``python``.
2. Brush-to-Terrain Auto-Foundation:
   - Floating sloped ``ConvexBrush`` ramp (Z + 96 HU) conformed seamlessly in Procedural & VMF-Overlay,
   - Hard ramp poke-through guard (0 vertex & 0 triangle-edge poke-through, incl. thin 16 HU slab),
   - Watertight shared Power-3 displacement seams (0 cracks, NEVER Power-4) + seam alpha + prop re-ground,
   - ``Preview = Export`` + JSON roundtrip + ``nf_heavy`` tank ascent proven via ``mapire_probe_tactics_and_vehicle``,
   - Clean 1× ``Ctrl+Z`` revert.
3. Blockout-to-Blender ``.glb`` Bridge + Opening-Preserving 16-HU Auto-VIS-Sealer over Live-GUI TCP Bridge:
   - 3-brush punched ``hangar_gate`` + 8 HU trim exported via ``mapire_export_blockout_glb``,
   - Valid glTF 2.0 binary + ``mapire_blockout_v1`` ``anchor_hu`` metadata + ``UCX_*`` hulls,
   - ``replace_blockout_with_model`` via Live Studio TCP Bridge -> exact anchor placement,
     3 16-HU ``worldspawn`` ``tools/toolsnodraw`` VIS sealers, 8 HU trim pruned,
     ``nf_heavy`` drives freely through the open hangar gate, 1× ``Ctrl+Z`` restores original 1:1.
4. Real Wine Compiler Run (``studiomdl.exe`` + ``vbsp.exe`` -> ``vvis.exe -fast`` in ``/tmp``):
   - Combined 4a scene (Weather + Auto-Foundation Power-3 displacements + compiled ``.glb`` model + 16-HU VIS sealers),
   - ``rc == 0`` for BOTH ``vbsp`` and ``vvis``, 0 leaks, valid ``PRT1`` ``.prt`` file, 0 displacement/brush errors.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, TypeVar
import zipfile

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    BrushEntityRecord,
    Faction,
    MprefabDefinition,
    OpeningSpec,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
    hollow_convex_brush,
    make_box_brush,
    make_wedge_brush,
    punch_brush_opening,
)
from core.serialization import project_from_dict, project_to_dict
from core.agent_scene_batch import validate_and_build_procedural_batch, validate_and_build_vmf_batch
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.blockout_vis_sealer import (
    build_replace_blockout_with_model_vmf,
    compute_blockout_anchor_hu,
)
from core.brush_auto_foundation import (
    apply_brush_auto_foundation_procedural,
    apply_brush_auto_foundation_vmf,
    build_foundation_hull_from_brush,
    evaluate_hull_z_bounds,
)
from core.brush_entities import effective_brush_physics_class
from core.convex_brush import ConvexBrush
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.weather_volumes import (
    OutdoorWeatherConfig,
    WEATHER_GENERATOR_TAG_KEY,
    WEATHER_GENERATOR_TAG_VALUE,
    find_generated_weather_entity,
    generate_outdoor_weather_for_procedural,
    generate_outdoor_weather_for_vmf,
)
from source.blockout_glb_export import (
    BLOCKOUT_METADATA_SCHEMA,
    export_blockout_brushes_to_glb,
    read_blockout_glb_metadata,
)
from source.compiler import (
    CompileProfile,
    CompileStage,
    LightingCompileService,
    VBSPCompileService,
    current_host_platform,
    resolve_vbsp_launcher,
)
from source.compiler.launcher import find_studiomdl_executable
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_lighting_executables, find_vbsp_executable, is_empires_game_dir
from source.glb_compile import compile_glb_to_mprefab, inspect_glb_for_import
from source.mprefab_bundle import load_mprefab_bundle
from source.vmf_scene import export_vmf_with_overlay, load_vmf_scene, parse_vmf_file
from tools.mapire_mcp import MapireMcpServer
from ui.command_palette_service import CommandPaletteService, PaletteContext, build_studio_builtin_commands
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

T = TypeVar("T")

STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"
STOCK_SKYNAME = "empsky_day1"


@pytest.fixture
def backend_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    mode = str(request.param)
    monkeypatch.setenv("MAPIRE_BACKEND", mode)
    reset_native_backend_cache()
    if mode == "native" and active_native_backend() != "native":
        pytest.skip("Native Rust backend not installed in this environment")
    assert active_native_backend() == mode
    yield mode
    reset_native_backend_cache()


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-etappe4a-test"])
    assert isinstance(app, QApplication)
    return app


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 20.0) -> T:
    holder: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            holder["result"] = fn()
        except BaseException as exc:
            holder["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt main-thread bridge response")
        time.sleep(0.005)
    thread.join(timeout=2.0)
    app.processEvents()
    if "error" in holder:
        raise holder["error"]
    return holder["result"]


def _flat_procedural_state(*, width_hu: float = 4096.0, height_hu: float = 4096.0) -> ProjectState:
    ts = TerrainSettings(
        style=TerrainStyle.FLAT,
        wall_shape=WallShape.CLIFF,
        terrain_height_hu=512.0,
        wall_roughness_hu=0.0,
        wall_erosion_hu=0.0,
        wall_terrace_hu=0.0,
        edge_ridge_hu=0.0,
        floor_hills_hu=0.0,
        floor_relief_hu=0.0,
        smoothing_sigma_hu=64.0,
        base_pad_radius_hu=512.0,
        resource_pad_radius_hu=256.0,
    )
    return ensure_valid(
        ProjectState(
            map_name="emp_etappe4a_test",
            seed=42,
            map_width_hu=width_hu,
            map_height_hu=height_hu,
            be_base=Base(Faction.BE, -width_hu * 0.35, 0.0, radius_hu=512.0),
            nf_base=Base(Faction.NF, width_hu * 0.35, 0.0, radius_hu=512.0),
            resources=(
                Resource("res_be_1", -width_hu * 0.2, 768.0, radius_hu=256.0),
                Resource("res_nf_1", width_hu * 0.2, -768.0, radius_hu=256.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=ts,
        )
    )


def _disp_rows(power: int, *, normal: str = "0 0 1", dist: str = "0", alpha: str = "0") -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines, d_lines, a_lines = [], [], []
    for r in range(size):
        n_lines.append(f'\t\t\t\t"row{r}" "{" ".join([normal] * size)}"')
        d_lines.append(f'\t\t\t\t"row{r}" "{" ".join([dist] * size)}"')
        a_lines.append(f'\t\t\t\t"row{r}" "{" ".join([alpha] * size)}"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _box_solid_vmf(
    solid_id: int,
    side_base: int,
    x0: int,
    y0: int,
    z0: int,
    x1: int,
    y1: int,
    z1: int,
    material: str,
) -> str:
    planes = (
        f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})",
        f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})",
        f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})",
        f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})",
        f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})",
        f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})",
    )
    axes = (
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    )
    sides = []
    for k, (pl, (ua, va)) in enumerate(zip(planes, axes)):
        sides.append(
            f"""\t\tside
\t\t{{
\t\t\t"id" "{side_base + k}"
\t\t\t"plane" "{pl}"
\t\t\t"material" "{material}"
\t\t\t"uaxis" "{ua}"
\t\t\t"vaxis" "{va}"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}"""
        )
    return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
{chr(10).join(sides)}
\t}}"""


def _write_sealed_disp_vmf(
    path: Path,
    *,
    with_displacements: bool = True,
    with_prop: bool = True,
    roof_z: int = 1280,
) -> Path:
    """Write a leak-free sealed VMF arena ([-1024..1024]^2) with 2 shared-seam Power-3 displacements."""
    n_txt, d_txt, a_txt = _disp_rows(3)
    zero_off = n_txt.replace("0 0 1", "0 0 0")

    def _disp_tile(solid_id: int, side_base: int, x0: int, x1: int) -> str:
        disp_block = (
            f"""\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "3"
\t\t\t\t"startposition" "[{x0} -1024 0]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{d_txt}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{zero_off}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{a_txt}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}"""
            if with_displacements
            else ""
        )
        return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{side_base}"
\t\t\t"plane" "({x0} 1024 0) ({x1} 1024 0) ({x1} -1024 0)"
\t\t\t"material" "{STOCK_CONCRETE}"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
{disp_block}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0} -1024 -64) ({x1} -1024 -64) ({x1} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0} 1024 0) ({x0} -1024 0) ({x0} -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1} -1024 0) ({x1} 1024 0) ({x1} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1} 1024 0) ({x0} 1024 0) ({x0} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x1} -1024 -64) ({x0} -1024 -64) ({x0} -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""

    # Sealed outer shell (floor sealer below displacements + 4 skybox walls + skybox roof)
    solids = [
        _disp_tile(2, 10, -1024, 0),
        _disp_tile(3, 20, 0, 1024),
        _box_solid_vmf(4, 30, -1088, -1088, -128, 1088, 1088, -64, STOCK_CONCRETE),
        _box_solid_vmf(5, 40, -1088, -1088, -64, -1024, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(6, 50, 1024, -1088, -64, 1088, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(7, 60, -1024, -1088, -64, 1024, -1024, roof_z, STOCK_SKY),
        _box_solid_vmf(8, 70, -1024, 1024, -64, 1024, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(9, 80, -1088, -1088, roof_z, 1088, 1088, roof_z + 64, STOCK_SKY),
    ]
    prop_ent = (
        """entity
{
\t"id" "50"
\t"classname" "prop_static"
\t"model" "models/props_c17/oildrum001.mdl"
\t"origin" "0 288 0"
\t"angles" "0 0 0"
\t"solid" "6"
}
"""
        if with_prop
        else ""
    )
    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "{STOCK_SKYNAME}"
{chr(10).join(solids)}
}}
entity
{{
\t"id" "20"
\t"classname" "emp_info_player_imp"
\t"origin" "-768 -768 16"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "21"
\t"classname" "emp_info_player_nf"
\t"origin" "768 -768 16"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "22"
\t"classname" "env_fog_controller"
\t"origin" "0 0 128"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"farz" "65536"
\t"fogstart" "4000"
\t"fogend" "24000"
\t"fogcolor" "180 200 220"
}}
entity
{{
\t"id" "23"
\t"classname" "light_environment"
\t"origin" "0 0 256"
\t"angles" "0 45 0"
\t"pitch" "-55"
\t"_light" "255 245 230 350"
\t"_ambient" "160 180 205 140"
}}
{prop_ent}"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


def _aabb_overlaps(
    a_min: tuple[float, float, float],
    a_max: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
    *,
    eps: float = 1e-3,
) -> bool:
    return (
        a_min[0] < b_max[0] - eps
        and a_max[0] > b_min[0] + eps
        and a_min[1] < b_max[1] - eps
        and a_max[1] > b_min[1] + eps
        and a_min[2] < b_max[2] - eps
        and a_max[2] > b_min[2] + eps
    )


def _point_covered_by_brushes(brushes: tuple[ConvexBrush, ...], x: float, y: float, z: float) -> bool:
    for br in brushes:
        bmin, bmax = br.bounds_min, br.bounds_max
        if bmin[0] <= x <= bmax[0] and bmin[1] <= y <= bmax[1] and bmin[2] <= z <= bmax[2]:
            return True
    return False


def _make_bunker_gallery_peak_brushes(z_base: float = 0.0) -> tuple[ConvexBrush, ...]:
    """Build hollowed bunker + open-front avalanche gallery + tall mountain peak (> z_base + 768)."""
    zb = float(z_base)
    bunker_src = make_box_brush(
        "cb_bunker_src",
        (-384.0, -384.0, zb),
        (384.0, 384.0, zb + 288.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    bunker_parts = hollow_convex_brush(bunker_src, wall_thickness_hu=32.0)

    # Open-front avalanche gallery: roof slab Z=224..256, back wall X=992..1024, two side columns
    gallery_roof = make_box_brush(
        "cb_gal_roof",
        (512.0, -384.0, zb + 224.0),
        (1024.0, 256.0, zb + 256.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    gallery_back = make_box_brush(
        "cb_gal_back",
        (992.0, -384.0, zb),
        (1024.0, 256.0, zb + 224.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    gallery_col_a = make_box_brush(
        "cb_gal_cola",
        (512.0, -384.0, zb),
        (544.0, -352.0, zb + 224.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    gallery_col_b = make_box_brush(
        "cb_gal_colb",
        (512.0, 224.0, zb),
        (544.0, 256.0, zb + 224.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )

    # Tall mountain peak protruding above ceiling_z_hu = zb + 768
    tall_peak = make_box_brush(
        "cb_tall_peak",
        (-1024.0, 512.0, zb),
        (-512.0, 1024.0, zb + 1024.0),
        material=STOCK_CONCRETE,
        target_class="worldspawn",
    )
    return (*bunker_parts, gallery_roof, gallery_back, gallery_col_a, gallery_col_b, tall_peak)


def _create_minimal_mprefab_bundle(
    bundle_path: Path,
    *,
    asset_id: str,
    size_hu: tuple[float, float, float],
    hull_bounds_hu: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (),
) -> Path:
    """Write a minimal valid ``.mprefab`` archive carrying exact ``UCX_*`` hull bounds for Live-TCP testing."""
    sx, sy, sz = (float(size_hu[0]), float(size_hu[1]), float(size_hu[2]))
    model_rel = f"models/mapire_custom/{asset_id}/{asset_id}.mdl"
    coll_obj: dict[str, Any] = {
        "mode": "concave" if hull_bounds_hu else "convex",
        "solid_count": len(hull_bounds_hu) or 1,
        "surfaceprop": "concrete",
    }
    if hull_bounds_hu:
        coll_obj["hull_bounds_hu"] = [
            {"min": [round(float(v), 4) for v in mn], "max": [round(float(v), 4) for v in mx]}
            for mn, mx in hull_bounds_hu
        ]
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": "prefab",
        "model_path": model_rel,
        "pak_files": [model_rel],
        "bounds_hu": {
            "min": [round(-0.5 * sx, 2), round(-0.5 * sy, 2), 0.0],
            "max": [round(0.5 * sx, 2), round(0.5 * sy, 2), round(sz, 2)],
        },
        "collision": coll_obj,
        "source": {"format": "glb"},
        "vis_blockers": [],
        "materials": [],
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr(f"game/{model_rel}", b"IDST" + b"\x00" * 60)
    return bundle_path


# ======================================================================
# 1. Etappe 4a.1 — Roof-Aware Outdoor Weather (func_precipitation)
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_roof_aware_outdoor_weather_dual_backend_dry_interiors_and_peak_skip(
    tmp_path: Path,
    backend_mode: str,
) -> None:
    """Verify dry bunker & avalanche gallery interiors, continuous roof/courtyard snow, peak omission & 1-Undo idempotency."""
    arch_brushes = _make_bunker_gallery_peak_brushes()
    bunker_interior = ((-336.0, -336.0, 48.0), (336.0, 336.0, 240.0))
    gallery_interior = ((560.0, -336.0, 16.0), (976.0, 208.0, 208.0))
    peak_xy_box = ((-1008.0, 528.0, 0.0), (-528.0, 1008.0, 1024.0))

    cfg = OutdoorWeatherConfig(
        preciptype="snow",
        density=65,
        ceiling_z_hu=768.0,
        cell_size_hu=128,
        bounds_xy=(-1024.0, -1024.0, 1024.0, 1024.0),
        roof_clearance_hu=16.0,
    )

    # --- A) Procedural workflow (flat ground sits at Z = ground_z) ---
    base_state = _flat_procedural_state()
    terrain = generate_terrain(base_state)
    gz = float(terrain.heightfield.sample_world(0.0, 0.0))
    proc_arch = _make_bunker_gallery_peak_brushes(z_base=gz)
    proc_bunker_interior = ((-336.0, -336.0, gz + 48.0), (336.0, 336.0, gz + 240.0))
    proc_gallery_interior = ((560.0, -336.0, gz + 16.0), (976.0, 208.0, gz + 208.0))
    proc_peak_xy_box = ((-1008.0, 528.0, gz), (-528.0, 1008.0, gz + 1024.0))
    proc_ceil = gz + 768.0

    state = replace(base_state, convex_brushes=proc_arch, terrain_result=terrain)
    ctrl = ProjectController(state)

    cmd1, steps1 = validate_and_build_procedural_batch(
        ctrl.state,
        ctrl.terrain_result,
        [
            {
                "op": "generate_outdoor_weather",
                "preciptype": "snow",
                "density": 65,
                "ceiling_z_hu": proc_ceil,
                "cell_size_hu": 128,
                "bounds_xy": [-1024, -1024, 1024, 1024],
                "roof_clearance_hu": 16.0,
            }
        ],
    )
    ctrl.execute(cmd1)
    assert steps1[0]["solid_count"] > 0
    assert steps1[0]["roofed_cells"] > 0
    assert steps1[0]["skipped_peak_cells"] > 0

    precip_ents = [e for e in ctrl.state.brush_entities if e.classname == "func_precipitation"]
    assert len(precip_ents) == 1, "Must bundle all weather volumes into exactly 1 func_precipitation edict"
    went = precip_ents[0]
    wprops = went.properties_dict()
    assert wprops.get(WEATHER_GENERATOR_TAG_KEY) == WEATHER_GENERATOR_TAG_VALUE
    assert wprops.get("preciptype") == "1"
    assert wprops.get("renderamt") == "65"

    w_solids = tuple(b for b in ctrl.state.convex_brushes if b.brush_entity_id == went.brush_entity_id)
    assert len(w_solids) == steps1[0]["solid_count"]
    for wb in w_solids:
        assert effective_brush_physics_class(wb, {went.brush_entity_id: went}) == "nonsolid"
        assert all(f.material.upper() == "TOOLS/TOOLSTRIGGER" for f in wb.faces)
        bmin, bmax = wb.bounds_min, wb.bounds_max
        assert bmax[2] <= proc_ceil + 1e-3
        # Dry interior proof: ZERO overlap with bunker OR avalanche gallery interior!
        assert not _aabb_overlaps(bmin, bmax, *proc_bunker_interior), f"Weather solid {wb.brush_id} leaked into bunker!"
        assert not _aabb_overlaps(bmin, bmax, *proc_gallery_interior), f"Weather solid {wb.brush_id} leaked into gallery!"
        # Peak omission proof: ZERO solids over protruding mountain peak!
        assert not _aabb_overlaps(bmin, bmax, *proc_peak_xy_box), f"Weather solid {wb.brush_id} overlapped protruding peak!"

    # Continuous snow over open courtyard, above bunker roof, and above gallery roof up to ceiling_z_hu!
    assert _point_covered_by_brushes(w_solids, -768.0, -768.0, gz + 16.0)
    assert _point_covered_by_brushes(w_solids, -768.0, -768.0, gz + 700.0)
    assert _point_covered_by_brushes(w_solids, 0.0, 0.0, gz + 352.0)  # Above bunker roof (Z=gz+288+16)
    assert _point_covered_by_brushes(w_solids, 768.0, -64.0, gz + 320.0)  # Above gallery roof (Z=gz+256+16)
    assert not _point_covered_by_brushes(w_solids, 0.0, 0.0, gz + 128.0)  # Inside bunker -> dry!
    assert not _point_covered_by_brushes(w_solids, 768.0, -64.0, gz + 128.0)  # Inside gallery -> dry!

    # Idempotent refresh (snow -> rain) keeps exact 1 entity and reverts in 1 Undo!
    cmd2, steps2 = validate_and_build_procedural_batch(
        ctrl.state,
        ctrl.terrain_result,
        [
            {
                "op": "generate_outdoor_weather",
                "preciptype": "rain",
                "density": 80,
                "ceiling_z_hu": proc_ceil,
                "cell_size_hu": 128,
                "bounds_xy": [-1024, -1024, 1024, 1024],
            }
        ],
    )
    ctrl.execute(cmd2)
    assert steps2[0]["replaced_previous"] is True
    assert len([e for e in ctrl.state.brush_entities if e.classname == "func_precipitation"]) == 1
    assert find_generated_weather_entity(ctrl.state.brush_entities).properties_dict()["preciptype"] == "0"

    ctrl.undo()
    assert len([e for e in ctrl.state.brush_entities if e.classname == "func_precipitation"]) == 1
    assert find_generated_weather_entity(ctrl.state.brush_entities).properties_dict()["preciptype"] == "1"

    # Clear weather in 1 Undo
    cmd_clr, steps_clr = validate_and_build_procedural_batch(ctrl.state, ctrl.terrain_result, [{"op": "clear_outdoor_weather"}])
    ctrl.execute(cmd_clr)
    assert steps_clr[0]["removed_entities"] == 1
    assert find_generated_weather_entity(ctrl.state.brush_entities) is None
    ctrl.undo()
    assert find_generated_weather_entity(ctrl.state.brush_entities) is not None

    # --- B) VMF-Overlay workflow ---
    vmf_path = _write_sealed_disp_vmf(tmp_path / f"weather_{backend_mode}.vmf", with_displacements=True, with_prop=False)
    be = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    be.apply_overlay(be.overlay.with_brushes_and_entities(arch_brushes, ()), record_history=True)
    vmf_res = generate_outdoor_weather_for_vmf(be, cfg)
    assert vmf_res.solid_count > 0
    assert vmf_res.roofed_cells > 0
    assert vmf_res.skipped_peak_cells > 0
    for wb in vmf_res.brushes:
        bmin, bmax = wb.bounds_min, wb.bounds_max
        assert not _aabb_overlaps(bmin, bmax, *bunker_interior)
        assert not _aabb_overlaps(bmin, bmax, *gallery_interior)
        assert not _aabb_overlaps(bmin, bmax, *peak_xy_box)
    assert _point_covered_by_brushes(vmf_res.brushes, 0.0, 0.0, 352.0)
    assert _point_covered_by_brushes(vmf_res.brushes, 768.0, -64.0, 320.0)


def test_outdoor_weather_native_python_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove MAPIRE_BACKEND=native and MAPIRE_BACKEND=python produce identical weather solids."""
    base_raw = _flat_procedural_state()
    terrain = generate_terrain(base_raw)
    gz = float(terrain.heightfield.sample_world(0.0, 0.0))
    arch_brushes = _make_bunker_gallery_peak_brushes(z_base=gz)
    base_state = replace(base_raw, convex_brushes=arch_brushes)
    cfg = OutdoorWeatherConfig(
        preciptype="snow",
        density=60,
        ceiling_z_hu=gz + 768.0,
        cell_size_hu=128,
        bounds_xy=(-1024.0, -1024.0, 1024.0, 1024.0),
    )

    outputs: dict[str, tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]] = {}
    for mode in ("native", "python"):
        monkeypatch.setenv("MAPIRE_BACKEND", mode)
        reset_native_backend_cache()
        if mode == "native" and active_native_backend() != "native":
            pytest.skip("Native Rust backend not installed")
        res = generate_outdoor_weather_for_procedural(base_state, terrain, cfg)
        outputs[mode] = tuple((b.bounds_min, b.bounds_max) for b in res.brushes)
    reset_native_backend_cache()
    assert outputs["native"] == outputs["python"]
    assert len(outputs["native"]) > 0


# ======================================================================
# 2. Etappe 4a.2 — Auto-Foundation & Tank Ramp Ascent + Watertight Seams
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_auto_foundation_floating_ramp_tank_ascent_and_watertight_seams(
    tmp_path: Path,
    backend_mode: str,
) -> None:
    """Verify floating Z+96 ramp blocks nf_heavy before, conforms seamlessly after (0 poke-through, watertight Power-3 seams)."""
    # Floating sloped ramp: bottom sits at Z = +96 HU, climbs +X from Z=96 at X=-384 to Z=224 at X=+384
    floating_ramp = make_wedge_brush(
        "cb_float_ramp",
        (-384.0, -256.0, 96.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        768.0,
        512.0,
        128.0,
        ramp_dir="+u",
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )

    # --- A) Procedural workflow + nf_heavy ascent + Preview=Export + Save/Reload + Thin Slab Guard ---
    base_raw = _flat_procedural_state()
    base_terrain = generate_terrain(base_raw)
    gz = float(base_terrain.heightfield.sample_world(0.0, 0.0))
    proc_ramp = make_wedge_brush(
        "cb_float_ramp",
        (-384.0, -256.0, gz + 96.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        768.0,
        512.0,
        128.0,
        ramp_dir="+u",
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    base_state = replace(base_raw, convex_brushes=(proc_ramp,), terrain_result=base_terrain)
    ctrl = ProjectController(base_state)

    probe_before = probe_tactics_and_vehicle(
        project_state=ctrl.state,
        terrain_result=ctrl.terrain_result,
        start_xy=[-768.0, 0.0],
        goal_xy=[192.0, 0.0],
        unit="nf_heavy",
        include_check_report=False,
    )
    assert (not probe_before["drive_probe"]["reached_goal"]) or probe_before["drive_probe"]["stuck"], (
        f"Expected floating Z+96 ramp to block nf_heavy before Auto-Foundation: {probe_before['drive_probe']}"
    )

    cmd, step_res = validate_and_build_procedural_batch(
        ctrl.state,
        ctrl.terrain_result,
        [
            {
                "op": "snap_terrain_to_brushes",
                "brush_ids": ["cb_float_ramp"],
                "skirt_width_hu": 512.0,
                "embed_offset_hu": 3.0,
                "min_surface_clearance_hu": 2.0,
                "paint_seam_alpha": True,
                "reground_props": True,
            }
        ],
    )
    ctrl.execute(cmd)
    assert step_res[0]["modified_vertices"] > 0
    assert step_res[0]["max_poke_through_after_hu"] == 0.0

    # Dense XY check across ramp top: ZERO poke-through above z_topside - min_surface_clearance_hu!
    hull = build_foundation_hull_from_brush(proc_ramp)
    hf_after = ctrl.terrain_result.heightfield
    xs = np.linspace(-368.0, 368.0, 31)
    ys = np.linspace(-240.0, 240.0, 17)
    gx, gy = np.meshgrid(xs, ys)
    inside, _z_lo, z_hi = evaluate_hull_z_bounds(hull, gx.ravel(), gy.ravel())
    for px, py, zt in zip(gx.ravel()[inside], gy.ravel()[inside], z_hi[inside]):
        terr_z = float(hf_after.sample_world(float(px), float(py)))
        assert terr_z <= float(zt) - 1.5, f"Terrain poked through ramp at ({px:.1f}, {py:.1f}): terr={terr_z:.2f} vs top={zt:.2f}"

    # Preview = Export & JSON Save/Reload determinism
    regen = generate_terrain(ctrl.state)
    assert np.array_equal(hf_after.values, regen.heightfield.values), "Preview = Export violated for Auto-Foundation!"
    reloaded = project_from_dict(project_to_dict(ctrl.state))
    assert np.array_equal(hf_after.values, generate_terrain(reloaded).heightfield.values)

    # AFTER: nf_heavy climbs smoothly from ground onto the ramp!
    probe_after = probe_tactics_and_vehicle(
        project_state=ctrl.state,
        terrain_result=ctrl.terrain_result,
        start_xy=[-768.0, 0.0],
        goal_xy=[192.0, 0.0],
        unit="nf_heavy",
        include_check_report=False,
    )
    assert probe_after["drive_probe"]["reached_goal"] is True, f"nf_heavy failed ramp ascent after Auto-Foundation: {probe_after['drive_probe']}"
    assert probe_after["drive_probe"]["stuck"] is False

    # 1× Ctrl+Z restores flat terrain
    ctrl.undo()
    assert float(np.max(np.abs(ctrl.terrain_result.heightfield.values - base_terrain.heightfield.values))) < 1e-4

    # Thin sloped slab poke-through guard test (only 16 HU thick hovering at Z=gz+112..gz+128)
    thin_slab = make_box_brush("cb_thin_slab", (-256.0, -128.0, gz + 112.0), (256.0, 128.0, gz + 128.0), material=STOCK_CONCRETE)
    thin_state = replace(base_raw, convex_brushes=(thin_slab,), terrain_result=base_terrain)
    thin_after, thin_res = apply_brush_auto_foundation_procedural(
        thin_state, ("cb_thin_slab",), skirt_width_hu=384.0, embed_offset_hu=3.0, min_surface_clearance_hu=2.0
    )
    assert thin_res.modified_vertices > 0
    assert thin_res.max_poke_through_after_hu == 0.0
    assert float(thin_after.terrain_result.heightfield.sample_world(0.0, 0.0)) <= gz + 128.0 - 2.0 + 1e-3

    # --- B) VMF-Overlay with 2 shared-seam Power-3 displacements + prop re-grounding ---
    vmf_path = _write_sealed_disp_vmf(tmp_path / f"foundation_{backend_mode}.vmf", with_displacements=True, with_prop=True)
    be = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    be.apply_overlay(be.overlay.with_brushes_and_entities((floating_ramp,), ()), record_history=True)

    prop_oid = next(o.object_id for o in be.objects.active_objects() if o.classname == "prop_static")
    prop_z_before = float(be.objects.get(prop_oid).origin[2])

    cand_doc, vmf_steps = validate_and_build_vmf_batch(
        be,
        [
            {
                "op": "snap_terrain_to_brushes",
                "brush_ids": ["cb_float_ramp"],
                "skirt_width_hu": 512.0,
                "embed_offset_hu": 3.0,
                "min_surface_clearance_hu": 2.0,
                "paint_seam_alpha": True,
                "reground_props": True,
            }
        ],
    )
    be.apply_overlay(cand_doc, record_history=True)
    assert vmf_steps[0]["modified_vertices"] > 0
    assert vmf_steps[0]["max_poke_through_after_hu"] == 0.0
    assert vmf_steps[0]["seam_alpha_vertices"] > 0
    assert vmf_steps[0]["regrounded_count"] >= 1
    assert float(be.objects.get(prop_oid).origin[2]) > prop_z_before + 1.0

    # Watertight seam check along X = 0 across the 2 Power-3 displacement patches!
    eng = be.displacement_engine
    assert len(eng._patches) == 2
    assert all(p.power <= 3 for p in eng._patches), "Auto-Foundation MUST NEVER create Power-4 displacements!"
    verts = eng._verts
    left_seam = {
        round(float(verts[v, 1]), 1): float(verts[v, 2])
        for v in np.nonzero(eng._vert_to_patch == 0)[0].tolist()
        if abs(float(verts[v, 0])) < 1.0
    }
    right_seam = {
        round(float(verts[v, 1]), 1): float(verts[v, 2])
        for v in np.nonzero(eng._vert_to_patch == 1)[0].tolist()
        if abs(float(verts[v, 0])) < 1.0
    }
    assert len(left_seam) == 9 and set(left_seam.keys()) == set(right_seam.keys())
    max_seam_gap = max(abs(left_seam[y] - right_seam[y]) for y in left_seam)
    assert max_seam_gap < 1e-3, f"Displacement seam cracked at X=0: max_gap={max_seam_gap:.4f} HU"

    # Exported VMF keeps power <= 3
    exported_vmf = tmp_path / f"foundation_out_{backend_mode}.vmf"
    export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=exported_vmf)
    reloaded_be = load_vmf_scene(exported_vmf, use_disk_cache=False, load_sidecar=False)
    assert len(reloaded_be.base_data.displacement_patches) == 2
    assert all(p.power <= 3 for p in reloaded_be.base_data.displacement_patches)

    # nf_heavy climbs smoothly up the conformed VMF displacement + ramp!
    vmf_probe = probe_tactics_and_vehicle(
        vmf_backend=be,
        start_xy=[-768.0, 0.0],
        goal_xy=[192.0, 0.0],
        unit="nf_heavy",
        include_check_report=False,
    )
    assert vmf_probe["drive_probe"]["reached_goal"] is True, f"VMF nf_heavy ascent failed: {vmf_probe['drive_probe']}"
    assert vmf_probe["drive_probe"]["stuck"] is False

    # 1× Ctrl+Z reverts displacements & prop cleanly
    assert be.undo() is True
    assert abs(float(be.objects.get(prop_oid).origin[2]) - prop_z_before) < 1e-3


# ======================================================================
# 3. Etappe 4a.3 & 4a.4 — Blockout -> .glb -> VIS-Sealer over Live TCP Bridge
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_blockout_glb_export_and_replace_vis_sealer_over_live_tcp_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_mode: str,
) -> None:
    """Live Studio TCP Bridge roundtrip: 3-brush hangar_gate -> .glb -> replace_blockout_with_model -> nf_heavy through gate -> 1× Ctrl+Z."""
    app = _ensure_qapp()
    sessions_dir = tmp_path / f"sessions_{backend_mode}"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf_path = _write_sealed_disp_vmf(tmp_path / f"bridge_gate_{backend_mode}.vmf", with_displacements=False, with_prop=False)
    win = MainWindow(ProjectController(_flat_procedural_state()))
    win.live_bridge.start()
    app.processEvents()

    server = MapireMcpServer(sessions_dir=sessions_dir, default_execution_mode="live")
    try:
        # 1) Open VMF inside live Studio over TCP
        load_res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_load_or_generate",
                {"execution_mode": "live", "project_path": str(vmf_path)},
            ),
        )
        assert load_res["ok"] is True
        assert load_res["execution_mode"] == "live_gui"
        be = win.scene_controller.vmf_backend
        assert be is not None

        # 2) Build 3-brush hangar_gate wall (punch_brush_opening) + thin 8-HU trim over TCP batch
        build_res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "execution_mode": "live",
                    "summary": "Create hangar_gate blockout + 8 HU trim",
                    "operations": [
                        {
                            "op": "create_convex_brush",
                            "bounds_min": [-384, -48, 0],
                            "bounds_max": [384, 48, 288],
                            "material": STOCK_CONCRETE,
                            "target_class": "func_detail",
                        },
                        {
                            "op": "punch_brush_opening",
                            "brush_id": "$step_0",
                            "preset": "hangar_gate",
                            "face_selector": "+y",
                        },
                        {
                            "op": "create_convex_brush",
                            "bounds_min": [-384, 48, 256],
                            "bounds_max": [384, 56, 264],
                            "material": STOCK_CONCRETE,
                            "target_class": "func_detail",
                        },
                    ],
                },
            ),
        )
        assert build_res["ok"] is True, build_res
        gate_ids = list(build_res["results"][1]["created_ids"])
        trim_id = str(build_res["results"][2]["brush_id"])
        assert len(gate_ids) == 3, f"Expected 3 hangar_gate brushes (left/right/lintel), got {gate_ids}"
        all_blockout_ids = [*gate_ids, trim_id]
        orig_brushes_snapshot = tuple(be.overlay.convex_brushes)
        expected_anchor = compute_blockout_anchor_hu(
            tuple(b for b in orig_brushes_snapshot if b.brush_id in set(all_blockout_ids))
        )

        # 3) Export blockout to .glb via mapire_export_blockout_glb over Live TCP Bridge
        out_glb = tmp_path / f"hangar_gate_{backend_mode}.glb"
        exp_res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_export_blockout_glb",
                {
                    "execution_mode": "live",
                    "brush_ids": all_blockout_ids,
                    "output_path": str(out_glb),
                    "include_collision_hulls": True,
                    "write_sidecar": True,
                },
            ),
        )
        assert exp_res["ok"] is True, exp_res
        assert exp_res["execution_mode"] == "live_gui"
        assert out_glb.is_file()
        assert out_glb.with_suffix(".blockout.json").is_file()

        # Verify valid glTF 2.0 binary header, embedded mapire_blockout_v1 metadata & valid UCX multi-hull collision
        raw = out_glb.read_bytes()
        magic, version, length = struct.unpack_from("<4sII", raw, 0)
        assert magic == b"glTF" and version == 2 and length == len(raw)
        meta = read_blockout_glb_metadata(out_glb)
        assert meta is not None and meta["schema"] == BLOCKOUT_METADATA_SCHEMA
        assert tuple(meta["source_brush_ids"]) == tuple(all_blockout_ids)
        for a, b in zip(meta["anchor_hu"], expected_anchor):
            assert abs(float(a) - float(b)) < 1e-3

        rep_rt = inspect_glb_for_import(out_glb, scale_preset="source_52", collision_mode="auto")
        assert rep_rt.collision_ok is True and rep_rt.collision is not None
        assert rep_rt.collision.resolved_mode == "concave"
        assert rep_rt.collision.solid_count >= 3

        # 4) Replace blockout with .mprefab (carrying exact exported UCX hull bounds) + 16-HU Auto-VIS-Sealer over Live TCP Bridge
        mp_bundle = _create_minimal_mprefab_bundle(
            tmp_path / f"hangar_gate_final_{backend_mode}.mprefab",
            asset_id=f"hangar_gate_final_{backend_mode}",
            size_hu=(768.0, 104.0, 288.0),
            hull_bounds_hu=rep_rt.collision.hull_bounds_hu,
        )
        rep_res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "execution_mode": "live",
                    "summary": "Replace hangar gate blockout with model + 16-HU VIS sealers",
                    "operations": [
                        {
                            "op": "replace_blockout_with_model",
                            "brush_ids": all_blockout_ids,
                            "mprefab_path": str(mp_bundle),
                            "sealer_mode": "worldspawn_vis_nodraw",
                            "inset_hu": 16.0,
                            "scale": 1.0,
                        }
                    ],
                },
            ),
        )
        assert rep_res["ok"] is True, rep_res
        assert rep_res["execution_mode"] == "live_gui"
        assert rep_res["undo_steps_added"] == 1
        step0 = rep_res["results"][0]
        assert len(step0["sealer_brush_ids"]) == 3
        assert step0["pruned_thin_brush_ids"] == [trim_id]

        # Assert .mprefab placed at exact blockout anchor & sealers are 16-HU worldspawn toolsnodraw
        placed_mps = be.overlay.mprefab_instances()
        assert len(placed_mps) == 1
        mp_inst = placed_mps[0]
        assert mp_inst.emit_vis_blockers is False
        for a, b in zip(mp_inst.origin, expected_anchor):
            assert abs(float(a) - float(b)) < 1e-3

        sealers = [b for b in be.overlay.convex_brushes if b.brush_id in set(step0["sealer_brush_ids"])]
        assert len(sealers) == 3
        for sb in sealers:
            assert sb.target_class == "worldspawn"
            assert not sb.brush_entity_id
            assert all(f.material.upper() == "TOOLS/TOOLSNODRAW" for f in sb.faces)
            bmin, bmax = sb.bounds_min, sb.bounds_max
            for coord in (*bmin, *bmax):
                assert abs(coord - round(coord / 16.0) * 16.0) < 1e-3, f"VIS sealer not on 16-HU grid: {coord}"

        # 5) Prove nf_heavy drives freely right through the open hangar gate!
        drive_res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_probe_tactics_and_vehicle",
                {
                    "execution_mode": "live",
                    "start_xy": [0.0, -384.0],
                    "goal_xy": [0.0, 384.0],
                    "unit": "nf_heavy",
                    "include_check_report": False,
                },
            ),
        )
        assert drive_res["ok"] is True
        assert drive_res["drive_probe"]["reached_goal"] is True, f"nf_heavy blocked by VIS sealer in gate: {drive_res['drive_probe']}"
        assert drive_res["drive_probe"]["stuck"] is False

        # 6) 1× Ctrl+Z restores original 4-brush blockout 1:1 and removes .mprefab!
        assert be.undo() is True
        app.processEvents()
        assert len(be.overlay.mprefab_instances()) == 0
        assert be.overlay.convex_brushes == orig_brushes_snapshot

        # 7) Ctrl+K Command Palette exposes all 5 Etappe-4a commands with proper selection gating
        svc = CommandPaletteService()
        svc.register_many(
            build_studio_builtin_commands(is_playtest_active=False, quick_hide_active=False, cutaway_enabled=False)
        )
        ctx_no_sel = PaletteContext(is_vmf_mode=True, has_selection=False)
        ctx_sel = PaletteContext(is_vmf_mode=True, has_selection=True, selection_count=3)
        ids_no_sel = {m.command.command_id for m in svc.search("weather", ctx_no_sel, limit=20)}
        assert "exclusive:weather_generate" in ids_no_sel
        assert "exclusive:weather_clear" in ids_no_sel
        assert "exclusive:snap_terrain_foundation" not in {
            m.command.command_id for m in svc.search("foundation", ctx_no_sel, limit=20)
        }
        assert "exclusive:snap_terrain_foundation" in {
            m.command.command_id for m in svc.search("foundation", ctx_sel, limit=20)
        }
        assert "exclusive:export_blockout_glb" in {
            m.command.command_id for m in svc.search("blockout glb", ctx_sel, limit=20)
        }
        assert "exclusive:replace_blockout_model" in {
            m.command.command_id for m in svc.search("vis sealer", ctx_sel, limit=20)
        }
    finally:
        server.dispose()
        win.live_bridge.shutdown()
        win.close()
        app.processEvents()


# ======================================================================
# 4. Real Wine Compiler Run (studiomdl.exe + vbsp.exe -> vvis.exe -fast)
# ======================================================================


def test_etappe4a_real_wine_vbsp_vvis_combined_scene(tmp_path: Path) -> None:
    """Compile combined Etappe 4a scene via real Wine vbsp.exe -> vvis.exe -fast in /tmp (0 leaks, rc==0)."""
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game directory not available on this machine")
    vbsp_exe = find_vbsp_executable(game_dir)
    if vbsp_exe is None:
        pytest.skip("vbsp.exe not available")
    vvis_exe, vrad_exe = find_lighting_executables(vbsp_exe, game_dir)
    studiomdl_exe = find_studiomdl_executable(game_dir=game_dir)
    if vvis_exe is None or vrad_exe is None or studiomdl_exe is None:
        pytest.skip("Empires vvis/vrad/studiomdl executables not available")
    launcher = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Wine/compiler launcher not ready: {launcher.diagnostic_message}")

    # 1) Build sealed VMF with 2 shared-seam Power-3 displacements
    base_vmf = _write_sealed_disp_vmf(tmp_path / "emp_etappe4a_wine.vmf", with_displacements=True, with_prop=False, roof_z=1024)
    vmf_sha_before = hashlib.sha256(base_vmf.read_bytes()).hexdigest()
    be = load_vmf_scene(base_vmf, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)

    # 2) Add floating ramp + hollowed bunker + 3-brush hangar_gate blockout
    ramp = make_wedge_brush(
        "cb_w_ramp",
        (-384.0, -512.0, 96.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        768.0,
        256.0,
        128.0,
        ramp_dir="+u",
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    bunker_parts = hollow_convex_brush(
        make_box_brush("cb_w_bunk", (-768.0, 128.0, 0.0), (-384.0, 512.0, 224.0), material=STOCK_CONCRETE),
        wall_thickness_hu=32.0,
    )
    gate_parts = punch_brush_opening(
        make_box_brush("cb_w_gate", (64.0, 256.0, 0.0), (832.0, 352.0, 288.0), material=STOCK_CONCRETE),
        OpeningSpec.from_preset("hangar_gate", face_selector="+y"),
    )
    assert len(gate_parts) == 3

    be.apply_overlay(be.overlay.with_brushes_and_entities((ramp, *bunker_parts, *gate_parts), ()), record_history=True)

    # 3) Run Auto-Foundation onto the 2 Power-3 displacements
    af_res = apply_brush_auto_foundation_vmf(be, ("cb_w_ramp",), skirt_width_hu=384.0, reground_props=False)
    assert af_res.modified_vertices > 0 and af_res.max_poke_through_after_hu == 0.0
    assert all(p.power <= 3 for p in be.displacement_engine._patches)

    # 4) Export 3-brush hangar_gate to .glb -> compile via REAL Wine studiomdl.exe -> swap with 16-HU worldspawn VIS sealers
    gate_glb = tmp_path / "gate_blockout_wine.glb"
    glb_exp = export_blockout_brushes_to_glb(gate_parts, gate_glb, include_collision_hulls=True, write_sidecar=True)
    assert glb_exp.output_path.is_file() and glb_exp.collision_hull_count == 3

    compiled = compile_glb_to_mprefab(
        gate_glb,
        asset_id="etappe4a_gate_wine",
        cache_root=tmp_path / "glb_cache",
        scale_preset="source_52",
        collision_mode="auto",
        game_dir=game_dir,
        studiomdl_executable=studiomdl_exe,
        configured_launcher=launcher.launcher,
        host_platform=current_host_platform(),
    )
    assert compiled.bundle_path.is_file()
    gate_bundle = load_mprefab_bundle(compiled.bundle_path)
    nxt_doc, rep_res = build_replace_blockout_with_model_vmf(
        be.overlay,
        tuple(b.brush_id for b in gate_parts),
        gate_bundle.definition,
        sealer_mode="worldspawn_vis_nodraw",
        inset_hu=16.0,
    )
    assert len(rep_res.sealer_brush_ids) == 3
    be.apply_overlay(nxt_doc, record_history=True)

    # 5) Generate roof-aware 1-edict func_precipitation outdoor snow over the combined scene
    w_res = generate_outdoor_weather_for_vmf(
        be,
        OutdoorWeatherConfig(
            preciptype="snow",
            density=60,
            ceiling_z_hu=896.0,
            cell_size_hu=128,
            bounds_xy=(-1024.0, -1024.0, 1024.0, 1024.0),
        ),
    )
    assert w_res.solid_count > 0 and w_res.roofed_cells > 0
    be.apply_overlay(be.overlay.with_brushes_and_entities(w_res.next_brushes, w_res.next_brush_entities), record_history=True)

    # 6) Stage & execute REAL Wine vbsp.exe -> vvis.exe -fast strictly inside tmp_path (0 writes in empires/)
    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_etappe4a_wine",
            source_vmf_path=base_vmf,
            overlay=be.overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.QUICK_HDR,
            staging_base_dir=tmp_path / "stage_4a",
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
    )
    assert prep.success is True and prep.job is not None and prep.job.lighting_request is not None

    vbsp_req = replace(prep.job.vbsp_request, reject_leaks=True)
    vbsp_res = VBSPCompileService().compile(vbsp_req)
    vbsp_log = f"{vbsp_res.stdout}\n{vbsp_res.stderr}"
    assert vbsp_res.return_code == 0 and vbsp_res.success is True, f"VBSP failed (rc={vbsp_res.return_code}):\n{vbsp_log[-3000:]}"

    bsp_path = vbsp_res.output_bsp_path
    assert bsp_path is not None and bsp_path.is_file()
    prt_path = bsp_path.with_suffix(".prt")
    lin_path = bsp_path.with_suffix(".lin")
    assert not lin_path.exists(), f"Leak pointfile created: {lin_path}"
    assert prt_path.is_file() and prt_path.stat().st_size > 0
    assert prt_path.read_text(encoding="utf-8", errors="replace").startswith("PRT1")

    vvis_req = replace(prep.job.lighting_request, bsp_path=bsp_path, fast=True)
    vvis_res = LightingCompileService._run_stage(vvis_req, CompileStage.VVIS, vvis_req.vvis_executable)
    vvis_log = f"{vvis_res.stdout}\n{vvis_res.stderr}"
    assert vvis_res.return_code == 0 and vvis_res.success is True, f"VVIS -fast failed (rc={vvis_res.return_code}):\n{vvis_log[-3000:]}"

    combined_low = f"{vbsp_log}\n{vvis_log}".lower()
    assert "*** leaked ***" not in combined_low
    assert "bad surface extents" not in combined_low
    assert "degenerate" not in combined_low
    assert "microbrush" not in combined_low
    assert "displacement" not in vvis_log.lower() or "error" not in vvis_log.lower()
    # Non-destructive guarantee: original base VMF untouched
    assert hashlib.sha256(base_vmf.read_bytes()).hexdigest() == vmf_sha_before
