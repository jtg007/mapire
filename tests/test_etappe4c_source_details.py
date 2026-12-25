"""Comprehensive dual-backend, Live-MCP & real-Wine VBSP->VVIS->VRAD test suite for Etappe 4c.

Covers all 4 systems of the Etappe 4c Source-Detail, Setpiece & Atmosphere Pack:
1. ``func_tracktrain`` + ``path_track`` builder enforcing the Source ``+X`` law by construction,
   Live Studio TCP Bridge + 1× Ctrl+Z undo, Tracktrain & Parenting Guardian, and Symmetry link rewriting.
2. Hanging cables & ropes (``move_rope`` / ``keyframe_rope``) with multi-wire bundles, exact
   invertible ``sag_hu <-> Slack`` parabolic math, and Symmetry link rewriting.
3. Free 4-corner ``info_overlay`` projections across ``ConvexBrush`` + ``dispinfo`` seams with
   deterministic auto-``sides`` binding (VMF, Cordon & Procedural), tool/water filtering, and
   strict ``<= 64`` ``OVERLAY_MAX_FACES`` cap.
4. Parametric ``ConvexBrush`` arch, tunnel, pipe, silo & spiral-ramp generator (``native`` & ``python``)
   with 0 inter-segment overlap, continuous UV seams, and ``nf_heavy`` drive-through proof via
   ``mapire_probe_tactics_and_vehicle``.
5. Full real-Wine ``vbsp.exe -> vvis.exe -fast -> vrad.exe -hdr`` compile proof in ``/tmp`` on a
   combined scene containing all 4 systems simultaneously (``rc == 0``, 0 leaks, 0 overlay/surface errors).
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, TypeVar

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
import srctools.keyvalues as skv
import srctools.vmf as svmf

from core import (
    Base,
    Faction,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
)
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.agent_guardians import run_studio_guardians_for_procedural, run_studio_guardians_for_vmf
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.brush_entities import BrushEntityRecord
from core.convex_brush import reconstruct_convex_brush
from core.convex_brush_arch import (
    ArchBrushSpec,
    create_arch_brushes_for_procedural,
    create_arch_brushes_for_vmf,
    generate_arch_brushes,
)
from core.convex_brush_builders import make_box_brush
from core.convex_brush_uv import TOOL_NODRAW
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.rope_catenary import (
    RopeSpanSpec,
    build_rope_span_for_procedural,
    build_rope_span_for_vmf,
    extract_rope_spans_for_render,
    sag_hu_from_slack,
    sample_rope_parabola_points,
    slack_from_sag_hu,
)
from core.scene.overlay import AddedEntity
from core.scene.vmf_balance_audit import VmfMirrorAxis
from core.scene.vmf_cordon import VmfCordonBox
from core.scene.vmf_selection import VmfSelectionRef
from core.scene.vmf_symmetry import mirror_selection_in_overlay
from core.surface_overlays import (
    OVERLAY_MAX_FACES,
    SurfaceOverlaySpec,
    parse_surface_overlay_from_kvs,
    place_or_update_surface_overlay_for_procedural,
    place_or_update_surface_overlay_for_vmf,
    update_overlay_corner_world_kvs,
)
from core.symmetry import SymmetryFixOptions, fix_symmetry
from core.tracktrain_builder import (
    TracktrainRouteSpec,
    build_tracktrain_route_for_procedural,
    build_tracktrain_route_for_vmf,
    scan_tracktrain_and_parenting_for_procedural,
    scan_tracktrain_and_parenting_for_vmf,
)
from source.compiler import (
    CompileProfile,
    CompileStage,
    LightingCompileService,
    VBSPCompileService,
    current_host_platform,
    resolve_vbsp_launcher,
)
from source.empires_starter import write_empires_starter_file
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import (
    find_empires_game_dir,
    find_lighting_executables,
    find_vbsp_executable,
    is_empires_game_dir,
)
from source.vmf_scene import export_vmf_with_overlay, load_vmf_scene
from tools.mapire_mcp import MapireMcpServer
from ui.command_palette_service import CommandPaletteService, PaletteContext, build_studio_builtin_commands
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.source_details_renderer_3d import build_source_details_cpu_buffers
from ui.viewport_context_menu import StudioContextMenuController

T = TypeVar("T")

STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"
STOCK_SKYNAME = "empsky_day1"
STOCK_MODEL = "models/props_wasteland/rockcliff01b.mdl"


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
        app = QApplication(["mapire-etappe4c-test"])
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
            map_name="emp_etappe4c_test",
            seed=77,
            map_width_hu=width_hu,
            map_height_hu=height_hu,
            be_base=Base(Faction.BE, -width_hu * 0.35, 0.0, radius_hu=512.0),
            nf_base=Base(Faction.NF, width_hu * 0.35, 0.0, radius_hu=512.0),
            resources=(
                Resource("res_be", -768.0, 0.0, radius_hu=256.0),
                Resource("res_nf", 768.0, 0.0, radius_hu=256.0),
            ),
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


def _write_sealed_arena_vmf(
    path: Path,
    *,
    with_displacements: bool = True,
    roof_z: int = 1024,
) -> Path:
    """Write a leak-free sealed VMF arena ([-1024..1024]^2) with 2 Power-3 displacements + lighting."""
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
\t\t\t"plane" "({x1} 1024 -64) ({x1} -1024 -64) ({x1} -1024 0)"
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

    solids = [
        _disp_tile(10, 100, -1024, 0),
        _disp_tile(11, 110, 0, 1024),
        # Solid seal shell underneath & around the displacements
        _box_solid_vmf(12, 120, -1088, -1088, -128, 1088, 1088, -64, STOCK_CONCRETE),
        _box_solid_vmf(13, 130, -1088, -1088, -128, -1024, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(14, 140, 1024, -1088, -128, 1088, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(15, 150, -1088, 1024, -128, 1088, 1088, roof_z, STOCK_SKY),
        _box_solid_vmf(16, 160, -1088, -1088, -128, 1088, -1024, roof_z, STOCK_SKY),
        _box_solid_vmf(17, 170, -1088, -1088, roof_z, 1088, 1088, roof_z + 64, STOCK_SKY),
    ]
    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8000"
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
\t"id" "50"
\t"classname" "info_player_start"
\t"angles" "0 0 0"
\t"origin" "-512 -512 48"
}}
entity
{{
\t"id" "51"
\t"classname" "light_environment"
\t"angles" "0 135 0"
\t"pitch" "-45"
\t"_light" "255 245 225 450"
\t"_lightHDR" "-1 -1 -1 1"
\t"_ambient" "165 185 215 180"
\t"_ambientHDR" "-1 -1 -1 1"
\t"origin" "0 0 512"
}}
entity
{{
\t"id" "52"
\t"classname" "env_fog_controller"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"fogstart" "2048"
\t"fogend" "16384"
\t"farz" "65536"
\t"fogcolor" "190 205 220"
\t"origin" "0 0 576"
}}
"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


# ======================================================================
# 1. Tracktrain + path_track (+X Law, Live TCP Bridge, 1x Ctrl+Z, Guardian & Symmetry)
# ======================================================================


def test_etappe4c_tracktrain_plus_x_law_live_tcp_bridge_and_undo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create a 45-deg diagonal tracktrain over Live GUI TCP Bridge, verify +X law & 1x Ctrl+Z undo."""
    app = _ensure_qapp()
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf = _write_sealed_arena_vmf(tmp_path / "emp_4c_train_live.vmf", with_displacements=False)
    win = MainWindow(ProjectController(new_project_state(map_name="emp_4c_live")), game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    server = MapireMcpServer(sessions_dir=sessions_dir, default_execution_mode="live")
    try:
        assert win.open_vmf_scene(vmf, use_disk_cache=False) is True
        win._vmf_presenter.wait_for_io()
        app.processEvents()
        be = win.scene_controller.vmf_backend
        assert be is not None

        # Diagonal 45-degree 4-node loop!
        diag_wps = [
            [0.0, 0.0, 128.0],
            [512.0, 512.0, 128.0],
            [0.0, 1024.0, 128.0],
            [-512.0, 512.0, 128.0],
        ]
        res = _run_while_pumping_qt(
            app,
            lambda: server.router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "summary": "Build diagonal 45-deg mountain train",
                    "operations": [
                        {
                            "op": "create_tracktrain_route",
                            "prefix": "alpine",
                            "waypoints_hu": diag_wps,
                            "mode": "loop",
                            "motion_kind": "turning_train",
                            "speed_hu_s": 220.0,
                            "wheels_hu": 64.0,
                            "chassis_size_hu": [256.0, 96.0, 64.0],
                            "model_path": STOCK_MODEL,
                            "spotlight_enabled": True,
                        }
                    ],
                },
            ),
        )
        assert res["ok"] is True
        assert res["execution_mode"] == "live_gui"
        assert res["undo_steps_added"] == 1
        step0 = res["results"][0]
        assert step0["enforced_plus_x_law"] is True
        assert step0["train_targetname"] == "alpine_train"
        assert step0["path_track_targetnames"] == [
            "alpine_track_00",
            "alpine_track_01",
            "alpine_track_02",
            "alpine_track_03",
        ]
        assert step0["added_dynamic_edicts"] == 7  # 1 train + 4 path_tracks + 1 prop_dynamic_override + 1 spotlight

        doc = be.overlay
        # 1) Verify func_tracktrain carrier brush is centered at track_00 and strictly aligned along +X (Yaw 0)!
        train_be = next(e for e in doc.brush_entities if e.classname == "func_tracktrain")
        assert train_be.origin_hu == pytest.approx((0.0, 0.0, 128.0), abs=1e-4)
        train_kv = dict(train_be.properties)
        assert (int(train_kv.get("spawnflags", "0")) & 2) == 0  # Fixed Orientation NOT set
        assert train_kv.get("target") == "alpine_track_00"
        train_br = next(b for b in doc.convex_brushes if b.brush_entity_id == train_be.brush_entity_id)
        geom = train_br.geometry()
        assert geom.bounds_min[0] == pytest.approx(-128.0, abs=1e-3)
        assert geom.bounds_max[0] == pytest.approx(128.0, abs=1e-3)
        assert geom.bounds_min[1] == pytest.approx(-48.0, abs=1e-3)
        assert geom.bounds_max[1] == pytest.approx(48.0, abs=1e-3)
        assert geom.bounds_min[2] == pytest.approx(96.0, abs=1e-3)
        assert geom.bounds_max[2] == pytest.approx(160.0, abs=1e-3)

        # 2) Verify attached model is prop_dynamic_override (NEVER prop_static!) with Yaw=0 & parentname
        models = [e for e in doc.added_entities if e.classname == "prop_dynamic_override"]
        assert len(models) == 1
        assert not any(e.classname == "prop_static" for e in doc.added_entities)
        mdl = models[0]
        assert mdl.angles == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)
        assert dict(mdl.keyvalues)["parentname"] == "alpine_train"
        assert mdl.model == STOCK_MODEL

        # 3) Verify path_track loop closure (_03 -> _00)
        tracks = {dict(e.keyvalues)["targetname"]: dict(e.keyvalues) for e in doc.added_entities if e.classname == "path_track"}
        assert len(tracks) == 4
        assert tracks["alpine_track_00"]["target"] == "alpine_track_01"
        assert tracks["alpine_track_01"]["target"] == "alpine_track_02"
        assert tracks["alpine_track_02"]["target"] == "alpine_track_03"
        assert tracks["alpine_track_03"]["target"] == "alpine_track_00"

        # 4) 1x Ctrl+Z reverts the entire train, model, spotlight & all 4 path_tracks cleanly!
        assert be.undo() is True
        assert len(be.overlay.brush_entities) == 0
        assert len(be.overlay.convex_brushes) == 0
        assert len(be.overlay.added_entities) == 0
    finally:
        server.dispose()
        win.close()
        app.processEvents()

    # 5) Also test fixed_orientation_gondola (passable=True -> no crush trigger), solid crush train (trigger_hurt),
    #    ping_pong + pauses & procedural 1x Undo!
    proc = _flat_procedural_state()
    ctrl = ProjectController(proc)
    gondola_spec = TracktrainRouteSpec(
        waypoints_hu=((0.0, 0.0, 256.0), (512.0, 256.0, 384.0), (1024.0, 512.0, 512.0)),
        mode="ping_pong",
        motion_kind="fixed_orientation_gondola",
        fixed_yaw_deg=35.0,
        passable=True,
        pause_at_indices=(1,),
        pause_delay_s=4.0,
        crush_damage=0.0,
        model_path=STOCK_MODEL,
        prefix="gondola",
    )
    cmd, _nxt_state, gres = build_tracktrain_route_for_procedural(ctrl.state, gondola_spec)
    ctrl.execute(cmd)
    assert gres.enforced_plus_x_law is False
    assert gres.crush_brush_entity_id is None  # Passable exterior gondola has no crush trigger
    t_be = next(e for e in ctrl.state.brush_entities if e.classname == "func_tracktrain")
    flags = int(dict(t_be.properties).get("spawnflags", "0"))
    assert (flags & 2) != 0 and (flags & 8) != 0  # Fixed Orientation + Passable
    g_tracks = [e for e in ctrl.state.added_entities if e.classname == "path_track"]
    assert any(len(e.connections) > 0 for e in g_tracks)
    assert all("\x1b" not in c[1] for e in g_tracks for c in e.connections)
    # 1x Undo in Procedural clears everything
    ctrl.undo()
    assert len(ctrl.state.brush_entities) == 0
    assert len(ctrl.state.added_entities) == 0

    # Solid rail train with crush_damage > 0 creates front trigger_hurt parented to the train
    crush_cmd, _nxt_c, cres = build_tracktrain_route_for_procedural(
        ctrl.state,
        TracktrainRouteSpec(
            waypoints_hu=((0.0, 0.0, 128.0), (512.0, 0.0, 128.0)),
            mode="one_way",
            motion_kind="turning_train",
            passable=False,
            crush_damage=500.0,
            prefix="armored",
        ),
    )
    ctrl.execute(crush_cmd)
    assert cres.crush_brush_entity_id is not None
    hurt_be = next(e for e in ctrl.state.brush_entities if e.classname == "trigger_hurt")
    assert dict(hurt_be.properties).get("parentname") == cres.train_targetname
    ctrl.undo()
    assert len(ctrl.state.brush_entities) == 0


def test_etappe4c_tracktrain_guardian_and_symmetry_rewriting(tmp_path: Path) -> None:
    """Verify Tracktrain & Parenting Guardian flags all 4 Source bugs and Symmetry rewrites links."""
    vmf = _write_sealed_arena_vmf(tmp_path / "emp_4c_guard.vmf", with_displacements=False)
    be = load_vmf_scene(vmf, game_dir=None, use_disk_cache=False, load_sidecar=False)

    # Inject all 4 classic Source bugs into VMF overlay:
    # (a) prop_static with parentname -> PROP_STATIC_CANNOT_HAVE_PARENT
    # (b) func_tracktrain without origin_hu -> TRACKTRAIN_MISSING_ORIGIN & broken target -> TRACKTRAIN_BROKEN_PATH_LINK
    # (c) zero-distance (< 1 HU) consecutive path_track nodes -> TRACKTRAIN_BROKEN_PATH_LINK
    bad_static = AddedEntity(
        entity_id="bad_static_parented",
        classname="prop_static",
        origin=(64.0, 64.0, 64.0),
        keyvalues=(("model", STOCK_MODEL), ("parentname", "ghost_train")),
    )
    bad_pt0 = AddedEntity(
        entity_id="pt_zero_0",
        classname="path_track",
        origin=(128.0, 128.0, 128.0),
        keyvalues=(("targetname", "dup_pt_0"), ("target", "dup_pt_1")),
    )
    bad_pt1 = AddedEntity(
        entity_id="pt_zero_1",
        classname="path_track",
        origin=(128.2, 128.1, 128.0),  # < 1 HU duplicate!
        keyvalues=(("targetname", "dup_pt_1"), ("target", "missing_node_xyz")),
    )
    bad_train = BrushEntityRecord(
        brush_entity_id="be_bad_train",
        classname="func_tracktrain",
        origin_hu=None,  # Missing origin!
        properties=(("targetname", "broken_train"), ("target", "no_such_track")),
    )
    bad_br = make_box_brush("cb_bad_train", (0.0, 0.0, 0.0), (64.0, 64.0, 64.0), target_class="func_detail")
    bad_br = replace(bad_br, brush_entity_id="be_bad_train")

    doc = be.overlay.with_brushes_and_entities((bad_br,), (bad_train,))
    for ent in (bad_static, bad_pt0, bad_pt1):
        doc = doc.with_added_entity(ent)
    be.apply_overlay(doc, record_history=True)

    rep = scan_tracktrain_and_parenting_for_vmf(be, edict_warning_threshold=3)
    codes = {f.code for f in rep.findings}
    assert "PROP_STATIC_CANNOT_HAVE_PARENT" in codes
    assert "TRACKTRAIN_BROKEN_PATH_LINK" in codes
    assert "TRACKTRAIN_MISSING_ORIGIN" in codes
    assert "EDICT_BUDGET_WARNING" in codes

    # Also verify run_studio_guardians_for_vmf surfaces the tracktrain report
    g = run_studio_guardians_for_vmf(be, include_tracktrain=True)
    assert g["tracktrain_parenting"]["error_count"] >= 3
    assert g["summary"]["tracktrain_issue_count"] >= 3

    # Now test clean Symmetry rewriting in BOTH VMF-Overlay and Procedural Fix Sym!
    vmf_sym = _write_sealed_arena_vmf(tmp_path / "emp_4c_sym.vmf", with_displacements=False)
    be_sym = load_vmf_scene(vmf_sym, game_dir=None, use_disk_cache=False, load_sidecar=False)
    spec = TracktrainRouteSpec(
        waypoints_hu=((-512.0, -128.0, 128.0), (-256.0, 128.0, 128.0), (-512.0, 384.0, 128.0)),
        mode="loop",
        motion_kind="turning_train",
        model_path=STOCK_MODEL,
        prefix="west",
    )
    doc_t, _tres = build_tracktrain_route_for_vmf(be_sym.overlay, spec)
    be_sym.apply_overlay(doc_t, record_history=True)
    sel_refs = [VmfSelectionRef("entity", e.entity_id) for e in be_sym.overlay.added_entities] + [
        VmfSelectionRef("convex_brush", b.brush_id) for b in be_sym.overlay.convex_brushes
    ]
    axis_x = VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0)
    mir_doc, _mir_created = mirror_selection_in_overlay(be_sym, sel_refs, axis_x, return_refs=True)
    be_sym.apply_overlay(mir_doc, record_history=True)

    # Original 3 + mirrored 3 = 6 path_tracks; original 1 + mirrored 1 = 2 prop_dynamic_override
    all_tracks = [e for e in be_sym.overlay.added_entities if e.classname == "path_track"]
    assert len(all_tracks) == 6
    neg_tracks = {dict(e.keyvalues)["targetname"]: dict(e.keyvalues) for e in all_tracks if e.origin[0] < 0}
    pos_tracks = {dict(e.keyvalues)["targetname"]: dict(e.keyvalues) for e in all_tracks if e.origin[0] > 0}
    assert len(neg_tracks) == 3 and len(pos_tracks) == 3
    assert set(neg_tracks).isdisjoint(set(pos_tracks))
    # Mirrored path_track targets stay strictly on mirrored side (zero cross-map links!)
    for tname, kvs in pos_tracks.items():
        assert kvs["target"] in pos_tracks, f"{tname} points across map to {kvs['target']!r}"
    # Mirrored prop_dynamic_override stays aligned along +X (Yaw 0) and parents to mirrored train!
    pos_models = [e for e in be_sym.overlay.added_entities if e.classname == "prop_dynamic_override" and e.origin[0] > 0]
    assert len(pos_models) == 1
    assert pos_models[0].angles == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)
    assert dict(pos_models[0].keyvalues)["parentname"] != "west_train"
    # Mirrored func_tracktrain passes Guardian with ZERO broken links!
    clean_rep = scan_tracktrain_and_parenting_for_vmf(be_sym)
    assert clean_rep.error_count == 0, f"Unexpected tracktrain errors after symmetry: {clean_rep.findings}"

    # Procedural Fix Sym
    st = _flat_procedural_state()
    _cmd, st_t, _pres = build_tracktrain_route_for_procedural(st, spec)
    repaired = fix_symmetry(st_t, SymmetryFixOptions(mode=SymmetryMode.MIRROR_X)).state
    proc_tracks = [e for e in repaired.added_entities if e.classname == "path_track"]
    assert len(proc_tracks) == 6
    proc_pos = {dict(e.keyvalues)["targetname"]: dict(e.keyvalues) for e in proc_tracks if e.origin[0] > 0}
    assert len(proc_pos) == 3
    for tname, kvs in proc_pos.items():
        assert kvs["target"] in proc_pos
    assert scan_tracktrain_and_parenting_for_procedural(repaired).error_count == 0


# ======================================================================
# 2. Hanging Cables & Ropes (move_rope / keyframe_rope)
# ======================================================================


def test_etappe4c_hanging_ropes_catenary_bundle_and_symmetry(tmp_path: Path) -> None:
    """Verify 3-pylon 3-wire powerline rope chains, exact parabola sag & symmetry link rewriting."""
    anchors = ((-640.0, -256.0, 320.0), (-640.0, 0.0, 352.0), (-640.0, 256.0, 320.0))
    offsets = ((-48.0, 0.0), (0.0, 24.0), (48.0, 0.0))
    spec = RopeSpanSpec(
        anchors_hu=anchors,
        sag_hu=72.0,
        width_hu=3.0,
        rope_material="cable/cable.vmt",
        subdiv=3,
        texture_scale=1.0,
        collide=False,
        parallel_offsets_hu=offsets,
        prefix="power",
    )

    vmf = _write_sealed_arena_vmf(tmp_path / "emp_4c_ropes.vmf", with_displacements=False)
    be = load_vmf_scene(vmf, game_dir=None, use_disk_cache=False, load_sidecar=False)
    doc_r, rres = build_rope_span_for_vmf(be.overlay, spec)
    be.apply_overlay(doc_r, record_history=True)

    assert rres.wire_count == 3
    assert len(rres.entity_ids) == 9  # 3 wires * 3 pylons
    ropes = [e for e in be.overlay.added_entities if e.classname in ("move_rope", "keyframe_rope")]
    assert len(ropes) == 9
    assert sum(1 for e in ropes if e.classname == "move_rope") == 3
    assert sum(1 for e in ropes if e.classname == "keyframe_rope") == 6

    # Verify Source 40-player multiplayer defaults on every node
    for ent in ropes:
        kv = dict(ent.keyvalues)
        assert kv["Collide"] == "0"
        assert kv["TextureScale"] == "1"
        assert 1.0 <= float(kv["Width"]) <= 8.0
        assert 2 <= int(kv["Subdiv"]) <= 4
        assert kv["RopeMaterial"] == "cable/cable.vmt"

    # Verify exact parabola midpoint drop == sag_hu and invertible sag <-> Slack roundtrip
    spans = extract_rope_spans_for_render(
        [(e.entity_id, e.classname, e.origin, {k.lower(): v for k, v in e.keyvalues}) for e in ropes],
        samples_per_span=16,
    )
    assert len(spans) == 6  # 3 wires * 2 spans between 3 pylons
    for seg in spans:
        assert seg.sag_hu == pytest.approx(72.0, abs=0.25)
        pts = sample_rope_parabola_points(seg.start_hu, seg.end_hu, seg.sag_hu, samples=16)
        mid_pt = pts[8]
        chord_mid_z = 0.5 * (seg.start_hu[2] + seg.end_hu[2])
        assert mid_pt[2] == pytest.approx(chord_mid_z - seg.sag_hu, abs=1e-4)
        span_len = math.dist(seg.start_hu, seg.end_hu)
        sl = slack_from_sag_hu(span_len, 72.0)
        assert sag_hu_from_slack(span_len, sl) == pytest.approx(72.0, abs=1e-4)

    # Verify VMF Symmetry mirrors all 3 vertically/laterally offset wires cleanly without cross-map NextKey!
    rope_refs = [VmfSelectionRef("entity", e.entity_id) for e in be.overlay.added_entities]
    axis_x = VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0)
    mir_rope_doc, _mir_r = mirror_selection_in_overlay(be, rope_refs, axis_x, return_refs=True)
    all_ropes = [e for e in mir_rope_doc.added_entities if e.classname in ("move_rope", "keyframe_rope")]
    assert len(all_ropes) == 18  # 9 negative + 9 positive (no vertical XY collapse!)
    neg_by_name = {dict(e.keyvalues)["targetname"]: e for e in all_ropes if e.origin[0] < 0}
    pos_by_name = {dict(e.keyvalues)["targetname"]: e for e in all_ropes if e.origin[0] > 0}
    assert len(neg_by_name) == 9 and len(pos_by_name) == 9
    assert set(neg_by_name).isdisjoint(set(pos_by_name))
    for tname, ent in pos_by_name.items():
        nk = dict(ent.keyvalues).get("NextKey", "")
        if nk:
            assert nk in pos_by_name, f"Mirrored rope {tname} points across map to {nk!r}"

    # Verify Procedural build + Fix Sym parity
    st = _flat_procedural_state()
    _cmd, st_r, _pres = build_rope_span_for_procedural(st, spec)
    repaired = fix_symmetry(st_r, SymmetryFixOptions(mode=SymmetryMode.MIRROR_X)).state
    proc_ropes = [e for e in repaired.added_entities if e.classname in ("move_rope", "keyframe_rope")]
    assert len(proc_ropes) == 18
    p_pos = {dict(e.keyvalues)["targetname"]: dict(e.keyvalues) for e in proc_ropes if e.origin[0] > 0}
    assert len(p_pos) == 9
    for tname, kv in p_pos.items():
        if kv.get("NextKey"):
            assert kv["NextKey"] in p_pos


# ======================================================================
# 3. Free 4-Corner info_overlay Projections & Auto-sides Binding
# ======================================================================


def test_etappe4c_surface_overlay_4corner_auto_sides_brush_disp_and_cap64(tmp_path: Path) -> None:
    """Verify trapezoidal 4-corner info_overlay binds ConvexBrush + dispinfo sides, filters tools & caps <= 64."""
    vmf = _write_sealed_arena_vmf(tmp_path / "emp_4c_ov.vmf", with_displacements=True)
    be = load_vmf_scene(vmf, game_dir=None, use_disk_cache=False, load_sidecar=False)

    # Add a ConvexBrush concrete pad flush with z=0 at X=[0..256], right next to the left displacement tile X=[-1024..0]
    pad = make_box_brush(
        "cb_ov_pad",
        (0.0, -128.0, -32.0),
        (256.0, 128.0, 0.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    # Also add a toolsnodraw brush right beside it that MUST be filtered out!
    nodraw_br = make_box_brush(
        "cb_ov_nodraw",
        (-64.0, -128.0, -32.0),
        (64.0, 128.0, 0.0),
        material=TOOL_NODRAW,
        target_class="worldspawn",
    )
    doc = be.overlay.with_brushes_and_entities((pad, nodraw_br), ())

    # Trapezoidal 4-corner info_overlay straddling X=0 seam (left dispinfo + right ConvexBrush!)
    trap_corners = ((-96.0, -48.0), (96.0, -48.0), (128.0, 48.0), (-128.0, 48.0))
    ov_spec = SurfaceOverlaySpec(
        origin_hu=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        material=STOCK_CONCRETE,
        corners_uv_hu=trap_corners,
        start_u=0.05,
        end_u=0.95,
        start_v=0.10,
        end_v=0.90,
        render_order=2,
        targetname="seam_trapezoid_ov",
    )
    doc, ov_res = place_or_update_surface_overlay_for_vmf(doc, ov_spec)
    be.apply_overlay(doc, record_history=True)

    # Verify lossless Source-2013 KV parse + interactive 4-corner drag roundtrip
    ov_ent = next(e for e in be.overlay.added_entities if e.entity_id == ov_res.entity_id)
    parsed = parse_surface_overlay_from_kvs(ov_ent.entity_id, ov_ent.origin, ov_ent.keyvalues)
    assert parsed is not None
    assert parsed.render_order == 2
    assert parsed.start_u == pytest.approx(0.05, abs=1e-4)
    assert parsed.end_v == pytest.approx(0.90, abs=1e-4)
    assert parsed.corners_uv_hu[2][:2] == pytest.approx((128.0, 48.0), abs=1e-3)
    dragged_kvs = update_overlay_corner_world_kvs(
        ov_ent.entity_id, ov_ent.origin, ov_ent.keyvalues, 2, (144.0, 64.0, 0.0)
    )
    parsed_drag = parse_surface_overlay_from_kvs(ov_ent.entity_id, ov_ent.origin, dragged_kvs)
    assert parsed_drag is not None
    assert parsed_drag.world_corners_hu[2][0] == pytest.approx(144.0, abs=1e-3)
    assert parsed_drag.world_corners_hu[2][1] == pytest.approx(64.0, abs=1e-3)

    # Export VMF-Overlay and inspect exported srctools VMF side IDs
    out_vmf = tmp_path / "out_ov.vmf"
    export_vmf_with_overlay(vmf, be.overlay, output_vmf_path=out_vmf)
    parsed_vmf = svmf.VMF.parse(skv.Keyvalues.parse(out_vmf.read_text(encoding="utf-8")))

    side_info: dict[int, tuple[str, bool, str]] = {}
    for solid in parsed_vmf.brushes:
        for side in solid.sides:
            side_info[int(side.id)] = (str(side.mat).lower(), bool(side.is_disp), "worldspawn")
    for ent in parsed_vmf.entities:
        cl = str(ent.get("classname", "")).lower()
        for solid in ent.solids:
            for side in solid.sides:
                side_info[int(side.id)] = (str(side.mat).lower(), bool(side.is_disp), cl)

    ov_exported = next(e for e in parsed_vmf.entities if str(e.get("targetname", "")) == "seam_trapezoid_ov")
    bound_ids = [int(tok) for tok in str(ov_exported.get("sides", "")).split() if tok.isdigit()]
    assert len(bound_ids) >= 2 and len(bound_ids) <= OVERLAY_MAX_FACES
    bound_has_disp = any(side_info[sid][1] for sid in bound_ids)
    bound_has_func_detail_brush = any(side_info[sid][2] == "func_detail" for sid in bound_ids)
    assert bound_has_disp is True, f"Displacement side missing from bound sides: {bound_ids}"
    assert bound_has_func_detail_brush is True, f"ConvexBrush func_detail side missing from bound sides: {bound_ids}"
    assert all("toolsnodraw" not in side_info[sid][0] for sid in bound_ids)

    # Cordon export also resolves valid post-cordon side IDs!
    out_cordon = tmp_path / "out_ov_cordon.vmf"
    cordon_doc = be.overlay.with_cordon(
        VmfCordonBox(min_xyz=(-512.0, -512.0, -256.0), max_xyz=(512.0, 512.0, 512.0), enabled=True)
    )
    export_vmf_with_overlay(vmf, cordon_doc, output_vmf_path=out_cordon, apply_cordon=True)
    cordon_vmf = svmf.VMF.parse(skv.Keyvalues.parse(out_cordon.read_text(encoding="utf-8")))
    cordon_valid_ids = {int(s.id) for br in cordon_vmf.brushes for s in br.sides} | {
        int(s.id) for e in cordon_vmf.entities for br in e.solids for s in br.sides
    }
    ov_cordon = next(e for e in cordon_vmf.entities if str(e.get("targetname", "")) == "seam_trapezoid_ov")
    cordon_sides = [int(tok) for tok in str(ov_cordon.get("sides", "")).split() if tok.isdigit()]
    assert len(cordon_sides) >= 1
    assert set(cordon_sides).issubset(cordon_valid_ids)

    # Stress-test hard <= 64 OVERLAY_MAX_FACES cap over an 80-brush floor grid!
    grid_brushes = tuple(
        make_box_brush(
            f"cb_cap_{gx}_{gy}",
            (gx * 32.0, gy * 32.0, 0.0),
            ((gx + 1) * 32.0, (gy + 1) * 32.0, 32.0),
            material=STOCK_CONCRETE,
            target_class="func_detail",
        )
        for gx in range(10)
        for gy in range(8)
    )
    cap_doc = be.overlay.with_brushes_and_entities(grid_brushes, ())
    cap_doc, _cap_res = place_or_update_surface_overlay_for_vmf(
        cap_doc,
        SurfaceOverlaySpec(
            origin_hu=(160.0, 128.0, 32.0),
            normal=(0.0, 0.0, 1.0),
            width_hu=512.0,
            height_hu=512.0,
            material=STOCK_CONCRETE,
            targetname="cap64_ov",
        ),
    )
    out_cap = tmp_path / "out_cap64.vmf"
    export_vmf_with_overlay(vmf, cap_doc, output_vmf_path=out_cap)
    cap_vmf = svmf.VMF.parse(skv.Keyvalues.parse(out_cap.read_text(encoding="utf-8")))
    cap_ov = next(e for e in cap_vmf.entities if str(e.get("targetname", "")) == "cap64_ov")
    cap_sides = [int(tok) for tok in str(cap_ov.get("sides", "")).split() if tok.isdigit()]
    assert len(cap_sides) == OVERLAY_MAX_FACES  # Strictly capped at 64!

    # Procedural VMF export also auto-binds ConvexBrush + terrain displacement sides!
    st = _flat_procedural_state()
    tr = generate_terrain(st)
    hf = tr.heightfield
    z0 = float(hf.heights[hf.heights.shape[0] // 2, hf.heights.shape[1] // 2])
    proc_pad = make_box_brush(
        "cb_proc_pad", (0.0, -128.0, z0 - 32.0), (256.0, 128.0, z0), material=STOCK_CONCRETE, target_class="func_detail"
    )
    st = replace(st, convex_brushes=(proc_pad,), terrain_result=tr)
    _cmd, st, _pres = place_or_update_surface_overlay_for_procedural(
        st,
        SurfaceOverlaySpec(
            origin_hu=(0.0, 0.0, z0),
            normal=(0.0, 0.0, 1.0),
            corners_uv_hu=trap_corners,
            material=STOCK_CONCRETE,
            targetname="proc_seam_ov",
        ),
    )
    proc_vmf = tmp_path / "proc_ov.vmf"
    write_empires_starter_file(st, tr, proc_vmf)
    pvmf = svmf.VMF.parse(skv.Keyvalues.parse(proc_vmf.read_text(encoding="utf-8")))
    p_ov = next(e for e in pvmf.entities if str(e.get("targetname", "")) == "proc_seam_ov")
    p_sides = [int(tok) for tok in str(p_ov.get("sides", "")).split() if tok.isdigit()]
    assert 2 <= len(p_sides) <= OVERLAY_MAX_FACES


# ======================================================================
# 4. Parametric Arch / Tunnel / Pipe / Silo + nf_heavy Drive-Through (Dual Backend)
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_etappe4c_arch_tunnel_silo_dual_backend_and_nf_heavy_drive_through(
    backend_mode: str,
    tmp_path: Path,
) -> None:
    """Verify 180-deg arch vault: 0 overlap, continuous UV seams, silo/spiral & nf_heavy drive-through."""
    spec = ArchBrushSpec(
        center_hu=(0.0, 0.0, 0.0),
        axis="Y",
        outer_radius_hu=256.0,
        wall_thickness_hu=32.0,
        length_hu=512.0,
        arc_deg=180.0,
        start_angle_deg=0.0,
        segments=8,
        material=STOCK_CONCRETE,
        auto_nodraw_caps=True,
        tie_to_func_detail=True,
        label_prefix="avalanche",
    )
    arch_build = generate_arch_brushes(spec)
    brushes = arch_build.brushes
    assert len(brushes) == 8

    # 1) Every segment passes strict ConvexBrush invariants & func_detail target_class
    geoms = []
    for br in brushes:
        assert br.target_class == "func_detail"
        geom = reconstruct_convex_brush(br.faces)
        assert geom.volume_hu3 > 1000.0
        assert geom.min_thickness_hu >= 1.0
        geoms.append(geom)

    # 2) 0 inter-segment volume overlap: interior sample points of segment i never lie strictly inside j != i
    for i, gi in enumerate(geoms):
        center_i = np.mean(gi.vertices, axis=0)
        samples = [center_i] + [0.85 * center_i + 0.15 * v for v in gi.vertices]
        for j, bj in enumerate(brushes):
            if i == j:
                continue
            for pt in samples:
                signed_dists = [
                    float(np.dot(np.asarray(f.normal, dtype=np.float64), pt) - float(f.dist))
                    for f in bj.faces
                ]
                assert max(signed_dists) >= -1e-4, f"Segment {i} overlaps segment {j} at {pt}"

    # 3) Continuous UV phase across all 7 inter-segment seams (shared outer-arc vertices match UVs!)
    for i in range(len(geoms) - 1):
        outer_i = geoms[i].faces[0]
        outer_j = geoms[i + 1].faces[0]
        assert outer_i.material.lower() == STOCK_CONCRETE.lower()
        assert outer_j.material.lower() == STOCK_CONCRETE.lower()
        matched = 0
        for vi, uvi in zip(outer_i.vertices, outer_i.uvs):
            for vj, uvj in zip(outer_j.vertices, outer_j.uvs):
                if float(np.linalg.norm(vi - vj)) < 1e-4:
                    matched += 1
                    assert abs(float(uvi[0]) - float(uvj[0])) < 1e-5
                    assert abs(float(uvi[1]) - float(uvj[1])) < 1e-5
        assert matched == 2, f"Expected 2 shared miter-edge vertices between segments {i} and {i + 1}"

    # 4) Silo (360-deg Z), Spiral Ramp (step_rise_hu > 0) & large non-zero half-grid .125 HU coordinates
    offset_arch = generate_arch_brushes(
        ArchBrushSpec(
            center_hu=(-2600.5, 1900.25, 3840.125),
            axis="Y",
            outer_radius_hu=256.0,
            wall_thickness_hu=32.0,
            length_hu=384.0,
            arc_deg=180.0,
            segments=8,
            material=STOCK_CONCRETE,
        )
    ).brushes
    assert len(offset_arch) == 8

    silo = generate_arch_brushes(
        ArchBrushSpec(
            center_hu=(512.0, 0.0, 0.0),
            axis="Z",
            outer_radius_hu=192.0,
            wall_thickness_hu=24.0,
            length_hu=384.0,
            arc_deg=360.0,
            segments=12,
            material=STOCK_CONCRETE,
        )
    ).brushes
    assert len(silo) == 12
    assert all(b.volume_hu3 > 100.0 and b.min_thickness_hu >= 1.0 for b in silo)

    spiral = generate_arch_brushes(
        ArchBrushSpec(
            center_hu=(-512.0, 0.0, 0.0),
            axis="Z",
            outer_radius_hu=256.0,
            wall_thickness_hu=96.0,
            length_hu=32.0,
            arc_deg=180.0,
            segments=6,
            step_rise_hu=24.0,
            material=STOCK_CONCRETE,
        )
    ).brushes
    assert len(spiral) == 6
    z_mins = [float(b.bounds_min[2]) for b in spiral]
    assert z_mins[-1] - z_mins[0] == pytest.approx(5 * 24.0, abs=1e-3)

    # 5) Real vehicle probe: nf_heavy drives collision-free right through the center of the 180-deg tunnel,
    #    while steering laterally into the solid vault walls is blocked!
    vmf = _write_sealed_arena_vmf(tmp_path / f"emp_4c_arch_{backend_mode}.vmf", with_displacements=False)
    be = load_vmf_scene(vmf, game_dir=None, use_disk_cache=False, load_sidecar=False)
    doc_a, ares = create_arch_brushes_for_vmf(be.overlay, spec)
    assert len(ares.brush_ids) == 8 and ares.brush_entity_id is not None
    be.apply_overlay(doc_a, record_history=True)

    drive_through = probe_tactics_and_vehicle(
        vmf_backend=be,
        start_xy=(0.0, -512.0),
        goal_xy=(0.0, 512.0),
        unit="nf_heavy",
        max_time_s=30.0,
        goal_tolerance_hu=128.0,
        include_check_report=False,
    )
    assert drive_through["ok"] is True
    assert drive_through["drive_probe"]["reached_goal"] is True, f"nf_heavy failed tunnel drive-through: {drive_through['drive_probe']}"

    # Side-wall collision check: trying to drive directly through the east vault wall at X=240 (Y=0) is blocked!
    wall_probe = probe_tactics_and_vehicle(
        vmf_backend=be,
        start_xy=(0.0, 0.0),
        goal_xy=(512.0, 0.0),
        unit="nf_heavy",
        max_time_s=15.0,
        goal_tolerance_hu=96.0,
        include_check_report=False,
    )
    assert wall_probe["drive_probe"]["reached_goal"] is False, "nf_heavy drove through solid arch side wall!"

    # Also verify Procedural wrapper creates identical segment count
    st = _flat_procedural_state()
    _cmd, nxt_st, pres = create_arch_brushes_for_procedural(st, spec)
    assert len(pres.brush_ids) == 8 and len(nxt_st.convex_brushes) == 8


# ======================================================================
# 5. Studio UI, Ctrl+K Command Palette, Context Menu & 3D Renderer Buffers
# ======================================================================


def test_etappe4c_studio_ui_palette_context_menu_and_renderer_buffers(tmp_path: Path) -> None:
    """Verify Ctrl+K commands, right-click submenu & SourceDetailsRenderer3D CPU geometry buffers."""
    _ensure_qapp()
    svc = CommandPaletteService()
    svc.register_many(
        build_studio_builtin_commands(
            cutaway_enabled=False,
            quick_hide_active=False,
            is_playtest_active=False,
        )
    )
    ctx = PaletteContext(is_vmf_mode=True)
    for query, expected_id in (
        ("arch tunnel silo", "source_detail:create_arch"),
        ("string cable rope", "source_detail:create_rope"),
        ("place surface overlay", "source_detail:place_overlay"),
        ("tracktrain gondola", "source_detail:create_tracktrain"),
    ):
        matches = svc.search(query, ctx)
        assert any(m.command.command_id == expected_id for m in matches), f"{expected_id} missing for query {query!r}"

    # Context menu exposes Source Details & Setpieces submenu on empty ground
    win = MainWindow(ProjectController(_flat_procedural_state()), game_dir=None)
    try:
        cm = StudioContextMenuController(win)
        menu = cm.build_menu_for_context(world_xyz=(0.0, 0.0, 64.0), is_3d=True)
        sub_menus = [a.menu() for a in menu.actions() if a.menu() is not None]
        sd_menu = next((m for m in sub_menus if m.objectName() == "studioSourceDetailsMenu"), None)
        assert sd_menu is not None
        keys = {str(a.data()) for a in sd_menu.actions()}
        assert {
            "source_detail:create_arch",
            "source_detail:create_rope",
            "source_detail:place_overlay",
            "source_detail:create_tracktrain",
        }.issubset(keys)
    finally:
        win.close()

    # SourceDetailsRenderer3D CPU buffers build non-empty ropes, tracktrain +X arrow & selected 4-corner overlay handles
    st = _flat_procedural_state()
    _c1, st, _r1 = build_rope_span_for_procedural(
        st, RopeSpanSpec(anchors_hu=((-256.0, 0.0, 256.0), (256.0, 0.0, 256.0)), sag_hu=48.0)
    )
    _c2, st, _r2 = build_tracktrain_route_for_procedural(
        st, TracktrainRouteSpec(waypoints_hu=((0.0, 128.0, 64.0), (256.0, 384.0, 64.0)), mode="loop")
    )
    _c3, st, ov_r = place_or_update_surface_overlay_for_procedural(
        st, SurfaceOverlaySpec(origin_hu=(0.0, -128.0, 16.0), normal=(0.0, 0.0, 1.0), width_hu=128.0, height_hu=96.0)
    )
    pts = [(e.entity_id, e.classname.lower(), e.origin, {k.lower(): v for k, v in e.keyvalues}) for e in st.added_entities]
    bufs = build_source_details_cpu_buffers(
        point_entities=pts,
        brush_entities=st.brush_entities,
        brushes=st.convex_brushes,
        selected_entity_ids=frozenset({ov_r.entity_id}),
    )
    assert bufs.solid_tris_9f.shape[0] > 0  # rope tubes + track arrows + +X bow arrow + 4 corner handles
    assert bufs.overlay_fallback_9f.shape[0] == 6  # 2 triangles for 4-corner overlay quad
    assert bufs.lines_6f.shape[0] > 0  # path_track rail lines + overlay outline
    assert len(bufs.overlays) == 1


# ======================================================================
# 6. Full Real-Wine Compiler Run: vbsp.exe -> vvis.exe -fast -> vrad.exe -hdr
# ======================================================================


def test_etappe4c_real_wine_vbsp_vvis_vrad_all_four_systems(tmp_path: Path) -> None:
    """Compile a sealed scene containing ALL 4 Etappe 4c systems through real Wine VBSP -> VVIS -fast -> VRAD -hdr."""
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game directory not available on this machine")
    vbsp_exe = find_vbsp_executable(game_dir)
    if vbsp_exe is None:
        pytest.skip("vbsp.exe not available")
    vvis_exe, vrad_exe = find_lighting_executables(vbsp_exe, game_dir)
    if vvis_exe is None or vrad_exe is None:
        pytest.skip("Empires vvis/vrad executables not available")
    launcher = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Wine/compiler launcher not ready: {launcher.diagnostic_message}")

    base_vmf = _write_sealed_arena_vmf(tmp_path / "emp_etappe4c_wine.vmf", with_displacements=True, roof_z=1024)
    vmf_sha_before = hashlib.sha256(base_vmf.read_bytes()).hexdigest()
    be = load_vmf_scene(base_vmf, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)
    doc = be.overlay

    # 1) Diagonal 4-node func_tracktrain + path_track loop + prop_dynamic_override (+X Law!)
    doc, train_res = build_tracktrain_route_for_vmf(
        doc,
        TracktrainRouteSpec(
            waypoints_hu=(
                (-512.0, -512.0, 192.0),
                (512.0, -512.0, 192.0),
                (512.0, 512.0, 192.0),
                (-512.0, 512.0, 192.0),
            ),
            mode="loop",
            motion_kind="turning_train",
            speed_hu_s=200.0,
            wheels_hu=64.0,
            chassis_size_hu=(192.0, 96.0, 64.0),
            chassis_material=STOCK_CONCRETE,
            model_path=STOCK_MODEL,
            prefix="wine_train",
        ),
        base_objects=be.base_data.objects,
    )
    assert train_res.enforced_plus_x_law is True

    # 2) 3-pylon 3-wire overhead cable bundle (move_rope -> keyframe_rope)
    doc, rope_res = build_rope_span_for_vmf(
        doc,
        RopeSpanSpec(
            anchors_hu=((-640.0, -384.0, 448.0), (0.0, -384.0, 480.0), (640.0, -384.0, 448.0)),
            sag_hu=64.0,
            width_hu=3.0,
            rope_material="cable/cable.vmt",
            subdiv=3,
            parallel_offsets_hu=((-32.0, 0.0), (0.0, 24.0), (32.0, 0.0)),
            prefix="wine_cable",
        ),
        base_objects=be.base_data.objects,
    )
    assert rope_res.wire_count == 3

    # 3) Concrete ConvexBrush slab next to the Power-3 displacement seam + trapezoidal 4-corner info_overlay
    slab = make_box_brush(
        "cb_wine_slab",
        (0.0, -192.0, -32.0),
        (256.0, 192.0, 0.0),
        material=STOCK_CONCRETE,
        target_class="func_detail",
    )
    doc = doc.with_brushes_and_entities((*doc.convex_brushes, slab), doc.brush_entities)
    doc, ov_res = place_or_update_surface_overlay_for_vmf(
        doc,
        SurfaceOverlaySpec(
            origin_hu=(0.0, 0.0, 0.0),
            normal=(0.0, 0.0, 1.0),
            corners_uv_hu=((-96.0, -48.0), (96.0, -48.0), (128.0, 48.0), (-128.0, 48.0)),
            material=STOCK_CONCRETE,
            render_order=1,
            targetname="wine_seam_ov",
        ),
    )
    assert ov_res.entity_id

    # 4) 180-degree avalanche tunnel vault (outer_radius=256, wall_thickness=32, 8 segments, func_detail)
    doc, arch_res = create_arch_brushes_for_vmf(
        doc,
        ArchBrushSpec(
            center_hu=(0.0, 384.0, 0.0),
            axis="Y",
            outer_radius_hu=256.0,
            wall_thickness_hu=32.0,
            length_hu=384.0,
            arc_deg=180.0,
            segments=8,
            material=STOCK_CONCRETE,
            tie_to_func_detail=True,
            label_prefix="wine_tunnel",
        ),
    )
    assert len(arch_res.brush_ids) == 8

    be.apply_overlay(doc, record_history=True)
    # Guardian pre-check must report 0 tracktrain errors!
    assert scan_tracktrain_and_parenting_for_vmf(be).error_count == 0

    # Stage & execute REAL Wine vbsp.exe -> vvis.exe -fast -> vrad.exe -hdr strictly inside tmp_path
    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_etappe4c_wine",
            source_vmf_path=base_vmf,
            overlay=be.overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.QUICK_HDR,
            staging_base_dir=tmp_path / "stage_4c",
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
    )
    assert prep.success is True and prep.job is not None and prep.job.lighting_request is not None

    # Stage 1: vbsp.exe
    vbsp_req = replace(prep.job.vbsp_request, reject_leaks=True)
    vbsp_res = VBSPCompileService().compile(vbsp_req)
    vbsp_log = f"{vbsp_res.stdout}\n{vbsp_res.stderr}"
    assert vbsp_res.return_code == 0 and vbsp_res.success is True, f"VBSP failed (rc={vbsp_res.return_code}):\n{vbsp_log[-3000:]}"

    bsp_path = vbsp_res.output_bsp_path
    assert bsp_path is not None and bsp_path.is_file() and bsp_path.stat().st_size > 0
    prt_path = bsp_path.with_suffix(".prt")
    lin_path = bsp_path.with_suffix(".lin")
    assert not lin_path.exists(), f"Leak pointfile created: {lin_path}"
    assert prt_path.is_file() and prt_path.read_text(encoding="utf-8", errors="replace").startswith("PRT1")

    # Stage 2: vvis.exe -fast
    vvis_req = replace(prep.job.lighting_request, bsp_path=bsp_path, fast=True)
    vvis_res = LightingCompileService._run_stage(vvis_req, CompileStage.VVIS, vvis_req.vvis_executable)
    vvis_log = f"{vvis_res.stdout}\n{vvis_res.stderr}"
    assert vvis_res.return_code == 0 and vvis_res.success is True, f"VVIS -fast failed (rc={vvis_res.return_code}):\n{vvis_log[-3000:]}"

    # Stage 3: vrad.exe -hdr
    vrad_req = replace(
        prep.job.lighting_request,
        bsp_path=bsp_path,
        vrad_fast=True,
        hdr=True,
        hdr_only=True,
        static_prop_lighting=False,
    )
    vrad_res = LightingCompileService._run_stage(vrad_req, CompileStage.VRAD, vrad_req.vrad_executable)
    vrad_log = f"{vrad_res.stdout}\n{vrad_res.stderr}"
    assert vrad_res.return_code == 0 and vrad_res.success is True, f"VRAD -hdr failed (rc={vrad_res.return_code}):\n{vrad_log[-3000:]}"

    combined_low = f"{vbsp_log}\n{vvis_log}\n{vrad_log}".lower()
    assert "*** leaked ***" not in combined_low
    assert "overlay touching too many faces" not in combined_low
    assert "bad surface extents" not in combined_low
    assert "degenerate" not in combined_low
    assert "microbrush" not in combined_low
    # Non-destructive guarantee: base VMF untouched
    assert hashlib.sha256(base_vmf.read_bytes()).hexdigest() == vmf_sha_before
