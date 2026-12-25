"""Etappe 3B.4 comprehensive test suite for Hammer-Free 3D ConvexBrush Modeling,
Coplanar f64 Convex Hulls, Safe CSG (Clip / Zero-Overlap Hollow / Opening Stamp),
Live GUI MCP 1-Undo Bunker Construction, nf_heavy Bunker Drive-Through, and
Real Wine vbsp.exe FAST_REGION_CORDON Compile.

Designed to pass identically under BOTH ``MAPIRE_BACKEND=native`` AND
``MAPIRE_BACKEND=python``.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, TypeVar

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    BrushEditError,
    ConvexBrush,
    Faction,
    OpeningSpec,
    ProjectState,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    bevel_brush_edge,
    clip_convex_brush,
    clip_convex_brush_detailed,
    deform_brush_edge_delta,
    deform_brush_vertices_convex,
    ensure_valid,
    extract_brush_topology,
    generate_terrain,
    hollow_convex_brush,
    hollow_convex_brush_detailed,
    make_box_brush,
    make_wedge_brush,
    punch_brush_opening,
    punch_brush_opening_detailed,
    push_pull_brush_face,
    tilt_brush_face,
    wrap_brush_face_uv_on_brush,
)
from core.agent_context import format_agent_scene_dossier
from core.convex_brush_uv import TOOL_NODRAW, validate_valve220_axes
from core.live_bridge_protocol import ERR_BUSY_ACTIVE_GESTURE, SESSIONS_DIR_ENV_VAR, send_bridge_request
from core.native_backend import reset_native_backend_cache
from core.scene.overlay import VmfCordonBox, VmfOverlayDocument
from source.compiler.profiles import CompileProfile
from source.compiler.service import VBSPCompileService
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable
from ui.brush_clip_tool_3d import BrushClipTool3D
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

T = TypeVar("T")

_SEALED_ROOM_VMF = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_05"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "1"
\t\t\t"plane" "(-1024 1024 0) (1024 1024 0) (1024 -1024 0)"
\t\t\t"material" "COMMON/STENE/CONCRETEWALL002"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "2"
\t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "3"
\t\t\t"plane" "(-1024 1024 0) (-1024 -1024 0) (-1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "4"
\t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "5"
\t\t\t"plane" "(1024 1024 0) (-1024 1024 0) (-1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "6"
\t\t\t"plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
}
entity
{
\t"id" "10"
\t"classname" "info_player_start"
\t"origin" "0 0 64"
\t"angles" "0 0 0"
}
entity
{
\t"id" "11"
\t"classname" "light_environment"
\t"origin" "0 0 384"
\t"angles" "0 45 0"
\t"pitch" "-45"
\t"_light" "255 245 220 400"
\t"_ambient" "160 180 210 120"
}
"""


def _app() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


def _flat_procedural_state() -> ProjectState:
    base = ensure_valid(
        ProjectState(
            map_name="emp_bunker_3b_test",
            seed=77,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            be_base=Base(Faction.BE, -2560.0, 0.0, base_height=128.0),
            nf_base=Base(Faction.NF, 2560.0, 0.0, base_height=128.0),
            symmetry_mode=SymmetryMode.OFF,
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        )
    )
    terrain = generate_terrain(base)
    return replace(base, terrain_result=terrain)


def _run_with_qt_events(fn: Callable[[], T], *, timeout_s: float = 20.0) -> T:
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    app = _app()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for live GUI bridge call")
    t.join(timeout=1.0)
    app.processEvents()
    if "exc" in box:
        raise box["exc"]
    return box["result"]


def _aabb_interior_overlap_volume(a: ConvexBrush, b: ConvexBrush) -> float:
    amin, amax = a.bounds_min, a.bounds_max
    bmin, bmax = b.bounds_min, b.bounds_max
    ox = max(0.0, min(amax[0], bmax[0]) - max(amin[0], bmin[0]))
    oy = max(0.0, min(amax[1], bmax[1]) - max(amin[1], bmin[1]))
    oz = max(0.0, min(amax[2], bmax[2]) - max(amin[2], bmin[2]))
    return ox * oy * oz


# ======================================================================
# 1) Push/Pull, Collapse Guard, Texture-Lock, Tilt & Alt+RMB UV Edge-Wrap
# ======================================================================


def test_push_pull_collapse_guard_texture_lock_and_uv_edge_wrap() -> None:
    """Verify face push/pull, <1 HU collapse & bounds guard, Rodrigues tilt, and 90° + 30° UV edge-wrap."""
    box = make_box_brush("box_01", (-128.0, -64.0, 0.0), (128.0, 64.0, 128.0), auto_nodraw_hidden=False)

    # 1a) Grid extrusion & Texture-Lock invariance on standing/stretched neighbor faces
    pulled = push_pull_brush_face(box, "+x", 64.0, texture_lock=True)
    assert math.isclose(pulled.bounds_max[0], 192.0, abs_tol=1e-6)
    assert math.isclose(pulled.volume_hu3, 320.0 * 128.0 * 128.0, rel_tol=1e-6)
    # Standing +y wall keeps exact world-locked UVs at original shared corners
    for pt in ((0.0, 64.0, 0.0), (128.0, 64.0, 128.0)):
        assert box.faces[4].project_uv(pt) == pulled.faces[4].project_uv(pt)

    # 1b) Collapse guard rejects < 1.0 HU thickness, and clamp=True stops at >= 1.0 HU safely
    with pytest.raises(BrushEditError) as exc_info:
        push_pull_brush_face(box, "+x", -255.5, texture_lock=True)
    assert exc_info.value.code in ("COLLAPSE_GUARD", "FACE_DEGENERATE")
    assert exc_info.value.clamped_value is not None

    clamped = push_pull_brush_face(box, "+x", -999.0, texture_lock=True, clamp=True)
    assert clamped.min_thickness_hu >= 1.0 - 1e-3
    assert clamped.volume_hu3 >= 1.0

    # Bounds guard rejects > ±16288 HU
    with pytest.raises(BrushEditError) as exc_oob:
        push_pull_brush_face(box, "+x", 16500.0, texture_lock=True)
    assert exc_oob.value.code == "BOUNDS_EXCEEDED"

    # 1c) Face tilt carries Valve-220 UV via Rodrigues rotation + valid non-collinear axes
    tilted = tilt_brush_face(box, "+z", (0.25, 0.0, 0.96824583655), texture_lock=True)
    for f in tilted.faces:
        assert f.uaxis is not None and f.vaxis is not None
        validate_valve220_axes(f.normal, f.uaxis, f.vaxis, f.u_scale, f.v_scale)

    # 1d) Alt+RMB UV Edge-Wrap across a 90° corner (shared edge vertices match < 1e-4!)
    box_shift = replace(
        box,
        faces=tuple(
            replace(f, uaxis=(f.uaxis[0], f.uaxis[1], f.uaxis[2], 37.5), vaxis=(f.vaxis[0], f.vaxis[1], f.vaxis[2], -19.25))  # type: ignore[index]
            if i == 2
            else f
            for i, f in enumerate(box.faces)
        ),
    )
    wrapped_90 = wrap_brush_face_uv_on_brush(box_shift, "+x", box_shift, "+y", mode="edge_wrap")
    g90 = wrapped_90.geometry()
    v_px = g90.faces[2].vertices
    v_py = g90.faces[4].vertices
    shared_90 = [pt for pt in v_px if float(np.min(np.linalg.norm(v_py - pt, axis=1))) < 1e-2]
    assert len(shared_90) == 2
    for pt in shared_90:
        uv_src = wrapped_90.faces[2].project_uv(pt)
        uv_dst = wrapped_90.faces[4].project_uv(pt)
        assert math.hypot(uv_src[0] - uv_dst[0], uv_src[1] - uv_dst[1]) < 1e-4

    # 1e) Alt+RMB UV Edge-Wrap across a 30° sloped ramp (shared edge vertices match < 1e-4!)
    ramp_h = 256.0 * math.tan(math.radians(30.0))
    ramp = make_wedge_brush(
        "ramp_30",
        origin=(0.0, 0.0, 0.0),
        u_axis=(1.0, 0.0, 0.0),
        v_axis=(0.0, 1.0, 0.0),
        w_axis=(0.0, 0.0, 1.0),
        length_u=256.0,
        width_v=128.0,
        height_w=ramp_h,
        ramp_dir="+u",
        auto_nodraw_hidden=False,
    )
    # Face 0 is the 30° slope, Face 3 is the +y vertical side wall
    wrapped_30 = wrap_brush_face_uv_on_brush(ramp, 0, ramp, 3, mode="edge_wrap")
    g30 = wrapped_30.geometry()
    v_slope = g30.faces[0].vertices
    v_side = g30.faces[3].vertices
    shared_30 = [pt for pt in v_slope if float(np.min(np.linalg.norm(v_side - pt, axis=1))) < 1e-2]
    assert len(shared_30) == 2
    for pt in shared_30:
        uv_src = wrapped_30.faces[0].project_uv(pt)
        uv_dst = wrapped_30.faces[3].project_uv(pt)
        assert math.hypot(uv_src[0] - uv_dst[0], uv_src[1] - uv_dst[1]) < 1e-4

    # Planar copy between co-aligned/angled faces succeeds cleanly without collinearity crash
    planar_30 = wrap_brush_face_uv_on_brush(ramp, 0, ramp, 3, mode="planar")
    for f in planar_30.faces:
        assert f.uaxis is not None and f.vaxis is not None
        validate_valve220_axes(f.normal, f.uaxis, f.vaxis, f.u_scale, f.v_scale)


# ======================================================================
# 2) Convex-Hull Guarantee, Coplanar Facet Merging & 45° Edge Bevel
# ======================================================================


def test_convex_hull_guarantee_coplanar_merging_and_45deg_bevel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-vertex twist convexity, top-edge->5-face wedge merging (native==python), and 45° bevel."""
    box = make_box_brush("box_deform", (0.0, 0.0, 0.0), (256.0, 128.0, 128.0), auto_nodraw_hidden=False)
    topo = extract_brush_topology(box)
    assert topo.vertices.shape[0] == 8

    # 2a) Pulling ONE top corner down (would twist top + two side quads if naive) -> 100% convex watertight hull!
    top_corner_idx = int(np.argmax(topo.vertices[:, 0] + topo.vertices[:, 1] + topo.vertices[:, 2]))
    tc = topo.vertices[top_corner_idx]
    twisted = deform_brush_vertices_convex(box, {top_corner_idx: [tc[0], tc[1], 32.0]})
    g_tw = twisted.geometry()
    all_v = np.vstack([f.vertices for f in g_tw.faces])
    # Verify strict convexity: every vertex satisfies dot(n_i, v) <= d_i + 1e-3 for EVERY face plane!
    for f in twisted.faces:
        n = np.array(f.normal, dtype=np.float64)
        max_violation = float(np.max((all_v @ n) - f.dist))
        assert max_violation <= 1e-3, f"Non-convex vertex violation {max_violation}"
    # Unmodified faces (-x, -y, -z) stay flat single planes (never shattered into triangles)
    assert 7 <= len(twisted.faces) <= 8

    # 2b) Pulling ENTIRE top +x edge down to bottom -> EXACTLY 5 flat polygon faces (identical native == python!)
    wedge_results: dict[str, tuple[int, float, list[tuple[float, float, float]]]] = {}
    monkeypatch.delenv("MAPIRE_REQUIRE_NATIVE", raising=False)
    for backend in ("native", "python"):
        monkeypatch.setenv("MAPIRE_BACKEND", backend)
        reset_native_backend_cache()
        wedge = deform_brush_edge_delta(box, ("+z", "+x"), (0.0, 0.0, -128.0))
        assert len(wedge.faces) == 5, f"[{backend}] Expected exact 5 coplanar-merged faces, got {len(wedge.faces)}"
        assert math.isclose(wedge.volume_hu3, 0.5 * 256.0 * 128.0 * 128.0, rel_tol=1e-5)
        wedge_results[backend] = (
            len(wedge.faces),
            round(wedge.volume_hu3, 3),
            sorted((round(f.normal[0], 5), round(f.normal[1], 5), round(f.normal[2], 5)) for f in wedge.faces),
        )
    monkeypatch.delenv("MAPIRE_BACKEND", raising=False)
    reset_native_backend_cache()
    assert wedge_results["native"] == wedge_results["python"]

    # 2c) 45° Edge Bevel
    beveled = bevel_brush_edge(box, ("+z", "+x"), 24.0)
    assert len(beveled.faces) == 7
    bev_face = beveled.faces[-1]
    expected_n = (1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0))
    assert math.isclose(bev_face.normal[0], expected_n[0], abs_tol=1e-6)
    assert math.isclose(bev_face.normal[1], expected_n[1], abs_tol=1e-6)
    assert math.isclose(bev_face.normal[2], expected_n[2], abs_tol=1e-6)
    # Volume removed by 45° chamfer of leg 24 HU along 128 HU edge is 0.5 * 24 * 24 * 128 = 36864 HU^3
    assert math.isclose(beveled.volume_hu3, box.volume_hu3 - 0.5 * 24.0 * 24.0 * 128.0, rel_tol=1e-5)


# ======================================================================
# 3) Shift+X 3D Laser Clip, Zero-Overlap Hollow & Splinter-Free Openings
# ======================================================================


def test_laser_clip_zero_overlap_hollow_and_splinter_free_openings() -> None:
    """Verify exact clip volume split, 6-slab zero-overlap hollow, general convex hollow, and 3/4-box openings."""
    block = make_box_brush("bunker_blk", (-320.0, -320.0, 0.0), (320.0, 320.0, 320.0), auto_nodraw_hidden=True)

    # 3a) Clip both preserves exact volume (vol_a + vol_b == vol_orig within 1e-3); outside -> no-op; <1 HU -> rejected
    p_front, p_back = clip_convex_brush(block, (48.0, 0.0, 0.0), (1.0, 0.35, 0.0), keep="both")
    assert abs((p_front.volume_hu3 + p_back.volume_hu3) - block.volume_hu3) < 1e-2

    noop = clip_convex_brush_detailed(block, (1000.0, 0.0, 0.0), (1.0, 0.0, 0.0), keep="both")
    assert noop.clipped is False and noop.brushes == (block,)

    with pytest.raises(BrushEditError) as exc_sliver:
        clip_convex_brush(block, (319.5, 0.0, 0.0), (1.0, 0.0, 0.0), keep="both")
    assert exc_sliver.value.code == "CLIP_SLIVER_REJECTED"

    # 3b) Hollow 640×640×320 with 32 HU walls -> EXACTLY 6 slabs, exact volume, 0 pairwise AABB overlap!
    hollow_res = hollow_convex_brush_detailed(block, 32.0)
    slabs = hollow_res.brushes
    assert len(slabs) == 6
    expected_vol = 640.0 * 640.0 * 320.0 - 576.0 * 576.0 * 256.0
    assert math.isclose(sum(s.volume_hu3 for s in slabs), expected_vol, rel_tol=1e-6)
    for i in range(len(slabs)):
        for j in range(i + 1, len(slabs)):
            ov = _aabb_interior_overlap_volume(slabs[i], slabs[j])
            assert ov < 1e-4, f"Hollow slabs {slabs[i].brush_id} & {slabs[j].brush_id} overlap by {ov} HU^3!"

    # General non-box convex hollowing (beveled block -> 7 slabs, 0 volume overlap)
    bev_blk = bevel_brush_edge(block, ("+z", "+x"), 64.0)
    bev_slabs = hollow_convex_brush(bev_blk, 32.0)
    assert len(bev_slabs) == 7
    inner_bev = ConvexBrush(
        "__inner_check__",
        tuple(replace(f, dist=f.dist - 32.0) for f in bev_blk.faces),
    )
    assert math.isclose(sum(s.volume_hu3 for s in bev_slabs), bev_blk.volume_hu3 - inner_bev.volume_hu3, rel_tol=1e-5)

    # 3c) Punch Opening: Heavy Tank Hangar Gate (320×224, sill=0) -> EXACTLY 3 boxes;
    #     Bunker Embrasure (160×48, sill=56) -> EXACTLY 4 boxes, with identical parent UV phase!
    front_wall = next(s for s in slabs if s.brush_id == hollow_res.roles["wall_neg_x"])
    back_wall = next(s for s in slabs if s.brush_id == hollow_res.roles["wall_pos_x"])

    gate_res = punch_brush_opening_detailed(
        front_wall,
        OpeningSpec.from_preset("hangar_gate", face_selector="-x"),
    )
    assert len(gate_res.brushes) == 3
    assert set(gate_res.roles.keys()) == {"left_post", "right_post", "lintel"}
    assert math.isclose(
        sum(b.volume_hu3 for b in gate_res.brushes),
        front_wall.volume_hu3 - 320.0 * 224.0 * 32.0,
        rel_tol=1e-6,
    )
    # Exact Valve-220 UV world phase continuity across all 3 sub-boxes!
    parent_front_face = next(f for f in front_wall.faces if f.normal[0] < -0.99)
    for sub in gate_res.brushes:
        sub_front_face = next(f for f in sub.faces if f.normal[0] < -0.99)
        assert sub_front_face.uaxis == parent_front_face.uaxis
        assert sub_front_face.vaxis == parent_front_face.vaxis

    embr_res = punch_brush_opening_detailed(
        back_wall,
        OpeningSpec.from_preset("bunker_embrasure", face_selector="+x", reveal_material=TOOL_NODRAW),
    )
    assert len(embr_res.brushes) == 4
    assert set(embr_res.roles.keys()) == {"left_post", "right_post", "lintel", "sill"}
    assert math.isclose(
        sum(b.volume_hu3 for b in embr_res.brushes),
        back_wall.volume_hu3 - 160.0 * 48.0 * 32.0,
        rel_tol=1e-6,
    )
    parent_back_face = next(f for f in back_wall.faces if f.normal[0] > 0.99)
    for sub in embr_res.brushes:
        sub_back_face = next(f for f in sub.faces if f.normal[0] > 0.99)
        assert sub_back_face.uaxis == parent_back_face.uaxis
        assert sub_back_face.vaxis == parent_back_face.vaxis
    assert any(f.material == TOOL_NODRAW for b in embr_res.brushes for f in b.faces)

    # Strict opening validator rejects non-rectangular wedge & out-of-bounds openings (NEVER splinters!)
    wedge = deform_brush_edge_delta(block, ("+z", "+x"), (0.0, 0.0, -320.0))
    with pytest.raises(BrushEditError) as exc_nw:
        punch_brush_opening(wedge, OpeningSpec.from_preset("infantry_door", face_selector="-x"))
    assert exc_nw.value.code == "NON_RECTANGULAR_WALL"

    with pytest.raises(BrushEditError) as exc_oob:
        punch_brush_opening(front_wall, OpeningSpec(face_selector="-x", width_hu=700.0, height_hu=128.0))
    assert exc_oob.value.code == "OPENING_OUT_OF_WALL_BOUNDS"


# ======================================================================
# 4) End-to-End Bunker (1 Live MCP Batch, 1 Undo) + nf_heavy Drive-Through
#    + Real Wine vbsp.exe Compile + Live Context Face Overview + Busy Guard
# ======================================================================


def test_e2e_live_mcp_bunker_nf_heavy_drive_through_wine_vbsp_and_one_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build a complete hollow bunker with Hangar Gate, Embrasure, Beveled Roof & Ramp in ONE live MCP batch,
    verify nf_heavy drives inside through the gate (blocked by side wall), compile with real Wine vbsp.exe,
    and revert everything cleanly in 1x Ctrl+Z."""
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sess_dir))

    app = _app()
    state = _flat_procedural_state()
    assert state.terrain_result is not None
    base_z = float(state.terrain_result.heightfield.sample_world(0.0, 0.0))
    ctrl = ProjectController(state)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()
    try:
        bridge = win._live_bridge
        assert bridge is not None and bridge.manifest is not None
        manifest = bridge.manifest

        # 4a) Build the ENTIRE bunker in ONE single live MCP mapire_apply_scene_batch call (= 1 Undo step!)
        batch_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Etappe 3B.4 Hammer-Free Tank Bunker",
                    "operations": [
                        {
                            "op": "create_convex_brush",
                            "brush_id": "bunker_core",
                            "shape": "box",
                            "bounds_min": [-320.0, -320.0, base_z],
                            "bounds_max": [320.0, 320.0, base_z + 320.0],
                            "target_class": "worldspawn",
                            "auto_nodraw_hidden": True,
                            "label": "Heavy Tank Bunker",
                        },
                        {
                            "op": "hollow_convex_brush",
                            "brush_id": "$step_0",
                            "wall_thickness_hu": 32.0,
                        },
                        {
                            "op": "punch_brush_opening",
                            "brush_id": "$step_1.wall_neg_x",
                            "face_selector": "-x",
                            "preset": "hangar_gate",
                        },
                        {
                            "op": "punch_brush_opening",
                            "brush_id": "$step_1.wall_pos_x",
                            "face_selector": "+x",
                            "preset": "bunker_embrasure",
                        },
                        {
                            "op": "bevel_brush_edge",
                            "brush_id": "$step_1.roof",
                            "edges": [["+z", "+x"], ["+z", "-x"], ["+z", "+y"], ["+z", "-y"]],
                            "inset_hu": 16.0,
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "bunker_ramp",
                            "shape": "box",
                            "bounds_min": [-576.0, -160.0, base_z - 4.0],
                            "bounds_max": [-320.0, 160.0, base_z + 32.0],
                            "target_class": "func_detail",
                            "auto_nodraw_hidden": True,
                            "label": "Tank Approach Ramp",
                        },
                        {
                            "op": "deform_brush_edge_or_vertices",
                            "brush_id": "bunker_ramp",
                            "edge": ["+z", "-x"],
                            "delta_xyz": [0.0, 0.0, -36.0],
                        },
                    ],
                },
            )
        )
        assert batch_resp["ok"] is True, f"Live MCP batch failed: {batch_resp}"
        batch_data = batch_resp["data"]
        assert batch_data["ok"] is True
        assert batch_data["undo_steps_added"] == 1
        assert batch_data["operation_count"] == 7

        # Verify exact bunker piece inventory: 1 floor + 1 beveled roof (10 faces) + 2 side walls
        # + 3 front gate pieces + 4 back embrasure pieces + 1 5-face approach ramp = 12 brushes!
        brushes = ctrl.state.convex_brushes
        assert len(brushes) == 12
        roof = next(b for b in brushes if b.brush_id == "bunker_core_roof")
        assert roof.face_count == 10
        ramp = next(b for b in brushes if b.brush_id == "bunker_ramp")
        assert ramp.face_count == 5

        # 4b) Select the beveled roof via MCP focus_or_select & verify live context + Dossier expose per-face details!
        sel_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "focus_or_select",
                {"ref": {"kind": "convex_brush", "item_id": "bunker_core_roof"}},
            )
        )
        assert sel_resp["ok"] is True
        ctx_data = sel_resp["data"]
        selected_roof = next(
            (r for r in ctx_data["selected_refs"] if r.get("kind") == "convex_brush" and r.get("item_id") == "bunker_core_roof"),
            None,
        )
        assert selected_roof is not None
        assert len(selected_roof["faces"]) == 10
        for f_info in selected_roof["faces"]:
            assert set(f_info.keys()) >= {"face_index", "normal", "center_hu", "area", "material"}
        dossier = format_agent_scene_dossier(ctx_data)
        assert "Selected Brush Faces" in dossier and "bunker_core_roof" in dossier

        # 4c) Verify STUDIO_BUSY_ACTIVE_GESTURE blocks mutating MCP calls during active Shift+X Laser Clip / Sub-Object drag
        vp = win._ensure_viewport_3d()
        win._sync_viewport_3d_scene()
        app.processEvents()
        clip_tool: BrushClipTool3D = vp.canvas._brush_clip
        clip_tool.active = True
        try:
            busy_resp = _run_with_qt_events(
                lambda: send_bridge_request(
                    manifest,
                    "apply_scene_batch",
                    {"operations": [{"op": "push_pull_brush_face", "brush_id": "bunker_core_roof", "face_index": "+z", "delta_hu": 16.0}]},
                )
            )
            assert busy_resp["ok"] is False
            assert busy_resp["error_code"] == ERR_BUSY_ACTIVE_GESTURE
        finally:
            clip_tool.cancel(vp.canvas)

        # 4d) Probe 1: nf_heavy drives UP the ramp & THROUGH the 320×224 Hangar Gate right into the hollow bunker!
        drive_in_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "probe_tactics_and_vehicle",
                {
                    "start_xy": [-768.0, 0.0],
                    "goal_xy": [0.0, 0.0],
                    "unit": "nf_heavy",
                    "goal_tolerance_hu": 96.0,
                    "max_time_s": 25.0,
                    "include_check_report": False,
                },
            )
        )
        assert drive_in_resp["ok"] is True
        probe_in = drive_in_resp["data"]["drive_probe"]
        assert probe_in["reached_goal"] is True, f"nf_heavy failed to drive through Hangar Gate into bunker: {probe_in}"
        # Must be parked on the interior floor (≈ base_z + 32 HU), NOT teleported onto the roof (base_z + 320 HU)!
        assert base_z + 16.0 <= probe_in["final_position_hu"][2] <= base_z + 64.0

        # 4e) Probe 2: nf_heavy aimed at the solid front side wall beside the gate (y = -240) MUST be blocked!
        drive_wall_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "probe_tactics_and_vehicle",
                {
                    "start_xy": [-640.0, -240.0],
                    "goal_xy": [0.0, -240.0],
                    "unit": "nf_heavy",
                    "goal_tolerance_hu": 96.0,
                    "max_time_s": 12.0,
                    "include_check_report": False,
                },
            )
        )
        assert drive_wall_resp["ok"] is True
        probe_wall = drive_wall_resp["data"]["drive_probe"]
        assert probe_wall["reached_goal"] is False, f"nf_heavy drove through solid bunker side wall!: {probe_wall}"
        assert probe_wall["final_position_hu"][0] < -300.0

        # 4f) Compile the EXACT 12-brush MCP bunker with real Wine vbsp.exe (FAST_REGION_CORDON in /tmp)
        game_dir = find_empires_game_dir()
        vbsp_exe = find_vbsp_executable(game_dir)
        wine_bin = shutil.which("wine") or shutil.which("wine64")
        if game_dir is not None and vbsp_exe is not None and (vbsp_exe.suffix.lower() != ".exe" or wine_bin):
            vmf_path = tmp_path / "emp_bunker_3b_cordon.vmf"
            vmf_path.write_text(_SEALED_ROOM_VMF, encoding="utf-8")
            vmf_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()
            # Seat the 12 MCP bunker brushes cleanly at z=0 inside the sealed cordon room
            grounded_brushes = tuple(b.translated(0.0, 0.0, -base_z, texture_lock=True) for b in brushes)
            cordon = VmfCordonBox(enabled=True, min_xyz=(-768.0, -768.0, -96.0), max_xyz=(768.0, 768.0, 512.0))
            overlay = VmfOverlayDocument(
                source_vmf=vmf_path.name,
                source_vmf_sha256=vmf_sha,
                cordon=cordon,
                convex_brushes=grounded_brushes,
            )
            prep = ExportAndCompileService().prepare_vmf_scene_compile(
                VmfSceneCompilePrepRequest(
                    scene_name="emp_bunker_3b_cordon",
                    source_vmf_path=vmf_path,
                    overlay=overlay,
                    compiler_executable=vbsp_exe,
                    game_dir=game_dir,
                    compile_profile=CompileProfile.FAST_REGION_CORDON,
                    staging_base_dir=tmp_path / "stage_vbsp_3b",
                )
            )
            assert prep.success is True and prep.job is not None
            res = VBSPCompileService().compile(prep.job.vbsp_request)
            assert res.success is True, f"Real Wine vbsp.exe failed (rc={res.return_code}):\n{res.stdout}\n{res.stderr}"
            assert res.return_code == 0
            bsp_path = prep.job.vbsp_request.output_bsp_path
            prt_path = bsp_path.with_suffix(".prt")
            lin_path = bsp_path.with_suffix(".lin")
            assert bsp_path.is_file() and bsp_path.stat().st_size > 4096
            assert bsp_path.read_bytes()[:4] == b"VBSP"
            assert prt_path.is_file() and prt_path.stat().st_size > 0
            assert not lin_path.exists(), f"Leak pointfile detected: {lin_path}"
            print(
                f"[VBSP-3B4] rc={res.return_code} brushes={len(grounded_brushes)} "
                f"bsp_bytes={bsp_path.stat().st_size} prt_bytes={prt_path.stat().st_size} leaks=0"
            )

        # 4g) Exactly 1x Ctrl+Z (Undo) reverts the ENTIRE 7-op / 12-brush MCP bunker spurlos!
        ctrl.undo()
        assert len(ctrl.state.convex_brushes) == 0
    finally:
        win.close()
        _app().processEvents()
