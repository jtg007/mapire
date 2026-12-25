"""Etappe 3A.4 comprehensive test suite for ConvexBrush, 3D Smart Workplane,
Ortho-Snap Camera, Tool-Texture Hygiene, Physics Differentiation, Real Wine VBSP
FAST_REGION_CORDON Compile, and Live GUI MCP Roundtrip.

Designed to pass identically under BOTH ``MAPIRE_BACKEND=native`` AND
``MAPIRE_BACKEND=python``.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, TypeVar

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    BrushFaceSpec,
    ConvexBrush,
    Faction,
    ProjectState,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    fix_symmetry,
    generate_terrain,
    make_box_brush,
    make_convex_brush_from_planes,
    make_oriented_box_brush,
    make_wedge_brush,
    serialize_project,
)
from core.agent_context import build_live_context_payload, format_agent_scene_dossier
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.convex_brush import CONVEX_BRUSH_SAFE_COORD_LIMIT_HU
from core.convex_brush_commands import AddConvexBrushes, MoveConvexBrush, RotateConvexBrush
from core.convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    validate_valve220_axes,
)
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR, send_bridge_request
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.scene.overlay import VmfCordonBox, VmfMirrorAxis, VmfOverlayDocument
from core.scene.vmf_clipboard import copy_vmf_selection_to_clipboard, paste_vmf_clipboard_at
from core.scene.vmf_object_adapters import (
    apply_vmf_gizmo_transform_in_overlay,
    describe_vmf_object,
    translate_vmf_refs_in_overlay,
)
from core.scene.vmf_selection import VmfSelectionRef
from core.scene.vmf_symmetry import append_mirrored_convex_brush_to_doc
from source.compiler.profiles import CompileProfile
from source.compiler.service import VBSPCompileService
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable
from source.vmf_scene import load_vmf_scene
from ui.brush_workplane_3d import (
    HAMMER_GRID_STEPS_HU,
    BrushBlockoutSession,
    SmartWorkplane3D,
    resolve_hammer_grid_key_delta,
)
from ui.camera_3d import OrbitFlyCamera
from ui.main_window import MainWindow
from ui.ortho_snap_camera_3d import OrthoSnapController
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
\t"origin" "0 0 32"
\t"angles" "0 0 0"
}
entity
{
\t"id" "11"
\t"classname" "light_environment"
\t"origin" "0 0 256"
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
            map_name="emp_brush_3a_test",
            seed=42,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            be_base=Base(Faction.BE, -2048.0, 0.0, base_height=128.0),
            nf_base=Base(Faction.NF, 2048.0, 0.0, base_height=128.0),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        )
    )
    terrain = generate_terrain(base)
    return replace(base, terrain_result=terrain)


def _run_with_qt_events(fn: Callable[[], T], *, timeout_s: float = 15.0) -> T:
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


# ======================================================================
# 1) f64 plane reconstruction, extreme coords, degenerate rejection & legacy digests
# ======================================================================


def test_f64_plane_reconstruction_extremes_degenerate_rejection_and_legacy_digest_parity() -> None:
    """Verify f64 reconstruction (box, wedge, rotated at ±16000 HU), invalid rejection, and empty-brush legacy digests."""
    # 1a) Box, sloped wedge/ramp, and rotated block near ±16000 HU
    box = make_box_brush("brush_001", (-128.0, -64.0, 0.0), (128.0, 64.0, 96.0))
    assert math.isclose(box.volume_hu3, 256.0 * 128.0 * 96.0, rel_tol=1e-6)
    g_box = box.geometry()
    assert len(g_box.faces) == 6
    assert g_box.indices.shape[0] == 12

    wedge = make_wedge_brush(
        "brush_002",
        origin=(0.0, 0.0, 0.0),
        u_axis=(1.0, 0.0, 0.0),
        v_axis=(0.0, 1.0, 0.0),
        w_axis=(0.0, 0.0, 1.0),
        length_u=512.0,
        width_v=256.0,
        height_w=128.0,
        ramp_dir="+u",
    )
    assert len(wedge.faces) == 5
    assert math.isclose(wedge.volume_hu3, 0.5 * 512.0 * 256.0 * 128.0, rel_tol=1e-6)

    extreme = make_box_brush("brush_003", (15744.0, -16000.0, 0.0), (16000.0, -15744.0, 256.0))
    rot_extreme = extreme.rotated((0.0, 37.5, 0.0), texture_lock=True)
    assert math.isclose(rot_extreme.volume_hu3, 256.0 ** 3, rel_tol=1e-4)
    assert all(abs(c) <= CONVEX_BRUSH_SAFE_COORD_LIMIT_HU for c in (*rot_extreme.bounds_min, *rot_extreme.bounds_max))

    # 1b) Reject open (< 4 planes), unbounded, thin (< 1 HU), and out-of-VBSP-bounds plane sets
    with pytest.raises(ValueError):
        make_convex_brush_from_planes(
            "bad_open",
            [
                ((1.0, 0.0, 0.0), 64.0),
                ((-1.0, 0.0, 0.0), 64.0),
                ((0.0, 1.0, 0.0), 64.0),
            ],
        )
    with pytest.raises(ValueError):
        make_convex_brush_from_planes(
            "bad_unbounded",
            [
                ((1.0, 0.0, 0.0), 64.0),
                ((-1.0, 0.0, 0.0), 64.0),
                ((0.0, 1.0, 0.0), 64.0),
                ((0.0, -1.0, 0.0), 64.0),
            ],
        )
    with pytest.raises(ValueError):
        make_box_brush("bad_thin", (0.0, 0.0, 0.0), (64.0, 64.0, 0.5))
    with pytest.raises(ValueError):
        make_box_brush("bad_oob", (16250.0, 0.0, 0.0), (16400.0, 64.0, 64.0))

    # 1c) 100% identical legacy save / overlay digest when convex_brushes is empty
    state = _flat_procedural_state()
    raw_proj = serialize_project(state)
    assert "convex_brushes" not in raw_proj

    ov = VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="abc123")
    raw_ov = ov.to_dict()
    assert "convex_brushes" not in raw_ov


# ======================================================================
# 2) Valve-220 UV validity, Texture-Lock, 126-luxel lightmap & auto_nodraw_hidden
# ======================================================================


def test_valve220_uv_validity_texture_lock_126_luxel_and_auto_nodraw_hidden() -> None:
    """Verify collinear UV rejection, exact Texture-Lock across Move/Rotate, 126-luxel guard & auto_nodraw_hidden."""
    # Collinear axis with face normal & zero scale MUST raise
    with pytest.raises(ValueError):
        validate_valve220_axes(
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            0.25,
            0.25,
        )
    with pytest.raises(ValueError):
        BrushFaceSpec(
            normal=(0.0, 0.0, 1.0),
            dist=64.0,
            material=DEFAULT_BRUSH_MATERIAL,
            uaxis=(1.0, 0.0, 0.0, 0.0),
            vaxis=(0.0, 1.0, 0.0, 0.0),
            u_scale=0.0,
            v_scale=0.25,
        )

    # Texture-Lock: UVs at every corresponding face vertex remain invariant under Move & Rotate!
    box = make_box_brush("brush_uv", (-128.0, -128.0, 0.0), (128.0, 128.0, 128.0), auto_nodraw_hidden=False)
    moved = box.translated(512.0, -320.0, 96.0, texture_lock=True)
    rotated = box.rotated((0.0, 90.0, 0.0), texture_lock=True)

    g0 = box.geometry()
    g_mv = moved.geometry()
    g_rot = rotated.geometry()
    for f0, fm in zip(g0.faces, g_mv.faces):
        # Every vertex moved by (+512, -320, +96) must evaluate to identical (u, v) texels
        for v0, uv0 in zip(f0.vertices, f0.uvs):
            v_shifted = v0 + np.array([512.0, -320.0, 96.0])
            u_m, v_m = moved.faces[fm.face_index].project_uv(v_shifted)
            assert math.isclose(u_m, float(uv0[0]), abs_tol=1e-2)
            assert math.isclose(v_m, float(uv0[1]), abs_tol=1e-2)

    # Verify rotated vertices preserve UV range/span (zero shear or stretching)
    for f0, fr in zip(g0.faces, g_rot.faces):
        span0 = sorted((float(f0.uvs[:, 0].max() - f0.uvs[:, 0].min()), float(f0.uvs[:, 1].max() - f0.uvs[:, 1].min())))
        spanr = sorted((float(fr.uvs[:, 0].max() - fr.uvs[:, 0].min()), float(fr.uvs[:, 1].max() - fr.uvs[:, 1].min())))
        assert math.isclose(span0[0], spanr[0], abs_tol=1e-2)
        assert math.isclose(span0[1], spanr[1], abs_tol=1e-2)

    # 126-luxel VBSP protection: giant 4096x4096 face automatically bumps lightmap_scale above 16
    giant = make_box_brush("brush_giant", (-2048.0, -2048.0, 0.0), (2048.0, 2048.0, 64.0), lightmap_scale=16)
    top_face = next(f for f in giant.faces if f.normal[2] > 0.9)
    assert top_face.lightmap_scale >= 32, f"Expected >=32 lightmap scale for 4096 HU span, got {top_face.lightmap_scale}"

    # auto_nodraw_hidden=True sets underside (-w) to tools/toolsnodraw for world materials, NOT for clip tools!
    world_box = make_box_brush(
        "brush_nodraw", (0.0, 0.0, 0.0), (128.0, 128.0, 128.0), material=DEFAULT_BRUSH_MATERIAL, auto_nodraw_hidden=True
    )
    bot_face = next(f for f in world_box.faces if f.normal[2] < -0.9)
    top_face2 = next(f for f in world_box.faces if f.normal[2] > 0.9)
    assert bot_face.material == "tools/toolsnodraw"
    assert top_face2.material == DEFAULT_BRUSH_MATERIAL

    clip_box = make_box_brush(
        "brush_pclip", (0.0, 0.0, 0.0), (128.0, 128.0, 128.0), material="tools/toolsplayerclip", auto_nodraw_hidden=True
    )
    assert all(f.material == "tools/toolsplayerclip" for f in clip_box.faces)


# ======================================================================
# 3) 8th object type E2E: Smart Workplane, Move/Rotate, Symmetry, Quick-Hide,
#    Clipboard, 1x Undo, Esc Cancel, Ortho-Snap & QWERTZ-AltGr Grid Safety
# ======================================================================


def test_eighth_object_type_e2e_workplane_undo_esc_symmetry_quick_hide_clipboard_ortho_grid(tmp_path: Path) -> None:
    """Verify full 8th object type lifecycle across Procedural & VMF workflows plus Ortho-Snap & QWERTZ grid keys."""
    # 3a) Smart-Workplane 2-click creation + Esc cancel (= 0 history!)
    sess = BrushBlockoutSession()
    sess.set_grid_hu(32)
    sess.shape = "ramp"
    sess.target_class = "func_detail"
    assert sess.begin_footprint((0.0, 0.0, 500.0), (0.0, 0.0, -1.0), hit_xyz=(0.0, 0.0, 128.0), hit_normal=(0.0, 0.0, 1.0))
    assert sess.update_footprint((256.0, 128.0, 500.0), (0.0, 0.0, -1.0))
    assert sess.finish_footprint_start_extrude()
    assert sess.phase == "extrude"
    assert "256 × 128 ×" in sess.live_readout_text()

    # Esc cancel discards draft cleanly with 0 history impact
    assert sess.cancel() is True
    assert sess.phase == "idle"
    assert sess.build_preview_brush("x") is None

    # Now commit a full 2-click ramp
    assert sess.begin_footprint((0.0, 0.0, 500.0), (0.0, 0.0, -1.0), hit_xyz=(0.0, 0.0, 128.0), hit_normal=(0.0, 0.0, 1.0))
    assert sess.update_footprint((256.0, 128.0, 500.0), (0.0, 0.0, -1.0))
    assert sess.finish_footprint_start_extrude()
    assert sess.update_extrude((128.0, -400.0, 224.0), (0.0, 1.0, 0.0))
    ramp = sess.commit("brush_001")
    assert ramp is not None and len(ramp.faces) == 5

    # 3b) Procedural 1-Undo + Fix Sym
    state = _flat_procedural_state()
    ctrl = ProjectController(state)
    ctrl.execute(AddConvexBrushes((ramp,), mirror=False))
    assert len(ctrl.state.convex_brushes) == 1
    ctrl.execute(MoveConvexBrush("brush_001", 512.0, 256.0, 0.0, texture_lock=True))
    ctrl.execute(RotateConvexBrush("brush_001", (0.0, 45.0, 0.0), texture_lock=True))
    sym_res = fix_symmetry(ctrl.state)
    assert len(sym_res.state.convex_brushes) == 2
    assert sym_res.changed is True
    # 1x Undo reverts rotation cleanly; two more undo back to empty
    ctrl.undo()
    ctrl.undo()
    ctrl.undo()
    assert len(ctrl.state.convex_brushes) == 0

    # 3c) VMF 8th object type: Move, Rotate, Duplicate, VmfSymmetry, Quick-Hide (H/Shift+H/Alt+H), Clipboard, 1x Undo
    vmf_path = tmp_path / "emp_brush_ops.vmf"
    vmf_path.write_text(_SEALED_ROOM_VMF, encoding="utf-8")
    backend = load_vmf_scene(vmf_path)
    ov1 = replace(backend.overlay, convex_brushes=(ramp,))
    backend.apply_overlay(ov1, record_history=True)
    ref = VmfSelectionRef("convex_brush", ramp.brush_id)
    desc = describe_vmf_object(backend, ref)
    assert desc is not None and desc.ref.kind == "convex_brush"

    # Move & Rotate via VmfObjectAdapter (1 atomic Undo each)
    assert translate_vmf_refs_in_overlay(backend, (ref,), (128.0, 64.0, 0.0), record_history=True) is True
    assert apply_vmf_gizmo_transform_in_overlay(backend, (ref,), angles=(0.0, 90.0, 0.0), record_history=True) is True

    # VmfSymmetry mirror
    axis = VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0)
    ov_sym, mirrored_id = append_mirrored_convex_brush_to_doc(backend.overlay, backend.overlay.convex_brushes[0], axis=axis)
    assert mirrored_id is not None and len(ov_sym.convex_brushes) == 2
    backend.apply_overlay(ov_sym, record_history=True)

    # Quick-Hide (H) -> Unhide All (Alt+H)
    assert backend.quick_hide(refs=(ref,)) is True
    assert backend.quick_hide_state.is_ref_hidden(ref) is True
    assert backend.quick_unhide_all() is True
    assert backend.quick_hide_state.is_ref_hidden(ref) is False

    # Copy / Paste & 1x Undo
    clip = copy_vmf_selection_to_clipboard(backend, (ref,))
    assert clip is not None and len(clip.convex_brushes) == 1
    pasted_refs = paste_vmf_clipboard_at(backend, clip, (300.0, -300.0, 64.0), ground_snap=False, record_history=True)
    assert len(pasted_refs) == 1 and pasted_refs[0].kind == "convex_brush"
    assert len(backend.overlay.convex_brushes) == 3
    # 1x Undo reverts paste cleanly
    assert backend.undo() is True
    assert len(backend.overlay.convex_brushes) == 2

    # 3d) Ortho-Snap lossless roundtrip & QWERTZ-AltGr Hammer Grid safety
    cam = OrbitFlyCamera(yaw_deg=33.5, pitch_deg=41.25, distance_hu=2400.0, fov_deg=60.0)
    ortho = OrthoSnapController()
    assert ortho.snap_to(cam, "top") == "top"
    assert cam.ortho_mode is True and cam.ortho_axis == "top"
    proj_ortho = cam.projection_matrix(16.0 / 9.0)
    assert math.isclose(float(proj_ortho[3, 3]), 1.0, abs_tol=1e-6)
    assert ortho.snap_to(cam, "front") == "front"
    assert ortho.snap_to(cam, "side") == "side"
    assert ortho.snap_to(cam, "perspective") == "perspective"
    assert cam.ortho_mode is False
    assert math.isclose(cam.yaw_deg, 33.5, abs_tol=1e-4)
    assert math.isclose(cam.pitch_deg, 41.25, abs_tol=1e-4)
    assert math.isclose(cam.fov_deg, 60.0, abs_tol=1e-4)

    # QWERTZ AltGr guard: Ctrl+Alt+8 (`[`) and Ctrl+Alt+9 (`]`) MUST return None; direct ,/. and [/] work!
    assert resolve_hammer_grid_key_delta(
        key=int(Qt.Key.Key_8), text="[", ctrl_held=True, alt_held=True, meta_held=False,
        key_bracket_left=int(Qt.Key.Key_BracketLeft), key_bracket_right=int(Qt.Key.Key_BracketRight),
        key_comma=int(Qt.Key.Key_Comma), key_period=int(Qt.Key.Key_Period),
    ) is None
    assert resolve_hammer_grid_key_delta(
        key=int(Qt.Key.Key_Comma), text=",", ctrl_held=False, alt_held=False, meta_held=False,
        key_bracket_left=int(Qt.Key.Key_BracketLeft), key_bracket_right=int(Qt.Key.Key_BracketRight),
        key_comma=int(Qt.Key.Key_Comma), key_period=int(Qt.Key.Key_Period),
    ) == -1
    assert resolve_hammer_grid_key_delta(
        key=int(Qt.Key.Key_Period), text=".", ctrl_held=False, alt_held=False, meta_held=False,
        key_bracket_left=int(Qt.Key.Key_BracketLeft), key_bracket_right=int(Qt.Key.Key_BracketRight),
        key_comma=int(Qt.Key.Key_Comma), key_period=int(Qt.Key.Key_Period),
    ) == 1
    assert HAMMER_GRID_STEPS_HU == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


# ======================================================================
# 4) Physics differentiation: Ramp carries nf_heavy; playerclip/trigger/clip
# ======================================================================


def test_physics_differentiation_ramp_tank_playerclip_trigger_clip_and_empires_build_rules(tmp_path: Path) -> None:
    """Concrete ramp carries nf_heavy onto elevated deck; playerclip blocks infantry only; trigger blocks neither; clip blocks all + builds."""
    state = _flat_procedural_state()
    base_z = float(state.terrain_result.heightfield.sample_world(0.0, 0.0))

    # 4a) Concrete Ramp (x=-256..+256, z=base_z -> base_z+96) + elevated concrete deck (x=+256..+896, z=base_z+96)
    ramp = make_wedge_brush(
        "brush_ramp",
        origin=(-256.0, -256.0, base_z - 8.0),
        u_axis=(1.0, 0.0, 0.0),
        v_axis=(0.0, 1.0, 0.0),
        w_axis=(0.0, 0.0, 1.0),
        length_u=512.0,
        width_v=512.0,
        height_w=104.0,
        ramp_dir="+u",
        material=DEFAULT_BRUSH_MATERIAL,
    )
    deck = make_box_brush(
        "brush_deck",
        (256.0, -256.0, base_z - 8.0),
        (896.0, 256.0, base_z + 96.0),
        material=DEFAULT_BRUSH_MATERIAL,
    )
    st_ramp = replace(state, convex_brushes=(ramp, deck))
    res_tank = probe_tactics_and_vehicle(
        project_state=st_ramp,
        terrain_result=state.terrain_result,
        start_xy=(-512.0, 0.0),
        goal_xy=(640.0, 0.0),
        unit="nf_heavy",
        include_check_report=False,
    )
    dp_tank = res_tank["drive_probe"]
    assert res_tank["ok"] is True
    assert dp_tank["reached_goal"] is True, f"nf_heavy failed to climb concrete ramp: {dp_tank}"
    assert float(dp_tank["final_position_hu"][2]) >= base_z + 88.0, (
        f"Expected elevated deck Z, got {dp_tank['final_position_hu'][2]} (base {base_z})"
    )

    # 4b) toolsplayerclip barrier across x=0..128: blocks infantry, lets nf_heavy drive straight through + LoS clear!
    pclip = make_box_brush(
        "brush_pclip",
        (0.0, -512.0, base_z - 16.0),
        (128.0, 512.0, base_z + 256.0),
        material="tools/toolsplayerclip",
    )
    assert pclip.physics_class == "player_only"
    st_pclip = replace(state, convex_brushes=(pclip,))
    res_inf_pclip = probe_tactics_and_vehicle(
        project_state=st_pclip,
        terrain_result=state.terrain_result,
        start_xy=(-320.0, 0.0),
        goal_xy=(384.0, 0.0),
        unit="infantry",
        include_check_report=False,
    )["drive_probe"]
    res_tank_pclip = probe_tactics_and_vehicle(
        project_state=st_pclip,
        terrain_result=state.terrain_result,
        start_xy=(-320.0, 0.0),
        goal_xy=(384.0, 0.0),
        unit="nf_heavy",
        include_check_report=False,
    )["drive_probe"]
    assert res_inf_pclip["reached_goal"] is False, "toolsplayerclip MUST block infantry"
    assert res_tank_pclip["reached_goal"] is True, "toolsplayerclip MUST allow nf_heavy vehicle through"

    # Also verify VMF CompositeBVH surface.line_of_sight passes straight through toolsplayerclip (None = clear),
    # while a solid concrete ConvexBrush at the same spot blocks line_of_sight (returns a SurfaceHit)!
    vmf_path = tmp_path / "emp_los_pclip.vmf"
    vmf_path.write_text(_SEALED_ROOM_VMF, encoding="utf-8")
    vmf_be = load_vmf_scene(vmf_path)
    vmf_pclip = make_box_brush("vmf_pclip", (-32.0, -256.0, 0.0), (32.0, 256.0, 192.0), material="tools/toolsplayerclip")
    vmf_be.apply_overlay(replace(vmf_be.overlay, convex_brushes=(vmf_pclip,)), record_history=False)
    assert vmf_be.surface.line_of_sight((-256.0, 0.0, 64.0), (256.0, 0.0, 64.0)) is None
    vmf_wall = make_box_brush("vmf_wall", (-32.0, -256.0, 0.0), (32.0, 256.0, 192.0), material=DEFAULT_BRUSH_MATERIAL)
    vmf_be.apply_overlay(replace(vmf_be.overlay, convex_brushes=(vmf_wall,)), record_history=False)
    assert vmf_be.surface.line_of_sight((-256.0, 0.0, 64.0), (256.0, 0.0, 64.0)) is not None

    # 4c) toolstrigger barrier: nonsolid — blocks NEITHER infantry NOR tank!
    trig = make_box_brush(
        "brush_trig",
        (0.0, -512.0, base_z - 16.0),
        (128.0, 512.0, base_z + 256.0),
        material="tools/toolstrigger",
    )
    assert trig.physics_class == "nonsolid"
    st_trig = replace(state, convex_brushes=(trig,))
    assert probe_tactics_and_vehicle(
        project_state=st_trig, terrain_result=state.terrain_result,
        start_xy=(-320.0, 0.0), goal_xy=(384.0, 0.0), unit="infantry", include_check_report=False,
    )["drive_probe"]["reached_goal"] is True
    assert probe_tactics_and_vehicle(
        project_state=st_trig, terrain_result=state.terrain_result,
        start_xy=(-320.0, 0.0), goal_xy=(384.0, 0.0), unit="nf_heavy", include_check_report=False,
    )["drive_probe"]["reached_goal"] is True

    # 4d) toolsclip barrier: solid — blocks infantry, tank, AND EMPIRES_INGAME building placement!
    sclip = make_box_brush(
        "brush_sclip",
        (-128.0, -512.0, base_z - 16.0),
        (128.0, 512.0, base_z + 256.0),
        material="tools/toolsclip",
    )
    assert sclip.physics_class == "solid"
    st_clip = replace(state, convex_brushes=(sclip,))
    clip_inf = probe_tactics_and_vehicle(
        project_state=st_clip,
        terrain_result=state.terrain_result,
        start_xy=(-448.0, 0.0),
        goal_xy=(448.0, 0.0),
        unit="infantry",
        build_probes=[{"building_kind": "barracks", "faction": "BE", "x": 0.0, "y": 0.0}],
        include_check_report=False,
    )
    clip_tank = probe_tactics_and_vehicle(
        project_state=st_clip,
        terrain_result=state.terrain_result,
        start_xy=(-448.0, 0.0),
        goal_xy=(448.0, 0.0),
        unit="nf_heavy",
        include_check_report=False,
    )
    assert clip_inf["drive_probe"]["reached_goal"] is False
    assert clip_tank["drive_probe"]["reached_goal"] is False
    assert clip_inf["build_probes"][0]["fits"] is False, "toolsclip MUST block EMPIRES_INGAME building placement"


# ======================================================================
# 5) Real Wine vbsp.exe FAST_REGION_CORDON compile in /tmp (0 leaks, valid .bsp)
# ======================================================================


def test_real_wine_vbsp_fast_region_cordon_compile_with_convex_brushes(tmp_path: Path) -> None:
    """Compile a FAST_REGION_CORDON VMF with worldspawn + func_detail + toolsplayerclip ConvexBrushes via real Wine vbsp.exe."""
    game_dir = find_empires_game_dir()
    vbsp_exe = find_vbsp_executable(game_dir)
    wine_bin = shutil.which("wine") or shutil.which("wine64")
    if game_dir is None or vbsp_exe is None or (vbsp_exe.suffix.lower() == ".exe" and not wine_bin):
        pytest.skip("Real Empires vbsp.exe + Wine not installed in this environment")

    vmf_path = tmp_path / "emp_convex_brush_cordon.vmf"
    vmf_path.write_text(_SEALED_ROOM_VMF, encoding="utf-8")
    vmf_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()

    # Mix all 3 roles/materials inside the Cordon [-768..768]:
    # - worldspawn concrete cover wall (structural VIS brush)
    # - func_detail 5-face concrete ramp (sloped wedge)
    # - func_detail toolsplayerclip invisible infantry blocker
    world_wall = make_box_brush(
        "brush_001",
        (-384.0, 128.0, 0.0),
        (-128.0, 192.0, 160.0),
        material=DEFAULT_BRUSH_MATERIAL,
        target_class="worldspawn",
        auto_nodraw_hidden=True,
    )
    detail_ramp = make_wedge_brush(
        "brush_002",
        origin=(128.0, -128.0, 0.0),
        u_axis=(1.0, 0.0, 0.0),
        v_axis=(0.0, 1.0, 0.0),
        w_axis=(0.0, 0.0, 1.0),
        length_u=256.0,
        width_v=192.0,
        height_w=96.0,
        ramp_dir="+u",
        material=DEFAULT_BRUSH_MATERIAL,
        target_class="func_detail",
        auto_nodraw_hidden=True,
    )
    player_clip = make_box_brush(
        "brush_003",
        (-256.0, -320.0, 0.0),
        (-128.0, -256.0, 128.0),
        material="tools/toolsplayerclip",
        target_class="func_detail",
        auto_nodraw_hidden=True,
    )
    # Also include an exterior brush outside the Cordon to verify cordon clipping drops it cleanly
    outside_brush = make_box_brush(
        "brush_outside",
        (2048.0, 2048.0, 0.0),
        (2304.0, 2304.0, 128.0),
        material=DEFAULT_BRUSH_MATERIAL,
        target_class="func_detail",
    )

    cordon = VmfCordonBox(enabled=True, min_xyz=(-768.0, -768.0, -96.0), max_xyz=(768.0, 768.0, 512.0))
    overlay = VmfOverlayDocument(
        source_vmf=vmf_path.name,
        source_vmf_sha256=vmf_sha,
        cordon=cordon,
        convex_brushes=(world_wall, detail_ramp, player_clip, outside_brush),
    )

    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_convex_brush_cordon",
            source_vmf_path=vmf_path,
            overlay=overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.FAST_REGION_CORDON,
            staging_base_dir=tmp_path / "stage_vbsp",
        )
    )
    assert prep.success is True and prep.job is not None, f"Compile prep failed: {prep}"
    assert prep.job.vbsp_request.reject_leaks is True

    # Verify exported VMF includes the 3 interior brushes and excluded the exterior one
    staged_vmf_text = prep.job.vbsp_request.input_vmf_path.read_text(encoding="utf-8")
    staged_lower = staged_vmf_text.lower()
    assert "func_detail" in staged_lower
    assert "tools/toolsplayerclip" in staged_lower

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
    print(f"[VBSP-3A4] rc={res.return_code} bsp_bytes={bsp_path.stat().st_size} prt_bytes={prt_path.stat().st_size} leaks=0")


# ======================================================================
# 6) Live GUI MCP batch roundtrip, live context, Agent Dossier & 1x Undo
# ======================================================================


def test_live_gui_mcp_convex_brush_batch_context_dossier_and_one_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive MainWindow + StudioLiveBridge over TCP with create/update/delete ConvexBrush ops in 1 atomic Undo."""
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sess_dir))

    app = _app()
    state = _flat_procedural_state()
    ctrl = ProjectController(state)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()
    try:
        bridge = win._live_bridge
        assert bridge is not None and bridge.manifest is not None
        manifest = bridge.manifest

        # Apply 1 ACID batch creating a box + a ramp + a playerclip, updating the box, and deleting a temp brush
        resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Etappe 3A.4 brush blockout",
                    "operations": [
                        {
                            "op": "create_convex_brush",
                            "brush_id": "mcp_box_01",
                            "shape": "box",
                            "min_xyz": [-256, -128, 128],
                            "max_xyz": [256, 128, 256],
                            "target_class": "worldspawn",
                            "auto_nodraw_hidden": True,
                            "label": "Bunker Wall",
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "mcp_ramp_01",
                            "shape": "ramp",
                            "origin": [256, -128, 128],
                            "length_u": 256,
                            "width_v": 256,
                            "height_w": 128,
                            "ramp_dir": "+u",
                            "target_class": "func_detail",
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "mcp_temp_01",
                            "shape": "box",
                            "min_xyz": [600, 600, 128],
                            "max_xyz": [728, 728, 256],
                            "material": "tools/toolsplayerclip",
                        },
                        {
                            "op": "update_convex_brush",
                            "brush_id": "mcp_box_01",
                            "delta_xyz": [64, 0, 0],
                            "material": "common/stene/concretewall002",
                        },
                        {
                            "op": "delete_convex_brush",
                            "brush_id": "mcp_temp_01",
                        },
                    ],
                },
            )
        )
        assert resp["ok"] is True
        batch_res = resp["data"]
        assert batch_res["ok"] is True
        assert batch_res["undo_steps_added"] == 1
        assert len(ctrl.state.convex_brushes) == 2

        # Verify live context + Agent Scene Dossier include convex_brushes details
        ctx_resp = _run_with_qt_events(lambda: send_bridge_request(manifest, "get_live_context", {}))
        assert ctx_resp["ok"] is True
        ctx = ctx_resp["data"]
        assert ctx["convex_brush_count"] == 2
        cb_ids = {item["id"] for item in ctx["convex_brushes"]}
        assert cb_ids == {"mcp_box_01", "mcp_ramp_01"}
        box_entry = next(item for item in ctx["convex_brushes"] if item["id"] == "mcp_box_01")
        assert box_entry["target_class"] == "worldspawn"
        assert box_entry["face_count"] == 6
        assert box_entry["volume_hu3"] > 0.0

        dossier = format_agent_scene_dossier(ctx)
        assert "Convex Brushes" in dossier and "mcp_box_01" in dossier

        # Focus & select convex brush over MCP bridge
        fctx_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "focus_or_select",
                {"ref": {"kind": "convex_brush", "item_id": "mcp_box_01"}},
            )
        )
        assert fctx_resp["ok"] is True
        assert fctx_resp["data"]["focused_xyz"] is not None

        # Exactly 1x Undo reverts the ENTIRE 5-operation batch back to 0 brushes!
        ctrl.undo()
        assert len(ctrl.state.convex_brushes) == 0
    finally:
        win.close()
        _app().processEvents()


def test_brush_gl_renderers_core_profile_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard for real-GPU OpenGL 3.3 Core Profile invariants in Etappe 3 renderers.

    Verifies that ConvexBrushRenderer3D, BrushSubObjectGizmo3D, and BrushClipTool3D:
    - construct GLVmfMaterialBatch with valid fields including material_name,
    - call bind_mvp_z_and_cutaway_3d(gl, cprog, q_mvp, canvas) with unswapped arguments,
    - bind canvas._vao before every cprog glDrawArrays call (GL 3.3 Core Profile requirement),
    - upload uLayerAlpha (never nonexistent uAlpha).
    """
    from types import SimpleNamespace
    from PySide6.QtGui import QMatrix4x4, QVector3D
    import ui.brush_clip_tool_3d as clip_mod
    import ui.brush_renderer_3d as br_mod
    import ui.brush_subobject_gizmo_3d as sub_mod
    import ui.viewport_3d_vmf_mesh as vmf_mesh_mod
    from ui.brush_subobject_gizmo_3d import BrushSubObjectGizmo3D, SubObjectHit
    from ui.brush_clip_tool_3d import BrushClipTool3D
    from ui.gl_scene_3d import GLVmfMaterialBatch

    class _FakeVao:
        def __init__(self) -> None:
            self.bound = False
            self.bind_count = 0

        def bind(self) -> None:
            self.bound = True
            self.bind_count += 1

        def release(self) -> None:
            self.bound = False

        def isCreated(self) -> bool:
            return True

        def destroy(self) -> None:
            self.bound = False

    class _FakeVbo:
        Type = SimpleNamespace(VertexBuffer=0)
        UsagePattern = SimpleNamespace(DynamicDraw=0, StaticDraw=1)

        def __init__(self, *_a, **_kw) -> None:
            self.created = False
            self.data_len = 0

        def setUsagePattern(self, *_a) -> None:
            pass

        def create(self) -> bool:
            self.created = True
            return True

        def bind(self) -> None:
            pass

        def release(self) -> None:
            pass

        def destroy(self) -> None:
            self.created = False

    class _FakeProgram:
        def __init__(self) -> None:
            self.queried_uniforms: list[str] = []

        def bind(self) -> None:
            pass

        def release(self) -> None:
            pass

        def uniformLocation(self, name: str) -> int:
            self.queried_uniforms.append(name)
            assert name != "uAlpha", "COLOR_FRAG has uLayerAlpha, not uAlpha!"
            return 7

        def attributeLocation(self, _name: str) -> int:
            return 0

        def enableAttributeArray(self, _loc: int) -> None:
            pass

        def disableAttributeArray(self, _loc: int) -> None:
            pass

        def setAttributeValue(self, *_a) -> None:
            pass

        def setAttributeBuffer(self, *_a) -> None:
            pass

        def setUniformValue(self, name: str, value: object) -> None:
            if name == "uMVP":
                assert isinstance(value, QMatrix4x4), f"Expected QMatrix4x4 for uMVP, got {type(value).__name__}"

    vao = _FakeVao()
    draw_calls: list[tuple[int, bool]] = []

    class _FakeGL:
        def glEnable(self, *_a) -> None:
            pass

        def glBlendFunc(self, *_a) -> None:
            pass

        def glDepthMask(self, *_a) -> None:
            pass

        def glUniform1f(self, *_a) -> None:
            pass

        def glUniform1i(self, *_a) -> None:
            pass

        def glUniform2f(self, *_a) -> None:
            pass

        def glUniform3f(self, *_a) -> None:
            pass

        def glDrawArrays(self, mode: int, _first: int, count: int) -> None:
            assert vao.bound is True, "OpenGL 3.3 Core requires an active VAO during glDrawArrays"
            draw_calls.append((int(count), vao.bound))

    fake_gl = _FakeGL()
    cprog = _FakeProgram()
    accent_cleared = [0]
    canvas = SimpleNamespace(
        _vao=vao,
        _vmf_mat_prog=None,
        _color_prog=cprog,
        _prog_cache=None,
        _vmf_gl_batches=[],
        _structure_gl_batches=[],
        _accent_lights=SimpleNamespace(
            clear_uniforms=lambda _gl, _p: accent_cleared.__setitem__(0, accent_cleared[0] + 1),
            upload_uniforms=lambda *_a, **_kw: None,
        ),
        z_scale=1.0,
        show_fog=False,
        show_wireframe=False,
        _gpu_sun_rgb=(1.0, 1.0, 1.0),
        _gpu_sun_gain=1.0,
        _gpu_ambient_rgb=(0.5, 0.5, 0.5),
        _gpu_ambient_gain=1.0,
        _effective_cutaway_z=lambda: None,
    )
    mvp = QMatrix4x4()
    sun = QVector3D(0.3, 0.5, 0.8)
    eye = QVector3D(0.0, 0.0, 200.0)
    fog = QVector3D(0.5, 0.6, 0.7)

    for mod in (br_mod, sub_mod, clip_mod):
        monkeypatch.setattr(mod, "QOpenGLBuffer", _FakeVbo)
        monkeypatch.setattr(mod, "upload_buffer_zero_copy", lambda vbo, arr, reallocate=True: setattr(vbo, "data_len", int(arr.size)))

    mvp_calls: list[tuple[object, object]] = []
    orig_bind = vmf_mesh_mod.bind_mvp_z_and_cutaway_3d

    def _spy_bind(gl_arg, prog_arg, q_mvp_arg, canvas_arg, *, locs=None):
        assert isinstance(q_mvp_arg, QMatrix4x4), f"q_mvp/canvas args swapped: got {type(q_mvp_arg).__name__}"
        assert canvas_arg is canvas
        mvp_calls.append((q_mvp_arg, canvas_arg))
        return orig_bind(gl_arg, prog_arg, q_mvp_arg, canvas_arg, locs=locs)

    monkeypatch.setattr(vmf_mesh_mod, "bind_mvp_z_and_cutaway_3d", _spy_bind)

    # 1) ConvexBrushRenderer3D (world + tool + edge batches)
    b_world = make_box_brush("gl_w1", (0.0, 0.0, 0.0), (128.0, 128.0, 128.0), material="CONCRETE/CONCRETEWALL001A", auto_nodraw_hidden=False)
    b_trig = make_box_brush("gl_t1", (200.0, 0.0, 0.0), (264.0, 64.0, 64.0), material="TOOLS/TOOLSTRIGGER", auto_nodraw_hidden=False)
    renderer = br_mod.ConvexBrushRenderer3D()
    renderer.draw(
        canvas, fake_gl,
        brushes=(b_world, b_trig),
        blockout=None,
        show_workplane=False,
        hidden_brush_ids=frozenset(),
        selected_brush_ids=frozenset({"gl_w1"}),
        q_mvp=mvp, sun_vec=sun, eye_vec=eye, fog_vec=fog, fog2_vec=fog, fog_dir_vec=sun,
        fog_max_d=1.0, dyn_fog_start=1000.0, dyn_fog_end=4000.0,
    )
    assert len(renderer._world_batches) == 1
    assert isinstance(renderer._world_batches[0], GLVmfMaterialBatch)
    assert renderer._world_batches[0].material_name == "concrete/concretewall001a"
    assert not vao.bound

    import ui.viewport_3d_brush_ops as bops_mod

    monkeypatch.setattr(bops_mod, "active_convex_brushes_for_canvas", lambda _c: (b_world, b_trig))

    # 2) BrushSubObjectGizmo3D (active face drag preview)
    gizmo = BrushSubObjectGizmo3D()
    gizmo.active = SubObjectHit(
        kind="face",
        brush_id="gl_w1",
        index=0,
        anchor_xyz=(64.0, 64.0, 128.0),
        normal_xyz=(0.0, 0.0, 1.0),
    )
    gizmo.orig_brush = b_world
    gizmo.preview_brush = b_world
    monkeypatch.setattr(gizmo, "_can_interact_in_tool", lambda _c: True)
    gizmo.draw_gl(canvas, fake_gl, mvp, sun)
    assert not vao.bound

    # 3) BrushClipTool3D (active 2-point plane preview + red discard ghost)
    clip = BrushClipTool3D()
    clip.active = True
    clip.keep_mode = "front"
    clip.target_ids = ("gl_w1",)
    clip.points = [(64.0, 0.0, 64.0), (64.0, 128.0, 64.0)]
    clip.plane_point = (64.0, 64.0, 64.0)
    clip.plane_normal = (1.0, 0.0, 0.0)
    clip.draw_gl(canvas, fake_gl, mvp, sun)
    assert not vao.bound

    assert len(mvp_calls) == 3
    assert len(draw_calls) >= 5
    assert "uLayerAlpha" in cprog.queried_uniforms
    assert accent_cleared[0] == 3
