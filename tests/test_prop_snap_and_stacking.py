"""Domain & offscreen Qt tests for Smart Prop Stacking, Flush Edge/Corner Snap, Line-Row Build & Grid Snap."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    DEFAULT_SNAP_GRID_HU,
    Faction,
    Point2D,
    ProjectState,
    PropSnapBox,
    SNAP_STEPS_HU,
    SNAP_STEP_SPECS,
    SnapHitKind,
    SnapMode,
    SymmetryMode,
    build_snap_line_poses,
    generate_terrain,
    resolve_smart_prop_snap,
)
from source.empires_starter import build_empires_starter_document
from source.mdl_read import ModelMaterial, ModelSubmesh, ParsedModel
from source.mprefab_bundle import load_mprefab_bundle
from ui.main_window import MainWindow
from ui.map_editor import VIEW_3D
from ui.mprefab_service import MPREFAB_GL_SCOPE
from ui.project_controller import ProjectController
from ui.prop_snap_controller_3d import SnapMenuButton
from ui.tools import EditorTool, Selection


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_synthetic_snap_bundle(
    root: Path,
    asset_id: str,
    *,
    kind: str,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
) -> Path:
    import json
    import zipfile

    model_rel = f"models/mapire_custom/{asset_id}/{asset_id}.mdl"
    size = [bounds_max[i] - bounds_min[i] for i in range(3)]
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": kind,
        "bounds_hu": {"min": list(bounds_min), "max": list(bounds_max), "size": size},
        "ground_origin_hu": [0.0, 0.0, 0.0],
        "model_path": model_rel,
        "collision": {"solid_count": 1},
        "pak_files": [model_rel],
    }
    out = root / f"{asset_id}.mprefab"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        zf.writestr(f"game/{model_rel}", b"IDST" + b"\x00" * 240)
    return out


def _fake_parsed_snap_model(bundle_path: str | Path, **_kwargs) -> ParsedModel:
    d = load_mprefab_bundle(bundle_path).definition
    verts = np.array(
        [
            [d.bounds_min_hu[0], d.bounds_min_hu[1], d.bounds_min_hu[2], 0.0, 0.0, 1.0, 0.0, 0.0],
            [d.bounds_max_hu[0], d.bounds_min_hu[1], d.bounds_min_hu[2], 0.0, 0.0, 1.0, 1.0, 0.0],
            [d.bounds_max_hu[0], d.bounds_max_hu[1], d.bounds_max_hu[2], 0.0, 0.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    mat = ModelMaterial(name=d.asset_id, rgba=np.full((4, 4, 4), 180, dtype=np.uint8))
    return ParsedModel(
        model_path=d.model_path,
        submeshes=(ModelSubmesh(vertices=verts, indices=np.array([0, 1, 2], dtype=np.uint32), material_name=d.asset_id, material=mat),),
        bounds_min=d.bounds_min_hu,
        bounds_max=d.bounds_max_hu,
    )


def _make_controller() -> ProjectController:
    state = ProjectState(
        map_name="emp_snap_test",
        seed=42,
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        be_base=Base(Faction.BE, -4096.0, 0.0),
        nf_base=Base(Faction.NF, 4096.0, 0.0),
    )
    terrain = generate_terrain(state)
    return ProjectController(replace(state, terrain_result=terrain))


# ------------------------------------------------------------------ 1) Pure Core Snap & Stacking Math


def test_hammer_power_of_two_snap_steps_and_default() -> None:
    assert DEFAULT_SNAP_GRID_HU == 16.0
    assert SNAP_STEPS_HU == (0.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
    assert len(SNAP_STEP_SPECS) == len(SNAP_STEPS_HU)
    for spec in SNAP_STEP_SPECS:
        assert spec.short_label and spec.menu_label and spec.hint


def test_core_vertical_stacking_crate_on_crate_and_multi_stack() -> None:
    crate_min = (-43.0, -43.0, 0.0)
    crate_max = (43.0, 43.0, 86.0)
    flat_ground = lambda _x, _y: 120.0

    c1 = PropSnapBox("mprefab:c1", "nf_crate_large_01", "mprefab", 500.0, 300.0, 120.0, 30.0, crate_min, crate_max)
    # Ray pointing straight down slightly off-center -> center-magnet locks cleanly onto c1 top
    sol2 = resolve_smart_prop_snap(
        Point2D(506.0, 305.0),
        terrain_z_fn=flat_ground,
        src_bounds_min_hu=crate_min,
        src_bounds_max_hu=crate_max,
        manual_yaw_degrees=25.0,
        grid_hu=16.0,
        snap_mode=SnapMode.SMART,
        targets=(c1,),
        ray_origin_world=(506.0, 305.0, 800.0),
        ray_direction_world=(0.0, 0.0, -1.0),
    )
    assert sol2.hit_kind is SnapHitKind.STACK_CENTER
    assert sol2.x == pytest.approx(500.0)
    assert sol2.y == pytest.approx(300.0)
    assert sol2.world_z == pytest.approx(206.0)
    assert sol2.z_offset_hu == pytest.approx(86.0)
    assert sol2.yaw_degrees == pytest.approx(30.0)
    assert sol2.contact_quad_world is not None

    # Stack 3rd crate directly on top of crate #2 -> +172 HU exact!
    c2 = PropSnapBox("mprefab:c2", "nf_crate_large_01", "mprefab", sol2.x, sol2.y, sol2.world_z, sol2.yaw_degrees, crate_min, crate_max)
    sol3 = resolve_smart_prop_snap(
        Point2D(502.0, 298.0),
        terrain_z_fn=flat_ground,
        src_bounds_min_hu=crate_min,
        src_bounds_max_hu=crate_max,
        manual_yaw_degrees=30.0,
        grid_hu=16.0,
        snap_mode=SnapMode.SMART,
        targets=(c1, c2),
        ray_origin_world=(502.0, 298.0, 900.0),
        ray_direction_world=(0.0, 0.0, -1.0),
    )
    assert sol3.hit_kind is SnapHitKind.STACK_CENTER
    assert sol3.target_id == "mprefab:c2"
    assert sol3.world_z == pytest.approx(292.0)
    assert sol3.z_offset_hu == pytest.approx(172.0)


def test_core_flush_edge_and_90_degree_corner_wall_snap_on_slope() -> None:
    wall_min = (-128.0, -68.0, -40.0)
    wall_max = (128.0, 68.0, 212.45)
    # Sloping terrain: +10 HU per 100 HU in X
    sloped_ground = lambda x, _y: 100.0 + 0.1 * x

    w1 = PropSnapBox("mprefab:w1", "studio_wall_01", "mprefab", 0.0, 0.0, 100.0, 0.0, wall_min, wall_max)
    # 1) Ground proximity near +X end of wall -> exact flush at X = 256.0, level world_z = 100.0 (overrides 16 HU grid!)
    sol_flush = resolve_smart_prop_snap(
        Point2D(168.0, 10.0),
        terrain_z_fn=sloped_ground,
        src_bounds_min_hu=wall_min,
        src_bounds_max_hu=wall_max,
        manual_yaw_degrees=5.0,
        grid_hu=16.0,
        snap_mode=SnapMode.SMART,
        targets=(w1,),
    )
    assert sol_flush.hit_kind is SnapHitKind.EDGE_FLUSH
    assert sol_flush.x == pytest.approx(256.0)
    assert sol_flush.y == pytest.approx(0.0)
    assert sol_flush.yaw_degrees == pytest.approx(0.0)
    assert sol_flush.world_z == pytest.approx(100.0)
    assert sol_flush.z_offset_hu == pytest.approx(100.0 - sloped_ground(256.0, 0.0))

    # 2) Rotated 90° -> seamless 90° L-corner flush against +X face (distance = 128 + 68 = 196 HU!)
    sol_corner = resolve_smart_prop_snap(
        Point2D(170.0, 50.0),
        terrain_z_fn=sloped_ground,
        src_bounds_min_hu=wall_min,
        src_bounds_max_hu=wall_max,
        manual_yaw_degrees=90.0,
        grid_hu=16.0,
        snap_mode=SnapMode.SMART,
        targets=(w1,),
    )
    assert sol_corner.hit_kind is SnapHitKind.EDGE_CORNER
    assert sol_corner.x == pytest.approx(196.0)
    assert sol_corner.yaw_degrees == pytest.approx(90.0)
    # Cursor at +Y (+50) -> corner extends toward +Y, flush with w1's -Y=-68 outer face (Y=[-68..+188], center Y=+60)
    assert sol_corner.y == pytest.approx(60.0)


def test_core_ctrl_bypass_disables_both_object_and_grid_snap() -> None:
    crate_min = (-43.0, -43.0, 0.0)
    crate_max = (43.0, 43.0, 86.0)
    c1 = PropSnapBox("mprefab:c1", "nf_crate_large_01", "mprefab", 500.0, 300.0, 0.0, 0.0, crate_min, crate_max)

    sol = resolve_smart_prop_snap(
        Point2D(503.7, 301.2),
        terrain_z_fn=lambda _x, _y: 0.0,
        src_bounds_min_hu=crate_min,
        src_bounds_max_hu=crate_max,
        manual_yaw_degrees=37.0,
        manual_z_offset_hu=12.0,
        grid_hu=64.0,
        snap_mode=SnapMode.SMART,
        ctrl_bypass=True,
        targets=(c1,),
        ray_origin_world=(503.7, 301.2, 600.0),
        ray_direction_world=(0.0, 0.0, -1.0),
    )
    assert sol.ctrl_bypassed is True
    assert sol.hit_kind is SnapHitKind.NONE
    assert sol.x == pytest.approx(503.7)
    assert sol.y == pytest.approx(301.2)
    assert sol.yaw_degrees == pytest.approx(37.0)
    assert sol.z_offset_hu == pytest.approx(12.0)


def test_core_build_snap_line_poses_flush_wall_row() -> None:
    wall_min = (-128.0, -68.0, -40.0)
    wall_max = (128.0, 68.0, 212.45)
    poses = build_snap_line_poses(
        Point2D(0.0, 0.0),
        Point2D(1030.0, 0.0),
        start_world_z=50.0,
        terrain_z_fn=lambda x, _y: 50.0 + 0.01 * x,
        bounds_min_hu=wall_min,
        bounds_max_hu=wall_max,
    )
    assert len(poses) == 5
    for idx, p in enumerate(poses):
        assert p.x == pytest.approx(idx * 256.0)
        assert p.y == pytest.approx(0.0)
        assert p.yaw_degrees == pytest.approx(0.0)
        assert p.world_z == pytest.approx(50.0)


# ------------------------------------------------------------------ 2) Offscreen Qt End-to-End 2D + 3D + Export


def test_snap_menu_button_and_ctrl_bypass_in_2d_and_3d() -> None:
    _app()
    ctrl = _make_controller()
    win = MainWindow(ctrl, settings=None, game_dir=None)
    try:
        # Default grid snap is Hammer standard 16 HU + SMART mode in both 2D and 3D!
        assert isinstance(win.map_editor.layers_bar.snap_button, SnapMenuButton)
        assert win.map_editor.snap_grid_hu == pytest.approx(16.0)
        assert win.map_editor.snap_mode is SnapMode.SMART
        assert win.map_editor.layers_bar.snap_button.text() == "Snap: 16"
        assert set(win.map_editor.layers_bar.snap_button.grid_actions.keys()) == set(SNAP_STEPS_HU)

        # Selecting 8 HU from 2D dropdown syncs cleanly to 3D when opened
        win.map_editor.layers_bar.snap_button.grid_actions[8.0].trigger()
        assert win.map_editor.snap_grid_hu == pytest.approx(8.0)

        win._on_map_view_mode_changed(VIEW_3D)
        vp = win._viewport_3d
        assert vp is not None
        assert isinstance(vp.snap_button, SnapMenuButton)
        assert vp.snap_grid_hu == pytest.approx(8.0)
        assert vp._prop_snap_3d.snap_mode is SnapMode.SMART

        # Selecting 32 HU and STACK_ONLY in 3D syncs back to 2D
        vp.snap_button.grid_actions[32.0].trigger()
        vp.snap_button.mode_actions[SnapMode.STACK_ONLY].trigger()
        assert win.map_editor.snap_grid_hu == pytest.approx(32.0)
        assert win.map_editor.snap_mode is SnapMode.STACK_ONLY

        # General Grid Snap works by default AND Ctrl bypasses it cleanly in both 2D and 3D!
        raw_pt = Point2D(103.5, -211.2)
        snapped_2d = win.map_editor._snap_world(raw_pt, modifiers=Qt.KeyboardModifier.NoModifier)
        free_2d = win.map_editor._snap_world(raw_pt, modifiers=Qt.KeyboardModifier.ControlModifier)
        assert snapped_2d == Point2D(96.0, -224.0)
        assert free_2d == raw_pt

        snapped_3d = vp._snap_world(raw_pt, modifiers=Qt.KeyboardModifier.NoModifier)
        free_3d = vp._snap_world(raw_pt, modifiers=Qt.KeyboardModifier.ControlModifier)
        assert snapped_3d == Point2D(96.0, -224.0)
        assert free_3d == raw_pt
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()


def test_3d_mprefab_stacking_line_row_drag_quick_keys_and_vmf_export_parity(tmp_path: Path, monkeypatch) -> None:
    import ui.mprefab_service as svc_mod
    monkeypatch.setattr(svc_mod, "load_mprefab_parsed_model", _fake_parsed_snap_model)

    crate_bundle = _make_synthetic_snap_bundle(
        tmp_path, "nf_crate_01", kind="prop", bounds_min=(-43.0, -43.0, 0.0), bounds_max=(43.0, 43.0, 86.0)
    )
    wall_bundle = _make_synthetic_snap_bundle(
        tmp_path, "studio_wall_01", kind="prefab", bounds_min=(-128.0, -68.0, -40.0), bounds_max=(128.0, 68.0, 212.45)
    )

    _app()
    ctrl = _make_controller()
    win = MainWindow(ctrl, settings=None, game_dir=None)
    try:
        crate_item = win._mprefab_service.load_bundle_item(crate_bundle)
        wall_item = win._mprefab_service.load_bundle_item(wall_bundle)
        ctrl.register_mprefab_definition(crate_item.definition)
        ctrl.register_mprefab_definition(wall_item.definition)

        win._on_map_view_mode_changed(VIEW_3D)
        vp = win._viewport_3d
        assert vp is not None
        vp.resize(800, 600)
        vp.canvas.resize(800, 600)

        # 1) Place crate #1 on ground at (256, 128)
        win._start_mprefab_placement(crate_item.asset_id)
        win._mprefab_prefetcher.wait_for_idle(5000)
        _app().processEvents()

        vp._prop_snap_3d.last_ray = None
        vp._on_terrain_pressed(Point2D(256.0, 128.0), Qt.KeyboardModifier.NoModifier, None)
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == 1
        c1 = ctrl.state.mprefab_instances[0]
        assert c1.z_offset_hu == pytest.approx(0.0)
        assert len(vp.canvas._mprefab_3d.pick_boxes) == 1

        # 2) Aim 3D ray down at crate #1 top -> hover shows stack glow with ZERO disk I/O, click stacks at +86 HU!
        b1 = vp.canvas._mprefab_3d.pick_boxes[0]
        vp._prop_snap_3d.last_ray = (
            np.array([b1.x + 4.0, b1.y - 3.0, b1.z + 600.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
        )
        with patch("source.mprefab_bundle.load_mprefab_parsed_model", side_effect=AssertionError("disk I/O in hover")):
            vp._on_terrain_hovered(Point2D(b1.x + 4.0, b1.y - 3.0), None)
        assert vp._prop_snap_3d.last_solution is not None
        assert vp._prop_snap_3d.last_solution.hit_kind is SnapHitKind.STACK_CENTER
        assert vp._prop_snap_3d.last_solution.z_offset_hu == pytest.approx(86.0)

        vp._on_terrain_pressed(Point2D(b1.x + 4.0, b1.y - 3.0), Qt.KeyboardModifier.NoModifier, None)
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == 2
        c2 = ctrl.state.mprefab_instances[1]
        assert c2.x == pytest.approx(c1.x)
        assert c2.y == pytest.approx(c1.y)
        assert c2.z_offset_hu == pytest.approx(86.0)

        # Preview = Export: VMF export places c2 strictly +86 HU above c1!
        vmf = build_empires_starter_document(ctrl.state, ctrl.terrain_result)
        crate_ents = [
            dict(e.properties)
            for e in vmf.document.entities
            if e.classname == "prop_static" and "nf_crate_01" in dict(e.properties).get("model", "")
        ]
        assert len(crate_ents) == 2
        zs = sorted(float(p["origin"].split()[2]) for p in crate_ents)
        assert zs[1] - zs[0] == pytest.approx(86.0, abs=0.5)

        # 3) Holding Ctrl while aiming at crate #1 top bypasses stacking & grid snap!
        vp._on_terrain_pressed(Point2D(b1.x + 4.5, b1.y - 3.2), Qt.KeyboardModifier.ControlModifier, None)
        _app().processEvents()
        c3_free = ctrl.state.mprefab_instances[2]
        assert c3_free.z_offset_hu == pytest.approx(0.0)
        assert c3_free.x == pytest.approx(b1.x + 4.5)
        assert c3_free.y == pytest.approx(b1.y - 3.2)

        # 4) Quick keys: R rotates +90°, PgUp nudges +16 HU
        assert vp._prop_snap_3d.handle_quick_key_3d(vp, int(Qt.Key.Key_R), Qt.KeyboardModifier.NoModifier)
        assert vp._mprefab_3d.placement.yaw_degrees == pytest.approx(90.0)
        assert vp._prop_snap_3d.handle_quick_key_3d(vp, int(Qt.Key.Key_PageUp), Qt.KeyboardModifier.NoModifier)
        assert vp._mprefab_3d.placement.z_offset_hu == pytest.approx(16.0)

        # 5) Line/Row wall build places 4 flush walls in 1 atomic Undo step!
        win._start_mprefab_placement(wall_item.asset_id)
        vp.tool_options_bar.mprefab_placement_chip.line_mode_btn.setChecked(True)
        assert vp._prop_snap_3d.line_mode is True
        vp._prop_snap_3d.last_ray = None
        count_before_line = len(ctrl.state.mprefab_instances)
        vp._on_terrain_pressed(Point2D(-1024.0, -1024.0), Qt.KeyboardModifier.NoModifier, None)
        assert vp._prop_snap_3d.line_start is not None
        vp._on_terrain_pressed(Point2D(-256.0, -1024.0), Qt.KeyboardModifier.NoModifier, None)
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == count_before_line + 4
        walls = ctrl.state.mprefab_instances[count_before_line:]
        for idx, w in enumerate(walls):
            assert w.x == pytest.approx(-1024.0 + idx * 256.0)
        ctrl.undo()
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == count_before_line

        # 6) Select+Drag stacking: move c3_free directly onto c2 top -> updates XY + Z in 1 Undo step!
        vp.cancel_mprefab_placement()
        vp.set_tool(EditorTool.SELECT)
        vp._set_selection_3d(Selection.mprefab(c3_free.instance_id))
        b2 = next(b for b in vp.canvas._mprefab_3d.pick_boxes if b.instance_id == c2.instance_id)
        vp._prop_snap_3d.last_ray = (
            np.array([b2.x, b2.y, b2.z + 700.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
        )
        assert vp._prop_snap_3d.commit_single_drag_3d(vp, Selection.mprefab(c3_free.instance_id), Point2D(b2.x, b2.y), Qt.KeyboardModifier.NoModifier)
        _app().processEvents()
        moved_c3 = next(m for m in ctrl.state.mprefab_instances if m.instance_id == c3_free.instance_id)
        assert moved_c3.x == pytest.approx(c2.x)
        assert moved_c3.y == pytest.approx(c2.y)
        assert moved_c3.z_offset_hu == pytest.approx(172.0)
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()
