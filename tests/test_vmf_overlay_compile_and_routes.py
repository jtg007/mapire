"""Stufe 5 tests: VMF Overlay Mode auto-slope alpha, routes, 3D prop picker, and compile/tool wiring."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from core.scene import (
    default_sidecar_path,
    load_overlay_sidecar,
    save_overlay_sidecar,
)
from source.vmf_scene import export_vmf_with_overlay, load_vmf_scene, parse_vmf_file
from tests.test_vmf_sculpt_wave3 import _write_two_tile_disp_vmf


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_vmf_auto_slope_alpha_and_undo(tmp_path: Path) -> None:
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "slope_alpha.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    # Sculpt a steep hill on the left tile so some vertices have non-zero slope.
    assert backend.apply_displacement_stroke(
        "raise",
        ((-512.0, 0.0),),
        radius_hu=380.0,
        strength=600.0,
    )
    _, _, alphas_before = backend._disp_engine.current_channels_readonly()
    assert float(alphas_before.max()) < 0.05

    updated = backend.apply_auto_slope_alpha(slope_start_deg=5.0, slope_full_deg=18.0, invert=False)
    assert updated > 0
    _, normals, alphas = backend._disp_engine.current_channels_readonly()
    # Steepest vertices should receive higher alpha than flat vertices.
    disp_vidx = backend._disp_engine._disp_vidx
    slopes = np.degrees(np.arccos(np.clip(np.abs(normals[disp_vidx, 2]), 0.0, 1.0)))
    steep_mask = slopes >= 15.0
    flat_mask = slopes <= 3.0
    assert np.any(steep_mask) and np.any(flat_mask)
    assert float(alphas[disp_vidx[steep_mask]].mean()) > float(alphas[disp_vidx[flat_mask]].mean()) + 0.3

    # Invert should flip high/low alphas.
    backend.apply_auto_slope_alpha(slope_start_deg=5.0, slope_full_deg=18.0, invert=True)
    _, _, alphas_inv = backend._disp_engine.current_channels_readonly()
    assert float(alphas_inv[disp_vidx[flat_mask]].mean()) > float(alphas_inv[disp_vidx[steep_mask]].mean()) + 0.3

    # Two undos revert back to pre-auto-slope state.
    assert backend.undo()
    assert backend.undo()
    _, _, alphas_reverted = backend._disp_engine.current_channels_readonly()
    assert float(alphas_reverted.max()) < 0.05


def test_vmf_overlay_route_sidecar_and_decal_export_preserves_base_vmf(tmp_path: Path) -> None:
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "route_overlay.vmf")
    orig_sha = _sha256(vmf_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    route = backend.add_overlay_route(
        ((-400.0, -100.0), (0.0, 0.0), (400.0, 120.0)),
        width_hu=384.0,
        add_decal=True,
        paint_blend_alpha=True,
    )
    assert route.route_id == "route_001"
    assert len(backend.overlay.routes) == 1
    assert len(backend.overlay.displacement_deltas) > 0

    # Sidecar roundtrip
    sidecar_path = save_overlay_sidecar(backend.overlay, default_sidecar_path(vmf_path))
    reloaded = load_overlay_sidecar(sidecar_path)
    assert len(reloaded.routes) == 1
    assert reloaded.routes[0] == route

    # Merged VMF export emits info_overlay road decals referencing displacement side IDs
    out_vmf = tmp_path / "route_overlay_mapire.vmf"
    report = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_vmf)
    assert report.output_path == out_vmf
    assert out_vmf.is_file()
    parsed = parse_vmf_file(out_vmf)
    overlays = [e for e in parsed.entities if e["classname"].lower() == "info_overlay"]
    assert len(overlays) >= 2
    for ov in overlays:
        assert ov["material"] == "maps/emp_mvalley/road_overlay"
        assert ov["sides"].strip()

    # Original base VMF on disk is 100% untouched.
    assert _sha256(vmf_path) == orig_sha


def test_vmf_inspector_custom_catalog_model_foliage_flags() -> None:
    from PySide6.QtWidgets import QApplication

    from ui.vmf_inspector_panel import VmfInspectorPanel

    _app = QApplication.instance() or QApplication([])
    del _app
    panel = VmfInspectorPanel()
    try:
        panel.set_custom_catalog_model(
            "models/props_foliage/tree_pine04.mdl",
            skin=2,
            is_foliage=True,
        )
        entry = panel.active_catalog_entry()
        assert entry is not None
        assert entry.model == "models/props_foliage/tree_pine04.mdl"
        kv = dict(entry.default_keyvalues)
        assert kv.get("skin") == "2"
        assert kv.get("disableselfshadowing") == "1"
        assert kv.get("ignorenormals") == "1"
    finally:
        panel.close()


def test_main_window_vmf_mode_enables_routes_and_compile(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state
    from ui.tools import EditorTool

    _app = QApplication.instance() or QApplication([])
    del _app
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "mw_overlay.vmf")
    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        assert win._actions["compile_vmf"].isEnabled() is True
        assert win.tool_rail.button_for_tool(EditorTool.MAIN_ROUTE).isEnabled() is True
        assert win.map_editor.tool_actions[EditorTool.MAIN_ROUTE].isEnabled() is True
        assert win.map_editor.tool_actions[EditorTool.SIDE_ROUTE].isEnabled() is True
        assert win.tool_rail.is_submode_enabled(EditorTool.MAIN_ROUTE) is True
        assert win.tool_rail.is_submode_enabled(EditorTool.SIDE_ROUTE) is True
    finally:
        win.close()


def test_vmf_3d_clears_procedural_horizon_and_new_project_exits_vmf_mode(monkeypatch, tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from core import GridSampling, generate_terrain
    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D, VIEW_LAYOUT
    from ui.project_controller import ProjectController, new_project_state

    app = QApplication.instance() or QApplication([])
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "iso_3d.vmf")
    ctrl = ProjectController(new_project_state())
    ctrl.replace_terrain(generate_terrain(ctrl.state, sampling=GridSampling(17, 17)))
    win = MainWindow(ctrl, game_dir=None)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(1100, 720)
    try:
        # Enter 3D view with procedural terrain so horizon mesh is queued/populated.
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        assert win._viewport_3d is not None
        assert win.map_stack.currentWidget() is win._viewport_3d

        # Open VMF scene while in 3D: procedural horizon & terrain must be cleared/disabled.
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()
        assert win.scene_controller.is_external_scene_active is True
        assert win._viewport_3d.canvas._scene_backend is not None
        assert win._viewport_3d.canvas._horizon_vert_count == 0
        assert win._viewport_3d.canvas._terrain_index_count == 0
        assert win._viewport_3d.canvas._skybox_bounds_vert_count == 0

        # Clicking New must close VMF mode and return to a clean Layout project view.
        win._new_project()
        app.processEvents()
        assert win.scene_controller.is_external_scene_active is False
        assert win.map_stack.currentWidget() is win.map_editor
        assert win.map_editor.view_mode == VIEW_LAYOUT
        assert win._viewport_3d.canvas._scene_backend is None
    finally:
        win.close()


def test_vmf_2d_route_drawing_via_clicks_and_render(tmp_path: Path) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from core import Point2D
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "draw_route.vmf")
    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    win.resize(960, 680)
    win.show()
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()
        editor = win.map_editor
        editor.set_tool(EditorTool.MAIN_ROUTE)

        def _sc(x: float, y: float) -> QPoint:
            p = editor.transform.world_to_screen(Point2D(x, y))
            return QPoint(round(p.x), round(p.y))

        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_sc(-400.0, -100.0))
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_sc(400.0, 100.0))
        app.processEvents()
        assert editor._route_drawing is True
        assert len(editor._route_points) == 2
        editor.finish_active_route(None)
        app.processEvents()

        backend = win.scene_controller.vmf_backend
        assert backend is not None
        assert len(backend.overlay.routes) == 1
        # Painting 2D with committed VMF route must succeed cleanly.
        pix = editor.grab()
        assert not pix.isNull()
    finally:
        win.close()


def test_vmf_auto_slope_alpha_preserves_dirt_road_blend_tiles(tmp_path: Path) -> None:
    """Auto-slope alpha updates rock/cliff blend tiles while leaving flat dirt-road blend tiles intact."""
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "mixed_road_rock.vmf")
    # Make tile 1 a dirt-road blend with pre-painted road alpha=255 and tile 2 a rock/grass blend.
    text = vmf_path.read_text(encoding="utf-8")
    text = text.replace('"material" "NATURE/BLENDGRASSGRAVEL001A"', '"material" "generic/l01/blend_dirt01grass_01"', 1)
    text = text.replace('"material" "NATURE/BLENDGRASSGRAVEL001A"', '"material" "terrain_generator/blend_rocklayered01grass_01_seamless"', 1)
    vmf_path.write_text(text, encoding="utf-8")

    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    # Paint road alpha on tile 1 (left, x < 0) and sculpt a steep hill on tile 2 (right, x > 0).
    assert backend.apply_displacement_stroke("alpha_raise", ((-512.0, 0.0),), radius_hu=420.0, strength=120.0)
    assert backend.apply_displacement_stroke("raise", ((512.0, 0.0),), radius_hu=380.0, strength=550.0)

    road_patch = next(p for p in backend._disp_engine._patches if "blend_dirt01grass_01" in p.material_name)
    rock_patch = next(p for p in backend._disp_engine._patches if "rocklayered" in p.material_name)
    _, _, alphas_before = backend._disp_engine.current_channels_readonly()
    road_before = alphas_before[road_patch.vertex_start : road_patch.vertex_start + road_patch.vertex_count].copy()
    assert float(road_before.max()) > 0.20

    updated = backend.apply_auto_slope_alpha(slope_start_deg=8.0, slope_full_deg=22.0, invert=False)
    assert updated == rock_patch.vertex_count

    _, _, alphas_after = backend._disp_engine.current_channels_readonly()
    road_after = alphas_after[road_patch.vertex_start : road_patch.vertex_start + road_patch.vertex_count]
    rock_after = alphas_after[rock_patch.vertex_start : rock_patch.vertex_start + rock_patch.vertex_count]
    # Road tile dirt alpha is preserved; rock tile steep hill received slope alpha.
    assert float(road_after.max()) >= float(road_before.max()) - 1e-4
    assert float(rock_after.max()) > 0.6


def test_vmf_editing_service_catalog_dtos_and_headless_editing(tmp_path: Path) -> None:
    """VMF 0: VmfEditingService exposes core DTO catalog and headless overlay edits without Qt."""
    from PySide6.QtWidgets import QApplication

    from core.scene import PlaceableCatalogEntry
    from ui.project_controller import ProjectController, new_project_state
    from ui.vmf_editing_service import VmfEditingService
    from ui.vmf_inspector_panel import VmfInspectorPanel
    from ui.workspace_coordinator import WorkspaceCoordinator

    vmf_path = _write_two_tile_disp_vmf(tmp_path / "vmf0_headless.vmf")
    coord = WorkspaceCoordinator(ProjectController(new_project_state()), game_dir=None)
    vmf_svc = coord.vmf_editing
    assert isinstance(vmf_svc, VmfEditingService)

    catalog = coord.vmf_placeable_catalog()
    assert len(catalog) > 0
    assert all(isinstance(entry, PlaceableCatalogEntry) for entry in catalog)
    assert catalog == vmf_svc.placeable_catalog()

    _app = QApplication.instance() or QApplication([])
    del _app
    panel = VmfInspectorPanel(catalog_entries=catalog)
    try:
        assert panel.catalog_entries == catalog
        assert panel.scene_tab.catalog_combo.count() == len(catalog)
        assert panel.active_catalog_entry() == catalog[0]
    finally:
        panel.close()

    vmf_svc.open_scene(vmf_path, use_disk_cache=False, build_preview_package=False)
    try:
        placed = vmf_svc.place_catalog_entry(catalog[0], 128.0, -64.0)
        assert placed is not None
        moved = vmf_svc.move_object_2d(placed.object_id, 192.0, -32.0, record_history=True)
        assert moved is not None
        assert moved.origin[0] == pytest.approx(192.0)
        assert moved.origin[1] == pytest.approx(-32.0)

        assert vmf_svc.apply_displacement_stroke("raise", ((-256.0, 0.0),), radius_hu=384.0, strength=128.0) is True
        assert vmf_svc.flatten_build_pad(-256.0, 0.0, 256.0) is True
        assert vmf_svc.flatten_build_pad(256.0, 0.0, 256.0, z=64.0) is True
        created_zone = vmf_svc.create_center_procedural_zone(preset_id="temperate_forest", seed=7)
        assert created_zone is not None
        zone, _objs = created_zone
        assert zone.zone_id
    finally:
        vmf_svc.close_scene()

