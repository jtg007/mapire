"""Full end-to-end program flow simulation tests across procedural V2 & VMF Overlay modes."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

from PySide6.QtWidgets import QApplication

from core import (
    EndpointKind,
    Faction,
    FoliageEraseStroke,
    Point2D,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    RouteEndpoint,
    RouteType,
    SculptKind,
    SculptStroke,
    StructureKind,
    SymmetryMode,
    TexturePaintMode,
    TexturePaintStroke,
    analyze_rush_timing,
    propose_cliff_face_rocks,
)
from core.playtest_sim import PlaytestMode
from core.props import all_prop_placements
from core.scene import default_sidecar_path, load_overlay_sidecar, save_overlay_sidecar
from source.displacement.builder import NON_DISPLACEMENT_MATERIAL
from source.prop_catalog import FOLIAGE_KINDS, audited_prop_catalog_entries, is_banned_prop_model
from source.vmf_scene import export_vmf_with_overlay, parse_vmf_file
from tests.test_vmf_sculpt_wave3 import _write_two_tile_disp_vmf
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_generation(app: QApplication, win: MainWindow, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while win._generation_running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not win._generation_running, "terrain generation worker did not finish in time"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_procedural_editor_to_export_lifecycle(monkeypatch, tmp_path: Path) -> None:
    """Simulate the full procedural workflow from 2D layout through 3D tools, playtest, save/load, and VMF exports."""
    app = _app()
    ctrl = ProjectController(new_project_state())
    win = MainWindow(ctrl, game_dir=None)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(1100, 720)
    try:
        # 1. 2D Layout design with 180° symmetry
        win.map_editor.set_symmetry_mode(SymmetryMode.POINT_180)
        ctrl.set_map_dimensions(12288.0, 8192.0)
        ctrl.set_base(Faction.BE, -4096.0, 0.0)
        ctrl.set_base(Faction.NF, 4096.0, 0.0)
        res_be = ctrl.add_resource(-1536.0, -1536.0, mirror=Point2D(1536.0, 1536.0))
        ctrl.add_build_plot(-2560.0, 1280.0, radius_hu=1024.0, mirror=Point2D(2560.0, -1280.0))
        main_route = ctrl.add_route(
            RouteType.MAIN,
            (Point2D(-4096.0, 0.0), Point2D(0.0, 256.0), Point2D(4096.0, 0.0)),
            start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
            end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
            width_hu=1024.0,
        )
        ctrl.add_route(
            RouteType.SIDE,
            (Point2D(-4096.0, 0.0), Point2D(res_be.x, res_be.y)),
            start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
            end_endpoint=RouteEndpoint(EndpointKind.RESOURCE, res_be.resource_id),
            width_hu=768.0,
        )
        # Bend route slightly (update_route)
        from dataclasses import replace

        ctrl.update_route(
            replace(main_route, points=(Point2D(-4096.0, 0.0), Point2D(0.0, 512.0), Point2D(4096.0, 0.0)))
        )
        app.processEvents()

        # Verify Layout Analysis & Rush-Timing
        rush = analyze_rush_timing(ctrl.state, terrain=ctrl.terrain_result)
        assert rush is not None and len(rush.targets) > 0
        assert win.analysis_panel is not None
        assert win.map_check_panel is not None

        # 2. Terrain Generation via MainWindow worker
        win._generate_terrain()
        _wait_generation(app, win)
        assert ctrl.terrain_result is not None
        assert ctrl.minimap_result is not None
        assert not ctrl.terrain_generation_pending

        # 3. 3D Viewport & Live Settings Sync (3D skybox + export geometry + wireframe)
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        assert win.viewport_3d is not None
        assert win.map_stack.currentWidget() is win.viewport_3d

        win.viewport_3d.toggle_buttons["wireframe"].setChecked(True)
        assert win.viewport_3d.canvas.show_wireframe is True

        # Toggle 3D skybox mountains off -> on and adjust relief & seam power via SkyboxPanel
        key_before = win.session.last_synced_viewport_3d_key
        win.skybox_panel.skybox_3d_enabled_check.setChecked(False)
        app.processEvents()
        assert ctrl.state.skybox_3d_enabled is False
        assert win.session.last_synced_viewport_3d_key != key_before
        assert win.viewport_3d.canvas._cached_horizon_key is not None
        assert win.viewport_3d.canvas._cached_horizon_key[9] is False

        win.skybox_panel.skybox_3d_enabled_check.setChecked(True)
        win.skybox_panel.skybox_3d_ridge_spin.setValue(1.35)
        p2_idx = win.skybox_panel.skybox_3d_power_combo.findData(2)
        assert p2_idx >= 0
        win.skybox_panel.skybox_3d_power_combo.setCurrentIndex(p2_idx)
        app.processEvents()
        assert ctrl.state.skybox_3d_enabled is True
        assert abs(ctrl.state.skybox_3d_ridge_scale - 1.35) < 1e-6
        assert ctrl.state.skybox_3d_inner_power == 2
        assert win.viewport_3d.canvas._cached_horizon_key[9] is True
        assert abs(win.viewport_3d.canvas._cached_horizon_key[10] - 1.35) < 1e-3
        assert win.viewport_3d.canvas._cached_horizon_key[11] == 2

        # Set custom export geometry (outside generation_inputs -> no terrain invalidation)
        ctrl.set_export_geometry_settings(3, 1024.0, 8.0)
        app.processEvents()
        assert not ctrl.terrain_generation_pending
        assert ctrl.state.export_disp_power == 3
        assert ctrl.state.export_tile_width_hu == 1024.0
        assert ctrl.state.export_brush_depth_hu == 8.0

        # 4. Direct Artistic Tools: Sculpt (Ramp, Roughen, Cliff) + Cliff Rocks
        ctrl.apply_sculpt_strokes(
            (
                SculptStroke(SculptKind.RAMP, (Point2D(-1024.0, -512.0), Point2D(1024.0, -512.0)), 384.0, 1.0),
                SculptStroke(SculptKind.ROUGHEN, (Point2D(0.0, 1536.0),), 512.0, 40.0),
                SculptStroke(SculptKind.CLIFF, (Point2D(-1536.0, 1536.0), Point2D(512.0, 1536.0)), 640.0, 220.0),
            )
        )
        # Sculpt edits terrain inputs -> regenerate so terrain_result reflects strokes
        win._generate_terrain()
        _wait_generation(app, win)
        assert ctrl.terrain_result is not None

        cliff_rocks = propose_cliff_face_rocks(
            ctrl.terrain_result.heightfield,
            (Point2D(-1536.0, 1536.0), Point2D(512.0, 1536.0)),
            radius_hu=512.0,
            seed=ctrl.state.seed,
            symmetry_mode=SymmetryMode.POINT_180,
        )
        assert cliff_rocks
        assert all(not is_banned_prop_model(r.model_path or "", skin=2) for r in cliff_rocks)

        # Non-destructive Texture Alpha Painting (must NOT invalidate terrain)
        ctrl.add_texture_paint_strokes(
            (
                TexturePaintStroke(TexturePaintMode.CLIFF_ROCK, (Point2D(-512.0, 1024.0), Point2D(512.0, 1024.0)), 384.0, 0.9),
                TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (Point2D(-256.0, 0.0), Point2D(256.0, 0.0)), 320.0, 0.8),
            )
        )
        assert not ctrl.terrain_generation_pending
        assert len(ctrl.state.textures.paint_strokes) == 2

        # V2 Foliage/Prop Zones with weighted PropMixEntry, FoliageEraseStroke & audited ManualProp
        audited_trees = [e for e in audited_prop_catalog_entries() if e.kind_id == "tree"]
        audited_rocks = [e for e in audited_prop_catalog_entries() if e.kind_id == "rock_large"]
        assert audited_trees and audited_rocks
        zone = PropZone(
            zone_id="e2e-zone-1",
            kind=PropZoneKind.FOREST,
            points=(
                Point2D(-3000.0, -2800.0),
                Point2D(-1800.0, -2800.0),
                Point2D(-1800.0, -1800.0),
                Point2D(-3000.0, -1800.0),
            ),
            density=1.8,
            mix=(
                PropMixEntry("tree", audited_trees[0].model_path, 0.7),
                PropMixEntry("rock_large", audited_rocks[0].model_path, 0.3),
            ),
        )
        ctrl.add_prop_zones((zone,))
        ctrl.add_foliage_erase_strokes((FoliageEraseStroke((Point2D(0.0, 0.0),), radius_hu=384.0),))
        ctrl.add_manual_prop(
            "tree",
            -2200.0,
            -2200.0,
            yaw_degrees=45.0,
            model_path=audited_trees[0].model_path,
            symmetry_mode=SymmetryMode.POINT_180,
        )
        assert not ctrl.terrain_generation_pending
        assert ctrl.prop_placements() == all_prop_placements(ctrl.state, ctrl.terrain_result.heightfield)

        # Architectural StructurePrefab (Bridge) + Undo/Redo parity
        bridge = ctrl.add_structure(
            StructureKind.BRIDGE,
            0.0,
            512.0,
            yaw_degrees=0.0,
            length_hu=1024.0,
            width_hu=384.0,
            height_hu=224.0,
            symmetry_mode=SymmetryMode.POINT_180,
        )
        assert not ctrl.terrain_generation_pending
        assert any(s.structure_id == bridge.structure_id for s in ctrl.state.structures)
        struct_count = len(ctrl.state.structures)
        win._undo()
        assert len(ctrl.state.structures) < struct_count
        win._redo()
        assert len(ctrl.state.structures) == struct_count

        # Walk & Tank Drive Playtest simulation on TerrainViewport3D
        win.viewport_3d.set_playtest_mode(PlaytestMode.WALK)
        app.processEvents()
        assert win.viewport_3d._playtest.active and win.viewport_3d._playtest.mode is PlaytestMode.WALK
        win.viewport_3d._on_playtest_tick()
        win.viewport_3d.set_playtest_mode(PlaytestMode.TANK)
        app.processEvents()
        assert win.viewport_3d._playtest.active and win.viewport_3d._playtest.mode is PlaytestMode.TANK
        win.viewport_3d._on_playtest_tick()
        win.viewport_3d.handle_escape()
        app.processEvents()
        assert not win.viewport_3d._playtest.active and win.viewport_3d._playtest.mode is PlaytestMode.EDITOR

        # 5. Save / Load Roundtrip in a fresh MainWindow
        proj_path = tmp_path / "e2e_flow.tgv2.json"
        ctrl.save(proj_path)
        win2 = MainWindow(ProjectController(new_project_state()), game_dir=None)
        try:
            assert win2.open_project_file(proj_path) is True
            assert win2.controller.state == ctrl.state
        finally:
            win2.close()

        # 6. Exports: Minimap, Styled Terrain VMF & Empires Starter VMF
        mini_with = tmp_path / "minimap_with.png"
        mini_without = tmp_path / "minimap_without.png"
        win.terrain_workflow_panel.minimap_widget.set_show_layout_overlay(True)
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(mini_with), "PNG image (*.png)")),
        )
        win._export_minimap()
        win.wait_for_pending_io()
        assert mini_with.is_file() and mini_with.stat().st_size > 0

        win.terrain_workflow_panel.minimap_widget.set_show_layout_overlay(False)
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(mini_without), "PNG image (*.png)")),
        )
        win._export_minimap()
        win.wait_for_pending_io()
        assert mini_without.is_file() and mini_without.read_bytes() != mini_with.read_bytes()

        # Export Styled Terrain VMF -> verify power=3, brush depth=8, nodraw sides, VMTs written
        terrain_vmf = tmp_path / "e2e_terrain.vmf"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(terrain_vmf), "VMF map (*.vmf)")),
        )
        win._export_terrain_vmf()
        win.wait_for_pending_io()
        assert terrain_vmf.is_file()
        assert win.session.terrain_vmf_document is not None
        t_doc = win.session.terrain_vmf_document
        z_off = float(win.controller.state.export_z_offset_hu)
        disp_solids = [s for s in t_doc.world.solids if any(side.displacement is not None for side in s.sides)]
        blocker_solids = [s for s in t_doc.world.solids if not any(side.displacement is not None for side in s.sides)]
        assert disp_solids
        for solid in disp_solids:
            disp_sides = [s for s in solid.sides if s.displacement is not None]
            other_sides = [s for s in solid.sides if s.displacement is None]
            assert len(disp_sides) == 1 and disp_sides[0].displacement.power == 3
            assert all(s.material == NON_DISPLACEMENT_MATERIAL for s in other_sides)
            z_vals = [pt.z for side in solid.sides for pt in side.plane]
            assert max(z_vals) == z_off and min(z_vals) == z_off - 8.0
        for solid in blocker_solids:
            assert len(solid.sides) == 6
            assert all(s.material == NON_DISPLACEMENT_MATERIAL for s in solid.sides)
        assert any(p.suffix == ".vmt" for p in (tmp_path / "materials").rglob("*.vmt"))

        # Export Empires Starter VMF -> verify Hard Source Engine Rules + overview assets
        starter_vmf = tmp_path / "emp_e2e_flow.vmf"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(starter_vmf), "VMF map (*.vmf)")),
        )
        win._export_starter_vmf()
        win.wait_for_pending_io()
        assert starter_vmf.is_file()
        assert win.session.starter_vmf_document is not None
        assert (tmp_path / "materials" / "maps" / "emp_e2e_flow.vtf").is_file()
        assert (tmp_path / "materials" / "maps" / "emp_e2e_flow.vmt").is_file()
        assert (tmp_path / "resource" / "maps" / "emp_e2e_flow.txt").is_file()
        assert (tmp_path / "maps" / "emp_e2e_flow.res").is_file()

        parsed_doc = parse_vmf_file(starter_vmf)
        by_class: dict[str, list[dict[str, str]]] = {}
        for ent in parsed_doc.entities:
            by_class.setdefault(ent.get("classname", "").lower(), []).append(ent)

        fog_ents = by_class.get("env_fog_controller", [])
        sky_cams = by_class.get("sky_camera", [])
        assert len(fog_ents) == 1 and len(sky_cams) == 1
        fog_props = fog_ents[0]
        sky_props = sky_cams[0]
        assert fog_props.get("fogenable") == "1"
        assert fog_props.get("spawnflags") == "1"
        assert float(fog_props["farz"]) >= 49152.0
        # sky_camera must carry exact undivided world-unit distances from env_fog_controller
        assert float(sky_props["fogstart"]) == float(fog_props["fogstart"])
        assert float(sky_props["fogend"]) == float(fog_props["fogend"])

        # Structures (func_detail) and Auto-VIS (func_viscluster) present
        assert len(by_class.get("func_detail", [])) >= 1
        assert len(by_class.get("func_viscluster", [])) >= 1

        # Prop catalog & VRAD foliage rules
        foliage_models = {e.model_path.lower() for e in audited_prop_catalog_entries() if e.kind_id in FOLIAGE_KINDS}
        static_props = by_class.get("prop_static", [])
        assert len(static_props) > 0
        for pdict in static_props:
            model = pdict.get("model", "")
            skin = int(pdict.get("skin", "0") or 0)
            assert not is_banned_prop_model(model, skin=skin), f"banned prop exported: {model} (skin={skin})"
            if model.lower() in foliage_models:
                assert pdict.get("disableselfshadowing") == "1", f"missing disableselfshadowing on {model}"
                assert pdict.get("ignorenormals") == "1", f"missing ignorenormals on {model}"

        # Verify post-export cache invalidation on structure & export-geometry edits
        ctrl.add_structure(StructureKind.BUNKER, -2048.0, 0.0, yaw_degrees=90.0)
        assert win.session.starter_vmf_document is None
        assert win.session.terrain_vmf_document is not None

        ctrl.set_export_geometry_settings(2, 1536.0, 16.0)
        assert win.session.terrain_vmf_document is None
        assert win.session.artifacts.terrain_vmf_path is None
    finally:
        win.close()


def test_full_vmf_overlay_lifecycle(monkeypatch, tmp_path: Path) -> None:
    """Simulate opening an existing VMF, sculpting, slope-alpha, routes, entities, zones, sidecar, export & exit."""
    app = _app()
    vmf_path = _write_two_tile_disp_vmf(tmp_path / "overlay_e2e.vmf")
    orig_sha = _sha256(vmf_path)

    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(1000, 680)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()
        assert win.scene_controller.is_external_scene_active is True
        backend = win.scene_controller.vmf_backend
        assert backend is not None

        # Route tool status-bar hint displays dedicated VMF route instructions
        win.map_editor.set_tool(EditorTool.MAIN_ROUTE)
        app.processEvents()
        assert "Road Route" in win.statusBar().currentMessage()
        assert "Road Route" in win.status_tool_hint_label.text()

        # Sculpt displacements + apply auto-slope blend alpha
        win._vmf_presenter.on_sculpt_stroke_2d("raise", ((-512.0, 0.0),), 384.0, 512.0, None)
        win._vmf_presenter.on_auto_slope_alpha(5.0, 18.0, False)
        assert len(backend.overlay.displacement_deltas) > 0

        # Draw VMF overlay road route
        win._vmf_presenter.on_route_finished(((-400.0, -80.0), (0.0, 0.0), (400.0, 80.0)))
        assert len(backend.overlay.routes) == 1

        # Place entity via VMF inspector custom 3D prop model + foliage flags
        win.vmf_inspector_panel.set_custom_catalog_model(
            "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl",
            skin=0,
            is_foliage=True,
        )
        win._vmf_presenter.on_place_2d(128.0, -128.0)
        assert len(backend.overlay.added_entities) >= 1

        # Create procedural zone
        win._vmf_presenter.on_create_center_zone()
        assert len(backend.overlay.procedural_zones) == 1

        # Undo & Redo cycle
        assert win.scene_controller.can_undo_overlay
        win._undo()
        assert len(backend.overlay.procedural_zones) == 0
        win._redo()
        assert len(backend.overlay.procedural_zones) == 1

        # Save & reload sidecar via controller so overlay dirty state clears cleanly
        sc_path = win.scene_controller.save_sidecar()
        assert sc_path == default_sidecar_path(vmf_path)
        reloaded_ov = load_overlay_sidecar(sc_path)
        assert len(reloaded_ov.routes) == 1
        assert len(reloaded_ov.procedural_zones) == 1
        assert len(reloaded_ov.displacement_deltas) > 0

        # Export merged VMF and verify original VMF is 100% untouched
        out_vmf = tmp_path / "overlay_e2e_mapire.vmf"
        report = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_vmf)
        assert report.output_path == out_vmf and out_vmf.is_file()
        parsed_out = parse_vmf_file(out_vmf)
        assert any(e["classname"].lower() == "info_overlay" for e in parsed_out.entities)
        assert _sha256(vmf_path) == orig_sha

        # Exit VMF overlay cleanly back to procedural mode via _new_project()
        win._new_project()
        app.processEvents()
        assert win.scene_controller.is_external_scene_active is False
        assert win.map_editor.view_mode == VIEW_LAYOUT
    finally:
        win.close()
