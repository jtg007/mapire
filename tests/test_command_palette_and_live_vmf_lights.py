"""Etappe 4 regression suite: Ctrl+K Command Palette, Live 3D VMF Spotlights & Live Collision Ghost / Spawn-Here.

Verifies:
1. Headless ``CommandPaletteService`` (100% Qt-free):
   - Fuzzy scoring (exact/prefix/boundary/subsequence/multi-token), deterministic MRU ranking,
     and strict mode/context/selection/playtest/enabled filtering.
   - Coordinate (``X Y [Z]``), Empires minimap sector (``A1``..``E5`` matched 1:1 to
     ``source.minimap_overview.overview_sector_grid``), and ``#HammerID`` goto parsers.
   - ``VmfCameraBookmark`` (slots 1..9) JSON round-trip persistence in ``*.mapire.json``.
2. Qt ``CommandPalettePopup`` & ``CommandPaletteController`` on ``MainWindow``:
   - Opening ``Ctrl+K`` resets active 3D fly/WASD/drag input states cleanly.
   - Executing any command commits active uncommitted ``OverlayHistory.preview`` edits first,
     respects canonical ``QAction.isEnabled()`` and playtest guards, and saves/jumps camera bookmarks.
3. Live 3D VMF ``light`` / ``light_spot`` Preview:
   - Exact Source VRAD direction convention: separate ``pitch`` KV overrides ``angles[0]``
     (negative-down), while absent ``pitch`` falls back to ``AngleVectors(angles)``.
   - ``_light``, ``_cone``, ``_inner_cone`` clamping & distance falloff parsing.
   - Deterministic Top-K (64) GPU budget where selected lights ALWAYS occupy top priority.
   - Omnidirectional ``light`` encodes ``cos_outer=-2.0 / cos_inner=-1.5``; ``COLOR_FRAG`` and
     ``VMF_MAT_FRAG`` both evaluate ``evalAccentLights(vWorldPos, n)``.
   - Zero ghost light for Quick-Hidden, visgroup-hidden, or overlay-deleted light entities.
   - ``OverlayHistory.preview`` live edits on lights update ONLY GPU light uniforms + cone gizmo
     with ZERO VMF mesh, prop overlay, or BVH rebuilds.
4. Live BVH Collision Ghost & ``Spawn & Test Here`` (Infantry + all 14 Empires Vehicles):
   - Strict Target-Raycast vs. Physical-Hull separation: Z-Cutaway and Quick-Hide allow aiming
     past roofs/hidden pillars onto interior floors, while physical hull checks STILL query the
     FULL unfiltered ``TriangleBVH`` so spawns inside hidden walls are blocked in red.
   - Validates ``emp_info_player_*`` (32x32x72 HU), ``emp_building_*`` (via ``empires_build_rules``),
     and ``emp_*_commander`` hulls.
   - Zero VBO allocations/rebuilds across repeated hover updates.
   - Context menu exposes ``▶ Spawn & Test Here (F5)`` and ``▶ Drive Vehicle Here…`` for all 14
     ``EMPIRES_VEHICLES`` and blocks spawning inside hidden physical walls.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QToolButton

from core import GridSampling, HeightField, ProjectState, StructureKind, generate_terrain
from core.terrain_settings import TerrainStyle
from core.texture_settings import TextureSettings, TextureSlots
from core.playtest_sim import EMPIRES_VEHICLES, PlaytestMode
from core.scene import (
    DEFAULT_MAX_LIVE_LIGHTS,
    MeshSurfaceQuery,
    SceneBounds,
    TriangleBVH,
    TriangleMeshData,
    VmfCameraBookmark,
    VmfOverlayDocument,
    evaluate_playtest_spawn_hull,
    evaluate_vmf_entity_placement_hull,
    extract_vmf_live_lights,
    is_light_only_overlay_diff,
    load_overlay_sidecar,
    parse_vmf_light_entity,
    playtest_yaw_to_source_yaw,
    resolve_source_light_direction,
    save_overlay_sidecar,
    select_top_k_vmf_lights,
)
from source.minimap_overview import overview_sector_grid
from source.vmf_scene import load_vmf_scene
from ui.accent_lights_3d import AccentLights3DState
from ui.command_palette_popup import is_exact_bookmark_modifier
from ui.command_palette_service import (
    CameraBookmarkSnapshot,
    CommandPaletteService,
    PaletteCommand,
    PaletteContext,
    PaletteEntityEntry,
    parse_coordinate_query,
    parse_hammer_id_query,
    parse_minimap_sector_query,
)
from ui.gl_scene_3d import COLOR_FRAG, VMF_MAT_FRAG
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.playtest_spawn_3d import spawn_playtest_here_3d
from ui.project_controller import ProjectController, new_project_state
from ui.theme import apply_theme
from ui.tools import EditorTool
from ui.vmf_collision_ghost_3d import CollisionGhostRenderer3D, update_vmf_collision_ghost_3d
from ui.vmf_live_lights_3d import build_selected_vmf_light_gizmo_mesh
from ui.z_cutaway_controller import ZCutawayState


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    apply_theme(app)
    return app


def _box_solid(
    solid_id: int,
    side_start: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    *,
    mat: str = "DEV/DEV_MEASUREGENERIC01B",
) -> str:
    sides = (
        (side_start + 0, f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 3, f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    )
    body = "".join(
        "\t\tside\n\t\t{\n"
        f'\t\t\t"id" "{sid}"\n'
        f'\t\t\t"plane" "{plane}"\n'
        f'\t\t\t"material" "{mat}"\n'
        f'\t\t\t"uaxis" "{ua}"\n'
        f'\t\t\t"vaxis" "{va}"\n'
        '\t\t\t"rotation" "0"\n\t\t\t"lightmapscale" "16"\n\t\t\t"smoothing_groups" "0"\n'
        "\t\t}\n"
        for sid, plane, ua, va in sides
    )
    return f'\tsolid\n\t{{\n\t\t"id" "{solid_id}"\n{body}\t}}\n'


def _write_etappe4_bunker_vmf(path: Path, *, extra_lights: int = 0) -> Path:
    """Write a synthetic VMF with floor (Z=0), bunker roof (Z=256..304), solid pillar (X=256..384), and lights."""
    floor = _box_solid(1, 10, -2048, -2048, -64, 2048, 2048, 0)
    roof = _box_solid(2, 20, -640, -640, 256, 640, 640, 304)
    pillar = _box_solid(3, 30, 256, -64, 0, 384, 64, 256)
    clip_brush = _box_solid(4, 40, -900, -900, 0, -700, -700, 128, mat="TOOLS/TOOLSPLAYERCLIP")

    entities = [
        'entity\n{\n\t"id" "101"\n\t"classname" "light_spot"\n'
        '\t"targetname" "bunker_spot_main"\n'
        '\t"origin" "0 0 220"\n\t"angles" "15 90 0"\n\t"pitch" "-60"\n'
        '\t"_light" "255 180 90 450"\n\t"_cone" "50"\n\t"_inner_cone" "30"\n'
        '\t"_zero_percent_distance" "1200"\n}\n',
        'entity\n{\n\t"id" "102"\n\t"classname" "light"\n'
        '\t"targetname" "bunker_omni_bulb"\n'
        '\t"origin" "-320 120 140"\n\t"_light" "120 200 255 300"\n'
        '\t"_zero_percent_distance" "768"\n}\n',
        'entity\n{\n\t"id" "103"\n\t"classname" "emp_info_player_imp"\n'
        '\t"targetname" "be_spawn_01"\n'
        '\t"origin" "-128 0 8"\n\t"angles" "0 0 0"\n}\n',
        'entity\n{\n\t"id" "104"\n\t"classname" "func_detail"\n'
        f"{clip_brush}"
        "}\n",
    ]
    for i in range(extra_lights):
        eid = 200 + i
        x = -1800 + (i % 10) * 360
        y = -1800 + (i // 10) * 360
        entities.append(
            f'entity\n{{\n\t"id" "{eid}"\n\t"classname" "light"\n'
            f'\t"targetname" "lamp_{i:03d}"\n'
            f'\t"origin" "{x} {y} 160"\n\t"_light" "255 220 180 240"\n}}\n'
        )

    vmf_text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "empsky_day3_"\n'
        f"{floor}{roof}{pillar}"
        "}\n"
        + "".join(entities)
    )
    path.write_text(vmf_text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ 1. Headless Ctrl+K Palette & Bookmarks


def test_headless_command_palette_fuzzy_mru_context_filters_and_goto_parsers(tmp_path: Path) -> None:
    svc = CommandPaletteService()
    svc.register_many(
        (
            PaletteCommand("action:fix_sym", "Fix Symmetry", "Balance bases symmetrically", "command", "Ctrl+Shift+M", ("mirror",), "procedural", False, False, True),
            PaletteCommand("vmf:bsp_rescue", "VMF: Run 1-Click Empires BSP Repair", "Sanitize BSP", "command", "", ("repair",), "vmf", False, False, True),
            PaletteCommand("action:duplicate", "Duplicate Selection", "Clone selected items", "command", "Ctrl+D", ("clone",), "any", True, False, True),
            PaletteCommand("action:disabled_cmd", "Cancel Compile", "Stop compile", "command", "", (), "any", False, False, False),
            PaletteCommand("playtest:exit", "Playtest: Return to Editor", "Exit playtest", "command", "Esc", ("exit",), "any", False, True, True),
        )
    )

    # Mode + selection + disabled filtering
    ctx_proc_nosel = PaletteContext(is_vmf_mode=False, has_selection=False, world_bounds_xy=(-12288.0, 12288.0, -12288.0, 12288.0))
    ids_proc = [m.command.command_id for m in svc.search("", ctx_proc_nosel)]
    assert "action:fix_sym" in ids_proc
    assert "vmf:bsp_rescue" not in ids_proc
    assert "action:duplicate" not in ids_proc
    assert "action:disabled_cmd" not in ids_proc

    # Playtest guard blocks editor-mutating commands and keeps allowed_in_playtest=True
    ctx_playtest = PaletteContext(is_vmf_mode=False, is_playtest_active=True, has_selection=True)
    ids_pt = [m.command.command_id for m in svc.search("", ctx_playtest)]
    assert ids_pt == ["playtest:exit"]

    # MRU sorting lifts recently executed command to the top
    ctx_vmf_sel = PaletteContext(is_vmf_mode=True, has_selection=True, world_bounds_xy=(-12288.0, 12288.0, -12288.0, 12288.0))
    svc.record_execution("action:duplicate")
    top_after_mru = svc.search("", ctx_vmf_sel)
    assert top_after_mru[0].command.command_id == "action:duplicate"

    # Coordinate parser
    assert parse_coordinate_query("1024 -512 256") == (1024.0, -512.0, 256.0)
    assert parse_coordinate_query("1024, -512", default_z=64.0) == (1024.0, -512.0, 64.0)
    assert parse_coordinate_query("42") is None

    # Minimap sector parser matches source.minimap_overview.overview_sector_grid 1:1 (5x5 for 24576 HU)
    bounds_5x5 = (-12288.0, 12288.0, -12288.0, 12288.0)
    grid = overview_sector_grid(24576.0, 24576.0)
    parsed_c4 = parse_minimap_sector_query("c4", bounds_5x5, default_z=128.0)
    assert parsed_c4 is not None
    code, (sx, sy, sz) = parsed_c4
    assert code == "C4" and sz == 128.0
    assert grid.code_at(sx, sy) == "C4"
    # 4x4 grid for <=20480 HU rejects E5 cleanly
    assert parse_minimap_sector_query("E5", (-8192.0, 8192.0, -8192.0, 8192.0)) is None
    parsed_d4 = parse_minimap_sector_query("D4", (-8192.0, 8192.0, -8192.0, 8192.0))
    assert parsed_d4 is not None and parsed_d4[0] == "D4"

    # #HammerID parser + entity matching
    assert parse_hammer_id_query("#101") == 101
    assert parse_hammer_id_query("id:102") == 102
    ents = (
        PaletteEntityEntry("vmf_101", "light_spot", "bunker_spot_main", "bunker_spot_main", "", 101, (0.0, 0.0, 220.0)),
    )
    hid_matches = svc.search("#101", ctx_vmf_sel, entities=ents)
    assert hid_matches and hid_matches[0].command.command_id == "entity:vmf_101"

    # Bookmark query matches saved slot
    bms = (CameraBookmarkSnapshot(3, "North Gate", (512.0, 1024.0, 200.0), -30.0, 25.0, 1600.0, 60.0, True),)
    bm_matches = svc.search("3", ctx_vmf_sel, bookmarks=bms)
    assert bm_matches and bm_matches[0].command.command_id == "bookmark:goto:3"

    # VmfCameraBookmark sidecar JSON round-trip persistence
    sidecar = tmp_path / "map.mapire.json"
    doc = VmfOverlayDocument(source_vmf="map.vmf", source_vmf_sha256="abc123").with_camera_bookmark(
        VmfCameraBookmark(slot=2, name="Bunker View", target_xyz=(128.0, -256.0, 64.0), yaw_deg=45.0, pitch_deg=32.0, distance_hu=1400.0, fov_deg=58.0)
    )
    save_overlay_sidecar(doc, sidecar)
    loaded = load_overlay_sidecar(sidecar)
    assert len(loaded.camera_bookmarks) == 1
    bm = loaded.camera_bookmarks[0]
    assert bm.slot == 2 and bm.name == "Bunker View"
    assert bm.target_xyz == (128.0, -256.0, 64.0) and bm.yaw_deg == 45.0 and bm.distance_hu == 1400.0


# ------------------------------------------------------------------ 2. Qt Ctrl+K Popup, Preview Commit & Bookmarks


def test_qt_command_palette_resets_3d_input_commits_preview_and_persists_bookmarks(tmp_path: Path) -> None:
    _app()
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "palette_bunker.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="et4_pal", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)

        # Simulate active 3D WASD fly & drag state before Ctrl+K opens
        vp.canvas._keys_down.add("forward")
        vp.canvas._drag_mode = "look"
        popup = win.open_command_palette()
        assert not vp.canvas._keys_down
        assert vp.canvas._drag_mode is None

        # Start an uncommitted OverlayHistory.preview edit, then execute a palette command
        spot = next(o for o in be.objects.active_objects() if o.classname == "light_spot")
        win._vmf_presenter.selection_presenter.on_entity_kv_changed(
            spot.object_id, {"_cone": "65"}, record_history=False
        )
        assert be.history.has_active_preview

        # Search #101 in popup and execute -> MUST commit active preview first and focus entity
        popup.refresh_results("#101")
        assert popup.current_matches and popup.current_matches[0].command.command_id == f"entity:{spot.object_id}"
        assert popup.execute_selected() is True
        assert not be.history.has_active_preview
        assert win.scene_controller.selected_object_id == spot.object_id

        # Save Camera Bookmark #2 into VMF sidecar, move camera away, jump back to Bookmark #2
        vp.camera.set_target(120.0, -240.0, 96.0)
        vp.camera.yaw_deg = 72.0
        vp.camera.pitch_deg = 28.0
        vp.camera.distance_hu = 1850.0
        saved_bm = win.command_palette_controller.save_camera_bookmark(2, name="Main Spot")
        assert saved_bm.persisted_in_vmf is True
        assert any(b.slot == 2 for b in be.overlay.camera_bookmarks)

        vp.camera.set_target(900.0, 900.0, 500.0)
        vp.camera.yaw_deg = -10.0
        assert win.command_palette_controller.jump_to_bookmark(2) is True
        assert vp.camera.target_x == pytest.approx(120.0, abs=1.0)
        assert vp.camera.target_y == pytest.approx(-240.0, abs=1.0)
        assert vp.camera.yaw_deg == pytest.approx(72.0, abs=0.5)
        assert vp.camera.distance_hu == pytest.approx(1850.0, abs=1.0)
    finally:
        win.close()


def test_qt_command_palette_procedural_startup_terrain_and_ux_guards() -> None:
    app = _app()
    win = MainWindow(ProjectController(new_project_state()), settings=None)
    try:
        win.show()
        app.processEvents()

        # 1) Clicking the toolbar "Search & Goto... Ctrl+K" button in fresh procedural mode MUST open visibly.
        btn = win.findChild(QToolButton, "commandPaletteButton")
        assert btn is not None and btn.isEnabled()
        QTest.mouseClick(btn, Qt.MouseButton.LeftButton)
        app.processEvents()
        popup = win.command_palette_controller.popup
        assert popup is not None and popup.isVisible()
        assert len(popup.current_matches) > 0

        # 2) Procedural biome materials are searchable without AttributeError on ProjectState.
        popup.search_edit.setText("blend_rocklayered")
        app.processEvents()
        assert any(m.command.category == "material" for m in popup.current_matches)

        # 3) Clicking outside the frameless modal popup dismisses it and restores MainWindow activation.
        QTest.mouseClick(win.map_editor, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
        app.processEvents()
        assert not popup.isVisible()

        # 4) Ctrl+K immediately re-opens and Ctrl+K while open toggles closed; close button also dismisses.
        QTest.keyClick(win, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert popup.isVisible()
        QTest.keyClick(popup.search_edit, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert not popup.isVisible()

        win.open_command_palette()
        app.processEvents()
        assert popup.isVisible()
        QTest.mouseClick(popup.close_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert not popup.isVisible()

        # 5) Executing procedural prop & structure entries activates both the tool and the requested asset kind.
        win.open_command_palette("rock_large")
        app.processEvents()
        assert popup.execute_selected() is True
        assert win.map_editor.current_tool is EditorTool.PROP
        assert win.map_editor.tool_options_bar.prop_kind_combo.currentData() == "rock_large"

        win.open_command_palette("Structure: Bunker")
        app.processEvents()
        assert popup.execute_selected() is True
        assert win.map_editor.current_tool is EditorTool.STRUCTURE
        assert win.map_editor.tool_options_bar.structure_kind is StructureKind.BUNKER

        # 6) Single-click KDE double-signal guard: itemClicked + itemActivated executes exactly once.
        win.open_command_palette("Expert mode")
        app.processEvents()
        was_expert = win.expert_mode
        first_item = popup.results_list.item(0)
        assert first_item is not None
        popup._on_item_activated(first_item)
        popup._on_item_activated(first_item)
        assert win.expert_mode is (not was_expert)

        # 7) Pre-terrain playtest gives actionable status message instead of failing silently.
        win.open_command_palette("Playtest: Walk")
        app.processEvents()
        assert popup.execute_selected() is False
        assert "Generate terrain" in win.statusBar().currentMessage()
    finally:
        win.close()

    # 8) With generated terrain (HeightField.sample_world) + custom texture overrides + 3D goto.
    base_state = new_project_state()
    custom_textures = TextureSettings(slots=TextureSlots(main_material="custom/alpine_test_blend"))
    terrain = generate_terrain(base_state, sampling=GridSampling(17, 17))
    state_with_terrain = replace(base_state, terrain_result=terrain, textures=custom_textures)
    win2 = MainWindow(ProjectController(state_with_terrain), settings=None)
    try:
        win2.show()
        app.processEvents()
        popup2 = win2.open_command_palette("alpine_test_blend")
        app.processEvents()
        assert popup2.isVisible()
        assert any(
            m.command.category == "material" and "alpine_test_blend" in m.command.subtitle
            for m in popup2.current_matches
        )

        popup2.search_edit.setText("View: 3D")
        app.processEvents()
        assert popup2.execute_selected() is True
        assert win2._viewport_3d is not None
        assert win2.map_stack.currentWidget() is win2._viewport_3d

        popup2 = win2.open_command_palette("512 -256")
        app.processEvents()
        assert popup2.current_matches[0].command.command_id == "goto:coord"
        assert popup2.execute_selected() is True
        assert win2._viewport_3d.camera.target_x == pytest.approx(512.0, abs=1.0)
        assert win2._viewport_3d.camera.target_y == pytest.approx(-256.0, abs=1.0)
    finally:
        win2.close()

    # 9) Implicit biome preset (Mountain Fortress) materials also surface without explicit overrides.
    mf_base = new_project_state()
    mf_state = replace(
        mf_base,
        terrain_settings=replace(mf_base.terrain_settings, style=TerrainStyle.MOUNTAIN_FORTRESS),
    )
    win3 = MainWindow(ProjectController(mf_state), settings=None)
    try:
        popup3 = win3.open_command_palette("alpine_snow")
        app.processEvents()
        assert popup3.isVisible()
        assert any(m.command.category == "material" for m in popup3.current_matches)
    finally:
        win3.close()


# ------------------------------------------------------------------ 3. Live Source-Accurate 3D Spotlights


def test_source_light_direction_top_k_selected_priority_zero_ghost_and_shader_integration(tmp_path: Path) -> None:
    # 3a) Exact Valve VRAD pitch override vs AngleVectors(angles) fallback
    dir_down, p_down, _y = resolve_source_light_direction((15.0, 45.0, 0.0), pitch_kv="-90")
    assert dir_down == pytest.approx((0.0, 0.0, -1.0), abs=1e-5)
    assert p_down == pytest.approx(-90.0)

    dir_north_45, p_n45, _ = resolve_source_light_direction((0.0, 90.0, 0.0), pitch_kv="-45")
    assert dir_north_45 == pytest.approx((0.0, math.cos(math.radians(45.0)), -math.sin(math.radians(45.0))), abs=1e-5)
    assert p_n45 == pytest.approx(-45.0)

    # Absent pitch KV -> Source AngleVectors(angles) where +90 pitches straight down
    dir_fallback, p_fb, _ = resolve_source_light_direction((90.0, 0.0, 0.0), pitch_kv=None)
    assert dir_fallback == pytest.approx((0.0, 0.0, -1.0), abs=1e-5)
    assert p_fb == pytest.approx(-90.0)

    # 3b) Shaders evaluate evalAccentLights in both COLOR_FRAG and VMF_MAT_FRAG
    assert "evalAccentLights(vWorldPos, n)" in COLOR_FRAG
    assert "evalAccentLights(vWorldPos, n)" in VMF_MAT_FRAG

    # 3c) Top-K=64 budget with 75 lights: distant selected light ALWAYS wins slot 0!
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "many_lights.vmf", extra_lights=75)
    be = load_vmf_scene(vmf_path)
    all_lights = extract_vmf_live_lights(be)
    assert len(all_lights) == 77  # 1 light_spot + 1 omni + 75 extra

    far_obj = max(
        (o for o in be.objects.active_objects() if o.classname == "light"),
        key=lambda o: o.origin[0] ** 2 + o.origin[1] ** 2,
    )
    lights_with_sel = extract_vmf_live_lights(be, selected_ids=(far_obj.object_id,))
    top64 = select_top_k_vmf_lights(lights_with_sel, focus_xyz=(0.0, 0.0, 0.0), max_lights=DEFAULT_MAX_LIVE_LIGHTS)
    assert len(top64) == 64
    assert top64[0].object_id == far_obj.object_id and top64[0].is_selected is True

    # AccentLights3DState mirrors priority-first Top-64 and encodes point light cos_outer=-2.0
    state_gl = AccentLights3DState()
    state_gl.set_live_lights(
        tuple(lt.to_static_accent_light() for lt in lights_with_sel),
        priority_ids=frozenset((far_obj.object_id,)),
    )
    budgeted = state_gl.select_budgeted_lights(focus_xyz=(0.0, 0.0, 0.0))
    assert len(budgeted) == 64 and budgeted[0].light_id == far_obj.object_id

    # Verify cone clamping & gizmo generation for selected spotlight
    spot_obj = next(o for o in be.objects.active_objects() if o.classname == "light_spot")
    parsed_spot = parse_vmf_light_entity(spot_obj, is_selected=True)
    assert parsed_spot is not None and parsed_spot.is_spot is True
    assert parsed_spot.outer_cone == pytest.approx(50.0) and parsed_spot.inner_cone == pytest.approx(30.0)
    gizmo = build_selected_vmf_light_gizmo_mesh((parsed_spot,))
    assert gizmo.vertex_count > 0

    # 3d) Zero ghost light: Quick-Hidden or overlay-deleted lights disappear immediately
    be.quick_hide(object_ids=(spot_obj.object_id,))
    assert spot_obj.object_id not in {lt.object_id for lt in extract_vmf_live_lights(be)}
    be.quick_unhide_all()
    assert spot_obj.object_id in {lt.object_id for lt in extract_vmf_live_lights(be)}

    be.delete_object(spot_obj.object_id)
    assert spot_obj.object_id not in {lt.object_id for lt in extract_vmf_live_lights(be)}


def test_live_light_preview_drag_updates_uniforms_without_vmf_mesh_or_bvh_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "light_preview_fastpath.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="et4_lit", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)

        spot = next(o for o in be.objects.active_objects() if o.classname == "light_spot")
        win._vmf_presenter.selection_presenter.on_object_selected(spot.object_id)
        bvh_before = be.surface.bvh

        # Spy on full VMF mesh rebuild & set_scene_backend during OverlayHistory.preview edits
        set_backend_calls = 0
        orig_set_backend = vp.set_scene_backend

        def _spy_set_backend(*args, **kwargs):
            nonlocal set_backend_calls
            set_backend_calls += 1
            return orig_set_backend(*args, **kwargs)

        monkeypatch.setattr(vp, "set_scene_backend", _spy_set_backend)

        # Simulate dragging pitch, cone & color sliders via OverlayHistory.preview (record_history=False)
        win._vmf_presenter.selection_presenter.on_entity_kv_changed(
            spot.object_id, {"pitch": "-30", "_cone": "70", "_light": "100 240 255 600"}, record_history=False
        )
        win._vmf_presenter.selection_presenter.on_entity_transform_changed(
            spot.object_id, (64.0, 32.0, 210.0), (0.0, 180.0, 0.0), False, record_history=False
        )

        # ZERO full scene_backend / mesh / BVH rebuilds during live preview!
        assert set_backend_calls == 0
        assert be.surface.bvh is bvh_before
        # Live GPU accent lights immediately reflect the edited color, origin, cone, and direction!
        updated_lt = next(lt for lt in vp.canvas._accent_lights.lights if lt.light_id == spot.object_id)
        assert updated_lt.color_rgb == (100, 240, 255)
        assert updated_lt.outer_cone == pytest.approx(70.0)
        assert (updated_lt.x, updated_lt.y, updated_lt.z) == pytest.approx((64.0, 32.0, 210.0))
        assert updated_lt.dir_xyz[0] < -0.5  # yaw=180 -> pointing -X
        assert updated_lt.dir_xyz[2] == pytest.approx(-0.5, abs=0.05)  # pitch=-30 -> sin(-30) = -0.5
        assert "vmf_light_gizmo" in vp.canvas._pending_colored
        assert vp.canvas._pending_colored["vmf_light_gizmo"].vertex_count > 0
    finally:
        win.close()


# ------------------------------------------------------------------ 4. Live Collision Ghost & Spawn-Here


def test_collision_ghost_separates_cutaway_quick_hide_raycast_from_physical_bvh_and_zero_vbo_rebuild(
    tmp_path: Path,
) -> None:
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "bunker_ghost.vmf")
    be = load_vmf_scene(vmf_path)

    # Identify pillar solid side IDs (side IDs 30..35 belong to pillar X=256..384, Y=-64..64, Z=0..256)
    pillar_side_ids = frozenset(range(30, 36))
    be.quick_hide(side_ids=pillar_side_ids)
    assert be.quick_hide_active

    # 4a) Target raycast WITH Z-Cutaway (cut_z=160) & Quick-Hide passes through roof AND hidden pillar to floor Z=0!
    bvh = be.surface.bvh
    target_hit = bvh.raycast(
        (320.0, 0.0, 600.0),
        (0.0, 0.0, -1.0),
        2048.0,
        max_z=160.0,
        skip_source_ids=be.effective_hidden_side_ids(),
    )
    assert target_hit is not None
    assert target_hit.z == pytest.approx(0.0, abs=1.0)

    # 4b) Physical hull evaluation at that EXACT target_hit (320, 0, 0) IGNORES Quick-Hide & Z-Cutaway -> BLOCKED!
    ev_blocked_pillar = evaluate_vmf_entity_placement_hull(
        be, "emp_info_player_imp", (target_hit.x, target_hit.y, target_hit.z)
    )
    assert ev_blocked_pillar.ok is False
    assert "Blocked" in ev_blocked_pillar.reason

    # Same for Playtest Spawn-Here (infantry AND tank) at hidden pillar -> BLOCKED!
    ev_pt_inf_blocked = evaluate_playtest_spawn_hull(be, (320.0, 0.0, 0.0), mode="walk")
    assert ev_pt_inf_blocked.ok is False
    ev_pt_tank_blocked = evaluate_playtest_spawn_hull(be, (320.0, 0.0, 0.0), mode="tank", vehicle_id="be_heavy")
    assert ev_pt_tank_blocked.ok is False

    # 4c) Unobstructed interior floor spot (0, 0, 0) under the roof -> CLEAR (GREEN)!
    ev_clear_spawn = evaluate_vmf_entity_placement_hull(be, "emp_info_player_imp", (0.0, 0.0, 0.0))
    assert ev_clear_spawn.ok is True
    assert "32×32×72" in ev_clear_spawn.reason

    # Playerclip volume at (-800, -800, 0) blocks player spawns
    ev_clip_blocked = evaluate_vmf_entity_placement_hull(be, "emp_info_player_imp", (-800.0, -800.0, 0.0))
    assert ev_clip_blocked.ok is False

    # Empires building & Commander checks work cleanly via empires_build_rules + BVH
    ev_bldg_open = evaluate_vmf_entity_placement_hull(be, "emp_building_imp_barracks", (1024.0, 1024.0, 0.0))
    assert ev_bldg_open.subject_kind == "building"
    assert ev_bldg_open.ok is True
    ev_bldg_pillar = evaluate_vmf_entity_placement_hull(be, "emp_building_imp_barracks", (320.0, 0.0, 0.0))
    assert ev_bldg_pillar.ok is False
    ev_comm_open = evaluate_vmf_entity_placement_hull(be, "emp_imp_commander", (1024.0, -1024.0, 0.0))
    assert ev_comm_open.subject_kind == "commander" and ev_comm_open.ok is True

    # 4d) Zero VBO allocations across 50 consecutive hover updates!
    renderer = CollisionGhostRenderer3D()
    for step in range(50):
        ev = evaluate_vmf_entity_placement_hull(be, "emp_info_player_imp", (float(step * 4), 0.0, 0.0))
        renderer.set_evaluation(ev, cursor_pos=QPointF(100.0 + step, 100.0))
    assert renderer.vbo_upload_count == 0
    assert renderer.evaluation is not None and renderer.evaluation.ok is True


def test_context_menu_and_spawn_here_support_infantry_and_all_14_empires_vehicles(tmp_path: Path) -> None:
    _app()
    assert len(EMPIRES_VEHICLES) == 14
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "spawn_here_bunker.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="et4_spn", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)

        # Quick-Hide the solid pillar at (320, 0, 0)
        be.quick_hide(side_ids=frozenset(range(30, 36)))

        # Context menu on empty ground exposes Spawn & Test Here + Drive Vehicle Here submenu with ALL 14 vehicles
        menu = win._studio_tabs.context_menu_controller.build_menu_for_context(
            world_xyz=(1024.0, 1024.0, 0.0), is_3d=True
        )
        top_keys = [a.data() for a in menu.actions() if a.data()]
        assert "spawn_test_here" in top_keys
        veh_submenu = next((a.menu() for a in menu.actions() if a.menu() is not None and a.menu().objectName() == "studioDriveVehicleHereMenu"), None)
        assert veh_submenu is not None
        veh_ids = [
            str(a.data()).removeprefix("drive_vehicle:")
            for a in veh_submenu.actions()
            if a.data() and str(a.data()).startswith("drive_vehicle:")
        ]
        assert veh_ids == [v.vehicle_id for v in EMPIRES_VEHICLES]
        assert len(veh_ids) == 14

        # Spawn-Here refuses to spawn inside the Quick-Hidden physical pillar at (320, 0, 0)!
        ok_blocked, msg_blocked, ev_blocked = spawn_playtest_here_3d(
            vp, PlaytestMode.WALK, world_xyz=(320.0, 0.0, 0.0)
        )
        assert ok_blocked is False
        assert "Blocked" in msg_blocked
        assert ev_blocked is not None and ev_blocked.ok is False
        assert vp.playtest_mode is PlaytestMode.EDITOR

        # Spawn-Here succeeds at clear open floor (1024, 1024, 0) for infantry
        ok_inf, _msg_inf, _ = spawn_playtest_here_3d(vp, PlaytestMode.WALK, world_xyz=(1024.0, 1024.0, 0.0))
        assert ok_inf is True
        assert vp.playtest_mode is PlaytestMode.WALK
        assert vp._playtest.state.x == pytest.approx(1024.0, abs=8.0)
        assert vp._playtest.state.y == pytest.approx(1024.0, abs=8.0)

        # Spawn-Here succeeds for BE & NF vehicles (e.g. NF Heavy Tank) at open floor
        ok_tank, _msg_tank, _ = spawn_playtest_here_3d(
            vp, PlaytestMode.TANK, world_xyz=(1024.0, -1024.0, 0.0), vehicle_id="nf_heavy"
        )
        assert ok_tank is True
        assert vp.playtest_mode is PlaytestMode.TANK
        assert vp._playtest.vehicle_id == "nf_heavy"
        assert vp._playtest.state.x == pytest.approx(1024.0, abs=16.0)
        assert vp._playtest.state.y == pytest.approx(-1024.0, abs=16.0)

        # Exit playtest cleanly
        spawn_playtest_here_3d(vp, PlaytestMode.EDITOR)
        assert vp.playtest_mode is PlaytestMode.EDITOR

        # Hovering in VMF PROP tool with Z-Cutaway active produces zero VBO rebuilds
        vp.set_z_cutaway_state(ZCutawayState(enabled=True, cut_z_hu=160.0, min_z_hu=-64.0, max_z_hu=304.0))
        vp.set_tool(EditorTool.PROP, emit=False)
        update_vmf_collision_ghost_3d(vp.canvas, QPointF(vp.canvas.width() * 0.5, vp.canvas.height() * 0.5))
        assert vp.canvas._collision_ghost_3d.vbo_upload_count == 0
    finally:
        win.close()


# ------------------------------------------------------------------ 5. Stage 4 Hardening Edge Cases (0a/0b/0c)


def test_bookmark_shortcuts_enforce_exact_modifiers_input_focus_and_playtest_guards(tmp_path: Path) -> None:
    _app()
    # 0a-1) Pure modifier matcher rejects Ctrl+Alt / AltGr / Shift / Meta / NoModifier
    assert is_exact_bookmark_modifier(Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ControlModifier) is True
    assert is_exact_bookmark_modifier(Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.AltModifier) is True
    assert is_exact_bookmark_modifier(
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
        Qt.KeyboardModifier.ControlModifier,
    ) is False
    assert is_exact_bookmark_modifier(
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
        Qt.KeyboardModifier.AltModifier,
    ) is False
    assert is_exact_bookmark_modifier(
        Qt.KeyboardModifier.GroupSwitchModifier,
        Qt.KeyboardModifier.AltModifier,
    ) is False
    assert is_exact_bookmark_modifier(
        Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.GroupSwitchModifier,
        Qt.KeyboardModifier.AltModifier,
    ) is False
    assert is_exact_bookmark_modifier(
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        Qt.KeyboardModifier.ControlModifier,
    ) is False

    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "bm_guards.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="et4_bm", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        win.show()
        QApplication.processEvents()
        ctrl = win.command_palette_controller

        # Ctrl+Alt / AltGr MUST NEVER save or jump bookmarks
        vp.camera.set_target(100.0, 200.0, 50.0)
        assert ctrl._on_save_bookmark_shortcut(
            7, modifiers=Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
        ) is False
        assert ctrl._on_save_bookmark_shortcut(7, modifiers=Qt.KeyboardModifier.GroupSwitchModifier) is False
        assert ctrl.service.bookmarks.get_slot(7, is_vmf_mode=True, vmf_backend=win.scene_controller.vmf_backend) is None

        # Pure Ctrl+7 saves cleanly
        assert ctrl._on_save_bookmark_shortcut(7, modifiers=Qt.KeyboardModifier.ControlModifier) is True
        assert ctrl.service.bookmarks.get_slot(7, is_vmf_mode=True, vmf_backend=win.scene_controller.vmf_backend) is not None

        # Move away, verify pure Alt+7 jumps AND marks 3D canvas frame dirty immediately
        vp.camera.set_target(900.0, 900.0, 300.0)
        vp.canvas._frame_dirty = False
        assert ctrl._on_goto_bookmark_shortcut(
            7, modifiers=Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
        ) is False
        assert vp.camera.target_x == pytest.approx(900.0, abs=1.0)
        assert ctrl._on_goto_bookmark_shortcut(7, modifiers=Qt.KeyboardModifier.AltModifier) is True
        assert vp.camera.target_x == pytest.approx(100.0, abs=1.0)
        assert vp.canvas._frame_dirty is True

        # Text input focus (QLineEdit & editable QComboBox) blocks both Ctrl+1..9 and Alt+1..9
        line_edit = QLineEdit(win)
        line_edit.show()
        line_edit.setFocus()
        QApplication.processEvents()
        assert ctrl._on_save_bookmark_shortcut(8, modifiers=Qt.KeyboardModifier.ControlModifier) is False
        assert ctrl._on_goto_bookmark_shortcut(7, modifiers=Qt.KeyboardModifier.AltModifier) is False

        edit_combo = QComboBox(win)
        edit_combo.setEditable(True)
        edit_combo.show()
        edit_combo.setFocus()
        QApplication.processEvents()
        assert ctrl._on_save_bookmark_shortcut(8, modifiers=Qt.KeyboardModifier.ControlModifier) is False
        line_edit.hide()
        edit_combo.hide()
        vp.canvas.setFocus()
        QApplication.processEvents()

        # Active F5 / Vehicle Playtest strictly blocks both save and jump bookmark shortcuts
        ok_pt, _msg, _ = spawn_playtest_here_3d(vp, PlaytestMode.TANK, world_xyz=(1024.0, 1024.0, 0.0), vehicle_id="be_heavy")
        assert ok_pt is True
        assert ctrl._on_save_bookmark_shortcut(9, modifiers=Qt.KeyboardModifier.ControlModifier) is False
        assert ctrl._on_goto_bookmark_shortcut(7, modifiers=Qt.KeyboardModifier.AltModifier) is False
        spawn_playtest_here_3d(vp, PlaytestMode.EDITOR)
    finally:
        win.close()


def test_elongated_vehicle_yaw_rotation_obb_and_slope_clearance_consistency(tmp_path: Path) -> None:
    _app()
    # 0b-1) Playtest/Camera compass yaw (0=+Y, 90=+X) converts 1:1 to Source/ghost yaw (0=+X, 90=+Y)
    assert playtest_yaw_to_source_yaw(0.0) == pytest.approx(90.0)
    assert playtest_yaw_to_source_yaw(90.0) == pytest.approx(0.0)
    assert playtest_yaw_to_source_yaw(45.0) == pytest.approx(45.0)

    # 0b-2) Elongated vehicle (BE APC: half_length=165, half_width=74) beside a solid wall at X=+120..+180
    # and an off-axis corner pillar at (130, -130) (outside rotated 45° OBB, inside axis-aligned AABB!)
    floor = _box_solid(1, 10, -2048, -2048, -64, 2048, 2048, 0)
    east_wall = _box_solid(2, 20, 120, -200, 0, 180, 200, 160)
    corner_pillar = _box_solid(3, 30, 120, -150, 0, 150, -120, 160)
    # Build two separate VMFs: one with east_wall, one with diagonal corner_pillar only
    wall_vmf = tmp_path / "veh_yaw_wall.vmf"
    wall_vmf.write_text(
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n{floor}{east_wall}}}\n',
        encoding="utf-8",
    )
    be_wall = load_vmf_scene(wall_vmf)
    # Facing +X (source_yaw=0° -> length 165 along X): hits wall at X=120 -> BLOCKED
    ev_nose_hit = evaluate_playtest_spawn_hull(be_wall, (0.0, 0.0, 0.0), mode="tank", vehicle_id="be_apc", yaw_degrees=0.0)
    assert ev_nose_hit.ok is False
    # Facing +Y (source_yaw=90° -> width 74 along X): clears wall at X=120 -> CLEAR
    ev_parallel_clear = evaluate_playtest_spawn_hull(be_wall, (0.0, 0.0, 0.0), mode="tank", vehicle_id="be_apc", yaw_degrees=90.0)
    assert ev_parallel_clear.ok is True

    # Corner pillar at (120..150, -150..-120): at source_yaw=45° vehicle points (+0.707, +0.707);
    # pillar sits at perpendicular distance ~190 HU > half_width 74 HU -> exact OBB is CLEAR!
    diag_vmf = tmp_path / "veh_yaw_diag.vmf"
    diag_vmf.write_text(
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n{floor}{corner_pillar}}}\n',
        encoding="utf-8",
    )
    be_diag = load_vmf_scene(diag_vmf)
    ev_diag_clear = evaluate_playtest_spawn_hull(be_diag, (0.0, 0.0, 0.0), mode="tank", vehicle_id="be_apc", yaw_degrees=45.0)
    assert ev_diag_clear.ok is True

    # Verify playtest_spawn_3d honors camera.yaw_deg consistently (camera.yaw=0° -> facing +Y -> CLEAR beside X=120 wall;
    # camera.yaw=90° -> facing +X -> BLOCKED by X=120 wall!)
    win = MainWindow(ProjectController(ProjectState(map_name="et4_yaw", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(wall_vmf, use_disk_cache=False)
        win.wait_for_pending_io()
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)

        vp.canvas.camera.yaw_deg = 90.0  # Facing +X into east_wall at X=120
        ok_into_wall, _m1, ev_into_wall = spawn_playtest_here_3d(vp, PlaytestMode.TANK, world_xyz=(0.0, 0.0, 0.0), vehicle_id="be_apc")
        assert ok_into_wall is False and ev_into_wall is not None and ev_into_wall.yaw_degrees == pytest.approx(0.0)

        vp.canvas.camera.yaw_deg = 0.0  # Facing +Y parallel to east_wall
        ok_parallel, _m2, ev_par = spawn_playtest_here_3d(vp, PlaytestMode.TANK, world_xyz=(0.0, 0.0, 0.0), vehicle_id="be_apc")
        assert ok_parallel is True and ev_par is not None and ev_par.yaw_degrees == pytest.approx(90.0)
        spawn_playtest_here_3d(vp, PlaytestMode.EDITOR)
    finally:
        win.close()

    # 0b-3) Sloped terrain clearance: NF Heavy (half_length=200 HU) on a drivable 20° ramp vs 45° cliff
    class _SlopeStubBackend:
        def __init__(self, slope_deg: float) -> None:
            slope = math.tan(math.radians(slope_deg))
            # Build a thin 32-HU sloped floor slab (top + underside) spanning [-1024..1024]^2
            verts = np.array(
                [
                    [-1024.0, -1024.0, -1024.0 * slope],
                    [1024.0, -1024.0, 1024.0 * slope],
                    [1024.0, 1024.0, 1024.0 * slope],
                    [-1024.0, 1024.0, -1024.0 * slope],
                    # Underside 32 HU below top
                    [-1024.0, -1024.0, -1024.0 * slope - 32.0],
                    [1024.0, -1024.0, 1024.0 * slope - 32.0],
                    [1024.0, 1024.0, 1024.0 * slope - 32.0],
                    [-1024.0, 1024.0, -1024.0 * slope - 32.0],
                ],
                dtype=np.float32,
            )
            tris = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]], dtype=np.int32)
            kinds = np.full((4,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8)
            source_ids = np.arange(1, 5, dtype=np.int32)
            mesh = TriangleMeshData(verts, tris, kinds, source_ids)
            bvh = TriangleBVH(mesh)
            bounds = SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, -2048.0, 2048.0)
            hf = bvh.derive_primary_heightfield(bounds, grid_width=17, grid_height=17)
            self.surface = MeshSurfaceQuery(bvh, bounds, hf)

        def inspection_volumes(self):
            return ()

    ev_ramp_20 = evaluate_playtest_spawn_hull(
        _SlopeStubBackend(20.0), (0.0, 0.0, 0.0), mode="tank", vehicle_id="nf_heavy", yaw_degrees=0.0
    )
    assert ev_ramp_20.ok is True, f"20° drivable ramp must be clear, got: {ev_ramp_20.reason}"

    ev_cliff_45 = evaluate_playtest_spawn_hull(
        _SlopeStubBackend(45.0), (0.0, 0.0, 0.0), mode="tank", vehicle_id="nf_heavy", yaw_degrees=0.0
    )
    assert ev_cliff_45.ok is False and "steep" in ev_cliff_45.reason.lower()

    # Procedural HeightField parity: 18° slope CLEAR, 45° cliff BLOCKED
    xs = np.linspace(-2048.0, 2048.0, 65)
    xx, _yy = np.meshgrid(xs, xs)
    hf_20 = HeightField(xx * math.tan(math.radians(18.0)), world_width_hu=4096.0, world_height_hu=4096.0)
    hf_45 = HeightField(xx * math.tan(math.radians(45.0)), world_width_hu=4096.0, world_height_hu=4096.0)
    assert evaluate_playtest_spawn_hull(hf_20, (0.0, 0.0, 0.0), mode="tank", vehicle_id="nf_command", yaw_degrees=0.0).ok is True
    assert evaluate_playtest_spawn_hull(hf_45, (0.0, 0.0, 0.0), mode="tank", vehicle_id="nf_command", yaw_degrees=0.0).ok is False


def test_light_only_undo_redo_fast_path_updates_gpu_uniforms_immediately_without_mesh_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    vmf_path = _write_etappe4_bunker_vmf(tmp_path / "light_undo_fastpath.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="et4_und", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        vp = win._ensure_viewport_3d()
        win.map_editor.set_view_mode(VIEW_3D, user=True)

        spot = next(o for o in be.objects.active_objects() if o.classname == "light_spot")
        spawn = next(o for o in be.objects.active_objects() if o.classname == "emp_info_player_imp")
        win._vmf_presenter.selection_presenter.on_object_selected(spot.object_id)

        # Spy on vp.set_scene_backend (which triggers mesh/prop rebuild)
        set_backend_calls = 0
        orig_set_backend = vp.set_scene_backend

        def _spy_set_backend(*args, **kwargs):
            nonlocal set_backend_calls
            set_backend_calls += 1
            return orig_set_backend(*args, **kwargs)

        monkeypatch.setattr(vp, "set_scene_backend", _spy_set_backend)
        bvh_before = be.surface.bvh

        # Commit a light KV edit (_light + _cone) -> light-only fast-path, ZERO set_scene_backend!
        vp.canvas._frame_dirty = False
        win._vmf_presenter.selection_presenter.on_entity_kv_changed(
            spot.object_id, {"_light": "40 255 120 700", "_cone": "75"}, record_history=True
        )
        assert set_backend_calls == 0
        assert vp.canvas._frame_dirty is True
        lt_edited = next(lt for lt in vp.canvas._accent_lights.lights if lt.light_id == spot.object_id)
        assert lt_edited.color_rgb == (40, 255, 120) and lt_edited.outer_cone == pytest.approx(75.0)

        # Ctrl+Z (Undo) -> immediately restores original GPU light uniforms + marks frame dirty with ZERO mesh rebuild!
        vp.canvas._frame_dirty = False
        win._undo()
        assert set_backend_calls == 0
        assert be.surface.bvh is bvh_before
        assert vp.canvas._frame_dirty is True
        lt_undone = next(lt for lt in vp.canvas._accent_lights.lights if lt.light_id == spot.object_id)
        assert lt_undone.color_rgb == (255, 180, 90) and lt_undone.outer_cone == pytest.approx(50.0)

        # Ctrl+Y (Redo) -> immediately re-applies edited GPU light uniforms + marks frame dirty with ZERO mesh rebuild!
        vp.canvas._frame_dirty = False
        win._redo()
        assert set_backend_calls == 0
        assert vp.canvas._frame_dirty is True
        lt_redone = next(lt for lt in vp.canvas._accent_lights.lights if lt.light_id == spot.object_id)
        assert lt_redone.color_rgb == (40, 255, 120) and lt_redone.outer_cone == pytest.approx(75.0)

        # Non-light entity edit + Undo MUST NOT trigger light-only fast-path (must call full set_scene_backend)
        before_non_light = be.overlay
        win._vmf_presenter.selection_presenter.on_entity_transform_changed(
            spawn.object_id, (-64.0, 32.0, 8.0), (0.0, 45.0, 0.0), False, record_history=True
        )
        assert is_light_only_overlay_diff(be, before_non_light, be.overlay) is False
        assert set_backend_calls >= 1
    finally:
        win.close()
