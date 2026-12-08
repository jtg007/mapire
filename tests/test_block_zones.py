"""Domain, VMF export, playtest collision, and UI tests for flat Block Zones (procedural & loaded VMF maps)."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from srctools import VMF, Vec
from srctools.keyvalues import Keyvalues

from core import (
    AddWalkabilityBrushStrokes,
    CLIP_MATERIAL_ALL,
    CLIP_MATERIAL_PLAYER,
    GridSampling,
    Point2D,
    TerrainStyle,
    WalkabilityBrushStroke,
    WalkabilityMode,
    deserialize_project,
    generate_terrain,
    load_project,
    procedural_clip_boxes,
    serialize_project,
)
from core.playtest_sim import PlaytestWorld
from core.scene import (
    VMF_WAVE2_CAPABILITIES,
    VmfOverlaySceneBackend,
    default_sidecar_path,
    load_overlay_sidecar,
    save_overlay_sidecar,
)
from source.empires_starter import build_empires_starter_document
from source.vmf_scene import (
    VISGROUP_MAPIRE_BLOCK_ZONES,
    export_vmf_with_overlay,
    load_vmf_scene,
)
from tests.test_canyon_shaping import EXAMPLE


def _write_pure_brush_city_vmf(path: Path) -> Path:
    """Create a pure-brush city map VMF (ZERO displacements) with a street and two buildings.

    - Street floor slab: X,Y in [-2048, 2048], Z in [-64, 0]
    - Hollow building A: open interior Z in [0, 352], roof slab X,Y in [-512, 512], Z in [352, 384]
    - Solid building B:  X in [1024, 1536], Y in [-256, 256], Z in [0, 640]
    """
    vmf = VMF()
    street = vmf.make_prism(Vec(-2048, -2048, -64), Vec(2048, 2048, 0), mat="CONCRETE/CONCRETEFLOOR001A")
    vmf.add_brush(street.solid)
    roof_a = vmf.make_prism(Vec(-512, -512, 352), Vec(512, 512, 384), mat="CONCRETE/CONCRETEFLOOR001A")
    vmf.add_brush(roof_a.solid)
    bldg_b = vmf.make_prism(Vec(1024, -256, 0), Vec(1536, 256, 640), mat="BRICK/BRICKWALL001A")
    vmf.add_brush(bldg_b.solid)
    vmf.create_ent(classname="info_player_start", origin="0 -1024 16", angles="0 90 0")
    path.write_text(vmf.export(inc_version=False), encoding="utf-8")
    return path


def test_procedural_block_zone_stays_flat_and_exports_toolsclip() -> None:
    """Painting a procedural Block Zone (default raise_terrain=False) creates 0 HU lift and exports tools/toolsclip."""
    base = load_project(EXAMPLE)
    state_off = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(
            base.terrain_settings,
            style=TerrainStyle.CANYON,
            walkability_mode=WalkabilityMode.OFF,
            walkability_brush_strokes=(),
            walkability_overrides=(),
        ),
    )
    sampling = GridSampling(65, 49)
    t_base = generate_terrain(state_off, sampling=sampling)

    stroke = WalkabilityBrushStroke(
        blocked=True,
        points=(Point2D(-1024.0, 0.0), Point2D(1024.0, 0.0)),
        radius_hu=768.0,
    )
    assert stroke.raise_terrain is False
    state_blocked = AddWalkabilityBrushStrokes((stroke,)).apply(state_off)
    t_blocked = generate_terrain(state_blocked, sampling=sampling)

    # 1) ZERO terrain elevation change!
    assert np.array_equal(t_blocked.heightfield.values, t_base.heightfield.values)

    # 2) Still flagged as an unwalkable brush zone for 2D/3D overlay & rush-timing analysis.
    assert t_blocked.walkability is not None
    assert len(t_blocked.walkability.unwalkable_zones) >= 1
    assert all(z.source == "brush" for z in t_blocked.walkability.unwalkable_zones)
    assert all(not z.elevated and z.raised_vertices == 0 and z.max_raise_hu == 0.0 for z in t_blocked.walkability.unwalkable_zones)

    # 3) Procedural clip boxes & VMF export contain merged tools/toolsclip brushes in Block-Zones visgroup.
    boxes = procedural_clip_boxes(
        t_blocked.heightfield,
        state_blocked.terrain_settings.walkability_brush_strokes,
        water_level_hu=t_blocked.water_level_hu,
    )
    assert 1 <= len(boxes) <= 64
    starter = build_empires_starter_document(
        replace(state_blocked, terrain_result=t_blocked),
        t_blocked,
        include_world_hull=True,
    )
    assert starter.success and starter.document is not None
    doc = starter.document
    block_vg = next((vg for vg in doc.visgroups if vg.name == "Block-Zones"), None)
    assert block_vg is not None
    clip_solids = [
        s
        for s in doc.world.solids
        if s.visgroup_id == block_vg.id and all(side.material == CLIP_MATERIAL_ALL for side in s.sides)
    ]
    assert len(clip_solids) == len(boxes)

    # 4) Unblock - stroke cleanly removes both red zone and exported clip brushes.
    unblock = WalkabilityBrushStroke(
        blocked=False,
        points=(Point2D(-1024.0, 0.0), Point2D(1024.0, 0.0)),
        radius_hu=1024.0,
    )
    state_unblocked = AddWalkabilityBrushStrokes((unblock,)).apply(state_blocked)
    t_unblocked = generate_terrain(state_unblocked, sampling=sampling)
    assert t_unblocked.walkability is not None
    assert len(t_unblocked.walkability.unwalkable_zones) == 0
    boxes_after = procedural_clip_boxes(
        t_unblocked.heightfield,
        state_unblocked.terrain_settings.walkability_brush_strokes,
        water_level_hu=t_unblocked.water_level_hu,
    )
    assert boxes_after == ()

    # 5) Serialization preserves raise_terrain=False (default) and raise_terrain=True.
    raised_stroke = WalkabilityBrushStroke(
        blocked=True,
        points=(Point2D(2000.0, 1000.0),),
        radius_hu=512.0,
        raise_terrain=True,
    )
    state_mixed = AddWalkabilityBrushStrokes((raised_stroke,)).apply(state_blocked)
    rt = deserialize_project(serialize_project(state_mixed))
    assert rt.terrain_settings.walkability_brush_strokes == (stroke, raised_stroke)
    assert rt.terrain_settings.walkability_brush_strokes[0].raise_terrain is False
    assert rt.terrain_settings.walkability_brush_strokes[1].raise_terrain is True


def test_playtest_world_clip_boxes_are_z_aware() -> None:
    """Roof clip boxes block players/tanks on the roof while keeping interiors underneath walkable."""
    # Roof clip box over [-512, 512] x [-512, 512], Z in [368, 1536]
    roof_clip = (-512.0, -512.0, 368.0, 512.0, 512.0, 1536.0)
    world = PlaytestWorld(
        sample_z=lambda _x, _y: 0.0,
        bounds_xy=(-2048.0, 2048.0, -2048.0, 2048.0),
        clip_boxes=(roof_clip,),
    )

    # Ground-floor player (z=0, height=72): completely below z=368 -> walks straight through center!
    gx, gy = world.resolve_obstacles_xy(0.0, 0.0, 18.0, z=0.0, agent_height_hu=72.0)
    assert (gx, gy) == pytest.approx((0.0, 0.0))

    # Player on the roof (z=384, height=72): overlaps [368, 1536] -> pushed outside [-512, 512]!
    rx, ry = world.resolve_obstacles_xy(-480.0, 0.0, 18.0, z=384.0, agent_height_hu=72.0)
    assert rx <= -512.0 - 18.0 + 1e-3

    # Full-height clip box blocks ground floor too!
    full_clip = (1024.0, -256.0, -64.0, 1536.0, 256.0, 1536.0)
    world_full = PlaytestWorld(
        sample_z=lambda _x, _y: 0.0,
        bounds_xy=(-2048.0, 2048.0, -2048.0, 2048.0),
        clip_boxes=(full_clip,),
    )
    fx, _fy = world_full.resolve_obstacles_xy(1060.0, 0.0, 18.0, z=0.0, agent_height_hu=72.0)
    assert fx <= 1024.0 - 18.0 + 1e-3


def test_city_map_vmf_block_zones_roof_full_height_sidecar_and_export(tmp_path: Path) -> None:
    """Pure-brush city map supports Roof->Sky & Full Height clip boxes, sidecar roundtrip, undo/erase, and VMF export."""
    vmf_path = _write_pure_brush_city_vmf(tmp_path / "emp_city_test.vmf")
    orig_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()

    loaded = load_vmf_scene(vmf_path)
    backend = VmfOverlaySceneBackend(loaded.base_data, capabilities=VMF_WAVE2_CAPABILITIES)
    assert backend.displacement_engine.patch_count == 0
    assert backend.overlay.block_volumes() == ()

    # 1) 3D Roof -> Sky block box on hollow building A (roof Z = 384)
    roof_vol = backend.add_block_volume_box(-480.0, -480.0, 480.0, 480.0, ref_z=384.0, full_height=False)
    assert roof_vol.material == CLIP_MATERIAL_ALL
    assert roof_vol.bounds_min[2] == pytest.approx(368.0)  # 384 - 16 HU embed -> leaves Z=0..352 interior open!
    assert roof_vol.bounds_max[2] >= 896.0

    # 2) 2D auto-sampled Roof -> Sky box overhanging one corner onto the street still anchors on roof Z=384!
    roof_2d = backend.add_block_volume_box(-560.0, -400.0, 400.0, 400.0, ref_z=None, full_height=False)
    assert roof_2d.bounds_min[2] == pytest.approx(368.0)

    # Erase the 2D duplicate via click erase (Unblock -) without touching roof_vol (starts at x=-480)
    removed = backend.remove_block_volumes_at(-530.0, 0.0, radius_hu=16.0, z=384.0)
    assert removed == 1
    assert [v.volume_id for v in backend.overlay.block_volumes()] == [roof_vol.volume_id]

    # 3) Full Height block box over building B (floor to ceiling)
    full_vol = backend.add_block_volume_box(
        1024.0, -256.0, 1536.0, 256.0, full_height=True, material=CLIP_MATERIAL_PLAYER
    )
    assert full_vol.material == CLIP_MATERIAL_PLAYER
    assert full_vol.bounds_min[2] <= -64.0
    assert full_vol.bounds_max[2] >= 896.0
    assert len(backend.overlay.block_volumes()) == 2

    # Inspection volumes immediately expose both overlay clip boxes for 3D + Playtest
    insp_ids = {v.volume_id for v in backend.inspection_volumes()}
    assert roof_vol.volume_id in insp_ids and full_vol.volume_id in insp_ids

    # 4) Undo & Redo work cleanly
    assert backend.undo()
    assert len(backend.overlay.block_volumes()) == 1
    assert backend.redo()
    assert len(backend.overlay.block_volumes()) == 2

    # 5) Sidecar *.mapire.json roundtrip preserves helper_volumes intact
    sidecar_path = default_sidecar_path(vmf_path)
    save_overlay_sidecar(backend.overlay, sidecar_path)
    reloaded_overlay = load_overlay_sidecar(sidecar_path)
    assert reloaded_overlay.block_volumes() == backend.overlay.block_volumes()

    # 6) Lossless VMF export writes tools/toolsclip & tools/toolsplayerclip brushes in mapire_block_zones visgroup
    out_vmf = tmp_path / "emp_city_test_mapire.vmf"
    report = export_vmf_with_overlay(vmf_path, reloaded_overlay, output_vmf_path=out_vmf)
    assert report.block_volumes_added_count == 2
    assert VISGROUP_MAPIRE_BLOCK_ZONES in report.visgroups_written
    # Source VMF untouched!
    assert hashlib.sha256(vmf_path.read_bytes()).hexdigest() == orig_sha

    parsed = VMF.parse(Keyvalues.parse(out_vmf.read_text(encoding="utf-8")))
    block_vg = next((vg for vg in parsed.vis_tree if vg.name == VISGROUP_MAPIRE_BLOCK_ZONES), None)
    assert block_vg is not None
    exported_clips = [s for s in parsed.brushes if block_vg.id in s.visgroup_ids]
    assert len(exported_clips) == 2
    mats = {s.sides[0].mat.lower() for s in exported_clips}
    assert mats == {CLIP_MATERIAL_ALL, CLIP_MATERIAL_PLAYER}
    bboxes = sorted(
        (
            (round(mn.x), round(mn.y), round(mn.z)),
            (round(mx.x), round(mx.y), round(mx.z)),
        )
        for mn, mx in (s.get_bbox() for s in exported_clips)
    )
    assert bboxes[0][0] == (-480, -480, 368)
    assert bboxes[1][0][0] == 1024 and bboxes[1][1][0] == 1536

    # Reloading the exported VMF into Mapire also detects both clip brushes as inspection volumes!
    reloaded_scene = load_vmf_scene(out_vmf)
    reloaded_clip_cats = sorted(
        v.category for v in reloaded_scene.inspection_volumes() if v.category in ("clip", "playerclip")
    )
    assert reloaded_clip_cats == ["clip", "playerclip"]

    # 7) Reset clears all block volumes as 1 undoable step
    cleared = backend.clear_block_volumes()
    assert cleared == 2 and backend.overlay.block_volumes() == ()
    assert backend.undo() and len(backend.overlay.block_volumes()) == 2


def test_city_map_block_zones_ui_2d_and_3d_workflow(tmp_path: Path) -> None:
    """MainWindow enables Block Zones on pure-brush city VMFs in both 2D and 3D with Roof->Sky / Full Height."""
    from PySide6.QtWidgets import QApplication
    from core import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    assert app is not None

    vmf_path = _write_pure_brush_city_vmf(tmp_path / "emp_city_ui.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="city_ui", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        # Load pure-brush city VMF (zero displacements)
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        assert be.displacement_engine.patch_count == 0

        # Block Zones MUST be enabled on pure-brush city maps!
        assert win.tool_rail.button_for_tool(EditorTool.WALKABILITY_ZONE).isEnabled()
        win.tool_rail.tool_selected.emit(EditorTool.WALKABILITY_ZONE)

        bar2d = win.map_editor.tool_options_bar
        assert not bar2d.walkability_container.isHidden()
        assert not bar2d.walkability_full_height_button.isHidden()
        assert bar2d.walkability_auto_button.isHidden()
        assert bar2d.walkability_vmf_full_height is False

        # 1) Draw a Roof -> Sky box from 2D editor signal
        win.map_editor.vmf_block_zone_box_requested.emit(-400.0, -400.0, 400.0, 400.0, None, False)
        assert len(be.overlay.block_volumes()) == 1
        assert be.overlay.block_volumes()[0].bounds_min[2] == pytest.approx(368.0)
        assert bar2d.clear_walkability_button.isEnabled()

        # 2) Switch to 3D viewport like a user clicking the 3D view toggle
        from ui.map_overlay import VIEW_3D

        win.map_editor.set_view_mode(VIEW_3D, user=True)
        vp = win._ensure_viewport_3d()
        assert not vp.tool_options_bar.walkability_full_height_button.isHidden()
        # Mapire block volumes render in 3D even with zero base inspection layers checked!
        vol_mesh = vp.canvas._scene_volumes_to_colored(be, frozenset())
        assert vol_mesh.vertex_count > 0

        # PlaytestWorld built from the live city VMF blocks roof Z=384 while leaving interior Z=0 open
        pt_world = vp._build_playtest_world()
        assert pt_world is not None
        assert len(pt_world.clip_boxes) >= 1
        assert pt_world.resolve_obstacles_xy(0.0, 0.0, 18.0, z=0.0, agent_height_hu=72.0) == pytest.approx((0.0, 0.0))
        rx, _ry = pt_world.resolve_obstacles_xy(-380.0, 0.0, 18.0, z=384.0, agent_height_hu=72.0)
        assert rx <= -400.0 - 18.0 + 1e-3

        # 3) Draw a Full Height box from 3D viewport signal
        vp.vmf_block_zone_box_requested.emit(1024.0, -256.0, 1536.0, 256.0, 640.0, True)
        assert len(be.overlay.block_volumes()) == 2
        assert be.overlay.block_volumes()[1].bounds_min[2] <= -64.0

        # 4) Erase the roof box with Unblock - and verify Reset + Undo
        vp.vmf_block_zone_erase_requested.emit(0.0, 0.0, 128.0, 384.0)
        assert len(be.overlay.block_volumes()) == 1
        vp.vmf_clear_block_zones_requested.emit()
        assert len(be.overlay.block_volumes()) == 0
        assert not bar2d.clear_walkability_button.isEnabled()

        # Undo restores the remaining block box cleanly
        win._undo()
        assert len(be.overlay.block_volumes()) == 1
    finally:
        win.close()
