"""Domain tests for undoable Carve Cliff Pocket (``SculptKind.POCKET``) on procedural terrain."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    GridSampling,
    MprefabDefinition,
    ProjectState,
    Resource,
    SculptKind,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    deserialize_project,
    generate_terrain,
    serialize_project,
)


def _highlands_state(*, width_hu: float = 16384.0, height_hu: float = 16384.0, seed: int = 55) -> ProjectState:
    return ProjectState(
        map_name="emp_pocket_test",
        seed=seed,
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        be_base=Base(Faction.BE, -width_hu * 0.34, 0.0, radius_hu=1600.0),
        nf_base=Base(Faction.NF, width_hu * 0.34, 0.0, radius_hu=1600.0),
        resources=(
            Resource("res_be_1", -width_hu * 0.22, height_hu * 0.18, radius_hu=512.0),
            Resource("res_nf_1", width_hu * 0.22, -height_hu * 0.18, radius_hu=512.0),
        ),
        symmetry_mode=SymmetryMode.POINT_180,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.HIGHLANDS,
            wall_shape=WallShape.CLIFF,
            terrain_height_hu=1664.0,
        ),
    )


def _sample_wall_definition() -> MprefabDefinition:
    return MprefabDefinition(
        asset_id="studio_wall_01",
        bundle_path="studio_wall_01.mprefab",
        model_path="models/mapire_custom/studio_wall_01/studio_wall_01.mdl",
        bounds_min_hu=(-48.0, -256.0, -40.0),
        bounds_max_hu=(48.0, 256.0, 192.0),
        collision_solid_count=1,
    )


def test_carve_cliff_pocket_flattens_pad_carves_u_pocket_undo_redo_and_json_roundtrip() -> None:
    from ui.project_controller import ProjectController

    state = _highlands_state(width_hu=16384.0, height_hu=16384.0, seed=55)
    sampling = GridSampling(grid_width=129, grid_height=129)
    terrain = generate_terrain(state, sampling=sampling)
    hf0 = terrain.heightfield

    wall_def = _sample_wall_definition()
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    ctrl.register_mprefab_definition(wall_def)
    px, py = -2200.0, 400.0
    placed = ctrl.add_mprefab_instance(
        wall_def.asset_id,
        px,
        py,
        yaw_degrees=180.0,
        z_offset_hu=-32.0,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert len(ctrl.state.mprefab_instances) == 2

    orig_values = ctrl.terrain_result.heightfield.values.copy()
    target_z = hf0.sample_world(px, py) - 32.0

    # 1 atomic Undo step carves BOTH primary + symmetric partner pockets and grounds z_offset_hu -> 0!
    carved_count = ctrl.carve_mprefab_cliff_pocket(placed.instance_id, symmetry_mode=SymmetryMode.POINT_180)
    assert carved_count == 2
    assert len(ctrl.state.terrain_settings.sculpt_strokes) == 2
    assert all(s.kind is SculptKind.POCKET for s in ctrl.state.terrain_settings.sculpt_strokes)

    carved_hf = ctrl.terrain_result.heightfield
    assert np.isfinite(carved_hf.values).all()

    # Check interior footprint (sampled across prefab's actual local X/Y bounds) is flattened cleanly to target Z = 0!
    bmin, bmax = wall_def.bounds_min_hu, wall_def.bounds_max_hu
    rad_y = math.radians(placed.yaw_degrees)
    cy_w, sy_w = math.cos(rad_y), math.sin(rad_y)
    for lx in (bmin[0] * 0.7, 0.0, bmax[0] * 0.7):
        for ly in (bmin[1] * 0.7, 0.0, bmax[1] * 0.7):
            wx = px + lx * cy_w - ly * sy_w
            wy = py + lx * sy_w + ly * cy_w
            z_pad = carved_hf.sample_world(wx, wy)
            assert abs(z_pad - target_z) <= 1.5, f"Carved pad drift at ({lx:.0f},{ly:.0f}): {z_pad:.2f} vs {target_z:.2f}"

    # Grounded instance z_offset_hu reset to 0.0 so prefab rests flush at Z=0!
    updated_primary = next(m for m in ctrl.state.mprefab_instances if m.instance_id == placed.instance_id)
    assert updated_primary.z_offset_hu == pytest.approx(0.0)

    # Preview = Export: JSON round-trip + fresh generate_terrain yields identical carved HeightField!
    roundtripped = deserialize_project(serialize_project(ctrl.state))
    regen_hf = generate_terrain(roundtripped, sampling=sampling).heightfield
    assert np.allclose(regen_hf.values, carved_hf.values, atol=1e-5)

    # 1 single Undo restores BOTH original terrain heights AND original z_offset_hu!
    ctrl.undo()
    assert len(ctrl.state.terrain_settings.sculpt_strokes) == 0
    assert np.array_equal(ctrl.terrain_result.heightfield.values, orig_values)
    restored_primary = next(m for m in ctrl.state.mprefab_instances if m.instance_id == placed.instance_id)
    assert restored_primary.z_offset_hu == pytest.approx(-32.0)

    # Redo re-applies exact pocket identically!
    ctrl.redo()
    assert np.allclose(ctrl.terrain_result.heightfield.values, carved_hf.values, atol=1e-6)


def test_carve_cliff_pocket_button_in_inline_editor_updates_3d_viewport_and_regrounds() -> None:
    from PySide6.QtWidgets import QApplication
    from ui.map_overlay import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool, Selection
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = _highlands_state(width_hu=16384.0, height_hu=16384.0, seed=55)
    terrain = generate_terrain(state, sampling=GridSampling(grid_width=65, grid_height=65))
    wall_def = _sample_wall_definition()
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    ctrl.register_mprefab_definition(wall_def)
    placed = ctrl.add_mprefab_instance(wall_def.asset_id, -2200.0, 400.0, yaw_degrees=180.0, z_offset_hu=-48.0)

    vp = TerrainViewport3D(ctrl)
    try:
        vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
        vp.set_tool(EditorTool.SELECT, emit=False)
        vp._set_selection_3d(Selection.mprefab(placed.instance_id))
        app.processEvents()

        inline = vp.tool_options_bar.selection_bar.mprefab_editor
        assert not inline.isHidden()
        assert not inline.carve_pocket_button.isHidden()

        inline.carve_pocket_button.click()
        app.processEvents()

        assert len(ctrl.state.terrain_settings.sculpt_strokes) >= 1
        assert all(s.kind is SculptKind.POCKET for s in ctrl.state.terrain_settings.sculpt_strokes)
        # Placed prefab re-grounded onto carved Z=0 pad in 3D canvas!
        updated_inst = ctrl.state.mprefab_instances[0]
        assert updated_inst.z_offset_hu == pytest.approx(0.0)
        assert wall_def.model_path in vp.canvas._mprefab_3d.placed_mdl_groups
    finally:
        vp.close()
