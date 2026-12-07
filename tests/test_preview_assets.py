"""Tests for D-158 true-to-game 3D/2D preview assets, shaders, water mesh & In-Game toggle."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    ManualProp,
    ProjectState,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from source.game_paths import find_empires_game_dir
from source.preview_assets import (
    build_terrain_gpu_assets,
    load_skybox_cubemap,
    resolve_prop_instances,
    resolve_skybox_tree_instances,
)
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import BlendMaterial, Texture, render_terrain_appearance
from ui.mesh_3d import build_textured_horizon_mesh, build_water_mesh


class _MinimalTextures:
    def material(self, name: str) -> BlendMaterial:
        return BlendMaterial(base="t0", base2="t1", seamless_scale=1.0 / 512.0)

    def texture(self, name: str, max_size: int) -> Texture:
        arr = np.full((16, 16, 4), 0.5, dtype=np.float32)
        arr[..., 3] = 1.0
        return Texture(arr, 16, 16)


def _sample_state(style: TerrainStyle) -> tuple[ProjectState, object]:
    st = ProjectState(
        map_name=f"tg_prev_{style.value.lower()}",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=42,
        terrain_settings=TerrainSettings(style=style),
    )
    tr = generate_terrain(st)
    return replace(st, terrain_result=tr), tr


def test_water_and_textured_horizon_meshes_follow_biome():
    coast_state, coast_tr = _sample_state(TerrainStyle.COAST)
    water = build_water_mesh(coast_state, coast_tr.heightfield)
    assert water is not None
    assert water.vertex_count > 1000
    assert water.tropical is True
    horizon = build_textured_horizon_mesh(coast_state, coast_tr.heightfield)
    assert horizon.vertex_count > 0
    assert horizon.vertices.shape[1] == 7

    canyon_state, canyon_tr = _sample_state(TerrainStyle.CANYON)
    assert build_water_mesh(canyon_state, canyon_tr.heightfield) is None


def test_2d_preview_renders_biome_distinct_prop_canopies():
    prop = ManualProp(prop_id="p1", kind_id="tree", x=0.0, y=0.0, yaw_degrees=30.0, variant=0)
    islands_state, islands_tr = _sample_state(TerrainStyle.ISLANDS)
    mesa_state, mesa_tr = _sample_state(TerrainStyle.MESA)
    islands_state = replace(islands_state, manual_props=(prop,))
    mesa_state = replace(mesa_state, manual_props=(prop,))

    img_isl = render_terrain_appearance(
        islands_state,
        islands_tr,
        _MinimalTextures(),
        gui_starter_profile(islands_state),
        longest_side_px=128,
        placements=(prop,),
    )
    img_mesa = render_terrain_appearance(
        mesa_state,
        mesa_tr,
        _MinimalTextures(),
        gui_starter_profile(mesa_state),
        longest_side_px=128,
        placements=(prop,),
    )
    # Center pixel of the prop canopy should be noticeably greener on tropical Islands than on arid Mesa.
    cy, cx = img_isl.rgb.shape[0] // 2, img_isl.rgb.shape[1] // 2
    patch_isl = img_isl.rgb[cy - 3 : cy + 4, cx - 3 : cx + 4].astype(np.float32).mean(axis=(0, 1))
    patch_mesa = img_mesa.rgb[cy - 3 : cy + 4, cx - 3 : cx + 4].astype(np.float32).mean(axis=(0, 1))
    assert (patch_isl[1] - patch_isl[0]) > (patch_mesa[1] - patch_mesa[0])


def test_real_empires_skybox_cubemap_and_gpu_assets():
    game_dir = find_empires_game_dir()
    if game_dir is None:
        pytest.skip("Empires client installation not found")
    state, tr = _sample_state(TerrainStyle.COAST)
    prof = gui_starter_profile(state)
    cube = load_skybox_cubemap(state, prof, game_dir, max_face_px=128)
    assert cube is not None
    assert cube.skyname == prof.skyname
    for face in (cube.pos_x, cube.neg_x, cube.pos_y, cube.neg_y, cube.pos_z, cube.neg_z):
        assert face.shape == (128, 128, 3)

    # Verify horizontal ring seam continuity (pos_x left == pos_z right, pos_x right == neg_z left).
    seam_mae_1 = float(np.abs(cube.pos_x[:, 0].astype(np.float32) - cube.pos_z[:, -1].astype(np.float32)).mean())
    seam_mae_2 = float(np.abs(cube.pos_x[:, -1].astype(np.float32) - cube.neg_z[:, 0].astype(np.float32)).mean())
    assert seam_mae_1 < 8.0, f"Unexpected cubemap seam discontinuity: {seam_mae_1}"
    assert seam_mae_2 < 8.0, f"Unexpected cubemap seam discontinuity: {seam_mae_2}"

    gpu = build_terrain_gpu_assets(state, tr, prof, game_dir, control_size_px=256, max_texture_px=256)
    assert gpu is not None
    assert gpu.splat_rgba.shape[2] == 4
    assert gpu.light_rgba.shape[2] == 4
    assert gpu.track_rgba.shape[2] == 4
    assert gpu.water_level_hu is not None
    assert gpu.water_tropical is True

    prop = ManualProp(prop_id="p1", kind_id="tree", x=0.0, y=0.0, yaw_degrees=45.0, variant=1)
    insts = resolve_prop_instances(state, tr.heightfield, prof, (prop,))
    assert len(insts) == 1
    assert insts[0].model_path.endswith(".mdl")

    sky_trees = resolve_skybox_tree_instances(state, tr.heightfield)
    assert len(sky_trees) > 0


def test_viewport_3d_in_game_toggle_hides_and_restores_editor_helpers():
    from PySide6.QtWidgets import QApplication
    from ui.map_layers import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.viewport_3d import TerrainViewport3D

    _app = QApplication.instance() or QApplication([])
    state, tr = _sample_state(TerrainStyle.HIGHLANDS)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.canvas.set_game_dir(None)
    vp.set_scene(state, tr, MapOverlayFlags(slope=True))

    assert vp.canvas.in_game_mode is False
    assert vp.toggle_buttons["routes"].isChecked() is True
    assert vp.toggle_buttons["markers"].isChecked() is True
    assert vp.toggle_buttons["slope"].isChecked() is True

    vp.set_in_game_mode(True)
    assert vp.canvas.in_game_mode is True
    assert vp.toggle_buttons["routes"].isChecked() is False
    assert vp.toggle_buttons["markers"].isChecked() is False
    assert vp.toggle_buttons["slope"].isChecked() is False
    assert vp.toggle_buttons["fog"].isChecked() is True
    assert vp.canvas.camera.fov_deg == pytest.approx(62.0)

    vp.set_in_game_mode(False)
    assert vp.canvas.in_game_mode is False
    assert vp.toggle_buttons["routes"].isChecked() is True
    assert vp.toggle_buttons["markers"].isChecked() is True
    assert vp.toggle_buttons["slope"].isChecked() is True
    assert vp.canvas.camera.fov_deg == pytest.approx(55.0)
    vp.close()


def test_resolve_skybox_tree_instances_matches_export_density_mesa_and_ridge_scale():
    from dataclasses import replace

    # 1) Mesa (arid_mesa ecology) suppresses 3D-skybox trees, matching source.empires_starter
    mesa_state, mesa_tr = _sample_state(TerrainStyle.MESA)
    mesa_prof = gui_starter_profile(mesa_state)
    assert resolve_skybox_tree_instances(mesa_state, mesa_tr.heightfield, profile=mesa_prof) == ()

    # 2) Zero prop density on export profile suppresses 3D-skybox trees, matching source.empires_starter
    coast_state, coast_tr = _sample_state(TerrainStyle.COAST)
    zero_prof = replace(gui_starter_profile(coast_state), prop_density=0.0)
    assert resolve_skybox_tree_instances(coast_state, coast_tr.heightfield, profile=zero_prof) == ()
    nonzero_prof = replace(gui_starter_profile(coast_state), prop_density=1.0)
    assert len(resolve_skybox_tree_instances(coast_state, coast_tr.heightfield, profile=nonzero_prof)) > 0

    # 3) Ridge scale propagates into standalone resolve_skybox_tree_instances
    low_state = replace(coast_state, skybox_3d_ridge_scale=0.5)
    high_state = replace(coast_state, skybox_3d_ridge_scale=2.0)
    low_trees = resolve_skybox_tree_instances(low_state, coast_tr.heightfield, profile=nonzero_prof)
    high_trees = resolve_skybox_tree_instances(high_state, coast_tr.heightfield, profile=nonzero_prof)
    assert len(low_trees) > 0 and len(high_trees) > 0
    assert max(t.z for t in high_trees) > max(t.z for t in low_trees)
