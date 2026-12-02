"""Tests for VMF & normal 3D preview prop/building parity (HL2/3-tier MDL, 3D angles, skin, gameplay buildings)."""

from __future__ import annotations

import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from core import Base, Faction, ProjectState, Resource, TerrainSettings, generate_terrain
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.game_paths import find_empires_game_dir
from source.mdl_read import GameModelLibrary, ScopedModelLibrary
from source.preview_assets import resolve_gameplay_model_instances
from source.vmf_scene.loader import load_vmf_scene
from source.vmf_scene.vmf_preview_assets import build_vmf_preview_package, build_vmf_prop_overlay
from ui.gl_scene_3d import source_angle_matrix_rows
from ui.mesh_3d import build_gameplay_markers_mesh


def _game_dir_or_skip() -> Path:
    gd = find_empires_game_dir()
    if gd is None or not gd.is_dir():
        pytest.skip("Empires game directory not installed on this machine")
    return gd


def _write_vmf_with_props_and_buildings(path: Path, extra_custom_model: str | None = None) -> Path:
    custom_ent = ""
    if extra_custom_model:
        custom_ent = f"""
entity
{{
    "id" "109"
    "classname" "prop_static"
    "model" "{extra_custom_model}"
    "origin" "384 128 0"
    "angles" "15 45 -30"
    "modelscale" "1.5"
    "skin" "1"
}}
"""
    vmf_text = f"""versioninfo
{{
    "editorversion" "400"
    "editorbuild" "8864"
    "mapversion" "1"
    "formatversion" "100"
    "prefab" "0"
}}
world
{{
    "id" "1"
    "classname" "worldspawn"
    "skyname" "empsky_day3_"
    solid
    {{
        "id" "2"
        side
        {{
            "id" "1"
            "plane" "(-1024 -1024 0) (-1024 1024 0) (1024 1024 0)"
            "material" "DEV/DEV_MEASUREGENERIC01"
            "uaxis" "[1 0 0 0] 0.25"
            "vaxis" "[0 -1 0 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
        side
        {{
            "id" "2"
            "plane" "(-1024 1024 -64) (-1024 -1024 -64) (1024 -1024 -64)"
            "material" "TOOLS/TOOLSNODRAW"
            "uaxis" "[1 0 0 0] 0.25"
            "vaxis" "[0 -1 0 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
        side
        {{
            "id" "3"
            "plane" "(-1024 -1024 -64) (-1024 1024 -64) (-1024 1024 0)"
            "material" "TOOLS/TOOLSNODRAW"
            "uaxis" "[0 1 0 0] 0.25"
            "vaxis" "[0 0 -1 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
        side
        {{
            "id" "4"
            "plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
            "material" "TOOLS/TOOLSNODRAW"
            "uaxis" "[0 1 0 0] 0.25"
            "vaxis" "[0 0 -1 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
        side
        {{
            "id" "5"
            "plane" "(-1024 1024 -64) (1024 1024 -64) (1024 1024 0)"
            "material" "TOOLS/TOOLSNODRAW"
            "uaxis" "[1 0 0 0] 0.25"
            "vaxis" "[0 0 -1 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
        side
        {{
            "id" "6"
            "plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 0)"
            "material" "TOOLS/TOOLSNODRAW"
            "uaxis" "[1 0 0 0] 0.25"
            "vaxis" "[0 0 -1 0] 0.25"
            "rotation" "0"
            "lightmapscale" "16"
            "smoothing_groups" "0"
        }}
    }}
}}
entity
{{
    "id" "101"
    "classname" "emp_imp_commander"
    "origin" "-512 0 0"
    "angles" "0 0 0"
}}
entity
{{
    "id" "102"
    "classname" "emp_nf_commander"
    "origin" "512 0 0"
    "angles" "0 180 0"
}}
entity
{{
    "id" "103"
    "classname" "emp_building_imp_barracks"
    "origin" "-512 384 0"
    "angles" "0 90 0"
    "startBuilt" "1"
}}
entity
{{
    "id" "104"
    "classname" "emp_building_nf_refinery"
    "origin" "512 -384 0"
    "angles" "0 270 0"
    "startBuilt" "1"
}}
entity
{{
    "id" "105"
    "classname" "emp_imp_ammo_crate"
    "origin" "-256 0 0"
    "angles" "89.5 180 -180"
}}
entity
{{
    "id" "106"
    "classname" "emp_resource_point_prop"
    "origin" "0 0 0"
    "angles" "0 0 0"
}}
entity
{{
    "id" "107"
    "classname" "prop_static"
    "model" "models/props_wasteland/rockcliff_cluster02a.mdl"
    "origin" "128 256 0"
    "angles" "12 135 -18"
    "modelscale" "1.25"
    "skin" "0"
}}
entity
{{
    "id" "108"
    "classname" "prop_static"
    "model" "models/props_foliage/tree_deciduous_01a.mdl"
    "origin" "-128 -256 0"
    "angles" "0 30 0"
}}
{custom_ent}
"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


def test_source_angle_matrix_matches_valve_sdk() -> None:
    # Identity
    m0 = np.array(source_angle_matrix_rows(0.0, 0.0, 0.0)).reshape(3, 3)
    assert np.allclose(m0, np.eye(3), atol=1e-6)

    # Pure yaw 90 deg: +X -> +Y, +Y -> -X, +Z -> +Z
    my = np.array(source_angle_matrix_rows(0.0, 90.0, 0.0)).reshape(3, 3)
    assert np.allclose(my @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-6)
    assert np.allclose(my @ np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), atol=1e-6)

    # Pure pitch 90 deg (nose down in Source): +X -> -Z, +Z -> +X
    mp = np.array(source_angle_matrix_rows(90.0, 0.0, 0.0)).reshape(3, 3)
    assert np.allclose(mp @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), atol=1e-6)
    assert np.allclose(mp @ np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), atol=1e-6)

    # Arbitrary pitch/yaw/roll must be a proper right-handed rotation matrix (R^T R = I, det = +1)
    mr = np.array(source_angle_matrix_rows(27.5, -142.0, 63.0)).reshape(3, 3)
    assert np.allclose(mr.T @ mr, np.eye(3), atol=1e-6)
    assert math.isclose(float(np.linalg.det(mr)), 1.0, abs_tol=1e-6)


def test_game_model_library_loads_hl2_and_empires_buildings() -> None:
    gd = _game_dir_or_skip()
    lib = GameModelLibrary(gd)

    # HL2 props mounted from sibling hl2_misc_dir.vpk + hl2_textures_dir.vpk
    for mdl in (
        "models/props_c17/metalladder002.mdl",
        "models/props_wasteland/rockcliff_cluster02a.mdl",
        "models/props_foliage/tree_deciduous_01a.mdl",
    ):
        pm = lib.load_model(mdl)
        assert pm is not None, f"Expected HL2 model {mdl} to load"
        assert len(pm.submeshes) > 0
        assert any(sm.material.rgba is not None for sm in pm.submeshes)

    # Empires buildings & commanders
    for mdl in (
        "models/imperial/buildings/barracks/imp_barracks.mdl",
        "models/nf/buildings/refinery/nf_refinery.mdl",
        "models/imperial/vehicles/ground/command/imp_command.mdl",
        "models/nf/vehicles/ground/command/nf_command.mdl",
    ):
        pm = lib.load_model(mdl, skin=0)
        assert pm is not None
        assert len(pm.submeshes) > 0


def test_vmf_preview_resolves_buildings_hl2_custom_folder_angles_and_scale(tmp_path: Path) -> None:
    gd = _game_dir_or_skip()
    base_lib = GameModelLibrary(gd)

    # Copy a real MDL/VVD/DX90.VTX into an unpacked <stem>_assets folder under a custom path
    vmf_path = tmp_path / "parity_test.vmf"
    assets_dir = tmp_path / "parity_test_assets" / "models" / "custom_test"
    assets_dir.mkdir(parents=True)
    src_stem = "models/imperial/props/imp_crateammo"
    for ext in (".mdl", ".vvd", ".dx90.vtx"):
        raw = base_lib._read_model_file(src_stem + ext)
        assert raw is not None
        (assets_dir / f"custom_crate{ext}").write_bytes(raw)

    _write_vmf_with_props_and_buildings(vmf_path, extra_custom_model="models/custom_test/custom_crate.mdl")
    backend = load_vmf_scene(vmf_path, load_sidecar=False)
    pkg = build_vmf_preview_package(backend, game_dir=gd)
    assert pkg is not None
    assert isinstance(pkg.model_library, ScopedModelLibrary)

    # All 9 entities (2 commanders, 2 buildings, 1 crate, 1 resource prop, 2 HL2 props, 1 custom asset prop) must resolve!
    assert pkg.resolved_prop_count == 9
    assert len(pkg.fallback_objects) == 0

    all_insts = [inst for grp in pkg.prop_groups.values() for inst in grp]
    custom_inst = next(i for i in all_insts if i.model_path == "models/custom_test/custom_crate.mdl")
    assert math.isclose(custom_inst.pitch_degrees, 15.0, abs_tol=1e-3)
    assert math.isclose(custom_inst.yaw_degrees, 45.0, abs_tol=1e-3)
    assert math.isclose(custom_inst.roll_degrees, -30.0, abs_tol=1e-3)
    assert math.isclose(custom_inst.scale, 1.5, abs_tol=1e-3)
    assert custom_inst.skin == 1

    hl2_inst = next(i for i in all_insts if i.model_path == "models/props_wasteland/rockcliff_cluster02a.mdl")
    assert math.isclose(hl2_inst.pitch_degrees, 12.0, abs_tol=1e-3)
    assert math.isclose(hl2_inst.roll_degrees, -18.0, abs_tol=1e-3)
    assert math.isclose(hl2_inst.scale, 1.25, abs_tol=1e-3)


def test_normal_preview_resolves_real_empires_buildings_and_resources() -> None:
    state = ProjectState(
        map_name="parity_normal",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=42,
        be_base=Base(faction=Faction.BE, x=-4200.0, y=0.0),
        nf_base=Base(faction=Faction.NF, x=4200.0, y=0.0),
        resources=(
            Resource(resource_id="res_be", x=-2800.0, y=0.0),
            Resource(resource_id="res_nf", x=2800.0, y=0.0),
            Resource(resource_id="res_mid", x=0.0, y=0.0),
        ),
        terrain_settings=TerrainSettings(),
    )
    terrain = generate_terrain(state)
    instances = resolve_gameplay_model_instances(state, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    models = {i.model_path for i in instances}

    assert "models/imperial/vehicles/ground/command/imp_command.mdl" in models
    assert "models/nf/vehicles/ground/command/nf_command.mdl" in models
    assert "models/imperial/buildings/barracks/imp_barracks.mdl" in models
    assert "models/nf/buildings/barracks/nf_barracks.mdl" in models
    assert "models/imperial/buildings/refinery/imp_refinery.mdl" in models
    assert "models/nf/buildings/refinery/nf_refinery.mdl" in models
    assert DEFAULT_EMPIRES_STARTER_PROFILE.resource_prop_model.lower() in models

    # Marker mesh without scale boxes should be strictly smaller than with scale boxes
    with_boxes = build_gameplay_markers_mesh(state, terrain.heightfield, include_scale_boxes=True)
    without_boxes = build_gameplay_markers_mesh(state, terrain.heightfield, include_scale_boxes=False)
    assert without_boxes.vertex_count > 0
    assert without_boxes.vertex_count < with_boxes.vertex_count


def test_viewport_3d_vmf_and_normal_camera_and_mode_parity(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from ui.map_editor import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    assert app is not None
    gd = _game_dir_or_skip()

    state = ProjectState(
        map_name="parity_vp",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=7,
        be_base=Base(faction=Faction.BE, x=-3600.0, y=0.0),
        nf_base=Base(faction=Faction.NF, x=3600.0, y=0.0),
        resources=(
            Resource(resource_id="r1", x=-2200.0, y=0.0),
            Resource(resource_id="r2", x=2200.0, y=0.0),
        ),
        terrain_settings=TerrainSettings(),
    )
    controller = ProjectController(state)
    vp = TerrainViewport3D(controller)
    terrain = generate_terrain(state)

    # Normal procedural mode
    vp.set_scene(state, terrain, MapOverlayFlags())
    assert len(vp.canvas._gameplay_instances_by_model) >= 6
    vp.focus_base("BE")
    assert math.isclose(vp.camera.target_x, -3600.0, abs_tol=1.0)
    vp.set_in_game_mode(True)
    assert vp.canvas.in_game_mode is True
    vp.set_in_game_mode(False)

    # VMF mode
    vmf_path = _write_vmf_with_props_and_buildings(tmp_path / "vp_vmf.vmf")
    backend = load_vmf_scene(vmf_path, load_sidecar=False)
    vp.set_scene_backend(backend, reset_camera=True)
    assert len(vp.canvas._prop_instances_by_model) >= 6

    # Camera presets must work in VMF mode identically to normal mode
    vp.focus_base("BE")
    assert math.isclose(vp.camera.target_x, -512.0, abs_tol=1.0)
    vp.focus_base("NF")
    assert math.isclose(vp.camera.target_x, 512.0, abs_tol=1.0)
    vp.focus_world(128.0, 256.0)
    assert math.isclose(vp.camera.target_x, 128.0, abs_tol=1.0)
    assert math.isclose(vp.camera.target_y, 256.0, abs_tol=1.0)
    vp.canvas.snap_to_ground()
    vp.reset_overview()
    vp.set_in_game_mode(True)
    assert vp.canvas.in_game_mode is True
    vp.set_in_game_mode(False)
    vp.close()
