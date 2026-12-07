"""Domain tests for gm_fork-inspired high-end terrain shaders, skybox assets, overlays, water cubemaps & dressing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import numpy as np

from core import GridSampling, TerrainStyle, generate_terrain, load_project
from core.props import propose_props
from source.cliff_overlays import ECOLOGY_CLIFF_OVERLAY_MATERIALS, build_cliff_overlays
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.environment_dressing import (
    FALLEN_LOG_MODEL,
    SOUNDSCAPE_GENERIC_OUTDOOR,
    SOUNDSCAPE_HIGH_ALTITUDE,
    SOUNDSCAPE_SHORELINE,
    SOUNDSCAPE_VALLEY_DEFAULT,
    SOUNDSCAPE_WOODLAND_BIRDS,
    WOOD_FENCE_MODEL,
    build_woodland_and_roadside_accents,
    build_zone_soundscape_entities,
)
from source.preview_assets import _ssbump_to_tangent_normal_rgb
from source.shoreline_overlays import SHORE_WAVE_MATERIAL, build_shoreline_wave_overlays
from source.skybox_3d import build_skybox_3d
from source.skybox_detailsprites import (
    COMBINED_DETAIL_MATERIAL,
    SKYBOX_TREES_DETAIL_TYPE,
    build_combined_detail_sprites_vtf_bytes,
    combined_detail_vmt_text,
)
from source.skybox_fade import (
    MAX_OVERLAY_FACES,
    generate_skybox_fade_vtf_bytes,
    skybox_fade_material_name,
    skybox_fade_vmt_text,
)
from source.terrain_materials import (
    custom_terrain_vmt_text,
    custom_terrain_vtf_bytes,
    install_custom_terrain_materials,
)
from source.texture_synthesis import compute_ssbump_from_albedo
from source.vmf.ids import DeterministicIdAllocator
from source.vtf_read import read_header, read_vtf_mip
from source.water_cubemap import (
    build_wrapped_water_vmt_text,
    generate_water_cubemap_vtf_bytes,
    water_cubemap_texture_name,
    water_material_name_for,
)


def test_ssbump_is_energy_conserving_and_decodes_to_upright_tangent_normals() -> None:
    flat = np.full((64, 64, 3), 120, dtype=np.uint8)
    ss_flat = compute_ssbump_from_albedo(flat, strength=2.0)
    assert ss_flat.shape == (64, 64, 3) and ss_flat.dtype == np.uint8
    # Flat surface stores (N·B_i)^2 = 1/3 ≈ 85 in each channel (AO ≈ 1.0 -> sum <= 255).
    means = ss_flat.astype(np.float32).mean(axis=(0, 1)) / 255.0
    assert np.allclose(means, 1.0 / 3.0, atol=0.04)

    # Round-tripping through the 3D viewport's tangent-normal decoder gives straight-up (128, 128, 255).
    n_flat = _ssbump_to_tangent_normal_rgb(ss_flat.astype(np.float32) / 255.0)
    assert abs(float(n_flat[..., 0].mean()) - 128.0) < 3.0
    assert abs(float(n_flat[..., 1].mean()) - 128.0) < 3.0
    assert float(n_flat[..., 2].mean()) > 250.0

    # Textured albedo generates directional basis contrast while remaining energy-conserving.
    rng = np.random.default_rng(7)
    noisy = np.clip(90.0 + 45.0 * rng.standard_normal((64, 64, 3)), 10, 230).astype(np.uint8)
    ss_noisy = compute_ssbump_from_albedo(noisy, strength=2.4)
    assert float(ss_noisy.std()) > 8.0
    assert float((ss_noisy.astype(np.float32) / 255.0).sum(axis=2).mean()) <= 1.02


def test_skybox_fade_vtf_vmt_chunked_overlays_and_stateless_install(tmp_path: Path) -> None:
    mat_name = skybox_fade_material_name("174 202 230")
    assert mat_name == "terrain_generator/skyboxfade_aecae6"

    vmt = skybox_fade_vmt_text("174 202 230")
    assert '"UnlitGeneric"' in vmt and '"$translucent" "1"' in vmt and '"$nofog" "1"' in vmt

    raw = generate_skybox_fade_vtf_bytes(174, 202, 230)
    hdr = read_header(raw)
    assert hdr.version == (7, 2) and hdr.width == 256 and hdr.height == 256
    mip = read_vtf_mip(raw, max_size=256)
    # Center stays fully transparent; outer horizon corners reach full opacity.
    assert int(mip[128, 128, 3]) == 0
    assert int(mip[0, 0, 3]) >= 245

    # Real 3D-skybox build emits chunked skyboxfade overlays (<= MAX_OVERLAY_FACES each).
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state, sampling=GridSampling(33, 25))
    sky3d = build_skybox_3d(
        terrain.heightfield,
        seed=state.seed,
        ids=DeterministicIdAllocator(first_id=1),
        material="terrain_generator/blend_rocklayered01grass_01_skybox3d",
        visgroup_id=7,
        fog_enabled=True,
        fog_color="174 202 230",
        fog_start_hu=1600.0,
        fog_end_hu=24000.0,
        include_horizon_fade=True,
    )
    assert len(sky3d.fade_overlays) >= 2
    for ov in sky3d.fade_overlays:
        assert ov.classname == "info_overlay"
        props = dict(ov.properties)
        assert props["material"] == mat_name
        assert len(props["sides"].split()) <= MAX_OVERLAY_FACES

    # Stateless install from VMF text alone reconstructs both VMT and VTF.
    vmf_ref = f'"material" "{mat_name}"'
    written = install_custom_terrain_materials(tmp_path, vmf_ref)
    assert (tmp_path / "materials" / f"{mat_name}.vmt").is_file()
    assert (tmp_path / "materials" / f"{mat_name}.vtf").is_file()
    assert len(written) >= 2


def test_combined_detailsprites_atlas_packs_conifers_in_bottom_half() -> None:
    raw = build_combined_detail_sprites_vtf_bytes(None)
    hdr = read_header(raw)
    assert hdr.version == (7, 2) and hdr.width == 1024 and hdr.height == 1024
    rgba = read_vtf_mip(raw, max_size=1024)
    # Bottom half (y = 512..1023) holds 4 opaque conifer silhouettes; 4px outer border stays transparent.
    assert int(rgba[520:1010, :, 3].max()) >= 220
    assert int(rgba[1020:, :, 3].max()) == 0
    vmt = combined_detail_vmt_text()
    assert COMBINED_DETAIL_MATERIAL in vmt and '"$vertexcolor" "1"' in vmt
    assert custom_terrain_vmt_text(COMBINED_DETAIL_MATERIAL) == vmt
    assert SKYBOX_TREES_DETAIL_TYPE == "tg_skybox_trees"


def test_water_cubemap_vtf_has_seven_dxt1_faces_and_stateless_wrapper(tmp_path: Path) -> None:
    mat_name = water_material_name_for("common/nature/water/emp_water_tropical", "174 202 230")
    cubemap_name = water_cubemap_texture_name("174 202 230")
    vmt_text = build_wrapped_water_vmt_text("common/nature/water/emp_water_tropical", "174 202 230")
    assert mat_name == "terrain_generator/water_tropical_aecae6"
    assert cubemap_name == "terrain_generator/water_cubemap_aecae6"
    assert f'"$envmap" "{cubemap_name}"' in vmt_text
    assert '"$abovewater" "1"' in vmt_text

    # Binary VTF v7.2 header check: 7 cubemap faces (6 cube + 1 fallback spheremap), DXT1 format (13), ENVMAP flag.
    vtf = generate_water_cubemap_vtf_bytes(174, 202, 230)
    assert vtf[:4] == b"VTF\x00"
    ver_maj, ver_min, header_size, width, height, flags = struct.unpack_from("<IIIHHI", vtf, 4)
    assert (ver_maj, ver_min) == (7, 2)
    assert width == 32 and height == 32
    assert (flags & 0x4000) != 0  # TEXTUREFLAGS_ENVMAP
    # Exact payload size for 7 faces across mip chain 1..32 in DXT1 (4x4 block = 8 bytes):
    # 1x1(8) + 2x2(8) + 4x4(8) + 8x8(32) + 16x16(128) + 32x32(512) = 696 bytes per face -> 7 * 696 = 4872 bytes.
    assert len(vtf) == header_size + 7 * 696

    # Stateless lookup & install from VMF text alone.
    vmf_ref = f'"material" "{mat_name}"'
    install_custom_terrain_materials(tmp_path, vmf_ref)
    assert (tmp_path / "materials" / f"{mat_name}.vmt").is_file()
    assert (tmp_path / "materials" / f"{cubemap_name}.vtf").is_file()
    assert custom_terrain_vtf_bytes(cubemap_name) == vtf


def test_cliff_shoreline_overlays_and_environment_dressing_emit_valid_entities() -> None:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base_state = load_project(project)
    canyon_terrain = generate_terrain(base_state, sampling=GridSampling(65, 49))
    field = canyon_terrain.heightfield

    ids = DeterministicIdAllocator(first_id=5000)
    canyon_doc = build_empires_starter_document(
        replace(base_state, terrain_result=canyon_terrain),
        canyon_terrain,
        EmpiresStarterProfile(),
    ).require_document()
    solids = tuple(s for s in canyon_doc.world.solids if s.visgroup_id == 1)

    cliffs = build_cliff_overlays(
        base_state,
        field,
        solids,
        ids=ids,
        visgroup_id=2,
        ecology="temperate_canyon",
    )
    assert len(cliffs) >= 4
    valid_cliff_mats = set(ECOLOGY_CLIFF_OVERLAY_MATERIALS["temperate_canyon"])
    for ov in cliffs:
        assert ov.classname == "info_overlay"
        props = dict(ov.properties)
        assert props["material"] in valid_cliff_mats
        assert len(props["sides"].split()) >= 1

    # Zone soundscapes only ever use globally valid Empires soundscape names.
    valid_scapes = {
        SOUNDSCAPE_VALLEY_DEFAULT,
        SOUNDSCAPE_WOODLAND_BIRDS,
        SOUNDSCAPE_HIGH_ALTITUDE,
        SOUNDSCAPE_SHORELINE,
        SOUNDSCAPE_GENERIC_OUTDOOR,
    }
    tree_props = propose_props(base_state, field)
    scapes = build_zone_soundscape_entities(
        field,
        ids=ids,
        ecology="temperate_canyon",
        water_level_hu=None,
        tree_placements=tree_props,
        base_soundscape=SOUNDSCAPE_GENERIC_OUTDOOR,
        visgroup_id=6,
    )
    assert len(scapes) >= 2
    for sc in scapes:
        assert sc.classname == "env_soundscape"
        assert dict(sc.properties)["soundscape"] in valid_scapes

    # Woodland / roadside accents emit valid static props (+ info_lighting anchors).
    accents = build_woodland_and_roadside_accents(
        base_state,
        field,
        tree_props,
        ids=ids,
        ecology="temperate_canyon",
        visgroup_id=3,
    )
    assert all(e.classname in ("prop_static", "info_lighting") for e in accents)
    accent_props = [dict(e.properties) for e in accents if e.classname == "prop_static"]
    accent_models = {p["model"] for p in accent_props}
    assert accent_models <= {FALLEN_LOG_MODEL, WOOD_FENCE_MODEL}
    for prop in accent_props:
        if prop["model"] == WOOD_FENCE_MODEL:
            assert prop["solid"] == "0"
        elif prop["model"] == FALLEN_LOG_MODEL:
            assert prop["solid"] == "6"

    # Coast map emits shoreline surf waves + shoreline soundscape.
    coast_state = replace(base_state, terrain_settings=replace(base_state.terrain_settings, style=TerrainStyle.COAST))
    coast_terrain = generate_terrain(coast_state, sampling=GridSampling(65, 49))
    coast_doc = build_empires_starter_document(
        replace(coast_state, terrain_result=coast_terrain),
        coast_terrain,
        EmpiresStarterProfile(),
    ).require_document()
    coast_solids = tuple(s for s in coast_doc.world.solids if s.visgroup_id == 1)
    waves = build_shoreline_wave_overlays(
        coast_terrain.heightfield,
        float(coast_terrain.water_level_hu),
        coast_solids,
        ids=ids,
        visgroup_id=2,
    )
    assert len(waves) >= 2
    assert all(dict(w.properties)["material"] == SHORE_WAVE_MATERIAL for w in waves)

    coast_scapes = build_zone_soundscape_entities(
        coast_terrain.heightfield,
        ids=ids,
        ecology="maritime_coast",
        water_level_hu=coast_terrain.water_level_hu,
        base_soundscape=SOUNDSCAPE_GENERIC_OUTDOOR,
        visgroup_id=6,
    )
    assert any(dict(s.properties)["soundscape"] == SOUNDSCAPE_SHORELINE for s in coast_scapes)

    # Regression: submerged 3D-skybox seabed tiles on Coast MUST NEVER receive _skybox3d_forest detail sprites!
    sky_solids = [s for s in coast_doc.world.solids if s.visgroup_id == 7]
    wl_sky = float(coast_terrain.water_level_hu) / 16.0
    sky_cam = next(e for e in coast_doc.entities if e.classname == "sky_camera")
    sky_z = float(dict(sky_cam.properties)["origin"].split()[2])
    for solid in sky_solids:
        for side in solid.sides:
            if side.displacement is not None and side.material.endswith("_skybox3d_forest"):
                max_z = max(float(v) for row in side.displacement.distances for v in row)
                assert max_z > wl_sky + 4.0, "Submerged ocean tile must never get skybox tree detail sprites"
                # Every vertex near/below water on a partially dry forested tile must be rock alpha (>= 240).
                for z_row, a_row in zip(side.displacement.distances, side.displacement.alphas, strict=True):
                    for z_val, a_val in zip(z_row, a_row, strict=True):
                        if float(z_val) <= wl_sky + 2.0:
                            assert int(a_val) >= 240
    assert sky_z < -1000.0
