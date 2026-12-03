"""Tests for the deterministic 1:16 3D-skybox mountain ring and chamber (D-139)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from core import HeightField, ReplaceTerrain, generate_terrain, load_project
from core.terrain.skybox_ring import SkyboxRingSettings, generate_skybox_ring
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.skybox_3d import (
    DISP_FLAGS_NO_COLLISION,
    SKYBOX_INNER_TEXTURE_SCALE,
    SKYBOX_LIGHTMAP_SCALE,
    SKYBOX_MID_TEXTURE_SCALE,
    SKYBOX_SCALE,
    SKYBOX_TEXTURE_SCALE,
    WORLD_BOUND_HU,
    build_skybox_3d,
)
from source.vmf.ids import DeterministicIdAllocator
from source.world_hull import HULL_FLOOR_CLEARANCE_HU, HULL_THICKNESS_HU


def _canyon_project():
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    return state, terrain


def test_skybox_ring_is_deterministic_and_sewn_at_every_shared_tile_edge() -> None:
    state, terrain = _canyon_project()
    field = terrain.heightfield
    first = generate_skybox_ring(field, seed=state.seed)
    second = generate_skybox_ring(field, seed=state.seed)
    other = generate_skybox_ring(field, seed=state.seed + 1)

    assert len(first.tiles) == 180
    assert len(first.tiles) == len(second.tiles)
    for a, b in zip(first.tiles, second.tiles, strict=True):
        assert np.array_equal(a.heights_hu, b.heights_hu)
        assert np.array_equal(a.alpha_0_255, b.alpha_0_255)
    assert any(not np.array_equal(a.heights_hu, b.heights_hu) for a, b in zip(first.tiles, other.tiles, strict=True))

    # Every adjacent pair of tiles must share identical heights along their common edge.
    by_coord = {(tile.col, tile.row): tile for tile in first.tiles}
    seams_checked = 0
    for (col, row), tile in by_coord.items():
        east = by_coord.get((col + 1, row))
        if east is not None:
            assert np.allclose(tile.heights_hu[:, -1], east.heights_hu[:, 0], atol=1e-9)
            seams_checked += 1
        north = by_coord.get((col, row + 1))
        if north is not None:
            assert np.allclose(tile.heights_hu[-1, :], north.heights_hu[0, :], atol=1e-9)
            seams_checked += 1
    assert seams_checked > 150


def test_skybox_ring_inner_seam_is_tucked_behind_map_border_and_anchored_to_edge_heights() -> None:
    state, terrain = _canyon_project()
    field = terrain.heightfield
    settings = SkyboxRingSettings()
    ring = generate_skybox_ring(field, seed=state.seed, settings=settings)

    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    assert ring.inner_half_x_hu == pytest.approx(half_x - settings.inner_overlap_hu)
    assert ring.inner_half_y_hu == pytest.approx(half_y - settings.inner_overlap_hu)

    # Check south inner seam tiles (whose north edge lies at -inner_half_y_hu).
    south_inner = [
        tile for tile in ring.tiles
        if tile.ring_index == 1
        and abs(tile.max_y_hu - (-ring.inner_half_y_hu)) < 1e-6
        and tile.min_x_hu >= -ring.inner_half_x_hu - 1e-6
        and tile.max_x_hu <= ring.inner_half_x_hu + 1e-6
    ]
    assert len(south_inner) == settings.inner_segments_x
    assert 128.0 <= settings.inner_overlap_hu <= 256.0
    for tile in south_inner:
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, 5)
        expected_crest = np.array(
            [field.sample_world(float(x), float(tile.max_y_hu)) + settings.inner_offset_hu for x in xs]
        )
        # Innermost row docks directly under the main map's outer cliff crest (no deep abyss).
        assert np.allclose(tile.heights_hu[-1, :], expected_crest, atol=1e-4)
        # Inner transition strip is 100% cliff rock so rock meets rock across the seam.
        assert np.all(tile.alpha_0_255[-1, :] == 255)
    # Outer rings rise well above the canyon rim into distant mountain silhouettes.
    assert ring.max_z_hu > float(field.values.max()) + 2000.0


def test_skybox_3d_bounds_flags_lightmap_and_hull_separation() -> None:
    state, terrain = _canyon_project()
    field = terrain.heightfield
    ids = DeterministicIdAllocator(first_id=1000)
    sky3d = build_skybox_3d(
        field,
        seed=state.seed,
        ids=ids,
        material="generic/l01/blend_rocklayered01grass_01",
        visgroup_id=7,
        fog_enabled=True,
        fog_color="180 190 200",
        fog_start_hu=4000.0,
        fog_end_hu=36000.0,
    )

    assert sky3d.chamber_brush_count == 6
    assert sky3d.displacement_count == 180
    assert len(sky3d.solids) == 186

    # Coordinate safety: strictly inside ±16384 HU and below main world hull.
    min_x, max_x, min_y, max_y, min_z, max_z = sky3d.chamber_bounds_hu
    assert all(abs(coord) < WORLD_BOUND_HU - 256.0 for coord in sky3d.chamber_bounds_hu)
    main_hull_bottom = float(field.values.min()) - HULL_FLOOR_CLEARANCE_HU - HULL_THICKNESS_HU
    assert max_z < main_hull_bottom - 256.0

    # sky_camera maps world (0, 0, 0) to (0, 0, sky_z) at scale 16.
    cam_props = dict(sky3d.sky_camera.properties)
    assert sky3d.sky_camera.classname == "sky_camera"
    assert cam_props["scale"] == "16"
    assert cam_props["origin"].startswith("0 0 ")
    assert float(cam_props["origin"].split()[2]) == pytest.approx(sky3d.sky_camera_z_hu)
    assert cam_props["fogenable"] == "1"
    assert cam_props["fogcolor"] == "180 190 200"

    # Every displacement solid uses power 2, flags=14 (no collision), coarse lightmapscale,
    # and ring-matched UV scale (Ring 1 = 0.015625 exact 1:16 match, Ring 2 = 0.03125, Ring 3 = 0.0625).
    disp_sides = [side for solid in sky3d.solids for side in solid.sides if side.displacement is not None]
    assert len(disp_sides) == 180
    expected_scales = {1: SKYBOX_INNER_TEXTURE_SCALE, 2: SKYBOX_MID_TEXTURE_SCALE, 3: SKYBOX_TEXTURE_SCALE}
    for tile, side in zip(sky3d.ring.tiles, disp_sides, strict=True):
        assert side.displacement is not None
        assert side.displacement.power == 2
        assert side.displacement.flags == DISP_FLAGS_NO_COLLISION
        assert side.lightmapscale == SKYBOX_LIGHTMAP_SCALE
        expected_scale = expected_scales[tile.ring_index]
        assert side.uaxis.endswith(f" {expected_scale}")
        assert side.vaxis.endswith(f" {expected_scale}")
        assert side.displacement.start_position.z == pytest.approx(sky3d.sky_camera_z_hu)


def test_canyon_starter_includes_3d_skybox_visgroup_and_respects_headroom() -> None:
    state, terrain = _canyon_project()
    result = build_empires_starter_document(state, terrain, EmpiresStarterProfile(prop_density=1.0))
    assert result.success
    doc = result.require_document()

    names = {group.id: group.name for group in doc.visgroups}
    assert "3D-Skybox" in names.values()
    sky_solids = [solid for solid in doc.world.solids if names[solid.visgroup_id] == "3D-Skybox"]
    assert len(sky_solids) == 186

    sky_cams = [entity for entity in doc.entities if entity.classname == "sky_camera"]
    fogs = [entity for entity in doc.entities if entity.classname == "env_fog_controller"]
    assert len(sky_cams) == 1
    assert len(fogs) == 1
    assert names[sky_cams[0].visgroup_id] == "3D-Skybox"
    cam_props = dict(sky_cams[0].properties)
    fog_props = dict(fogs[0].properties)
    assert cam_props["fogcolor"] == fog_props["fogcolor"]
    assert cam_props["fogstart"] == fog_props["fogstart"]
    assert cam_props["fogend"] == fog_props["fogend"]
    assert fog_props["farz"] == "-1"

    total_disps = sum(
        1 for solid in doc.world.solids for side in solid.sides if side.displacement is not None
    )
    assert total_disps == 512 + 180
    assert total_disps < 1024  # strictly <= 50% of 2048 dispinfo limit

    # Disabling 3D skybox cleanly removes sky_camera and the 3D-Skybox visgroup.
    disabled = build_empires_starter_document(
        state, terrain, EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=False)
    ).require_document()
    assert "3D-Skybox" not in {group.name for group in disabled.visgroups}
    assert not any(entity.classname == "sky_camera" for entity in disabled.entities)


def test_skybox_3d_handles_low_elevation_heightfield_within_world_bounds() -> None:
    values = np.full((9, 9), -4000.0, dtype=np.float64)
    field = HeightField(values=values, world_width_hu=8192.0, world_height_hu=8192.0)
    sky3d = build_skybox_3d(
        field,
        seed=42,
        ids=DeterministicIdAllocator(first_id=1),
        material="common/terrain/blend_grass01a_rock01a",
        visgroup_id=None,
        fog_enabled=False,
        fog_color="180 190 200",
        fog_start_hu=4000.0,
        fog_end_hu=24000.0,
    )
    assert all(abs(coord) < WORLD_BOUND_HU - 256.0 for coord in sky3d.chamber_bounds_hu)
    assert sky3d.sky_camera_z_hu < -6000.0
    assert SKYBOX_SCALE == 16.0


def test_perimeter_seam_is_pure_rock_on_both_sides_and_fog_matches_world() -> None:
    from core import Point2D
    from core.terrain.canyon import canyon_vista_openings
    from source.empires_starter import starter_surface

    state, terrain = _canyon_project()
    profile = EmpiresStarterProfile(prop_density=1.0)
    surface = starter_surface(state, terrain.heightfield, profile)
    assert surface.alpha_mask is not None
    alpha = surface.alpha_mask.values
    base_pts = (Point2D(state.be_base.x, state.be_base.y), Point2D(state.nf_base.x, state.nf_base.y))
    openings = canyon_vista_openings(
        terrain.heightfield.world_width_hu, terrain.heightfield.world_height_hu, state.seed, base_points=base_pts
    )
    open_edge = openings[0].edge if openings else None
    edge_map = {"south": alpha[0, :], "north": alpha[-1, :], "west": alpha[:, 0], "east": alpha[:, -1]}
    # Closed outer borders are 100% rock; the open vista valley blends cleanly to grass.
    for name, edge in edge_map.items():
        if name != open_edge:
            assert np.allclose(edge, 1.0, atol=1e-6)
        else:
            assert float(edge.min()) < 0.25 and float(edge.max()) == pytest.approx(1.0, abs=1e-6)
    doc = build_empires_starter_document(state, terrain, profile).require_document()
    fog = dict(next(e for e in doc.entities if e.classname == "env_fog_controller").properties)
    cam = dict(next(e for e in doc.entities if e.classname == "sky_camera").properties)
    assert cam["fogcolor"] == fog["fogcolor"] == profile.fog_color
    assert float(cam["fogstart"]) == float(fog["fogstart"]) == pytest.approx(profile.fog_start_hu)
    assert float(cam["fogend"]) == float(fog["fogend"]) == pytest.approx(26000.0)
    # 3D skybox uses skybox-only blend material and emits skybox conifers/tree-cards + tools/toolsclip.
    sky_solids = [s for s in doc.world.solids if s.visgroup_id == 7]
    sky_mats = {side.material for s in sky_solids for side in s.sides if side.displacement is not None}
    assert sky_mats == {"generic/l01/blend_rocklayered01grass_01skybox"}
    sky_props = [e for e in doc.entities if e.classname == "prop_static" and e.visgroup_id == 7]
    assert sky_props
    assert any("skybox_cheap.mdl" in dict(e.properties)["model"] for e in sky_props)
    assert any(side.material == "tools/toolsclip" for s in doc.world.solids for side in s.sides)


def test_coast_skybox_ring_has_no_straight_rock_seam_and_continues_bay_water_smoothly() -> None:
    from core import ProjectState, TerrainSettings, TerrainStyle
    from core.random_variant import generate_random_layout
    from ui.mesh_3d import build_water_mesh

    base = ProjectState(
        map_name="coast_seam_check",
        map_width_hu=22528.0,
        map_height_hu=16384.0,
        seed=620507,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=2176.0,
            floor_detail_hu=176.0,
            resource_barracks_pad_radius_hu=896.0,
        ),
    )
    state = generate_random_layout(base, 620507)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    field = terrain.heightfield
    wl = float(terrain.water_level_hu)
    ring = generate_skybox_ring(
        field,
        seed=state.seed,
        water_level_hu=wl,
        open_water_edges=terrain.open_water_edges,
    )

    # 1. Continuous normals across adjacent skybox tiles (eliminates faceted tile creases).
    by_coord = {(tile.col, tile.row): tile for tile in ring.tiles}
    for (col, row), tile in by_coord.items():
        assert tile.normals is not None and tile.normals.shape == (5, 5, 3)
        east = by_coord.get((col + 1, row))
        if east is not None and east.normals is not None:
            assert np.allclose(tile.normals[:, -1, :], east.normals[:, 0, :], atol=1e-6)
        north = by_coord.get((col, row + 1))
        if north is not None and north.normals is not None:
            assert np.allclose(tile.normals[-1, :, :], north.normals[0, :, :], atol=1e-6)

    # 2. West border on Coast: submerged bay stays underwater (no cliff wall out of water),
    #    and gentle grassy areas have low rock alpha (no forced 255 white rock stripe).
    hx = field.world_width_hu / 2.0
    west_r1 = [
        t for t in ring.tiles
        if t.ring_index == 1
        and abs(t.max_x_hu - (-ring.inner_half_x_hu)) < 1e-3
        and t.min_y_hu >= -ring.inner_half_y_hu - 1.0
        and t.max_y_hu <= ring.inner_half_y_hu + 1.0
    ]
    assert west_r1
    checked_bay = 0
    low_alpha_land = 0
    for tile in west_r1:
        ymid = 0.5 * (tile.min_y_hu + tile.max_y_hu)
        z_edge = field.sample_world(-hx, ymid)
        if z_edge < wl - 40.0:
            checked_bay += 1
            assert float(tile.heights_hu[2, :].max()) < wl - 5.0
            assert int(tile.alpha_0_255[2, :].max()) == 0
        elif z_edge > wl + 80.0:
            # No forced 255 white rock stripe on Coast Ring-1 tiles.
            assert int(tile.alpha_0_255[2, :].max()) < 250
            if int(tile.alpha_0_255[2, 2]) < 64:
                low_alpha_land += 1
    assert checked_bay >= 1 and low_alpha_land >= 1

    # 3. 3D water mesh shares exact continuous depths along the map boundary (zero rectangular color jump).
    water = build_water_mesh(state, field)
    assert water is not None
    verts = water.vertices
    west_verts = verts[np.abs(verts[:, 0] - (-hx)) < 1e-2]
    assert west_verts.shape[0] > 32
    by_y: dict[float, list[float]] = {}
    for row in west_verts:
        by_y.setdefault(round(float(row[1]), 1), []).append(float(row[3]))
    assert max(max(ds) - min(ds) for ds in by_y.values()) < 1e-4


def test_skybox_ring_welds_flush_at_exact_map_border_and_avoids_sea_facing_wall() -> None:
    from core import ProjectState, TerrainSettings, TerrainStyle
    from core.random_variant import generate_random_layout

    base = ProjectState(
        map_name="coast_wall_check",
        map_width_hu=22528.0,
        map_height_hu=16384.0,
        seed=891714,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=1280.0,
            floor_detail_hu=0.0,
            resource_barracks_pad_radius_hu=896.0,
        ),
    )
    state = generate_random_layout(base, 891714)
    terrain = generate_terrain(state)
    field = terrain.heightfield
    wl = float(terrain.water_level_hu)
    ring = generate_skybox_ring(
        field,
        seed=state.seed,
        water_level_hu=wl,
        open_water_edges=terrain.open_water_edges,
    )
    hx = field.world_width_hu / 2.0
    # 1. Ring-1 vertex column #1 lands directly on x = -hx (0.0 HU vertical seam offset at tile vertices).
    west_r1 = [
        t for t in ring.tiles
        if t.ring_index == 1
        and abs(t.max_x_hu - (-ring.inner_half_x_hu)) < 1e-3
        and t.min_y_hu >= -ring.inner_half_y_hu - 1.0
        and t.max_y_hu <= ring.inner_half_y_hu + 1.0
    ]
    assert west_r1
    for tile in west_r1:
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, 5)
        assert xs[3] == pytest.approx(-hx, abs=1e-4)
        ys = np.linspace(tile.min_y_hu, tile.max_y_hu, 5)
        expected = np.array([field.sample_world(-hx, float(y)) for y in ys])
        assert np.allclose(tile.heights_hu[:, 3], expected, atol=1.0)

    # 2. Far west flank (-hx - 4096) rises gently from ocean into coastal headlands — no sheer sea-facing wall!
    ys_scan = np.linspace(-field.world_height_hu / 2.0, 0.0, 33)
    zs_flank = ring.sample_heights(np.full_like(ys_scan, -hx - 4096.0), ys_scan)
    step_y = float(ys_scan[1] - ys_scan[0])
    max_seaward_slope_deg = float(np.degrees(np.arctan(np.max(np.abs(np.diff(zs_flank))) / step_y)))
    assert max_seaward_slope_deg < 35.0
