"""Tests for the deterministic 1:16 3D-skybox mountain ring and chamber (D-139)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from core import HeightField, ReplaceTerrain, generate_terrain, load_project
from core.terrain.skybox_ring import (
    SKYBOX_INNER_MID_POWER,
    SKYBOX_OUTER_POWER,
    SKYBOX_PROP_MAX_CONVEXITY_HU,
    SKYBOX_PROP_MAX_SLOPE_DEGREES,
    SkyboxPropPlacement,
    SkyboxRingResult,
    SkyboxRingSettings,
    SkyboxRingTile,
    apply_outer_terrain_lip,
    generate_skybox_ring,
)
from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
from source.skybox_3d import (
    DISP_FLAGS_NO_COLLISION,
    SKYBOX_INNER_LIGHTMAP_SCALE,
    SKYBOX_INNER_TEXTURE_SCALE,
    SKYBOX_LIGHTMAP_SCALE,
    SKYBOX_MID_LIGHTMAP_SCALE,
    SKYBOX_MID_TEXTURE_SCALE,
    SKYBOX_SCALE,
    SKYBOX_TEXTURE_SCALE,
    WORLD_BOUND_HU,
    build_skybox_3d,
    compute_skybox_blend_alphas,
    filter_skybox_props,
    is_valid_skybox_tree_site,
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

    # Every adjacent pair of tiles must share identical heights along their common edge,
    # including collinear T-junction vertices across power-3 (Ring 2) <-> power-2 (Ring 3) seams.
    by_coord = {(tile.col, tile.row): tile for tile in first.tiles}
    seams_checked = 0

    def _assert_edge_sewn(edge_a: np.ndarray, edge_b: np.ndarray, atol: float = 1e-9) -> None:
        if edge_a.shape == edge_b.shape:
            assert np.allclose(edge_a, edge_b, atol=atol)
        elif edge_a.shape[0] == 2 * edge_b.shape[0] - 1:
            assert np.allclose(edge_a[::2], edge_b, atol=atol)
            assert np.allclose(edge_a[1::2], 0.5 * (edge_a[:-2:2] + edge_a[2::2]), atol=atol)
        else:
            assert edge_b.shape[0] == 2 * edge_a.shape[0] - 1
            assert np.allclose(edge_b[::2], edge_a, atol=atol)
            assert np.allclose(edge_b[1::2], 0.5 * (edge_b[:-2:2] + edge_b[2::2]), atol=atol)

    for (col, row), tile in by_coord.items():
        east = by_coord.get((col + 1, row))
        if east is not None:
            _assert_edge_sewn(tile.heights_hu[:, -1], east.heights_hu[:, 0])
            seams_checked += 1
        north = by_coord.get((col, row + 1))
        if north is not None:
            _assert_edge_sewn(tile.heights_hu[-1, :], north.heights_hu[0, :])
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
        dim = tile.heights_hu.shape[0]
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, dim)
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
    assert sky3d.underlay_brush_count == 1
    assert len(sky3d.solids) == 187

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

    # Inner/mid displacement solids use finer power 3 (9x9) and outer Ring 3 uses power 2 (5x5),
    # all with flags=14 (no collision), coarse lightmapscale, and ring-matched UV scales.
    disp_sides = [side for solid in sky3d.solids for side in solid.sides if side.displacement is not None]
    assert len(disp_sides) == 180
    expected_scales = {1: SKYBOX_INNER_TEXTURE_SCALE, 2: SKYBOX_MID_TEXTURE_SCALE, 3: SKYBOX_TEXTURE_SCALE}
    expected_lightmaps = {1: SKYBOX_INNER_LIGHTMAP_SCALE, 2: SKYBOX_MID_LIGHTMAP_SCALE, 3: SKYBOX_LIGHTMAP_SCALE}
    for tile, side in zip(sky3d.ring.tiles, disp_sides, strict=True):
        assert side.displacement is not None
        expected_power = SKYBOX_INNER_MID_POWER if tile.ring_index <= 2 else SKYBOX_OUTER_POWER
        assert side.displacement.power == expected_power
        assert side.displacement.flags == DISP_FLAGS_NO_COLLISION
        assert side.lightmapscale == expected_lightmaps[tile.ring_index]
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
    assert len(sky_solids) == 187

    sky_cams = [entity for entity in doc.entities if entity.classname == "sky_camera"]
    fogs = [entity for entity in doc.entities if entity.classname == "env_fog_controller"]
    assert len(sky_cams) == 1
    assert len(fogs) == 1
    assert names[sky_cams[0].visgroup_id] == "3D-Skybox"
    cam_props = dict(sky_cams[0].properties)
    fog_props = dict(fogs[0].properties)
    assert cam_props["fogcolor"] == fog_props["fogcolor"]
    assert float(cam_props["fogstart"]) == pytest.approx(float(fog_props["fogstart"]))
    assert float(cam_props["fogend"]) == pytest.approx(float(fog_props["fogend"]))
    assert fog_props["fogenable"] == "1"
    assert fog_props["spawnflags"] == "1"
    assert int(fog_props["farz"]) >= 49152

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
    # Steep closed borders reach full rock while open vista valleys blend cleanly to grass.
    for name, edge in edge_map.items():
        assert float(edge.max()) == pytest.approx(1.0, abs=1e-6)
        if name == open_edge:
            assert float(edge.min()) < 0.25
    doc = build_empires_starter_document(state, terrain, profile).require_document()
    fog = dict(next(e for e in doc.entities if e.classname == "env_fog_controller").properties)
    cam = dict(next(e for e in doc.entities if e.classname == "sky_camera").properties)
    ring = generate_skybox_ring(
        terrain.heightfield,
        seed=state.seed,
        openings=openings,
        border_alpha_field=surface.alpha_mask,
    )
    # Across every Ring-1 vertex landing on dist_out == 0 (±half_x / ±half_y), 3D-skybox alpha
    # matches the main-map alpha seamlessly (zero rectangular rock/grass color jump).
    hx = terrain.heightfield.world_width_hu / 2.0
    hy = terrain.heightfield.world_height_hu / 2.0
    max_border_alpha_diff = 0.0
    checked_border_verts = 0
    for tile in ring.tiles:
        if tile.ring_index != 1:
            continue
        dim = tile.alpha_0_255.shape[0]
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, dim)
        ys = np.linspace(tile.min_y_hu, tile.max_y_hu, dim)
        for iy, yv in enumerate(ys):
            for ix, xv in enumerate(xs):
                on_x = abs(abs(xv) - hx) < 1e-3 and abs(yv) <= hy + 1e-3
                on_y = abs(abs(yv) - hy) < 1e-3 and abs(xv) <= hx + 1e-3
                if on_x or on_y:
                    main_a = float(surface.alpha_mask.sample_world(float(np.clip(xv, -hx, hx)), float(np.clip(yv, -hy, hy))))
                    sky_a = float(tile.alpha_0_255[iy, ix]) / 255.0
                    max_border_alpha_diff = max(max_border_alpha_diff, abs(sky_a - main_a))
                    checked_border_verts += 1
    assert checked_border_verts >= 100
    assert max_border_alpha_diff <= 0.08
    map_diag = float(np.hypot(terrain.heightfield.world_width_hu, terrain.heightfield.world_height_hu))
    sky_outer_radius = float(np.hypot(ring.outer_half_x_hu, ring.outer_half_y_hu))
    assert cam["fogcolor"] == fog["fogcolor"] == profile.fog_color
    assert fog["fogblend"] == cam["fogblend"] == "1"
    assert fog["fogcolor2"] == cam["fogcolor2"] != fog["fogcolor"]
    assert float(fog["fogstart"]) >= profile.fog_start_hu
    assert 16000.0 <= float(fog["fogend"]) <= 28000.0
    assert float(fog["fogend"]) >= float(fog["fogstart"]) + 10000.0
    assert 0.75 <= float(fog["fogmaxdensity"]) <= 0.88
    assert float(cam["fogmaxdensity"]) == pytest.approx(float(fog["fogmaxdensity"]))
    assert float(cam["fogstart"]) == pytest.approx(float(fog["fogstart"]))
    assert float(cam["fogend"]) == pytest.approx(float(fog["fogend"]))
    # 3D skybox uses shader-matched skybox blend material and emits skybox conifers/tree-cards + tools/toolsclip.
    from source.skybox_3d import SKYBOX_TERRAIN_MATERIAL
    from source.terrain_materials import SEAMLESS_CLIFF_GRASS_SKYBOX_FOREST_MATERIAL

    sky_solids = [s for s in doc.world.solids if s.visgroup_id == 7]
    sky_mats = {side.material for s in sky_solids for side in s.sides if side.displacement is not None}
    assert sky_mats == {SKYBOX_TERRAIN_MATERIAL, SEAMLESS_CLIFF_GRASS_SKYBOX_FOREST_MATERIAL}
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

    # 1. Continuous normals across adjacent skybox tiles (including power-3 <-> power-2 boundaries).
    by_coord = {(tile.col, tile.row): tile for tile in ring.tiles}
    for (col, row), tile in by_coord.items():
        dim = tile.heights_hu.shape[0]
        assert tile.normals is not None and tile.normals.shape == (dim, dim, 3)
        east = by_coord.get((col + 1, row))
        if east is not None and east.normals is not None:
            a, b = tile.normals[:, -1, :], east.normals[:, 0, :]
            if a.shape == b.shape:
                assert np.allclose(a, b, atol=1e-6)
            elif a.shape[0] == 2 * b.shape[0] - 1:
                assert np.allclose(a[::2], b, atol=1e-6)
            else:
                assert np.allclose(b[::2], a, atol=1e-6)
        north = by_coord.get((col, row + 1))
        if north is not None and north.normals is not None:
            a, b = tile.normals[-1, :, :], north.normals[0, :, :]
            if a.shape == b.shape:
                assert np.allclose(a, b, atol=1e-6)
            elif a.shape[0] == 2 * b.shape[0] - 1:
                assert np.allclose(a[::2], b, atol=1e-6)
            else:
                assert np.allclose(b[::2], a, atol=1e-6)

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
    # 1. Ring-1 vertex column #3 lands on x = -hx:
    #    - submerged bays weld flush (0 HU gap),
    #    - low flat coastal meadows use the hidden sightline lip (-default_lip_drop),
    #    - tall coastal rock cliffs weld flush (0 HU drop; no hidden-lip moat behind high cliffs!).
    west_r1 = [
        t for t in ring.tiles
        if t.ring_index == 1
        and abs(t.max_x_hu - (-ring.inner_half_x_hu)) < 1e-3
        and t.min_y_hu >= -ring.inner_half_y_hu - 1.0
        and t.max_y_hu <= ring.inner_half_y_hu + 1.0
    ]
    assert west_r1
    default_lip_drop = SkyboxRingSettings().hidden_lip_drop_hu
    checked_low_dry = 0
    checked_high_cliff = 0
    checked_wet = 0
    for tile in west_r1:
        dim = tile.heights_hu.shape[0]
        border_col = (dim - 1) * 3 // 4
        xs = np.linspace(tile.min_x_hu, tile.max_x_hu, dim)
        assert xs[border_col] == pytest.approx(-hx, abs=1e-4)
        ys = np.linspace(tile.min_y_hu, tile.max_y_hu, dim)
        expected = np.array([field.sample_world(-hx, float(y)) for y in ys])
        actual = tile.heights_hu[:, border_col]
        for z_act, z_exp in zip(actual, expected, strict=True):
            if z_exp <= wl - 12.0:
                checked_wet += 1
                assert z_act == pytest.approx(z_exp, abs=1.0)
            elif wl + 56.0 <= z_exp <= wl + 300.0:
                checked_low_dry += 1
                assert z_act == pytest.approx(z_exp - default_lip_drop, abs=1.5)
            elif z_exp >= wl + 680.0:
                checked_high_cliff += 1
                assert z_act == pytest.approx(z_exp, abs=1.5)
    assert checked_wet >= 1 and checked_high_cliff >= 1 and (checked_low_dry >= 1 or checked_high_cliff >= 4)

    # 2. Far west flank (-hx - 4096) rises gently from ocean into coastal headlands — no sheer sea-facing wall!
    ys_scan = np.linspace(-field.world_height_hu / 2.0, 0.0, 33)
    zs_flank = ring.sample_heights(np.full_like(ys_scan, -hx - 4096.0), ys_scan)
    step_y = float(ys_scan[1] - ys_scan[0])
    max_seaward_slope_deg = float(np.degrees(np.arctan(np.max(np.abs(np.diff(zs_flank))) / step_y)))
    assert max_seaward_slope_deg < 35.0


def test_outer_ring_eliminates_corrugated_extrapolation_and_uses_asymmetric_ridged_mountains() -> None:
    # Build a heightfield with strong periodic border corrugation ("Wellblech") to verify
    # that Ring 2-3 dissolves border ripples rather than projecting straight stripes outward.
    xs = np.linspace(-4096.0, 4096.0, 65)
    ys = np.linspace(-4096.0, 4096.0, 65)
    gx, gy = np.meshgrid(xs, ys)
    corrugated = 500.0 + 220.0 * np.sin(gy / 380.0)
    field = HeightField(values=corrugated, world_width_hu=8192.0, world_height_hu=8192.0)

    ring = generate_skybox_ring(field, seed=2026)

    # Sample east Ring 2-3 at two radial distances: correlation with the border sine wave must vanish.
    y_probe = np.linspace(-3500.0, 3500.0, 49)
    border_wave = np.sin(y_probe / 380.0)
    far_z = ring.sample_heights(np.full_like(y_probe, 4096.0 + 4200.0), y_probe)
    corr = abs(float(np.corrcoef(border_wave, far_z)[0, 1]))
    assert corr < 0.35

    # Verify asymmetry: opposing azimuth profiles are not mirrored symmetric cone pyramids.
    east_prof = ring.sample_heights(np.linspace(5200.0, 18000.0, 32), np.zeros(32))
    west_prof = ring.sample_heights(-np.linspace(5200.0, 18000.0, 32), np.zeros(32))
    assert float(np.mean(np.abs(east_prof - west_prof))) > 150.0


def test_hidden_lip_outer_terrain_rolloff_and_skybox_delayed_rise() -> None:
    field = HeightField(values=np.full((33, 33), 600.0, dtype=np.float64), world_width_hu=8192.0, world_height_hu=8192.0)
    lipped = apply_outer_terrain_lip(field, lip_width_hu=384.0, lip_drop_hu=40.0, seed=7)

    # Interior gameplay plateau stays completely untouched.
    assert np.allclose(lipped.values[8:-8, 8:-8], 600.0, atol=1e-6)
    # Outermost border gently rolls down into a natural lip.
    assert float(lipped.values[0, 16]) < 575.0
    assert float(lipped.values[0, 16]) > 540.0

    # 3D skybox starts strictly below the lip edge at ±half_x and only rises above it further out.
    ring = generate_skybox_ring(lipped, seed=7)
    edge_z = float(lipped.sample_world(4096.0, 0.0))
    sky_at_edge = float(ring.sample_heights(np.array([4096.0]), np.array([0.0]))[0])
    sky_just_out = float(ring.sample_heights(np.array([4096.0 + 256.0]), np.array([0.0]))[0])
    sky_far_max = float(ring.max_z_hu)
    assert sky_at_edge < edge_z - 20.0
    assert sky_just_out < edge_z - 15.0
    assert sky_far_max > edge_z + 2000.0


def test_skybox_3d_slope_blend_alpha_and_curvature_tree_filter_and_auto_horizon_fog() -> None:
    # 1. Slope-based blend alpha: flat tile stays grassy (low alpha), steep cliff tile turns rocky (high alpha).
    flat_tile = SkyboxRingTile(
        col=0, row=0, ring_index=2,
        min_x_hu=0.0, max_x_hu=4096.0, min_y_hu=0.0, max_y_hu=4096.0,
        heights_hu=np.full((5, 5), 500.0, dtype=np.float64),
        alpha_0_255=np.zeros((5, 5), dtype=np.uint8),
        normals=None,
    )
    steep_z = np.tile(np.linspace(0.0, 4200.0, 5), (5, 1))
    steep_tile = SkyboxRingTile(
        col=1, row=0, ring_index=2,
        min_x_hu=0.0, max_x_hu=4096.0, min_y_hu=0.0, max_y_hu=4096.0,
        heights_hu=steep_z,
        alpha_0_255=np.zeros((5, 5), dtype=np.uint8),
        normals=None,
    )
    flat_alphas = compute_skybox_blend_alphas(flat_tile)
    steep_alphas = compute_skybox_blend_alphas(steep_tile)
    assert max(max(row) for row in flat_alphas) < 32
    assert min(min(row) for row in steep_alphas) >= 240

    # 2. Tree filter: accepts flat concave hollow, rejects sharp convex ridge crest and steep cliff.
    xs = np.linspace(-2048.0, 2048.0, 5)
    ys = np.linspace(-2048.0, 2048.0, 5)
    gx, gy = np.meshgrid(xs, ys)
    # Sharp peak at (0, 0) surrounded by much lower neighbors -> high positive convexity!
    ridge_heights = 1200.0 - 0.55 * np.hypot(gx, gy)
    ridge_tile = SkyboxRingTile(
        col=0, row=0, ring_index=1,
        min_x_hu=-2048.0, max_x_hu=2048.0, min_y_hu=-2048.0, max_y_hu=2048.0,
        heights_hu=ridge_heights,
        alpha_0_255=np.zeros((5, 5), dtype=np.uint8),
    )
    # Gentle concave hollow at (4096, 0)
    hollow_heights = 400.0 + 0.04 * np.hypot(gx, gy)
    hollow_tile = SkyboxRingTile(
        col=1, row=0, ring_index=1,
        min_x_hu=2048.0, max_x_hu=6144.0, min_y_hu=-2048.0, max_y_hu=2048.0,
        heights_hu=hollow_heights,
        alpha_0_255=np.zeros((5, 5), dtype=np.uint8),
    )
    synthetic_ring = SkyboxRingResult(
        tiles=(ridge_tile, hollow_tile),
        inner_half_x_hu=0.0, inner_half_y_hu=0.0,
        outer_half_x_hu=6144.0, outer_half_y_hu=2048.0,
        min_z_hu=0.0, max_z_hu=1200.0,
        props=(
            SkyboxPropPlacement("skybox_tree", 0, 0.0, 0.0, 1200.0, 0.0),
            SkyboxPropPlacement("skybox_tree", 1, 4096.0, 0.0, 400.0, 45.0),
        ),
    )
    assert not is_valid_skybox_tree_site(synthetic_ring, 0.0, 0.0)
    assert is_valid_skybox_tree_site(synthetic_ring, 4096.0, 0.0)
    kept = filter_skybox_props(synthetic_ring)
    assert len(kept) == 1 and kept[0].x_hu == pytest.approx(4096.0)

    # 3. Full canyon skybox_3d: every emitted prop passes slope + curvature filter,
    #    skybox displacements show real rock/grass blend contrast, and auto_horizon_fog syncs sky_camera.
    state, terrain = _canyon_project()
    faces = {s: np.full((32, 32, 3), (176, 188, 202), dtype=np.uint8) for s in ("ft", "bk", "lf", "rt")}
    sky3d = build_skybox_3d(
        terrain.heightfield,
        seed=state.seed,
        ids=DeterministicIdAllocator(first_id=2000),
        material="generic/l01/blend_rocklayered01grass_01",
        visgroup_id=7,
        fog_enabled=True,
        fog_color="10 10 10",
        fog_start_hu=4000.0,
        fog_end_hu=28000.0,
        sun_yaw_degrees=135.0,
        skybox_faces=faces,
        auto_horizon_fog=True,
    )
    cam = dict(sky3d.sky_camera.properties)
    assert cam["fogcolor"] == "176 188 202"
    assert cam["fogblend"] == "1"
    assert float(cam["fogstart"]) == pytest.approx(4000.0)
    assert float(cam["fogend"]) == pytest.approx(28000.0)

    # Displacements have both grassy (< 80) and rocky (> 190) blend alpha values across the ring.
    all_alphas = [
        a
        for solid in sky3d.solids
        for side in solid.sides
        if side.displacement is not None and side.displacement.alphas is not None
        for row in side.displacement.alphas
        for a in row
    ]
    assert min(all_alphas) < 80 and max(all_alphas) > 190
    assert sky3d.prop_entities
    # Every kept prop satisfies both slope <= max and convexity <= max on the ring.
    for prop in filter_skybox_props(sky3d.ring):
        assert is_valid_skybox_tree_site(
            sky3d.ring,
            prop.x_hu,
            prop.y_hu,
            max_slope_deg=SKYBOX_PROP_MAX_SLOPE_DEGREES,
            max_convexity_hu=SKYBOX_PROP_MAX_CONVEXITY_HU,
        )


def test_border_corrugation_dissolves_completely_within_512_hu_and_no_moat_behind_cliffs() -> None:
    from core import ProjectState, TerrainSettings, TerrainStyle
    from core.random_variant import LayoutGenerationOptions, SpawnOrientation, generate_random_layout
    from core.terrain.skybox_ring import BORDER_DISSOLVE_DIST_HU, build_skybox_ring_preview_patches

    # 1. Border ripple corrugation must dissolve completely by dist_out == 512 HU (zero Wellblech past 512 HU).
    xs = np.linspace(-4096.0, 4096.0, 65)
    ys = np.linspace(-4096.0, 4096.0, 65)
    _gx, gy = np.meshgrid(xs, ys)
    corrugated = 500.0 + 240.0 * np.sin(gy / 320.0)
    field_corr = HeightField(values=corrugated, world_width_hu=8192.0, world_height_hu=8192.0)
    ring_corr, _patches = build_skybox_ring_preview_patches(field_corr, seed=833223)

    y_probe = np.linspace(-3500.0, 3500.0, 65)
    wave = np.sin(y_probe / 320.0)
    # Exact match at dist_out == 0 (within hidden lip tolerance on flat-average field)
    z_near = ring_corr.sample_heights(np.full_like(y_probe, 4096.0 + BORDER_DISSOLVE_DIST_HU + 128.0), y_probe)
    corr_640 = abs(float(np.corrcoef(wave, z_near)[0, 1]))
    assert corr_640 < 0.25

    # 2. Canyon (#833223): high rock cliffs rise directly into alpine mountain massifs (no green moat drop!).
    state_c, terrain_c = _canyon_project()
    field_c = terrain_c.heightfield
    ring_c = generate_skybox_ring(field_c, seed=state_c.seed)
    hy_c = field_c.world_height_hu / 2.0
    # Sample along closed south border outside any vista opening: outer 1024..3584 HU stays elevated above rim.
    x_scan = np.linspace(-field_c.world_width_hu * 0.35, field_c.world_width_hu * 0.35, 17)
    rim_south = np.array([field_c.sample_world(float(x), -hy_c) for x in x_scan])
    out_south_2k = ring_c.sample_heights(x_scan, np.full_like(x_scan, -hy_c - 2048.0))
    out_south_4k = ring_c.sample_heights(x_scan, np.full_like(x_scan, -hy_c - 4096.0))
    assert float(np.median(out_south_2k)) >= float(np.median(rim_south)) - 120.0
    assert float(np.median(out_south_4k)) > float(np.median(rim_south)) + 250.0

    # 3. Coast (#833223): open-ocean side stays strictly submerged seabed (zero green ramps in ocean),
    #    and clustered skybox trees stay strictly dry (never in water).
    base_coast = ProjectState(
        map_name="coast_833223_check",
        map_width_hu=22528.0,
        map_height_hu=16384.0,
        seed=833223,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=1280.0,
            floor_detail_hu=0.0,
            resource_barracks_pad_radius_hu=896.0,
        ),
    )
    state_coast = generate_random_layout(
        base_coast, 833223, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.DIAGONAL_NW_SE)
    )
    terrain_coast = generate_terrain(state_coast)
    field_coast = terrain_coast.heightfield
    wl = float(terrain_coast.water_level_hu)
    ring_coast = generate_skybox_ring(
        field_coast,
        seed=833223,
        water_level_hu=wl,
        open_water_edges=terrain_coast.open_water_edges,
    )
    hy_co = field_coast.world_height_hu / 2.0
    hx_co = field_coast.world_width_hu / 2.0
    sea_xs = np.linspace(-hx_co, hx_co, 33)
    for dy in (256.0, 1024.0, 4096.0, 12000.0):
        sea_zs = ring_coast.sample_heights(sea_xs, np.full_like(sea_xs, -hy_co - dy))
        assert float(sea_zs.max()) < wl - 10.0

    # Every placed skybox tree on Coast sits strictly dry well above water level.
    assert ring_coast.props
    for prop in ring_coast.props:
        assert prop.z_hu >= wl + 80.0
        assert prop.y_hu > -hy_co


@pytest.mark.parametrize("open_edges", [("south",), ("north",), ("west",), ("east",), ("south", "east"), ("north", "south")])
def test_skybox_ocean_covers_every_submerged_tile_outside_the_map(open_edges) -> None:
    """The coastline continues past the map corners: no bare seabed wedge beside a closed edge."""

    half = 4096.0
    xs = np.linspace(-half, half, 33)
    gx, gy = np.meshgrid(xs, xs)
    toward = {"south": -gy, "north": gy, "west": -gx, "east": gx}
    sea = np.max([toward[edge] for edge in open_edges], axis=0)
    field = HeightField(np.clip(600.0 - 0.25 * (sea + half), 0.0, 600.0) - 60.0, 2 * half, 2 * half)
    water_level = 200.0
    geometry = build_skybox_3d(
        field,
        seed=5,
        ids=DeterministicIdAllocator(first_id=1),
        material="common/terrain/blend_grass01a_rock01a",
        visgroup_id=7,
        fog_enabled=False,
        fog_color="180 190 200",
        fog_start_hu=4000.0,
        fog_end_hu=28000.0,
        include_props=False,
        water_level_hu=water_level,
        open_water_edges=open_edges,
        water_material="nature/sea_water",
    )
    from source.terrain_materials import custom_terrain_vmt_text
    from source.water_cubemap import is_cheap_water_vmt, skybox_water_material_name_for

    expected_cheap_water = skybox_water_material_name_for("nature/sea_water", "180 190 200")
    cheap_vmt = custom_terrain_vmt_text(expected_cheap_water)
    assert cheap_vmt is not None and is_cheap_water_vmt(cheap_vmt)
    boxes = []
    for solid in geometry.solids:
        if any(side.material == expected_cheap_water for side in solid.sides):
            points = [point for side in solid.sides for point in side.plane]
            boxes.append((min(p.x for p in points), max(p.x for p in points), min(p.y for p in points), max(p.y for p in points)))
    for index, a in enumerate(boxes):
        for b in boxes[index + 1 :]:
            overlap = min(a[1], b[1]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[2], b[2])
            assert min(overlap) <= 1e-6, (a, b)
    for tile in geometry.ring.tiles:
        if float(tile.heights_hu.max()) >= water_level:
            continue
        cx = 0.5 * (tile.min_x_hu + tile.max_x_hu) / SKYBOX_SCALE
        cy = 0.5 * (tile.min_y_hu + tile.max_y_hu) / SKYBOX_SCALE
        if max(abs(cx), abs(cy)) * SKYBOX_SCALE <= half:
            continue
        assert any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, x1, y0, y1 in boxes), (cx, cy)


def test_skybox_3d_inner_ring_power_options_reject_power4_and_undivided_fog() -> None:
    """Inner seam ring allows Power 2/3 with flags=14 (no collision), rejects Power 4 (disables VBSP PHYSDISP), and keeps undivided sky_camera fog."""
    from core import CoreError, SetSkybox3DSettings
    from source.skybox_assets import starter_profile_for_state

    canyon_state, terrain = _canyon_project()
    with pytest.raises(CoreError):
        SetSkybox3DSettings(enabled=True, ridge_scale=1.25, inner_power=4).apply(canyon_state)
    with pytest.raises(ValueError):
        SkyboxRingSettings(inner_ring_power=4)

    base = SetSkybox3DSettings(enabled=True, ridge_scale=1.25, inner_power=2).apply(canyon_state)
    field = terrain.heightfield
    ring_settings = SkyboxRingSettings(inner_ring_power=2)
    geometry = build_skybox_3d(
        field,
        seed=base.seed,
        ids=DeterministicIdAllocator(first_id=1),
        material="common/terrain/blend_grass01a_rock01a",
        visgroup_id=7,
        fog_enabled=True,
        fog_color="180 190 200",
        fog_start_hu=6400.0,
        fog_end_hu=32000.0,
        ring_settings=ring_settings,
        include_props=False,
    )
    ring1_tiles = [t for t in geometry.ring.tiles if t.ring_index == 1]
    ring2_tiles = [t for t in geometry.ring.tiles if t.ring_index == 2]
    assert ring1_tiles and all(t.power == 2 and t.heights_hu.shape == (5, 5) for t in ring1_tiles)
    assert ring2_tiles and all(t.power == 3 and t.heights_hu.shape == (9, 9) for t in ring2_tiles)

    disp_faces = [s for solid in geometry.solids for s in solid.sides if s.displacement is not None]
    assert disp_faces
    assert all(s.displacement.power in (2, 3) for s in disp_faces)
    assert all(s.displacement.flags == DISP_FLAGS_NO_COLLISION for s in disp_faces)

    # Full starter export: sky_camera fog matches env_fog_controller undivided & farz >= 49152.
    profile = starter_profile_for_state(base, prop_density=0.0)
    assert profile.enable_3d_skybox is True
    assert profile.skybox_3d_inner_power == 2
    vmf = build_empires_starter_document(base, terrain, profile=profile).require_document()
    fog_ent = next(e for e in vmf.entities if e.classname == "env_fog_controller")
    sky_cam = next(e for e in vmf.entities if e.classname == "sky_camera")
    fog_kv = dict(fog_ent.properties)
    sky_kv = dict(sky_cam.properties)
    assert fog_kv["fogenable"] == "1"
    assert fog_kv["spawnflags"] == "1"
    assert float(fog_kv["farz"]) >= 49152.0
    assert sky_kv["fogstart"] == fog_kv["fogstart"]
    assert sky_kv["fogend"] == fog_kv["fogend"]


def test_skybox_3d_settings_command_serialization_and_disable() -> None:
    from core import SetSkybox3DSettings, project_from_dict, project_to_dict
    from source.skybox_assets import starter_profile_for_state

    default_state, terrain = _canyon_project()
    default_dict = project_to_dict(default_state)
    assert "skybox_3d_enabled" not in default_dict
    assert "skybox_3d_ridge_scale" not in default_dict
    assert "skybox_3d_inner_power" not in default_dict

    updated = SetSkybox3DSettings(enabled=False, ridge_scale=1.6, inner_power=2).apply(default_state)
    payload = project_to_dict(updated)
    assert payload["skybox_3d_enabled"] is False
    assert payload["skybox_3d_ridge_scale"] == pytest.approx(1.6)
    assert payload["skybox_3d_inner_power"] == 2
    restored = project_from_dict(payload)
    assert restored.skybox_3d_enabled is False
    assert restored.skybox_3d_ridge_scale == pytest.approx(1.6)
    assert restored.skybox_3d_inner_power == 2

    # Legacy saved projects with inner_power=4 gracefully clamp to 3 on load.
    legacy_payload = dict(payload)
    legacy_payload["skybox_3d_inner_power"] = 4
    assert project_from_dict(legacy_payload).skybox_3d_inner_power == 3

    profile = starter_profile_for_state(updated, prop_density=0.0)
    assert profile.enable_3d_skybox is False
    vmf = build_empires_starter_document(updated, terrain, profile=profile).require_document()
    assert not any(e.classname == "sky_camera" for e in vmf.entities)
    fog_ent = next(e for e in vmf.entities if e.classname == "env_fog_controller")
    fog_kv = dict(fog_ent.properties)
    assert fog_kv["fogenable"] == "1"
    assert fog_kv["spawnflags"] == "1"
    assert float(fog_kv["farz"]) >= 49152.0


def test_skybox_seam_c1_slope_and_green_plateau_alpha_continuity() -> None:
    """Verify: (1) flat green rim plateaus stay grassy across dist_out == 0 with zero brown frame,
    (2) steep walls hitting the border continue climbing with C1 slope continuity (no 0-deg shelf),
    and (3) high plateaus flanking a VistaOpening weld flush with no downward border trench."""
    from dataclasses import replace
    from core import (
        Base,
        EndpointKind,
        Faction,
        Point2D,
        ProjectState,
        Resource,
        Route,
        RouteEndpoint,
        RouteType,
        TerrainSettings,
        TerrainStyle,
    )
    from source.empires_starter import _canyon_openings_for_state, starter_surface

    be = Base(Faction.BE, -4096.0, 0.0)
    nf = Base(Faction.NF, 4096.0, 0.0)
    res_be = Resource("res_be", -1536.0, -1536.0)
    res_nf = Resource("res_nf", 1536.0, 1536.0)
    main_route = Route(
        "r_main",
        RouteType.MAIN,
        (Point2D(-4096.0, 0.0), Point2D(0.0, 384.0), Point2D(4096.0, 0.0)),
        1024.0,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
        end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
    )
    side_be = Route(
        "r_side_be",
        RouteType.SIDE,
        (Point2D(-4096.0, 0.0), Point2D(-1536.0, -1536.0)),
        768.0,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
        end_endpoint=RouteEndpoint(EndpointKind.RESOURCE, "res_be"),
    )
    side_nf = Route(
        "r_side_nf",
        RouteType.SIDE,
        (Point2D(4096.0, 0.0), Point2D(1536.0, 1536.0)),
        768.0,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
        end_endpoint=RouteEndpoint(EndpointKind.RESOURCE, "res_nf"),
    )
    st = ProjectState(
        map_name="seam_c1_check",
        map_width_hu=12288.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=be,
        nf_base=nf,
        resources=(res_be, res_nf),
        routes=(main_route, side_be, side_nf),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1024.0,
            route_path_width_hu=512.0,
        ),
    )
    terrain = generate_terrain(st)
    st = replace(st, terrain_result=terrain)
    field = terrain.heightfield
    profile = EmpiresStarterProfile(prop_density=0.0, enable_3d_skybox=True)
    surface = starter_surface(st, field, profile)
    assert surface.alpha_mask is not None
    openings = _canyon_openings_for_state(st, field)
    ring = generate_skybox_ring(
        field,
        seed=st.seed,
        settings=SkyboxRingSettings(inner_ring_power=3),
        openings=openings,
        border_alpha_field=surface.alpha_mask,
    )
    hx = field.world_width_hu / 2.0
    hy = field.world_height_hu / 2.0

    # 1. Flat green rim plateau at East y=-2500 stays grassy (< 0.15) on BOTH sides of x = +hx.
    main_plateau_a = float(surface.alpha_mask.sample_world(hx, -2500.0))
    assert main_plateau_a < 0.15
    east_plateau_tile = next(
        t
        for t in ring.tiles
        if t.ring_index == 1 and t.min_x_hu <= hx <= t.max_x_hu and t.min_y_hu <= -2500.0 <= t.max_y_hu
    )
    dim = east_plateau_tile.alpha_0_255.shape[0]
    border_col = (dim - 1) // 4
    xs = np.linspace(east_plateau_tile.min_x_hu, east_plateau_tile.max_x_hu, dim)
    assert xs[border_col] == pytest.approx(hx, abs=1e-4)
    ys = np.linspace(east_plateau_tile.min_y_hu, east_plateau_tile.max_y_hu, dim)
    iy = int(np.argmin(np.abs(ys - (-2500.0))))
    assert float(east_plateau_tile.alpha_0_255[iy, border_col]) / 255.0 < 0.15

    # 2. Steep cliff wall hitting East border at y=0 continues climbing across dist_out == 0 (C1 continuity).
    z_edge = float(field.sample_world(hx, 0.0))
    z_out_256 = float(ring.sample_heights(np.array([hx + 256.0]), np.array([0.0]))[0])
    assert z_out_256 > z_edge + 120.0

    # 3. High plateau at North border flanking the vista opening (x=2000, y=+hy) welds flush
    #    and does not drop into a trench behind the rim.
    z_north_rim = float(field.sample_world(2000.0, hy))
    z_north_sky_0 = float(ring.sample_heights(np.array([2000.0]), np.array([hy]))[0])
    z_north_sky_512 = float(ring.sample_heights(np.array([2000.0]), np.array([hy + 512.0]))[0])
    assert abs(z_north_sky_0 - z_north_rim) <= 2.0
    assert z_north_sky_512 >= z_north_rim - 40.0
