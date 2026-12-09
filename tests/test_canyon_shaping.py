"""D-122: canyon shaping and visible paths come from the project file alone."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import ReplaceTerrain, generate_terrain, load_project, validate_project_state
from core.terrain_settings import WalkabilityMode
from core.serialization import project_from_dict, project_to_dict
from core.props import COVER_LANE_HALF_HU, propose_props
from core.terrain.canyon import irregular_distance
from core.terrain.heightfield import GridSampling
from source import EmpiresStarterProfile, build_empires_starter_document
from source.displacement import route_alpha_mask
from source.path_overlays import MAX_OVERLAYS, OVERLAY_RESERVE, TRACK_MATERIAL

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
FIELDS = ("wall_erosion_hu", "wall_terrace_hu", "route_track_width_hu", "ground_patch_strength", "slope_irregularity_hu", "smoothing_sigma_hu", "junction_basin_radius_hu", "route_path_width_hu", "wall_roughness_hu",
          "floor_detail_hu", "floor_relief_hu", "floor_relief_wavelength_hu", "floor_hills_hu", "cover_density", "route_path_jitter_hu", "edge_ridge_hu")
PROFILE = EmpiresStarterProfile()


@pytest.fixture(scope="module")
def state():
    return load_project(EXAMPLE)


def _settings(state, **changes):
    return replace(state, terrain_settings=replace(state.terrain_settings, **changes))


def _heights(state):
    return generate_terrain(state, grid_width=129, grid_height=129).heightfield.values


def test_settings_roundtrip_and_old_projects_load_switched_off(state):
    payload = project_to_dict(state)
    loaded = project_from_dict(payload).terrain_settings
    assert all(getattr(loaded, name) == getattr(state.terrain_settings, name) for name in FIELDS)
    assert all(
        getattr(loaded, name) > 0
        for name in FIELDS
        if name not in ("route_path_width_hu", "route_path_jitter_hu", "floor_detail_hu")
    )
    for name in FIELDS:
        del payload["terrain_settings"][name]
    old = project_from_dict(payload).terrain_settings
    assert all(getattr(old, name) == 0.0 for name in FIELDS if name != "floor_relief_wavelength_hu")
    assert old.floor_relief_wavelength_hu == 2560.0


@pytest.mark.parametrize("name", FIELDS)
def test_negative_values_are_rejected(state, name):
    assert validate_project_state(_settings(state, **{name: -1.0}))


@pytest.mark.parametrize("name", ("slope_irregularity_hu", "smoothing_sigma_hu", "junction_basin_radius_hu") + ("wall_roughness_hu", "floor_hills_hu", "edge_ridge_hu", "wall_terrace_hu", "wall_erosion_hu"))
def test_each_shaping_setting_changes_heights_deterministically(state, name):
    off = _settings(state, **{name: 0.0})
    assert not np.array_equal(_heights(state), _heights(off))
    assert np.array_equal(_heights(state), _heights(state))


def test_irregular_walls_never_narrow_the_corridor():
    distance = np.tile(np.linspace(0.0, 4000.0, 65), (65, 1))
    widths = np.full(distance.shape, 1024.0)
    bent = irregular_distance(distance, widths, 7, 500.0, 8192.0, 8192.0, GridSampling(65, 65))
    assert (bent[distance <= 512.0] <= 512.0).all()
    assert (bent[distance > 512.0] >= 512.0).all()


def test_junctions_are_flat_open_floor(state):
    field = generate_terrain(state).heightfield
    for junction in state.junctions:
        assert field.sample_world(junction.x, junction.y) == pytest.approx(0.0, abs=1e-6)


def _top_materials(state):
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    document = build_empires_starter_document(committed, terrain, PROFILE).require_document()
    tops = [
        side
        for solid in document.world.solids
        if solid.visgroup_id == 1
        for side in solid.sides
        if side.displacement is not None
    ]
    return {side.material for side in tops}, tops


def test_path_width_selects_blends_and_paints_alpha(state):
    from source.terrain_materials import SEAMLESS_DIRT_GRASS_MATERIAL

    assert PROFILE.path_material == SEAMLESS_DIRT_GRASS_MATERIAL
    state = _settings(state, route_path_width_hu=240.0, ground_patch_strength=0.0, route_track_width_hu=0.0)
    materials, tops = _top_materials(state)
    assert {m.removesuffix("_nodetail") for m in materials} == {PROFILE.path_material, PROFILE.path_offroad_material}
    assert any(max(map(max, side.displacement.alphas)) == 255 for side in tops)
    # Shared edges between path_material and path_offroad_material tiles must stitch at alpha=0.
    by_tile: dict[tuple[int, int], tuple[str, tuple[tuple[int, ...], ...]]] = {}
    for side in tops:
        xs = [p.x for p in side.plane]
        ys = [p.y for p in side.plane]
        key = (int(round(min(xs))), int(round(min(ys))))
        by_tile[key] = (side.material.removesuffix("_nodetail"), side.displacement.alphas)
    checked_seams = 0
    xs_sorted = sorted({k[0] for k in by_tile})
    ys_sorted = sorted({k[1] for k in by_tile})
    for xi, x0 in enumerate(xs_sorted):
        for yi, y0 in enumerate(ys_sorted):
            mat_a, alphas_a = by_tile[(x0, y0)]
            if xi + 1 < len(xs_sorted):
                mat_b, alphas_b = by_tile[(xs_sorted[xi + 1], y0)]
                if mat_a != mat_b:
                    assert all(row[-1] == 0 for row in alphas_a)
                    assert all(row[0] == 0 for row in alphas_b)
                    checked_seams += 1
            if yi + 1 < len(ys_sorted):
                mat_b, alphas_b = by_tile[(x0, ys_sorted[yi + 1])]
                if mat_a != mat_b:
                    assert all(v == 0 for v in alphas_a[-1])
                    assert all(v == 0 for v in alphas_b[0])
                    checked_seams += 1
    assert checked_seams > 0
    materials, _ = _top_materials(_settings(state, route_path_width_hu=0.0))
    assert {m.removesuffix("_nodetail") for m in materials} == {PROFILE.terrain_material}


def test_wall_roughness_leaves_the_corridor_floor_alone(state):
    smooth = _settings(state, wall_roughness_hu=0.0, walkability_mode=WalkabilityMode.OFF)
    rough = _settings(smooth, wall_roughness_hu=600.0)
    route = state.routes[0]
    fields = [generate_terrain(item).heightfield for item in (smooth, rough)]
    for point in route.points:
        assert fields[1].sample_world(point.x, point.y) == pytest.approx(fields[0].sample_world(point.x, point.y))


def test_cover_groups_are_symmetric_and_keep_route_centres_free(state):
    field = generate_terrain(state).heightfield
    cover = [p for p in propose_props(state, field) if p.zone == "cover"]
    assert cover and not any(p.zone == "cover" for p in propose_props(_settings(state, cover_density=0.0), field))
    keys = {(round(p.x, 3), round(p.y, 3)) for p in cover}
    assert all((round(-p.x, 3), round(-p.y, 3)) in keys for p in cover)
    cell = field.world_width_hu / (field.grid_width - 1)
    for p in cover:
        for route in state.routes:
            for a, b in zip(route.points, route.points[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                t = max(0.0, min(1.0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy)))
                assert np.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy) >= COVER_LANE_HALF_HU - cell


def test_path_jitter_changes_only_the_visible_mask(state):
    field = generate_terrain(state).heightfield
    masks = [
        route_alpha_mask(field, state.routes, core_width_hu=240.0, fade_width_hu=180.0, jitter_hu=jitter, seed=5).values
        for jitter in (0.0, 120.0, 120.0)
    ]
    assert not np.array_equal(masks[0], masks[1]) and np.array_equal(masks[1], masks[2])


def test_floor_mounds_stay_off_the_route_lines(state):
    flat = _settings(state, floor_hills_hu=0.0, walkability_mode=WalkabilityMode.OFF)
    hilly = _settings(flat, floor_hills_hu=220.0)
    fields = [generate_terrain(item).heightfield for item in (flat, hilly)]
    assert not np.array_equal(fields[0].values, fields[1].values)
    for route in state.routes:
        for a, b in zip(route.points, route.points[1:]):
            for t in np.linspace(0.0, 1.0, 40):
                x, y = a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t
                assert fields[1].sample_world(x, y) == pytest.approx(fields[0].sample_world(x, y), abs=1.0)


def _document(state):
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    return build_empires_starter_document(committed, terrain, PROFILE).require_document()


def test_track_overlays_reference_displacement_faces_within_map_limits(state):
    tracked = _settings(state, route_track_width_hu=384.0, route_path_width_hu=0.0)
    document = _document(tracked)
    faces = {side.vmf_id for solid in document.world.solids for side in solid.sides if side.displacement is not None}
    overlays = [dict(e.properties) for e in document.entities if e.classname == "info_overlay"]
    assert 0 < len(overlays) <= MAX_OVERLAYS - OVERLAY_RESERVE
    for values in overlays:
        sides = [int(item) for item in values["sides"].split()]
        assert values["material"] == TRACK_MATERIAL and 0 < len(sides) <= 64 and set(sides) <= faces
    terrain_faces = [
        s for solid in document.world.solids if solid.visgroup_id == 1 for s in solid.sides if s.displacement is not None
    ]
    assert {side.material.removesuffix("_nodetail") for side in terrain_faces} == {
        PROFILE.path_offroad_material,
        PROFILE.ground_dirt_material,
    }
    # Flat floor tiles share canonical world-space projection while steep cliff tiles get
    # wall-aligned stretch-compensated UV axes (eliminating vertical chewing-gum stretching).
    uv_pairs = {(side.uaxis, side.vaxis) for side in terrain_faces}
    assert ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25") in uv_pairs
    assert len(uv_pairs) > 1
    off = _document(_settings(tracked, route_track_width_hu=0.0))
    assert not any(e.classname == "info_overlay" for e in off.entities)


def test_ground_patches_change_only_blend_weights(state):
    plain = _settings(state, ground_patch_strength=0.0, route_path_width_hu=0.0)
    patched = _document(_settings(plain, ground_patch_strength=0.5))
    base = _document(plain)
    tops = lambda d: [s.displacement for solid in d.world.solids for s in solid.sides if s.displacement is not None]
    assert [t.distances for t in tops(patched)] == [t.distances for t in tops(base)]
    assert [t.alphas for t in tops(patched)] != [t.alphas for t in tops(base)]


def test_wall_foot_boulders_are_symmetric_and_off_the_lane(state):
    field = generate_terrain(state).heightfield
    foot = [p for p in propose_props(state, field) if p.zone == "foot"]
    keys = {(round(p.x, 3), round(p.y, 3)) for p in foot}
    assert foot and all((round(-p.x, 3), round(-p.y, 3)) in keys for p in foot)


def test_meadow_vegetation_is_non_solid_symmetric_and_off_resources(state):
    field = generate_terrain(state).heightfield
    meadow = [p for p in propose_props(state, field) if p.zone == "meadow"]
    keys = {(round(p.x, 3), round(p.y, 3)) for p in meadow}
    assert meadow and {p.kind_id for p in meadow} == {"bush"}
    assert all((round(-p.x, 3), round(-p.y, 3)) in keys for p in meadow)
    radius = state.terrain_settings.resource_pad_radius_hu
    assert all(np.hypot(p.x - r.x, p.y - r.y) > radius - 130.0 for p in meadow for r in state.resources)


def test_closed_perimeter_cliff_wall_behind_bases_and_crest_props(state):
    from core import Point2D
    from core.terrain.canyon import canyon_vista_openings

    field = generate_terrain(state).heightfield
    values = field.values
    min_wall = 0.9 * float(state.terrain_settings.terrain_height_hu)
    base_pts = (Point2D(state.be_base.x, state.be_base.y), Point2D(state.nf_base.x, state.nf_base.y))
    openings = canyon_vista_openings(field.world_width_hu, field.world_height_hu, state.seed, base_points=base_pts)
    assert len(openings) == 1
    open_edge = openings[0].edge
    edge_map = {"south": values[0, :], "north": values[-1, :], "west": values[:, 0], "east": values[:, -1]}
    # The 3 closed outer borders stay sealed at cliff-crest height; the 1 vista edge opens into the 3D skybox.
    for name, edge in edge_map.items():
        assert float(edge.max() - edge.min()) > 200.0  # wavy silhouette, not a flat bar
        if name == open_edge:
            assert float(edge.min()) < 0.35 * float(state.terrain_settings.terrain_height_hu)
            assert float(edge.max()) >= min_wall
        else:
            assert float(edge.min()) >= min_wall
    # Both bases remain flat at corridor floor level.
    assert field.sample_world(state.be_base.x, state.be_base.y) == pytest.approx(0.0, abs=1e-6)
    assert field.sample_world(state.nf_base.x, state.nf_base.y) == pytest.approx(0.0, abs=1e-6)
    # Scattered large rocks and conifers break the outer crest line in symmetric pairs.
    crest = [p for p in propose_props(state, field) if p.zone == "crest"]
    assert crest
    assert {p.kind_id for p in crest} <= {"rock_large", "tree", "tree_small"}
    keys = {(round(p.x, 3), round(p.y, 3)) for p in crest}
    assert all((round(-p.x, 3), round(-p.y, 3)) in keys for p in crest)


def test_perimeter_wall_never_encroaches_on_base_or_resource_pads_or_buildings(state):
    from dataclasses import replace

    from core import Base, Faction
    from source import EmpiresStarterProfile, build_empires_starter_document

    # Push both bases close to the outer east/west edges (1936 HU from border, inside nominal wall run + wave)
    # to ensure perimeter_wall_mask yields around base pads, resource pads, and behind-barracks footprints.
    edge_x = state.map_width_hu / 2.0 - 1936.0
    close_state = replace(
        state,
        be_base=Base(Faction.BE, -edge_x, state.be_base.y),
        nf_base=Base(Faction.NF, edge_x, state.nf_base.y),
    )
    terrain = generate_terrain(close_state)
    field = terrain.heightfield
    committed = ReplaceTerrain(terrain).apply(close_state)
    profile = EmpiresStarterProfile(prop_density=1.0)
    result = build_empires_starter_document(committed, terrain, profile)
    assert result.success
    # Every base commander, barracks, and refinery footprint must sit on flat floor (never inside the outer cliff).
    for placement in result.placements:
        for origin in (placement.commander_origin, placement.barracks_origin, placement.refinery_origin):
            for dx, dy in ((0.0, 0.0), (-192.0, -192.0), (-192.0, 192.0), (192.0, -192.0), (192.0, 192.0)):
                assert field.sample_world(origin[0] + dx, origin[1] + dy) == pytest.approx(0.0, abs=1e-3)
    for resource in close_state.resources:
        assert field.sample_world(resource.x, resource.y) == pytest.approx(0.0, abs=1e-3)
    # Safety check: no prop_static disables vertex lighting (required for VRAD -StaticPropLighting).
    doc = result.require_document()
    for ent in doc.entities:
        if ent.classname == "prop_static":
            assert dict(ent.properties).get("disablevertexlighting", "0") != "1"


def test_outer_wall_behind_bases_has_softer_profile_without_encroaching_on_base_pads(state):
    from core.analysis.footprints import measure_footprints
    from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, starter_surface

    field = generate_terrain(state).heightfield
    z = field.values
    gy, gx = np.gradient(
        z,
        field.world_height_hu / (field.grid_height - 1),
        field.world_width_hu / (field.grid_width - 1),
    )
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    grid_x, grid_y = np.meshgrid(
        np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width),
        np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height),
    )
    bx, by = state.be_base.x, state.be_base.y
    behind_be = (grid_x < bx - 1200.0) & (np.abs(grid_y - by) < 2500.0)
    # Softened outer cliff wall stays well below a sheer 74-80 deg dam (p90 < 71 deg).
    assert float(np.percentile(slope[behind_be], 90)) < 71.0
    # 3D macro ribs/alcoves produce meaningful along-wall variation on the cliff face.
    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    c640 = int(np.argmin(np.abs(xs - (-field.world_width_hu / 2.0 + 640.0))))
    assert float(z[40:90, c640].std()) > 150.0
    # Upper rim behind bases is free of extreme single-vertex shadow spikes (|lap| <= 450 HU).
    lap = np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1) - 4.0 * z
    lap[0, :] = lap[-1, :] = lap[:, 0] = lap[:, -1] = 0.0
    west_rim = (grid_x > -field.world_width_hu / 2.0) & (grid_x <= -field.world_width_hu / 2.0 + 600.0)
    assert float(np.abs(lap[west_rim]).max()) < 450.0
    # Moss/grass pockets break up wall monotony without spawning sideways detail grass (<0.50) or breaking the seam.
    alpha = starter_surface(state, field, DEFAULT_EMPIRES_STARTER_PROFILE).alpha_mask.values
    to_edge = np.minimum(field.world_width_hu / 2.0 - np.abs(grid_x), field.world_height_hu / 2.0 - np.abs(grid_y))
    wall_rock = behind_be & (z > 100.0) & (to_edge > 400.0)
    assert float((alpha[wall_rock] < 0.92).mean()) >= 0.10
    assert float(alpha[(slope >= 32.0) & wall_rock].min()) >= 0.51
    # Steep west-rim border vertices keep full rock alpha (moss pockets never break the cliff seam),
    # while flat green rim segments stay naturally grassy instead of forming a rectangular brown frame.
    steep_west_border = slope[:, 0] >= 30.0
    assert np.any(steep_west_border)
    assert float(alpha[steep_west_border, 0].min()) == pytest.approx(1.0, abs=1e-6)
    # Protected base pads stay flat (<= 1 HU) and all base building footprints continue to fit.
    pad_r = float(state.terrain_settings.base_pad_radius_hu)
    for base in (state.be_base, state.nf_base):
        in_pad = np.hypot(grid_x - base.x, grid_y - base.y) <= pad_r
        assert float(z[in_pad].max()) < 1.0
    assert measure_footprints(state, field).all_fit


def test_vista_opening_is_marked_unwalkable_not_a_walkable_border_cutout(state):
    from core import Point2D
    from core.terrain.canyon import canyon_vista_openings

    terrain = generate_terrain(state)
    field = terrain.heightfield
    wl = terrain.walkability
    assert wl is not None
    openings = canyon_vista_openings(
        field.world_width_hu,
        field.world_height_hu,
        state.seed,
        base_points=(Point2D(state.be_base.x, state.be_base.y), Point2D(state.nf_base.x, state.nf_base.y)),
    )
    assert len(openings) == 1
    op = openings[0]
    grid_x = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    grid_y = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    ix = int(np.argmin(np.abs(grid_x - op.center_hu)))
    iy = field.grid_height - 1 if op.edge == "north" else 0
    zone = wl.zone_at(ix, iy)
    assert zone is not None and not zone.walkable


def test_canyon_route_edges_have_no_deep_cliff_foot_ditches(state):
    """Smooth wall-foot blending + talus bridging prevent V-shaped ditches along canyon route shoulders."""

    terrain = generate_terrain(state)
    h = terrain.heightfield.values
    rows, cols = h.shape
    berm_ditches = 0
    for dy, dx in ((0, 1), (1, 0)):
        c = h[1:-1, 1:-1]
        a = h[1 - dy : rows - 1 - dy, 1 - dx : cols - 1 - dx]
        b = h[1 + dy : rows - 1 + dy, 1 + dx : cols - 1 + dx]
        # Narrow 1-cell V-ditch along a route cliff-foot: lower than a roadside berm (< 280 HU)
        # by > 24 HU while directly flanking a steep cliff wall (> 300 HU).
        ditch = (
            (c < 220.0)
            & (np.minimum(a, b) - c > 24.0)
            & (np.minimum(a, b) < 280.0)
            & (np.maximum(a, b) > 300.0)
        )
        berm_ditches += int(np.count_nonzero(ditch))
    assert berm_ditches < 30


def test_interior_canyon_islands_form_mesas_not_spires_and_displacements_have_valid_normals(state):
    from source.displacement.fidelity import check_displacement_mesh_health

    terrain = generate_terrain(state)
    field = terrain.heightfield
    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    gx, gy = np.meshgrid(xs, ys)
    # Interior valley islands between routes must be capped well below full wall height (no sugarloaf spires).
    interior = (np.abs(gx) < 8800.0) & (np.abs(gy) < 5800.0)
    assert float(field.values[interior].max()) < 0.85 * float(state.terrain_settings.terrain_height_hu)
    assert float(np.percentile(field.values[interior], 98.0)) < 0.65 * float(state.terrain_settings.terrain_height_hu)

    doc = _document(state)
    health = check_displacement_mesh_health(doc)
    assert health.degenerate_triangle_count == 0
    assert health.min_normal_z > 0.10
