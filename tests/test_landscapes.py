"""Tests for high-end procedural landscapes (Canyon, Coast, Islands, Highlands, Mesa),
Source water geometry, open-horizon 3D skybox, biome ecologies, and 2D/3D water previews.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    ACTIVE_LANDSCAPE_STYLES,
    GridSampling,
    TerrainSettings,
    TerrainStyle,
    deserialize_project,
    generate_terrain,
    landscape_profile,
    load_project,
    serialize_project,
)
from core.props import PropSettings, TREE_KINDS, propose_props
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document
from source.game_paths import find_empires_game_dir
from source.prop_catalog import ECOLOGY_PROP_MODELS, prop_model_names
from source.terrain_appearance import game_texture_source, render_terrain_appearance
from tests.test_canyon_shaping import EXAMPLE
from ui.mesh_3d import build_horizon_mesh


def _example_with_style(style: TerrainStyle, *, height_hu: float = 1280.0):
    base = load_project(EXAMPLE)
    return replace(
        base,
        textures=None,
        skybox=None,
        terrain_result=None,
        terrain_settings=replace(
            base.terrain_settings,
            style=style,
            terrain_height_hu=height_hu,
            cover_density=2.0,
        ),
    )


@pytest.mark.parametrize("style", ACTIVE_LANDSCAPE_STYLES, ids=lambda s: s.value)
def test_all_active_landscapes_generate_deterministically(style: TerrainStyle) -> None:
    state = _example_with_style(style)
    first = generate_terrain(state, sampling=GridSampling(65, 49))
    second = generate_terrain(state, sampling=GridSampling(65, 49))
    assert first.style is style
    assert np.array_equal(first.heightfield.values, second.heightfield.values)
    assert np.isfinite(first.heightfield.values).all()
    assert first.max_height_hu > first.min_height_hu + 250.0


def test_coast_has_open_sea_dry_gameplay_and_water_vmf() -> None:
    state = _example_with_style(TerrainStyle.COAST, height_hu=1280.0)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert terrain.has_water and terrain.water_level_hu == 280.0
    assert terrain.open_water_edges == ("south",)

    field = terrain.heightfield
    vals = field.values
    wl = terrain.water_level_hu
    # Both submerged ocean and elevated coastal highlands must exist.
    assert float((vals < wl).mean()) > 0.12
    assert float((vals > wl + 300.0).mean()) > 0.15
    # Bases & resources stay strictly dry above sea level.
    for base in state.bases:
        assert field.sample_world(base.x, base.y) >= wl + 64.0
    for res in state.resources:
        assert field.sample_world(res.x, res.y) >= wl + 48.0
    # Route centerlines stay dry above water.
    for route in state.routes:
        for pt in route.points:
            assert field.sample_world(pt.x, pt.y) >= wl + 32.0

    # Serialization round-trip preserves water_level_hu & open_water_edges.
    committed = replace(state, terrain_result=terrain)
    roundtripped = deserialize_project(serialize_project(committed))
    assert roundtripped.terrain_result is not None
    assert roundtripped.terrain_result.water_level_hu == 280.0
    assert roundtripped.terrain_result.open_water_edges == ("south",)

    # Full Empires starter VMF build emits water brushes, water_lod_control, cubemaps, and coastal props.
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)
    built = build_empires_starter_document(committed, terrain, profile=profile)
    assert built.success, built.diagnostics
    doc = built.document
    assert doc is not None
    classes = {e.classname for e in doc.entities}
    assert "water_lod_control" in classes
    assert "env_cubemap" in classes  # auto-placed with procedural HDR/LDR fallback cubemaps
    assert built.cubemap_fallback is not None
    assert "sky_camera" in classes
    water_faces = [
        side
        for solid in doc.world.solids
        for side in solid.sides
        if side.material.startswith("terrain_generator/water_tropical_")
        or side.material == "common/nature/water/emp_water_tropical"
    ]
    assert len(water_faces) >= 2  # main map + 3D skybox ocean strip
    # No land trees placed underwater!
    props = propose_props(committed, field, PropSettings(density=1.0))
    for p in props:
        if p.kind_id in TREE_KINDS or p.kind_id == "bush":
            assert field.sample_world(p.x, p.y) >= wl + 24.0


def test_islands_has_360_ocean_dry_causeways_and_tropical_palms() -> None:
    state = _example_with_style(TerrainStyle.ISLANDS, height_hu=1152.0)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert terrain.has_water and terrain.water_level_hu == 280.0
    assert terrain.open_water_edges == ("north", "south", "east", "west")

    field = terrain.heightfield
    vals = field.values
    wl = terrain.water_level_hu
    # Substantial ocean around islands and submerged outer map borders.
    assert float((vals < wl).mean()) > 0.25
    assert float((vals[0, :] < wl).mean()) > 0.85
    assert float((vals[-1, :] < wl).mean()) > 0.85
    # Bases, resources, and route causeways remain dry above water.
    for base in state.bases:
        assert field.sample_world(base.x, base.y) >= wl + 64.0
    for res in state.resources:
        assert field.sample_world(res.x, res.y) >= wl + 48.0
    for route in state.routes:
        for pt in route.points:
            assert field.sample_world(pt.x, pt.y) >= wl + 32.0

    committed = replace(state, terrain_result=terrain)
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)
    built = build_empires_starter_document(committed, terrain, profile=profile)
    assert built.success, built.diagnostics
    doc = built.document
    assert doc is not None
    # Tropical water shader + palm models (and zero canyon conifers on the main islands!).
    water_faces = [
        side
        for solid in doc.world.solids
        for side in solid.sides
        if side.material.startswith("terrain_generator/water_tropical_")
        or side.material == "common/nature/water/emp_water_tropical"
    ]
    assert len(water_faces) >= 5  # main ocean + 4-side 3D skybox strips
    prop_models = {
        dict(e.properties).get("model", "")
        for e in doc.entities
        if e.classname == "prop_static"
    }
    assert any("palm" in m.lower() or "wraybies" in m.lower() for m in prop_models)
    assert not any("rappe_fir01.mdl" in m for m in prop_models)


def test_highlands_has_multi_elevation_tiers_and_treeline() -> None:
    state = _example_with_style(TerrainStyle.HIGHLANDS, height_hu=1664.0)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert not terrain.has_water
    assert terrain.open_water_edges == ()
    field = terrain.heightfield
    # Central junctions rise into elevated tactical plateaus above the valley bases.
    base_z = float(np.mean([field.sample_world(b.x, b.y) for b in state.bases]))
    junc_z = float(np.mean([field.sample_world(j.x, j.y) for j in state.junctions]))
    assert junc_z > base_z + 120.0

    # Alpine treeline cutoff keeps trees off snow-capped high peaks.
    committed = replace(state, terrain_result=terrain)
    lprof = landscape_profile(TerrainStyle.HIGHLANDS)
    assert lprof.treeline_fraction is not None
    treeline_z = terrain.min_height_hu + lprof.treeline_fraction * (terrain.max_height_hu - terrain.min_height_hu)
    props = propose_props(committed, field, PropSettings(density=1.0))
    for p in props:
        if p.kind_id in TREE_KINDS:
            assert field.sample_world(p.x, p.y) <= treeline_z + 1e-6

    built = build_empires_starter_document(
        committed, terrain, profile=replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)
    )
    assert built.success, built.diagnostics
    assert built.document is not None
    assert dict(built.document.world.properties)["skyname"] == "empsky_overcast1"


def test_mesa_has_arid_basin_buttes_and_sunset_atmosphere() -> None:
    state = _example_with_style(TerrainStyle.MESA, height_hu=1408.0)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert not terrain.has_water
    committed = replace(state, terrain_result=terrain)
    built = build_empires_starter_document(
        committed, terrain, profile=replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=1.0)
    )
    assert built.success, built.diagnostics
    assert built.document is not None
    assert dict(built.document.world.properties)["skyname"] == "empsky_sunset1"
    # No lush conifer models in arid desert mesas.
    prop_models = {
        dict(e.properties).get("model", "")
        for e in built.document.entities
        if e.classname == "prop_static"
    }
    assert not any("rappe_fir01.mdl" in m or "spruce_tall.mdl" in m for m in prop_models)


def test_3d_horizon_mesh_builds_ocean_plane_for_water_landscapes() -> None:
    state = _example_with_style(TerrainStyle.ISLANDS, height_hu=1152.0)
    terrain = generate_terrain(state, sampling=GridSampling(33, 25))
    committed = replace(state, terrain_result=terrain)
    mesh = build_horizon_mesh(committed, terrain.heightfield)
    assert mesh.vertex_count > 0
    # Vertices sit right at the exact water plane Z = 280.0 HU!
    zs = mesh.vertices[:, 2]
    assert int(np.sum(np.isclose(zs, 280.0, atol=0.5))) >= 100


def test_2d_appearance_renders_water_overlay_on_islands() -> None:
    game_dir = find_empires_game_dir()
    if game_dir is None:
        pytest.skip("Empires client not installed")
    state = _example_with_style(TerrainStyle.ISLANDS, height_hu=1152.0)
    terrain = generate_terrain(state, sampling=GridSampling(33, 25))
    committed = replace(state, terrain_result=terrain)
    img = render_terrain_appearance(
        committed,
        terrain,
        game_texture_source(str(game_dir)),
        DEFAULT_EMPIRES_STARTER_PROFILE,
        longest_side_px=256,
    )
    # Corner pixels lie in deep ocean and must render distinctly bluish (B > R).
    corner = img.rgb[4, 4]
    assert int(corner[2]) > int(corner[0]) + 15


def test_all_ecology_prop_models_exist_in_empires_vpks() -> None:
    game_dir = find_empires_game_dir()
    if game_dir is None:
        pytest.skip("Empires client not installed")
    from source.material_catalog import read_vpk_directory

    entries: set[str] = set()
    for vpk in game_dir.glob("models*_dir.vpk"):
        entries.update(read_vpk_directory(vpk).entries.keys())
    for ecology in ECOLOGY_PROP_MODELS:
        for mdl in prop_model_names(ecology):
            assert mdl.lower() in entries, f"Missing VPK model for {ecology}: {mdl}"


@pytest.mark.parametrize("style", (TerrainStyle.COAST, TerrainStyle.ISLANDS))
def test_water_landscapes_have_zero_dual_blend_tile_seams(style: TerrainStyle) -> None:
    """Every tile edge switching between sand-grass and rock-grass must meet at alpha=0 (C0 seamless)."""

    state = _example_with_style(style, height_hu=1152.0)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    committed = replace(state, terrain_result=terrain)
    built = build_empires_starter_document(committed, terrain)
    assert built.success and built.document is not None and built.map_size_budget is not None
    nx, ny = built.map_size_budget.tiles_x, built.map_size_budget.tiles_y
    disp_solids = [
        solid
        for solid in built.document.world.solids
        if any(side.displacement is not None for side in solid.sides)
    ][: nx * ny]
    mats = []
    alphas = []
    for solid in disp_solids:
        top = next(side for side in solid.sides if side.displacement is not None)
        # Strip %detailtype-only _nodetail suffix (identical blend textures, zero visual seam).
        mats.append(top.material.removesuffix("_nodetail"))
        alphas.append(np.asarray(top.displacement.alphas, dtype=np.int64))
    assert len(set(mats)) >= 2  # both sand-grass and rock-grass blends are present
    for row in range(ny):
        for col in range(nx):
            i = row * nx + col
            for nr, nc, axis in ((row, col + 1, "x"), (row + 1, col, "y")):
                if nr >= ny or nc >= nx:
                    continue
                j = nr * nx + nc
                ei = alphas[i][:, -1] if axis == "x" else alphas[i][-1, :]
                ej = alphas[j][:, 0] if axis == "x" else alphas[j][0, :]
                if mats[i] != mats[j]:
                    assert int(ei.max()) == 0 and int(ej.max()) == 0
                else:
                    assert int(np.abs(ei - ej).max()) == 0


@pytest.mark.parametrize("symmetry", ("point", "mirror_x"))
def test_harmonic_embed_pads_is_exact_non_circular_smooth_and_symmetric(symmetry: str) -> None:
    from core import Point2D
    from core.terrain.geology import harmonic_embed_pads, organic_coordinate_warp, worley_cellular_field
    from core.terrain.primitives import organic_pad_fields, world_grid

    w, h = 24576.0, 16384.0
    sampling = GridSampling(129, 97)
    gx, gy = world_grid(w, h, sampling)
    # Uniform plateau at 900 HU cleanly isolates the non-circular alcove shape of harmonic_embed_pads.
    wild = np.full(gx.shape, 900.0, dtype=np.float64)
    if symmetry == "mirror_x":
        pt_a, pt_b = Point2D(-5800.0, 800.0), Point2D(5800.0, 800.0)
    else:
        pt_a, pt_b = Point2D(-5800.0, 800.0), Point2D(5800.0, -800.0)

    radius = 1400.0
    target_z = 220.0
    fields = organic_pad_fields(20260922, w, h, sampling, symmetry=symmetry)
    warps = organic_coordinate_warp(20260922, w, h, sampling, symmetry=symmetry)
    embedded = harmonic_embed_pads(
        wild,
        ((pt_a, radius, target_z), (pt_b, radius, target_z)),
        w,
        h,
        sampling,
        seed=20260922,
        symmetry=symmetry,
        pad_fields=fields,
        warp_fields=warps,
    )
    # 1. Exact target height everywhere inside the guaranteed gameplay radius.
    inside = np.hypot(gx - pt_a.x, gy - pt_a.y) <= radius
    assert float(np.abs(embedded[inside] - target_z).max()) < 1e-6
    # 2. Non-circular organic clearance outside radius (height around ring varies strongly by angle).
    ring = np.abs(np.hypot(gx - pt_a.x, gy - pt_a.y) - radius * 1.75) <= 140.0
    assert float(embedded[ring].max() - embedded[ring].min()) > 80.0
    # 3. Exact symmetry preserved.
    reflected = embedded[:, ::-1] if symmetry == "mirror_x" else embedded[::-1, ::-1]
    assert np.allclose(embedded, reflected, atol=1e-6)
    # 4. Worley cellular field stays normalized in [0, 1] and symmetric.
    f1, edge = worley_cellular_field(20260922, 701, w, h, sampling, symmetry=symmetry, warp_fields=warps)
    assert float(f1.min()) >= 0.0 and float(f1.max()) <= 1.0
    assert float(edge.min()) >= 0.0 and float(edge.max()) <= 1.0
    edge_ref = edge[:, ::-1] if symmetry == "mirror_x" else edge[::-1, ::-1]
    assert np.allclose(edge, edge_ref, atol=1e-6)


@pytest.mark.parametrize("symmetry", ("point", "mirror_x"))
def test_small_resource_pads_are_asymmetric_non_circular_and_symmetric(symmetry: str) -> None:
    from core import Point2D
    from core.terrain.geology import harmonic_embed_pads, organic_coordinate_warp
    from core.terrain.primitives import organic_pad_factor, organic_pad_fields, world_grid

    w, h = 24576.0, 16384.0
    sampling = GridSampling(193, 129)
    gx, gy = world_grid(w, h, sampling)
    wild = np.full(gx.shape, 900.0, dtype=np.float64)
    if symmetry == "mirror_x":
        pt_a, pt_b = Point2D(-4200.0, 2600.0), Point2D(4200.0, 2600.0)
    else:
        pt_a, pt_b = Point2D(-4200.0, 2600.0), Point2D(4200.0, -2600.0)

    radius = 512.0
    target_z = 200.0
    fields = organic_pad_fields(20260922, w, h, sampling, symmetry=symmetry)
    warps = organic_coordinate_warp(20260922, w, h, sampling, symmetry=symmetry)

    # 1. Harmonic PDE embedding at resource scale (512 HU): flat inside, strongly non-circular & asymmetric outside.
    embedded = harmonic_embed_pads(
        wild,
        ((pt_a, radius, target_z), (pt_b, radius, target_z)),
        w,
        h,
        sampling,
        seed=20260922,
        symmetry=symmetry,
        pad_fields=fields,
        warp_fields=warps,
    )
    dx = gx - pt_a.x
    dy = gy - pt_a.y
    dist = np.hypot(dx, dy)
    assert float(np.abs(embedded[dist <= radius] - target_z).max()) < 1e-6
    ring = np.abs(dist - radius * 1.90) <= 110.0
    assert float(embedded[ring].max() - embedded[ring].min()) > 120.0
    reflected = embedded[:, ::-1] if symmetry == "mirror_x" else embedded[::-1, ::-1]
    assert np.allclose(embedded, reflected, atol=1e-6)

    # 2. Organic pad mask at resource scale breaks both circularity AND centrosymmetric ellipse symmetry.
    mask = organic_pad_factor(
        (pt_a, pt_b),
        radius,
        w,
        h,
        sampling,
        seed=20260922,
        pad_fields=fields,
        warp_fields=warps,
        symmetry=symmetry,
    )
    assert float(mask[dist <= radius].min()) == 1.0
    mask_ref = mask[:, ::-1] if symmetry == "mirror_x" else mask[::-1, ::-1]
    assert np.allclose(mask, mask_ref, atol=1e-6)
    # Check opposite-direction (theta vs theta+pi) asymmetry around pt_a (proves odd harmonics break oval shape).
    ring_m = np.abs(dist - radius * 1.50) <= 120.0
    angles = np.arctan2(dy[ring_m], dx[ring_m])
    vals = mask[ring_m]
    east = vals[np.abs(angles) < 0.65]
    west = vals[np.abs(angles) > (np.pi - 0.65)]
    north = vals[(angles > 0.9) & (angles < 2.2)]
    south = vals[(angles < -0.9) & (angles > -2.2)]
    asymmetry = max(abs(float(east.mean()) - float(west.mean())), abs(float(north.mean()) - float(south.mean())))
    assert asymmetry > 0.08


def test_stream_power_erosion_respects_protected_play_mask() -> None:
    from core.terrain.geology import stream_power_erosion
    from core.terrain.primitives import world_grid

    w, h = 16384.0, 16384.0
    sampling = GridSampling(65, 65)
    gx, gy = world_grid(w, h, sampling)
    r = np.hypot(gx, gy)
    heights = np.maximum(1400.0 - 0.16 * r, 0.0)
    play = r <= 2400.0
    erode_mask = (~play).astype(np.float64)
    eroded = stream_power_erosion(heights, w, h, erode_mask, strength_hu=180.0, passes=2, symmetry="point")
    assert np.array_equal(eroded[play], heights[play])
    assert not np.array_equal(eroded[~play], heights[~play])
    assert np.allclose(eroded, eroded[::-1, ::-1], atol=1e-6)


@pytest.mark.parametrize("style", ACTIVE_LANDSCAPE_STYLES, ids=lambda s: s.value)
def test_floor_detail_adds_route_height_variation_while_keeping_pads_flat(style: TerrainStyle) -> None:
    base_state = _example_with_style(style)
    flat_state = replace(
        base_state,
        terrain_settings=replace(base_state.terrain_settings, floor_detail_hu=0.0, smoothing_sigma_hu=150.0),
    )
    bumpy_state = replace(
        base_state,
        terrain_settings=replace(base_state.terrain_settings, floor_detail_hu=112.0, smoothing_sigma_hu=150.0),
    )
    flat_field = generate_terrain(flat_state, sampling=GridSampling(65, 49)).heightfield
    bumpy_field = generate_terrain(bumpy_state, sampling=GridSampling(65, 49)).heightfield
    # Small terrain bumps survive smoothing and visibly modulate heights along routes.
    route_deltas = []
    for route in base_state.routes:
        for a, b in zip(route.points, route.points[1:]):
            for t in np.linspace(0.2, 0.8, 7):
                x, y = a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t
                route_deltas.append(abs(bumpy_field.sample_world(x, y) - flat_field.sample_world(x, y)))
    assert max(route_deltas) > 15.0
    # Protected base and resource centers remain level at their original pad heights.
    for base in base_state.bases:
        assert bumpy_field.sample_world(base.x, base.y) == pytest.approx(flat_field.sample_world(base.x, base.y), abs=1.0)
    for res in base_state.resources:
        assert bumpy_field.sample_world(res.x, res.y) == pytest.approx(flat_field.sample_world(res.x, res.y), abs=1.0)


@pytest.mark.parametrize("radius", (896.0, 1536.0, 2048.0), ids=("barracks", "plot", "base"))
@pytest.mark.parametrize("symmetry", ("point", "mirror_x"))
def test_all_pad_sizes_are_asymmetric_non_circular_and_symmetric(radius: float, symmetry: str) -> None:
    from core import Point2D
    from core.terrain.geology import harmonic_embed_pads, organic_coordinate_warp
    from core.terrain.primitives import organic_pad_factor, organic_pad_fields, world_grid

    w, h = 24576.0, 16384.0
    sampling = GridSampling(193, 129)
    gx, gy = world_grid(w, h, sampling)
    wild = np.full(gx.shape, 900.0, dtype=np.float64)
    if symmetry == "mirror_x":
        pt_a, pt_b = Point2D(-5600.0, 1800.0), Point2D(5600.0, 1800.0)
    else:
        pt_a, pt_b = Point2D(-5600.0, 1800.0), Point2D(5600.0, -1800.0)

    target_z = 200.0
    fields = organic_pad_fields(20260922, w, h, sampling, symmetry=symmetry)
    warps = organic_coordinate_warp(20260922, w, h, sampling, symmetry=symmetry)

    # 1. Harmonic PDE pad embedding stays strictly flat inside radius and non-circular/symmetric outside.
    embedded = harmonic_embed_pads(
        wild,
        ((pt_a, radius, target_z), (pt_b, radius, target_z)),
        w,
        h,
        sampling,
        seed=20260922,
        symmetry=symmetry,
        pad_fields=fields,
        warp_fields=warps,
    )
    dx = gx - pt_a.x
    dy = gy - pt_a.y
    dist = np.hypot(dx, dy)
    assert float(np.abs(embedded[dist <= radius] - target_z).max()) < 1e-6
    ring = np.abs(dist - radius * 1.45) <= 130.0
    assert float(embedded[ring].max() - embedded[ring].min()) > 90.0
    reflected = embedded[:, ::-1] if symmetry == "mirror_x" else embedded[::-1, ::-1]
    assert np.allclose(embedded, reflected, atol=1e-6)

    # 2. Organic pad mask breaks both circularity AND opposite-side (theta vs theta+pi) symmetry.
    mask = organic_pad_factor(
        (pt_a, pt_b),
        radius,
        w,
        h,
        sampling,
        seed=20260922,
        pad_fields=fields,
        warp_fields=warps,
        symmetry=symmetry,
    )
    assert float(mask[dist <= radius].min()) == 1.0
    mask_ref = mask[:, ::-1] if symmetry == "mirror_x" else mask[::-1, ::-1]
    assert np.allclose(mask, mask_ref, atol=1e-6)
    ring_m = np.abs(dist - radius * 1.75) <= 140.0
    angles = np.arctan2(dy[ring_m], dx[ring_m])
    vals = mask[ring_m]
    east = vals[np.abs(angles) < 0.65]
    west = vals[np.abs(angles) > (np.pi - 0.65)]
    north = vals[(angles > 0.9) & (angles < 2.2)]
    south = vals[(angles < -0.9) & (angles > -2.2)]
    asymmetry = max(abs(float(east.mean()) - float(west.mean())), abs(float(north.mean()) - float(south.mean())))
    assert asymmetry > 0.06


def test_canyon_near_border_pads_and_prop_clearances_are_non_circular() -> None:
    import math
    from core import ProjectState, TerrainSettings
    from core.build_plots import resource_barracks_pads
    from core.props import _protected_distance
    from core.random_variant import LayoutGenerationOptions, SpawnOrientation, generate_random_layout

    base = ProjectState(
        map_name="canyon_noncircular_check",
        map_width_hu=22528.0,
        map_height_hu=16384.0,
        seed=620507,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=2176.0,
            floor_detail_hu=176.0,
            resource_barracks_pad_radius_hu=896.0,
        ),
    )
    state = generate_random_layout(base, 620507, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.DIAGONAL_NW_SE))
    field = generate_terrain(state).heightfield
    hx, hy = field.world_width_hu / 2.0, field.world_height_hu / 2.0

    # Corner bases and outer resource barracks pads must carve irregular non-circular alcoves (ratio >= 1.30).
    for pt, rad in (
        (state.be_base, float(state.terrain_settings.base_pad_radius_hu)),
        *[(center, r) for _res, center, r in resource_barracks_pads(state)],
    ):
        radii = []
        for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
            for d in np.linspace(rad, rad * 2.6, 36):
                px, py = pt.x + d * math.cos(a), pt.y + d * math.sin(a)
                if abs(px) >= hx or abs(py) >= hy:
                    break
                if field.sample_world(px, py) >= 160.0:
                    radii.append(d / rad)
                    break
        assert len(radii) >= 12
        assert max(radii) / min(radii) >= 1.30

    # Prop clearance field must stay strictly outward-only (<= raw_r - r) and strongly non-circular.
    pad_clr, _other_clr, base_dist, _ratio, _edge = _protected_distance(state, field.values.shape, field)
    gx, gy = np.meshgrid(
        np.linspace(-hx, hx, field.grid_width),
        np.linspace(-hy, hy, field.grid_height),
    )
    base_r = float(state.terrain_settings.base_pad_radius_hu)
    raw_be = np.hypot(gx - state.be_base.x, gy - state.be_base.y)
    assert float((pad_clr - (raw_be - base_r)).max()) <= 1e-6
    assert float((base_dist - raw_be).max()) <= 1e-6
    ring_be = np.abs(raw_be - (base_r + 320.0)) <= 120.0
    assert float(pad_clr[ring_be].max() - pad_clr[ring_be].min()) > 350.0


def test_islands_shorelines_are_gentle_beaches_not_sheer_perimeter_cliffs() -> None:
    """Islands coastlines must form gentle beaches and shallow coral shelves, not 40°+ perimeter cliff walls."""

    from collections import deque
    from core import pick_random_variant
    from ui.project_controller import new_project_state
    from ui.simple_mode import LOOKS

    look = next(item for item in LOOKS if item.key == "islands")
    base = new_project_state(map_width_hu=22528.0, map_height_hu=16384.0)
    ts = replace(
        base.terrain_settings,
        style=look.style,
        wall_shape=look.wall_shape,
        variation=look.variation,
        terrain_height_hu=look.default_height_hu,
        **dict(look.shaping),
        **dict(look.extra_settings),
    )
    empty = replace(base, terrain_settings=ts, terrain_result=None)
    random_state = pick_random_variant(empty, start_seed=515151).state

    def _shore_ring(heights: np.ndarray, wl: float) -> tuple[np.ndarray, np.ndarray]:
        above = heights > wl
        rows, cols = heights.shape
        dist = np.full((rows, cols), 999, dtype=np.int32)
        q: deque[tuple[int, int]] = deque()
        for r, c in np.argwhere(~above):
            dist[int(r), int(c)] = 0
            q.append((int(r), int(c)))
        while q:
            r, c = q.popleft()
            nd = dist[r, c] + 1
            if nd > 2:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and dist[nr, nc] > nd:
                    dist[nr, nc] = nd
                    q.append((nr, nc))
        return above, above & (dist == 1)

    for label, state, min_beach_depth in (("empty", empty, 1.0), ("random_layout", random_state, 4.0)):
        terrain = generate_terrain(state)
        assert terrain.water_level_hu is not None
        wl = float(terrain.water_level_hu)
        h = terrain.heightfield.values
        rows, cols = h.shape
        sx = state.map_width_hu / max(cols - 1, 1)
        sy = state.map_height_hu / max(rows - 1, 1)
        gy, gx = np.gradient(h, sy, sx)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        above, d1 = _shore_ring(h, wl)
        assert int(d1.sum()) >= 50, f"{label}: expected real shoreline ring"
        assert float(np.median(slope[d1])) <= 14.0, f"{label}: shoreline median slope too steep"
        assert float(np.percentile(slope[d1], 90)) <= 24.0, f"{label}: shoreline p90 slope too steep"
        assert float((slope[d1] > 35.0).mean()) <= 0.05, f"{label}: sheer cliff walls on shoreline"
        beach = above & (h <= wl + 75.0) & (slope < 18.0)
        assert float(beach.sum()) / float(d1.sum()) >= min_beach_depth, f"{label}: insufficient sandy beach apron"
        if label == "empty":
            assert np.allclose(h, h[::-1, ::-1], atol=1e-6), "empty Islands must be exact point-symmetric"


def test_islands_flank_causeways_stay_low_sandy_spits_not_34_deg_dikes() -> None:
    """Standard 512 HU Islands flank routes crossing open water must form gentle golden sandbars."""

    from core import pick_random_variant
    from ui.project_controller import new_project_state
    from ui.simple_mode import LOOKS

    look = next(item for item in LOOKS if item.key == "islands")
    base = new_project_state(map_width_hu=22528.0, map_height_hu=16384.0)
    ts = replace(
        base.terrain_settings,
        style=look.style,
        wall_shape=look.wall_shape,
        variation=look.variation,
        terrain_height_hu=look.default_height_hu,
        **dict(look.shaping),
        **dict(look.extra_settings),
    )
    state = pick_random_variant(replace(base, terrain_settings=ts, terrain_result=None), start_seed=515151).state
    flank_routes = [r for r in state.routes if float(r.width_hu) <= 512.0]
    assert flank_routes, "expected 512 HU flank routes on Medium Islands random layout"

    terrain = generate_terrain(state)
    assert terrain.water_level_hu is not None
    wl = float(terrain.water_level_hu)
    field = terrain.heightfield
    # Sample all waypoints along 512 HU flank routes: every point stays strictly dry while inter-island
    # ocean crossings dip naturally into low golden sandy spits (~328-345 HU) instead of being forced
    # to a flat ~418 HU elevated highway dike.
    flank_zs = [field.sample_world(pt.x, pt.y) for r in flank_routes for pt in r.points]
    assert min(flank_zs) >= wl + 32.0
    assert min(flank_zs) <= wl + 70.0, f"flank causeways stayed elevated like dikes: min={min(flank_zs):.1f}"


def test_islands_outer_ocean_border_matches_skybox_pelagic_depth() -> None:
    """Islands outer borders must reach deep pelagic seabed so no rectangular color box frames the map."""

    from core import pick_random_variant
    from ui.project_controller import new_project_state
    from ui.simple_mode import LOOKS

    look = next(item for item in LOOKS if item.key == "islands")
    base = new_project_state(map_width_hu=22528.0, map_height_hu=16384.0)
    ts = replace(
        base.terrain_settings,
        style=look.style,
        wall_shape=look.wall_shape,
        variation=look.variation,
        terrain_height_hu=look.default_height_hu,
        **dict(look.shaping),
        **dict(look.extra_settings),
    )
    state = pick_random_variant(replace(base, terrain_settings=ts, terrain_result=None), start_seed=886242).state
    terrain = generate_terrain(state)
    assert terrain.water_level_hu is not None
    wl = float(terrain.water_level_hu)
    h = terrain.heightfield.values
    border = np.concatenate((h[0, :], h[-1, :], h[:, 0], h[:, -1]))
    # 3D skybox deep seabed sits at wl - 234 HU; main map perimeter must stay deep pelagic (<= wl - 200 HU)
    # rather than hovering shallow at wl - 115 HU (which creates a glaring rectangular turquoise border seam).
    assert float(np.median(border)) <= wl - 200.0, f"border seabed too shallow: median={float(np.median(border)):.1f}"
    assert float(np.percentile(border, 90)) <= wl - 180.0




