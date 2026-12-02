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
    assert "env_cubemap" not in classes  # avoid unbaked missing c*.vtf checkerboards in cheap water
    assert "sky_camera" in classes
    water_faces = [
        side
        for solid in doc.world.solids
        for side in solid.sides
        if side.material == "common/nature/water/emp_water_tropical"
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
        if side.material == "common/nature/water/emp_water_tropical"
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
        mats.append(top.material)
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
