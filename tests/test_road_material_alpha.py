"""Regression tests for displacement-alpha export from a 0..1 world mask."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from core import HeightField
from source import SourceExportSettings, build_vmf_document, export_vmf_text
from source.displacement import sample_alpha_tile, sample_heightfield, validate_alpha_mask
from source.displacement.sampler import DisplacementTile
from source.errors import SourceExportError
from tests.fixtures.source import TEST_MATERIAL, field_from_function, phase7_settings, phase7_state


def _mask_field(*, width: float = 1200.0, height: float = 800.0) -> HeightField:
    # West half road (1.0), east half grass (0.0), linear ramp between.
    xs = np.linspace(-width / 2.0, width / 2.0, 13)
    ys = np.linspace(-height / 2.0, height / 2.0, 9)
    values = np.array(
        [[min(1.0, max(0.0, 0.5 - float(x) / (width / 2.0))) for x in xs] for y in ys],
        dtype=np.float64,
    )
    return HeightField(values, width, height)


def test_alpha_mask_dimension_mismatch_rejected() -> None:
    field = field_from_function()
    bad = HeightField(np.zeros((5, 7)), 600.0, 800.0, 7, 5)
    with pytest.raises(SourceExportError):
        validate_alpha_mask(bad, field)


def test_alpha_mask_range_rejected() -> None:
    field = field_from_function()
    bad = HeightField(np.full((5, 7), 1.5), 1200.0, 800.0, 7, 5)
    with pytest.raises(SourceExportError):
        validate_alpha_mask(bad, field)


def test_alpha_tile_quantization_matches_mask() -> None:
    mask = _mask_field()
    tile = sample_heightfield(
        field_from_function(), tiles_x=2, tiles_y=1, power=2, alpha_mask=mask
    )[0]
    assert tile.alpha_0_255 is not None
    assert tile.alpha_0_255.shape == (5, 5)
    # West tile overlaps the road half: high alphas on its west edge.
    assert int(tile.alpha_0_255[2, 0]) == 255
    # East tile spans the ramp into grass: gradient on its west edge, zero east.
    east = sample_heightfield(
        field_from_function(), tiles_x=2, tiles_y=1, power=2, alpha_mask=mask
    )[1]
    assert east.alpha_0_255 is not None
    assert int(east.alpha_0_255[2, 0]) == 128
    assert int(east.alpha_0_255[2, -1]) == 0


def test_alpha_tile_shared_edge_agrees() -> None:
    mask = _mask_field()
    tiles = sample_heightfield(
        field_from_function(), tiles_x=2, tiles_y=2, power=2, alpha_mask=mask
    )
    by_index = {(tile.tile_x, tile.tile_y): tile for tile in tiles}
    west, east = by_index[(0, 0)], by_index[(1, 0)]
    assert west.alpha_0_255 is not None and east.alpha_0_255 is not None
    np.testing.assert_array_equal(west.alpha_0_255[:, -1], east.alpha_0_255[:, 0])
    south, north = by_index[(0, 0)], by_index[(0, 1)]
    assert south.alpha_0_255 is not None and north.alpha_0_255 is not None
    np.testing.assert_array_equal(south.alpha_0_255[-1, :], north.alpha_0_255[0, :])


def test_no_mask_keeps_alpha_free_tiles() -> None:
    tiles = sample_heightfield(field_from_function(), tiles_x=2, tiles_y=2, power=2)
    assert all(tile.alpha_0_255 is None for tile in tiles)


def test_tile_alpha_validation() -> None:
    field = field_from_function()
    tiles = sample_heightfield(field, tiles_x=1, tiles_y=1, power=2)
    tile = tiles[0]
    with pytest.raises(ValueError):
        DisplacementTile(
            tile_x=0,
            tile_y=0,
            min_x_hu=tile.min_x_hu,
            max_x_hu=tile.max_x_hu,
            min_y_hu=tile.min_y_hu,
            max_y_hu=tile.max_y_hu,
            power=2,
            absolute_z_hu=tile.absolute_z_hu,
            alpha_0_255=np.full((5, 5), 256),
        )
    with pytest.raises(ValueError):
        DisplacementTile(
            tile_x=0,
            tile_y=0,
            min_x_hu=tile.min_x_hu,
            max_x_hu=tile.max_x_hu,
            min_y_hu=tile.min_y_hu,
            max_y_hu=tile.max_y_hu,
            power=2,
            absolute_z_hu=tile.absolute_z_hu,
            alpha_0_255=np.zeros((4, 5), dtype=np.int64),
        )


def test_export_writes_alpha_rows() -> None:
    state = phase7_state()
    field = field_from_function()
    mask = _mask_field()
    text = export_vmf_text(state, field, phase7_settings(tiles_x=2, tiles_y=1))
    unmasked_alphas = text.split("alphas")[1].split("triangle_tags")[0]
    assert '"row0" "0 0 0 0 0"' in unmasked_alphas
    document = build_vmf_document(state, field, phase7_settings(tiles_x=2, tiles_y=1), alpha_mask=mask)
    assert len(document.world.solids) == 2
    for solid in document.world.solids:
        displacement = solid.sides[0].displacement
        assert displacement is not None
        assert displacement.alphas is not None
        assert len(displacement.alphas) == 5
    text_masked = export_vmf_text(state, field, phase7_settings(tiles_x=1, tiles_y=1))
    _ = text_masked
    from source.vmf.writer import VMFWriter

    rendered = VMFWriter().to_text(document)
    assert "row0" in rendered.split("alphas")[1].split("triangle_tags")[0]
    # West tile top row follows the mask ramp: 255 255 255 191 128.
    assert '"255 255 255 191 128"' in rendered


def test_sample_alpha_tile_direct() -> None:
    mask = _mask_field()
    xs = np.linspace(-600.0, 600.0, 5)
    ys = np.linspace(-400.0, 400.0, 5)
    values = sample_alpha_tile(mask, xs, ys)
    assert values.shape == (5, 5)
    assert int(values[0, 0]) == 255
    assert int(values[0, -1]) == 0


def test_export_material_setting_reaches_sides() -> None:
    state = phase7_state()
    field = field_from_function()
    settings = SourceExportSettings(
        power=2, tiles_x=1, tiles_y=1, base_brush_depth_hu=64.0, material="tg_classic/blend_grass_road"
    )
    document = build_vmf_document(state, field, settings)
    assert document.world.solids[0].sides[0].material == "tg_classic/blend_grass_road"
    assert TEST_MATERIAL not in export_vmf_text(state, field, settings)


def test_route_alpha_marks_connections_without_changing_heightfield() -> None:
    from core.layout import EndpointKind, Point2D, Route, RouteEndpoint, RouteType
    from source.displacement.alpha import route_alpha_mask
    field = HeightField(np.zeros((101, 101)), 100.0, 100.0)
    original = field.values.copy()
    route = Route(route_id="r", route_type=RouteType.MAIN,
                  points=(Point2D(-20, 0), Point2D(20, 0)), width_hu=20,
                  start_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "a"))
    mask = route_alpha_mask(field, (route,), core_width_hu=20, fade_width_hu=20,
                            endpoint_points={(EndpointKind.JUNCTION, "a"): Point2D(-40, 0)})
    assert mask.sample_world(-35, 0) == 1.0
    assert mask.sample_world(0, 0) == 1.0
    assert mask.sample_world(0, 40) == 0.0
    np.testing.assert_array_equal(field.values, original)
    with pytest.raises(SourceExportError):
        route_alpha_mask(field, (route,), core_width_hu=0, fade_width_hu=20)


def test_fractal_cliff_blend_organic_double_track_and_building_apron() -> None:
    from core.layout import Point2D, Route, RouteType
    from source.displacement.alpha import (
        building_foundation_apron_alpha_mask,
        route_alpha_mask,
        slope_alpha_mask,
    )

    # 1. Multi-scale fractal noise modulates cliff rock/grass transitions deterministically.
    xs = np.linspace(-2048.0, 2048.0, 65)
    ys = np.linspace(-2048.0, 2048.0, 65)
    gx, _gy = np.meshgrid(xs, ys)
    ramp = np.clip((gx + 1024.0) * 0.65, 0.0, 1200.0)
    cliff_field = HeightField(ramp, 4096.0, 4096.0)
    plain = slope_alpha_mask(cliff_field, start_degrees=20.0, full_degrees=40.0)
    fractal_a = slope_alpha_mask(cliff_field, start_degrees=20.0, full_degrees=40.0, seed=42, fractal_noise_strength=1.0)
    fractal_b = slope_alpha_mask(cliff_field, start_degrees=20.0, full_degrees=40.0, seed=42, fractal_noise_strength=1.0)
    np.testing.assert_array_equal(fractal_a.values, fractal_b.values)
    assert not np.array_equal(plain.values, fractal_a.values)
    assert float(fractal_a.values.min()) >= 0.0 and float(fractal_a.values.max()) <= 1.0

    # 2. Double-track wear gives heavier earth in wheel ruts than the median crown and frays edges.
    flat = HeightField(np.zeros((129, 129), dtype=np.float64), 4096.0, 4096.0)
    route = Route(route_id="main", route_type=RouteType.MAIN, points=(Point2D(-1600, 0), Point2D(1600, 0)), width_hu=512.0)
    worn = route_alpha_mask(
        flat, (route,), core_width_hu=280.0, fade_width_hu=220.0, jitter_hu=96.0, seed=17, strength=0.75, double_track_wear=0.35
    )
    center_vals = [worn.sample_world(x, 0.0) for x in np.linspace(-1000.0, 1000.0, 21)]
    rut_vals = [worn.sample_world(x, 98.0) for x in np.linspace(-1000.0, 1000.0, 21)]
    assert float(np.mean(rut_vals)) > float(np.mean(center_vals))

    # 3. Building foundation apron covers the building core and feathers smoothly to 0 outside.
    apron = building_foundation_apron_alpha_mask(flat, ((0.0, 0.0, 220.0),), peak_strength=0.9, fade_extra_hu=320.0, seed=9)
    assert apron.sample_world(0.0, 0.0) > 0.72
    assert apron.sample_world(1200.0, 0.0) == pytest.approx(0.0, abs=1e-6)


def test_steep_cliff_tile_beside_road_keeps_rock_material_and_alpha() -> None:
    """Tiles touching steep cliff walls keep rock blend and never get clobbered to grass at seams."""

    from source.displacement.alpha import slope_alpha_mask
    from source.export import _tile_vertex_slopes

    width, height = 4096.0, 4096.0
    xs = np.linspace(-width / 2.0, width / 2.0, 33)
    ys = np.linspace(-height / 2.0, height / 2.0, 33)
    _xx, yy = np.meshgrid(xs, ys)
    # Flat valley floor for y <= 0, steep ~63 deg canyon wall rising from y=0 to y=384, plateau above.
    z = np.clip(yy * 2.0, 0.0, 640.0)
    field = HeightField(z, width, height)
    alpha_mask = slope_alpha_mask(field, start_degrees=20.0, full_degrees=40.0)
    # Road runs along the canyon floor right up to the foot of the cliff (y in [-1400, -64]).
    road_vals = np.clip(1.0 - np.abs(yy + 700.0) / 700.0, 0.0, 1.0)
    road_vals = np.where(yy > 0.0, 0.0, road_vals)
    path_mask = HeightField(road_vals, width, height)

    state = phase7_state()
    state = state.__class__(**{**state.__dict__, "map_width_hu": width, "map_height_hu": height})
    settings = SourceExportSettings(
        power=3,
        tiles_x=4,
        tiles_y=4,
        base_brush_depth_hu=16.0,
        material="tg/rock_grass",
        path_material="tg/dirt_grass",
        path_max_slope_degrees=32.0,
    )
    doc = build_vmf_document(
        state,
        field,
        settings,
        alpha_mask=alpha_mask,
        path_mask=path_mask,
        path_alpha_mask=path_mask,
    )
    tiles = sample_heightfield(field, tiles_x=4, tiles_y=4, power=3, alpha_mask=alpha_mask)
    assert len(doc.world.solids) == len(tiles)

    rock_tiles = 0
    dirt_tiles = 0
    checked_steep_vertices = 0
    for solid, tile in zip(doc.world.solids, tiles, strict=True):
        top = next(side for side in solid.sides if side.displacement is not None)
        slopes = _tile_vertex_slopes(tile)
        if float(slopes.max()) > 32.0:
            assert top.material == "tg/rock_grass", "steep cliff tile beside road must stay on rock blend"
            rock_tiles += 1
            alphas = np.asarray(top.displacement.alphas, dtype=np.int64)
            steep_mask = (slopes >= 34.0) & (tile.alpha_0_255 >= 128)
            if np.any(steep_mask):
                checked_steep_vertices += int(np.count_nonzero(steep_mask))
                assert int(alphas[steep_mask].min()) >= 64, "steep cliff vertices must never be forced to alpha=0"
        elif top.material == "tg/dirt_grass":
            dirt_tiles += 1

    assert rock_tiles > 0
    assert dirt_tiles > 0
    assert checked_steep_vertices > 0


def test_canyon_example_starter_export_preserves_cliff_rock_beside_roads() -> None:
    """Canyon starter export keeps rock blend on every steep wall next to both track beds and dirt paths."""

    from dataclasses import replace

    from core import generate_terrain, load_project
    from source.empires_starter import (
        DEFAULT_EMPIRES_STARTER_PROFILE,
        build_empires_starter_document,
        starter_surface,
    )

    example = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base_state = load_project(example)
    terrain = generate_terrain(base_state)
    committed = replace(base_state, terrain_result=terrain)

    for route_path_width in (0.0, 384.0):
        st = replace(
            committed,
            terrain_settings=replace(committed.terrain_settings, route_path_width_hu=route_path_width),
        )
        surf = starter_surface(st, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
        res = build_empires_starter_document(st, terrain, DEFAULT_EMPIRES_STARTER_PROFILE)
        assert res.success and res.document is not None and res.map_size_budget is not None
        nx, ny = res.map_size_budget.tiles_x, res.map_size_budget.tiles_y
        raw_tiles = sample_heightfield(
            terrain.heightfield,
            tiles_x=nx,
            tiles_y=ny,
            power=res.map_size_budget.power,
            alpha_mask=surf.alpha_mask,
        )
        disp_solids = [
            s for s in res.document.world.solids if any(side.displacement is not None for side in s.sides)
        ][: nx * ny]
        for solid, raw_tile in zip(disp_solids, raw_tiles, strict=True):
            top = next(side for side in solid.sides if side.displacement is not None)
            disp = top.displacement
            assert disp is not None
            pts = np.array([[p.x, p.y] for side in solid.sides for p in side.plane], dtype=np.float64)
            dx = (float(pts[:, 0].max()) - float(pts[:, 0].min())) / float((1 << int(disp.power)))
            dy = (float(pts[:, 1].max()) - float(pts[:, 1].min())) / float((1 << int(disp.power)))
            heights = np.asarray(disp.distances, dtype=np.float64)
            gy, gx = np.gradient(heights, dy, dx)
            slopes = np.degrees(np.arctan(np.hypot(gx, gy)))
            if float(slopes.max()) > 35.0:
                assert "dirt" not in top.material.lower(), f"steep wall tile switched to dirt: {top.material}"
                alphas = np.asarray(disp.alphas, dtype=np.int64)
                raw_alphas = raw_tile.alpha_0_255
                assert raw_alphas is not None
                clobbered = (slopes >= 34.0) & (raw_alphas >= 64) & (alphas == 0)
                assert not np.any(clobbered), "steep cliff rock vertex was clobbered to grass alpha=0"


def test_dual_blend_path_seam_feathers_smoothly_and_tracks_lock_to_meander() -> None:
    """AP 7 road-quality regressions:
    1) _stitch_dual_blend_seams feathers path tiles across rings d=0,1,2 (no ruler-straight cutoff).
    2) Default track-overlay mode keeps dirt aprons at bases without breaking roads across tiles.
    3) Expert mode route_path_width_hu > 0 locks 1:1 to track_polylines meander and preserves Coast beaches.
    """

    from dataclasses import replace

    from core import TerrainSettings, TerrainStyle, generate_terrain, load_project
    from core.track_geometry import meander_polyline, track_polylines
    from source.displacement.builder import DisplacementTile
    from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, starter_surface
    from source.export import _stitch_dual_blend_seams
    from source.path_overlays import TRACK_OVERLAY_MEANDER_HU, TRACK_VISIBLE_WIDTH_FRACTION

    # 1) Multi-ring smooth feathering on a power-3 (9x9) path tile bordering a rock tile on its west edge.
    flat_z = np.zeros((9, 9), dtype=np.float64)
    full_alpha = np.full((9, 9), 200, dtype=np.int32)
    rock_tile = DisplacementTile(0, 0, 0.0, 1024.0, 0.0, 1024.0, 3, flat_z, np.zeros((9, 9), dtype=np.int32))
    path_tile = DisplacementTile(1, 0, 1024.0, 2048.0, 0.0, 1024.0, 3, flat_z, full_alpha)
    stitched = _stitch_dual_blend_seams(
        [rock_tile, path_tile],
        ["tg/rock_grass", "tg/dirt_grass"],
        path_material="tg/dirt_grass",
    )
    pa = np.asarray(stitched[1].alpha_0_255)
    assert int(pa[4, 0]) == 0
    assert 50 <= int(pa[4, 1]) <= 90
    assert 120 <= int(pa[4, 2]) <= 165
    assert int(pa[4, 3]) == 200

    # 2) Default Canyon (route_path_width_hu=0, route_track_width_hu>0): base aprons active, no road tile breaks.
    example = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base_state = load_project(example)
    terrain = generate_terrain(base_state)
    committed = replace(base_state, terrain_result=terrain)
    surf_default = starter_surface(committed, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert surf_default.path_alpha_mask is not None
    assert committed.be_base is not None
    assert surf_default.path_alpha_mask.sample_world(committed.be_base.x, committed.be_base.y) >= 0.55
    # Map center far from bases has zero displacement dirt bed when route_path_width_hu == 0.
    assert surf_default.path_alpha_mask.sample_world(0.0, 0.0) <= 0.05

    # 3) Expert Mode route_path_width_hu > 0 locks its centerline to the meandered overlay polyline.
    expert_state = replace(
        committed,
        terrain_settings=replace(committed.terrain_settings, route_path_width_hu=384.0, route_track_width_hu=384.0),
    )
    surf_expert = starter_surface(expert_state, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert surf_expert.path_alpha_mask is not None
    half_decal = (384.0 / TRACK_VISIBLE_WIDTH_FRACTION) / 2.0
    amp = min(TRACK_OVERLAY_MEANDER_HU, half_decal * 0.65)
    lines = track_polylines(expert_state, clearance_hu=384.0 * 0.4)
    checked = 0
    for line in lines:
        bent = meander_polyline(line, amplitude_hu=amp, seed=int(expert_state.seed))
        for px, py in bent[1:-1]:
            if abs(px) < terrain.heightfield.world_width_hu * 0.45 and abs(py) < terrain.heightfield.world_height_hu * 0.45:
                val = surf_expert.path_alpha_mask.sample_world(px, py)
                assert val >= 0.35, f"meandered overlay point ({px:.0f},{py:.0f}) missed dirt blend ({val:.2f})"
                checked += 1
    assert checked > 0

    # 4) Coast with Expert Mode route_path_width_hu > 0 preserves shoreline beaches too.
    coast_state = replace(
        committed,
        terrain_result=None,
        terrain_settings=replace(
            committed.terrain_settings,
            style=TerrainStyle.COAST,
            route_path_width_hu=384.0,
        ),
    )
    coast_terrain = generate_terrain(coast_state)
    coast_surf = starter_surface(replace(coast_state, terrain_result=coast_terrain), coast_terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert coast_surf.path_alpha_mask is not None and coast_terrain.water_level_hu is not None
    vals = np.asarray(coast_terrain.heightfield.values, dtype=np.float64)
    wl = float(coast_terrain.water_level_hu)
    beach_cells = (vals >= wl - 16.0) & (vals <= wl + 28.0)
    assert np.any(beach_cells)
    assert float(np.asarray(coast_surf.path_alpha_mask.values)[beach_cells].max()) >= 0.40
