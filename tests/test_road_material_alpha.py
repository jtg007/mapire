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
