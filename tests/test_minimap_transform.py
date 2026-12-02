"""Phase-6 acceptance tests for World-HU / minimap-pixel conversion."""

from __future__ import annotations

import pytest

from core import MinimapRenderError, MinimapSettings, MinimapTransform


def test_minimap_001_world_to_pixel_has_explicit_centered_orientation() -> None:
    transform = MinimapTransform.for_map(1000.0, 500.0, MinimapSettings(101, 101))

    north_west = transform.world_to_pixel(-500.0, 250.0)
    south_east = transform.world_to_pixel(500.0, -250.0)
    center = transform.world_to_pixel(0.0, 0.0)
    assert (north_west.x, north_west.y) == pytest.approx((0.0, 25.0))
    assert (south_east.x, south_east.y) == pytest.approx((100.0, 75.0))
    assert (center.x, center.y) == pytest.approx((50.0, 50.0))
    # North maps upward in the world but toward smaller raster Y values.
    assert transform.world_to_pixel(0.0, 100.0).y < transform.world_to_pixel(0.0, -100.0).y


def test_minimap_002_pixel_to_world_roundtrips_known_points() -> None:
    transform = MinimapTransform.for_map(12000.0, 8000.0, MinimapSettings(1024, 768))

    for x_hu, y_hu in ((-6000.0, -4000.0), (6000.0, 4000.0), (0.0, 0.0), (1734.5, -987.25)):
        pixel = transform.world_to_pixel(x_hu, y_hu)
        world = transform.pixel_to_world(pixel.x, pixel.y)
        assert (world.x, world.y) == pytest.approx((x_hu, y_hu))


def test_minimap_003_rectangular_map_preserves_aspect_ratio() -> None:
    transform = MinimapTransform.for_map(12000.0, 8000.0, MinimapSettings(1024, 768))

    assert transform.pixels_per_hu == pytest.approx(1023.0 / 12000.0)
    assert transform.viewport.span_width_px / 12000.0 == pytest.approx(
        transform.viewport.span_height_px / 8000.0
    )
    assert transform.viewport.span_width_px == pytest.approx(1023.0)
    assert transform.viewport.span_height_px == pytest.approx(682.0)


def test_minimap_004_letterbox_viewport_is_centered_and_reports_padding() -> None:
    transform = MinimapTransform.for_map(12000.0, 8000.0, MinimapSettings(1024, 768))

    assert transform.padding_left_px == pytest.approx(0.0)
    assert transform.padding_right_px == pytest.approx(0.0)
    assert transform.padding_top_px == pytest.approx(42.5)
    assert transform.padding_bottom_px == pytest.approx(42.5)
    assert transform.viewport.contains_pixel(512.0, 383.5)
    assert not transform.viewport.contains_pixel(512.0, 0.0)


def test_minimap_transform_maps_all_known_world_corners_without_flip_or_transpose() -> None:
    transform = MinimapTransform.for_map(1000.0, 500.0, MinimapSettings(201, 101))

    north_west = transform.world_to_pixel(-500.0, 250.0)
    north_east = transform.world_to_pixel(500.0, 250.0)
    south_west = transform.world_to_pixel(-500.0, -250.0)
    south_east = transform.world_to_pixel(500.0, -250.0)
    assert (north_west.x, north_west.y) == pytest.approx((0.0, 0.0))
    assert (north_east.x, north_east.y) == pytest.approx((200.0, 0.0))
    assert (south_west.x, south_west.y) == pytest.approx((0.0, 100.0))
    assert (south_east.x, south_east.y) == pytest.approx((200.0, 100.0))


@pytest.mark.parametrize("width,height", [(1, 32), (32, 1), (True, 32), (32, 2.5)])
def test_minimap_018_invalid_output_dimensions_are_explicitly_rejected(width: object, height: object) -> None:
    with pytest.raises(MinimapRenderError) as error:
        MinimapSettings(width, height)  # type: ignore[arg-type]

    assert error.value.code == "invalid_output_dimension"
