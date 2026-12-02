"""Phase-6 acceptance tests for deterministic headless minimap rendering."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    Junction,
    MinimapExportError,
    MinimapRenderError,
    MinimapRenderer,
    MinimapSettings,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    analyze_layout,
    analyze_terrain,
    render_minimap,
    serialize_project,
)
from core.minimap.renderer import (
    BE_BASE_COLOR,
    JUNCTION_COLOR,
    MAIN_ROUTE_COLOR,
    NF_BASE_COLOR,
    PADDING_COLOR,
    RESOURCE_COLOR,
)


def _state(
    *,
    width: float = 1000.0,
    height: float = 1000.0,
    be: tuple[float, float] | None = None,
    nf: tuple[float, float] | None = None,
    resources: tuple[Resource, ...] = (),
    routes: tuple[Route, ...] = (),
    junctions: tuple[Junction, ...] = (),
) -> ProjectState:
    return ProjectState(
        map_name="minimap_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=27,
        be_base=Base(Faction.BE, *be) if be is not None else None,
        nf_base=Base(Faction.NF, *nf) if nf is not None else None,
        resources=resources,
        routes=routes,
        junctions=junctions,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, default_route_width_hu=100.0),
    )


def _terrain(values: np.ndarray, width: float = 1000.0, height: float = 1000.0) -> TerrainResult:
    field = HeightField(values, width, height)
    return TerrainResult(
        heightfield=field,
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(float(values.min()), float(values.max())),
    )


def _flat(width: float = 1000.0, height: float = 1000.0, value: float = 0.0) -> TerrainResult:
    return _terrain(np.full((3, 3), value, dtype=np.float64), width, height)


def _pixel_color(result: object, x_hu: float, y_hu: float) -> tuple[int, int, int]:
    transform = result.transform  # type: ignore[attr-defined]
    pixel = transform.world_to_pixel(x_hu, y_hu)
    image = result.image  # type: ignore[attr-defined]
    return tuple(image[int(round(pixel.y)), int(round(pixel.x))])


def test_minimap_005_asymmetric_heightfield_uses_existing_heightfield_orientation() -> None:
    # HeightField rows increase with World-Y: row 0 is south, row 1 north.
    result = render_minimap(
        _state(width=200.0, height=100.0),
        _terrain(np.array([[10.0, 20.0], [30.0, 40.0]]), 200.0, 100.0),
        MinimapSettings(201, 101),
    )

    assert tuple(result.image[0, 0]) == (170, 170, 170)  # NW: 30 HU
    assert tuple(result.image[0, -1]) == (255, 255, 255)  # NE: 40 HU
    assert tuple(result.image[-1, 0]) == (0, 0, 0)  # SW: 10 HU
    assert tuple(result.image[-1, -1]) == (85, 85, 85)  # SE: 20 HU


def test_minimap_006_flat_terrain_is_deterministic_without_normalization_divide_by_zero() -> None:
    state = _state()
    terrain = _flat(value=640.0)

    first = render_minimap(state, terrain, MinimapSettings(101, 101))
    second = render_minimap(state, terrain, MinimapSettings(101, 101))

    assert np.array_equal(first.image, second.image)
    assert np.all(first.image == np.array((128, 128, 128), dtype=np.uint8))
    assert first.metadata.terrain_is_flat is True
    assert first.metadata.terrain_min_height_hu == 640.0
    assert first.metadata.terrain_max_height_hu == 640.0


def test_minimap_007_route_uses_its_actual_polyline_not_its_endpoint_chord() -> None:
    route = Route(
        "l-route",
        RouteType.MAIN,
        (Point2D(-400.0, -300.0), Point2D(-400.0, 200.0), Point2D(300.0, 200.0)),
        80.0,
    )
    result = render_minimap(_state(routes=(route,)), _flat(), MinimapSettings(101, 101))

    assert _pixel_color(result, -400.0, 0.0) == MAIN_ROUTE_COLOR
    assert _pixel_color(result, 0.0, 200.0) == MAIN_ROUTE_COLOR
    # The diagonal endpoint chord would have painted this point; the polyline does not.
    assert _pixel_color(result, 0.0, -300.0) == (128, 128, 128)


def test_minimap_008_route_width_is_rendered_from_its_world_hu_width() -> None:
    narrow_route = Route("route", RouteType.MAIN, (Point2D(-800.0, 0.0), Point2D(800.0, 0.0)), 400.0)
    wide_route = replace(narrow_route, width_hu=800.0)
    settings = MinimapSettings(201, 201)
    narrow = render_minimap(_state(width=2000.0, height=2000.0, routes=(narrow_route,)), _flat(2000.0, 2000.0), settings)
    wide = render_minimap(_state(width=2000.0, height=2000.0, routes=(wide_route,)), _flat(2000.0, 2000.0), settings)

    center_x = 100
    narrow_footprint = np.count_nonzero(np.all(narrow.image[:, center_x] == MAIN_ROUTE_COLOR, axis=1))
    wide_footprint = np.count_nonzero(np.all(wide.image[:, center_x] == MAIN_ROUTE_COLOR, axis=1))
    assert wide_footprint > narrow_footprint


def test_minimap_009_visual_crossing_without_explicit_junction_has_no_junction_marker() -> None:
    horizontal = Route("a-main", RouteType.MAIN, (Point2D(-400.0, 0.0), Point2D(400.0, 0.0)), 40.0)
    vertical = Route("z-side", RouteType.SIDE, (Point2D(0.0, -400.0), Point2D(0.0, 400.0)), 40.0)
    result = render_minimap(_state(routes=(horizontal, vertical)), _flat(), MinimapSettings(101, 101))

    assert _pixel_color(result, 0.0, 0.0) != JUNCTION_COLOR
    assert not np.any(np.all(result.image == JUNCTION_COLOR, axis=2))


def test_minimap_010_explicit_junction_is_rendered_as_a_marker() -> None:
    junction = Junction("junction-1", 0.0, 0.0)
    result = render_minimap(_state(junctions=(junction,)), _flat(), MinimapSettings(101, 101))

    assert _pixel_color(result, 0.0, 0.0) == JUNCTION_COLOR


def test_minimap_011_bases_and_resource_markers_use_their_world_positions() -> None:
    resource = Resource("center", 0.0, 0.0)
    result = render_minimap(
        _state(be=(-300.0, -300.0), nf=(300.0, 300.0), resources=(resource,)),
        _flat(),
        MinimapSettings(101, 101),
    )

    assert _pixel_color(result, -300.0, -300.0) == BE_BASE_COLOR
    assert _pixel_color(result, 300.0, 300.0) == NF_BASE_COLOR
    assert _pixel_color(result, 0.0, 0.0) == RESOURCE_COLOR


def test_minimap_012_same_input_produces_identical_result_and_metadata() -> None:
    route = Route("route", RouteType.MAIN, (Point2D(-400.0, 0.0), Point2D(400.0, 0.0)), 100.0)
    state = _state(routes=(route,))
    first = render_minimap(state, _flat(), MinimapSettings(128, 96))
    second = render_minimap(state, _flat(), MinimapSettings(128, 96))

    assert np.array_equal(first.image, second.image)
    assert first.transform == second.transform
    assert first.metadata == second.metadata
    assert first.png_bytes() == second.png_bytes()


def test_minimap_renderer_facade_and_heightfield_input_share_the_same_render_path() -> None:
    terrain = _flat()
    state = _state()
    settings = MinimapSettings(64, 64)

    direct = render_minimap(state, terrain, settings)
    facade = MinimapRenderer(settings).render(state, terrain.heightfield)

    assert np.array_equal(direct.image, facade.image)
    assert direct.transform == facade.transform


def test_minimap_013_png_export_is_deterministic_and_refuses_implicit_overwrite(tmp_path: object) -> None:
    result = render_minimap(_state(), _flat(), MinimapSettings(64, 64))
    target = tmp_path / "minimap.png"  # type: ignore[operator]

    assert result.save_png(target) == target
    assert target.read_bytes() == result.png_bytes()  # type: ignore[union-attr]
    with pytest.raises(MinimapExportError) as error:
        result.save_png(target)
    assert error.value.code == "destination_exists"
    assert result.save_png(target, overwrite=True) == target
    assert target.read_bytes() == result.png_bytes()  # type: ignore[union-attr]


def test_minimap_014_and_015_render_does_not_mutate_state_heightfield_or_analyzer_results() -> None:
    route = Route("route", RouteType.MAIN, (Point2D(-400.0, 0.0), Point2D(400.0, 0.0)), 100.0)
    state = _state(be=(-400.0, 0.0), nf=(400.0, 0.0), routes=(route,))
    terrain = _terrain(np.array([[0.0, 100.0], [200.0, 300.0]]))
    before_state = serialize_project(state)
    before_values = terrain.heightfield.values.copy()
    before_layout = analyze_layout(state)
    before_terrain = analyze_terrain(state, terrain, max_slope_degrees=45.0)

    result = render_minimap(state, terrain, MinimapSettings(128, 96))

    assert serialize_project(state) == before_state
    assert np.array_equal(terrain.heightfield.values, before_values)
    assert analyze_layout(state) == before_layout
    assert analyze_terrain(state, terrain, max_slope_degrees=45.0) == before_terrain
    with pytest.raises(ValueError):
        result.image[0, 0] = (0, 0, 0)


def test_minimap_016_resolution_changes_do_not_shift_normalized_world_positions() -> None:
    state = _state(be=(-250.0, -125.0), nf=(250.0, 125.0))
    terrain = _flat()
    small = render_minimap(state, terrain, MinimapSettings(256, 256))
    large = render_minimap(state, terrain, MinimapSettings(1024, 1024))

    for x_hu, y_hu in ((-250.0, -125.0), (250.0, 125.0), (0.0, 0.0)):
        small_pixel = small.transform.world_to_pixel(x_hu, y_hu)
        large_pixel = large.transform.world_to_pixel(x_hu, y_hu)
        small_x = (small_pixel.x - small.map_viewport.left_px) / small.map_viewport.span_width_px
        small_y = (small_pixel.y - small.map_viewport.top_px) / small.map_viewport.span_height_px
        large_x = (large_pixel.x - large.map_viewport.left_px) / large.map_viewport.span_width_px
        large_y = (large_pixel.y - large.map_viewport.top_px) / large.map_viewport.span_height_px
        assert (small_x, small_y) == pytest.approx((large_x, large_y))


def test_minimap_017_rectangular_output_renders_centered_letterbox_without_stretching() -> None:
    result = render_minimap(
        _state(width=12000.0, height=8000.0),
        _flat(12000.0, 8000.0),
        MinimapSettings(1024, 768),
    )

    assert result.image.shape == (768, 1024, 3)
    assert result.transform.viewport.span_width_px / 12000.0 == pytest.approx(
        result.transform.viewport.span_height_px / 8000.0
    )
    assert tuple(result.image[0, 512]) == PADDING_COLOR
    assert tuple(result.image[384, 512]) == (128, 128, 128)


def test_minimap_rejects_terrain_that_does_not_match_project_world_dimensions() -> None:
    with pytest.raises(MinimapRenderError) as error:
        render_minimap(_state(), _flat(900.0, 1000.0), MinimapSettings(64, 64))

    assert error.value.code == "dimension_mismatch"
