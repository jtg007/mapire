"""Phase-4 acceptance tests for the headless terrain core."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    WalkabilityMode,
    Base,
    Faction,
    GridSampling,
    HeightField,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainGenerationError,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WallShape,
    analyze_layout,
    generate_terrain,
    serialize_project,
)


def _state(
    *,
    style: TerrainStyle = TerrainStyle.FLAT,
    height: float = 512.0,
    wall: WallShape = WallShape.GENTLE,
    variation: TerrainVariation = TerrainVariation.SMOOTH,
    seed: int = 1234,
    width: float = 800.0,
    map_width: float = 800.0,
    map_height: float = 800.0,
    routes: tuple[Route, ...] = (),
    junctions: tuple[Junction, ...] = (),
    settings_extra: dict[str, object] | None = None,
) -> ProjectState:
    settings = TerrainSettings(
        style=style,
        terrain_height_hu=height,
        wall_shape=wall,
        variation=variation,
        default_route_width_hu=width,
        # Corridor-shape fixtures isolate route effects; base pads (D-099)
        # and walkability zones (D-103) are tested separately.
        **{"base_pad_radius_hu": None, "walkability_mode": WalkabilityMode.OFF, **(settings_extra or {})},
    )
    return ProjectState(
        map_name="terrain_fixture",
        map_width_hu=map_width,
        map_height_hu=map_height,
        seed=seed,
        be_base=Base(Faction.BE, -300.0, -300.0),
        nf_base=Base(Faction.NF, 300.0, 300.0),
        routes=routes,
        junctions=junctions,
        terrain_settings=settings,
    )


def _l_route(width: float = 100.0) -> Route:
    return Route(
        "main",
        RouteType.MAIN,
        (
            Point2D(-300.0, -300.0),
            Point2D(-300.0, 300.0),
            Point2D(300.0, 300.0),
        ),
        width,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )


def test_terrain_001_flat_is_constant_absolute_hu() -> None:
    result = generate_terrain(_state(style=TerrainStyle.FLAT, height=640), grid_width=9, grid_height=5)

    assert result.heightfield.values.shape == (5, 9)
    assert np.array_equal(result.heightfield.values, np.full((5, 9), 640.0))
    assert result.min_height_hu == 640.0
    assert result.max_height_hu == 640.0


def test_terrain_002_same_seed_is_identical() -> None:
    state = _state(style=TerrainStyle.HILLS, height=1200, variation=TerrainVariation.ROUGH)

    first = generate_terrain(state, grid_width=31, grid_height=17)
    second = generate_terrain(state, grid_width=31, grid_height=17)

    assert np.array_equal(first.heightfield.values, second.heightfield.values)


def test_terrain_003_different_seed_changes_hills() -> None:
    first = generate_terrain(_state(style=TerrainStyle.HILLS, seed=1), grid_width=31, grid_height=17)
    second = generate_terrain(_state(style=TerrainStyle.HILLS, seed=2), grid_width=31, grid_height=17)

    assert not np.array_equal(first.heightfield.values, second.heightfield.values)


def test_terrain_004_canyon_follows_polyline_not_endpoint_chord() -> None:
    result = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=(_l_route(100),)),
        grid_width=9,
        grid_height=9,
    )
    field = result.heightfield

    # The L-route lies exactly on grid samples at (-300,-300), (-300,300),
    # and (300,300).  The endpoint chord would incorrectly lower (0,-300).
    assert field.sample_world(-300, 0) == 0.0
    assert field.sample_world(-300, 300) == 0.0
    assert field.sample_world(0, 300) == 0.0
    # The route's symmetric shoulder (up to 512 HU) reaches this point on an 800 HU map and lowers it
    # to ~430 HU; carving along the chord (212 HU away) would pull it far below the limit.
    assert field.sample_world(0, -300) > 350.0


def test_terrain_005_canyon_does_not_change_layout_authority() -> None:
    state = _state(style=TerrainStyle.CANYON, routes=(_l_route(),))
    before = serialize_project(state)

    result = generate_terrain(state, grid_width=17, grid_height=17)

    assert serialize_project(state) == before
    assert result.metadata.route_ids == ("main",)
    assert len(state.routes) == 1


def test_terrain_006_wider_route_has_wider_low_corridor() -> None:
    narrow = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=(_l_route(100),)),
        grid_width=17,
        grid_height=17,
    )
    wide = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=(_l_route(300),)),
        grid_width=17,
        grid_height=17,
    )

    # Along the vertical leg, x=-225 is 75 HU from its centerline: inside the
    # 300-HU total corridor but outside the 100-HU total corridor.
    narrow_height = narrow.heightfield.sample_world(-225, 0)
    wide_height = wide.heightfield.sample_world(-225, 0)
    assert wide_height < narrow_height
    assert wide_height == 0.0


def test_terrain_effect_route_width_400_vs_800_uses_total_width_semantics() -> None:
    narrow = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=(_l_route(400),)),
        grid_width=65,
        grid_height=65,
    )
    wide = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=(_l_route(800),)),
        grid_width=65,
        grid_height=65,
    )

    center_row = narrow.heightfield.grid_height // 2
    narrow_low_samples = np.count_nonzero(np.isclose(narrow.heightfield.values[center_row], 0.0))
    wide_low_samples = np.count_nonzero(np.isclose(wide.heightfield.values[center_row], 0.0))

    # At y=0 the vertical route leg is x=-300.  Width is total width, hence
    # the 800-HU route has a 400-HU influence radius versus 200 HU for 400.
    assert wide_low_samples > narrow_low_samples
    assert narrow.heightfield.sample_world(0.0, 0.0) > 0.0
    assert wide.heightfield.sample_world(0.0, 0.0) == 0.0


def test_terrain_007_rectangular_world_grid_transform_is_independent() -> None:
    result = generate_terrain(
        _state(style=TerrainStyle.FLAT, height=640, map_width=1200, map_height=600),
        grid_width=7,
        grid_height=4,
    )
    field = result.heightfield

    assert field.values.shape == (4, 7)
    for x, y in ((-600, -300), (0, 0), (600, 300), (250, -125)):
        grid_x, grid_y = field.world_to_grid(x, y)
        roundtrip = field.grid_to_world(grid_x, grid_y)
        assert roundtrip == pytest.approx((x, y))


def test_terrain_008_heightfield_roundtrip_and_absolute_values() -> None:
    field = HeightField(np.array([[100.0, 300.0], [500.0, 700.0]]), 1000, 500)

    assert field.grid_width == 2
    assert field.grid_height == 2
    assert field.sample_world(0, 0) == 400.0
    assert field.sample_world(-500, -250) == 100.0
    assert field.sample_world(500, 250) == 700.0
    assert field.values[0, 0] == 100.0
    with pytest.raises(ValueError):
        field.values[0, 0] = 999.0


def test_terrain_009_height_and_variation_effects_are_measurable() -> None:
    low = generate_terrain(_state(style=TerrainStyle.HILLS, height=512), grid_width=31, grid_height=31)
    high = generate_terrain(_state(style=TerrainStyle.HILLS, height=2048), grid_width=31, grid_height=31)
    smooth = generate_terrain(
        _state(style=TerrainStyle.HILLS, variation=TerrainVariation.SMOOTH), grid_width=31, grid_height=31
    )
    rough = generate_terrain(
        _state(style=TerrainStyle.HILLS, variation=TerrainVariation.ROUGH), grid_width=31, grid_height=31
    )

    assert high.max_height_hu == pytest.approx(low.max_height_hu * 4)
    assert high.heightfield.values[10, 10] == pytest.approx(low.heightfield.values[10, 10] * 4)
    assert not np.array_equal(smooth.heightfield.values, rough.heightfield.values)
    assert np.var(np.diff(rough.heightfield.values, axis=1)) > np.var(np.diff(smooth.heightfield.values, axis=1))


def test_terrain_011_wall_shape_changes_canyon_transition() -> None:
    gentle = generate_terrain(
        _state(style=TerrainStyle.CANYON, wall=WallShape.GENTLE, routes=(_l_route(100),)),
        grid_width=33,
        grid_height=33,
    )
    cliff = generate_terrain(
        _state(style=TerrainStyle.CANYON, wall=WallShape.CLIFF, routes=(_l_route(100),)),
        grid_width=33,
        grid_height=33,
    )

    gentle_height = gentle.heightfield.sample_world(-225, 0)
    cliff_height = cliff.heightfield.sample_world(-225, 0)
    assert cliff_height > gentle_height
    assert cliff_height != gentle_height


def test_terrain_010_explicit_junction_closes_geometric_corridor_gap() -> None:
    junction = Junction("j1", 0.0, 0.0)
    routes = (
        Route(
            "left",
            RouteType.MAIN,
            (Point2D(-300.0, 0.0), Point2D(-50.0, 0.0)),
            100.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.junction("j1"),
        ),
        Route(
            "right",
            RouteType.MAIN,
            (Point2D(50.0, 0.0), Point2D(300.0, 0.0)),
            100.0,
            RouteEndpoint.junction("j1"),
            RouteEndpoint.base(Faction.NF),
        ),
    )
    result = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, routes=routes, junctions=(junction,)),
        grid_width=17,
        grid_height=17,
    )

    assert result.heightfield.sample_world(0, 0) == 0.0


def test_terrain_canyon_preserves_layout_connectivity_invariant() -> None:
    junction = Junction("j1", 0.0, 0.0)
    resource = Resource("r1", 0.0, 150.0)
    routes = (
        Route(
            "be-j1",
            RouteType.MAIN,
            (Point2D(-300.0, -300.0), Point2D(0.0, 0.0)),
            400.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.junction("j1"),
        ),
        Route(
            "j1-nf",
            RouteType.MAIN,
            (Point2D(0.0, 0.0), Point2D(300.0, 300.0)),
            400.0,
            RouteEndpoint.junction("j1"),
            RouteEndpoint.base(Faction.NF),
        ),
        Route(
            "j1-r1",
            RouteType.SIDE,
            (Point2D(0.0, 0.0), Point2D(0.0, 150.0)),
            300.0,
            RouteEndpoint.junction("j1"),
            RouteEndpoint.resource("r1"),
        ),
    )
    state = replace(
        _state(
            style=TerrainStyle.CANYON,
            height=1000,
            routes=routes,
            junctions=(junction,),
        ),
        resources=(resource,),
    )
    before_serialized = serialize_project(state)
    before_route_ids = tuple(route.route_id for route in state.routes)
    before_endpoints = tuple(
        (route.route_id, route.start_endpoint, route.end_endpoint)
        for route in state.routes
    )
    before_junctions = state.junctions
    before_analysis = analyze_layout(state)

    generate_terrain(state, grid_width=33, grid_height=33)

    after_analysis = analyze_layout(state)
    assert serialize_project(state) == before_serialized
    assert tuple(route.route_id for route in state.routes) == before_route_ids
    assert tuple(
        (route.route_id, route.start_endpoint, route.end_endpoint)
        for route in state.routes
    ) == before_endpoints
    assert state.junctions == before_junctions
    assert after_analysis.connectivity.base_connectivity == before_analysis.connectivity.base_connectivity
    assert after_analysis.connectivity.reachable_from_be == before_analysis.connectivity.reachable_from_be
    assert after_analysis.connectivity.reachable_from_nf == before_analysis.connectivity.reachable_from_nf
    assert after_analysis.connectivity.unreachable_resources == before_analysis.connectivity.unreachable_resources
    assert after_analysis.route_redundancy == before_analysis.route_redundancy


def test_custom_001_orientation_and_explicit_hu_mapping() -> None:
    source = np.array([[0.0, 1.0], [2.0, 3.0]])
    result = generate_terrain(
        _state(style=TerrainStyle.CUSTOM_HEIGHTMAP),
        grid_width=3,
        grid_height=3,
        custom_heightmap=source,
        heightmap_min_hu=100,
        heightmap_max_hu=700,
    )

    assert np.array_equal(
        result.heightfield.values,
        np.array([[100.0, 200.0, 300.0], [300.0, 400.0, 500.0], [500.0, 600.0, 700.0]]),
    )


def test_custom_002_resampling_is_deterministic_and_no_hidden_normalization() -> None:
    source = np.array([[10.0, 20.0], [30.0, 40.0]])
    state = _state(
        style=TerrainStyle.CUSTOM_HEIGHTMAP,
        settings_extra={"heightmap_min_hu": -200.0, "heightmap_max_hu": 600.0},
    )

    first = generate_terrain(state, grid_width=7, grid_height=5, custom_heightmap=source)
    second = generate_terrain(state, grid_width=7, grid_height=5, custom_heightmap=source)

    assert np.array_equal(first.heightfield.values, second.heightfield.values)
    assert first.heightfield.values[0, 0] == -200.0
    assert first.heightfield.values[-1, -1] == 600.0


def test_custom_absolute_heightfield_source_is_not_renormalized() -> None:
    source = HeightField(np.array([[100.0, 300.0], [500.0, 700.0]]), 1000, 500)
    result = generate_terrain(
        _state(
            style=TerrainStyle.CUSTOM_HEIGHTMAP,
            settings_extra={"heightmap_min_hu": 0.0, "heightmap_max_hu": 1.0},
        ),
        grid_width=2,
        grid_height=2,
        custom_heightmap=source,
    )

    assert np.array_equal(result.heightfield.values, source.values)


def test_custom_003_missing_source_or_hu_range_is_explicitly_rejected() -> None:
    with pytest.raises(TerrainGenerationError) as missing_source:
        generate_terrain(_state(style=TerrainStyle.CUSTOM_HEIGHTMAP), grid_width=5, grid_height=5)
    assert missing_source.value.code == "heightmap_missing"

    with pytest.raises(TerrainGenerationError) as missing_range:
        generate_terrain(
            _state(style=TerrainStyle.CUSTOM_HEIGHTMAP),
            grid_width=5,
            grid_height=5,
            custom_heightmap=np.zeros((2, 2)),
        )
    assert missing_range.value.code == "missing_heightmap_range"


def test_custom_004_heightmap_settings_roundtrip_without_schema_change() -> None:
    state = _state(
        style=TerrainStyle.CUSTOM_HEIGHTMAP,
        settings_extra={
            "heightmap_path": "assets/height.png",
            "heightmap_min_hu": -64.0,
            "heightmap_max_hu": 768.0,
        },
    )

    from core import deserialize_project

    assert deserialize_project(serialize_project(state)) == state


def test_terrain_generator_is_read_only_and_sampling_is_source_independent() -> None:
    state = _state(style=TerrainStyle.CANYON, routes=(_l_route(),))
    before = serialize_project(state)
    result = generate_terrain(state, sampling=GridSampling(11, 7))

    assert result.heightfield.grid_width == 11
    assert result.heightfield.grid_height == 7
    assert serialize_project(state) == before


def test_terrain_d099_base_pad_flattens_disc_around_each_base() -> None:
    from core.terrain.heightfield import GridSampling as _Sampling

    plain = generate_terrain(_state(style=TerrainStyle.CANYON, height=1000, map_width=4000.0, map_height=4000.0),
                             sampling=_Sampling(81, 81)).heightfield
    padded = generate_terrain(
        _state(style=TerrainStyle.CANYON, height=1000, map_width=4000.0, map_height=4000.0,
               settings_extra={"base_pad_radius_hu": 400.0}),
        sampling=_Sampling(81, 81),
    ).heightfield
    for x, y in ((-300.0, -300.0), (300.0, 300.0)):
        assert plain.sample_world(x, y) == pytest.approx(1000.0, abs=150.0)
        for dx, dy in ((0.0, 0.0), (350.0, 0.0), (0.0, -350.0)):
            assert padded.sample_world(x + dx, y + dy) == pytest.approx(0.0, abs=1e-6)
    # Far from both bases the canyon height is unchanged.
    assert padded.sample_world(1800.0, -1800.0) == pytest.approx(plain.sample_world(1800.0, -1800.0))


def test_terrain_d099_legacy_projects_without_pad_field_keep_previous_terrain() -> None:
    from core.serialization import project_from_dict, project_to_dict

    state = _state(style=TerrainStyle.CANYON, height=1000, settings_extra={"base_pad_radius_hu": 400.0})
    payload = project_to_dict(state)
    assert project_from_dict(payload).terrain_settings.base_pad_radius_hu == 400.0
    del payload["terrain_settings"]["base_pad_radius_hu"]
    assert project_from_dict(payload).terrain_settings.base_pad_radius_hu is None
    assert TerrainSettings().base_pad_radius_hu == 2048.0
