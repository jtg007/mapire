"""D-103: walkability zones are detected automatically and enforced in the heights."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np

from core import Point2D, WalkabilityMode, analyze_terrain, generate_terrain
from core.terrain.walkability import WalkabilityOverride, WalkabilityProfile, enforce_walkability

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from generate_medium_classic_candidate import build_candidate_state  # noqa: E402

WIDTH = HEIGHT = 2000.0
N = 41  # 50 HU spacing


def _grid() -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-WIDTH / 2, WIDTH / 2, N)
    ys = np.linspace(-HEIGHT / 2, HEIGHT / 2, N)
    return np.meshgrid(xs, ys)


def _rim_terrain(ramp_width_hu: float) -> np.ndarray:
    """Flat floor, a 300 HU high rim plateau along the north edge, joined by a ramp."""

    _, grid_y = _grid()
    start = 400.0
    t = np.clip((grid_y - start) / ramp_width_hu, 0.0, 1.0)
    return 300.0 * t


def _max_step_grade(heights: np.ndarray, mask: np.ndarray) -> float:
    """Smallest grade of any edge entering ``mask`` from outside (lower = easier to walk in)."""

    spacing = WIDTH / (N - 1)
    grades = []
    rows, cols = heights.shape
    for y in range(rows):
        for x in range(cols):
            if not mask[y, x]:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < cols and 0 <= ny < rows and not mask[ny, nx]:
                    grades.append((heights[y, x] - heights[ny, nx]) / spacing)
    return min(grades)


def test_steep_narrow_edge_rim_is_detected_and_closed() -> None:
    heights = _rim_terrain(ramp_width_hu=150.0)  # ~63 degree band: steeper than the 30 degree intent
    enforced, result = enforce_walkability(heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),))
    assert len(result.zones) == 1
    zone = result.zones[0]
    assert zone.elevated and not zone.walkable and zone.source == "auto"
    mask = result.zone_labels == zone.zone_id
    limit = math.tan(math.radians(WalkabilityProfile().nav_slope_limit_degrees))
    assert _max_step_grade(enforced, mask) > limit
    # Play area heights are never changed.
    assert np.array_equal(enforced[result.zone_labels < 0], heights[result.zone_labels < 0])


def test_gentle_rim_stays_play_area() -> None:
    heights = _rim_terrain(ramp_width_hu=1000.0)  # ~17 degrees: intended walkable slope
    enforced, result = enforce_walkability(heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),))
    assert result.zones == ()
    assert np.array_equal(enforced, heights)


def test_lower_basin_stays_walkable() -> None:
    grid_x, grid_y = _grid()
    heights = np.where(np.hypot(grid_x - 400.0, grid_y - 400.0) < 250.0, -300.0, 0.0)
    enforced, result = enforce_walkability(heights, WIDTH, HEIGHT, (Point2D(-500.0, -500.0),))
    assert len(result.zones) == 1
    assert not result.zones[0].elevated and result.zones[0].walkable
    assert np.array_equal(enforced, heights)


def test_override_reopens_rim_and_changes_heights_measurably() -> None:
    heights = _rim_terrain(ramp_width_hu=150.0)
    closed, _ = enforce_walkability(heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),))
    opened, result = enforce_walkability(
        heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),), overrides=(WalkabilityOverride(0.0, 900.0, True),)
    )
    assert result.zones[0].walkable and result.zones[0].source == "override"
    assert np.array_equal(opened, heights)
    assert float(np.abs(closed - opened).max()) > 0.0


def test_override_on_play_area_is_ignored() -> None:
    heights = _rim_terrain(ramp_width_hu=150.0)
    _, result = enforce_walkability(
        heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),), overrides=(WalkabilityOverride(0.0, -500.0, False),)
    )
    assert len(result.ignored_overrides) == 1


def test_thin_wall_strips_are_not_zones() -> None:
    _, grid_y = _grid()
    # A staircase wall: every vertex row is level, rows differ by 200 HU.
    heights = np.where(grid_y > 400.0, np.floor((grid_y - 400.0) / 50.0) * 200.0, 0.0)
    _, result = enforce_walkability(heights, WIDTH, HEIGHT, (Point2D(0.0, -500.0),))
    assert all(zone.vertex_count > N for zone in result.zones) or result.zones == ()


def test_medium_canyon_closes_plateau_and_keeps_resources_reachable() -> None:
    state = build_candidate_state()
    terrain = generate_terrain(state)
    walkability = terrain.walkability
    assert walkability is not None
    assert walkability.unwalkable_zones, "the outer plateau must be closed automatically"
    largest = max(walkability.zones, key=lambda zone: zone.vertex_count)
    assert not largest.walkable and largest.elevated
    analysis = analyze_terrain(state, terrain, max_slope_degrees=30.0)
    connectivity = analysis.terrain_connectivity
    assert connectivity is not None and connectivity.connected_under_slope_threshold
    assert connectivity.unreachable_from_be == () and connectivity.unreachable_from_nf == ()


def test_mode_off_keeps_previous_terrain() -> None:
    state = build_candidate_state()
    off = replace(state, terrain_settings=replace(state.terrain_settings, walkability_mode=WalkabilityMode.OFF))
    auto = generate_terrain(state)
    plain = generate_terrain(off)
    assert plain.walkability is None
    assert not np.array_equal(auto.heightfield.values, plain.heightfield.values)


def test_generation_is_deterministic() -> None:
    state = build_candidate_state()
    first = generate_terrain(state)
    second = generate_terrain(state)
    assert np.array_equal(first.heightfield.values, second.heightfield.values)
    assert np.array_equal(first.walkability.zone_labels, second.walkability.zone_labels)


def test_water_is_excluded_from_walkability_zones_and_never_raises_shoreline_walls() -> None:
    grid_x, grid_y = _grid()
    water_level = 280.0
    # North half = flat dry coastal beach (340 HU), south half = submerged ocean (120 HU),
    # plus one isolated dry offshore rocky islet (420 HU) in the south-west water.
    heights = np.where(grid_y >= 0.0, 340.0, 120.0)
    islet_mask = np.hypot(grid_x + 450.0, grid_y + 550.0) <= 220.0
    heights = np.where(islet_mask, 420.0, heights)
    intent = (grid_y >= 0.0) & (~islet_mask)

    enforced, result = enforce_walkability(
        heights,
        WIDTH,
        HEIGHT,
        (Point2D(0.0, 400.0),),
        intent_mask=intent,
        water_level_hu=water_level,
    )
    # Submerged ocean vertices must never become a clickable zone (zone_labels == -1).
    submerged = heights <= water_level + 6.0
    assert np.all(result.zone_labels[submerged] == -1)
    # Trying to block the ocean via an override must be ignored and leave the shoreline untouched.
    enforced_with_water_click, clicked_result = enforce_walkability(
        heights,
        WIDTH,
        HEIGHT,
        (Point2D(0.0, 400.0),),
        overrides=(WalkabilityOverride(500.0, -600.0, False),),
        intent_mask=intent,
        water_level_hu=water_level,
    )
    assert len(clicked_result.ignored_overrides) == 1
    assert np.array_equal(enforced_with_water_click, enforced)
    # The dry offshore islet stays its own independent elevated zone (not merged with the ocean).
    assert len(result.zones) == 1
    assert result.zones[0].elevated and not result.zones[0].walkable


def test_coast_and_islands_ocean_clicks_never_create_coastal_walls() -> None:
    from core import GridSampling, TerrainStyle, load_project
    from tests.test_canyon_shaping import EXAMPLE

    base = load_project(EXAMPLE)
    for style in (TerrainStyle.COAST, TerrainStyle.ISLANDS):
        state = replace(
            base,
            terrain_result=None,
            terrain_settings=replace(base.terrain_settings, style=style, terrain_height_hu=1280.0),
        )
        terrain = generate_terrain(state, sampling=GridSampling(65, 49))
        assert terrain.walkability is not None
        assert terrain.water_level_hu is not None
        vals = terrain.heightfield.values
        submerged = vals <= terrain.water_level_hu + 6.0
        assert submerged.any()
        assert np.all(terrain.walkability.zone_labels[submerged] == -1)
        # Pick a submerged ocean point and verify overriding it has zero effect on heights.
        sy, sx = np.argwhere(submerged)[0]
        wx, wy = terrain.heightfield.grid_to_world(int(sx), int(sy))
        state_override = replace(
            state,
            terrain_settings=replace(state.terrain_settings, walkability_overrides=((wx, wy, False),)),
        )
        terrain_override = generate_terrain(state_override, sampling=GridSampling(65, 49))
        assert np.array_equal(terrain_override.heightfield.values, vals)


def test_unwalkable_escarpment_raises_solid_bluff_without_thin_razor_wall() -> None:
    """Enforcing an unwalkable zone lifts its interior solidly (no hollow moat behind a 1-cell fence)."""

    from core import WalkabilityBrushStroke

    heights = np.zeros((N, N), dtype=np.float64)
    stroke = WalkabilityBrushStroke(
        blocked=True,
        points=(Point2D(0.0, 0.0),),
        radius_hu=320.0,
        raise_terrain=True,
    )
    enforced, result = enforce_walkability(
        heights,
        WIDTH,
        HEIGHT,
        (Point2D(-800.0, -800.0),),
        brush_strokes=(stroke,),
        auto_zones=False,
    )
    assert len(result.zones) == 1
    zone = result.zones[0]
    assert not zone.walkable and zone.source == "brush"
    mask = result.zone_labels == zone.zone_id
    limit = math.tan(math.radians(WalkabilityProfile().nav_slope_limit_degrees))
    assert _max_step_grade(enforced, mask) > limit
    # Center of painted plateau must sit at the same solid elevation as its rim (no hollow crater).
    center_h = float(enforced[N // 2, N // 2])
    rim_min = float(enforced[mask].min())
    assert center_h >= rim_min - 1.0 and center_h >= 64.0
    # Play area outside the painted brush stays completely untouched.
    assert np.all(enforced[~mask] == 0.0)


def test_free_block_and_unblock_brush_strokes_manual_mode_and_serialization() -> None:
    from core import (
        AddWalkabilityBrushStrokes,
        ClearWalkabilityEdits,
        GridSampling,
        TerrainStyle,
        WalkabilityBrushStroke,
        deserialize_project,
        load_project,
        serialize_project,
    )
    from tests.test_canyon_shaping import EXAMPLE

    base = load_project(EXAMPLE)
    coast = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(base.terrain_settings, style=TerrainStyle.COAST, terrain_height_hu=1280.0),
    )
    t_auto = generate_terrain(coast, sampling=GridSampling(65, 49))
    assert t_auto.walkability is not None and t_auto.walkability.unwalkable_zones

    # 1. Unblock brush carves a playable opening directly out of an auto-blocked zone.
    z0 = max(t_auto.walkability.unwalkable_zones, key=lambda z: z.vertex_count)
    unblock_stroke = WalkabilityBrushStroke(
        blocked=False,
        points=(Point2D(z0.representative_x, z0.representative_y),),
        radius_hu=1200.0,
    )
    s_unblocked = AddWalkabilityBrushStrokes((unblock_stroke,)).apply(coast)
    t_unblocked = generate_terrain(s_unblocked, sampling=GridSampling(65, 49))
    assert t_unblocked.walkability is not None
    gx, gy = t_unblocked.heightfield.world_to_grid(z0.representative_x, z0.representative_y)
    assert t_unblocked.walkability.zone_at(int(round(gx)), int(round(gy))) is None

    # 2. Manual-only mode (WalkabilityMode.OFF + Block + stroke) enforces ONLY painted dry zones (never water).
    block_stroke = WalkabilityBrushStroke(
        blocked=True,
        points=(Point2D(0.0, 2000.0), Point2D(1200.0, 2000.0)),
        radius_hu=900.0,
    )
    manual_state = replace(
        coast,
        terrain_settings=replace(
            coast.terrain_settings,
            walkability_mode=WalkabilityMode.OFF,
            walkability_brush_strokes=(block_stroke,),
        ),
    )
    t_manual = generate_terrain(manual_state, sampling=GridSampling(65, 49))
    assert t_manual.walkability is not None
    assert len(t_manual.walkability.unwalkable_zones) >= 1
    assert all(z.source == "brush" for z in t_manual.walkability.unwalkable_zones)
    submerged = t_manual.heightfield.values <= float(t_manual.water_level_hu) + 6.0
    assert np.all(t_manual.walkability.zone_labels[submerged] == -1)

    # 3. Serialization round-trip + ClearWalkabilityEdits.
    rt = deserialize_project(serialize_project(manual_state))
    assert rt.terrain_settings.walkability_brush_strokes == (block_stroke,)
    cleared = ClearWalkabilityEdits().apply(rt)
    assert cleared.terrain_settings.walkability_brush_strokes == ()
    assert cleared.terrain_settings.walkability_overrides == ()


def test_narrow_256_hu_side_route_stays_continuously_walkable_beside_tall_cliffs() -> None:
    """Narrow 256 HU infantry side routes beside 1536 HU cliffs must survive global smoothing."""

    from core import (
        Base,
        Faction,
        GridSampling,
        ProjectState,
        Resource,
        Route,
        RouteEndpoint,
        RouteType,
        TerrainSettings,
        TerrainStyle,
        WallShape,
    )

    state = ProjectState(
        map_name="narrow_side_route",
        map_width_hu=12288.0,
        map_height_hu=8192.0,
        seed=77,
        be_base=Base(Faction.BE, -4200.0, 0.0),
        nf_base=Base(Faction.NF, 4200.0, 0.0),
        resources=(
            Resource("res-north", 0.0, 2200.0, barracks_spot=False),
        ),
        routes=(
            Route(
                "main-1",
                RouteType.MAIN,
                (Point2D(-4200.0, 0.0), Point2D(4200.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
            Route(
                "side-narrow-be",
                RouteType.SIDE,
                (Point2D(-4200.0, 0.0), Point2D(-2200.0, 2200.0), Point2D(0.0, 2200.0)),
                256.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.resource("res-north"),
            ),
            Route(
                "side-narrow-nf",
                RouteType.SIDE,
                (Point2D(0.0, 2200.0), Point2D(2200.0, 2200.0), Point2D(4200.0, 0.0)),
                256.0,
                RouteEndpoint.resource("res-north"),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1536.0,
            wall_shape=WallShape.CLIFF,
            default_route_width_hu=1024.0,
            base_pad_radius_hu=1280.0,
            resource_pad_radius_hu=512.0,
            smoothing_sigma_hu=280.0,
            walkability_mode=WalkabilityMode.AUTO,
        ),
    )

    terrain = generate_terrain(state)
    field = terrain.heightfield
    assert terrain.walkability is not None

    # Every sample along the narrow 256 HU path stays at walkable floor elevation (never buried by smoothing).
    for t in np.linspace(0.0, 1.0, 25):
        x = -2200.0 + 2200.0 * float(t)
        y = 2200.0
        z = field.sample_world(x, y)
        assert z < 160.0, f"256 HU side route buried at ({x:.0f}, {y:.0f}): z={z:.1f} HU"
        gx, gy = field.world_to_grid(x, y)
        assert terrain.walkability.zone_at(int(round(gx)), int(round(gy))) is None

    analysis = analyze_terrain(state, terrain, max_slope_degrees=30.0)
    assert analysis.terrain_connectivity is not None
    assert analysis.terrain_connectivity.connected_under_slope_threshold
    assert analysis.terrain_connectivity.unreachable_from_be == ()
    assert analysis.terrain_connectivity.unreachable_from_nf == ()
    narrow_reports = [r for r in analysis.routes if r.route_id.startswith("side-narrow")]
    assert len(narrow_reports) == 2
    assert all(r.max_centerline_slope_degrees < 30.0 for r in narrow_reports)


def test_road_edges_have_symmetric_shoulders_without_one_sided_cliff_dropoff() -> None:
    """Both sides of a road must transition symmetrically via controlled cosine shoulders."""

    from core import GridSampling, Route, RouteType
    from core.terrain.road import carve_protected_routes

    width_hu = 4096.0
    height_hu = 4096.0
    sampling = GridSampling(129, 129)
    xs = np.linspace(-width_hu / 2.0, width_hu / 2.0, sampling.grid_width)
    ys = np.linspace(-height_hu / 2.0, height_hu / 2.0, sampling.grid_height)
    _gx, gy = np.meshgrid(xs, ys)

    # Asymmetric surroundings: north (+Y) sits near 1024 HU cliff, south (-Y) sits near 960 HU.
    raw = np.where(gy > 180.0, 1024.0, np.where(gy < -180.0, 960.0, 0.0))
    route = Route(
        "r-sym-shoulder",
        RouteType.SIDE,
        (Point2D(-1600.0, 0.0), Point2D(1600.0, 0.0)),
        256.0,
    )
    carved, mask = carve_protected_routes(
        raw,
        (route,),
        width_hu,
        height_hu,
        sampling,
        endpoint_heights=None,
        shoulder_slope_deg=34.0,
    )
    mid_col = sampling.grid_width // 2
    center_row = sampling.grid_height // 2
    # Core is level at 0 HU
    assert abs(float(carved[center_row, mid_col])) < 1.0
    assert bool(mask[center_row, mid_col])

    # Check left (+Y) and right (-Y) bank profiles at matching offsets outside the road edge.
    spacing = height_hu / (sampling.grid_height - 1)
    north_slopes = []
    south_slopes = []
    for k in range(1, 14):
        n_slope = abs(float(carved[center_row + k, mid_col] - carved[center_row + k - 1, mid_col])) / spacing
        s_slope = abs(float(carved[center_row - k, mid_col] - carved[center_row - k + 1, mid_col])) / spacing
        north_slopes.append(math.degrees(math.atan(n_slope)))
        south_slopes.append(math.degrees(math.atan(s_slope)))
    # Neither side has an abrupt > 55 deg sheer vertical cliff right off the road edge,
    # and both sides share nearly symmetric shoulder slopes.
    assert max(north_slopes[:6]) < 52.0
    assert max(south_slopes[:6]) < 52.0
    assert abs(max(north_slopes) - max(south_slopes)) < 8.0


def test_empty_unanchored_canyon_and_hills_keep_main_floor_as_play_area() -> None:
    """Fresh Canyon/Hills maps without bases or routes must not turn 100% of the floor into a blue zone."""

    from core import ProjectState, TerrainSettings, TerrainStyle

    for style in (TerrainStyle.CANYON, TerrainStyle.HILLS):
        st = ProjectState(
            map_name="empty_test",
            map_width_hu=16384.0,
            map_height_hu=16384.0,
            seed=42,
            terrain_settings=TerrainSettings(
                style=style,
                terrain_height_hu=1024.0,
                walkability_mode=WalkabilityMode.AUTO,
            ),
        )
        terrain = generate_terrain(st)
        w = terrain.walkability
        assert w is not None
        assert w.play_vertex_count > int(w.zone_labels.size * 0.5)
        assert not any(z.walkable and z.vertex_count > int(w.zone_labels.size * 0.5) for z in w.zones)
