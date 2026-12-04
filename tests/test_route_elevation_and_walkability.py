"""Regression tests for node-radius route elevation profiles and narrow 256-HU diagonal walkability."""

from __future__ import annotations

from collections import deque
import math

import numpy as np
import pytest

from core.analysis.track_profile import measure_track_profile
from core.layout import (
    Base,
    EndpointKind,
    Faction,
    Junction,
    Point2D,
    Route,
    RouteEndpoint,
    RouteType,
)
from core.project_state import ProjectState
from core.terrain.generator import generate_terrain
from core.terrain.road import effective_endpoint_radii, route_elevation_progress
from core.terrain_settings import TerrainSettings, TerrainStyle, WallShape


def test_route_elevation_progress_stays_flat_within_endpoint_radii() -> None:
    stations = np.linspace(0.0, 3000.0, 301)
    progress = route_elevation_progress(stations, 3000.0, r_start=600.0, r_end=800.0)

    assert np.all(progress[stations <= 600.0] == 0.0)
    assert np.all(progress[stations >= 2200.0] == 1.0)
    mid = progress[(stations > 600.0) & (stations < 2200.0)]
    assert np.all(np.diff(mid) > 0.0)
    assert progress[np.isclose(stations, 1400.0)][0] == pytest.approx(0.5)


def test_route_elevation_progress_short_segment_proportional_fallback() -> None:
    # r_start + r_end = 1500 >= L = 1000: division-safe proportional fallback keeps a positive ramp span.
    rs, re = effective_endpoint_radii(1000.0, r_start=1000.0, r_end=500.0)
    assert rs > 0.0 and re > 0.0
    assert rs + re < 1000.0
    assert rs / re == pytest.approx(2.0)

    stations = np.linspace(0.0, 1000.0, 101)
    progress = route_elevation_progress(stations, 1000.0, r_start=1000.0, r_end=500.0)
    assert np.all(np.isfinite(progress))
    assert progress[0] == 0.0
    assert progress[-1] == 1.0
    assert np.all(np.diff(progress) >= 0.0)
    # Reversal symmetry: reversing radii and stations mirrors progress exactly.
    rev = route_elevation_progress(stations, 1000.0, r_start=500.0, r_end=1000.0)
    assert np.allclose(progress, 1.0 - rev[::-1], atol=1e-12)


def test_junction_plateau_stays_flat_up_to_radius_with_elevation_difference() -> None:
    """Routes between differently elevated junctions must start sloping at the node rim, not center."""

    r_low = 768.0
    r_high = 896.0
    z_low = 0.0
    z_high = 256.0
    state = ProjectState(
        map_name="junction_plateau_elevation",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=17,
        be_base=Base(Faction.BE, -5600.0, 0.0),
        nf_base=Base(Faction.NF, 5600.0, 0.0),
        junctions=(
            Junction("j-low", -2400.0, 0.0, base_height=z_low, radius=r_low),
            Junction("j-high", 2400.0, 0.0, base_height=z_high, radius=r_high),
        ),
        routes=(
            Route(
                route_id="r-be",
                route_type=RouteType.MAIN,
                points=(Point2D(-5600.0, 0.0), Point2D(-2400.0, 0.0)),
                width_hu=1024.0,
                start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
                end_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j-low"),
            ),
            Route(
                route_id="r-climb",
                route_type=RouteType.MAIN,
                points=(Point2D(-2400.0, 0.0), Point2D(2400.0, 0.0)),
                width_hu=1024.0,
                start_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j-low"),
                end_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j-high"),
            ),
            Route(
                route_id="r-nf",
                route_type=RouteType.MAIN,
                points=(Point2D(2400.0, 0.0), Point2D(5600.0, 0.0)),
                width_hu=1024.0,
                start_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j-high"),
                end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1536.0,
            smoothing_sigma_hu=320.0,
            base_pad_radius_hu=1280.0,
            route_track_width_hu=384.0,
        ),
    )
    result = generate_terrain(state, grid_width=129, grid_height=129)
    hf = result.heightfield

    # Sample along the route inside both junction plateaus up to 85% of each node radius:
    # the plateau must remain level at z_low / z_high instead of being cut by a center-to-center ramp.
    for offset in np.linspace(0.0, r_low * 0.85, 9):
        assert abs(hf.sample_world(-2400.0 + float(offset), 0.0) - z_low) <= 6.0
    for offset in np.linspace(0.0, r_high * 0.85, 9):
        assert abs(hf.sample_world(2400.0 - float(offset), 0.0) - z_high) <= 6.0

    # Midpoint between the two rims must lie strictly between z_low and z_high, and track_profile must agree.
    mid_z = hf.sample_world(0.0, 0.0)
    assert z_low + 40.0 < mid_z < z_high - 40.0
    profile = measure_track_profile(state, hf)
    assert profile is not None
    assert profile.grade_max_degrees < 18.0


@pytest.mark.parametrize("map_size,offset", [(16384.0, 64.0), (20480.0, 96.0), (24576.0, 64.0)])
def test_diagonal_256_hu_infantry_route_is_continuously_walkable_through_hills(
    map_size: float,
    offset: float,
) -> None:
    """A 45-degree diagonal 256-HU infantry route through tall cliffs stays flat and 4-connected walkable."""

    p0 = -map_size * 0.20
    p1 = map_size * 0.20
    state = ProjectState(
        map_name="diagonal_256_walkability",
        map_width_hu=map_size,
        map_height_hu=map_size,
        seed=42,
        be_base=Base(Faction.BE, -map_size * 0.35, -map_size * 0.35),
        nf_base=Base(Faction.NF, map_size * 0.35, map_size * 0.35),
        junctions=(
            Junction("j1", p0, p0 + offset, radius=512.0),
            Junction("j2", p1, p1 + offset, radius=512.0),
        ),
        routes=(
            Route(
                route_id="r-be",
                route_type=RouteType.MAIN,
                points=(Point2D(-map_size * 0.35, -map_size * 0.35), Point2D(p0, p0 + offset)),
                width_hu=1024.0,
                start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
                end_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j1"),
            ),
            Route(
                route_id="r-diag-256",
                route_type=RouteType.SIDE,
                points=(Point2D(p0, p0 + offset), Point2D(p1, p1 + offset)),
                width_hu=256.0,
                start_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j1"),
                end_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j2"),
            ),
            Route(
                route_id="r-nf",
                route_type=RouteType.MAIN,
                points=(Point2D(p1, p1 + offset), Point2D(map_size * 0.35, map_size * 0.35)),
                width_hu=1024.0,
                start_endpoint=RouteEndpoint(EndpointKind.JUNCTION, "j2"),
                end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            wall_shape=WallShape.CLIFF,
            terrain_height_hu=2048.0,
            smoothing_sigma_hu=400.0,
            wall_roughness_hu=350.0,
            wall_erosion_hu=150.0,
            floor_hills_hu=200.0,
            slope_irregularity_hu=450.0,
        ),
    )

    result = generate_terrain(state, grid_width=129, grid_height=129)
    hf = result.heightfield
    vals = hf.values
    rows, cols = vals.shape
    cell_x = hf.world_width_hu / (cols - 1)
    cell_y = hf.world_height_hu / (rows - 1)

    # 1. Centerline and +-96 HU infantry corridor must stay flat (no hill/cliff intrusion).
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for t in np.linspace(0.08, 0.92, 65):
        cx = p0 + float(t) * (p1 - p0)
        cy = p0 + float(t) * (p1 - p0) + offset
        for lat in (0.0, -96.0, 96.0):
            px = cx - lat * inv_sqrt2
            py = cy + lat * inv_sqrt2
            assert abs(hf.sample_world(px, py)) <= 12.0
            dzx = (hf.sample_world(px + 32.0, py) - hf.sample_world(px - 32.0, py)) / 64.0
            dzy = (hf.sample_world(px, py + 32.0) - hf.sample_world(px, py - 32.0)) / 64.0
            slope_deg = math.degrees(math.atan(math.hypot(dzx, dzy)))
            assert slope_deg <= 15.0

    # 2. Walkability zones must never block the diagonal route, and 4-connected BFS at <= 30 deg must reach j2 from j1.
    assert result.walkability is not None
    wl = result.walkability.zone_labels
    g_lim = math.tan(math.radians(30.0))

    def _w2g(x: float, y: float) -> tuple[int, int]:
        gx = int(round((x + map_size / 2.0) / map_size * (cols - 1)))
        gy = int(round((y + map_size / 2.0) / map_size * (rows - 1)))
        return max(0, min(cols - 1, gx)), max(0, min(rows - 1, gy))

    sx, sy = _w2g(p0, p0 + offset)
    tx, ty = _w2g(p1, p1 + offset)
    visited = np.zeros((rows, cols), dtype=bool)
    visited[sy, sx] = True
    queue: deque[tuple[int, int]] = deque([(sy, sx)])
    while queue:
        cy, cx = queue.popleft()
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < rows and 0 <= nx < cols and not visited[ny, nx]:
                step_hu = cell_x if dx else cell_y
                zone_id = int(wl[ny, nx])
                is_blocked = zone_id >= 0 and not result.walkability.zones[zone_id].walkable
                if not is_blocked and abs(vals[ny, nx] - vals[cy, cx]) / step_hu <= g_lim:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
    assert bool(visited[ty, tx])
