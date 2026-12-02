"""Qt-free 2D preview overlays, cursor probes, sightline ruler, and symmetry math (D-146).

All computations read the exact retained ``HeightField`` / ``TerrainResult``
(Preview = Export) and produce display-only RGBA overlays or typed measurements.
Nothing here invents Empires engine constants: slope colour bands are labelled as
geometric display ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core import HeightField, Point2D, SymmetryMode, TerrainResult, symmetric_point, symmetric_yaw
from core.scene import SurfaceQuery
from core.scene.interfaces import SurfaceQuery

SNAP_STEPS_HU: tuple[float, ...] = (0.0, 64.0, 128.0, 256.0, 512.0)


def snap_point(point: Point2D, grid_hu: float) -> Point2D:
    """Snap ``point`` to the nearest ``grid_hu`` multiple when ``grid_hu > 0``."""

    if grid_hu <= 0.0:
        return point
    return Point2D(round(point.x / grid_hu) * grid_hu, round(point.y / grid_hu) * grid_hu)


@dataclass(frozen=True)
class MapOverlayFlags:
    """Display-only overlay toggles for the 2D and 3D map views."""

    contours: bool = False
    slope: bool = False
    walkability: bool = False
    footprints: bool = True
    routes: bool = True
    props: bool = True
    skybox: bool = False


@dataclass(frozen=True)
class TerrainProbe:
    """Live terrain measurement at one world (x, y) cursor position."""

    x_hu: float
    y_hu: float
    z_hu: float
    slope_degrees: float
    walkable: bool | None


@dataclass(frozen=True)
class RulerMeasurement:
    """Live distance, elevation, slope, and line-of-sight measurement between two points."""

    start: Point2D
    end: Point2D
    distance_hu: float
    start_z_hu: float | None
    end_z_hu: float | None
    delta_z_hu: float | None
    max_slope_degrees: float | None
    clear_sightline: bool | None
    obstruction: Point2D | None


def _bilinear_at(grid: np.ndarray, field: HeightField, x_hu: float, y_hu: float) -> float:
    rows, cols = grid.shape
    gx = float(np.clip((x_hu - field.min_x_hu) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0))
    gy = float(np.clip((y_hu - field.min_y_hu) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0))
    x0 = min(int(math.floor(gx)), max(0, cols - 2))
    y0 = min(int(math.floor(gy)), max(0, rows - 2))
    x1 = min(x0 + 1, cols - 1)
    y1 = min(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    top = float(grid[y0, x0]) * (1.0 - fx) + float(grid[y0, x1]) * fx
    bottom = float(grid[y1, x0]) * (1.0 - fx) + float(grid[y1, x1]) * fx
    return top * (1.0 - fy) + bottom * fy


def slope_degrees_grid(field: HeightField) -> np.ndarray:
    """Per-cell terrain slope in degrees (row 0 = south, same shape as ``field.values``)."""

    heights = np.asarray(field.values, dtype=np.float64)
    rows, cols = heights.shape
    sx = field.world_width_hu / max(1, cols - 1)
    sy = field.world_height_hu / max(1, rows - 1)
    dzdy, dzdx = np.gradient(heights, sy, sx)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def probe_terrain_at(terrain: TerrainResult | None, x_hu: float, y_hu: float) -> TerrainProbe | None:
    """Measure exact height, slope, and walkability status at world ``(x_hu, y_hu)``."""

    if terrain is None:
        return None
    field = terrain.heightfield
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    if abs(x_hu) > half_w or abs(y_hu) > half_h:
        return None
    z_hu = _bilinear_at(field.values, field, x_hu, y_hu)
    rows, cols = field.values.shape
    sx = field.world_width_hu / max(1, cols - 1)
    sy = field.world_height_hu / max(1, rows - 1)
    # Local central finite difference directly around cursor (O(1), fast on every mouseMove).
    dx = max(sx * 0.5, 1.0)
    dy = max(sy * 0.5, 1.0)
    zx_plus = _bilinear_at(field.values, field, min(half_w, x_hu + dx), y_hu)
    zx_minus = _bilinear_at(field.values, field, max(-half_w, x_hu - dx), y_hu)
    zy_plus = _bilinear_at(field.values, field, x_hu, min(half_h, y_hu + dy))
    zy_minus = _bilinear_at(field.values, field, x_hu, max(-half_h, y_hu - dy))
    span_x = min(half_w, x_hu + dx) - max(-half_w, x_hu - dx)
    span_y = min(half_h, y_hu + dy) - max(-half_h, y_hu - dy)
    dzdx = (zx_plus - zx_minus) / max(span_x, 1e-6)
    dzdy = (zy_plus - zy_minus) / max(span_y, 1e-6)
    slope_deg = math.degrees(math.atan(math.hypot(dzdx, dzdy)))

    walkable: bool | None = None
    if terrain.walkability is not None:
        col = int(np.clip(round((x_hu + half_w) / field.world_width_hu * (cols - 1)), 0, cols - 1))
        row = int(np.clip(round((y_hu + half_h) / field.world_height_hu * (rows - 1)), 0, rows - 1))
        zone = terrain.walkability.zone_at(col, row)
        walkable = zone.walkable if zone is not None else None
    return TerrainProbe(x_hu=x_hu, y_hu=y_hu, z_hu=z_hu, slope_degrees=slope_deg, walkable=walkable)


def measure_line_of_sight(
    field: HeightField | None,
    start: Point2D,
    end: Point2D,
    *,
    eye_height_hu: float = 64.0,
) -> RulerMeasurement:
    """Measure distance, elevation change, max slope, and terrain sightline from ``start`` to ``end``."""

    distance = math.hypot(end.x - start.x, end.y - start.y)
    if field is None or distance <= 1e-6:
        z0 = _bilinear_at(field.values, field, start.x, start.y) if field is not None else None
        return RulerMeasurement(
            start=start,
            end=end,
            distance_hu=distance,
            start_z_hu=z0,
            end_z_hu=z0,
            delta_z_hu=0.0 if z0 is not None else None,
            max_slope_degrees=0.0 if z0 is not None else None,
            clear_sightline=True if z0 is not None else None,
            obstruction=None,
        )

    rows, cols = field.values.shape
    step_hu = max(16.0, min(field.world_width_hu / max(1, cols - 1), field.world_height_hu / max(1, rows - 1)) * 0.5)
    samples = max(2, min(512, int(math.ceil(distance / step_hu)) + 1))
    ts = np.linspace(0.0, 1.0, samples)
    xs = start.x + (end.x - start.x) * ts
    ys = start.y + (end.y - start.y) * ts
    zs = np.array([_bilinear_at(field.values, field, float(x), float(y)) for x, y in zip(xs, ys)], dtype=np.float64)

    seg_dist = distance / (samples - 1)
    dz = np.abs(np.diff(zs))
    max_slope = float(np.degrees(np.arctan(np.max(dz) / max(seg_dist, 1e-6))))

    z_start = float(zs[0])
    z_end = float(zs[-1])
    ray_z = (z_start + eye_height_hu) * (1.0 - ts) + (z_end + eye_height_hu) * ts
    blocked_idx = np.nonzero(zs[1:-1] > ray_z[1:-1])[0]
    if blocked_idx.size > 0:
        first_hit = int(blocked_idx[0]) + 1
        clear = False
        obstruction = Point2D(float(xs[first_hit]), float(ys[first_hit]))
    else:
        clear = True
        obstruction = None

    return RulerMeasurement(
        start=start,
        end=end,
        distance_hu=distance,
        start_z_hu=z_start,
        end_z_hu=z_end,
        delta_z_hu=z_end - z_start,
        max_slope_degrees=max_slope,
        clear_sightline=clear,
        obstruction=obstruction,
    )


def contour_overlay_rgba(
    field: HeightField,
    *,
    minor_hu: float = 256.0,
    major_hu: float = 1024.0,
) -> np.ndarray:
    """Return north-up RGBA uint8 topographic contour lines from ``field``."""

    values = np.asarray(field.values, dtype=np.float64)[::-1]  # row 0 = north
    rows, cols = values.shape
    rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
    span = float(values.max() - values.min())
    if span < 1.0:
        return rgba

    def crossings(interval: float) -> np.ndarray:
        band = np.floor(values / interval)
        mask = np.zeros((rows, cols), dtype=bool)
        mask[:, :-1] |= band[:, :-1] != band[:, 1:]
        mask[:-1, :] |= band[:-1, :] != band[1:, :]
        return mask

    minor = crossings(minor_hu)
    major = crossings(major_hu)
    # Minor lines: subtle dark charcoal; major lines: crisp warm ivory.
    rgba[minor] = (20, 24, 28, 130)
    rgba[major] = (248, 232, 185, 210)
    return np.ascontiguousarray(rgba)


def slope_overlay_rgba(field: HeightField) -> np.ndarray:
    """Return north-up RGBA uint8 geometric slope heatmap (display scale, not engine limits).

    Bands: <=12° green (flat/easy), 12–25° yellow, 25–40° orange, >40° red (steep cliff).
    """

    slopes = slope_degrees_grid(field)[::-1]  # row 0 = north
    rows, cols = slopes.shape
    rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
    easy = slopes <= 12.0
    moderate = (slopes > 12.0) & (slopes <= 25.0)
    steep = (slopes > 25.0) & (slopes <= 40.0)
    cliff = slopes > 40.0
    rgba[easy] = (64, 196, 118, 55)
    rgba[moderate] = (242, 206, 68, 105)
    rgba[steep] = (242, 128, 48, 145)
    rgba[cliff] = (224, 58, 64, 175)
    return np.ascontiguousarray(rgba)


def probe_surface_at(surface: SurfaceQuery | None, x_hu: float, y_hu: float) -> TerrainProbe | None:
    """Measure height and slope at ``(x_hu, y_hu)`` via the shared ``SurfaceQuery``."""

    if surface is None:
        return None
    hit = surface.sample_ground(x_hu, y_hu)
    if hit is None:
        return None
    return TerrainProbe(
        x_hu=hit.x,
        y_hu=hit.y,
        z_hu=hit.z,
        slope_degrees=hit.slope_degrees,
        walkable=hit.slope_degrees <= 25.0,
    )


def measure_surface_line_of_sight(
    surface: SurfaceQuery | None,
    start: Point2D,
    end: Point2D,
    *,
    eye_height_hu: float = 64.0,
) -> RulerMeasurement:
    """Measure 3D distance, elevation delta, and BVH line-of-sight via ``SurfaceQuery``."""

    distance = math.hypot(end.x - start.x, end.y - start.y)
    if surface is None or distance <= 1e-6:
        hit = surface.sample_ground(start.x, start.y) if surface is not None else None
        z0 = hit.z if hit is not None else None
        return RulerMeasurement(
            start=start,
            end=end,
            distance_hu=distance,
            start_z_hu=z0,
            end_z_hu=z0,
            delta_z_hu=0.0 if z0 is not None else None,
            max_slope_degrees=0.0 if z0 is not None else None,
            clear_sightline=True if z0 is not None else None,
            obstruction=None,
        )

    h0 = surface.sample_ground(start.x, start.y)
    h1 = surface.sample_ground(end.x, end.y)
    z0 = h0.z if h0 is not None else surface.bounds.min_z
    z1 = h1.z if h1 is not None else surface.bounds.min_z
    hit = surface.line_of_sight((start.x, start.y, z0 + eye_height_hu), (end.x, end.y, z1 + eye_height_hu))
    # Sample coarse profile for max slope along the line
    n_samples = max(2, min(64, int(math.ceil(distance / 128.0)) + 1))
    zs: list[float] = []
    for i in range(n_samples):
        t = i / (n_samples - 1)
        px = start.x + (end.x - start.x) * t
        py = start.y + (end.y - start.y) * t
        sh = surface.sample_ground(px, py)
        zs.append(sh.z if sh is not None else (z0 * (1.0 - t) + z1 * t))
    seg = distance / (n_samples - 1)
    max_dz = max((abs(b - a) for a, b in zip(zs, zs[1:])), default=0.0)
    max_slope = math.degrees(math.atan(max_dz / max(seg, 1e-6)))

    return RulerMeasurement(
        start=start,
        end=end,
        distance_hu=distance,
        start_z_hu=z0,
        end_z_hu=z1,
        delta_z_hu=z1 - z0,
        max_slope_degrees=max_slope,
        clear_sightline=hit is None,
        obstruction=Point2D(hit.x, hit.y) if hit is not None else None,
    )


def topo_rgb_from_heightfield(
    field: HeightField,
    *,
    water_level_hu: float | None = None,
    base_shade_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Return north-up RGB uint8 topographic map: hypsometric hillshade + water + contours."""

    values = np.asarray(field.values, dtype=np.float64)
    if base_shade_rgb is not None:
        rgb = np.array(base_shade_rgb, dtype=np.float32, copy=True)
    else:
        heights_north = values[::-1]
        low = float(np.min(heights_north))
        high = float(np.max(heights_north))
        span = high - low
        level = np.full(heights_north.shape, 0.5, dtype=np.float64) if span == 0.0 else (heights_north - low) / span
        dy, dx = np.gradient(heights_north)
        scale = max(span / 4.0, 1.0)
        nx, ny, nz = -dx / scale, dy / scale, np.ones_like(heights_north)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        shade = np.clip((nx * -0.55 + ny * 0.55 + nz * 0.63) / norm, 0.0, 1.0)
        light = 0.62 + 0.42 * shade
        # Hypsometric topographic ramp: valley green -> ochre -> ridge terracotta -> alpine slate
        stops = np.array([0.0, 0.30, 0.62, 0.86, 1.0], dtype=np.float64)
        palette = np.array(
            [
                [56.0, 108.0, 82.0],
                [122.0, 152.0, 96.0],
                [178.0, 154.0, 106.0],
                [152.0, 128.0, 114.0],
                [214.0, 222.0, 226.0],
            ],
            dtype=np.float64,
        )
        rgb = np.empty((*heights_north.shape, 3), dtype=np.float32)
        for ch in range(3):
            rgb[..., ch] = (np.interp(level, stops, palette[:, ch]) * light).astype(np.float32)

    if water_level_hu is not None:
        heights_north = values[::-1]
        submerged = heights_north <= float(water_level_hu)
        if bool(np.any(submerged)):
            depth = np.clip((float(water_level_hu) - heights_north) / 256.0, 0.0, 1.0).astype(np.float32)
            shallow = np.array([66.0, 140.0, 174.0], dtype=np.float32)
            deep = np.array([26.0, 62.0, 104.0], dtype=np.float32)
            water = shallow * (1.0 - depth[..., None]) + deep * depth[..., None]
            rgb[submerged] = rgb[submerged] * 0.14 + water[submerged] * 0.86
            edge = np.zeros_like(submerged)
            edge[:, :-1] |= submerged[:, :-1] != submerged[:, 1:]
            edge[:-1, :] |= submerged[:-1, :] != submerged[1:, :]
            rgb[edge] = rgb[edge] * 0.35 + np.array([170.0, 222.0, 236.0], dtype=np.float32) * 0.65

    contours = contour_overlay_rgba(field)
    alpha = contours[..., 3:4].astype(np.float32) / 255.0
    blended = rgb * (1.0 - alpha) + contours[..., :3].astype(np.float32) * alpha
    return np.ascontiguousarray(np.clip(blended, 0.0, 255.0).astype(np.uint8))


__all__ = [
    "MapOverlayFlags",
    "RulerMeasurement",
    "SNAP_STEPS_HU",
    "SymmetryMode",
    "TerrainProbe",
    "contour_overlay_rgba",
    "measure_line_of_sight",
    "measure_surface_line_of_sight",
    "probe_surface_at",
    "probe_terrain_at",
    "slope_degrees_grid",
    "slope_overlay_rgba",
    "snap_point",
    "symmetric_point",
    "symmetric_yaw",
    "topo_rgb_from_heightfield",
]
