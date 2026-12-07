"""Line-of-sight measurements on the exported HeightField (D-128).

For observers at both bases, every resource and along every route centre line, rays are cast over the
terrain. A ray sample counts as *visible* when a target standing there (``target_height_hu`` above the
ground) is not hidden by terrain closer to the observer. The result is a set of measurements:

- visible area per observer (area-weighted ray samples),
- the *clear distance* per ray: how far the observer sees before the first hidden target point, and the
  longest such sightlines over the whole map (long, open firing lanes),
- whether the two base observers see each other,
- an exposure grid: how many observers see each grid cell (sampled, see below).

These values are geometric measurements, not a quality score (AGENTS §5.7). Only the terrain is an
occluder: props, buildings and Source displacement collision details are not included. Ray sampling is
approximate: far away, adjacent rays are further apart than one grid cell, so the exposure grid has
gaps there. The visible area uses area weights per sample and is not affected by these gaps.

Eye and target heights are **profile hypotheses**: 64 HU is the default standing view offset of the
SDK 2013 (``g_DefaultViewVectors`` in ``game/shared/gamerules.cpp``); whether Empires overrides it has
not been measured.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..errors import TerrainAnalysisError
from ..layout import Route
from ..project_state import ProjectState
from ..terrain.heightfield import HeightField
from ..terrain.results import TerrainResult
from .terrain_analyzer import _validate_inputs

SDK2013_VIEW_HEIGHT_HU = 64.0  # hypothesis for Empires, see module docstring


@dataclass(frozen=True)
class SightlineSettings:
    """Ray sampling parameters. ``max_distance_hu`` ``None`` = map diagonal."""

    eye_height_hu: float = SDK2013_VIEW_HEIGHT_HU
    target_height_hu: float = SDK2013_VIEW_HEIGHT_HU
    ray_count: int = 120
    observer_spacing_hu: float = 1024.0
    max_distance_hu: float | None = None
    longest_count: int = 10

    def __post_init__(self) -> None:
        for name in ("eye_height_hu", "target_height_hu"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
                raise TerrainAnalysisError("invalid_sightline_settings", f"{name} must be a finite number >= 0", f"sightlines.{name}")
        if isinstance(self.ray_count, bool) or int(self.ray_count) != self.ray_count or not 8 <= self.ray_count <= 2048:
            raise TerrainAnalysisError("invalid_sightline_settings", "ray_count must be an integer in 8..2048", "sightlines.ray_count")
        if not math.isfinite(float(self.observer_spacing_hu)) or float(self.observer_spacing_hu) <= 0.0:
            raise TerrainAnalysisError("invalid_sightline_settings", "observer_spacing_hu must be > 0", "sightlines.observer_spacing_hu")
        if self.max_distance_hu is not None and (
            not math.isfinite(float(self.max_distance_hu)) or float(self.max_distance_hu) <= 0.0
        ):
            raise TerrainAnalysisError("invalid_sightline_settings", "max_distance_hu must be > 0 or None", "sightlines.max_distance_hu")
        if isinstance(self.longest_count, bool) or int(self.longest_count) != self.longest_count or self.longest_count < 0:
            raise TerrainAnalysisError("invalid_sightline_settings", "longest_count must be an integer >= 0", "sightlines.longest_count")


@dataclass(frozen=True)
class Sightline:
    """One ray: from the observer in ``direction_degrees`` (0 = +X, 90 = +Y), clear for ``clear_distance_hu``."""

    observer_id: str
    x_hu: float
    y_hu: float
    direction_degrees: float
    clear_distance_hu: float
    end_x_hu: float
    end_y_hu: float


@dataclass(frozen=True)
class SightlineObserver:
    """Measurements for one observer position. ``kind`` is ``base``, ``resource`` or ``route``."""

    observer_id: str
    kind: str
    x_hu: float
    y_hu: float
    eye_z_hu: float
    visible_area_hu2: float
    visible_area_fraction: float
    longest: Sightline
    median_clear_distance_hu: float


@dataclass(frozen=True, eq=False)
class SightlineResult:
    settings: SightlineSettings
    observers: tuple[SightlineObserver, ...]
    longest_sightlines: tuple[Sightline, ...]
    bases_see_each_other: bool | None
    exposure: np.ndarray  # int32 [row=y, col=x]: number of observers that see the grid cell (sampled)
    max_clear_distance_hu: float
    route_mean_visible_area_fraction: float | None

    def __post_init__(self) -> None:
        exposure = np.array(self.exposure, dtype=np.int32, copy=True)
        exposure.setflags(write=False)
        object.__setattr__(self, "exposure", exposure)

    def observer(self, observer_id: str) -> SightlineObserver:
        for item in self.observers:
            if item.observer_id == observer_id:
                return item
        raise KeyError(observer_id)


def _bilinear(field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorised ``HeightField.sample_world`` for points already clipped to the map."""

    gx = (xs + field.world_width_hu * 0.5) * ((field.grid_width - 1) / field.world_width_hu)
    gy = (ys + field.world_height_hu * 0.5) * ((field.grid_height - 1) / field.world_height_hu)
    np.clip(gx, 0.0, field.grid_width - 1.0, out=gx)
    np.clip(gy, 0.0, field.grid_height - 1.0, out=gy)
    x0 = np.minimum(np.floor(gx).astype(np.int32), field.grid_width - 2)
    y0 = np.minimum(np.floor(gy).astype(np.int32), field.grid_height - 2)
    tx = gx - x0
    ty = gy - y0
    v = field.values
    one_m_tx = 1.0 - tx
    top = v[y0, x0] * one_m_tx + v[y0, x0 + 1] * tx
    bottom = v[y0 + 1, x0] * one_m_tx + v[y0 + 1, x0 + 1] * tx
    return top * (1.0 - ty) + bottom * ty


def _route_points(route: Route, spacing: float) -> list[tuple[float, float, float]]:
    """``(distance_along, x, y)`` every ``spacing`` HU along the polyline, both ends included."""

    points = route.points
    lengths = [math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 0.0:
        return [(0.0, float(points[0].x), float(points[0].y))]
    count = max(1, int(math.ceil(total / spacing)))
    result = []
    for index in range(count + 1):
        target = total * index / count
        before = 0.0
        for segment, length in enumerate(lengths):
            if target <= before + length or segment == len(lengths) - 1:
                t = 0.0 if length <= 0.0 else min(1.0, max(0.0, (target - before) / length))
                a, b = points[segment], points[segment + 1]
                result.append((target, float(a.x + (b.x - a.x) * t), float(a.y + (b.y - a.y) * t)))
                break
            before += length
    return result


def _observers(state: ProjectState, spacing: float) -> list[tuple[str, str, float, float]]:
    observers: list[tuple[str, str, float, float]] = []
    for base in (state.be_base, state.nf_base):
        if base is not None:
            observers.append((f"base:{base.faction.value}", "base", float(base.x), float(base.y)))
    for resource in sorted(state.resources, key=lambda item: item.resource_id):
        observers.append((f"resource:{resource.resource_id}", "resource", float(resource.x), float(resource.y)))
    for route in sorted(state.routes, key=lambda item: item.route_id):
        for distance, x, y in _route_points(route, spacing):
            observers.append((f"route:{route.route_id}@{distance:.0f}", "route", x, y))
    return observers


class _Rays:
    """Precomputed ray geometry shared by all observers."""

    def __init__(self, field: HeightField, settings: SightlineSettings):
        spacing = min(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1))
        diagonal = math.hypot(field.world_width_hu, field.world_height_hu)
        max_distance = diagonal if settings.max_distance_hu is None else min(float(settings.max_distance_hu), diagonal)
        self.distances = np.arange(1, int(math.ceil(max_distance / spacing)) + 1, dtype=np.float64) * spacing
        self.angles = np.arange(settings.ray_count, dtype=np.float64) * (2.0 * math.pi / settings.ray_count)
        self.cos = np.cos(self.angles)[:, None]
        self.sin = np.sin(self.angles)[:, None]
        self.dx = self.cos * self.distances[None, :]
        self.dy = self.sin * self.distances[None, :]
        self.inv_d = 1.0 / self.distances[None, :]
        # Area of the annulus sector each sample stands for.
        self.weights = self.distances[None, :] * spacing * (2.0 * math.pi / settings.ray_count)
        self.neg_inf_col = np.full((settings.ray_count, 1), -np.inf, dtype=np.float64)
        self.false_col = np.zeros((settings.ray_count, 1), dtype=bool)


def _cast(field: HeightField, rays: _Rays, settings: SightlineSettings, x: float, y: float):
    """Visible mask and sample coordinates for one observer (rays × samples), plus the eye height."""

    half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
    xs = x + rays.dx
    ys = y + rays.dy
    inside = (np.abs(xs) <= half_w) & (np.abs(ys) <= half_h)
    # A ray that left the map never re-enters (the map is convex).
    inside = np.logical_and.accumulate(inside, axis=1)
    ground = _bilinear(field, np.clip(xs, -half_w, half_w), np.clip(ys, -half_h, half_h))
    eye_z = field.sample_world(x, y) + settings.eye_height_hu
    inv_d = rays.inv_d
    ground_slope = (ground - eye_z) * inv_d
    target_slope = (ground + (settings.target_height_hu - eye_z)) * inv_d
    horizon = np.maximum.accumulate(ground_slope, axis=1)
    blocking = np.concatenate((rays.neg_inf_col, horizon[:, :-1]), axis=1)
    visible = (target_slope >= blocking) & inside
    return visible, xs, ys, eye_z


def analyze_sightlines(
    state: ProjectState,
    terrain_result: TerrainResult | HeightField,
    settings: SightlineSettings | None = None,
) -> SightlineResult:
    """Deterministic line-of-sight measurements; ``state`` and the terrain are not modified."""

    settings = SightlineSettings() if settings is None else settings
    if not isinstance(settings, SightlineSettings):
        raise TerrainAnalysisError("invalid_sightline_settings", "expected SightlineSettings", "sightlines")
    field = _validate_inputs(state, terrain_result)
    rays = _Rays(field, settings)
    map_area = field.world_width_hu * field.world_height_hu
    exposure = np.zeros((field.grid_height, field.grid_width), dtype=np.int32)
    exposure_flat = exposure.ravel()
    seen = np.zeros(exposure_flat.size, dtype=bool)
    scale_x = (field.grid_width - 1) / field.world_width_hu
    scale_y = (field.grid_height - 1) / field.world_height_hu
    gw = field.grid_width
    observers: list[SightlineObserver] = []
    max_clear = 0.0
    half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
    for observer_id, kind, x, y in _observers(state, settings.observer_spacing_hu):
        if abs(x) > half_w or abs(y) > half_h:
            raise TerrainAnalysisError("sample_outside_map", f"observer {observer_id} lies outside the map", "sightlines")
        visible, xs, ys, eye_z = _cast(field, rays, settings, x, y)
        area = float(np.sum(rays.weights * visible))
        # Clear distance: up to the last sample before the first hidden (or off-map) sample.
        padded = np.concatenate((visible, rays.false_col), axis=1)
        first_hidden = np.argmin(padded, axis=1)
        clear = np.where(first_hidden > 0, rays.distances[np.maximum(first_hidden - 1, 0)], 0.0)
        best = int(np.argmax(clear))
        best_distance = float(clear[best])
        max_clear = max(max_clear, best_distance)
        longest = Sightline(
            observer_id,
            x,
            y,
            round(math.degrees(float(rays.angles[best])), 6),
            best_distance,
            x + float(rays.cos[best, 0]) * best_distance,
            y + float(rays.sin[best, 0]) * best_distance,
        )
        observers.append(
            SightlineObserver(
                observer_id,
                kind,
                x,
                y,
                eye_z,
                area,
                min(1.0, area / map_area),
                longest,
                float(np.median(clear)),
            )
        )
        gx = np.rint((xs[visible] + half_w) * scale_x).astype(np.int32)
        gy = np.rint((ys[visible] + half_h) * scale_y).astype(np.int32)
        seen.fill(False)
        seen[gy * gw + gx] = True
        exposure_flat += seen

    bases_see = None
    if state.be_base is not None and state.nf_base is not None:
        bases_see = _point_visible(field, settings, state.be_base.x, state.be_base.y, state.nf_base.x, state.nf_base.y)

    # Longest lines: one per observer at most, so a single open spot does not fill the list.
    ranked = sorted(
        (item.longest for item in observers),
        key=lambda line: (-line.clear_distance_hu, line.observer_id, line.direction_degrees),
    )
    route_fractions = [item.visible_area_fraction for item in observers if item.kind == "route"]
    return SightlineResult(
        settings=settings,
        observers=tuple(observers),
        longest_sightlines=tuple(ranked[: settings.longest_count]),
        bases_see_each_other=bases_see,
        exposure=exposure,
        max_clear_distance_hu=max_clear,
        route_mean_visible_area_fraction=float(np.mean(route_fractions)) if route_fractions else None,
    )


def _point_visible(field: HeightField, settings: SightlineSettings, x0: float, y0: float, x1: float, y1: float) -> bool:
    """True when a target at ``(x1, y1)`` is visible from an eye at ``(x0, y0)`` over the terrain."""

    length = math.hypot(x1 - x0, y1 - y0)
    step = min(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1)) / 2.0
    t = np.arange(1, int(math.ceil(length / step)), dtype=np.float64) * step / max(length, 1e-9)
    if t.size == 0:
        return True
    eye_z = field.sample_world(x0, y0) + settings.eye_height_hu
    target_z = field.sample_world(x1, y1) + settings.target_height_hu
    ground = _bilinear(field, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
    sight = eye_z + (target_z - eye_z) * t
    return bool(np.all(ground <= sight))


__all__ = [
    "SDK2013_VIEW_HEIGHT_HU",
    "Sightline",
    "SightlineObserver",
    "SightlineResult",
    "SightlineSettings",
    "analyze_sightlines",
]
