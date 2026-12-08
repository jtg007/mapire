"""Unified SceneBackend analyses: slope, connectivity/corridors, 3D sightlines, and build areas (D-160).

All functions consume only the shared ``SceneBackend`` / ``SurfaceQuery`` / ``ObjectStore``
interfaces — zero mode branches, zero Qt/Source imports, zero quality scores (AGENTS §5.7).
Existing procedural analysis functions remain untouched and bit-exact.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from ..empires_build_rules import (
    BuildRuleProfile,
    BuildingKind,
    DEFAULT_STRICT_BUILD_SLOPE_DEGREES,
    EmpiresBuildContext,
    compute_buildable_cell_mask,
    get_building_spec,
)
from ..layout import Faction
from ..scene.interfaces import RestrictionZone2D, SceneBackend, SurfaceQuery
from ..terrain.heightfield import HeightField
from .build_areas import (
    BASE_SEARCH_RADIUS_HU,
    DEFAULT_BUILD_SLOPE_DEGREES,
    RESOURCE_SEARCH_RADIUS_HU,
    BuildArea,
    BuildAreaReport,
    _largest_square,
)
from .sightlines import (
    SDK2013_VIEW_HEIGHT_HU,
    Sightline,
    SightlineObserver,
    SightlineResult,
    SightlineSettings,
)
from .terrain_analyzer import _relief_statistics, _slope_field, _slope_statistics
from .terrain_results import ReliefStatistics, SlopeField, SlopeStatistics


@dataclass(frozen=True)
class SceneCorridorSummary:
    """Measured traversable corridor & connectivity summary on the scene."""

    max_slope_degrees: float
    traversable_fraction: float
    component_count: int
    largest_component_fraction: float
    bases_connected: bool | None
    reachable_resources: int
    total_resources: int
    mean_corridor_half_width_hu: float
    p90_corridor_half_width_hu: float


@dataclass(frozen=True)
class SceneAnalysisReport:
    """Complete measured metrics for any ``SceneBackend`` (procedural or VMF)."""

    scene_name: str
    relief: ReliefStatistics
    slope: SlopeStatistics
    slope_field: SlopeField
    corridors: SceneCorridorSummary
    build_areas: BuildAreaReport
    sightlines: SightlineResult
    comm_restrict_cell_count: int = 0


def _grid_cell_mask_for_restrictions(
    field: HeightField,
    restrictions: tuple[RestrictionZone2D, ...],
) -> np.ndarray:
    """Return boolean cell mask ``(grid_height-1, grid_width-1)`` where ``emp_comm_restrict`` blocks building."""
    n_rows = field.grid_height - 1
    n_cols = field.grid_width - 1
    blocked = np.zeros((n_rows, n_cols), dtype=bool)
    if not restrictions or n_rows <= 0 or n_cols <= 0:
        return blocked

    step_x = field.world_width_hu / n_cols
    step_y = field.world_height_hu / n_rows
    # Cell center coordinates
    xs = field.min_x_hu + (np.arange(n_cols, dtype=np.float64) + 0.5) * step_x
    ys = field.min_y_hu + (np.arange(n_rows, dtype=np.float64) + 0.5) * step_y

    for zone in restrictions:
        if zone.kind != "comm_restrict":
            continue
        # Mark any cell whose box overlaps the restriction AABB in XY
        x_hit = (xs + 0.5 * step_x >= zone.min_x) & (xs - 0.5 * step_x <= zone.max_x)
        y_hit = (ys + 0.5 * step_y >= zone.min_y) & (ys - 0.5 * step_y <= zone.max_y)
        if np.any(x_hit) and np.any(y_hit):
            blocked[np.ix_(y_hit, x_hit)] = True
    return blocked


def _measure_build_square(
    field: HeightField,
    cell_mask: np.ndarray,
    label: str,
    x: float,
    y: float,
    radius: float,
) -> BuildArea:
    """Origin-aware largest flat square measurement around ``(x, y)``."""
    pitch = min(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1))
    half = int(math.ceil(radius / pitch))
    offsets = np.arange(-half, half + 1) * pitch
    grid_x = (x + offsets - field.min_x_hu) / field.world_width_hu * (field.grid_width - 1)
    grid_y = (y + offsets - field.min_y_hu) / field.world_height_hu * (field.grid_height - 1)
    column = np.floor(grid_x).astype(int)
    row = np.floor(grid_y).astype(int)
    inside_x = (column >= 0) & (column < cell_mask.shape[1])
    inside_y = (row >= 0) & (row < cell_mask.shape[0])
    window = np.zeros((offsets.size, offsets.size), dtype=bool)
    if np.any(inside_x) and np.any(inside_y):
        window[np.ix_(inside_y, inside_x)] = cell_mask[np.ix_(row[inside_y], column[inside_x])]
    side, square_row, square_col = _largest_square(window, float(half), float(half), radius / pitch)
    if side == 0:
        return BuildArea(label, x, y, radius, 0.0, 0.0)
    return BuildArea(
        label,
        x,
        y,
        radius,
        side * pitch,
        math.hypot(square_row - half, square_col - half) * pitch,
    )


def measure_build_areas_scene(
    backend: SceneBackend,
    *,
    max_slope_degrees: float | None = None,
    base_radius_hu: float = BASE_SEARCH_RADIUS_HU,
    resource_radius_hu: float = RESOURCE_SEARCH_RADIUS_HU,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    reference_kind: BuildingKind = BuildingKind.ARMORY,
) -> tuple[BuildAreaReport, int]:
    """Measure buildable squares on ``backend`` via :mod:`core.empires_build_rules`."""
    if max_slope_degrees is not None and not (0.0 < max_slope_degrees < 90.0):
        raise ValueError("max_slope_degrees must be in (0, 90)")
    field = backend.surface.primary_heightfield
    anchors = backend.analysis_anchors()
    restricted = _grid_cell_mask_for_restrictions(field, anchors.comm_restrictions)
    restricted_count = int(np.count_nonzero(restricted))

    ctx = EmpiresBuildContext(None, field, prop_obstacles=(), scene_backend=backend)
    cells = compute_buildable_cell_mask(
        ctx,
        faction=Faction.BE,
        kind=reference_kind,
        profile=profile,
        max_slope_degrees=max_slope_degrees,
        include_obstacles=True,
    )
    if restricted_count > 0 and cells.shape == restricted.shape:
        cells = cells & ~restricted

    res_cells = compute_buildable_cell_mask(
        ctx,
        faction=Faction.BE,
        kind=BuildingKind.REFINERY,
        profile=profile,
        max_slope_degrees=max_slope_degrees,
        include_obstacles=True,
    )
    if restricted_count > 0 and res_cells.shape == restricted.shape:
        res_cells = res_cells & ~restricted

    if max_slope_degrees is not None:
        reported_slope = float(max_slope_degrees)
    elif profile is BuildRuleProfile.STRICT_MAP_DESIGN:
        reported_slope = DEFAULT_STRICT_BUILD_SLOPE_DEGREES
    else:
        reported_slope = get_building_spec(Faction.BE, reference_kind).max_slope_degrees

    bases = tuple(
        _measure_build_square(field, cells, a.anchor_id, a.x, a.y, base_radius_hu)
        for a in anchors.bases
    )
    resources = tuple(
        _measure_build_square(field, res_cells, a.anchor_id, a.x, a.y, resource_radius_hu)
        for a in anchors.resources
    )
    plots = tuple(
        _measure_build_square(field, cells, a.anchor_id, a.x, a.y, a.radius_hu or resource_radius_hu)
        for a in anchors.build_plots
    )
    owners = tuple(a.faction or "" for a in anchors.build_plots)
    return BuildAreaReport(reported_slope, bases, resources, plots, owners, profile=profile), restricted_count


def _connected_components_mask(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected component labels (1..K) and sizes on a boolean 2D grid."""
    rows, cols = mask.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    sizes: list[int] = []
    cur_label = 0
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            cur_label += 1
            q: deque[tuple[int, int]] = deque([(r, c)])
            labels[r, c] = cur_label
            cnt = 0
            while q:
                cr, cc = q.popleft()
                cnt += 1
                if cr > 0 and mask[cr - 1, cc] and labels[cr - 1, cc] == 0:
                    labels[cr - 1, cc] = cur_label
                    q.append((cr - 1, cc))
                if cr + 1 < rows and mask[cr + 1, cc] and labels[cr + 1, cc] == 0:
                    labels[cr + 1, cc] = cur_label
                    q.append((cr + 1, cc))
                if cc > 0 and mask[cr, cc - 1] and labels[cr, cc - 1] == 0:
                    labels[cr, cc - 1] = cur_label
                    q.append((cr, cc - 1))
                if cc + 1 < cols and mask[cr, cc + 1] and labels[cr, cc + 1] == 0:
                    labels[cr, cc + 1] = cur_label
                    q.append((cr, cc + 1))
            sizes.append(cnt)
    return labels, sizes


def _anchor_component(field: HeightField, labels: np.ndarray, x: float, y: float, search_cells: int = 3) -> int:
    gx, gy = field.world_to_grid(x, y)
    c0 = min(labels.shape[1] - 1, max(0, int(round(gx))))
    r0 = min(labels.shape[0] - 1, max(0, int(round(gy))))
    if labels[r0, c0] > 0:
        return int(labels[r0, c0])
    # Search small ring around anchor (e.g. commander sitting near a curb/pad edge)
    for rad in range(1, search_cells + 1):
        r_lo, r_hi = max(0, r0 - rad), min(labels.shape[0] - 1, r0 + rad)
        c_lo, c_hi = max(0, c0 - rad), min(labels.shape[1] - 1, c0 + rad)
        sub = labels[r_lo : r_hi + 1, c_lo : c_hi + 1]
        nz = sub[sub > 0]
        if nz.size > 0:
            vals, counts = np.unique(nz, return_counts=True)
            return int(vals[int(np.argmax(counts))])
    return 0


def _distance_to_obstacle_hu(traversable: np.ndarray, pitch_hu: float) -> np.ndarray:
    """Fast 2-pass Chamfer distance transform (half-width to nearest non-traversable cell in HU)."""
    rows, cols = traversable.shape
    inf_val = float(rows + cols) * 2.0
    dist = np.where(traversable, inf_val, 0.0)
    # Border cells also bound corridor width
    dist[0, :] = np.minimum(dist[0, :], 1.0)
    dist[-1, :] = np.minimum(dist[-1, :], 1.0)
    dist[:, 0] = np.minimum(dist[:, 0], 1.0)
    dist[:, -1] = np.minimum(dist[:, -1], 1.0)
    d2 = math.sqrt(2.0)
    for r in range(rows):
        for c in range(cols):
            v = dist[r, c]
            if v == 0.0:
                continue
            if r > 0:
                v = min(v, dist[r - 1, c] + 1.0)
                if c > 0:
                    v = min(v, dist[r - 1, c - 1] + d2)
                if c + 1 < cols:
                    v = min(v, dist[r - 1, c + 1] + d2)
            if c > 0:
                v = min(v, dist[r, c - 1] + 1.0)
            dist[r, c] = v
    for r in range(rows - 1, -1, -1):
        for c in range(cols - 1, -1, -1):
            v = dist[r, c]
            if v == 0.0:
                continue
            if r + 1 < rows:
                v = min(v, dist[r + 1, c] + 1.0)
                if c > 0:
                    v = min(v, dist[r + 1, c - 1] + d2)
                if c + 1 < cols:
                    v = min(v, dist[r + 1, c + 1] + d2)
            if c + 1 < cols:
                v = min(v, dist[r, c + 1] + 1.0)
            dist[r, c] = v
    return dist * pitch_hu


def analyze_corridors_scene(
    backend: SceneBackend,
    *,
    max_slope_degrees: float = 35.0,
) -> SceneCorridorSummary:
    """Measure traversable area, connected components, base/resource reachability, and corridor widths."""
    field = backend.surface.primary_heightfield
    slope = _slope_field(field)
    traversable = slope.angle_degrees <= float(max_slope_degrees)
    total_cells = max(1, int(traversable.size))
    trav_count = int(np.count_nonzero(traversable))
    trav_frac = trav_count / total_cells

    labels, sizes = _connected_components_mask(traversable)
    largest_frac = (max(sizes) / total_cells) if sizes else 0.0

    anchors = backend.analysis_anchors()
    base_comps = [_anchor_component(field, labels, b.x, b.y) for b in anchors.bases]
    bases_connected: bool | None = None
    if len(base_comps) >= 2:
        bases_connected = base_comps[0] > 0 and all(c == base_comps[0] for c in base_comps[1:])

    reachable_res = 0
    valid_base_set = {c for c in base_comps if c > 0}
    for res in anchors.resources:
        rc = _anchor_component(field, labels, res.x, res.y)
        if rc > 0 and (not valid_base_set or rc in valid_base_set):
            reachable_res += 1

    pitch = min(field.world_width_hu / max(1, field.grid_width - 1), field.world_height_hu / max(1, field.grid_height - 1))
    if trav_count > 0:
        half_widths = _distance_to_obstacle_hu(traversable, pitch)[traversable]
        mean_hw = float(np.mean(half_widths))
        p90_hw = float(np.percentile(half_widths, 90.0))
    else:
        mean_hw = 0.0
        p90_hw = 0.0

    return SceneCorridorSummary(
        max_slope_degrees=float(max_slope_degrees),
        traversable_fraction=float(trav_frac),
        component_count=len(sizes),
        largest_component_fraction=float(largest_frac),
        bases_connected=bases_connected,
        reachable_resources=reachable_res,
        total_resources=len(anchors.resources),
        mean_corridor_half_width_hu=mean_hw,
        p90_corridor_half_width_hu=p90_hw,
    )


def _bilinear_field(field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    gx = (xs - field.min_x_hu) / field.world_width_hu * (field.grid_width - 1)
    gy = (ys - field.min_y_hu) / field.world_height_hu * (field.grid_height - 1)
    gx = np.clip(gx, 0.0, field.grid_width - 1.0)
    gy = np.clip(gy, 0.0, field.grid_height - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.int64), field.grid_width - 2)
    y0 = np.minimum(np.floor(gy).astype(np.int64), field.grid_height - 2)
    tx = gx - x0
    ty = gy - y0
    v = field.values
    top = v[y0, x0] * (1.0 - tx) + v[y0, x0 + 1] * tx
    bottom = v[y0 + 1, x0] * (1.0 - tx) + v[y0 + 1, x0 + 1] * tx
    return top * (1.0 - ty) + bottom * ty


def analyze_sightlines_scene(
    backend: SceneBackend,
    settings: SightlineSettings | None = None,
) -> SightlineResult:
    """3D-aware sightline analysis against ``SceneBackend`` (uses 3D BVH raycasts when available)."""
    cfg = SightlineSettings() if settings is None else settings
    surface: SurfaceQuery = backend.surface
    field = surface.primary_heightfield
    anchors = backend.analysis_anchors()
    has_3d_mesh = surface.triangle_mesh is not None and surface.triangle_mesh.triangle_count > 0

    observer_specs: list[tuple[str, str, float, float, float | None]] = []
    for base in anchors.bases:
        observer_specs.append((base.anchor_id, "base", base.x, base.y, base.z))
    for res in anchors.resources:
        observer_specs.append((res.anchor_id, "resource", res.x, res.y, res.z))
    for cap in anchors.cap_points:
        observer_specs.append((cap.anchor_id, "cap_point", cap.x, cap.y, cap.z))

    spacing = min(field.world_width_hu / max(1, field.grid_width - 1), field.world_height_hu / max(1, field.grid_height - 1))
    diagonal = math.hypot(field.world_width_hu, field.world_height_hu)
    max_dist = diagonal if cfg.max_distance_hu is None else min(float(cfg.max_distance_hu), diagonal)
    distances = np.arange(1, max(2, int(math.ceil(max_dist / max(spacing, 1.0)))) + 1, dtype=np.float64) * max(spacing, 1.0)
    angles = np.arange(cfg.ray_count, dtype=np.float64) * (2.0 * math.pi / cfg.ray_count)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    weights = distances[None, :] * max(spacing, 1.0) * (2.0 * math.pi / cfg.ray_count)

    exposure = np.zeros((field.grid_height, field.grid_width), dtype=np.int32)
    observers: list[SightlineObserver] = []
    max_clear = 0.0
    map_area = max(1.0, field.world_width_hu * field.world_height_hu)

    for obs_id, kind, ox, oy, ref_z in observer_specs:
        if not surface.bounds.contains_xy(ox, oy, eps=64.0):
            continue
        ground_hit = surface.sample_ground(ox, oy, ref_z=ref_z)
        ground_z = ground_hit.z if ground_hit is not None else float(_bilinear_field(field, np.array([ox]), np.array([oy]))[0])
        eye_z = ground_z + cfg.eye_height_hu

        xs = ox + cos_a * distances[None, :]
        ys = oy + sin_a * distances[None, :]
        inside = (xs >= field.min_x_hu) & (xs <= field.max_x_hu) & (ys >= field.min_y_hu) & (ys <= field.max_y_hu)
        inside = np.cumprod(inside, axis=1).astype(bool)
        ground = _bilinear_field(
            field,
            np.clip(xs, field.min_x_hu, field.max_x_hu),
            np.clip(ys, field.min_y_hu, field.max_y_hu),
        )
        d = distances[None, :]
        ground_slope = (ground - eye_z) / d
        target_slope = (ground + cfg.target_height_hu - eye_z) / d
        horizon = np.maximum.accumulate(ground_slope, axis=1)
        blocking = np.concatenate([np.full((horizon.shape[0], 1), -np.inf), horizon[:, :-1]], axis=1)
        visible = (target_slope >= blocking) & inside

        padded = np.concatenate([visible, np.zeros((visible.shape[0], 1), dtype=bool)], axis=1)
        first_hidden = np.argmin(padded, axis=1)
        clear = np.where(first_hidden > 0, distances[np.maximum(first_hidden - 1, 0)], 0.0)

        # True 3D BVH occlusion check along each ray so buildings, walls, roofs, and bridges honestly block LOS
        if has_3d_mesh:
            for r_i in range(cfg.ray_count):
                c_dist = float(clear[r_i])
                if c_dist <= 8.0:
                    continue
                end_x = ox + float(cos_a[r_i, 0]) * c_dist
                end_y = oy + float(sin_a[r_i, 0]) * c_dist
                end_g = float(_bilinear_field(field, np.array([end_x]), np.array([end_y]))[0])
                hit = surface.line_of_sight((ox, oy, eye_z), (end_x, end_y, end_g + cfg.target_height_hu))
                if hit is not None:
                    horiz_hit = math.hypot(hit.x - ox, hit.y - oy)
                    if horiz_hit < c_dist:
                        clear[r_i] = horiz_hit
                        visible[r_i, distances > horiz_hit] = False

        area = float(np.sum(weights * visible))
        best = int(np.argmax(clear))
        best_dist = float(clear[best])
        max_clear = max(max_clear, best_dist)
        longest = Sightline(
            obs_id,
            ox,
            oy,
            round(math.degrees(float(angles[best])), 6),
            best_dist,
            ox + float(cos_a[best, 0]) * best_dist,
            oy + float(sin_a[best, 0]) * best_dist,
        )
        observers.append(
            SightlineObserver(
                obs_id,
                kind,
                ox,
                oy,
                eye_z,
                area,
                min(1.0, area / map_area),
                longest,
                float(np.median(clear)),
            )
        )
        vis_r = np.nonzero(visible)
        if vis_r[0].size > 0:
            gx = np.clip(
                np.round((xs[vis_r] - field.min_x_hu) / field.world_width_hu * (field.grid_width - 1)).astype(np.int64),
                0,
                field.grid_width - 1,
            )
            gy = np.clip(
                np.round((ys[vis_r] - field.min_y_hu) / field.world_height_hu * (field.grid_height - 1)).astype(np.int64),
                0,
                field.grid_height - 1,
            )
            flat_idx = np.unique(gy * field.grid_width + gx)
            exposure.ravel()[flat_idx] += 1

    bases_see_each_other: bool | None = None
    base_obs = [o for o in observers if o.kind == "base"]
    if len(base_obs) >= 2:
        a, b = base_obs[0], base_obs[1]
        bases_see_each_other = surface.line_of_sight(
            (a.x_hu, a.y_hu, a.eye_z_hu),
            (b.x_hu, b.y_hu, b.eye_z_hu),
        ) is None

    longest_list = sorted(
        (o.longest for o in observers),
        key=lambda item: (-item.clear_distance_hu, item.observer_id),
    )[: cfg.longest_count]

    route_obs = [o for o in observers if o.kind == "route"]
    route_mean = (
        float(sum(o.visible_area_fraction for o in route_obs) / len(route_obs))
        if route_obs
        else None
    )

    return SightlineResult(
        settings=cfg,
        observers=tuple(observers),
        longest_sightlines=tuple(longest_list),
        bases_see_each_other=bases_see_each_other,
        exposure=exposure,
        max_clear_distance_hu=max_clear,
        route_mean_visible_area_fraction=route_mean,
    )


def analyze_scene(
    backend: SceneBackend,
    *,
    max_slope_degrees: float = 35.0,
    build_slope_degrees: float | None = None,
    sightline_settings: SightlineSettings | None = None,
) -> SceneAnalysisReport:
    """Run all Wave-1 scene analyses (relief, slope, corridors, build areas, 3D sightlines)."""
    field = backend.surface.primary_heightfield
    slope_f = _slope_field(field)
    slope_stats = _slope_statistics(slope_f)
    relief_stats = _relief_statistics(field)
    corridors = analyze_corridors_scene(backend, max_slope_degrees=max_slope_degrees)
    build_areas, restricted_cells = measure_build_areas_scene(
        backend, max_slope_degrees=build_slope_degrees
    )
    sightlines = analyze_sightlines_scene(backend, sightline_settings)
    return SceneAnalysisReport(
        scene_name=backend.scene_name,
        relief=relief_stats,
        slope=slope_stats,
        slope_field=slope_f,
        corridors=corridors,
        build_areas=build_areas,
        sightlines=sightlines,
        comm_restrict_cell_count=restricted_cells,
    )


__all__ = [
    "SceneAnalysisReport",
    "SceneCorridorSummary",
    "analyze_corridors_scene",
    "analyze_scene",
    "analyze_sightlines_scene",
    "measure_build_areas_scene",
]
