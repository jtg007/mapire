"""Walkability zones (D-103): detect raised terrain the play area should not reach.

A *zone* is a set of raster vertices connected by edges no steeper than the
intent slope.  Zones containing a base, resource, junction or route sample
form the play area.  Every other zone whose boundary lies above its
surroundings (plateaus, map-edge rims, ridges) is unwalkable by default;
lower basins stay walkable.  A ``WalkabilityOverride`` point flips the zone
it lies in.

Unwalkable zones are enforced in the heights themselves (Preview = Export):
each boundary vertex is raised just enough that every step into the zone is
steeper than the navigation slope limit and higher than a crouch jump.  Only
vertices that are too low are touched, so already steep walls stay as they
are.

The numbers are explicit profile values, not invented engine rules:
``nav_slope_limit`` 0.7 (normal Z, ~45.6 degrees) and the crouch-jump height
64 HU come from the SDK-2013 navigation generator source in the bot project
(``nav_generate.cpp``, ``nav.h``); the 30 degree intent slope is a design
hypothesis.  The module is pure numpy and knows nothing about Source files.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from ..layout import Point2D
from ..terrain_settings import WalkabilityBrushStroke
from .sculpt import _distance_to_polyline


@dataclass(frozen=True)
class WalkabilityOverride:
    """Mark the zone containing world point ``(x, y)`` walkable or not."""

    x: float
    y: float
    walkable: bool

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.x)) or not math.isfinite(float(self.y)):
            raise ValueError("walkability override point must be finite")
        if not isinstance(self.walkable, bool):
            raise ValueError("walkability override walkable must be a bool")


@dataclass(frozen=True)
class WalkabilityProfile:
    """Thresholds used by zone detection and enforcement (hypotheses, see module doc)."""

    intent_slope_degrees: float = 30.0
    nav_slope_limit_normal_z: float = 0.7
    crouch_jump_height_hu: float = 64.0
    # Safety factor on the required rise: covers diagonal triangle faces
    # (sqrt 2) and the navigation generator's sampling between vertices.
    rise_safety_factor: float = 1.5
    min_zone_vertices: int = 4

    @property
    def nav_slope_limit_degrees(self) -> float:
        return math.degrees(math.acos(self.nav_slope_limit_normal_z))


@dataclass(frozen=True)
class WalkabilityZone:
    zone_id: int
    vertex_count: int
    area_hu2: float
    representative_x: float
    representative_y: float
    elevated: bool
    walkable: bool
    source: str  # "auto" or "override"
    raised_vertices: int = 0
    max_raise_hu: float = 0.0


@dataclass(frozen=True, eq=False)
class WalkabilityResult:
    """Zones of one generated raster; ``zone_labels[y, x]`` is -1 for the play area."""

    zones: tuple[WalkabilityZone, ...]
    zone_labels: np.ndarray
    play_vertex_count: int
    ignored_overrides: tuple[WalkabilityOverride, ...] = ()
    profile: WalkabilityProfile = field(default_factory=WalkabilityProfile)

    def __post_init__(self) -> None:
        labels = np.array(self.zone_labels, dtype=np.int32, copy=True)
        labels.setflags(write=False)
        object.__setattr__(self, "zone_labels", labels)

    @property
    def unwalkable_zones(self) -> tuple[WalkabilityZone, ...]:
        return tuple(zone for zone in self.zones if not zone.walkable)

    def zone_at(self, grid_x: int, grid_y: int) -> WalkabilityZone | None:
        label = int(self.zone_labels[grid_y, grid_x])
        if label < 0:
            return None
        return self.zones[label]


_NEIGHBORS_8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def _label_components(values: np.ndarray, spacing_x: float, spacing_y: float, max_grade: float) -> tuple[np.ndarray, int]:
    rows, columns = values.shape
    n_cells = rows * columns
    ok_x_flat = (np.abs(np.diff(values, axis=1)) / spacing_x <= max_grade).ravel().tolist()
    ok_y_flat = (np.abs(np.diff(values, axis=0)) / spacing_y <= max_grade).ravel().tolist()
    labels_flat = [-1] * n_cells
    cols_m1 = columns - 1
    last_row_off = (rows - 1) * columns
    count = 0
    for start_idx in range(n_cells):
        if labels_flat[start_idx] >= 0:
            continue
        labels_flat[start_idx] = count
        queue: deque[int] = deque((start_idx,))
        while queue:
            idx = queue.popleft()
            y, x = divmod(idx, columns)
            if x < cols_m1 and ok_x_flat[y * cols_m1 + x] and labels_flat[idx + 1] < 0:
                labels_flat[idx + 1] = count
                queue.append(idx + 1)
            if x > 0 and ok_x_flat[y * cols_m1 + x - 1] and labels_flat[idx - 1] < 0:
                labels_flat[idx - 1] = count
                queue.append(idx - 1)
            if idx < last_row_off and ok_y_flat[idx] and labels_flat[idx + columns] < 0:
                labels_flat[idx + columns] = count
                queue.append(idx + columns)
            if idx >= columns and ok_y_flat[idx - columns] and labels_flat[idx - columns] < 0:
                labels_flat[idx - columns] = count
                queue.append(idx - columns)
        count += 1
    return np.array(labels_flat, dtype=np.int32).reshape(rows, columns), count


def _label_mask(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of ``mask``; vertices outside get -1."""

    rows, columns = mask.shape
    n_cells = rows * columns
    mask_flat = np.asarray(mask, dtype=bool).ravel().tolist()
    labels_flat = [-1] * n_cells
    cols_m1 = columns - 1
    last_row_off = (rows - 1) * columns
    count = 0
    for start_idx in np.flatnonzero(mask).tolist():
        if labels_flat[start_idx] >= 0:
            continue
        labels_flat[start_idx] = count
        queue: deque[int] = deque((start_idx,))
        while queue:
            idx = queue.popleft()
            x = idx % columns
            if x < cols_m1:
                nb = idx + 1
                if mask_flat[nb] and labels_flat[nb] < 0:
                    labels_flat[nb] = count
                    queue.append(nb)
            if x > 0:
                nb = idx - 1
                if mask_flat[nb] and labels_flat[nb] < 0:
                    labels_flat[nb] = count
                    queue.append(nb)
            if idx < last_row_off:
                nb = idx + columns
                if mask_flat[nb] and labels_flat[nb] < 0:
                    labels_flat[nb] = count
                    queue.append(nb)
            if idx >= columns:
                nb = idx - columns
                if mask_flat[nb] and labels_flat[nb] < 0:
                    labels_flat[nb] = count
                    queue.append(nb)
        count += 1
    return np.array(labels_flat, dtype=np.int32).reshape(rows, columns), count


def _has_core(component_mask: np.ndarray, min_core: int) -> bool:
    """True when the zone survives one 4-neighbour erosion with ``min_core`` vertices.

    Filters one-vertex-wide strips (rows of equal height on a wall face).
    """

    core = component_mask.copy()
    core[1:, :] &= component_mask[:-1, :]
    core[:-1, :] &= component_mask[1:, :]
    core[:, 1:] &= component_mask[:, :-1]
    core[:, :-1] &= component_mask[:, 1:]
    return int(core.sum()) >= min_core


def _world_to_vertex(x: float, y: float, width_hu: float, height_hu: float, columns: int, rows: int) -> tuple[int, int]:
    grid_x = (x + width_hu / 2.0) / width_hu * (columns - 1)
    grid_y = (y + height_hu / 2.0) / height_hu * (rows - 1)
    return (
        min(max(int(round(grid_x)), 0), columns - 1),
        min(max(int(round(grid_y)), 0), rows - 1),
    )


def _anchor_component(labels: np.ndarray, sizes: np.ndarray, vx: int, vy: int) -> int:
    """Component of an anchor vertex; a steep singleton defers to its largest 3x3 neighbor."""

    label = int(labels[vy, vx])
    if sizes[label] > 1:
        return label
    rows, columns = labels.shape
    best = label
    for dx, dy in _NEIGHBORS_8:
        nx, ny = vx + dx, vy + dy
        if 0 <= nx < columns and 0 <= ny < rows and sizes[labels[ny, nx]] > sizes[best]:
            best = int(labels[ny, nx])
    return best


def _route_samples(points: tuple[Point2D, ...], step_hu: float) -> list[tuple[float, float]]:
    samples: list[tuple[float, float]] = []
    for first, second in zip(points, points[1:]):
        length = math.hypot(second.x - first.x, second.y - first.y)
        steps = max(1, int(math.ceil(length / step_hu)))
        for index in range(steps + 1):
            t = index / steps
            samples.append((first.x + (second.x - first.x) * t, first.y + (second.y - first.y) * t))
    if len(points) == 1:
        samples.append((points[0].x, points[0].y))
    return samples


def _rasterize_brush_stroke(
    rows: int,
    columns: int,
    world_width_hu: float,
    world_height_hu: float,
    stroke: WalkabilityBrushStroke,
) -> np.ndarray:
    """Boolean vertex mask covered by one free-paint ``WalkabilityBrushStroke``."""

    mask = np.zeros((rows, columns), dtype=bool)
    if not stroke.points or stroke.radius_hu <= 0.0 or rows < 2 or columns < 2:
        return mask
    radius = float(stroke.radius_hu)
    xs_pts = [float(p.x) for p in stroke.points]
    ys_pts = [float(p.y) for p in stroke.points]
    min_x, max_x = min(xs_pts) - radius, max(xs_pts) + radius
    min_y, max_y = min(ys_pts) - radius, max(ys_pts) + radius

    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    step_x = world_width_hu / (columns - 1)
    step_y = world_height_hu / (rows - 1)

    c0 = max(0, int(math.floor((min_x + half_w) / step_x)) - 1)
    c1 = min(columns, int(math.ceil((max_x + half_w) / step_x)) + 2)
    r0 = max(0, int(math.floor((min_y + half_h) / step_y)) - 1)
    r1 = min(rows, int(math.ceil((max_y + half_h) / step_y)) + 2)
    if c0 >= c1 or r0 >= r1:
        return mask

    grid_x = -half_w + np.arange(c0, c1, dtype=np.float64) * step_x
    grid_y = -half_h + np.arange(r0, r1, dtype=np.float64) * step_y
    xx, yy = np.meshgrid(grid_x, grid_y)
    dist = _distance_to_polyline(xx, yy, stroke.points)
    mask[r0:r1, c0:c1] = dist <= radius
    return mask


def _enforce_unwalkable_escarpment(
    original: np.ndarray,
    unwalkable_mask: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    profile: WalkabilityProfile,
    *,
    solid_fill_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce unwalkable zones as solid, natural cliff bluffs (no 1-vertex razor fence).

    Every boundary vertex of ``unwalkable_mask`` strictly satisfies the 8-neighbor
    navigation slope and crouch-jump height constraint, while interior vertices are
    raised via Neumann-BC Red-Black SOR harmonic continuation of the rim elevation
    blended smoothly (C1 polynomial smooth-max) into higher terrain behind the lip.
    Play-area vertices (``~unwalkable_mask``) are never modified.
    """

    rows, columns = original.shape
    grade_limit = math.tan(math.radians(profile.nav_slope_limit_degrees))
    required = np.full((rows, columns), -np.inf, dtype=np.float64)
    for dx, dy in _NEIGHBORS_8:
        distance = math.hypot(dx * spacing_x, dy * spacing_y)
        rise = max(profile.rise_safety_factor * grade_limit * distance, profile.crouch_jump_height_hu)
        ys = slice(max(0, -dy), rows - max(0, dy))
        xs = slice(max(0, -dx), columns - max(0, dx))
        ny = slice(max(0, dy), rows - max(0, -dy))
        nx = slice(max(0, dx), columns - max(0, -dx))
        constraint = np.where(
            unwalkable_mask[ys, xs] & ~unwalkable_mask[ny, nx],
            original[ny, nx] + rise,
            -np.inf,
        )
        required[ys, xs] = np.maximum(required[ys, xs], constraint)

    boundary_mask = required > -np.inf
    boundary_lift = np.where(boundary_mask & (required > original), required - original, 0.0)
    if not np.any(boundary_lift > 0.0):
        return original.copy(), np.zeros_like(original)

    # 1. Strictly monotonic navigation-barrier surface: seed boundary vertices with ``required``
    #    (not ``max(original, required)``) so already-steep tall cliffs never smear high elevations
    #    into adjacent low vista saddles, while every lifted rim still forms a solid bluff floor.
    #    Because ``required`` is monotonically non-decreasing in ``original`` and harmonic relaxation
    #    with omega=1.0 satisfies the discrete Maximum Principle, ``max(original, H(required))``
    #    is guaranteed 100% monotonic in ``original``, raises flat painted zones into solid
    #    flat-topped plateaus, eliminates 1-vertex razor fences on rising slopes, and leaves
    #    already-steep canyon walls and vista saddles untouched.
    interior_mask = unwalkable_mask & ~boundary_mask
    if np.any(interior_mask):
        z_field = np.where(boundary_mask, required, 0.0)
        seeded = boundary_mask.copy()

        # Geodesic seed flood & inward step distance inside unwalkable_mask.
        geod_dist = np.where(boundary_mask, 0, -1)
        max_flood = min(40, max(rows, columns) // 3)
        for step_idx in range(1, max_flood + 1):
            unseeded = interior_mask & ~seeded
            if not np.any(unseeded):
                break
            p_s = np.pad(seeded, 1, mode="constant", constant_values=False)
            p_z = np.pad(z_field, 1, mode="edge")
            acc_z = np.zeros_like(z_field)
            acc_c = np.zeros_like(z_field)
            for dy, dx, wt in (
                (-1, 0, 2.0), (1, 0, 2.0), (0, -1, 2.0), (0, 1, 2.0),
                (-1, -1, 1.0), (-1, 1, 1.0), (1, -1, 1.0), (1, 1, 1.0),
            ):
                nb_s = p_s[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + columns]
                acc_z += np.where(nb_s, wt * p_z[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + columns], 0.0)
                acc_c += np.where(nb_s, wt, 0.0)
            reached = unseeded & (acc_c > 0.0)
            if not np.any(reached):
                break
            z_field = np.where(reached, acc_z / np.maximum(acc_c, 1.0), z_field)
            geod_dist = np.where(reached, step_idx, geod_dist)
            seeded |= reached

        # Red-Black Gauss-Seidel harmonic relaxation (omega=1.0 is strictly monotonic & non-oscillatory)
        # inside interior_mask with Neumann zero-flux on map edges and Dirichlet ``required`` on boundary_mask.
        yy, xx = np.indices((rows, columns))
        red_mask = interior_mask & (((yy + xx) & 1) == 0)
        black_mask = interior_mask & (((yy + xx) & 1) == 1)
        p_u = np.pad(unwalkable_mask, 1, mode="constant", constant_values=False)
        nb_count = (
            p_u[:-2, 1:-1].astype(np.float64)
            + p_u[2:, 1:-1].astype(np.float64)
            + p_u[1:-1, :-2].astype(np.float64)
            + p_u[1:-1, 2:].astype(np.float64)
        )
        safe_count = np.maximum(nb_count, 1.0)
        for _ in range(44):
            for color_mask in (red_mask, black_mask):
                if not np.any(color_mask):
                    continue
                pz = np.pad(z_field, 1, mode="edge")
                z_sum = (
                    np.where(p_u[:-2, 1:-1], pz[:-2, 1:-1], 0.0)
                    + np.where(p_u[2:, 1:-1], pz[2:, 1:-1], 0.0)
                    + np.where(p_u[1:-1, :-2], pz[1:-1, :-2], 0.0)
                    + np.where(p_u[1:-1, 2:], pz[1:-1, 2:], 0.0)
                )
                z_field = np.where(color_mask, z_sum / safe_count, z_field)

        # Keep a solid 3-cell bluff shoulder behind auto rims (eliminating 1-vertex razor fences)
        # while smoothly tapering deep inland (> 10 cells) so distant valleys/vista saddles behind
        # tall canyon ridges stay untouched; user-painted ``solid_fill_mask`` stays 100% solid throughout.
        d_eff = np.where(geod_dist >= 0, geod_dist.astype(np.float64), 999.0)
        t_fade = np.clip((d_eff - 3.0) / 7.0, 0.0, 1.0)
        shoulder_taper = 1.0 - t_fade * t_fade * (3.0 - 2.0 * t_fade)
        if solid_fill_mask is not None:
            shoulder_taper = np.where(solid_fill_mask, 1.0, shoulder_taper)
        z_bluff = z_field * shoulder_taper
        enforced = np.where(unwalkable_mask, np.maximum(original, z_bluff), original)
    else:
        enforced = np.where(boundary_mask, np.maximum(original, required), original)

    # Final hard invariant checks: play area untouched, every boundary >= required, monotonic lift.
    enforced = np.where(unwalkable_mask, np.maximum(enforced, original), original)
    enforced = np.where(boundary_mask, np.maximum(enforced, required), enforced)
    lift = enforced - original
    return enforced, lift


def enforce_walkability(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    anchor_points: tuple[Point2D, ...],
    route_polylines: tuple[tuple[Point2D, ...], ...] = (),
    overrides: tuple[WalkabilityOverride, ...] = (),
    profile: WalkabilityProfile | None = None,
    intent_mask: np.ndarray | None = None,
    water_level_hu: float | None = None,
    brush_strokes: tuple[WalkabilityBrushStroke, ...] = (),
    auto_zones: bool = True,
    route_widths_hu: tuple[float, ...] = (),
) -> tuple[np.ndarray, WalkabilityResult]:
    """Return enforced heights and the zone report for one raster.

    ``intent_mask`` (``True`` = intended play area) comes from a style that
    knows its design, such as the canyon corridors and base pads; every
    connected region outside it becomes a zone.  Without it, zones are the
    components under the intent slope that contain no anchor.

    When ``water_level_hu`` is given, submerged water vertices are excluded
    from clickable walkability zones so open ocean or lakes can never be
    toggled into a blocked zone or raise jagged walls along shorelines, while
    dry offshore islands/sea-stacks remain independent zones.

    ``brush_strokes`` are applied deterministically in order after automatic
    zone detection and point ``overrides`` so users can freely paint new
    blocked zones or carve openings out of automatic zones.
    """

    profile = profile or WalkabilityProfile()
    heights = np.array(values, dtype=np.float64, copy=True)
    rows, columns = heights.shape
    spacing_x = world_width_hu / (columns - 1)
    spacing_y = world_height_hu / (rows - 1)
    submerged = (
        heights <= float(water_level_hu) + 6.0
        if water_level_hu is not None
        else None
    )
    anchors: list[tuple[float, float]] = [(point.x, point.y) for point in anchor_points]
    min_spacing = min(spacing_x, spacing_y)
    min_route_w = min((float(w) for w in route_widths_hu if float(w) > 0.0), default=min_spacing * 2.0)
    sample_step = max(4.0, min(min_spacing * 0.5, min_route_w * 0.25))
    for polyline in route_polylines:
        anchors.extend(_route_samples(polyline, sample_step))

    route_corridor_mask: np.ndarray | None = None
    if route_polylines and route_widths_hu and len(route_widths_hu) == len(route_polylines):
        half_w_world = world_width_hu / 2.0
        half_h_world = world_height_hu / 2.0
        xs_grid = np.linspace(-half_w_world, half_w_world, columns)
        ys_grid = np.linspace(-half_h_world, half_h_world, rows)
        gx_all, gy_all = np.meshgrid(xs_grid, ys_grid)
        route_corridor_mask = np.zeros((rows, columns), dtype=bool)
        diag_spacing = math.hypot(spacing_x, spacing_y)
        for polyline, width in zip(route_polylines, route_widths_hu):
            if not polyline or float(width) <= 0.0:
                continue
            w_f = float(width)
            half_w = w_f * 0.5
            if 256.0 - 1e-6 <= w_f <= 512.0:
                narrow_t = min(1.0, max(0.0, (512.0 - w_f) / 256.0))
                corridor_r = max(half_w + diag_spacing * 0.55 * narrow_t, diag_spacing * 1.05)
            else:
                corridor_r = max(half_w, min_spacing * 0.65)
            dist = _distance_to_polyline(gx_all, gy_all, polyline)
            route_corridor_mask |= dist <= corridor_r

    ignored: list[WalkabilityOverride] = []
    if auto_zones:
        if intent_mask is not None:
            intent = np.asarray(intent_mask, dtype=bool)
            if intent.shape != heights.shape:
                raise ValueError("intent_mask must match the height raster")
            if route_corridor_mask is not None:
                intent = intent | route_corridor_mask
            if submerged is not None:
                intent = intent | submerged
            outside_labels, outside_count = _label_mask(~intent)
            labels = np.where(intent, outside_count, outside_labels).astype(np.int32)
            count = outside_count + 1
            sizes = np.bincount(labels.ravel(), minlength=count)
            play = {outside_count}
            # An anchor outside the intent mask still claims its region.
            for x, y in anchors:
                vx, vy = _world_to_vertex(x, y, world_width_hu, world_height_hu, columns, rows)
                play.add(int(labels[vy, vx]))
            # Empty unanchored map with zero intent cells (e.g. fresh Canyon before placing
            # bases/routes): treat the main floor component as play area instead of one full-map zone.
            if not anchors and sizes[outside_count] == 0 and outside_count > 0:
                play.add(int(np.argmax(sizes[:outside_count])))
        else:
            labels, count = _label_components(heights, spacing_x, spacing_y, math.tan(math.radians(profile.intent_slope_degrees)))
            sizes = np.bincount(labels.ravel(), minlength=count)
            play = set()
            for x, y in anchors:
                vx, vy = _world_to_vertex(x, y, world_width_hu, world_height_hu, columns, rows)
                play.add(_anchor_component(labels, sizes, vx, vy))
            if submerged is not None:
                for component in range(count):
                    if component not in play and float(submerged[labels == component].mean()) >= 0.5:
                        play.add(component)
            if not anchors and count > 0:
                main_floor = max((c for c in range(count) if c not in play), key=lambda c: int(sizes[c]), default=None)
                if main_floor is not None:
                    play.add(main_floor)

        # Candidate zones: non-play components large and thick enough to matter.
        zone_components = [
            component for component in range(count)
            if component not in play
            and sizes[component] >= profile.min_zone_vertices
            and _has_core(labels == component, profile.min_zone_vertices)
        ]
        zone_index = {component: index for index, component in enumerate(zone_components)}
        zone_labels = np.full((rows, columns), -1, dtype=np.int32)
        for component, index in zone_index.items():
            zone_labels[labels == component] = index

        # Elevation: boundary vertices of the zone versus their outside neighbors.
        inside_sum = np.zeros(len(zone_components))
        outside_sum = np.zeros(len(zone_components))
        pair_count = np.zeros(len(zone_components))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            source = labels[max(0, -dy):rows - max(0, dy), max(0, -dx):columns - max(0, dx)]
            target = labels[max(0, dy):rows - max(0, -dy), max(0, dx):columns - max(0, -dx)]
            source_h = heights[max(0, -dy):rows - max(0, dy), max(0, -dx):columns - max(0, dx)]
            target_h = heights[max(0, dy):rows - max(0, -dy), max(0, dx):columns - max(0, -dx)]
            boundary = source != target
            for component, index in zone_index.items():
                mask = boundary & (source == component)
                if mask.any():
                    inside_sum[index] += float(source_h[mask].sum())
                    outside_sum[index] += float(target_h[mask].sum())
                    pair_count[index] += float(mask.sum())

        walkable: list[bool] = []
        sources: list[str] = []
        elevated_flags: list[bool] = []
        for index in range(len(zone_components)):
            elevated = bool(pair_count[index] > 0 and inside_sum[index] > outside_sum[index])
            elevated_flags.append(elevated)
            walkable.append(not elevated)
            sources.append("auto")
        for override in overrides:
            vx, vy = _world_to_vertex(override.x, override.y, world_width_hu, world_height_hu, columns, rows)
            index = int(zone_labels[vy, vx])
            if index < 0:
                ignored.append(override)
                continue
            walkable[index] = override.walkable
            sources[index] = "override"
    else:
        zone_labels = np.full((rows, columns), -1, dtype=np.int32)
        zone_components = []
        walkable = []
        sources = []
        elevated_flags = []
        ignored.extend(overrides)

    unwalkable_mask = np.zeros((rows, columns), dtype=bool)
    walkable_zone_mask = np.zeros((rows, columns), dtype=bool)
    override_mask = np.zeros((rows, columns), dtype=bool)
    for index in range(len(zone_components)):
        zmask = zone_labels == index
        if not walkable[index]:
            unwalkable_mask |= zmask
        else:
            walkable_zone_mask |= zmask
        if sources[index] == "override":
            override_mask |= zmask
    # Never let automatic unwalkable escarpments clip into explicit route corridors.
    if route_corridor_mask is not None:
        unwalkable_mask &= ~route_corridor_mask

    # Apply free-paint blocked/unblocked brush strokes deterministically in order.
    # Default Block + strokes (raise_terrain=False) mark flat invisible tools/toolsclip zones
    # without elevating the terrain; only auto rims, overrides, and raise_terrain=True strokes
    # lift terrain escarpments.
    raised_unwalkable_mask = unwalkable_mask.copy()
    clip_blocked_mask = np.zeros((rows, columns), dtype=bool)
    brush_solid_mask: np.ndarray | None = None
    if brush_strokes:
        brush_added = np.zeros((rows, columns), dtype=bool)
        brush_raised = np.zeros((rows, columns), dtype=bool)
        for stroke in brush_strokes:
            smask = _rasterize_brush_stroke(rows, columns, world_width_hu, world_height_hu, stroke)
            if submerged is not None:
                smask &= ~submerged
            if stroke.blocked:
                walkable_zone_mask &= ~smask
                brush_added |= smask
                if stroke.raise_terrain:
                    raised_unwalkable_mask |= smask
                    clip_blocked_mask &= ~smask
                    brush_raised |= smask
                else:
                    clip_blocked_mask |= smask
            else:
                raised_unwalkable_mask &= ~smask
                clip_blocked_mask &= ~smask
                brush_added &= ~smask
                brush_raised &= ~smask
        unwalkable_mask = raised_unwalkable_mask | clip_blocked_mask
        if brush_raised.any():
            brush_solid_mask = brush_raised

        # Rebuild zone_labels and metadata from the final edited masks so overlays & Toggle stay exact.
        new_labels = np.full((rows, columns), -1, dtype=np.int32)
        new_walkable: list[bool] = []
        new_sources: list[str] = []
        new_elevated: list[bool] = []
        next_id = 0

        if unwalkable_mask.any():
            u_labels, u_count = _label_mask(unwalkable_mask)
            for comp in range(u_count):
                cmask = u_labels == comp
                if int(cmask.sum()) < 1:
                    continue
                new_labels[cmask] = next_id
                new_walkable.append(False)
                new_elevated.append(bool(np.any(raised_unwalkable_mask & cmask)))
                if np.any(brush_added & cmask):
                    new_sources.append("brush")
                elif np.any(override_mask & cmask):
                    new_sources.append("override")
                else:
                    new_sources.append("auto")
                next_id += 1

        rem_walk = walkable_zone_mask & ~unwalkable_mask
        if rem_walk.any():
            w_labels, w_count = _label_mask(rem_walk)
            for comp in range(w_count):
                cmask = w_labels == comp
                if int(cmask.sum()) < profile.min_zone_vertices or not _has_core(cmask, profile.min_zone_vertices):
                    continue
                new_labels[cmask] = next_id
                new_walkable.append(True)
                new_elevated.append(bool(np.any(override_mask & cmask)))
                new_sources.append("override" if np.any(override_mask & cmask) else "auto")
                next_id += 1

        zone_labels = new_labels
        walkable = new_walkable
        sources = new_sources
        elevated_flags = new_elevated
        num_zones = next_id
    else:
        num_zones = len(zone_components)

    # Enforcement: raise ONLY escarpment-marked unwalkable zones (never flat clip brush strokes).
    raised = np.zeros(num_zones, dtype=np.int64)
    max_raise = np.zeros(num_zones, dtype=np.float64)
    if raised_unwalkable_mask.any():
        heights, lift = _enforce_unwalkable_escarpment(
            heights,
            raised_unwalkable_mask,
            spacing_x,
            spacing_y,
            profile,
            solid_fill_mask=brush_solid_mask,
        )
        for index in range(num_zones):
            if walkable[index]:
                continue
            zone_lift = lift[zone_labels == index]
            raised[index] = int(np.count_nonzero(zone_lift > 1e-9))
            max_raise[index] = float(zone_lift.max()) if zone_lift.size else 0.0

    zones = []
    cell_area = spacing_x * spacing_y
    for index in range(num_zones):
        ys, xs = np.nonzero(zone_labels == index)
        if ys.size == 0:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        nearest = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        rx = xs[nearest] * spacing_x - world_width_hu / 2.0
        ry = ys[nearest] * spacing_y - world_height_hu / 2.0
        zones.append(
            WalkabilityZone(
                zone_id=index,
                vertex_count=int(ys.size),
                area_hu2=float(ys.size) * cell_area,
                representative_x=float(rx),
                representative_y=float(ry),
                elevated=elevated_flags[index],
                walkable=walkable[index],
                source=sources[index],
                raised_vertices=int(raised[index]),
                max_raise_hu=float(max_raise[index]),
            )
        )
    play_vertices = int(np.count_nonzero(zone_labels < 0))
    result = WalkabilityResult(
        zones=tuple(zones),
        zone_labels=zone_labels,
        play_vertex_count=play_vertices,
        ignored_overrides=tuple(ignored),
        profile=profile,
    )
    return heights, result
