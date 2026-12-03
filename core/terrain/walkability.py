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
    ok_x = np.abs(np.diff(values, axis=1)) / spacing_x <= max_grade  # edge (y, x)-(y, x+1)
    ok_y = np.abs(np.diff(values, axis=0)) / spacing_y <= max_grade  # edge (y, x)-(y+1, x)
    labels = np.full((rows, columns), -1, dtype=np.int32)
    count = 0
    for start_y in range(rows):
        for start_x in range(columns):
            if labels[start_y, start_x] >= 0:
                continue
            labels[start_y, start_x] = count
            queue = deque(((start_y, start_x),))
            while queue:
                y, x = queue.popleft()
                if x + 1 < columns and ok_x[y, x] and labels[y, x + 1] < 0:
                    labels[y, x + 1] = count
                    queue.append((y, x + 1))
                if x > 0 and ok_x[y, x - 1] and labels[y, x - 1] < 0:
                    labels[y, x - 1] = count
                    queue.append((y, x - 1))
                if y + 1 < rows and ok_y[y, x] and labels[y + 1, x] < 0:
                    labels[y + 1, x] = count
                    queue.append((y + 1, x))
                if y > 0 and ok_y[y - 1, x] and labels[y - 1, x] < 0:
                    labels[y - 1, x] = count
                    queue.append((y - 1, x))
            count += 1
    return labels, count


def _label_mask(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of ``mask``; vertices outside get -1."""

    rows, columns = mask.shape
    labels = np.full((rows, columns), -1, dtype=np.int32)
    count = 0
    for start_y, start_x in zip(*np.nonzero(mask)):
        if labels[start_y, start_x] >= 0:
            continue
        labels[start_y, start_x] = count
        queue = deque(((int(start_y), int(start_x)),))
        while queue:
            y, x = queue.popleft()
            for ny, nx in ((y, x + 1), (y, x - 1), (y + 1, x), (y - 1, x)):
                if 0 <= ny < rows and 0 <= nx < columns and mask[ny, nx] and labels[ny, nx] < 0:
                    labels[ny, nx] = count
                    queue.append((ny, nx))
        count += 1
    return labels, count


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
    sample_step = min(spacing_x, spacing_y)
    for polyline in route_polylines:
        anchors.extend(_route_samples(polyline, sample_step))
    if intent_mask is not None:
        intent = np.asarray(intent_mask, dtype=bool)
        if intent.shape != heights.shape:
            raise ValueError("intent_mask must match the height raster")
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

    walkable = []
    sources = []
    elevated_flags = []
    for index in range(len(zone_components)):
        elevated = bool(pair_count[index] > 0 and inside_sum[index] > outside_sum[index])
        elevated_flags.append(elevated)
        walkable.append(not elevated)
        sources.append("auto")
    ignored: list[WalkabilityOverride] = []
    for override in overrides:
        vx, vy = _world_to_vertex(override.x, override.y, world_width_hu, world_height_hu, columns, rows)
        index = int(zone_labels[vy, vx])
        if index < 0:
            ignored.append(override)
            continue
        walkable[index] = override.walkable
        sources[index] = "override"

    # Enforcement: raise boundary vertices of unwalkable zones where needed.
    grade_limit = math.tan(math.radians(profile.nav_slope_limit_degrees))
    raised = np.zeros(len(zone_components), dtype=np.int64)
    max_raise = np.zeros(len(zone_components))
    unwalkable_mask = np.zeros((rows, columns), dtype=bool)
    for index in range(len(zone_components)):
        if not walkable[index]:
            unwalkable_mask |= zone_labels == index
    if unwalkable_mask.any():
        original = heights.copy()
        required = np.full((rows, columns), -np.inf)
        for dx, dy in _NEIGHBORS_8:
            distance = math.hypot(dx * spacing_x, dy * spacing_y)
            rise = max(profile.rise_safety_factor * grade_limit * distance, profile.crouch_jump_height_hu)
            # neighbor (y+dy, x+dx) outside the unwalkable set constrains vertex (y, x)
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
        lift = np.where(required > heights, required - heights, 0.0)
        heights = heights + lift
        for index in range(len(zone_components)):
            if walkable[index]:
                continue
            zone_lift = lift[zone_labels == index]
            raised[index] = int(np.count_nonzero(zone_lift))
            max_raise[index] = float(zone_lift.max()) if zone_lift.size else 0.0

    zones = []
    cell_area = spacing_x * spacing_y
    for component, index in zone_index.items():
        ys, xs = np.nonzero(labels == component)
        # Representative point: the zone vertex closest to the zone centroid.
        cy, cx = float(ys.mean()), float(xs.mean())
        nearest = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        rx = xs[nearest] * spacing_x - world_width_hu / 2.0
        ry = ys[nearest] * spacing_y - world_height_hu / 2.0
        zones.append(
            WalkabilityZone(
                zone_id=index,
                vertex_count=int(sizes[component]),
                area_hu2=float(sizes[component]) * cell_area,
                representative_x=float(rx),
                representative_y=float(ry),
                elevated=elevated_flags[index],
                walkable=walkable[index],
                source=sources[index],
                raised_vertices=int(raised[index]),
                max_raise_hu=float(max_raise[index]),
            )
        )
    play_vertices = int(sum(sizes[component] for component in play))
    result = WalkabilityResult(
        zones=tuple(zones),
        zone_labels=zone_labels,
        play_vertex_count=play_vertices,
        ignored_overrides=tuple(ignored),
        profile=profile,
    )
    return heights, result
