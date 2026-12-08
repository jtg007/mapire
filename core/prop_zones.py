"""V2 Polygon Foliage/Rock/Exclusion zones and direct Foliage-Erase strokes.

Pure Python + NumPy, zero Qt or Source I/O imports.  Stored directly on
``ProjectState.prop_zones`` and ``ProjectState.foliage_erase_strokes`` (outside
``generation_inputs``) so clearing forests or painting new woodland/rock zones
never invalidates a committed heightfield while guaranteeing strict determinism,
full ``180°``/``X``/``Y``/``4-way`` symmetry, Undo/Redo, Preview = Export parity,
and adherence to Source's static-prop budget (< 3600 total static props).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .layout import Point2D

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .props import PropPlacement
    from .symmetry.types import SymmetryMode
    from .terrain.heightfield import HeightField

PROP_ZONE_DENSITY_RANGE: tuple[float, float] = (0.1, 3.0)
DEFAULT_PROP_ZONE_DENSITY: float = 1.0
MAX_ZONE_GENERATED_PROPS_PER_ZONE: int = 800
_POLYGON_BOUNDARY_EPS_HU: float = 1e-6
_POLYGON_BOUNDARY_EPS_SQ: float = _POLYGON_BOUNDARY_EPS_HU * _POLYGON_BOUNDARY_EPS_HU

# Base prop rate (placements per 1e6 HU² of polygon area at density = 1.0) per zone kind.
_ZONE_RATES_PER_1E6: dict[str, float] = {
    "forest": 5.4,
    "bush": 9.5,
    "rock": 3.4,
}

# Weighted kind mixes for each additive polygon zone kind.
_ZONE_KIND_MIX: dict[str, tuple[tuple[str, float], ...]] = {
    "forest": (("tree", 0.36), ("tree_small", 0.34), ("bush", 0.30)),
    "bush": (("bush", 1.0),),
    "rock": (("rock_large", 0.38), ("rock_medium", 0.62)),
}

_KIND_FOOTPRINT_HU: dict[str, float] = {
    "cliff_rock": 460.0,
    "tree": 294.0,
    "tree_small": 160.0,
    "rock_large": 305.0,
    "rock_medium": 162.0,
    "bush": 60.0,
}

_KIND_MAX_SLOPE_DEG: dict[str, float] = {
    "tree": 34.0,
    "tree_small": 35.0,
    "bush": 38.0,
    "rock_large": 48.0,
    "rock_medium": 48.0,
    "cliff_rock": 52.0,
}

_TREE_OR_BUSH_KINDS = frozenset({"tree", "tree_small", "bush"})
_ROCK_KINDS = frozenset({"cliff_rock", "rock_large", "rock_medium"})


class PropZoneKind(str, Enum):
    """Supported V2 polygon prop zone roles."""

    FOREST = "forest"
    BUSH = "bush"
    ROCK = "rock"
    EXCLUSION = "exclusion"


@dataclass(frozen=True)
class PropMixEntry:
    """One weighted prop choice inside a custom cluster/zone ratio palette."""

    kind_id: str
    model_path: str | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class PropZone:
    """One closed world-space polygon controlling foliage/rock generation or clearing."""

    zone_id: str
    kind: PropZoneKind
    points: tuple[Point2D, ...]
    density: float = DEFAULT_PROP_ZONE_DENSITY
    seed_offset: int = 0
    mix: tuple[PropMixEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))
        if isinstance(self.mix, (list, tuple)):
            object.__setattr__(self, "mix", tuple(self.mix))

    @property
    def id(self) -> str:
        return self.zone_id


@dataclass(frozen=True)
class FoliageEraseStroke:
    """One deterministic brush stroke suppressing generated props within ``radius_hu``.

    ``kinds`` empty tuple erases all prop kinds; non-empty restricts erasure to matching kinds.
    """

    points: tuple[Point2D, ...]
    radius_hu: float
    kinds: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))
        if isinstance(self.kinds, (list, tuple)):
            object.__setattr__(self, "kinds", tuple(self.kinds))


def mirror_prop_zone(
    zone: PropZone,
    symmetry_mode: SymmetryMode,
    used_ids: set[str],
) -> tuple[PropZone, ...]:
    """Return ``(zone, *mirrored_partners)`` with unique IDs under ``180°``/``X``/``Y``/``4-way``."""

    from .symmetry.geometry import symmetric_polylines

    partners = symmetric_polylines(zone.points, symmetry_mode)
    if not partners:
        return (zone,)
    ids = set(used_ids)
    ids.add(zone.zone_id)
    out: list[PropZone] = [zone]
    idx = 1
    for pts in partners:
        while f"zone-{idx}" in ids:
            idx += 1
        new_id = f"zone-{idx}"
        ids.add(new_id)
        out.append(
            PropZone(
                zone_id=new_id,
                kind=zone.kind,
                points=pts,
                density=zone.density,
                seed_offset=zone.seed_offset,
                mix=zone.mix,
            )
        )
    return tuple(out)


def mirror_foliage_erase_strokes(
    stroke: FoliageEraseStroke,
    symmetry_mode: SymmetryMode,
) -> tuple[FoliageEraseStroke, ...]:
    """Return ``(stroke, *mirrored_partners)`` under ``180°``/``X``/``Y``/``4-way``."""

    from .symmetry.geometry import symmetric_polylines

    partners = symmetric_polylines(stroke.points, symmetry_mode)
    if not partners:
        return (stroke,)
    return (
        stroke,
        *(
            FoliageEraseStroke(points=pts, radius_hu=stroke.radius_hu, kinds=stroke.kinds)
            for pts in partners
        ),
    )


def polygon_area_hu2(points: Sequence[Point2D]) -> float:
    """Unsigned planar shoelace area (HU²) of a closed polygon."""

    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        a = points[i]
        b = points[(i + 1) % n]
        total += float(a.x) * float(b.y) - float(b.x) * float(a.y)
    return abs(total) * 0.5


def point_in_polygon(x: float, y: float, polygon: Sequence[Point2D]) -> bool:
    """Deterministic boundary-inclusive ray-casting point-in-polygon test (CW & CCW invariant)."""

    n = len(polygon)
    if n < 3:
        return False
    fx = float(x)
    fy = float(y)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i].x), float(polygon[i].y)
        xj, yj = float(polygon[j].x), float(polygon[j].y)
        dx = xj - xi
        dy = yj - yi
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            if (fx - xi) ** 2 + (fy - yi) ** 2 <= _POLYGON_BOUNDARY_EPS_SQ:
                return True
        else:
            t = max(0.0, min(1.0, ((fx - xi) * dx + (fy - yi) * dy) / len_sq))
            px = xi + t * dx
            py = yi + t * dy
            if (fx - px) ** 2 + (fy - py) ** 2 <= _POLYGON_BOUNDARY_EPS_SQ:
                return True
        if (yi > fy) != (yj > fy):
            denom = yj - yi
            if abs(denom) > 1e-12:
                x_int = xi + (fy - yi) * (xj - xi) / denom
                if fx < x_int:
                    inside = not inside
        j = i
    return inside


def points_in_polygon(xs: np.ndarray, ys: np.ndarray, polygon: Sequence[Point2D]) -> np.ndarray:
    """Vectorized boundary-inclusive ray-casting point-in-polygon test over 1D/ND coordinate arrays."""

    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    n = len(polygon)
    inside = np.zeros(xs_arr.shape, dtype=bool)
    if n < 3:
        return inside
    on_edge = np.zeros(xs_arr.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i].x), float(polygon[i].y)
        xj, yj = float(polygon[j].x), float(polygon[j].y)
        dx = xj - xi
        dy = yj - yi
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            on_edge |= ((xs_arr - xi) ** 2 + (ys_arr - yi) ** 2) <= _POLYGON_BOUNDARY_EPS_SQ
        else:
            t = np.clip(((xs_arr - xi) * dx + (ys_arr - yi) * dy) / len_sq, 0.0, 1.0)
            px = xi + t * dx
            py = yi + t * dy
            on_edge |= ((xs_arr - px) ** 2 + (ys_arr - py) ** 2) <= _POLYGON_BOUNDARY_EPS_SQ
        cond = (yi > ys_arr) != (yj > ys_arr)
        denom = yj - yi
        if abs(denom) > 1e-12:
            x_int = xi + (ys_arr - yi) * (xj - xi) / denom
            inside ^= cond & (xs_arr < x_int)
        j = i
    return inside | on_edge


def _exclusion_boxes(zones: Sequence[PropZone]) -> tuple[tuple[float, float, float, float, tuple[Point2D, ...]], ...]:
    boxes: list[tuple[float, float, float, float, tuple[Point2D, ...]]] = []
    for z in zones:
        if z.kind == PropZoneKind.EXCLUSION and len(z.points) >= 3:
            boxes.append(
                (
                    min(float(p.x) for p in z.points) - _POLYGON_BOUNDARY_EPS_HU,
                    max(float(p.x) for p in z.points) + _POLYGON_BOUNDARY_EPS_HU,
                    min(float(p.y) for p in z.points) - _POLYGON_BOUNDARY_EPS_HU,
                    max(float(p.y) for p in z.points) + _POLYGON_BOUNDARY_EPS_HU,
                    z.points,
                )
            )
    return tuple(boxes)


def point_in_exclusion_zones(x: float, y: float, zones: Sequence[PropZone]) -> bool:
    """True when ``(x, y)`` lies inside or on the boundary of any ``PropZoneKind.EXCLUSION`` zone."""

    if not zones:
        return False
    fx = float(x)
    fy = float(y)
    for min_x, max_x, min_y, max_y, poly in _exclusion_boxes(zones):
        if min_x <= fx <= max_x and min_y <= fy <= max_y and point_in_polygon(fx, fy, poly):
            return True
    return False


def collect_excluded_manual_prop_ids(
    state: "ProjectState",
    zones: Sequence[PropZone],
) -> tuple[str, ...]:
    """Return IDs of ``state.manual_props`` falling inside any ``PropZoneKind.EXCLUSION`` in ``zones``."""

    boxes = _exclusion_boxes(zones)
    if not boxes or not state.manual_props:
        return ()
    ids: list[str] = []
    for prop in state.manual_props:
        fx, fy = float(prop.x), float(prop.y)
        if any(
            min_x <= fx <= max_x and min_y <= fy <= max_y and point_in_polygon(fx, fy, poly)
            for min_x, max_x, min_y, max_y, poly in boxes
        ):
            ids.append(prop.prop_id)
    return tuple(ids)


def collect_excluded_override_source_ids(
    state: "ProjectState",
    zones: Sequence[PropZone],
) -> tuple[str, ...]:
    """Return ``source_id``s of promoted ``generated_prop_overrides`` inside any exclusion zone in ``zones``."""

    boxes = _exclusion_boxes(zones)
    if not boxes or not state.generated_prop_overrides:
        return ()
    ids: list[str] = []
    for override in state.generated_prop_overrides:
        rep = override.replacement
        if rep is None:
            continue
        fx, fy = float(rep.x), float(rep.y)
        if any(
            min_x <= fx <= max_x and min_y <= fy <= max_y and point_in_polygon(fx, fy, poly)
            for min_x, max_x, min_y, max_y, poly in boxes
        ):
            ids.append(override.source_id)
    return tuple(ids)


def filter_prop_placements_by_exclusions(
    state: "ProjectState",
    placements: Sequence["PropPlacement"],
) -> tuple["PropPlacement", ...]:
    """Drop placements suppressed by ``PropZoneKind.EXCLUSION`` zones or ``foliage_erase_strokes``."""

    placements_tuple = tuple(placements)
    if not placements_tuple:
        return ()
    excl_boxes = _exclusion_boxes(state.prop_zones)
    erases = state.foliage_erase_strokes
    if not excl_boxes and not erases:
        return placements_tuple

    def _suppressed(x: float, y: float, kind_id: str) -> bool:
        for min_x, max_x, min_y, max_y, poly in excl_boxes:
            if min_x <= x <= max_x and min_y <= y <= max_y and point_in_polygon(x, y, poly):
                return True
        if erases and point_in_erase_strokes(x, y, kind_id, erases):
            return True
        return False

    return tuple(
        p for p in placements_tuple if not _suppressed(float(p.x), float(p.y), p.kind_id)
    )


def _point_to_polyline_dist_sq(x: float, y: float, points: Sequence[Point2D]) -> float:
    if len(points) == 1:
        dx = x - float(points[0].x)
        dy = y - float(points[0].y)
        return dx * dx + dy * dy
    best = math.inf
    for a, b in zip(points, points[1:]):
        ax, ay = float(a.x), float(a.y)
        bx, by = float(b.x), float(b.y)
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            d_sq = (x - ax) ** 2 + (y - ay) ** 2
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len_sq))
            px, py = ax + t * dx, ay + t * dy
            d_sq = (x - px) ** 2 + (y - py) ** 2
        if d_sq < best:
            best = d_sq
    return best


def point_in_erase_strokes(
    x: float,
    y: float,
    kind_id: str,
    strokes: Sequence[FoliageEraseStroke],
) -> bool:
    """True when ``(x, y, kind_id)`` is suppressed by at least one ``FoliageEraseStroke``."""

    for stroke in strokes:
        if not stroke.points or stroke.radius_hu <= 0.0:
            continue
        if stroke.kinds and kind_id not in stroke.kinds:
            continue
        r_sq = float(stroke.radius_hu) ** 2
        if _point_to_polyline_dist_sq(x, y, stroke.points) <= r_sq:
            return True
    return False


def _zone_placement_id(zone_id: str, kind_id: str, variant: int, x: float, y: float, yaw: float) -> str:
    payload = f"zone|{zone_id}|{kind_id}|{variant}|{x:.4f}|{y:.4f}|{yaw % 360.0:.4f}".encode("utf-8")
    return "generated:zone:" + hashlib.sha256(payload).hexdigest()[:20]


def _zone_rng(seed: int, zone: PropZone) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{int(seed)}|{zone.zone_id}|{zone.kind.value}|{int(zone.seed_offset)}".encode("utf-8")
    ).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def _sample_slope_deg(field: "HeightField", x: float, y: float) -> float:
    step = 96.0
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    x0, x1 = max(-half_w, x - step), min(half_w, x + step)
    y0, y1 = max(-half_h, y - step), min(half_h, y + step)
    gx = (field.sample_world(x1, y) - field.sample_world(x0, y)) / max(x1 - x0, 1.0)
    gy = (field.sample_world(x, y1) - field.sample_world(x, y0)) / max(y1 - y0, 1.0)
    return math.degrees(math.atan(math.hypot(gx, gy)))


def _water_level_for_state(state: "ProjectState") -> float | None:
    from .terrain.archetypes import landscape_profile

    style = state.terrain_settings.style
    if state.terrain_result is not None and state.terrain_result.style is style:
        return state.terrain_result.water_level_hu
    return 280.0 if landscape_profile(style).uses_water else None


def apply_prop_zones_and_erases(
    state: "ProjectState",
    field: "HeightField | None",
    auto_placements: tuple["PropPlacement", ...],
    *,
    max_total_props: int = 3200,
) -> tuple["PropPlacement", ...]:
    """Filter procedural props by exclusion zones & erase strokes, then populate additive zones.

    Fast path: returns ``auto_placements`` unchanged when neither ``prop_zones`` nor
    ``foliage_erase_strokes`` is set on ``state``.
    """

    zones = state.prop_zones
    erases = state.foliage_erase_strokes
    if not zones and not erases:
        return auto_placements

    from .props import PropPlacement

    exclusions = tuple(z for z in zones if z.kind == PropZoneKind.EXCLUSION and len(z.points) >= 3)
    additives = tuple(z for z in zones if z.kind != PropZoneKind.EXCLUSION and len(z.points) >= 3)

    # Precompute exclusion bounding boxes (boundary-padded) for fast rejection.
    excl_boxes = _exclusion_boxes(exclusions)

    def _is_excluded(x: float, y: float, kind_id: str) -> bool:
        for min_x, max_x, min_y, max_y, poly in excl_boxes:
            if min_x <= x <= max_x and min_y <= y <= max_y and point_in_polygon(x, y, poly):
                return True
        if erases and point_in_erase_strokes(x, y, kind_id, erases):
            return True
        return False

    kept: list[PropPlacement] = [
        p for p in auto_placements if not _is_excluded(float(p.x), float(p.y), p.kind_id)
    ]

    if not additives or field is None or len(kept) >= max_total_props:
        return tuple(kept[:max_total_props])

    # Lightweight spatial hash grid for non-overlapping additive zone placement.
    cell_size = 320.0
    grid: dict[tuple[int, int], list[tuple[float, float, float, str]]] = {}

    def _claim(px: float, py: float, radius: float, kind_id: str) -> None:
        cx, cy = int(math.floor(px / cell_size)), int(math.floor(py / cell_size))
        grid.setdefault((cx, cy), []).append((px, py, radius, kind_id))

    def _is_free(px: float, py: float, radius: float, kind_id: str) -> bool:
        cx, cy = int(math.floor(px / cell_size)), int(math.floor(py / cell_size))
        # Rocks need slightly wider clearance from tree trunks; bushes can tuck closer under canopies.
        for gx in range(cx - 2, cx + 3):
            for gy in range(cy - 2, cy + 3):
                bucket = grid.get((gx, gy))
                if not bucket:
                    continue
                for ox, oy, orad, okind in bucket:
                    if kind_id == "bush" and okind in ("tree", "tree_small"):
                        min_d = max(64.0, (radius + orad) * 0.35)
                    elif okind == "bush" and kind_id in ("tree", "tree_small"):
                        min_d = max(64.0, (radius + orad) * 0.35)
                    elif (kind_id in _ROCK_KINDS) != (okind in _ROCK_KINDS):
                        min_d = max(radius, orad) + min(radius, orad) * 0.65 + 48.0
                    else:
                        min_d = (radius + orad) * 0.62
                    if (px - ox) ** 2 + (py - oy) ** 2 < min_d * min_d:
                        return False
        return True

    for existing in kept:
        _claim(float(existing.x), float(existing.y), _KIND_FOOTPRINT_HU.get(existing.kind_id, 120.0), existing.kind_id)
    for mprop in state.manual_props:
        _claim(float(mprop.x), float(mprop.y), _KIND_FOOTPRINT_HU.get(mprop.kind_id, 120.0), mprop.kind_id)

    from .structures import STRUCTURE_KEEP_CLEAR_MARGIN_HU, point_inside_structure_footprint

    base_clears: tuple[tuple[float, float, float], ...] = tuple(
        (float(b.x), float(b.y), 960.0) for b in (state.be_base, state.nf_base) if b is not None
    )
    default_res_pad_clear = (
        float(state.terrain_settings.resource_pad_radius_hu)
        if state.terrain_settings.resource_pad_radius_hu is not None
        else 240.0
    )
    res_clears: tuple[tuple[float, float, float], ...] = tuple(
        (float(r.x), float(r.y), float(r.radius_hu) if r.radius_hu is not None else default_res_pad_clear)
        for r in state.resources
    )
    plot_clears: tuple[tuple[float, float, float], ...] = tuple(
        (float(p.x), float(p.y), float(p.radius_hu) + 64.0) for p in state.build_plots
    )
    all_circle_clears = base_clears + res_clears + plot_clears

    def _hits_gameplay_or_structure(px: float, py: float) -> bool:
        for cx, cy, rad in all_circle_clears:
            if (px - cx) ** 2 + (py - cy) ** 2 < rad * rad:
                return True
        for struct in state.structures:
            if point_inside_structure_footprint(struct, px, py, margin_hu=STRUCTURE_KEEP_CLEAR_MARGIN_HU):
                return True
        for route in state.routes:
            if len(route.points) < 2:
                continue
            r_clear = float(route.width_hu) * 0.45 + 64.0
            if _point_to_polyline_dist_sq(px, py, route.points) < r_clear * r_clear:
                return True
        return False

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    water_level = _water_level_for_state(state)

    for zone in additives:
        if len(kept) >= max_total_props:
            break
        area = polygon_area_hu2(zone.points)
        if area < 1000.0:
            continue
        base_rate = _ZONE_RATES_PER_1E6.get(zone.kind.value, 4.0)
        density = float(np.clip(zone.density, PROP_ZONE_DENSITY_RANGE[0], PROP_ZONE_DENSITY_RANGE[1]))
        target_count = min(
            MAX_ZONE_GENERATED_PROPS_PER_ZONE,
            max_total_props - len(kept),
            max(1, int(round((area / 1e6) * base_rate * density))),
        )
        if target_count <= 0:
            continue

        min_x = max(-half_w, min(float(p.x) for p in zone.points))
        max_x = min(half_w, max(float(p.x) for p in zone.points))
        min_y = max(-half_h, min(float(p.y) for p in zone.points))
        max_y = min(half_h, max(float(p.y) for p in zone.points))
        if max_x <= min_x or max_y <= min_y:
            continue

        if zone.mix:
            valid_mix = [item for item in zone.mix if float(item.weight) > 0.0]
            if valid_mix:
                mix_entries: list[tuple[str, str | None]] = [(item.kind_id, item.model_path) for item in valid_mix]
                mix_probs = np.asarray([float(item.weight) for item in valid_mix], dtype=np.float64)
            else:
                mix = _ZONE_KIND_MIX[zone.kind.value]
                mix_entries = [(k, None) for k, _ in mix]
                mix_probs = np.asarray([w for _, w in mix], dtype=np.float64)
        else:
            mix = _ZONE_KIND_MIX[zone.kind.value]
            mix_entries = [(k, None) for k, _ in mix]
            mix_probs = np.asarray([w for _, w in mix], dtype=np.float64)
        mix_probs /= mix_probs.sum()

        rng = _zone_rng(state.seed, zone)
        # Generate candidate batch inside bounding box & filter via vectorized polygon test.
        bbox_area = max((max_x - min_x) * (max_y - min_y), 1.0)
        fill_ratio = max(0.08, min(1.0, area / bbox_area))
        cand_count = min(18000, max(64, int(math.ceil(target_count * 4.5 / fill_ratio))))
        c_xs = rng.uniform(min_x, max_x, size=cand_count)
        c_ys = rng.uniform(min_y, max_y, size=cand_count)
        inside_mask = points_in_polygon(c_xs, c_ys, zone.points)
        in_xs = c_xs[inside_mask]
        in_ys = c_ys[inside_mask]
        if in_xs.size == 0:
            continue

        kind_choices = rng.choice(len(mix_entries), size=in_xs.size, p=mix_probs)
        variants = rng.integers(0, 1 << 16, size=in_xs.size)
        yaws = rng.uniform(0.0, 360.0, size=in_xs.size)

        added_here = 0
        for i in range(in_xs.size):
            if added_here >= target_count or len(kept) >= max_total_props:
                break
            px = float(in_xs[i])
            py = float(in_ys[i])
            kind_id, chosen_model = mix_entries[int(kind_choices[i])]
            if _is_excluded(px, py, kind_id):
                continue
            if _hits_gameplay_or_structure(px, py):
                continue
            footprint = _KIND_FOOTPRINT_HU.get(kind_id, 120.0)
            edge_margin = max(320.0, footprint + 128.0)
            if abs(px) > half_w - edge_margin or abs(py) > half_h - edge_margin:
                continue
            z = float(field.sample_world(px, py))
            if water_level is not None:
                if kind_id in _TREE_OR_BUSH_KINDS and z < water_level + 28.0:
                    continue
                if kind_id in _ROCK_KINDS and z < water_level - 28.0:
                    continue
            slope_deg = _sample_slope_deg(field, px, py)
            if slope_deg > _KIND_MAX_SLOPE_DEG.get(kind_id, 35.0):
                continue
            if not _is_free(px, py, footprint, kind_id):
                continue
            var = int(variants[i])
            yaw = float(yaws[i]) % 360.0
            pid = _zone_placement_id(zone.zone_id, kind_id, var, px, py, yaw)
            kept.append(
                PropPlacement(
                    kind_id=kind_id,
                    variant=var,
                    x=px,
                    y=py,
                    yaw_degrees=yaw,
                    zone=f"prop_zone:{zone.kind.value}",
                    z_offset_hu=0.0,
                    placement_id=pid,
                    model_path=chosen_model,
                )
            )
            _claim(px, py, footprint, kind_id)
            added_here += 1

    return tuple(kept[:max_total_props])


__all__ = [
    "DEFAULT_PROP_ZONE_DENSITY",
    "FoliageEraseStroke",
    "MAX_ZONE_GENERATED_PROPS_PER_ZONE",
    "PROP_ZONE_DENSITY_RANGE",
    "PropMixEntry",
    "PropZone",
    "PropZoneKind",
    "apply_prop_zones_and_erases",
    "collect_excluded_manual_prop_ids",
    "collect_excluded_override_source_ids",
    "filter_prop_placements_by_exclusions",
    "mirror_foliage_erase_strokes",
    "mirror_prop_zone",
    "point_in_erase_strokes",
    "point_in_exclusion_zones",
    "point_in_polygon",
    "points_in_polygon",
    "polygon_area_hu2",
]
