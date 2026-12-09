"""Pure-core symmetry measurement and repair for ``ProjectState.map_zones``.

Supports all 13 :class:`MapZoneKind` types (world clips, Empires brush entities,
and bot navigation zones), closed arbitrary polygons, axis-centered self-symmetric
zones, single-axis/point involutions (``POINT_180``, ``MIRROR_X``, ``MIRROR_Y``),
``QUAD_XY`` (via sequential ``MIRROR_X`` + ``MIRROR_Y`` passes), one-sided mirror
strategies (``MIRROR_BE_TO_NF`` / ``MIRROR_NF_TO_BE``), and automatic ``BE <-> NF``
team swapping when the symmetry involution maps BE's half onto NF's half.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

from ..layout import Base, Faction, Point2D
from ..map_zones import (
    MapZone,
    MapZoneKind,
    signed_area_2d,
    swap_zone_team,
)
from .geometry import (
    _dist,
    _mode_swaps_factions,
    _next_id,
    axis_distance,
    clamp_symmetric,
    transform_point,
)
from .matching import _match_points_involution, _side_sign
from .types import SymmetryMode, SymmetryStrategy, _SYMMETRY_TOL_HU

_MIN_ZONE_CENTROID_SEP_HU = 0.0
_MIN_ZONE_AREA_HU2 = 1.0
_PERIMETER_SAMPLES = 24


@dataclass(frozen=True)
class MapZoneSymmetryMetrics:
    """Symmetry measurement results for ``ProjectState.map_zones``."""

    max_error_hu: float = 0.0
    unmatched: int = 0
    attribute_mismatches: int = 0


@dataclass(frozen=True)
class MapZoneSymmetryRepair:
    """Repair outcome for ``ProjectState.map_zones``."""

    zones: tuple[MapZone, ...]
    balanced: int = 0
    snapped_axis: int = 0
    mirrored: int = 0


def _poly_area_abs(points: Sequence[Point2D]) -> float:
    return abs(signed_area_2d([(float(p.x), float(p.y)) for p in points]))


def zone_centroid(points: Sequence[Point2D]) -> Point2D:
    """Return the arithmetic centroid of a polygon's vertices."""

    if not points:
        return Point2D(0.0, 0.0)
    inv = 1.0 / float(len(points))
    return Point2D(
        sum(float(p.x) for p in points) * inv,
        sum(float(p.y) for p in points) * inv,
    )


def mirror_zone_team_for_mode(
    zone: MapZone,
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> str:
    """Return the expected partner team string (``ALL`` / ``BE`` / ``NF``) under *mode*."""

    if not zone.spec.supports_team or zone.team == "ALL":
        return zone.team
    if _mode_swaps_factions(mode, be_base, nf_base):
        return swap_zone_team(zone.team)
    return zone.team


def _sample_closed_polygon(points: Sequence[Point2D], count: int = _PERIMETER_SAMPLES) -> tuple[Point2D, ...]:
    """Uniformly sample *count* points along a closed polygon perimeter."""

    n = len(points)
    if n == 0:
        return ()
    if n == 1:
        return (points[0],) * count
    seg_lens: list[float] = []
    total = 0.0
    for i in range(n):
        d = _dist(points[i], points[(i + 1) % n])
        seg_lens.append(d)
        total += d
    if total <= 1e-6:
        return (points[0],) * count
    out: list[Point2D] = []
    step = total / float(count)
    seg_idx = 0
    acc = 0.0
    for s in range(count):
        target = s * step
        while seg_idx < n - 1 and acc + seg_lens[seg_idx] < target - 1e-9:
            acc += seg_lens[seg_idx]
            seg_idx += 1
        slen = seg_lens[seg_idx]
        t = 0.0 if slen <= 1e-9 else max(0.0, min(1.0, (target - acc) / slen))
        p0 = points[seg_idx]
        p1 = points[(seg_idx + 1) % n]
        out.append(Point2D(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t))
    return tuple(out)


def _best_polygon_alignment(
    poly_a: tuple[Point2D, ...],
    transformed_b: tuple[Point2D, ...],
) -> tuple[float, tuple[Point2D, ...] | None]:
    """Align *transformed_b* to *poly_a* across all cyclic shifts and both winding directions.

    Returns ``(max_vertex_error_hu, aligned_transformed_b)`` when vertex counts match, or
    ``(perimeter_hausdorff_hu, None)`` when vertex counts differ.
    """

    na = len(poly_a)
    nb = len(transformed_b)
    if na == nb and na >= 3:
        best_max = float("inf")
        best_sq = float("inf")
        best_seq: tuple[Point2D, ...] | None = None
        for seq in (transformed_b, tuple(reversed(transformed_b))):
            for shift in range(na):
                cur_max = 0.0
                cur_sq = 0.0
                for k in range(na):
                    d = _dist(poly_a[k], seq[(k + shift) % na])
                    if d > cur_max:
                        cur_max = d
                    cur_sq += d * d
                if cur_max < best_max - 1e-9 or (abs(cur_max - best_max) <= 1e-9 and cur_sq < best_sq):
                    best_max = cur_max
                    best_sq = cur_sq
                    best_seq = tuple(seq[(k + shift) % na] for k in range(na))
        return best_max, best_seq

    # Different vertex counts: measure symmetric perimeter Hausdorff distance
    sa = _sample_closed_polygon(poly_a)
    sb = _sample_closed_polygon(transformed_b)
    if not sa or not sb:
        return 0.0, None
    h_ab = max(min(_dist(pa, pb) for pb in sb) for pa in sa)
    h_ba = max(min(_dist(pb, pa) for pa in sa) for pb in sb)
    # Include a small floor so differing vertex counts are always detected as non-identical
    return max(h_ab, h_ba, 1.0), None


def _best_self_symmetric_involution(
    pts: tuple[Point2D, ...],
    mode: SymmetryMode,
    *,
    half_w: float,
    half_h: float,
) -> tuple[float, tuple[Point2D, ...] | None]:
    """Find the best non-degenerate vertex-index involution making *pts* self-symmetric under *mode*."""

    n = len(pts)
    if n < 3:
        return 0.0, None
    t_pts = tuple(transform_point(p, mode) for p in pts)
    candidates: list[tuple[int, ...]] = []
    # Orientation-reversing involutions (ideal for MIRROR_X / MIRROR_Y)
    for shift in range(n):
        candidates.append(tuple((shift - k) % n for k in range(n)))
    # Orientation-preserving involutions (ideal for POINT_180 on even polygons)
    candidates.append(tuple(range(n)))
    if n % 2 == 0:
        half = n // 2
        candidates.append(tuple((k + half) % n for k in range(n)))

    best_err = float("inf")
    best_sq = float("inf")
    best_poly: tuple[Point2D, ...] | None = None
    for perm in candidates:
        avg = tuple(
            clamp_symmetric(
                Point2D(0.5 * (pts[k].x + t_pts[perm[k]].x), 0.5 * (pts[k].y + t_pts[perm[k]].y)),
                half_w,
                half_h,
            )
            for k in range(n)
        )
        if _poly_area_abs(avg) < _MIN_ZONE_AREA_HU2:
            continue
        cur_max = 0.0
        cur_sq = 0.0
        for k in range(n):
            d = _dist(pts[k], avg[k])
            if d > cur_max:
                cur_max = d
            cur_sq += d * d
        if cur_max < best_err - 1e-9 or (abs(cur_max - best_err) <= 1e-9 and cur_sq < best_sq):
            best_err = cur_max
            best_sq = cur_sq
            best_poly = avg

    if best_poly is None:
        return float("inf"), None
    return best_err, best_poly


def _opt_float_diff(a: float | None, b: float | None) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return 1.0
    return abs(float(a) - float(b))


def _avg_opt_float(a: float | None, b: float | None) -> float | None:
    if a is not None and b is not None:
        return 0.5 * (float(a) + float(b))
    return float(a) if a is not None else (float(b) if b is not None else None)


def _zone_pair_attrs_match(za: MapZone, zb: MapZone, expected_team_b: str) -> bool:
    if zb.team != expected_team_b:
        return False
    if _opt_float_diff(za.z_min_hu, zb.z_min_hu) > _SYMMETRY_TOL_HU:
        return False
    if _opt_float_diff(za.z_max_hu, zb.z_max_hu) > _SYMMETRY_TOL_HU:
        return False
    if za.kind is MapZoneKind.TRIGGER_HURT and int(za.damage) != int(zb.damage):
        return False
    if za.kind in (MapZoneKind.NAV_AVOID, MapZoneKind.NAV_PREFER) and za.nav_tags != zb.nav_tags:
        return False
    return True


def _resolve_pair_teams(
    za: MapZone,
    zb: MapZone,
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> tuple[str, str]:
    """Return canonical ``(team_a, team_b)`` for a matched zone pair under *mode*."""

    if not za.spec.supports_team or (za.team == "ALL" and zb.team == "ALL"):
        return za.team, zb.team
    if not _mode_swaps_factions(mode, be_base, nf_base):
        return za.team, za.team
    # Mode swaps halves: ensure opposite teams (BE <-> NF)
    if za.team in ("BE", "NF") and zb.team == swap_zone_team(za.team):
        return za.team, zb.team
    # Repair accidental same-team pair (e.g. both marked BE) using base proximity when available
    if be_base is not None and nf_base is not None:
        ca = zone_centroid(za.points)
        cb = zone_centroid(zb.points)
        p_be = Point2D(be_base.x, be_base.y)
        p_nf = Point2D(nf_base.x, nf_base.y)
        cost_a_be = _dist(ca, p_be) + _dist(cb, p_nf)
        cost_b_be = _dist(cb, p_be) + _dist(ca, p_nf)
        return ("BE", "NF") if cost_a_be <= cost_b_be else ("NF", "BE")
    return za.team, swap_zone_team(za.team)


def _zone_buckets(
    zones: Sequence[MapZone],
    swaps_factions: bool,
) -> list[tuple[bool, list[MapZone]]]:
    """Split zones deterministically into ``(allow_axis_self, group_zones)`` matching buckets."""

    grouped: dict[tuple[MapZoneKind, str], tuple[bool, list[MapZone]]] = {}
    for z in sorted(zones, key=lambda item: item.zone_id):
        if not z.spec.supports_team or z.team == "ALL":
            key = (z.kind, "ALL")
            allow_axis = True
        elif swaps_factions:
            key = (z.kind, "TEAM")
            allow_axis = False
        else:
            key = (z.kind, z.team)
            allow_axis = True
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = (allow_axis, [z])
        else:
            bucket[1].append(z)
    return list(grouped.values())


def _team_pair_penalty_fn(
    group: Sequence[MapZone],
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> Callable[[int, int], float] | None:
    if not group or not group[0].spec.supports_team:
        return None
    if not _mode_swaps_factions(mode, be_base, nf_base):
        return None

    def _pen(i: int, j: int) -> float:
        ti, tj = group[i].team, group[j].team
        if ti in ("BE", "NF") and tj == swap_zone_team(ti):
            return 0.0
        return 8.0

    return _pen


def measure_map_zones_symmetry(
    zones: Sequence[MapZone],
    mode: SymmetryMode,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    axis_tol: float,
    pair_tol: float,
    half_w: float,
    half_h: float,
) -> MapZoneSymmetryMetrics:
    """Measure geometric and team/attribute symmetry for procedural ``map_zones``."""

    if not zones:
        return MapZoneSymmetryMetrics()

    swaps_factions = _mode_swaps_factions(mode, be_base, nf_base)
    max_err = 0.0
    unmatched = 0
    attr_mismatches = 0

    for allow_axis, group in _zone_buckets(zones, swaps_factions):
        centroids = [zone_centroid(z.points) for z in group]
        match = _match_points_involution(
            [z.zone_id for z in group],
            centroids,
            mode,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            min_pair_sep=_MIN_ZONE_CENTROID_SEP_HU,
            allow_axis=allow_axis,
            topo_penalty_fn=_team_pair_penalty_fn(group, mode, be_base, nf_base),
        )
        for i, j in match.pairs:
            za, zb = group[i], group[j]
            tb = tuple(transform_point(p, mode) for p in zb.points)
            poly_err, aligned_tb = _best_polygon_alignment(za.points, tb)
            max_err = max(max_err, 0.5 * poly_err if aligned_tb is not None else poly_err)
            expected_team_b = mirror_zone_team_for_mode(za, mode, be_base, nf_base)
            if not _zone_pair_attrs_match(za, zb, expected_team_b):
                attr_mismatches += 1
        for i in match.axis_indices:
            z = group[i]
            self_err, sym_poly = _best_self_symmetric_involution(z.points, mode, half_w=half_w, half_h=half_h)
            if sym_poly is not None:
                max_err = max(max_err, self_err)
            else:
                max_err = max(max_err, max(axis_distance(zone_centroid(z.points), mode), 1.0))
                unmatched += 1
        unmatched += len(match.unmatched_indices)

    return MapZoneSymmetryMetrics(
        max_error_hu=max_err,
        unmatched=unmatched,
        attribute_mismatches=attr_mismatches,
    )


def _balance_zone_pair(
    za: MapZone,
    zb: MapZone,
    mode: SymmetryMode,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    half_w: float,
    half_h: float,
    track_shift: Callable[[Point2D, Point2D], None],
) -> tuple[MapZone, MapZone, bool]:
    tb = tuple(transform_point(p, mode) for p in zb.points)
    _err, aligned_tb = _best_polygon_alignment(za.points, tb)
    if aligned_tb is not None:
        avg_a = tuple(
            clamp_symmetric(
                Point2D(0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y)),
                half_w,
                half_h,
            )
            for pa, pb in zip(za.points, aligned_tb)
        )
        if _poly_area_abs(avg_a) < _MIN_ZONE_AREA_HU2:
            avg_a = tuple(clamp_symmetric(p, half_w, half_h) for p in za.points)
    else:
        avg_a = tuple(clamp_symmetric(p, half_w, half_h) for p in za.points)
    avg_b = tuple(clamp_symmetric(transform_point(p, mode), half_w, half_h) for p in avg_a)

    team_a, team_b = _resolve_pair_teams(za, zb, mode, be_base, nf_base)
    z_min = _avg_opt_float(za.z_min_hu, zb.z_min_hu)
    z_max = _avg_opt_float(za.z_max_hu, zb.z_max_hu)
    if z_min is not None and z_max is not None and z_max <= z_min:
        z_max = z_min + 32.0
    damage = int(round(0.5 * (int(za.damage) + int(zb.damage)))) if za.kind is MapZoneKind.TRIGGER_HURT else za.damage
    nav_tags = za.nav_tags if za.nav_tags else zb.nav_tags

    new_a = replace(za, points=avg_a, team=team_a, z_min_hu=z_min, z_max_hu=z_max, damage=damage, nav_tags=nav_tags)
    new_b = replace(zb, points=avg_b, team=team_b, z_min_hu=z_min, z_max_hu=z_max, damage=damage, nav_tags=nav_tags)

    changed = (new_a != za) or (new_b != zb)
    if changed:
        track_shift(zone_centroid(za.points), zone_centroid(avg_a))
        track_shift(zone_centroid(zb.points), zone_centroid(avg_b))
    return new_a, new_b, changed


def _mirror_single_zone(
    zone: MapZone,
    mode: SymmetryMode,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    half_w: float,
    half_h: float,
    used_ids: set[str],
) -> tuple[MapZone, MapZone]:
    src_pts = tuple(clamp_symmetric(p, half_w, half_h) for p in zone.points)
    mir_pts = tuple(clamp_symmetric(transform_point(p, mode), half_w, half_h) for p in src_pts)
    new_src = replace(zone, points=src_pts)
    mir_team = mirror_zone_team_for_mode(zone, mode, be_base, nf_base)
    mir_id = _next_id("mzone-sym", used_ids)
    new_mir = replace(zone, zone_id=mir_id, points=mir_pts, team=mir_team)
    return new_src, new_mir


def repair_map_zones_symmetry(
    zones: Sequence[MapZone],
    mode: SymmetryMode,
    strategy: SymmetryStrategy,
    *,
    be_base: Base | None,
    nf_base: Base | None,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction,
    axis_tol: float,
    pair_tol: float,
    half_w: float,
    half_h: float,
    track_shift: Callable[[Point2D, Point2D], None],
) -> MapZoneSymmetryRepair:
    """Repair symmetry for ``ProjectState.map_zones`` under a single involution *mode*."""

    if not zones:
        return MapZoneSymmetryRepair(zones=())

    swaps_factions = _mode_swaps_factions(mode, be_base, nf_base)
    used_ids: set[str] = {z.zone_id for z in zones}
    out: list[MapZone] = []
    balanced = 0
    snapped_axis = 0
    mirrored = 0

    is_mirror_one = strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE)

    if is_mirror_one:
        for z in sorted(zones, key=lambda item: item.zone_id):
            c = zone_centroid(z.points)
            allow_axis = (not z.spec.supports_team) or (z.team == "ALL") or (not swaps_factions)
            side = _side_sign(c, mode, source_base, target_base, source_faction, axis_tol if allow_axis else -1.0)
            if side == 0 and allow_axis:
                err, sym_poly = _best_self_symmetric_involution(z.points, mode, half_w=half_w, half_h=half_h)
                if sym_poly is not None:
                    new_z = replace(z, points=sym_poly)
                    if err > _SYMMETRY_TOL_HU:
                        snapped_axis += 1
                        track_shift(c, zone_centroid(sym_poly))
                    out.append(new_z)
                    continue
                # Odd/degenerate self-polygon on axis: mirror cleanly onto both sides
                side = 1
            if side > 0:
                src_z, mir_z = _mirror_single_zone(
                    z, mode, be_base=be_base, nf_base=nf_base,
                    half_w=half_w, half_h=half_h, used_ids=used_ids,
                )
                out.append(src_z)
                out.append(mir_z)
                mirrored += 1
        out.sort(key=lambda item: item.zone_id)
        return MapZoneSymmetryRepair(
            zones=tuple(out),
            balanced=balanced,
            snapped_axis=snapped_axis,
            mirrored=mirrored,
        )

    # BALANCE_BOTH: pair symmetric zones, self-symmetrize axis zones, mirror unmatched one-sided zones
    for allow_axis, group in _zone_buckets(zones, swaps_factions):
        centroids = [zone_centroid(z.points) for z in group]
        match = _match_points_involution(
            [z.zone_id for z in group],
            centroids,
            mode,
            axis_tol=axis_tol,
            pair_tol=pair_tol,
            min_pair_sep=_MIN_ZONE_CENTROID_SEP_HU,
            allow_axis=allow_axis,
            topo_penalty_fn=_team_pair_penalty_fn(group, mode, be_base, nf_base),
        )
        for i, j in match.pairs:
            new_a, new_b, did_change = _balance_zone_pair(
                group[i], group[j], mode,
                be_base=be_base, nf_base=nf_base,
                half_w=half_w, half_h=half_h, track_shift=track_shift,
            )
            if did_change:
                balanced += 2
            out.append(new_a)
            out.append(new_b)
        for i in match.axis_indices:
            z = group[i]
            err, sym_poly = _best_self_symmetric_involution(z.points, mode, half_w=half_w, half_h=half_h)
            if sym_poly is not None:
                new_z = replace(z, points=sym_poly)
                if err > _SYMMETRY_TOL_HU:
                    snapped_axis += 1
                    track_shift(zone_centroid(z.points), zone_centroid(sym_poly))
                out.append(new_z)
            else:
                src_z, mir_z = _mirror_single_zone(
                    z, mode, be_base=be_base, nf_base=nf_base,
                    half_w=half_w, half_h=half_h, used_ids=used_ids,
                )
                out.append(src_z)
                out.append(mir_z)
                mirrored += 1
        for i in match.unmatched_indices:
            z = group[i]
            src_z, mir_z = _mirror_single_zone(
                z, mode, be_base=be_base, nf_base=nf_base,
                half_w=half_w, half_h=half_h, used_ids=used_ids,
            )
            out.append(src_z)
            out.append(mir_z)
            mirrored += 1

    out.sort(key=lambda item: item.zone_id)
    return MapZoneSymmetryRepair(
        zones=tuple(out),
        balanced=balanced,
        snapped_axis=snapped_axis,
        mirrored=mirrored,
    )


__all__ = [
    "MapZoneSymmetryMetrics",
    "MapZoneSymmetryRepair",
    "measure_map_zones_symmetry",
    "mirror_zone_team_for_mode",
    "repair_map_zones_symmetry",
    "zone_centroid",
]
