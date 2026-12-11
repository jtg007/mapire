"""Deterministic Rush-Timing and Gameplay-Balance Analysis (BE vs. NF).

Pure domain logic (zero Qt, zero Source Engine I/O).  Evaluates directed travel
times over the explicit ``LayoutGraph``—and, when a committed ``TerrainResult``
is available, along the true 3D heightfield & water profile—for the three core
Empires unit archetypes:

- **Jeep** (fast scout / early refinery rush)
- **Heavy Tank** (armored push / slope-sensitive)
- **Infantry** (on-foot sprint, steeper slope limit, can swim across water)

Computes BE vs. NF arrival times, asymmetry deltas, natural-expansion pair
parity, base-to-base assault timings, and structured balance warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import heapq
import math
from typing import Mapping

from ..layout import Faction, Point2D
from ..playtest_sim import (
    INFANTRY_MAX_SLOPE_DEG,
    INFANTRY_SPRINT_SPEED_HU_S,
    INFANTRY_SWIM_SPEED_HU_S,
)
from ..playtest_vehicles import get_vehicle_spec
from ..project_state import ProjectState
from ..prop_zones import PropZone, PropZoneKind, point_in_polygon
from ..structure_collision import StructureCollisionIndex
from ..terrain.heightfield import HeightField
from ..terrain.results import TerrainResult
from ..terrain_settings import WalkabilityBrushStroke, WalkabilityMode
from ..validation import ensure_valid
from .graph import GraphEdge, GraphNode, GraphNodeKind, LayoutGraph, build_layout_graph

SAMPLE_STEP_HU: float = 64.0
CONTESTED_RELATIVE_BAND: float = 0.25


class RushUnitClass(str, Enum):
    """Canonical Empires unit archetypes evaluated for rush timing."""

    JEEP = "jeep"
    HEAVY_TANK = "heavy_tank"
    INFANTRY = "infantry"


RUSH_UNIT_ORDER: tuple[RushUnitClass, ...] = (
    RushUnitClass.JEEP,
    RushUnitClass.HEAVY_TANK,
    RushUnitClass.INFANTRY,
)


@dataclass(frozen=True)
class RushUnitProfile:
    """Deterministic movement & terrain-penalty parameters for one unit class."""

    unit: RushUnitClass
    label: str
    cruise_speed_hu_s: float
    full_speed_slope_deg: float
    slow_slope_deg: float
    max_slope_deg: float
    max_ford_depth_hu: float | None  # None -> can swim across any depth
    swim_speed_hu_s: float | None
    contested_warn_delta_s: float
    contested_error_delta_s: float
    mirror_warn_delta_s: float


def _build_unit_profiles() -> dict[RushUnitClass, RushUnitProfile]:
    jeep = get_vehicle_spec("be_jeep")
    heavy = get_vehicle_spec("be_heavy")
    return {
        RushUnitClass.JEEP: RushUnitProfile(
            unit=RushUnitClass.JEEP,
            label="Jeep",
            cruise_speed_hu_s=round(0.85 * float(jeep.max_fwd_speed_hu_s), 2),
            full_speed_slope_deg=float(jeep.full_speed_slope_deg),
            slow_slope_deg=float(jeep.slow_slope_deg),
            max_slope_deg=float(jeep.stall_slope_deg),
            max_ford_depth_hu=float(jeep.max_ford_depth_hu),
            swim_speed_hu_s=None,
            contested_warn_delta_s=2.0,
            contested_error_delta_s=5.0,
            mirror_warn_delta_s=2.5,
        ),
        RushUnitClass.HEAVY_TANK: RushUnitProfile(
            unit=RushUnitClass.HEAVY_TANK,
            label="Heavy Tank",
            cruise_speed_hu_s=round(0.92 * float(heavy.max_fwd_speed_hu_s), 2),
            full_speed_slope_deg=float(heavy.full_speed_slope_deg),
            slow_slope_deg=float(heavy.slow_slope_deg),
            max_slope_deg=float(heavy.stall_slope_deg),
            max_ford_depth_hu=float(heavy.max_ford_depth_hu),
            swim_speed_hu_s=None,
            contested_warn_delta_s=4.0,
            contested_error_delta_s=9.0,
            mirror_warn_delta_s=5.0,
        ),
        RushUnitClass.INFANTRY: RushUnitProfile(
            unit=RushUnitClass.INFANTRY,
            label="Infantry",
            cruise_speed_hu_s=float(INFANTRY_SPRINT_SPEED_HU_S),
            full_speed_slope_deg=25.0,
            slow_slope_deg=38.0,
            max_slope_deg=float(INFANTRY_MAX_SLOPE_DEG),
            max_ford_depth_hu=None,
            swim_speed_hu_s=float(INFANTRY_SWIM_SPEED_HU_S),
            contested_warn_delta_s=5.0,
            contested_error_delta_s=12.0,
            mirror_warn_delta_s=6.0,
        ),
    }


RUSH_UNIT_PROFILES: Mapping[RushUnitClass, RushUnitProfile] = _build_unit_profiles()


@dataclass(frozen=True)
class RushUnitTiming:
    """BE vs. NF arrival timing for one unit class at one target."""

    unit: RushUnitClass
    be_time_s: float | None
    nf_time_s: float | None
    be_distance_hu: float | None
    nf_distance_hu: float | None
    delta_s: float | None  # be_time_s - nf_time_s (negative => BE arrives first)
    abs_delta_s: float | None
    relative_delta: float | None
    advantage: str  # "balanced" | "BE" | "NF" | "unreachable"
    be_max_slope_deg: float | None = None
    nf_max_slope_deg: float | None = None


@dataclass(frozen=True)
class RushTargetTiming:
    """Complete unit timing breakdown for one resource, midpoint, or assault target."""

    target_kind: str  # "resource" | "midpoint" | "enemy_base"
    target_id: str
    label: str
    x: float
    y: float
    role: str  # "contested" | "be_natural" | "nf_natural" | "assault" | "unreachable"
    timings: tuple[RushUnitTiming, ...]

    def timing_for(self, unit: RushUnitClass) -> RushUnitTiming:
        for item in self.timings:
            if item.unit is unit:
                return item
        raise KeyError(unit)


@dataclass(frozen=True)
class RushBalanceWarning:
    """One deterministic rush-timing balance issue."""

    code: str
    severity: str  # "warning" | "error"
    target_id: str
    unit: RushUnitClass | None
    delta_s: float | None
    message: str


@dataclass(frozen=True)
class RushTimingResult:
    """Immutable rush-timing and balance evaluation for a map state."""

    terrain_aware: bool
    targets: tuple[RushTargetTiming, ...]
    base_to_base: tuple[RushUnitTiming, ...]
    warnings: tuple[RushBalanceWarning, ...]
    max_contested_delta_s: float
    balance_grade: str  # "Balanced" | "Minor Bias" | "Imbalanced" | "Incomplete"

    def target_by_id(self, target_id: str) -> RushTargetTiming | None:
        for target in self.targets:
            if target.target_id == target_id:
                return target
        return None


def _node_coordinates(state: ProjectState) -> dict[GraphNode, Point2D]:
    coords: dict[GraphNode, Point2D] = {}
    if state.be_base is not None:
        coords[GraphNode(GraphNodeKind.BASE, Faction.BE.value)] = Point2D(state.be_base.x, state.be_base.y)
    if state.nf_base is not None:
        coords[GraphNode(GraphNodeKind.BASE, Faction.NF.value)] = Point2D(state.nf_base.x, state.nf_base.y)
    for res in state.resources:
        coords[GraphNode(GraphNodeKind.RESOURCE, res.resource_id)] = Point2D(res.x, res.y)
    for junc in state.junctions:
        coords[GraphNode(GraphNodeKind.JUNCTION, junc.junction_id)] = Point2D(junc.x, junc.y)
    for route in state.routes:
        for idx, pt in enumerate(route.points):
            coords[GraphNode(GraphNodeKind.ROUTE_POINT, f"{route.route_id}:{idx}")] = pt
    return coords


def _sample_clamped_height(field: HeightField, x: float, y: float) -> float:
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    cx = max(-half_w, min(half_w, float(x)))
    cy = max(-half_h, min(half_h, float(y)))
    return float(field.sample_world(cx, cy))


def _unit_collision_dimensions(unit: RushUnitClass) -> tuple[float, float]:
    if unit is RushUnitClass.HEAVY_TANK:
        return (88.0, 112.0)
    if unit is RushUnitClass.JEEP:
        return (48.0, 76.0)
    return (20.0, 72.0)


def _point_blocked_by_brush(
    x: float,
    y: float,
    block_strokes: tuple[WalkabilityBrushStroke, ...],
    rock_zones: tuple[PropZone, ...],
) -> bool:
    for stroke in block_strokes:
        r_sq = float(stroke.radius_hu) ** 2
        pts = stroke.points
        if len(pts) == 1:
            if (x - pts[0].x) ** 2 + (y - pts[0].y) ** 2 <= r_sq:
                return True
        else:
            for a, b in zip(pts, pts[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                lsq = dx * dx + dy * dy
                if lsq <= 1e-9:
                    d_sq = (x - a.x) ** 2 + (y - a.y) ** 2
                else:
                    t = max(0.0, min(1.0, ((x - a.x) * dx + (y - a.y) * dy) / lsq))
                    px, py = a.x + t * dx, a.y + t * dy
                    d_sq = (x - px) ** 2 + (y - py) ** 2
                if d_sq <= r_sq:
                    return True
    for zone in rock_zones:
        if len(zone.points) >= 3 and point_in_polygon(x, y, zone.points):
            return True
    return False


def _segment_travel_metrics(
    start: Point2D,
    end: Point2D,
    profile: RushUnitProfile,
    field: HeightField | None,
    water_level_hu: float | None,
    *,
    struct_index: StructureCollisionIndex | None = None,
    block_strokes: tuple[WalkabilityBrushStroke, ...] = (),
    rock_zones: tuple[PropZone, ...] = (),
) -> tuple[float, float, float] | None:
    """Return directed ``(time_s, distance_hu, max_slope_deg)`` or ``None`` if terrain/structures block unit."""

    horiz = math.hypot(end.x - start.x, end.y - start.y)
    if horiz <= 1e-6:
        return (0.0, 0.0, 0.0)
    if field is None:
        return (horiz / profile.cruise_speed_hu_s, horiz, 0.0)

    steps = max(2, int(math.ceil(horiz / SAMPLE_STEP_HU)))
    ds = horiz / steps
    total_time = 0.0
    total_dist = 0.0
    max_slope = 0.0
    unit_radius, unit_height = _unit_collision_dimensions(profile.unit)
    has_struct = struct_index is not None and not struct_index.empty

    prev_raw = _sample_clamped_height(field, start.x, start.y)
    prev_z = struct_index.sample_surface_z(start.x, start.y, prev_raw)[0] if has_struct else prev_raw
    for idx in range(1, steps + 1):
        t = idx / steps
        nx = start.x + (end.x - start.x) * t
        ny = start.y + (end.y - start.y) * t
        raw_z = _sample_clamped_height(field, nx, ny)
        if has_struct:
            curr_z, on_struct = struct_index.sample_surface_z(nx, ny, raw_z)
            if struct_index.blocks_route_point(nx, ny, curr_z, unit_radius, unit_height_hu=unit_height):
                return None
        else:
            curr_z = raw_z
            on_struct = False
        if not on_struct and (block_strokes or rock_zones):
            if _point_blocked_by_brush(nx, ny, block_strokes, rock_zones):
                return None
        dz = curr_z - prev_z
        prev_z = curr_z

        slope_signed = math.degrees(math.atan2(dz, ds))
        abs_slope = abs(slope_signed)
        if abs_slope > max_slope:
            max_slope = abs_slope
        if abs_slope > profile.max_slope_deg:
            return None

        # Directional speed factor: uphill slows vehicles significantly more than downhill.
        speed = profile.cruise_speed_hu_s
        if slope_signed > profile.full_speed_slope_deg:
            if slope_signed <= profile.slow_slope_deg:
                frac = (slope_signed - profile.full_speed_slope_deg) / max(
                    1.0, profile.slow_slope_deg - profile.full_speed_slope_deg
                )
                speed *= 1.0 - 0.55 * frac
            else:
                frac = (slope_signed - profile.slow_slope_deg) / max(
                    1.0, profile.max_slope_deg - profile.slow_slope_deg
                )
                speed *= max(0.20, 0.45 - 0.25 * frac)
        elif slope_signed < -profile.full_speed_slope_deg:
            # Mild downhill slight boost; very steep descent requires braking.
            if abs_slope > profile.slow_slope_deg:
                speed *= 0.85
            else:
                speed *= 1.06

        if water_level_hu is not None:
            mid_z = curr_z - 0.5 * dz
            depth = float(water_level_hu) - mid_z
            if depth > 4.0:
                if profile.max_ford_depth_hu is not None:
                    if depth > profile.max_ford_depth_hu:
                        return None
                    if depth > 0.45 * profile.max_ford_depth_hu:
                        speed *= 0.58
                elif profile.swim_speed_hu_s is not None and depth > 40.0:
                    speed = min(speed, profile.swim_speed_hu_s)

        arc = math.hypot(ds, dz)
        total_dist += arc
        total_time += arc / max(speed, 1.0)

    return (total_time, total_dist, max_slope)


def _directed_dijkstra(
    graph: LayoutGraph,
    source: GraphNode,
    coords: Mapping[GraphNode, Point2D],
    profile: RushUnitProfile,
    field: HeightField | None,
    water_level_hu: float | None,
    *,
    struct_index: StructureCollisionIndex | None = None,
    block_strokes: tuple[WalkabilityBrushStroke, ...] = (),
    rock_zones: tuple[PropZone, ...] = (),
    out_parent: dict[GraphNode, GraphNode | None] | None = None,
) -> dict[GraphNode, tuple[float, float, float]]:
    """Return ``node -> (min_time_s, path_distance_hu, max_slope_deg)`` using directed terrain weights."""

    if source not in graph.nodes:
        return {}
    adjacency: dict[GraphNode, list[tuple[GraphNode, GraphEdge]]] = {node: [] for node in graph.nodes}
    for edge in graph.edges:
        adjacency[edge.start].append((edge.end, edge))
        adjacency[edge.end].append((edge.start, edge))
    for node in adjacency:
        adjacency[node].sort(key=lambda item: (item[1].edge_id, item[0].sort_key()))

    best: dict[GraphNode, tuple[float, float, float]] = {source: (0.0, 0.0, 0.0)}
    if out_parent is not None:
        out_parent.clear()
        out_parent[source] = None
    queue: list[tuple[float, str, str, GraphNode]] = [(0.0, *source.sort_key(), source)]
    while queue:
        time_s, _k, _nid, node = heapq.heappop(queue)
        recorded = best.get(node)
        if recorded is None or time_s > recorded[0] + 1e-12:
            continue
        start_pt = coords.get(node)
        if start_pt is None:
            continue
        for neighbour, _edge in adjacency[node]:
            end_pt = coords.get(neighbour)
            if end_pt is None:
                continue
            seg = _segment_travel_metrics(
                start_pt,
                end_pt,
                profile,
                field,
                water_level_hu,
                struct_index=struct_index,
                block_strokes=block_strokes,
                rock_zones=rock_zones,
            )
            if seg is None:
                continue
            seg_time, seg_dist, seg_slope = seg
            cand_time = time_s + seg_time
            prev = best.get(neighbour)
            if prev is None or cand_time < prev[0] - 1e-12:
                best[neighbour] = (cand_time, recorded[1] + seg_dist, max(recorded[2], seg_slope))
                if out_parent is not None:
                    out_parent[neighbour] = node
                heapq.heappush(queue, (cand_time, *neighbour.sort_key(), neighbour))
    return best


def _shortest_layout_path(
    graph: LayoutGraph,
    source: GraphNode,
    target: GraphNode,
) -> tuple[list[GraphNode], float] | None:
    """Return shortest 2D polyline node sequence between ``source`` and ``target``."""

    if source not in graph.nodes or target not in graph.nodes:
        return None
    adjacency: dict[GraphNode, list[tuple[GraphNode, GraphEdge]]] = {node: [] for node in graph.nodes}
    for edge in graph.edges:
        adjacency[edge.start].append((edge.end, edge))
        adjacency[edge.end].append((edge.start, edge))
    for node in adjacency:
        adjacency[node].sort(key=lambda item: (item[1].edge_id, item[0].sort_key()))

    dist: dict[GraphNode, float] = {source: 0.0}
    parent: dict[GraphNode, GraphNode | None] = {source: None}
    queue: list[tuple[float, str, str, GraphNode]] = [(0.0, *source.sort_key(), source)]
    while queue:
        d, _k, _nid, node = heapq.heappop(queue)
        if d > dist.get(node, float("inf")) + 1e-12:
            continue
        if node == target:
            break
        for neighbour, edge in adjacency[node]:
            cand = d + edge.length_hu
            if cand < dist.get(neighbour, float("inf")) - 1e-12:
                dist[neighbour] = cand
                parent[neighbour] = node
                heapq.heappush(queue, (cand, *neighbour.sort_key(), neighbour))
    if target not in dist:
        return None
    path: list[GraphNode] = []
    curr: GraphNode | None = target
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return path, dist[target]


def _make_unit_timing(
    unit: RushUnitClass,
    be_entry: tuple[float, float, float] | None,
    nf_entry: tuple[float, float, float] | None,
    *,
    balance_tolerance_s: float = 0.5,
) -> RushUnitTiming:
    be_t = None if be_entry is None else round(be_entry[0], 2)
    nf_t = None if nf_entry is None else round(nf_entry[0], 2)
    be_d = None if be_entry is None else round(be_entry[1], 1)
    nf_d = None if nf_entry is None else round(nf_entry[1], 1)
    be_s = None if be_entry is None else round(be_entry[2], 1)
    nf_s = None if nf_entry is None else round(nf_entry[2], 1)

    if be_t is not None and nf_t is not None:
        delta = round(be_t - nf_t, 2)
        abs_delta = abs(delta)
        denom = max(be_t, nf_t)
        rel = round(abs_delta / denom, 4) if denom > 1e-6 else 0.0
        if abs_delta <= balance_tolerance_s:
            advantage = "balanced"
        elif delta < 0.0:
            advantage = "BE"
        else:
            advantage = "NF"
    elif be_t is not None:
        delta = None
        abs_delta = None
        rel = None
        advantage = "BE"
    elif nf_t is not None:
        delta = None
        abs_delta = None
        rel = None
        advantage = "NF"
    else:
        delta = None
        abs_delta = None
        rel = None
        advantage = "unreachable"

    return RushUnitTiming(
        unit=unit,
        be_time_s=be_t,
        nf_time_s=nf_t,
        be_distance_hu=be_d,
        nf_distance_hu=nf_d,
        delta_s=delta,
        abs_delta_s=abs_delta,
        relative_delta=rel,
        advantage=advantage,
        be_max_slope_deg=be_s,
        nf_max_slope_deg=nf_s,
    )


def _midpoint_from_path(
    path: list[GraphNode],
    total_len: float,
    coords: Mapping[GraphNode, Point2D],
    be_maps: Mapping[RushUnitClass, dict[GraphNode, tuple[float, float, float]]],
    nf_maps: Mapping[RushUnitClass, dict[GraphNode, tuple[float, float, float]]],
    field: HeightField | None,
    water_level_hu: float | None,
    *,
    struct_index: StructureCollisionIndex | None = None,
    block_strokes: tuple[WalkabilityBrushStroke, ...] = (),
    rock_zones: tuple[PropZone, ...] = (),
) -> RushTargetTiming | None:
    """Interpolate the exact 50% corridor midpoint along the shortest BE↔NF route."""

    if len(path) < 2 or total_len <= 1e-6:
        return None
    half_len = 0.5 * total_len
    accum = 0.0
    for a, b in zip(path, path[1:]):
        pa = coords.get(a)
        pb = coords.get(b)
        if pa is None or pb is None:
            continue
        seg_len = math.hypot(pb.x - pa.x, pb.y - pa.y)
        if accum + seg_len >= half_len - 1e-6:
            frac = 0.0 if seg_len <= 1e-6 else max(0.0, min(1.0, (half_len - accum) / seg_len))
            mid_pt = Point2D(pa.x + (pb.x - pa.x) * frac, pa.y + (pb.y - pa.y) * frac)
            timings: list[RushUnitTiming] = []
            for unit in RUSH_UNIT_ORDER:
                prof = RUSH_UNIT_PROFILES[unit]
                # BE can arrive at mid_pt either via node a or via node b.
                be_cands: list[tuple[float, float, float]] = []
                nf_cands: list[tuple[float, float, float]] = []
                for endpoint, ep_pt in ((a, pa), (b, pb)):
                    seg = _segment_travel_metrics(
                        ep_pt,
                        mid_pt,
                        prof,
                        field,
                        water_level_hu,
                        struct_index=struct_index,
                        block_strokes=block_strokes,
                        rock_zones=rock_zones,
                    )
                    if seg is None:
                        continue
                    be_ep = be_maps[unit].get(endpoint)
                    if be_ep is not None:
                        be_cands.append((be_ep[0] + seg[0], be_ep[1] + seg[1], max(be_ep[2], seg[2])))
                    nf_ep = nf_maps[unit].get(endpoint)
                    if nf_ep is not None:
                        nf_cands.append((nf_ep[0] + seg[0], nf_ep[1] + seg[1], max(nf_ep[2], seg[2])))
                be_best = min(be_cands, key=lambda item: item[0]) if be_cands else None
                nf_best = min(nf_cands, key=lambda item: item[0]) if nf_cands else None
                timings.append(_make_unit_timing(unit, be_best, nf_best))
            return RushTargetTiming(
                target_kind="midpoint",
                target_id="mid:center",
                label="Center Midpoint",
                x=round(mid_pt.x, 2),
                y=round(mid_pt.y, 2),
                role="contested",
                timings=tuple(timings),
            )
        accum += seg_len
    return None


def _target_lean(target: RushTargetTiming) -> tuple[str, float, float] | None:
    """Return ``("be"|"nf", be_s, nf_s)`` for an off-center target, or ``None`` if equidistant/blocked."""
    for t in target.timings:
        if t.be_time_s is not None and t.nf_time_s is not None and abs(t.be_time_s - t.nf_time_s) > 0.05:
            return ("be" if t.be_time_s < t.nf_time_s else "nf", t.be_time_s, t.nf_time_s)
    return None


def _mirror_mismatch(be_a: float, nf_a: float, be_b: float, nf_b: float) -> float:
    return max(abs(be_a - nf_b) / max(be_a, nf_b, 1.0), abs(nf_a - be_b) / max(nf_a, be_b, 1.0))


def _promote_mirrored_pairs(targets: list[RushTargetTiming]) -> None:
    """Reclassify mirrored off-center contested pairs as BE/NF expansion or flank pairs."""
    for kind in ("resource", "midpoint"):
        be_lean: list[tuple[int, float, float]] = []
        nf_lean: list[tuple[int, float, float]] = []
        for idx, tgt in enumerate(targets):
            if tgt.target_kind == kind and tgt.role == "contested" and tgt.target_id != "mid:center":
                lean = _target_lean(tgt)
                if lean is not None:
                    (be_lean if lean[0] == "be" else nf_lean).append((idx, lean[1], lean[2]))
        cands = sorted(
            (mm, targets[ia].target_id, targets[ib].target_id, ia, ib)
            for ia, be_a, nf_a in be_lean
            for ib, be_b, nf_b in nf_lean
            if (mm := _mirror_mismatch(be_a, nf_a, be_b, nf_b)) <= 0.35
        )
        used: set[int] = set()
        for _mm, _ida, _idb, ia, ib in cands:
            if ia in used or ib in used:
                continue
            used.update((ia, ib))
            for idx, new_role in ((ia, "be_natural"), (ib, "nf_natural")):
                lbl = targets[idx].label
                if kind == "midpoint" and lbl.startswith("Mid (") and lbl.endswith(")"):
                    lbl = lbl[5:-1]
                targets[idx] = replace(targets[idx], role=new_role, label=lbl)
        if kind != "resource":
            continue
        # Rescue boundary-straddling mirror resource (one side >25% natural, twin <=25% contested)
        be_nats = [t for t in targets if t.target_kind == "resource" and t.role == "be_natural"]
        nf_nats = [t for t in targets if t.target_kind == "resource" and t.role == "nf_natural"]
        if len(be_nats) == len(nf_nats):
            continue
        want_nf = len(be_nats) > len(nf_nats)
        pool, opp_nats, new_role = (nf_lean, be_nats, "nf_natural") if want_nf else (be_lean, nf_nats, "be_natural")
        rescue: list[tuple[float, str, int]] = []
        for idx, be_s, nf_s in pool:
            if idx in used:
                continue
            mms = [
                _mirror_mismatch(ol[1], ol[2], be_s, nf_s) if want_nf else _mirror_mismatch(be_s, nf_s, ol[1], ol[2])
                for opp in opp_nats
                if (ol := _target_lean(opp)) is not None
            ]
            if mms and min(mms) <= 0.25:
                rescue.append((min(mms), targets[idx].target_id, idx))
        for _mm, _tid, idx in sorted(rescue)[: abs(len(be_nats) - len(nf_nats))]:
            targets[idx] = replace(targets[idx], role=new_role)


def analyze_rush_timing(
    state: ProjectState,
    *,
    terrain: TerrainResult | None = None,
    heightfield: HeightField | None = None,
    water_level_hu: float | None = None,
) -> RushTimingResult:
    """Compute deterministic BE vs. NF rush timings for Jeep, Heavy Tank, and Infantry."""

    ensure_valid(state)
    resolved_terrain = terrain if terrain is not None else state.terrain_result
    field = heightfield if heightfield is not None else (
        resolved_terrain.heightfield if resolved_terrain is not None else None
    )
    resolved_water = water_level_hu if water_level_hu is not None else (
        resolved_terrain.water_level_hu if resolved_terrain is not None else None
    )
    terrain_aware = field is not None

    graph = build_layout_graph(state)
    coords = _node_coordinates(state)
    be_node = GraphNode(GraphNodeKind.BASE, Faction.BE.value)
    nf_node = GraphNode(GraphNodeKind.BASE, Faction.NF.value)
    has_be = state.be_base is not None
    has_nf = state.nf_base is not None

    layout_be_dist = graph.shortest_distances(be_node) if has_be else {}
    layout_nf_dist = graph.shortest_distances(nf_node) if has_nf else {}

    struct_index = (
        StructureCollisionIndex.from_structures(state.structures, field, water_level_hu=resolved_water)
        if (field is not None and state.structures)
        else None
    )
    block_strokes = tuple(
        s for s in state.terrain_settings.walkability_brush_strokes if s.blocked
    )
    rock_zones = tuple(z for z in state.prop_zones if z.kind is PropZoneKind.ROCK)

    be_maps: dict[RushUnitClass, dict[GraphNode, tuple[float, float, float]]] = {}
    nf_maps: dict[RushUnitClass, dict[GraphNode, tuple[float, float, float]]] = {}
    heavy_be_parent: dict[GraphNode, GraphNode | None] = {}
    for unit in RUSH_UNIT_ORDER:
        prof = RUSH_UNIT_PROFILES[unit]
        be_maps[unit] = (
            _directed_dijkstra(
                graph,
                be_node,
                coords,
                prof,
                field,
                resolved_water,
                struct_index=struct_index,
                block_strokes=block_strokes,
                rock_zones=rock_zones,
                out_parent=heavy_be_parent if unit is RushUnitClass.HEAVY_TANK else None,
            )
            if has_be
            else {}
        )
        nf_maps[unit] = (
            _directed_dijkstra(
                graph,
                nf_node,
                coords,
                prof,
                field,
                resolved_water,
                struct_index=struct_index,
                block_strokes=block_strokes,
                rock_zones=rock_zones,
            )
            if has_nf
            else {}
        )

    targets: list[RushTargetTiming] = []
    warnings: list[RushBalanceWarning] = []

    def _classify_role(node: GraphNode) -> str:
        d_be = layout_be_dist.get(node)
        d_nf = layout_nf_dist.get(node)
        if d_be is not None and d_nf is not None:
            denom = max(d_be, d_nf, 1.0)
            if abs(d_be - d_nf) / denom <= CONTESTED_RELATIVE_BAND:
                return "contested"
            return "be_natural" if d_be < d_nf else "nf_natural"
        if d_be is not None:
            return "be_natural"
        if d_nf is not None:
            return "nf_natural"
        return "unreachable"

    # 1. All layout resources
    for res in sorted(state.resources, key=lambda r: r.resource_id):
        node = GraphNode(GraphNodeKind.RESOURCE, res.resource_id)
        role = _classify_role(node)
        timings = tuple(
            _make_unit_timing(unit, be_maps[unit].get(node), nf_maps[unit].get(node))
            for unit in RUSH_UNIT_ORDER
        )
        targets.append(
            RushTargetTiming(
                target_kind="resource",
                target_id=res.resource_id,
                label=res.resource_id,
                x=float(res.x),
                y=float(res.y),
                role=role,
                timings=timings,
            )
        )
        # Check terrain-blocked units on graph-reachable resources
        for t in timings:
            if node in layout_be_dist and t.be_time_s is None:
                warnings.append(
                    RushBalanceWarning(
                        code="unit_blocked",
                        severity="error" if t.unit in (RushUnitClass.HEAVY_TANK, RushUnitClass.JEEP) else "warning",
                        target_id=res.resource_id,
                        unit=t.unit,
                        delta_s=None,
                        message=f"BE {RUSH_UNIT_PROFILES[t.unit].label} cannot reach {res.resource_id} (steep slope or deep water).",
                    )
                )
            if node in layout_nf_dist and t.nf_time_s is None:
                warnings.append(
                    RushBalanceWarning(
                        code="unit_blocked",
                        severity="error" if t.unit in (RushUnitClass.HEAVY_TANK, RushUnitClass.JEEP) else "warning",
                        target_id=res.resource_id,
                        unit=t.unit,
                        delta_s=None,
                        message=f"NF {RUSH_UNIT_PROFILES[t.unit].label} cannot reach {res.resource_id} (steep slope or deep water).",
                    )
                )

    # 2. Central contested junctions as midpoints
    for junc in sorted(state.junctions, key=lambda j: j.junction_id):
        node = GraphNode(GraphNodeKind.JUNCTION, junc.junction_id)
        if _classify_role(node) != "contested":
            continue
        timings = tuple(
            _make_unit_timing(unit, be_maps[unit].get(node), nf_maps[unit].get(node))
            for unit in RUSH_UNIT_ORDER
        )
        targets.append(
            RushTargetTiming(
                target_kind="midpoint",
                target_id=f"junction:{junc.junction_id}",
                label=f"Mid ({junc.junction_id})",
                x=float(junc.x),
                y=float(junc.y),
                role="contested",
                timings=timings,
            )
        )

    # 3. Main corridor midpoint (prefer a Heavy-Tank-drivable BE<->NF corridor over an impassable ford)
    shortest_be_nf: tuple[list[GraphNode], float] | None = None
    if has_be and has_nf and nf_node in heavy_be_parent:
        tank_path: list[GraphNode] = []
        cur: GraphNode | None = nf_node
        while cur is not None:
            tank_path.append(cur)
            cur = heavy_be_parent.get(cur)
        tank_path.reverse()
        if len(tank_path) >= 2 and tank_path[0] == be_node:
            tlen = sum(
                math.hypot(coords[b].x - coords[a].x, coords[b].y - coords[a].y)
                for a, b in zip(tank_path, tank_path[1:])
                if a in coords and b in coords
            )
            shortest_be_nf = (tank_path, tlen)
    if shortest_be_nf is None and has_be and has_nf:
        shortest_be_nf = _shortest_layout_path(graph, be_node, nf_node)
    if shortest_be_nf is not None:
        mid_target = _midpoint_from_path(
            shortest_be_nf[0],
            shortest_be_nf[1],
            coords,
            be_maps,
            nf_maps,
            field,
            resolved_water,
            struct_index=struct_index,
            block_strokes=block_strokes,
            rock_zones=rock_zones,
        )
        if mid_target is not None:
            near_existing_mid = any(
                t.target_kind == "midpoint" and math.hypot(t.x - mid_target.x, t.y - mid_target.y) <= 128.0
                for t in targets
            )
            if not near_existing_mid:
                targets.append(mid_target)

    # 4. Promote mirrored off-center contested pairs (flank expansions / flank junctions)
    if has_be and has_nf:
        _promote_mirrored_pairs(targets)

    # 5. Base-to-base assault timings (BE->NF vs NF->BE)
    base_to_base = tuple(
        _make_unit_timing(unit, be_maps[unit].get(nf_node), nf_maps[unit].get(be_node))
        for unit in RUSH_UNIT_ORDER
    )

    # 6. Balance warnings for contested targets
    max_contested_delta = 0.0
    for target in targets:
        if target.role != "contested":
            continue
        for t in target.timings:
            prof = RUSH_UNIT_PROFILES[t.unit]
            if t.abs_delta_s is None:
                if (t.be_time_s is not None) != (t.nf_time_s is not None):
                    warnings.append(
                        RushBalanceWarning(
                            code="one_sided_target",
                            severity="error",
                            target_id=target.target_id,
                            unit=t.unit,
                            delta_s=None,
                            message=f"Contested target {target.label} is only reachable by {t.advantage} {prof.label}.",
                        )
                    )
                continue
            max_contested_delta = max(max_contested_delta, t.abs_delta_s)
            sev = (
                "error"
                if t.abs_delta_s > prof.contested_error_delta_s and (t.relative_delta or 0.0) > 0.12
                else ("warning" if t.abs_delta_s > prof.contested_warn_delta_s and (t.relative_delta or 0.0) > 0.08 else None)
            )
            if sev is not None:
                warnings.append(
                    RushBalanceWarning(
                        code="contested_asymmetry",
                        severity=sev,
                        target_id=target.target_id,
                        unit=t.unit,
                        delta_s=t.delta_s,
                        message=(
                            f"{target.label} ({prof.label}): {t.advantage} arrives {t.abs_delta_s:.1f}s faster "
                            f"(BE {t.be_time_s:.1f}s vs NF {t.nf_time_s:.1f}s)."
                        ),
                    )
                )

    # 7. Mirrored natural-expansion & flank-junction pairing (BE #i vs NF #i)
    def _pair_sort_key(target: RushTargetTiming, side: str) -> tuple[float, float, str]:
        jt = target.timing_for(RushUnitClass.JEEP)
        own, opp = (jt.be_time_s, jt.nf_time_s) if side == "be" else (jt.nf_time_s, jt.be_time_s)
        return (own if own is not None else float("inf"), opp if opp is not None else float("inf"), target.target_id)

    for kind, pair_label in (("resource", "Expansion pair"), ("midpoint", "Flank junction pair")):
        be_side = sorted((t for t in targets if t.target_kind == kind and t.role == "be_natural"), key=lambda t: _pair_sort_key(t, "be"))
        nf_side = sorted((t for t in targets if t.target_kind == kind and t.role == "nf_natural"), key=lambda t: _pair_sort_key(t, "nf"))
        if kind == "resource" and has_be and has_nf and len(be_side) != len(nf_side):
            warnings.append(
                RushBalanceWarning(
                    code="natural_count_asymmetry",
                    severity="warning",
                    target_id="natural_resources",
                    unit=None,
                    delta_s=None,
                    message=f"Unequal natural resource count: BE has {len(be_side)}, NF has {len(nf_side)}.",
                )
            )
        for idx, (be_nat, nf_nat) in enumerate(zip(be_side, nf_side), start=1):
            for unit in RUSH_UNIT_ORDER:
                prof = RUSH_UNIT_PROFILES[unit]
                for be_val, nf_val, verb in (
                    (be_nat.timing_for(unit).be_time_s, nf_nat.timing_for(unit).nf_time_s, "expands"),
                    (nf_nat.timing_for(unit).be_time_s, be_nat.timing_for(unit).nf_time_s, "contests mirrored side"),
                ):
                    if be_val is None or nf_val is None:
                        continue
                    delta = round(be_val - nf_val, 2)
                    abs_d = abs(delta)
                    if abs_d > prof.mirror_warn_delta_s and abs_d / max(be_val, nf_val, 1.0) > 0.10:
                        faster = "BE" if delta < 0.0 else "NF"
                        warnings.append(
                            RushBalanceWarning(
                                code="mirror_pair_asymmetry",
                                severity="warning",
                                target_id=f"{be_nat.target_id}↔{nf_nat.target_id}",
                                unit=unit,
                                delta_s=delta,
                                message=(
                                    f"{pair_label} #{idx} ({be_nat.label} vs {nf_nat.label}, {prof.label}): "
                                    f"{faster} {verb} {abs_d:.1f}s faster (BE {be_val:.1f}s vs NF {nf_val:.1f}s)."
                                ),
                            )
                        )
                        break

    # 8. Base-to-base directional asymmetry (e.g. downhill vs uphill main lane)
    for t in base_to_base:
        prof = RUSH_UNIT_PROFILES[t.unit]
        if t.abs_delta_s is not None and t.abs_delta_s > prof.contested_warn_delta_s and (t.relative_delta or 0.0) > 0.08:
            warnings.append(
                RushBalanceWarning(
                    code="base_rush_asymmetry",
                    severity="warning",
                    target_id="BE↔NF",
                    unit=t.unit,
                    delta_s=t.delta_s,
                    message=(
                        f"Base-to-base {prof.label} rush: {t.advantage} attacks {t.abs_delta_s:.1f}s faster "
                        f"(BE→NF {t.be_time_s:.1f}s vs NF→BE {t.nf_time_s:.1f}s)."
                    ),
                )
            )

    warnings.sort(
        key=lambda w: (
            0 if w.severity == "error" else 1,
            w.code,
            w.target_id,
            "" if w.unit is None else w.unit.value,
        )
    )

    if not (has_be and has_nf and shortest_be_nf is not None):
        grade = "Incomplete"
    elif any(w.severity == "error" for w in warnings):
        grade = "Imbalanced"
    elif warnings:
        grade = "Minor Bias"
    else:
        grade = "Balanced"

    return RushTimingResult(
        terrain_aware=terrain_aware,
        targets=tuple(targets),
        base_to_base=base_to_base,
        warnings=tuple(warnings),
        max_contested_delta_s=round(max_contested_delta, 2),
        balance_grade=grade,
    )


__all__ = [
    "CONTESTED_RELATIVE_BAND",
    "RUSH_UNIT_ORDER",
    "RUSH_UNIT_PROFILES",
    "RushBalanceWarning",
    "RushTargetTiming",
    "RushTimingResult",
    "RushUnitClass",
    "RushUnitProfile",
    "RushUnitTiming",
    "SAMPLE_STEP_HU",
    "analyze_rush_timing",
]
