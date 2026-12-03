"""Drawn track lines with corner radii and tangential branch merges (Phase 2 wave 1, D-132).

Routes are straight polylines that meet at nodes (bases, junctions, resources).  Drawing them as they are gives
hard corners and branches that hit the main track at a point.  This module derives the *track lines* that the
export draws (``source/path_overlays.py``) and the analysis measures (cross slope along the track):

- At every junction, the straightest pair of MAIN arms (turn <= ``MAX_TRUNK_TURN_DEGREES``) is the trunk; routes on
  a trunk are joined into one chain and drawn through the node.  Without a MAIN pair a single MAIN arm is the
  trunk; without any MAIN arm the straightest pair of any arms is.
- Every other arm at a node with a trunk is a branch: it gets a lead-in along the trunk arm it turns off most
  gently, so it leaves the trunk tangentially, and it is cut where its centre line is one track width away from
  the trunk centre line, so branch and trunk decals touch instead of overlapping.  At a dead-end node with a
  single trunk arm (a base), the branch instead runs out along that arm and peels off.  Branches that would turn
  more than 135 degrees keep their plain end.
- Every interior vertex is replaced by a circular arc of ``radius_hu`` (clamped so neighbouring arcs fit).

Pure geometry: heights and the terrain are not touched, the layout is not changed and no randomness is used.
The corner radius is a profile hypothesis (vehicle turning circles are not measured, AGENTS 5.3).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .layout import EndpointKind, Route, RouteType
from .project_state import ProjectState

TRACK_CORNER_RADIUS_HU = 1024.0  # hypothesis: half a MAIN corridor (2048 HU); turning circles not measured
ARC_STEP_DEGREES = 15.0
MAX_TRUNK_TURN_DEGREES = 90.0
_EPS = 1e-6

XY = tuple[float, float]
NodeKey = tuple[EndpointKind, str]


@dataclass(frozen=True)
class _Arm:
    route_id: str
    at_start: bool
    direction: XY  # unit vector from the node into the route
    is_main: bool


def _unit(dx: float, dy: float) -> XY | None:
    length = math.hypot(dx, dy)
    return None if length < _EPS else (dx / length, dy / length)


def _dedupe(points: list[XY]) -> list[XY]:
    out: list[XY] = []
    for point in points:
        if not out or math.dist(out[-1], point) > _EPS:
            out.append(point)
    return out


def _route_polyline(route: Route, ends: dict[NodeKey, object]) -> tuple[list[XY], NodeKey | None, NodeKey | None]:
    points = [(float(p.x), float(p.y)) for p in route.points]
    keys: list[NodeKey | None] = [None, None]
    for slot, reference in enumerate((route.start_endpoint, route.end_endpoint)):
        if reference is None:
            continue
        key = (reference.kind, reference.node_id)
        if key in ends:
            node = ends[key]
            keys[slot] = key
            if slot == 0:
                points.insert(0, (float(node.x), float(node.y)))
            else:
                points.append((float(node.x), float(node.y)))
    return _dedupe(points), keys[0], keys[1]


def _turn_degrees(travel: XY, onward: XY) -> float:
    dot = max(-1.0, min(1.0, travel[0] * onward[0] + travel[1] * onward[1]))
    return math.degrees(math.acos(dot))


def _fillet(points: list[XY], radius_hu: float) -> list[XY]:
    if len(points) < 3 or radius_hu <= 0.0:
        return list(points)
    out = [points[0]]
    for index in range(1, len(points) - 1):
        a, b, c = points[index - 1], points[index], points[index + 1]
        u1 = _unit(b[0] - a[0], b[1] - a[1])
        u2 = _unit(c[0] - b[0], c[1] - b[1])
        if u1 is None or u2 is None:
            continue
        theta = math.radians(_turn_degrees(u1, u2))
        if theta <= math.radians(ARC_STEP_DEGREES) or theta > math.radians(179.0):
            out.append(b)
            continue
        half_tan = math.tan(theta / 2.0)
        tangent = min(radius_hu * half_tan, 0.5 * math.dist(a, b), 0.5 * math.dist(b, c))
        radius = tangent / half_tan
        start = (b[0] - u1[0] * tangent, b[1] - u1[1] * tangent)
        cross = u1[0] * u2[1] - u1[1] * u2[0]
        side = 1.0 if cross > 0 else -1.0
        normal = (-u1[1] * side, u1[0] * side)
        centre = (start[0] + normal[0] * radius, start[1] + normal[1] * radius)
        steps = max(1, math.ceil(math.degrees(theta) / ARC_STEP_DEGREES))
        start_angle = math.atan2(start[1] - centre[1], start[0] - centre[0])
        for step in range(steps + 1):
            angle = start_angle + side * theta * step / steps
            out.append((centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)))
    out.append(points[-1])
    return _dedupe(out)


def _polyline_length(points: list[XY]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def _point_segment_distance(p: XY, a: XY, b: XY) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq < _EPS else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _cut_start(points: list[XY], trunk: list[tuple[XY, XY]], clearance: float) -> list[XY]:
    """Drop the start of ``points`` until its distance to the trunk segments reaches ``clearance`` (empty if never)."""

    def distance(p: XY) -> float:
        return min(_point_segment_distance(p, a, b) for a, b in trunk)

    previous = points[0]
    previous_distance = distance(previous)
    if previous_distance >= clearance:
        return points
    for index in range(1, len(points)):
        current = points[index]
        current_distance = distance(current)
        if current_distance >= clearance:
            # Bisect the crossing on this piece.
            low, high = 0.0, 1.0
            for _ in range(30):
                mid = (low + high) / 2.0
                probe = (previous[0] + (current[0] - previous[0]) * mid, previous[1] + (current[1] - previous[1]) * mid)
                if distance(probe) >= clearance:
                    high = mid
                else:
                    low = mid
            cut = (previous[0] + (current[0] - previous[0]) * high, previous[1] + (current[1] - previous[1]) * high)
            return _dedupe([cut] + points[index:])
        previous, previous_distance = current, current_distance
    return []  # runs along the trunk all the way: the trunk's own track covers it


def track_polylines(
    state: ProjectState,
    *,
    radius_hu: float = TRACK_CORNER_RADIUS_HU,
    clearance_hu: float | None = None,
    main_only: bool = False,
) -> tuple[tuple[XY, ...], ...]:
    """Track centre lines to draw, deterministic for the same state.

    ``clearance_hu`` is where a branch line starts, measured from the trunk centre line; the default is
    ``route_track_width_hu`` (two decals of that width then touch) or 0 when no track width is set.
    ``main_only=True`` keeps only primary ``RouteType.MAIN`` transit lanes (omitting side spurs).
    """

    from .terrain.generator import endpoint_points  # late: the generator levels the ground along these lines

    if clearance_hu is None:
        clearance_hu = max(float(state.terrain_settings.route_track_width_hu), 0.0)
    ends = endpoint_points(state)
    routes = sorted(state.routes, key=lambda item: item.route_id)
    if main_only:
        mains = [route for route in routes if route.route_type is RouteType.MAIN]
        if mains:
            routes = mains
        else:
            routes = [
                route
                for route in routes
                if (route.start_endpoint is None or route.start_endpoint.kind is not EndpointKind.RESOURCE)
                and (route.end_endpoint is None or route.end_endpoint.kind is not EndpointKind.RESOURCE)
            ]
    lines: dict[str, list[XY]] = {}
    node_of: dict[tuple[str, bool], NodeKey] = {}
    arms: dict[NodeKey, list[_Arm]] = {}
    for route in routes:
        points, start_key, end_key = _route_polyline(route, ends)
        if len(points) < 2:
            continue
        lines[route.route_id] = points
        for at_start, key in ((True, start_key), (False, end_key)):
            if key is None:
                continue
            first, second = (points[0], points[1]) if at_start else (points[-1], points[-2])
            direction = _unit(second[0] - first[0], second[1] - first[1])
            if direction is None:
                continue
            node_of[(route.route_id, at_start)] = key
            arms.setdefault(key, []).append(_Arm(route.route_id, at_start, direction, route.route_type is RouteType.MAIN))

    # Trunk per node.
    trunk_pair: dict[NodeKey, tuple[_Arm, _Arm]] = {}
    trunk_arms: dict[NodeKey, tuple[_Arm, ...]] = {}
    for key in sorted(arms, key=lambda item: (item[0].value, item[1])):
        node_arms = arms[key]

        def best_pair(candidates: list[_Arm]) -> tuple[_Arm, _Arm] | None:
            best = None
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    a, b = candidates[i], candidates[j]
                    if a.route_id == b.route_id:
                        continue
                    turn = _turn_degrees((-a.direction[0], -a.direction[1]), b.direction)
                    if turn <= MAX_TRUNK_TURN_DEGREES and (best is None or turn < best[0]):
                        best = (turn, a, b)
            return None if best is None else (best[1], best[2])

        mains = [arm for arm in node_arms if arm.is_main]
        if key[0] is not EndpointKind.JUNCTION:
            # Bases and resources are destinations, never passed through: the shortest MAIN route out of the
            # node (any route if none is MAIN) is the trunk, every other route leaves it as a branch.
            pool = mains or node_arms
            arm = min(pool, key=lambda item: (_polyline_length(lines[item.route_id]), item.route_id))
            trunk_arms[key] = (arm,)
            continue
        pair = best_pair(mains) if len(mains) >= 2 else None
        if pair is None and len(mains) == 1:
            trunk_arms[key] = (mains[0],)
            continue
        if pair is None and not mains:
            pair = best_pair(node_arms)
        if pair is not None:
            trunk_pair[key] = pair
            trunk_arms[key] = pair

    # Chains: join routes paired through a node.
    partner: dict[tuple[str, bool], tuple[str, bool]] = {}
    for a, b in trunk_pair.values():
        partner[(a.route_id, a.at_start)] = (b.route_id, b.at_start)
        partner[(b.route_id, b.at_start)] = (a.route_id, a.at_start)
    visited: set[str] = set()
    chains: list[tuple[list[XY], tuple[str, bool] | None, tuple[str, bool] | None]] = []
    for route_id in lines:
        if route_id in visited:
            continue
        # Walk backwards to the chain start (stop on cycles).
        start_id, start_from_start = route_id, True
        seen = {route_id}
        while (start_id, start_from_start) in partner:
            other_id, other_at_start = partner[(start_id, start_from_start)]
            if other_id in seen:
                break
            seen.add(other_id)
            start_id, start_from_start = other_id, not other_at_start
        # Walk forwards collecting points.
        points: list[XY] = []
        current_id, entered_at_start = start_id, start_from_start
        first_end = (start_id, start_from_start)
        last_end = first_end
        while current_id not in visited:
            visited.add(current_id)
            segment = lines[current_id] if entered_at_start else list(reversed(lines[current_id]))
            points = _dedupe(points + segment)
            last_end = (current_id, not entered_at_start)
            nxt = partner.get(last_end)
            if nxt is None:
                break
            current_id, entered_at_start = nxt
        chains.append((points, first_end, last_end))

    def lead_in(end: tuple[str, bool], node_point: XY, branch_dir: XY) -> tuple[str, XY | None, list[tuple[XY, XY]]]:
        """How a branch end joins its node's trunk:

        - ``("before", point, trunk_segments)``: smooth tangential lead-in along a 2-arm junction trunk
          when the turn angle is at most ``MAX_TRUNK_TURN_DEGREES``.
        - ``("trim", None, trunk_segments)``: keep the branch strictly on its own route centreline and
          trim it where it reaches ``clearance_hu`` from the trunk (used at dead-end nodes such as bases
          and resources, and for sharp turns > ``MAX_TRUNK_TURN_DEGREES`` so tracks never drift off-route).
        """

        key = node_of.get(end)
        if key is None or key not in trunk_arms:
            return "", None, []
        trunk = trunk_arms[key]
        if any((arm.route_id, arm.at_start) == end for arm in trunk):
            return "", None, []
        trunk_segments = []
        for trunk_arm in trunk:
            line = lines[trunk_arm.route_id] if trunk_arm.at_start else list(reversed(lines[trunk_arm.route_id]))
            trunk_segments.append((line[0], line[1]))
        if len(trunk) == 1:
            return "trim", None, trunk_segments
        turn, arm = min(
            ((_turn_degrees((-a.direction[0], -a.direction[1]), branch_dir), a) for a in trunk),
            key=lambda item: item[0],
        )
        if turn < 1.0 or turn > MAX_TRUNK_TURN_DEGREES:
            return "trim", None, trunk_segments
        trunk_line = lines[arm.route_id] if arm.at_start else list(reversed(lines[arm.route_id]))
        wanted = 2.0 * radius_hu * math.tan(math.radians(turn) / 2.0)
        length = min(wanted, math.dist(trunk_line[0], trunk_line[1]))
        point = (node_point[0] + arm.direction[0] * length, node_point[1] + arm.direction[1] * length)
        return "before", point, trunk_segments

    result: list[tuple[XY, ...]] = []
    for points, first_end, last_end in chains:
        if len(points) < 2:
            continue
        head_dir = _unit(points[1][0] - points[0][0], points[1][1] - points[0][1])
        tail_dir = _unit(points[-2][0] - points[-1][0], points[-2][1] - points[-1][1])
        head_mode, head, head_trunk = lead_in(first_end, points[0], head_dir) if head_dir else ("", None, [])
        tail_mode, tail, tail_trunk = lead_in(last_end, points[-1], tail_dir) if tail_dir else ("", None, [])
        extended = list(points)
        if head_mode == "before" and head is not None:
            extended = [head] + extended
        if tail_mode == "before" and tail is not None:
            extended = extended + [tail]
        smooth = _fillet(_dedupe(extended), radius_hu)
        if head_trunk and clearance_hu > 0.0:
            smooth = _cut_start(smooth, head_trunk, clearance_hu)
        if tail_trunk and clearance_hu > 0.0 and smooth:
            smooth = list(reversed(_cut_start(list(reversed(smooth)), tail_trunk, clearance_hu)))
        if len(smooth) >= 2:
            result.append(tuple(smooth))
    return tuple(result)


def track_segments(state: ProjectState, **kwargs) -> tuple[tuple[XY, XY], ...]:
    """Straight pieces of :func:`track_polylines`; a piece shared by two lines is kept once."""

    seen: set[frozenset] = set()
    segments: list[tuple[XY, XY]] = []
    for line in track_polylines(state, **kwargs):
        for first, second in zip(line, line[1:]):
            key = frozenset(((round(first[0]), round(first[1])), (round(second[0]), round(second[1]))))
            if len(key) == 2 and key not in seen:
                seen.add(key)
                segments.append((first, second))
    return tuple(segments)


def meander_lateral_offset(
    px: float,
    py: float,
    u: float,
    segment_length_hu: float,
    *,
    amplitude_hu: float = 135.0,
    seed: int = 0,
) -> float:
    """Deterministic, point-symmetric lateral offset (HU) for organic country-road meandering.

    Uses even ``cos`` harmonics in world ``(x, y)`` so mirroring a segment ``(A, B) -> (-A, -B)``
    produces the exact point-reflected curve (tangent & left-normal flip sign while the scalar
    offset keeps its sign).  Multiplied by ``sin(pi * u)^2`` so endpoints & junctions stay
    strictly pinned with zero kink.
    """

    if amplitude_hu <= 0.0 or segment_length_hu < 900.0 or u <= 0.0 or u >= 1.0:
        return 0.0
    env = math.sin(math.pi * u)
    env = env * env
    eff_amp = min(float(amplitude_hu), segment_length_hu * 0.052)
    s_ang = (int(seed) % 997) * 0.0063
    ca, sa = math.cos(s_ang), math.sin(s_ang)
    rx = px * ca - py * sa
    ry = px * sa + py * ca
    # Even spatial wave (f(-rx, -ry) == f(rx, ry)) yields exact BE <-> NF point symmetry.
    wave = (
        0.62 * math.cos(rx * 0.00086 + ry * 0.00062)
        + 0.38 * math.cos(rx * 0.00148 - ry * 0.00112)
    )
    return eff_amp * env * wave


def meander_polyline(
    line: tuple[XY, ...],
    *,
    amplitude_hu: float = 135.0,
    seed: int = 0,
    step_hu: float = 480.0,
) -> tuple[XY, ...]:
    """Subdivide long straight polyline spans into gently meandering organic country lanes."""

    if len(line) < 2 or amplitude_hu <= 0.0:
        return tuple(line)
    out: list[XY] = [line[0]]
    step = max(float(step_hu), 128.0)
    for (ax, ay), (bx, by) in zip(line, line[1:]):
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 900.0:
            out.append((bx, by))
            continue
        nx, ny = -dy / length, dx / length
        count = max(2, int(math.ceil(length / step)))
        for k in range(1, count):
            u = k / count
            px = ax + dx * u
            py = ay + dy * u
            lat = meander_lateral_offset(px, py, u, length, amplitude_hu=amplitude_hu, seed=seed)
            out.append((px + nx * lat, py + ny * lat))
        out.append((bx, by))
    return tuple(_dedupe(out))
