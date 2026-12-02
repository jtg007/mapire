"""Deterministic proposal of fair build plots (D-112 stage 3).

For each faction the plots sit at the same distances along that faction's first MAIN route out of its
base, on the left of the travel direction.  For the point-symmetric layouts the editor produces
(base ends facing each other) this places both teams' plots by a 180 degree rotation, so they are
equally far from their base and equally exposed.  The result is only a proposal: it is a plain list of
``BuildPlot`` values the user can move, add or delete; the analysis (``measure_build_areas``) reports the
resulting flat area and fairness.  No randomness is used.
"""

from __future__ import annotations

import math

from .layout import BuildPlot, EndpointKind, Faction, Point2D, Route, RouteType
from .project_state import ProjectState

DEFAULT_PLOTS_PER_FACTION = 2
DEFAULT_PLOT_RADIUS_HU = 1536.0


def _polyline_from_base(route: Route, faction: Faction) -> tuple[Point2D, ...] | None:
    """Route points ordered so the polyline starts at the faction's base; ``None`` if it has no base end."""

    base = (EndpointKind.BASE, faction.value)
    if (route.start_endpoint.kind, route.start_endpoint.node_id) == base:
        return route.points
    if (route.end_endpoint.kind, route.end_endpoint.node_id) == base:
        return tuple(reversed(route.points))
    return None


def _point_at(points: tuple[Point2D, ...], distance: float) -> tuple[float, float, float, float]:
    """Position and unit tangent at arclength ``distance`` along a polyline."""

    remaining = distance
    for first, second in zip(points, points[1:]):
        length = math.hypot(second.x - first.x, second.y - first.y)
        if length <= 0.0:
            continue
        if remaining <= length:
            t = remaining / length
            tangent = ((second.x - first.x) / length, (second.y - first.y) / length)
            return first.x + (second.x - first.x) * t, first.y + (second.y - first.y) * t, tangent[0], tangent[1]
        remaining -= length
    last, before = points[-1], points[-2]
    length = math.hypot(last.x - before.x, last.y - before.y) or 1.0
    return last.x, last.y, (last.x - before.x) / length, (last.y - before.y) / length


def _length(points: tuple[Point2D, ...]) -> float:
    return sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:]))


def propose_build_plots(
    state: ProjectState,
    *,
    per_faction: int = DEFAULT_PLOTS_PER_FACTION,
    radius_hu: float = DEFAULT_PLOT_RADIUS_HU,
) -> tuple[BuildPlot, ...]:
    """Plots per faction at equal fractions of its shortest MAIN base route, sides alternating.

    Both teams use the same fractions and the same alternation, so point-symmetric layouts get
    point-symmetric plots.  Candidates that would overlap another plot of the team, a resource centre's pad or
    a base pad centre are tried on the other side and otherwise skipped.
    """

    if per_faction < 0 or radius_hu <= 0:
        raise ValueError("per_faction >= 0 and radius_hu > 0 are required")
    half_width, half_height = state.map_width_hu / 2.0, state.map_height_hu / 2.0
    usable: dict[Faction, tuple[Route, tuple[Point2D, ...]]] = {}
    for faction in (Faction.BE, Faction.NF):
        candidates = []
        for route in state.routes:
            if route.route_type is not RouteType.MAIN:
                continue
            points = _polyline_from_base(route, faction)
            if points is not None and len(points) >= 2:
                candidates.append((_length(points), route.route_id, route, points))
        if candidates:
            _, _, route, points = min(candidates, key=lambda item: item[:2])
            usable[faction] = (route, points)
    if not usable or per_faction == 0:
        return ()
    keep_clear = [(r.x, r.y, state.terrain_settings.resource_pad_radius_hu or 0.0) for r in state.resources]
    keep_clear += [(b.x, b.y, (state.terrain_settings.base_pad_radius_hu or 0.0)) for b in state.bases]
    plots: list[BuildPlot] = []
    for faction in (Faction.BE, Faction.NF):
        if faction not in usable:
            continue
        route, points = usable[faction]
        total = _length(points)
        for index in range(per_faction):
            x, y, tangent_x, tangent_y = _point_at(points, total * (index + 1) / (per_faction + 1))
            offset = route.width_hu / 2.0 + 0.6 * radius_hu
            preferred = 1.0 if index % 2 == 0 else -1.0
            for side in (preferred, -preferred):
                px, py = x - tangent_y * offset * side, y + tangent_x * offset * side
                inside = abs(px) + radius_hu <= half_width and abs(py) + radius_hu <= half_height
                clear = all(math.hypot(px - cx, py - cy) >= keep for cx, cy, keep in keep_clear)
                apart = all(
                    math.hypot(px - p.x, py - p.y) >= radius_hu + p.radius_hu for p in plots if p.faction is faction
                )
                if inside and clear and apart:
                    plots.append(BuildPlot(f"plot-{faction.value.lower()}-{index + 1}", px, py, radius_hu, faction))
                    break
    return tuple(plots)
