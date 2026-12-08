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

from .layout import BuildPlot, EndpointKind, Faction, Point2D, Resource, Route, RouteEndpoint, RouteType
from .project_state import ProjectState
from .terrain_settings import TerrainSettings, TerrainStyle

DEFAULT_PLOTS_PER_FACTION = 2
DEFAULT_PLOT_RADIUS_HU = 1536.0
DEFAULT_RESOURCE_BARRACKS_RADIUS_HU = 896.0


def resource_barracks_pad_radius(resource: Resource, settings: TerrainSettings) -> float | None:
    """Return the adjacent Barracks pad radius (HU) for ``resource``, or ``None`` if omitted."""

    if resource.barracks_spot is False:
        return None
    if resource.barracks_spot is True:
        configured = settings.resource_barracks_pad_radius_hu
        return float(configured) if configured is not None and float(configured) > 0.0 else DEFAULT_RESOURCE_BARRACKS_RADIUS_HU
    configured = settings.resource_barracks_pad_radius_hu
    if configured is not None and float(configured) > 0.0:
        return float(configured)
    return None


def resource_has_barracks_spot(resource: Resource, settings: TerrainSettings) -> bool:
    """Return True when terrain generation reserves an adjacent flat Barracks site beside ``resource``."""

    return resource_barracks_pad_radius(resource, settings) is not None


def resource_barracks_pads(state: ProjectState) -> tuple[tuple[Resource, Point2D, float], ...]:
    """Deterministically compute adjacent flat Barracks pad centers beside eligible resource nodes.

    Placement direction uses incoming route vectors (or radial map direction as fallback),
    which preserves both 180-degree point symmetry and Mirror-X symmetry automatically.
    """

    settings = state.terrain_settings
    half_w = state.map_width_hu / 2.0
    half_h = state.map_height_hu / 2.0
    res_pad_r = float(settings.resource_pad_radius_hu or 512.0)
    is_coast = settings.style is TerrainStyle.COAST

    # Pre-index incoming unit vectors per resource endpoint for O(R + E) deterministic lookup.
    incoming: dict[str, list[tuple[float, float]]] = {}
    for route in state.routes:
        if len(route.points) < 2:
            continue
        if route.start_endpoint is not None and route.start_endpoint.kind is EndpointKind.RESOURCE:
            p0, p1 = route.points[0], route.points[1]
            dx, dy = p0.x - p1.x, p0.y - p1.y
            length = math.hypot(dx, dy)
            if length > 1e-6:
                incoming.setdefault(route.start_endpoint.node_id, []).append((dx / length, dy / length))
        if route.end_endpoint is not None and route.end_endpoint.kind is EndpointKind.RESOURCE:
            p0, p1 = route.points[-1], route.points[-2]
            dx, dy = p0.x - p1.x, p0.y - p1.y
            length = math.hypot(dx, dy)
            if length > 1e-6:
                incoming.setdefault(route.end_endpoint.node_id, []).append((dx / length, dy / length))

    pads: list[tuple[Resource, Point2D, float]] = []
    for resource in state.resources:
        radius = resource_barracks_pad_radius(resource, settings)
        if radius is None:
            continue
        vecs = incoming.get(resource.resource_id, ())
        sx = sum(vx for vx, _vy in vecs)
        sy = sum(vy for _vx, vy in vecs)
        snorm = math.hypot(sx, sy)
        if snorm >= 0.15:
            dir_x, dir_y = sx / snorm, sy / snorm
        else:
            rnorm = math.hypot(resource.x, resource.y)
            if rnorm >= 64.0:
                dir_x, dir_y = resource.x / rnorm, resource.y / rnorm
            elif state.be_base is not None and state.nf_base is not None:
                ax = state.nf_base.x - state.be_base.x
                ay = state.nf_base.y - state.be_base.y
                anorm = math.hypot(ax, ay)
                dir_x, dir_y = (-ay / anorm, ax / anorm) if anorm > 1e-6 else (0.0, 1.0)
            else:
                dir_x, dir_y = (0.0, 1.0)

        res_pad_r_local = float(resource.radius_hu) if resource.radius_hu is not None else res_pad_r
        offset = max(res_pad_r_local + 384.0, 0.58 * (res_pad_r_local + radius))
        pad_margin_x = min(max(256.0, radius * 0.85), max(128.0, half_w * 0.30))
        pad_margin_y = min(max(256.0, radius * 0.85), max(128.0, half_h * 0.30))
        min_coast_y = -half_h * 0.24

        def _fits(cx: float, cy: float) -> bool:
            if abs(cx) > half_w - pad_margin_x or abs(cy) > half_h - pad_margin_y:
                return False
            if is_coast and cy < min_coast_y:
                return False
            return True

        c1_x, c1_y = resource.x + dir_x * offset, resource.y + dir_y * offset
        c2_x, c2_y = resource.x - dir_x * offset, resource.y - dir_y * offset
        if _fits(c1_x, c1_y):
            cx, cy = c1_x, c1_y
        elif _fits(c2_x, c2_y):
            cx, cy = c2_x, c2_y
        elif is_coast and _fits(resource.x, resource.y + offset):
            cx, cy = resource.x, resource.y + offset
        else:
            cx = max(-(half_w - pad_margin_x), min(half_w - pad_margin_x, c1_x))
            cy = max(-(half_h - pad_margin_y), min(half_h - pad_margin_y, c1_y))
            if is_coast:
                cy = max(min_coast_y, cy)
        pads.append((resource, Point2D(round(cx, 1), round(cy, 1)), float(radius)))
    return tuple(pads)


def _polyline_from_base(route: Route, faction: Faction) -> tuple[Point2D, ...] | None:
    """Route points ordered so the polyline starts at the faction's base; ``None`` if it has no base end."""

    base = (EndpointKind.BASE, faction.value)
    if route.start_endpoint is not None and (route.start_endpoint.kind, route.start_endpoint.node_id) == base:
        return route.points
    if route.end_endpoint is not None and (route.end_endpoint.kind, route.end_endpoint.node_id) == base:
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
    keep_clear = [
        (r.x, r.y, float(r.radius_hu) if r.radius_hu is not None else (state.terrain_settings.resource_pad_radius_hu or 0.0))
        for r in state.resources
    ]
    keep_clear += [
        (b.x, b.y, float(b.radius_hu) if b.radius_hu is not None else (state.terrain_settings.base_pad_radius_hu or 0.0))
        for b in state.bases
    ]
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
