"""Pure-core VMF Map-Zone (``VmfBlockVolume``) & Overlay-Route (``VmfOverlayRoute``) post-editing (VMF 3c).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
Every mutation operates on an immutable :class:`VmfOverlayDocument` snapshot and commits
atomically via ``backend.apply_overlay(..., record_history=record_history)`` so Ctrl+Z / Ctrl+Y
reverts or reapplies each edit cleanly in one step while clamping all coordinates within
VBSP-safe ``±16288 HU`` bounds.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..block_zones import (
    CLIP_MIN_XY_SPAN_HU,
    CLIP_MIN_Z_SPAN_HU,
    SOURCE_SAFE_COORD_LIMIT_HU,
    VmfBlockVolume,
    clamp_source_span,
)
from ..map_zones import (
    DEFAULT_HURT_DAMAGE,
    MapZoneKind,
    map_zone_spec,
    normalize_zone_team,
    parse_map_zone_kind,
    zone_display_tag,
)
from .vmf_backend import VmfOverlaySceneBackend
from .vmf_routes import VmfOverlayRoute

COMMON_EMPIRES_NAV_TAGS: tuple[str, ...] = (
    "infantry",
    "tank",
    "apc",
    "jeep",
    "artillery",
    "commander",
    "engineer",
    "flank",
    "choke",
)


def parse_nav_tags(raw: str) -> tuple[str, ...]:
    """Parse space/comma-separated Source nav-brush ``tags`` into unique lowercase tokens."""

    if not raw:
        return ()
    cleaned = str(raw).replace(",", " ").replace(";", " ")
    out: list[str] = []
    seen: set[str] = set()
    for tok in cleaned.split():
        norm = tok.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def format_nav_tags(tags: Sequence[str] | str) -> str:
    """Format nav-brush tags into canonical space-separated Source ``tags`` keyvalue text."""

    if isinstance(tags, str):
        return " ".join(parse_nav_tags(tags))
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        for tok in parse_nav_tags(str(raw)):
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
    return " ".join(out)


def toggle_nav_tag(raw: str, tag: str) -> str:
    """Toggle *tag* inside a space-separated ``nav_tags`` string and return the canonical result."""

    norm_tag = format_nav_tags(tag)
    if not norm_tag:
        return format_nav_tags(raw)
    cur = list(parse_nav_tags(raw))
    if norm_tag in cur:
        cur.remove(norm_tag)
    else:
        cur.append(norm_tag)
    return " ".join(cur)


def _clamp_xy(x: float, y: float, *, limit: float = SOURCE_SAFE_COORD_LIMIT_HU) -> tuple[float, float]:
    lim = float(limit)
    return (
        round(max(-lim, min(lim, float(x))), 2),
        round(max(-lim, min(lim, float(y))), 2),
    )


def _point_to_segment_projection(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[float, float, float]:
    """Return ``(distance, proj_x, proj_y)`` from ``(px, py)`` to segment ``A -> B``."""

    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-9:
        return math.hypot(px - ax, py - ay), ax, ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy), cx, cy


# ---------------------------------------------------------------------------
# VmfBlockVolume (Map Zones) — Hit-Testing & Non-Destructive Editing
# ---------------------------------------------------------------------------


def volume_polygon_xy(vol: VmfBlockVolume) -> tuple[tuple[float, float], ...]:
    """Return explicit polygon XY corners, or the 4 CCW box corners if *vol* is axis-aligned."""

    if vol.points_xy and len(vol.points_xy) >= 3:
        return tuple((float(px), float(py)) for px, py in vol.points_xy)
    x0, y0 = float(vol.bounds_min[0]), float(vol.bounds_min[1])
    x1, y1 = float(vol.bounds_max[0]), float(vol.bounds_max[1])
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def volume_centroid_xyz(vol: VmfBlockVolume) -> tuple[float, float, float]:
    """Return the visual 3D focus point ``(cx, cy, cz)`` for a :class:`VmfBlockVolume`."""

    pts = volume_polygon_xy(vol)
    cx = sum(p[0] for p in pts) / float(len(pts))
    cy = sum(p[1] for p in pts) / float(len(pts))
    cz = 0.5 * (float(vol.bounds_min[2]) + float(vol.bounds_max[2]))
    return (cx, cy, cz)


def hit_test_block_volume_2d(
    volumes: Sequence[VmfBlockVolume],
    x: float,
    y: float,
    *,
    margin_hu: float = 0.0,
) -> VmfBlockVolume | None:
    """Return the topmost :class:`VmfBlockVolume` containing ``(x, y)`` (reversed draw order)."""

    for vol in reversed(volumes):
        if vol.contains_xy(x, y, margin_hu=margin_hu):
            return vol
    return None


def hit_test_block_volume_vertex_2d(
    vol: VmfBlockVolume,
    x: float,
    y: float,
    *,
    radius_hu: float,
) -> int | None:
    """Return index of the nearest corner vertex of *vol* within *radius_hu*, or ``None``."""

    pts = volume_polygon_xy(vol)
    best_idx: int | None = None
    best_dist = float(radius_hu)
    for idx, (vx, vy) in enumerate(pts):
        d = math.hypot(float(x) - vx, float(y) - vy)
        if d <= best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


def hit_test_block_volume_edge_2d(
    vol: VmfBlockVolume,
    x: float,
    y: float,
    *,
    radius_hu: float,
) -> tuple[int, tuple[float, float]] | None:
    """Return ``(edge_idx, (proj_x, proj_y))`` for the closest polygon edge within *radius_hu*."""

    pts = volume_polygon_xy(vol)
    n = len(pts)
    if n < 3:
        return None
    best_idx: int | None = None
    best_pt: tuple[float, float] = (0.0, 0.0)
    best_dist = float(radius_hu)
    for idx in range(n):
        ax, ay = pts[idx]
        bx, by = pts[(idx + 1) % n]
        d, cx, cy = _point_to_segment_projection(float(x), float(y), ax, ay, bx, by)
        if d <= best_dist:
            best_dist = d
            best_idx = idx
            best_pt = (cx, cy)
    if best_idx is None:
        return None
    return best_idx, best_pt


def find_block_volume(backend: VmfOverlaySceneBackend, volume_id: str) -> VmfBlockVolume | None:
    """Lookup one :class:`VmfBlockVolume` by ID inside ``backend.overlay``."""

    target = str(volume_id or "").strip()
    if not target:
        return None
    return next((v for v in backend.overlay.block_volumes() if v.volume_id == target), None)


def _rebuild_volume_from_fields(
    cur: VmfBlockVolume,
    *,
    z_min: float | None = None,
    z_max: float | None = None,
    zone_kind: MapZoneKind | str | None = None,
    team: str | None = None,
    damage: int | None = None,
    nav_tags: str | None = None,
    label: str | None = None,
    points_xy: Sequence[tuple[float, float]] | None = None,
) -> VmfBlockVolume:
    lim = SOURCE_SAFE_COORD_LIMIT_HU
    cur_kind = cur.resolved_zone_kind
    new_kind = parse_map_zone_kind(zone_kind, fallback_material=cur.material) if zone_kind is not None else cur_kind
    spec = map_zone_spec(new_kind)
    new_team = normalize_zone_team(team if team is not None else cur.team)
    new_damage = max(1, min(10000, int(damage if damage is not None else cur.damage)))
    new_nav_tags = format_nav_tags(nav_tags) if nav_tags is not None else cur.nav_tags

    raw_z0 = float(z_min) if z_min is not None else float(cur.bounds_min[2])
    raw_z1 = float(z_max) if z_max is not None else float(cur.bounds_max[2])
    if raw_z0 > raw_z1:
        raw_z0, raw_z1 = raw_z1, raw_z0
    lo_z, hi_z = clamp_source_span(raw_z0, raw_z1, limit=lim, min_span=CLIP_MIN_Z_SPAN_HU)

    if points_xy is not None:
        clamped_pts = tuple(_clamp_xy(p[0], p[1], limit=lim) for p in points_xy)
        if len(clamped_pts) < 3:
            raise ValueError("Polygon zone requires at least 3 vertices")
        xs = [p[0] for p in clamped_pts]
        ys = [p[1] for p in clamped_pts]
        lo_x, hi_x = clamp_source_span(min(xs), max(xs), limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)
        lo_y, hi_y = clamp_source_span(min(ys), max(ys), limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)
        eff_pts = clamped_pts
    else:
        lo_x, hi_x = clamp_source_span(
            cur.bounds_min[0], cur.bounds_max[0], limit=lim, min_span=CLIP_MIN_XY_SPAN_HU
        )
        lo_y, hi_y = clamp_source_span(
            cur.bounds_min[1], cur.bounds_max[1], limit=lim, min_span=CLIP_MIN_XY_SPAN_HU
        )
        eff_pts = cur.points_xy

    old_auto_tag = zone_display_tag(cur_kind, cur.team, cur.damage)
    new_auto_tag = zone_display_tag(new_kind, new_team, new_damage)
    if label is not None and str(label).strip():
        eff_label = str(label).strip()
    elif cur.label in (
        old_auto_tag,
        f"{old_auto_tag} (Full)",
        "Block Zone",
        "Block Zone (Full)",
        "Block Zone (Roof/Surface)",
    ):
        eff_label = new_auto_tag
    else:
        eff_label = cur.label

    return VmfBlockVolume(
        volume_id=cur.volume_id,
        bounds_min=(round(lo_x, 2), round(lo_y, 2), round(lo_z, 2)),
        bounds_max=(round(hi_x, 2), round(hi_y, 2), round(hi_z, 2)),
        material=spec.brush_material,
        label=eff_label,
        zone_kind=new_kind.value,
        team=new_team,
        damage=new_damage,
        nav_tags=new_nav_tags,
        points_xy=eff_pts,
    )


def update_block_volume(
    backend: VmfOverlaySceneBackend,
    volume_id: str,
    *,
    z_min: float | None = None,
    z_max: float | None = None,
    zone_kind: MapZoneKind | str | None = None,
    team: str | None = None,
    damage: int | None = None,
    nav_tags: str | None = None,
    label: str | None = None,
    points_xy: Sequence[tuple[float, float]] | None = None,
    record_history: bool = True,
) -> VmfBlockVolume | None:
    """Update properties/geometry of an existing :class:`VmfBlockVolume` in 1 atomic Undo step."""

    cur = find_block_volume(backend, volume_id)
    if cur is None:
        return None
    updated = _rebuild_volume_from_fields(
        cur,
        z_min=z_min,
        z_max=z_max,
        zone_kind=zone_kind,
        team=team,
        damage=damage,
        nav_tags=nav_tags,
        label=label,
        points_xy=points_xy,
    )
    if updated == cur and not (record_history and backend.history.has_active_preview):
        return cur
    nxt = backend.overlay.with_block_volumes((updated,))
    backend.apply_overlay(nxt, record_history=record_history, preview_key=f"block_volume:{cur.volume_id}")
    return updated


def move_block_volume_vertex(
    backend: VmfOverlaySceneBackend,
    volume_id: str,
    vertex_index: int,
    x: float,
    y: float,
    *,
    record_history: bool = True,
) -> VmfBlockVolume | None:
    """Move one corner of *volume_id* (auto-promoting box zones to 4-vertex polygons)."""

    cur = find_block_volume(backend, volume_id)
    if cur is None:
        return None
    pts = list(volume_polygon_xy(cur))
    if not (0 <= int(vertex_index) < len(pts)):
        return None
    pts[int(vertex_index)] = _clamp_xy(x, y)
    return update_block_volume(backend, volume_id, points_xy=pts, record_history=record_history)


def insert_block_volume_vertex(
    backend: VmfOverlaySceneBackend,
    volume_id: str,
    after_edge_index: int,
    x: float,
    y: float,
    *,
    record_history: bool = True,
) -> VmfBlockVolume | None:
    """Insert a new polygon vertex along edge ``after_edge_index`` (auto-promoting boxes)."""

    cur = find_block_volume(backend, volume_id)
    if cur is None:
        return None
    pts = list(volume_polygon_xy(cur))
    n = len(pts)
    if n < 3:
        return None
    idx = int(after_edge_index) % n
    pts.insert(idx + 1, _clamp_xy(x, y))
    return update_block_volume(backend, volume_id, points_xy=pts, record_history=record_history)


def delete_block_volume_vertex(
    backend: VmfOverlaySceneBackend,
    volume_id: str,
    vertex_index: int,
    *,
    record_history: bool = True,
) -> VmfBlockVolume | None:
    """Remove corner ``vertex_index`` from *volume_id* if the polygon still keeps >= 3 corners."""

    cur = find_block_volume(backend, volume_id)
    if cur is None:
        return None
    pts = list(volume_polygon_xy(cur))
    if len(pts) <= 3 or not (0 <= int(vertex_index) < len(pts)):
        return None
    del pts[int(vertex_index)]
    return update_block_volume(backend, volume_id, points_xy=pts, record_history=record_history)


def delete_block_volume(
    backend: VmfOverlaySceneBackend,
    volume_id: str,
    *,
    record_history: bool = True,
) -> bool:
    """Delete one :class:`VmfBlockVolume` by ID in 1 atomic Undo step."""

    cur = find_block_volume(backend, volume_id)
    if cur is None:
        return False
    nxt = backend.overlay.without_block_volumes((cur.volume_id,))
    if nxt == backend.overlay:
        return False
    backend.apply_overlay(nxt, record_history=record_history)
    return True


# ---------------------------------------------------------------------------
# VmfOverlayRoute — Hit-Testing & Non-Destructive Editing
# ---------------------------------------------------------------------------


def route_midpoint_xy(route: VmfOverlayRoute) -> tuple[float, float]:
    """Return the visual midpoint along *route* for camera focusing."""

    pts = route.points
    if len(pts) == 2:
        return (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))
    mid = pts[len(pts) // 2]
    return (float(mid[0]), float(mid[1]))


def hit_test_overlay_route_2d(
    routes: Sequence[VmfOverlayRoute],
    x: float,
    y: float,
    *,
    tolerance_hu: float = 96.0,
) -> VmfOverlayRoute | None:
    """Return the closest :class:`VmfOverlayRoute` within corridor half-width or *tolerance_hu*."""

    best: VmfOverlayRoute | None = None
    best_dist = math.inf
    for route in reversed(routes):
        thresh = max(float(tolerance_hu), float(route.width_hu) * 0.5)
        for a, b in zip(route.points, route.points[1:]):
            d, _cx, _cy = _point_to_segment_projection(float(x), float(y), a[0], a[1], b[0], b[1])
            if d <= thresh and d < best_dist:
                best_dist = d
                best = route
    return best


def hit_test_overlay_route_waypoint_2d(
    route: VmfOverlayRoute,
    x: float,
    y: float,
    *,
    radius_hu: float,
) -> int | None:
    """Return index of the nearest waypoint of *route* within *radius_hu*, or ``None``."""

    best_idx: int | None = None
    best_dist = float(radius_hu)
    for idx, (wx, wy) in enumerate(route.points):
        d = math.hypot(float(x) - wx, float(y) - wy)
        if d <= best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


def hit_test_overlay_route_segment_2d(
    route: VmfOverlayRoute,
    x: float,
    y: float,
    *,
    radius_hu: float,
) -> tuple[int, tuple[float, float]] | None:
    """Return ``(segment_idx, (proj_x, proj_y))`` for the closest route segment within *radius_hu*."""

    pts = route.points
    if len(pts) < 2:
        return None
    best_idx: int | None = None
    best_pt: tuple[float, float] = (0.0, 0.0)
    best_dist = float(radius_hu)
    for idx in range(len(pts) - 1):
        ax, ay = pts[idx]
        bx, by = pts[idx + 1]
        d, cx, cy = _point_to_segment_projection(float(x), float(y), ax, ay, bx, by)
        if d <= best_dist:
            best_dist = d
            best_idx = idx
            best_pt = (cx, cy)
    if best_idx is None:
        return None
    return best_idx, best_pt


def find_overlay_route(backend: VmfOverlaySceneBackend, route_id: str) -> VmfOverlayRoute | None:
    """Lookup one :class:`VmfOverlayRoute` by ID inside ``backend.overlay``."""

    target = str(route_id or "").strip()
    if not target:
        return None
    return next((r for r in backend.overlay.routes if r.route_id == target), None)


def update_overlay_route(
    backend: VmfOverlaySceneBackend,
    route_id: str,
    *,
    points: Sequence[tuple[float, float]] | None = None,
    width_hu: float | None = None,
    add_decal: bool | None = None,
    paint_blend_alpha: bool | None = None,
    overlay_material: str | None = None,
    repaint_alpha: bool = False,
    record_history: bool = True,
) -> VmfOverlayRoute | None:
    """Update an existing :class:`VmfOverlayRoute` (optionally repainting blend alpha) in 1 Undo step."""

    cur = find_overlay_route(backend, route_id)
    if cur is None:
        return None
    eff_pts = (
        tuple(_clamp_xy(p[0], p[1]) for p in points)
        if points is not None
        else cur.points
    )
    if len(eff_pts) < 2:
        return None
    updated = VmfOverlayRoute(
        route_id=cur.route_id,
        points=eff_pts,
        width_hu=max(32.0, float(width_hu)) if width_hu is not None else cur.width_hu,
        add_decal=bool(add_decal) if add_decal is not None else cur.add_decal,
        paint_blend_alpha=bool(paint_blend_alpha) if paint_blend_alpha is not None else cur.paint_blend_alpha,
        overlay_material=str(overlay_material) if overlay_material is not None else cur.overlay_material,
    )
    if updated == cur and not repaint_alpha and not (record_history and backend.history.has_active_preview):
        return cur
    nxt = backend.overlay.with_route(updated)
    if repaint_alpha and updated.paint_blend_alpha and backend.displacement_engine.has_displacements:
        changed = backend.displacement_engine.apply_stroke_points(
            "alpha_raise",
            updated.points,
            radius_hu=max(96.0, float(updated.width_hu) * 0.5),
            strength=80.0,
        )
        if changed:
            nxt = nxt.with_displacement_deltas(backend.displacement_engine.to_overlay_deltas())
    backend.apply_overlay(nxt, record_history=record_history, preview_key=f"overlay_route:{cur.route_id}")
    return updated


def move_overlay_route_waypoint(
    backend: VmfOverlaySceneBackend,
    route_id: str,
    waypoint_index: int,
    x: float,
    y: float,
    *,
    record_history: bool = True,
) -> VmfOverlayRoute | None:
    """Move one waypoint of *route_id* in 1 Undo step."""

    cur = find_overlay_route(backend, route_id)
    if cur is None:
        return None
    pts = list(cur.points)
    if not (0 <= int(waypoint_index) < len(pts)):
        return None
    pts[int(waypoint_index)] = _clamp_xy(x, y)
    return update_overlay_route(backend, route_id, points=pts, record_history=record_history)


def insert_overlay_route_waypoint(
    backend: VmfOverlaySceneBackend,
    route_id: str,
    after_segment_index: int,
    x: float,
    y: float,
    *,
    record_history: bool = True,
) -> VmfOverlayRoute | None:
    """Insert a new waypoint along segment ``after_segment_index`` of *route_id*."""

    cur = find_overlay_route(backend, route_id)
    if cur is None or len(cur.points) < 2:
        return None
    idx = max(0, min(len(cur.points) - 2, int(after_segment_index)))
    pts = list(cur.points)
    pts.insert(idx + 1, _clamp_xy(x, y))
    return update_overlay_route(backend, route_id, points=pts, record_history=record_history)


def delete_overlay_route_waypoint(
    backend: VmfOverlaySceneBackend,
    route_id: str,
    waypoint_index: int,
    *,
    record_history: bool = True,
) -> VmfOverlayRoute | None:
    """Delete waypoint ``waypoint_index`` from *route_id* while keeping at least 2 waypoints."""

    cur = find_overlay_route(backend, route_id)
    if cur is None or len(cur.points) <= 2 or not (0 <= int(waypoint_index) < len(cur.points)):
        return None
    pts = list(cur.points)
    del pts[int(waypoint_index)]
    return update_overlay_route(backend, route_id, points=pts, record_history=record_history)


def delete_overlay_route(
    backend: VmfOverlaySceneBackend,
    route_id: str,
    *,
    record_history: bool = True,
) -> bool:
    """Delete one :class:`VmfOverlayRoute` by ID in 1 atomic Undo step."""

    cur = find_overlay_route(backend, route_id)
    if cur is None:
        return False
    nxt = backend.overlay.without_route(cur.route_id)
    if nxt == backend.overlay:
        return False
    backend.apply_overlay(nxt, record_history=record_history)
    return True


__all__ = [
    "COMMON_EMPIRES_NAV_TAGS",
    "delete_block_volume",
    "delete_block_volume_vertex",
    "delete_overlay_route",
    "delete_overlay_route_waypoint",
    "find_block_volume",
    "find_overlay_route",
    "format_nav_tags",
    "hit_test_block_volume_2d",
    "hit_test_block_volume_edge_2d",
    "hit_test_block_volume_vertex_2d",
    "hit_test_overlay_route_2d",
    "hit_test_overlay_route_segment_2d",
    "hit_test_overlay_route_waypoint_2d",
    "insert_block_volume_vertex",
    "insert_overlay_route_waypoint",
    "move_block_volume_vertex",
    "move_overlay_route_waypoint",
    "parse_nav_tags",
    "route_midpoint_xy",
    "toggle_nav_tag",
    "update_block_volume",
    "update_overlay_route",
    "volume_centroid_xyz",
    "volume_polygon_xy",
]
