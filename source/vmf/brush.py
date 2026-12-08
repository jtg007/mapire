"""Construction of axis-aligned and convex-polygon-extruded VMF brushes."""

from __future__ import annotations

import math
from typing import Sequence

from .document import Point3D, Side, Solid


def axis_aligned_texture_axes(
    plane: tuple[Point3D, Point3D, Point3D],
    scale: float = 0.25,
) -> tuple[str, str]:
    """Return a world-aligned texture frame in the plane of a box face."""

    a, b, c = plane
    if a.z == b.z == c.z:
        return f"[1 0 0 0] {scale}", f"[0 -1 0 0] {scale}"
    if a.x == b.x == c.x:
        return f"[0 1 0 0] {scale}", f"[0 0 -1 0] {scale}"
    if a.y == b.y == c.y:
        return f"[1 0 0 0] {scale}", f"[0 0 -1 0] {scale}"
    raise ValueError("expected an axis-aligned brush face")


def box_solid(
    *,
    next_id: int,
    min_x_hu: float,
    max_x_hu: float,
    min_y_hu: float,
    max_y_hu: float,
    min_z_hu: float,
    max_z_hu: float,
    material: str,
) -> Solid:
    """Build a closed, inward-wound rectangular Source brush."""

    southwest_top = Point3D(min_x_hu, min_y_hu, max_z_hu)
    southeast_top = Point3D(max_x_hu, min_y_hu, max_z_hu)
    northeast_top = Point3D(max_x_hu, max_y_hu, max_z_hu)
    northwest_top = Point3D(min_x_hu, max_y_hu, max_z_hu)
    southwest_bottom = Point3D(min_x_hu, min_y_hu, min_z_hu)
    southeast_bottom = Point3D(max_x_hu, min_y_hu, min_z_hu)
    northeast_bottom = Point3D(max_x_hu, max_y_hu, min_z_hu)
    northwest_bottom = Point3D(min_x_hu, max_y_hu, min_z_hu)
    planes = (
        (northwest_top, northeast_top, southeast_top),
        (southwest_bottom, southeast_bottom, northeast_bottom),
        (northwest_top, southwest_top, southwest_bottom),
        (northeast_bottom, southeast_bottom, southeast_top),
        (northeast_top, northwest_top, northwest_bottom),
        (southeast_bottom, southwest_bottom, southwest_top),
    )
    sides = []
    for index, plane in enumerate(planes):
        uaxis, vaxis = axis_aligned_texture_axes(plane)
        sides.append(Side(next_id + index + 1, plane, material, uaxis=uaxis, vaxis=vaxis))
    return Solid(vmf_id=next_id, sides=tuple(sides))


def convex_prism_solid(
    *,
    solid_id: int,
    side_ids: Sequence[int],
    ring_ccw_xy: Sequence[tuple[float, float]],
    min_z_hu: float,
    max_z_hu: float,
    material: str,
    scale: float = 0.25,
) -> Solid:
    """Build a closed, inward-wound Source brush extruded from a CCW 2D convex polygon."""

    k = len(ring_ccw_xy)
    if k < 3:
        raise ValueError("convex_prism_solid requires at least 3 CCW vertices")
    if len(side_ids) != k + 2:
        raise ValueError(f"convex_prism_solid requires {k + 2} side_ids, got {len(side_ids)}")
    z0 = float(min_z_hu)
    z1 = float(max_z_hu)
    if z1 <= z0:
        raise ValueError("convex_prism_solid requires max_z_hu > min_z_hu")

    ring = [(float(p[0]), float(p[1])) for p in ring_ccw_xy]
    area2 = sum(
        ring[i][0] * ring[(i + 1) % k][1] - ring[(i + 1) % k][0] * ring[i][1]
        for i in range(k)
    )
    if abs(area2) <= 1e-6:
        raise ValueError("convex_prism_solid requires a non-degenerate polygon")
    if area2 < 0.0:
        ring.reverse()

    # Axis-aligned orthogonal cap planes guarantee exact (0, 0, -1) / (0, 0, +1) normals in VBSP
    # even for polygons with obtuse corners or closely spaced consecutive vertices.
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    top_plane = (
        Point3D(min_x, max_y, z1),
        Point3D(max_x, max_y, z1),
        Point3D(max_x, min_y, z1),
    )
    bot_plane = (
        Point3D(min_x, min_y, z0),
        Point3D(max_x, min_y, z0),
        Point3D(max_x, max_y, z0),
    )
    cap_u = f"[1 0 0 0] {scale}"
    cap_v = f"[0 -1 0 0] {scale}"
    sides: list[Side] = [
        Side(int(side_ids[0]), top_plane, material, uaxis=cap_u, vaxis=cap_v),
        Side(int(side_ids[1]), bot_plane, material, uaxis=cap_u, vaxis=cap_v),
    ]
    v_vert = f"[0 0 -1 0] {scale}"
    for i in range(k):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % k]
        dx = bx - ax
        dy = by - ay
        elen = math.hypot(dx, dy)
        if elen <= 1e-6:
            tx, ty = 1.0, 0.0
        else:
            tx, ty = dx / elen, dy / elen
        # (B_bot, A_bot, A_top) -> cross product points inward (-dy, +dx, 0) for CCW ring
        plane = (Point3D(bx, by, z0), Point3D(ax, ay, z0), Point3D(ax, ay, z1))
        u_side = f"[{tx:.6f} {ty:.6f} 0 0] {scale}"
        sides.append(Side(int(side_ids[2 + i]), plane, material, uaxis=u_side, vaxis=v_vert))
    return Solid(vmf_id=int(solid_id), sides=tuple(sides))
