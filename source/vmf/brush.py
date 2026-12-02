"""Construction of axis-aligned VMF world brushes."""

from __future__ import annotations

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
