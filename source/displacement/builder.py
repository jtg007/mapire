"""Translate one sampled tile into its minimal six-sided VMF terrain brush."""

from __future__ import annotations

import math

import numpy as np

from ..vmf.brush import axis_aligned_texture_axes
from ..vmf.document import DisplacementInfo, Point3D, Side, Solid
from ..vmf.ids import DeterministicIdAllocator
from .sampler import DisplacementTile


def _vertical_normals(dimension: int) -> tuple[tuple[Point3D, ...], ...]:
    normal = Point3D(0.0, 0.0, 1.0)
    return tuple(tuple(normal for _ in range(dimension)) for _ in range(dimension))


# D-114/D-115: displacement texture coordinates are interpolated from the flat base face, so a steep tile
# stretches its texture by sqrt(1 + slope^2) along the downhill direction.  Below this mean slope
# (~8.5 degrees) the default axes are kept; above it the axes are rotated to the downhill direction and
# the downhill texel rate is raised by the stretch factor (capped).  The VMF scale is world units PER TEXEL,
# so a denser texture needs a SMALLER scale: BASE / stretch (D-114 multiplied and made walls worse).
BASE_TEXTURE_SCALE = 0.25
SLOPE_COMPENSATION_MIN_SLOPE = 0.15
SLOPE_COMPENSATION_MAX_STRETCH = 8.0


def slope_texture_axes(tile: DisplacementTile) -> tuple[str, str]:
    """``(uaxis, vaxis)`` for the displacement face; default axes for flat tiles."""

    z = np.asarray(tile.absolute_z_hu, dtype=float)
    width = tile.max_x_hu - tile.min_x_hu
    height = tile.max_y_hu - tile.min_y_hu
    gradient_x = float(z[:, -1].mean() - z[:, 0].mean()) / width
    gradient_y = float(z[-1, :].mean() - z[0, :].mean()) / height
    slope = math.hypot(gradient_x, gradient_y)
    if slope < SLOPE_COMPENSATION_MIN_SLOPE:
        return f"[1 0 0 0] {BASE_TEXTURE_SCALE}", f"[0 -1 0 0] {BASE_TEXTURE_SCALE}"
    down_x, down_y = gradient_x / slope, gradient_y / slope
    stretch = min(math.sqrt(1.0 + slope * slope), SLOPE_COMPENSATION_MAX_STRETCH)
    return (
        f"[{-down_y:.4f} {down_x:.4f} 0 0] {BASE_TEXTURE_SCALE}",
        f"[{down_x:.4f} {down_y:.4f} 0 0] {BASE_TEXTURE_SCALE / stretch:.4f}",
    )


def build_terrain_solid(
    tile: DisplacementTile,
    *,
    ids: DeterministicIdAllocator,
    material: str,
    base_brush_depth_hu: float,
    compensate_slope_texture: bool = True,
) -> Solid:
    """Create one Z=0 underlay and its absolute-height displacement top.

    The six planes use the inward-facing Source brush winding verified by the
    local Empires VBSP against the successful V1 ``flat_test`` fixture.  The
    displacement's ``startposition`` remains its SW point and sampled rows run
    south → north.  The height distances therefore reconstruct directly to the
    original absolute World-HU values with the tested vertical normal
    ``(0, 0, 1)``.

    ``base_brush_depth_hu`` is an explicit caller-controlled geometric depth,
    not a claimed Source/Empires engine limit.
    """

    depth = float(base_brush_depth_hu)
    if depth <= 0.0:
        raise ValueError("base_brush_depth_hu must be > 0")
    top_z = 0.0
    bottom_z = -depth
    southwest_top = Point3D(tile.min_x_hu, tile.min_y_hu, top_z)
    southeast_top = Point3D(tile.max_x_hu, tile.min_y_hu, top_z)
    northeast_top = Point3D(tile.max_x_hu, tile.max_y_hu, top_z)
    northwest_top = Point3D(tile.min_x_hu, tile.max_y_hu, top_z)
    southwest_bottom = Point3D(tile.min_x_hu, tile.min_y_hu, bottom_z)
    southeast_bottom = Point3D(tile.max_x_hu, tile.min_y_hu, bottom_z)
    northeast_bottom = Point3D(tile.max_x_hu, tile.max_y_hu, bottom_z)
    northwest_bottom = Point3D(tile.min_x_hu, tile.max_y_hu, bottom_z)
    dimension = tile.sample_dimension
    alphas = (
        tuple(tuple(int(value) for value in row) for row in tile.alpha_0_255)
        if tile.alpha_0_255 is not None
        else None
    )
    displacement = DisplacementInfo(
        power=tile.power,
        start_position=southwest_top,
        normals=_vertical_normals(dimension),
        distances=tuple(tuple(float(value) for value in row) for row in tile.absolute_z_hu),
        alphas=alphas,
    )
    solid_id = ids.allocate()
    side_specs = (
        ((northwest_top, northeast_top, southeast_top), displacement),
        ((southwest_bottom, southeast_bottom, northeast_bottom), None),
        ((northwest_top, southwest_top, southwest_bottom), None),
        ((northeast_bottom, southeast_bottom, southeast_top), None),
        ((northeast_top, northwest_top, northwest_bottom), None),
        ((southeast_bottom, southwest_bottom, southwest_top), None),
    )
    top_axes = slope_texture_axes(tile) if compensate_slope_texture else None
    sides = []
    for plane, attached_displacement in side_specs:
        if top_axes is not None and attached_displacement is not None:
            uaxis, vaxis = top_axes
        else:
            uaxis, vaxis = axis_aligned_texture_axes(plane, BASE_TEXTURE_SCALE)
        sides.append(
            Side(
                vmf_id=ids.allocate(), plane=plane, material=material,
                uaxis=uaxis, vaxis=vaxis, displacement=attached_displacement,
            )
        )
    sides = tuple(sides)
    return Solid(vmf_id=solid_id, sides=sides)
