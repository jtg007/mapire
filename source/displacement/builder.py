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
SLOPE_COMPENSATION_MIN_SLOPE = 0.28
SLOPE_COMPENSATION_MAX_STRETCH = 8.0
DEFAULT_BASE_BRUSH_DEPTH_HU = 16.0
NON_DISPLACEMENT_MATERIAL = "tools/toolsnodraw"


def displacement_normal_diagnostics(tile: DisplacementTile) -> tuple[int, float]:
    """Return ``(degenerate_triangle_count, min_triangle_normal_z)`` for one displacement tile.

    Checks both diagonal splits of every sub-quad so folded, zero-area, or inverted-normal
    triangles that cause pitch-black VRAD lightmap holes are detected deterministically.
    """

    z = np.asarray(tile.absolute_z_hu, dtype=np.float64)
    dim = int(z.shape[0])
    if dim < 2:
        return (0, 1.0)
    dx = (float(tile.max_x_hu) - float(tile.min_x_hu)) / float(dim - 1)
    dy = (float(tile.max_y_hu) - float(tile.min_y_hu)) / float(dim - 1)
    if dx <= 0.0 or dy <= 0.0:
        return ((dim - 1) * (dim - 1) * 2, 0.0)

    z00 = z[:-1, :-1]
    z10 = z[:-1, 1:]
    z01 = z[1:, :-1]
    z11 = z[1:, 1:]

    # Four triangles covering both possible VBSP diagonals (all wound CCW looking from +Z):
    #   (00, 10, 11): e1=(dx, 0, z10-z00), e2=(dx, dy, z11-z00) -> n = (-dy*(z10-z00), -dx*(z11-z10), dx*dy)
    #   (00, 11, 01): e1=(dx, dy, z11-z00), e2=(0, dy, z01-z00) -> n = (-dy*(z11-z01), -dx*(z01-z00), dx*dy)
    #   (00, 10, 01): e1=(dx, 0, z10-z00), e2=(0, dy, z01-z00)  -> n = (-dy*(z10-z00), -dx*(z01-z00), dx*dy)
    #   (10, 11, 01): e1=(0, dy, z11-z10), e2=(-dx, dy, z01-z10)-> n = (-dy*(z11-z01), -dx*(z11-z10), dx*dy)
    nz_raw = dx * dy
    degenerate = 0
    min_nz = 1.0
    for nx, ny in (
        (-dy * (z10 - z00), -dx * (z11 - z10)),
        (-dy * (z11 - z01), -dx * (z01 - z00)),
        (-dy * (z10 - z00), -dx * (z01 - z00)),
        (-dy * (z11 - z01), -dx * (z11 - z10)),
    ):
        mag = np.sqrt(nx * nx + ny * ny + nz_raw * nz_raw)
        valid = np.isfinite(mag) & (mag > 1e-6)
        nz = np.where(valid, nz_raw / np.maximum(mag, 1e-6), 0.0)
        degenerate += int(np.count_nonzero(~valid | (nz <= 1e-4)))
        if nz.size:
            min_nz = min(min_nz, float(nz.min()))
    return (degenerate, min_nz)


def slope_texture_axes(tile: DisplacementTile) -> tuple[str, str]:
    """Wall-aligned ``(uaxis, vaxis)`` for steep cliff tiles; canonical axes for flat/gentle tiles.

    Uses per-cell steepness-weighted gradients (instead of simple edge averages that cancel out
    across ridges or curved cliff corners) to orient ``uaxis`` horizontally along the cliff
    contour and ``vaxis`` along the steepest fall line with arc-length stretch compensation so
    tall rock walls avoid vertical "chewing-gum" UV stretching.
    """

    z = np.asarray(tile.absolute_z_hu, dtype=np.float64)
    dim = int(z.shape[0])
    width = float(tile.max_x_hu) - float(tile.min_x_hu)
    height = float(tile.max_y_hu) - float(tile.min_y_hu)
    if dim < 2 or width <= 0.0 or height <= 0.0:
        return f"[1 0 0 0] {BASE_TEXTURE_SCALE}", f"[0 -1 0 0] {BASE_TEXTURE_SCALE}"

    dx = width / float(dim - 1)
    dy = height / float(dim - 1)
    gy, gx = np.gradient(z, dy, dx)
    cell_slope = np.hypot(gx, gy)

    # Mean tile slope plus steep-cell percentile so partial cliff tiles still get wall-safe UVs.
    edge_gx = float(z[:, -1].mean() - z[:, 0].mean()) / width
    edge_gy = float(z[-1, :].mean() - z[0, :].mean()) / height
    edge_slope = math.hypot(edge_gx, edge_gy)
    p75_slope = float(np.percentile(cell_slope, 75.0))
    effective_slope = max(edge_slope, 0.85 * p75_slope)

    if effective_slope < SLOPE_COMPENSATION_MIN_SLOPE:
        return f"[1 0 0 0] {BASE_TEXTURE_SCALE}", f"[0 -1 0 0] {BASE_TEXTURE_SCALE}"

    # Dominant wall normal direction in XY weighted by squared steepness so steep faces govern.
    weights = cell_slope * cell_slope
    w_sum = float(weights.sum())
    if w_sum > 1e-9:
        wx = float((gx * weights).sum()) / w_sum
        wy = float((gy * weights).sum()) / w_sum
    else:
        wx, wy = edge_gx, edge_gy
    dir_mag = math.hypot(wx, wy)
    if dir_mag < 1e-4:
        # Symmetric ridge/saddle: use principal gradient axis via structure tensor so V still aligns to wall.
        sxx = float((gx * gx).sum())
        syy = float((gy * gy).sum())
        sxy = float((gx * gy).sum())
        theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        down_x, down_y = math.cos(theta), math.sin(theta)
    else:
        down_x, down_y = wx / dir_mag, wy / dir_mag

    # Snap nearly axis-aligned cliff walls cleanly to reduce micro-rotation seams between wall tiles.
    stretch = min(math.sqrt(1.0 + effective_slope * effective_slope), SLOPE_COMPENSATION_MAX_STRETCH)
    return (
        f"[{-down_y:.4f} {down_x:.4f} 0 0] {BASE_TEXTURE_SCALE}",
        f"[{down_x:.4f} {down_y:.4f} 0 0] {BASE_TEXTURE_SCALE / stretch:.4f}",
    )


def build_terrain_solid(
    tile: DisplacementTile,
    *,
    ids: DeterministicIdAllocator,
    material: str,
    base_brush_depth_hu: float = DEFAULT_BASE_BRUSH_DEPTH_HU,
    compensate_slope_texture: bool = True,
    non_displacement_material: str = NON_DISPLACEMENT_MATERIAL,
    z_offset_hu: float = 0.0,
) -> Solid:
    """Create one Z=``z_offset_hu`` underlay and its heightfield displacement top.

    The six planes use the inward-facing Source brush winding verified by the
    local Empires VBSP against the successful V1 ``flat_test`` fixture.  The
    displacement's ``startposition`` remains its SW top corner at
    ``Z = z_offset_hu`` and sampled rows run south → north.  With the vertical
    normal ``(0, 0, 1)``, Source Engine reconstructs every vertex at
    ``world_z = start_position.z + distance = z_offset_hu + heightfield_z``
    while keeping ``displacement.distances`` equal to ``tile.absolute_z_hu``.

    ``base_brush_depth_hu`` is an explicit caller-controlled geometric depth,
    not a claimed Source/Empires engine limit.
    """

    depth = float(base_brush_depth_hu)
    if depth <= 0.0:
        raise ValueError("base_brush_depth_hu must be > 0")
    top_z = float(z_offset_hu)
    if not math.isfinite(top_z):
        raise ValueError("z_offset_hu must be finite")
    bottom_z = top_z - depth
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
        side_material = material if attached_displacement is not None else non_displacement_material
        sides.append(
            Side(
                vmf_id=ids.allocate(), plane=plane, material=side_material,
                uaxis=uaxis, vaxis=vaxis, displacement=attached_displacement,
            )
        )
    sides = tuple(sides)
    return Solid(vmf_id=solid_id, sides=sides)
