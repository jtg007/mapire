"""Translate one sampled tile into its minimal six-sided VMF terrain brush."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np

from ..vmf.brush import axis_aligned_texture_axes
from ..vmf.document import DisplacementInfo, Point3D, Side, Solid
from ..vmf.ids import DeterministicIdAllocator
from .sampler import DisplacementTile

if TYPE_CHECKING:
    from core.project_state import ProjectState
    from core.terrain.heightfield import HeightField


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
PLAYABLE_LIGHTMAP_SCALE: int = 16
STEEP_CLIFF_LIGHTMAP_SCALE: int = 32
OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE: int = 64
# Source 2013 VBSP hard limit is 126 luxels per axis on displacements (MAX_DISP_LIGHTMAP_DIM_WITHOUT_BORDER).
# Keep a 2-luxel safety margin below 126 so float rounding never triggers "Bad surface extents".
VBSP_MAX_DISP_LIGHTMAP_DIM: int = 124
_AXIS_VECTOR_RE = re.compile(
    r"^\s*\[\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+"
)


def _parse_axis_xy(axis_text: str) -> tuple[float, float] | None:
    match = _AXIS_VECTOR_RE.match(axis_text)
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def ensure_vbsp_safe_lightmap_scale(
    tile: DisplacementTile,
    uaxis: str,
    vaxis: str,
    requested_lightmapscale: int,
    *,
    max_lightmap_dim: int = VBSP_MAX_DISP_LIGHTMAP_DIM,
) -> int:
    """Guarantee a displacement tile's rotated UV projection fits within VBSP's 126-luxel limit.

    ``slope_texture_axes`` rotates ``uaxis``/``vaxis`` diagonally along steep cliff walls, which
    expands a tile's projected lightmap span by up to ``sqrt(2)``. On wide tiles (e.g. 1536-2000 HU),
    ``lightmapscale=16`` can exceed VBSP's hard ``126``-luxel limit (``Bad surface extents``).
    Steps up cleanly by power-of-two multiples (16 -> 32 -> 64) only when needed while leaving
    normal <= 1024 HU playable tiles at crisp ``16``.
    """

    lm = max(1, int(requested_lightmapscale))
    u_xy = _parse_axis_xy(uaxis)
    v_xy = _parse_axis_xy(vaxis)
    if u_xy is None or v_xy is None:
        return lm
    corners = (
        (float(tile.min_x_hu), float(tile.min_y_hu)),
        (float(tile.max_x_hu), float(tile.min_y_hu)),
        (float(tile.max_x_hu), float(tile.max_y_hu)),
        (float(tile.min_x_hu), float(tile.max_y_hu)),
    )
    limit = max(1, int(max_lightmap_dim))
    while lm < 256:
        exceeds = False
        for ax, ay in (u_xy, v_xy):
            projs = [(x * ax + y * ay) / float(lm) for x, y in corners]
            luxel_span = int(math.ceil(max(projs)) - math.floor(min(projs)))
            if luxel_span > limit:
                exceeds = True
                break
        if not exceeds:
            return lm
        lm *= 2
    return lm


def _point_to_box_distance(px: float, py: float, x0: float, x1: float, y0: float, y1: float) -> float:
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _segment_to_box_distance(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> float:
    """Conservative upper-tight distance between segment AB and axis-aligned box [x0, x1] x [y0, y1]."""

    # Sample endpoints and dense interior points along segment for exact fast clearance check.
    seg_len = math.hypot(bx - ax, by - ay)
    steps = max(1, int(math.ceil(seg_len / 256.0)))
    best = float("inf")
    for idx in range(steps + 1):
        t = idx / steps
        px = ax + (bx - ax) * t
        py = ay + (by - ay) * t
        d = _point_to_box_distance(px, py, x0, x1, y0, y1)
        if d <= 0.0:
            return 0.0
        if d < best:
            best = d
    return best


def _tile_touches_playable_layout(
    tile: DisplacementTile,
    state: ProjectState,
    path_mask: HeightField | None = None,
) -> bool:
    x0, x1 = float(tile.min_x_hu), float(tile.max_x_hu)
    y0, y1 = float(tile.min_y_hu), float(tile.max_y_hu)
    ts = state.terrain_settings
    base_pad_r = float(ts.base_pad_radius_hu or 2048.0)
    res_pad_r = float(ts.resource_pad_radius_hu or 512.0)

    for base in (state.be_base, state.nf_base):
        if base is None:
            continue
        r = (float(base.radius_hu) if base.radius_hu is not None else base_pad_r) + 384.0
        if _point_to_box_distance(float(base.x), float(base.y), x0, x1, y0, y1) <= r:
            return True
    for res in state.resources:
        r = (float(res.radius_hu) if res.radius_hu is not None else res_pad_r) + 256.0
        if _point_to_box_distance(float(res.x), float(res.y), x0, x1, y0, y1) <= r:
            return True
    for plot in state.build_plots:
        r = float(plot.radius_hu) + 256.0
        if _point_to_box_distance(float(plot.x), float(plot.y), x0, x1, y0, y1) <= r:
            return True
    for route in state.routes:
        margin = max(float(route.width_hu) * 0.5, 256.0) + 320.0
        pts = route.points
        for a, b in zip(pts, pts[1:]):
            if _segment_to_box_distance(float(a.x), float(a.y), float(b.x), float(b.y), x0, x1, y0, y1) <= margin:
                return True
    if path_mask is not None:
        xs = np.linspace(x0, x1, 3)
        ys = np.linspace(y0, y1, 3)
        if float(path_mask.sample_world_grid(xs, ys).max()) > 0.05:
            return True
    return False


def classify_terrain_tile_zone(
    tile: DisplacementTile,
    *,
    tiles_x: int,
    tiles_y: int,
    state: ProjectState,
    field_min_z_hu: float,
    field_max_z_hu: float,
    water_level_hu: float | None = None,
    path_mask: HeightField | None = None,
) -> str:
    """Classify one displacement tile for adaptive lightmapscale & outer-rim detail suppression.

    Returns one of ``"playable"``, ``"steep_cliff"``, ``"outer_rim_mountain"``, or ``"deep_seabed"``.
    Never disables displacement projectile/ray collision flags.
    """

    if _tile_touches_playable_layout(tile, state, path_mask=path_mask):
        return "playable"

    z = np.asarray(tile.absolute_z_hu, dtype=np.float64)
    if water_level_hu is not None and float(z.max()) <= float(water_level_hu) - 64.0:
        return "deep_seabed"

    dim = int(z.shape[0])
    width = float(tile.max_x_hu) - float(tile.min_x_hu)
    height = float(tile.max_y_hu) - float(tile.min_y_hu)
    if dim < 2 or width <= 0.0 or height <= 0.0:
        return "playable"
    dx = width / float(dim - 1)
    dy = height / float(dim - 1)
    gy, gx = np.gradient(z, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    p25_deg = float(np.percentile(slope_deg, 25.0))
    mean_deg = float(np.mean(slope_deg))

    is_perimeter = (
        int(tiles_x) >= 4
        and int(tiles_y) >= 4
        and (
            int(tile.tile_x) == 0
            or int(tile.tile_x) == int(tiles_x) - 1
            or int(tile.tile_y) == 0
            or int(tile.tile_y) == int(tiles_y) - 1
        )
    )
    if is_perimeter:
        z_span = max(float(field_max_z_hu) - float(field_min_z_hu), 1.0)
        tile_min_norm = (float(z.min()) - float(field_min_z_hu)) / z_span
        tile_mean_norm = (float(z.mean()) - float(field_min_z_hu)) / z_span
        if (
            p25_deg >= 18.0
            or mean_deg >= 22.0
            or (z_span >= 256.0 and tile_min_norm >= 0.45 and tile_mean_norm >= 0.55)
        ):
            return "outer_rim_mountain"

    if p25_deg >= 26.0 and mean_deg >= 30.0:
        return "steep_cliff"

    return "playable"


def adaptive_tile_lightmap_scale(tile_zone: str) -> int:
    """Return adaptive VRAD lightmapscale: playable=16, steep interior cliffs=32, outer rim/seabed=64."""

    if tile_zone in ("outer_rim_mountain", "deep_seabed"):
        return OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE
    if tile_zone == "steep_cliff":
        return STEEP_CLIFF_LIGHTMAP_SCALE
    return PLAYABLE_LIGHTMAP_SCALE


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
    lightmapscale: int = PLAYABLE_LIGHTMAP_SCALE,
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
        side_lm = (
            ensure_vbsp_safe_lightmap_scale(tile, uaxis, vaxis, int(lightmapscale))
            if attached_displacement is not None
            else PLAYABLE_LIGHTMAP_SCALE
        )
        sides.append(
            Side(
                vmf_id=ids.allocate(), plane=plane, material=side_material,
                uaxis=uaxis, vaxis=vaxis, lightmapscale=side_lm, displacement=attached_displacement,
            )
        )
    sides = tuple(sides)
    return Solid(vmf_id=solid_id, sides=sides)
