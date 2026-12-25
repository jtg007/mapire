"""Build a sealed 1:16 3D-skybox mountain ring, chamber, and ``sky_camera``.

All coordinates are validated to stay strictly inside the Source world bounds
(±16384 HU with safety margin) and cleanly below the main world hull without
touching it.  3D-skybox displacements use ``power 2``, coarse ``lightmapscale``,
and disabled collision flags (``2 | 4 | 8 = 14``) to keep VVIS, VRAD, and
physics-terrain overhead minimal.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np

from core.skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    sun_fog_direction,
)
from core.terrain.canyon import VistaOpening
from core.terrain.heightfield import HeightField
from core.terrain.skybox_ring import (
    SKYBOX_PROP_MAX_CONVEXITY_HU,
    SKYBOX_PROP_MAX_SLOPE_DEGREES,
    SkyboxPropPlacement,
    SkyboxRingResult,
    SkyboxRingSettings,
    SkyboxRingTile,
    generate_skybox_ring,
    procedural_vista_openings,
)

from .errors import SourceExportError
from .material_catalog import MaterialCatalog
from .skybox_2d import resolve_skybox_horizon_color
from .skybox_fade import build_skybox_fade_overlays, generate_skybox_fade_vtf_bytes, skybox_fade_vmt_text
from .water_cubemap import (
    build_cheap_skybox_water_vmt_text,
    generate_water_cubemap_vtf_bytes,
    skybox_water_material_name_for,
    water_cubemap_texture_name,
)
from .terrain_materials import (
    LEGACY_STOCK_SKYBOX_MATERIAL,
    ORIGINAL_CLIFF_GRASS_MATERIAL,
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    register_dynamic_terrain_material,
    register_dynamic_terrain_vtf,
    resolve_skybox_3d_material,
    skybox_forest_material_for,
)
from .vmf.brush import axis_aligned_texture_axes, box_solid
from .vmf.document import DisplacementInfo, Point3D, Side, Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float
from .world_hull import (
    HULL_CEILING_CLEARANCE_HU,
    HULL_FLOOR_CLEARANCE_HU,
    HULL_THICKNESS_HU,
    SOURCE_MAX_COORD_HU,
)

SKYBOX_SCALE = 16.0
# Source dispinfo collision-disable bitmask:
#   2 = NO_PHYSICS_COLL, 4 = NO_HULL_COLL, 8 = NO_RAY_COLL
DISP_FLAGS_NO_COLLISION = 14
# Ring-tiered 1:16 skybox lightmap scales:
# Ring 1 sits right on the map border -> scale 4 (4 * 16 = 64 world HU/luxel, matching gm_fork & avoiding
# the 64x shadow-resolution jump of 64 * 16 = 1024 HU/luxel); Ring 2 -> 16 (256 world HU/luxel);
# outer Ring 3 -> 64 (fast VRAD on far horizon peaks).
SKYBOX_INNER_LIGHTMAP_SCALE = 4
SKYBOX_MID_LIGHTMAP_SCALE = 16
SKYBOX_LIGHTMAP_SCALE = 64
# In 1:16 space, 0.25 / 16 = 0.015625 matches the main map's 0.25 texel density 1:1
# along Ring 1 (the seam transition strip), stepping smoothly through 0.03125 on Ring 2
# to 0.0625 on Ring 3+ for grand distant alpine silhouettes without high-frequency tiling.
SKYBOX_INNER_TEXTURE_SCALE = 0.25 / SKYBOX_SCALE
SKYBOX_MID_TEXTURE_SCALE = 0.5 / SKYBOX_SCALE
SKYBOX_TEXTURE_SCALE = 0.0625
SKYBOX_BASE_BRUSH_DEPTH_HU = 64.0
SKYBOX_CHAMBER_WALL_THICKNESS_HU = 64.0
SKYBOX_CHAMBER_XY_MARGIN_HU = 256.0
SKYBOX_CHAMBER_FLOOR_MARGIN_HU = 256.0
SKYBOX_CHAMBER_CEILING_MARGIN_HU = 1024.0
WORLD_BOUND_HU = 16384.0
WORLD_BOUND_MARGIN_HU = 256.0
HULL_SEPARATION_MARGIN_HU = 256.0

_SKY = "tools/toolsskybox"
_NODRAW = "tools/toolsnodraw"
SKYBOX_TERRAIN_MATERIAL = SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL

_RAPPE_SKY = "models/custom/rappe/props_foliage/trees/"
# Verified 1:16 Empires skybox conifers (Ring 1 near crest) and billboard tree-cards (mid/distant slopes).
SKYBOX_TREE_MODELS: tuple[str, ...] = (
    _RAPPE_SKY + "rappe_fir01_skybox.mdl",
    _RAPPE_SKY + "rappe_fir03_skybox.mdl",
    _RAPPE_SKY + "rappe_pine01_skybox.mdl",
    _RAPPE_SKY + "rappe_pine02_skybox.mdl",
)
SKYBOX_CARD_MODELS: tuple[str, ...] = (
    _RAPPE_SKY + "rappe_fir01_skybox_cheap.mdl",
    _RAPPE_SKY + "rappe_fir02_skybox_cheap.mdl",
    _RAPPE_SKY + "rappe_fir03_skybox_cheap.mdl",
    _RAPPE_SKY + "rappe_pine01_skybox_cheap.mdl",
    _RAPPE_SKY + "rappe_pine02_skybox_cheap.mdl",
)
SKYBOX_TREE_SLOT_COUNT = 4
SKYBOX_CARD_SLOT_COUNT = 5


def resolve_skybox_prop_model(kind: str, variant: int) -> str:
    """Resolve 3D-skybox prop ``variant`` against fixed immutable slot counts."""

    if kind == "skybox_tree":
        limit = min(SKYBOX_TREE_SLOT_COUNT, len(SKYBOX_TREE_MODELS))
        return SKYBOX_TREE_MODELS[int(variant) % max(1, limit)]
    limit = min(SKYBOX_CARD_SLOT_COUNT, len(SKYBOX_CARD_MODELS))
    return SKYBOX_CARD_MODELS[int(variant) % max(1, limit)]


def skybox_material_for(main_material: str, *, catalog: MaterialCatalog | None = None) -> str:
    """Return a shader-matched, detail-free 3D-skybox material for any chosen terrain material."""

    if main_material.strip().lower() in (
        ORIGINAL_CLIFF_GRASS_MATERIAL,
        SEAMLESS_CLIFF_GRASS_MATERIAL,
        LEGACY_STOCK_SKYBOX_MATERIAL,
        SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    ):
        return SKYBOX_TERRAIN_MATERIAL
    return resolve_skybox_3d_material(main_material, catalog=catalog)


@dataclass(frozen=True)
class Skybox3DGeometry:
    """Sealed 3D-skybox solids, ``sky_camera`` entity, skybox props, and measured bounds."""

    solids: tuple[Solid, ...]
    sky_camera: VMFEntity
    displacement_count: int
    chamber_brush_count: int
    sky_camera_z_hu: float
    chamber_bounds_hu: tuple[float, float, float, float, float, float]  # min_x, max_x, min_y, max_y, min_z, max_z
    ring: SkyboxRingResult
    prop_entities: tuple[VMFEntity, ...] = ()
    fade_overlays: tuple[VMFEntity, ...] = ()
    underlay_brush_count: int = 0
    cloud_sea_entities: tuple[VMFEntity, ...] = ()
    cloud_sea_half_extent_hu: float = 0.0


def _vertical_normals(dimension: int) -> tuple[tuple[Point3D, ...], ...]:
    normal = Point3D(0.0, 0.0, 1.0)
    return tuple(tuple(normal for _ in range(dimension)) for _ in range(dimension))


def _build_skybox_displacement_solid(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    base_z: float,
    distances_z: tuple[tuple[float, ...], ...],
    alphas: tuple[tuple[int, ...], ...],
    *,
    ids: DeterministicIdAllocator,
    material: str,
    visgroup_id: int | None,
    texture_scale: float,
    lightmapscale: int,
    flags: int,
    power: int | None = None,
) -> Solid:
    top_z = base_z
    bottom_z = base_z - SKYBOX_BASE_BRUSH_DEPTH_HU
    sw_top = Point3D(min_x, min_y, top_z)
    se_top = Point3D(max_x, min_y, top_z)
    ne_top = Point3D(max_x, max_y, top_z)
    nw_top = Point3D(min_x, max_y, top_z)
    sw_bot = Point3D(min_x, min_y, bottom_z)
    se_bot = Point3D(max_x, min_y, bottom_z)
    ne_bot = Point3D(max_x, max_y, bottom_z)
    nw_bot = Point3D(min_x, max_y, bottom_z)

    dim = len(distances_z)
    resolved_power = power if power is not None else (3 if dim == 9 else (4 if dim == 17 else 2))
    displacement = DisplacementInfo(
        power=resolved_power,
        start_position=sw_top,
        normals=_vertical_normals(dim),
        distances=distances_z,
        flags=flags,
        alphas=alphas,
    )
    solid_id = ids.allocate()
    side_specs = (
        ((nw_top, ne_top, se_top), material, displacement),
        ((sw_bot, se_bot, ne_bot), _NODRAW, None),
        ((nw_top, sw_top, sw_bot), _NODRAW, None),
        ((ne_bot, se_bot, se_top), _NODRAW, None),
        ((ne_top, nw_top, nw_bot), _NODRAW, None),
        ((se_bot, sw_bot, sw_top), _NODRAW, None),
    )
    sides = []
    for plane, side_mat, disp in side_specs:
        scale = texture_scale if disp is not None else 0.25
        uaxis, vaxis = axis_aligned_texture_axes(plane, scale)
        sides.append(
            Side(
                vmf_id=ids.allocate(),
                plane=plane,
                material=side_mat,
                uaxis=uaxis,
                vaxis=vaxis,
                lightmapscale=lightmapscale,
                displacement=disp,
            )
        )
    return Solid(vmf_id=solid_id, sides=tuple(sides), visgroup_id=visgroup_id)


def _build_chamber_box(
    ids: DeterministicIdAllocator,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    min_z: float,
    max_z: float,
    *,
    visgroup_id: int | None,
) -> tuple[Solid, ...]:
    """Create a 6-brush hollow sealed ``tools/toolsskybox`` chamber."""

    t = SKYBOX_CHAMBER_WALL_THICKNESS_HU
    outer_min_x, outer_max_x = min_x - t, max_x + t
    outer_min_y, outer_max_y = min_y - t, max_y + t
    boxes = (
        # Floor & ceiling span full outer XY so corners are completely sealed.
        (outer_min_x, outer_max_x, outer_min_y, outer_max_y, min_z - t, min_z),
        (outer_min_x, outer_max_x, outer_min_y, outer_max_y, max_z, max_z + t),
        # West & east walls span full outer Y between floor and ceiling.
        (outer_min_x, min_x, outer_min_y, outer_max_y, min_z, max_z),
        (max_x, outer_max_x, outer_min_y, outer_max_y, min_z, max_z),
        # South & north walls fit between west and east walls.
        (min_x, max_x, outer_min_y, min_y, min_z, max_z),
        (min_x, max_x, max_y, outer_max_y, min_z, max_z),
    )
    solids: list[Solid] = []
    for x0, x1, y0, y1, z0, z1 in boxes:
        first_id = ids.allocate()
        for _ in range(6):
            ids.allocate()
        solid = box_solid(
            next_id=first_id,
            min_x_hu=x0,
            max_x_hu=x1,
            min_y_hu=y0,
            max_y_hu=y1,
            min_z_hu=z0,
            max_z_hu=z1,
            material=_SKY,
        )
        solids.append(replace(solid, visgroup_id=visgroup_id))
    return tuple(solids)


def _ring_lightmap_scale(ring_index: int, outer_scale: int) -> int:
    """Select world-space-matched lightmapscale per 1:16 skybox ring (4 -> 16 -> 64)."""

    outer = max(4, int(outer_scale))
    if ring_index == 1:
        return min(outer, max(4, outer // 16))
    if ring_index == 2:
        return min(outer, max(8, outer // 4))
    return outer


def _ring_texture_scale(ring_index: int, outer_scale: float, inner_scale: float | None) -> float:
    """Select UV scale per ring so Ring 1 matches the main map's 1:16 cliff texel density."""

    if inner_scale is None:
        if ring_index == 1:
            return min(outer_scale, SKYBOX_INNER_TEXTURE_SCALE)
        if ring_index == 2:
            return min(outer_scale, SKYBOX_MID_TEXTURE_SCALE)
        return outer_scale
    if ring_index == 1:
        return inner_scale
    if ring_index == 2:
        return math.sqrt(inner_scale * outer_scale)
    return outer_scale


def compute_skybox_blend_alphas(
    tile: SkyboxRingTile,
    *,
    flat_slope_deg: float = 16.0,
    steep_slope_deg: float = 30.0,
    open_sea: bool = False,
    water_level_hu: float | None = None,
    timberline_z_hu: float | None = None,
    forest_tile: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Compute slope-driven blend alpha (0 = grass/ground, 255 = rock) for one skybox tile.

    Uses ``tile.normals`` when present so adjacent tiles share identical seam alpha values,
    falling back to finite-difference tile slopes otherwise.  On dry Ring 2/3 forested tiles
    (``forest_tile=True``), vertices below ``water_level_hu + 64`` or above the alpine
    ``timberline_z_hu`` transition cleanly to rock (``255``) so neither submerged seabeds nor
    bare mountain peaks spawn stray conifer sprites.
    """

    base_alpha = np.asarray(tile.alpha_0_255, dtype=np.float64)
    heights = np.asarray(tile.heights_hu, dtype=np.float64)
    dim = int(base_alpha.shape[0])
    steps = max(dim - 1, 1)
    if tile.normals is not None and tile.normals.shape == (dim, dim, 3):
        merged = base_alpha.copy()
    else:
        dx = max((tile.max_x_hu - tile.min_x_hu) / float(steps), 1.0)
        dy = max((tile.max_y_hu - tile.min_y_hu) / float(steps), 1.0)
        gy, gx = np.gradient(heights, dy, dx)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

        span = max(float(steep_slope_deg) - float(flat_slope_deg), 1e-3)
        t = np.clip((slope_deg - float(flat_slope_deg)) / span, 0.0, 1.0)
        slope_alpha = (t * t * (3.0 - 2.0 * t)) * 255.0

        if open_sea:
            merged = np.where(base_alpha <= 0.5, 0.0, np.maximum(base_alpha, slope_alpha * 0.94))
        else:
            merged = np.maximum(base_alpha, slope_alpha)

    if forest_tile:
        # Never allow detail sprites on or near the waterline/seabed.
        if water_level_hu is not None:
            wl = float(water_level_hu)
            shore_t = np.clip((wl + 96.0 - heights) / 64.0, 0.0, 1.0)
            merged = np.maximum(merged, shore_t * 255.0)
        # Alpine elevation timberline: upper rocky peaks stay rugged bare rock (no peak-tip trees).
        if timberline_z_hu is not None:
            tl = float(timberline_z_hu)
            peak_t = np.clip((heights - tl) / 700.0, 0.0, 1.0)
            merged = np.maximum(merged, (peak_t * peak_t * (3.0 - 2.0 * peak_t)) * 255.0)

    rounded = np.clip(np.round(merged), 0.0, 255.0).astype(int)
    return tuple(tuple(int(v) for v in row) for row in rounded)


def is_valid_skybox_tree_site(
    ring: SkyboxRingResult,
    x_hu: float,
    y_hu: float,
    *,
    max_slope_deg: float = SKYBOX_PROP_MAX_SLOPE_DEGREES,
    max_convexity_hu: float = SKYBOX_PROP_MAX_CONVEXITY_HU,
    step_hu: float = 384.0,
) -> bool:
    """Return True iff ``(x_hu, y_hu)`` lies in a gentle hollow/foothill (never a cliff or ridge crest)."""

    h1 = max(float(step_hu), 64.0)
    h2 = h1 * 2.0
    xs = np.array([x_hu, x_hu + h1, x_hu - h1, x_hu, x_hu, x_hu + h2, x_hu - h2, x_hu, x_hu], dtype=np.float64)
    ys = np.array([y_hu, y_hu, y_hu, y_hu + h1, y_hu - h1, y_hu, y_hu, y_hu + h2, y_hu - h2], dtype=np.float64)
    zs = ring.sample_heights(xs, ys)
    zc = float(zs[0])
    gx = (float(zs[1]) - float(zs[2])) / (2.0 * h1)
    gy = (float(zs[3]) - float(zs[4])) / (2.0 * h1)
    slope_deg = math.degrees(math.atan(math.hypot(gx, gy)))
    if slope_deg > float(max_slope_deg):
        return False
    # Discrete Laplacian convexity: positive means site sticks up above neighbors (sharp ridge/peak).
    conv_near = zc - 0.25 * float(zs[1] + zs[2] + zs[3] + zs[4])
    conv_mid = zc - 0.25 * float(zs[5] + zs[6] + zs[7] + zs[8])
    if conv_near > float(max_convexity_hu) or conv_mid > float(max_convexity_hu) * 2.5:
        return False
    return True


def filter_skybox_props(
    ring: SkyboxRingResult,
    props: tuple[SkyboxPropPlacement, ...] | None = None,
    *,
    max_slope_deg: float = SKYBOX_PROP_MAX_SLOPE_DEGREES,
    max_convexity_hu: float = SKYBOX_PROP_MAX_CONVEXITY_HU,
    step_hu: float = 384.0,
) -> tuple[SkyboxPropPlacement, ...]:
    """Filter candidate 3D-skybox trees/cards by both terrain slope and ridge-crest curvature."""

    source = ring.props if props is None else props
    return tuple(
        prop
        for prop in source
        if is_valid_skybox_tree_site(
            ring,
            prop.x_hu,
            prop.y_hu,
            max_slope_deg=max_slope_deg,
            max_convexity_hu=max_convexity_hu,
            step_hu=step_hu,
        )
    )


def _closed_flank_ocean_boxes(
    ring: SkyboxRingResult,
    *,
    water_level_hu: float,
    scale: float,
    open_set: set[str],
    map_half: tuple[float, float],
    inner_bounds: tuple[float, float, float, float],
) -> list[tuple[float, float, float, float]]:
    """Return ``(x0, x1, y0, y1)`` sky-space boxes for sea that continues beside a closed map edge.

    A coastline keeps running past the map corner, so ring tiles next to a closed edge can be seabed up to
    the shoreline.  Without water above them the bare seabed shows as a green wedge on the horizon.
    """

    half_x, half_y = map_half
    min_x, max_x, min_y, max_y = inner_bounds
    wet = [
        (t.min_x_hu / scale, t.max_x_hu / scale, t.min_y_hu / scale, t.max_y_hu / scale)
        for t in ring.tiles
        if float(t.heights_hu.min()) < water_level_hu
    ]
    boxes: list[tuple[float, float, float, float]] = []

    def _span(lo: float, hi: float, intervals: list[tuple[float, float]], from_low: bool, from_high: bool) -> tuple[float, float]:
        """Shrink ``[lo, hi]`` to the wet part that is connected to the open side(s)."""

        if from_low and from_high:
            return lo, hi
        if from_low:
            return lo, min(hi, max((b for _a, b in intervals), default=lo))
        return max(lo, min((a for a, _b in intervals), default=hi)), hi

    south, north, west, east = ("south" in open_set, "north" in open_set, "west" in open_set, "east" in open_set)
    if south or north:
        lo, hi = (-half_y if south else min_y), (half_y if north else max_y)
        for closed, x0, x1 in ((not west, min_x, -half_x), (not east, half_x, max_x)):
            if not closed:
                continue
            side = [(c, d) for a, b, c, d in wet if 0.5 * (a + b) > x0 and 0.5 * (a + b) < x1]
            y0, y1 = _span(lo, hi, side, south, north)
            if y1 - y0 > 1.0:
                boxes.append((x0, x1, y0, y1))
    elif west or east:
        lo, hi = (-half_x if west else min_x), (half_x if east else max_x)
        for y0, y1 in ((min_y, -half_y), (half_y, max_y)):
            side = [(a, b) for a, b, c, d in wet if 0.5 * (c + d) > y0 and 0.5 * (c + d) < y1]
            x0, x1 = _span(lo, hi, side, west, east)
            if x1 - x0 > 1.0:
                boxes.append((x0, x1, y0, y1))
    return boxes


def build_skybox_3d(
    field: HeightField,
    *,
    seed: int,
    ids: DeterministicIdAllocator,
    material: str,
    visgroup_id: int | None,
    fog_enabled: bool,
    fog_color: str,
    fog_start_hu: float,
    fog_end_hu: float,
    ring_settings: SkyboxRingSettings = SkyboxRingSettings(),
    openings: tuple[VistaOpening, ...] = (),
    include_props: bool = True,
    texture_scale: float = SKYBOX_TEXTURE_SCALE,
    inner_texture_scale: float | None = None,
    lightmapscale: int = SKYBOX_LIGHTMAP_SCALE,
    disp_flags: int = DISP_FLAGS_NO_COLLISION,
    catalog: MaterialCatalog | None = None,
    water_level_hu: float | None = None,
    open_water_edges: tuple[str, ...] = (),
    water_material: str | None = None,
    fog_color2: str | None = None,
    fog_blend: bool | None = None,
    fog_dir: str | None = None,
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY,
    sun_yaw_degrees: float | None = None,
    skyname: str | None = None,
    skybox_faces: dict[str, np.ndarray] | None = None,
    skybox_dirs: tuple[str | Path, ...] = (),
    auto_horizon_fog: bool = False,
    auto_vista_openings: bool = False,
    border_alpha_field: HeightField | None = None,
    include_horizon_fade: bool = True,
    include_cloud_abyss_props: bool = True,
    z_offset_hu: float = 0.0,
) -> Skybox3DGeometry:
    """Build the 1:16 3D-skybox ring, sealed chamber, ``sky_camera``, optional ocean plane, and skybox vegetation."""

    z_off = float(z_offset_hu)
    if not math.isfinite(z_off):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be finite", "z_offset_hu")
    shifted_min_z = float(field.values.min()) + z_off
    shifted_max_z = float(field.values.max()) + z_off
    if shifted_min_z < -SOURCE_MAX_COORD_HU or shifted_max_z > SOURCE_MAX_COORD_HU:
        raise SourceExportError(
            "z_offset_out_of_bounds",
            (
                f"Shifted terrain Z [{shifted_min_z:.1f}, {shifted_max_z:.1f}] HU exceeds Source VBSP "
                f"safe bounds ±{SOURCE_MAX_COORD_HU:g} HU (z_offset_hu={z_off:g})"
            ),
            "z_offset_hu",
        )

    effective_openings = openings
    if auto_vista_openings and not open_water_edges and len(openings) < 2:
        effective_openings = procedural_vista_openings(
            field,
            seed=seed,
            open_water_edges=open_water_edges,
            existing_openings=openings,
        )

    ring = generate_skybox_ring(
        field,
        seed=seed,
        settings=ring_settings,
        openings=effective_openings,
        water_level_hu=water_level_hu,
        open_water_edges=open_water_edges,
        border_alpha_field=border_alpha_field,
    )
    resolved_material = skybox_material_for(material, catalog=catalog)
    scale = SKYBOX_SCALE
    sky_z_shift = z_off / scale

    main_hull_floor = max(
        float(field.values.min()) + z_off - HULL_FLOOR_CLEARANCE_HU,
        -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU,
    )
    main_hull_bottom = main_hull_floor - HULL_THICKNESS_HU
    main_hull_ceiling = min(
        float(field.values.max()) + z_off + HULL_CEILING_CLEARANCE_HU,
        SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU,
    )
    main_hull_top = main_hull_ceiling + HULL_THICKNESS_HU

    is_cloud_abyss = ring_settings.horizon_mode == "cloud_abyss"
    cloud_abyss_plan = None
    if is_cloud_abyss:
        from core.terrain.cloud_abyss_ring import plan_cloud_abyss_scene

        cloud_abyss_plan = plan_cloud_abyss_scene(field, seed=seed, fog_end_hu=float(fog_end_hu))
    # Relative to sky_camera (0, 0, sky_z): keep sky_camera itself (0.0), shifted displacement base
    # brushes (sky_z_shift - SKYBOX_BASE_BRUSH_DEPTH_HU), and all displaced skybox peaks inside the chamber.
    max_rel_z = max(0.0, sky_z_shift, (ring.max_z_hu + z_off) / scale)
    min_rel_z = min(0.0, sky_z_shift - SKYBOX_BASE_BRUSH_DEPTH_HU, (ring.min_z_hu + z_off) / scale)
    outer_hx_world = ring.outer_half_x_hu
    outer_hy_world = ring.outer_half_y_hu
    if cloud_abyss_plan is not None:
        max_rel_z = max(max_rel_z, (cloud_abyss_plan.max_z_hu + z_off) / scale)
        min_rel_z = min(min_rel_z, (cloud_abyss_plan.min_z_hu + z_off) / scale)
        outer_hx_world = max(outer_hx_world, cloud_abyss_plan.max_extent_hu)
        outer_hy_world = max(outer_hy_world, cloud_abyss_plan.max_extent_hu)

    inner_min_x = -outer_hx_world / scale - SKYBOX_CHAMBER_XY_MARGIN_HU
    inner_max_x = outer_hx_world / scale + SKYBOX_CHAMBER_XY_MARGIN_HU
    inner_min_y = -outer_hy_world / scale - SKYBOX_CHAMBER_XY_MARGIN_HU
    inner_max_y = outer_hy_world / scale + SKYBOX_CHAMBER_XY_MARGIN_HU
    t = SKYBOX_CHAMBER_WALL_THICKNESS_HU
    limit = WORLD_BOUND_HU - WORLD_BOUND_MARGIN_HU

    def _chamber_for_sky_z(candidate_z: float) -> tuple[float, float, tuple[float, float, float, float, float, float]]:
        lo_z = math.floor((candidate_z + min_rel_z - SKYBOX_CHAMBER_FLOOR_MARGIN_HU) / 64.0) * 64.0
        hi_z = math.ceil((candidate_z + max_rel_z + SKYBOX_CHAMBER_CEILING_MARGIN_HU) / 64.0) * 64.0
        return (
            lo_z,
            hi_z,
            (inner_min_x - t, inner_max_x + t, inner_min_y - t, inner_max_y + t, lo_z - t, hi_z + t),
        )

    # Place sky_camera safely below the main hull, snapped to a 64-HU grid.
    highest_safe_sky_z = (
        main_hull_bottom
        - HULL_SEPARATION_MARGIN_HU
        - SKYBOX_CHAMBER_WALL_THICKNESS_HU
        - SKYBOX_CHAMBER_CEILING_MARGIN_HU
        - max_rel_z
        - 1024.0
    )
    preferred_sky_z = min(-8192.0, highest_safe_sky_z)
    sky_z = math.floor(preferred_sky_z / 64.0) * 64.0

    # If the main map sits unusually low, clamp sky_z upward while keeping hull separation.
    min_allowed_sky_z = (
        -WORLD_BOUND_HU
        + WORLD_BOUND_MARGIN_HU
        + SKYBOX_CHAMBER_WALL_THICKNESS_HU
        + SKYBOX_CHAMBER_FLOOR_MARGIN_HU
        - min_rel_z
    )
    if sky_z < min_allowed_sky_z:
        sky_z = math.ceil(min_allowed_sky_z / 64.0) * 64.0

    inner_min_z, inner_max_z, outer_bounds = _chamber_for_sky_z(sky_z)

    # When a large negative Z-offset pushes the main hull near the world floor, place the
    # 3D-skybox chamber strictly above the main hull ceiling if space permits.
    if outer_bounds[5] >= main_hull_bottom - HULL_SEPARATION_MARGIN_HU:
        lowest_above_sky_z = (
            main_hull_top
            + HULL_SEPARATION_MARGIN_HU
            + SKYBOX_CHAMBER_WALL_THICKNESS_HU
            + SKYBOX_CHAMBER_FLOOR_MARGIN_HU
            - min_rel_z
            + 1024.0
        )
        alt_sky_z = math.ceil(max(8192.0, lowest_above_sky_z) / 64.0) * 64.0
        max_allowed_sky_z = (
            WORLD_BOUND_HU
            - WORLD_BOUND_MARGIN_HU
            - SKYBOX_CHAMBER_WALL_THICKNESS_HU
            - SKYBOX_CHAMBER_CEILING_MARGIN_HU
            - max_rel_z
        )
        if alt_sky_z > max_allowed_sky_z:
            alt_sky_z = math.floor(max_allowed_sky_z / 64.0) * 64.0
        alt_lo, alt_hi, alt_bounds = _chamber_for_sky_z(alt_sky_z)
        if (
            all(abs(coord) <= limit for coord in alt_bounds)
            and alt_bounds[4] > main_hull_top + HULL_SEPARATION_MARGIN_HU
        ):
            sky_z = alt_sky_z
            inner_min_z, inner_max_z, outer_bounds = alt_lo, alt_hi, alt_bounds

    if any(abs(coord) > limit for coord in outer_bounds):
        raise SourceExportError(
            "skybox_3d_out_of_bounds",
            f"3D skybox chamber bounds {outer_bounds} exceed safe ±{limit} HU world limits",
        )
    separated_below = outer_bounds[5] < main_hull_bottom - HULL_SEPARATION_MARGIN_HU
    separated_above = outer_bounds[4] > main_hull_top + HULL_SEPARATION_MARGIN_HU
    if not (separated_below or separated_above):
        raise SourceExportError(
            "skybox_3d_hull_overlap",
            f"3D skybox chamber Z [{outer_bounds[4]}, {outer_bounds[5]}] HU is too close to main world hull Z [{main_hull_bottom}, {main_hull_top}] HU",
        )

    sky_camera_id = ids.allocate()
    chamber_solids = _build_chamber_box(
        ids,
        inner_min_x,
        inner_max_x,
        inner_min_y,
        inner_max_y,
        inner_min_z,
        inner_max_z,
        visgroup_id=visgroup_id,
    )

    is_open_sea = bool(open_water_edges)
    forest_material = None if is_cloud_abyss else skybox_forest_material_for(resolved_material)
    # Alpine timberline sits below the highest 36% of mountain relief so peak tips stay rocky.
    ring_floor_z = float(water_level_hu) if water_level_hu is not None else float(np.median(field.values))
    timberline_z = max(
        float(field.values.max()) + 700.0,
        ring_floor_z + 0.64 * max(float(ring.max_z_hu) - ring_floor_z, 0.0),
    )
    disp_base_z = sky_z + sky_z_shift
    disp_solids: list[Solid] = []
    for tile in ring.tiles:
        distances = tuple(
            tuple(float(value) / scale for value in row)
            for row in tile.heights_hu
        )
        tile_dry = water_level_hu is None or float(np.max(tile.heights_hu)) > float(water_level_hu) + 80.0
        use_forest = forest_material is not None and tile.ring_index >= 2 and tile_dry
        alphas = compute_skybox_blend_alphas(
            tile,
            open_sea=is_open_sea,
            water_level_hu=water_level_hu,
            timberline_z_hu=timberline_z,
            forest_tile=use_forest,
        )
        disp_solids.append(
            _build_skybox_displacement_solid(
                tile.min_x_hu / scale,
                tile.max_x_hu / scale,
                tile.min_y_hu / scale,
                tile.max_y_hu / scale,
                disp_base_z,
                distances,
                alphas,
                ids=ids,
                material=forest_material if use_forest else resolved_material,
                visgroup_id=visgroup_id,
                texture_scale=_ring_texture_scale(tile.ring_index, texture_scale, inner_texture_scale),
                lightmapscale=_ring_lightmap_scale(tile.ring_index, lightmapscale),
                flags=disp_flags,
                power=tile.power,
            )
        )

    # Synchronize sky_camera fog color, fogblend, fogdir, fogstart and fogend with env_fog_controller.
    # The distances stay in WORLD units: the engine divides them by the sky_camera scale itself
    # (CSkyboxView::Enable3dSkyboxFog), and every official emp_ map stores the same numbers in both
    # entities.  Dividing here as well made the horizon fog 16x too dense (flat grey mountains).
    effective_fog_color = fog_color
    if skybox_faces is not None or (auto_horizon_fog and (skyname or skybox_dirs)):
        effective_fog_color = resolve_skybox_horizon_color(
            skyname or "",
            faces=skybox_faces,
            skybox_dirs=skybox_dirs,
            fallback=fog_color,
        )
    if fog_dir is not None:
        effective_fog_dir = fog_dir
    elif sun_yaw_degrees is not None:
        effective_fog_dir = sun_fog_direction(sun_yaw_degrees)
    else:
        effective_fog_dir = "1 0 0"

    if fog_color2 is not None:
        effective_fog_color2 = fog_color2
    elif fog_blend is True or sun_yaw_degrees is not None:
        effective_fog_color2 = derive_secondary_fog_color(effective_fog_color)
    else:
        effective_fog_color2 = effective_fog_color

    if fog_blend is None:
        effective_fog_blend = bool(fog_enabled and effective_fog_color2 != effective_fog_color)
    else:
        effective_fog_blend = bool(fog_blend and fog_enabled)
    effective_fog_max_density = clamp_fog_max_density(fog_max_density)

    sky_camera = VMFEntity(
        entity_id=sky_camera_id,
        classname="sky_camera",
        properties=(
            ("origin", f"0 0 {format_float(sky_z)}"),
            ("angles", "0 0 0"),
            ("scale", format_float(scale)),
            ("fogenable", "1" if fog_enabled else "0"),
            ("fogblend", "1" if effective_fog_blend else "0"),
            ("fogcolor", effective_fog_color),
            ("fogcolor2", effective_fog_color2),
            ("fogdir", effective_fog_dir),
            ("fogstart", format_float(fog_start_hu)),
            ("fogend", format_float(fog_end_hu)),
            ("fogmaxdensity", format_float(effective_fog_max_density)),
        ),
        visgroup_id=visgroup_id,
    )

    prop_entities: list[VMFEntity] = []
    if cloud_abyss_plan is not None and include_cloud_abyss_props:
        from .alpine_env_pack import materialize_cloud_abyss_skybox_props_vmf

        prop_entities.extend(
            materialize_cloud_abyss_skybox_props_vmf(
                cloud_abyss_plan, sky_z=sky_z, scale=scale, z_offset_hu=z_off, ids=ids, visgroup_id=visgroup_id
            )
        )
    elif include_props and ring.props:
        valid_props = filter_skybox_props(ring)
        for prop in valid_props:
            model = resolve_skybox_prop_model(prop.kind, prop.variant)
            ox = prop.x_hu / scale
            oy = prop.y_hu / scale
            oz = sky_z + (prop.z_hu + z_off) / scale - 2.0  # slight sink in 1:16 space so trunks never float
            prop_entities.append(
                VMFEntity(
                    entity_id=ids.allocate(),
                    classname="prop_static",
                    properties=(
                        ("model", model),
                        ("origin", f"{format_float(ox)} {format_float(oy)} {format_float(oz)}"),
                        ("angles", f"0 {format_float(prop.yaw_degrees)} 0"),
                        ("skin", "0"),
                        ("solid", "0"),
                        ("fademindist", "1500"),
                        ("fademaxdist", "1750"),
                        ("disableshadows", "1"),
                        ("disableselfshadowing", "1"),
                        ("ignorenormals", "1"),
                    ),
                    visgroup_id=visgroup_id,
                )
            )

    # Optional 1:16 3D-skybox ocean strips along open-water edges, docked seamlessly at (water_level_hu + z_off) / 16.
    # ALWAYS resolve to a dedicated $forcecheap 1 VMT so the 3D skybox never triggers real-time
    # _rt_WaterReflection / _rt_WaterRefraction render passes or competes with world water in the PVS.
    water_solids: list[Solid] = []
    if water_level_hu is not None and open_water_edges and water_material:
        from core.skybox_settings import parse_rgb as _parse_sky_water_rgb

        cheap_water_material = skybox_water_material_name_for(water_material, effective_fog_color)
        cheap_cubemap = water_cubemap_texture_name(effective_fog_color)
        swr, swg, swb = _parse_sky_water_rgb(effective_fog_color)
        register_dynamic_terrain_material(
            cheap_water_material,
            build_cheap_skybox_water_vmt_text(water_material, effective_fog_color),
        )
        register_dynamic_terrain_vtf(
            cheap_cubemap,
            lambda _r=swr, _g=swg, _b=swb: generate_water_cubemap_vtf_bytes(_r, _g, _b),
        )
        sky_wl = sky_z + (float(water_level_hu) + z_off) / scale
        sky_w_bot = max(inner_min_z + 8.0, sky_wl - 32.0)
        map_hx = (field.world_width_hu / 2.0) / scale
        map_hy = (field.world_height_hu / 2.0) / scale
        tuck = 2.0  # 32 world-HU overlap beneath main map edge prevents any horizon hairline
        open_set = set(open_water_edges)
        strip_boxes: list[tuple[float, float, float, float]] = []
        if "south" in open_set:
            strip_boxes.append((inner_min_x + 4.0, inner_max_x - 4.0, inner_min_y + 4.0, -map_hy + tuck))
        if "north" in open_set:
            strip_boxes.append((inner_min_x + 4.0, inner_max_x - 4.0, map_hy - tuck, inner_max_y - 4.0))
        y_mid_lo = (-map_hy + tuck) if "south" in open_set else (inner_min_y + 4.0)
        y_mid_hi = (map_hy - tuck) if "north" in open_set else (inner_max_y - 4.0)
        if "west" in open_set and y_mid_hi > y_mid_lo:
            strip_boxes.append((inner_min_x + 4.0, -map_hx + tuck, y_mid_lo, y_mid_hi))
        if "east" in open_set and y_mid_hi > y_mid_lo:
            strip_boxes.append((map_hx - tuck, inner_max_x - 4.0, y_mid_lo, y_mid_hi))
        strip_boxes.extend(
            _closed_flank_ocean_boxes(
                ring,
                water_level_hu=float(water_level_hu),
                scale=scale,
                open_set=open_set,
                map_half=(map_hx - tuck, map_hy - tuck),
                inner_bounds=(inner_min_x + 4.0, inner_max_x - 4.0, inner_min_y + 4.0, inner_max_y - 4.0),
            )
        )
        for x0, x1, y0, y1 in strip_boxes:
            first_id = ids.allocate()
            for _ in range(6):
                ids.allocate()
            solid = box_solid(
                next_id=first_id,
                min_x_hu=x0, max_x_hu=x1, min_y_hu=y0, max_y_hu=y1,
                min_z_hu=sky_w_bot, max_z_hu=sky_wl,
                material=_NODRAW,
            )
            sides = list(solid.sides)
            uaxis, vaxis = axis_aligned_texture_axes(sides[0].plane, 0.25 / scale)
            sides[0] = replace(sides[0], material=cheap_water_material, uaxis=uaxis, vaxis=vaxis, lightmapscale=lightmapscale)
            water_solids.append(replace(solid, sides=tuple(sides), visgroup_id=visgroup_id))

    # Defense-in-depth interior floor underlay tucked beneath the playable map opening so even
    # manual console r_farz overrides never expose sky20's pitch-black lower hemisphere.
    underlay_solids: list[Solid] = []
    map_hx_u = (field.world_width_hu / 2.0) / scale
    map_hy_u = (field.world_height_hu / 2.0) / scale
    tuck_u = min(2.0, map_hx_u * 0.25, map_hy_u * 0.25)
    min_field_z = float(field.values.min()) + z_off
    min_playable_z = min_field_z
    if water_level_hu is not None:
        min_playable_z = min(min_playable_z, float(water_level_hu) + z_off - 256.0)
    ceiling_limit = sky_z + min_field_z / scale - 4.0
    underlay_top = max(inner_min_z + 16.0, sky_z + (min_playable_z - 512.0) / scale)
    if ceiling_limit > inner_min_z + 8.0:
        underlay_top = min(underlay_top, ceiling_limit)
    underlay_bot = max(inner_min_z + 4.0, underlay_top - 16.0)
    if underlay_top > underlay_bot + 1.0 and map_hx_u > tuck_u + 1.0 and map_hy_u > tuck_u + 1.0:
        u_first_id = ids.allocate()
        for _ in range(6):
            ids.allocate()
        u_solid = box_solid(
            next_id=u_first_id,
            min_x_hu=-map_hx_u + tuck_u,
            max_x_hu=map_hx_u - tuck_u,
            min_y_hu=-map_hy_u + tuck_u,
            max_y_hu=map_hy_u - tuck_u,
            min_z_hu=underlay_bot,
            max_z_hu=underlay_top,
            material=_NODRAW,
        )
        u_sides = list(u_solid.sides)
        u_uaxis, u_vaxis = axis_aligned_texture_axes(u_sides[0].plane, texture_scale)
        u_sides[0] = replace(
            u_sides[0],
            material=resolved_material,
            uaxis=u_uaxis,
            vaxis=u_vaxis,
            lightmapscale=lightmapscale,
        )
        underlay_solids.append(replace(u_solid, sides=tuple(u_sides), visgroup_id=visgroup_id))

    cloud_sea_entities: tuple[VMFEntity, ...] = ()
    cloud_sea_half_extent_hu = 0.0
    if cloud_abyss_plan is not None:
        from .cloud_abyss_fog import build_cloud_abyss_skybox_sea_entities

        cloud_sea_half_extent_hu = float(cloud_abyss_plan.cloud_sea_half_extent_hu)
        cloud_sea_entities = build_cloud_abyss_skybox_sea_entities(
            field,
            sky_z=sky_z,
            scale=scale,
            z_offset_hu=z_off,
            outer_half_extent_world_hu=cloud_sea_half_extent_hu,
            fog_color=effective_fog_color,
            ids=ids,
            visgroup_id=visgroup_id,
            layers=cloud_abyss_plan.fog_layers,
        )

    # Radial horizon fade overlay (gm_fork skyboxfade technique) on outer Ring-3 peaks & ocean strips
    # so the 1:16 3D skybox dissolves seamlessly into the 2D horizon without hard silhouette cutoffs.
    fade_overlays: tuple[VMFEntity, ...] = ()
    if fog_enabled and include_horizon_fade:
        outer_ring_index = max((tile.ring_index for tile in ring.tiles), default=3)
        outer_solids = [
            solid
            for tile, solid in zip(ring.tiles, disp_solids, strict=True)
            if tile.ring_index == outer_ring_index
        ] + list(water_solids)
        if outer_solids:
            fade_mat, fade_overlays = build_skybox_fade_overlays(
                outer_solids,
                outer_half_x_sky=ring.outer_half_x_hu / scale,
                outer_half_y_sky=ring.outer_half_y_hu / scale,
                sky_z=disp_base_z,
                fog_color=effective_fog_color,
                ids=ids,
                visgroup_id=visgroup_id,
            )
            from core.skybox_settings import parse_rgb as _parse_rgb

            fr, fg, fb = _parse_rgb(effective_fog_color)
            register_dynamic_terrain_material(fade_mat, skybox_fade_vmt_text(effective_fog_color))
            register_dynamic_terrain_vtf(
                fade_mat,
                lambda _r=fr, _g=fg, _b=fb: generate_skybox_fade_vtf_bytes(_r, _g, _b),
            )

    return Skybox3DGeometry(
        solids=chamber_solids + tuple(disp_solids) + tuple(water_solids) + tuple(underlay_solids),
        sky_camera=sky_camera,
        displacement_count=len(disp_solids),
        chamber_brush_count=len(chamber_solids),
        sky_camera_z_hu=sky_z,
        chamber_bounds_hu=outer_bounds,
        ring=ring,
        prop_entities=tuple(prop_entities),
        fade_overlays=fade_overlays,
        underlay_brush_count=len(underlay_solids),
        cloud_sea_entities=cloud_sea_entities,
        cloud_sea_half_extent_hu=cloud_sea_half_extent_hu,
    )


__all__ = [
    "DISP_FLAGS_NO_COLLISION",
    "SKYBOX_CARD_MODELS",
    "SKYBOX_INNER_LIGHTMAP_SCALE",
    "SKYBOX_INNER_TEXTURE_SCALE",
    "SKYBOX_LIGHTMAP_SCALE",
    "SKYBOX_MID_LIGHTMAP_SCALE",
    "SKYBOX_MID_TEXTURE_SCALE",
    "SKYBOX_SCALE",
    "SKYBOX_TERRAIN_MATERIAL",
    "SKYBOX_TEXTURE_SCALE",
    "SKYBOX_TREE_MODELS",
    "Skybox3DGeometry",
    "build_skybox_3d",
    "compute_skybox_blend_alphas",
    "filter_skybox_props",
    "is_valid_skybox_tree_site",
    "skybox_material_for",
]
