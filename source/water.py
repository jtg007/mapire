"""Deterministic Source 2013 / Empires water brushes, LOD control, cubemaps & offshore clips.

Empires 2.39.4 (Source 2013) renders expensive reflective water reliably only
when all visible water surfaces share one constant Z plane.  Every official
Empires water map inspected (``emp_isle``, ``emp_coast``, ``emp_palmbay``,
``emp_cyclopean``, ``emp_mvalley``, ``emp_chain``) places coplanar water
brushes at a single world Z paired with ``water_lod_control``
(``cheapwaterstartdistance 1000``, ``cheapwaterenddistance 2000``) and
``env_cubemap`` probes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Sequence

import numpy as np

from core.skybox_settings import parse_rgb
from core.terrain.heightfield import HeightField

from .errors import SourceExportError
from .terrain_materials import (
    custom_terrain_vmt_text,
    register_dynamic_terrain_material,
    register_dynamic_terrain_vtf,
)
from .vmf.brush import axis_aligned_texture_axes, box_solid
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float
from .water_cubemap import (
    build_cheap_skybox_water_vmt_text,
    generate_water_cubemap_vtf_bytes,
    is_cheap_water_vmt,
    skybox_water_material_name_for,
    water_cubemap_texture_name,
)
from .world_hull import HULL_CEILING_CLEARANCE_HU, HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU

DEFAULT_WATER_MATERIAL = "nature/water/water_oceana"
TROPICAL_WATER_MATERIAL = "common/nature/water/emp_water_tropical"
LAKE_WATER_MATERIAL = "common/nature/water/emp_water_01_lake"
DEFAULT_CHEAP_WATER_START_HU: float = 1200.0
DEFAULT_CHEAP_WATER_END_HU: float = 2400.0

_NODRAW = "tools/toolsnodraw"
_CLIP = "tools/toolsclip"
WATER_TILE_SIZE_HU = 4096.0
WATER_BRUSH_BOTTOM_MARGIN_HU = 128.0
WATER_LIGHTMAP_SCALE = 64
WATER_TEXTURE_SCALE = 0.25
OFFSHORE_CLIP_INSET_HU = 320.0
OFFSHORE_CLIP_THICKNESS_HU = 64.0
CUBEMAP_GRID_STEP_HU = 4096.0
CUBEMAP_HEIGHT_OFFSET_HU = 96.0


@dataclass(frozen=True)
class WaterGeometry:
    """Generated world-water brushes, offshore clip walls, and water entities."""

    water_solids: tuple[Solid, ...]
    clip_solids: tuple[Solid, ...]
    entities: tuple[VMFEntity, ...]
    water_level_hu: float
    water_material: str


def _water_box_solid(
    *,
    ids: DeterministicIdAllocator,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    min_z: float,
    max_z: float,
    material: str,
    visgroup_id: int | None,
) -> Solid:
    """One Source water brush: top face carries the Water VMT, all other 5 faces are nodraw."""

    first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    solid = box_solid(
        next_id=first_id,
        min_x_hu=min_x,
        max_x_hu=max_x,
        min_y_hu=min_y,
        max_y_hu=max_y,
        min_z_hu=min_z,
        max_z_hu=max_z,
        material=_NODRAW,
    )
    sides = list(solid.sides)
    top = sides[0]
    uaxis, vaxis = axis_aligned_texture_axes(top.plane, WATER_TEXTURE_SCALE)
    sides[0] = replace(
        top,
        material=material,
        uaxis=uaxis,
        vaxis=vaxis,
        lightmapscale=WATER_LIGHTMAP_SCALE,
    )
    return replace(solid, sides=tuple(sides), visgroup_id=visgroup_id)


def resolve_multi_elevation_water_materials(
    planes: Sequence[tuple[float, str]],
    *,
    fog_color: str = "174 202 230",
    primary_elevation_hu: float | None = None,
    tolerance_hu: float = 1.0,
) -> tuple[tuple[float, str], ...]:
    """Ensure at most ONE water elevation uses expensive reflective water; force all other elevations cheap.

    Source 2013 can only render one expensive reflective water height per PVS cleanly. Any secondary
    water plane at a distinct Z elevation is automatically routed to a registered ``$forcecheap 1``
    water material so two reflective planes never compete in the same PVS.
    """

    if not planes:
        return ()
    ref_z = float(primary_elevation_hu) if primary_elevation_hu is not None else float(planes[0][0])
    r, g, b = parse_rgb(fog_color)
    cubemap_name = water_cubemap_texture_name(fog_color)
    resolved: list[tuple[float, str]] = []
    for z_hu, material in planes:
        zf = float(z_hu)
        if abs(zf - ref_z) <= float(tolerance_hu):
            resolved.append((zf, material))
            continue
        cheap_mat = skybox_water_material_name_for(material, fog_color)
        register_dynamic_terrain_material(cheap_mat, build_cheap_skybox_water_vmt_text(material, fog_color))
        register_dynamic_terrain_vtf(cubemap_name, lambda _r=r, _g=g, _b=b: generate_water_cubemap_vtf_bytes(_r, _g, _b))
        resolved.append((zf, cheap_mat))
    return tuple(resolved)


def collect_reflective_water_elevations(
    solids: Sequence[Solid],
    *,
    vmt_lookup: Callable[[str], str | None] = custom_terrain_vmt_text,
) -> tuple[float, ...]:
    """Return distinct sorted Z heights (1 HU precision) of water faces NOT forced cheap (``$forcecheap 1``)."""

    elevations: set[float] = set()
    for solid in solids:
        for side in solid.sides:
            mat_low = side.material.strip().replace("\\", "/").lower()
            if "water" not in mat_low or mat_low.startswith("tools/"):
                continue
            if "water_skybox_" in mat_low or "_cheap" in mat_low:
                continue
            vmt_text = vmt_lookup(mat_low)
            if vmt_text is not None and is_cheap_water_vmt(vmt_text):
                continue
            zs = [float(pt.z) for pt in side.plane]
            if max(zs) - min(zs) <= 1.0:
                elevations.add(round(sum(zs) / len(zs), 1))
    return tuple(sorted(elevations))


def build_water_geometry(
    field: HeightField,
    water_level_hu: float,
    *,
    water_material: str = DEFAULT_WATER_MATERIAL,
    open_water_edges: tuple[str, ...] = (),
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    clip_visgroup_id: int | None = None,
    cheap_start_hu: float = DEFAULT_CHEAP_WATER_START_HU,
    cheap_end_hu: float = DEFAULT_CHEAP_WATER_END_HU,
    include_cubemaps: bool = False,
    z_offset_hu: float = 0.0,
    secondary_water_planes: Sequence[tuple[float, float, float, float, float, float]] = (),
    fog_color: str = "174 202 230",
) -> WaterGeometry:
    """Build coplanar water brushes over submerged terrain cells, LOD control, and offshore clips.

    ``include_cubemaps`` defaults to ``False`` because unbaked ``env_cubemap`` entities cause
    VBSP to patch water VMTs with missing ``c<x>_<y>_<z>.vtf`` references (purple checkerboard
    on cheap water until ``buildcubemaps`` is run in-client).  Without unbaked cubemaps, DX9
    expensive water uses real-time ``_rt_WaterReflection`` and distant water falls back cleanly
    to the map's 2D skybox reflection with zero missing pakfile assets.
    """

    raw_wl = float(water_level_hu)
    if not math.isfinite(raw_wl):
        raise SourceExportError("invalid_water_level", "water_level_hu must be finite", "water_level_hu")
    z_offset = float(z_offset_hu)
    if not math.isfinite(z_offset):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be finite", "z_offset_hu")
    if not isinstance(water_material, str) or not water_material.strip() or any(c in water_material for c in '"\r\n'):
        raise SourceExportError("invalid_water_material", "water_material must be a non-empty VMF-safe string", "water_material")

    wl = raw_wl + z_offset
    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    min_z = min(float(values.min()) + z_offset, wl) - WATER_BRUSH_BOTTOM_MARGIN_HU
    if min_z < -SOURCE_MAX_COORD_HU or wl > SOURCE_MAX_COORD_HU:
        raise SourceExportError(
            "z_offset_out_of_bounds",
            f"Shifted water Z [{min_z:.1f}, {wl:.1f}] HU exceeds Source VBSP safe bounds ±{SOURCE_MAX_COORD_HU:g} HU",
            "z_offset_hu",
        )

    # Subdivide into coarse ~4096-HU cells and emit water brushes ONLY where terrain dips
    # below water_level_hu (+16 HU margin so shoreline edges always seal cleanly under the beach).
    nx = max(1, int(math.ceil(field.world_width_hu / WATER_TILE_SIZE_HU)))
    ny = max(1, int(math.ceil(field.world_height_hu / WATER_TILE_SIZE_HU)))
    x_edges = np.linspace(-half_x, half_x, nx + 1)
    y_edges = np.linspace(-half_y, half_y, ny + 1)

    water_solids: list[Solid] = []
    cubemap_points: list[tuple[float, float]] = []
    for iy in range(ny):
        y0, y1 = float(y_edges[iy]), float(y_edges[iy + 1])
        r0 = max(0, int(math.floor((y0 + half_y) / field.world_height_hu * (rows - 1))))
        r1 = min(rows - 1, int(math.ceil((y1 + half_y) / field.world_height_hu * (rows - 1))))
        for ix in range(nx):
            x0, x1 = float(x_edges[ix]), float(x_edges[ix + 1])
            c0 = max(0, int(math.floor((x0 + half_x) / field.world_width_hu * (cols - 1))))
            c1 = min(cols - 1, int(math.ceil((x1 + half_x) / field.world_width_hu * (cols - 1))))
            cell_min = float(values[r0 : r1 + 1, c0 : c1 + 1].min())
            if cell_min < raw_wl + 16.0:
                water_solids.append(
                    _water_box_solid(
                        ids=ids,
                        min_x=x0,
                        max_x=x1,
                        min_y=y0,
                        max_y=y1,
                        min_z=min_z,
                        max_z=wl,
                        material=water_material,
                        visgroup_id=visgroup_id,
                    )
                )
                cubemap_points.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))

    if secondary_water_planes:
        sec_planes_with_mats = resolve_multi_elevation_water_materials(
            tuple((float(plane[5]) + z_offset, water_material) for plane in secondary_water_planes),
            fog_color=fog_color,
            primary_elevation_hu=wl,
        )
        for (sx0, sx1, sy0, sy1, sz0, sz1), (_resolved_z, sec_mat) in zip(
            secondary_water_planes, sec_planes_with_mats, strict=True
        ):
            water_solids.append(
                _water_box_solid(
                    ids=ids,
                    min_x=float(sx0),
                    max_x=float(sx1),
                    min_y=float(sy0),
                    max_y=float(sy1),
                    min_z=float(sz0) + z_offset,
                    max_z=float(sz1) + z_offset,
                    material=sec_mat,
                    visgroup_id=visgroup_id,
                )
            )

    entities: list[VMFEntity] = []
    if water_solids:
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="water_lod_control",
                properties=(
                    ("origin", f"0 0 {format_float(wl + 64.0)}"),
                    ("cheapwaterstartdistance", format_float(cheap_start_hu)),
                    ("cheapwaterenddistance", format_float(cheap_end_hu)),
                ),
                visgroup_id=visgroup_id,
            )
        )
        if include_cubemaps:
            # Cap cubemap probes cleanly (every water tile center, thinning if very large map)
            step = max(1, len(cubemap_points) // 16)
            for cx, cy in cubemap_points[::step]:
                ground = field.sample_world(cx, cy) + z_offset
                z_probe = max(wl, ground) + CUBEMAP_HEIGHT_OFFSET_HU
                entities.append(
                    VMFEntity(
                        entity_id=ids.allocate(),
                        classname="env_cubemap",
                        properties=(
                            ("origin", f"{format_float(cx)} {format_float(cy)} {format_float(z_probe)}"),
                            ("cubemapsize", "1"),
                        ),
                        visgroup_id=visgroup_id,
                    )
                )

    # Offshore tools/toolsclip barriers along open-water edges keep vehicles & infantry inside
    # the playable map while leaving the ocean horizon 100% unobstructed.
    clip_solids: list[Solid] = []
    if open_water_edges:
        floor_z = max(min_z - 128.0, -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
        ceil_z = min(float(values.max()) + z_offset + HULL_CEILING_CLEARANCE_HU, SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU)
        inset = min(OFFSHORE_CLIP_INSET_HU, min(half_x, half_y) * 0.15)
        t = OFFSHORE_CLIP_THICKNESS_HU
        edge_boxes = {
            "south": (-half_x, half_x, -half_y + inset, -half_y + inset + t),
            "north": (-half_x, half_x, half_y - inset - t, half_y - inset),
            "west": (-half_x + inset, -half_x + inset + t, -half_y, half_y),
            "east": (half_x - inset - t, half_x - inset, -half_y, half_y),
        }
        for edge in open_water_edges:
            if edge not in edge_boxes:
                continue
            x0, x1, y0, y1 = edge_boxes[edge]
            first_id = ids.allocate()
            for _ in range(6):
                ids.allocate()
            solid = box_solid(
                next_id=first_id,
                min_x_hu=x0,
                max_x_hu=x1,
                min_y_hu=y0,
                max_y_hu=y1,
                min_z_hu=floor_z,
                max_z_hu=ceil_z,
                material=_CLIP,
            )
            clip_solids.append(replace(solid, visgroup_id=clip_visgroup_id))

    return WaterGeometry(
        water_solids=tuple(water_solids),
        clip_solids=tuple(clip_solids),
        entities=tuple(entities),
        water_level_hu=wl,
        water_material=water_material,
    )


__all__ = [
    "DEFAULT_CHEAP_WATER_END_HU",
    "DEFAULT_CHEAP_WATER_START_HU",
    "DEFAULT_WATER_MATERIAL",
    "LAKE_WATER_MATERIAL",
    "TROPICAL_WATER_MATERIAL",
    "WaterGeometry",
    "build_water_geometry",
    "collect_reflective_water_elevations",
    "resolve_multi_elevation_water_materials",
]
