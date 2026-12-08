"""Source Engine VMF brush & entity emitters for procedural Block Zones and Empires/Bot Map Zones."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from core.block_zones import CLIP_FLOOR_EMBED_HU, CLIP_MATERIAL_ALL, CLIP_MIN_Z_SPAN_HU, procedural_clip_boxes
from core.map_zones import (
    MapZone,
    build_zone_entity_keyvalues,
    decompose_polygon_to_convex_2d,
    map_zone_spec,
)
from core.terrain.heightfield import HeightField
from core.terrain_settings import WalkabilityBrushStroke

from .vmf.brush import box_solid, convex_prism_solid
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .world_hull import HULL_CEILING_CLEARANCE_HU, HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU


def _sample_zone_z_range(
    heightfield: HeightField,
    zone: MapZone,
    *,
    z_offset_hu: float,
    ceiling_z: float,
    limit: float,
) -> tuple[float, float]:
    """Compute world ``(min_z, max_z)`` for one procedural ``MapZone``."""

    spec = map_zone_spec(zone.kind)
    values = np.asarray(heightfield.values, dtype=np.float64)
    z_off = float(z_offset_hu)
    xs = [float(p.x) for p in zone.points]
    ys = [float(p.y) for p in zone.points]
    half_w = float(heightfield.world_width_hu) * 0.5
    half_h = float(heightfield.world_height_hu) * 0.5
    rows, cols = values.shape
    c0 = max(0, min(cols - 1, int(math.floor((min(xs) + half_w) / max(heightfield.world_width_hu, 1.0) * (cols - 1)))))
    c1 = max(c0 + 1, min(cols, int(math.ceil((max(xs) + half_w) / max(heightfield.world_width_hu, 1.0) * (cols - 1))) + 1))
    r0 = max(0, min(rows - 1, int(math.floor((min(ys) + half_h) / max(heightfield.world_height_hu, 1.0) * (rows - 1)))))
    r1 = max(r0 + 1, min(rows, int(math.ceil((max(ys) + half_h) / max(heightfield.world_height_hu, 1.0) * (rows - 1))) + 1))
    patch = values[r0:r1, c0:c1]
    patch_min = float(patch.min()) if patch.size else float(values.min())
    patch_max = float(patch.max()) if patch.size else float(values.max())

    if zone.z_min_hu is not None:
        min_z = max(-limit, float(zone.z_min_hu) + z_off)
    else:
        min_z = max(-limit, math.floor(patch_min + z_off - CLIP_FLOOR_EMBED_HU))

    if zone.z_max_hu is not None:
        max_z = min(limit, float(zone.z_max_hu) + z_off)
    elif spec.is_world_clip:
        max_z = min(limit, math.ceil(max(patch_max + z_off + spec.default_headroom_hu, ceiling_z)))
    else:
        max_z = min(limit, math.ceil(patch_max + z_off + spec.default_headroom_hu))

    if max_z <= min_z + CLIP_MIN_Z_SPAN_HU:
        max_z = min(limit, min_z + CLIP_MIN_Z_SPAN_HU)
    return float(min_z), float(max_z)


def build_procedural_map_zone_outputs(
    heightfield: HeightField,
    map_zones: Sequence[MapZone],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None,
    z_offset_hu: float = 0.0,
) -> tuple[tuple[Solid, ...], tuple[VMFEntity, ...]]:
    """Emit worldspawn clip solids & brush entities for procedural :class:`MapZone` polygons/boxes."""

    if not map_zones:
        return (), ()
    limit = SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU
    ceiling_z = min(
        float(heightfield.values.max()) + float(z_offset_hu) + HULL_CEILING_CLEARANCE_HU,
        limit,
    )
    world_solids: list[Solid] = []
    brush_entities: list[VMFEntity] = []
    for zone in map_zones:
        if len(zone.points) < 3:
            continue
        spec = map_zone_spec(zone.kind)
        clamped_pts = [
            (max(-limit, min(limit, round(float(p.x)))), max(-limit, min(limit, round(float(p.y)))))
            for p in zone.points
        ]
        convex_rings = decompose_polygon_to_convex_2d(clamped_pts)
        if not convex_rings:
            continue
        min_z, max_z = _sample_zone_z_range(
            heightfield, zone, z_offset_hu=z_offset_hu, ceiling_z=ceiling_z, limit=limit
        )
        zone_solids: list[Solid] = []
        for ring in convex_rings:
            solid_id = ids.allocate()
            side_ids = [ids.allocate() for _ in range(len(ring) + 2)]
            solid = convex_prism_solid(
                solid_id=solid_id,
                side_ids=side_ids,
                ring_ccw_xy=ring,
                min_z_hu=min_z,
                max_z_hu=max_z,
                material=spec.brush_material,
            )
            zone_solids.append(replace(solid, visgroup_id=visgroup_id))
        if not zone_solids:
            continue
        if spec.is_world_clip:
            world_solids.extend(zone_solids)
        else:
            assert spec.classname is not None
            raw_kvs = build_zone_entity_keyvalues(
                zone.kind,
                team=zone.team,
                damage=zone.damage,
                nav_tags=zone.nav_tags,
            )
            # VMFDocument._safe_text rejects empty strings; omit empty optional keys (e.g. tags="").
            props = tuple((k, v) for k, v in raw_kvs.items() if v != "")
            ent_id = ids.allocate()
            brush_entities.append(
                VMFEntity(
                    entity_id=ent_id,
                    classname=spec.classname,
                    properties=props,
                    visgroup_id=visgroup_id,
                    solids=tuple(zone_solids),
                )
            )
    return tuple(world_solids), tuple(brush_entities)


def build_procedural_block_zone_brushes(
    heightfield: HeightField,
    strokes: Sequence[WalkabilityBrushStroke],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None,
    water_level_hu: float | None = None,
    z_offset_hu: float = 0.0,
) -> tuple[Solid, ...]:
    """Emit axis-aligned ``tools/toolsclip`` world brushes for flat procedural Block Zones.

    Blocks infantry and Empires vehicles/tanks while leaving terrain elevations untouched,
    preserving sightlines/projectiles, and never cutting VVIS leaves.
    """

    if not strokes:
        return ()
    limit = SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU
    ceiling_z = min(
        float(heightfield.values.max()) + float(z_offset_hu) + HULL_CEILING_CLEARANCE_HU,
        limit,
    )
    boxes = procedural_clip_boxes(
        heightfield,
        strokes,
        water_level_hu=water_level_hu,
        z_offset_hu=z_offset_hu,
        ceiling_z_hu=ceiling_z,
    )
    if not boxes:
        return ()
    solids: list[Solid] = []
    for x0, y0, z0, x1, y1, z1 in boxes:
        cx0 = max(-limit, min(limit, x0))
        cx1 = max(-limit, min(limit, x1))
        cy0 = max(-limit, min(limit, y0))
        cy1 = max(-limit, min(limit, y1))
        cz0 = max(-limit, min(limit, z0))
        cz1 = max(-limit, min(limit, z1))
        if (cx1 - cx0) < 1.0 or (cy1 - cy0) < 1.0 or (cz1 - cz0) < 1.0:
            continue
        first_id = ids.allocate()
        for _ in range(6):
            ids.allocate()
        solid = box_solid(
            next_id=first_id,
            min_x_hu=cx0,
            max_x_hu=cx1,
            min_y_hu=cy0,
            max_y_hu=cy1,
            min_z_hu=cz0,
            max_z_hu=cz1,
            material=CLIP_MATERIAL_ALL,
        )
        solids.append(replace(solid, visgroup_id=visgroup_id))
    return tuple(solids)


__all__ = [
    "build_procedural_block_zone_brushes",
    "build_procedural_map_zone_outputs",
]
