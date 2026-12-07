"""Source Engine VMF ``tools/toolsclip`` brush emitter for procedural flat Block Zones."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from core.block_zones import CLIP_MATERIAL_ALL, procedural_clip_boxes
from core.terrain.heightfield import HeightField
from core.terrain_settings import WalkabilityBrushStroke

from .vmf.brush import box_solid
from .vmf.document import Solid
from .vmf.ids import DeterministicIdAllocator
from .world_hull import HULL_CEILING_CLEARANCE_HU, HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU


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


__all__ = ["build_procedural_block_zone_brushes"]
