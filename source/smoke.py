"""Technical, opt-in VMF enclosure used only by real VBSP smoke fixtures.

The Phase-7 writer intentionally exports only terrain brushes.  The locally
installed Empires VBSP requires those brushes to be inside a closed world
volume before it can resolve their displacement neighbors.  This module adds
that controlled test harness geometry without changing the terrain writer's
public export contract or introducing entities.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from core.terrain.heightfield import HeightField

from .vmf.brush import box_solid as _box_solid
from .vmf.document import Solid, VMFDocument
from .world_hull import HULL_CEILING_CLEARANCE_HU, HULL_FLOOR_CLEARANCE_HU, HULL_THICKNESS_HU


@dataclass(frozen=True)
class SmokeEnclosureSettings:
    """Explicit fixture geometry, not a Source limit or gameplay profile."""

    horizontal_margin_hu: float = 64.0
    # D-120: as in the official maps (tools/research/measure_official_terrain.py + world bounds, 11 maps): the world floor lies
    # 620-14700 HU below the lowest walkable ground and the sky ceiling 7000-13000 HU above the highest.  The former
    # 256/256 hull put a plate 256 HU under the terrain, where the NF commander entry trace hit it (bot TODO 5.19).
    floor_clearance_hu: float = HULL_FLOOR_CLEARANCE_HU
    ceiling_clearance_hu: float = HULL_CEILING_CLEARANCE_HU
    brush_thickness_hu: float = HULL_THICKNESS_HU
    material: str = "tools/toolsskybox"

    def __post_init__(self) -> None:
        for name in ("horizontal_margin_hu", "floor_clearance_hu", "ceiling_clearance_hu", "brush_thickness_hu"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite number > 0")
        if not self.material or '"' in self.material or "\n" in self.material or "\r" in self.material:
            raise ValueError("material must be a non-empty VMF-safe string")


def add_smoke_enclosure(
    document: VMFDocument,
    heightfield: HeightField,
    settings: SmokeEnclosureSettings = SmokeEnclosureSettings(),
) -> VMFDocument:
    """Return a copy of terrain ``document`` enclosed by six fixture brushes.

    All bounds derive from the supplied absolute terrain.  The numeric defaults
    solely keep test shell brushes separate from the terrain; they make no
    claim about Empires' world, skybox, vehicle, or gameplay limits.
    """

    minimum_height = float(heightfield.values.min())
    maximum_height = float(heightfield.values.max())
    min_x_hu = -heightfield.world_width_hu / 2.0
    max_x_hu = heightfield.world_width_hu / 2.0
    min_y_hu = -heightfield.world_height_hu / 2.0
    max_y_hu = heightfield.world_height_hu / 2.0
    outer_min_x_hu = min_x_hu - settings.horizontal_margin_hu
    outer_max_x_hu = max_x_hu + settings.horizontal_margin_hu
    outer_min_y_hu = min_y_hu - settings.horizontal_margin_hu
    outer_max_y_hu = max_y_hu + settings.horizontal_margin_hu
    floor_top_hu = minimum_height - settings.floor_clearance_hu
    floor_bottom_hu = floor_top_hu - settings.brush_thickness_hu
    ceiling_bottom_hu = maximum_height + settings.ceiling_clearance_hu
    ceiling_top_hu = ceiling_bottom_hu + settings.brush_thickness_hu
    ids = [document.world.vmf_id]
    for solid in document.world.solids:
        ids.append(solid.vmf_id)
        ids.extend(side.vmf_id for side in solid.sides)
    ids.extend(entity.entity_id for entity in document.entities)
    next_id = max(ids) + 1
    boxes = (
        (outer_min_x_hu, outer_max_x_hu, outer_min_y_hu, outer_max_y_hu, floor_bottom_hu, floor_top_hu),
        (outer_min_x_hu, outer_max_x_hu, outer_min_y_hu, outer_max_y_hu, ceiling_bottom_hu, ceiling_top_hu),
        (min_x_hu, max_x_hu, max_y_hu, outer_max_y_hu, floor_bottom_hu, ceiling_top_hu),
        (min_x_hu, max_x_hu, outer_min_y_hu, min_y_hu, floor_bottom_hu, ceiling_top_hu),
        (max_x_hu, outer_max_x_hu, min_y_hu, max_y_hu, floor_bottom_hu, ceiling_top_hu),
        (outer_min_x_hu, min_x_hu, min_y_hu, max_y_hu, floor_bottom_hu, ceiling_top_hu),
    )
    enclosure_solids: list[Solid] = []
    for box in boxes:
        enclosure_solids.append(
            _box_solid(
                next_id=next_id,
                min_x_hu=box[0],
                max_x_hu=box[1],
                min_y_hu=box[2],
                max_y_hu=box[3],
                min_z_hu=box[4],
                max_z_hu=box[5],
                material=settings.material,
            )
        )
        next_id += 7
    return replace(
        document,
        world=replace(document.world, solids=(*document.world.solids, *enclosure_solids)),
    )
