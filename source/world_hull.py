"""Build a closed Empires skybox with a visible rim above the terrain edge."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from core.project_state import BorderStyle
from core.terrain.canyon import VistaOpening
from core.terrain.heightfield import HeightField
from core.terrain.skybox_ring import procedural_vista_openings

from .errors import SourceExportError
from .vmf.brush import axis_aligned_texture_axes, box_solid
from .vmf.document import Point3D, Solid
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

# The D-120 reference clearances and render heights are export-profile dimensions in HU.
# VBSP's HashVec() indexes (coord + 16384) >> 3 in [0, 4095], so coord == +16384 triggers
# "HashVec: point outside valid range". Keep all hull solids strictly inside ±16352 HU (32-HU grid).
SOURCE_MAX_COORD_HU = 16352.0
HULL_MIN_THICKNESS_HU = 16.0
HULL_FLOOR_CLEARANCE_HU = 2048.0
HULL_CEILING_CLEARANCE_HU = 8192.0
HULL_THICKNESS_HU = 64.0
_ROCK_REVEAL_HU = 32.0
_FORTIFIED_REVEAL_HU = 192.0
VISTA_CLIP_INSET_HU = 384.0
VISTA_CLIP_THICKNESS_HU = 64.0

_SKY = "tools/toolsskybox"
_NODRAW = "tools/toolsnodraw"
_CLIP = "tools/toolsclip"
_BORDER_SURFACES = {
    BorderStyle.ROCK_EDGE: ("common/terrain/terrain_rock_02", 1.0),
    BorderStyle.FORTIFIED_WALL: ("common/ica/icawall04a", 0.5),
}


def _rock_crest(samples: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Cover the sampled edge at every point between adjacent export tile boundaries."""

    sample_positions = np.linspace(positions[0], positions[-1], len(samples))
    endpoints = np.interp(positions, sample_positions, samples)
    starts = np.searchsorted(sample_positions, positions[:-1], side="left")
    stops = np.searchsorted(sample_positions, positions[1:], side="right")
    maxima = np.maximum(endpoints[:-1], endpoints[1:])
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        if start < stop:
            maxima[i] = max(maxima[i], samples[start:stop].max())

    # Both endpoints of a facet clear its tile's highest sample. The adjoining
    # facets meet at the larger of their two maxima, including at tile seams.
    crests = np.empty(len(positions))
    crests[0], crests[-1] = maxima[0], maxima[-1]
    crests[1:-1] = np.maximum(maxima[:-1], maxima[1:])
    return crests + _ROCK_REVEAL_HU


def _sloped_cap(
    solid: Solid, join_index: int, start: float, stop: float, start_z: float, stop_z: float, *, along_x: bool,
) -> Solid:
    """Slope a box's top or bottom along its long axis, keeping the side planes vertical."""

    if start_z == stop_z:
        return solid
    slope = (stop_z - start_z) / (stop - start)

    def lift(point: Point3D) -> Point3D:
        coordinate = point.x if along_x else point.y
        if point.z == start_z and coordinate == stop:
            return replace(point, z=stop_z)
        return point

    sides = [replace(side, plane=tuple(lift(point) for point in side.plane)) for side in solid.sides]
    tangent = math.hypot(1.0, slope)
    horizontal, vertical = format_float(1.0 / tangent), format_float(slope / tangent)
    cap_u = f"[{horizontal} 0 {vertical} 0] 0.25" if along_x else "[1 0 0 0] 0.25"
    cap_v = "[0 -1 0 0] 0.25" if along_x else f"[0 -{horizontal} {format_float(-slope / tangent)} 0] 0.25"
    sides[join_index] = replace(sides[join_index], uaxis=cap_u, vaxis=cap_v)
    return replace(solid, sides=tuple(sides))


def _default_vista_seed(heightfield: HeightField) -> int:
    """Derive a deterministic integer seed from border samples when caller passes ``seed=None``."""

    vals = np.asarray(heightfield.values, dtype=np.float64)
    border = np.concatenate((vals[0, :], vals[-1, :], vals[:, 0], vals[:, -1]))
    scaled = np.round(border * 10.0).astype(np.int64)
    checksum = int(np.sum((scaled & 0xFFFF) * (np.arange(scaled.size, dtype=np.int64) + 1)))
    return (checksum ^ int(round(heightfield.world_width_hu)) ^ (int(round(heightfield.world_height_hu)) << 5)) & 0x7FFFFFFF


def _span_in_openings(edge_name: str, start: float, stop: float, openings: tuple[VistaOpening, ...]) -> bool:
    mid = 0.5 * (start + stop)
    for opening in openings:
        if opening.edge != edge_name:
            continue
        if abs(mid - opening.center_hu) <= opening.half_width_hu:
            return True
    return False


def _vista_clip_box_for_opening(
    opening: VistaOpening,
    *,
    half_x: float,
    half_y: float,
    floor: float,
    ceiling: float,
) -> tuple[float, float, float, float, float, float]:
    span = opening.half_width_hu + opening.transition_hu + 256.0
    t = VISTA_CLIP_THICKNESS_HU
    inset = min(VISTA_CLIP_INSET_HU, half_x * 0.25, half_y * 0.25)
    if opening.edge == "north":
        x0, x1 = max(-half_x, opening.center_hu - span), min(half_x, opening.center_hu + span)
        y0, y1 = half_y - inset - t, half_y - inset
    elif opening.edge == "south":
        x0, x1 = max(-half_x, opening.center_hu - span), min(half_x, opening.center_hu + span)
        y0, y1 = -half_y + inset, -half_y + inset + t
    elif opening.edge == "east":
        x0, x1 = half_x - inset - t, half_x - inset
        y0, y1 = max(-half_y, opening.center_hu - span), min(half_y, opening.center_hu + span)
    else:
        x0, x1 = -half_x + inset, -half_x + inset + t
        y0, y1 = max(-half_y, opening.center_hu - span), min(half_y, opening.center_hu + span)
    return (x0, x1, y0, y1, floor, ceiling)


def build_world_hull(
    heightfield: HeightField,
    border_style: BorderStyle,
    *,
    first_id: int,
    visgroup_id: int,
    tiles_x: int,
    tiles_y: int,
    seamless_skybox_rim: bool = False,
    border_material_override: str | None = None,
    open_water_edges: tuple[str, ...] = (),
    openings: tuple[VistaOpening, ...] = (),
    seed: int | None = None,
    procedural_vistas: bool = True,
    include_vista_clips: bool | None = None,
    z_offset_hu: float = 0.0,
) -> tuple[Solid, ...]:
    """Seal the perimeter with an opaque lower rim and sky above it.

    Each rim segment and its sky brush share a cap. Their combined collision
    fills the full side up to the sky ceiling, leaving no ledge behind the rim.
    For closed ``ROCK_EDGE`` perimeters, 2 to 4 procedural valley/gorge vista
    openings replace the opaque rock wall with leak-tight ``tools/toolsskybox``
    and inset ``tools/toolsclip`` barriers so players/vehicles see out into the
    3D skybox without leaks or walking off the map.
    When ``seamless_skybox_rim`` is True and ``border_style`` is ``ROCK_EDGE``,
    the perimeter walls use pure ``tools/toolsskybox`` so the 3D-skybox mountain
    ring continues the canyon rim seamlessly without a dark vertical rock fence.
    """

    z_offset = float(z_offset_hu)
    if not math.isfinite(z_offset):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be finite", "z_offset_hu")

    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    # Clamp hull brushes strictly below Source VBSP's ±16384 HU HashVec limit so large maps up to
    # 32640x32640 HU compile cleanly without "Brush bounds out of range" or "HashVec" errors.
    # Maps <= 32576 HU keep the full 64 HU hull wall bit-identically.
    outer_x = min(half_x + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    outer_y = min(half_y + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    inner_x = min(half_x, outer_x - HULL_MIN_THICKNESS_HU)
    inner_y = min(half_y, outer_y - HULL_MIN_THICKNESS_HU)
    field = heightfield.values
    field_min = float(field.min()) + z_offset
    field_max = float(field.max()) + z_offset
    if field_min < -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU + 64.0 or field_max > SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU - 128.0:
        raise SourceExportError(
            "z_offset_out_of_bounds",
            (
                f"Shifted terrain Z [{field_min:.1f}, {field_max:.1f}] HU leaves insufficient hull clearance "
                f"inside Source VBSP safe bounds ±{SOURCE_MAX_COORD_HU:g} HU (z_offset_hu={z_offset:g})"
            ),
            "z_offset_hu",
        )
    floor = max(field_min - HULL_FLOOR_CLEARANCE_HU, -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
    ceiling = min(field_max + HULL_CEILING_CLEARANCE_HU, SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU)
    material, texture_scale = _BORDER_SURFACES[border_style]
    if border_material_override:
        material = border_material_override

    hull: list[Solid] = []
    for bottom, top in ((floor - HULL_THICKNESS_HU, floor), (ceiling, ceiling + HULL_THICKNESS_HU)):
        solid = box_solid(
            next_id=first_id + 7 * len(hull),
            min_x_hu=-outer_x,
            max_x_hu=outer_x,
            min_y_hu=-outer_y,
            max_y_hu=outer_y,
            min_z_hu=bottom,
            max_z_hu=top,
            material=_SKY,
        )
        hull.append(replace(solid, visgroup_id=visgroup_id))

    if seamless_skybox_rim and border_style is BorderStyle.ROCK_EDGE:
        side_boxes = (
            (-outer_x, outer_x, -outer_y, -inner_y),
            (-outer_x, outer_x, inner_y, outer_y),
            (-outer_x, -inner_x, -inner_y, inner_y),
            (inner_x, outer_x, -inner_y, inner_y),
        )
        for x0, x1, y0, y1 in side_boxes:
            solid = box_solid(
                next_id=first_id + 7 * len(hull),
                min_x_hu=x0,
                max_x_hu=x1,
                min_y_hu=y0,
                max_y_hu=y1,
                min_z_hu=floor,
                max_z_hu=ceiling,
                material=_SKY,
            )
            hull.append(replace(solid, visgroup_id=visgroup_id))
        if include_vista_clips:
            effective_openings = (
                openings
                if len(openings) >= 2 or not procedural_vistas
                else procedural_vista_openings(
                    heightfield,
                    seed=seed if seed is not None else _default_vista_seed(heightfield),
                    open_water_edges=open_water_edges,
                    existing_openings=openings,
                )
            )
            clip_floor = max(field_min - 256.0, floor)
            for opening in effective_openings:
                cx0, cx1, cy0, cy1, cz0, cz1 = _vista_clip_box_for_opening(
                    opening, half_x=half_x, half_y=half_y, floor=clip_floor, ceiling=ceiling
                )
                clip_solid = box_solid(
                    next_id=first_id + 7 * len(hull),
                    min_x_hu=cx0,
                    max_x_hu=cx1,
                    min_y_hu=cy0,
                    max_y_hu=cy1,
                    min_z_hu=cz0,
                    max_z_hu=cz1,
                    material=_CLIP,
                )
                hull.append(replace(clip_solid, visgroup_id=visgroup_id))
        return tuple(hull)

    effective_openings: tuple[VistaOpening, ...] = ()
    if border_style is BorderStyle.ROCK_EDGE:
        if len(openings) >= 2:
            effective_openings = openings
        elif procedural_vistas:
            effective_openings = procedural_vista_openings(
                heightfield,
                seed=seed if seed is not None else _default_vista_seed(heightfield),
                open_water_edges=open_water_edges,
                existing_openings=openings,
            )
        else:
            effective_openings = openings

    edge_samples = (field[0, :] + z_offset, field[-1, :] + z_offset, field[:, 0] + z_offset, field[:, -1] + z_offset)
    if border_style is BorderStyle.ROCK_EDGE:
        x = np.linspace(-inner_x, inner_x, tiles_x + 1)
        y = np.linspace(-inner_y, inner_y, tiles_y + 1)
        south, north = (_rock_crest(edge, x) for edge in edge_samples[:2])
        west, east = (_rock_crest(edge, y) for edge in edge_samples[2:])
        south[0] = west[0] = max(south[0], west[0])
        south[-1] = east[0] = max(south[-1], east[0])
        north[0] = west[-1] = max(north[0], west[-1])
        north[-1] = east[-1] = max(north[-1], east[-1])
        x = np.r_[-outer_x, x, outer_x]
        south = np.r_[south[0], south, south[-1]]
        north = np.r_[north[0], north, north[-1]]
    else:
        height = max(float(edge.max()) for edge in edge_samples) + _FORTIFIED_REVEAL_HU
        x, y = (-outer_x, outer_x), (-inner_y, inner_y)
        south = north = west = east = (height, height)

    # The north and south runs fill the outer corners. Face order follows box_solid.
    open_set = set(open_water_edges)
    edges = (
        ("south", True, -outer_y, -inner_y, 4, x, south),
        ("north", True, inner_y, outer_y, 5, x, north),
        ("west", False, -outer_x, -inner_x, 3, y, west),
        ("east", False, inner_x, outer_x, 2, y, east),
    )
    opened_any_vista: set[int] = set()
    for edge_name, along_x, cross_start, cross_stop, inward, positions, crests in edges:
        if edge_name in open_set:
            x0, x1, y0, y1 = (
                (-outer_x, outer_x, cross_start, cross_stop)
                if along_x
                else (cross_start, cross_stop, -inner_y, inner_y)
            )
            solid = box_solid(
                next_id=first_id + 7 * len(hull),
                min_x_hu=x0, max_x_hu=x1, min_y_hu=y0, max_y_hu=y1,
                min_z_hu=floor, max_z_hu=ceiling, material=_SKY,
            )
            hull.append(replace(solid, visgroup_id=visgroup_id))
            continue
        spans = zip(positions[:-1], positions[1:], crests[:-1], crests[1:], strict=True)
        for start, stop, start_z, stop_z in spans:
            x0, x1, y0, y1 = (start, stop, cross_start, cross_stop) if along_x else (cross_start, cross_stop, start, stop)
            if effective_openings and _span_in_openings(edge_name, float(start), float(stop), effective_openings):
                # Open this vista span with a full-height leak-tight tools/toolsskybox brush.
                solid = box_solid(
                    next_id=first_id + 7 * len(hull),
                    min_x_hu=x0, max_x_hu=x1, min_y_hu=y0, max_y_hu=y1,
                    min_z_hu=floor, max_z_hu=ceiling, material=_SKY,
                )
                hull.append(replace(solid, visgroup_id=visgroup_id))
                mid = 0.5 * (float(start) + float(stop))
                for idx_op, op in enumerate(effective_openings):
                    if op.edge == edge_name and abs(mid - op.center_hu) <= op.half_width_hu:
                        opened_any_vista.add(idx_op)
                continue
            for bottom, top, join, surface, scale in (
                (floor, start_z, 0, material, texture_scale),
                (start_z, ceiling, 1, _SKY, 0.25),
            ):
                solid = box_solid(
                    next_id=first_id + 7 * len(hull),
                    min_x_hu=x0, max_x_hu=x1, min_y_hu=y0, max_y_hu=y1,
                    min_z_hu=bottom, max_z_hu=top, material=_NODRAW,
                )
                solid = _sloped_cap(solid, join, start, stop, start_z, stop_z, along_x=along_x)
                sides = list(solid.sides)
                uaxis, vaxis = axis_aligned_texture_axes(sides[inward].plane, scale)
                sides[inward] = replace(sides[inward], material=surface, uaxis=uaxis, vaxis=vaxis, lightmapscale=64)
                hull.append(replace(solid, sides=tuple(sides), visgroup_id=visgroup_id))

    if effective_openings and (include_vista_clips is not False):
        clip_floor = max(field_min - 256.0, floor)
        for opening in effective_openings:
            cx0, cx1, cy0, cy1, cz0, cz1 = _vista_clip_box_for_opening(
                opening, half_x=half_x, half_y=half_y, floor=clip_floor, ceiling=ceiling
            )
            clip_solid = box_solid(
                next_id=first_id + 7 * len(hull),
                min_x_hu=cx0,
                max_x_hu=cx1,
                min_y_hu=cy0,
                max_y_hu=cy1,
                min_z_hu=cz0,
                max_z_hu=cz1,
                material=_CLIP,
            )
            hull.append(replace(clip_solid, visgroup_id=visgroup_id))
    return tuple(hull)


def build_vista_clip_brushes(
    heightfield: HeightField,
    openings: tuple[VistaOpening, ...],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None,
    z_offset_hu: float = 0.0,
) -> tuple[Solid, ...]:
    """Place invisible ``tools/toolsclip`` barriers across open canyon exits behind the rock blockade.

    Using ``tools/toolsclip`` (not ``toolsplayerclip``) blocks both infantry and Empires vehicles/tanks
    while preserving an unobstructed sightline out into the 3D-skybox valley.
    """

    if not openings:
        return ()
    z_offset = float(z_offset_hu)
    if not math.isfinite(z_offset):
        raise SourceExportError("invalid_z_offset", "z_offset_hu must be finite", "z_offset_hu")
    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    floor = max(float(heightfield.values.min()) + z_offset - 256.0, -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
    ceiling = min(float(heightfield.values.max()) + z_offset + HULL_CEILING_CLEARANCE_HU, SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU)
    solids: list[Solid] = []
    for opening in openings:
        x0, x1, y0, y1, cz0, cz1 = _vista_clip_box_for_opening(
            opening, half_x=half_x, half_y=half_y, floor=floor, ceiling=ceiling
        )
        first_id = ids.allocate()
        for _ in range(6):
            ids.allocate()
        solid = box_solid(
            next_id=first_id,
            min_x_hu=x0,
            max_x_hu=x1,
            min_y_hu=y0,
            max_y_hu=y1,
            min_z_hu=cz0,
            max_z_hu=cz1,
            material=_CLIP,
        )
        solids.append(replace(solid, visgroup_id=visgroup_id))
    return tuple(solids)
