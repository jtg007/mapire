"""Build a closed Empires skybox with a visible rim above the terrain edge."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from core.project_state import BorderStyle
from core.terrain.canyon import VistaOpening
from core.terrain.heightfield import HeightField

from .vmf.brush import axis_aligned_texture_axes, box_solid
from .vmf.document import Point3D, Solid
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

# The D-120 reference clearances and render heights are export-profile dimensions in HU.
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
) -> tuple[Solid, ...]:
    """Seal the perimeter with an opaque lower rim and sky above it.

    Each rim segment and its sky brush share a cap. Their combined collision
    fills the full side up to the sky ceiling, leaving no ledge behind the rim.
    When ``seamless_skybox_rim`` is True and ``border_style`` is ``ROCK_EDGE``,
    the perimeter walls use pure ``tools/toolsskybox`` so the 3D-skybox mountain
    ring continues the canyon rim seamlessly without a dark vertical rock fence.
    """

    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    outer_x = half_x + HULL_THICKNESS_HU
    outer_y = half_y + HULL_THICKNESS_HU
    field = heightfield.values
    floor = float(field.min()) - HULL_FLOOR_CLEARANCE_HU
    ceiling = float(field.max()) + HULL_CEILING_CLEARANCE_HU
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
            (-outer_x, outer_x, -outer_y, -half_y),
            (-outer_x, outer_x, half_y, outer_y),
            (-outer_x, -half_x, -half_y, half_y),
            (half_x, outer_x, -half_y, half_y),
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
        return tuple(hull)

    edge_samples = (field[0, :], field[-1, :], field[:, 0], field[:, -1])
    if border_style is BorderStyle.ROCK_EDGE:
        x = np.linspace(-half_x, half_x, tiles_x + 1)
        y = np.linspace(-half_y, half_y, tiles_y + 1)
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
        x, y = (-outer_x, outer_x), (-half_y, half_y)
        south = north = west = east = (height, height)

    # The north and south runs fill the outer corners. Face order follows box_solid.
    open_set = set(open_water_edges)
    edges = (
        ("south", True, -outer_y, -half_y, 4, x, south),
        ("north", True, half_y, outer_y, 5, x, north),
        ("west", False, -outer_x, -half_x, 3, y, west),
        ("east", False, half_x, outer_x, 2, y, east),
    )
    for edge_name, along_x, cross_start, cross_stop, inward, positions, crests in edges:
        if edge_name in open_set:
            x0, x1, y0, y1 = (
                (-outer_x, outer_x, cross_start, cross_stop)
                if along_x
                else (cross_start, cross_stop, -half_y, half_y)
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
    return tuple(hull)


def build_vista_clip_brushes(
    heightfield: HeightField,
    openings: tuple[VistaOpening, ...],
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None,
) -> tuple[Solid, ...]:
    """Place invisible ``tools/toolsclip`` barriers across open canyon exits behind the rock blockade.

    Using ``tools/toolsclip`` (not ``toolsplayerclip``) blocks both infantry and Empires vehicles/tanks
    while preserving an unobstructed sightline out into the 3D-skybox valley.
    """

    if not openings:
        return ()
    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    floor = float(heightfield.values.min()) - 256.0
    ceiling = float(heightfield.values.max()) + HULL_CEILING_CLEARANCE_HU
    solids: list[Solid] = []
    for opening in openings:
        span = opening.half_width_hu + opening.transition_hu + 256.0
        t = VISTA_CLIP_THICKNESS_HU
        inset = VISTA_CLIP_INSET_HU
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
        first_id = ids.allocate()
        for _ in range(6):
            ids.allocate()
        solid = box_solid(
            next_id=first_id,
            min_x_hu=x0,
            max_x_hu=x1,
            min_y_hu=y0,
            max_y_hu=y1,
            min_z_hu=floor,
            max_z_hu=ceiling,
            material=_CLIP,
        )
        solids.append(replace(solid, visgroup_id=visgroup_id))
    return tuple(solids)
