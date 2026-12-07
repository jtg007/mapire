"""Dirt paths projected onto the displacement faces as Source `info_overlay`s.

Overlay coordinates use the flat displacement base plane (Z = 0). Adjacent
quads share both a cross-section and its texture coordinate, including at bends.
"""

from __future__ import annotations

import math

from core import ProjectState
from core.track_geometry import XY, meander_lateral_offset, track_polylines

from .errors import SourceExportError
from .procedural_textures import COUNTRY_DIRT_TRACK_MATERIAL
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

TRACK_MATERIAL = COUNTRY_DIRT_TRACK_MATERIAL
# The lower of two dirt stamps in the track texture. Use its middle for
# connected pieces and its naturally faded ends only for line endpoints.
TRACK_V_RANGE = (0.5, 1.0)
TRACK_REPEAT_U = (0.25, 0.75)
TRACK_VISIBLE_WIDTH_FRACTION = 0.52  # median width at alpha >= 128 in the middle of the stamp
# Shared organic road meander amplitude (HU) used identically by info_overlay tracks,
# 2D/3D previews, and synchronized dirt-blend paths so roads stay inside narrow corridors
# and never drift laterally from their underlying terrain blend.
TRACK_OVERLAY_MEANDER_HU = 120.0
MAX_OVERLAYS = 512
OVERLAY_RESERVE = 32
MAX_FACES_PER_OVERLAY = 64


def track_v_range_for_material(material_name: str) -> tuple[float, float]:
    """Return ``(StartV, EndV)`` band matching ``material_name``'s stamp layout."""

    return (0.0, 1.0) if "road_overlay" in material_name.lower() else TRACK_V_RANGE


def _displacement_faces(solids: tuple[Solid, ...]) -> list[tuple[int, float, float, float, float]]:
    faces = []
    for solid in solids:
        for side in solid.sides:
            if side.displacement is not None:
                xs = [point.x for point in side.plane]
                ys = [point.y for point in side.plane]
                faces.append((side.vmf_id, min(xs), max(xs), min(ys), max(ys)))
    return faces


def _cross_sections(
    line: tuple[XY, ...],
    lengths: list[float],
    counts: list[int],
    half_width: float,
    *,
    seed: int = 0,
    meander_hu: float = 135.0,
) -> list[tuple[XY, XY]]:
    """Return shared right/left edge points at bends and along straight repeats."""

    directions = [
        ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        for a, b, length in zip(line, line[1:], lengths)
    ]
    offsets: list[XY] = []
    for i, (dx, dy) in enumerate(directions):
        if i == 0:
            offsets.append((-dy * half_width, dx * half_width))
            continue
        px, py = directions[i - 1]
        # Intersect the two offset sides at the bend. Limit the longitudinal
        # excursion on tight corners so the adjacent quads cannot fold back.
        dot = px * dx + py * dy
        cross = abs(px * dy - py * dx)
        denominator = 1.0 + dot
        safe_slide = 0.45 * min(lengths[i - 1] / counts[i - 1], lengths[i] / counts[i])
        if denominator < 1e-6:
            offsets.append((-dy * half_width, dx * half_width))
            continue
        scale = half_width / denominator
        if cross > 0.0:
            scale = min(scale, safe_slide / cross)
        offsets.append((-(py + dy) * scale, (px + dx) * scale))
    dx, dy = directions[-1]
    offsets.append((-dy * half_width, dx * half_width))

    def section(point: XY, offset: XY) -> tuple[XY, XY]:
        x, y = point
        dx, dy = offset
        return (x - dx, y - dy), (x + dx, y + dy)

    result = []
    for i, (ax, ay) in enumerate(line[:-1]):
        dx, dy = directions[i]
        count = counts[i]
        result.append(section((ax, ay), offsets[i]))
        for step in range(1, count):
            u = step / count
            distance = lengths[i] * u
            px, py = ax + dx * distance, ay + dy * distance
            # Point-symmetric organic country-road meander (locked to displacement dirt bed) plus
            # natural ±16% width variation breaks ruler-straight highway stripes while keeping every
            # shared quad cross-section watertight and 100% inside the carved drivable corridor.
            lat = meander_lateral_offset(
                px, py, u, lengths[i],
                amplitude_hu=min(float(meander_hu), half_width * 0.65),
                seed=seed,
            )
            w_wave = 0.65 * math.cos(px * 0.0029 + py * 0.0037) + 0.35 * math.cos(px * 0.0053 - py * 0.0041)
            w_mod = half_width * (1.0 + 0.16 * w_wave * math.sin(math.pi * u))
            result.append(section((px - dy * lat, py + dx * lat), (-dy * w_mod, dx * w_mod)))
    result.append(section(line[-1], offsets[-1]))
    return result


def _simplify_rdp(line: tuple[XY, ...], tolerance: float) -> tuple[XY, ...]:
    """Iterative Ramer-Douglas-Peucker simplification preserving exact endpoints."""

    if len(line) <= 2 or tolerance <= 0.0:
        return line
    keep = {0, len(line) - 1}
    stack = [(0, len(line) - 1)]
    while stack:
        start, end = stack.pop()
        ax, ay = line[start]
        bx, by = line[end]
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        best_dist = -1.0
        best_idx = -1
        for i in range(start + 1, end):
            px, py = line[i]
            if length_sq <= 1e-12:
                dist = math.hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
                dist = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
            if dist > best_dist:
                best_dist = dist
                best_idx = i
        if best_dist > tolerance and best_idx >= 0:
            keep.add(best_idx)
            stack.append((start, best_idx))
            stack.append((best_idx, end))
    return tuple(line[i] for i in sorted(keep))


def _fit_lines_to_budget(lines: tuple[tuple[XY, ...], ...], budget: int) -> tuple[tuple[XY, ...], ...]:
    """Simplify overlay polylines just enough to stay within Source's overlay budget."""

    def segment_count(candidate: tuple[tuple[XY, ...], ...]) -> int:
        return sum(max(0, len(line) - 1) for line in candidate)

    if segment_count(lines) <= budget:
        return lines
    if len(lines) > budget:
        raise SourceExportError("too_many_path_overlays", f"more than {budget} track lines", "route_track_width_hu")

    # Leave a small margin for straight-segment texture repeats when simplification is needed.
    target = max(len(lines), int(budget * 0.85))
    low = 0.0
    high = 8.0
    simplified = tuple(_simplify_rdp(line, high) for line in lines)
    while segment_count(simplified) > target and high < 1e9:
        low = high
        high *= 2.0
        simplified = tuple(_simplify_rdp(line, high) for line in lines)
    if segment_count(simplified) > budget:
        simplified = tuple((line[0], line[-1]) for line in lines)
        return simplified

    best = simplified
    for _ in range(14):
        mid = (low + high) * 0.5
        candidate = tuple(_simplify_rdp(line, mid) for line in lines)
        if segment_count(candidate) <= target:
            best = candidate
            high = mid
        else:
            low = mid
    return best


def build_path_overlays(
    state: ProjectState,
    solids: tuple[Solid, ...],
    width_hu: float,
    ids: DeterministicIdAllocator,
    *,
    material: str = TRACK_MATERIAL,
    main_only: bool = False,
) -> tuple[VMFEntity, ...]:
    """Lay connected path decals and let joins reach into the receiving path."""

    if width_hu <= 0.0:
        return ()
    # A branch cut a full visible width from its trunk leaves grass between
    # the two faded edges. Cut inside the trunk's visible half-width instead.
    budget = MAX_OVERLAYS - OVERLAY_RESERVE
    lines = _fit_lines_to_budget(
        track_polylines(state, clearance_hu=width_hu * 0.4, main_only=main_only), budget
    )
    lengths = [[math.dist(a, b) for a, b in zip(line, line[1:])] for line in lines]
    decal_width = width_hu / TRACK_VISIBLE_WIDTH_FRACTION
    repeat = decal_width  # middle half of a square texture, along both U and V
    if sum(map(len, lengths)) > budget:
        raise SourceExportError("too_many_path_overlays", f"more than {budget} route segments", "route_track_width_hu")
    counts = [[math.ceil(length / repeat) for length in pieces] for pieces in lengths]
    while sum(map(sum, counts)) > budget:
        repeat *= 1.1
        counts = [[math.ceil(length / repeat) for length in pieces] for pieces in lengths]

    mat_name = material or TRACK_MATERIAL
    v_range = track_v_range_for_material(mat_name)
    faces = _displacement_faces(solids)
    entities: list[VMFEntity] = []
    for line, line_lengths, line_counts in zip(lines, lengths, counts):
        sections = _cross_sections(
            line, line_lengths, line_counts, decal_width / 2.0,
            seed=int(state.seed), meander_hu=TRACK_OVERLAY_MEANDER_HU,
        )
        us = [0.0] + [TRACK_REPEAT_U[i % 2] for i in range(1, len(sections) - 1)] + [1.0]
        for (right0, left0), (right1, left1), start_u, end_u in zip(sections, sections[1:], us, us[1:]):
            corners = (right0, left0, left1, right1)
            xs, ys = zip(*corners)
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            sides = [
                face for face, x0, x1, y0, y1 in faces
                if x0 < max_x and x1 > min_x and y0 < max_y and y1 > min_y
            ]
            if not sides:
                continue
            if len(sides) > MAX_FACES_PER_OVERLAY:
                raise SourceExportError("path_overlay_faces", "overlay touches too many faces", "route_track_width_hu")
            cx, cy = sum(xs) / 4.0, sum(ys) / 4.0
            origin = f"{format_float(cx)} {format_float(cy)} 0"
            properties = [
                ("material", mat_name),
                ("sides", " ".join(str(side) for side in sides)),
                ("RenderOrder", "0"),
                ("StartU", format_float(start_u)),
                ("EndU", format_float(end_u)),
                ("StartV", format_float(v_range[0])),
                ("EndV", format_float(v_range[1])),
                ("BasisOrigin", origin),
                ("BasisU", "1 0 0"),
                ("BasisV", "0 1 0"),
                ("BasisNormal", "0 0 1"),
            ]
            for number, (x, y) in enumerate(corners):
                properties.append((f"uv{number}", f"{format_float(x - cx)} {format_float(y - cy)} 0"))
            properties += [("fademindist", "-1"), ("origin", origin)]
            entities.append(VMFEntity(entity_id=ids.allocate(), classname="info_overlay", properties=tuple(properties)))
    return tuple(entities)
