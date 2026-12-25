"""Modular helpers for V2 Prop Spray, Foliage Erase, Polygon Prop Zones, Ramp/Paint symmetry, and Multi-Select.

Kept separate from ``ui/map_editor.py`` and ``ui/viewport_3d.py`` so both 2D and 3D
views share identical deterministic behavior without inflating either monolith.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import math
from typing import Sequence

from core.layout import ManualProp, Point2D
from core.stock_prop_scaling import quantize_stock_prop_scale
from core.project_state import ProjectState
from core.prop_zones import (
    FoliageEraseStroke,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    mirror_foliage_erase_strokes,
    mirror_prop_zone,
    point_in_erase_strokes,
)
from core.symmetry import (
    SymmetryMode,
    symmetric_polylines,
    symmetric_transforms,
)
from core.terrain.grade_ramp import RampMetrics
from core.terrain_settings import SculptFalloff, SculptKind, SculptStroke
from core.texture_paint import (
    TexturePaintMode,
    TexturePaintStroke,
    mirror_texture_paint_strokes,
)

from .tools import Selection, SelectionKind


class PropToolMode(str, Enum):
    """Sub-modes exposed under the unified Prop / Foliage editor tool."""

    PLACE = "place"
    SPRAY = "spray"
    ERASE = "erase"
    ZONE = "zone"


# Minimum spacing (HU) between sprayed manual props per kind.
SPRAY_MIN_SPACING_HU: dict[str, float] = {
    "tree": 340.0,
    "tree_small": 220.0,
    "bush": 115.0,
    "rock_large": 360.0,
    "rock_medium": 210.0,
    "cliff_rock": 480.0,
}


def ramp_grade_rgb(grade_class: str) -> tuple[float, float, float]:
    """Normalized RGB preview color for Ramp-Brush climbability (green / yellow / red)."""

    if grade_class == "drivable":
        return (0.27, 0.83, 0.51)
    if grade_class == "steep":
        return (0.96, 0.78, 0.26)
    return (1.0, 0.36, 0.36)


def ramp_grade_hex(grade_class: str) -> str:
    """Hex color string for 2D Ramp-Brush preview (green <= 20°, yellow 20-28°, red > 28°)."""

    if grade_class == "drivable":
        return "#45d483"
    if grade_class == "steep":
        return "#f5c842"
    return "#ff5c5c"


def ramp_grade_label(metrics: RampMetrics) -> str:
    """Concise live readout for 2D badge and 3D hint pill."""

    verdict = {
        "drivable": "Tank OK",
        "steep": "Steep",
        "too_steep": "Too steep!",
    }.get(metrics.grade_class, "")
    sign = "+" if metrics.delta_z_hu >= 0.0 else ""
    return f"{metrics.length_hu:,.0f} HU · Δ{sign}{metrics.delta_z_hu:.0f} HU · {metrics.slope_degrees:.1f}° ({verdict})".replace(
        ",", " "
    )


def texture_paint_rgb(mode: TexturePaintMode) -> tuple[float, float, float]:
    """Normalized RGB brush indicator color for each Texture-Alpha-Paint mode."""

    return {
        TexturePaintMode.CLIFF_ROCK: (0.76, 0.65, 0.54),
        TexturePaintMode.GRASS_FLOOR: (0.38, 0.85, 0.48),
        TexturePaintMode.DIRT_GRAVEL: (0.88, 0.68, 0.36),
        TexturePaintMode.ERASE_PAINT: (0.45, 0.80, 0.98),
    }[mode]


def texture_paint_hex(mode: TexturePaintMode) -> str:
    return {
        TexturePaintMode.CLIFF_ROCK: "#c2a68a",
        TexturePaintMode.GRASS_FLOOR: "#61d97a",
        TexturePaintMode.DIRT_GRAVEL: "#e0ad5c",
        TexturePaintMode.ERASE_PAINT: "#73ccfa",
    }[mode]


def prop_zone_rgb(kind: PropZoneKind) -> tuple[float, float, float]:
    """Normalized RGB tint for V2 polygon prop zones."""

    return {
        PropZoneKind.FOREST: (0.28, 0.82, 0.48),
        PropZoneKind.BUSH: (0.62, 0.88, 0.36),
        PropZoneKind.ROCK: (0.88, 0.66, 0.36),
        PropZoneKind.EXCLUSION: (0.98, 0.34, 0.34),
    }[kind]


def prop_zone_hex(kind: PropZoneKind) -> str:
    return {
        PropZoneKind.FOREST: "#47d17a",
        PropZoneKind.BUSH: "#9ee05c",
        PropZoneKind.ROCK: "#e0a85c",
        PropZoneKind.EXCLUSION: "#fa5757",
    }[kind]


def build_sculpt_strokes_symmetric(
    kind: SculptKind,
    points: Sequence[Point2D],
    radius_hu: float,
    strength: float,
    target_height_hu: float | None,
    symmetry_mode: SymmetryMode,
    falloff: SculptFalloff = SculptFalloff.SOFT,
) -> tuple[SculptStroke, ...]:
    """Build primary + all mirrored sculpt strokes under ``180°``/``X``/``Y``/``4-way`` symmetry."""

    pts = tuple(points)
    primary = SculptStroke(
        kind=kind,
        points=pts,
        radius_hu=float(radius_hu),
        strength=float(strength),
        target_height_hu=target_height_hu,
        falloff=falloff,
    )
    partners = symmetric_polylines(pts, symmetry_mode)
    if not partners:
        return (primary,)
    mirrored_strokes: list[SculptStroke] = []
    for idx, mirrored in enumerate(partners):
        # For asymmetric directed CLIFF escarpments, reflections (MIRROR_X, MIRROR_Y,
        # and the two reflection quadrants of QUAD_XY) flip handedness, so reversing
        # the polyline keeps the elevated cliff shelf on the matching symmetric side.
        is_reflection = (
            symmetry_mode in (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y)
            or (symmetry_mode is SymmetryMode.QUAD_XY and idx in (0, 1))
        )
        eff_pts = tuple(reversed(mirrored)) if (kind is SculptKind.CLIFF and is_reflection) else mirrored
        mirrored_strokes.append(
            SculptStroke(
                kind=kind,
                points=eff_pts,
                radius_hu=float(radius_hu),
                strength=float(strength),
                target_height_hu=target_height_hu,
                falloff=falloff,
            )
        )
    return (primary, *mirrored_strokes)


def build_paint_strokes_symmetric(
    mode: TexturePaintMode,
    points: Sequence[Point2D],
    radius_hu: float,
    strength: float,
    hardness: float,
    symmetry_mode: SymmetryMode,
) -> tuple[TexturePaintStroke, ...]:
    """Build primary + all mirrored texture-paint strokes under ``180°``/``X``/``Y``/``4-way``."""

    stroke = TexturePaintStroke(
        mode=mode,
        points=tuple(points),
        radius_hu=float(radius_hu),
        strength=float(strength),
        hardness=float(hardness),
    )
    return mirror_texture_paint_strokes(stroke, symmetry_mode)


def build_erase_strokes_symmetric(
    points: Sequence[Point2D],
    radius_hu: float,
    symmetry_mode: SymmetryMode,
    *,
    kinds: tuple[str, ...] = (),
) -> tuple[FoliageEraseStroke, ...]:
    """Build primary + all mirrored foliage-erase strokes under ``180°``/``X``/``Y``/``4-way``."""

    stroke = FoliageEraseStroke(points=tuple(points), radius_hu=float(radius_hu), kinds=tuple(kinds))
    return mirror_foliage_erase_strokes(stroke, symmetry_mode)


def build_prop_zones_symmetric(
    kind: PropZoneKind,
    points: Sequence[Point2D],
    density: float,
    symmetry_mode: SymmetryMode,
    existing_zone_ids: Sequence[str],
    *,
    seed_offset: int = 0,
    mix: Sequence[PropMixEntry] = (),
) -> tuple[PropZone, ...]:
    """Build primary + mirrored V2 polygon prop zones with unique deterministic IDs."""

    used = set(existing_zone_ids)
    idx = 1
    while f"pzone-{idx}" in used:
        idx += 1
    primary_id = f"pzone-{idx}"
    used.add(primary_id)
    primary = PropZone(
        zone_id=primary_id,
        kind=kind,
        points=tuple(points),
        density=float(density),
        seed_offset=int(seed_offset),
        mix=tuple(mix),
    )
    return mirror_prop_zone(primary, symmetry_mode, used)


def collect_erased_manual_prop_ids(
    state: ProjectState,
    strokes: Sequence[FoliageEraseStroke],
) -> tuple[str, ...]:
    """Return IDs of ``state.manual_props`` falling inside any foliage-erase stroke."""

    if not strokes or not state.manual_props:
        return ()
    return tuple(
        prop.prop_id
        for prop in state.manual_props
        if point_in_erase_strokes(prop.x, prop.y, prop.kind_id, strokes)
    )


def _deterministic_u01(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def generate_spray_props(
    points: Sequence[Point2D],
    *,
    radius_hu: float,
    density: float,
    kind_id: str,
    model_path: str | None,
    z_offset_hu: float,
    symmetry_mode: SymmetryMode,
    existing_prop_ids: Sequence[str],
    existing_positions: Sequence[tuple[float, float]] = (),
    half_width_hu: float = 16384.0,
    half_height_hu: float = 16384.0,
    seed: int = 0,
    max_new_props: int = 120,
    field=None,
    water_level_hu: float | None = None,
    structures: Sequence = (),
    state: ProjectState | None = None,
    mix: Sequence[PropMixEntry] = (),
    scale: float = 1.0,
) -> tuple[ManualProp, ...]:
    """Deterministically generate organic, spaced ``ManualProp`` placements along a spray stroke.

    Honors ``180°`` / ``X`` / ``Y`` / ``4-way`` symmetry, minimum footprint spacing, water/slope
    guards, and structure/base keep-clear margins without ever truncating a symmetry group mid-way.
    """

    if not points or radius_hu <= 0.0:
        return ()

    from core.structures import STRUCTURE_KEEP_CLEAR_MARGIN_HU, point_inside_structure_footprint

    q_scale = quantize_stock_prop_scale(scale)
    base_spacing = SPRAY_MIN_SPACING_HU.get(kind_id, 220.0) * max(0.5, q_scale)
    eff_density = max(0.25, min(3.0, float(density)))
    min_spacing = max(56.0, base_spacing / math.sqrt(eff_density))
    min_sq = min_spacing * min_spacing
    edge_margin = max(192.0, base_spacing * 0.6)
    is_foliage = kind_id in ("tree", "tree_small", "bush")
    eff_structures = tuple(structures) if structures else (state.structures if state is not None else ())
    circle_clears: list[tuple[float, float, float]] = []
    if state is not None:
        for b in (state.be_base, state.nf_base):
            if b is not None:
                circle_clears.append((float(b.x), float(b.y), 900.0))
        for r in state.resources:
            circle_clears.append((float(r.x), float(r.y), 220.0))
        for p in state.build_plots:
            circle_clears.append((float(p.x), float(p.y), float(p.radius_hu) + 48.0))

    occupied: list[tuple[float, float]] = [(float(x), float(y)) for x, y in existing_positions]
    used_ids = set(existing_prop_ids)

    def _next_prop_id() -> str:
        n = len(used_ids) + 1
        while f"prop-{n}" in used_ids:
            n += 1
        pid = f"prop-{n}"
        used_ids.add(pid)
        return pid

    def _is_clear(x: float, y: float) -> bool:
        if abs(x) > half_width_hu - edge_margin or abs(y) > half_height_hu - edge_margin:
            return False
        for cx, cy, rad in circle_clears:
            if (x - cx) ** 2 + (y - cy) ** 2 < rad * rad:
                return False
        for struct in eff_structures:
            if point_inside_structure_footprint(struct, x, y, margin_hu=STRUCTURE_KEEP_CLEAR_MARGIN_HU * 0.5):
                return False
        if field is not None:
            fw_h = field.world_width_hu * 0.5
            fh_h = field.world_height_hu * 0.5
            sx = max(-fw_h, min(fw_h, x))
            sy = max(-fh_h, min(fh_h, y))
            z = float(field.sample_world(sx, sy))
            if water_level_hu is not None and is_foliage and z < float(water_level_hu) + 28.0:
                return False
            if is_foliage:
                step = 96.0
                x0, x1 = max(-fw_h, sx - step), min(fw_h, sx + step)
                y0, y1 = max(-fh_h, sy - step), min(fh_h, sy + step)
                gx = (field.sample_world(x1, sy) - field.sample_world(x0, sy)) / max(x1 - x0, 1.0)
                gy = (field.sample_world(sx, y1) - field.sample_world(sx, y0)) / max(y1 - y0, 1.0)
                if math.degrees(math.atan(math.hypot(gx, gy))) > 34.0:
                    return False
        for ox, oy in occupied:
            if (x - ox) ** 2 + (y - oy) ** 2 < min_sq:
                return False
        return True

    # Resample drag polyline at spacing proportional to brush radius.
    step_hu = max(64.0, min(float(radius_hu) * 0.65, min_spacing * 0.85))
    anchors: list[Point2D] = [points[0]]
    for a, b in zip(points, points[1:]):
        dist = math.hypot(b.x - a.x, b.y - a.y)
        if dist < 1e-3:
            continue
        steps = max(1, int(math.floor(dist / step_hu)))
        for s in range(1, steps + 1):
            t = s / steps
            anchors.append(Point2D(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))

    created: list[ManualProp] = []
    attempts_per_anchor = max(2, min(8, int(round(2.5 * eff_density))))

    valid_mix = tuple(item for item in mix if float(item.weight) > 0.0)
    mix_total_w = sum(float(item.weight) for item in valid_mix) if valid_mix else 0.0

    def _pick_entry(u_val: float) -> tuple[str, str | None]:
        if not valid_mix or mix_total_w <= 0.0:
            return kind_id, model_path
        target = u_val * mix_total_w
        acc = 0.0
        for item in valid_mix:
            acc += float(item.weight)
            if target <= acc:
                return item.kind_id, item.model_path
        last = valid_mix[-1]
        return last.kind_id, last.model_path

    for a_idx, center in enumerate(anchors):
        if len(created) >= max_new_props:
            break
        for sub in range(attempts_per_anchor):
            if len(created) >= max_new_props:
                break
            tag = f"spray|{seed}|{kind_id}|{a_idx}|{sub}|{center.x:.1f}|{center.y:.1f}"
            chosen_kind, chosen_model = _pick_entry(_deterministic_u01(tag + "|m"))
            r_frac = math.sqrt(_deterministic_u01(tag + "|r"))
            ang = _deterministic_u01(tag + "|a") * math.tau
            px = float(center.x) + math.cos(ang) * float(radius_hu) * r_frac
            py = float(center.y) + math.sin(ang) * float(radius_hu) * r_frac
            if not _is_clear(px, py):
                continue
            yaw = _deterministic_u01(tag + "|y") * 360.0
            variant = int(_deterministic_u01(tag + "|v") * 65536) % 65536
            sym_partners = symmetric_transforms(Point2D(px, py), yaw, symmetry_mode)
            valid_partners = [(m_pt, m_yaw) for m_pt, m_yaw in sym_partners if _is_clear(m_pt.x, m_pt.y)]
            # Never drop a symmetry partner mid-group when approaching max_new_props.
            if len(created) + 1 + len(valid_partners) > max_new_props:
                break
            p_main = ManualProp(
                prop_id=_next_prop_id(),
                kind_id=chosen_kind,
                x=px,
                y=py,
                yaw_degrees=yaw,
                variant=variant,
                z_offset_hu=float(z_offset_hu),
                model_path=chosen_model,
                scale=q_scale,
            )
            created.append(p_main)
            occupied.append((px, py))
            for m_pt, m_yaw in valid_partners:
                created.append(
                    ManualProp(
                        prop_id=_next_prop_id(),
                        kind_id=chosen_kind,
                        x=float(m_pt.x),
                        y=float(m_pt.y),
                        yaw_degrees=float(m_yaw),
                        variant=variant,
                        z_offset_hu=float(z_offset_hu),
                        model_path=chosen_model,
                        scale=q_scale,
                    )
                )
                occupied.append((float(m_pt.x), float(m_pt.y)))

    return tuple(created)


def selections_in_world_box(
    controller,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    *,
    include_props: bool = True,
) -> tuple[Selection, ...]:
    """Return all editable objects inside the world rectangle for 2D marquee multi-select."""

    lo_x, hi_x = min(float(min_x), float(max_x)), max(float(min_x), float(max_x))
    lo_y, hi_y = min(float(min_y), float(max_y)), max(float(min_y), float(max_y))
    state: ProjectState = controller.draft_state
    hits: list[Selection] = []

    if include_props:
        for prop in controller.props_for_edit():
            if lo_x <= prop.x <= hi_x and lo_y <= prop.y <= hi_y:
                hits.append(Selection.prop(prop.prop_id))
    for plot in state.build_plots:
        if lo_x <= plot.x <= hi_x and lo_y <= plot.y <= hi_y:
            hits.append(Selection.build_plot(plot.plot_id))
    for res in state.resources:
        if lo_x <= res.x <= hi_x and lo_y <= res.y <= hi_y:
            hits.append(Selection.resource(res.resource_id))
    for junc in state.junctions:
        if lo_x <= junc.x <= hi_x and lo_y <= junc.y <= hi_y:
            hits.append(Selection.junction(junc.junction_id))
    for zone in state.prop_zones:
        if zone.points:
            cx = sum(p.x for p in zone.points) / len(zone.points)
            cy = sum(p.y for p in zone.points) / len(zone.points)
            if lo_x <= cx <= hi_x and lo_y <= cy <= hi_y:
                hits.append(Selection.prop_zone(zone.zone_id))
    for struct in state.structures:
        if lo_x <= struct.x <= hi_x and lo_y <= struct.y <= hi_y:
            hits.append(Selection.structure(struct.structure_id))
    return tuple(hits)


__all__ = [
    "PropToolMode",
    "SPRAY_MIN_SPACING_HU",
    "build_erase_strokes_symmetric",
    "build_paint_strokes_symmetric",
    "build_prop_zones_symmetric",
    "build_sculpt_strokes_symmetric",
    "collect_erased_manual_prop_ids",
    "generate_spray_props",
    "prop_zone_hex",
    "prop_zone_rgb",
    "ramp_grade_hex",
    "ramp_grade_label",
    "ramp_grade_rgb",
    "selections_in_world_box",
    "texture_paint_hex",
    "texture_paint_rgb",
]
