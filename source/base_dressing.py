"""Deterministic military base dressing: warm floodlights, perimeter fortifications, supplies & ground decals.

Every model, sprite, and decal here is verified ``official=True`` in the local Empires and mounted HL2 VPKs.
All solid placements strictly respect starter buildings, measured ``measure_footprints()`` factory/barracks
areas + exit lanes, route corridors, and terrain slope — sitting only on the rear/lateral base flanks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from core import Faction, HeightField, ProjectState
from core.analysis.footprints import measure_footprints
from core.props import BOWL_KEEP_CLEAR_HU, PROP_KINDS, PropPlacement
from core.terrain.noise import _rng
from core.track_geometry import track_polylines

from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

FLOODLIGHT_MODEL = "models/props_c17/lamppost03a_on.mdl"
FLOODLIGHT_SPRITE = "sprites/glow01.spr"
# Measured from studiohdr of lamppost03a_on.mdl: z=-0.1..450.3, arm along local +Y to +105.8 HU.
FLOODLIGHT_ARM_OFFSET_HU = 92.0
FLOODLIGHT_SPRITE_Z_HU = 430.0
FLOODLIGHT_SPOT_Z_HU = 418.0
FLOODLIGHT_SPOT_FORWARD_HU = 12.0
FLOODLIGHT_SPOT_LIGHT = "255 210 140 580"
FLOODLIGHT_SPOT_PITCH = -58.0
FLOODLIGHT_TARGET_COUNT_PER_BASE = 3
FLOODLIGHT_MIN_GAP_HU = 780.0
FLOODLIGHT_RADIUS_HU = 48.0

CONCRETE_BARRIER_MODEL = "models/common/props_general/concretebarrier.mdl"
HEDGEHOG_MODEL = "models/props/czechhedgehog.mdl"
ROADBLOCK_MODEL = "models/common/props_urban/roadblocks/roadblock01a.mdl"
PALLET_MODEL = "models/props/pallet.mdl"

BE_SUPPLY_MODELS: tuple[str, ...] = (
    "models/imperial/props/imp_crate1.mdl",
    "models/imperial/props/imp_crate2.mdl",
    "models/imperial/props/imp_crate3.mdl",
    "models/imperial/props/imp_crateammo.mdl",
)
NF_SUPPLY_MODELS: tuple[str, ...] = (
    "models/nf/props/nf_crate01.mdl",
    "models/nf/props/nf_crate02.mdl",
    "models/nf/props/nf_barrel01.mdl",
    "models/nf/props/nf_barrel02.mdl",
)

BASE_DECAL_TEXTURES: tuple[str, ...] = (
    "decals/decalstain002a",
    "decals/decalstain001a",
    "decals/decaltiremark001a",
    "maps/emp_mvalley/ground_overlay",
    "decals/debris_concrete001a",
)

MILITARY_GROUPS_PER_BASE = 4
MILITARY_GROUP_MIN_GAP_HU = 480.0
MILITARY_BARRIER_CLEARANCE_RADIUS_HU = 175.0
MILITARY_SUPPLY_CLEARANCE_RADIUS_HU = 120.0
BASE_DRESSING_MAX_SLOPE_DEGREES = 12.0
BASE_DECAL_COUNT_PER_BASE = 10

_PROP_KIND_BY_ID = {kind.kind_id: kind for kind in PROP_KINDS}


@dataclass(frozen=True)
class BaseDressingAnchor:
    """Minimal base geometry needed from starter placements (avoids circular imports)."""

    faction: Faction
    yaw_degrees: float
    commander_xy: tuple[float, float]
    barracks_xy: tuple[float, float]
    refinery_xy: tuple[float, float]
    vehicle_factory_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class BaseDressingResult:
    """Generated VMF entities plus obstacle circles for verification."""

    entities: tuple[VMFEntity, ...]
    floodlight_count: int
    military_prop_count: int
    decal_count: int
    solid_obstacles: tuple[tuple[float, float, float], ...]


def _local_slope_degrees(field: HeightField, x: float, y: float, step: float = 96.0) -> float:
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    x0, x1 = max(-half_w, x - step), min(half_w, x + step)
    y0, y1 = max(-half_h, y - step), min(half_h, y + step)
    gx = (field.sample_world(x1, y) - field.sample_world(x0, y)) / max(x1 - x0, 1.0)
    gy = (field.sample_world(x, y1) - field.sample_world(x, y0)) / max(y1 - y0, 1.0)
    return math.degrees(math.atan(math.hypot(gx, gy)))


def _segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _keep_clear_rectangles(
    state: ProjectState,
    field: HeightField,
    base_obstacles: tuple[tuple[float, float, float], ...],
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> tuple[bool, list[tuple[float, float, float, float, float]]]:
    report = measure_footprints(state, field, obstacles=base_obstacles, bases_only=True)
    keep: list[tuple[float, float, float, float, float]] = []
    for item in report.fits:
        if not item.fits or not item.anchor.startswith("base-"):
            continue
        keep.append((
            item.centre_x_hu,
            item.centre_y_hu,
            item.angle_degrees,
            item.length_hu + 2.0 * BOWL_KEEP_CLEAR_HU,
            item.width_hu + 2.0 * BOWL_KEEP_CLEAR_HU,
        ))
        if item.building == "vehicle_factory" and segments:
            best = None
            for (ax, ay), (bx, by) in segments:
                dx, dy = bx - ax, by - ay
                length_sq = dx * dx + dy * dy or 1.0
                t = max(0.0, min(1.0, ((item.centre_x_hu - ax) * dx + (item.centre_y_hu - ay) * dy) / length_sq))
                px, py = ax + t * dx, ay + t * dy
                d = math.hypot(px - item.centre_x_hu, py - item.centre_y_hu)
                if best is None or d < best[0]:
                    best = (d, px, py)
            if best is not None:
                d, px, py = best
                keep.append((
                    (item.centre_x_hu + px) / 2.0,
                    (item.centre_y_hu + py) / 2.0,
                    math.degrees(math.atan2(py - item.centre_y_hu, px - item.centre_x_hu)),
                    d + 2.0 * BOWL_KEEP_CLEAR_HU,
                    384.0 + 2.0 * BOWL_KEEP_CLEAR_HU,
                ))
    return report.all_fit, keep


def _prop_static(
    ids: DeterministicIdAllocator,
    model: str,
    x: float,
    y: float,
    z: float,
    yaw: float,
    *,
    solid: str = "6",
) -> VMFEntity:
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="prop_static",
        properties=(
            ("model", model),
            ("origin", f"{format_float(x)} {format_float(y)} {format_float(z)}"),
            ("angles", f"0 {format_float(yaw % 360.0)} 0"),
            ("skin", "0"),
            ("solid", solid),
            ("disablevertexlighting", "0"),
        ),
    )


def _infodecal(
    ids: DeterministicIdAllocator,
    texture: str,
    x: float,
    y: float,
    z: float,
) -> VMFEntity:
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="infodecal",
        properties=(
            ("texture", texture),
            ("origin", f"{format_float(x)} {format_float(y)} {format_float(z)}"),
        ),
    )


def build_base_dressing_entities(
    state: ProjectState,
    field: HeightField,
    anchors: Sequence[BaseDressingAnchor],
    existing_props: Iterable[PropPlacement],
    ids: DeterministicIdAllocator,
    *,
    decal_textures: Sequence[str] | None = None,
) -> BaseDressingResult:
    """Create deterministic warm base floodlights, perimeter military groups, and ground decals."""

    if not anchors:
        return BaseDressingResult((), 0, 0, 0, ())

    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    rng = _rng(int(state.seed), 193)

    solid_obstacles: list[tuple[float, float, float]] = [
        (p.x, p.y, _PROP_KIND_BY_ID[p.kind_id].footprint_radius_hu)
        for p in existing_props
        if p.kind_id in _PROP_KIND_BY_ID and _PROP_KIND_BY_ID[p.kind_id].collides
    ]
    added_obstacles: list[tuple[float, float, float]] = []

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for route in state.routes:
        for a, b in zip(route.points, route.points[1:]):
            segments.append(((float(a.x), float(a.y)), (float(b.x), float(b.y))))
    for line in track_polylines(state):
        for a, b in zip(line, line[1:]):
            segments.append((a, b))
    track_half = max(float(state.terrain_settings.route_track_width_hu), 384.0) / 2.0
    route_keep_clear = track_half + 320.0

    building_circles: list[tuple[float, float, float]] = []
    for anchor in anchors:
        building_circles.append((anchor.commander_xy[0], anchor.commander_xy[1], 380.0))
        building_circles.append((anchor.barracks_xy[0], anchor.barracks_xy[1], 420.0))
        building_circles.append((anchor.refinery_xy[0], anchor.refinery_xy[1], 420.0))
        if anchor.vehicle_factory_xy is not None:
            building_circles.append((anchor.vehicle_factory_xy[0], anchor.vehicle_factory_xy[1], 1400.0))
    for resource in state.resources:
        res_r = float(state.terrain_settings.resource_pad_radius_hu or 512.0)
        building_circles.append((float(resource.x), float(resource.y), res_r + 192.0))
    for plot in state.build_plots:
        building_circles.append((float(plot.x), float(plot.y), float(plot.radius_hu) + 192.0))

    initial_all_fit, keep_rects = _keep_clear_rectangles(state, field, tuple(solid_obstacles), segments)

    def spot_clear(x: float, y: float, radius: float, *, anchor: BaseDressingAnchor) -> bool:
        if abs(x) > half_w - 320.0 or abs(y) > half_h - 320.0:
            return False
        if _local_slope_degrees(field, x, y) > BASE_DRESSING_MAX_SLOPE_DEGREES:
            return False
        # Keep the forward vehicle exit lane wide open.
        fwd_rad = math.radians(anchor.yaw_degrees)
        fx, fy = math.cos(fwd_rad), math.sin(fwd_rad)
        rx, ry = x - anchor.commander_xy[0], y - anchor.commander_xy[1]
        along = rx * fx + ry * fy
        across = abs(-rx * fy + ry * fx)
        if along > -120.0 and across < 420.0 + radius:
            return False
        for bx, by, br in building_circles:
            if math.hypot(x - bx, y - by) < br + radius:
                return False
        for cx, cy, angle, length, width in keep_rects:
            a = math.radians(angle)
            r_along = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)
            r_across = -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)
            if abs(r_along) <= length / 2.0 + radius and abs(r_across) <= width / 2.0 + radius:
                return False
        for (ax, ay), (bx, by) in segments:
            if _segment_distance(x, y, ax, ay, bx, by) < route_keep_clear + radius:
                return False
        for ox, oy, orad in solid_obstacles:
            if math.hypot(x - ox, y - oy) < orad + radius + 32.0:
                return False
        return True

    def footprint_still_fits(extra: Sequence[tuple[float, float, float]]) -> bool:
        if not initial_all_fit:
            return True
        combined = tuple(solid_obstacles) + tuple(extra)
        return measure_footprints(state, field, obstacles=combined, bases_only=True).all_fit

    entities: list[VMFEntity] = []
    floodlight_count = 0
    military_prop_count = 0
    decal_count = 0

    for anchor in anchors:
        cx, cy = anchor.commander_xy
        fwd_rad = math.radians(anchor.yaw_degrees)
        # Aim floodlights slightly inward toward the base yard center (between commander and barracks/refinery).
        yard_x = (cx + anchor.barracks_xy[0] + anchor.refinery_xy[0]) / 3.0
        yard_y = (cy + anchor.barracks_xy[1] + anchor.refinery_xy[1]) / 3.0

        # 1. Warm floodlight masts (2-3 per base on rear/lateral perimeter).
        placed_lights: list[tuple[float, float]] = []
        # Preferred relative angles around the rear & side flanks (0 deg = forward toward enemy).
        light_rel_angles = (
            120.0, 240.0, 180.0, 145.0, 215.0, 100.0, 260.0,
            160.0, 200.0, 82.0, 278.0, 132.0, 228.0, 170.0, 190.0,
        )
        light_radii = (1120.0, 1320.0, 1520.0, 1720.0, 1920.0, 920.0)
        for rel_deg in light_rel_angles:
            if len(placed_lights) >= FLOODLIGHT_TARGET_COUNT_PER_BASE:
                break
            world_rad = fwd_rad + math.radians(rel_deg)
            for dist in light_radii:
                px = cx + dist * math.cos(world_rad)
                py = cy + dist * math.sin(world_rad)
                if any(math.hypot(px - lx, py - ly) < FLOODLIGHT_MIN_GAP_HU for lx, ly in placed_lights):
                    continue
                if not spot_clear(px, py, FLOODLIGHT_RADIUS_HU, anchor=anchor):
                    continue
                aim_deg = math.degrees(math.atan2(yard_y - py, yard_x - px)) % 360.0
                aim_rad = math.radians(aim_deg)
                # lamppost03a_on arm extends along local +Y -> yaw = aim - 90 deg.
                pole_yaw = (aim_deg - 90.0) % 360.0
                pz = field.sample_world(px, py) - 2.0
                head_x = px + FLOODLIGHT_ARM_OFFSET_HU * math.cos(aim_rad)
                head_y = py + FLOODLIGHT_ARM_OFFSET_HU * math.sin(aim_rad)
                if abs(head_x) > half_w - 256.0 or abs(head_y) > half_h - 256.0:
                    continue
                # Ensure lamp head sits well clear of terrain/cliffs (never clips into a wall).
                if (pz + FLOODLIGHT_SPOT_Z_HU) - field.sample_world(head_x, head_y) < 160.0:
                    continue
                obs = (px, py, FLOODLIGHT_RADIUS_HU)
                if not footprint_still_fits((obs,)):
                    continue
                entities.append(_prop_static(ids, FLOODLIGHT_MODEL, px, py, pz, pole_yaw))
                spot_x = head_x + FLOODLIGHT_SPOT_FORWARD_HU * math.cos(aim_rad)
                spot_y = head_y + FLOODLIGHT_SPOT_FORWARD_HU * math.sin(aim_rad)
                spot_z = pz + FLOODLIGHT_SPOT_Z_HU
                entities.append(
                    VMFEntity(
                        entity_id=ids.allocate(),
                        classname="light_spot",
                        properties=(
                            ("origin", f"{format_float(spot_x)} {format_float(spot_y)} {format_float(spot_z)}"),
                            ("angles", f"{format_float(FLOODLIGHT_SPOT_PITCH)} {format_float(aim_deg)} 0"),
                            ("pitch", format_float(FLOODLIGHT_SPOT_PITCH)),
                            ("_light", FLOODLIGHT_SPOT_LIGHT),
                            ("_lightHDR", "-1 -1 -1 1"),
                            ("_lightscaleHDR", "1"),
                            ("_inner_cone", "42"),
                            ("_cone", "68"),
                            ("_exponent", "1"),
                            ("_fifty_percent_distance", "420"),
                            ("_zero_percent_distance", "1100"),
                        ),
                    )
                )
                entities.append(
                    VMFEntity(
                        entity_id=ids.allocate(),
                        classname="env_sprite",
                        properties=(
                            ("origin", f"{format_float(head_x)} {format_float(head_y)} {format_float(pz + FLOODLIGHT_SPRITE_Z_HU)}"),
                            ("model", FLOODLIGHT_SPRITE),
                            ("rendermode", "9"),
                            ("renderfx", "0"),
                            ("rendercolor", "255 218 155"),
                            ("renderamt", "165"),
                            ("scale", "0.55"),
                            ("GlowProxySize", "8.0"),
                            ("HDRColorScale", "0.85"),
                            ("spawnflags", "1"),
                        ),
                    )
                )
                solid_obstacles.append(obs)
                added_obstacles.append(obs)
                placed_lights.append((px, py))
                floodlight_count += 1
                break

        # 2. Protected military prop groups (barriers + faction supply depots) on rear/lateral perimeter.
        placed_groups: list[tuple[float, float]] = []
        group_rel_angles = (
            132.0, 228.0, 165.0, 195.0, 105.0, 255.0, 150.0, 210.0,
            85.0, 275.0, 120.0, 240.0, 178.0, 182.0, 95.0, 265.0,
        )
        group_radii = (1060.0, 1280.0, 1520.0, 1760.0, 1960.0, 2120.0, 880.0)
        supply_models = BE_SUPPLY_MODELS if anchor.faction is Faction.BE else NF_SUPPLY_MODELS
        for idx, rel_deg in enumerate(group_rel_angles):
            if len(placed_groups) >= MILITARY_GROUPS_PER_BASE:
                break
            is_barrier_group = (len(placed_groups) % 2 == 0)
            req_radius = (
                MILITARY_BARRIER_CLEARANCE_RADIUS_HU
                if is_barrier_group
                else MILITARY_SUPPLY_CLEARANCE_RADIUS_HU
            )
            world_rad = fwd_rad + math.radians(rel_deg)
            for dist in group_radii:
                gx = cx + dist * math.cos(world_rad)
                gy = cy + dist * math.sin(world_rad)
                if any(math.hypot(gx - ox, gy - oy) < MILITARY_GROUP_MIN_GAP_HU for ox, oy in placed_groups):
                    continue
                if not spot_clear(gx, gy, req_radius, anchor=anchor):
                    continue
                # Tangent along the base perimeter circle.
                out_deg = math.degrees(world_rad) % 360.0
                tangent_rad = world_rad + math.pi / 2.0
                tx, ty = math.cos(tangent_rad), math.sin(tangent_rad)
                ox_dir, oy_dir = math.cos(world_rad), math.sin(world_rad)

                group_specs: list[tuple[str, float, float, float, float]] = []  # (model, x, y, yaw, radius)
                if len(placed_groups) % 2 == 0:
                    # Fortification corner: two angled concrete barriers + hedgehog or roadblock.
                    b1x, b1y = gx - 96.0 * tx, gy - 96.0 * ty
                    b2x, b2y = gx + 96.0 * tx + 24.0 * ox_dir, gy + 96.0 * ty + 24.0 * oy_dir
                    group_specs.append((CONCRETE_BARRIER_MODEL, b1x, b1y, out_deg + 90.0 - 14.0, 110.0))
                    group_specs.append((CONCRETE_BARRIER_MODEL, b2x, b2y, out_deg + 90.0 + 18.0, 110.0))
                    accent = HEDGEHOG_MODEL if (idx % 2 == 0) else ROADBLOCK_MODEL
                    ax, ay = gx + 64.0 * ox_dir - 18.0 * tx, gy + 64.0 * oy_dir - 18.0 * ty
                    group_specs.append((accent, ax, ay, out_deg + 25.0, 60.0))
                else:
                    # Faction supply depot: pallet + 3 faction crates/barrels tucked together.
                    group_specs.append((PALLET_MODEL, gx, gy, out_deg + 15.0, 44.0))
                    offsets = (
                        (-68.0, -34.0, 12.0, 0),
                        (64.0, -28.0, -22.0, 1),
                        (-12.0, 62.0, 35.0, 2),
                        (52.0, 54.0, 8.0, 3),
                    )
                    for o_t, o_r, yaw_jit, m_i in offsets:
                        mx = gx + o_t * tx + o_r * ox_dir
                        my = gy + o_t * ty + o_r * oy_dir
                        group_specs.append((supply_models[m_i % len(supply_models)], mx, my, out_deg + yaw_jit, 48.0))

                if not all(
                    abs(mx) <= half_w - 280.0
                    and abs(my) <= half_h - 280.0
                    and _local_slope_degrees(field, mx, my) <= BASE_DRESSING_MAX_SLOPE_DEGREES
                    for _, mx, my, _, _ in group_specs
                ):
                    continue
                group_obs = tuple((mx, my, mr) for _, mx, my, _, mr in group_specs)
                if not footprint_still_fits(group_obs):
                    continue
                for model, mx, my, myaw, _ in group_specs:
                    slope_tan = math.tan(math.radians(_local_slope_degrees(field, mx, my)))
                    mz = field.sample_world(mx, my) - min(8.0, 28.0 * slope_tan)
                    entities.append(_prop_static(ids, model, mx, my, mz, myaw))
                    military_prop_count += 1
                solid_obstacles.extend(group_obs)
                added_obstacles.extend(group_obs)
                placed_groups.append((gx, gy))
                break

        # 3. Ground grime / tire-mark / gravel infodecal details around the base yard (0 overlay slots).
        decal_anchors = (
            anchor.commander_xy,
            anchor.barracks_xy,
            anchor.refinery_xy,
            (yard_x, yard_y),
        )
        for d_idx in range(BASE_DECAL_COUNT_PER_BASE):
            ax, ay = decal_anchors[d_idx % len(decal_anchors)]
            angle = float(rng.random() * 2.0 * math.pi)
            radius = 180.0 + float(rng.random()) * 520.0
            dx = ax + radius * math.cos(angle)
            dy = ay + radius * math.sin(angle)
            if abs(dx) > half_w - 256.0 or abs(dy) > half_h - 256.0:
                continue
            if _local_slope_degrees(field, dx, dy) > 10.0:
                continue
            dz = field.sample_world(dx, dy) + 1.0
            active_decals = tuple(decal_textures) if decal_textures else BASE_DECAL_TEXTURES
            tex = active_decals[d_idx % len(active_decals)]
            entities.append(_infodecal(ids, tex, dx, dy, dz))
            decal_count += 1

    return BaseDressingResult(
        entities=tuple(entities),
        floodlight_count=floodlight_count,
        military_prop_count=military_prop_count,
        decal_count=decal_count,
        solid_obstacles=tuple(added_obstacles),
    )


__all__ = [
    "BASE_DECAL_TEXTURES",
    "BE_SUPPLY_MODELS",
    "BaseDressingAnchor",
    "BaseDressingResult",
    "CONCRETE_BARRIER_MODEL",
    "FLOODLIGHT_MODEL",
    "FLOODLIGHT_SPRITE",
    "HEDGEHOG_MODEL",
    "NF_SUPPLY_MODELS",
    "PALLET_MODEL",
    "ROADBLOCK_MODEL",
    "build_base_dressing_entities",
]
