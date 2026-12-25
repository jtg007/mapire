"""Zone-based globally valid soundscapes & subtle woodland/roadside environmental storytelling.

All soundscape names below come from ``hl2/scripts/soundscapes_manifest.txt`` (always loaded
by Empires on every map regardless of map filename) and all models are verified ``$staticprop``
``VertexLitGeneric`` models in the local Empires VPKs.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from core import ProjectState, TerrainStyle
from core.props import PropPlacement
from core.terrain.heightfield import HeightField
from core.terrain.noise import _rng
from core.track_geometry import track_polylines

from .prop_catalog import resolve_prop_fade_distances
from .vmf.document import VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

FALLEN_LOG_MODEL = "models/common/props_foliage/misc/log_000.mdl"
WOOD_FENCE_MODEL = "models/common/props_foliage/lake/fence.mdl"

# Globally loaded HL2/Empires soundscapes (verified in hl2/scripts/soundscapes_manifest.txt).
SOUNDSCAPE_VALLEY_DEFAULT = "d1_canals.util_windgusts"
SOUNDSCAPE_WOODLAND_BIRDS = "coast.util_birds"
SOUNDSCAPE_HIGH_ALTITUDE = "coast.cliffside"
SOUNDSCAPE_SHORELINE = "coast.general_shoreline"
SOUNDSCAPE_GENERIC_OUTDOOR = "coast.generic_ambient_01"


def build_zone_soundscape_entities(
    field: HeightField,
    *,
    ids: DeterministicIdAllocator,
    ecology: str = "temperate_canyon",
    water_level_hu: float | None = None,
    tree_placements: Sequence[PropPlacement] = (),
    base_soundscape: str | None = SOUNDSCAPE_GENERIC_OUTDOOR,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit global fallback + spatial zone ``env_soundscape`` entities (valley, woods, peaks, shore)."""

    entities: list[VMFEntity] = []
    if base_soundscape:
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="env_soundscape",
                properties=(
                    ("origin", "0 0 128"),
                    ("soundscape", base_soundscape),
                    ("radius", "-1"),
                ),
                visgroup_id=visgroup_id,
            )
        )

    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    xs_grid = np.linspace(-half_w, half_w, cols)
    ys_grid = np.linspace(-half_h, half_h, rows)

    # 1. High-altitude wind soundscapes on prominent upper ridges/peaks (like gm_fork's fork.high_altitude).
    z_min, z_max = float(values.min()), float(values.max())
    if z_max - z_min >= 512.0:
        high_thresh = z_min + 0.76 * (z_max - z_min)
        high_cells = np.argwhere(values >= high_thresh)
        placed_high: list[tuple[float, float]] = []
        if high_cells.size:
            order = np.argsort(-values[high_cells[:, 0], high_cells[:, 1]], kind="mergesort")
            for idx in order:
                if len(placed_high) >= 4:
                    break
                r, c = int(high_cells[idx, 0]), int(high_cells[idx, 1])
                x, y, z = float(xs_grid[c]), float(ys_grid[r]), float(values[r, c]) + 96.0
                if any(math.hypot(x - ox, y - oy) < 4200.0 for ox, oy in placed_high):
                    continue
                placed_high.append((x, y))
                entities.append(
                    VMFEntity(
                        entity_id=ids.allocate(),
                        classname="env_soundscape",
                        properties=(
                            ("origin", f"{format_float(x)} {format_float(y)} {format_float(z)}"),
                            ("soundscape", SOUNDSCAPE_HIGH_ALTITUDE),
                            ("radius", "2400"),
                        ),
                        visgroup_id=visgroup_id,
                    )
                )

    # 2. Shoreline wave soundscapes along coastal/island beaches (like gm_fork's fork.shore).
    if water_level_hu is not None:
        wl = float(water_level_hu)
        shore_cells = np.argwhere((values >= wl - 24.0) & (values <= wl + 48.0))
        placed_shore: list[tuple[float, float]] = []
        if shore_cells.size:
            step = max(1, len(shore_cells) // 64)
            for r, c in shore_cells[::step]:
                if len(placed_shore) >= 6:
                    break
                x, y = float(xs_grid[int(c)]), float(ys_grid[int(r)])
                if any(math.hypot(x - ox, y - oy) < 3600.0 for ox, oy in placed_shore):
                    continue
                placed_shore.append((x, y))
                entities.append(
                    VMFEntity(
                        entity_id=ids.allocate(),
                        classname="env_soundscape",
                        properties=(
                            ("origin", f"{format_float(x)} {format_float(y)} {format_float(wl + 96.0)}"),
                            ("soundscape", SOUNDSCAPE_SHORELINE),
                            ("radius", "1800"),
                        ),
                        visgroup_id=visgroup_id,
                    )
                )

    # 3. Woodland bird soundscapes centered in dense tree groves (not on arid Mesa).
    if ecology != "arid_mesa" and tree_placements:
        placed_woods: list[tuple[float, float]] = []
        for prop in tree_placements:
            if len(placed_woods) >= 6:
                break
            if prop.kind_id not in ("tree", "tree_small"):
                continue
            if any(math.hypot(prop.x - ox, prop.y - oy) < 3800.0 for ox, oy in placed_woods):
                continue
            # Require at least 3 nearby trees so only true woodland groves emit forest birds.
            nearby = sum(
                1 for other in tree_placements
                if other.kind_id in ("tree", "tree_small")
                and math.hypot(other.x - prop.x, other.y - prop.y) <= 900.0
            )
            if nearby < 4:
                continue
            z = field.sample_world(prop.x, prop.y) + 96.0
            placed_woods.append((prop.x, prop.y))
            entities.append(
                VMFEntity(
                    entity_id=ids.allocate(),
                    classname="env_soundscape",
                    properties=(
                        ("origin", f"{format_float(prop.x)} {format_float(prop.y)} {format_float(z)}"),
                        ("soundscape", SOUNDSCAPE_WOODLAND_BIRDS),
                        ("radius", "1600"),
                    ),
                    visgroup_id=visgroup_id,
                )
            )

    return tuple(entities)


def _local_slope_deg(field: HeightField, x: float, y: float, step: float = 96.0) -> float:
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    x0, x1 = max(-half_w, x - step), min(half_w, x + step)
    y0, y1 = max(-half_h, y - step), min(half_h, y + step)
    gx = (field.sample_world(x1, y) - field.sample_world(x0, y)) / max(x1 - x0, 1.0)
    gy = (field.sample_world(x, y1) - field.sample_world(x, y0)) / max(y1 - y0, 1.0)
    return math.degrees(math.atan(math.hypot(gx, gy)))


def build_woodland_and_roadside_accents(
    state: ProjectState,
    field: HeightField,
    existing_props: Sequence[PropPlacement],
    ids: DeterministicIdAllocator,
    *,
    ecology: str = "temperate_canyon",
    water_level_hu: float | None = None,
    max_accents: int = 36,
    visgroup_id: int | None = None,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
) -> tuple[VMFEntity, ...]:
    """Place subtle fallen logs in woodland edges & wooden trail fences along outer road curves.

    Strictly respects routes, base/resource/build pads, water level, slope limits, and existing
    solid prop obstacles; every prop receives a sunlit ``info_lighting`` anchor and clean fade.
    """

    if max_accents <= 0 or ecology == "arid_mesa":
        return ()

    rng = _rng(int(state.seed), 733)
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    keep_clear_circles: list[tuple[float, float, float]] = []
    for base in state.bases:
        b_rad = float(base.radius_hu) if base.radius_hu is not None else float(state.terrain_settings.base_pad_radius_hu or 2048.0)
        keep_clear_circles.append((float(base.x), float(base.y), b_rad + 320.0))
    for res in state.resources:
        r_rad = float(res.radius_hu) if res.radius_hu is not None else float(state.terrain_settings.resource_pad_radius_hu or 512.0)
        keep_clear_circles.append((float(res.x), float(res.y), r_rad + 280.0))
    for plot in state.build_plots:
        keep_clear_circles.append((float(plot.x), float(plot.y), float(plot.radius_hu) + 256.0))

    lines = track_polylines(state)
    segments = [(a, b) for line in lines for a, b in zip(line, line[1:])]
    route_half = max(float(state.terrain_settings.default_route_width_hu) * 0.5, 512.0)

    def _dist_to_routes(x: float, y: float) -> float:
        best = float("inf")
        for (ax, ay), (bx, by) in segments:
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-6:
                d = math.hypot(x - ax, y - ay)
            else:
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
                d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
            if d < best:
                best = d
        return best

    def _clear(x: float, y: float, min_route_dist: float, min_prop_dist: float) -> bool:
        if abs(x) > half_w - 480.0 or abs(y) > half_h - 480.0:
            return False
        z = field.sample_world(x, y)
        if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS and z < 480.0:
            return False
        if water_level_hu is not None and z < float(water_level_hu) + 48.0:
            return False
        if _local_slope_deg(field, x, y) > 13.0:
            return False
        if any(math.hypot(x - cx, y - cy) < r for cx, cy, r in keep_clear_circles):
            return False
        if _dist_to_routes(x, y) < min_route_dist:
            return False
        if any(math.hypot(x - p.x, y - p.y) < min_prop_dist for p in existing_props if p.kind_id != "bush"):
            return False
        return True

    entities: list[VMFEntity] = []
    placed_xy: list[tuple[float, float]] = []

    def _emit_accent(model: str, x: float, y: float, yaw: float, z_offset: float) -> None:
        z = field.sample_world(x, y) + z_offset
        prop_id = ids.allocate()
        light_id = ids.allocate()
        light_name = f"tg_envlt_{prop_id}"
        entities.append(
            VMFEntity(
                entity_id=light_id,
                classname="info_lighting",
                properties=(
                    ("targetname", light_name),
                    ("origin", f"{format_float(x)} {format_float(y)} {format_float(z + 72.0)}"),
                ),
                visgroup_id=visgroup_id,
            )
        )
        # Decorative wooden trail fences ship without a .phy VPhysics collision mesh in Empires
        # VPKs; emit non-solid ("0") with Tier 2 micro-deco fade (4500-6500 HU) + disableshadows.
        # Solid fallen logs use Tier 3 small solid-cover fade (7500-10000 HU coupled to fog_end_hu).
        is_fence = model == WOOD_FENCE_MODEL
        solid_mode = "0" if is_fence else "6"
        fade_min, fade_max = resolve_prop_fade_distances(
            "micro_deco" if is_fence else "cover_prop",
            fog_end_hu=fog_end_hu,
            fog_max_density=fog_max_density,
        )
        prop_kvs: list[tuple[str, str]] = [
            ("model", model),
            ("origin", f"{format_float(x)} {format_float(y)} {format_float(z)}"),
            ("angles", f"0 {format_float(yaw % 360.0)} 0"),
            ("skin", "0"),
            ("solid", solid_mode),
            ("disablevertexlighting", "0"),
            ("lightingorigin", light_name),
            ("fademindist", format_float(fade_min)),
            ("fademaxdist", format_float(fade_max)),
        ]
        if is_fence:
            prop_kvs.append(("disableshadows", "1"))
        entities.append(
            VMFEntity(
                entity_id=prop_id,
                classname="prop_static",
                properties=tuple(prop_kvs),
                visgroup_id=visgroup_id,
            )
        )

    # 1. Fallen forest logs tucked near dense woodland edges (up to half budget).
    log_budget = max_accents // 2
    tree_list = [p for p in existing_props if p.kind_id == "tree" and p.zone in ("cover", "verge", "rim")]
    for prop in tree_list:
        if len(placed_xy) >= log_budget:
            break
        if prop.x < 0.0:
            continue
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        lx = prop.x + math.cos(ang) * 260.0
        ly = prop.y + math.sin(ang) * 260.0
        if any(math.hypot(lx - ox, ly - oy) < 1600.0 for ox, oy in placed_xy):
            continue
        if not _clear(lx, ly, route_half + 160.0, 190.0):
            continue
        yaw = float(rng.uniform(0.0, 360.0))
        _emit_accent(FALLEN_LOG_MODEL, lx, ly, yaw, -10.0)
        placed_xy.append((lx, ly))
        if len(placed_xy) < log_budget and _clear(-lx, -ly, route_half + 160.0, 190.0):
            _emit_accent(FALLEN_LOG_MODEL, -lx, -ly, yaw + 180.0, -10.0)
            placed_xy.append((-lx, -ly))

    # 2. Short 2-panel wooden trail fence accents alongside gentle scenic road shoulders (outside vehicle lanes!).
    fence_offset = route_half + 150.0
    for (ax, ay), (bx, by) in segments:
        if len(placed_xy) >= max_accents:
            break
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 720.0:
            continue
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        if mx < 0.0:
            continue
        tx, ty = (bx - ax) / seg_len, (by - ay) / seg_len
        nx, ny = -ty, tx
        side = 1.0 if float(rng.random()) >= 0.5 else -1.0
        fx, fy = mx + nx * side * fence_offset, my + ny * side * fence_offset
        if any(math.hypot(fx - ox, fy - oy) < 2200.0 for ox, oy in placed_xy):
            continue
        # Fence model spans 128 HU along its local Y axis -> yaw = road_angle aligns along road.
        road_yaw = math.degrees(math.atan2(ty, tx)) - 90.0
        p1x, p1y = fx - tx * 64.0, fy - ty * 64.0
        p2x, p2y = fx + tx * 64.0, fy + ty * 64.0
        if not (_clear(p1x, p1y, route_half + 96.0, 140.0) and _clear(p2x, p2y, route_half + 96.0, 140.0)):
            continue
        _emit_accent(WOOD_FENCE_MODEL, p1x, p1y, road_yaw, -4.0)
        _emit_accent(WOOD_FENCE_MODEL, p2x, p2y, road_yaw, -4.0)
        placed_xy.append((fx, fy))
        if len(placed_xy) < max_accents and _clear(-p1x, -p1y, route_half + 96.0, 140.0) and _clear(-p2x, -p2y, route_half + 96.0, 140.0):
            _emit_accent(WOOD_FENCE_MODEL, -p1x, -p1y, road_yaw + 180.0, -4.0)
            _emit_accent(WOOD_FENCE_MODEL, -p2x, -p2y, road_yaw + 180.0, -4.0)
            placed_xy.append((-fx, -fy))

    return tuple(entities)


__all__ = [
    "FALLEN_LOG_MODEL",
    "SOUNDSCAPE_GENERIC_OUTDOOR",
    "SOUNDSCAPE_HIGH_ALTITUDE",
    "SOUNDSCAPE_SHORELINE",
    "SOUNDSCAPE_VALLEY_DEFAULT",
    "SOUNDSCAPE_WOODLAND_BIRDS",
    "WOOD_FENCE_MODEL",
    "build_woodland_and_roadside_accents",
    "build_zone_soundscape_entities",
]
