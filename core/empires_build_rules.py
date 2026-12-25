"""Consolidated pure-core Empires 2.39 building placement rule engine (AP 12).

Single Qt-free, Source-free rule source for both live-cursor checks
(``core/analysis/building_visualizer.py`` & ``ui/building_visualizer_tool.py``) and
vectorized build-area analysis (``core/analysis/build_areas.py`` &
``core/analysis/scene_analysis.py``).

Profiles:
- :attr:`BuildRuleProfile.EMPIRES_INGAME` (default): ``CollisionRadius`` AABB from
  ``ground_z + ground_lift_hu`` (``+10 HU`` buildings / ``+14 HU`` turrets) without
  ``+64 HU`` clearance; 8-point ring drop/rise (``ForCircle(8, R)``) + type-specific
  ``min_normal_z``; drawn routes non-blocking; Source trace mask ``0x4600402B``
  (ignores ``tools/toolsplayerclip`` and non-solid foliage/detail props); Refinery
  ``emp_build 0`` requires an unoccupied ``emp_resource_point`` + 50 HU downward check.
- :attr:`BuildRuleProfile.STRICT_MAP_DESIGN`: comfort slope (``<= 3.0°``), routes
  blocked, ``+64 HU`` clearance around the visual MDL hull.

Pure Python stdlib + NumPy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from .block_zones import procedural_clip_boxes
from .map_zones import MapZoneKind, map_zone_spec, map_zone_world_boxes
from .mprefab import collect_mprefab_build_obstacles, collect_vmf_mprefab_build_obstacles
from .empires_build_catalog import (
    BLOCKING_INSPECTION_CATEGORIES,
    BUILDING_GROUND_LIFT_HU,
    BUILDING_KIND_ORDER,
    BUILDING_SPECS,
    BuildRuleProfile,
    BuildingIssueKind,
    BuildingKind,
    BuildingPlacementEvaluation,
    BuildingPlacementIssue,
    BuildingSpec,
    COMMANDER_COLLISION_RADIUS_HU,
    COMMANDER_STRICT_RADIUS_HU,
    CONTENTS_DEBRIS,
    CONTENTS_GRATE,
    CONTENTS_HITBOX,
    CONTENTS_MONSTER,
    CONTENTS_MONSTERCLIP,
    CONTENTS_MOVEABLE,
    CONTENTS_PLAYERCLIP,
    CONTENTS_SOLID,
    CONTENTS_WATER,
    CONTENTS_WINDOW,
    ClipBoxObstacle,
    DEFAULT_EXIT_LANE_WIDTH_HU,
    DEFAULT_STRICT_BUILD_SLOPE_DEGREES,
    DEFAULT_STRICT_CLEARANCE_HU,
    EMPIRES_BUILD_TRACE_MASK,
    PinnedBuildingGhost,
    PropObstacle,
    REFINERY_MAX_DOWNWARD_DROP_HU,
    REFINERY_OCCUPIED_RADIUS_HU,
    REFINERY_RESOURCE_SNAP_RADIUS_HU,
    RESOURCE_NODE_RADIUS_HU,
    RING_8_UNIT_OFFSETS,
    ResourceNodeObstacle,
    StarterObstacle,
    TURRET_GROUND_LIFT_HU,
    WATER_SUBMERSION_TOLERANCE_HU,
    _local_to_world,
    aabb_corners_xy as _aabb_corners_xy,
    building_obb_geometry,
    disc_distance_to_obb as _disc_distance_to_obb,
    get_building_spec,
    is_clip_material_blocking,
    is_inspection_category_blocking,
    list_building_specs,
    sat_box_vs_obb_scalar as _sat_box_vs_obb_scalar,
    segment_distance_to_aabb as _segment_distance_to_aabb,
)
from .layout import (
    Faction,
    StarterBuildingKind,
    starter_base_auto_yaw_degrees,
    starter_building_override_map,
)
from .terrain.heightfield import HeightField
from .track_geometry import track_polylines

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .scene.bvh import TriangleBVH
    from .scene.interfaces import SceneBackend
    from .terrain.walkability import WalkabilityResult


_MAX_FAIL_POINTS: int = 32
_STARTER_SPACING_HU: float = 512.0
_STARTER_BEHIND_LATERAL_HU: float = 512.0

_INTERIOR_UNIT_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5),
    (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5),
)


@dataclass(frozen=True)
class GridPlacementResult:
    """Vectorized 2D placement grid matching single-point ``evaluate_placement_point`` 1:1."""

    spec: BuildingSpec
    profile: BuildRuleProfile
    xs: np.ndarray
    ys: np.ndarray
    fits_mask: np.ndarray
    bounds_ok: np.ndarray
    terrain_ok: np.ndarray
    water_ok: np.ndarray
    obstacles_ok: np.ndarray
    min_normal_z: np.ndarray
    max_ring_drop_hu: np.ndarray
    max_ring_rise_hu: np.ndarray


# ---------------------------------------------------------------- Shared Geometry & Bilinear Sampler


def _strict_sample_axes(spec: BuildingSpec) -> tuple[np.ndarray, np.ndarray]:
    nx = max(3, min(7, int(math.ceil(spec.length_hu / 128.0)) + 1))
    ny = max(3, min(7, int(math.ceil(spec.width_hu / 128.0)) + 1))
    return (
        np.linspace(-spec.length_hu * 0.5, spec.length_hu * 0.5, nx, dtype=np.float64),
        np.linspace(-spec.width_hu * 0.5, spec.width_hu * 0.5, ny, dtype=np.float64),
    )


def _segment_distance_to_local_aabb_vec(
    lax: np.ndarray, lay: np.ndarray, lbx: np.ndarray, lby: np.ndarray, hx: float, hy: float
) -> np.ndarray:
    dx, dy = lbx - lax, lby - lay
    t0, t1 = np.zeros_like(lax, dtype=np.float64), np.ones_like(lax, dtype=np.float64)
    poss = np.ones(lax.shape, dtype=bool)
    for p, q in ((-dx, lax + hx), (dx, hx - lax), (-dy, lay + hy), (dy, hy - lay)):
        nz = np.abs(p) > 1e-12
        poss &= np.where(nz, True, q >= 0.0)
        ratio = np.where(nz, q / np.where(nz, p, 1.0), 0.0)
        t0 = np.where(nz & (p < 0.0), np.maximum(t0, ratio), t0)
        t1 = np.where(nz & (p > 0.0), np.minimum(t1, ratio), t1)
    best = np.minimum(
        np.hypot(np.maximum(np.abs(lax) - hx, 0.0), np.maximum(np.abs(lay) - hy, 0.0)),
        np.hypot(np.maximum(np.abs(lbx) - hx, 0.0), np.maximum(np.abs(lby) - hy, 0.0)),
    )
    lsq = dx * dx + dy * dy
    safe_lsq = np.where(lsq > 1e-12, lsq, 1.0)
    for ex, ey in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        t = np.clip(((ex - lax) * dx + (ey - lay) * dy) / safe_lsq, 0.0, 1.0)
        best = np.minimum(best, np.hypot(lax + t * dx - ex, lay + t * dy - ey))
    return np.where(poss & (t0 <= t1), 0.0, best)


def _sat_box_vs_obb_vec(
    tx: np.ndarray, ty: np.ndarray, c_a: float, s_a: float, hx: float, hy: float,
    sx: float, sy: float, c_b: float, s_b: float, hl: float, hw: float,
) -> np.ndarray:
    dx0, dy0 = sx - tx, sy - ty
    if abs(s_a) > 1e-12:
        lsx, lsy = dx0 * c_a + dy0 * s_a, -dx0 * s_a + dy0 * c_a
        rc, rs = c_b * c_a + s_b * s_a, s_b * c_a - c_b * s_a
    else:
        lsx, lsy, rc, rs = dx0 * c_a, dy0 * c_a, c_b * c_a, s_b * c_a
    ac, as_ = abs(rc), abs(rs)
    return ~(
        (np.abs(lsx) > hx + hl * ac + hw * as_)
        | (np.abs(lsy) > hy + hl * as_ + hw * ac)
        | (np.abs(lsx * rc + lsy * rs) > hl + hx * ac + hy * as_)
        | (np.abs(-lsx * rs + lsy * rc) > hw + hx * as_ + hy * ac)
    )


def sample_heightfield_bilinear_with_normal(
    field: HeightField, xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bilinear height, analytic ``normal_z``, and local gradients ``(dz/dx, dz/dy)``."""
    v = field.values
    rows, cols = v.shape
    sx, sy = field.world_width_hu / max(1, cols - 1), field.world_height_hu / max(1, rows - 1)
    gx = np.clip((xs - field.min_x_hu) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys - field.min_y_hu) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, cols - 2))
    y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, rows - 2))
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = gx - x0, gy - y0
    v00, v01, v10, v11 = v[y0, x0], v[y0, x1], v[y1, x0], v[y1, x1]
    heights = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy
    dh_dx = ((v01 - v00) * (1.0 - fy) + (v11 - v10) * fy) / sx
    dh_dy = ((v10 - v00) * (1.0 - fx) + (v11 - v01) * fx) / sy
    return heights, 1.0 / np.sqrt(1.0 + dh_dx * dh_dx + dh_dy * dh_dy), dh_dx, dh_dy


def _sample_mask_bilinear_any(field: HeightField, mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = mask.shape
    gx = np.clip((xs - field.min_x_hu) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys - field.min_y_hu) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, cols - 2))
    y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, rows - 2))
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    return mask[y0, x0] | mask[y0, x1] | mask[y1, x0] | mask[y1, x1]


# ---------------------------------------------------------------- Unified Evaluation Context


_RouteSeg = tuple[float, float, float, float, float]
_StructureBox = tuple[str, float, float, float, float, float, float, float, float, float]


def _extract_scene_object_solid(kv: tuple[tuple[str, str], ...], classname: str) -> bool:
    if classname.lower() in ("prop_detail", "emp_resource_point_prop"):
        return False
    for key, val in kv:
        if key.lower() == "solid":
            try:
                return int(str(val).strip()) != 0
            except ValueError:
                return True
    return True


def _derive_procedural_starters(
    state: ProjectState, field: HeightField | None
) -> tuple[tuple[StarterObstacle, ...], tuple[ResourceNodeObstacle, ...]]:
    overrides = starter_building_override_map(state.starter_building_overrides)
    be_base, nf_base = state.be_base, state.nf_base
    starters: list[StarterObstacle] = []
    extra_res: list[ResourceNodeObstacle] = []

    def _gz(x: float, y: float) -> float:
        if field is None:
            return 0.0
        return float(field.sample_world(min(max(x, field.min_x_hu), field.max_x_hu), min(max(y, field.min_y_hu), field.max_y_hu)))

    for fac, base, other in ((Faction.BE, be_base, nf_base), (Faction.NF, nf_base, be_base)):
        if base is None:
            continue
        rad = math.radians(starter_base_auto_yaw_degrees(fac, base, other))
        fwd, right = (math.cos(rad), math.sin(rad)), (-math.sin(rad), math.cos(rad))
        cv_ov = overrides.get((fac, StarterBuildingKind.COMMANDER))
        if cv_ov is None or not cv_ov.deleted:
            cx = float(cv_ov.x) if (cv_ov is not None and cv_ov.x is not None) else float(base.x)
            cy = float(cv_ov.y) if (cv_ov is not None and cv_ov.y is not None) else float(base.y)
            gz = _gz(cx, cy) + (float(cv_ov.z_offset_hu) if cv_ov is not None else 0.0)
            starters.append(StarterObstacle(f"{fac.value} Command Vehicle", cx, cy, COMMANDER_COLLISION_RADIUS_HU, gz - 32.0, gz + 240.0, is_commander=True))

        bx, by = float(base.x) - fwd[0] * _STARTER_SPACING_HU, float(base.y) - fwd[1] * _STARTER_SPACING_HU
        for skind, bkind, dxy, is_ref in (
            (StarterBuildingKind.BARRACKS, BuildingKind.BARRACKS, (bx + right[0] * _STARTER_BEHIND_LATERAL_HU, by + right[1] * _STARTER_BEHIND_LATERAL_HU), False),
            (StarterBuildingKind.REFINERY, BuildingKind.REFINERY, (bx - right[0] * _STARTER_BEHIND_LATERAL_HU, by - right[1] * _STARTER_BEHIND_LATERAL_HU), True),
            (StarterBuildingKind.VEHICLE_FACTORY, BuildingKind.VEHICLE_FACTORY, None, False),
        ):
            ov = overrides.get((fac, skind))
            if ov is not None and ov.deleted:
                if is_ref and dxy is not None:
                    rx = float(ov.x) if ov.x is not None else float(dxy[0])
                    ry = float(ov.y) if ov.y is not None else float(dxy[1])
                    extra_res.append(ResourceNodeObstacle(f"{fac.value.lower()}-starter-resource", rx, ry, occupied=False))
                continue
            if ov is not None and ov.x is not None and ov.y is not None:
                sx, sy = float(ov.x), float(ov.y)
            elif dxy is not None:
                sx, sy = float(dxy[0]), float(dxy[1])
            else:
                continue
            bspec = get_building_spec(fac, bkind)
            gz = _gz(sx, sy) + (float(ov.z_offset_hu) if ov is not None else 0.0)
            starters.append(StarterObstacle(f"{fac.value} Starter {bspec.label}", sx, sy, bspec.collision_radius_hu * 0.55, gz - 32.0, gz + bspec.collision_height_hu, is_refinery=is_ref))
            if is_ref:
                extra_res.append(ResourceNodeObstacle(f"{fac.value.lower()}-starter-resource", sx, sy, occupied=True))
    return tuple(starters), tuple(extra_res)


class EmpiresBuildContext:
    """Reusable cached workspace for single-point and vectorized grid placement checks."""

    def __init__(
        self,
        state: ProjectState | None,
        field: HeightField | None,
        *,
        water_level_hu: float | None = None,
        walkability: WalkabilityResult | None = None,
        prop_obstacles: Sequence[tuple[float, float, float] | PropObstacle] | None = None,
        clip_boxes: Sequence[ClipBoxObstacle] | None = None,
        starter_obstacles: Sequence[StarterObstacle] | None = None,
        occupied_resource_ids: Sequence[str] = (),
        scene_backend: SceneBackend | None = None,
    ) -> None:
        self.scene_backend = scene_backend
        self.bvh: TriangleBVH | None = None
        if scene_backend is not None:
            surface = scene_backend.surface
            self.field: HeightField | None = field if field is not None else surface.primary_heightfield
            bvh_attr = getattr(surface, "bvh", None)
            self.bvh = bvh_attr if (bvh_attr is not None and hasattr(bvh_attr, "query_aabb_obstructions")) else None
            b = surface.bounds
            self.min_x_hu, self.max_x_hu, self.min_y_hu, self.max_y_hu = float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)
            self.world_width_hu, self.world_height_hu = float(b.width_hu), float(b.height_hu)
        else:
            self.field = field
            if field is not None:
                self.min_x_hu, self.max_x_hu, self.min_y_hu, self.max_y_hu = float(field.min_x_hu), float(field.max_x_hu), float(field.min_y_hu), float(field.max_y_hu)
                self.world_width_hu, self.world_height_hu = float(field.world_width_hu), float(field.world_height_hu)
            else:
                self.world_width_hu = float(state.map_width_hu) if state is not None else 8192.0
                self.world_height_hu = float(state.map_height_hu) if state is not None else 8192.0
                self.min_x_hu, self.max_x_hu = -self.world_width_hu * 0.5, self.world_width_hu * 0.5
                self.min_y_hu, self.max_y_hu = -self.world_height_hu * 0.5, self.world_height_hu * 0.5

        self.half_w, self.half_h = self.world_width_hu * 0.5, self.world_height_hu * 0.5
        eff_water = water_level_hu if (water_level_hu is not None or state is None or scene_backend is not None) else state.terrain_settings.water_level_hu
        self.water_level_hu: float | None = float(eff_water) if eff_water is not None else None

        self.blocked_mask: np.ndarray | None = None
        if walkability is not None and self.field is not None:
            uids = {z.zone_id for z in walkability.zones if not z.walkable}
            if uids:
                mask = np.zeros(walkability.zone_labels.shape, dtype=bool)
                for zid in uids:
                    mask |= walkability.zone_labels == zid
                self.blocked_mask = mask

        clips: list[ClipBoxObstacle] = list(clip_boxes) if clip_boxes is not None else []
        waters: list[tuple[float, float, float, float, float, float]] = []
        if state is not None and self.field is not None and scene_backend is None:
            if state.terrain_settings.walkability_brush_strokes:
                for box in procedural_clip_boxes(self.field, state.terrain_settings.walkability_brush_strokes, water_level_hu=self.water_level_hu):
                    clips.append(ClipBoxObstacle(*box, "Clip block zone"))
            if state.map_zones:
                blocking_kinds = frozenset(k for k in MapZoneKind if map_zone_spec(k).blocks_buildings)
                min_z = float(self.field.values.min()) - 64.0
                max_z = float(self.field.values.max()) + 1024.0
                for bx0, by0, bz0, bx1, by1, bz1, zone in map_zone_world_boxes(
                    state.map_zones, default_min_z_hu=min_z, default_max_z_hu=max_z, kinds=blocking_kinds
                ):
                    clips.append(ClipBoxObstacle(bx0, by0, bz0, bx1, by1, bz1, zone.display_label))
            if state.convex_brushes:
                from .brush_entities import brush_entities_map, effective_brush_physics_class
                from .convex_brush import build_convex_brushes_collision_mesh
                from .scene.bvh import TriangleBVH

                b_ents = getattr(state, "brush_entities", ())
                ent_map = brush_entities_map(b_ents)
                solid_mesh = build_convex_brushes_collision_mesh(
                    state.convex_brushes, physics_classes=("solid",), brush_entities=b_ents
                )
                if solid_mesh.triangle_count > 0:
                    self.bvh = TriangleBVH(solid_mesh, leaf_size=32)
                for br in state.convex_brushes:
                    pclass = effective_brush_physics_class(br, ent_map)
                    if pclass == "solid" and all(
                        f.material.endswith("/toolsclip") or f.material == "toolsclip" for f in br.faces
                    ):
                        clips.append(ClipBoxObstacle(*br.bounds_min, *br.bounds_max, br.label or f"tools/toolsclip ({br.brush_id})"))
                    elif br.brush_entity_id and (ore := ent_map.get(br.brush_entity_id)) is not None and ore.classname in ("emp_comm_restrict", "emp_no_build"):
                        clips.append(ClipBoxObstacle(*br.bounds_min, *br.bounds_max, ore.targetname or ore.classname))
        if scene_backend is not None:
            for z in scene_backend.analysis_anchors().comm_restrictions:
                if z.kind == "comm_restrict":
                    clips.append(ClipBoxObstacle(z.min_x, z.min_y, z.min_z, z.max_x, z.max_y, z.max_z, "emp_comm_restrict"))
            for vol in scene_backend.inspection_volumes():
                cat = str(vol.category).strip().lower()
                if cat == "playerclip":
                    continue
                if cat == "water":
                    waters.append((*vol.bounds_min, *vol.bounds_max))
                elif is_inspection_category_blocking(cat):
                    clips.append(ClipBoxObstacle(*vol.bounds_min, *vol.bounds_max, vol.label or ("emp_comm_restrict" if cat == "comm_restrict" else f"tools/{cat}")))
        self.clip_boxes: tuple[ClipBoxObstacle, ...] = tuple(clips)
        self.water_boxes: tuple[tuple[float, float, float, float, float, float], ...] = tuple(waters)

        segs: list[_RouteSeg] = []
        if state is not None and scene_backend is None:
            def_hw = max(DEFAULT_EXIT_LANE_WIDTH_HU * 0.5, float(state.terrain_settings.route_track_width_hu) * 0.5)
            for route in state.routes:
                hw = max(def_hw, float(route.width_hu) * 0.5)
                segs.extend((float(a.x), float(a.y), float(b.x), float(b.y), hw) for a, b in zip(route.points, route.points[1:]) if abs(b.x - a.x) > 1e-6 or abs(b.y - a.y) > 1e-6)
            if not segs:
                for line in track_polylines(state):
                    segs.extend((float(ax), float(ay), float(bx), float(by), def_hw) for (ax, ay), (bx, by) in zip(line, line[1:]) if abs(bx - ax) > 1e-6 or abs(by - ay) > 1e-6)
        elif scene_backend is not None:
            for _rid, _rt, rpts in scene_backend.analysis_anchors().routes:
                segs.extend((float(ax), float(ay), float(bx), float(by), DEFAULT_EXIT_LANE_WIDTH_HU * 0.5) for (ax, ay), (bx, by) in zip(rpts, rpts[1:]) if abs(bx - ax) > 1e-6 or abs(by - ay) > 1e-6)
        self.route_segments: tuple[_RouteSeg, ...] = tuple(segs)

        props: list[PropObstacle] = []
        if prop_obstacles is not None:
            props = [it if isinstance(it, PropObstacle) else PropObstacle(float(it[0]), float(it[1]), float(it[2])) for it in prop_obstacles]
        elif scene_backend is not None:
            for obj in scene_backend.objects.active_objects(kind="prop"):
                if not _extract_scene_object_solid(obj.kv, obj.classname):
                    continue
                r, (ox, oy, oz) = float(obj.footprint_radius_hu), (float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2]))
                z0 = oz + (float(obj.bounds_min[2]) if obj.bounds_min is not None else 0.0)
                z1 = oz + (float(obj.bounds_max[2]) if obj.bounds_max is not None else max(96.0, r * 1.5))
                props.append(PropObstacle(ox, oy, r, z0, z1))
        elif state is not None and self.field is not None:
            from .analysis.footprints import solid_prop_obstacles

            for px, py, pr in solid_prop_obstacles(state, self.field):
                gz = float(self.field.sample_world(min(max(px, self.min_x_hu), self.max_x_hu), min(max(py, self.min_y_hu), self.max_y_hu)))
                props.append(PropObstacle(float(px), float(py), float(pr), gz - 32.0, gz + max(160.0, float(pr) * 2.0)))
        self.prop_obstacles: tuple[PropObstacle, ...] = tuple(props)

        structs: list[_StructureBox] = []
        ref_pos: list[tuple[float, float]] = []
        if state is not None and scene_backend is None:
            for st in state.structures:
                rad = math.radians(float(st.yaw_degrees))
                hl, hw = float(st.length_hu) * 0.5, float(st.width_hu) * 0.5
                gz = float(self.field.sample_world(min(max(st.x, self.min_x_hu), self.max_x_hu), min(max(st.y, self.min_y_hu), self.max_y_hu))) if self.field is not None else 0.0
                structs.append((st.structure_id, float(st.x), float(st.y), math.cos(rad), math.sin(rad), hl, hw, math.hypot(hl, hw), gz - 64.0, gz + max(256.0, float(st.height_hu))))
            if state.mprefab_instances and state.mprefab_definitions:
                mp_obbs, mp_clips = collect_mprefab_build_obstacles(
                    state.mprefab_definitions,
                    state.mprefab_instances,
                    lambda mx, my: float(self.field.sample_world(min(max(mx, self.min_x_hu), self.max_x_hu), min(max(my, self.min_y_hu), self.max_y_hu))) if self.field is not None else 0.0,
                )
                structs.extend(mp_obbs)
                if mp_clips:
                    self.clip_boxes = self.clip_boxes + tuple(ClipBoxObstacle(*c) for c in mp_clips)
        elif scene_backend is not None:
            for obj in scene_backend.objects.active_objects(kind="building"):
                ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
                rad = math.radians(float(obj.angles[1]) if len(obj.angles) >= 2 else 0.0)
                if obj.bounds_min is not None and obj.bounds_max is not None:
                    hl, hw = max(32.0, 0.5 * float(obj.bounds_max[0] - obj.bounds_min[0])), max(32.0, 0.5 * float(obj.bounds_max[1] - obj.bounds_min[1]))
                    z0, z1 = oz + float(obj.bounds_min[2]), oz + float(obj.bounds_max[2])
                else:
                    hl = hw = max(128.0, float(obj.footprint_radius_hu))
                    z0, z1 = oz - 32.0, oz + 256.0
                structs.append((obj.label or obj.object_id, ox, oy, math.cos(rad), math.sin(rad), hl, hw, math.hypot(hl, hw), z0, z1))
                if "refinery" in obj.classname.lower():
                    ref_pos.append((ox, oy))
            overlay_doc = getattr(scene_backend, "overlay", None)
            if overlay_doc is not None and hasattr(overlay_doc, "mprefab_instances"):
                mp_obbs, mp_clips = collect_vmf_mprefab_build_obstacles(overlay_doc.mprefab_instances())
                structs.extend(mp_obbs)
                if mp_clips:
                    self.clip_boxes = self.clip_boxes + tuple(ClipBoxObstacle(*c) for c in mp_clips)
        self.structures: tuple[_StructureBox, ...] = tuple(structs)

        occ_ids = set(occupied_resource_ids)
        starters: list[StarterObstacle] = []
        res_raw: list[ResourceNodeObstacle] = []
        if scene_backend is not None:
            for obj in scene_backend.objects.active_objects(kind="commander"):
                ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
                fac_lbl = obj.faction or ("BE" if "imp" in obj.classname.lower() else "NF")
                starters.append(StarterObstacle(f"{fac_lbl} Command Vehicle", ox, oy, COMMANDER_COLLISION_RADIUS_HU, oz - 32.0, oz + 240.0, is_commander=True))
            for ra in scene_backend.analysis_anchors().resources:
                occ = ra.anchor_id in occ_ids or any(math.hypot(rx - ra.x, ry - ra.y) <= REFINERY_OCCUPIED_RADIUS_HU for rx, ry in ref_pos)
                res_raw.append(ResourceNodeObstacle(ra.anchor_id, float(ra.x), float(ra.y), occupied=occ))
        elif state is not None:
            if starter_obstacles is not None:
                starters.extend(starter_obstacles)
                extra_res: tuple[ResourceNodeObstacle, ...] = ()
            else:
                d_starters, extra_res = _derive_procedural_starters(state, self.field)
                starters.extend(d_starters)
            ref_pos.extend((s.x, s.y) for s in starters if s.is_refinery)
            for res in state.resources:
                occ = res.resource_id in occ_ids or any(math.hypot(rx - res.x, ry - res.y) <= REFINERY_OCCUPIED_RADIUS_HU for rx, ry in ref_pos)
                res_raw.append(ResourceNodeObstacle(res.resource_id, float(res.x), float(res.y), occupied=occ))
            for er in extra_res:
                if not any(math.hypot(r.x - er.x, r.y - er.y) <= 64.0 for r in res_raw):
                    res_raw.append(er)

        self.starter_obstacles: tuple[StarterObstacle, ...] = tuple(starters)
        self.resources: tuple[ResourceNodeObstacle, ...] = tuple(res_raw)
        self.bases: tuple[tuple[str, float, float], ...] = tuple((s.label.split()[0], s.x, s.y) for s in self.starter_obstacles if s.is_commander)

    def sample_heights_and_slopes(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.field is None or xs.size == 0:
            zeros = np.zeros(xs.shape, dtype=np.float64)
            return zeros, zeros, np.zeros(xs.shape, dtype=bool)
        heights, normal_z, _, _ = sample_heightfield_bilinear_with_normal(self.field, xs, ys)
        slopes = np.degrees(np.arccos(np.clip(normal_z, 0.0, 1.0)))
        blocked = _sample_mask_bilinear_any(self.field, self.blocked_mask, xs, ys) if self.blocked_mask is not None else np.zeros(xs.shape, dtype=bool)
        return heights, slopes, blocked


# ---------------------------------------------------------------- Single-Point Evaluator


def _is_resource_occupied_by_pins(res: ResourceNodeObstacle, pinned_ghosts: Sequence[PinnedBuildingGhost]) -> bool:
    return res.occupied or any(
        pin.kind is BuildingKind.REFINERY and math.hypot(pin.x_hu - res.x, pin.y_hu - res.y) <= REFINERY_OCCUPIED_RADIUS_HU
        for pin in pinned_ghosts
    )


def _check_3d_and_entity_obstacles(
    context: EmpiresBuildContext, spec: BuildingSpec,
    x_f: float, y_f: float, tx: float, ty: float, yaw_f: float,
    ground_z: float, center_gx: float, center_gy: float, box_z_min: float, box_z_max: float,
    *, profile: BuildRuleProfile, strict_clearance: float, pinned_ghosts: Sequence[PinnedBuildingGhost],
    matched_resource_id: str | None, issues: list[BuildingPlacementIssue],
) -> None:
    strict = profile is BuildRuleProfile.STRICT_MAP_DESIGN
    r = spec.collision_radius_hu
    hull_center, _, _, _, front_dir = building_obb_geometry(spec, x_f, y_f, yaw_f, clearance_hu=strict_clearance if strict else 0.0)
    cl, cw = spec.length_hu * 0.5 + (strict_clearance if strict else 0.0), spec.width_hu * 0.5 + (strict_clearance if strict else 0.0)
    test_cx, test_cy = hull_center if strict else (tx, ty)
    test_cos, test_sin = front_dir if strict else (1.0, 0.0)
    test_hx, test_hy = (cl, cw) if strict else (r, r)
    bound_r = math.hypot(test_hx, test_hy)

    if context.bvh is not None:
        bvh_solid, bvh_water = context.bvh.query_aabb_obstructions(
            tx - r, ty - r, box_z_min, tx + r, ty + r, box_z_max,
            ground_z=ground_z, ground_gx=center_gx, ground_gy=center_gy,
            origin_x=x_f, origin_y=y_f, ground_lift_hu=spec.ground_lift_hu,
            min_floor_normal_z=min(0.70, spec.min_normal_z),
        )
        if bvh_water and not any(i.kind is BuildingIssueKind.WATER for i in issues):
            issues.append(BuildingPlacementIssue(BuildingIssueKind.WATER, "Water", "3D BVH hull overlaps water geometry.", True))
        if bvh_solid:
            issues.append(BuildingPlacementIssue(BuildingIssueKind.TERRAIN_OBSTRUCTION, "Blocked by world brush", "3D CollisionRadius hull intersects solid world/brush geometry above ground clearance.", True))

    if context.water_boxes and not any(i.kind is BuildingIssueKind.WATER for i in issues):
        for wx0, wy0, wz0, wx1, wy1, wz1 in context.water_boxes:
            if wx1 >= tx - r and wx0 <= tx + r and wy1 >= ty - r and wy0 <= ty + r and wz1 >= ground_z - 50.0 and wz0 <= box_z_max:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.WATER, "Water", "CollisionRadius hull overlaps a water volume.", True))
                break

    for cbox in context.clip_boxes:
        if cbox.max_x >= tx - r and cbox.min_x <= tx + r and cbox.max_y >= ty - r and cbox.min_y <= ty + r and cbox.max_z > box_z_min and cbox.min_z < box_z_max:
            issues.append(BuildingPlacementIssue(BuildingIssueKind.WALKABILITY_BLOCK, f"Blocked by {cbox.label}", f"CollisionRadius hull intersects {cbox.label} (mask 0x4600402b).", True))
            break

    for ax, ay, bx, by, seg_hw in context.route_segments:
        reach = bound_r + seg_hw
        if max(ax, bx) < test_cx - reach or min(ax, bx) > test_cx + reach or max(ay, by) < test_cy - reach or min(ay, by) > test_cy + reach:
            continue
        lax, lay = (ax - test_cx) * test_cos + (ay - test_cy) * test_sin, -(ax - test_cx) * test_sin + (ay - test_cy) * test_cos
        lbx, lby = (bx - test_cx) * test_cos + (by - test_cy) * test_sin, -(bx - test_cx) * test_sin + (by - test_cy) * test_cos
        if _segment_distance_to_aabb(lax, lay, lbx, lby, test_hx, test_hy) < seg_hw:
            issues.append(
                BuildingPlacementIssue(BuildingIssueKind.ROUTE, "Road/Route", "Building clearance overlaps a drawn route (Strict Map-Design).", True)
                if strict else BuildingPlacementIssue(BuildingIssueKind.ROUTE, "On road/route", "Overlaps drawn route (allowed in Empires In-Game rules).", False)
            )
            break

    prop_hits = sum(
        1 for p in context.prop_obstacles
        if p.z_max > box_z_min and p.z_min < box_z_max
        and abs(p.x - test_cx) <= bound_r + p.radius_hu and abs(p.y - test_cy) <= bound_r + p.radius_hu
        and _disc_distance_to_obb(p.x, p.y, test_cx, test_cy, test_cos, test_sin, test_hx, test_hy) < p.radius_hu
    )
    if prop_hits > 0:
        s = "s" if prop_hits != 1 else ""
        issues.append(BuildingPlacementIssue(BuildingIssueKind.PROP, f"Blocked by {prop_hits} prop{s}", f"Collision box overlaps {prop_hits} solid prop{s}.", True))

    for st_id, sx, sy, cs, ss, hl, hw, st_r, z0, z1 in context.structures:
        if z1 <= box_z_min or z0 >= box_z_max or math.hypot(sx - test_cx, sy - test_cy) > bound_r + st_r:
            continue
        if _sat_box_vs_obb_scalar(test_cx, test_cy, test_cos, test_sin, test_hx, test_hy, sx, sy, cs, ss, hl, hw):
            issues.append(BuildingPlacementIssue(BuildingIssueKind.STRUCTURE, "Blocked by structure", f"Collision box overlaps structure {st_id}.", True))
            break

    for st_obs in context.starter_obstacles:
        if st_obs.z_max <= box_z_min or st_obs.z_min >= box_z_max:
            continue
        obs_r = COMMANDER_STRICT_RADIUS_HU if (strict and st_obs.is_commander) else st_obs.radius_hu
        if abs(st_obs.x - test_cx) <= bound_r + obs_r and abs(st_obs.y - test_cy) <= bound_r + obs_r:
            if _disc_distance_to_obb(st_obs.x, st_obs.y, test_cx, test_cy, test_cos, test_sin, test_hx, test_hy) < obs_r:
                code = BuildingIssueKind.BASE_COMMANDER if st_obs.is_commander else BuildingIssueKind.STRUCTURE
                issues.append(BuildingPlacementIssue(code, f"Blocked by {st_obs.label}", f"Collision box overlaps {st_obs.label}.", True))
                break

    for res in context.resources:
        if res.resource_id != matched_resource_id and _disc_distance_to_obb(res.x, res.y, test_cx, test_cy, test_cos, test_sin, test_hx, test_hy) < RESOURCE_NODE_RADIUS_HU:
            issues.append(BuildingPlacementIssue(BuildingIssueKind.RESOURCE, "Blocked by resource node", f"Collision box overlaps resource node {res.resource_id}.", True))
            break

    for pin in pinned_ghosts:
        pspec = get_building_spec(pin.faction, pin.kind)
        prad = math.radians(float(pin.yaw_degrees))
        pcos, psin = math.cos(prad), math.sin(prad)
        if strict:
            pcx, pcy = _local_to_world(pin.x_hu, pin.y_hu, pcos, psin, pspec.hull_center_x_hu, pspec.hull_center_y_hu)
            phl, phw = pspec.length_hu * 0.5, pspec.width_hu * 0.5
        else:
            pcx, pcy = _local_to_world(pin.x_hu, pin.y_hu, pcos, psin, pspec.collision_offset_x_hu, pspec.collision_offset_y_hu)
            pcos, psin, phl, phw = 1.0, 0.0, pspec.collision_radius_hu, pspec.collision_radius_hu
        if math.hypot(pcx - test_cx, pcy - test_cy) <= bound_r + math.hypot(phl, phw) and _sat_box_vs_obb_scalar(test_cx, test_cy, test_cos, test_sin, test_hx, test_hy, pcx, pcy, pcos, psin, phl, phw):
            issues.append(BuildingPlacementIssue(BuildingIssueKind.PINNED_BUILDING, f"Pinned {pspec.short_label}", f"Overlaps pinned #{pin.pin_id} ({pspec.display_title}).", True))
            break


def evaluate_placement_point(
    context: EmpiresBuildContext,
    faction: Faction,
    kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    *,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    max_slope_degrees: float | None = None,
    clearance_hu: float | None = None,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
) -> BuildingPlacementEvaluation:
    """Evaluate single-point building placement under the unified Empires rule engine."""
    spec = get_building_spec(faction, kind)
    x_f, y_f, yaw_f = float(x_hu), float(y_hu), float(yaw_degrees) % 360.0
    strict = profile is BuildRuleProfile.STRICT_MAP_DESIGN
    eff_clearance = max(0.0, float(clearance_hu)) if clearance_hu is not None else (DEFAULT_STRICT_CLEARANCE_HU if strict else 0.0)
    eff_slope_limit = max(0.1, float(max_slope_degrees)) if max_slope_degrees is not None else (DEFAULT_STRICT_BUILD_SLOPE_DEGREES if strict else spec.max_slope_degrees)

    hull_center, hull_corners, clearance_corners, trace_center, front_dir = building_obb_geometry(spec, x_f, y_f, yaw_f, clearance_hu=eff_clearance)
    tx, ty = trace_center
    r = spec.collision_radius_hu
    aabb_corners = _aabb_corners_xy(tx, ty, r)
    ring_pts_xy = tuple((tx + r * ux, ty + r * uy) for ux, uy in RING_8_UNIT_OFFSETS)
    issues: list[BuildingPlacementIssue] = []
    fail_pts: list[tuple[float, float]] = []
    matched_resource_id: str | None = None
    eval_x, eval_y = x_f, y_f

    def _quick_fail(issue: BuildingPlacementIssue, fx: float, fy: float, res_id: str | None) -> BuildingPlacementEvaluation:
        gz = float(context.field.sample_world(min(max(fx, context.min_x_hu), context.max_x_hu), min(max(fy, context.min_y_hu), context.max_y_hu))) if context.field is not None else 0.0
        return BuildingPlacementEvaluation(spec, x_f, y_f, yaw_f, gz, False, 0.0, 0.0, 0.0, hull_center, hull_corners, clearance_corners, trace_center, r, front_dir, (issue,), res_id, ((fx, fy),), eff_clearance, eff_slope_limit, profile, aabb_corners, 1.0, 0.0, 0.0, ring_pts_xy)

    if spec.requires_resource_node:
        matched_res: ResourceNodeObstacle | None = None
        best_d = math.inf
        for res in context.resources:
            d = math.hypot(res.x - x_f, res.y - y_f)
            if d <= REFINERY_RESOURCE_SNAP_RADIUS_HU and d < best_d:
                best_d, matched_res = d, res
        if matched_res is None:
            return _quick_fail(BuildingPlacementIssue(BuildingIssueKind.RESOURCE_MISSING, "Requires unoccupied Resource Point", "In Empires (emp_build 0), Refineries require an unoccupied emp_resource_point.", True), x_f, y_f, None)
        if _is_resource_occupied_by_pins(matched_res, pinned_ghosts):
            return _quick_fail(BuildingPlacementIssue(BuildingIssueKind.RESOURCE_OCCUPIED, "Resource Point occupied", f"Resource point {matched_res.resource_id} is already occupied.", True), matched_res.x, matched_res.y, matched_res.resource_id)
        matched_resource_id = matched_res.resource_id
        eval_x = tx = matched_res.x
        eval_y = ty = matched_res.y
        trace_center, aabb_corners = (tx, ty), _aabb_corners_xy(tx, ty, r)
        ring_pts_xy = tuple((tx + r * ux, ty + r * uy) for ux, uy in RING_8_UNIT_OFFSETS)
        issues.append(BuildingPlacementIssue(BuildingIssueKind.RESOURCE_MATCH, f"On {matched_res.resource_id}", f"Refinery snapped to unoccupied resource point {matched_res.resource_id} ({best_d:.0f} HU).", False))

    bounds_corners = clearance_corners if (strict and not spec.requires_resource_node) else aabb_corners
    if any(px < context.min_x_hu or px > context.max_x_hu or py < context.min_y_hu or py > context.max_y_hu for px, py in bounds_corners):
        issues.append(BuildingPlacementIssue(BuildingIssueKind.OUT_OF_BOUNDS, "Out of bounds", "Building footprint extends outside playable map bounds.", True))

    ground_z = center_gx = center_gy = max_slope = mean_slope = height_span = max_drop = max_rise = 0.0
    min_nz = 1.0
    if context.field is not None:
        c_h, c_nz, c_gx, c_gy = sample_heightfield_bilinear_with_normal(context.field, np.array([eval_x]), np.array([eval_y]))
        ground_z, center_gx, center_gy = float(c_h[0]), float(c_gx[0]), float(c_gy[0])
        ring_xs = np.array([p[0] for p in ring_pts_xy], dtype=np.float64)
        ring_ys = np.array([p[1] for p in ring_pts_xy], dtype=np.float64)
        r_h, r_nz, _, _ = sample_heightfield_bilinear_with_normal(context.field, ring_xs, ring_ys)

        if spec.requires_resource_node:
            all_h, all_nz = np.concatenate([c_h, r_h]), np.concatenate([c_nz, r_nz])
            all_slopes = np.degrees(np.arccos(np.clip(all_nz, 0.0, 1.0)))
            min_nz, max_slope, mean_slope, height_span = float(all_nz.min()), float(all_slopes.max()), float(all_slopes.mean()), float(all_h.max() - all_h.min())
            drops = ground_z - r_h
            max_drop, max_rise = float(max(0.0, float(drops.max()))), float(max(0.0, float((r_h - ground_z).max())))
            if max_drop > REFINERY_MAX_DOWNWARD_DROP_HU + 1e-9:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.RING_DROP, f"Ring drop > {REFINERY_MAX_DOWNWARD_DROP_HU:.0f} HU", f"Refinery downward hull drop {max_drop:.1f} HU exceeds {REFINERY_MAX_DOWNWARD_DROP_HU:.0f} HU.", True))
                fail_pts.extend((float(ring_xs[i]), float(ring_ys[i])) for i in np.nonzero(drops > REFINERY_MAX_DOWNWARD_DROP_HU + 1e-9)[0])
            if strict and max_slope > eff_slope_limit + 1e-9:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.SLOPE, f"Slope {max_slope:.1f}°", f"Max slope {max_slope:.1f}° exceeds {eff_slope_limit:.1f}° Strict limit.", True))
            water_xs, water_ys, water_h = np.concatenate([np.array([eval_x]), ring_xs]), np.concatenate([np.array([eval_y]), ring_ys]), all_h
        elif not strict:
            int_xs = np.array([tx + r * ux for ux, _ in _INTERIOR_UNIT_OFFSETS], dtype=np.float64)
            int_ys = np.array([ty + r * uy for _, uy in _INTERIOR_UNIT_OFFSETS], dtype=np.float64)
            i_h, _, _, _ = sample_heightfield_bilinear_with_normal(context.field, int_xs, int_ys)
            eval_h, rc_nz = np.concatenate([c_h, r_h, i_h]), np.concatenate([c_nz, r_nz])
            min_nz = float(rc_nz.min())
            slopes = np.degrees(np.arccos(np.clip(rc_nz, 0.0, 1.0)))
            max_slope, mean_slope, height_span = float(slopes.max()), float(slopes.mean()), float(eval_h.max() - eval_h.min())
            drops, rises = ground_z - r_h, r_h - ground_z
            max_drop, max_rise = float(max(0.0, float(drops.max()))), float(max(0.0, float(rises.max())))
            min_nz_lim = math.cos(math.radians(eff_slope_limit)) if max_slope_degrees is not None else spec.min_normal_z
            if min_nz < min_nz_lim - 1e-9:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.SLOPE, f"Slope too steep for {spec.short_label}", f"Surface normal Z {min_nz:.3f} ({max_slope:.1f}°) below {min_nz_lim:.2f} for {spec.label}.", True))
                fail_pts.extend((float(ring_xs[i]), float(ring_ys[i])) for i in np.nonzero(r_nz < min_nz_lim - 1e-9)[0])
                if float(c_nz[0]) < min_nz_lim - 1e-9:
                    fail_pts.append((eval_x, eval_y))
            if max_drop > spec.max_ring_drop_hu + 1e-9:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.RING_DROP, f"Ring drop > {spec.max_ring_drop_hu:.0f} HU", f"8-point ring drop {max_drop:.1f} HU exceeds {spec.max_ring_drop_hu:.0f} HU.", True))
                fail_pts.extend((float(ring_xs[i]), float(ring_ys[i])) for i in np.nonzero(drops > spec.max_ring_drop_hu + 1e-9)[0])
            if max_rise > spec.max_ring_rise_hu + 1e-9:
                issues.append(BuildingPlacementIssue(BuildingIssueKind.RING_RISE, f"Ring rise > {spec.max_ring_rise_hu:.0f} HU", f"8-point ring rise {max_rise:.1f} HU exceeds {spec.max_ring_rise_hu:.0f} HU.", True))
                fail_pts.extend((float(ring_xs[i]), float(ring_ys[i])) for i in np.nonzero(rises > spec.max_ring_rise_hu + 1e-9)[0])
            z_plane = ground_z + center_gx * (int_xs - eval_x) + center_gy * (int_ys - eval_y)
            protrude = ((i_h - z_plane) > spec.ground_lift_hu + 1e-9) & (i_h > ground_z + spec.ground_lift_hu + 1e-9)
            if np.any(protrude):
                max_prot = float((i_h - z_plane)[protrude].max())
                issues.append(BuildingPlacementIssue(BuildingIssueKind.TERRAIN_OBSTRUCTION, f"Terrain obstruction (+{max_prot:.0f} HU)", f"Terrain protrudes {max_prot:.1f} HU above +{spec.ground_lift_hu:.0f} HU clearance.", True))
                fail_pts.extend((float(int_xs[i]), float(int_ys[i])) for i in np.nonzero(protrude)[0])
            water_xs, water_ys, water_h = np.concatenate([np.array([eval_x]), ring_xs, int_xs]), np.concatenate([np.array([eval_y]), ring_ys, int_ys]), eval_h
        else:
            u_ax, v_ax = _strict_sample_axes(spec)
            uu, vv = np.meshgrid(u_ax, v_ax)
            hx_s = (hull_center[0] + uu * front_dir[0] - vv * front_dir[1]).ravel()
            hy_s = (hull_center[1] + uu * front_dir[1] + vv * front_dir[0]).ravel()
            h_h, h_nz, _, _ = sample_heightfield_bilinear_with_normal(context.field, hx_s, hy_s)
            all_h, all_nz = np.concatenate([c_h, h_h, r_h]), np.concatenate([c_nz, h_nz, r_nz])
            h_slopes, all_slopes = np.degrees(np.arccos(np.clip(h_nz, 0.0, 1.0))), np.degrees(np.arccos(np.clip(all_nz, 0.0, 1.0)))
            min_nz, max_slope, mean_slope, height_span = float(all_nz.min()), float(all_slopes.max()), float(h_slopes.mean()), float(h_h.max() - h_h.min())
            max_drop, max_rise = float(max(0.0, float((ground_z - r_h).max()))), float(max(0.0, float((r_h - ground_z).max())))
            steep = h_slopes > eff_slope_limit + 1e-9
            if np.any(steep):
                issues.append(BuildingPlacementIssue(BuildingIssueKind.SLOPE, f"Slope {max_slope:.1f}°", f"Max slope {max_slope:.1f}° exceeds {eff_slope_limit:.1f}° Strict limit.", True))
                s_idx = np.nonzero(steep)[0]
                fail_pts.extend((float(hx_s[i]), float(hy_s[i])) for i in s_idx[::max(1, int(math.ceil(s_idx.size / _MAX_FAIL_POINTS)))][:_MAX_FAIL_POINTS])
            water_xs, water_ys, water_h = np.concatenate([np.array([eval_x]), hx_s, ring_xs]), np.concatenate([np.array([eval_y]), hy_s, ring_ys]), all_h

        if context.water_level_hu is not None:
            sub = water_h < (context.water_level_hu - WATER_SUBMERSION_TOLERANCE_HU)
            if np.any(sub):
                issues.append(BuildingPlacementIssue(BuildingIssueKind.WATER, "Water", f"Submerged up to {float(context.water_level_hu - water_h[sub].min()):.0f} HU below water level.", True))
                sub_idx = np.nonzero(sub)[0]
                rem = _MAX_FAIL_POINTS - len(fail_pts)
                if rem > 0:
                    fail_pts.extend((float(water_xs[i]), float(water_ys[i])) for i in sub_idx[::max(1, int(math.ceil(sub_idx.size / rem)))][:rem])
        if context.blocked_mask is not None and np.any(_sample_mask_bilinear_any(context.field, context.blocked_mask, water_xs, water_ys)):
            issues.append(BuildingPlacementIssue(BuildingIssueKind.WALKABILITY_BLOCK, "Blocked zone", "Overlaps an unwalkable / clip block zone.", True))

    box_z_min, box_z_max = ground_z + spec.ground_lift_hu, ground_z + spec.ground_lift_hu + spec.collision_height_hu
    _check_3d_and_entity_obstacles(
        context, spec, eval_x, eval_y, tx, ty, yaw_f, ground_z, center_gx, center_gy, box_z_min, box_z_max,
        profile=profile, strict_clearance=eff_clearance, pinned_ghosts=pinned_ghosts,
        matched_resource_id=matched_resource_id, issues=issues,
    )
    return BuildingPlacementEvaluation(
        spec, x_f, y_f, yaw_f, ground_z, not any(i.blocking for i in issues),
        max_slope, mean_slope, height_span, hull_center, hull_corners, clearance_corners,
        trace_center, r, front_dir, tuple(issues), matched_resource_id,
        tuple(fail_pts[:_MAX_FAIL_POINTS]), eff_clearance, eff_slope_limit, profile,
        aabb_corners, min_nz, max_drop, max_rise, ring_pts_xy,
    )


# ---------------------------------------------------------------- Vectorized NumPy Grid Evaluator


def evaluate_placement_grid(
    context: EmpiresBuildContext,
    faction: Faction,
    kind: BuildingKind,
    *,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    yaw_degrees: float = 0.0,
    max_slope_degrees: float | None = None,
    clearance_hu: float | None = None,
    xs: np.ndarray | None = None,
    ys: np.ndarray | None = None,
    include_obstacles: bool = True,
    include_anchor_obstacles: bool = True,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
) -> GridPlacementResult:
    """NumPy-vectorized 2D placement grid with 1:1 parity to ``evaluate_placement_point``."""
    spec = get_building_spec(faction, kind)
    strict = profile is BuildRuleProfile.STRICT_MAP_DESIGN
    yaw_f = float(yaw_degrees) % 360.0
    rad = math.radians(yaw_f)
    cos_y, sin_y = math.cos(rad), math.sin(rad)

    if xs is None or ys is None:
        if context.field is not None:
            xs_1d = np.linspace(context.field.min_x_hu, context.field.max_x_hu, context.field.grid_width, dtype=np.float64)
            ys_1d = np.linspace(context.field.min_y_hu, context.field.max_y_hu, context.field.grid_height, dtype=np.float64)
        else:
            xs_1d = np.linspace(context.min_x_hu, context.max_x_hu, 33, dtype=np.float64)
            ys_1d = np.linspace(context.min_y_hu, context.max_y_hu, 33, dtype=np.float64)
    else:
        xs_1d, ys_1d = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    X, Y = np.meshgrid(xs_1d, ys_1d)
    shape = X.shape

    if spec.requires_resource_node and include_obstacles and include_anchor_obstacles:
        fits = np.zeros(shape, dtype=bool)
        if context.resources:
            rx_arr = np.array([res.x for res in context.resources], dtype=np.float64)
            ry_arr = np.array([res.y for res in context.resources], dtype=np.float64)
            dist_sq = (X[:, :, None] - rx_arr[None, None, :]) ** 2 + (Y[:, :, None] - ry_arr[None, None, :]) ** 2
            nearest = np.argmin(dist_sq, axis=2)
            min_dsq = np.take_along_axis(dist_sq, nearest[:, :, None], axis=2)[:, :, 0]
            res_valid = np.array([
                (not _is_resource_occupied_by_pins(res, pinned_ghosts))
                and evaluate_placement_point(context, faction, kind, res.x, res.y, yaw_f, profile=profile, max_slope_degrees=max_slope_degrees, clearance_hu=clearance_hu, pinned_ghosts=pinned_ghosts).fits
                for res in context.resources
            ], dtype=bool)
            fits = (min_dsq <= REFINERY_RESOURCE_SNAP_RADIUS_HU ** 2) & res_valid[nearest]
        return GridPlacementResult(spec, profile, xs_1d, ys_1d, fits, fits.copy(), fits.copy(), fits.copy(), fits.copy(), np.ones(shape), np.zeros(shape), np.zeros(shape))

    eff_clearance = max(0.0, float(clearance_hu)) if clearance_hu is not None else (DEFAULT_STRICT_CLEARANCE_HU if strict else 0.0)
    eff_slope_limit = max(0.1, float(max_slope_degrees)) if max_slope_degrees is not None else (DEFAULT_STRICT_BUILD_SLOPE_DEGREES if strict else spec.max_slope_degrees)

    TX = X + (spec.collision_offset_x_hu * cos_y - spec.collision_offset_y_hu * sin_y)
    TY = Y + (spec.collision_offset_x_hu * sin_y + spec.collision_offset_y_hu * cos_y)
    CX = X + (spec.hull_center_x_hu * cos_y - spec.hull_center_y_hu * sin_y)
    CY = Y + (spec.hull_center_x_hu * sin_y + spec.hull_center_y_hu * cos_y)
    r = spec.collision_radius_hu
    cl, cw = spec.length_hu * 0.5 + (eff_clearance if strict else 0.0), spec.width_hu * 0.5 + (eff_clearance if strict else 0.0)

    if strict:
        ex_b, ey_b = cl * abs(cos_y) + cw * abs(sin_y), cl * abs(sin_y) + cw * abs(cos_y)
        bounds_ok = (CX - ex_b >= context.min_x_hu) & (CX + ex_b <= context.max_x_hu) & (CY - ey_b >= context.min_y_hu) & (CY + ey_b <= context.max_y_hu)
    else:
        bounds_ok = (TX - r >= context.min_x_hu) & (TX + r <= context.max_x_hu) & (TY - r >= context.min_y_hu) & (TY + r <= context.max_y_hu)

    terrain_ok, water_ok, obstacles_ok = np.ones(shape, dtype=bool), np.ones(shape, dtype=bool), np.ones(shape, dtype=bool)
    min_nz_arr, max_drop_arr, max_rise_arr = np.ones(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    ground_z, center_gx, center_gy = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)

    if context.field is not None:
        field = context.field
        ground_z, c_nz, center_gx, center_gy = sample_heightfield_bilinear_with_normal(field, X, Y)
        min_nz_arr = c_nz.copy()
        w_thr = (context.water_level_hu - WATER_SUBMERSION_TOLERANCE_HU) if context.water_level_hu is not None else None
        if w_thr is not None:
            water_ok &= ground_z >= w_thr
        if context.blocked_mask is not None:
            obstacles_ok &= ~_sample_mask_bilinear_any(field, context.blocked_mask, X, Y)

        for ux, uy in RING_8_UNIT_OFFSETS:
            rx_g, ry_g = TX + r * ux, TY + r * uy
            rh, rnz, _, _ = sample_heightfield_bilinear_with_normal(field, rx_g, ry_g)
            min_nz_arr = np.minimum(min_nz_arr, rnz)
            max_drop_arr = np.maximum(max_drop_arr, ground_z - rh)
            max_rise_arr = np.maximum(max_rise_arr, rh - ground_z)
            if w_thr is not None:
                water_ok &= rh >= w_thr
            if context.blocked_mask is not None:
                obstacles_ok &= ~_sample_mask_bilinear_any(field, context.blocked_mask, rx_g, ry_g)

        if not strict:
            min_nz_lim = math.cos(math.radians(eff_slope_limit)) if max_slope_degrees is not None else spec.min_normal_z
            terrain_ok &= (min_nz_arr >= min_nz_lim - 1e-9) & (max_drop_arr <= spec.max_ring_drop_hu + 1e-9) & (max_rise_arr <= spec.max_ring_rise_hu + 1e-9)
            lift = spec.ground_lift_hu
            for ux, uy in _INTERIOR_UNIT_OFFSETS:
                px_g, py_g = TX + r * ux, TY + r * uy
                ih, _, _, _ = sample_heightfield_bilinear_with_normal(field, px_g, py_g)
                z_plane = ground_z + center_gx * (px_g - X) + center_gy * (py_g - Y)
                terrain_ok &= ~(((ih - z_plane) > lift + 1e-9) & (ih > ground_z + lift + 1e-9))
                if w_thr is not None:
                    water_ok &= ih >= w_thr
                if context.blocked_mask is not None:
                    obstacles_ok &= ~_sample_mask_bilinear_any(field, context.blocked_mask, px_g, py_g)
        else:
            u_vals, v_vals = _strict_sample_axes(spec)
            cos_lim = math.cos(math.radians(eff_slope_limit + 1e-9))
            for uv in u_vals:
                for vv in v_vals:
                    sx_g, sy_g = CX + uv * cos_y - vv * sin_y, CY + uv * sin_y + vv * cos_y
                    sh, snz, _, _ = sample_heightfield_bilinear_with_normal(field, sx_g, sy_g)
                    terrain_ok &= snz >= cos_lim
                    if w_thr is not None:
                        water_ok &= sh >= w_thr
                    if context.blocked_mask is not None:
                        obstacles_ok &= ~_sample_mask_bilinear_any(field, context.blocked_mask, sx_g, sy_g)

    box_z_min, box_z_max = ground_z + spec.ground_lift_hu, ground_z + spec.ground_lift_hu + spec.collision_height_hu
    for wx0, wy0, wz0, wx1, wy1, wz1 in context.water_boxes:
        water_ok &= ~((wx1 >= TX - r) & (wx0 <= TX + r) & (wy1 >= TY - r) & (wy0 <= TY + r) & (wz1 >= ground_z - 50.0) & (wz0 <= box_z_max))
    for cbox in context.clip_boxes:
        obstacles_ok &= ~((cbox.max_x >= TX - r) & (cbox.min_x <= TX + r) & (cbox.max_y >= TY - r) & (cbox.min_y <= TY + r) & (cbox.max_z > box_z_min) & (cbox.min_z < box_z_max))

    if include_obstacles:
        test_X, test_Y = (CX, CY) if strict else (TX, TY)
        test_cos, test_sin = (cos_y, sin_y) if strict else (1.0, 0.0)
        test_hx, test_hy = (cl, cw) if strict else (r, r)

        if strict and context.route_segments:
            for ax, ay, bx, by, seg_hw in context.route_segments:
                lax = (ax - test_X) * test_cos + (ay - test_Y) * test_sin
                lay = -(ax - test_X) * test_sin + (ay - test_Y) * test_cos
                lbx = (bx - test_X) * test_cos + (by - test_Y) * test_sin
                lby = -(bx - test_X) * test_sin + (by - test_Y) * test_cos
                obstacles_ok &= ~(_segment_distance_to_local_aabb_vec(lax, lay, lbx, lby, test_hx, test_hy) < seg_hw)

        def _mask_disc(ox: float, oy: float, obs_r: float, z0: float, z1: float) -> None:
            nonlocal obstacles_ok
            du, dv = ox - test_X, oy - test_Y
            lx = du * test_cos + dv * test_sin
            ly = -du * test_sin + dv * test_cos
            ex, ey = np.maximum(np.abs(lx) - test_hx, 0.0), np.maximum(np.abs(ly) - test_hy, 0.0)
            obstacles_ok &= ~((ex * ex + ey * ey < obs_r * obs_r) & (z1 > box_z_min) & (z0 < box_z_max))

        for prop in context.prop_obstacles:
            _mask_disc(prop.x, prop.y, prop.radius_hu, prop.z_min, prop.z_max)
        for _sid, sx, sy, cs, ss, hl, hw, _sr, z0, z1 in context.structures:
            ov = _sat_box_vs_obb_vec(test_X, test_Y, test_cos, test_sin, test_hx, test_hy, sx, sy, cs, ss, hl, hw)
            obstacles_ok &= ~(ov & (z1 > box_z_min) & (z0 < box_z_max))
        if include_anchor_obstacles:
            for st_obs in context.starter_obstacles:
                _mask_disc(st_obs.x, st_obs.y, COMMANDER_STRICT_RADIUS_HU if (strict and st_obs.is_commander) else st_obs.radius_hu, st_obs.z_min, st_obs.z_max)
            for res in context.resources:
                _mask_disc(res.x, res.y, RESOURCE_NODE_RADIUS_HU, -1e9, 1e9)
        for pin in pinned_ghosts:
            pspec = get_building_spec(pin.faction, pin.kind)
            prad = math.radians(float(pin.yaw_degrees))
            pcos, psin = math.cos(prad), math.sin(prad)
            if strict:
                pcx, pcy = _local_to_world(pin.x_hu, pin.y_hu, pcos, psin, pspec.hull_center_x_hu, pspec.hull_center_y_hu)
                phl, phw = pspec.length_hu * 0.5, pspec.width_hu * 0.5
            else:
                pcx, pcy = _local_to_world(pin.x_hu, pin.y_hu, pcos, psin, pspec.collision_offset_x_hu, pspec.collision_offset_y_hu)
                pcos, psin, phl, phw = 1.0, 0.0, pspec.collision_radius_hu, pspec.collision_radius_hu
            obstacles_ok &= ~_sat_box_vs_obb_vec(test_X, test_Y, test_cos, test_sin, test_hx, test_hy, pcx, pcy, pcos, psin, phl, phw)

    if context.bvh is not None and context.bvh.triangle_count > 0:
        bvh, min_floor_nz = context.bvh, min(0.70, spec.min_normal_z)
        surv_r, surv_c = np.nonzero(bounds_ok & terrain_ok & water_ok & obstacles_ok)
        for rr, cc in zip(surv_r.tolist(), surv_c.tolist()):
            bvh_s, bvh_w = bvh.query_aabb_obstructions(
                float(TX[rr, cc] - r), float(TY[rr, cc] - r), float(box_z_min[rr, cc]),
                float(TX[rr, cc] + r), float(TY[rr, cc] + r), float(box_z_max[rr, cc]),
                ground_z=float(ground_z[rr, cc]), ground_gx=float(center_gx[rr, cc]), ground_gy=float(center_gy[rr, cc]),
                origin_x=float(X[rr, cc]), origin_y=float(Y[rr, cc]),
                ground_lift_hu=spec.ground_lift_hu, min_floor_normal_z=min_floor_nz,
            )
            if bvh_w:
                water_ok[rr, cc] = False
            if bvh_s:
                terrain_ok[rr, cc] = False

    fits_mask = bounds_ok & terrain_ok & water_ok & obstacles_ok
    return GridPlacementResult(spec, profile, xs_1d, ys_1d, fits_mask, bounds_ok, terrain_ok, water_ok, obstacles_ok, min_nz_arr, max_drop_arr, max_rise_arr)


def compute_buildable_cell_mask(
    context: EmpiresBuildContext,
    *,
    faction: Faction = Faction.BE,
    kind: BuildingKind = BuildingKind.BARRACKS,
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME,
    max_slope_degrees: float | None = None,
    include_obstacles: bool = True,
) -> np.ndarray:
    """Return vectorized boolean cell mask ``(grid_height-1, grid_width-1)`` for ``build_areas``."""
    field = context.field
    if field is None or field.grid_height < 2 or field.grid_width < 2:
        return np.zeros((0, 0), dtype=bool)
    n_rows, n_cols = field.grid_height - 1, field.grid_width - 1
    step_x, step_y = field.world_width_hu / n_cols, field.world_height_hu / n_rows
    cell_xs = field.min_x_hu + (np.arange(n_cols, dtype=np.float64) + 0.5) * step_x
    cell_ys = field.min_y_hu + (np.arange(n_rows, dtype=np.float64) + 0.5) * step_y
    return evaluate_placement_grid(
        context, faction, kind, profile=profile, max_slope_degrees=max_slope_degrees,
        xs=cell_xs, ys=cell_ys, include_obstacles=include_obstacles, include_anchor_obstacles=False,
    ).fits_mask


__all__ = [
    "BLOCKING_INSPECTION_CATEGORIES", "BUILDING_GROUND_LIFT_HU", "BUILDING_KIND_ORDER", "BUILDING_SPECS",
    "BuildRuleProfile", "BuildingIssueKind", "BuildingKind", "BuildingPlacementEvaluation", "BuildingPlacementIssue",
    "BuildingSpec", "COMMANDER_COLLISION_RADIUS_HU", "COMMANDER_STRICT_RADIUS_HU", "CONTENTS_DEBRIS",
    "CONTENTS_GRATE", "CONTENTS_HITBOX", "CONTENTS_MONSTER", "CONTENTS_MONSTERCLIP", "CONTENTS_MOVEABLE",
    "CONTENTS_PLAYERCLIP", "CONTENTS_SOLID", "CONTENTS_WATER", "CONTENTS_WINDOW", "ClipBoxObstacle",
    "DEFAULT_EXIT_LANE_WIDTH_HU", "DEFAULT_STRICT_BUILD_SLOPE_DEGREES", "DEFAULT_STRICT_CLEARANCE_HU",
    "EMPIRES_BUILD_TRACE_MASK", "EmpiresBuildContext", "GridPlacementResult", "PinnedBuildingGhost",
    "PropObstacle", "REFINERY_MAX_DOWNWARD_DROP_HU", "REFINERY_OCCUPIED_RADIUS_HU",
    "REFINERY_RESOURCE_SNAP_RADIUS_HU", "RESOURCE_NODE_RADIUS_HU", "RING_8_UNIT_OFFSETS",
    "ResourceNodeObstacle", "StarterObstacle", "TURRET_GROUND_LIFT_HU", "WATER_SUBMERSION_TOLERANCE_HU",
    "building_obb_geometry", "compute_buildable_cell_mask", "evaluate_placement_grid",
    "evaluate_placement_point", "get_building_spec", "is_clip_material_blocking",
    "is_inspection_category_blocking", "list_building_specs", "sample_heightfield_bilinear_with_normal",
]
