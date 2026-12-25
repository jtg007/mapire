"""SceneBackend adapter over procedural ``ProjectState`` + ``TerrainResult`` (D-160).

Preserves 100% of existing procedural behavior and bit-exact analysis results while
exposing the shared ``SceneBackend`` / ``SurfaceQuery`` / ``ObjectStore`` contract.
"""

from __future__ import annotations

import math

from typing import Sequence

import numpy as np

from ..analysis.terrain_analyzer import _slope_field
from ..convex_brush import ConvexBrush, build_convex_brushes_collision_mesh
from ..mprefab_collision import build_mprefab_collision_mesh
from ..project_state import ProjectState
from ..props import PROP_KINDS, PropPlacement
from ..terrain.heightfield import HeightField
from ..terrain.results import TerrainResult
from .bvh import TriangleBVH
from .bvh_composite import CompositeBVH
from .interfaces import (
    InspectionVolume,
    SceneAnchor,
    SceneAnchors,
    SceneBounds,
    SceneCapabilities,
    SceneObject,
    SceneWarning,
    SurfaceHit,
    TriangleMeshData,
)
from .spatial_index import ObjectSpatialIndex

_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}

PROCEDURAL_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=True,
    supports_overlay_zones=False,
    supports_displacement_deltas=False,
    supports_prefabs=False,
    supports_brush_groups=False,
    supports_entity_kv_edit=False,
    read_only_base=False,
)


class ProceduralSurfaceQuery:
    """``SurfaceQuery`` backed by a procedural ``HeightField``."""

    def __init__(
        self,
        field: HeightField,
        *,
        revision: int = 0,
        convex_brushes: Sequence[ConvexBrush] = (),
        brush_entities: Sequence[object] = (),
        mprefab_definitions: Sequence[object] = (),
        mprefab_instances: Sequence[object] = (),
    ) -> None:
        self._field = field
        self._revision = int(revision)
        self._convex_brushes: tuple[ConvexBrush, ...] = tuple(convex_brushes)
        self._brush_entities: tuple[object, ...] = tuple(brush_entities)
        self._brush_bvh: CompositeBVH | TriangleBVH | None = None
        bmesh = (
            build_convex_brushes_collision_mesh(
                self._convex_brushes,
                physics_classes=("solid",),
                brush_entities=self._brush_entities,
            )
            if self._convex_brushes
            else None
        )
        mp_mesh = None
        if mprefab_definitions and mprefab_instances:
            mp_mesh, _ = build_mprefab_collision_mesh(
                mprefab_definitions,  # type: ignore[arg-type]
                mprefab_instances,  # type: ignore[arg-type]
                field.sample_world,
            )
        has_b = bmesh is not None and bmesh.triangle_count > 0
        has_m = mp_mesh is not None and mp_mesh.triangle_count > 0
        if has_b or has_m:
            self._brush_bvh = CompositeBVH.from_dynamic_layers(
                brush_mesh=bmesh if has_b else None,
                mprefab_mesh=mp_mesh if has_m else None,
                leaf_size=32,
            )
        z_min = float(np.min(field.values))
        z_max = float(np.max(field.values))
        if self._brush_bvh is not None:
            z_min = min(z_min, float(self._brush_bvh.bounds.min_z))
            z_max = max(z_max, float(self._brush_bvh.bounds.max_z))
        self._bounds = SceneBounds(
            field.min_x_hu,
            field.max_x_hu,
            field.min_y_hu,
            field.max_y_hu,
            z_min,
            z_max,
        )
        self._slope_deg: np.ndarray | None = None

    @property
    def bvh(self) -> CompositeBVH | TriangleBVH | None:
        return self._brush_bvh

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def primary_heightfield(self) -> HeightField:
        return self._field

    @property
    def terrain_revision(self) -> int:
        return self._revision

    @property
    def triangle_mesh(self) -> TriangleMeshData | None:
        return None

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None:
        f = self._field
        if not self._bounds.contains_xy(x, y):
            return None
        cx = min(max(float(x), f.min_x_hu), f.max_x_hu)
        cy = min(max(float(y), f.min_y_hu), f.max_y_hu)
        z = f.sample_world(cx, cy)
        sx = f.world_width_hu / max(1, f.grid_width - 1)
        sy = f.world_height_hu / max(1, f.grid_height - 1)
        dx = max(0.5 * sx, 1.0)
        dy = max(0.5 * sy, 1.0)
        x_hi, x_lo = min(f.max_x_hu, cx + dx), max(f.min_x_hu, cx - dx)
        y_hi, y_lo = min(f.max_y_hu, cy + dy), max(f.min_y_hu, cy - dy)
        dzdx = (f.sample_world(x_hi, cy) - f.sample_world(x_lo, cy)) / max(x_hi - x_lo, 1e-6)
        dzdy = (f.sample_world(cx, y_hi) - f.sample_world(cx, y_lo)) / max(y_hi - y_lo, 1e-6)
        nlen = math.sqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
        normal = (-dzdx / nlen, -dzdy / nlen, 1.0 / nlen)
        slope = math.degrees(math.atan(math.hypot(dzdx, dzdy)))
        tf_hit = SurfaceHit(
            x=cx,
            y=cy,
            z=z,
            normal=normal,
            slope_degrees=slope,
            surface_kind="displacement",
        )
        if self._brush_bvh is not None:
            bhit = self._brush_bvh.sample_ground(cx, cy, ref_z=ref_z)
            if bhit is not None and (ref_z is None or bhit.z <= ref_z + 64.0):
                if bhit.z > tf_hit.z:
                    return bhit
        return tf_hit

    def sample_layers_at(self, x: float, y: float) -> tuple[SurfaceHit, ...]:
        base_hit = self.sample_ground(x, y)
        if self._brush_bvh is None:
            return (base_hit,) if base_hit is not None else ()
        bhits = self._brush_bvh.sample_layers_at(float(x), float(y))
        hits = [h for h in (base_hit, *bhits) if h is not None]
        hits.sort(key=lambda h: -h.z)
        out: list[SurfaceHit] = []
        last_z: float | None = None
        for h in hits:
            if last_z is not None and abs(last_z - h.z) < 1.0:
                continue
            out.append(h)
            last_z = h.z
        return tuple(out)

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float,
    ) -> SurfaceHit | None:
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dlen <= 1e-9 or max_dist <= 0.0:
            return None
        dx /= dlen
        dy /= dlen
        dz /= dlen
        brush_hit: SurfaceHit | None = None
        limit = float(max_dist)
        if self._brush_bvh is not None:
            brush_hit = self._brush_bvh.raycast((ox, oy, oz), (dx, dy, dz), limit)
            if brush_hit is not None:
                limit = float(brush_hit.distance_hu)
        f = self._field
        step = max(
            16.0,
            0.5 * min(f.world_width_hu / max(1, f.grid_width - 1), f.world_height_hu / max(1, f.grid_height - 1)),
        )
        n_steps = max(2, min(1024, int(math.ceil(limit / step)) + 1))
        prev_t = 0.0
        for i in range(1, n_steps + 1):
            t = limit * (i / n_steps)
            px = ox + dx * t
            py = oy + dy * t
            pz = oz + dz * t
            if not self._bounds.contains_xy(px, py):
                prev_t = t
                continue
            gz = f.sample_world(
                min(max(px, f.min_x_hu), f.max_x_hu),
                min(max(py, f.min_y_hu), f.max_y_hu),
            )
            if pz <= gz:
                hit_t = 0.5 * (prev_t + t)
                hx = ox + dx * hit_t
                hy = oy + dy * hit_t
                hit = self.sample_ground(hx, hy)
                if hit is not None:
                    tf_hit = SurfaceHit(
                        x=hit.x,
                        y=hit.y,
                        z=hit.z,
                        normal=hit.normal,
                        slope_degrees=hit.slope_degrees,
                        surface_kind=hit.surface_kind,
                        distance_hu=hit_t,
                    )
                    if brush_hit is not None and brush_hit.distance_hu < tf_hit.distance_hu:
                        return brush_hit
                    return tf_hit
                return brush_hit
            prev_t = t
        return brush_hit

    def line_of_sight(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
    ) -> SurfaceHit | None:
        dx = float(b[0]) - float(a[0])
        dy = float(b[1]) - float(a[1])
        dz = float(b[2]) - float(a[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 4.0:
            return None
        return self.raycast(
            (a[0] + dx / dist * 2.0, a[1] + dy / dist * 2.0, a[2] + dz / dist * 2.0),
            (dx, dy, dz),
            dist - 4.0,
        )

    def walkable_mask(self, max_slope_degrees: float) -> np.ndarray:
        if self._slope_deg is None:
            self._slope_deg = _slope_field(self._field).angle_degrees
        return np.asarray(self._slope_deg <= float(max_slope_degrees), dtype=bool)


class ProceduralObjectStore:
    """``ObjectStore`` exposing procedural layout items and prop placements."""

    def __init__(
        self,
        state: ProjectState,
        field: HeightField,
        placements: tuple[PropPlacement, ...] = (),
        *,
        base_revision: int = 0,
        overlay_revision: int = 0,
    ) -> None:
        self._base_revision = int(base_revision)
        self._overlay_revision = int(overlay_revision)
        objs: list[SceneObject] = []

        def _z(x: float, y: float) -> float:
            cx = min(max(float(x), field.min_x_hu), field.max_x_hu)
            cy = min(max(float(y), field.min_y_hu), field.max_y_hu)
            return field.sample_world(cx, cy)

        for base in state.bases:
            cls = "emp_imp_commander" if base.faction.value == "BE" else "emp_nf_commander"
            objs.append(
                SceneObject(
                    object_id=f"base:{base.faction.value}",
                    kind="commander",
                    classname=cls,
                    origin=(float(base.x), float(base.y), _z(base.x, base.y)),
                    faction=base.faction.value,
                    label=f"{base.faction.value} Base",
                )
            )
        for res in state.resources:
            objs.append(
                SceneObject(
                    object_id=f"resource:{res.resource_id}",
                    kind="resource",
                    classname="emp_resource_point",
                    origin=(float(res.x), float(res.y), _z(res.x, res.y)),
                    label=res.resource_id,
                )
            )
        for p in placements:
            sc = float(getattr(p, "scale", 1.0))
            r = _PROP_RADIUS.get(p.kind_id, 64.0) * sc
            layer = "added" if p.zone == "manual" else "base"
            objs.append(
                SceneObject(
                    object_id=p.placement_id or f"prop:{p.kind_id}:{p.x:.1f}:{p.y:.1f}",
                    kind="prop",
                    classname="prop_static",
                    origin=(float(p.x), float(p.y), _z(p.x, p.y) + float(p.z_offset_hu)),
                    angles=(0.0, float(p.yaw_degrees), 0.0),
                    bounds_min=(-r, -r, 0.0),
                    bounds_max=(r, r, r * 1.5),
                    origin_layer=layer,
                    label=p.kind_id,
                    scale=sc,
                )
            )
        if getattr(state, "added_entities", ()):
            from .vmf_overlay_domains import added_entity_to_scene_object

            for ent in state.added_entities:
                objs.append(added_entity_to_scene_object(ent))
        self._base_objs = tuple(o for o in objs if o.origin_layer == "base")
        self._overlay_objs = tuple(o for o in objs if o.origin_layer != "base")
        self._index = ObjectSpatialIndex(objs)

    @property
    def base_revision(self) -> int:
        return self._base_revision

    @property
    def overlay_revision(self) -> int:
        return self._overlay_revision

    def base_objects(self) -> tuple[SceneObject, ...]:
        return self._base_objs

    def overlay_objects(self) -> tuple[SceneObject, ...]:
        return self._overlay_objs

    def hidden_base_ids(self) -> frozenset[str]:
        return frozenset()

    def active_objects(self, *, kind: str | None = None) -> tuple[SceneObject, ...]:
        if kind is None:
            return self._index.objects
        return tuple(obj for obj in self._index.objects if obj.kind == kind)

    def query_radius(
        self,
        x: float,
        y: float,
        radius_hu: float,
        *,
        kind: str | None = None,
    ) -> tuple[SceneObject, ...]:
        return self._index.query_radius(x, y, radius_hu, kind=kind)

    def get(self, object_id: str) -> SceneObject | None:
        return self._index.get(object_id)


class ProceduralSceneBackend:
    """``SceneBackend`` implementation for procedural ``.project.json`` projects."""

    def __init__(
        self,
        state: ProjectState,
        terrain: TerrainResult | HeightField,
        placements: tuple[PropPlacement, ...] = (),
        *,
        revision: int = 0,
    ) -> None:
        field = terrain.heightfield if isinstance(terrain, TerrainResult) else terrain
        self._state = state
        self._field = field
        self._surface = ProceduralSurfaceQuery(
            field,
            revision=revision,
            convex_brushes=state.convex_brushes,
            brush_entities=state.brush_entities,
            mprefab_definitions=state.mprefab_definitions,
            mprefab_instances=state.mprefab_instances,
        )
        self._objects = ProceduralObjectStore(
            state,
            field,
            placements,
            base_revision=revision,
            overlay_revision=revision,
        )

    @property
    def scene_name(self) -> str:
        return self._state.map_name or "untitled"

    @property
    def capabilities(self) -> SceneCapabilities:
        return PROCEDURAL_CAPABILITIES

    @property
    def surface(self) -> ProceduralSurfaceQuery:
        return self._surface

    @property
    def objects(self) -> ProceduralObjectStore:
        return self._objects

    def analysis_anchors(self) -> SceneAnchors:
        f = self._field

        def _z(x: float, y: float) -> float:
            return f.sample_world(
                min(max(float(x), f.min_x_hu), f.max_x_hu),
                min(max(float(y), f.min_y_hu), f.max_y_hu),
            )

        bases = tuple(
            SceneAnchor(
                anchor_id=f"base-{base.faction.value}",
                kind="base",
                x=float(base.x),
                y=float(base.y),
                z=_z(base.x, base.y),
                faction=base.faction.value,
            )
            for base in self._state.bases
        )
        resources = tuple(
            SceneAnchor(
                anchor_id=res.resource_id,
                kind="resource",
                x=float(res.x),
                y=float(res.y),
                z=_z(res.x, res.y),
            )
            for res in self._state.resources
        )
        plots = tuple(
            SceneAnchor(
                anchor_id=plot.plot_id,
                kind="build_plot",
                x=float(plot.x),
                y=float(plot.y),
                z=_z(plot.x, plot.y),
                faction=plot.faction.value if plot.faction is not None else None,
                radius_hu=float(plot.radius_hu),
            )
            for plot in self._state.build_plots
        )
        routes = tuple(
            (
                route.route_id,
                route.route_type.value,
                tuple((float(pt.x), float(pt.y)) for pt in route.points),
            )
            for route in self._state.routes
        )
        return SceneAnchors(bases=bases, resources=resources, build_plots=plots, routes=routes)

    def inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        vols: list[InspectionVolume] = []
        for brush in self._state.convex_brushes:
            if brush.physics_class == "player_only":
                vols.append(
                    InspectionVolume(
                        volume_id=brush.brush_id,
                        category="playerclip",
                        classname=brush.target_class,
                        bounds_min=brush.bounds_min,
                        bounds_max=brush.bounds_max,
                        label=brush.label or f"Playerclip ({brush.brush_id})",
                    )
                )
        return tuple(vols)

    def load_warnings(self) -> tuple[SceneWarning, ...]:
        return ()


__all__ = [
    "PROCEDURAL_CAPABILITIES",
    "ProceduralObjectStore",
    "ProceduralSceneBackend",
    "ProceduralSurfaceQuery",
]
