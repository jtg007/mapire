"""Read-only base cache + fast overlay-layered ``SceneBackend`` for loaded Source VMFs (D-160, D-161).

Pure Python + NumPy only: receives already-parsed immutable geometry, anchors,
objects, inspection volumes, and warnings from ``source/vmf_scene/loader.py``.

Performance invariant:
- Base geometry (``TriangleBVH``, ``primary_heightfield``) and base objects
  (``LayeredObjectStore._base_index``) are compiled ONCE on VMF load and NEVER
  rebuilt during interactive overlay edits.
- Applying an entity move/rotate/delete/KV edit is ``O(overlay_size)`` and reuses
  cached procedural-zone outputs unless a zone's parameters actually changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..analysis.terrain_analyzer import _slope_field
from ..block_zones import (
    CLIP_DEFAULT_HEADROOM_HU,
    CLIP_FLOOR_EMBED_HU,
    CLIP_MATERIAL_ALL,
    CLIP_MIN_XY_SPAN_HU,
    CLIP_MIN_Z_SPAN_HU,
    CLIP_ROOF_EMBED_HU,
    SOURCE_SAFE_COORD_LIMIT_HU,
    VmfBlockVolume,
    clamp_source_span,
    normalize_clip_material,
)
from ..map_zones import (
    DEFAULT_HURT_DAMAGE,
    MapZoneKind,
    map_zone_spec,
    normalize_zone_team,
    parse_map_zone_kind,
    zone_display_tag,
)
from ..terrain.heightfield import HeightField
from .bvh import TriangleBVH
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
from .overlay import (
    AddedEntity,
    OverlayConflict,
    OverlayHistory,
    OverlayReconciliation,
    ProceduralZone,
    VmfOverlayDocument,
    reconcile_overlay_with_base,
)
from .procedural_zones import ZoneModelResolver, evaluate_procedural_zone
from .spatial_index import ObjectSpatialIndex
from .vmf_displacements import VmfDisplacementEngine, VmfDisplacementPatch
from .vmf_io_graph import apply_entity_io_overrides
from .vmf_prefabs import commander_ground_clearance_hu
from .vmf_materials import FaceMaterialOverride, apply_face_material_overrides_to_mesh
from .vmf_rebase import sync_entity_fingerprints_for_overlay
from .vmf_routes import VmfOverlayRoute
from .vmf_visgroups import VmfBaseVisgroupIndex

VMF_WAVE1_CAPABILITIES = SceneCapabilities(supports_procedural_generation=False, read_only_base=True)
VMF_WAVE2_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False, supports_overlay_zones=True, supports_entity_kv_edit=True, read_only_base=True,
)
VMF_WAVE3_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False, supports_overlay_zones=True, supports_displacement_deltas=True,
    supports_entity_kv_edit=True, read_only_base=True,
)
VMF_WAVE4_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False, supports_overlay_zones=True, supports_displacement_deltas=True,
    supports_prefabs=True, supports_brush_groups=True, supports_entity_kv_edit=True, read_only_base=True,
)


@dataclass(frozen=True)
class VmfLoadStats:
    """Summary counters collected when compiling a VMF into the static base cache."""

    world_brushes: int = 0
    detail_brushes: int = 0
    displacements: int = 0
    displacement_powers: tuple[tuple[int, int], ...] = ()
    entities: int = 0
    props: int = 0
    skybox_solids_filtered: int = 0
    skybox_entities_filtered: int = 0
    degenerate_faces_skipped: int = 0
    micro_brushes_skipped: int = 0
    func_instances: int = 0
    inspection_volumes: int = 0
    triangles: int = 0
    load_time_ms: float = 0.0
    bvh_build_ms: float = 0.0
    heightfield_ms: float = 0.0


@dataclass(frozen=True)
class VmfBaseSceneData:
    """Immutable compiled representation of a read-only Source VMF."""

    scene_name: str
    source_vmf_path: str
    source_vmf_sha256: str
    bounds: SceneBounds
    mesh: TriangleMeshData
    primary_heightfield: HeightField
    objects: tuple[SceneObject, ...]
    anchors: SceneAnchors
    inspection_volumes: tuple[InspectionVolume, ...]
    warnings: tuple[SceneWarning, ...]
    stats: VmfLoadStats
    has_sky_camera: bool = False
    sky_camera_origin: tuple[float, float, float] | None = None
    sky_camera_scale: float | None = None
    sun_direction: tuple[float, float, float] | None = None
    skyname: str | None = None
    sun_rgb: tuple[float, float, float] | None = None
    sun_brightness: float | None = None
    ambient_rgb: tuple[float, float, float] | None = None
    ambient_brightness: float | None = None
    fog_rgb: tuple[float, float, float] | None = None
    fog_start: float | None = None
    fog_end: float | None = None
    bsp_path: str | None = None
    displacement_patches: tuple[VmfDisplacementPatch, ...] = ()
    bvh: TriangleBVH | None = field(default=None, compare=False, repr=False)
    visgroups: VmfBaseVisgroupIndex | None = None


class MeshSurfaceQuery:
    """``SurfaceQuery`` backed by a 3D ``TriangleBVH`` plus derived primary ``HeightField``."""

    def __init__(
        self, bvh: TriangleBVH, bounds: SceneBounds, primary_heightfield: HeightField,
        *, revision: int = 1, display_mesh: TriangleMeshData | None = None,
    ) -> None:
        self._bvh = bvh
        self._bounds = bounds
        self._primary_heightfield = primary_heightfield
        self._revision = int(revision)
        self._display_mesh = display_mesh
        self._slope_deg: np.ndarray | None = None

    @property
    def bvh(self) -> TriangleBVH:
        return self._bvh

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def primary_heightfield(self) -> HeightField:
        return self._primary_heightfield

    @property
    def terrain_revision(self) -> int:
        return self._revision

    @property
    def triangle_mesh(self) -> TriangleMeshData | None:
        return self._display_mesh if self._display_mesh is not None else self._bvh.mesh

    def with_display_mesh(self, display_mesh: TriangleMeshData | None) -> "MeshSurfaceQuery":
        return MeshSurfaceQuery(
            self._bvh, self._bounds, self._primary_heightfield,
            revision=self._revision, display_mesh=display_mesh,
        )

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None:
        return self._bvh.sample_ground(x, y, ref_z=ref_z)

    def sample_layers_at(self, x: float, y: float) -> tuple[SurfaceHit, ...]:
        return self._bvh.sample_layers_at(x, y)

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float,
    ) -> SurfaceHit | None:
        return self._bvh.raycast(origin, direction, max_dist)

    def line_of_sight(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
    ) -> SurfaceHit | None:
        return self._bvh.line_of_sight(a, b)

    def walkable_mask(self, max_slope_degrees: float) -> np.ndarray:
        if self._slope_deg is None:
            self._slope_deg = _slope_field(self._primary_heightfield).angle_degrees
        return np.asarray(self._slope_deg <= float(max_slope_degrees), dtype=bool)


class LayeredObjectStore:
    """Immutable base spatial index combined with a lightweight mutable overlay layer."""

    def __init__(
        self,
        base_objects: tuple[SceneObject, ...],
        *,
        overlay_objects: tuple[SceneObject, ...] = (),
        hidden_base_ids: frozenset[str] = frozenset(),
        base_revision: int = 1,
        overlay_revision: int = 0,
    ) -> None:
        self._base_revision = int(base_revision)
        self._overlay_revision = int(overlay_revision)
        self._base_index = ObjectSpatialIndex(base_objects)
        self._overlay_objects = tuple(overlay_objects)
        self._overlay_index = ObjectSpatialIndex(self._overlay_objects)
        self._hidden_base_ids = frozenset(hidden_base_ids)

    @property
    def base_revision(self) -> int:
        return self._base_revision

    @property
    def overlay_revision(self) -> int:
        return self._overlay_revision

    def with_overlay(
        self,
        overlay_objects: tuple[SceneObject, ...],
        hidden_base_ids: frozenset[str],
    ) -> "LayeredObjectStore":
        """Create a new store reusing the immutable base index verbatim (O(overlay_size))."""
        nxt = LayeredObjectStore.__new__(LayeredObjectStore)
        nxt._base_revision = self._base_revision
        nxt._overlay_revision = self._overlay_revision + 1
        nxt._base_index = self._base_index
        nxt._overlay_objects = tuple(overlay_objects)
        nxt._overlay_index = ObjectSpatialIndex(nxt._overlay_objects)
        nxt._hidden_base_ids = frozenset(hidden_base_ids)
        return nxt

    def base_objects(self) -> tuple[SceneObject, ...]:
        return self._base_index.objects

    def overlay_objects(self) -> tuple[SceneObject, ...]:
        return self._overlay_objects

    def hidden_base_ids(self) -> frozenset[str]:
        return self._hidden_base_ids

    def active_objects(self, *, kind: str | None = None) -> tuple[SceneObject, ...]:
        hidden = self._hidden_base_ids
        if kind is None:
            base = tuple(o for o in self._base_index.objects if o.object_id not in hidden)
            return base + self._overlay_objects
        base = tuple(o for o in self._base_index.objects if o.kind == kind and o.object_id not in hidden)
        ov = tuple(o for o in self._overlay_objects if o.kind == kind)
        return base + ov

    def query_radius(
        self,
        x: float,
        y: float,
        radius_hu: float,
        *,
        kind: str | None = None,
    ) -> tuple[SceneObject, ...]:
        base_hits = self._base_index.query_radius(
            x, y, radius_hu, kind=kind, hidden_ids=self._hidden_base_ids
        )
        if not self._overlay_objects:
            return base_hits
        ov_hits = self._overlay_index.query_radius(x, y, radius_hu, kind=kind)
        return base_hits + ov_hits

    def get(self, object_id: str) -> SceneObject | None:
        hit = self._overlay_index.get(object_id)
        if hit is not None:
            return hit
        if object_id in self._hidden_base_ids:
            return None
        return self._base_index.get(object_id)


def _added_entity_to_scene_object(ent: AddedEntity) -> SceneObject:
    cl = ent.classname.strip().lower()
    fac = "BE" if ("_imp_" in cl or cl.endswith("_imp")) else ("NF" if ("_nf_" in cl or cl.endswith("_nf")) else None)
    r = 32.0 if ent.kind in ("spawn", "crate", "cubemap") else (72.0 if ent.kind in ("resource", "prop", "decal") else 112.0)
    bmin, bmax = (-r, -r, 0.0), (r, r, max(72.0, r * 1.6))
    kvs = dict(ent.keyvalues)
    bsz = kvs.get("_mapire_brush_size", "").split()
    if len(bsz) == 3:
        try:
            hx, hy, hz = float(bsz[0]) * 0.5, float(bsz[1]) * 0.5, max(16.0, float(bsz[2]))
            bmin, bmax = (-hx, -hy, 0.0), (hx, hy, hz)
        except ValueError:
            pass
    short = kvs.get("targetname") or (ent.model.rsplit("/", 1)[-1].replace(".mdl", "") if ent.model else ent.classname)
    return SceneObject(
        object_id=ent.entity_id, kind=ent.kind, classname=ent.classname, origin=ent.origin, angles=ent.angles,
        bounds_min=bmin, bounds_max=bmax, bounds_is_fallback=False, origin_layer="added", faction=fac,
        model=ent.model or None, kv=tuple(ent.keyvalues), connections=tuple(ent.connections), locked=False,
        hammer_id=None, label=short,
    )


class VmfOverlaySceneBackend:
    """``SceneBackend`` backed by a compiled read-only VMF base + non-destructive overlay layer."""

    def __init__(
        self,
        base: VmfBaseSceneData,
        *,
        capabilities: SceneCapabilities = VMF_WAVE4_CAPABILITIES,
        initial_overlay: VmfOverlayDocument | None = None,
        zone_model_resolver: ZoneModelResolver | None = None,
    ) -> None:
        self._base = base
        self._capabilities = capabilities
        self._disp_engine = VmfDisplacementEngine(base.mesh, base.displacement_patches)
        self._applied_disp_deltas: tuple[dict[str, object], ...] = ()
        self._applied_face_mat_overrides: tuple[FaceMaterialOverride, ...] = ()
        self._live_disp_revision: int = 0
        self._material_revision: int = 0
        self._hidden_visgroup_ids: frozenset[int] = frozenset()
        self._isolated_visgroup_id: int | None = None
        self._visgroup_revision: int = 0
        bvh = base.bvh if base.bvh is not None else TriangleBVH(base.mesh)
        self._surface = MeshSurfaceQuery(bvh, base.bounds, base.primary_heightfield, revision=1)
        self._objects = LayeredObjectStore(base.objects, base_revision=1, overlay_revision=0)
        self._base_by_hammer_id: dict[int, SceneObject] = {
            obj.hammer_id: obj for obj in base.objects if obj.hammer_id is not None
        }
        self._base_hammer_ids: frozenset[int] = frozenset(self._base_by_hammer_id.keys())
        self._zone_model_resolver = zone_model_resolver
        self._zone_cache: dict[ProceduralZone, tuple[SceneObject, ...]] = {}
        self._procedural_objects: tuple[SceneObject, ...] = ()

        vmf_name = Path(base.source_vmf_path).name if base.source_vmf_path else f"{base.scene_name}.vmf"
        empty_doc = VmfOverlayDocument(
            source_vmf=vmf_name,
            source_vmf_sha256=base.source_vmf_sha256,
        )
        start_doc = initial_overlay if initial_overlay is not None else empty_doc
        self._history = OverlayHistory(start_doc)
        self._reconciliation = OverlayReconciliation(
            sha256_matches=True,
            expected_sha256=base.source_vmf_sha256,
            actual_sha256=base.source_vmf_sha256,
            conflicts=(),
            warnings=(),
            applied_override_count=0,
        )
        self._compile_overlay(start_doc)

    @property
    def displacement_engine(self) -> VmfDisplacementEngine:
        return self._disp_engine

    @property
    def displacement_revision(self) -> int:
        return self._live_disp_revision

    @property
    def material_revision(self) -> int:
        return self._material_revision

    @property
    def hidden_visgroup_ids(self) -> frozenset[int]:
        return self._hidden_visgroup_ids

    @property
    def isolated_visgroup_id(self) -> int | None:
        return self._isolated_visgroup_id

    @property
    def visgroup_revision(self) -> int:
        return self._visgroup_revision

    @property
    def visgroup_filter_active(self) -> bool:
        return bool(self._hidden_visgroup_ids or self._isolated_visgroup_id is not None)

    def _compute_display_mesh(
        self, base_mesh: TriangleMeshData, face_mat_overrides: tuple[FaceMaterialOverride, ...]
    ) -> TriangleMeshData | None:
        cur: TriangleMeshData | None = (
            apply_face_material_overrides_to_mesh(base_mesh, face_mat_overrides) if face_mat_overrides else None
        )
        if self._base.visgroups is not None and self.visgroup_filter_active:
            src = cur if cur is not None else base_mesh
            filtered = self._base.visgroups.filter_triangle_mesh(
                src, hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
            )
            return filtered if filtered is not base_mesh else cur
        return cur

    def set_visgroup_filter(self, *, hidden_ids: Sequence[int] | frozenset[int] | set[int] = (), isolated_id: int | None = None) -> bool:
        norm_hidden = frozenset(int(v) for v in hidden_ids)
        norm_iso = int(isolated_id) if isolated_id is not None else None
        if norm_hidden == self._hidden_visgroup_ids and norm_iso == self._isolated_visgroup_id:
            return False
        self._hidden_visgroup_ids = norm_hidden
        self._isolated_visgroup_id = norm_iso
        self._visgroup_revision += 1
        self._material_revision += 1
        self._surface = self._surface.with_display_mesh(
            self._compute_display_mesh(self._surface.bvh.mesh, self._applied_face_mat_overrides)
        )
        return True

    def reset_visgroup_filter(self) -> bool:
        return self.set_visgroup_filter(hidden_ids=(), isolated_id=None)

    def visgroup_hidden_object_ids(self) -> frozenset[str]:
        if self._base.visgroups is None or not self.visgroup_filter_active:
            return frozenset()
        return self._base.visgroups.hidden_object_ids(
            self._objects.active_objects(), hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
        )

    def visible_inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        vols = self.inspection_volumes()
        if self._base.visgroups is None or not self.visgroup_filter_active:
            return vols
        hidden_vids = self._base.visgroups.hidden_volume_ids(
            vols, hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
        )
        return tuple(v for v in vols if v.volume_id not in hidden_vids) if hidden_vids else vols

    @property
    def base_data(self) -> VmfBaseSceneData:
        return self._base

    @property
    def scene_name(self) -> str:
        return self._base.scene_name

    @property
    def capabilities(self) -> SceneCapabilities:
        return self._capabilities

    @property
    def surface(self) -> MeshSurfaceQuery:
        return self._surface

    @property
    def objects(self) -> LayeredObjectStore:
        return self._objects

    @property
    def overlay(self) -> VmfOverlayDocument:
        return self._history.current

    @property
    def history(self) -> OverlayHistory:
        return self._history

    @property
    def reconciliation(self) -> OverlayReconciliation:
        return self._reconciliation

    @property
    def conflicts(self) -> tuple[OverlayConflict, ...]:
        return self._reconciliation.conflicts

    def analysis_anchors(self) -> SceneAnchors:
        active = self._objects.active_objects()
        bases: list[SceneAnchor] = []
        resources: list[SceneAnchor] = []
        caps: list[SceneAnchor] = []
        for obj in active:
            if obj.kind == "commander":
                fac = obj.faction
                if fac is None:
                    cl = obj.classname.lower()
                    if "imp" in cl or "_be" in cl:
                        fac = "BE"
                    elif "nf" in cl:
                        fac = "NF"
                bases.append(
                    SceneAnchor(
                        anchor_id=f"commander-{fac or obj.object_id}",
                        kind="base",
                        x=float(obj.origin[0]),
                        y=float(obj.origin[1]),
                        z=float(obj.origin[2]),
                        faction=fac,
                    )
                )
            elif obj.kind == "resource":
                resources.append(
                    SceneAnchor(
                        anchor_id=obj.label or obj.object_id,
                        kind="resource",
                        x=float(obj.origin[0]),
                        y=float(obj.origin[1]),
                        z=float(obj.origin[2]),
                    )
                )
            elif obj.classname.lower() == "emp_cap_point":
                caps.append(
                    SceneAnchor(
                        anchor_id=obj.label or obj.object_id,
                        kind="cap_point",
                        x=float(obj.origin[0]),
                        y=float(obj.origin[1]),
                        z=float(obj.origin[2]),
                    )
                )
        return SceneAnchors(
            bases=tuple(bases) if bases else self._base.anchors.bases,
            resources=tuple(resources) if resources else self._base.anchors.resources,
            cap_points=tuple(caps) if caps else self._base.anchors.cap_points,
            comm_restrictions=self._base.anchors.comm_restrictions,
        )

    def overlay_block_volumes(self) -> tuple[VmfBlockVolume, ...]:
        """Return all non-destructive Mapire Block-Zone clip volumes in the active overlay."""
        return self.overlay.block_volumes()

    def inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        overlay_vols = tuple(
            InspectionVolume(
                volume_id=vol.volume_id,
                category=vol.category,
                classname="worldspawn",
                bounds_min=vol.bounds_min,
                bounds_max=vol.bounds_max,
                label=vol.label,
            )
            for vol in self.overlay.block_volumes()
        )
        if not overlay_vols:
            return self._base.inspection_volumes
        return self._base.inspection_volumes + overlay_vols

    def load_warnings(self) -> tuple[SceneWarning, ...]:
        return self._base.warnings + self._reconciliation.warnings

    def evaluated_procedural_objects(self) -> tuple[SceneObject, ...]:
        return self._procedural_objects

    def base_object_by_hammer_id(self, hammer_id: int) -> SceneObject | None:
        return self._base_by_hammer_id.get(int(hammer_id))

    # ------------------------------------------------------------------ Overlay compilation (O(overlay_size))

    def _rebuild_surface_from_displacements(self, face_mat_overrides: tuple[FaceMaterialOverride, ...] = ()) -> None:
        mesh = self._disp_engine.current_mesh()
        bvh = TriangleBVH(mesh)
        prev_hf = self._surface.primary_heightfield
        bounds = bvh.bounds if bvh.triangle_count > 0 else self._base.bounds
        hf = bvh.derive_primary_heightfield(bounds, grid_width=prev_hf.grid_width, grid_height=prev_hf.grid_height)
        disp_mesh = self._compute_display_mesh(mesh, face_mat_overrides)
        self._surface = MeshSurfaceQuery(bvh, bounds, hf, revision=self._surface.terrain_revision + 1, display_mesh=disp_mesh)
        self._zone_cache.clear()
        self._live_disp_revision += 1

    def _compile_overlay(self, doc: VmfOverlayDocument) -> None:
        disp_changed = doc.displacement_deltas != self._applied_disp_deltas
        mat_changed = doc.face_material_overrides != self._applied_face_mat_overrides
        if disp_changed:
            self._disp_engine.load_overlay_deltas(doc.displacement_deltas)
            self._applied_disp_deltas = doc.displacement_deltas
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._rebuild_surface_from_displacements(doc.face_material_overrides)
            if mat_changed:
                self._material_revision += 1
        elif mat_changed:
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._surface = self._surface.with_display_mesh(
                self._compute_display_mesh(self._surface.bvh.mesh, doc.face_material_overrides)
            )
            self._material_revision += 1

        self._reconciliation = reconcile_overlay_with_base(
            doc,
            base_sha256=self._base.source_vmf_sha256,
            base_hammer_ids=self._base_hammer_ids,
        )

        # Group valid overrides by hammer_id
        deleted_hids: set[int] = set()
        moved_by_hid: dict[int, tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]] = {}
        kvs_by_hid: dict[int, dict[str, str]] = {}

        for ov in doc.entity_overrides:
            if ov.hammer_id not in self._base_by_hammer_id:
                continue
            if ov.op == "delete":
                deleted_hids.add(ov.hammer_id)
                moved_by_hid.pop(ov.hammer_id, None)
                kvs_by_hid.pop(ov.hammer_id, None)
            elif ov.op == "move":
                deleted_hids.discard(ov.hammer_id)
                prev_o, prev_a = moved_by_hid.get(ov.hammer_id, (None, None))
                moved_by_hid[ov.hammer_id] = (
                    ov.origin if ov.origin is not None else prev_o,
                    ov.angles if ov.angles is not None else prev_a,
                )
            elif ov.op == "set_kv":
                deleted_hids.discard(ov.hammer_id)
                d = kvs_by_hid.setdefault(ov.hammer_id, {})
                d.update(ov.values)

        hidden_base_ids: set[str] = set()
        overlay_objs: list[SceneObject] = []

        for hid in deleted_hids:
            hidden_base_ids.add(self._base_by_hammer_id[hid].object_id)

        io_by_hid: dict[int, list] = {}
        for iov in doc.entity_io_overrides:
            if iov.hammer_id in self._base_by_hammer_id and iov.hammer_id not in deleted_hids:
                io_by_hid.setdefault(iov.hammer_id, []).append(iov)
        patched_hids = set(moved_by_hid.keys()) | set(kvs_by_hid.keys()) | set(io_by_hid.keys())
        for hid in sorted(patched_hids):
            base_obj = self._base_by_hammer_id[hid]
            hidden_base_ids.add(base_obj.object_id)
            mo, ma = moved_by_hid.get(hid, (None, None))
            kv_patch = kvs_by_hid.get(hid)
            new_kv_map = dict(base_obj.kv)
            new_model = base_obj.model
            if kv_patch:
                new_kv_map.update(kv_patch)
                for k, v in kv_patch.items():
                    if k.lower() == "model":
                        new_model = v or None
            io_ops = io_by_hid.get(hid)
            new_conns = apply_entity_io_overrides(base_obj.connections, io_ops) if io_ops else base_obj.connections
            overlay_objs.append(
                replace(
                    base_obj, origin=mo if mo is not None else base_obj.origin,
                    angles=ma if ma is not None else base_obj.angles, model=new_model,
                    origin_layer="override", kv=tuple(new_kv_map.items()), connections=new_conns,
                )
            )

        for added in doc.added_entities:
            overlay_objs.append(_added_entity_to_scene_object(added))

        # Evaluate procedural zones using per-zone cache (untouched zones cost 0 ms on prop edits!)
        active_zones = set(doc.procedural_zones)
        for stale in list(self._zone_cache.keys()):
            if stale not in active_zones:
                del self._zone_cache[stale]

        # Build a temporary store containing base + manual edits/adds for zone collision avoidance
        base_plus_manual = self._objects.with_overlay(tuple(overlay_objs), frozenset(hidden_base_ids))
        water_vols = tuple(v for v in self._base.inspection_volumes if v.category == "water")
        proc_all: list[SceneObject] = []
        for zone in doc.procedural_zones:
            cached = self._zone_cache.get(zone)
            if cached is None:
                cached = evaluate_procedural_zone(
                    zone,
                    self._surface,
                    base_plus_manual,
                    model_resolver=self._zone_model_resolver,
                    water_volumes=water_vols,
                )
                self._zone_cache[zone] = cached
            proc_all.extend(cached)

        self._procedural_objects = tuple(proc_all)
        overlay_objs.extend(proc_all)
        self._objects = self._objects.with_overlay(tuple(overlay_objs), frozenset(hidden_base_ids))

    # ------------------------------------------------------------------ High-level Wave-2 mutations

    def replace_overlay(self, doc: VmfOverlayDocument, *, reset_history: bool = True) -> OverlayReconciliation:
        """Load or replace the active overlay document (e.g. from ``*.mapire.json``)."""
        if reset_history:
            self._history = OverlayHistory(doc)
        else:
            self._history.push(doc)
        self._zone_cache.clear()
        self._compile_overlay(self._history.current)
        return self._reconciliation

    def apply_overlay(self, doc: VmfOverlayDocument, *, record_history: bool = True) -> None:
        """Apply a new immutable overlay snapshot without rebuilding base geometry or base spatial index."""
        doc = sync_entity_fingerprints_for_overlay(doc, self._base_by_hammer_id)
        if record_history:
            self._history.push(doc)
        else:
            # In-place update of current snapshot (useful for live preview during mouse drag)
            self._history._stack[self._history._index] = doc
        self._compile_overlay(doc)

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True,
    ) -> SceneObject | None:
        """Move and/or rotate an existing base entity or overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone":
            return None

        target_origin = origin if origin is not None else cur.origin
        target_angles = angles if angles is not None else cur.angles
        if ground_snap and origin is not None:
            hit = self._surface.sample_ground(target_origin[0], target_origin[1], ref_z=cur.origin[2])
            if hit is not None:
                # Preserve the object's original vertical offset above its surface if known,
                # and enforce Empires Command Vehicle minimum clearance (e.g. NF CV +90 HU).
                min_clearance = commander_ground_clearance_hu(cur.classname)
                base_z_off = min_clearance
                max_preserve = 192.0 if min_clearance > 0.0 else 128.0
                if cur.hammer_id is not None:
                    base_obj = self._base_by_hammer_id.get(cur.hammer_id)
                    if base_obj is not None:
                        base_hit = self._surface.sample_ground(
                            base_obj.origin[0], base_obj.origin[1], ref_z=base_obj.origin[2]
                        )
                        if base_hit is not None:
                            delta = base_obj.origin[2] - base_hit.z
                            if -128.0 <= delta <= max_preserve:
                                base_z_off = max(delta, min_clearance) if min_clearance > 0.0 else delta
                target_origin = (target_origin[0], target_origin[1], float(hit.z + base_z_off))

        doc = self.overlay
        if cur.hammer_id is not None:
            nxt = doc.with_entity_move(cur.hammer_id, origin=target_origin, angles=target_angles)
        else:
            existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
            if existing is None:
                return None
            nxt = doc.with_added_entity(
                replace(existing, origin=target_origin, angles=target_angles)
            )
        self.apply_overlay(nxt, record_history=record_history)
        return self._objects.get(object_id)

    def set_object_kv(
        self,
        object_id: str,
        values: dict[str, str],
        *,
        record_history: bool = True,
    ) -> SceneObject | None:
        """Edit keyvalues on a base entity or overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone" or not values:
            return None
        doc = self.overlay
        if cur.hammer_id is not None:
            nxt = doc.with_entity_set_kv(cur.hammer_id, values)
        else:
            existing = next((e for e in doc.added_entities if e.entity_id == object_id), None)
            if existing is None:
                return None
            merged = existing.keyvalues_dict()
            new_model = existing.model
            for k, v in values.items():
                if str(k).lower() == "model":
                    new_model = str(v)
                else:
                    merged[str(k)] = str(v)
            nxt = doc.with_added_entity(
                replace(existing, model=new_model, keyvalues=tuple(sorted(merged.items())))
            )
        self.apply_overlay(nxt, record_history=record_history)
        return self._objects.get(object_id)

    def delete_object(self, object_id: str, *, record_history: bool = True) -> bool:
        """Delete a base entity (non-destructively via override) or remove an overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone":
            return False
        doc = self.overlay
        if cur.hammer_id is not None:
            nxt = doc.with_entity_delete(cur.hammer_id)
        else:
            nxt = doc.without_added_entity(object_id)
        self.apply_overlay(nxt, record_history=record_history)
        return True

    def restore_base_object(self, hammer_id: int) -> bool:
        """Revert all overlay overrides on ``hammer_id``."""
        if hammer_id not in self._base_by_hammer_id:
            return False
        nxt = self.overlay.without_entity_overrides(hammer_id)
        if nxt == self.overlay:
            return False
        self.apply_overlay(nxt, record_history=True)
        return True

    def add_entity(
        self,
        classname: str,
        origin: tuple[float, float, float],
        *,
        angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
        model: str = "",
        keyvalues: tuple[tuple[str, str], ...] = (),
        kind: str = "prop",
        ground_snap: bool = True,
        z_offset_hu: float = 0.0,
    ) -> SceneObject:
        """Create a new entity in the overlay layer, optionally ground-snapped on the 3D mesh."""
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        if ground_snap:
            hit = self._surface.sample_ground(ox, oy, ref_z=oz if oz != 0.0 else None)
            if hit is not None:
                oz = float(hit.z + z_offset_hu)
        doc = self.overlay
        eid = doc.next_added_entity_id()
        ent = AddedEntity(
            entity_id=eid,
            classname=classname,
            origin=(ox, oy, oz),
            angles=(float(angles[0]), float(angles[1]), float(angles[2])),
            model=model,
            keyvalues=tuple(keyvalues),
            kind=kind,
        )
        self.apply_overlay(doc.with_added_entity(ent), record_history=True)
        obj = self._objects.get(eid)
        assert obj is not None
        return obj

    def upsert_procedural_zone(self, zone: ProceduralZone) -> tuple[SceneObject, ...]:
        """Add or update a procedural polygon zone and immediately evaluate it on the 3D mesh."""
        nxt = self.overlay.with_procedural_zone(zone)
        self.apply_overlay(nxt, record_history=True)
        return self._zone_cache.get(zone, ())

    def delete_procedural_zone(self, zone_id: str) -> bool:
        nxt = self.overlay.without_procedural_zone(zone_id)
        if nxt == self.overlay:
            return False
        self.apply_overlay(nxt, record_history=True)
        return True

    # ------------------------------------------------------------------ Wave-3 Displacement & Gameplay Tools

    def preview_displacement_brush(
        self,
        mode: str,
        x: float,
        y: float,
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
    ) -> bool:
        """Fast in-place displacement brush dab for 60 FPS live 3D sculpting (does not push undo)."""
        if not self._disp_engine.has_displacements:
            return False
        changed = self._disp_engine.apply_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        )
        if changed:
            self._live_disp_revision += 1
        return changed

    def commit_displacement_preview(self, *, reground_objects: bool = True) -> bool:
        """Commit live displacement edits (+ optional auto-reground) in one atomic Undo step."""
        from .vmf_reground import commit_displacement_preview_with_reground

        committed, _res = commit_displacement_preview_with_reground(self, reground_objects=reground_objects)
        return committed

    def cancel_displacement_preview(self) -> None:
        """Discard uncommitted live displacement drag dabs and restore last committed deltas."""
        self._disp_engine.load_overlay_deltas(self._applied_disp_deltas)
        self._live_disp_revision += 1

    def apply_displacement_stroke(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
        reground_objects: bool = True,
    ) -> bool:
        """Apply a full displacement sculpt/alpha/ramp/cliff/roughen stroke as one atomic Undo step."""
        if not self._disp_engine.has_displacements or not points:
            return False
        if not self._disp_engine.apply_stroke_points(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        ):
            return False
        return self.commit_displacement_preview(reground_objects=reground_objects)

    def clear_displacement_deltas(self) -> bool:
        """Revert all non-destructive displacement sculpt/alpha deltas back to base VMF."""
        if not self.overlay.displacement_deltas:
            return False
        self.apply_overlay(self.overlay.with_displacement_deltas(()), record_history=True)
        return True

    def apply_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        """Compute displacement blend alpha from slope/altitude and commit as one atomic Undo step."""
        if not self._disp_engine.has_displacements:
            return 0
        updated = self._disp_engine.apply_auto_slope_alpha(
            slope_start_deg=slope_start_deg,
            slope_full_deg=slope_full_deg,
            min_z_hu=min_z_hu,
            max_z_hu=max_z_hu,
            invert=invert,
        )
        if updated > 0:
            self.commit_displacement_preview()
        return updated

    def add_overlay_route(
        self,
        points: tuple[tuple[float, float], ...],
        *,
        width_hu: float = 512.0,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
        overlay_material: str = "",
    ) -> VmfOverlayRoute:
        """Record a non-destructive route polyline (optionally painting blend alpha) as one Undo step."""
        doc = self.overlay
        route = VmfOverlayRoute(
            route_id=doc.next_route_id(),
            points=points,
            width_hu=float(width_hu),
            add_decal=bool(add_decal),
            paint_blend_alpha=bool(paint_blend_alpha),
            overlay_material=str(overlay_material or ""),
        )
        new_doc = doc.with_route(route)
        if paint_blend_alpha and self._disp_engine.has_displacements:
            changed = self._disp_engine.apply_stroke_points(
                "alpha_raise",
                route.points,
                radius_hu=max(96.0, float(width_hu) * 0.5),
                strength=80.0,
            )
            if changed:
                deltas = self._disp_engine.to_overlay_deltas()
                new_doc = new_doc.with_displacement_deltas(deltas)
        self.apply_overlay(new_doc, record_history=True)
        return route

    def place_faction_commander(self, faction: str, x: float, y: float, *, z: float | None = None) -> SceneObject:
        """Move existing BE/NF commander or create one with safe Empires ground clearance."""
        fac = faction.strip().upper()
        if fac not in ("BE", "NF"):
            raise ValueError(f"Unsupported faction {faction!r}; expected 'BE' or 'NF'")
        classname = "emp_imp_commander" if fac == "BE" else "emp_nf_commander"
        model = (
            "models/imperial/vehicles/ground/command/imp_command.mdl"
            if fac == "BE"
            else "models/nf/vehicles/ground/command/nf_command.mdl"
        )
        existing = next(
            (o for o in self._objects.active_objects(kind="commander") if o.classname.lower() == classname),
            None,
        )
        lift_hu = commander_ground_clearance_hu(classname)
        if z is not None:
            ground_z = float(z)
        else:
            hit = self._surface.sample_ground(
                x,
                y,
                ref_z=existing.origin[2] if existing is not None else None,
            )
            ground_z = float(hit.z) if hit is not None else 0.0
        target_z = ground_z + lift_hu
        if existing is not None:
            moved = self.move_object(existing.object_id, origin=(float(x), float(y), target_z), ground_snap=False, record_history=True)
            if moved is not None:
                return moved
        return self.add_entity(
            classname, (float(x), float(y), target_z), angles=(0.0, 0.0 if fac == "BE" else 180.0, 0.0),
            model=model, keyvalues=(("spawnflags", "0"),), kind="commander", ground_snap=False,
        )

    def add_resource_node(
        self, x: float, y: float, *, z: float | None = None, rate_per_second: float = 2.0,
        prop_model: str = "models/props_wasteland/rockcliff01b.mdl",
    ) -> tuple[SceneObject, SceneObject]:
        """Add a linked ``emp_resource_point`` + ``emp_resource_point_prop`` pair as one Undo step."""
        target_z = float(z) if z is not None else 0.0
        if z is None:
            hit = self._surface.sample_ground(x, y)
            if hit is not None:
                target_z = float(hit.z)
        doc = self.overlay
        pt_id = doc.next_added_entity_id()
        targetname, prop_targetname = f"mapire_res_{pt_id}", f"mapire_res_{pt_id}_prop"
        pt_ent = AddedEntity(
            entity_id=pt_id, classname="emp_resource_point", origin=(float(x), float(y), target_z),
            angles=(0.0, 0.0, 0.0), model="", kind="resource",
            keyvalues=(("Enabled", "1"), ("ResourcesSecond", f"{float(rate_per_second):g}"), ("spawnflags", "0"), ("targetname", targetname)),
            connections=(("OnDisable", f"{prop_targetname},InputDisable,,0,-1"), ("OnEnable", f"{prop_targetname},InputEnable,,0,-1")),
        )
        doc2 = doc.with_added_entity(pt_ent)
        prop_id = doc2.next_added_entity_id()
        prop_ent = AddedEntity(
            entity_id=prop_id, classname="emp_resource_point_prop", origin=(float(x), float(y), target_z),
            angles=(0.0, 0.0, 0.0), model=prop_model,
            keyvalues=(
                ("Enabled", "1"),
                ("disableshadows", "1"),
                ("fademindist", "-1"),
                ("skin", "0"),
                ("spawnflags", "0"),
                ("targetname", prop_targetname),
            ),
            kind="resource_prop",
        )
        doc3 = doc2.with_added_entity(prop_ent)
        self.apply_overlay(doc3, record_history=True)
        pt_obj = self._objects.get(pt_id)
        prop_obj = self._objects.get(prop_id)
        assert pt_obj is not None and prop_obj is not None
        return pt_obj, prop_obj

    def add_block_volume_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        ref_z: float | None = None,
        full_height: bool = False,
        material: str = CLIP_MATERIAL_ALL,
        height_hu: float | None = None,
        label: str | None = None,
        zone_kind: MapZoneKind | str | None = None,
        team: str = "ALL",
        damage: int = DEFAULT_HURT_DAMAGE,
        nav_tags: str = "",
        points_xy: Sequence[tuple[float, float]] = (),
    ) -> VmfBlockVolume:
        """Add one non-destructive zone volume (clip, Empires rule, or bot nav) in 1 Undo step.

        - ``full_height=False`` (default, *Surface → Sky*): starts ``16 HU`` below the clicked/sampled
          roof or floor surface up to the map ceiling (or entity headroom) so blocking a roof leaves
          interiors beneath walkable.
        - ``full_height=True`` (*Full Height*): seals from the map floor to the map ceiling.
        """

        lim = SOURCE_SAFE_COORD_LIMIT_HU
        pts_tuple = (
            tuple(
                (
                    max(-lim, min(lim, round(float(p[0])))),
                    max(-lim, min(lim, round(float(p[1])))),
                )
                for p in points_xy
            )
            if len(points_xy) >= 3
            else ()
        )
        if pts_tuple:
            xs_p = [p[0] for p in pts_tuple]
            ys_p = [p[1] for p in pts_tuple]
            lo_x, hi_x = min(xs_p), max(xs_p)
            lo_y, hi_y = min(ys_p), max(ys_p)
        else:
            lo_x, hi_x = min(float(x0), float(x1)), max(float(x0), float(x1))
            lo_y, hi_y = min(float(y0), float(y1)), max(float(y0), float(y1))
        if (hi_x - lo_x) < CLIP_MIN_XY_SPAN_HU:
            cx = 0.5 * (lo_x + hi_x)
            lo_x, hi_x = cx - CLIP_MIN_XY_SPAN_HU * 0.5, cx + CLIP_MIN_XY_SPAN_HU * 0.5
        if (hi_y - lo_y) < CLIP_MIN_XY_SPAN_HU:
            cy = 0.5 * (lo_y + hi_y)
            lo_y, hi_y = cy - CLIP_MIN_XY_SPAN_HU * 0.5, cy + CLIP_MIN_XY_SPAN_HU * 0.5
        lo_x, hi_x = clamp_source_span(lo_x, hi_x, limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)
        lo_y, hi_y = clamp_source_span(lo_y, hi_y, limit=lim, min_span=CLIP_MIN_XY_SPAN_HU)

        resolved_kind = parse_map_zone_kind(zone_kind, fallback_material=material) if zone_kind is not None else None
        spec = map_zone_spec(resolved_kind) if resolved_kind is not None else None
        eff_material = spec.brush_material if spec is not None else normalize_clip_material(material)
        norm_team = normalize_zone_team(team)
        tag = zone_display_tag(resolved_kind, norm_team, damage) if resolved_kind is not None else None

        b = self._surface.bounds
        if full_height:
            min_z = round(float(b.min_z) - CLIP_FLOOR_EMBED_HU)
            max_z = round(max(float(b.max_z) + 256.0, min_z + CLIP_DEFAULT_HEADROOM_HU))
            default_label = f"{tag} (Full)" if tag else "Block Zone (Full)"
        else:
            sampled_zs: list[float] = []
            if ref_z is not None:
                sampled_zs.append(float(ref_z))
            else:
                cx, cy = 0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)
                for sx, sy in (
                    (cx, cy),
                    (lo_x + (hi_x - lo_x) * 0.25, lo_y + (hi_y - lo_y) * 0.25),
                    (lo_x + (hi_x - lo_x) * 0.75, lo_y + (hi_y - lo_y) * 0.25),
                    (lo_x + (hi_x - lo_x) * 0.25, lo_y + (hi_y - lo_y) * 0.75),
                    (lo_x + (hi_x - lo_x) * 0.75, lo_y + (hi_y - lo_y) * 0.75),
                ):
                    hit = self._surface.sample_ground(sx, sy)
                    if hit is not None:
                        sampled_zs.append(float(hit.z))
            if sampled_zs:
                med_z = float(np.median(sampled_zs))
                near_surface = [z for z in sampled_zs if z >= med_z - 96.0]
                base_z = min(near_surface) if near_surface else med_z
            else:
                base_z = float(b.min_z)
            min_z = round(base_z - CLIP_ROOF_EMBED_HU)
            if height_hu is not None and float(height_hu) >= CLIP_MIN_Z_SPAN_HU:
                max_z = round(base_z + float(height_hu))
            elif spec is not None and not spec.is_world_clip:
                max_z = round(base_z + float(spec.default_headroom_hu))
            else:
                max_z = round(max(float(b.max_z) + 256.0, base_z + CLIP_DEFAULT_HEADROOM_HU))
            default_label = tag or "Block Zone (Roof/Surface)"

        min_z, max_z = clamp_source_span(min_z, max_z, limit=lim, min_span=CLIP_MIN_Z_SPAN_HU)

        doc = self.overlay
        used = {v.volume_id for v in doc.block_volumes()}
        idx = 1
        while f"block_{idx:03d}" in used:
            idx += 1
        vol = VmfBlockVolume(
            volume_id=f"block_{idx:03d}",
            bounds_min=(round(lo_x), round(lo_y), float(min_z)),
            bounds_max=(round(hi_x), round(hi_y), float(max_z)),
            material=eff_material,
            label=label or default_label,
            zone_kind=resolved_kind.value if resolved_kind is not None else None,
            team=norm_team,
            damage=int(damage),
            nav_tags=str(nav_tags or ""),
            points_xy=pts_tuple,
        )
        self.apply_overlay(doc.with_block_volumes((vol,)), record_history=True)
        return vol

    def add_block_volume_polygon(
        self, points_xy: Sequence[tuple[float, float]], *, ref_z: float | None = None, full_height: bool = False,
        material: str = CLIP_MATERIAL_ALL, height_hu: float | None = None, label: str | None = None,
        zone_kind: MapZoneKind | str | None = None, team: str = "ALL", damage: int = DEFAULT_HURT_DAMAGE, nav_tags: str = "",
    ) -> VmfBlockVolume:
        """Add one polygon-footprint non-destructive zone volume to the VMF overlay (1 Undo step)."""
        if len(points_xy) < 3:
            raise ValueError("Polygon zone requires at least 3 vertices")
        xs, ys = [float(p[0]) for p in points_xy], [float(p[1]) for p in points_xy]
        return self.add_block_volume_box(
            min(xs), min(ys), max(xs), max(ys), ref_z=ref_z, full_height=full_height, material=material,
            height_hu=height_hu, label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags, points_xy=points_xy,
        )

    def add_block_volumes(self, specs: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], str, str]]) -> tuple[VmfBlockVolume, ...]:
        """Add one or more non-destructive invisible clip block volumes as a single Undo step."""
        if not specs:
            return ()
        doc = self.overlay
        used, idx, created = {v.volume_id for v in doc.block_volumes()}, 1, []
        for bmin, bmax, material, label in specs:
            while f"block_{idx:03d}" in used:
                idx += 1
            vid = f"block_{idx:03d}"
            used.add(vid)
            created.append(VmfBlockVolume(volume_id=vid, bounds_min=bmin, bounds_max=bmax, material=material or CLIP_MATERIAL_ALL, label=label or "Block Zone"))
        self.apply_overlay(doc.with_block_volumes(created), record_history=True)
        return tuple(created)

    def remove_block_volumes_at(
        self, x: float, y: float, *, radius_hu: float = 0.0, z: float | None = None
    ) -> int:
        """Remove Mapire-created block volumes intersecting ``(x, y)`` (optionally filtered by ``z``)."""
        vols = self.overlay.block_volumes()
        if not vols:
            return 0
        margin = max(0.0, float(radius_hu))
        hits = [
            vol.volume_id
            for vol in vols
            if vol.contains_xy(x, y, margin_hu=margin)
            and (z is None or (vol.bounds_min[2] - 64.0) <= float(z) <= (vol.bounds_max[2] + 64.0))
        ]
        if not hits and z is not None:
            hits = [vol.volume_id for vol in vols if vol.contains_xy(x, y, margin_hu=margin)]
        if not hits:
            return 0
        self.apply_overlay(self.overlay.without_block_volumes(hits), record_history=True)
        return len(hits)

    def clear_block_volumes(self) -> int:
        """Remove all Mapire-created block volumes in one Undo step."""
        count = len(self.overlay.block_volumes())
        if count == 0:
            return 0
        self.apply_overlay(self.overlay.without_all_block_volumes(), record_history=True)
        return count

    def undo(self) -> bool:
        prev = self._history.undo()
        if prev is None:
            return False
        self._compile_overlay(prev)
        return True

    def redo(self) -> bool:
        nxt = self._history.redo()
        if nxt is None:
            return False
        self._compile_overlay(nxt)
        return True


__all__ = [
    "LayeredObjectStore",
    "MeshSurfaceQuery",
    "VMF_WAVE1_CAPABILITIES",
    "VMF_WAVE2_CAPABILITIES",
    "VMF_WAVE3_CAPABILITIES",
    "VMF_WAVE4_CAPABILITIES",
    "VmfBaseSceneData",
    "VmfLoadStats",
    "VmfOverlaySceneBackend",
]
