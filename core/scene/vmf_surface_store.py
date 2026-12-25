"""Read-only base VMF surface query, load stats, and layered spatial object store.

Behavior-neutral structural extraction from ``core/scene/vmf_backend.py`` keeping
both modules well under their line-count ratchets. Pure Core + NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..analysis.terrain_analyzer import _slope_field
from ..terrain.heightfield import HeightField
from .bvh import TriangleBVH
from .interfaces import (
    InspectionVolume,
    SceneAnchors,
    SceneBounds,
    SceneCapabilities,
    SceneObject,
    SceneWarning,
    SurfaceHit,
    TriangleMeshData,
)
from .spatial_index import ObjectSpatialIndex
from .vmf_audit import SkyCameraFogSnapshot
from .vmf_displacements import VmfDisplacementPatch
from .vmf_visgroups import VmfBaseVisgroupIndex
from .vmf_world_brush_thaw import BaseVmfSolidSnapshot

VMF_WAVE1_CAPABILITIES = SceneCapabilities(supports_procedural_generation=False, read_only_base=True)
VMF_WAVE2_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False,
    supports_overlay_zones=True,
    supports_entity_kv_edit=True,
    read_only_base=True,
)
VMF_WAVE3_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False,
    supports_overlay_zones=True,
    supports_displacement_deltas=True,
    supports_entity_kv_edit=True,
    read_only_base=True,
)
VMF_WAVE4_CAPABILITIES = SceneCapabilities(
    supports_procedural_generation=False,
    supports_overlay_zones=True,
    supports_displacement_deltas=True,
    supports_prefabs=True,
    supports_brush_groups=True,
    supports_entity_kv_edit=True,
    read_only_base=True,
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
    sky_camera_fog: SkyCameraFogSnapshot | None = None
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
    solid_side_groups: tuple[tuple[int, tuple[int, ...]], ...] = ()
    base_solids: tuple[BaseVmfSolidSnapshot, ...] = ()


class MeshSurfaceQuery:
    """``SurfaceQuery`` backed by a 3D ``TriangleBVH`` plus derived primary ``HeightField``."""

    def __init__(
        self,
        bvh: TriangleBVH,
        bounds: SceneBounds,
        primary_heightfield: HeightField,
        *,
        revision: int = 1,
        display_mesh: TriangleMeshData | None = None,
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
            self._bvh,
            self._bounds,
            self._primary_heightfield,
            revision=self._revision,
            display_mesh=display_mesh,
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
        *,
        max_z: float | None = None,
        skip_source_ids: frozenset[int] | None = None,
        allow_source_ids: frozenset[int] | None = None,
    ) -> SurfaceHit | None:
        return self._bvh.raycast(
            origin,
            direction,
            max_dist,
            max_z=max_z,
            skip_source_ids=skip_source_ids,
            allow_source_ids=allow_source_ids,
        )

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
        self._active_objects_cache: tuple[SceneObject, ...] | None = None
        self._active_by_kind_cache: dict[str, tuple[SceneObject, ...]] = {}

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
        nxt._active_objects_cache = None
        nxt._active_by_kind_cache = {}
        return nxt

    def base_objects(self) -> tuple[SceneObject, ...]:
        return self._base_index.objects

    def overlay_objects(self) -> tuple[SceneObject, ...]:
        return self._overlay_objects

    def hidden_base_ids(self) -> frozenset[str]:
        return self._hidden_base_ids

    def active_objects(self, *, kind: str | None = None) -> tuple[SceneObject, ...]:
        if kind is None:
            cached = self._active_objects_cache
            if cached is None:
                hidden = self._hidden_base_ids
                if not hidden:
                    cached = self._base_index.objects + self._overlay_objects
                else:
                    cached = (
                        tuple(o for o in self._base_index.objects if o.object_id not in hidden)
                        + self._overlay_objects
                    )
                self._active_objects_cache = cached
            return cached
        cached_kind = self._active_by_kind_cache.get(kind)
        if cached_kind is None:
            cached_kind = tuple(o for o in self.active_objects() if o.kind == kind)
            self._active_by_kind_cache[kind] = cached_kind
        return cached_kind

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


__all__ = [
    "LayeredObjectStore",
    "MeshSurfaceQuery",
    "VMF_WAVE1_CAPABILITIES",
    "VMF_WAVE2_CAPABILITIES",
    "VMF_WAVE3_CAPABILITIES",
    "VMF_WAVE4_CAPABILITIES",
    "VmfBaseSceneData",
    "VmfLoadStats",
]
