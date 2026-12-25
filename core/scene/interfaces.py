"""Shared scene backend protocols and immutable value objects (D-160).

UI, viewports, analysis tools, and prop tools program against these protocols
rather than branching on procedural vs. VMF-overlay mode.  This module stays
strictly free of Qt, ``srctools``, Steam/Empires paths, and VMF syntax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ..terrain.heightfield import HeightField

SurfaceKind = Literal["displacement", "world_brush", "detail_brush", "water"]
OriginLayer = Literal["base", "override", "added", "procedural_zone"]
InspectionCategory = Literal[
    "clip",
    "playerclip",
    "blockbullets",
    "trigger",
    "comm_restrict",
    "eng_restrict",
    "func_instance",
    "areaportal",
    "occluder",
    "hint",
    "water",
    "skybox",
]
WarningSeverity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class SceneBounds:
    """Axis-aligned 3D world bounds of the playable scene in Hammer units."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float

    def __post_init__(self) -> None:
        for name in ("min_x", "max_x", "min_y", "max_y", "min_z", "max_z"):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"SceneBounds.{name} must be finite")
            object.__setattr__(self, name, val)
        if self.max_x < self.min_x or self.max_y < self.min_y or self.max_z < self.min_z:
            raise ValueError("SceneBounds max must be >= min on all axes")

    @property
    def width_hu(self) -> float:
        return max(1.0, self.max_x - self.min_x)

    @property
    def height_hu(self) -> float:
        return max(1.0, self.max_y - self.min_y)

    @property
    def depth_hu(self) -> float:
        return max(0.0, self.max_z - self.min_z)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.min_x + self.max_x)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.min_y + self.max_y)

    @property
    def center_z(self) -> float:
        return 0.5 * (self.min_z + self.max_z)

    def contains_xy(self, x: float, y: float, *, eps: float = 1e-6) -> bool:
        return (self.min_x - eps <= x <= self.max_x + eps) and (self.min_y - eps <= y <= self.max_y + eps)


@dataclass(frozen=True)
class SceneCapabilities:
    """Declarative capability flags that gate UI actions without mode checks."""

    supports_procedural_generation: bool
    supports_overlay_zones: bool = False
    supports_displacement_deltas: bool = False
    supports_prefabs: bool = False
    supports_brush_groups: bool = False
    supports_entity_kv_edit: bool = False
    read_only_base: bool = False


@dataclass(frozen=True)
class SurfaceHit:
    """Single 3D surface intersection or vertical ground sample."""

    x: float
    y: float
    z: float
    normal: tuple[float, float, float]
    slope_degrees: float
    surface_kind: SurfaceKind
    source_id: int | None = None
    distance_hu: float = 0.0

    @staticmethod
    def normalize_side_id(source_id: int | None) -> int | None:
        """Return a valid non-negative VMF ``side_id`` as ``int``, or ``None`` if absent/negative."""
        if source_id is None or isinstance(source_id, bool):
            return None
        sid = int(source_id)
        return sid if sid >= 0 else None

    @property
    def valid_side_id(self) -> int | None:
        """Return a valid non-negative VMF ``side_id`` for this hit, or ``None``."""
        return self.normalize_side_id(self.source_id)

    @classmethod
    def resolve_valid_side_id(cls, hit: SurfaceHit | Any | None) -> int | None:
        """Safely extract a valid non-negative VMF ``side_id`` from a hit (or ``None``)."""
        if hit is None:
            return None
        if isinstance(hit, cls):
            return hit.valid_side_id
        return cls.normalize_side_id(getattr(hit, "source_id", None))


@dataclass(frozen=True)
class SceneObject:
    """Unified representation of any prop, Empires entity, volume, or zone."""

    object_id: str
    kind: str  # "prop", "commander", "spawn", "resource", "cap_point", "building", "overview", "entity", ...
    classname: str
    origin: tuple[float, float, float]
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_min: tuple[float, float, float] | None = None
    bounds_max: tuple[float, float, float] | None = None
    bounds_is_fallback: bool = False
    origin_layer: OriginLayer = "base"
    faction: str | None = None  # "BE", "NF", or None
    model: str | None = None
    kv: tuple[tuple[str, str], ...] = ()
    connections: tuple[tuple[str, str], ...] = ()
    locked: bool = False
    hammer_id: int | None = None
    label: str = ""
    scale: float = 1.0

    @property
    def footprint_radius_hu(self) -> float:
        """Horizontal half-extent derived from model/solid bounds or safe default."""
        if self.bounds_min is not None and self.bounds_max is not None:
            rx = 0.5 * max(0.0, self.bounds_max[0] - self.bounds_min[0])
            ry = 0.5 * max(0.0, self.bounds_max[1] - self.bounds_min[1])
            return max(8.0, math.hypot(rx, ry))
        return 32.0 * max(0.25, float(self.scale))


@dataclass(frozen=True)
class SceneAnchor:
    """Gameplay anchor (base/commander, resource, capture point, build plot)."""

    anchor_id: str
    kind: Literal["base", "resource", "cap_point", "build_plot"]
    x: float
    y: float
    z: float
    faction: str | None = None
    radius_hu: float = 0.0


@dataclass(frozen=True)
class RestrictionZone2D:
    """Axis-aligned 2D restriction footprint (e.g. ``emp_comm_restrict`` brush AABB)."""

    zone_id: str
    kind: Literal["comm_restrict", "eng_restrict"]
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float


@dataclass(frozen=True)
class SceneAnchors:
    """Gameplay anchors and restrictions extracted for scene-level analysis."""

    bases: tuple[SceneAnchor, ...] = ()
    resources: tuple[SceneAnchor, ...] = ()
    cap_points: tuple[SceneAnchor, ...] = ()
    build_plots: tuple[SceneAnchor, ...] = ()
    routes: tuple[tuple[str, str, tuple[tuple[float, float], ...]], ...] = ()  # (route_id, route_type, xy_points)
    comm_restrictions: tuple[RestrictionZone2D, ...] = ()


@dataclass(frozen=True)
class InspectionVolume:
    """Non-floor volume or special entity exposed as a toggleable inspection layer."""

    volume_id: str
    category: InspectionCategory
    classname: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    label: str = ""
    hammer_id: int | None = None
    # Optional triangle vertices (M, 3, 3) float32 for accurate 3D/2D footprint display
    triangles: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class SceneWarning:
    """Non-fatal diagnostic emitted while loading, classifying, or validating a scene."""

    code: str
    message: str
    severity: WarningSeverity = "warning"
    source_id: int | None = None
    detail: str = ""


@dataclass(frozen=True, eq=False)
class TriangleMeshData:
    """Immutable indexed 3D triangle mesh for BVH raycasting and GPU upload.

    ``vertices`` is float32 ``(N, 3)``, ``indices`` is int32 ``(M, 3)``.
    ``surface_kinds`` encodes ``0=displacement, 1=world_brush, 2=detail_brush, 3=water``.
    ``colors`` is optional float32 ``(N, 3)`` or ``(M, 3)`` display tint.
    """

    vertices: np.ndarray  # float32 (N, 3)
    indices: np.ndarray  # int32 (M, 3)
    surface_kinds: np.ndarray  # uint8 (M,)
    source_ids: np.ndarray  # int32 (M,)
    face_colors: np.ndarray | None = None  # float32 (M, 3), 0..1 optional tint
    vertex_normals: np.ndarray | None = None  # float32 (N, 3) smooth/face normals
    vertex_uvs: np.ndarray | None = None  # float32 (N, 2) Source texel UVs
    vertex_alphas: np.ndarray | None = None  # float32 (N,) 0..1 WorldVertexTransition blend weight
    material_ids: np.ndarray | None = None  # int32 (M,) index into material_names
    material_names: tuple[str, ...] = ()

    KIND_DISPLACEMENT: int = 0
    KIND_WORLD_BRUSH: int = 1
    KIND_DETAIL_BRUSH: int = 2
    KIND_WATER: int = 3

    def __post_init__(self) -> None:
        verts = np.ascontiguousarray(self.vertices, dtype=np.float32)
        inds = np.ascontiguousarray(self.indices, dtype=np.int32)
        kinds = np.ascontiguousarray(self.surface_kinds, dtype=np.uint8)
        sids = np.ascontiguousarray(self.source_ids, dtype=np.int32)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("vertices must have shape (N, 3)")
        if inds.ndim != 2 or inds.shape[1] != 3:
            raise ValueError("indices must have shape (M, 3)")
        if kinds.shape != (inds.shape[0],) or sids.shape != (inds.shape[0],):
            raise ValueError("surface_kinds and source_ids must match triangle count M")
        verts.setflags(write=False)
        inds.setflags(write=False)
        kinds.setflags(write=False)
        sids.setflags(write=False)
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "indices", inds)
        object.__setattr__(self, "surface_kinds", kinds)
        object.__setattr__(self, "source_ids", sids)
        if self.face_colors is not None:
            fc = np.ascontiguousarray(self.face_colors, dtype=np.float32)
            fc.setflags(write=False)
            object.__setattr__(self, "face_colors", fc)
        if self.vertex_normals is not None:
            vn = np.ascontiguousarray(self.vertex_normals, dtype=np.float32)
            vn.setflags(write=False)
            object.__setattr__(self, "vertex_normals", vn)
        if self.vertex_uvs is not None:
            uv = np.ascontiguousarray(self.vertex_uvs, dtype=np.float32)
            uv.setflags(write=False)
            object.__setattr__(self, "vertex_uvs", uv)
        if self.vertex_alphas is not None:
            va = np.ascontiguousarray(self.vertex_alphas, dtype=np.float32)
            va.setflags(write=False)
            object.__setattr__(self, "vertex_alphas", va)
        if self.material_ids is not None:
            mid = np.ascontiguousarray(self.material_ids, dtype=np.int32)
            mid.setflags(write=False)
            object.__setattr__(self, "material_ids", mid)
        object.__setattr__(self, "material_names", tuple(self.material_names))

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])


SURFACE_KIND_NAMES: tuple[SurfaceKind, ...] = (
    "displacement",
    "world_brush",
    "detail_brush",
    "water",
)


@runtime_checkable
class SurfaceQuery(Protocol):
    """Unified 2.5D & 3D surface query interface for analyzers, ground-snap, and viewports."""

    @property
    def bounds(self) -> SceneBounds: ...

    @property
    def primary_heightfield(self) -> HeightField: ...

    @property
    def terrain_revision(self) -> int: ...

    @property
    def triangle_mesh(self) -> TriangleMeshData | None: ...

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None: ...

    def sample_layers_at(self, x: float, y: float) -> tuple[SurfaceHit, ...]: ...

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float,
    ) -> SurfaceHit | None: ...

    def line_of_sight(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
    ) -> SurfaceHit | None: ...

    def walkable_mask(self, max_slope_degrees: float) -> np.ndarray: ...


@runtime_checkable
class ObjectStore(Protocol):
    """Separates immutable base cache from dirty overlay edits."""

    @property
    def base_revision(self) -> int: ...

    @property
    def overlay_revision(self) -> int: ...

    def base_objects(self) -> tuple[SceneObject, ...]: ...

    def overlay_objects(self) -> tuple[SceneObject, ...]: ...

    def hidden_base_ids(self) -> frozenset[str]: ...

    def active_objects(self, *, kind: str | None = None) -> tuple[SceneObject, ...]: ...

    def query_radius(
        self,
        x: float,
        y: float,
        radius_hu: float,
        *,
        kind: str | None = None,
    ) -> tuple[SceneObject, ...]: ...

    def get(self, object_id: str) -> SceneObject | None: ...


@runtime_checkable
class SceneBackend(Protocol):
    """Common scene backend contract shared by procedural and VMF-overlay modes."""

    @property
    def scene_name(self) -> str: ...

    @property
    def capabilities(self) -> SceneCapabilities: ...

    @property
    def surface(self) -> SurfaceQuery: ...

    @property
    def objects(self) -> ObjectStore: ...

    def analysis_anchors(self) -> SceneAnchors: ...

    def inspection_volumes(self) -> tuple[InspectionVolume, ...]: ...

    def load_warnings(self) -> tuple[SceneWarning, ...]: ...


@dataclass(frozen=True)
class PlaceableCatalogEntry:
    """One verified placeable prop or gameplay entity available in the VMF overlay picker."""

    entry_id: str
    label: str
    category: str
    classname: str
    kind: str
    model: str = ""
    z_offset_hu: float = 0.0
    footprint_radius_hu: float = 64.0
    default_keyvalues: tuple[tuple[str, str], ...] = ()


__all__ = [
    "InspectionCategory",
    "InspectionVolume",
    "ObjectStore",
    "OriginLayer",
    "PlaceableCatalogEntry",
    "RestrictionZone2D",
    "SURFACE_KIND_NAMES",
    "SceneAnchor",
    "SceneAnchors",
    "SceneBackend",
    "SceneBounds",
    "SceneCapabilities",
    "SceneObject",
    "SceneWarning",
    "SurfaceHit",
    "SurfaceKind",
    "SurfaceQuery",
    "TriangleMeshData",
    "WarningSeverity",
]
