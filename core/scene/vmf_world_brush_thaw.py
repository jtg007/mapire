"""Pure-core non-destructive Base-VMF Brush Thawing, BVH parity, Sealer Shield & Smart-Rebase (Etappe 3C.2).

Enables converting any read-only base VMF brush (``worldspawn``, ``func_detail``, or
other SolidClass) into a live, editable overlay :class:`ConvexBrush` (and optional
:class:`BrushEntityRecord`) while preserving the original ``.vmf`` untouched:

- Stores ``replaced_world_solid_ids`` and compact :class:`ReplacedSolidFingerprint`
  records in ``*.mapire.json`` (omitted when empty for 100% legacy digest parity).
- Strictly separates replaced base solids from ``Quick-Hide`` (``Alt+H`` never
  unhides thawed base solids).
- Rebuilds ONLY ``static_bvh`` (and never during 160-FPS Push/Pull) so punched
  doorways/gates are immediately passable to raycasts, F5 playtest, and
  ``mapire_probe_tactics_and_vehicle`` with zero ghost walls.
- Protects ``func_areaportal``/``func_areaportalwindow`` adjacent worldspawn
  sealers (``<= 2.0 HU``) and ``tools/toolsskybox`` hull brushes unless explicitly
  overridden (``allow_sealer_override=True``).
- Re-matches shifted base solid IDs during Hammer++ Smart-Rebase via geometry
  fingerprints.

Pure Python + NumPy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from ..brush_entities import (
    BrushEntityRecord,
    brush_entities_map,
    prune_orphaned_brush_entities,
    tie_brushes_to_entity,
    upsert_brush_entity,
)
from ..convex_brush import ConvexBrush, upsert_convex_brush
from ..convex_brush_uv import BrushFaceSpec, material_basename
from .bvh import TriangleBVH
from .bvh_composite import _slice_mesh_triangles
from .interfaces import InspectionVolume, SurfaceHit, TriangleMeshData
from .vmf_math import aabb_overlaps

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument

AREAPORTAL_SEALER_TOLERANCE_HU: float = 2.0
SKYBOX_TOOL_BASENAMES: frozenset[str] = frozenset(("toolsskybox", "toolsskybox2d", "tools2dskybox"))
AREAPORTAL_CLASSNAMES: frozenset[str] = frozenset(("func_areaportal", "func_areaportalwindow"))

SolidRebaseAction = Literal["rematch", "discard", "keep"]


class WorldBrushThawError(ValueError):
    """Structured error raised when thawing or resetting a base VMF solid fails validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def compute_solid_material_hash(materials: Sequence[str]) -> str:
    """Compute a compact deterministic 12-hex-char hash of a solid's face materials."""
    norm = sorted(str(m or "").strip().replace("\\", "/").lower() for m in materials)
    return hashlib.sha256("\n".join(norm).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class ReplacedSolidFingerprint:
    """Compact geometry/material fingerprint of a thawed base VMF solid for Smart-Rebase."""

    solid_id: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    face_count: int
    mat_hash: str
    owner_classname: str = "worldspawn"

    def __post_init__(self) -> None:
        object.__setattr__(self, "solid_id", int(self.solid_id))
        object.__setattr__(
            self,
            "bounds_min",
            (round(float(self.bounds_min[0]), 3), round(float(self.bounds_min[1]), 3), round(float(self.bounds_min[2]), 3)),
        )
        object.__setattr__(
            self,
            "bounds_max",
            (round(float(self.bounds_max[0]), 3), round(float(self.bounds_max[1]), 3), round(float(self.bounds_max[2]), 3)),
        )
        object.__setattr__(self, "face_count", max(0, int(self.face_count)))
        object.__setattr__(self, "mat_hash", str(self.mat_hash or "").strip().lower())
        object.__setattr__(self, "owner_classname", str(self.owner_classname or "worldspawn").strip().lower())

    @property
    def center_hu(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )

    @property
    def size_hu(self) -> tuple[float, float, float]:
        return (
            max(0.0, self.bounds_max[0] - self.bounds_min[0]),
            max(0.0, self.bounds_max[1] - self.bounds_min[1]),
            max(0.0, self.bounds_max[2] - self.bounds_min[2]),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "solid_id": int(self.solid_id),
            "bounds_min": [round(self.bounds_min[0], 3), round(self.bounds_min[1], 3), round(self.bounds_min[2], 3)],
            "bounds_max": [round(self.bounds_max[0], 3), round(self.bounds_max[1], 3), round(self.bounds_max[2], 3)],
            "face_count": int(self.face_count),
            "mat_hash": self.mat_hash,
        }
        if self.owner_classname and self.owner_classname != "worldspawn":
            out["owner_classname"] = self.owner_classname
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "ReplacedSolidFingerprint | None":
        if not isinstance(data, dict) or "solid_id" not in data:
            return None
        bmin = data.get("bounds_min")
        bmax = data.get("bounds_max")
        if not (isinstance(bmin, (list, tuple)) and len(bmin) == 3 and isinstance(bmax, (list, tuple)) and len(bmax) == 3):
            return None
        try:
            return cls(
                solid_id=int(data["solid_id"]),
                bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
                face_count=int(data.get("face_count", 0)),
                mat_hash=str(data.get("mat_hash") or ""),
                owner_classname=str(data.get("owner_classname") or "worldspawn"),
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class BaseVmfSolidSnapshot:
    """Lossless read-only snapshot of one playable base-VMF solid for instant non-destructive thaw."""

    solid_id: int
    side_ids: tuple[int, ...]
    faces: tuple[BrushFaceSpec, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    owner_classname: str = "worldspawn"
    owner_entity_id: int | None = None
    owner_properties: tuple[tuple[str, str], ...] = ()
    owner_origin_hu: tuple[float, float, float] | None = None
    owner_connections: tuple[tuple[str, str], ...] = ()
    has_displacement: bool = False
    is_skybox_hull: bool = False
    is_areaportal_sealer: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "solid_id", int(self.solid_id))
        object.__setattr__(self, "side_ids", tuple(int(s) for s in self.side_ids))
        object.__setattr__(self, "faces", tuple(self.faces))
        object.__setattr__(
            self,
            "bounds_min",
            (float(self.bounds_min[0]), float(self.bounds_min[1]), float(self.bounds_min[2])),
        )
        object.__setattr__(
            self,
            "bounds_max",
            (float(self.bounds_max[0]), float(self.bounds_max[1]), float(self.bounds_max[2])),
        )
        object.__setattr__(self, "owner_classname", str(self.owner_classname or "worldspawn").strip().lower())
        object.__setattr__(
            self,
            "owner_entity_id",
            int(self.owner_entity_id) if self.owner_entity_id is not None else None,
        )

    @property
    def center_hu(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )

    @property
    def primary_material(self) -> str:
        for face in self.faces:
            base = material_basename(face.material)
            if base not in ("toolsnodraw", "toolsskip"):
                return face.material
        return self.faces[0].material if self.faces else ""

    @property
    def volume_hu3(self) -> float:
        return max(0.0, self.bounds_max[0] - self.bounds_min[0]) * max(
            0.0, self.bounds_max[1] - self.bounds_min[1]
        ) * max(0.0, self.bounds_max[2] - self.bounds_min[2])

    def to_fingerprint(self) -> ReplacedSolidFingerprint:
        return ReplacedSolidFingerprint(
            solid_id=self.solid_id,
            bounds_min=self.bounds_min,
            bounds_max=self.bounds_max,
            face_count=len(self.faces),
            mat_hash=compute_solid_material_hash([f.material for f in self.faces]),
            owner_classname=self.owner_classname,
        )


@dataclass(frozen=True)
class ThawBaseSolidResult:
    """Result of thawing one base VMF solid into the non-destructive overlay layer."""

    doc: "VmfOverlayDocument"
    solid_id: int
    brush: ConvexBrush
    brush_entity_id: str
    owner_classname: str
    sealer_warning_overridden: bool = False


@dataclass(frozen=True)
class ResetThawedSolidResult:
    """Result of resetting a thawed overlay solid (and all split/opening children) back to base VMF."""

    doc: "VmfOverlayDocument"
    solid_id: int
    removed_brush_ids: tuple[str, ...]


@dataclass(frozen=True)
class SolidRebaseCandidate:
    """One ranked candidate base VMF solid proposed to adopt an orphaned replaced solid ID."""

    new_solid_id: int
    owner_classname: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    distance_hu: float
    face_count_match: bool
    mat_hash_match: bool
    confidence: float


@dataclass(frozen=True)
class SolidRebaseOrphanProposal:
    """Smart-Rebase proposal for one orphaned ``replaced_world_solid_ids`` entry."""

    old_solid_id: int
    fingerprint: ReplacedSolidFingerprint | None
    candidates: tuple[SolidRebaseCandidate, ...] = ()
    suggested_solid_id: int | None = None
    default_action: SolidRebaseAction = "discard"


@dataclass(frozen=True)
class ReplacedSolidRebasePlan:
    """Smart-Rebase analysis for thawed base solids whose IDs shifted in an externally edited VMF."""

    search_radius_hu: float
    proposals: tuple[SolidRebaseOrphanProposal, ...] = ()

    @property
    def orphan_count(self) -> int:
        return len(self.proposals)

    @property
    def matched_count(self) -> int:
        return sum(1 for p in self.proposals if p.suggested_solid_id is not None)


@dataclass(frozen=True)
class ReplacedSolidRebaseApplyResult:
    """Summary of applying Smart-Rebase decisions to ``replaced_world_solid_ids``."""

    rematched_count: int
    discarded_count: int
    kept_count: int
    remapped_solid_ids: tuple[tuple[int, int], ...] = ()
    discarded_solid_ids: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# Sealer protection shield (Areaportal <= 2.0 HU & Skybox Hull)
# ---------------------------------------------------------------------------


def check_base_solid_thaw_protection(
    snapshot: BaseVmfSolidSnapshot,
    *,
    base_inspection_volumes: Sequence[InspectionVolume] = (),
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
    overlay: "VmfOverlayDocument | None" = None,
    tolerance_hu: float = AREAPORTAL_SEALER_TOLERANCE_HU,
) -> tuple[str | None, str | None]:
    """Check whether thawing *snapshot* is blocked by the Areaportal or Skybox protection shield.

    Returns ``(error_code, human_message)`` when protected, or ``(None, None)`` when safe.
    """
    if snapshot.owner_classname != "worldspawn":
        return None, None

    tol = max(0.0, float(tolerance_hu))
    # 1) Areaportal adjacency check (base flag, base volumes, base solids, AND overlay brush entities)
    areaportal_adjacent = bool(snapshot.is_areaportal_sealer)
    if not areaportal_adjacent:
        for vol in base_inspection_volumes:
            if vol.category != "areaportal":
                continue
            if vol.volume_id == f"areaportal:{snapshot.solid_id}":
                continue
            if aabb_overlaps(
                snapshot.bounds_min, snapshot.bounds_max, vol.bounds_min, vol.bounds_max, pad=tol, inclusive=True
            ):
                areaportal_adjacent = True
                break
    if not areaportal_adjacent and base_solids:
        for other in base_solids:
            if other.solid_id == snapshot.solid_id:
                continue
            is_ap = other.owner_classname in AREAPORTAL_CLASSNAMES or any(
                material_basename(f.material) == "toolsareaportal" for f in other.faces
            )
            if not is_ap:
                continue
            if aabb_overlaps(
                snapshot.bounds_min, snapshot.bounds_max, other.bounds_min, other.bounds_max, pad=tol, inclusive=True
            ):
                areaportal_adjacent = True
                break
    if not areaportal_adjacent and overlay is not None and overlay.convex_brushes:
        ent_map = brush_entities_map(getattr(overlay, "brush_entities", ()))
        for br in overlay.convex_brushes:
            rec = ent_map.get(br.brush_entity_id) if br.brush_entity_id else None
            is_ap = (rec is not None and rec.classname in AREAPORTAL_CLASSNAMES) or any(
                material_basename(f.material) == "toolsareaportal" for f in br.faces
            )
            if not is_ap:
                continue
            if aabb_overlaps(
                snapshot.bounds_min, snapshot.bounds_max, br.bounds_min, br.bounds_max, pad=tol, inclusive=True
            ):
                areaportal_adjacent = True
                break

    if areaportal_adjacent:
        return (
            "AREAPORTAL_SEALER_PROTECTED",
            f"Base worldspawn solid #{snapshot.solid_id} directly borders a func_areaportal/func_areaportalwindow "
            f"(≤ {tol:g} HU). Thawing or converting it to func_detail can cause a VBSP areaportal leak — "
            "pass allow_sealer_override=True or confirm in the Studio prompt to proceed.",
        )

    # 2) Outer tools/toolsskybox world hull sealer check
    is_sky = bool(snapshot.is_skybox_hull) or any(
        material_basename(f.material) in SKYBOX_TOOL_BASENAMES for f in snapshot.faces
    )
    if is_sky:
        return (
            "SKYBOX_HULL_PROTECTED",
            f"Base worldspawn solid #{snapshot.solid_id} carries a tools/toolsskybox hull face. "
            "Thawing or modifying the outer skybox hull can leak the map to void — "
            "pass allow_sealer_override=True or confirm in the Studio prompt to proceed.",
        )

    return None, None


# ---------------------------------------------------------------------------
# Fast BVH & TriangleMeshData exclusion helpers (zero ghost walls)
# ---------------------------------------------------------------------------


def compute_replaced_side_ids(
    replaced_solid_ids: Sequence[int] | frozenset[int],
    solid_id_to_side_ids: Mapping[int, frozenset[int]],
) -> frozenset[int]:
    """Expand ``replaced_world_solid_ids`` to all underlying Hammer side IDs."""
    if not replaced_solid_ids:
        return frozenset()
    out: set[int] = set()
    for solid_id in replaced_solid_ids:
        sids = solid_id_to_side_ids.get(int(solid_id))
        if sids:
            out.update(sids)
    return frozenset(out)


def filter_triangle_mesh_excluding_sides(
    mesh: TriangleMeshData,
    excluded_side_ids: frozenset[int],
) -> TriangleMeshData:
    """Return *mesh* without any triangles whose ``source_ids`` belong to *excluded_side_ids*."""
    if not excluded_side_ids or mesh.triangle_count == 0:
        return mesh
    excl_arr = np.fromiter(excluded_side_ids, dtype=np.int32, count=len(excluded_side_ids))
    keep = ~np.isin(mesh.source_ids, excl_arr)
    if bool(np.all(keep)):
        return mesh
    return _slice_mesh_triangles(mesh, keep)


def index_base_solids_lookup(
    base: Any,
) -> tuple[dict[int, BaseVmfSolidSnapshot], dict[int, int], dict[int, frozenset[int]]]:
    """Build ``(solids_by_id, side_to_solid_id, solid_id_to_side_ids)`` from ``VmfBaseSceneData``."""
    solids_by_id: dict[int, BaseVmfSolidSnapshot] = {}
    side_to_solid: dict[int, int] = {}
    solid_to_sides: dict[int, set[int]] = {}
    for snap in getattr(base, "base_solids", ()):
        solids_by_id[snap.solid_id] = snap
        s_set = solid_to_sides.setdefault(snap.solid_id, set())
        for sid in snap.side_ids:
            if sid >= 0:
                side_to_solid[sid] = snap.solid_id
                s_set.add(sid)
    for solid_id, sids in getattr(base, "solid_side_groups", ()):
        isolid = int(solid_id)
        s_set = solid_to_sides.setdefault(isolid, set())
        for sid in sids:
            isid = int(sid)
            if isid >= 0:
                side_to_solid.setdefault(isid, isolid)
                s_set.add(isid)
    return solids_by_id, side_to_solid, {k: frozenset(v) for k, v in solid_to_sides.items()}


def rebuild_surface_for_replaced_solids(
    prev_surface: Any,
    *,
    base_full_static_bvh: TriangleBVH,
    replaced_side_ids: frozenset[int],
    base_bounds: Any,
    display_mesh: TriangleMeshData | None,
) -> Any:
    """Rebuild ONLY ``static_bvh`` and derived heightfield when ``replaced_world_solid_ids`` changes."""
    from .bvh_composite import CompositeBVH
    from .vmf_surface_store import MeshSurfaceQuery

    next_static = rebuild_static_bvh_without_replaced_sides(base_full_static_bvh, replaced_side_ids)
    cur_bvh = prev_surface.bvh
    if isinstance(cur_bvh, CompositeBVH):
        next_bvh = cur_bvh.with_replaced_static_bvh(next_static)
    else:
        next_bvh = CompositeBVH.from_mesh(cur_bvh.mesh).with_replaced_static_bvh(next_static)
    prev_hf = prev_surface.primary_heightfield
    bounds = next_bvh.bounds if int(next_bvh.triangle_count) > 0 else (base_bounds if base_bounds is not None else next_bvh.bounds)
    hf = next_bvh.derive_primary_heightfield(
        bounds,
        grid_width=prev_hf.grid_width,
        grid_height=prev_hf.grid_height,
    )
    return MeshSurfaceQuery(
        next_bvh,  # type: ignore[arg-type]
        bounds,
        hf,
        revision=prev_surface.terrain_revision + 1,
        display_mesh=display_mesh,
    )


def rebuild_static_bvh_without_replaced_sides(
    base_full_static_bvh: TriangleBVH,
    replaced_side_ids: frozenset[int],
) -> TriangleBVH:
    """Rebuild ONLY ``static_bvh`` excluding *replaced_side_ids* (O(1) instant reuse when empty)."""
    if not replaced_side_ids:
        return base_full_static_bvh
    filtered = filter_triangle_mesh_excluding_sides(base_full_static_bvh.mesh, replaced_side_ids)
    if filtered is base_full_static_bvh.mesh:
        return base_full_static_bvh
    leaf_size = int(getattr(base_full_static_bvh, "_leaf_size", 64))
    return TriangleBVH(filtered, leaf_size=leaf_size)


# ---------------------------------------------------------------------------
# Base solid lookup & raycast targeting
# ---------------------------------------------------------------------------


def resolve_base_solid_for_side_id(backend: Any, side_id: int | None) -> BaseVmfSolidSnapshot | None:
    """Resolve the :class:`BaseVmfSolidSnapshot` owning Hammer ``side_id``, or ``None``."""
    sid = SurfaceHit.normalize_side_id(side_id)
    if sid is None:
        return None
    if hasattr(backend, "base_solid_for_side_id"):
        return backend.base_solid_for_side_id(sid)
    base = getattr(backend, "base_data", None)
    if base is None:
        return None
    for snap in getattr(base, "base_solids", ()):
        if sid in snap.side_ids:
            return snap
    return None


def resolve_base_solid_by_raycast(
    backend: Any,
    origin_xyz: tuple[float, float, float],
    direction_xyz: tuple[float, float, float],
    *,
    max_dist: float = 16384.0,
) -> tuple[BaseVmfSolidSnapshot, SurfaceHit] | None:
    """Raycast against the live scene surface and resolve the hit base-VMF solid (excluding replaced solids)."""
    surface = getattr(backend, "surface", None)
    if surface is None:
        return None
    skip_sides = (
        backend.effective_hidden_side_ids() if hasattr(backend, "effective_hidden_side_ids") else frozenset()
    )
    hit = surface.raycast(
        origin_xyz,
        direction_xyz,
        float(max_dist),
        skip_source_ids=skip_sides if skip_sides else None,
    )
    sid = SurfaceHit.resolve_valid_side_id(hit)
    if hit is None or sid is None:
        return None
    snap = resolve_base_solid_for_side_id(backend, sid)
    if snap is None:
        return None
    overlay = getattr(backend, "overlay", None)
    if overlay is not None and snap.solid_id in getattr(overlay, "replaced_world_solid_ids", ()):
        return None
    return snap, hit


def resolve_base_solid_at_point(
    backend: Any,
    point_xyz: tuple[float, float, float],
    *,
    tolerance_hu: float = 8.0,
) -> BaseVmfSolidSnapshot | None:
    """Find the smallest un-thawed base VMF solid whose AABB contains *point_xyz* within *tolerance_hu*."""
    base = getattr(backend, "base_data", None)
    if base is None:
        return None
    overlay = getattr(backend, "overlay", None)
    replaced = frozenset(getattr(overlay, "replaced_world_solid_ids", ())) if overlay is not None else frozenset()
    px, py, pz = float(point_xyz[0]), float(point_xyz[1]), float(point_xyz[2])
    tol = max(0.0, float(tolerance_hu))
    matches: list[BaseVmfSolidSnapshot] = []
    for snap in getattr(base, "base_solids", ()):
        if snap.solid_id in replaced or snap.has_displacement:
            continue
        if (
            snap.bounds_min[0] - tol <= px <= snap.bounds_max[0] + tol
            and snap.bounds_min[1] - tol <= py <= snap.bounds_max[1] + tol
            and snap.bounds_min[2] - tol <= pz <= snap.bounds_max[2] + tol
        ):
            matches.append(snap)
    if not matches:
        return None
    matches.sort(key=lambda s: (s.volume_hu3, s.solid_id))
    return matches[0]


# ---------------------------------------------------------------------------
# Thaw & Reset mutations (pure functional -> 1 atomic Undo step)
# ---------------------------------------------------------------------------


def thaw_base_vmf_solid(
    backend: Any,
    solid_id: int,
    *,
    allow_sealer_override: bool = False,
    tie_to_classname: str | None = None,
    doc_override: "VmfOverlayDocument | None" = None,
) -> ThawBaseSolidResult:
    """Losslessly thaw base VMF solid *solid_id* into an editable overlay ``ConvexBrush``.

    - Preserves original half-space planes, materials, Valve-220 UV axes/offsets/scales,
      rotation, lightmapscale, and owning brush-entity class/properties/origin/connections.
    - When ``tie_to_classname`` is provided on a ``worldspawn`` solid (e.g. Hammer ``Ctrl+T``
      -> ``func_detail``), thaws and ties atomically in the same 1 Undo step.
    """
    sid = int(solid_id)
    doc = doc_override if doc_override is not None else backend.overlay
    base = getattr(backend, "base_data", None)
    if base is None:
        raise WorldBrushThawError("BASE_SOLID_NOT_FOUND", "Active scene has no read-only VMF base data.")

    snapshot: BaseVmfSolidSnapshot | None = (
        backend.base_solid_by_id(sid)
        if hasattr(backend, "base_solid_by_id")
        else next((s for s in getattr(base, "base_solids", ()) if s.solid_id == sid), None)
    )
    if snapshot is None:
        raise WorldBrushThawError("BASE_SOLID_NOT_FOUND", f"Base VMF solid #{sid} was not found.")
    if sid in doc.replaced_world_solid_ids:
        raise WorldBrushThawError("SOLID_ALREADY_THAWED", f"Base VMF solid #{sid} has already been thawed.")
    if snapshot.has_displacement:
        raise WorldBrushThawError(
            "DISPLACEMENT_SOLID_NOT_THAWABLE",
            f"Base VMF solid #{sid} contains a displacement face; edit it with the Displacement Sculpt tool instead.",
        )
    if len(snapshot.faces) < 4:
        raise WorldBrushThawError(
            "INVALID_BASE_SOLID",
            f"Base VMF solid #{sid} has fewer than 4 valid half-space planes ({len(snapshot.faces)}).",
        )

    prot_code, prot_msg = check_base_solid_thaw_protection(
        snapshot,
        base_inspection_volumes=getattr(base, "inspection_volumes", ()),
        base_solids=getattr(base, "base_solids", ()),
        overlay=doc,
    )
    sealer_overridden = False
    if prot_code is not None:
        if not allow_sealer_override:
            raise WorldBrushThawError(prot_code, prot_msg or prot_code)
        sealer_overridden = True

    brush_id = doc.next_convex_brush_id()
    owner_cls = snapshot.owner_classname or "worldspawn"
    label = (
        f"Thawed Solid #{sid}"
        if owner_cls == "worldspawn"
        else f"Thawed {owner_cls} #{sid}"
    )

    brushes_cur = doc.convex_brushes
    entities_cur = doc.brush_entities
    brush_entity_id = ""
    target_class: Literal["worldspawn", "func_detail"] = "worldspawn" if owner_cls == "worldspawn" else "func_detail"

    if owner_cls != "worldspawn":
        # Reuse existing overlay BrushEntityRecord if another solid of the SAME base entity was thawed.
        existing_ent: BrushEntityRecord | None = None
        if snapshot.owner_entity_id is not None:
            existing_ent = next(
                (e for e in entities_cur if e.source_base_entity_id == snapshot.owner_entity_id),
                None,
            )
        if existing_ent is not None:
            brush_entity_id = existing_ent.brush_entity_id
        else:
            brush_entity_id = doc.next_brush_entity_id()
            new_ent = BrushEntityRecord(
                brush_entity_id=brush_entity_id,
                classname=owner_cls,
                properties=snapshot.owner_properties,
                origin_hu=snapshot.owner_origin_hu,
                connections=snapshot.owner_connections,
                source_base_entity_id=snapshot.owner_entity_id,
            )
            entities_cur = upsert_brush_entity(entities_cur, new_ent)

    thawed_brush = ConvexBrush(
        brush_id=brush_id,
        faces=snapshot.faces,
        target_class=target_class,
        label=label,
        auto_nodraw_hidden=False,
        brush_entity_id=brush_entity_id,
        source_base_solid_id=sid,
    )
    brushes_cur = upsert_convex_brush(brushes_cur, thawed_brush)

    # Hammer shortcut: Ctrl+T directly on a base worldspawn solid -> thaw + tie atomically!
    if owner_cls == "worldspawn" and tie_to_classname:
        brushes_cur, entities_cur, tied_rec = tie_brushes_to_entity(
            brushes_cur,
            entities_cur,
            (brush_id,),
            classname=str(tie_to_classname),
        )
        brush_entity_id = tied_rec.brush_entity_id
        thawed_brush = next(b for b in brushes_cur if b.brush_id == brush_id)

    nxt_replaced = tuple(sorted(set(doc.replaced_world_solid_ids) | {sid}))
    fp_map = {fp.solid_id: fp for fp in doc.replaced_solid_fingerprints}
    fp_map[sid] = snapshot.to_fingerprint()
    nxt_fps = tuple(sorted(fp_map.values(), key=lambda f: f.solid_id))

    nxt_doc = replace(
        doc,
        convex_brushes=brushes_cur,
        brush_entities=prune_orphaned_brush_entities(brushes_cur, entities_cur),
        replaced_world_solid_ids=nxt_replaced,
        replaced_solid_fingerprints=nxt_fps,
    )
    return ThawBaseSolidResult(
        doc=nxt_doc,
        solid_id=sid,
        brush=thawed_brush,
        brush_entity_id=brush_entity_id,
        owner_classname=owner_cls,
        sealer_warning_overridden=sealer_overridden,
    )


def reset_thawed_solid_to_base(
    doc: "VmfOverlayDocument",
    *,
    solid_id: int | None = None,
    brush_id: str | None = None,
) -> ResetThawedSolidResult:
    """Remove all overlay brushes derived from base VMF solid *solid_id* and un-hide the original solid."""
    target_sid: int | None = int(solid_id) if solid_id is not None else None
    if target_sid is None and brush_id:
        bid = str(brush_id).strip()
        match = next((b for b in doc.convex_brushes if b.brush_id == bid), None)
        if match is None or match.source_base_solid_id is None:
            raise WorldBrushThawError(
                "SOLID_NOT_THAWED",
                f"Brush {bid!r} does not originate from a thawed base VMF solid.",
            )
        target_sid = int(match.source_base_solid_id)

    if target_sid is None:
        raise WorldBrushThawError("SOLID_NOT_THAWED", "Specify either solid_id or a thawed brush_id to reset.")

    derived_ids = tuple(
        sorted(b.brush_id for b in doc.convex_brushes if b.source_base_solid_id == target_sid)
    )
    if target_sid not in doc.replaced_world_solid_ids and not derived_ids:
        raise WorldBrushThawError(
            "SOLID_NOT_THAWED",
            f"Base VMF solid #{target_sid} is not currently thawed in the overlay.",
        )

    drop_set = frozenset(derived_ids)
    kept_brushes = tuple(b for b in doc.convex_brushes if b.brush_id not in drop_set)
    kept_entities = prune_orphaned_brush_entities(kept_brushes, doc.brush_entities)
    kept_replaced = tuple(s for s in doc.replaced_world_solid_ids if int(s) != target_sid)
    kept_fps = tuple(fp for fp in doc.replaced_solid_fingerprints if int(fp.solid_id) != target_sid)

    nxt_doc = replace(
        doc,
        convex_brushes=kept_brushes,
        brush_entities=kept_entities,
        replaced_world_solid_ids=kept_replaced,
        replaced_solid_fingerprints=kept_fps,
    )
    return ResetThawedSolidResult(
        doc=nxt_doc,
        solid_id=target_sid,
        removed_brush_ids=derived_ids,
    )


# ---------------------------------------------------------------------------
# Hammer++ Smart-Rebase for replaced_world_solid_ids
# ---------------------------------------------------------------------------


def sync_replaced_solid_fingerprints(
    overlay: "VmfOverlayDocument",
    base_solids_by_id: Mapping[int, BaseVmfSolidSnapshot],
) -> "VmfOverlayDocument":
    """Record/refresh ``ReplacedSolidFingerprint`` entries for active ``replaced_world_solid_ids``."""
    active = frozenset(int(s) for s in overlay.replaced_world_solid_ids)
    if not active:
        return overlay if not overlay.replaced_solid_fingerprints else replace(overlay, replaced_solid_fingerprints=())
    fp_map = {fp.solid_id: fp for fp in overlay.replaced_solid_fingerprints if fp.solid_id in active}
    for sid in sorted(active):
        if sid in fp_map:
            continue
        snap = base_solids_by_id.get(sid)
        if snap is not None:
            fp_map[sid] = snap.to_fingerprint()
    nxt_fps = tuple(sorted(fp_map.values(), key=lambda f: f.solid_id))
    return overlay if nxt_fps == overlay.replaced_solid_fingerprints else replace(overlay, replaced_solid_fingerprints=nxt_fps)


def _aabb_center_and_size_dist(
    a_min: tuple[float, float, float],
    a_max: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
) -> tuple[float, float]:
    ac = (0.5 * (a_min[0] + a_max[0]), 0.5 * (a_min[1] + a_max[1]), 0.5 * (a_min[2] + a_max[2]))
    bc = (0.5 * (b_min[0] + b_max[0]), 0.5 * (b_min[1] + b_max[1]), 0.5 * (b_min[2] + b_max[2]))
    center_dist = math.sqrt((ac[0] - bc[0]) ** 2 + (ac[1] - bc[1]) ** 2 + (ac[2] - bc[2]) ** 2)
    asize = (a_max[0] - a_min[0], a_max[1] - a_min[1], a_max[2] - a_min[2])
    bsize = (b_max[0] - b_min[0], b_max[1] - b_min[1], b_max[2] - b_min[2])
    size_diff = math.sqrt((asize[0] - bsize[0]) ** 2 + (asize[1] - bsize[1]) ** 2 + (asize[2] - bsize[2]) ** 2)
    return center_dist, size_diff


def plan_replaced_solid_rebase(
    overlay: "VmfOverlayDocument",
    base_solids: Sequence[BaseVmfSolidSnapshot],
    *,
    search_radius_hu: float = 32.0,
) -> ReplacedSolidRebasePlan:
    """Propose deterministic 1-to-1 re-matches for orphaned ``replaced_world_solid_ids``."""
    radius = max(1.0, float(search_radius_hu))
    base_by_id = {int(s.solid_id): s for s in base_solids if not s.has_displacement}
    existing_ids = frozenset(base_by_id.keys())
    orphan_ids = sorted(int(sid) for sid in overlay.replaced_world_solid_ids if int(sid) not in existing_ids)
    if not orphan_ids:
        return ReplacedSolidRebasePlan(search_radius_hu=radius, proposals=())

    already_claimed = {int(sid) for sid in overlay.replaced_world_solid_ids if int(sid) in existing_ids}
    fp_by_id = {int(fp.solid_id): fp for fp in overlay.replaced_solid_fingerprints}

    cands_by_orphan: dict[int, list[SolidRebaseCandidate]] = {}
    all_edges: list[tuple[float, float, int, int]] = []
    for old_sid in orphan_ids:
        fp = fp_by_id.get(old_sid)
        cands: list[SolidRebaseCandidate] = []
        if fp is not None:
            for new_sid in sorted(base_by_id.keys()):
                snap = base_by_id[new_sid]
                if fp.owner_classname and snap.owner_classname != fp.owner_classname:
                    continue
                cdist, sdiff = _aabb_center_and_size_dist(fp.bounds_min, fp.bounds_max, snap.bounds_min, snap.bounds_max)
                if cdist > radius + 1e-6 or sdiff > max(radius * 2.0, 64.0):
                    continue
                fc_match = len(snap.faces) == fp.face_count
                mh_match = bool(fp.mat_hash) and (snap.to_fingerprint().mat_hash == fp.mat_hash)
                prox = max(0.0, 1.0 - (cdist / max(1.0, radius)))
                size_score = max(0.0, 1.0 - (sdiff / max(1.0, max(radius * 2.0, 64.0))))
                score = 0.40 * prox + 0.25 * size_score + (0.15 if fc_match else 0.0) + (0.20 if mh_match else 0.0)
                if new_sid in already_claimed:
                    score -= 0.20
                conf = max(0.0, min(1.0, round(score, 4)))
                cands.append(
                    SolidRebaseCandidate(
                        new_solid_id=new_sid,
                        owner_classname=snap.owner_classname,
                        bounds_min=snap.bounds_min,
                        bounds_max=snap.bounds_max,
                        distance_hu=round(cdist, 3),
                        face_count_match=fc_match,
                        mat_hash_match=mh_match,
                        confidence=conf,
                    )
                )
        cands.sort(key=lambda c: (-c.confidence, c.distance_hu, c.new_solid_id))
        cands_by_orphan[old_sid] = cands[:8]
        for c in cands[:8]:
            all_edges.append((-c.confidence, c.distance_hu, old_sid, c.new_solid_id))

    all_edges.sort()
    assigned_old: dict[int, int] = {}
    used_new: set[int] = set()
    for neg_conf, _dist, old_sid, new_sid in all_edges:
        if old_sid in assigned_old or new_sid in used_new or -neg_conf < 0.45:
            continue
        assigned_old[old_sid] = new_sid
        used_new.add(new_sid)

    proposals = tuple(
        SolidRebaseOrphanProposal(
            old_solid_id=old_sid,
            fingerprint=fp_by_id.get(old_sid),
            candidates=tuple(cands_by_orphan[old_sid]),
            suggested_solid_id=assigned_old.get(old_sid),
            default_action="rematch" if old_sid in assigned_old else "discard",
        )
        for old_sid in orphan_ids
    )
    return ReplacedSolidRebasePlan(search_radius_hu=radius, proposals=proposals)


def apply_replaced_solid_rebase(
    overlay: "VmfOverlayDocument",
    decisions: Mapping[int, int | Literal["discard", "keep"]],
    *,
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
) -> tuple["VmfOverlayDocument", ReplacedSolidRebaseApplyResult]:
    """Apply confirmed Smart-Rebase decisions to ``replaced_world_solid_ids`` and thawed brushes."""
    base_by_id = {int(s.solid_id): s for s in base_solids}
    rematch_map: dict[int, int] = {}
    discard_ids: set[int] = set()
    kept_ids: set[int] = set()

    for raw_old, dec in decisions.items():
        old_sid = int(raw_old)
        if isinstance(dec, int) and not isinstance(dec, bool):
            rematch_map[old_sid] = int(dec)
        elif dec == "discard":
            discard_ids.add(old_sid)
        else:
            kept_ids.add(old_sid)

    nxt_replaced: set[int] = set()
    for sid in overlay.replaced_world_solid_ids:
        isid = int(sid)
        if isid in discard_ids:
            continue
        nxt_replaced.add(rematch_map.get(isid, isid))

    nxt_brushes: list[ConvexBrush] = []
    for br in overlay.convex_brushes:
        sbid = br.source_base_solid_id
        if sbid is not None and sbid in rematch_map:
            nxt_brushes.append(replace(br, source_base_solid_id=rematch_map[sbid]))
        elif sbid is not None and sbid in discard_ids:
            # Keep the user's edited brush geometry as a standalone overlay brush!
            nxt_brushes.append(replace(br, source_base_solid_id=None))
        else:
            nxt_brushes.append(br)

    fp_map: dict[int, ReplacedSolidFingerprint] = {fp.solid_id: fp for fp in overlay.replaced_solid_fingerprints}
    for old_sid in discard_ids:
        fp_map.pop(old_sid, None)
    for old_sid, new_sid in rematch_map.items():
        old_fp = fp_map.pop(old_sid, None)
        snap = base_by_id.get(new_sid)
        if snap is not None:
            fp_map[new_sid] = snap.to_fingerprint()
        elif old_fp is not None:
            fp_map[new_sid] = replace(old_fp, solid_id=new_sid)

    updated_doc = replace(
        overlay,
        convex_brushes=tuple(nxt_brushes),
        replaced_world_solid_ids=tuple(sorted(nxt_replaced)),
        replaced_solid_fingerprints=tuple(sorted(fp_map.values(), key=lambda f: f.solid_id)),
    )
    return updated_doc, ReplacedSolidRebaseApplyResult(
        rematched_count=len(rematch_map),
        discarded_count=len(discard_ids),
        kept_count=len(kept_ids),
        remapped_solid_ids=tuple(sorted(rematch_map.items())),
        discarded_solid_ids=tuple(sorted(discard_ids)),
    )


__all__ = [
    "AREAPORTAL_CLASSNAMES",
    "AREAPORTAL_SEALER_TOLERANCE_HU",
    "BaseVmfSolidSnapshot",
    "ReplacedSolidFingerprint",
    "ReplacedSolidRebaseApplyResult",
    "ReplacedSolidRebasePlan",
    "ResetThawedSolidResult",
    "SKYBOX_TOOL_BASENAMES",
    "SolidRebaseAction",
    "SolidRebaseCandidate",
    "SolidRebaseOrphanProposal",
    "ThawBaseSolidResult",
    "WorldBrushThawError",
    "apply_replaced_solid_rebase",
    "check_base_solid_thaw_protection",
    "compute_replaced_side_ids",
    "compute_solid_material_hash",
    "filter_triangle_mesh_excluding_sides",
    "index_base_solids_lookup",
    "plan_replaced_solid_rebase",
    "rebuild_static_bvh_without_replaced_sides",
    "rebuild_surface_for_replaced_solids",
    "reset_thawed_solid_to_base",
    "resolve_base_solid_at_point",
    "resolve_base_solid_by_raycast",
    "resolve_base_solid_for_side_id",
    "sync_replaced_solid_fingerprints",
    "thaw_base_vmf_solid",
]
