"""Pure-core VMF material inventory, global/per-face find-and-replace, and live mesh override projection (VMF 5a).

Pure Python + NumPy only — zero Qt, ``srctools``, or ``source.*`` imports.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from ..source_paths import normalize_material_name
from .interfaces import SurfaceHit, TriangleMeshData

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

FaceMaterialScope = Literal["global", "side"]
MaterialCheckStatus = Literal["ok", "missing", "missing_textures", "tool", "unchecked"]

_VALID_SCOPES = frozenset(("global", "side"))


def normalize_vmf_material(material: str) -> str:
    """Normalize a VMF face material path to lower-case forward-slash form without prefix/ext."""
    raw = str(material or "").strip().replace("\\", "/")
    if not raw:
        return ""
    norm = normalize_material_name(raw)
    if norm.startswith("materials/"):
        norm = norm[len("materials/") :]
    if norm.endswith(".vmt"):
        norm = norm[:-4]
    return norm.strip("/")


def _material_preview_rgb(material: str, surface_kind: int) -> tuple[float, float, float]:
    """Deterministic fallback display tint matching ``source/vmf_scene/loader.py``."""
    m = material.lower()
    if surface_kind == TriangleMeshData.KIND_WATER or "water" in m:
        return (0.14, 0.42, 0.62)
    if any(k in m for k in ("grass", "meadow", "moss", "forest", "foliage", "nature/emp_grass")):
        return (0.34, 0.48, 0.28)
    if any(k in m for k in ("sand", "beach", "desert", "dune")):
        return (0.74, 0.68, 0.48)
    if any(k in m for k in ("snow", "ice", "glacier")):
        return (0.82, 0.86, 0.90)
    if any(k in m for k in ("rock", "cliff", "stone", "slate", "mountain")):
        return (0.45, 0.43, 0.41)
    if any(k in m for k in ("dirt", "mud", "soil", "gravel", "road", "asphalt", "blend")):
        return (0.48, 0.42, 0.33)
    if any(k in m for k in ("concrete", "plaster", "wall", "brick", "tile", "floor", "metal", "wood")):
        return (0.58, 0.56, 0.53)
    if surface_kind == TriangleMeshData.KIND_DISPLACEMENT:
        return (0.44, 0.52, 0.36)
    if surface_kind == TriangleMeshData.KIND_DETAIL_BRUSH:
        return (0.60, 0.55, 0.48)
    return (0.54, 0.54, 0.52)


@dataclass(frozen=True)
class FaceMaterialOverride:
    """One non-destructive material & optional face-UV replacement (map-wide or per-``side_id``) in ``*.mapire.json``."""

    scope: FaceMaterialScope
    target_material: str
    source_material: str = ""
    side_id: int | None = None
    u_shift: float | None = None
    v_shift: float | None = None
    u_scale: float | None = None
    v_scale: float | None = None
    rotation_deg: float | None = None

    def __post_init__(self) -> None:
        sc = str(self.scope).strip().lower()
        if sc not in _VALID_SCOPES:
            raise ValueError(f"Unsupported FaceMaterialOverride scope: {self.scope!r}")
        target = normalize_vmf_material(self.target_material)
        if not target:
            raise ValueError("FaceMaterialOverride requires non-empty target_material")
        src = normalize_vmf_material(self.source_material)
        sid: int | None = None
        if sc == "global":
            if not src:
                raise ValueError("Global FaceMaterialOverride requires non-empty source_material")
        else:
            if self.side_id is None:
                raise ValueError("Per-side FaceMaterialOverride requires integer side_id")
            sid = int(self.side_id)
            if sid < 0:
                raise ValueError(f"side_id must be non-negative, got {sid}")

        def _opt_float(val: Any, lo: float | None = None, hi: float | None = None) -> float | None:
            if val is None:
                return None
            f = float(val)
            if not math.isfinite(f):
                return None
            if lo is not None:
                f = max(lo, f)
            if hi is not None:
                f = min(hi, f)
            return round(f, 4)

        object.__setattr__(self, "scope", sc)
        object.__setattr__(self, "target_material", target)
        object.__setattr__(self, "source_material", src)
        object.__setattr__(self, "side_id", sid)
        object.__setattr__(self, "u_shift", _opt_float(self.u_shift, -4096.0, 4096.0))
        object.__setattr__(self, "v_shift", _opt_float(self.v_shift, -4096.0, 4096.0))
        object.__setattr__(self, "u_scale", _opt_float(self.u_scale, 0.01, 64.0))
        object.__setattr__(self, "v_scale", _opt_float(self.v_scale, 0.01, 64.0))
        object.__setattr__(self, "rotation_deg", _opt_float(self.rotation_deg, -360.0, 360.0))

    @property
    def has_uv_override(self) -> bool:
        return (
            (self.u_shift is not None and abs(self.u_shift) > 1e-4)
            or (self.v_shift is not None and abs(self.v_shift) > 1e-4)
            or (self.u_scale is not None and abs(self.u_scale - 0.25) > 1e-4)
            or (self.v_scale is not None and abs(self.v_scale - 0.25) > 1e-4)
            or (self.rotation_deg is not None and abs(self.rotation_deg) > 1e-4)
        )

    def sort_key(self) -> tuple[int, str, int]:
        if self.scope == "global":
            return (0, self.source_material, -1)
        return (1, "", int(self.side_id if self.side_id is not None else -1))

    def to_dict(self) -> dict[str, Any]:
        if self.scope == "global":
            return {
                "scope": "global",
                "source_material": self.source_material,
                "target_material": self.target_material,
            }
        out: dict[str, Any] = {
            "scope": "side",
            "side_id": int(self.side_id or 0),
            "target_material": self.target_material,
        }
        if self.source_material:
            out["source_material"] = self.source_material
        if self.u_shift is not None:
            out["u_shift"] = float(self.u_shift)
        if self.v_shift is not None:
            out["v_shift"] = float(self.v_shift)
        if self.u_scale is not None:
            out["u_scale"] = float(self.u_scale)
        if self.v_scale is not None:
            out["v_scale"] = float(self.v_scale)
        if self.rotation_deg is not None:
            out["rotation_deg"] = float(self.rotation_deg)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FaceMaterialOverride":
        if not isinstance(data, Mapping):
            raise ValueError("Face material override entry must be a JSON object")
        scope = str(data.get("scope") or ("side" if data.get("side_id") is not None else "global")).strip().lower()
        raw_sid = data.get("side_id")
        return cls(
            scope=scope,  # type: ignore[arg-type]
            target_material=str(data.get("target_material") or ""),
            source_material=str(data.get("source_material") or ""),
            side_id=int(raw_sid) if raw_sid is not None else None,
            u_shift=data.get("u_shift"),
            v_shift=data.get("v_shift"),
            u_scale=data.get("u_scale"),
            v_scale=data.get("v_scale"),
            rotation_deg=data.get("rotation_deg"),
        )


@dataclass(frozen=True)
class VmfMaterialUsageEntry:
    """One referenced brush/displacement material in a VMF with face counts and catalog status."""

    material: str
    face_count: int
    brush_face_count: int
    displacement_face_count: int
    status: MaterialCheckStatus = "unchecked"
    shader: str | None = None
    missing_textures: tuple[str, ...] = ()
    sample_side_ids: tuple[int, ...] = ()
    sample_position: tuple[float, float, float] | None = None
    overridden_to: str | None = None
    side_override_count: int = 0

    @property
    def is_missing(self) -> bool:
        return self.status in ("missing", "missing_textures")


@dataclass(frozen=True)
class VmfMaterialInventory:
    """Complete material inventory for an open VMF scene (brush + displacement sides)."""

    scene_name: str
    entries: tuple[VmfMaterialUsageEntry, ...]
    total_faces: int
    available_catalog_materials: tuple[str, ...] = ()
    catalog_available: bool = False

    @property
    def unique_materials(self) -> int:
        return len(self.entries)

    @property
    def missing_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "missing")

    @property
    def missing_textures_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "missing_textures")

    def format_summary(self) -> str:
        parts = [f"{self.unique_materials} materials ({self.total_faces:,} faces)"]
        if self.missing_count:
            parts.append(f"{self.missing_count} MISSING")
        if self.missing_textures_count:
            parts.append(f"{self.missing_textures_count} incomplete VTF")
        if not self.catalog_available:
            parts.append("no game catalog")
        return " · ".join(parts)


@dataclass(frozen=True)
class VmfPickedFaceInfo:
    """Metadata for a single 3D-clicked VMF brush or displacement face."""

    side_id: int
    base_material: str
    effective_material: str
    surface_kind: str
    hit_xyz: tuple[float, float, float]
    has_side_override: bool = False
    has_global_override: bool = False


def build_face_material_override_maps(
    overrides: Sequence[FaceMaterialOverride],
) -> tuple[dict[str, str], dict[int, str]]:
    """Split *overrides* into ``(global_map, side_map)`` with normalized keys and targets."""
    global_map: dict[str, str] = {}
    side_map: dict[int, str] = {}
    for ov in overrides:
        if ov.scope == "global":
            global_map[ov.source_material] = ov.target_material
        elif ov.side_id is not None:
            side_map[int(ov.side_id)] = ov.target_material
    return global_map, side_map


def resolve_effective_face_material(
    base_material: str,
    side_id: int | None,
    overrides: Sequence[FaceMaterialOverride],
) -> str:
    """Resolve effective face material (per-``side_id`` override takes priority over global swap)."""
    base_norm = normalize_vmf_material(base_material)
    if not overrides:
        return base_norm
    global_map, side_map = build_face_material_override_maps(overrides)
    if side_id is not None and int(side_id) in side_map:
        return side_map[int(side_id)]
    if base_norm in global_map:
        return global_map[base_norm]
    return base_norm


def apply_face_material_overrides_to_mesh(
    base_mesh: TriangleMeshData,
    overrides: Sequence[FaceMaterialOverride],
) -> TriangleMeshData:
    """Project *overrides* onto ``base_mesh`` in O(M) without rebuilding vertices or BVH."""
    if not overrides or base_mesh.triangle_count == 0 or base_mesh.material_ids is None:
        return base_mesh

    global_map, side_map = build_face_material_override_maps(overrides)
    if not global_map and not side_map:
        return base_mesh

    base_names = tuple(normalize_vmf_material(m) for m in base_mesh.material_names)
    name_to_id: dict[str, int] = {}
    new_names: list[str] = []

    def _intern(mat_name: str) -> int:
        idx = name_to_id.get(mat_name)
        if idx is None:
            idx = len(new_names)
            name_to_id[mat_name] = idx
            new_names.append(mat_name)
        return idx

    # Build base_mat_id -> effective_mat_id remap for global swaps first
    base_to_new = np.empty((len(base_names),), dtype=np.int32)
    any_global_hit = False
    for idx, bname in enumerate(base_names):
        mapped = global_map.get(bname, bname)
        if mapped != bname:
            any_global_hit = True
        base_to_new[idx] = _intern(mapped)

    raw_mids = np.asarray(base_mesh.material_ids, dtype=np.int32)
    if len(base_names) > 0:
        safe_mids = np.clip(raw_mids, 0, len(base_names) - 1)
        new_mids = base_to_new[safe_mids].copy()
    else:
        new_mids = raw_mids.copy()

    # Apply per-side overrides (higher precedence than global swaps)
    changed_mask = np.zeros((base_mesh.triangle_count,), dtype=bool)
    if any_global_hit and len(base_names) > 0:
        for idx, bname in enumerate(base_names):
            if bname in global_map and global_map[bname] != bname:
                changed_mask |= safe_mids == idx

    any_side_hit = False
    if side_map:
        sids = np.asarray(base_mesh.source_ids, dtype=np.int32)
        for sid, target in sorted(side_map.items()):
            mask = sids == int(sid)
            if np.any(mask):
                any_side_hit = True
                new_mids[mask] = _intern(target)
                changed_mask |= mask

    if not any_global_hit and not any_side_hit:
        return base_mesh

    new_colors = (
        np.array(base_mesh.face_colors, dtype=np.float32, copy=True)
        if base_mesh.face_colors is not None
        else None
    )
    if new_colors is not None and np.any(changed_mask):
        kinds = np.asarray(base_mesh.surface_kinds, dtype=np.uint8)
        changed_idx = np.nonzero(changed_mask)[0]
        for tri_i in changed_idx.tolist():
            mat_name = new_names[int(new_mids[tri_i])]
            new_colors[tri_i] = _material_preview_rgb(mat_name, int(kinds[tri_i]))

    new_uvs = (
        np.array(base_mesh.vertex_uvs, dtype=np.float32, copy=True)
        if base_mesh.vertex_uvs is not None
        else None
    )
    uv_overrides = {int(ov.side_id): ov for ov in overrides if ov.scope == "side" and ov.side_id is not None and ov.has_uv_override}
    if new_uvs is not None and uv_overrides:
        sids = np.asarray(base_mesh.source_ids, dtype=np.int32)
        indices = np.asarray(base_mesh.indices, dtype=np.int32)
        for sid, ov in sorted(uv_overrides.items()):
            mask = sids == sid
            if not np.any(mask):
                continue
            v_ids = np.unique(indices[mask].ravel())
            uv_pts = new_uvs[v_ids].astype(np.float64)
            rot_rad = math.radians(float(ov.rotation_deg or 0.0))
            if abs(rot_rad) > 1e-6:
                c, s = math.cos(rot_rad), math.sin(rot_rad)
                ru = uv_pts[:, 0] * c - uv_pts[:, 1] * s
                rv = uv_pts[:, 0] * s + uv_pts[:, 1] * c
                uv_pts[:, 0], uv_pts[:, 1] = ru, rv
            if ov.u_scale is not None and ov.u_scale > 1e-4:
                uv_pts[:, 0] *= 0.25 / float(ov.u_scale)
            if ov.v_scale is not None and ov.v_scale > 1e-4:
                uv_pts[:, 1] *= 0.25 / float(ov.v_scale)
            if ov.u_shift is not None:
                uv_pts[:, 0] += float(ov.u_shift)
            if ov.v_shift is not None:
                uv_pts[:, 1] += float(ov.v_shift)
            new_uvs[v_ids] = uv_pts.astype(np.float32)

    return TriangleMeshData(
        vertices=base_mesh.vertices,
        indices=base_mesh.indices,
        surface_kinds=base_mesh.surface_kinds,
        source_ids=base_mesh.source_ids,
        face_colors=new_colors,
        vertex_normals=base_mesh.vertex_normals,
        vertex_uvs=new_uvs,
        vertex_alphas=base_mesh.vertex_alphas,
        material_ids=new_mids,
        material_names=tuple(new_names),
    )


def apply_uv_override_to_axes(
    u_xyz: tuple[float, float, float],
    u_offset: float,
    u_scale: float,
    v_xyz: tuple[float, float, float],
    v_offset: float,
    v_scale: float,
    override: FaceMaterialOverride,
) -> tuple[tuple[float, float, float], float, float, tuple[float, float, float], float, float, float]:
    """Apply shift, scale, and in-plane rotation from *override* onto Source brush ``(uaxis, vaxis)``.

    Returns ``(new_u_xyz, new_u_offset, new_u_scale, new_v_xyz, new_v_offset, new_v_scale, rotation_deg)``.
    """
    u_vec = np.asarray((float(u_xyz[0]), float(u_xyz[1]), float(u_xyz[2])), dtype=np.float64)
    v_vec = np.asarray((float(v_xyz[0]), float(v_xyz[1]), float(v_xyz[2])), dtype=np.float64)
    un = float(np.linalg.norm(u_vec))
    vn = float(np.linalg.norm(v_vec))
    if un > 1e-6:
        u_vec = u_vec / un
    if vn > 1e-6:
        v_vec = v_vec / vn

    rot_deg = float(override.rotation_deg or 0.0)
    if abs(rot_deg) > 1e-5:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_u = u_vec * c + v_vec * s
        rot_v = -u_vec * s + v_vec * c
        ru_n = float(np.linalg.norm(rot_u))
        rv_n = float(np.linalg.norm(rot_v))
        if ru_n > 1e-6:
            u_vec = rot_u / ru_n
        if rv_n > 1e-6:
            v_vec = rot_v / rv_n

    new_u_off = float(u_offset) + float(override.u_shift or 0.0)
    new_v_off = float(v_offset) + float(override.v_shift or 0.0)
    new_u_scale = float(override.u_scale) if override.u_scale is not None else float(u_scale)
    new_v_scale = float(override.v_scale) if override.v_scale is not None else float(v_scale)
    return (
        (round(float(u_vec[0]), 6), round(float(u_vec[1]), 6), round(float(u_vec[2]), 6)),
        round(new_u_off, 4),
        round(max(0.01, min(64.0, new_u_scale)), 4),
        (round(float(v_vec[0]), 6), round(float(v_vec[1]), 6), round(float(v_vec[2]), 6)),
        round(new_v_off, 4),
        round(max(0.01, min(64.0, new_v_scale)), 4),
        round(rot_deg, 4),
    )


def get_side_material_override(
    overlay: "VmfOverlayDocument",
    side_id: int,
) -> FaceMaterialOverride | None:
    """Return the active per-``side_id`` override if present."""
    sid = int(side_id)
    for ov in overlay.face_material_overrides:
        if ov.scope == "side" and ov.side_id == sid:
            return ov
    return None


def upsert_side_uv_override(
    overlay: "VmfOverlayDocument",
    side_id: int,
    base_material: str,
    *,
    target_material: str | None = None,
    u_shift: float | None = None,
    v_shift: float | None = None,
    u_scale: float | None = None,
    v_scale: float | None = None,
    rotation_deg: float | None = None,
) -> "VmfOverlayDocument":
    """Upsert non-destructive per-face UV Shift/Scale/Rotation (preserving or updating face material)."""
    sid = int(side_id)
    src = normalize_vmf_material(base_material)
    existing = get_side_material_override(overlay, sid)
    dst = normalize_vmf_material(
        target_material if target_material is not None else (existing.target_material if existing is not None else src)
    )
    if sid < 0 or not dst:
        return overlay
    cand = FaceMaterialOverride(
        scope="side",
        side_id=sid,
        source_material=src or (existing.source_material if existing is not None else ""),
        target_material=dst,
        u_shift=u_shift,
        v_shift=v_shift,
        u_scale=u_scale,
        v_scale=v_scale,
        rotation_deg=rotation_deg,
    )
    global_map, _ = build_face_material_override_maps(overlay.face_material_overrides)
    kept = [
        ov
        for ov in overlay.face_material_overrides
        if not (ov.scope == "side" and ov.side_id == sid)
    ]
    if cand.has_uv_override or dst != src or (src and src in global_map):
        kept.append(cand)
    kept.sort(key=lambda o: o.sort_key())
    return overlay.with_face_material_overrides(kept)


def pick_face_from_backend(
    backend: "VmfOverlaySceneBackend",
    *,
    side_id: int | None,
    hit_xyz: tuple[float, float, float],
    surface_kind: str = "world_brush",
) -> VmfPickedFaceInfo | None:
    """Resolve base + effective material metadata for a clicked VMF ``side_id``."""
    valid_sid = SurfaceHit.normalize_side_id(side_id)
    if valid_sid is None:
        return None
    base_mesh = backend.base_data.mesh
    if base_mesh.triangle_count == 0 or base_mesh.material_ids is None:
        return None
    matches = np.nonzero(base_mesh.source_ids == valid_sid)[0]
    if matches.size == 0:
        return None
    tri0 = int(matches[0])
    mid = int(base_mesh.material_ids[tri0])
    base_mat = (
        normalize_vmf_material(base_mesh.material_names[mid])
        if 0 <= mid < len(base_mesh.material_names)
        else ""
    )
    overrides = backend.overlay.face_material_overrides
    global_map, side_map = build_face_material_override_maps(overrides)
    has_side = valid_sid in side_map
    has_global = base_mat in global_map
    effective = side_map[valid_sid] if has_side else global_map.get(base_mat, base_mat)
    return VmfPickedFaceInfo(
        side_id=valid_sid,
        base_material=base_mat,
        effective_material=effective,
        surface_kind=str(surface_kind),
        hit_xyz=(float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])),
        has_side_override=has_side,
        has_global_override=has_global,
    )


def pick_face_from_surface_hit(
    backend: "VmfOverlaySceneBackend",
    hit: SurfaceHit | None,
) -> VmfPickedFaceInfo | None:
    """Resolve clicked face info directly from a 3D BVH :class:`SurfaceHit`."""
    sid = SurfaceHit.resolve_valid_side_id(hit)
    if hit is None or sid is None:
        return None
    return pick_face_from_backend(
        backend,
        side_id=sid,
        hit_xyz=(float(hit.x), float(hit.y), float(hit.z)),
        surface_kind=str(hit.surface_kind),
    )


def summarize_mesh_material_samples(
    backend: "VmfOverlaySceneBackend",
) -> dict[str, tuple[int, int, tuple[int, ...], tuple[float, float, float] | None]]:
    """Collect per-material ``(brush_faces, disp_faces, sample_side_ids, centroid)`` from base mesh."""
    mesh = backend.base_data.mesh
    if mesh.triangle_count == 0 or mesh.material_ids is None:
        return {}
    verts = mesh.vertices
    indices = mesh.indices
    kinds = mesh.surface_kinds
    sids = mesh.source_ids
    mids = mesh.material_ids
    names = tuple(normalize_vmf_material(m) for m in mesh.material_names)

    brush_sides: dict[str, set[int]] = defaultdict(set)
    disp_sides: dict[str, set[int]] = defaultdict(set)
    sample_tri: dict[str, int] = {}

    for ti in range(mesh.triangle_count):
        mid = int(mids[ti])
        if not (0 <= mid < len(names)):
            continue
        mname = names[mid]
        if not mname:
            continue
        sid = int(sids[ti])
        if int(kinds[ti]) == TriangleMeshData.KIND_DISPLACEMENT:
            disp_sides[mname].add(sid)
        else:
            brush_sides[mname].add(sid)
        if mname not in sample_tri:
            sample_tri[mname] = ti

    result: dict[str, tuple[int, int, tuple[int, ...], tuple[float, float, float] | None]] = {}
    for mname in sorted(set(brush_sides.keys()) | set(disp_sides.keys())):
        bset = brush_sides.get(mname, set())
        dset = disp_sides.get(mname, set())
        all_sids = tuple(sorted(bset | dset)[:12])
        pos: tuple[float, float, float] | None = None
        ti = sample_tri.get(mname)
        if ti is not None:
            tri_v = verts[indices[ti]]
            c = tri_v.mean(axis=0)
            pos = (float(c[0]), float(c[1]), float(c[2]))
        result[mname] = (len(bset), len(dset), all_sids, pos)
    return result


# ------------------------------------------------------------------ Immutable Overlay Mutations


def upsert_global_material_swap(
    overlay: "VmfOverlayDocument",
    source_material: str,
    target_material: str,
) -> "VmfOverlayDocument":
    """Insert/update a map-wide material swap (removing it when target equals source)."""
    src = normalize_vmf_material(source_material)
    dst = normalize_vmf_material(target_material)
    if not src or not dst:
        return overlay
    kept = [
        ov
        for ov in overlay.face_material_overrides
        if not (ov.scope == "global" and ov.source_material == src)
    ]
    if dst != src:
        kept.append(FaceMaterialOverride(scope="global", source_material=src, target_material=dst))
    kept.sort(key=lambda o: o.sort_key())
    return overlay.with_face_material_overrides(kept)


def upsert_side_material_override(
    overlay: "VmfOverlayDocument",
    side_id: int,
    target_material: str,
    *,
    source_material: str = "",
) -> "VmfOverlayDocument":
    """Insert/update a per-``side_id`` material override (removing if reverted to base when no global swap)."""
    sid = int(side_id)
    src = normalize_vmf_material(source_material)
    dst = normalize_vmf_material(target_material)
    if sid < 0 or not dst:
        return overlay
    global_map, _ = build_face_material_override_maps(overlay.face_material_overrides)
    kept = [
        ov
        for ov in overlay.face_material_overrides
        if not (ov.scope == "side" and ov.side_id == sid)
    ]
    # Keep the per-side override even when dst == src if a global override would otherwise replace src.
    if dst != src or (src and src in global_map):
        kept.append(
            FaceMaterialOverride(
                scope="side",
                side_id=sid,
                source_material=src,
                target_material=dst,
            )
        )
    kept.sort(key=lambda o: o.sort_key())
    return overlay.with_face_material_overrides(kept)


def remove_face_material_override(
    overlay: "VmfOverlayDocument",
    *,
    scope: FaceMaterialScope,
    source_material: str = "",
    side_id: int | None = None,
) -> "VmfOverlayDocument":
    """Remove one global or per-side material override."""
    if scope == "global":
        src = normalize_vmf_material(source_material)
        kept = [
            ov
            for ov in overlay.face_material_overrides
            if not (ov.scope == "global" and ov.source_material == src)
        ]
    else:
        if side_id is None:
            return overlay
        sid = int(side_id)
        kept = [
            ov
            for ov in overlay.face_material_overrides
            if not (ov.scope == "side" and ov.side_id == sid)
        ]
    if len(kept) == len(overlay.face_material_overrides):
        return overlay
    kept.sort(key=lambda o: o.sort_key())
    return overlay.with_face_material_overrides(kept)


def clear_face_material_overrides(overlay: "VmfOverlayDocument") -> "VmfOverlayDocument":
    """Revert all global and per-side material overrides in 1 Undo step."""
    if not overlay.face_material_overrides:
        return overlay
    return overlay.with_face_material_overrides(())


__all__ = [
    "FaceMaterialOverride",
    "FaceMaterialScope",
    "MaterialCheckStatus",
    "VmfMaterialInventory",
    "VmfMaterialUsageEntry",
    "VmfPickedFaceInfo",
    "apply_face_material_overrides_to_mesh",
    "apply_uv_override_to_axes",
    "build_face_material_override_maps",
    "clear_face_material_overrides",
    "get_side_material_override",
    "normalize_vmf_material",
    "pick_face_from_backend",
    "pick_face_from_surface_hit",
    "remove_face_material_override",
    "resolve_effective_face_material",
    "summarize_mesh_material_samples",
    "upsert_global_material_swap",
    "upsert_side_material_override",
    "upsert_side_uv_override",
]
