"""Pure-core Direct ``.glb`` naming/scale contracts & 3-way VPhysics collision validator (Stage B).

Implements Schutz 3 & 4 of ``docs/glb_import_and_true_scaling_spec.md`` with zero Qt,
OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports:

- Strict ``studiohdr_t.name[64]`` path-budget enforcement (``<= 63`` ASCII bytes including
  ``models/`` prefix and ``.mdl`` suffix -> ``<= 18`` chars for ``models/mapire_custom/<id>/<id>.mdl``).
- Deterministic glTF meter -> Hammer Units import scale presets (default ``52.4934 HU/m``,
  plus ``48``, ``40``, ``39.3701`` metric, ``64``, ``1.0`` HU, or custom positive float).
- Strict 3-way collision validation backed by :func:`core.mesh_geometry.audit_convex_collision_hulls`
  (native Rust + Python ``float64`` parity) with **zero silent shrinkwrap**:
  1. ``explicit_hulls`` (``UCX_*`` / ``COL_*`` / ``UBX_*`` / ``USP_*`` / ``UCP_*``): hard
     convexity, closed-manifold, winding, volume, and ``<= 32`` hull-limit audit naming exact
     offending nodes on failure.
  2. ``auto_convex``: deterministic 3D convex hull with hollow-opening / concavity diagnostics.
  3. ``nonsolid`` (and ``clip_brushes``): zero ``.phy`` shrinkwrap, paired cleanly with
     embedded ``VIS_*`` blockers and ``CLIP_*`` / ``ZONE_*`` volumes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Literal, Sequence

import numpy as np

from .mesh_geometry import (
    DEFAULT_COPLANAR_TOL_HU,
    DEFAULT_MAX_CONVEX_HULLS,
    DEFAULT_MIN_HULL_VOLUME,
    DEFAULT_MIN_TRI_AREA,
    CollisionHullAuditReport,
    audit_convex_collision_hulls,
)
from .mprefab import MPREFAB_MODEL_ROOT_POSIX, validate_mprefab_asset_id
from .mprefab_scaling import MAX_STUDIOHDR_MODELNAME_LEN

CollisionModeInput = Literal["auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"]
ResolvedCollisionMode = Literal["convex", "concave", "nonsolid"]
GlbNodeRole = Literal["visual", "collision", "vis_blocker", "zone"]

# models/mapire_custom (20) + / (1) + id (N) + / (1) + id (N) + .mdl (4) = 26 + 2*N <= 63 => N <= 18.
MAX_GLB_ASSET_ID_LEN: int = (MAX_STUDIOHDR_MODELNAME_LEN - len(MPREFAB_MODEL_ROOT_POSIX) - 6) // 2

DEFAULT_GLB_SCALE_PRESET: str = "source_52"
GLB_SCALE_PRESETS: dict[str, float] = {
    "source_52": 52.4934383,  # 16 HU / ft (Empires / Source architecture scale per spec)
    "empires": 52.4934383,
    "52.49": 52.4934383,
    "grid48": 48.0,
    "48": 48.0,
    "grid40": 40.0,
    "40": 40.0,
    "metric": 39.3700787,  # 12 HU / ft (exact 1 inch = 1 HU, mapire-asset-forge metric)
    "39.37": 39.3700787,
    "grid64": 64.0,
    "64": 64.0,
    "hu": 1.0,
    "1": 1.0,
}

# Machine-readable collision validation error & warning codes
ERR_GLB_COLLISION_CONCAVE_HULL: str = "GLB_COLLISION_CONCAVE_HULL"
ERR_GLB_COLLISION_OPEN_HULL: str = "GLB_COLLISION_OPEN_HULL"
ERR_GLB_COLLISION_MIXED_WINDING: str = "GLB_COLLISION_MIXED_WINDING"
ERR_GLB_COLLISION_DEGENERATE_HULL: str = "GLB_COLLISION_DEGENERATE_HULL"
ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED: str = "GLB_COLLISION_HULL_LIMIT_EXCEEDED"
ERR_GLB_COLLISION_MISSING_EXPLICIT_HULLS: str = "GLB_COLLISION_MISSING_EXPLICIT_HULLS"
ERR_GLB_COLLISION_INVALID_MODE: str = "GLB_COLLISION_INVALID_MODE"
WARN_GLB_AUTO_CONVEX_CONCAVE: str = "GLB_AUTO_CONVEX_CONCAVE_WARNING"

_COLLISION_PREFIXES: tuple[str, ...] = ("ucx_", "col_", "ubx_", "usp_", "ucp_")
_VIS_PREFIXES: tuple[str, ...] = ("vis_", "visblocker_", "vis_blocker_")
_ZONE_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("playerclip_", "player_clip"),
    ("player_clip_", "player_clip"),
    ("clip_", "clip"),
    ("blockbullets_", "block_bullets"),
    ("block_bullets_", "block_bullets"),
    ("comm_restrict_", "comm_restrict"),
    ("nobuild_", "comm_restrict"),
    ("no_build_", "comm_restrict"),
    ("eng_restrict_", "eng_restrict"),
    ("mine_restrict_", "mine_restrict"),
    ("infantry_restrict_", "infantry_restrict"),
    ("trigger_hurt_", "trigger_hurt"),
    ("nav_avoid_", "nav_avoid"),
    ("nav_prefer_", "nav_prefer"),
    ("nav_blocker_", "nav_blocker"),
    ("zone_", "comm_restrict"),
)
_SANITIZE_ID_RE = re.compile(r"[^a-z0-9_]+")
_VALID_COLLISION_MODES = frozenset({"auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"})


@dataclass(frozen=True)
class GlbCollisionIssue:
    """Structured per-node diagnostic for a failed or warned collision hull."""

    code: str
    node_name: str
    reason: str
    hull_index: int = -1
    max_concavity_hu: float = 0.0
    open_boundary_edges: int = 0
    vertex_count: int = 0
    triangle_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "node_name": self.node_name,
            "reason": self.reason,
            "hull_index": int(self.hull_index),
            "max_concavity_hu": round(float(self.max_concavity_hu), 4),
            "open_boundary_edges": int(self.open_boundary_edges),
            "vertex_count": int(self.vertex_count),
            "triangle_count": int(self.triangle_count),
        }


class GlbCollisionValidationError(ValueError):
    """Raised when the 3-way `.glb` collision validator rejects invalid/concave collision hulls."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        issues: Sequence[GlbCollisionIssue] = (),
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.issues = tuple(issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": self.code,
            "error": str(self),
            "issues": [iss.to_dict() for iss in self.issues],
        }


@dataclass(frozen=True)
class ExplicitCollisionHullInput:
    """One explicit collision submesh (``UCX_*`` / ``COL_*``) already converted to Source Z-up HU."""

    node_name: str
    vertices_f64: np.ndarray  # (V, 3) float64
    indices_i32: np.ndarray  # (T, 3) int32


@dataclass(frozen=True)
class ConcavityHeuristicReport:
    """Heuristic analysis estimating whether a visual mesh has hollow openings or strong concavity."""

    is_strongly_concave: bool
    has_hollow_opening: bool
    visual_volume_hu3: float
    convex_hull_volume_hu3: float
    void_ratio: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_strongly_concave": bool(self.is_strongly_concave),
            "has_hollow_opening": bool(self.has_hollow_opening),
            "visual_volume_hu3": round(float(self.visual_volume_hu3), 2),
            "convex_hull_volume_hu3": round(float(self.convex_hull_volume_hu3), 2),
            "void_ratio": round(float(self.void_ratio), 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GlbCollisionValidationResult:
    """Validated collision output ready for `.smd`/`.qc` compilation & manifest emission."""

    requested_mode: str
    resolved_mode: ResolvedCollisionMode
    solid_count: int
    auto_generated: bool
    concave: bool
    vertices_f64: np.ndarray | None
    indices_i32: np.ndarray | None
    hull_tri_offsets: tuple[int, ...]
    hull_names: tuple[str, ...]
    hull_bounds_hu: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]
    audit_report: CollisionHullAuditReport | None
    warnings: tuple[GlbCollisionIssue, ...] = ()
    concavity: ConcavityHeuristicReport | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "resolved_mode": self.resolved_mode,
            "solid_count": int(self.solid_count),
            "auto_generated": bool(self.auto_generated),
            "concave": bool(self.concave),
            "hull_names": list(self.hull_names),
            "warnings": [w.to_dict() for w in self.warnings],
            "concavity": self.concavity.to_dict() if self.concavity is not None else None,
        }


# ------------------------------------------------------------------ Naming, Path Budget & Presets


def derive_glb_asset_id(raw_name_or_path: str | Path) -> str:
    """Derive a collision-resistant lowercase ASCII ``asset_id`` fitting inside ``studiohdr_t.name[64]``.

    Guarantees ``len(f"models/mapire_custom/{asset_id}/{asset_id}.mdl") <= 63`` ASCII bytes
    (``len(asset_id) <= 18``), preserving short valid names verbatim and compacting longer
    names deterministically with a 6-hex SHA-256 suffix.
    """

    text = str(raw_name_or_path or "").strip()
    if "/" in text or "\\" in text or text.lower().endswith((".glb", ".gltf", ".mprefab", ".blend")):
        stem = Path(text).stem
    else:
        stem = text
    lower = stem.lower().replace("-", "_").replace(" ", "_")
    cleaned = _SANITIZE_ID_RE.sub("_", lower).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "glb_asset"
    if cleaned[0].isdigit():
        cleaned = f"g_{cleaned}"
    if len(cleaned) <= MAX_GLB_ASSET_ID_LEN:
        return validate_mprefab_asset_id(cleaned)
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:6]
    prefix_cap = MAX_GLB_ASSET_ID_LEN - 1 - len(digest)
    prefix = cleaned[:prefix_cap].rstrip("_") or "glb"
    return validate_mprefab_asset_id(f"{prefix}_{digest}")


def validate_glb_model_path_budget(asset_id: str) -> str:
    """Validate that ``models/mapire_custom/<asset_id>/<asset_id>.mdl`` fits in ``<= 63`` ASCII bytes."""

    clean_id = validate_mprefab_asset_id(asset_id)
    full_path = f"{MPREFAB_MODEL_ROOT_POSIX}/{clean_id}/{clean_id}.mdl"
    encoded = full_path.encode("ascii")
    if len(encoded) > MAX_STUDIOHDR_MODELNAME_LEN:
        raise ValueError(
            f"Asset model path {full_path!r} is {len(encoded)} bytes, exceeding Source studiohdr_t.name[64] "
            f"limit ({MAX_STUDIOHDR_MODELNAME_LEN} bytes; max asset_id length is {MAX_GLB_ASSET_ID_LEN} chars)."
        )
    return full_path


def resolve_glb_hu_per_meter(scale_preset: str | float | int | None = None) -> tuple[str, float]:
    """Resolve a glTF scale preset name or explicit float into ``(canonical_mode_label, hu_per_meter)``."""

    if scale_preset is None:
        return DEFAULT_GLB_SCALE_PRESET, GLB_SCALE_PRESETS[DEFAULT_GLB_SCALE_PRESET]
    if isinstance(scale_preset, bool):
        raise ValueError(f"Invalid glb scale preset: {scale_preset!r}")
    if isinstance(scale_preset, (int, float)):
        val = float(scale_preset)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"hu_per_meter must be finite and positive, got {scale_preset!r}")
        for name, preset_val in GLB_SCALE_PRESETS.items():
            if not name[0].isdigit() and abs(val - preset_val) <= 1e-4:
                return name, preset_val
        return f"custom_{val:g}", val
    token = str(scale_preset).strip().lower().replace("-", "_").replace(" ", "_")
    if not token:
        return DEFAULT_GLB_SCALE_PRESET, GLB_SCALE_PRESETS[DEFAULT_GLB_SCALE_PRESET]
    if token in GLB_SCALE_PRESETS:
        val = GLB_SCALE_PRESETS[token]
        canon_map = {"source_52": "source_52", "empires": "source_52", "52.49": "source_52",
                     "metric": "metric", "39.37": "metric", "grid48": "grid48", "48": "grid48",
                     "grid40": "grid40", "40": "grid40", "grid64": "grid64", "64": "grid64",
                     "hu": "hu", "1": "hu"}
        return canon_map.get(token, token), val
    try:
        val = float(token)
    except ValueError as exc:
        valid = ("source_52", "grid48", "grid40", "metric", "grid64", "hu")
        raise ValueError(f"Unsupported glb scale preset {scale_preset!r}; expected one of {valid} or a positive float") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"hu_per_meter must be finite and positive, got {scale_preset!r}")
    return f"custom_{val:g}", val


def classify_glb_node_role(name: str | None) -> tuple[GlbNodeRole, str]:
    """Classify a glTF node/mesh name into ``('visual'|'collision'|'vis_blocker'|'zone', sub_kind)``."""

    raw = str(name or "").strip()
    low = raw.lower()
    if any(low.startswith(pref) for pref in _COLLISION_PREFIXES):
        return "collision", low.split("_", 1)[0]
    if any(low.startswith(pref) for pref in _VIS_PREFIXES):
        return "vis_blocker", "vis_blocker"
    for pref, zone_type in _ZONE_PREFIX_MAP:
        if low.startswith(pref):
            if pref == "zone_":
                rem = low[len("zone_") :]
                for sub_pref, sub_zt in _ZONE_PREFIX_MAP:
                    if sub_pref != "zone_" and rem.startswith(sub_pref.rstrip("_")):
                        return "zone", sub_zt
            return "zone", zone_type
    return "visual", "visual"


def normalize_collision_mode(mode: str | None) -> CollisionModeInput:
    """Validate and normalize a requested 3-way collision mode string."""

    key = str(mode or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "ucx": "explicit_hulls",
        "col": "explicit_hulls",
        "explicit": "explicit_hulls",
        "custom": "explicit_hulls",
        "hulls": "explicit_hulls",
        "convex": "auto_convex",
        "auto_hull": "auto_convex",
        "bbox": "auto_convex",
        "not_solid": "nonsolid",
        "no_collision": "nonsolid",
        "none": "nonsolid",
        "vmf_clip": "clip_brushes",
        "clip": "clip_brushes",
    }
    resolved = aliases.get(key, key)
    if resolved not in _VALID_COLLISION_MODES:
        raise GlbCollisionValidationError(
            ERR_GLB_COLLISION_INVALID_MODE,
            f"Unsupported collision_mode {mode!r}; expected one of {sorted(_VALID_COLLISION_MODES)}.",
        )
    return resolved  # type: ignore[return-value]


# ------------------------------------------------------------------ Deterministic 3D Convex Hull


def _aabb_box_mesh(bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    if x1 - x0 < 1.0:
        cx = 0.5 * (x0 + x1); x0, x1 = cx - 0.5, cx + 0.5
    if y1 - y0 < 1.0:
        cy = 0.5 * (y0 + y1); y0, y1 = cy - 0.5, cy + 0.5
    if z1 - z0 < 1.0:
        cz = 0.5 * (z0 + z1); z0, z1 = cz - 0.5, cz + 0.5
    verts = np.array(
        [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        dtype=np.float64,
    )
    tris = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
         [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
         [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]],
        dtype=np.int32,
    )
    return verts, tris


def _face_plane(pts: np.ndarray, a: int, b: int, c: int) -> tuple[np.ndarray, float] | None:
    n = np.cross(pts[b] - pts[a], pts[c] - pts[a])
    mag = float(np.linalg.norm(n))
    if not math.isfinite(mag) or mag <= 1e-12:
        return None
    n = n / mag
    d = float(np.dot(n, pts[a]))
    return n, d


def build_convex_hull_3d(
    points: np.ndarray,
    *,
    tol_hu: float = 1e-3,
    max_input_points: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a deterministic outward-wound closed 3D convex hull in pure NumPy ``float64``.

    Falls back cleanly to the minimal non-degenerate AABB only if the input point cloud is
    strictly planar/collinear or has fewer than 4 non-coplanar vertices.
    """

    raw = np.asarray(points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] == 0:
        raise ValueError(f"Expected non-empty (V, 3) points, got {raw.shape}")
    finite_mask = np.all(np.isfinite(raw), axis=1)
    pts = raw[finite_mask]
    if pts.shape[0] == 0:
        raise ValueError("Input point cloud contains no finite vertices")

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 1e-6 or pts.shape[0] < 4:
        return _aabb_box_mesh(bmin, bmax)

    # Quantize & deduplicate deterministically so collinear jitter stays bounded.
    quant = np.round(pts * 1e4).astype(np.int64)
    _, uniq_idx = np.unique(quant, axis=0, return_index=True)
    uniq_idx.sort()
    pts = pts[uniq_idx]

    if pts.shape[0] > max_input_points:
        # Keep extremal vertices along 26 canonical directions + evenly spaced deterministic sample.
        dirs = np.array(
            [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)],
            dtype=np.float64,
        )
        proj = pts @ dirs.T
        ext = np.unique(np.concatenate([np.argmax(proj, axis=0), np.argmin(proj, axis=0)]))
        stride_idx = np.linspace(0, pts.shape[0] - 1, max_input_points, dtype=np.int64)
        keep = np.unique(np.concatenate([ext, stride_idx]))
        pts = pts[keep]

    eps = max(float(tol_hu) * 0.25, diag * 1e-7)

    # 1) Pick initial non-degenerate tetrahedron from extremal points.
    i0 = int(np.argmin(pts[:, 0]))
    i1 = int(np.argmax(np.sum((pts - pts[i0]) ** 2, axis=1)))
    if i1 == i0:
        return _aabb_box_mesh(bmin, bmax)
    e01 = pts[i1] - pts[i0]
    e01_len = float(np.linalg.norm(e01))
    if e01_len <= eps:
        return _aabb_box_mesh(bmin, bmax)
    cross_line = np.cross(pts - pts[i0], e01)
    line_dists = np.linalg.norm(cross_line, axis=1) / e01_len
    i2 = int(np.argmax(line_dists))
    if float(line_dists[i2]) <= eps:
        return _aabb_box_mesh(bmin, bmax)

    base_n = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
    base_n /= float(np.linalg.norm(base_n))
    plane_dists = np.abs((pts - pts[i0]) @ base_n)
    i3 = int(np.argmax(plane_dists))
    if float(plane_dists[i3]) <= eps:
        return _aabb_box_mesh(bmin, bmax)

    # Orient tetrahedron outward relative to its interior centroid.
    tet_center = 0.25 * (pts[i0] + pts[i1] + pts[i2] + pts[i3])
    faces: list[tuple[int, int, int]] = []
    for a, b, c in ((i0, i1, i2), (i0, i3, i1), (i1, i3, i2), (i2, i3, i0)):
        pl = _face_plane(pts, a, b, c)
        if pl is None:
            return _aabb_box_mesh(bmin, bmax)
        n, d = pl
        if float(np.dot(n, tet_center) - d) > 0.0:
            faces.append((a, c, b))
        else:
            faces.append((a, b, c))

    # 2) Incremental conflict-driven hull expansion (always picking farthest outside point).
    max_iters = min(pts.shape[0], 512)
    for _ in range(max_iters):
        normals = np.empty((len(faces), 3), dtype=np.float64)
        offsets = np.empty((len(faces),), dtype=np.float64)
        for fi, (a, b, c) in enumerate(faces):
            pl = _face_plane(pts, a, b, c)
            if pl is None:
                return _aabb_box_mesh(bmin, bmax)
            normals[fi], offsets[fi] = pl

        # Signed distance of every point to every face: (F, N)
        dists = normals @ pts.T - offsets[:, None]
        max_per_point = dists.max(axis=0)
        best_p = int(np.argmax(max_per_point))
        if float(max_per_point[best_p]) <= eps:
            break

        visible = dists[:, best_p] > eps
        if not np.any(visible):
            break

        # Collect horizon directed edges (u, v) whose twin (v, u) is NOT in visible faces.
        vis_edge_set: set[tuple[int, int]] = set()
        kept_faces: list[tuple[int, int, int]] = []
        vis_faces: list[tuple[int, int, int]] = []
        for fi, face in enumerate(faces):
            if visible[fi]:
                vis_faces.append(face)
                a, b, c = face
                vis_edge_set.add((a, b))
                vis_edge_set.add((b, c))
                vis_edge_set.add((c, a))
            else:
                kept_faces.append(face)

        horizon: list[tuple[int, int]] = []
        for a, b, c in vis_faces:
            for u, v in ((a, b), (b, c), (c, a)):
                if (v, u) not in vis_edge_set:
                    horizon.append((u, v))

        if not horizon:
            break

        for u, v in horizon:
            if u == best_p or v == best_p or u == v:
                continue
            cand = (u, v, best_p)
            pl = _face_plane(pts, *cand)
            if pl is None:
                continue
            n, d = pl
            if float(np.dot(n, tet_center) - d) > 0.0:
                cand = (v, u, best_p)
            kept_faces.append(cand)
        faces = kept_faces

    if len(faces) < 4:
        return _aabb_box_mesh(bmin, bmax)

    used_verts = sorted({vi for f in faces for vi in f})
    remap = {old_i: new_i for new_i, old_i in enumerate(used_verts)}
    out_verts = np.ascontiguousarray(pts[used_verts], dtype=np.float64)
    out_tris = np.ascontiguousarray([[remap[a], remap[b], remap[c]] for a, b, c in faces], dtype=np.int32)

    # Final exact f64 safety audit — guarantee 100% valid convex hull output.
    audit = audit_convex_collision_hulls(out_verts, out_tris, [0, int(out_tris.shape[0])], coplanar_tol=max(tol_hu, 1e-2))
    if not audit.valid_for_vphysics:
        return _aabb_box_mesh(bmin, bmax)
    return out_verts, audit.repaired_indices


# ------------------------------------------------------------------ Concavity & Hollow-Opening Heuristic


def _signed_mesh_volume(verts_f64: np.ndarray, tris_i32: np.ndarray) -> float:
    if tris_i32.shape[0] == 0:
        return 0.0
    v0 = verts_f64[tris_i32[:, 0]]
    v1 = verts_f64[tris_i32[:, 1]]
    v2 = verts_f64[tris_i32[:, 2]]
    center = verts_f64.mean(axis=0)
    p0, p1, p2 = v0 - center, v1 - center, v2 - center
    vol6 = np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2)))
    return float(vol6 / 6.0)


def _ray_hits_any_triangle(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    max_t: float,
) -> bool:
    """Vectorized Moller-Trumbore ray-triangle hit test (pure NumPy float64)."""

    if v0.shape[0] == 0:
        return False
    pvec = np.cross(direction[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-9
    if not np.any(valid):
        return False
    inv_det = 1.0 / det[valid]
    tvec = origin[None, :] - v0[valid]
    u = np.einsum("ij,ij->i", tvec, pvec[valid]) * inv_det
    mask_u = (u >= -1e-6) & (u <= 1.0 + 1e-6)
    if not np.any(mask_u):
        return False
    qvec = np.cross(tvec[mask_u], e1[valid][mask_u])
    v = np.einsum("ij,ij->i", np.broadcast_to(direction, qvec.shape), qvec) * inv_det[mask_u]
    mask_v = (v >= -1e-6) & (u[mask_u] + v <= 1.0 + 1e-6)
    if not np.any(mask_v):
        return False
    t = np.einsum("ij,ij->i", e2[valid][mask_u][mask_v], qvec[mask_v]) * inv_det[mask_u][mask_v]
    return bool(np.any((t > 1e-4) & (t < max_t)))


def analyze_visual_mesh_concavity(
    visual_vertices_f64: np.ndarray,
    visual_indices_i32: np.ndarray,
    hull_vertices_f64: np.ndarray,
    hull_indices_i32: np.ndarray,
) -> ConcavityHeuristicReport:
    """Detect whether a visual mesh has hollow pass-through openings or strong concavity."""

    vis_vol = abs(_signed_mesh_volume(visual_vertices_f64, visual_indices_i32))
    hull_vol = abs(_signed_mesh_volume(hull_vertices_f64, hull_indices_i32))
    void_ratio = max(0.0, min(1.0, 1.0 - (vis_vol / hull_vol))) if hull_vol > 1e-3 else 0.0

    # Check if an unobstructed pass-through corridor exists through the middle of the bounding box
    # along either horizontal axis (e.g., archways, tunnels, doorways, bridges).
    bmin = visual_vertices_f64.min(axis=0)
    bmax = visual_vertices_f64.max(axis=0)
    size = bmax - bmin
    v0 = visual_vertices_f64[visual_indices_i32[:, 0]]
    e1 = visual_vertices_f64[visual_indices_i32[:, 1]] - v0
    e2 = visual_vertices_f64[visual_indices_i32[:, 2]] - v0

    has_opening = False
    if size[0] > 8.0 and size[1] > 8.0 and size[2] > 8.0:
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        for z_frac in (0.30, 0.45):
            pz = bmin[2] + size[2] * z_frac
            # Ray along +Y across X center (opening runs along Y, pillars flank left/right)
            d_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            y_span = float(size[1] + 8.0)
            if not _ray_hits_any_triangle(np.array([cx, bmin[1] - 4.0, pz]), d_y, v0, e1, e2, y_span):
                left_hit = _ray_hits_any_triangle(np.array([bmin[0] + size[0] * 0.12, bmin[1] - 4.0, pz]), d_y, v0, e1, e2, y_span)
                right_hit = _ray_hits_any_triangle(np.array([bmax[0] - size[0] * 0.12, bmin[1] - 4.0, pz]), d_y, v0, e1, e2, y_span)
                if left_hit and right_hit:
                    has_opening = True
                    break
            # Ray along +X across Y center (opening runs along X)
            d_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            x_span = float(size[0] + 8.0)
            if not _ray_hits_any_triangle(np.array([bmin[0] - 4.0, cy, pz]), d_x, v0, e1, e2, x_span):
                side_a = _ray_hits_any_triangle(np.array([bmin[0] - 4.0, bmin[1] + size[1] * 0.12, pz]), d_x, v0, e1, e2, x_span)
                side_b = _ray_hits_any_triangle(np.array([bmin[0] - 4.0, bmax[1] - size[1] * 0.12, pz]), d_x, v0, e1, e2, x_span)
                if side_a and side_b:
                    has_opening = True
                    break

    strongly_concave = has_opening or (hull_vol > 1e-3 and void_ratio >= 0.22)
    reason = ""
    if has_opening:
        reason = (
            f"Mesh appears to have a hollow pass-through opening (void ratio {void_ratio * 100:.0f}%). "
            "Auto-convex would shrinkwrap and block the opening — add UCX_*/COL_* convex collision hulls "
            "or use 'nonsolid' with VMF clip brushes."
        )
    elif strongly_concave:
        reason = (
            f"Mesh is strongly concave (approx. {void_ratio * 100:.0f}% empty volume vs. convex hull). "
            "Consider adding explicit UCX_*/COL_* convex collision hulls for accurate vehicle/infantry collision."
        )
    return ConcavityHeuristicReport(
        is_strongly_concave=strongly_concave,
        has_hollow_opening=has_opening,
        visual_volume_hu3=vis_vol,
        convex_hull_volume_hu3=hull_vol,
        void_ratio=void_ratio,
        reason=reason,
    )


# ------------------------------------------------------------------ 3-Way Collision Validator


def _validate_explicit_hulls(
    explicit_hulls: Sequence[ExplicitCollisionHullInput],
    *,
    requested_mode: str,
    max_hulls: int,
    coplanar_tol: float,
    min_tri_area: float,
    min_volume: float,
) -> GlbCollisionValidationResult:
    if not explicit_hulls:
        raise GlbCollisionValidationError(
            ERR_GLB_COLLISION_MISSING_EXPLICIT_HULLS,
            "Collision mode 'explicit_hulls' requires at least one UCX_* or COL_* collision node in the .glb.",
        )

    if len(explicit_hulls) > max_hulls:
        excess = [h.node_name for h in explicit_hulls[max_hulls : max_hulls + 6]]
        issues = [
            GlbCollisionIssue(
                code=ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED,
                node_name=h.node_name,
                hull_index=idx,
                reason=f"Exceeds Source VPhysics limit of {max_hulls} convex collision hulls (total: {len(explicit_hulls)}).",
                vertex_count=int(h.vertices_f64.shape[0]),
                triangle_count=int(h.indices_i32.shape[0]),
            )
            for idx, h in enumerate(explicit_hulls[max_hulls:], start=max_hulls)
        ]
        raise GlbCollisionValidationError(
            ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED,
            f"Collision mesh defines {len(explicit_hulls)} explicit hulls, exceeding Source VPhysics "
            f"limit ({max_hulls}). Reduce/merge hulls (excess starts at: {', '.join(excess)}).",
            issues=issues,
        )

    vert_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    offsets: list[int] = [0]
    hull_names: list[str] = []
    v_base = 0
    t_base = 0

    for h in explicit_hulls:
        v64 = np.ascontiguousarray(h.vertices_f64, dtype=np.float64)
        i32 = np.ascontiguousarray(h.indices_i32, dtype=np.int32)
        hull_names.append(h.node_name)
        vert_chunks.append(v64)
        idx_chunks.append(i32 + v_base)
        v_base += int(v64.shape[0])
        t_base += int(i32.shape[0])
        offsets.append(t_base)

    all_verts = np.ascontiguousarray(np.vstack(vert_chunks), dtype=np.float64) if vert_chunks else np.zeros((0, 3), dtype=np.float64)
    all_tris = np.ascontiguousarray(np.vstack(idx_chunks), dtype=np.int32) if idx_chunks else np.zeros((0, 3), dtype=np.int32)

    report = audit_convex_collision_hulls(
        all_verts,
        all_tris,
        offsets,
        max_hulls=int(max_hulls),
        coplanar_tol=float(coplanar_tol),
        min_tri_area=float(min_tri_area),
        min_volume=float(min_volume),
    )

    if not report.valid_for_vphysics:
        issues = []
        primary_code = ERR_GLB_COLLISION_CONCAVE_HULL
        for item in report.hulls:
            if item.is_convex:
                continue
            node_name = hull_names[item.hull_index] if item.hull_index < len(hull_names) else f"hull_{item.hull_index}"
            reasons: list[str] = []
            code = ERR_GLB_COLLISION_CONCAVE_HULL
            if item.is_zero_volume:
                code = ERR_GLB_COLLISION_DEGENERATE_HULL
                reasons.append(f"degenerate/zero volume ({item.abs_volume:.4f} HU^3)")
            if not item.is_closed:
                if code == ERR_GLB_COLLISION_CONCAVE_HULL:
                    code = ERR_GLB_COLLISION_OPEN_HULL
                reasons.append(f"open mesh ({item.open_boundary_edges} open boundary edge(s))")
            if item.has_mixed_winding:
                if code == ERR_GLB_COLLISION_CONCAVE_HULL:
                    code = ERR_GLB_COLLISION_MIXED_WINDING
                reasons.append("inconsistent/mixed triangle winding")
            if item.max_concavity_hu > coplanar_tol:
                code = ERR_GLB_COLLISION_CONCAVE_HULL
                reasons.append(f"concave ({item.max_concavity_hu:.2f} HU indent — split into convex UCX_* parts)")
            if not issues:
                primary_code = code
            issues.append(
                GlbCollisionIssue(
                    code=code,
                    node_name=node_name,
                    hull_index=item.hull_index,
                    reason="; ".join(reasons) or "invalid convex hull",
                    max_concavity_hu=item.max_concavity_hu,
                    open_boundary_edges=item.open_boundary_edges,
                    vertex_count=item.vertex_count,
                    triangle_count=item.triangle_count,
                )
            )
        summary_lines = [f"'{iss.node_name}': {iss.reason}" for iss in issues[:6]]
        raise GlbCollisionValidationError(
            primary_code,
            "Invalid explicit collision hull(s) — refusing silent shrinkwrap: " + " | ".join(summary_lines),
            issues=issues,
        )

    hull_bounds = tuple((h.bounds_min, h.bounds_max) for h in report.hulls)
    is_multi = report.hull_count > 1
    return GlbCollisionValidationResult(
        requested_mode=requested_mode,
        resolved_mode="concave" if is_multi else "convex",
        solid_count=report.hull_count,
        auto_generated=False,
        concave=is_multi,
        vertices_f64=all_verts,
        indices_i32=report.repaired_indices,
        hull_tri_offsets=tuple(offsets),
        hull_names=tuple(hull_names),
        hull_bounds_hu=hull_bounds,
        audit_report=report,
        warnings=(),
        concavity=None,
    )


def validate_glb_collision(
    visual_vertices_f64: np.ndarray,
    visual_indices_i32: np.ndarray,
    explicit_hulls: Sequence[ExplicitCollisionHullInput] = (),
    *,
    collision_mode: str = "auto",
    max_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
    coplanar_tol: float = DEFAULT_COPLANAR_TOL_HU,
    min_tri_area: float = DEFAULT_MIN_TRI_AREA,
    min_volume: float = DEFAULT_MIN_HULL_VOLUME,
    reject_concave_auto: bool = False,
) -> GlbCollisionValidationResult:
    """Execute the mandatory 3-way `.glb` collision validator (Weg 1 / Weg 2 / Weg 3)."""

    mode = normalize_collision_mode(collision_mode)

    # Weg 3: Explicitly nonsolid / VIS- & VMF-clip-guided architecture (0 .phy shrinkwrap).
    if mode in ("nonsolid", "clip_brushes"):
        return GlbCollisionValidationResult(
            requested_mode=mode,
            resolved_mode="nonsolid",
            solid_count=0,
            auto_generated=False,
            concave=False,
            vertices_f64=None,
            indices_i32=None,
            hull_tri_offsets=(0,),
            hull_names=(),
            hull_bounds_hu=(),
            audit_report=None,
            warnings=(),
            concavity=None,
        )

    # Weg 1: Explicit UCX_* / COL_* collision hulls (strict convexity + <= 32 limit, ZERO silent shrinkwrap).
    if mode == "explicit_hulls" or (mode == "auto" and len(explicit_hulls) > 0):
        return _validate_explicit_hulls(
            explicit_hulls,
            requested_mode=mode,
            max_hulls=int(max_hulls),
            coplanar_tol=float(coplanar_tol),
            min_tri_area=float(min_tri_area),
            min_volume=float(min_volume),
        )

    # Weg 2: Auto-Convex single hull for simple props (with explicit concavity/opening warning).
    vis_v = np.ascontiguousarray(visual_vertices_f64, dtype=np.float64)
    vis_i = np.ascontiguousarray(visual_indices_i32, dtype=np.int32)
    if vis_v.shape[0] < 3 or vis_i.shape[0] < 1:
        raise GlbCollisionValidationError(
            ERR_GLB_COLLISION_DEGENERATE_HULL,
            "Cannot build auto-convex collision hull: visual mesh has zero triangles.",
        )

    # Fast check: if the visual mesh is already a single valid convex hull, reuse it directly!
    direct_audit = audit_convex_collision_hulls(
        vis_v, vis_i, [0, int(vis_i.shape[0])],
        max_hulls=int(max_hulls), coplanar_tol=float(coplanar_tol),
        min_tri_area=float(min_tri_area), min_volume=float(min_volume),
    )
    if direct_audit.valid_for_vphysics and direct_audit.hull_count == 1:
        h0 = direct_audit.hulls[0]
        concavity = ConcavityHeuristicReport(False, False, h0.abs_volume, h0.abs_volume, 0.0, "")
        return GlbCollisionValidationResult(
            requested_mode=mode, resolved_mode="convex", solid_count=1, auto_generated=True, concave=False,
            vertices_f64=vis_v, indices_i32=direct_audit.repaired_indices,
            hull_tri_offsets=(0, int(vis_i.shape[0])), hull_names=("auto_convex_hull",),
            hull_bounds_hu=((h0.bounds_min, h0.bounds_max),), audit_report=direct_audit,
            warnings=(), concavity=concavity,
        )

    hull_v, hull_i = build_convex_hull_3d(vis_v, tol_hu=max(float(coplanar_tol), 1e-3))
    hull_audit = audit_convex_collision_hulls(
        hull_v, hull_i, [0, int(hull_i.shape[0])],
        max_hulls=int(max_hulls), coplanar_tol=max(float(coplanar_tol), 1e-2),
        min_tri_area=float(min_tri_area), min_volume=float(min_volume),
    )
    if not hull_audit.valid_for_vphysics or hull_audit.hull_count != 1:
        raise GlbCollisionValidationError(
            ERR_GLB_COLLISION_DEGENERATE_HULL,
            "Auto-convex collision generation failed: geometry is degenerate or zero-volume.",
        )

    concavity = analyze_visual_mesh_concavity(vis_v, vis_i, hull_v, hull_audit.repaired_indices)
    warnings: list[GlbCollisionIssue] = []
    if concavity.is_strongly_concave:
        warn = GlbCollisionIssue(
            code=WARN_GLB_AUTO_CONVEX_CONCAVE, node_name="auto_convex_hull", hull_index=0,
            reason=concavity.reason, vertex_count=int(hull_v.shape[0]), triangle_count=int(hull_i.shape[0]),
        )
        warnings.append(warn)
        if reject_concave_auto:
            raise GlbCollisionValidationError(WARN_GLB_AUTO_CONVEX_CONCAVE, concavity.reason, issues=(warn,))

    h0 = hull_audit.hulls[0]
    return GlbCollisionValidationResult(
        requested_mode=mode, resolved_mode="convex", solid_count=1, auto_generated=True, concave=False,
        vertices_f64=hull_v, indices_i32=hull_audit.repaired_indices,
        hull_tri_offsets=(0, int(hull_i.shape[0])), hull_names=("auto_convex_hull",),
        hull_bounds_hu=((h0.bounds_min, h0.bounds_max),), audit_report=hull_audit,
        warnings=tuple(warnings), concavity=concavity,
    )


__all__ = [
    "CollisionModeInput",
    "ConcavityHeuristicReport",
    "DEFAULT_GLB_SCALE_PRESET",
    "ERR_GLB_COLLISION_CONCAVE_HULL",
    "ERR_GLB_COLLISION_DEGENERATE_HULL",
    "ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED",
    "ERR_GLB_COLLISION_INVALID_MODE",
    "ERR_GLB_COLLISION_MISSING_EXPLICIT_HULLS",
    "ERR_GLB_COLLISION_MIXED_WINDING",
    "ERR_GLB_COLLISION_OPEN_HULL",
    "ExplicitCollisionHullInput",
    "GLB_SCALE_PRESETS",
    "GlbCollisionIssue",
    "GlbCollisionValidationError",
    "GlbCollisionValidationResult",
    "GlbNodeRole",
    "MAX_GLB_ASSET_ID_LEN",
    "ResolvedCollisionMode",
    "WARN_GLB_AUTO_CONVEX_CONCAVE",
    "analyze_visual_mesh_concavity",
    "build_convex_hull_3d",
    "classify_glb_node_role",
    "derive_glb_asset_id",
    "normalize_collision_mode",
    "resolve_glb_hu_per_meter",
    "validate_glb_collision",
    "validate_glb_model_path_budget",
]
