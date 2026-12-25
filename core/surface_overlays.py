"""Pure-core 4-corner ``info_overlay`` projection model & prism-side resolver (Etappe 4c.3).

Built directly on top of canonical Source ``info_overlay`` point entities (zero new scene
object types), supporting both Procedural ``ProjectState`` and VMF-Overlay scenes:
- Full lossless sync with Source 2013 VMF keyvalues: ``material``, ``BasisOrigin``,
  ``BasisNormal``, ``BasisU``, ``BasisV``, ``uv0..uv3``, ``StartU/EndU/StartV/EndV``,
  ``RenderOrder`` (``0..3``), ``fademindist``, ``fademaxdist``.
- Free 4-corner UV distortion (``corners_uv_hu``) in the ``(BasisU, BasisV)`` tangent plane
  for skewed tire tracks, conical embrasure soot stains, or perspective ground markings.
- Deterministic 3D projection-prism face matcher (:func:`resolve_overlay_prism_sides`) with
  strict normal alignment (``dot(face_normal, BasisNormal) > 0.15``), tool/water exclusion,
  and hard ``vbsp.exe`` ``OVERLAY_MAX_FACES = 64`` cap sorted by proximity.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .convex_brush_commands import ReplaceAddedEntities
from .convex_brush_uv import is_tool_material, material_basename, normalize_brush_material
from .project_state import ProjectState
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_math import fmt_vec3 as _fmt_vec3, parse_vec3_opt as _parse_vec3_opt

DEFAULT_OVERLAY_MATERIAL: str = "decals/decalstain001a"
CURATED_OVERLAY_MATERIALS: tuple[str, ...] = (
    "decals/decalstain001a",
    "decals/burn01a",
    "decals/decalgraffiti001a",
    "decals/decal_posters001a",
    "overlays/road_track",
)
OVERLAY_MAX_FACES: int = 64
OVERLAY_MIN_NORMAL_DOT: float = 0.15
DEFAULT_OVERLAY_PROJECTION_DEPTH_HU: float = 48.0
MIN_OVERLAY_SIZE_HU: float = 4.0
MAX_OVERLAY_RENDER_ORDER: int = 3

_WATER_MATERIAL_TOKENS: tuple[str, ...] = (
    "water",
    "slime",
    "lava",
    "liquids/",
    "nature/toxicslime",
)


class SurfaceOverlayError(ValueError):
    """Structured domain validation error for ``info_overlay`` operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def _fmt_num(val: float, decimals: int = 4) -> str:
    v = float(val)
    if abs(v) < 1e-6:
        return "0"
    r = round(v)
    if abs(v - r) <= 1e-5:
        return str(int(r))
    text = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _kv_ci(pairs: Iterable[tuple[str, str]] | Mapping[str, str]) -> dict[str, str]:
    items = pairs.items() if isinstance(pairs, Mapping) else pairs
    return {str(k).strip().lower(): str(v) for k, v in items}


def _norm3(v: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise SurfaceOverlayError("INVALID_VECTOR", f"Vector contains non-finite value: {v!r}")
    ln = math.sqrt(x * x + y * y + z * z)
    if ln < 1e-6:
        raise SurfaceOverlayError("ZERO_VECTOR", "Normal/basis vector cannot be zero length.")
    return (x / ln, y / ln, z / ln)


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def build_overlay_tangent_basis(
    normal: Sequence[float],
    rotation_deg: float = 0.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Construct a right-handed orthonormal ``(BasisU, BasisV, BasisNormal)`` frame rotated by *rotation_deg*."""
    n = _norm3(normal)
    # Pick deterministic world reference perpendicular to normal (world +Y on horizontal surfaces, +Z on walls)
    if abs(n[2]) > 0.9:
        ref_u = (1.0, 0.0, 0.0)
        u0_raw = (ref_u[0] - _dot3(ref_u, n) * n[0], ref_u[1] - _dot3(ref_u, n) * n[1], ref_u[2] - _dot3(ref_u, n) * n[2])
        u0 = _norm3(u0_raw)
        v0 = _norm3(_cross3(n, u0))
    else:
        u0 = _norm3(_cross3((0.0, 0.0, 1.0), n))
        v0 = _norm3(_cross3(n, u0))
    rad = math.radians(float(rotation_deg))
    c, s = math.cos(rad), math.sin(rad)
    bu = _norm3((u0[0] * c + v0[0] * s, u0[1] * c + v0[1] * s, u0[2] * c + v0[2] * s))
    bv = _norm3((-u0[0] * s + v0[0] * c, -u0[1] * s + v0[1] * c, -u0[2] * s + v0[2] * c))
    return bu, bv, n


def is_overlay_excluded_material(material: str) -> bool:
    """Return True if *material* is a Source tool texture or water surface that must never receive overlays."""
    norm = str(material or "").strip().replace("\\", "/").lower()
    if not norm:
        return True
    if is_tool_material(norm):
        return True
    base = material_basename(norm)
    if base.startswith("tools"):
        return True
    return any(tok in norm for tok in _WATER_MATERIAL_TOKENS)


def _quad_area_2d(pts: Sequence[tuple[float, float]]) -> float:
    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * abs(area2)


@dataclass(frozen=True)
class SurfaceOverlaySpec:
    """Declarative specification for placing or updating a 4-corner ``info_overlay``."""

    origin_hu: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    material: str = DEFAULT_OVERLAY_MATERIAL
    width_hu: float = 128.0
    height_hu: float = 128.0
    rotation_deg: float = 0.0
    corners_uv_hu: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    basis_u: tuple[float, float, float] | None = None
    basis_v: tuple[float, float, float] | None = None
    start_u: float = 0.0
    end_u: float = 1.0
    start_v: float = 0.0
    end_v: float = 1.0
    render_order: int = 0
    projection_depth_hu: float = DEFAULT_OVERLAY_PROJECTION_DEPTH_HU
    fademindist: float = -1.0
    fademaxdist: float = 0.0
    targetname: str = ""
    entity_id: str | None = None

    def normalized(self) -> "SurfaceOverlaySpec":
        if len(self.origin_hu) != 3:
            raise SurfaceOverlayError("INVALID_ORIGIN", "origin_hu must be [x, y, z].")
        orig = (float(self.origin_hu[0]), float(self.origin_hu[1]), float(self.origin_hu[2]))
        if not all(math.isfinite(c) for c in orig):
            raise SurfaceOverlayError("INVALID_ORIGIN", "origin_hu contains non-finite coordinates.")
        mat = normalize_brush_material(self.material or DEFAULT_OVERLAY_MATERIAL)
        w = float(self.width_hu)
        h = float(self.height_hu)
        rot = float(self.rotation_deg)
        su, eu, sv, ev = float(self.start_u), float(self.end_u), float(self.start_v), float(self.end_v)
        depth = float(self.projection_depth_hu)
        fmin, fmax = float(self.fademindist), float(self.fademaxdist)
        if not all(math.isfinite(v) for v in (w, h, rot, su, eu, sv, ev, depth, fmin, fmax)):
            raise SurfaceOverlayError("INVALID_PARAMS", "Numeric info_overlay parameters must be finite.")
        if w < MIN_OVERLAY_SIZE_HU or h < MIN_OVERLAY_SIZE_HU:
            raise SurfaceOverlayError("INVALID_SIZE", f"width_hu/height_hu must be >= {MIN_OVERLAY_SIZE_HU} HU.")
        if depth < 2.0 or depth > 1024.0:
            raise SurfaceOverlayError("INVALID_DEPTH", "projection_depth_hu must be in [2, 1024] HU.")
        ro = max(0, min(MAX_OVERLAY_RENDER_ORDER, int(self.render_order)))

        if self.basis_u is not None and self.basis_v is not None:
            bn = _norm3(self.normal)
            bu = _norm3(self.basis_u)
            bv = _norm3(self.basis_v)
        else:
            bu, bv, bn = build_overlay_tangent_basis(self.normal, rot)

        if self.corners_uv_hu is not None:
            if len(self.corners_uv_hu) != 4:
                raise SurfaceOverlayError("INVALID_CORNERS", "corners_uv_hu must have exactly 4 [u, v] pairs.")
            corners = tuple((round(float(c[0]), 4), round(float(c[1]), 4)) for c in self.corners_uv_hu)
            if not all(math.isfinite(c[0]) and math.isfinite(c[1]) for c in corners):
                raise SurfaceOverlayError("INVALID_CORNERS", "corners_uv_hu contains non-finite values.")
            if _quad_area_2d(corners) < 1.0:
                raise SurfaceOverlayError("DEGENERATE_CORNERS", "corners_uv_hu forms a degenerate (< 1 HU^2) quad.")
        else:
            hw, hh = 0.5 * w, 0.5 * h
            corners = ((-hw, -hh), (-hw, hh), (hw, hh), (hw, -hh))

        return SurfaceOverlaySpec(
            origin_hu=(round(orig[0], 4), round(orig[1], 4), round(orig[2], 4)),
            normal=bn,
            material=mat,
            width_hu=round(w, 4),
            height_hu=round(h, 4),
            rotation_deg=round(rot, 4),
            corners_uv_hu=corners,  # type: ignore[arg-type]
            basis_u=bu,
            basis_v=bv,
            start_u=round(su, 5),
            end_u=round(eu, 5),
            start_v=round(sv, 5),
            end_v=round(ev, 5),
            render_order=ro,
            projection_depth_hu=round(depth, 3),
            fademindist=round(fmin, 2),
            fademaxdist=round(fmax, 2),
            targetname=str(self.targetname or "").strip(),
            entity_id=str(self.entity_id).strip() if self.entity_id else None,
        )


@dataclass(frozen=True)
class ResolvedSurfaceOverlay:
    """Lossless parsed 3D projection frame & corners of any Source ``info_overlay`` entity."""

    entity_id: str
    material: str
    basis_origin: tuple[float, float, float]
    basis_normal: tuple[float, float, float]
    basis_u: tuple[float, float, float]
    basis_v: tuple[float, float, float]
    corners_uv_hu: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    world_corners_hu: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    start_u: float = 0.0
    end_u: float = 1.0
    start_v: float = 0.0
    end_v: float = 1.0
    render_order: int = 0
    projection_depth_hu: float = DEFAULT_OVERLAY_PROJECTION_DEPTH_HU
    sides_ids: tuple[int, ...] = ()

    @property
    def bounds_min(self) -> tuple[float, float, float]:
        d = self.projection_depth_hu
        nx, ny, nz = abs(self.basis_normal[0]) * d, abs(self.basis_normal[1]) * d, abs(self.basis_normal[2]) * d
        return (
            min(p[0] for p in self.world_corners_hu) - nx,
            min(p[1] for p in self.world_corners_hu) - ny,
            min(p[2] for p in self.world_corners_hu) - nz,
        )

    @property
    def bounds_max(self) -> tuple[float, float, float]:
        d = self.projection_depth_hu
        nx, ny, nz = abs(self.basis_normal[0]) * d, abs(self.basis_normal[1]) * d, abs(self.basis_normal[2]) * d
        return (
            max(p[0] for p in self.world_corners_hu) + nx,
            max(p[1] for p in self.world_corners_hu) + ny,
            max(p[2] for p in self.world_corners_hu) + nz,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "material": self.material,
            "basis_origin": [round(v, 3) for v in self.basis_origin],
            "basis_normal": [round(v, 5) for v in self.basis_normal],
            "basis_u": [round(v, 5) for v in self.basis_u],
            "basis_v": [round(v, 5) for v in self.basis_v],
            "corners_uv_hu": [[round(c[0], 3), round(c[1], 3)] for c in self.corners_uv_hu],
            "world_corners_hu": [[round(c[0], 3), round(c[1], 3), round(c[2], 3)] for c in self.world_corners_hu],
            "start_u": self.start_u,
            "end_u": self.end_u,
            "start_v": self.start_v,
            "end_v": self.end_v,
            "render_order": int(self.render_order),
            "projection_depth_hu": round(self.projection_depth_hu, 3),
            "sides_ids": list(self.sides_ids),
        }


def surface_overlay_to_keyvalues(spec: SurfaceOverlaySpec) -> tuple[tuple[str, str], ...]:
    """Serialize *spec* into exact Source 2013 ``info_overlay`` VMF keyvalues."""
    cfg = spec.normalized()
    assert cfg.basis_u is not None and cfg.basis_v is not None and cfg.corners_uv_hu is not None
    kvs: list[tuple[str, str]] = [
        ("material", cfg.material),
        ("BasisOrigin", _fmt_vec3(cfg.origin_hu, decimals=4)),
        ("BasisNormal", _fmt_vec3(cfg.normal, decimals=6)),
        ("BasisU", _fmt_vec3(cfg.basis_u, decimals=6)),
        ("BasisV", _fmt_vec3(cfg.basis_v, decimals=6)),
        ("uv0", _fmt_vec3((cfg.corners_uv_hu[0][0], cfg.corners_uv_hu[0][1], 0.0), decimals=4)),
        ("uv1", _fmt_vec3((cfg.corners_uv_hu[1][0], cfg.corners_uv_hu[1][1], 0.0), decimals=4)),
        ("uv2", _fmt_vec3((cfg.corners_uv_hu[2][0], cfg.corners_uv_hu[2][1], 0.0), decimals=4)),
        ("uv3", _fmt_vec3((cfg.corners_uv_hu[3][0], cfg.corners_uv_hu[3][1], 0.0), decimals=4)),
        ("StartU", _fmt_num(cfg.start_u, 5)),
        ("EndU", _fmt_num(cfg.end_u, 5)),
        ("StartV", _fmt_num(cfg.start_v, 5)),
        ("EndV", _fmt_num(cfg.end_v, 5)),
        ("RenderOrder", str(int(cfg.render_order))),
        ("fademindist", _fmt_num(cfg.fademindist, 2)),
        ("fademaxdist", _fmt_num(cfg.fademaxdist, 2)),
    ]
    if abs(cfg.projection_depth_hu - DEFAULT_OVERLAY_PROJECTION_DEPTH_HU) > 1e-3:
        kvs.append(("_mapire_proj_depth_hu", _fmt_num(cfg.projection_depth_hu, 3)))
    if cfg.targetname:
        kvs.append(("targetname", cfg.targetname))
    return tuple(kvs)


def _safe_float(raw: str | None, default: float) -> float:
    try:
        v = float(str(raw or "").strip())
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def parse_surface_overlay_from_kvs(
    entity_id: str,
    origin: tuple[float, float, float],
    keyvalues: Iterable[tuple[str, str]] | Mapping[str, str],
) -> ResolvedSurfaceOverlay | None:
    """Losslessly parse any ``info_overlay`` (Mapire or loaded base-VMF) into 3D corners & basis."""
    ci = _kv_ci(keyvalues)
    mat = str(ci.get("material", "") or "").strip() or DEFAULT_OVERLAY_MATERIAL
    bo = _parse_vec3_opt(ci.get("basisorigin", "")) or (float(origin[0]), float(origin[1]), float(origin[2]))
    bn_raw = _parse_vec3_opt(ci.get("basisnormal", "")) or (0.0, 0.0, 1.0)
    try:
        bn = _norm3(bn_raw)
    except SurfaceOverlayError:
        bn = (0.0, 0.0, 1.0)

    bu_raw = _parse_vec3_opt(ci.get("basisu", ""))
    bv_raw = _parse_vec3_opt(ci.get("basisv", ""))
    try:
        if bu_raw is not None and bv_raw is not None:
            bu = _norm3(bu_raw)
            bv = _norm3(bv_raw)
        else:
            bu, bv, bn = build_overlay_tangent_basis(bn, 0.0)
    except SurfaceOverlayError:
        bu, bv, bn = build_overlay_tangent_basis(bn, 0.0)

    default_uvs = ((-64.0, -64.0, 0.0), (-64.0, 64.0, 0.0), (64.0, 64.0, 0.0), (64.0, -64.0, 0.0))
    uv_pts: list[tuple[float, float, float]] = []
    for i in range(4):
        parsed = _parse_vec3_opt(ci.get(f"uv{i}", ""))
        uv_pts.append(parsed if parsed is not None else default_uvs[i])

    world_pts: list[tuple[float, float, float]] = []
    for u, v, w in uv_pts:
        world_pts.append(
            (
                bo[0] + u * bu[0] + v * bv[0] + w * bn[0],
                bo[1] + u * bu[1] + v * bv[1] + w * bn[1],
                bo[2] + u * bu[2] + v * bv[2] + w * bn[2],
            )
        )

    sides_raw = str(ci.get("sides", "") or "").strip()
    sides_ids: list[int] = []
    for tok in sides_raw.split():
        try:
            sides_ids.append(int(tok))
        except ValueError:
            continue

    ro = max(0, min(MAX_OVERLAY_RENDER_ORDER, int(round(_safe_float(ci.get("renderorder"), 0.0)))))
    depth = max(2.0, min(1024.0, _safe_float(ci.get("_mapire_proj_depth_hu"), DEFAULT_OVERLAY_PROJECTION_DEPTH_HU)))

    return ResolvedSurfaceOverlay(
        entity_id=str(entity_id),
        material=mat,
        basis_origin=bo,
        basis_normal=bn,
        basis_u=bu,
        basis_v=bv,
        corners_uv_hu=(uv_pts[0], uv_pts[1], uv_pts[2], uv_pts[3]),
        world_corners_hu=(world_pts[0], world_pts[1], world_pts[2], world_pts[3]),
        start_u=_safe_float(ci.get("startu"), 0.0),
        end_u=_safe_float(ci.get("endu"), 1.0),
        start_v=_safe_float(ci.get("startv"), 0.0),
        end_v=_safe_float(ci.get("endv"), 1.0),
        render_order=ro,
        projection_depth_hu=depth,
        sides_ids=tuple(sides_ids),
    )


def update_overlay_corner_world_kvs(
    entity_id: str,
    origin: tuple[float, float, float],
    keyvalues: Sequence[tuple[str, str]],
    corner_index: int,
    new_world_pt: Sequence[float],
) -> tuple[tuple[str, str], ...]:
    """Project *new_world_pt* into ``(BasisU, BasisV)`` and return updated ``uv{corner_index}`` KVs."""
    idx = int(corner_index)
    if idx < 0 or idx > 3:
        raise SurfaceOverlayError("INVALID_CORNER_INDEX", f"corner_index must be 0..3, got {idx}.")
    ov = parse_surface_overlay_from_kvs(entity_id, origin, keyvalues)
    if ov is None:
        raise SurfaceOverlayError("INVALID_OVERLAY", f"Could not parse info_overlay {entity_id!r}.")
    dx = float(new_world_pt[0]) - ov.basis_origin[0]
    dy = float(new_world_pt[1]) - ov.basis_origin[1]
    dz = float(new_world_pt[2]) - ov.basis_origin[2]
    nu = _dot3((dx, dy, dz), ov.basis_u)
    nv = _dot3((dx, dy, dz), ov.basis_v)
    new_corners = [(c[0], c[1]) for c in ov.corners_uv_hu]
    new_corners[idx] = (round(nu, 4), round(nv, 4))
    if _quad_area_2d(new_corners) < 1.0:
        raise SurfaceOverlayError("DEGENERATE_CORNERS", "Corner move collapses overlay quad below 1 HU^2.")
    key_name = f"uv{idx}"
    new_val = _fmt_vec3((nu, nv, 0.0), decimals=4)
    out: list[tuple[str, str]] = []
    replaced = False
    for k, v in keyvalues:
        kl = str(k).strip().lower()
        if kl == "sides":
            continue  # Clear cached sides so export rebinds freshly
        if kl == key_name:
            out.append((str(k), new_val))
            replaced = True
        else:
            out.append((str(k), str(v)))
    if not replaced:
        out.append((key_name, new_val))
    return tuple(out)


def _next_overlay_entity_id(existing: Sequence[AddedEntity]) -> str:
    used = {e.entity_id for e in existing}
    idx = len(existing) + 1
    while f"ov_{idx:04d}" in used:
        idx += 1
    return f"ov_{idx:04d}"


@dataclass(frozen=True)
class SurfaceOverlayActionResult:
    """Result of placing or updating a canonical ``info_overlay``."""

    entity_id: str
    updated_existing: bool
    overlay: ResolvedSurfaceOverlay

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "updated_existing": bool(self.updated_existing),
            "overlay": self.overlay.to_dict(),
        }


def place_or_update_surface_overlay_collections(
    added_entities: Sequence[AddedEntity],
    spec: SurfaceOverlaySpec,
) -> tuple[tuple[AddedEntity, ...], SurfaceOverlayActionResult]:
    """Place a new ``info_overlay`` or update an existing ``AddedEntity`` by ``spec.entity_id``."""
    cfg = spec.normalized()
    kvs = surface_overlay_to_keyvalues(cfg)
    cur = list(added_entities)
    updated = False

    if cfg.entity_id:
        for i, ent in enumerate(cur):
            if ent.entity_id == cfg.entity_id:
                if ent.classname.strip().lower() != "info_overlay":
                    raise SurfaceOverlayError(
                        "WRONG_ENTITY_CLASS",
                        f"Entity {cfg.entity_id!r} is {ent.classname!r}, not 'info_overlay'.",
                    )
                cur[i] = replace(ent, origin=cfg.origin_hu, angles=(0.0, 0.0, 0.0), keyvalues=kvs)
                eid = ent.entity_id
                updated = True
                break
        else:
            eid = cfg.entity_id
            cur.append(
                AddedEntity(
                    entity_id=eid, classname="info_overlay", origin=cfg.origin_hu,
                    angles=(0.0, 0.0, 0.0), keyvalues=kvs, kind="entity",
                )
            )
    else:
        eid = _next_overlay_entity_id(cur)
        cur.append(
            AddedEntity(
                entity_id=eid, classname="info_overlay", origin=cfg.origin_hu,
                angles=(0.0, 0.0, 0.0), keyvalues=kvs, kind="entity",
            )
        )

    parsed = parse_surface_overlay_from_kvs(eid, cfg.origin_hu, kvs)
    assert parsed is not None
    return tuple(cur), SurfaceOverlayActionResult(entity_id=eid, updated_existing=updated, overlay=parsed)


def place_or_update_surface_overlay_for_vmf(
    doc: VmfOverlayDocument,
    spec: SurfaceOverlaySpec,
    *,
    base_hammer_id: int | None = None,
) -> tuple[VmfOverlayDocument, SurfaceOverlayActionResult]:
    """Place or update an ``info_overlay`` on a :class:`VmfOverlayDocument` (1 atomic Undo)."""
    cfg = spec.normalized()
    kvs = surface_overlay_to_keyvalues(cfg)
    if base_hammer_id is not None:
        kv_dict = dict(kvs)
        kv_dict["sides"] = ""  # Force fresh auto-sides binding on export
        nxt = doc.with_entity_move(int(base_hammer_id), origin=cfg.origin_hu).with_entity_kv(
            int(base_hammer_id), kv_dict
        )
        eid = cfg.entity_id or f"vmf_ent:{int(base_hammer_id)}"
        parsed = parse_surface_overlay_from_kvs(eid, cfg.origin_hu, kvs)
        assert parsed is not None
        return nxt, SurfaceOverlayActionResult(entity_id=eid, updated_existing=True, overlay=parsed)

    nxt_added, res = place_or_update_surface_overlay_collections(doc.added_entities, cfg)
    return replace(doc, added_entities=nxt_added), res


def place_or_update_surface_overlay_for_procedural(
    state: ProjectState,
    spec: SurfaceOverlaySpec,
) -> tuple[ReplaceAddedEntities, ProjectState, SurfaceOverlayActionResult]:
    """Place or update an ``info_overlay`` on a procedural :class:`ProjectState` (1 atomic Undo)."""
    nxt_added, res = place_or_update_surface_overlay_collections(state.added_entities, spec)
    cmd = ReplaceAddedEntities(nxt_added)
    return cmd, cmd.apply(state), res


# ---------------------------------------------------------------------------
# Pure-Core 3D Projection Prism <-> Face Polygon Matcher (VBSP <= 64 Sides Cap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OverlaySideCandidate:
    """One exportable brush or displacement face eligible to receive an ``info_overlay``."""

    side_id: int
    material: str
    normal: tuple[float, float, float]
    vertices_xyz: tuple[tuple[float, float, float], ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    is_displacement: bool = False


def _polys_overlap_2d_sat(poly_a: np.ndarray, poly_b: np.ndarray, eps: float = 1e-4) -> bool:
    """Exact 2D Separating Axis Theorem intersection test between two convex/simple polygons."""
    if poly_a.shape[0] < 3 or poly_b.shape[0] < 3:
        return False
    # Fast 2D AABB rejection
    if (
        float(poly_a[:, 0].max()) < float(poly_b[:, 0].min()) - eps
        or float(poly_b[:, 0].max()) < float(poly_a[:, 0].min()) - eps
        or float(poly_a[:, 1].max()) < float(poly_b[:, 1].min()) - eps
        or float(poly_b[:, 1].max()) < float(poly_a[:, 1].min()) - eps
    ):
        return False

    for poly in (poly_a, poly_b):
        n = int(poly.shape[0])
        for i in range(n):
            p0 = poly[i]
            p1 = poly[(i + 1) % n]
            ex, ey = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            elen = math.hypot(ex, ey)
            if elen < 1e-7:
                continue
            ax, ay = -ey / elen, ex / elen
            proj_a = poly_a[:, 0] * ax + poly_a[:, 1] * ay
            proj_b = poly_b[:, 0] * ax + poly_b[:, 1] * ay
            if float(proj_a.max()) < float(proj_b.min()) - eps or float(proj_b.max()) < float(proj_a.min()) - eps:
                return False
    return True


def _clip_polygon_to_slab(pts_uvn: np.ndarray, depth_hu: float) -> np.ndarray:
    """Clip a 3D polygon in ``(u, v, n)`` coordinates to the slab ``-depth_hu <= n <= +depth_hu``."""
    out = pts_uvn
    for sign in (1.0, -1.0):
        if out.shape[0] < 3:
            return np.zeros((0, 3), dtype=np.float64)
        clipped: list[np.ndarray] = []
        k = int(out.shape[0])
        for i in range(k):
            a = out[i]
            b = out[(i + 1) % k]
            da = float(sign * a[2]) - depth_hu
            db = float(sign * b[2]) - depth_hu
            in_a = da <= 1e-5
            in_b = db <= 1e-5
            if in_a and in_b:
                clipped.append(b)
            elif in_a and not in_b:
                t = da / (da - db) if abs(da - db) > 1e-12 else 0.0
                clipped.append(a + t * (b - a))
            elif not in_a and in_b:
                t = da / (da - db) if abs(da - db) > 1e-12 else 0.0
                clipped.append(a + t * (b - a))
                clipped.append(b)
        out = np.asarray(clipped, dtype=np.float64).reshape(-1, 3) if clipped else np.zeros((0, 3), dtype=np.float64)
    return out


def resolve_overlay_prism_sides(
    overlay: ResolvedSurfaceOverlay,
    candidates: Sequence[OverlaySideCandidate],
    *,
    max_faces: int = OVERLAY_MAX_FACES,
    min_normal_dot: float = OVERLAY_MIN_NORMAL_DOT,
) -> tuple[int, ...]:
    """Match all valid co-oriented brush/displacement ``side_id``s intersecting *overlay*'s 3D prism.

    Strictly filters out tool & water materials, enforces ``dot(normal, BasisNormal) > 0.15``,
    orders hits deterministically by proximity to ``BasisOrigin``, and caps at ``<= 64`` sides.
    """
    cap = max(1, min(OVERLAY_MAX_FACES, int(max_faces)))
    ov_min, ov_max = overlay.bounds_min, overlay.bounds_max
    bo = np.array(overlay.basis_origin, dtype=np.float64)
    bu = np.array(overlay.basis_u, dtype=np.float64)
    bv = np.array(overlay.basis_v, dtype=np.float64)
    bn = np.array(overlay.basis_normal, dtype=np.float64)
    depth = float(overlay.projection_depth_hu)
    quad_uv = np.array([[c[0], c[1]] for c in overlay.corners_uv_hu], dtype=np.float64)
    q_center_uv = quad_uv.mean(axis=0)

    scored: list[tuple[float, float, int]] = []
    seen_sids: set[int] = set()
    for cand in candidates:
        if cand.side_id in seen_sids:
            continue
        if is_overlay_excluded_material(cand.material):
            continue
        ndot = _dot3(cand.normal, overlay.basis_normal)
        if ndot <= float(min_normal_dot):
            continue
        # Fast world AABB rejection
        if (
            cand.bounds_max[0] < ov_min[0] - 0.5
            or cand.bounds_min[0] > ov_max[0] + 0.5
            or cand.bounds_max[1] < ov_min[1] - 0.5
            or cand.bounds_min[1] > ov_max[1] + 0.5
            or cand.bounds_max[2] < ov_min[2] - 0.5
            or cand.bounds_min[2] > ov_max[2] + 0.5
        ):
            continue
        if len(cand.vertices_xyz) < 3:
            continue
        pts = np.asarray(cand.vertices_xyz, dtype=np.float64).reshape(-1, 3)
        rel = pts - bo
        uvn = np.column_stack((rel @ bu, rel @ bv, rel @ bn))
        if cand.is_displacement:
            # Check overlay normal slab against full displaced 3D AABB, then 2D SAT on ordered base quad.
            b0, b1 = cand.bounds_min, cand.bounds_max
            corners8 = np.array(
                [
                    [cx, cy, cz]
                    for cx in (b0[0], b1[0])
                    for cy in (b0[1], b1[1])
                    for cz in (b0[2], b1[2])
                ],
                dtype=np.float64,
            )
            n_proj = (corners8 - bo) @ bn
            if float(n_proj.max()) < -depth - 0.5 or float(n_proj.min()) > depth + 0.5:
                continue
            face_uv = uvn[:, :2]
            dist_n = 0.0 if (float(n_proj.min()) <= 0.0 <= float(n_proj.max())) else float(min(abs(n_proj.min()), abs(n_proj.max())))
        else:
            if float(uvn[:, 2].max()) < -depth - 0.5 or float(uvn[:, 2].min()) > depth + 0.5:
                continue
            clipped = _clip_polygon_to_slab(uvn, depth)
            if clipped.shape[0] < 3:
                continue
            face_uv = clipped[:, :2]
            dist_n = float(abs(uvn[:, 2].mean()))

        if not _polys_overlap_2d_sat(quad_uv, face_uv):
            continue

        seen_sids.add(int(cand.side_id))
        f_center_uv = face_uv.mean(axis=0)
        dist_uv = float(math.hypot(f_center_uv[0] - q_center_uv[0], f_center_uv[1] - q_center_uv[1]))
        scored.append((math.hypot(dist_uv, dist_n), -ndot, int(cand.side_id)))

    scored.sort(key=lambda row: (round(row[0], 4), round(row[1], 5), row[2]))
    return tuple(row[2] for row in scored[:cap])


__all__ = [
    "CURATED_OVERLAY_MATERIALS",
    "DEFAULT_OVERLAY_MATERIAL",
    "DEFAULT_OVERLAY_PROJECTION_DEPTH_HU",
    "MAX_OVERLAY_RENDER_ORDER",
    "MIN_OVERLAY_SIZE_HU",
    "OVERLAY_MAX_FACES",
    "OVERLAY_MIN_NORMAL_DOT",
    "OverlaySideCandidate",
    "ResolvedSurfaceOverlay",
    "SurfaceOverlayActionResult",
    "SurfaceOverlayError",
    "SurfaceOverlaySpec",
    "build_overlay_tangent_basis",
    "is_overlay_excluded_material",
    "parse_surface_overlay_from_kvs",
    "place_or_update_surface_overlay_collections",
    "place_or_update_surface_overlay_for_procedural",
    "place_or_update_surface_overlay_for_vmf",
    "resolve_overlay_prism_sides",
    "surface_overlay_to_keyvalues",
    "update_overlay_corner_world_kvs",
]
