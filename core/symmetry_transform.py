"""Centralized mathematically watertight 4-way symmetry engine (Mapire 3.2 Etappe 7A).

Single pure-core source of truth for ``symmetry_mode`` in
``("none", "point_180", "mirror_x", "mirror_y")`` across terrain polygons/polylines,
3D :class:`ConvexBrush` solids (guaranteed outward normals & 0 inside-out solids),
brush entities (``func_door`` / ``func_movelinear`` ``movedir`` & origins), point
entities, ``.mprefab`` instances, and 4-corner ``info_overlay`` basis/UV quads.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord
from .convex_brush import ConvexBrush
from .scene.vmf_balance_audit import VmfMirrorAxis
from .scene.vmf_math import fmt_vec3 as _fmt_vec3, normalize_angle_deg, parse_vec3_opt as _parse_vec3_opt
from .scene.vmf_symmetry_math import mirror_angles_3d, rewrite_mirrored_connections, rewrite_mirrored_link_keyvalues

SymmetryTransformMode = Literal["none", "point_180", "mirror_x", "mirror_y"]
VALID_SYMMETRY_MODES: frozenset[str] = frozenset(("none", "point_180", "mirror_x", "mirror_y"))

_SYMMETRY_ALIASES: dict[str, SymmetryTransformMode] = {
    "": "none", "none": "none", "off": "none", "false": "none", "0": "none",
    "point_180": "point_180", "point180": "point_180", "180": "point_180", "rot_180": "point_180",
    "mirror_x": "mirror_x", "mirrorx": "mirror_x", "x": "mirror_x",
    "mirror_y": "mirror_y", "mirrory": "mirror_y", "y": "mirror_y",
}


def normalize_symmetry_mode(
    raw: Any = None, *, mirror_180: bool = False, mirror: bool = False, fallback_axis: Any | None = None,
) -> SymmetryTransformMode:
    """Resolve an explicit ``symmetry_mode`` or legacy ``mirror_180``/``mirror`` flag."""
    if raw is not None and str(raw).strip():
        token = str(raw).strip().lower()
        if token in _SYMMETRY_ALIASES:
            return _SYMMETRY_ALIASES[token]
        raise ValueError(f"Unsupported symmetry_mode {raw!r}; expected one of {sorted(VALID_SYMMETRY_MODES)}.")
    if mirror_180:
        return "point_180"
    if mirror:
        if fallback_axis is not None and getattr(fallback_axis, "enabled", True):
            axis_mode = str(getattr(fallback_axis, "mode", "") or "").strip().lower()
            if axis_mode in _SYMMETRY_ALIASES and _SYMMETRY_ALIASES[axis_mode] != "none":
                return _SYMMETRY_ALIASES[axis_mode]
        return "point_180"
    return "none"


def resolve_step_symmetry_mode(step: Mapping[str, Any], *, fallback_axis: Any | None = None) -> SymmetryTransformMode:
    """Extract canonical ``SymmetryTransformMode`` from a batch operation mapping."""
    return normalize_symmetry_mode(
        step.get("symmetry_mode"),
        mirror_180=bool(step.get("mirror_180", False)),
        mirror=bool(step.get("mirror", False)),
        fallback_axis=fallback_axis,
    )


def is_reflection_symmetry(mode: SymmetryTransformMode) -> bool:
    """Return True for improper reflections (``det = -1``) that reverse polygon handedness."""
    return mode in ("mirror_x", "mirror_y")


def symmetry_mode_to_axis(
    mode: SymmetryTransformMode,
    *,
    center_x: float = 0.0,
    center_y: float = 0.0,
    swap_faction: bool = True,
) -> VmfMirrorAxis | None:
    """Convert a 4-way ``SymmetryTransformMode`` into an active :class:`VmfMirrorAxis`."""
    if mode == "none":
        return None
    return VmfMirrorAxis(
        enabled=True,
        mode=mode,
        center_x=float(center_x),
        center_y=float(center_y),
        angle_deg=90.0 if mode == "mirror_x" else 0.0,
        swap_faction=bool(swap_faction),
    )


def symmetry_matrix_3x3(mode: SymmetryTransformMode) -> np.ndarray:
    """Return exact 3x3 orthogonal matrix for *mode* (``det = -1`` for mirror_x/y)."""
    if mode == "mirror_x":
        return np.diag([-1.0, 1.0, 1.0])
    if mode == "mirror_y":
        return np.diag([1.0, -1.0, 1.0])
    if mode == "point_180":
        return np.diag([-1.0, -1.0, 1.0])
    return np.eye(3, dtype=np.float64)


def transform_point_xy(
    x: float, y: float, mode: SymmetryTransformMode, *, center_x: float = 0.0, center_y: float = 0.0,
) -> tuple[float, float]:
    """Transform 2D point ``(x, y)`` around ``(center_x, center_y)`` under *mode*."""
    dx, dy = float(x) - float(center_x), float(y) - float(center_y)
    if mode == "mirror_x":
        return (round(float(center_x) - dx, 4), round(float(y), 4))
    if mode == "mirror_y":
        return (round(float(x), 4), round(float(center_y) - dy, 4))
    if mode == "point_180":
        return (round(float(center_x) - dx, 4), round(float(center_y) - dy, 4))
    return (round(float(x), 4), round(float(y), 4))


def transform_point_xyz(
    xyz: Sequence[float], mode: SymmetryTransformMode, *, center_x: float = 0.0, center_y: float = 0.0,
) -> tuple[float, float, float]:
    """Transform 3D point ``(x, y, z)`` preserving Z."""
    mx, my = transform_point_xy(float(xyz[0]), float(xyz[1]), mode, center_x=center_x, center_y=center_y)
    return (mx, my, round(float(xyz[2]), 4))


def transform_polygon_xy(
    points_xy: Sequence[tuple[float, float]], mode: SymmetryTransformMode, *, center_x: float = 0.0, center_y: float = 0.0,
) -> list[tuple[float, float]]:
    """Transform a 2D polygon and reverse vertex winding on reflections to keep CCW orientation."""
    out = [transform_point_xy(px, py, mode, center_x=center_x, center_y=center_y) for px, py in points_xy]
    if is_reflection_symmetry(mode) and len(out) >= 3:
        out.reverse()
    return out


def transform_polyline_xyz(
    points: Sequence[tuple[float, float, float | None]], mode: SymmetryTransformMode, *, center_x: float = 0.0, center_y: float = 0.0,
) -> list[tuple[float, float, float | None]]:
    """Transform a 2D/3D polyline preserving point traversal order and optional Z."""
    out: list[tuple[float, float, float | None]] = []
    for pt in points:
        mx, my = transform_point_xy(pt[0], pt[1], mode, center_x=center_x, center_y=center_y)
        out.append((mx, my, pt[2] if len(pt) >= 3 else None))
    return out


def transform_yaw_deg(yaw_deg: float, mode: SymmetryTransformMode) -> float:
    """Transform a Source Engine yaw angle (degrees) under *mode*."""
    y = float(yaw_deg)
    if mode == "mirror_x":
        return round(normalize_angle_deg(180.0 - y), 4)
    if mode == "mirror_y":
        return round(normalize_angle_deg(-y), 4)
    if mode == "point_180":
        return round(normalize_angle_deg(y + 180.0), 4)
    return round(normalize_angle_deg(y), 4)


def transform_angles_3d(angles_pyr: Sequence[float], mode: SymmetryTransformMode) -> tuple[float, float, float]:
    """Transform full 3D Source ``QAngle(pitch, yaw, roll)`` under *mode*."""
    axis = symmetry_mode_to_axis(mode)
    if axis is None:
        return (round(float(angles_pyr[0]), 4), round(normalize_angle_deg(float(angles_pyr[1])), 4), round(float(angles_pyr[2]), 4))
    return mirror_angles_3d(angles_pyr, axis)


def _source_angles_to_forward(pitch_deg: float, yaw_deg: float) -> tuple[float, float, float]:
    p, y = math.radians(float(pitch_deg)), math.radians(float(yaw_deg))
    cp = math.cos(p)
    return (cp * math.cos(y), cp * math.sin(y), -math.sin(p))


def _forward_to_source_angles(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    ln = math.sqrt(vx * vx + vy * vy + vz * vz)
    if ln <= 1e-9:
        return (0.0, 0.0, 0.0)
    ux, uy, uz = vx / ln, vy / ln, vz / ln
    horiz = math.hypot(ux, uy)
    if horiz <= 1e-6:
        return (-90.0 if uz > 0.0 else 90.0, 0.0, 0.0)
    return (round(math.degrees(math.atan2(-uz, horiz)), 4), round(normalize_angle_deg(math.degrees(math.atan2(uy, ux))), 4), 0.0)


def transform_movedir_angles(movedir_str: str, mode: SymmetryTransformMode) -> str:
    """Reflect a Source ``func_door`` / ``func_movelinear`` ``movedir`` angle string cleanly."""
    if mode == "none":
        return str(movedir_str)
    vec = _parse_vec3_opt(str(movedir_str))
    if vec is None:
        return str(movedir_str)
    fwd = np.array(_source_angles_to_forward(vec[0], vec[1]), dtype=np.float64)
    rx, ry, rz = (symmetry_matrix_3x3(mode) @ fwd).tolist()
    return _fmt_vec3(_forward_to_source_angles(rx, ry, rz), decimals=4)


def transform_brush_entity_properties(
    classname: str, properties: Sequence[tuple[str, str]], mode: SymmetryTransformMode,
) -> tuple[tuple[str, str], ...]:
    """Mirror direction/angle keyvalues (``movedir``, ``angles``) on cloned brush entities."""
    del classname
    if mode == "none" or not properties:
        return tuple((str(k), str(v)) for k, v in properties)
    out: list[tuple[str, str]] = []
    for k, v in properties:
        ks, vs = str(k), str(v)
        kl = ks.strip().lower()
        if kl == "movedir":
            vs = transform_movedir_angles(vs, mode)
        elif kl == "angles":
            parsed = _parse_vec3_opt(vs)
            if parsed is not None:
                vs = _fmt_vec3(transform_angles_3d(parsed, mode), decimals=4)
        out.append((ks, vs))
    return tuple(out)


def verify_brush_outward_normals(brush: ConvexBrush) -> tuple[bool, str]:
    """Verify strict outward face normals, positive volume, and CW-from-outside VMF 3pt planes."""
    geom = brush.geometry()
    if geom.volume_hu3 <= 0.0:
        return False, f"Non-positive signed volume ({geom.volume_hu3:.4f} HU^3)."
    c = np.mean(np.asarray(geom.vertices, dtype=np.float64), axis=0)
    cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
    for frec in geom.faces:
        nx, ny, nz = frec.normal
        fc = frec.vertices.mean(axis=0)
        out_dot = float((fc[0] - cx) * nx + (fc[1] - cy) * ny + (fc[2] - cz) * nz)
        if out_dot <= 1e-4:
            return False, f"Face {frec.face_index} normal points inward (dot={out_dot:.4f})."
        p0, p1, p2 = frec.plane_3pt_cw
        e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        e2 = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
        cw_dot = (e1[1] * e2[2] - e1[2] * e2[1]) * nx + (e1[2] * e2[0] - e1[0] * e2[2]) * ny + (e1[0] * e2[1] - e1[1] * e2[0]) * nz
        if cw_dot >= -1e-4:
            return False, f"Face {frec.face_index} plane_3pt_cw winding is inverted (dot={cw_dot:.4f})."
    return True, "ok"


def transform_convex_brush(
    brush: ConvexBrush,
    mode: SymmetryTransformMode,
    *,
    new_brush_id: str,
    center_x: float = 0.0,
    center_y: float = 0.0,
    texture_lock: bool = True,
) -> ConvexBrush:
    """Transform *brush* under *mode* with guaranteed outward normals & zero inside-out solids."""
    mirrored = brush.transformed(
        symmetry_matrix_3x3(mode),
        (0.0, 0.0, 0.0),
        pivot=(float(center_x), float(center_y), 0.0),
        texture_lock=texture_lock,
        new_brush_id=new_brush_id,
    )
    ok, reason = verify_brush_outward_normals(mirrored)
    if not ok:
        raise ValueError(f"Mirrored ConvexBrush {new_brush_id!r} failed outward-normal check: {reason}")
    return mirrored


def transform_info_overlay_kvs(
    keyvalues: Sequence[tuple[str, str]],
    origin: tuple[float, float, float],
    mode: SymmetryTransformMode,
    mirrored_origin: tuple[float, float, float],
) -> tuple[tuple[str, str], ...]:
    """Transform ``info_overlay`` basis frame & 4-corner ``uv0..uv3`` preserving Valve CW winding."""
    del origin
    if mode == "none":
        return tuple((str(k), str(v)) for k, v in keyvalues)
    mat, is_refl = symmetry_matrix_3x3(mode), is_reflection_symmetry(mode)
    kvs_list = [(str(k), str(v)) for k, v in keyvalues]
    ci = {k.strip().lower(): v for k, v in kvs_list}
    basis_n, basis_u, basis_v = _parse_vec3_opt(ci.get("basisnormal", "")), _parse_vec3_opt(ci.get("basisu", "")), _parse_vec3_opt(ci.get("basisv", ""))

    def _xform(v: tuple[float, float, float]) -> tuple[float, float, float]:
        r = mat @ np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
        return (float(r[0]), float(r[1]), float(r[2]))

    uv_parsed = [_parse_vec3_opt(ci[f"uv{i}"]) if f"uv{i}" in ci else None for i in range(4)]
    uv_out: dict[str, str] = {}
    if all(pt is not None for pt in uv_parsed):
        pts = [pt for pt in uv_parsed if pt is not None]
        ordered = [(-p[0], p[1], p[2]) for p in (pts[3], pts[2], pts[1], pts[0])] if is_refl else pts
        uv_out = {f"uv{i}": _fmt_vec3(pt, decimals=4) for i, pt in enumerate(ordered)}

    out: list[tuple[str, str]] = []
    seen_origin = False
    for k, v in kvs_list:
        kl = k.strip().lower()
        if kl == "sides":
            continue
        if kl == "basisorigin":
            seen_origin = True
            out.append((k, _fmt_vec3(mirrored_origin, decimals=4)))
        elif kl == "basisnormal" and basis_n is not None:
            out.append((k, _fmt_vec3(_xform(basis_n), decimals=6)))
        elif kl == "basisu" and basis_u is not None:
            ru = _xform(basis_u)
            out.append((k, _fmt_vec3((-ru[0], -ru[1], -ru[2]) if is_refl else ru, decimals=6)))
        elif kl == "basisv" and basis_v is not None:
            out.append((k, _fmt_vec3(_xform(basis_v), decimals=6)))
        elif kl in uv_out:
            out.append((k, uv_out[kl]))
        else:
            out.append((k, v))
    if not seen_origin and (basis_n is not None or basis_u is not None):
        out.append(("BasisOrigin", _fmt_vec3(mirrored_origin, decimals=4)))
    return tuple(out)


def mirror_brush_entity_record(
    rec: BrushEntityRecord,
    mode: SymmetryTransformMode,
    *,
    new_entity_id: str,
    center_x: float = 0.0,
    center_y: float = 0.0,
    rename_map: Mapping[str, str] = (),
) -> BrushEntityRecord:
    """Clone and mirror one :class:`BrushEntityRecord` including ``origin_hu`` and ``movedir``."""
    new_origin = transform_point_xyz(rec.origin_hu, mode, center_x=center_x, center_y=center_y) if rec.origin_hu is not None else None
    props = transform_brush_entity_properties(rec.classname, rec.properties, mode)
    conns = rec.connections
    if rename_map:
        props = rewrite_mirrored_link_keyvalues(props, rename_map)
        conns = rewrite_mirrored_connections(conns, rename_map)
    return replace(rec, brush_entity_id=new_entity_id, origin_hu=new_origin, properties=props, connections=conns, source_base_entity_id=None)


__all__ = [
    "SymmetryTransformMode", "VALID_SYMMETRY_MODES", "is_reflection_symmetry",
    "mirror_brush_entity_record", "normalize_symmetry_mode", "resolve_step_symmetry_mode",
    "symmetry_matrix_3x3", "symmetry_mode_to_axis", "transform_angles_3d",
    "transform_brush_entity_properties", "transform_convex_brush", "transform_info_overlay_kvs",
    "transform_movedir_angles", "transform_point_xy", "transform_point_xyz",
    "transform_polygon_xy", "transform_polyline_xyz", "transform_yaw_deg",
    "verify_brush_outward_normals",
]
