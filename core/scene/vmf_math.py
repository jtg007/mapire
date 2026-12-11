"""Pure-core VMF math, bounds, keyvalue, formatting, and grid-snapping helpers.

Canonical single source of truth replacing previously duplicated ``_kv_ci``,
``_aabb_overlaps``, ``_fmt_vec3``, ``_parse_vec3``, and ``_snap_down`` / ``_snap_up``
helpers across ``core/scene/`` and ``source/``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


Vec3 = tuple[float, float, float]


def kv_ci(source: Any) -> dict[str, str]:
    """Return a lowercase-key dict from a ``SceneObject``, mapping, or ``(k, v)`` iterable."""

    if source is None:
        return {}
    raw_kv = getattr(source, "kv", None)
    if raw_kv is not None:
        return {str(k).lower(): str(v) for k, v in raw_kv}
    if isinstance(source, Mapping):
        return {str(k).lower(): str(v) for k, v in source.items()}
    if isinstance(source, Iterable):
        return {str(k).lower(): str(v) for k, v in source}
    return {}


def aabb_overlaps(
    a_min: Vec3,
    a_max: Vec3,
    b_min: Vec3,
    b_max: Vec3,
    *,
    pad: float = 0.0,
    inclusive: bool = False,
) -> bool:
    """Return True when two 3D AABBs intersect (optionally expanded by *pad* HU).

    When *inclusive* is False (default), requires strictly positive overlap
    (``a_min - pad < b_max and a_max + pad > b_min``). When *inclusive* is True,
    touching faces/edges count as overlapping (``<=`` / ``>=``).
    """

    p = float(pad)
    if inclusive:
        return (
            a_min[0] - p <= b_max[0]
            and a_max[0] + p >= b_min[0]
            and a_min[1] - p <= b_max[1]
            and a_max[1] + p >= b_min[1]
            and a_min[2] - p <= b_max[2]
            and a_max[2] + p >= b_min[2]
        )
    return (
        a_min[0] - p < b_max[0]
        and a_max[0] + p > b_min[0]
        and a_min[1] - p < b_max[1]
        and a_max[1] + p > b_min[1]
        and a_min[2] - p < b_max[2]
        and a_max[2] + p > b_min[2]
    )


def merge_aabb(
    a: tuple[Vec3, Vec3] | None,
    b: tuple[Vec3, Vec3] | None,
) -> tuple[Vec3, Vec3] | None:
    """Return the enclosing 3D AABB of *a* and *b*, tolerating ``None`` inputs."""

    if a is None:
        return b
    if b is None:
        return a
    return (
        (min(a[0][0], b[0][0]), min(a[0][1], b[0][1]), min(a[0][2], b[0][2])),
        (max(a[1][0], b[1][0]), max(a[1][1], b[1][1]), max(a[1][2], b[1][2])),
    )


def fmt_num(val: float, *, decimals: int = 4) -> str:
    """Format a finite Source Engine scalar with compact decimal stripping."""

    fval = float(val)
    if not math.isfinite(fval):
        return "0"
    dec = max(0, int(decimals))
    tol = 1e-4 if dec <= 2 else 1e-6
    rounded = round(fval, dec)
    if abs(rounded) < tol:
        return "0"
    if abs(rounded - round(rounded)) < tol:
        return str(int(round(rounded)))
    return f"{rounded:.{dec}f}".rstrip("0").rstrip(".")


def fmt_vec3(v: Sequence[float] | Any, *, decimals: int = 4) -> str:
    """Format a 3D vector (3-sequence or ``.x/.y/.z`` object) as ``'x y z'``."""

    if isinstance(v, (tuple, list)):
        x, y, z = float(v[0]), float(v[1]), float(v[2])
    elif hasattr(v, "x") and hasattr(v, "y") and hasattr(v, "z"):
        x, y, z = float(v.x), float(v.y), float(v.z)
    else:
        x, y, z = float(v[0]), float(v[1]), float(v[2])
    return f"{fmt_num(x, decimals=decimals)} {fmt_num(y, decimals=decimals)} {fmt_num(z, decimals=decimals)}"


def parse_vec3_opt(raw: str | None) -> Vec3 | None:
    """Parse ``'x y z'`` into a finite 3-float tuple, or return ``None`` on invalid input."""

    if raw is None:
        return None
    parts = str(raw).strip().split()
    if len(parts) < 3:
        return None
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None
    if not all(math.isfinite(c) for c in vals):
        return None
    return vals


def parse_vec3(raw: str | None, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    """Parse ``'x y z'`` into a finite 3-float tuple, falling back to *default*."""

    parsed = parse_vec3_opt(raw)
    return parsed if parsed is not None else default


def snap_down(value: float, step: float, *, eps: float = 0.0) -> float:
    """Snap *value* down to the nearest multiple of *step*."""

    s = float(step)
    return math.floor((float(value) + float(eps)) / s) * s


def snap_up(value: float, step: float, *, eps: float = 0.0) -> float:
    """Snap *value* up to the nearest multiple of *step*."""

    s = float(step)
    return math.ceil((float(value) - float(eps)) / s) * s


def normalize_angle_deg(angle: float) -> float:
    """Wrap *angle* into ``[-180, 180)`` degrees."""
    val = float(angle) % 360.0
    if val >= 180.0:
        val -= 360.0
    if abs(val) < 1e-9:
        return 0.0
    return val


def source_angles_to_matrix(angles_pyr: Sequence[float]) -> np.ndarray:
    """Convert Source Engine ``QAngle(pitch, yaw, roll)`` in degrees to a 3×3 right-handed rotation matrix.

    Follows Valve ``AngleVectors``: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` so columns are
    ``[forward (+X), left (+Y = -right), up (+Z)]`` with ``forward = (cp*cy, cp*sy, -sp)``.
    """
    p = math.radians(float(angles_pyr[0]))
    y = math.radians(float(angles_pyr[1]))
    r = math.radians(float(angles_pyr[2]))
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    return np.array(
        [
            [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
            [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ],
        dtype=np.float64,
    )


def matrix_to_source_angles(rot: np.ndarray) -> Vec3:
    """Extract normalized Source ``QAngle(pitch, yaw, roll)`` in degrees from a 3×3 rotation matrix.

    Handles gimbal lock cleanly at ``pitch = ±90°`` by folding yaw/roll into yaw with ``roll = 0``.
    """
    m = np.asarray(rot, dtype=np.float64)
    sp = max(-1.0, min(1.0, float(-m[2, 0])))
    pitch = math.degrees(math.asin(sp))
    cp = math.hypot(float(m[0, 0]), float(m[1, 0]))
    if cp > 1e-6:
        yaw = math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0])))
        roll = math.degrees(math.atan2(float(m[2, 1]), float(m[2, 2])))
    else:
        roll = 0.0
        if sp >= 0.0:
            yaw = math.degrees(math.atan2(float(m[1, 2]), float(m[0, 2])))
        else:
            yaw = math.degrees(math.atan2(float(-m[1, 2]), float(-m[0, 2])))
    return (
        round(max(-90.0, min(90.0, pitch)), 4),
        round(normalize_angle_deg(yaw), 4),
        round(normalize_angle_deg(roll), 4),
    )


__all__ = [
    "Vec3",
    "aabb_overlaps",
    "fmt_num",
    "fmt_vec3",
    "kv_ci",
    "matrix_to_source_angles",
    "merge_aabb",
    "normalize_angle_deg",
    "parse_vec3",
    "parse_vec3_opt",
    "snap_down",
    "snap_up",
    "source_angles_to_matrix",
]
