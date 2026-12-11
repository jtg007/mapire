"""Pure-core 3D Transform Gizmo ray/handle math, drag projection, and wall/ceiling Normal-Snap.

Supports:
- Axis move arrows (X, Y, Z — including free mid-air Z lift/lower),
- Dual-axis planar handles (XY, XZ, YZ),
- 3D Pitch / Yaw / Roll rotation rings (``rot_y``, ``rot_z``, ``rot_x``),
- Center Normal-Snap hub for mounting lights, pipes, decals, and wall props flush to
  floors, vertical walls, overhangs, and ceilings using authentic Source ``(pitch, yaw, roll)``.

Pure Core + NumPy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .vmf_math import matrix_to_source_angles, source_angles_to_matrix

GizmoMode = Literal["universal", "move", "rotate"]
GizmoHandle = Literal[
    "x",
    "y",
    "z",
    "xy",
    "xz",
    "yz",
    "rot_x",
    "rot_y",
    "rot_z",
    "center_normal",
]

VALID_GIZMO_MODES: frozenset[str] = frozenset(("universal", "move", "rotate"))
MOVE_AXIS_HANDLES: tuple[GizmoHandle, ...] = ("x", "y", "z")
MOVE_PLANE_HANDLES: tuple[GizmoHandle, ...] = ("xy", "xz", "yz")
ROTATE_RING_HANDLES: tuple[GizmoHandle, ...] = ("rot_x", "rot_y", "rot_z")

PLANE_MIN_FRAC: float = 0.24
PLANE_MAX_FRAC: float = 0.50
RING_RADIUS_FRAC: float = 0.86
CENTER_RADIUS_FRAC: float = 0.14
AXIS_LENGTH_FRAC: float = 1.05


@dataclass(frozen=True)
class GizmoHit:
    """Result of ray-picking one interactive handle on the 3D transform gizmo."""

    handle: GizmoHandle
    distance: float
    hit_point: tuple[float, float, float]


@dataclass(frozen=True)
class TransformGizmoDragSession:
    """Immutable snapshot captured at the start of one 3D gizmo drag gesture."""

    handle: GizmoHandle
    start_origin: tuple[float, float, float]
    start_angles: tuple[float, float, float]
    scale_hu: float
    z_scale: float
    start_axis_t: float = 0.0
    start_plane_pt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    start_ring_angle_deg: float = 0.0


def _vec3(v: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    return np.asarray((float(v[0]), float(v[1]), float(v[2])), dtype=np.float64)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return np.array((0.0, 0.0, 1.0), dtype=np.float64)
    return v / n


def _handle_axis_vector(handle: GizmoHandle) -> np.ndarray:
    if handle in ("x", "rot_x"):
        return np.array((1.0, 0.0, 0.0), dtype=np.float64)
    if handle in ("y", "rot_y"):
        return np.array((0.0, 1.0, 0.0), dtype=np.float64)
    return np.array((0.0, 0.0, 1.0), dtype=np.float64)


def _plane_normal_and_axes(handle: GizmoHandle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if handle == "xy":
        return (
            np.array((0.0, 0.0, 1.0), dtype=np.float64),
            np.array((1.0, 0.0, 0.0), dtype=np.float64),
            np.array((0.0, 1.0, 0.0), dtype=np.float64),
        )
    if handle == "xz":
        return (
            np.array((0.0, 1.0, 0.0), dtype=np.float64),
            np.array((1.0, 0.0, 0.0), dtype=np.float64),
            np.array((0.0, 0.0, 1.0), dtype=np.float64),
        )
    return (
        np.array((1.0, 0.0, 0.0), dtype=np.float64),
        np.array((0.0, 1.0, 0.0), dtype=np.float64),
        np.array((0.0, 0.0, 1.0), dtype=np.float64),
    )


def _ring_plane_basis(handle: GizmoHandle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(axis_normal, u_axis, v_axis)`` forming a right-handed basis for rotation ring *handle*."""
    if handle == "rot_x":
        return (
            np.array((1.0, 0.0, 0.0), dtype=np.float64),
            np.array((0.0, 1.0, 0.0), dtype=np.float64),
            np.array((0.0, 0.0, 1.0), dtype=np.float64),
        )
    if handle == "rot_y":
        return (
            np.array((0.0, 1.0, 0.0), dtype=np.float64),
            np.array((0.0, 0.0, 1.0), dtype=np.float64),
            np.array((1.0, 0.0, 0.0), dtype=np.float64),
        )
    return (
        np.array((0.0, 0.0, 1.0), dtype=np.float64),
        np.array((1.0, 0.0, 0.0), dtype=np.float64),
        np.array((0.0, 1.0, 0.0), dtype=np.float64),
    )


def compute_gizmo_scale_hu(
    pivot_xyz: tuple[float, float, float],
    camera_eye_xyz: tuple[float, float, float],
    *,
    fov_deg: float = 55.0,
    z_scale: float = 1.0,
) -> float:
    """Compute camera-distance-compensated gizmo radius in HU so handles keep constant screen weight."""
    px, py, pz = float(pivot_xyz[0]), float(pivot_xyz[1]), float(pivot_xyz[2]) * float(z_scale)
    ex, ey, ez = float(camera_eye_xyz[0]), float(camera_eye_xyz[1]), float(camera_eye_xyz[2])
    dist = math.sqrt((px - ex) ** 2 + (py - ey) ** 2 + (pz - ez) ** 2)
    fov_factor = math.tan(math.radians(max(20.0, min(110.0, float(fov_deg))) * 0.5)) / math.tan(math.radians(27.5))
    return max(44.0, min(960.0, dist * 0.145 * fov_factor))


def _closest_ray_to_line_param(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    line_p: np.ndarray,
    line_d: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(ray_t, line_s, perp_dist)`` between ray ``(ray_o, ray_d)`` and line ``(line_p, line_d)``."""
    w0 = ray_o - line_p
    a = float(np.dot(ray_d, ray_d))
    b = float(np.dot(ray_d, line_d))
    c = float(np.dot(line_d, line_d))
    d = float(np.dot(ray_d, w0))
    e = float(np.dot(line_d, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-8:
        line_s = float(np.dot(ray_o - line_p, line_d)) / max(c, 1e-8)
        closest = line_p + line_d * line_s
        dist = float(np.linalg.norm(ray_o - closest))
        return 0.0, line_s, dist
    ray_t = (b * e - c * d) / denom
    line_s = (a * e - b * d) / denom
    p_ray = ray_o + ray_d * max(0.0, ray_t)
    p_line = line_p + line_d * line_s
    return ray_t, line_s, float(np.linalg.norm(p_ray - p_line))


def _ray_plane_hit(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    plane_p: np.ndarray,
    plane_n: np.ndarray,
) -> tuple[float, np.ndarray] | None:
    denom = float(np.dot(ray_d, plane_n))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_p - ray_o, plane_n)) / denom
    if t <= 0.0:
        return None
    return t, ray_o + ray_d * t


def _ray_sphere_hit(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> tuple[float, np.ndarray] | None:
    oc = ray_o - center
    b = float(np.dot(oc, ray_d))
    c = float(np.dot(oc, oc)) - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return None
    t = -b - math.sqrt(disc)
    if t <= 0.0:
        t = -b + math.sqrt(disc)
    if t <= 0.0:
        return None
    return t, ray_o + ray_d * t


def hit_test_transform_gizmo(
    ray_origin: tuple[float, float, float] | np.ndarray,
    ray_dir: tuple[float, float, float] | np.ndarray,
    pivot_xyz: tuple[float, float, float],
    scale_hu: float,
    *,
    mode: GizmoMode = "universal",
    z_scale: float = 1.0,
    allowed_handles: frozenset[GizmoHandle] | None = None,
) -> GizmoHit | None:
    """Ray-pick the closest interactive 3D gizmo handle (Center > Planes > Axes > Rings)."""
    ro = _vec3(ray_origin)
    rd = _normalize(_vec3(ray_dir))
    zs = max(1e-4, float(z_scale))
    piv = np.array((float(pivot_xyz[0]), float(pivot_xyz[1]), float(pivot_xyz[2]) * zs), dtype=np.float64)
    sc = max(16.0, float(scale_hu))
    show_move = mode in ("universal", "move")
    show_rotate = mode in ("universal", "rotate")

    def _ok(h: GizmoHandle) -> bool:
        return allowed_handles is None or h in allowed_handles

    # 1) Center hub (Normal-Snap / free surface drag)
    if _ok("center_normal"):
        center_hit = _ray_sphere_hit(ro, rd, piv, sc * (CENTER_RADIUS_FRAC * 1.15))
        if center_hit is not None:
            t, pt = center_hit
            return GizmoHit("center_normal", t, (float(pt[0]), float(pt[1]), float(pt[2] / zs)))

    # 2) Dual-axis plane handles (XY / XZ / YZ)
    best_plane: GizmoHit | None = None
    if show_move:
        lo = sc * PLANE_MIN_FRAC
        hi = sc * PLANE_MAX_FRAC
        for ph in MOVE_PLANE_HANDLES:
            if not _ok(ph):
                continue
            nrm, u_ax, v_ax = _plane_normal_and_axes(ph)
            hit = _ray_plane_hit(ro, rd, piv, nrm)
            if hit is None:
                continue
            t, pt = hit
            rel = pt - piv
            u = float(np.dot(rel, u_ax))
            v = float(np.dot(rel, v_ax))
            if lo <= u <= hi and lo <= v <= hi:
                if best_plane is None or t < best_plane.distance:
                    best_plane = GizmoHit(ph, t, (float(pt[0]), float(pt[1]), float(pt[2] / zs)))
        if best_plane is not None:
            return best_plane

    # 3) Single-axis move arrows (X / Y / Z)
    best_axis: GizmoHit | None = None
    if show_move:
        axis_len = sc * AXIS_LENGTH_FRAC
        axis_tol = sc * 0.11
        for ah in MOVE_AXIS_HANDLES:
            if not _ok(ah):
                continue
            ax = _handle_axis_vector(ah)
            ray_t, line_s, perp = _closest_ray_to_line_param(ro, rd, piv, ax)
            if ray_t > 0.0 and (sc * 0.12) <= line_s <= (axis_len + sc * 0.12) and perp <= axis_tol:
                pt = piv + ax * line_s
                if best_axis is None or ray_t < best_axis.distance:
                    best_axis = GizmoHit(ah, ray_t, (float(pt[0]), float(pt[1]), float(pt[2] / zs)))
        if best_axis is not None:
            return best_axis

    # 4) 3D Rotation rings (Pitch = rot_y, Roll = rot_x, Yaw = rot_z)
    best_ring: GizmoHit | None = None
    if show_rotate:
        ring_r = sc * RING_RADIUS_FRAC
        ring_tol = sc * 0.10
        for rh in ROTATE_RING_HANDLES:
            if not _ok(rh):
                continue
            nrm, _u, _v = _ring_plane_basis(rh)
            hit = _ray_plane_hit(ro, rd, piv, nrm)
            if hit is None:
                continue
            t, pt = hit
            rad_dist = float(np.linalg.norm(pt - piv))
            if abs(rad_dist - ring_r) <= ring_tol:
                if best_ring is None or t < best_ring.distance:
                    best_ring = GizmoHit(rh, t, (float(pt[0]), float(pt[1]), float(pt[2] / zs)))
        if best_ring is not None:
            return best_ring

    return None


def begin_gizmo_drag(
    handle: GizmoHandle,
    ray_origin: tuple[float, float, float] | np.ndarray,
    ray_dir: tuple[float, float, float] | np.ndarray,
    origin_xyz: tuple[float, float, float],
    angles_pyr: tuple[float, float, float],
    scale_hu: float,
    *,
    z_scale: float = 1.0,
) -> TransformGizmoDragSession:
    """Capture starting ray-projection baseline for an interactive 3D gizmo drag."""
    ro = _vec3(ray_origin)
    rd = _normalize(_vec3(ray_dir))
    zs = max(1e-4, float(z_scale))
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    ap, ay, ar = float(angles_pyr[0]), float(angles_pyr[1]), float(angles_pyr[2])
    piv = np.array((ox, oy, oz * zs), dtype=np.float64)

    if handle in MOVE_AXIS_HANDLES:
        ax = _handle_axis_vector(handle)
        _rt, line_s, _d = _closest_ray_to_line_param(ro, rd, piv, ax)
        return TransformGizmoDragSession(
            handle=handle,
            start_origin=(ox, oy, oz),
            start_angles=(ap, ay, ar),
            scale_hu=float(scale_hu),
            z_scale=zs,
            start_axis_t=float(line_s),
        )

    if handle in MOVE_PLANE_HANDLES:
        nrm, _u, _v = _plane_normal_and_axes(handle)
        hit = _ray_plane_hit(ro, rd, piv, nrm)
        pt = hit[1] if hit is not None else piv
        return TransformGizmoDragSession(
            handle=handle,
            start_origin=(ox, oy, oz),
            start_angles=(ap, ay, ar),
            scale_hu=float(scale_hu),
            z_scale=zs,
            start_plane_pt=(float(pt[0]), float(pt[1]), float(pt[2])),
        )

    if handle in ROTATE_RING_HANDLES:
        nrm, u_ax, v_ax = _ring_plane_basis(handle)
        hit = _ray_plane_hit(ro, rd, piv, nrm)
        ang_deg = 0.0
        if hit is not None:
            rel = hit[1] - piv
            ang_deg = math.degrees(math.atan2(float(np.dot(rel, v_ax)), float(np.dot(rel, u_ax))))
        return TransformGizmoDragSession(
            handle=handle,
            start_origin=(ox, oy, oz),
            start_angles=(ap, ay, ar),
            scale_hu=float(scale_hu),
            z_scale=zs,
            start_ring_angle_deg=float(ang_deg),
        )

    return TransformGizmoDragSession(
        handle=handle,
        start_origin=(ox, oy, oz),
        start_angles=(ap, ay, ar),
        scale_hu=float(scale_hu),
        z_scale=zs,
    )


def _snap_val(value: float, step: float) -> float:
    if step <= 1e-6:
        return float(value)
    return round(float(value) / step) * step


def _wrap_angle_180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _axis_angle_rotation_matrix(axis_vec: np.ndarray, angle_rad: float) -> np.ndarray:
    """Build 3×3 right-handed rotation matrix rotating by *angle_rad* around unit *axis_vec*."""
    ax = _normalize(axis_vec)
    kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    t = 1.0 - c
    return np.array(
        [
            [t * kx * kx + c, t * kx * ky - s * kz, t * kx * kz + s * ky],
            [t * kx * ky + s * kz, t * ky * ky + c, t * ky * kz - s * kx],
            [t * kx * kz - s * ky, t * ky * kz + s * kx, t * kz * kz + c],
        ],
        dtype=np.float64,
    )


def rotate_source_angles_world_axis(
    angles_pyr: tuple[float, float, float],
    axis_xyz: tuple[float, float, float] | np.ndarray,
    delta_deg: float,
) -> tuple[float, float, float]:
    """Rotate Source ``QAngle(pitch, yaw, roll)`` by *delta_deg* around world *axis_xyz*.

    Computes ``R_new = R_world(axis, delta) @ R_current`` using Source ``AngleVectors``
    convention and extracts normalized Euler angles with clean gimbal-lock handling at ``±90°``.
    """
    r_cur = source_angles_to_matrix(angles_pyr)
    r_world = _axis_angle_rotation_matrix(_vec3(axis_xyz), math.radians(float(delta_deg)))
    pitch, yaw_signed, roll = matrix_to_source_angles(r_world @ r_cur)
    yaw_360 = round(yaw_signed % 360.0, 4)
    if abs(yaw_360 - 360.0) < 1e-6 or abs(yaw_360) < 1e-9:
        yaw_360 = 0.0
    pitch_clean = 0.0 if abs(pitch) < 1e-9 else pitch
    roll_clean = 0.0 if abs(roll) < 1e-9 else roll
    return (pitch_clean, yaw_360, roll_clean)


def compute_gizmo_ring_delta_deg(
    session: TransformGizmoDragSession,
    ray_origin: tuple[float, float, float] | np.ndarray,
    ray_dir: tuple[float, float, float] | np.ndarray,
    *,
    angle_snap_deg: float = 0.0,
) -> float | None:
    """Return signed world-axis ring drag delta in degrees for *session*, or ``None``."""
    h = session.handle
    if h not in ROTATE_RING_HANDLES:
        return None
    ro = _vec3(ray_origin)
    rd = _normalize(_vec3(ray_dir))
    zs = max(1e-4, float(session.z_scale))
    ox, oy, oz = session.start_origin
    piv = np.array((ox, oy, oz * zs), dtype=np.float64)
    nrm, u_ax, v_ax = _ring_plane_basis(h)
    hit = _ray_plane_hit(ro, rd, piv, nrm)
    if hit is None:
        return None
    rel = hit[1] - piv
    cur_deg = math.degrees(math.atan2(float(np.dot(rel, v_ax)), float(np.dot(rel, u_ax))))
    delta_deg = _wrap_angle_180(cur_deg - session.start_ring_angle_deg)
    if angle_snap_deg > 0.0:
        delta_deg = _snap_val(delta_deg, angle_snap_deg)
    return float(delta_deg)


def evaluate_gizmo_drag(
    session: TransformGizmoDragSession,
    ray_origin: tuple[float, float, float] | np.ndarray,
    ray_dir: tuple[float, float, float] | np.ndarray,
    *,
    snap_step_hu: float = 0.0,
    angle_snap_deg: float = 0.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], str]:
    """Project cursor ray onto *session*'s axis, plane, or rotation ring -> ``(origin, angles, hud)``."""
    ro = _vec3(ray_origin)
    rd = _normalize(_vec3(ray_dir))
    zs = max(1e-4, float(session.z_scale))
    ox, oy, oz = session.start_origin
    ap, ay, ar = session.start_angles
    piv = np.array((ox, oy, oz * zs), dtype=np.float64)
    h = session.handle

    if h in MOVE_AXIS_HANDLES:
        ax = _handle_axis_vector(h)
        _rt, line_s, _d = _closest_ray_to_line_param(ro, rd, piv, ax)
        delta_render = float(line_s - session.start_axis_t)
        delta_hu = delta_render / zs if h == "z" else delta_render
        if snap_step_hu > 0.0:
            delta_hu = _snap_val(delta_hu, snap_step_hu)
        nx = ox + (delta_hu if h == "x" else 0.0)
        ny = oy + (delta_hu if h == "y" else 0.0)
        nz = oz + (delta_hu if h == "z" else 0.0)
        return (nx, ny, nz), (ap, ay, ar), f"Move {h.upper()} {delta_hu:+.1f} HU"

    if h in MOVE_PLANE_HANDLES:
        nrm, _u, _v = _plane_normal_and_axes(h)
        hit = _ray_plane_hit(ro, rd, piv, nrm)
        if hit is None:
            return session.start_origin, session.start_angles, f"Move {h.upper()}"
        pt = hit[1]
        dx = float(pt[0] - session.start_plane_pt[0]) if "x" in h else 0.0
        dy = float(pt[1] - session.start_plane_pt[1]) if "y" in h else 0.0
        dz = float((pt[2] - session.start_plane_pt[2]) / zs) if "z" in h else 0.0
        if snap_step_hu > 0.0:
            dx = _snap_val(dx, snap_step_hu) if "x" in h else 0.0
            dy = _snap_val(dy, snap_step_hu) if "y" in h else 0.0
            dz = _snap_val(dz, snap_step_hu) if "z" in h else 0.0
        if h == "xy":
            hud = f"Move XY ({dx:+.0f}, {dy:+.0f}) HU"
        elif h == "xz":
            hud = f"Move XZ ({dx:+.0f}, {dz:+.0f}) HU"
        else:
            hud = f"Move YZ ({dy:+.0f}, {dz:+.0f}) HU"
        return (ox + dx, oy + dy, oz + dz), (ap, ay, ar), hud

    if h in ROTATE_RING_HANDLES:
        delta_deg = compute_gizmo_ring_delta_deg(session, ro, rd, angle_snap_deg=angle_snap_deg)
        if delta_deg is None:
            return session.start_origin, session.start_angles, "Rotate"
        nrm, _u_ax, _v_ax = _ring_plane_basis(h)
        new_angles = rotate_source_angles_world_axis(session.start_angles, nrm, delta_deg)
        if h == "rot_z":
            hud = f"Yaw {new_angles[1]:.1f}° ({delta_deg:+.1f}°)"
        elif h == "rot_y":
            hud = f"Rot Y ({delta_deg:+.1f}°) → P {new_angles[0]:.1f}° Y {new_angles[1]:.1f}° R {new_angles[2]:.1f}°"
        else:
            hud = f"Rot X ({delta_deg:+.1f}°) → P {new_angles[0]:.1f}° Y {new_angles[1]:.1f}° R {new_angles[2]:.1f}°"
        return (ox, oy, oz), new_angles, hud

    return session.start_origin, session.start_angles, "Transform"


def align_entity_to_surface_normal(
    normal_xyz: tuple[float, float, float],
    *,
    classname: str = "",
    current_yaw_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Compute Source ``(pitch, yaw, roll)`` mounting an entity flush against a floor, wall, or ceiling.

    - ``light_spot`` aims its beam directly along the outward surface normal (ceiling normal ``(0, 0, -1)``
      -> ``angles (90, yaw, 0)`` shining straight down; wall normal ``(1, 0, 0)`` -> ``(0, 0, 0)``).
    - ``infodecal`` / ``info_overlay`` / wall-mounted props align their local ``+Z`` axis with *normal_xyz*,
      preserving *current_yaw_deg* on horizontal floors/ceilings so entities never spin erratically.
    """
    n = _normalize(_vec3(normal_xyz))
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    low = str(classname or "").strip().lower()

    if low == "light_spot":
        # Source AngleVectors: forward = (cos(p)*cos(y), cos(p)*sin(y), -sin(p))
        horiz = math.hypot(nx, ny)
        pitch = math.degrees(math.atan2(-nz, horiz))
        yaw = math.degrees(math.atan2(ny, nx)) if horiz > 1e-4 else float(current_yaw_deg) % 360.0
        return (round(pitch, 2), round(yaw % 360.0, 2), 0.0)

    # Horizontal floor (+Z)
    if nz >= 0.996:
        return (0.0, round(float(current_yaw_deg) % 360.0, 2), 0.0)
    # Horizontal ceiling (-Z)
    if nz <= -0.996:
        return (0.0, round(float(current_yaw_deg) % 360.0, 2), 180.0)

    # Vertical wall or sloped overhang: align entity +Z (up) to surface normal n.
    # For a wall normal (nx, ny, 0), forward points along wall normal with pitch=-90 (or rolled flush).
    # Build orthonormal Source basis (fwd, left, up=n) and extract Source Euler (pitch, yaw, roll):
    yaw_rad = math.radians(float(current_yaw_deg))
    ref_fwd = np.array((math.cos(yaw_rad), math.sin(yaw_rad), 0.0), dtype=np.float64)
    # Project ref_fwd onto tangent plane perpendicular to n
    proj = ref_fwd - float(np.dot(ref_fwd, n)) * n
    if float(np.linalg.norm(proj)) < 1e-4:
        # Fallback tangent vector along world -Z or +X for vertical walls
        alt = np.array((0.0, 0.0, -1.0), dtype=np.float64) if abs(nz) < 0.9 else np.array((1.0, 0.0, 0.0), dtype=np.float64)
        proj = alt - float(np.dot(alt, n)) * n
    fwd = _normalize(proj)
    left = _normalize(np.cross(n, fwd))
    # Recompute exact fwd = left x n? In right-handed coords: fwd x left = up (n)
    fwd = _normalize(np.cross(left, n))

    # Source AngleVectors rotation matrix:
    # R = Rz(yaw) * Ry(pitch) * Rx(roll) where positive pitch tilts +X toward -Z (fwd.z = -sin(pitch)).
    sp = max(-1.0, min(1.0, -float(fwd[2])))
    pitch_rad = math.asin(sp)
    cp = math.cos(pitch_rad)
    if abs(cp) > 1e-5:
        yaw_out = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
        # left = R * (0, 1, 0), up = R * (0, 0, 1) -> left.z = cos(pitch)*sin(roll), up.z = cos(pitch)*cos(roll)
        roll_out = math.degrees(math.atan2(float(left[2]), float(n[2])))
    else:
        yaw_out = float(current_yaw_deg)
        roll_out = 0.0
    return (round(math.degrees(pitch_rad), 2), round(yaw_out % 360.0, 2), round(_wrap_angle_180(roll_out), 2))


def compute_surface_snap_origin(
    hit_xyz: tuple[float, float, float],
    normal_xyz: tuple[float, float, float],
    *,
    classname: str = "",
) -> tuple[float, float, float]:
    """Offset *hit_xyz* slightly outward along *normal_xyz* so mounted lights/decals never embed in walls."""
    n = _normalize(_vec3(normal_xyz))
    low = str(classname or "").strip().lower()
    if low in ("light", "light_spot", "light_dynamic"):
        offset = 12.0
    elif low in ("infodecal", "info_overlay"):
        offset = 2.0
    elif low.startswith("emp_info_player_") or low.startswith("info_player_"):
        offset = 8.0
    else:
        offset = 1.0
    return (
        float(hit_xyz[0]) + float(n[0]) * offset,
        float(hit_xyz[1]) + float(n[1]) * offset,
        float(hit_xyz[2]) + float(n[2]) * offset,
    )


__all__ = [
    "AXIS_LENGTH_FRAC",
    "CENTER_RADIUS_FRAC",
    "MOVE_AXIS_HANDLES",
    "MOVE_PLANE_HANDLES",
    "PLANE_MAX_FRAC",
    "PLANE_MIN_FRAC",
    "RING_RADIUS_FRAC",
    "ROTATE_RING_HANDLES",
    "VALID_GIZMO_MODES",
    "GizmoHandle",
    "GizmoHit",
    "GizmoMode",
    "TransformGizmoDragSession",
    "align_entity_to_surface_normal",
    "begin_gizmo_drag",
    "compute_gizmo_ring_delta_deg",
    "compute_gizmo_scale_hu",
    "compute_surface_snap_origin",
    "evaluate_gizmo_drag",
    "hit_test_transform_gizmo",
    "rotate_source_angles_world_axis",
]
