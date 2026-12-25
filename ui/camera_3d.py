"""Qt-free Z-up 3D orbit & fly camera math + terrain ray picking (D-146).

Coordinates follow Source / Empires world space in Hammer Units:
``+X`` east, ``+Y`` north, ``+Z`` up.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys

import numpy as np

from core import HeightField, Point2D

from .ortho_snap_camera_3d import ortho_basis_for_mode, orthographic_matrix


# Physical hardware scancodes for the QWERTY WASD/QE movement block so that
# QWERTY, QWERTZ, and AZERTY keyboards share the exact same finger positions.
# Windows Set-1 scancodes (Q/W/E = 0x10..0x12, A/S/D = 0x1E..0x20)
WINDOWS_FLY_SCANCODES: dict[int, str] = {
    0x11: "forward",
    0x1E: "left",
    0x1F: "back",
    0x20: "right",
    0x10: "down",
    0x12: "up",
}

# Linux X11/Wayland evdev+8 scancodes (KEY_Q=16 -> 24, KEY_W=17 -> 25, ...)
LINUX_FLY_SCANCODES: dict[int, str] = {
    25: "forward",
    38: "left",
    39: "back",
    40: "right",
    24: "down",
    26: "up",
}


def platform_fly_scancode_map(platform: str | None = None) -> dict[int, str] | None:
    """Return the hardware scancode -> fly-action table for ``platform``, or ``None``."""

    plat = (sys.platform if platform is None else platform).lower()
    if plat.startswith("win"):
        return WINDOWS_FLY_SCANCODES
    if plat.startswith("linux"):
        return LINUX_FLY_SCANCODES
    return None


def resolve_fly_action_from_scancode(scancode: int, *, platform: str | None = None) -> str | None:
    """Map a physical hardware ``scancode`` (> 0) to a canonical 3D camera fly action."""

    if scancode <= 0:
        return None
    table = platform_fly_scancode_map(platform)
    if table is None:
        return None
    return table.get(int(scancode))


# Zoom-dependent 3D camera speed scaling constants (HU & HU/s).
# Close-range precision stays unchanged up to FLY_SPEED_REF_DISTANCE_HU; far-zoom
# navigation grows smoothly via a saturating sublinear curve capped safely so a
# short WASD tap on a 26k x 26k HU map stays controlled instead of leaping 1/4 map.
FLY_BASE_SPEED_HU_PER_SEC: float = 4200.0
FLY_SPEED_REF_DISTANCE_HU: float = 4500.0
FLY_SPEED_HALF_SAT_DISTANCE_HU: float = 20000.0
FLY_MAX_SPEED_HU_PER_SEC: float = 10000.0
FLY_BOOST_MULTIPLIER: float = 2.2
FLY_BOOST_MAX_SPEED_HU_PER_SEC: float = 20000.0
FLY_SPEED_MULT_MIN: float = 0.1
FLY_SPEED_MULT_MAX: float = 4.0
FLY_SPEED_MULT_STEP_FACTOR: float = 1.25

PAN_DAMPEN_START_DISTANCE_HU: float = 24000.0
PAN_MAX_EFFECTIVE_DISTANCE_HU: float = 42000.0
PAN_DAMPEN_HALF_SAT_DISTANCE_HU: float = 32000.0


def compute_fly_speed_hu_per_sec(distance_hu: float, *, boost: bool = False) -> float:
    """Return damped, sublinearly scaled WASD/QE fly speed in HU/s for camera ``distance_hu``.

    Close-range distances (``<= 4500 HU``) preserve exact baseline precision (``4200 HU/s``).
    Beyond that reference distance, speed rises concavely toward ``FLY_MAX_SPEED_HU_PER_SEC``
    (``10000 HU/s``; ``20000 HU/s`` with Shift boost) so zoomed-out navigation on large 26k+ HU
    maps remains smooth and controllable.
    """

    dist = max(0.0, float(distance_hu))
    if dist <= FLY_SPEED_REF_DISTANCE_HU:
        speed = FLY_BASE_SPEED_HU_PER_SEC
    else:
        excess = dist - FLY_SPEED_REF_DISTANCE_HU
        headroom = FLY_MAX_SPEED_HU_PER_SEC - FLY_BASE_SPEED_HU_PER_SEC
        speed = FLY_BASE_SPEED_HU_PER_SEC + headroom * (
            excess / (excess + FLY_SPEED_HALF_SAT_DISTANCE_HU)
        )
    speed = min(FLY_MAX_SPEED_HU_PER_SEC, max(FLY_BASE_SPEED_HU_PER_SEC, speed))
    if boost:
        return min(FLY_BOOST_MAX_SPEED_HU_PER_SEC, speed * FLY_BOOST_MULTIPLIER)
    return speed


def compute_pan_effective_distance_hu(distance_hu: float) -> float:
    """Keep 1:1 cursor-locked pan up to 24k HU and gently compress extreme far-zoom pan."""

    dist = max(0.0, float(distance_hu))
    if dist <= PAN_DAMPEN_START_DISTANCE_HU:
        return dist
    excess = dist - PAN_DAMPEN_START_DISTANCE_HU
    headroom = PAN_MAX_EFFECTIVE_DISTANCE_HU - PAN_DAMPEN_START_DISTANCE_HU
    return min(
        PAN_MAX_EFFECTIVE_DISTANCE_HU,
        PAN_DAMPEN_START_DISTANCE_HU + headroom * (excess / (excess + PAN_DAMPEN_HALF_SAT_DISTANCE_HU)),
    )


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Right-handed OpenGL column-major view matrix (returned row-major, transpose for GL)."""

    f = _normalize(target - eye)
    s = _normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def perspective_matrix(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Standard OpenGL perspective projection matrix (row-major; pass transpose=GL_TRUE)."""

    f = 1.0 / math.tan(math.radians(max(10.0, min(120.0, fov_y_deg))) / 2.0)
    asp = max(aspect, 1e-4)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / asp
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


@dataclass
class OrbitFlyCamera:
    """Interactive orbit + WASD free-fly camera in Z-up world HU coordinates."""

    target_x: float = 0.0
    target_y: float = 0.0
    target_z: float = 400.0
    yaw_deg: float = -45.0       # angle around +Z; 0 = looking north (+Y), 90 = looking east (+X)
    pitch_deg: float = 38.0      # elevation above horizon (degrees), positive = camera above target
    distance_hu: float = 22000.0
    fov_deg: float = 55.0
    near_hu: float = 32.0
    far_hu: float = 240000.0
    fly_speed_multiplier: float = 1.0
    ortho_mode: bool = False
    ortho_axis: str = ""
    ortho_half_height_hu: float = 2048.0

    MIN_DISTANCE_HU = 160.0
    MAX_DISTANCE_HU = 95000.0
    MIN_PITCH_DEG = -80.0
    MAX_PITCH_DEG = 88.0

    @property
    def target(self) -> np.ndarray:
        return np.array([self.target_x, self.target_y, self.target_z], dtype=np.float64)

    def set_target(self, x: float, y: float, z: float) -> None:
        self.target_x = float(x)
        self.target_y = float(y)
        self.target_z = float(z)

    def forward(self) -> np.ndarray:
        """Unit vector pointing from camera eye toward the target."""
        if self.ortho_mode:
            basis = ortho_basis_for_mode(self.ortho_axis)
            if basis is not None:
                return basis[0]
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        # Eye sits opposite forward; forward points downward when pitch > 0.
        cos_p = math.cos(pitch)
        return np.array([
            math.sin(yaw) * cos_p,
            math.cos(yaw) * cos_p,
            -math.sin(pitch),
        ], dtype=np.float64)

    def eye(self) -> np.ndarray:
        dist = max(32000.0, float(self.distance_hu)) if self.ortho_mode else float(self.distance_hu)
        return self.target - self.forward() * dist

    def right(self) -> np.ndarray:
        if self.ortho_mode:
            basis = ortho_basis_for_mode(self.ortho_axis)
            if basis is not None:
                return _normalize(np.cross(basis[0], basis[1]))
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return _normalize(np.cross(self.forward(), world_up))

    def up(self) -> np.ndarray:
        if self.ortho_mode:
            basis = ortho_basis_for_mode(self.ortho_axis)
            if basis is not None:
                return basis[1]
        return _normalize(np.cross(self.right(), self.forward()))

    def view_matrix(self) -> np.ndarray:
        up_vec = self.up() if self.ortho_mode else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return look_at_matrix(self.eye(), self.target, up_vec)

    def projection_matrix(self, aspect: float) -> np.ndarray:
        if self.ortho_mode:
            half_h = max(64.0, float(self.ortho_half_height_hu))
            half_w = half_h * max(float(aspect), 1e-4)
            return orthographic_matrix(-half_w, half_w, -half_h, half_h, -120000.0, 240000.0)
        return perspective_matrix(self.fov_deg, aspect, self.near_hu, self.far_hu)

    def mvp_matrix(self, aspect: float) -> np.ndarray:
        return (self.projection_matrix(aspect) @ self.view_matrix()).astype(np.float32)

    def orbit(self, dx_px: float, dy_px: float, sensitivity: float = 0.32) -> None:
        self.yaw_deg = (self.yaw_deg + dx_px * sensitivity) % 360.0
        self.pitch_deg = max(self.MIN_PITCH_DEG, min(self.MAX_PITCH_DEG, self.pitch_deg + dy_px * sensitivity))

    def look_in_place(self, dx_px: float, dy_px: float, sensitivity: float = 0.25) -> None:
        """Rotate view around the eye position (FPS free-look)."""

        eye_pos = self.eye()
        self.yaw_deg = (self.yaw_deg + dx_px * sensitivity) % 360.0
        self.pitch_deg = max(self.MIN_PITCH_DEG, min(self.MAX_PITCH_DEG, self.pitch_deg + dy_px * sensitivity))
        new_target = eye_pos + self.forward() * float(self.distance_hu)
        self.set_target(new_target[0], new_target[1], new_target[2])

    def adjust_fly_speed_multiplier(self, wheel_steps: float) -> float:
        """Scale free-fly WASD speed multiplier (0.1x–4.0x) without moving eye() or distance_hu."""

        cur = max(FLY_SPEED_MULT_MIN, min(FLY_SPEED_MULT_MAX, float(self.fly_speed_multiplier)))
        nxt = cur * (FLY_SPEED_MULT_STEP_FACTOR ** float(wheel_steps))
        self.fly_speed_multiplier = round(max(FLY_SPEED_MULT_MIN, min(FLY_SPEED_MULT_MAX, nxt)), 3)
        return self.fly_speed_multiplier

    def fly_speed_hu_per_sec(self, *, boost: bool = False) -> float:
        """Zoom-damped WASD/QE fly speed in HU/s scaled by ``fly_speed_multiplier``."""

        mult = max(FLY_SPEED_MULT_MIN, min(FLY_SPEED_MULT_MAX, float(self.fly_speed_multiplier)))
        return compute_fly_speed_hu_per_sec(self.distance_hu, boost=boost) * mult

    def pan(self, dx_px: float, dy_px: float, viewport_height_px: float = 700.0) -> None:
        """Drag the terrain horizontally/vertically with far-zoom speed damping."""
        if self.ortho_mode:
            world_per_px = (2.0 * max(64.0, float(self.ortho_half_height_hu))) / max(viewport_height_px, 1.0)
            delta = (-self.right() * dx_px + self.up() * dy_px) * world_per_px
            self.set_target(self.target_x + delta[0], self.target_y + delta[1], self.target_z + delta[2])
            return
        eff_dist = compute_pan_effective_distance_hu(self.distance_hu)
        world_per_px = 2.0 * eff_dist * math.tan(math.radians(self.fov_deg / 2.0)) / max(viewport_height_px, 1.0)
        # Keep pan mostly parallel to ground plane for natural map navigation.
        r = self.right()
        fwd_flat = _normalize(np.array([self.forward()[0], self.forward()[1], 0.0], dtype=np.float64))
        delta = (-r * dx_px + fwd_flat * dy_px) * world_per_px
        self.set_target(self.target_x + delta[0], self.target_y + delta[1], self.target_z)

    def zoom(self, wheel_steps: float) -> None:
        factor = 0.86 ** wheel_steps
        if self.ortho_mode:
            self.ortho_half_height_hu = max(64.0, min(64000.0, float(self.ortho_half_height_hu) * factor))
            return
        self.distance_hu = max(self.MIN_DISTANCE_HU, min(self.MAX_DISTANCE_HU, self.distance_hu * factor))

    def fly(self, forward_amount: float, right_amount: float, up_amount: float) -> None:
        """Move both eye and target along camera basis (WASD / QE)."""

        delta = (
            self.forward() * float(forward_amount)
            + self.right() * float(right_amount)
            + np.array([0.0, 0.0, 1.0], dtype=np.float64) * float(up_amount)
        )
        self.set_target(self.target_x + delta[0], self.target_y + delta[1], self.target_z + delta[2])

    def preset_overview(self, width_hu: float, height_hu: float, mean_z: float = 400.0) -> None:
        span = max(width_hu, height_hu, 4096.0)
        self.set_target(0.0, 0.0, mean_z)
        self.yaw_deg = 0.0
        self.pitch_deg = 44.0
        self.distance_hu = min(self.MAX_DISTANCE_HU, span * 0.92)

    def preset_focus(self, x: float, y: float, z: float, *, yaw_deg: float = 45.0, pitch_deg: float = 28.0, distance_hu: float = 4200.0) -> None:
        self.set_target(x, y, z)
        self.yaw_deg = yaw_deg
        self.pitch_deg = pitch_deg
        self.distance_hu = max(self.MIN_DISTANCE_HU, min(self.MAX_DISTANCE_HU, distance_hu))

    def preset_ground_eye(self, x: float, y: float, ground_z: float, *, yaw_deg: float = 90.0, eye_height_hu: float = 96.0) -> None:
        """Place camera eye at player/tank height above ``(x, y, ground_z)`` looking forward."""

        self.yaw_deg = yaw_deg
        self.pitch_deg = 2.0
        self.distance_hu = 600.0
        eye = np.array([x, y, ground_z + eye_height_hu], dtype=np.float64)
        target = eye + self.forward() * self.distance_hu
        self.set_target(target[0], target[1], target[2])

    def ray_from_screen(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: float,
        viewport_height: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """World-space ray ``(origin, unit_direction)`` through screen pixel ``(screen_x, screen_y)``."""

        w = max(float(viewport_width), 1.0)
        h = max(float(viewport_height), 1.0)
        ndc_x = (2.0 * screen_x / w) - 1.0
        ndc_y = 1.0 - (2.0 * screen_y / h)
        inv_mvp = np.linalg.inv(self.mvp_matrix(w / h).astype(np.float64))
        near_pt = inv_mvp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64)
        far_pt = inv_mvp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)
        near_w = near_pt[:3] / near_pt[3]
        far_w = far_pt[:3] / far_pt[3]
        return near_w, _normalize(far_w - near_w)


def _sample_z(field: HeightField, x: float, y: float, z_scale: float) -> float:
    rows, cols = field.values.shape
    gx = float(np.clip((x + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0))
    gy = float(np.clip((y + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0))
    x0 = min(int(math.floor(gx)), max(0, cols - 2))
    y0 = min(int(math.floor(gy)), max(0, rows - 2))
    x1 = min(x0 + 1, cols - 1)
    y1 = min(y0 + 1, rows - 1)
    fx, fy = gx - x0, gy - y0
    v = field.values
    top = float(v[y0, x0]) * (1.0 - fx) + float(v[y0, x1]) * fx
    bot = float(v[y1, x0]) * (1.0 - fx) + float(v[y1, x1]) * fx
    return (top * (1.0 - fy) + bot * fy) * z_scale


def intersect_heightfield(
    field: HeightField,
    origin: np.ndarray,
    direction: np.ndarray,
    *,
    z_scale: float = 1.0,
) -> tuple[Point2D, float] | None:
    """Fast ray-march + binary refinement against ``field`` bounding box; returns ``(Point2D, z_hu)``."""

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    z_min = float(field.values.min()) * z_scale - 64.0
    z_max = float(field.values.max()) * z_scale + 64.0

    # Slab intersection with world AABB
    bmin = np.array([-half_w, -half_h, z_min], dtype=np.float64)
    bmax = np.array([half_w, half_h, z_max], dtype=np.float64)
    t_enter, t_exit = 0.0, 200000.0
    for axis in range(3):
        d = float(direction[axis])
        o = float(origin[axis])
        if abs(d) < 1e-9:
            if o < bmin[axis] or o > bmax[axis]:
                return None
        else:
            t1 = (bmin[axis] - o) / d
            t2 = (bmax[axis] - o) / d
            t_enter = max(t_enter, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
            if t_enter > t_exit:
                return None

    span = t_exit - t_enter
    if span <= 0.0:
        return None
    steps = max(160, int(round(160 * max(1.0, float(z_scale)))))
    dt = span / steps
    prev_t = t_enter
    prev_p = origin + direction * prev_t
    prev_diff = float(prev_p[2]) - _sample_z(field, float(prev_p[0]), float(prev_p[1]), z_scale)
    for i in range(1, steps + 1):
        t = t_enter + i * dt
        p = origin + direction * t
        diff = float(p[2]) - _sample_z(field, float(p[0]), float(p[1]), z_scale)
        if diff <= 0.0 <= prev_diff or diff <= 0.0 and i == 1:
            lo, hi = prev_t, t
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                mp = origin + direction * mid
                if float(mp[2]) - _sample_z(field, float(mp[0]), float(mp[1]), z_scale) > 0.0:
                    lo = mid
                else:
                    hi = mid
            hit = origin + direction * hi
            hz = _sample_z(field, float(hit[0]), float(hit[1]), 1.0)
            return Point2D(float(hit[0]), float(hit[1])), hz
        prev_t, prev_diff = t, diff
    return None


__all__ = [
    "FLY_BASE_SPEED_HU_PER_SEC",
    "FLY_BOOST_MAX_SPEED_HU_PER_SEC",
    "FLY_BOOST_MULTIPLIER",
    "FLY_MAX_SPEED_HU_PER_SEC",
    "FLY_SPEED_HALF_SAT_DISTANCE_HU",
    "FLY_SPEED_REF_DISTANCE_HU",
    "LINUX_FLY_SCANCODES",
    "OrbitFlyCamera",
    "PAN_DAMPEN_HALF_SAT_DISTANCE_HU",
    "PAN_DAMPEN_START_DISTANCE_HU",
    "PAN_MAX_EFFECTIVE_DISTANCE_HU",
    "WINDOWS_FLY_SCANCODES",
    "compute_fly_speed_hu_per_sec",
    "compute_pan_effective_distance_hu",
    "intersect_heightfield",
    "look_at_matrix",
    "perspective_matrix",
    "platform_fly_scancode_map",
    "resolve_fly_action_from_scancode",
]
