"""Pure-core static accent lighting descriptor (0-edict ``light_spot`` / ``light``).

Shared by live VMF light evaluation (:mod:`core.scene.vmf_lights`) and live OpenGL 3.3
viewport rendering (:mod:`ui.accent_lights_3d`).

Pure Core + stdlib (zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StaticAccentLight:
    """World-space static ``light_spot`` / ``light`` descriptor for OpenGL 3.3 live lighting."""

    light_id: str
    light_kind: str  # "light_spot" | "light"
    x: float
    y: float
    z: float
    pitch_degrees: float
    yaw_degrees: float
    dir_xyz: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    intensity: float
    inner_cone: float
    outer_cone: float
    fifty_percent_distance: float
    zero_percent_distance: float
    source_tag: str = "vmf_live_light"


def _normalize_vec3(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag <= 1e-9:
        return (0.0, 0.0, -1.0)
    return (dx / mag, dy / mag, dz / mag)


def direction_to_source_pitch_yaw(
    dx: float,
    dy: float,
    dz: float,
    *,
    fallback_yaw_deg: float = 0.0,
) -> tuple[float, float]:
    """Convert unit aim vector ``(dx, dy, dz)`` into Source ``light_spot`` ``(pitch, yaw)``.

    In Source Engine, negative ``pitch`` aims downward (``-90`` = straight down ``(0, 0, -1)``).
    """

    nx, ny, nz = _normalize_vec3(dx, dy, dz)
    horiz = math.hypot(nx, ny)
    pitch = math.degrees(math.atan2(nz, horiz))
    yaw = math.degrees(math.atan2(ny, nx)) % 360.0 if horiz > 1e-5 else (float(fallback_yaw_deg) % 360.0)
    return round(pitch, 3), round(yaw, 3)


__all__ = [
    "StaticAccentLight",
    "direction_to_source_pitch_yaw",
]
