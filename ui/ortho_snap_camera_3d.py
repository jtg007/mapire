"""Qt-free 1-key Orthographic Snap camera controller for the unified 3D viewport (Etappe 3A.3).

Switches the single large 3D viewport losslessly between Perspective and true orthographic
``Top`` / ``Front`` / ``Side`` views without splitting into a legacy 4-pane Hammer layout:
- Saves the exact pre-snap perspective pose ``(yaw_deg, pitch_deg, distance_hu, fov_deg)``
  so returning to ``perspective`` restores the exact camera angle and zoom.
- Composes seamlessly with ``Z-Cutaway`` for clean horizontal floor-plan and architectural
  cross-section views.
- Normal RMB free-look or orbit seamlessly exits ortho back into 3D perspective.

Zero Qt, OpenGL, ``source.*``, or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

OrthoViewMode = Literal["perspective", "top", "front", "side"]
ORTHO_VIEW_MODES: tuple[OrthoViewMode, ...] = ("perspective", "top", "front", "side")

ORTHO_VIEW_LABELS: dict[OrthoViewMode, str] = {
    "perspective": "3D",
    "top": "Top",
    "front": "Front",
    "side": "Side",
}

# Exact canonical view directions (forward unit vector from eye->target) & screen-up vectors
# avoiding gimbal singularity on straight-down Top view.
_ORTHO_BASIS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = {
    # mode -> (forward, up, fallback_yaw_deg, fallback_pitch_deg)
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 0.0, 88.0),
    "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0),
    "side": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 270.0, 0.0),
}


def orthographic_matrix(
    left: float,
    right: float,
    bottom: float,
    top: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Standard OpenGL orthographic projection matrix (row-major; pass ``transpose=GL_TRUE``)."""
    rl = max(1e-4, float(right) - float(left))
    tb = max(1e-4, float(top) - float(bottom))
    fn = max(1e-4, float(far) - float(near))
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / rl
    m[1, 1] = 2.0 / tb
    m[2, 2] = -2.0 / fn
    m[0, 3] = -(float(right) + float(left)) / rl
    m[1, 3] = -(float(top) + float(bottom)) / tb
    m[2, 3] = -(float(far) + float(near)) / fn
    m[3, 3] = 1.0
    return m


def ortho_basis_for_mode(mode: str) -> tuple[np.ndarray, np.ndarray] | None:
    spec = _ORTHO_BASIS.get(str(mode or "").strip().lower())
    if spec is None:
        return None
    fwd, up, _y, _p = spec
    return (np.array(fwd, dtype=np.float64), np.array(up, dtype=np.float64))


@dataclass(frozen=True)
class SavedPerspectivePose:
    """Exact pre-ortho perspective camera state restored losslessly on exit."""

    yaw_deg: float
    pitch_deg: float
    distance_hu: float
    fov_deg: float


class OrthoSnapController:
    """Stateful lossless 1-key Ortho-Snap controller attached to an :class:`OrbitFlyCamera`."""

    def __init__(self) -> None:
        self._mode: OrthoViewMode = "perspective"
        self._last_ortho_mode: OrthoViewMode = "top"
        self._saved_pose: SavedPerspectivePose | None = None

    @property
    def mode(self) -> OrthoViewMode:
        return self._mode

    @property
    def is_ortho(self) -> bool:
        return self._mode != "perspective"

    @property
    def saved_perspective_pose(self) -> SavedPerspectivePose | None:
        return self._saved_pose

    def snap_to(self, camera: Any, mode: OrthoViewMode) -> OrthoViewMode:
        """Switch *camera* losslessly to *mode* (``perspective``, ``top``, ``front``, or ``side``)."""
        norm = str(mode or "perspective").strip().lower()
        if norm not in ORTHO_VIEW_MODES:
            raise ValueError(f"Unsupported ortho view mode {mode!r}; expected one of {ORTHO_VIEW_MODES}")
        target_mode: OrthoViewMode = norm  # type: ignore[assignment]

        if target_mode == "perspective":
            return self.exit_to_perspective(camera, restore_angles=True)

        # Capture perspective pose once when transitioning from 3D -> Ortho.
        if self._mode == "perspective":
            self._saved_pose = SavedPerspectivePose(
                yaw_deg=float(camera.yaw_deg),
                pitch_deg=float(camera.pitch_deg),
                distance_hu=float(camera.distance_hu),
                fov_deg=float(camera.fov_deg),
            )
            half_h = max(
                128.0,
                float(camera.distance_hu) * math.tan(math.radians(max(10.0, float(camera.fov_deg)) * 0.5)),
            )
            camera.ortho_half_height_hu = half_h

        _fwd, _up, yaw_deg, pitch_deg = _ORTHO_BASIS[target_mode]
        camera.ortho_mode = True
        camera.ortho_axis = target_mode
        camera.yaw_deg = float(yaw_deg)
        camera.pitch_deg = float(pitch_deg)
        self._mode = target_mode
        self._last_ortho_mode = target_mode
        return self._mode

    def toggle_mode(self, camera: Any, mode: OrthoViewMode) -> OrthoViewMode:
        """Snap to *mode*, or return losslessly to perspective if *mode* is already active."""
        if mode == "perspective":
            return self.exit_to_perspective(camera, restore_angles=True)
        if self._mode == mode:
            return self.exit_to_perspective(camera, restore_angles=True)
        return self.snap_to(camera, mode)

    def toggle_last_ortho(self, camera: Any) -> OrthoViewMode:
        """Numpad-5 style toggle between Perspective and the last active Ortho axis."""
        if self.is_ortho:
            return self.exit_to_perspective(camera, restore_angles=True)
        return self.snap_to(camera, self._last_ortho_mode)

    def exit_to_perspective(
        self,
        camera: Any,
        *,
        restore_angles: bool = True,
    ) -> OrthoViewMode:
        """Exit orthographic mode back into 3D perspective (preserving current pan target)."""
        if not self.is_ortho and not camera.ortho_mode:
            return "perspective"
        saved = self._saved_pose
        camera.ortho_mode = False
        camera.ortho_axis = ""
        if saved is not None:
            camera.fov_deg = float(saved.fov_deg)
            tan_half = max(1e-4, math.tan(math.radians(max(10.0, saved.fov_deg) * 0.5)))
            # Keep framing scale matched to current ortho zoom while preserving saved orientation!
            derived_dist = float(camera.ortho_half_height_hu) / tan_half
            camera.distance_hu = max(camera.MIN_DISTANCE_HU, min(camera.MAX_DISTANCE_HU, derived_dist))
            if restore_angles:
                camera.yaw_deg = float(saved.yaw_deg)
                camera.pitch_deg = float(saved.pitch_deg)
            elif self._mode == "top":
                # Smoothly tilt out of straight-down Top view when user starts RMB free-look/orbit.
                camera.yaw_deg = float(saved.yaw_deg)
                camera.pitch_deg = max(25.0, min(65.0, float(saved.pitch_deg)))
        self._mode = "perspective"
        self._saved_pose = None
        return "perspective"


__all__ = [
    "ORTHO_VIEW_LABELS",
    "ORTHO_VIEW_MODES",
    "OrthoSnapController",
    "OrthoViewMode",
    "SavedPerspectivePose",
    "ortho_basis_for_mode",
    "orthographic_matrix",
]
