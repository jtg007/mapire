"""Persistent custom 2D skybox choice of a V2 project (D-141).

The project stores *which* 360-degree panorama was converted, how it was
converted, and the atmosphere values that the conversion measured.  Export
uses exactly these stored values, so a reopened project reproduces the same
light/fog entities without re-reading the panorama.  The pixel conversion
itself lives in ``source/skybox_2d.py``; this module has no Source paths or
VMF strings beyond the plain colour quadruples the atmosphere carries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

SKYBOX_FACE_SIZES_PX: tuple[int, ...] = (1024, 2048)
SKYBOX_FORMATS: tuple[str, ...] = ("bgr888", "dxt1")
SKYBOX_EXPOSURE_RANGE_EV: tuple[float, float] = (-3.0, 3.0)
# Brightness value range accepted for light_environment _light/_ambient (4th component).
SKYBOX_BRIGHTNESS_RANGE: tuple[int, int] = (1, 5000)
_SKYNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _colour_ok(value: object, channels: tuple[int, ...]) -> bool:
    if not isinstance(value, str):
        return False
    parts = value.split()
    if len(parts) not in channels:
        return False
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        return False
    return all(0 <= number <= 255 for number in numbers[:3]) and all(number >= 0 for number in numbers)


@dataclass(frozen=True)
class SkyboxSettings:
    """One converted panorama plus the atmosphere derived from it."""

    panorama_path: str
    panorama_sha256: str
    skyname: str
    face_size_px: int = 1024
    vtf_format: str = "bgr888"
    sun_pitch_degrees: float = -45.0
    sun_yaw_degrees: float = 150.0
    sun_light: str = "255 255 255 450"
    ambient_light: str = "170 185 210 170"
    env_sun_color: str = "255 243 174"
    fog_color: str = "190 195 205"
    # Conversion options (change the pixels and the measured atmosphere).
    exposure_ev: float = 0.0
    rotation_degrees: float = 0.0
    # Export options (change only the light/fog entity values).
    sun_brightness: int = 450
    ambient_brightness: int = 170
    match_atmosphere: bool = True
    env_sun_enabled: bool = True

    def issues(self) -> tuple[tuple[str, str, str], ...]:
        """Return ``(code, field, message)`` triples; empty when valid."""

        found: list[tuple[str, str, str]] = []
        if not isinstance(self.panorama_path, str) or not self.panorama_path.strip():
            found.append(("invalid_value", "panorama_path", "panorama path must be a non-empty string"))
        if not isinstance(self.panorama_sha256, str) or not _SHA256_PATTERN.match(self.panorama_sha256):
            found.append(("invalid_value", "panorama_sha256", "expected 64 lowercase hex digits"))
        if not isinstance(self.skyname, str) or not _SKYNAME_PATTERN.match(self.skyname):
            found.append(("invalid_value", "skyname", "skyname must match ^[a-zA-Z0-9_]+$"))
        if isinstance(self.face_size_px, bool) or self.face_size_px not in SKYBOX_FACE_SIZES_PX:
            found.append(("invalid_value", "face_size_px", f"face size must be one of {SKYBOX_FACE_SIZES_PX}"))
        if self.vtf_format not in SKYBOX_FORMATS:
            found.append(("invalid_value", "vtf_format", f"format must be one of {SKYBOX_FORMATS}"))
        for name in ("sun_pitch_degrees", "sun_yaw_degrees"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                found.append(("invalid_value", name, "must be a finite number"))
        if isinstance(self.sun_pitch_degrees, (int, float)) and not -90.0 <= self.sun_pitch_degrees <= 90.0:
            found.append(("invalid_value", "sun_pitch_degrees", "pitch must lie in [-90, 90]"))
        for name in ("exposure_ev", "rotation_degrees"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                found.append(("invalid_value", name, "must be a finite number"))
        if isinstance(self.exposure_ev, (int, float)) and not (
            SKYBOX_EXPOSURE_RANGE_EV[0] <= self.exposure_ev <= SKYBOX_EXPOSURE_RANGE_EV[1]
        ):
            found.append(("invalid_value", "exposure_ev", f"exposure must lie in {SKYBOX_EXPOSURE_RANGE_EV} EV"))
        if isinstance(self.rotation_degrees, (int, float)) and not 0.0 <= self.rotation_degrees < 360.0:
            found.append(("invalid_value", "rotation_degrees", "rotation must lie in [0, 360)"))
        for name in ("sun_brightness", "ambient_brightness"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not SKYBOX_BRIGHTNESS_RANGE[0] <= value <= SKYBOX_BRIGHTNESS_RANGE[1]
            ):
                found.append(("invalid_value", name, f"brightness must be an integer in {SKYBOX_BRIGHTNESS_RANGE}"))
        for name in ("match_atmosphere", "env_sun_enabled"):
            if not isinstance(getattr(self, name), bool):
                found.append(("invalid_type", name, "must be a bool"))
        for name in ("sun_light", "ambient_light"):
            if not _colour_ok(getattr(self, name), (4,)):
                found.append(("invalid_value", name, "expected 'R G B brightness'"))
        for name in ("env_sun_color", "fog_color"):
            if not _colour_ok(getattr(self, name), (3,)):
                found.append(("invalid_value", name, "expected 'R G B'"))
        return tuple(found)

    def conversion_key(self) -> dict[str, object]:
        """Everything that determines the 12 output files (cache identity)."""

        return {
            "panorama_sha256": self.panorama_sha256,
            "skyname": self.skyname,
            "face_size_px": self.face_size_px,
            "vtf_format": self.vtf_format,
            "exposure_ev": float(self.exposure_ev),
            "rotation_degrees": float(self.rotation_degrees),
        }


__all__ = [
    "SKYBOX_BRIGHTNESS_RANGE",
    "SKYBOX_EXPOSURE_RANGE_EV",
    "SKYBOX_FACE_SIZES_PX",
    "SKYBOX_FORMATS",
    "SkyboxSettings",
]
