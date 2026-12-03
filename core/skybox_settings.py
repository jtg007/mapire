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
# Never drown distant 3D-skybox peaks in 100% opaque fog: keep ~28-35% sunlight & rock detail visible.
MIN_FOG_MAX_DENSITY: float = 0.65
MAX_FOG_MAX_DENSITY: float = 0.72
DEFAULT_FOG_MAX_DENSITY: float = 0.70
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


def parse_rgb(color: str) -> tuple[int, int, int]:
    """Parse the first three RGB integer channels of a Source color string."""

    parts = color.split()
    if len(parts) < 3:
        raise ValueError(f"expected at least 3 color channels, got {color!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def format_rgb(r: float, g: float, b: float) -> str:
    """Clamp and format floating-point RGB channels into a Source ``'R G B'`` string."""

    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"{ri} {gi} {bi}"


def sun_fog_direction(sun_yaw_degrees: float) -> str:
    """Return unit ``'dx dy 0'`` fog direction vector pointing toward the visible sun."""

    # Source light_environment yaw is light travel direction; the sun sits opposite (+180 deg).
    az_rad = math.radians((float(sun_yaw_degrees) + 180.0) % 360.0)
    dx = round(math.cos(az_rad), 4)
    dy = round(math.sin(az_rad), 4)
    return f"{dx:g} {dy:g} 0"


def clamp_fog_max_density(value: float | None = None) -> float:
    """Clamp ``fogmaxdensity`` into ``[0.68, 0.75]`` so distant peaks keep sunlight and texture."""

    if value is None or not math.isfinite(float(value)):
        return DEFAULT_FOG_MAX_DENSITY
    return max(MIN_FOG_MAX_DENSITY, min(MAX_FOG_MAX_DENSITY, float(value)))


def derive_secondary_fog_color(horizon_fog_color: str, *, sun_light: str | None = None) -> str:
    """Derive a subtly sun-warmed secondary horizon fog color for Source ``fogblend=1``."""

    r, g, b = parse_rgb(horizon_fog_color)
    if sun_light:
        sr, sg, sb = parse_rgb(sun_light)
    else:
        sr, sg, sb = (255, 240, 206)
    # Subtle forward-scatter warmth toward the sunlit horizon keeps atmospheric transition seamless.
    r2 = r + (sr - r) * 0.16 + 5.0
    g2 = g + (sg - g) * 0.12 + 3.0
    b2 = b + (sb - b) * 0.05
    return format_rgb(r2, g2, b2)


def balance_sun_and_ambient(sun_light: str, ambient_light: str) -> tuple[str, str]:
    """Ensure natural warm direct sunlight + cooler sky ambient contrast while preserving brightness."""

    sun_parts = sun_light.split()
    amb_parts = ambient_light.split()
    sr, sg, sb = (int(sun_parts[0]), int(sun_parts[1]), int(sun_parts[2]))
    s_bright = int(sun_parts[3]) if len(sun_parts) >= 4 else 450
    ar, ag, ab = (int(amb_parts[0]), int(amb_parts[1]), int(amb_parts[2]))
    a_bright = int(amb_parts[3]) if len(amb_parts) >= 4 else 170

    # Gentle warm key nudge if sunlight is cold/sterile white (R <= B + 4).
    if sr <= sb + 4:
        wr = sr * 0.84 + 255.0 * 0.16
        wg = sg * 0.84 + 242.0 * 0.16
        wb = sb * 0.84 + 212.0 * 0.16
    else:
        wr, wg, wb = float(sr), float(sg), float(sb)

    # Gentle cool sky-fill nudge so shadows stay cooler than direct sunlight (B > R).
    if ab <= ar + 8:
        cr = ar * 0.82 + 150.0 * 0.18
        cg = ag * 0.82 + 178.0 * 0.18
        cb = ab * 0.82 + 218.0 * 0.18
    else:
        cr, cg, cb = float(ar), float(ag), float(ab)

    return (f"{format_rgb(wr, wg, wb)} {s_bright}", f"{format_rgb(cr, cg, cb)} {a_bright}")


def scale_skybox_fog_distances(
    fog_start_hu: float,
    fog_end_hu: float,
    *,
    scale: float = 16.0,
) -> tuple[float, float]:
    """Scale world-space fog distances by ``1 / scale`` for Source ``sky_camera``."""

    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError("scale must be finite and > 0")
    return (float(fog_start_hu) / float(scale), float(fog_end_hu) / float(scale))


def derive_tonemap_setup(
    sun_pitch_degrees: float = -46.0,
    *,
    sun_brightness: int = 520,
    ambient_brightness: int = 265,
) -> dict[str, float]:
    """Return a crisp, clear-contrast, anti-blowout ``env_tonemap_controller`` parameter set."""

    elev = max(10.0, min(85.0, abs(float(sun_pitch_degrees))))
    # Lower sun angles get a touch more exposure latitude and slightly warmer/softer bloom ceiling.
    low_sun_t = max(0.0, min(1.0, (46.0 - elev) / 36.0))
    bright_ratio = max(0.5, min(2.0, float(sun_brightness) / max(float(ambient_brightness), 1.0) / 2.2))
    auto_min = round(0.78 - 0.04 * low_sun_t, 3)
    auto_max = round(min(1.30, 1.16 + 0.08 * low_sun_t + 0.03 * (bright_ratio - 1.0)), 3)
    bloom_scale = round(0.18 + 0.05 * low_sun_t, 3)
    return {
        "auto_exposure_min": auto_min,
        "auto_exposure_max": auto_max,
        "bloom_scale": bloom_scale,
        "bloom_exponent": 2.6,
        "bloom_saturation": 0.90,
    }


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
    sun_light: str = "255 244 218 450"
    ambient_light: str = "162 184 218 170"
    env_sun_color: str = "255 243 174"
    fog_color: str = "190 198 210"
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

    def fog_direction(self) -> str:
        """Unit fog direction pointing toward the visible sun disc."""

        return sun_fog_direction(self.sun_yaw_degrees)

    def secondary_fog_color(self) -> str:
        """Subtly sun-warmed secondary horizon fog color for ``fogblend=1``."""

        return derive_secondary_fog_color(self.fog_color, sun_light=self.sun_light)

    def balanced_lighting(self) -> tuple[str, str]:
        """Return balanced ``(sun_light, ambient_light)`` with warm key and cooler sky fill."""

        return balance_sun_and_ambient(self.sun_light, self.ambient_light)

    def sky_camera_fog_distances(
        self, fog_start_hu: float, fog_end_hu: float, *, scale: float = 16.0
    ) -> tuple[float, float]:
        """Return exact ``/ scale`` fog distances for ``sky_camera``."""

        return scale_skybox_fog_distances(fog_start_hu, fog_end_hu, scale=scale)

    def tonemap_setup(self) -> dict[str, float]:
        """Return subtle ``env_tonemap_controller`` parameters tuned to this skybox."""

        return derive_tonemap_setup(
            self.sun_pitch_degrees,
            sun_brightness=self.sun_brightness,
            ambient_brightness=self.ambient_brightness,
        )


__all__ = [
    "DEFAULT_FOG_MAX_DENSITY",
    "MAX_FOG_MAX_DENSITY",
    "MIN_FOG_MAX_DENSITY",
    "SKYBOX_BRIGHTNESS_RANGE",
    "SKYBOX_EXPOSURE_RANGE_EV",
    "SKYBOX_FACE_SIZES_PX",
    "SKYBOX_FORMATS",
    "SkyboxSettings",
    "balance_sun_and_ambient",
    "clamp_fog_max_density",
    "derive_secondary_fog_color",
    "derive_tonemap_setup",
    "format_rgb",
    "parse_rgb",
    "scale_skybox_fog_distances",
    "sun_fog_direction",
]
