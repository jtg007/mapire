"""Non-destructive VMF atmosphere, skybox, fog, and tonemap overrides (VMF 2a).

Pure core module (no Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``).
Persisted in the optional ``world_overrides`` slot of ``*.mapire.json`` sidecars while
keeping ``schema_version = 1`` 100% backward-compatible.

Hard Source Engine Rules enforced here:
- ``env_fog_controller`` must carry ``fogenable "1"``, ``spawnflags "1"`` (Master),
  and an explicit positive ``farz >= 49152`` computed via :func:`compute_safe_farz_hu`
  strictly beyond the playable 3D diagonal + 8192 HU (never ``farz "-1"``).
- ``sky_camera`` fog distances (``fogstart`` / ``fogend``) ALWAYS carry exact undivided
  world-unit distances matching ``env_fog_controller`` (never divide by 16).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import TYPE_CHECKING, Any, Sequence

from ..skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    format_rgb,
    parse_rgb,
    sun_fog_direction,
)
from .vmf_lights import resolve_source_light_direction
from .vmf_math import kv_ci as _kv_ci

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

DEFAULT_SAFE_FARZ_HU: int = 49152
DEFAULT_SUN_PITCH_DEGREES: float = -46.0
DEFAULT_SUN_YAW_DEGREES: float = 142.0
DEFAULT_SUN_LIGHT: str = "255 222 170 450"
DEFAULT_AMBIENT_LIGHT: str = "142 174 210 220"
DEFAULT_ENV_SUN_COLOR: str = "244 214 166"
DEFAULT_FOG_COLOR: str = "174 202 230"
DEFAULT_FOG_START_HU: float = 4000.0
DEFAULT_FOG_END_HU: float = 24000.0

_SUN_GAIN_PER_BRIGHTNESS: float = 1.28 / 450.0
_AMBIENT_GAIN_PER_BRIGHTNESS: float = 0.70 / 170.0
_SKYNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")
_UNSAFE_VMF_CHARS = frozenset('"\r\n{}')

# Curated Empires / Source 2013 skybox presets offered as quick choices in VMF mode.
COMMON_VMF_SKYBOXES: tuple[str, ...] = (
    "empsky_day3_",
    "sky20",
    "sky_day01_01",
    "sky_day01_04",
    "sky_day01_05",
    "sky_day01_06",
    "sky_day01_08",
    "sky_day01_09",
    "sky_day02_01",
    "sky_day02_05",
    "sky_day02_09",
    "sky_day03_01",
    "sky_wasteland02",
)


def compute_safe_farz_hu(
    world_width_hu: float,
    world_height_hu: float,
    max_height_span_hu: float = 4096.0,
) -> int:
    """Return a positive ``env_fog_controller`` ``farz`` safely beyond the 3D map diagonal (+8192 HU).

    Matches ``source.compiler.lighting.compute_safe_farz_hu`` exactly so core, UI,
    and exporter obey the same Hard Source Engine Rule without cross-layer imports.
    """

    diag_3d = math.hypot(float(world_width_hu), float(world_height_hu), max(float(max_height_span_hu), 0.0))
    needed = max(float(DEFAULT_SAFE_FARZ_HU), diag_3d + 8192.0)
    return int(math.ceil(needed / 1024.0)) * 1024


def validate_skyname(value: str) -> str:
    """Validate a Source ``world.skyname`` token."""

    cleaned = str(value).strip()
    if not cleaned or not _SKYNAME_PATTERN.match(cleaned):
        raise ValueError(f"Invalid skyname {value!r}: must match ^[a-zA-Z0-9_]+$")
    return cleaned


def _validate_safe_str(value: str, label: str) -> str:
    cleaned = str(value).strip()
    if any(ch in _UNSAFE_VMF_CHARS for ch in cleaned):
        raise ValueError(f"{label} contains characters not allowed in a VMF value")
    return cleaned


def parse_source_color_quad(raw: str | None) -> tuple[tuple[float, float, float], float] | None:
    """Parse ``'R G B [brightness]'`` into normalized ``((r, g, b), brightness)``."""

    if not raw:
        return None
    parts = str(raw).strip().split()
    if len(parts) < 3:
        return None
    try:
        r = max(0.0, min(1.0, float(parts[0]) / 255.0))
        g = max(0.0, min(1.0, float(parts[1]) / 255.0))
        b = max(0.0, min(1.0, float(parts[2]) / 255.0))
        br = float(parts[3]) if len(parts) >= 4 else 250.0
    except ValueError:
        return None
    if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b) and math.isfinite(br)):
        return None
    return (r, g, b), max(0.0, br)


def format_source_color_quad(rgb_01: tuple[float, float, float], brightness: float) -> str:
    """Format normalized RGB + brightness into Source ``'R G B brightness'``."""

    rgb_str = format_rgb(rgb_01[0] * 255.0, rgb_01[1] * 255.0, rgb_01[2] * 255.0)
    return f"{rgb_str} {max(0, int(round(brightness)))}"


def format_source_rgb(rgb_01: tuple[float, float, float]) -> str:
    """Format normalized RGB into Source ``'R G B'``."""

    return format_rgb(rgb_01[0] * 255.0, rgb_01[1] * 255.0, rgb_01[2] * 255.0)


def sun_direction_from_pitch_yaw(pitch_degrees: float, yaw_degrees: float) -> tuple[float, float, float]:
    """Return unit vector pointing TOWARD the sun from Source ``light_environment`` ``(pitch, yaw)``.

    In Source Engine, negative ``pitch`` (e.g. ``-46``) shines downward onto the map,
    so the vector toward the visible sun rises with elevation ``-pitch``.
    """

    elev = math.radians(-float(pitch_degrees))
    yaw = math.radians(float(yaw_degrees))
    sx = -math.cos(elev) * math.cos(yaw)
    sy = -math.cos(elev) * math.sin(yaw)
    sz = math.sin(elev)
    length = math.sqrt(sx * sx + sy * sy + sz * sz)
    if length <= 1e-6:
        return (0.45, -0.35, 0.82)
    return (sx / length, sy / length, sz / length)


def pitch_yaw_from_sun_direction(sun_dir: tuple[float, float, float]) -> tuple[float, float]:
    """Recover approximate Source ``(pitch_deg, yaw_deg)`` from a sun-to-sky unit vector."""

    sx, sy, sz = float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2])
    length = math.sqrt(sx * sx + sy * sy + sz * sz)
    if length <= 1e-6:
        return (DEFAULT_SUN_PITCH_DEGREES, DEFAULT_SUN_YAW_DEGREES)
    sx, sy, sz = sx / length, sy / length, sz / length
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, abs(sz)))))
    pitch_deg = -max(5.0, min(89.0, elev_deg))
    yaw_deg = math.degrees(math.atan2(-sy, -sx)) % 360.0
    return (round(pitch_deg, 2), round(yaw_deg, 2))


def _opt_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number, not bool")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{field_name} must be finite")
    return f


def _opt_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not bool")
    return int(round(float(value)))


def _opt_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    low = str(value).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {field_name}: {value!r}")


def _opt_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    s = _validate_safe_str(str(value), field_name)
    return s if s else None


@dataclass(frozen=True)
class VmfWorldOverrides:
    """Non-destructive atmosphere, skybox, fog, shadow, and tonemap overrides in ``*.mapire.json``."""

    skyname: str | None = None
    sun_pitch: float | None = None
    sun_yaw: float | None = None
    sun_light: str | None = None
    ambient_light: str | None = None
    env_sun_enabled: bool | None = None
    env_sun_color: str | None = None
    shadow_angles: str | None = None
    shadow_color: str | None = None
    shadow_distance: float | None = None
    fog_enabled: bool | None = None
    fog_master: bool | None = None
    fog_color: str | None = None
    fog_color2: str | None = None
    fog_blend: bool | None = None
    fog_dir: str | None = None
    fog_start: float | None = None
    fog_end: float | None = None
    fog_max_density: float | None = None
    farz: int | None = None
    sync_sky_camera_fog: bool = False
    tonemap_min_exposure: float | None = None
    tonemap_max_exposure: float | None = None
    tonemap_bloom_scale: float | None = None
    tonemap_bloom_exponent: float | None = None
    tonemap_bloom_saturation: float | None = None

    def __post_init__(self) -> None:
        if self.skyname is not None:
            object.__setattr__(self, "skyname", validate_skyname(self.skyname))
        for fname in (
            "sun_light",
            "ambient_light",
            "env_sun_color",
            "shadow_angles",
            "shadow_color",
            "fog_color",
            "fog_color2",
            "fog_dir",
        ):
            val = getattr(self, fname)
            if val is not None:
                cleaned = _validate_safe_str(val, fname)
                object.__setattr__(self, fname, cleaned or None)
        if self.sun_pitch is not None:
            p = float(self.sun_pitch)
            if not math.isfinite(p) or not (-90.0 <= p <= 90.0):
                raise ValueError(f"sun_pitch must lie in [-90, 90], got {self.sun_pitch!r}")
            object.__setattr__(self, "sun_pitch", round(p, 3))
        if self.sun_yaw is not None:
            y = float(self.sun_yaw)
            if not math.isfinite(y):
                raise ValueError(f"sun_yaw must be finite, got {self.sun_yaw!r}")
            object.__setattr__(self, "sun_yaw", round(y % 360.0, 3))
        if self.fog_max_density is not None:
            d = float(self.fog_max_density)
            if not math.isfinite(d):
                raise ValueError("fog_max_density must be finite")
            object.__setattr__(self, "fog_max_density", round(max(0.0, min(1.0, d)), 4))
        if self.farz is not None:
            object.__setattr__(self, "farz", int(self.farz))
        object.__setattr__(self, "sync_sky_camera_fog", bool(self.sync_sky_camera_fog))

    @property
    def is_empty(self) -> bool:
        return (
            not self.sync_sky_camera_fog
            and all(
                getattr(self, f) is None
                for f in (
                    "skyname",
                    "sun_pitch",
                    "sun_yaw",
                    "sun_light",
                    "ambient_light",
                    "env_sun_enabled",
                    "env_sun_color",
                    "shadow_angles",
                    "shadow_color",
                    "shadow_distance",
                    "fog_enabled",
                    "fog_master",
                    "fog_color",
                    "fog_color2",
                    "fog_blend",
                    "fog_dir",
                    "fog_start",
                    "fog_end",
                    "fog_max_density",
                    "farz",
                    "tonemap_min_exposure",
                    "tonemap_max_exposure",
                    "tonemap_bloom_scale",
                    "tonemap_bloom_exponent",
                    "tonemap_bloom_saturation",
                )
            )
        )

    def merged_with(self, **changes: Any) -> "VmfWorldOverrides":
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.skyname is not None:
            out["skyname"] = self.skyname
        if self.sun_pitch is not None:
            out["sun_pitch"] = round(float(self.sun_pitch), 3)
        if self.sun_yaw is not None:
            out["sun_yaw"] = round(float(self.sun_yaw), 3)
        if self.sun_light is not None:
            out["sun_light"] = self.sun_light
        if self.ambient_light is not None:
            out["ambient_light"] = self.ambient_light
        if self.env_sun_enabled is not None:
            out["env_sun_enabled"] = bool(self.env_sun_enabled)
        if self.env_sun_color is not None:
            out["env_sun_color"] = self.env_sun_color
        if self.shadow_angles is not None:
            out["shadow_angles"] = self.shadow_angles
        if self.shadow_color is not None:
            out["shadow_color"] = self.shadow_color
        if self.shadow_distance is not None:
            out["shadow_distance"] = round(float(self.shadow_distance), 2)
        if self.fog_enabled is not None:
            out["fog_enabled"] = bool(self.fog_enabled)
        if self.fog_master is not None:
            out["fog_master"] = bool(self.fog_master)
        if self.fog_color is not None:
            out["fog_color"] = self.fog_color
        if self.fog_color2 is not None:
            out["fog_color2"] = self.fog_color2
        if self.fog_blend is not None:
            out["fog_blend"] = bool(self.fog_blend)
        if self.fog_dir is not None:
            out["fog_dir"] = self.fog_dir
        if self.fog_start is not None:
            out["fog_start"] = round(float(self.fog_start), 2)
        if self.fog_end is not None:
            out["fog_end"] = round(float(self.fog_end), 2)
        if self.fog_max_density is not None:
            out["fog_max_density"] = round(float(self.fog_max_density), 4)
        if self.farz is not None:
            out["farz"] = int(self.farz)
        if self.sync_sky_camera_fog:
            out["sync_sky_camera_fog"] = True
        if self.tonemap_min_exposure is not None:
            out["tonemap_min_exposure"] = round(float(self.tonemap_min_exposure), 4)
        if self.tonemap_max_exposure is not None:
            out["tonemap_max_exposure"] = round(float(self.tonemap_max_exposure), 4)
        if self.tonemap_bloom_scale is not None:
            out["tonemap_bloom_scale"] = round(float(self.tonemap_bloom_scale), 4)
        if self.tonemap_bloom_exponent is not None:
            out["tonemap_bloom_exponent"] = round(float(self.tonemap_bloom_exponent), 4)
        if self.tonemap_bloom_saturation is not None:
            out["tonemap_bloom_saturation"] = round(float(self.tonemap_bloom_saturation), 4)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "VmfWorldOverrides | None":
        if data is None:
            return None
        if not isinstance(data, dict):
            raise ValueError("world_overrides must be a JSON object")
        if not data:
            return None
        obj = cls(
            skyname=_opt_str(data.get("skyname"), "skyname"),
            sun_pitch=_opt_float(data.get("sun_pitch"), "sun_pitch"),
            sun_yaw=_opt_float(data.get("sun_yaw"), "sun_yaw"),
            sun_light=_opt_str(data.get("sun_light"), "sun_light"),
            ambient_light=_opt_str(data.get("ambient_light"), "ambient_light"),
            env_sun_enabled=_opt_bool(data.get("env_sun_enabled"), "env_sun_enabled"),
            env_sun_color=_opt_str(data.get("env_sun_color"), "env_sun_color"),
            shadow_angles=_opt_str(data.get("shadow_angles"), "shadow_angles"),
            shadow_color=_opt_str(data.get("shadow_color"), "shadow_color"),
            shadow_distance=_opt_float(data.get("shadow_distance"), "shadow_distance"),
            fog_enabled=_opt_bool(data.get("fog_enabled"), "fog_enabled"),
            fog_master=_opt_bool(data.get("fog_master"), "fog_master"),
            fog_color=_opt_str(data.get("fog_color"), "fog_color"),
            fog_color2=_opt_str(data.get("fog_color2"), "fog_color2"),
            fog_blend=_opt_bool(data.get("fog_blend"), "fog_blend"),
            fog_dir=_opt_str(data.get("fog_dir"), "fog_dir"),
            fog_start=_opt_float(data.get("fog_start"), "fog_start"),
            fog_end=_opt_float(data.get("fog_end"), "fog_end"),
            fog_max_density=_opt_float(data.get("fog_max_density"), "fog_max_density"),
            farz=_opt_int(data.get("farz"), "farz"),
            sync_sky_camera_fog=bool(_opt_bool(data.get("sync_sky_camera_fog"), "sync_sky_camera_fog") or False),
            tonemap_min_exposure=_opt_float(data.get("tonemap_min_exposure"), "tonemap_min_exposure"),
            tonemap_max_exposure=_opt_float(data.get("tonemap_max_exposure"), "tonemap_max_exposure"),
            tonemap_bloom_scale=_opt_float(data.get("tonemap_bloom_scale"), "tonemap_bloom_scale"),
            tonemap_bloom_exponent=_opt_float(data.get("tonemap_bloom_exponent"), "tonemap_bloom_exponent"),
            tonemap_bloom_saturation=_opt_float(data.get("tonemap_bloom_saturation"), "tonemap_bloom_saturation"),
        )
        return None if obj.is_empty else obj


@dataclass(frozen=True)
class ResolvedVmfAtmosphere:
    """Effective atmosphere state combining base VMF entities with ``overlay.world_overrides``."""

    skyname: str
    sun_pitch: float
    sun_yaw: float
    sun_light: str
    ambient_light: str
    has_light_environment: bool
    has_env_sun: bool
    env_sun_enabled: bool
    env_sun_color: str
    has_shadow_control: bool
    shadow_angles: str
    shadow_color: str
    shadow_distance: float | None
    has_fog_controller: bool
    fog_enabled: bool
    fog_master: bool
    fog_color: str
    fog_color2: str
    fog_blend: bool
    fog_dir: str
    fog_start_hu: float
    fog_end_hu: float
    fog_max_density: float
    farz_hu: int | None
    recommended_safe_farz_hu: int
    has_sky_camera: bool
    sky_camera_scale: float | None
    sync_sky_camera_fog: bool
    has_tonemap_controller: bool
    tonemap_min_exposure: float
    tonemap_max_exposure: float
    tonemap_bloom_scale: float
    tonemap_bloom_exponent: float
    tonemap_bloom_saturation: float
    # Calibrated live 3D viewport values
    sun_dir: tuple[float, float, float]
    sun_rgb: tuple[float, float, float]
    sun_gain: float
    ambient_rgb: tuple[float, float, float]
    ambient_gain: float
    fog_rgb: tuple[float, float, float]
    fog_rgb2: tuple[float, float, float]
    zenith_rgb: tuple[float, float, float]
    has_overrides: bool = False

    @property
    def farz_is_safe(self) -> bool:
        return (
            self.farz_hu is not None
            and self.farz_hu >= max(DEFAULT_SAFE_FARZ_HU, self.recommended_safe_farz_hu)
            and self.fog_enabled
            and self.fog_master
        )


def _safe_float(raw: str | None, default: float) -> float:
    if raw is None or not str(raw).strip():
        return default
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _safe_int(raw: str | None, default: int | None) -> int | None:
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(round(float(str(raw).strip())))
    except ValueError:
        return default


def resolve_vmf_atmosphere_from_snapshot(
    base: Any,
    bounds: Any,
    active_objects: Sequence[Any],
    world_overrides: VmfWorldOverrides | None,
) -> ResolvedVmfAtmosphere:
    """Resolve effective VMF atmosphere from immutable point-in-time scene data (worker-safe)."""

    rec_farz = compute_safe_farz_hu(
        bounds.width_hu,
        bounds.height_hu,
        max(0.0, bounds.max_z - bounds.min_z),
    )

    by_cls: dict[str, dict[str, str]] = {}
    angles_by_cls: dict[str, tuple[float, float, float]] = {}
    for obj in active_objects:
        cl = obj.classname.lower()
        if cl in (
            "light_environment",
            "env_sun",
            "shadow_control",
            "env_fog_controller",
            "env_tonemap_controller",
        ) and cl not in by_cls:
            by_cls[cl] = _kv_ci(obj.kv)
            angles_by_cls[cl] = obj.angles

    ov = world_overrides

    # Skybox name
    skyname = (ov.skyname if ov and ov.skyname else None) or base.skyname or "empsky_day3_"

    # Sun direction & colors
    le_kv = by_cls.get("light_environment")
    le_angles = angles_by_cls.get("light_environment")
    if le_kv is not None:
        raw_pitch = le_kv.get("pitch")
        raw_ang = le_kv.get("angles", "")
        eff_ang = le_angles if le_angles else (0.0, DEFAULT_SUN_YAW_DEGREES, 0.0)
        if raw_ang:
            parts = raw_ang.split()
            if len(parts) >= 2:
                eff_ang = (
                    _safe_float(parts[0], eff_ang[0]),
                    _safe_float(parts[1], eff_ang[1]),
                    _safe_float(parts[2], eff_ang[2]) if len(parts) >= 3 else 0.0,
                )
        if (raw_pitch is not None and str(raw_pitch).strip()) or raw_ang or le_angles is not None:
            _ldir, base_pitch, base_yaw = resolve_source_light_direction(eff_ang, pitch_kv=raw_pitch)
        else:
            base_pitch = DEFAULT_SUN_PITCH_DEGREES
            base_yaw = DEFAULT_SUN_YAW_DEGREES
        base_sun_light = le_kv.get("_light", "").strip() or (
            format_source_color_quad(base.sun_rgb, base.sun_brightness or 450.0)
            if base.sun_rgb is not None
            else DEFAULT_SUN_LIGHT
        )
        base_amb_light = le_kv.get("_ambient", "").strip() or (
            format_source_color_quad(base.ambient_rgb, base.ambient_brightness or 220.0)
            if base.ambient_rgb is not None
            else DEFAULT_AMBIENT_LIGHT
        )
    else:
        if base.sun_direction is not None:
            base_pitch, base_yaw = pitch_yaw_from_sun_direction(base.sun_direction)
        else:
            base_pitch, base_yaw = DEFAULT_SUN_PITCH_DEGREES, DEFAULT_SUN_YAW_DEGREES
        base_sun_light = (
            format_source_color_quad(base.sun_rgb, base.sun_brightness or 450.0)
            if base.sun_rgb is not None
            else DEFAULT_SUN_LIGHT
        )
        base_amb_light = (
            format_source_color_quad(base.ambient_rgb, base.ambient_brightness or 220.0)
            if base.ambient_rgb is not None
            else DEFAULT_AMBIENT_LIGHT
        )

    sun_pitch = float(ov.sun_pitch) if (ov and ov.sun_pitch is not None) else float(base_pitch)
    sun_yaw = float(ov.sun_yaw) if (ov and ov.sun_yaw is not None) else float(base_yaw % 360.0)
    sun_light = (ov.sun_light if ov and ov.sun_light else None) or base_sun_light
    ambient_light = (ov.ambient_light if ov and ov.ambient_light else None) or base_amb_light

    # env_sun
    sun_kv = by_cls.get("env_sun")
    has_env_sun = sun_kv is not None
    env_sun_enabled = bool(ov.env_sun_enabled) if (ov and ov.env_sun_enabled is not None) else has_env_sun
    base_sun_col = (sun_kv.get("rendercolor", "").strip() if sun_kv else "") or DEFAULT_ENV_SUN_COLOR
    env_sun_color = (ov.env_sun_color if ov and ov.env_sun_color else None) or base_sun_col

    # shadow_control
    sh_kv = by_cls.get("shadow_control")
    has_shadow = sh_kv is not None
    base_sh_ang = (sh_kv.get("angles", "").strip() if sh_kv else "") or f"55 {sun_yaw:g} 0"
    if ov and ov.shadow_angles:
        shadow_angles = ov.shadow_angles
    elif ov and ov.sun_yaw is not None:
        sparts = base_sh_ang.split()
        shadow_angles = f"{sparts[0]} {sun_yaw:g} {sparts[2]}" if len(sparts) == 3 else f"55 {sun_yaw:g} 0"
    else:
        shadow_angles = base_sh_ang
    shadow_color = (ov.shadow_color if ov and ov.shadow_color else None) or (
        (sh_kv.get("color", "").strip() if sh_kv else "") or "116 124 134"
    )
    base_sh_dist = _safe_float(sh_kv.get("distance"), -1.0) if sh_kv else -1.0
    shadow_distance = (
        float(ov.shadow_distance)
        if (ov and ov.shadow_distance is not None)
        else (base_sh_dist if base_sh_dist > 0.0 else None)
    )

    # env_fog_controller
    fog_kv = by_cls.get("env_fog_controller")
    has_fog = fog_kv is not None
    base_fog_enabled = (fog_kv.get("fogenable", "1").strip() != "0") if fog_kv is not None else False
    base_fog_sf = _safe_int(fog_kv.get("spawnflags"), 0) if fog_kv is not None else 0
    base_fog_master = bool((base_fog_sf or 0) & 1)
    base_fog_color = (fog_kv.get("fogcolor", "").strip() if fog_kv else "") or (
        format_source_rgb(base.fog_rgb) if base.fog_rgb is not None else DEFAULT_FOG_COLOR
    )
    base_fog_color2 = (fog_kv.get("fogcolor2", "").strip() if fog_kv else "") or base_fog_color
    base_fog_blend = (fog_kv.get("fogblend", "0").strip() == "1") if fog_kv is not None else False
    base_fog_dir = (fog_kv.get("fogdir", "").strip() if fog_kv else "") or sun_fog_direction(sun_yaw)
    base_fog_start = _safe_float(
        fog_kv.get("fogstart") if fog_kv else None,
        float(base.fog_start) if base.fog_start is not None else DEFAULT_FOG_START_HU,
    )
    base_fog_end = _safe_float(
        fog_kv.get("fogend") if fog_kv else None,
        float(base.fog_end) if base.fog_end is not None else DEFAULT_FOG_END_HU,
    )
    base_fog_density = _safe_float(
        fog_kv.get("fogmaxdensity") if fog_kv else None,
        DEFAULT_FOG_MAX_DENSITY,
    )
    base_farz = _safe_int(fog_kv.get("farz"), None) if fog_kv is not None else None

    fog_enabled = bool(ov.fog_enabled) if (ov and ov.fog_enabled is not None) else base_fog_enabled
    fog_master = bool(ov.fog_master) if (ov and ov.fog_master is not None) else base_fog_master
    fog_color = (ov.fog_color if ov and ov.fog_color else None) or base_fog_color
    fog_color2 = (ov.fog_color2 if ov and ov.fog_color2 else None) or (
        derive_secondary_fog_color(fog_color, sun_light=sun_light)
        if (ov and ov.fog_color and ov.fog_color2 is None and (ov.fog_blend is True or base_fog_blend))
        else base_fog_color2
    )
    fog_blend = bool(ov.fog_blend) if (ov and ov.fog_blend is not None) else base_fog_blend
    fog_dir = (ov.fog_dir if ov and ov.fog_dir else None) or (
        sun_fog_direction(sun_yaw) if (ov and ov.sun_yaw is not None) else base_fog_dir
    )
    fog_start = float(ov.fog_start) if (ov and ov.fog_start is not None) else base_fog_start
    fog_end = float(ov.fog_end) if (ov and ov.fog_end is not None) else base_fog_end
    if fog_end <= fog_start:
        fog_end = fog_start + 1024.0
    fog_max_density = float(ov.fog_max_density) if (ov and ov.fog_max_density is not None) else max(0.0, min(1.0, base_fog_density))
    farz_hu = int(ov.farz) if (ov and ov.farz is not None) else base_farz
    sync_sky_cam = bool(ov.sync_sky_camera_fog) if ov is not None else False

    # env_tonemap_controller
    has_tonemap = "env_tonemap_controller" in by_cls
    tm_min = float(ov.tonemap_min_exposure) if (ov and ov.tonemap_min_exposure is not None) else 0.78
    tm_max = float(ov.tonemap_max_exposure) if (ov and ov.tonemap_max_exposure is not None) else 1.12
    tm_bloom = float(ov.tonemap_bloom_scale) if (ov and ov.tonemap_bloom_scale is not None) else 0.22
    tm_exp = float(ov.tonemap_bloom_exponent) if (ov and ov.tonemap_bloom_exponent is not None) else 2.6
    tm_sat = float(ov.tonemap_bloom_saturation) if (ov and ov.tonemap_bloom_saturation is not None) else 0.90

    # Calibrated live 3D viewport values
    sun_dir = sun_direction_from_pitch_yaw(sun_pitch, sun_yaw)
    if sun_dir[2] < 0.15:
        sx, sy, sz = sun_dir[0], sun_dir[1], max(0.35, abs(sun_dir[2]))
        ln = math.sqrt(sx * sx + sy * sy + sz * sz)
        sun_dir = (sx / ln, sy / ln, sz / ln)

    parsed_sun = parse_source_color_quad(sun_light)
    sun_rgb = parsed_sun[0] if parsed_sun is not None else (1.0, 0.94, 0.80)
    sun_br = parsed_sun[1] if parsed_sun is not None else 420.0
    sun_gain = max(1.15, min(1.65, sun_br * _SUN_GAIN_PER_BRIGHTNESS))

    parsed_amb = parse_source_color_quad(ambient_light)
    amb_rgb = parsed_amb[0] if parsed_amb is not None else (0.68, 0.78, 0.88)
    amb_br = parsed_amb[1] if parsed_amb is not None else 170.0
    amb_gain = max(0.78, min(1.10, amb_br * _AMBIENT_GAIN_PER_BRIGHTNESS))

    parsed_fog = parse_source_color_quad(fog_color)
    fog_rgb = parsed_fog[0] if parsed_fog is not None else (0.66, 0.77, 0.86)
    parsed_fog2 = parse_source_color_quad(fog_color2)
    fog_rgb2 = parsed_fog2[0] if parsed_fog2 is not None else fog_rgb
    zenith_rgb = (
        max(0.18, fog_rgb[0] * 0.45),
        max(0.35, fog_rgb[1] * 0.68),
        min(0.95, fog_rgb[2] * 1.05),
    )

    return ResolvedVmfAtmosphere(
        skyname=skyname,
        sun_pitch=sun_pitch,
        sun_yaw=sun_yaw,
        sun_light=sun_light,
        ambient_light=ambient_light,
        has_light_environment=le_kv is not None,
        has_env_sun=has_env_sun,
        env_sun_enabled=env_sun_enabled,
        env_sun_color=env_sun_color,
        has_shadow_control=has_shadow,
        shadow_angles=shadow_angles,
        shadow_color=shadow_color,
        shadow_distance=shadow_distance,
        has_fog_controller=has_fog,
        fog_enabled=fog_enabled,
        fog_master=fog_master,
        fog_color=fog_color,
        fog_color2=fog_color2,
        fog_blend=fog_blend,
        fog_dir=fog_dir,
        fog_start_hu=fog_start,
        fog_end_hu=fog_end,
        fog_max_density=fog_max_density,
        farz_hu=farz_hu,
        recommended_safe_farz_hu=rec_farz,
        has_sky_camera=bool(base.has_sky_camera),
        sky_camera_scale=base.sky_camera_scale,
        sync_sky_camera_fog=sync_sky_cam,
        has_tonemap_controller=has_tonemap,
        tonemap_min_exposure=tm_min,
        tonemap_max_exposure=tm_max,
        tonemap_bloom_scale=tm_bloom,
        tonemap_bloom_exponent=tm_exp,
        tonemap_bloom_saturation=tm_sat,
        sun_dir=sun_dir,
        sun_rgb=sun_rgb,
        sun_gain=sun_gain,
        ambient_rgb=amb_rgb,
        ambient_gain=amb_gain,
        fog_rgb=fog_rgb,
        fog_rgb2=fog_rgb2,
        zenith_rgb=zenith_rgb,
        has_overrides=ov is not None and not ov.is_empty,
    )


def resolve_vmf_atmosphere(backend: VmfOverlaySceneBackend) -> ResolvedVmfAtmosphere:
    """Resolve effective VMF atmosphere by layering ``overlay.world_overrides`` over base entities."""
    return resolve_vmf_atmosphere_from_snapshot(
        backend.base_data,
        backend.surface.bounds,
        backend.objects.active_objects(),
        backend.overlay.world_overrides,
    )


def build_safe_farz_override(backend: VmfOverlaySceneBackend) -> VmfWorldOverrides:
    """Build 1-click ``world_overrides`` fixing ``farz >= 49152`` + Master + ``fogenable=1``."""

    resolved = resolve_vmf_atmosphere(backend)
    cur = backend.overlay.world_overrides or VmfWorldOverrides()
    safe_farz = max(DEFAULT_SAFE_FARZ_HU, resolved.recommended_safe_farz_hu)
    return cur.merged_with(
        fog_enabled=True,
        fog_master=True,
        farz=safe_farz,
    )


def build_sync_sky_camera_fog_override(backend: VmfOverlaySceneBackend) -> VmfWorldOverrides:
    """Build 1-click ``world_overrides`` syncing ``sky_camera`` fog 1:1 (unscaled world units)."""

    resolved = resolve_vmf_atmosphere(backend)
    cur = backend.overlay.world_overrides or VmfWorldOverrides()
    try:
        parse_rgb(resolved.fog_color)
        fog_c = resolved.fog_color
    except ValueError:
        fog_c = DEFAULT_FOG_COLOR
    try:
        fog_c2 = derive_secondary_fog_color(fog_c, sun_light=resolved.sun_light)
    except ValueError:
        fog_c2 = fog_c
    safe_farz = (
        resolved.farz_hu
        if (resolved.farz_hu is not None and resolved.farz_hu >= max(DEFAULT_SAFE_FARZ_HU, resolved.recommended_safe_farz_hu))
        else max(DEFAULT_SAFE_FARZ_HU, resolved.recommended_safe_farz_hu)
    )
    eff_density = clamp_fog_max_density(resolved.fog_max_density)
    return cur.merged_with(
        fog_enabled=True,
        fog_master=True,
        fog_color=fog_c,
        fog_color2=fog_c2,
        fog_blend=(fog_c2 != fog_c),
        fog_dir=sun_fog_direction(resolved.sun_yaw),
        fog_start=round(resolved.fog_start_hu, 2),
        fog_end=round(max(resolved.fog_end_hu, resolved.fog_start_hu + 1024.0), 2),
        fog_max_density=eff_density,
        farz=safe_farz,
        sync_sky_camera_fog=True,
    )


def apply_world_overrides(
    backend: VmfOverlaySceneBackend,
    overrides: VmfWorldOverrides | None,
    *,
    record_history: bool = True,
) -> VmfOverlayDocument:
    """Commit ``overrides`` onto ``backend`` in one atomic Undo step without growing ``vmf_backend.py``."""

    nxt = backend.overlay.with_world_overrides(overrides)
    backend.apply_overlay(nxt, record_history=record_history, preview_key="world_overrides")
    return backend.overlay


def reset_world_overrides(
    backend: VmfOverlaySceneBackend,
    *,
    record_history: bool = True,
) -> VmfOverlayDocument:
    """Revert ``world_overrides`` back to the untouched read-only base VMF in one Undo step."""

    nxt = backend.overlay.without_world_overrides()
    backend.apply_overlay(nxt, record_history=record_history)
    return backend.overlay


__all__ = [
    "COMMON_VMF_SKYBOXES",
    "DEFAULT_AMBIENT_LIGHT",
    "DEFAULT_ENV_SUN_COLOR",
    "DEFAULT_FOG_COLOR",
    "DEFAULT_FOG_END_HU",
    "DEFAULT_FOG_START_HU",
    "DEFAULT_SAFE_FARZ_HU",
    "DEFAULT_SUN_LIGHT",
    "DEFAULT_SUN_PITCH_DEGREES",
    "DEFAULT_SUN_YAW_DEGREES",
    "ResolvedVmfAtmosphere",
    "VmfWorldOverrides",
    "apply_world_overrides",
    "build_safe_farz_override",
    "build_sync_sky_camera_fog_override",
    "compute_safe_farz_hu",
    "format_source_color_quad",
    "format_source_rgb",
    "parse_source_color_quad",
    "pitch_yaw_from_sun_direction",
    "reset_world_overrides",
    "resolve_vmf_atmosphere",
    "resolve_vmf_atmosphere_from_snapshot",
    "sun_direction_from_pitch_yaw",
    "validate_skyname",
]
