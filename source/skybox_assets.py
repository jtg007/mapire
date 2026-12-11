"""Bridge between the persistent project skybox (core) and Source skybox files (D-141).

* :func:`convert_panorama_to_settings` runs the D-140 conversion once and returns
  the core :class:`~core.skybox_settings.SkyboxSettings` with the measured atmosphere.
* :func:`ensure_skybox_files` keeps a deterministic file cache keyed by panorama
  hash and conversion options, re-converting only when the cache does not match.
* :func:`starter_profile_for_state` is the single place that turns a project into
  the Empires starter profile, so GUI export and ``tools/build_map.py`` agree.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from core.atomic_io import atomic_write_text
from core.project_state import ProjectState
from core.skybox_settings import SkyboxSettings

from .empires_starter import EmpiresStarterProfile
from .skybox_2d import SKYBOX_FACE_SUFFIXES, Skybox2DResult, SkyboxAtmosphere, convert_skybox_panorama

_MANIFEST_NAME = "tg_skybox_manifest.json"
SKYBOX_GAME_SUBDIR = Path("materials") / "skybox"


class SkyboxAssetError(RuntimeError):
    """Recoverable skybox file problem (missing panorama, changed panorama, I/O)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def panorama_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def skybox_file_names(skyname: str) -> tuple[str, ...]:
    """The 12 file names a skybox consists of, in deterministic order."""

    return tuple(f"{skyname}{suffix}.{ext}" for suffix in SKYBOX_FACE_SUFFIXES for ext in ("vtf", "vmt"))


def _with_brightness(colour: str, brightness: int) -> str:
    red, green, blue = colour.split()[:3]
    return f"{red} {green} {blue} {int(brightness)}"


def atmosphere_from_settings(settings: SkyboxSettings) -> SkyboxAtmosphere:
    """Measured atmosphere with the user's sun/ambient brightness applied."""

    return SkyboxAtmosphere(
        sun_pitch_degrees=float(settings.sun_pitch_degrees),
        sun_yaw_degrees=float(settings.sun_yaw_degrees),
        sun_light=_with_brightness(settings.sun_light, settings.sun_brightness),
        ambient_light=_with_brightness(settings.ambient_light, settings.ambient_brightness),
        env_sun_color=settings.env_sun_color,
        fog_color=settings.fog_color,
    )


def _write_manifest(settings: SkyboxSettings, directory: Path) -> None:
    atomic_write_text(
        directory / _MANIFEST_NAME,
        json.dumps(settings.conversion_key(), sort_keys=True),
        encoding="utf-8",
        newline="\n",
    )


@dataclass(frozen=True)
class SkyboxConversion:
    settings: SkyboxSettings
    result: Skybox2DResult
    output_dir: Path


def convert_panorama_to_settings(
    panorama_path: str | Path,
    skyname: str,
    output_dir: str | Path,
    *,
    face_size: int = 1024,
    vtf_format: str = "bgr888",
    exposure_ev: float = 0.0,
    rotation_degrees: float = 0.0,
    sun_brightness: int = 450,
    ambient_brightness: int = 170,
    match_atmosphere: bool = True,
    env_sun_enabled: bool = True,
) -> SkyboxConversion:
    """Convert a panorama and return project settings holding the measured atmosphere."""

    source = Path(panorama_path).resolve()
    if not source.is_file():
        raise SkyboxAssetError("panorama_missing", f"panorama not found: {source}")
    target = Path(output_dir)
    result = convert_skybox_panorama(
        source,
        skyname,
        target,
        face_size=face_size,
        vtf_format=vtf_format,
        exposure_ev=exposure_ev,
        rotation_degrees=rotation_degrees,
    )
    atmosphere = result.atmosphere
    settings = SkyboxSettings(
        panorama_path=str(source),
        panorama_sha256=panorama_sha256(source),
        skyname=skyname,
        face_size_px=face_size,
        vtf_format=vtf_format,
        sun_pitch_degrees=round(float(atmosphere.sun_pitch_degrees), 4),
        sun_yaw_degrees=round(float(atmosphere.sun_yaw_degrees), 4),
        sun_light=atmosphere.sun_light,
        ambient_light=atmosphere.ambient_light,
        env_sun_color=atmosphere.env_sun_color,
        fog_color=atmosphere.fog_color,
        exposure_ev=float(exposure_ev),
        rotation_degrees=float(rotation_degrees),
        sun_brightness=int(sun_brightness),
        ambient_brightness=int(ambient_brightness),
        match_atmosphere=bool(match_atmosphere),
        env_sun_enabled=bool(env_sun_enabled),
    )
    _write_manifest(settings, target)
    return SkyboxConversion(settings=settings, result=result, output_dir=target)


def default_cache_root() -> Path:
    from core.app_paths import user_cache_dir

    return user_cache_dir("terrain_generator") / "skybox"


def cache_dir_for_key(conversion_key: dict[str, object], cache_root: str | Path | None = None) -> Path:
    """Deterministic cache directory for one conversion request (see ``SkyboxSettings.conversion_key``)."""

    root = Path(cache_root) if cache_root is not None else default_cache_root()
    key = hashlib.sha256(json.dumps(conversion_key, sort_keys=True).encode()).hexdigest()[:16]
    return root / f"{conversion_key['skyname']}_{key}"


def cache_dir_for(settings: SkyboxSettings, cache_root: str | Path | None = None) -> Path:
    return cache_dir_for_key(settings.conversion_key(), cache_root)


def cache_is_valid(settings: SkyboxSettings, directory: Path) -> bool:
    manifest = directory / _MANIFEST_NAME
    if not manifest.is_file():
        return False
    try:
        if json.loads(manifest.read_text(encoding="utf-8")) != settings.conversion_key():
            return False
    except (OSError, ValueError):
        return False
    return all((directory / name).is_file() for name in skybox_file_names(settings.skyname))


def ensure_skybox_files(settings: SkyboxSettings, cache_root: str | Path | None = None) -> tuple[Path, ...]:
    """Return the 12 skybox files for ``settings``, converting again only on a cache miss.

    A cache miss re-reads the panorama.  If the panorama file changed since the
    atmosphere was measured, this refuses instead of mixing old light with a new sky.
    """

    directory = cache_dir_for(settings, cache_root)
    if not cache_is_valid(settings, directory):
        source = Path(settings.panorama_path)
        if not source.is_file():
            raise SkyboxAssetError(
                "panorama_missing",
                f"skybox panorama {source} is missing; open it again in the Skybox tab",
            )
        if panorama_sha256(source) != settings.panorama_sha256:
            raise SkyboxAssetError(
                "panorama_changed",
                f"skybox panorama {source} changed since conversion; convert it again in the Skybox tab",
            )
        convert_skybox_panorama(
            source,
            settings.skyname,
            directory,
            face_size=settings.face_size_px,
            vtf_format=settings.vtf_format,
            exposure_ev=settings.exposure_ev,
            rotation_degrees=settings.rotation_degrees,
        )
        _write_manifest(settings, directory)
    return tuple(directory / name for name in skybox_file_names(settings.skyname))


def copy_skybox_files(files: tuple[Path, ...], target_dir: str | Path) -> tuple[Path, ...]:
    """Atomically copy skybox files into ``target_dir`` (created if needed); return the copies."""

    from .compiler.fs_utils import atomic_replace, safe_unlink

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    copies: list[Path] = []
    for path in files:
        destination = target / path.name
        fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=target)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out_stream, path.open("rb") as in_stream:
                shutil.copyfileobj(in_stream, out_stream, length=1024 * 1024)
            atomic_replace(tmp, destination)
        except BaseException:
            safe_unlink(tmp, ignore_errors=True)
            raise
        copies.append(destination)
    return tuple(copies)


def gui_starter_profile(state: ProjectState) -> EmpiresStarterProfile:
    """The profile the GUI starter export uses (D-127 decoration on when the project asks for it)."""

    return starter_profile_for_state(state, 1.0 if state.terrain_settings.cover_density > 0 else 0.0)


def starter_profile_for_state(state: ProjectState, prop_density: float) -> EmpiresStarterProfile:
    """Empires starter profile for ``state``: decoration density plus custom sky or biome atmosphere.

    A custom converted panorama in ``state.skybox`` takes precedence over a biome preset's
    ``state.textures.atmosphere``. ``match_atmosphere=False`` swaps only the sky texture and keeps
    the profile's default light and fog; ``env_sun_enabled=False`` omits the sun sprite.
    """

    export_power = getattr(state, "export_disp_power", None)
    export_tile_w = float(getattr(state, "export_tile_width_hu", 2000.0))
    export_brush_d = float(getattr(state, "export_brush_depth_hu", 16.0))
    sky_3d_enabled = bool(getattr(state, "skybox_3d_enabled", True))
    sky_3d_ridge = float(getattr(state, "skybox_3d_ridge_scale", 1.0))
    sky_3d_power = int(getattr(state, "skybox_3d_inner_power", 3))
    profile = EmpiresStarterProfile(
        prop_density=prop_density,
        terrain_tile_target_width_hu=export_tile_w,
        terrain_power=int(export_power) if export_power is not None else 2,
        terrain_power_candidates=(int(export_power),) if export_power is not None else (2, 3),
        base_brush_depth_hu=export_brush_d,
        enable_3d_skybox=sky_3d_enabled,
        skybox_3d_ridge_scale=sky_3d_ridge,
        skybox_3d_inner_power=sky_3d_power,
    )
    skybox = state.skybox
    if skybox is not None:
        if skybox.match_atmosphere:
            profile = profile.with_skybox_atmosphere(skybox.skyname, atmosphere_from_settings(skybox))
        else:
            profile = replace(profile, skyname=skybox.skyname)
        return replace(profile, env_sun_enabled=skybox.env_sun_enabled)
    atmos = state.textures.atmosphere if state.textures is not None else None
    if atmos is None:
        from core import implicit_biome_preset, landscape_profile
        from .alpine_env_pack import apply_alpine_moon_env_profile, should_activate_alpine_moon_env

        default_soundscape = landscape_profile(state.terrain_settings.style).default_soundscape
        if should_activate_alpine_moon_env(state):
            return apply_alpine_moon_env_profile(profile, state, soundscape=default_soundscape)
        preset = implicit_biome_preset(state.terrain_settings.style, state.textures)
        if preset is not None:
            atmos = preset.atmosphere
            profile = replace(profile, soundscape=default_soundscape)
    if atmos is not None:
        profile = replace(
            profile,
            skyname=atmos.skyname,
            sun_pitch_degrees=float(atmos.sun_pitch_degrees),
            sun_yaw_degrees=float(atmos.sun_yaw_degrees),
            sun_light=atmos.sun_light,
            ambient_light=atmos.ambient_light,
            env_sun_enabled=bool(atmos.env_sun_enabled),
            env_sun_color=atmos.env_sun_color,
            fog_enabled=bool(atmos.fog_enabled),
            fog_color=atmos.fog_color,
            fog_start_hu=float(atmos.fog_start_hu),
            fog_end_hu=float(atmos.fog_end_hu),
        )
    return profile


__all__ = [
    "SKYBOX_GAME_SUBDIR",
    "SkyboxAssetError",
    "SkyboxConversion",
    "atmosphere_from_settings",
    "cache_dir_for",
    "cache_dir_for_key",
    "cache_is_valid",
    "convert_panorama_to_settings",
    "copy_skybox_files",
    "default_cache_root",
    "ensure_skybox_files",
    "gui_starter_profile",
    "panorama_sha256",
    "skybox_file_names",
    "starter_profile_for_state",
]
