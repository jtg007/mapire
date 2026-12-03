"""Headless VVIS and VRAD stages that follow VBSP (AGENTS §5.8, D-105).

Both tools rewrite the BSP in place and take the map name without extension.
The service launches them without a shell, captures their output and reports
one structured ``CompileResult`` per stage.  It never discovers paths and never
deploys anything.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
import subprocess
from time import monotonic
from typing import Sequence

from core.skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    MAX_FOG_MAX_DENSITY,
    MIN_FOG_MAX_DENSITY,
    SkyboxSettings,
    balance_sun_and_ambient,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    derive_tonemap_setup,
    scale_skybox_fog_distances,
    sun_fog_direction,
)

# High-end daylight defaults: sculptural sun pitch (-46 deg), oblique valley azimuth,
# warm golden sunlight (~550) balanced against cool-blue sky shadow ambient (~245) for rich
# cliff relief & luminous blue shadows while sunlit info_lighting anchors keep embedded rocks out of void.
DEFAULT_SUN_PITCH_DEGREES = -46.0
DEFAULT_SUN_YAW_DEGREES = 142.0
DEFAULT_SUN_SPREAD_ANGLE = 3.0
DEFAULT_SUN_LIGHT = "255 236 196 550"
DEFAULT_AMBIENT_LIGHT = "158 192 238 245"

from ..skybox_2d import SkyboxAtmosphere, resolve_skybox_horizon_color
from ..vmf.document import VMFEntity
from ..vmf.ids import DeterministicIdAllocator
from ..vmf.writer import format_float
from .errors import CompileRequestError
from .results import CompileDiagnostic, CompileResult, CompileStage, LightingCompileResult
from .service import _compiler_subprocess_kwargs, _file_signature, _known_error_diagnostics, _text

# D-104: VRAD silently ignores unknown light keys, which renders the map black.
_UNKNOWN_LIGHT_SPECIFIER = re.compile(r"unknown light specifier", re.IGNORECASE)


@dataclass(frozen=True)
class LightingCompileRequest:
    """External inputs for one VVIS + VRAD run on an existing BSP."""

    bsp_path: Path
    vvis_executable: Path
    vrad_executable: Path
    game_path: Path
    launcher: tuple[str, ...] = ()
    # D-115: ``fast`` applies to VVIS only.  VRAD ``-fast`` leaves dark seam lines along every displacement
    # tile edge (measured, 12 s vs 21 s on the 1024-tile medium map), so VRAD always runs the full pass.
    fast: bool = True
    # Compile both LDR and HDR lighting lumps (``-both``, matching official Empires BSPs) so
    # ``env_tonemap_controller`` works in-game while preserving LDR compatibility.
    hdr: bool = True
    # Per-vertex static prop lighting + accurate polygon shadows so embedded cliff/boulder props
    # are lit across their visible surface instead of turning pitch black when their origin sits inside terrain.
    static_prop_lighting: bool = True
    timeout_seconds: float | None = 1800.0
    working_directory: Path | None = None

    def __post_init__(self) -> None:
        for name in ("bsp_path", "vvis_executable", "vrad_executable", "game_path"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.working_directory is not None and not isinstance(self.working_directory, Path):
            object.__setattr__(self, "working_directory", Path(self.working_directory))
        if isinstance(self.launcher, str):
            raise CompileRequestError("invalid_launcher", "launcher must be a sequence of executable arguments")
        launcher = tuple(os.fspath(argument) for argument in self.launcher)
        if any(not argument for argument in launcher):
            raise CompileRequestError("invalid_launcher", "launcher arguments must be non-empty")
        object.__setattr__(self, "launcher", launcher)
        if self.timeout_seconds is not None and self.timeout_seconds <= 0.0:
            raise CompileRequestError("invalid_timeout", "timeout_seconds must be greater than zero or None")
        if not isinstance(self.fast, bool):
            raise CompileRequestError("invalid_fast_flag", "fast must be a boolean")
        if not isinstance(self.hdr, bool):
            raise CompileRequestError("invalid_hdr_flag", "hdr must be a boolean")
        if not isinstance(self.static_prop_lighting, bool):
            raise CompileRequestError("invalid_static_prop_lighting_flag", "static_prop_lighting must be a boolean")

    @property
    def map_argument(self) -> str:
        """The BSP stem, which is what VVIS/VRAD expect as the map argument."""

        return self.bsp_path.with_suffix("").name

    def command(self, executable: Path) -> tuple[str, ...]:
        extra: list[str] = []
        if self.fast and executable == self.vvis_executable:
            extra.append("-fast")
        elif executable == self.vrad_executable:
            if self.hdr:
                extra.append("-both")
            if self.static_prop_lighting:
                extra.extend(("-StaticPropLighting", "-StaticPropPolys", "-textureshadows"))
        return (
            *self.launcher,
            os.fspath(executable),
            *extra,
            "-game",
            os.fspath(self.game_path),
            self.map_argument,
        )


class LightingCompileService:
    """Run VVIS, then VRAD, on one BSP with structured, captured results."""

    def compile(self, request: LightingCompileRequest) -> LightingCompileResult:
        started_at = monotonic()
        failure = self._preflight(request)
        if failure is not None:
            return LightingCompileResult(False, (failure,), None, monotonic() - started_at, failure.diagnostics)

        stages: list[CompileResult] = []
        for stage, executable in (
            (CompileStage.VVIS, request.vvis_executable),
            (CompileStage.VRAD, request.vrad_executable),
        ):
            result = self._run_stage(request, stage, executable)
            stages.append(result)
            if not result.success:
                return LightingCompileResult(
                    False, tuple(stages), None, monotonic() - started_at, result.diagnostics
                )
        return LightingCompileResult(
            True, tuple(stages), request.bsp_path, monotonic() - started_at, ()
        )

    @staticmethod
    def _preflight(request: LightingCompileRequest) -> CompileResult | None:
        checks = (
            (request.bsp_path.is_file(), "input_bsp_missing", "input BSP path does not name an existing file"),
            (request.bsp_path.suffix.lower() == ".bsp", "input_bsp_extension", "input BSP path must use the .bsp extension"),
            (request.vvis_executable.is_file(), "vvis_missing", "VVIS executable does not name an existing file"),
            (request.vrad_executable.is_file(), "vrad_missing", "VRAD executable does not name an existing file"),
            (request.game_path.is_dir() and (request.game_path / "gameinfo.txt").is_file(),
             "game_path_invalid", "game path must be a directory containing gameinfo.txt"),
            (request.working_directory is None or request.working_directory.is_dir(),
             "working_directory_missing", "working directory does not name an existing directory"),
        )
        for ok, code, message in checks:
            if not ok:
                return CompileResult(
                    False, CompileStage.PREFLIGHT, None, (), "", "", None, 0.0,
                    (CompileDiagnostic(code, message),),
                )
        return None

    @staticmethod
    def _run_stage(request: LightingCompileRequest, stage: CompileStage, executable: Path) -> CompileResult:
        started_at = monotonic()
        command = request.command(executable)
        before = _file_signature(request.bsp_path)

        def failed(diagnostic: CompileDiagnostic, *, return_code=None, stdout="", stderr="", extra=()) -> CompileResult:
            return CompileResult(
                False, stage, return_code, command, stdout, stderr, None,
                monotonic() - started_at, (diagnostic, *extra),
            )

        try:
            process = subprocess.run(
                list(command),
                **_compiler_subprocess_kwargs(
                    executable,
                    cwd=request.working_directory or request.bsp_path.parent,
                    timeout_seconds=request.timeout_seconds,
                ),
            )
        except subprocess.TimeoutExpired as error:
            return failed(
                CompileDiagnostic("timeout", f"{stage.value} exceeded the configured timeout"),
                stdout=_text(error.stdout), stderr=_text(error.stderr),
            )
        except FileNotFoundError as error:
            return failed(CompileDiagnostic("launcher_or_compiler_unavailable", str(error)))
        except OSError as error:
            return failed(CompileDiagnostic("process_launch_failed", str(error)))

        stdout, stderr = _text(process.stdout), _text(process.stderr)
        known = _known_error_diagnostics(stdout, stderr)
        context = dict(return_code=process.returncode, stdout=stdout, stderr=stderr)
        if process.returncode != 0:
            return failed(
                CompileDiagnostic(f"{stage.value}_failed", f"{stage.value} returned a non-zero exit code"),
                extra=known, **context,
            )
        if known:
            return failed(
                CompileDiagnostic(f"{stage.value}_reported_error", f"{stage.value} output contained a fatal error"),
                extra=known, **context,
            )
        if stage is CompileStage.VRAD and _UNKNOWN_LIGHT_SPECIFIER.search(f"{stdout}\n{stderr}"):
            return failed(
                CompileDiagnostic(
                    "vrad_unknown_light_specifier",
                    "VRAD did not understand a light key (D-104: the map would render black)",
                ),
                **context,
            )
        after = _file_signature(request.bsp_path)
        if after is None or after.size <= 0:
            return failed(
                CompileDiagnostic("output_bsp_missing", f"BSP is missing or empty after {stage.value}"), **context
            )
        if after == before:
            return failed(
                CompileDiagnostic("output_bsp_unchanged", f"{stage.value} returned success but did not rewrite the BSP"),
                **context,
            )
        return CompileResult(
            True, stage, process.returncode, command, stdout, stderr, request.bsp_path,
            monotonic() - started_at, (),
        )


def compute_dynamic_skybox_fog_distances(
    world_width_hu: float,
    world_height_hu: float,
    skybox_outer_half_x_hu: float,
    skybox_outer_half_y_hu: float,
    *,
    base_fog_start_hu: float = 3500.0,
    base_fog_end_hu: float = 16000.0,
) -> tuple[float, float]:
    """Compute world-space ``(fogstart, fogend)`` so ``fogend`` always lies behind the outermost 3D-skybox peaks.

    Uses map diagonal + full 3D-skybox outer radius so distant horizon massifs retain
    atmospheric perspective, sunlight shading, and rock texture instead of drowning in 100% haze.
    """

    map_diag = math.hypot(float(world_width_hu), float(world_height_hu))
    sky_outer_radius = math.hypot(float(skybox_outer_half_x_hu), float(skybox_outer_half_y_hu))
    # Distance from a playable edge to the farthest outer skybox peak on the opposite side.
    farthest_peak_dist = 0.5 * map_diag + sky_outer_radius
    fog_start = max(float(base_fog_start_hu), min(0.20 * map_diag, 8000.0))
    fog_end = max(float(base_fog_end_hu), farthest_peak_dist * 1.15, fog_start + 8192.0)
    return (round(fog_start, 2), round(fog_end, 2))


def compute_valley_sun_angles(
    base_points: Sequence[tuple[float, float]] = (),
    *,
    pitch_degrees: float = DEFAULT_SUN_PITCH_DEGREES,
    oblique_offset_degrees: float = 38.0,
) -> tuple[float, float]:
    """Choose sculptural ``(sun_pitch_degrees, sun_yaw_degrees)`` oblique to the main valley axis.

    Keeps pitch in ``[-52, -42]`` so bases and valley floors receive warm direct sunlight
    instead of lying wholly in mountain shadow, while raking diagonally across cliff faces.
    """

    pitch = max(-52.0, min(-42.0, float(pitch_degrees)))
    if len(base_points) >= 2:
        (x0, y0), (x1, y1) = base_points[0], base_points[1]
        dx = float(x1) - float(x0)
        dy = float(y1) - float(y0)
        if math.hypot(dx, dy) > 1.0:
            valley_axis = math.degrees(math.atan2(dy, dx)) % 360.0
            # Light travels obliquely across the valley (180 - offset from axis).
            yaw = (valley_axis + 180.0 - float(oblique_offset_degrees)) % 360.0
            return (pitch, round(yaw, 2))
    return (pitch, DEFAULT_SUN_YAW_DEGREES)


@dataclass(frozen=True)
class AtmosphereLightingSetup:
    """Synchronized 2D-skybox horizon fog, 3D-skybox /16 fog, light_environment, and tonemap values."""

    skyname: str
    horizon_fog_color: str
    horizon_fog_color2: str
    fog_blend: bool
    fog_dir: str
    fog_start_hu: float
    fog_end_hu: float
    sky_fog_start_hu: float
    sky_fog_end_hu: float
    sun_pitch_degrees: float
    sun_yaw_degrees: float
    light_environment_light: str
    light_environment_ambient: str
    tonemap_auto_exposure_min: float
    tonemap_auto_exposure_max: float
    tonemap_bloom_scale: float
    tonemap_bloom_exponent: float
    tonemap_bloom_saturation: float
    skybox_scale: float = 16.0
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY
    sun_spread_angle: float = DEFAULT_SUN_SPREAD_ANGLE

    def tonemap_io_commands(self, targetname: str = "tonemap_global") -> tuple[tuple[str, str], ...]:
        """Return Source ``logic_auto`` ``OnMapSpawn`` I/O tuples configuring ``env_tonemap_controller``."""

        return (
            ("OnMapSpawn", f"{targetname},SetAutoExposureMin,{format_float(self.tonemap_auto_exposure_min)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetAutoExposureMax,{format_float(self.tonemap_auto_exposure_max)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomScale,{format_float(self.tonemap_bloom_scale)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomExponent,{format_float(self.tonemap_bloom_exponent)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomSaturation,{format_float(self.tonemap_bloom_saturation)},0,-1"),
        )


def build_synced_atmosphere_setup(
    skyname: str,
    *,
    fog_start_hu: float = 4000.0,
    fog_end_hu: float = 26000.0,
    skybox_scale: float = 16.0,
    skybox_settings: SkyboxSettings | None = None,
    atmosphere: SkyboxAtmosphere | None = None,
    faces: dict[str, object] | None = None,
    skybox_dirs: tuple[str | Path, ...] = (),
    sun_pitch_degrees: float | None = None,
    sun_yaw_degrees: float | None = None,
    sun_light: str | None = None,
    ambient_light: str | None = None,
    fog_color: str | None = None,
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY,
    sun_spread_angle: float = DEFAULT_SUN_SPREAD_ANGLE,
    world_width_hu: float | None = None,
    world_height_hu: float | None = None,
    skybox_outer_half_x_hu: float | None = None,
    skybox_outer_half_y_hu: float | None = None,
    base_points: Sequence[tuple[float, float]] = (),
) -> AtmosphereLightingSetup:
    """Automatically resolve the active 2D skybox's horizon color and synchronize fog, light & tonemap."""

    active_skyname = skyname.strip() or (skybox_settings.skyname if skybox_settings is not None else "sky20")
    if fog_color is not None:
        resolved_fog = fog_color
    elif faces is not None or skybox_dirs:
        resolved_fog = resolve_skybox_horizon_color(
            active_skyname,
            faces=faces,  # type: ignore[arg-type]
            skybox_dirs=skybox_dirs,
            fallback=(
                atmosphere.fog_color
                if atmosphere is not None
                else (skybox_settings.fog_color if skybox_settings is not None else None)
            ),
        )
    elif atmosphere is not None:
        resolved_fog = atmosphere.fog_color
    elif skybox_settings is not None and skybox_settings.match_atmosphere:
        resolved_fog = skybox_settings.fog_color
    else:
        resolved_fog = resolve_skybox_horizon_color(active_skyname)

    default_pitch, default_yaw = compute_valley_sun_angles(base_points)
    pitch = (
        float(sun_pitch_degrees)
        if sun_pitch_degrees is not None
        else (
            float(atmosphere.sun_pitch_degrees)
            if atmosphere is not None
            else (float(skybox_settings.sun_pitch_degrees) if skybox_settings is not None else default_pitch)
        )
    )
    yaw = (
        float(sun_yaw_degrees)
        if sun_yaw_degrees is not None
        else (
            float(atmosphere.sun_yaw_degrees)
            if atmosphere is not None
            else (float(skybox_settings.sun_yaw_degrees) if skybox_settings is not None else default_yaw)
        )
    )

    raw_sun = (
        sun_light
        if sun_light is not None
        else (
            atmosphere.sun_light
            if atmosphere is not None
            else (skybox_settings.sun_light if skybox_settings is not None else DEFAULT_SUN_LIGHT)
        )
    )
    raw_amb = (
        ambient_light
        if ambient_light is not None
        else (
            atmosphere.ambient_light
            if atmosphere is not None
            else (skybox_settings.ambient_light if skybox_settings is not None else DEFAULT_AMBIENT_LIGHT)
        )
    )
    balanced_sun, balanced_amb = balance_sun_and_ambient(raw_sun, raw_amb)
    sun_parts = balanced_sun.split()
    amb_parts = balanced_amb.split()
    sun_brightness = int(sun_parts[3]) if len(sun_parts) >= 4 else 520
    amb_brightness = int(amb_parts[3]) if len(amb_parts) >= 4 else 265

    eff_fog_start = float(fog_start_hu)
    eff_fog_end = float(fog_end_hu)
    if (
        world_width_hu is not None
        and world_height_hu is not None
        and skybox_outer_half_x_hu is not None
        and skybox_outer_half_y_hu is not None
    ):
        eff_fog_start, eff_fog_end = compute_dynamic_skybox_fog_distances(
            world_width_hu,
            world_height_hu,
            skybox_outer_half_x_hu,
            skybox_outer_half_y_hu,
            base_fog_start_hu=eff_fog_start,
            base_fog_end_hu=eff_fog_end,
        )

    eff_max_density = clamp_fog_max_density(fog_max_density)
    fog_color2 = derive_secondary_fog_color(resolved_fog, sun_light=balanced_sun)
    fog_dir = sun_fog_direction(yaw)
    fog_blend = fog_color2 != resolved_fog
    sky_start, sky_end = scale_skybox_fog_distances(eff_fog_start, eff_fog_end, scale=skybox_scale)
    tonemap = derive_tonemap_setup(pitch, sun_brightness=sun_brightness, ambient_brightness=amb_brightness)

    return AtmosphereLightingSetup(
        skyname=active_skyname,
        horizon_fog_color=resolved_fog,
        horizon_fog_color2=fog_color2,
        fog_blend=fog_blend,
        fog_dir=fog_dir,
        fog_start_hu=eff_fog_start,
        fog_end_hu=eff_fog_end,
        sky_fog_start_hu=sky_start,
        sky_fog_end_hu=sky_end,
        sun_pitch_degrees=pitch,
        sun_yaw_degrees=yaw,
        light_environment_light=balanced_sun,
        light_environment_ambient=balanced_amb,
        tonemap_auto_exposure_min=tonemap["auto_exposure_min"],
        tonemap_auto_exposure_max=tonemap["auto_exposure_max"],
        tonemap_bloom_scale=tonemap["bloom_scale"],
        tonemap_bloom_exponent=tonemap["bloom_exponent"],
        tonemap_bloom_saturation=tonemap["bloom_saturation"],
        skybox_scale=float(skybox_scale),
        fog_max_density=eff_max_density,
        sun_spread_angle=float(sun_spread_angle),
    )


def build_synced_lighting_entities(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    origin: str = "0 0 512",
    tonemap_targetname: str = "tonemap_global",
) -> tuple[VMFEntity, ...]:
    """Emit synchronized ``light_environment``, ``env_fog_controller``, and ``env_tonemap_controller`` entities."""

    light_env = VMFEntity(
        entity_id=ids.allocate(),
        classname="light_environment",
        properties=(
            ("origin", origin),
            ("angles", f"0 {format_float(setup.sun_yaw_degrees)} 0"),
            ("pitch", format_float(setup.sun_pitch_degrees)),
            ("_light", setup.light_environment_light),
            ("_ambient", setup.light_environment_ambient),
            ("_lightHDR", "-1 -1 -1 1"),
            ("_ambientHDR", "-1 -1 -1 1"),
            ("_lightscaleHDR", "1"),
            ("_ambientscaleHDR", "1"),
            ("SunSpreadAngle", format_float(setup.sun_spread_angle)),
        ),
        visgroup_id=visgroup_id,
    )
    eff_density = clamp_fog_max_density(setup.fog_max_density)
    fog_controller = VMFEntity(
        entity_id=ids.allocate(),
        classname="env_fog_controller",
        properties=(
            ("origin", origin),
            ("targetname", "fog_global"),
            ("fogenable", "1"),
            ("fogblend", "1" if setup.fog_blend else "0"),
            ("fogcolor", setup.horizon_fog_color),
            ("fogcolor2", setup.horizon_fog_color2),
            ("fogdir", setup.fog_dir),
            ("fogstart", format_float(setup.fog_start_hu)),
            ("fogend", format_float(setup.fog_end_hu)),
            ("fogmaxdensity", format_float(eff_density)),
            ("farz", "-1"),
        ),
        visgroup_id=visgroup_id,
    )
    tonemap_controller = VMFEntity(
        entity_id=ids.allocate(),
        classname="env_tonemap_controller",
        properties=(
            ("origin", origin),
            ("targetname", tonemap_targetname),
        ),
        visgroup_id=visgroup_id,
    )
    return (light_env, fog_controller, tonemap_controller)


def synchronize_sky_camera_fog(
    sky_camera: VMFEntity,
    fog_controller: VMFEntity,
    *,
    scale: float | None = None,
) -> VMFEntity:
    """Return a copy of ``sky_camera`` whose fog settings match ``fog_controller`` with exact ``/ scale`` distances."""

    fog_props = dict(fog_controller.properties)
    cam_props = dict(sky_camera.properties)
    effective_scale = float(scale) if scale is not None else float(cam_props.get("scale", "16"))
    world_start = float(fog_props.get("fogstart", "4000"))
    world_end = float(fog_props.get("fogend", "26000"))
    sky_start, sky_end = scale_skybox_fog_distances(world_start, world_end, scale=effective_scale)
    raw_density = fog_props.get("fogmaxdensity", cam_props.get("fogmaxdensity"))
    try:
        eff_density = clamp_fog_max_density(float(raw_density) if raw_density is not None else None)
    except ValueError:
        eff_density = DEFAULT_FOG_MAX_DENSITY

    updates = {
        "fogenable": fog_props.get("fogenable", cam_props.get("fogenable", "1")),
        "fogblend": fog_props.get("fogblend", cam_props.get("fogblend", "0")),
        "fogcolor": fog_props.get("fogcolor", cam_props.get("fogcolor", "174 202 230")),
        "fogcolor2": fog_props.get("fogcolor2", fog_props.get("fogcolor", cam_props.get("fogcolor2", "174 202 230"))),
        "fogdir": fog_props.get("fogdir", cam_props.get("fogdir", "1 0 0")),
        "fogstart": format_float(sky_start),
        "fogend": format_float(sky_end),
        "fogmaxdensity": format_float(eff_density),
    }
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for key, value in sky_camera.properties:
        ordered.append((key, updates.get(key, value)))
        seen.add(key)
    for key, value in updates.items():
        if key not in seen:
            ordered.append((key, value))
    return replace(sky_camera, properties=tuple(ordered))
