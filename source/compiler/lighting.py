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
from threading import Event
from time import monotonic
from typing import Callable, Sequence

from core.skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    MAX_FOG_MAX_DENSITY,
    MIN_FOG_MAX_DENSITY,
    SkyboxSettings,
    balance_sun_and_ambient,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    derive_tonemap_setup,
    sun_fog_direction,
)

# High-end daylight defaults inspired by gm_fork: sculptural sun pitch (-46 deg), warm golden sun
# (~450, crisp relief without specular blowout) paired with luminous cool-blue sky ambient (~220)
# for atmospheric shadow fill and rich outdoor contrast.
DEFAULT_SUN_PITCH_DEGREES = -46.0
DEFAULT_SUN_YAW_DEGREES = 142.0
DEFAULT_SUN_SPREAD_ANGLE = 3.0
DEFAULT_SUN_LIGHT = "255 222 170 450"
DEFAULT_AMBIENT_LIGHT = "142 174 210 220"
# Empires client.dll CViewRender::GetZFar() falls back to r_mapextents * sqrt(3) ≈ 28,378 HU when
# farz <= 0, clipping large maps directly onto sky20's black lower hemisphere. Always emit a
# positive farz strictly exceeding the playable 3D diagonal (+ margin).
DEFAULT_SAFE_FARZ_HU = 49152

from ..skybox_2d import SkyboxAtmosphere, resolve_skybox_horizon_color
from ..vmf.document import VMFEntity
from ..vmf.ids import DeterministicIdAllocator
from ..vmf.writer import format_float
from .errors import CompileRequestError
from .foliage_rad import FOLIAGE_RAD_NAME, install_foliage_rad
from .process_runner import run_cancellable_process
from .profiles import CompileProfile, get_compile_profile_spec, parse_compile_profile
from .results import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity, LightingCompileResult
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
    # D-115: ``fast`` applies to VVIS only by default; ``vrad_fast`` explicitly opts into
    # VRAD ``-fast`` (used by the ``Fast Draft`` compile profile for quick layout iterations).
    fast: bool = True
    vrad_fast: bool = False
    # Compile both LDR and HDR lighting lumps (``-both``, matching official Empires BSPs) so
    # ``env_tonemap_controller`` works in-game while preserving LDR compatibility.
    # Set ``hdr_only=True`` to emit ``-hdr`` (~2x faster VRAD for DX9 HDR playtesting).
    hdr: bool = True
    hdr_only: bool = False
    # Per-vertex static prop lighting + accurate polygon shadows so embedded cliff/boulder props
    # are lit across their visible surface instead of turning pitch black when their origin sits inside terrain.
    static_prop_lighting: bool = True
    compile_profile: CompileProfile | None = None
    threads: int | None = None
    timeout_seconds: float | None = 1800.0
    working_directory: Path | None = None
    extra_foliage_models: tuple[str, ...] = ()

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
        if not isinstance(self.vrad_fast, bool):
            raise CompileRequestError("invalid_vrad_fast_flag", "vrad_fast must be a boolean")
        if not isinstance(self.hdr, bool):
            raise CompileRequestError("invalid_hdr_flag", "hdr must be a boolean")
        if not isinstance(self.hdr_only, bool):
            raise CompileRequestError("invalid_hdr_only_flag", "hdr_only must be a boolean")
        if not isinstance(self.static_prop_lighting, bool):
            raise CompileRequestError("invalid_static_prop_lighting_flag", "static_prop_lighting must be a boolean")
        if self.threads is not None and (isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads < 1):
            raise CompileRequestError("invalid_threads", "threads must be a positive integer or None")
        if self.compile_profile is not None and not isinstance(self.compile_profile, CompileProfile):
            object.__setattr__(self, "compile_profile", parse_compile_profile(self.compile_profile))
        object.__setattr__(self, "extra_foliage_models", tuple(str(m) for m in self.extra_foliage_models if str(m).strip()))

    @classmethod
    def from_profile(
        cls,
        profile: CompileProfile | str,
        *,
        bsp_path: Path,
        vvis_executable: Path,
        vrad_executable: Path,
        game_path: Path,
        launcher: tuple[str, ...] = (),
        threads: int | None = None,
        timeout_seconds: float | None = 1800.0,
        working_directory: Path | None = None,
        extra_foliage_models: Sequence[str] = (),
    ) -> "LightingCompileRequest":
        """Construct a ``LightingCompileRequest`` from a named ``CompileProfile``."""

        spec = get_compile_profile_spec(profile)
        return cls(
            bsp_path=bsp_path,
            vvis_executable=vvis_executable,
            vrad_executable=vrad_executable,
            game_path=game_path,
            launcher=launcher,
            fast=spec.vvis_fast,
            vrad_fast=spec.vrad_fast,
            hdr=spec.hdr,
            hdr_only=spec.hdr_only,
            static_prop_lighting=spec.static_prop_lighting,
            compile_profile=spec.profile,
            threads=threads,
            timeout_seconds=timeout_seconds,
            working_directory=working_directory,
            extra_foliage_models=tuple(extra_foliage_models),
        )

    @property
    def map_argument(self) -> str:
        """The BSP stem, which is what VVIS/VRAD expect as the map argument."""

        return self.bsp_path.with_suffix("").name

    def command(self, executable: Path) -> tuple[str, ...]:
        extra: list[str] = []
        if self.threads is not None:
            extra.extend(("-threads", str(self.threads)))
        if executable == self.vvis_executable:
            if self.fast:
                extra.append("-fast")
        elif executable == self.vrad_executable:
            if self.vrad_fast:
                extra.append("-fast")
            if self.hdr:
                extra.append("-hdr" if self.hdr_only else "-both")
            if self.static_prop_lighting:
                extra.extend(("-StaticPropLighting", "-StaticPropPolys", "-textureshadows"))
                if (self.game_path / FOLIAGE_RAD_NAME).is_file():
                    extra.extend(("-lights", FOLIAGE_RAD_NAME))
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

    def compile(
        self,
        request: LightingCompileRequest,
        *,
        cancel_event: Event | None = None,
        stage_callback: Callable[[CompileStage], None] | None = None,
    ) -> LightingCompileResult:
        started_at = monotonic()
        if cancel_event is not None and cancel_event.is_set():
            diag = CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING)
            cancelled_stage = CompileResult(
                False, CompileStage.VVIS, None, (), "", "", None, monotonic() - started_at, (diag,), cancelled=True
            )
            return LightingCompileResult(
                False, (cancelled_stage,), None, monotonic() - started_at, (diag,), cancelled=True
            )
        failure = self._preflight(request)
        if failure is not None:
            return LightingCompileResult(False, (failure,), None, monotonic() - started_at, failure.diagnostics)

        if request.static_prop_lighting:
            try:
                install_foliage_rad(request.game_path, extra_models=request.extra_foliage_models)
            except CompileRequestError as error:
                diag = CompileDiagnostic(error.code, error.message)
                preflight_fail = CompileResult(
                    False, CompileStage.PREFLIGHT, None, (), "", "", None, monotonic() - started_at, (diag,)
                )
                return LightingCompileResult(
                    False, (preflight_fail,), None, monotonic() - started_at, (diag,)
                )

        stages: list[CompileResult] = []
        for stage, executable in (
            (CompileStage.VVIS, request.vvis_executable),
            (CompileStage.VRAD, request.vrad_executable),
        ):
            if cancel_event is not None and cancel_event.is_set():
                diag = CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING)
                cancelled_stage = CompileResult(
                    False, stage, None, request.command(executable), "", "", None, 0.0, (diag,), cancelled=True
                )
                stages.append(cancelled_stage)
                return LightingCompileResult(
                    False, tuple(stages), None, monotonic() - started_at, (diag,), cancelled=True
                )
            if stage_callback is not None:
                stage_callback(stage)
            result = self._run_stage(request, stage, executable, cancel_event=cancel_event)
            stages.append(result)
            if not result.success:
                return LightingCompileResult(
                    False,
                    tuple(stages),
                    None,
                    monotonic() - started_at,
                    result.diagnostics,
                    cancelled=result.cancelled,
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
    def _run_stage(
        request: LightingCompileRequest,
        stage: CompileStage,
        executable: Path,
        *,
        cancel_event: Event | None = None,
    ) -> CompileResult:
        started_at = monotonic()
        command = request.command(executable)
        before = _file_signature(request.bsp_path)

        def failed(
            diagnostic: CompileDiagnostic,
            *,
            return_code=None,
            stdout="",
            stderr="",
            extra=(),
            cancelled: bool = False,
        ) -> CompileResult:
            return CompileResult(
                False, stage, return_code, command, stdout, stderr, None,
                monotonic() - started_at, (diagnostic, *extra),
                cancelled=cancelled,
            )

        run_kwargs = _compiler_subprocess_kwargs(
            executable,
            cwd=request.working_directory or request.bsp_path.parent,
            timeout_seconds=request.timeout_seconds,
        )
        try:
            if cancel_event is None:
                process = subprocess.run(list(command), **run_kwargs)
                return_code = process.returncode
                stdout, stderr = _text(process.stdout), _text(process.stderr)
            else:
                outcome = run_cancellable_process(
                    command,
                    cwd=Path(run_kwargs["cwd"]),
                    env=run_kwargs.get("env"),
                    timeout_seconds=request.timeout_seconds,
                    cancel_event=cancel_event,
                    creationflags=int(run_kwargs.get("creationflags", 0)),
                )
                if outcome.cancelled:
                    return failed(
                        CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING),
                        return_code=outcome.returncode,
                        stdout=outcome.stdout,
                        stderr=outcome.stderr,
                        cancelled=True,
                    )
                if outcome.timed_out:
                    return failed(
                        CompileDiagnostic("timeout", f"{stage.value} exceeded the configured timeout"),
                        stdout=outcome.stdout,
                        stderr=outcome.stderr,
                    )
                return_code = outcome.returncode
                stdout, stderr = outcome.stdout, outcome.stderr
        except subprocess.TimeoutExpired as error:
            return failed(
                CompileDiagnostic("timeout", f"{stage.value} exceeded the configured timeout"),
                stdout=_text(error.stdout), stderr=_text(error.stderr),
            )
        except FileNotFoundError as error:
            return failed(CompileDiagnostic("launcher_or_compiler_unavailable", str(error)))
        except OSError as error:
            return failed(CompileDiagnostic("process_launch_failed", str(error)))

        known = _known_error_diagnostics(stdout, stderr)
        context = dict(return_code=return_code, stdout=stdout, stderr=stderr)
        if return_code != 0:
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
            True, stage, return_code, command, stdout, stderr, request.bsp_path,
            monotonic() - started_at, (),
        )


def compute_safe_farz_hu(
    world_width_hu: float,
    world_height_hu: float,
    max_height_span_hu: float = 4096.0,
) -> int:
    """Return a positive ``env_fog_controller`` ``farz`` safely beyond the playable 3D diagonal.

    In Empires (``client.dll`` ``CViewRender::GetZFar``), ``farz <= 0`` (including ``-1``) falls back
    to ``r_mapextents * sqrt(3) ≈ 28,378 HU``, which clips large maps before their far edge.
    The 1:16 3D skybox sits within ~3,100 HU of ``sky_camera``, so ``>= 49,152 HU`` never clips it.
    """

    diag_3d = math.hypot(float(world_width_hu), float(world_height_hu), max(float(max_height_span_hu), 0.0))
    needed = max(float(DEFAULT_SAFE_FARZ_HU), diag_3d + 8192.0)
    return int(math.ceil(needed / 1024.0)) * 1024


def compute_dynamic_skybox_fog_distances(
    world_width_hu: float,
    world_height_hu: float,
    skybox_outer_half_x_hu: float,
    skybox_outer_half_y_hu: float,
    *,
    base_fog_start_hu: float = 1200.0,
    base_fog_end_hu: float = 20000.0,
) -> tuple[float, float]:
    """Compute world-space ``(fogstart, fogend)`` scaled to the playable map size.

    Starts gentle aerial perspective near the foreground (~1200-2200 HU, inspired by ``gm_fork``'s
    immediate atmospheric depth separation) and extends across the playable valley into the distant
    3D-skybox mountain rings (~18,000-28,000 HU).
    """

    del skybox_outer_half_x_hu, skybox_outer_half_y_hu
    map_diag = math.hypot(float(world_width_hu), float(world_height_hu))
    fog_start = max(float(base_fog_start_hu), min(0.065 * map_diag, 2400.0))
    fog_end = max(
        float(base_fog_end_hu),
        min(max(0.80 * map_diag, 18000.0), 28000.0),
        fog_start + 12000.0,
    )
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
    """Synchronized 2D-skybox horizon fog, light_environment, and tonemap values."""

    skyname: str
    horizon_fog_color: str
    horizon_fog_color2: str
    fog_blend: bool
    fog_dir: str
    fog_start_hu: float
    fog_end_hu: float
    sun_pitch_degrees: float
    sun_yaw_degrees: float
    light_environment_light: str
    light_environment_ambient: str
    tonemap_auto_exposure_min: float
    tonemap_auto_exposure_max: float
    tonemap_bloom_scale: float
    tonemap_bloom_exponent: float
    tonemap_bloom_saturation: float
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY
    sun_spread_angle: float = DEFAULT_SUN_SPREAD_ANGLE
    farz_hu: int = DEFAULT_SAFE_FARZ_HU
    tonemap_rate: float | None = None
    light_environment_light_hdr: str = "-1 -1 -1 1"
    light_environment_ambient_hdr: str = "-1 -1 -1 1"

    def tonemap_io_commands(self, targetname: str = "tonemap_global") -> tuple[tuple[str, str], ...]:
        """Return Source ``logic_auto`` ``OnMapSpawn`` I/O tuples configuring ``env_tonemap_controller``."""

        commands = [
            ("OnMapSpawn", f"{targetname},SetAutoExposureMin,{format_float(self.tonemap_auto_exposure_min)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetAutoExposureMax,{format_float(self.tonemap_auto_exposure_max)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomScale,{format_float(self.tonemap_bloom_scale)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomExponent,{format_float(self.tonemap_bloom_exponent)},0,-1"),
            ("OnMapSpawn", f"{targetname},SetBloomSaturation,{format_float(self.tonemap_bloom_saturation)},0,-1"),
        ]
        if self.tonemap_rate is not None:
            commands.append(("OnMapSpawn", f"{targetname},SetTonemapRate,{format_float(self.tonemap_rate)},0,-1"))
        return tuple(commands)


def derive_synced_fog_keyvalues(
    fog_color: str,
    *,
    sun_light: str,
    sun_yaw_degrees: float,
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY,
    farz_hu: int = DEFAULT_SAFE_FARZ_HU,
) -> dict[str, str]:
    """Derive canonical ``env_fog_controller`` keyvalues obeying all Hard Source Engine fog/farz rules."""

    fog_color2 = derive_secondary_fog_color(fog_color, sun_light=sun_light)
    fog_dir = sun_fog_direction(float(sun_yaw_degrees))
    fog_blend = "1" if fog_color2 != fog_color else "0"
    eff_density = clamp_fog_max_density(fog_max_density)
    safe_farz = max(DEFAULT_SAFE_FARZ_HU, int(farz_hu))
    return {
        "spawnflags": "1",
        "fogenable": "1",
        "fogblend": fog_blend,
        "fogcolor": fog_color,
        "fogcolor2": fog_color2,
        "fogdir": fog_dir,
        "fogmaxdensity": format_float(eff_density),
        "farz": str(safe_farz),
    }


def build_synced_atmosphere_setup(
    skyname: str,
    *,
    fog_start_hu: float = 4000.0,
    fog_end_hu: float = 24000.0,
    skybox_settings: SkyboxSettings | None = None,
    atmosphere: SkyboxAtmosphere | None = None,
    faces: dict[str, object] | None = None,
    skybox_dirs: tuple[str | Path, ...] = (),
    sun_pitch_degrees: float | None = None,
    sun_yaw_degrees: float | None = None,
    sun_light: str | None = None,
    ambient_light: str | None = None,
    sun_light_hdr: str | None = None,
    ambient_light_hdr: str | None = None,
    fog_color: str | None = None,
    fog_color2: str | None = None,
    fallback_fog_color: str | None = None,
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY,
    sun_spread_angle: float = DEFAULT_SUN_SPREAD_ANGLE,
    balance_colors: bool = True,
    world_width_hu: float | None = None,
    world_height_hu: float | None = None,
    max_height_span_hu: float = 4096.0,
    farz_min_hu: int | None = None,
    preserve_fog_distances: bool = False,
    skybox_outer_half_x_hu: float | None = None,
    skybox_outer_half_y_hu: float | None = None,
    sky_fog_start_hu: float | None = None,
    sky_fog_end_hu: float | None = None,
    base_points: Sequence[tuple[float, float]] = (),
    tonemap_min_exposure: float | None = None,
    tonemap_max_exposure: float | None = None,
    tonemap_bloom_scale: float | None = None,
    tonemap_bloom_exponent: float | None = None,
    tonemap_bloom_saturation: float | None = None,
    tonemap_rate: float | None = None,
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
                else (skybox_settings.fog_color if skybox_settings is not None else fallback_fog_color)
            ),
        )
    elif atmosphere is not None:
        resolved_fog = atmosphere.fog_color
    elif skybox_settings is not None and skybox_settings.match_atmosphere:
        resolved_fog = skybox_settings.fog_color
    else:
        resolved_fog = resolve_skybox_horizon_color(active_skyname, fallback=fallback_fog_color)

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
    if balance_colors:
        eff_sun, eff_amb = balance_sun_and_ambient(raw_sun, raw_amb)
    else:
        eff_sun, eff_amb = raw_sun, raw_amb
    sun_parts = eff_sun.split()
    amb_parts = eff_amb.split()
    sun_brightness = int(sun_parts[3]) if len(sun_parts) >= 4 else 520
    amb_brightness = int(amb_parts[3]) if len(amb_parts) >= 4 else 265

    eff_fog_start = float(fog_start_hu)
    eff_fog_end = float(fog_end_hu)
    if (
        not preserve_fog_distances
        and world_width_hu is not None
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
    if sky_fog_start_hu is not None:
        eff_fog_start = float(sky_fog_start_hu)
    if sky_fog_end_hu is not None:
        eff_fog_end = float(sky_fog_end_hu)

    eff_max_density = clamp_fog_max_density(fog_max_density)
    eff_fog_color2 = fog_color2 if fog_color2 is not None else derive_secondary_fog_color(resolved_fog, sun_light=eff_sun)
    fog_dir = sun_fog_direction(yaw)
    fog_blend = eff_fog_color2 != resolved_fog
    tonemap = derive_tonemap_setup(pitch, sun_brightness=sun_brightness, ambient_brightness=amb_brightness)

    eff_farz = (
        compute_safe_farz_hu(world_width_hu, world_height_hu, max_height_span_hu)
        if world_width_hu is not None and world_height_hu is not None
        else DEFAULT_SAFE_FARZ_HU
    )
    if farz_min_hu is not None:
        eff_farz = max(eff_farz, int(farz_min_hu))

    return AtmosphereLightingSetup(
        skyname=active_skyname,
        horizon_fog_color=resolved_fog,
        horizon_fog_color2=eff_fog_color2,
        fog_blend=fog_blend,
        fog_dir=fog_dir,
        fog_start_hu=eff_fog_start,
        fog_end_hu=eff_fog_end,
        sun_pitch_degrees=pitch,
        sun_yaw_degrees=yaw,
        light_environment_light=eff_sun,
        light_environment_ambient=eff_amb,
        tonemap_auto_exposure_min=(
            float(tonemap_min_exposure) if tonemap_min_exposure is not None else tonemap["auto_exposure_min"]
        ),
        tonemap_auto_exposure_max=(
            float(tonemap_max_exposure) if tonemap_max_exposure is not None else tonemap["auto_exposure_max"]
        ),
        tonemap_bloom_scale=(
            float(tonemap_bloom_scale) if tonemap_bloom_scale is not None else tonemap["bloom_scale"]
        ),
        tonemap_bloom_exponent=(
            float(tonemap_bloom_exponent) if tonemap_bloom_exponent is not None else tonemap["bloom_exponent"]
        ),
        tonemap_bloom_saturation=(
            float(tonemap_bloom_saturation)
            if tonemap_bloom_saturation is not None
            else tonemap["bloom_saturation"]
        ),
        fog_max_density=eff_max_density,
        sun_spread_angle=float(sun_spread_angle),
        farz_hu=eff_farz,
        tonemap_rate=float(tonemap_rate) if tonemap_rate is not None else None,
        light_environment_light_hdr=sun_light_hdr if sun_light_hdr is not None else "-1 -1 -1 1",
        light_environment_ambient_hdr=ambient_light_hdr if ambient_light_hdr is not None else "-1 -1 -1 1",
    )


def build_light_environment_entity(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    origin: str = "0 0 512",
    visgroup_id: int | None = None,
) -> VMFEntity:
    """Emit canonical VRAD ``light_environment`` matching official Empires maps (D-104/D-114)."""

    pitch_str = format_float(setup.sun_pitch_degrees)
    yaw_str = format_float(setup.sun_yaw_degrees)
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="light_environment",
        properties=(
            ("spawnflags", "0"),
            ("origin", origin),
            ("pitch", pitch_str),
            ("angles", f"{pitch_str} {yaw_str} 0"),
            ("_light", setup.light_environment_light),
            ("_ambient", setup.light_environment_ambient),
            ("_lightHDR", setup.light_environment_light_hdr),
            ("_ambientHDR", setup.light_environment_ambient_hdr),
            ("_lightscaleHDR", "1"),
            ("_AmbientScaleHDR", "1"),
            ("SunSpreadAngle", format_float(setup.sun_spread_angle)),
        ),
        visgroup_id=visgroup_id,
    )


def build_env_sun_entity(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    origin: str = "0 0 320",
    render_color: str = "244 214 166",
    size: int = 20,
    overlay_size: int = 68,
    overlay_color: str = "96 84 68",
    visgroup_id: int | None = None,
) -> VMFEntity:
    """Emit ``env_sun`` sprite aligned with ``setup``'s sun pitch and yaw (D-140)."""

    pitch_str = format_float(setup.sun_pitch_degrees)
    yaw_str = format_float(setup.sun_yaw_degrees)
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="env_sun",
        properties=(
            ("origin", origin),
            ("use_angles", "1"),
            ("pitch", pitch_str),
            ("angles", f"{pitch_str} {yaw_str} 0"),
            ("rendercolor", render_color),
            ("HDRColorScale", "1.0"),
            ("size", str(size)),
            ("material", "sprites/light_glow02_add_noz.spr"),
            ("overlaymaterial", "sprites/light_glow02_add_noz.spr"),
            ("overlaysize", str(overlay_size)),
            ("overlaycolor", overlay_color),
        ),
        visgroup_id=visgroup_id,
    )


def build_fog_controller_entity(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    origin: str = "0 0 512",
    targetname: str = "fog_controller",
    visgroup_id: int | None = None,
) -> VMFEntity:
    """Emit master ``env_fog_controller`` with safe positive ``farz >= 49152``."""

    eff_density = clamp_fog_max_density(setup.fog_max_density)
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="env_fog_controller",
        properties=(
            ("targetname", targetname),
            ("origin", origin),
            ("spawnflags", "1"),
            ("fogenable", "1"),
            ("fogblend", "1" if setup.fog_blend else "0"),
            ("fogcolor", setup.horizon_fog_color),
            ("fogcolor2", setup.horizon_fog_color2),
            ("fogdir", setup.fog_dir),
            ("fogstart", format_float(setup.fog_start_hu)),
            ("fogend", format_float(setup.fog_end_hu)),
            ("fogmaxdensity", format_float(eff_density)),
            ("farz", str(max(DEFAULT_SAFE_FARZ_HU, int(setup.farz_hu)))),
            ("angles", "0 0 0"),
        ),
        visgroup_id=visgroup_id,
    )


def build_tonemap_entities(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    origin: str = "0 0 512",
    logic_origin: str | None = None,
    targetname: str = "tg_tonemap",
    include_logic_auto: bool = False,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit ``env_tonemap_controller`` and optional ``logic_auto`` ``OnMapSpawn`` driver."""

    tonemap_controller = VMFEntity(
        entity_id=ids.allocate(),
        classname="env_tonemap_controller",
        properties=(
            ("targetname", targetname),
            ("origin", origin),
        ),
        visgroup_id=visgroup_id,
    )
    if not include_logic_auto:
        return (tonemap_controller,)
    logic_auto = VMFEntity(
        entity_id=ids.allocate(),
        classname="logic_auto",
        properties=(
            ("origin", logic_origin if logic_origin is not None else origin),
            ("spawnflags", "1"),
        ),
        connections=setup.tonemap_io_commands(targetname),
        visgroup_id=visgroup_id,
    )
    return (tonemap_controller, logic_auto)


def build_synced_lighting_entities(
    setup: AtmosphereLightingSetup,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    origin: str = "0 0 512",
    tonemap_targetname: str = "tonemap_global",
    fog_targetname: str = "fog_controller",
) -> tuple[VMFEntity, ...]:
    """Emit synchronized ``light_environment``, ``env_fog_controller``, and ``env_tonemap_controller`` entities."""

    light_env = build_light_environment_entity(setup, ids=ids, origin=origin, visgroup_id=visgroup_id)
    fog_controller = build_fog_controller_entity(
        setup,
        ids=ids,
        origin=origin,
        targetname=fog_targetname,
        visgroup_id=visgroup_id,
    )
    (tonemap_controller,) = build_tonemap_entities(
        setup,
        ids=ids,
        origin=origin,
        targetname=tonemap_targetname,
        include_logic_auto=False,
        visgroup_id=visgroup_id,
    )
    return (light_env, fog_controller, tonemap_controller)


def synchronize_sky_camera_fog(
    sky_camera: VMFEntity,
    fog_controller: VMFEntity,
) -> VMFEntity:
    """Return a copy of ``sky_camera`` whose fog settings equal ``fog_controller`` (world-unit distances)."""

    fog_props = dict(fog_controller.properties)
    cam_props = dict(sky_camera.properties)
    world_start = float(fog_props.get("fogstart", "4000"))
    world_end = float(fog_props.get("fogend", "26000"))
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
        "fogstart": format_float(world_start),
        "fogend": format_float(world_end),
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
