"""Headless VVIS and VRAD stages that follow VBSP (AGENTS §5.8, D-105).

Both tools rewrite the BSP in place and take the map name without extension.
The service launches them without a shell, captures their output and reports
one structured ``CompileResult`` per stage.  It never discovers paths and never
deploys anything.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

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
                extra.extend(("-StaticPropLighting", "-StaticPropPolys"))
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
