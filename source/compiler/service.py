"""Small, headless, explicit VBSP process service for Phase 8."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Event
from time import monotonic
from typing import Any, Sequence

from ..terrain_materials import install_custom_terrain_materials
from .detail_vbsp import DETAIL_VBSP_NAME, install_detail_vbsp
from .errors import CompileRequestError
from .fs_utils import atomic_replace
from .process_runner import run_cancellable_process
from .results import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity


def _compiler_subprocess_kwargs(
    compiler_executable: Path,
    *,
    cwd: Path,
    timeout_seconds: float | None,
) -> dict[str, Any]:
    """Return platform-safe ``subprocess.run`` kwargs for Source SDK compilers.

    On Windows this suppresses flashing console windows (``CREATE_NO_WINDOW``)
    and prepends the compiler's ``bin`` directory to ``PATH`` so companion DLLs
    (``tier0.dll``, ``vstdlib.dll``, ``filesystem_stdio.dll``) resolve reliably
    even when ``cwd`` is a separate map output folder.
    """

    kwargs: dict[str, Any] = {
        "cwd": cwd,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_seconds,
        "check": False,
        "shell": False,
    }
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            kwargs["creationflags"] = create_no_window
        bin_dir = os.fspath(Path(compiler_executable).parent)
        env = os.environ.copy()
        existing_path = env.get("PATH", "")
        parts = existing_path.split(os.pathsep) if existing_path else []
        if bin_dir and not any(os.path.normcase(part) == os.path.normcase(bin_dir) for part in parts):
            env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
        kwargs["env"] = env
    return kwargs


def _read_vmf_text(vmf_path: Path) -> str:
    try:
        return vmf_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _references_detail_table(vmf_path: Path) -> bool:
    """True when the worldspawn (near the file start) asks for the installed detail table (D-110)."""

    try:
        with vmf_path.open("rb") as stream:
            head = stream.read(16384)
    except OSError:
        return False
    return f'"detailvbsp" "{DETAIL_VBSP_NAME}"'.encode() in head


@dataclass(frozen=True)
class VBSPCompileRequest:
    """All external inputs required to run one isolated VBSP compile.

    ``launcher`` is an argument sequence prepended to the VBSP executable.
    For example, a Windows VBSP executable can be invoked with
    ``launcher=("wine",)``.  The service never discovers, persists, copies,
    or deploys any of these paths.
    """

    input_vmf_path: Path
    compiler_executable: Path
    game_path: Path
    launcher: tuple[str, ...] = ()
    timeout_seconds: float | None = 300.0
    working_directory: Path | None = None
    reject_leaks: bool = False

    def __post_init__(self) -> None:
        for name in ("input_vmf_path", "compiler_executable", "game_path"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.working_directory is not None and not isinstance(self.working_directory, Path):
            object.__setattr__(self, "working_directory", Path(self.working_directory))
        if isinstance(self.launcher, str):
            raise CompileRequestError("invalid_launcher", "launcher must be a sequence of executable arguments")
        normalized_launcher = tuple(os.fspath(argument) for argument in self.launcher)
        if any(not argument for argument in normalized_launcher):
            raise CompileRequestError("invalid_launcher", "launcher arguments must be non-empty")
        object.__setattr__(self, "launcher", normalized_launcher)
        if self.timeout_seconds is not None and self.timeout_seconds <= 0.0:
            raise CompileRequestError("invalid_timeout", "timeout_seconds must be greater than zero or None")
        if not isinstance(self.reject_leaks, bool):
            raise CompileRequestError("invalid_leak_policy", "reject_leaks must be a boolean")

    @property
    def output_bsp_path(self) -> Path:
        """Expected VBSP output beside the explicit VMF input."""

        return self.input_vmf_path.with_suffix(".bsp")

    @property
    def command(self) -> tuple[str, ...]:
        """Return the shell-free argument vector used for the subprocess."""

        return (
            *self.launcher,
            os.fspath(self.compiler_executable),
            "-game",
            os.fspath(self.game_path),
            os.fspath(self.input_vmf_path),
        )


_KNOWN_ERROR_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "fatal_vbsp_error",
        "VBSP reported a fatal error",
        re.compile(r"\bfatal\s+error\b", re.IGNORECASE),
    ),
    (
        "displacement_error",
        "VBSP reported an error involving a displacement",
        re.compile(r"\b(?:dispinfo|displacement)\b[^\n]*(?:\berror\b|\bfatal\b)", re.IGNORECASE),
    ),
    (
        "geometry_error",
        "VBSP reported an error involving brush or geometry data",
        re.compile(r"\b(?:geometry|brush|solid)\b[^\n]*(?:\berror\b|\bfatal\b)", re.IGNORECASE),
    ),
)


_VERIFIED_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*{3}\s*leak(?:ed)?\s*\*{3}", re.IGNORECASE),
    re.compile(r"\b(?:leak detected|map was leaked|leaked map)\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class _FileSignature:
    """Metadata used to distinguish a fresh compiler output from a stale file."""

    device: int
    inode: int
    size: int
    modified_ns: int


def _file_signature(path: Path) -> _FileSignature | None:
    try:
        stat_result = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    return _FileSignature(
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
        size=stat_result.st_size,
        modified_ns=stat_result.st_mtime_ns,
    )


def _related_output_paths(request: VBSPCompileRequest) -> tuple[Path, ...]:
    """Return same-stem files that could be mistaken for this compile output."""

    input_path = request.input_vmf_path
    extensionless = input_path.with_suffix("")
    try:
        directory_entries = tuple(input_path.parent.iterdir())
    except OSError:
        return (extensionless,)
    related = {extensionless}
    prefix = f"{input_path.stem}."
    for path in directory_entries:
        if path == input_path or path == request.output_bsp_path or path.suffix.lower() in {".log", ".lin", ".prt"}:
            continue
        if path.name.startswith(prefix) and path.suffix.lower() not in {".vmf", ".bsp"}:
            related.add(path)
    return tuple(sorted(related, key=lambda item: item.name))


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _known_error_diagnostics(stdout: str, stderr: str) -> tuple[CompileDiagnostic, ...]:
    combined = f"{stdout}\n{stderr}"
    return tuple(
        CompileDiagnostic(code=code, message=message)
        for code, message, pattern in _KNOWN_ERROR_PATTERNS
        if pattern.search(combined)
    )


def _verified_leak_marker(stdout: str, stderr: str) -> bool:
    """Recognize only explicit VBSP leak messages, never a loose substring."""

    combined = f"{stdout}\n{stderr}"
    return any(pattern.search(combined) for pattern in _VERIFIED_LEAK_PATTERNS)


def _tracked_output_paths(request: VBSPCompileRequest) -> tuple[Path, ...]:
    """Track normal outputs plus a possible fresh leak sidecar in the cwd."""

    paths = set(_related_output_paths(request))
    working_directory = request.working_directory or request.input_vmf_path.parent
    paths.add(working_directory / f"{request.input_vmf_path.stem}.lin")
    return tuple(sorted(paths, key=lambda item: os.fspath(item)))


class VBSPCompileService:
    """Run only ``VMF → VBSP → BSP`` with structured, captured results."""

    def compile(
        self,
        request: VBSPCompileRequest,
        *,
        cancel_event: Event | None = None,
    ) -> CompileResult:
        """Run the supplied compiler without a shell or implicit global state."""

        started_at = monotonic()
        command = request.command

        def failure(
            stage: CompileStage,
            diagnostic: CompileDiagnostic,
            *,
            return_code: int | None = None,
            stdout: str = "",
            stderr: str = "",
            diagnostics: Sequence[CompileDiagnostic] = (),
            cancelled: bool = False,
        ) -> CompileResult:
            return CompileResult(
                success=False,
                stage=stage,
                return_code=return_code,
                command=command,
                stdout=stdout,
                stderr=stderr,
                output_bsp_path=None,
                duration_seconds=monotonic() - started_at,
                diagnostics=(diagnostic, *diagnostics),
                cancelled=cancelled,
            )

        if cancel_event is not None and cancel_event.is_set():
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING),
                cancelled=True,
            )

        if not request.input_vmf_path.is_file():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("input_vmf_missing", "input VMF path does not name an existing file"),
            )
        if request.input_vmf_path.suffix.lower() != ".vmf":
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("input_vmf_extension", "input VMF path must use the .vmf extension"),
            )
        if not request.compiler_executable.is_file():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("compiler_missing", "compiler executable does not name an existing file"),
            )
        if not request.game_path.is_dir():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("game_path_missing", "game path does not name an existing directory"),
            )
        if not (request.game_path / "gameinfo.txt").is_file():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("gameinfo_missing", "game path must contain gameinfo.txt"),
            )
        if request.working_directory is not None and not request.working_directory.is_dir():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic("working_directory_missing", "working directory does not name an existing directory"),
            )
        if request.output_bsp_path.exists():
            return failure(
                CompileStage.PREFLIGHT,
                CompileDiagnostic(
                    "output_bsp_exists",
                    "refusing to compile where an output BSP already exists",
                ),
            )

        vmf_text = _read_vmf_text(request.input_vmf_path)
        if _references_detail_table(request.input_vmf_path):
            try:
                install_detail_vbsp(request.game_path, vmf_text=vmf_text)
            except CompileRequestError as error:
                return failure(CompileStage.PREFLIGHT, CompileDiagnostic(error.code, error.message))
        try:
            install_custom_terrain_materials(request.game_path, vmf_text)
        except CompileRequestError as error:
            return failure(CompileStage.PREFLIGHT, CompileDiagnostic(error.code, error.message))

        tracked_outputs = _tracked_output_paths(request)
        before_signatures = {path: _file_signature(path) for path in tracked_outputs}

        run_kwargs = _compiler_subprocess_kwargs(
            request.compiler_executable,
            cwd=request.working_directory or request.input_vmf_path.parent,
            timeout_seconds=request.timeout_seconds,
        )
        try:
            if cancel_event is None:
                process = subprocess.run(list(command), **run_kwargs)
                return_code: int | None = process.returncode
                stdout = _text(process.stdout)
                stderr = _text(process.stderr)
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
                    return failure(
                        CompileStage.VBSP,
                        CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING),
                        return_code=outcome.returncode,
                        stdout=outcome.stdout,
                        stderr=outcome.stderr,
                        cancelled=True,
                    )
                if outcome.timed_out:
                    return failure(
                        CompileStage.VBSP,
                        CompileDiagnostic("timeout", "VBSP exceeded the configured timeout"),
                        stdout=outcome.stdout,
                        stderr=outcome.stderr,
                    )
                return_code = outcome.returncode
                stdout = outcome.stdout
                stderr = outcome.stderr
        except subprocess.TimeoutExpired as error:
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("timeout", "VBSP exceeded the configured timeout"),
                stdout=_text(error.stdout),
                stderr=_text(error.stderr),
            )
        except FileNotFoundError as error:
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("launcher_or_compiler_unavailable", str(error)),
            )
        except OSError as error:
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("process_launch_failed", str(error)),
            )

        known_errors = _known_error_diagnostics(stdout, stderr)
        fresh_leak_sidecars = tuple(
            path
            for path in tracked_outputs
            if path.suffix.lower() == ".lin"
            and (current := _file_signature(path)) is not None
            and current != before_signatures.get(path)
        )
        if return_code != 0:
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("vbsp_failed", "VBSP returned a non-zero exit code"),
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
                diagnostics=known_errors,
            )
        if known_errors:
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic("vbsp_reported_error", "VBSP output contained a fatal compile error"),
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
                diagnostics=known_errors,
            )
        if request.reject_leaks and (_verified_leak_marker(stdout, stderr) or fresh_leak_sidecars):
            sidecar_text = " and created a fresh .lin leak sidecar" if fresh_leak_sidecars else ""
            return failure(
                CompileStage.VBSP,
                CompileDiagnostic(
                    "vbsp_leak_detected",
                    f"VBSP reported a verified leak signal{sidecar_text}; refusing to accept the starter BSP",
                ),
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
            )
        canonical_signature = _file_signature(request.output_bsp_path)
        if canonical_signature is not None:
            if canonical_signature.size <= 0:
                return failure(
                    CompileStage.OUTPUT_VALIDATION,
                    CompileDiagnostic("output_bsp_empty", "VBSP created an empty BSP"),
                    return_code=return_code,
                    stdout=stdout,
                    stderr=stderr,
                )
            return CompileResult(
                success=True,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=return_code,
                command=command,
                stdout=stdout,
                stderr=stderr,
                output_bsp_path=request.output_bsp_path,
                duration_seconds=monotonic() - started_at,
                diagnostics=(),
            )

        fresh_candidates = tuple(
            path
            for path in _related_output_paths(request)
            if (current := _file_signature(path)) is not None
            and current != before_signatures.get(path)
        )
        if len(fresh_candidates) > 1:
            return failure(
                CompileStage.OUTPUT_VALIDATION,
                CompileDiagnostic(
                    "output_bsp_ambiguous",
                    "VBSP created multiple new same-stem output candidates; refusing to guess the BSP",
                ),
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
            )
        extensionless_path = request.input_vmf_path.with_suffix("")
        if fresh_candidates == (extensionless_path,):
            extensionless_signature = _file_signature(extensionless_path)
            if extensionless_signature is None:
                return failure(
                    CompileStage.OUTPUT_VALIDATION,
                    CompileDiagnostic("output_bsp_missing", "VBSP returned success but did not create a recognized BSP output"),
                    return_code=return_code,
                    stdout=stdout,
                    stderr=stderr,
                )
            if extensionless_signature.size <= 0:
                return failure(
                    CompileStage.OUTPUT_VALIDATION,
                    CompileDiagnostic("output_bsp_empty", "VBSP created an empty BSP output"),
                    return_code=return_code,
                    stdout=stdout,
                    stderr=stderr,
                )
            try:
                atomic_replace(extensionless_path, request.output_bsp_path)
            except OSError as error:
                return failure(
                    CompileStage.OUTPUT_VALIDATION,
                    CompileDiagnostic("output_bsp_normalization_failed", f"could not normalize VBSP output: {error}"),
                    return_code=return_code,
                    stdout=stdout,
                    stderr=stderr,
                )
            normalized_signature = _file_signature(request.output_bsp_path)
            if normalized_signature is None or normalized_signature.size <= 0:
                return failure(
                    CompileStage.OUTPUT_VALIDATION,
                    CompileDiagnostic("output_bsp_empty", "normalized BSP output is empty or unavailable"),
                    return_code=return_code,
                    stdout=stdout,
                    stderr=stderr,
                )
            return CompileResult(
                success=True,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=return_code,
                command=command,
                stdout=stdout,
                stderr=stderr,
                output_bsp_path=request.output_bsp_path,
                duration_seconds=monotonic() - started_at,
                diagnostics=(),
            )
        if fresh_candidates:
            return failure(
                CompileStage.OUTPUT_VALIDATION,
                CompileDiagnostic(
                    "output_bsp_unrecognized",
                    "VBSP created a new same-stem file, but its output name is not verified",
                ),
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
            )
        if extensionless_path.is_file() and _file_signature(extensionless_path) is not None:
            diagnostic = CompileDiagnostic(
                "output_bsp_stale",
                "VBSP did not replace the existing extensionless output candidate",
            )
        else:
            diagnostic = CompileDiagnostic(
                "output_bsp_missing",
                "VBSP returned success but did not create a recognized BSP output",
            )
        return failure(
            CompileStage.OUTPUT_VALIDATION,
            diagnostic,
            return_code=return_code,
            stdout=stdout,
            stderr=stderr,
        )
