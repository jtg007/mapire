"""Baseline-vs.-Export VBSP compile delta comparison for decompiled VMFs (D-160).

Decompiled BSPSource VMFs may already contain baseline warnings, leaks, or
broken ``func_areaportal`` brushes before Mapire touches them.  This module runs
the existing ``VBSPCompileService`` on both the unchanged baseline VMF and the
exported VMF and evaluates the *delta* (zero new fatal errors, leaks, or
areaportal regressions introduced by Mapire).
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event

from ..compiler import CompileDiagnostic, CompileResult, DiagnosticSeverity, VBSPCompileRequest, VBSPCompileService

_AREAPORTAL_ERR_RE = re.compile(r"areaportal[^\n]*(?:touch|leak|error|invalid|portal)", re.IGNORECASE)
_LEAK_RE = re.compile(r"\*{3}\s*leak(?:ed)?\s*\*{3}|\b(?:leak detected|map was leaked|leaked map)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CompileDeltaReport:
    """Comparison of exported VBSP output against unchanged baseline VBSP output."""

    baseline: CompileResult
    exported: CompileResult
    new_error_codes: tuple[str, ...]
    new_leak: bool
    new_areaportal_errors: tuple[str, ...]

    @property
    def no_regressions(self) -> bool:
        return (
            not self.new_error_codes
            and not self.new_leak
            and not self.new_areaportal_errors
            and (not self.baseline.success or self.exported.success)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "no_regressions": self.no_regressions,
            "baseline_success": self.baseline.success,
            "exported_success": self.exported.success,
            "new_error_codes": list(self.new_error_codes),
            "new_leak": self.new_leak,
            "new_areaportal_errors": list(self.new_areaportal_errors),
        }


def _error_codes(result: CompileResult) -> set[str]:
    return {
        d.code
        for d in result.diagnostics
        if d.severity is DiagnosticSeverity.ERROR
    }


def _has_leak(result: CompileResult) -> bool:
    if any("leak" in d.code.lower() for d in result.diagnostics):
        return True
    combined = f"{result.stdout}\n{result.stderr}"
    return bool(_LEAK_RE.search(combined))


def _areaportal_lines(result: CompileResult) -> set[str]:
    combined = f"{result.stdout}\n{result.stderr}"
    return {m.group(0).strip().lower() for m in _AREAPORTAL_ERR_RE.finditer(combined)}


def compare_vbsp_results(baseline: CompileResult, exported: CompileResult) -> CompileDeltaReport:
    base_errs = _error_codes(baseline)
    exp_errs = _error_codes(exported)
    new_codes = tuple(sorted(exp_errs - base_errs))
    new_leak = bool(_has_leak(exported) and not _has_leak(baseline))
    new_ap = tuple(sorted(_areaportal_lines(exported) - _areaportal_lines(baseline)))
    return CompileDeltaReport(
        baseline=baseline,
        exported=exported,
        new_error_codes=new_codes,
        new_leak=new_leak,
        new_areaportal_errors=new_ap,
    )


def _invoke_vbsp(
    service: VBSPCompileService,
    request: VBSPCompileRequest,
    *,
    cancel_event: Event | None = None,
) -> CompileResult:
    if cancel_event is not None:
        try:
            params = inspect.signature(service.compile).parameters
        except (TypeError, ValueError):
            params = {}
        if "cancel_event" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return service.compile(request, cancel_event=cancel_event)
    return service.compile(request)


def run_vbsp_delta_against_baseline(
    baseline_vmf: str | Path,
    exported_result: CompileResult,
    *,
    compiler_executable: str | Path,
    game_path: str | Path,
    launcher: tuple[str, ...] = (),
    timeout_seconds: float | None = 180.0,
    vbsp_service: VBSPCompileService | None = None,
    cancel_event: Event | None = None,
) -> CompileDeltaReport:
    """Compile an isolated copy of ``baseline_vmf`` and compare against ``exported_result``.

    Staging the baseline VMF into a temporary directory keeps the original baseline folder
    untouched (no stray ``.bsp``/``.prt``/``.lin`` sidecars and no ``output_bsp_exists`` conflict).
    """

    service = vbsp_service or VBSPCompileService()
    baseline_path = Path(baseline_vmf)
    if not baseline_path.is_file():
        base_res = _invoke_vbsp(
            service,
            VBSPCompileRequest(
                input_vmf_path=baseline_path,
                compiler_executable=Path(compiler_executable),
                game_path=Path(game_path),
                launcher=launcher,
                timeout_seconds=timeout_seconds,
                reject_leaks=False,
            ),
            cancel_event=cancel_event,
        )
        return compare_vbsp_results(base_res, exported_result)

    with tempfile.TemporaryDirectory(prefix="mapire_vbsp_delta_") as tmp_dir:
        staged_baseline = Path(tmp_dir) / baseline_path.name
        shutil.copy2(baseline_path, staged_baseline)
        base_res = _invoke_vbsp(
            service,
            VBSPCompileRequest(
                input_vmf_path=staged_baseline,
                compiler_executable=Path(compiler_executable),
                game_path=Path(game_path),
                launcher=launcher,
                timeout_seconds=timeout_seconds,
                working_directory=staged_baseline.parent,
                reject_leaks=False,
            ),
            cancel_event=cancel_event,
        )
    return compare_vbsp_results(base_res, exported_result)


def run_vbsp_delta_check(
    baseline_vmf: str | Path,
    exported_vmf: str | Path,
    *,
    compiler_executable: str | Path,
    game_path: str | Path,
    launcher: tuple[str, ...] = (),
    timeout_seconds: float = 180.0,
    vbsp_service: VBSPCompileService | None = None,
) -> CompileDeltaReport:
    """Run ``VBSPCompileService`` on both VMFs and return the regression delta."""
    service = vbsp_service or VBSPCompileService()
    exp_res = service.compile(
        VBSPCompileRequest(
            input_vmf_path=Path(exported_vmf),
            compiler_executable=Path(compiler_executable),
            game_path=Path(game_path),
            launcher=launcher,
            timeout_seconds=timeout_seconds,
            reject_leaks=False,
        )
    )
    return run_vbsp_delta_against_baseline(
        baseline_vmf,
        exp_res,
        compiler_executable=compiler_executable,
        game_path=game_path,
        launcher=launcher,
        timeout_seconds=timeout_seconds,
        vbsp_service=service,
    )


__all__ = [
    "CompileDeltaReport",
    "compare_vbsp_results",
    "run_vbsp_delta_against_baseline",
    "run_vbsp_delta_check",
]
