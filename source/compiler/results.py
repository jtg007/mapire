"""Immutable results emitted by the headless Phase-8 VBSP service."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .telemetry import CompilePerformanceReport


class CompileStage(str, Enum):
    """The furthest stage reached while compiling a VMF with VBSP."""

    PREFLIGHT = "preflight"
    VBSP = "vbsp"
    VVIS = "vvis"
    VRAD = "vrad"
    PAKFILE = "pakfile"
    OUTPUT_VALIDATION = "output_validation"


class DiagnosticSeverity(str, Enum):
    """Severity assigned to a deterministic compile diagnostic."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class CompileDiagnostic:
    """One machine-readable explanation for a compile result."""

    code: str
    message: str
    severity: DiagnosticSeverity = DiagnosticSeverity.ERROR


@dataclass(frozen=True)
class CompileResult:
    """Complete, UI-agnostic outcome of one VBSP invocation.

    ``output_bsp_path`` is set only after the launched process succeeded and
    produced a non-empty BSP.  This deliberately prevents an old artifact
    from being reported as a successful new build.
    """

    success: bool
    stage: CompileStage
    return_code: int | None
    command: tuple[str, ...]
    stdout: str
    stderr: str
    output_bsp_path: Path | None
    duration_seconds: float
    diagnostics: tuple[CompileDiagnostic, ...]
    cancelled: bool = False
    performance_report: CompilePerformanceReport | None = None
    leak_pointfile_path: Path | None = None


@dataclass(frozen=True)
class LightingCompileResult:
    """Outcome of the VVIS and VRAD stages that follow VBSP.

    ``stages`` holds one ``CompileResult`` per tool that was started, in run
    order.  The BSP is rewritten in place by both tools, so
    ``output_bsp_path`` is set only if every started stage succeeded.
    """

    success: bool
    stages: tuple[CompileResult, ...]
    output_bsp_path: Path | None
    duration_seconds: float
    diagnostics: tuple[CompileDiagnostic, ...]
    cancelled: bool = False
    performance_report: CompilePerformanceReport | None = None
