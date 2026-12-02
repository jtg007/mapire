"""Structured diagnostics and results for imported-map reading."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .model import ImportedMapScene, SourceRef


class ImportSeverity(str, Enum):
    """Stable severity levels for raw-to-typed import diagnostics."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ImportDiagnostic:
    """One deterministic explanation emitted by the imported-map reader."""

    code: str
    severity: ImportSeverity
    message: str
    source_ref: SourceRef


@dataclass(frozen=True)
class GeometryDiagnostic:
    """A stable, provenance-bearing diagnostic for geometry operations."""

    code: str
    severity: ImportSeverity
    message: str
    source_ref: SourceRef | None
    related_source_refs: tuple[SourceRef, ...] = ()


@dataclass(frozen=True)
class ImportResult:
    """Scene plus non-fatal or fatal diagnostics from one import."""

    scene: ImportedMapScene | None
    diagnostics: tuple[ImportDiagnostic, ...]


__all__ = ["GeometryDiagnostic", "ImportDiagnostic", "ImportResult", "ImportSeverity"]
