"""Errors shared by the headless V2 core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


class CoreError(Exception):
    """Base class for expected V2 core failures."""


@dataclass(frozen=True)
class ValidationIssue:
    """One machine-readable and human-readable validation problem or warning."""

    code: str
    path: str
    message: str
    severity: str = "error"

    def __str__(self) -> str:
        prefix = "[warning] " if self.severity == "warning" else ""
        return f"{prefix}{self.path}: {self.message} ({self.code})"


class StateValidationError(CoreError, ValueError):
    """Raised when a state or command result is structurally invalid."""

    def __init__(self, issues: Iterable[ValidationIssue]):
        self.issues = tuple(issues)
        message = "State validation failed: " + "; ".join(str(issue) for issue in self.issues)
        super().__init__(message)


class SerializationError(CoreError, ValueError):
    """Raised for malformed, unsupported, or otherwise invalid project files."""

    def __init__(
        self,
        code: str,
        message: str,
        path: str = "project",
        issues: Iterable[ValidationIssue] = (),
    ):
        self.code = code
        self.path = path
        self.message = message
        self.issues = tuple(issues)
        super().__init__(f"{path}: {message} ({code})")


class TerrainGenerationError(CoreError, ValueError):
    """Raised when a terrain result cannot be generated from explicit input."""

    def __init__(self, code: str, message: str, path: str = "terrain"):
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


class TerrainAnalysisError(CoreError, ValueError):
    """Raised when terrain-analysis input or settings are invalid."""

    def __init__(self, code: str, message: str, path: str = "terrain_analysis"):
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


class MinimapRenderError(CoreError, ValueError):
    """Raised when deterministic minimap input cannot be rendered."""

    def __init__(self, code: str, message: str, path: str = "minimap"):
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


class MinimapExportError(CoreError, ValueError):
    """Raised when a generic minimap PNG cannot be written safely."""

    def __init__(self, code: str, message: str, path: str = "minimap_png"):
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


class HistoryError(CoreError):
    """Raised for an invalid history operation."""
