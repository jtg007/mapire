"""Structured failures for the isolated Phase-7 Source export layer."""

from __future__ import annotations


class SourceExportError(ValueError):
    """Raised when explicit Source-export input cannot be translated safely."""

    def __init__(self, code: str, message: str, path: str = "source_export") -> None:
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


class VMFFileExportError(SourceExportError):
    """Raised when a deterministic VMF file cannot be written safely."""
