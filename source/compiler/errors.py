"""Structured input errors for the isolated VBSP compile service."""

from __future__ import annotations


class CompileRequestError(ValueError):
    """Raised when a compile request cannot be constructed safely."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{message} ({code})")
