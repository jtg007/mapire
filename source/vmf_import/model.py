"""Immutable raw syntax objects for the read-only VMF parser.

This module deliberately models only Valve KeyValues-style syntax.  It does
not know about brushes, entities, displacements, Source SDK paths, or the
Terrain Generator project state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, order=True)
class SourcePosition:
    """One-based line and column in the input text."""

    line: int
    column: int

    def __post_init__(self) -> None:
        if self.line < 1 or self.column < 1:
            raise ValueError("source positions are one-based")


@dataclass(frozen=True)
class SourceSpan:
    """A half-open source range with one-based positions."""

    start: SourcePosition
    end: SourcePosition


@dataclass(frozen=True)
class VMFParseDiagnostic:
    """A deterministic parser or tokenizer diagnostic."""

    code: str
    message: str
    line: int
    column: int
    token_type: str | None = None
    token_value: str | None = None
    section: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.line < 1 or self.column < 1:
            raise ValueError("diagnostic positions are one-based")


class VMFParseError(ValueError):
    """Raised when VMF syntax cannot be represented by the raw tree."""

    def __init__(self, diagnostic: VMFParseDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(
            f"{diagnostic.message} ({diagnostic.code}) "
            f"at {diagnostic.line}:{diagnostic.column}"
        )

    @property
    def code(self) -> str:
        return self.diagnostic.code

    @property
    def line(self) -> int:
        return self.diagnostic.line

    @property
    def column(self) -> int:
        return self.diagnostic.column


@dataclass(frozen=True)
class RawVMFProperty:
    """One raw key/value pair, including duplicate occurrences."""

    key: str
    value: str
    span: SourceSpan
    key_span: SourceSpan
    value_span: SourceSpan
    raw_key: str
    raw_value: str


@dataclass(frozen=True)
class RawVMFBlock:
    """A named block whose entries retain their original order."""

    name: str
    entries: tuple["RawVMFEntry", ...]
    span: SourceSpan
    name_span: SourceSpan
    open_span: SourceSpan
    close_span: SourceSpan
    raw_name: str

    @property
    def blocks(self) -> tuple["RawVMFBlock", ...]:
        """Return child blocks without changing the canonical ``entries``."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFBlock))

    @property
    def properties(self) -> tuple[RawVMFProperty, ...]:
        """Return child properties without changing the canonical ``entries``."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFProperty))


RawVMFEntry: TypeAlias = RawVMFBlock | RawVMFProperty


@dataclass(frozen=True)
class RawVMFDocument:
    """The root raw syntax tree returned by :func:`parse_vmf_text`."""

    entries: tuple[RawVMFEntry, ...]
    span: SourceSpan

    @property
    def blocks(self) -> tuple[RawVMFBlock, ...]:
        """Return top-level blocks while preserving ``entries`` as source order."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFBlock))

    @property
    def properties(self) -> tuple[RawVMFProperty, ...]:
        """Return top-level properties while preserving ``entries`` as source order."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFProperty))


__all__ = [
    "RawVMFBlock",
    "RawVMFDocument",
    "RawVMFEntry",
    "RawVMFProperty",
    "SourcePosition",
    "SourceSpan",
    "VMFParseDiagnostic",
    "VMFParseError",
]
