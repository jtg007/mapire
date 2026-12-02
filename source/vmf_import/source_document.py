"""Immutable VMF source snapshots and bounded source-context extraction.

The parser and ``SourceRef`` models use one-based line/column positions and
half-open spans.  Columns count Python Unicode code points.  This module keeps
those semantics tied to the exact decoded text used by the parser; it does
not normalize line endings or create a Qt document.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core.imported_map import ImportDiagnostic, ImportedMapScene, SourceRef


def _line_start_offsets(text: str) -> tuple[int, ...]:
    """Return starts for every LF/CRLF/CR-separated line in ``text``."""

    starts = [0]
    index = 0
    while index < len(text):
        character = text[index]
        if character == "\r":
            index += 2 if index + 1 < len(text) and text[index + 1] == "\n" else 1
            starts.append(index)
        elif character == "\n":
            index += 1
            starts.append(index)
        else:
            index += 1
    return tuple(starts)


def _require_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    return value


@dataclass(frozen=True)
class ImportedVMFSourceDocument:
    """The exact immutable decoded text used for one VMF import."""

    path: Path
    text: str
    encoding: str
    line_start_offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise ValueError("source document path must be a Path")
        if not isinstance(self.text, str):
            raise ValueError("source document text must be a string")
        if not isinstance(self.encoding, str) or not self.encoding:
            raise ValueError("source document encoding must be a non-empty string")
        if not isinstance(self.line_start_offsets, tuple):
            raise ValueError("source document line starts must be a tuple")
        expected = _line_start_offsets(self.text)
        if self.line_start_offsets != expected:
            raise ValueError("source document line starts do not match its text")
        previous = -1
        for offset in self.line_start_offsets:
            offset = _require_int(offset, "source line offset")
            if offset < 0 or offset > len(self.text) or offset <= previous:
                raise ValueError("source line offsets must be ordered and in range")
            previous = offset


@dataclass(frozen=True)
class ImportedMapFileDocument:
    """One source snapshot and the scene imported from that same snapshot."""

    source_document: ImportedVMFSourceDocument
    imported_scene: ImportedMapScene | None
    diagnostics: tuple[ImportDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.source_document, ImportedVMFSourceDocument):
            raise ValueError("file document has an invalid source document")
        if self.imported_scene is not None and not isinstance(
            self.imported_scene,
            ImportedMapScene,
        ):
            raise ValueError("file document has an invalid imported scene")
        if not isinstance(self.diagnostics, tuple) or not all(
            isinstance(diagnostic, ImportDiagnostic) for diagnostic in self.diagnostics
        ):
            raise ValueError("file document diagnostics must be a tuple")


@dataclass(frozen=True)
class ImportedVMFSourceContextLine:
    """One original source line and its optional half-open highlight range."""

    line_number: int
    text: str
    highlight_start_column: int | None = None
    highlight_end_column: int | None = None

    def __post_init__(self) -> None:
        line_number = _require_int(self.line_number, "source context line number")
        if line_number < 1:
            raise ValueError("source context line numbers are one-based")
        if not isinstance(self.text, str):
            raise ValueError("source context line text must be a string")
        if (self.highlight_start_column is None) != (self.highlight_end_column is None):
            raise ValueError("source highlight columns must be both present or absent")
        if self.highlight_start_column is None:
            return
        start = _require_int(self.highlight_start_column, "source highlight start")
        end = _require_int(self.highlight_end_column, "source highlight end")
        maximum = len(self.text) + 1
        if not 1 <= start <= end <= maximum:
            raise ValueError("source highlight columns are outside the line")


@dataclass(frozen=True)
class ImportedVMFSourceContext:
    """A bounded, line-numbered view of one retained ``SourceRef`` span."""

    source_ref: SourceRef
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    excerpt_start_line: int
    excerpt_end_line: int
    lines: tuple[ImportedVMFSourceContextLine, ...]
    selected_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_ref, SourceRef):
            raise ValueError("source context has an invalid SourceRef")
        values = (
            ("source context start line", self.start_line),
            ("source context start column", self.start_column),
            ("source context end line", self.end_line),
            ("source context end column", self.end_column),
            ("source excerpt start line", self.excerpt_start_line),
            ("source excerpt end line", self.excerpt_end_line),
        )
        for label, value in values:
            if _require_int(value, label) < 1:
                raise ValueError(f"{label} must be one-based")
        if (self.start_line, self.start_column) > (self.end_line, self.end_column):
            raise ValueError("source context span is reversed")
        if self.excerpt_start_line > self.start_line or self.excerpt_end_line < self.end_line:
            raise ValueError("source excerpt does not contain the selected span")
        if (
            self.start_line,
            self.start_column,
            self.end_line,
            self.end_column,
        ) != (
            self.source_ref.line_start,
            self.source_ref.column_start,
            self.source_ref.line_end,
            self.source_ref.column_end,
        ):
            raise ValueError("source context span does not match its SourceRef")
        if not isinstance(self.lines, tuple):
            raise ValueError("source context lines must be a tuple")
        expected_line_numbers = tuple(
            range(self.excerpt_start_line, self.excerpt_end_line + 1)
        )
        if not all(isinstance(line, ImportedVMFSourceContextLine) for line in self.lines):
            raise ValueError("source context has an invalid line model")
        if tuple(line.line_number for line in self.lines) != expected_line_numbers:
            raise ValueError("source context line numbers are not contiguous")
        for line in self.lines:
            inside_span = self.start_line <= line.line_number <= self.end_line
            if not inside_span:
                if (
                    line.highlight_start_column is not None
                    or line.highlight_end_column is not None
                ):
                    raise ValueError("source context highlights an unrelated line")
                continue
            expected_start = (
                self.start_column if line.line_number == self.start_line else 1
            )
            expected_end = (
                self.end_column
                if line.line_number == self.end_line
                else len(line.text) + 1
            )
            if (
                line.highlight_start_column,
                line.highlight_end_column,
            ) != (expected_start, expected_end):
                raise ValueError("source context highlight does not match its span")
        if not isinstance(self.selected_text, str):
            raise ValueError("selected source text must be a string")


def _line_content_bounds(
    source_document: ImportedVMFSourceDocument,
    line_number: int,
) -> tuple[int, int]:
    line_number = _require_int(line_number, "source line number")
    if not 1 <= line_number <= len(source_document.line_start_offsets):
        raise ValueError("source line number is outside the document")
    start = source_document.line_start_offsets[line_number - 1]
    if line_number == len(source_document.line_start_offsets):
        return start, len(source_document.text)
    next_start = source_document.line_start_offsets[line_number]
    end = next_start
    if source_document.text[end - 2 : end] == "\r\n":
        end -= 2
    elif end > start and source_document.text[end - 1] in "\r\n":
        end -= 1
    return start, end


def _position_to_offset(
    source_document: ImportedVMFSourceDocument,
    line: int,
    column: int,
) -> int:
    line = _require_int(line, "source span line")
    column = _require_int(column, "source span column")
    start, end = _line_content_bounds(source_document, line)
    if column < 1 or column > end - start + 1:
        raise ValueError("source span column is outside the retained line")
    return start + column - 1


def _span_offsets(
    source_document: ImportedVMFSourceDocument,
    source_ref: SourceRef,
) -> tuple[int, int]:
    if not isinstance(source_ref, SourceRef):
        raise ValueError("source context requires a SourceRef")
    start = _position_to_offset(
        source_document,
        source_ref.line_start,
        source_ref.column_start,
    )
    end = _position_to_offset(
        source_document,
        source_ref.line_end,
        source_ref.column_end,
    )
    if end < start:
        raise ValueError("source span end precedes its start")
    return start, end


def build_imported_vmf_source_context(
    source_document: ImportedVMFSourceDocument,
    source_ref: SourceRef,
    *,
    context_line_count: int = 2,
) -> ImportedVMFSourceContext:
    """Extract a bounded context without reparsing or rereading the VMF."""

    if not isinstance(source_document, ImportedVMFSourceDocument):
        raise ValueError("source context requires an ImportedVMFSourceDocument")
    context_line_count = _require_int(context_line_count, "context line count")
    if context_line_count < 0:
        raise ValueError("context line count must be non-negative")
    start_offset, end_offset = _span_offsets(source_document, source_ref)
    selected_text = source_document.text[start_offset:end_offset]
    line_count = len(source_document.line_start_offsets)
    excerpt_start_line = max(1, source_ref.line_start - context_line_count)
    excerpt_end_line = min(line_count, source_ref.line_end + context_line_count)

    context_lines: list[ImportedVMFSourceContextLine] = []
    for line_number in range(excerpt_start_line, excerpt_end_line + 1):
        line_start_offset, line_end_offset = _line_content_bounds(
            source_document,
            line_number,
        )
        line_text = source_document.text[line_start_offset:line_end_offset]
        if source_ref.line_start <= line_number <= source_ref.line_end:
            highlight_start = (
                source_ref.column_start if line_number == source_ref.line_start else 1
            )
            highlight_end = (
                source_ref.column_end
                if line_number == source_ref.line_end
                else len(line_text) + 1
            )
        else:
            highlight_start = None
            highlight_end = None
        context_lines.append(
            ImportedVMFSourceContextLine(
                line_number=line_number,
                text=line_text,
                highlight_start_column=highlight_start,
                highlight_end_column=highlight_end,
            )
        )

    return ImportedVMFSourceContext(
        source_ref=source_ref,
        start_line=source_ref.line_start,
        start_column=source_ref.column_start,
        end_line=source_ref.line_end,
        end_column=source_ref.column_end,
        excerpt_start_line=excerpt_start_line,
        excerpt_end_line=excerpt_end_line,
        lines=tuple(context_lines),
        selected_text=selected_text,
    )


__all__ = [
    "ImportedMapFileDocument",
    "ImportedVMFSourceContext",
    "ImportedVMFSourceContextLine",
    "ImportedVMFSourceDocument",
    "build_imported_vmf_source_context",
]
