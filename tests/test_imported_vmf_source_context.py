from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from core.imported_map import (
    GeometryDiagnostic,
    ImportSeverity,
    ImportedMapGeometryFinding,
    ImportedMapGeometryFindingScope,
    ImportedMapGeometryFindingSeverity,
    SourceRef,
    resolve_imported_map_geometry_finding_source_ref,
)
from source.vmf_import import (
    ImportedVMFSourceContext,
    ImportedVMFSourceContextLine,
    ImportedVMFSourceDocument,
    build_imported_vmf_source_context,
    read_imported_map_file,
    read_imported_map_file_document,
)
import source.vmf_import.reader as reader_module
from tests.test_imported_map_geometry_analysis import _config, _scene, _solid


def _document(text: str) -> ImportedVMFSourceDocument:
    starts = [0]
    index = 0
    while index < len(text):
        if text[index] == "\r":
            index += 2 if text[index : index + 2] == "\r\n" else 1
            starts.append(index)
        elif text[index] == "\n":
            index += 1
            starts.append(index)
        else:
            index += 1
    return ImportedVMFSourceDocument(Path("fixture.vmf"), text, "utf-8", tuple(starts))


def _ref(
    line_start: int,
    column_start: int,
    line_end: int,
    column_end: int,
    *,
    section_name: str = "side",
    solid_id: str | None = "10",
    side_id: str | None = "100",
) -> SourceRef:
    return SourceRef(
        section_name,
        side_id,
        None,
        solid_id,
        side_id,
        0,
        line_start,
        column_start,
        line_end,
        column_end,
    )


def test_file_document_reads_once_retains_exact_text_and_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "snapshot.vmf"
    text = "world\r\n{\r\n    \"id\" \"1\"\r\n}\r\n"
    path.write_bytes(text.encode("utf-8"))
    compatible_scene = read_imported_map_file(path).scene
    real_open = Path.open
    calls = 0

    def counted_open(self: Path, *args, **kwargs):
        nonlocal calls
        if self == path and (not args or args[0] == "r"):
            calls += 1
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted_open)
    document = read_imported_map_file_document(path)

    assert calls == 1
    assert document.source_document.path == path
    assert document.source_document.text == text
    assert document.source_document.encoding == "utf-8"
    assert document.imported_scene == compatible_scene
    assert path.read_bytes() == text.encode("utf-8")


def test_file_document_passes_the_same_text_object_to_the_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "parser-input.vmf"
    text = "world\r\n{\r\n    \"id\" \"1\"\r\n}\r\n"
    path.write_bytes(text.encode("utf-8"))
    real_parser = reader_module.parse_vmf_text
    received: list[str] = []

    def parser(value: str):
        received.append(value)
        return real_parser(value)

    monkeypatch.setattr(reader_module, "parse_vmf_text", parser)
    document = read_imported_map_file_document(path)

    assert len(received) == 1
    assert received[0] == text
    assert received[0] is document.source_document.text


def test_utf8_decode_errors_are_not_retried_with_a_fallback_encoding(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.vmf"
    path.write_bytes(b"world { \xff }")

    with pytest.raises(UnicodeDecodeError):
        read_imported_map_file_document(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("one\ntwo", (0, 4)),
        ("one\r\ntwo", (0, 5)),
        ("one\ntwo\n", (0, 4, 8)),
        ("one\r\ntwo\r\n", (0, 5, 10)),
        ("one\n\ntwo", (0, 4, 5)),
        ("", (0,)),
    ],
)
def test_line_start_offsets_preserve_exact_line_structure(
    tmp_path: Path,
    text: str,
    expected: tuple[int, ...],
) -> None:
    path = tmp_path / "lines.vmf"
    path.write_bytes(text.encode("utf-8"))
    document = read_imported_map_file_document(path)
    assert document.source_document.line_start_offsets == expected
    assert document.source_document.text == text


def test_source_document_is_immutable_and_validates_line_starts() -> None:
    document = _document("a\nb")
    with pytest.raises(FrozenInstanceError):
        document.text = "changed"  # type: ignore[misc]
    with pytest.raises(ValueError, match="line starts"):
        ImportedVMFSourceDocument(Path("x.vmf"), "a\nb", "utf-8", (0,))


@pytest.mark.parametrize(
    ("text", "source_ref", "selected", "highlights"),
    [
        (
            "before\n  selected value\nafter",
            _ref(2, 3, 2, 11),
            "selected",
            ((3, 11),),
        ),
        (
            "first\nsecond line\nthird",
            _ref(1, 3, 2, 7),
            "rst\nsecond",
            ((3, 6), (1, 7)),
        ),
        ("first\nlast", _ref(1, 1, 1, 6), "first", ((1, 6),)),
        ("first\nlast", _ref(2, 1, 2, 5), "last", ((1, 5),)),
    ],
)
def test_context_preserves_selected_text_and_exact_highlight_columns(
    text: str,
    source_ref: SourceRef,
    selected: str,
    highlights: tuple[tuple[int, int], ...],
) -> None:
    context = build_imported_vmf_source_context(_document(text), source_ref)
    selected_lines = tuple(
        (line.highlight_start_column, line.highlight_end_column)
        for line in context.lines
        if line.highlight_start_column is not None
    )
    assert context.selected_text == selected
    assert selected_lines == highlights
    assert tuple(line.text for line in context.lines) == tuple(text.splitlines())


def test_context_clamps_and_preserves_tabs_unicode_and_crlf() -> None:
    text = "ä\r\n\tkeep\r\nlast"
    context = build_imported_vmf_source_context(_document(text), _ref(2, 2, 2, 6))
    assert context.excerpt_start_line == 1
    assert context.excerpt_end_line == 3
    assert context.lines[1].text == "\tkeep"
    assert context.selected_text == "keep"
    assert context.lines[1].highlight_start_column == 2
    assert context.lines[1].highlight_end_column == 6


def test_context_supports_zero_length_and_repeated_extraction_is_equal() -> None:
    document = _document("before\nlast")
    source_ref = _ref(2, 5, 2, 5)
    first = build_imported_vmf_source_context(document, source_ref)
    second = build_imported_vmf_source_context(document, source_ref)
    assert first == second
    assert first.selected_text == ""
    assert first.lines[1].highlight_start_column == 5
    assert first.lines[1].highlight_end_column == 5


@pytest.mark.parametrize(
    "source_ref",
    (
        _ref(2, 1, 1, 1),
        _ref(1, 1, 3, 1),
        _ref(1, 99, 1, 100),
    ),
)
def test_invalid_source_spans_raise_value_error(source_ref: SourceRef) -> None:
    with pytest.raises(ValueError):
        build_imported_vmf_source_context(_document("one\ntwo"), source_ref)


def test_source_context_models_are_immutable() -> None:
    line = ImportedVMFSourceContextLine(1, "text", 1, 3)
    context = ImportedVMFSourceContext(
        source_ref=_ref(1, 1, 1, 3),
        start_line=1,
        start_column=1,
        end_line=1,
        end_column=3,
        excerpt_start_line=1,
        excerpt_end_line=1,
        lines=(line,),
        selected_text="te",
    )
    with pytest.raises(FrozenInstanceError):
        line.text = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        context.lines = ()  # type: ignore[misc]


def _finding(
    entry,
    diagnostic: GeometryDiagnostic | None,
    *,
    scope: ImportedMapGeometryFindingScope = ImportedMapGeometryFindingScope.SOLID,
) -> ImportedMapGeometryFinding:
    return ImportedMapGeometryFinding(
        finding_index=0,
        code="TEST",
        severity=ImportedMapGeometryFindingSeverity.ERROR,
        scope=scope,
        title="Test",
        explanation="Test",
        suggested_action=None,
        solid_entry=entry,
        diagnostic=diagnostic,
    )


def test_source_ref_resolution_prefers_diagnostic_and_more_specific_related_span() -> None:
    from source.vmf_import import analyze_imported_map_geometry

    result = analyze_imported_map_geometry(
        _scene(world_solids=(_solid(),)),
        config=_config(),
    )
    entry = result.solid_entries[0]
    solid_ref = entry.imported_solid.source_ref
    side_ref = replace(entry.imported_solid.sides[0].source_ref, line_end=50)
    plane_ref = entry.imported_solid.sides[0].properties[0].source_ref
    diagnostic = GeometryDiagnostic(
        code="TEST",
        severity=ImportSeverity.ERROR,
        message="do not inspect this message",
        source_ref=side_ref,
        related_source_refs=(plane_ref,),
    )
    finding = _finding(entry, diagnostic)
    assert resolve_imported_map_geometry_finding_source_ref(finding) is plane_ref
    assert solid_ref is not plane_ref


def test_source_ref_resolution_falls_back_to_exact_solid_without_ids_or_messages() -> None:
    from source.vmf_import import analyze_imported_map_geometry

    result = analyze_imported_map_geometry(
        _scene(world_solids=(_solid(),)),
        config=_config(),
    )
    entry = result.solid_entries[0]
    diagnostic = GeometryDiagnostic(
        code="UNKNOWN_DIAGNOSTIC",
        severity=ImportSeverity.ERROR,
        message="message must not be parsed for provenance",
        source_ref=None,
    )
    finding = _finding(entry, diagnostic)
    assert (
        resolve_imported_map_geometry_finding_source_ref(finding)
        is entry.imported_solid.source_ref
    )


@pytest.mark.parametrize(
    "code",
    (
        "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL",
        "IMPORTED_MAP_GEOMETRY_BOUNDS_UNAVAILABLE",
        "IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED",
    ),
)
def test_map_level_findings_have_no_source_location(code: str) -> None:
    finding = _finding(None, None, scope=ImportedMapGeometryFindingScope.MAP)
    finding = ImportedMapGeometryFinding(
        finding_index=finding.finding_index,
        code=code,
        severity=finding.severity,
        scope=finding.scope,
        title=finding.title,
        explanation=finding.explanation,
        suggested_action=finding.suggested_action,
        solid_entry=None,
        diagnostic=None,
    )
    assert resolve_imported_map_geometry_finding_source_ref(finding) is None
