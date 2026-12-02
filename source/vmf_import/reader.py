"""Translate the raw VMF tree into the minimal neutral imported-map model."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from core.imported_map import (
    ImportDiagnostic,
    ImportResult,
    ImportSeverity,
    ImportedEntity,
    ImportedMapScene,
    ImportedProperty,
    ImportedSide,
    ImportedSolid,
    ImportedWorld,
    SourceRef,
    UnsupportedSection,
)

from .model import RawVMFBlock, RawVMFDocument, RawVMFEntry, RawVMFProperty
from .parser import parse_vmf_text
from .source_document import (
    ImportedMapFileDocument,
    ImportedVMFSourceDocument,
    _line_start_offsets,
)


VMF_IMPORT_WORLD_MISSING = "VMF_IMPORT_WORLD_MISSING"
VMF_IMPORT_MULTIPLE_WORLDS = "VMF_IMPORT_MULTIPLE_WORLDS"
VMF_IMPORT_UNSUPPORTED_SECTION = "VMF_IMPORT_UNSUPPORTED_SECTION"
VMF_IMPORT_UNSUPPORTED_NESTED_SECTION = "VMF_IMPORT_UNSUPPORTED_NESTED_SECTION"


class _ImportBuilder:
    def __init__(self) -> None:
        self.unsupported_sections: list[UnsupportedSection] = []
        self.diagnostics: list[ImportDiagnostic] = []

    def record_unsupported(
        self,
        *,
        name: str,
        parent_kind: str,
        source_ref: SourceRef,
        reason: str,
    ) -> None:
        unsupported = UnsupportedSection(
            name=name,
            parent_kind=parent_kind,
            source_ref=source_ref,
            reason=reason,
        )
        self.unsupported_sections.append(unsupported)
        code = (
            VMF_IMPORT_UNSUPPORTED_SECTION
            if parent_kind == "document"
            else VMF_IMPORT_UNSUPPORTED_NESTED_SECTION
        )
        severity = ImportSeverity.INFO if parent_kind == "document" else ImportSeverity.WARNING
        self.diagnostics.append(
            ImportDiagnostic(
                code=code,
                severity=severity,
                message=reason,
                source_ref=source_ref,
            )
        )


def _first_property_value(block: RawVMFBlock, key: str) -> str | None:
    for property_ in block.properties:
        if property_.key == key:
            return property_.value
    return None


def _next_occurrence(
    occurrences: dict[tuple[str, str | None], int],
    kind: str,
    object_id: str | None,
) -> int:
    key = (kind, object_id)
    occurrence = occurrences.get(key, 0)
    occurrences[key] = occurrence + 1
    return occurrence


def _source_ref(
    *,
    section_name: str,
    span,
    object_id: str | None,
    entity_id: str | None,
    solid_id: str | None,
    side_id: str | None,
    occurrence: int,
) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=side_id,
        occurrence=occurrence,
        line_start=span.start.line,
        column_start=span.start.column,
        line_end=span.end.line,
        column_end=span.end.column,
    )


def _property_source_ref(
    property_: RawVMFProperty,
    *,
    section_name: str,
    object_id: str | None,
    entity_id: str | None,
    solid_id: str | None,
    side_id: str | None,
) -> SourceRef:
    return _source_ref(
        section_name=section_name,
        span=property_.span,
        object_id=object_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=side_id,
        occurrence=0,
    )


def _import_properties(
    block: RawVMFBlock,
    *,
    section_name: str,
    object_id: str | None,
    entity_id: str | None,
    solid_id: str | None,
    side_id: str | None,
) -> tuple[ImportedProperty, ...]:
    return tuple(
        ImportedProperty(
            key=property_.key,
            value=property_.value,
            source_ref=_property_source_ref(
                property_,
                section_name=section_name,
                object_id=object_id,
                entity_id=entity_id,
                solid_id=solid_id,
                side_id=side_id,
            ),
        )
        for property_ in block.properties
    )


def _record_unsupported_block(
    builder: _ImportBuilder,
    block: RawVMFBlock,
    *,
    parent_kind: str,
    entity_id: str | None,
    solid_id: str | None,
    side_id: str | None,
    occurrence: int,
) -> None:
    builder.record_unsupported(
        name=block.name,
        parent_kind=parent_kind,
        source_ref=_source_ref(
            section_name=block.name,
            span=block.span,
            object_id=None,
            entity_id=entity_id,
            solid_id=solid_id,
            side_id=side_id,
            occurrence=occurrence,
        ),
        reason=(
            "top-level section is outside the imported-map model"
            if parent_kind == "document"
            else "nested section is outside the imported-map model"
        ),
    )


def _record_unsupported_property(builder: _ImportBuilder, property_: RawVMFProperty) -> None:
    builder.record_unsupported(
        name=property_.key,
        parent_kind="document",
        source_ref=_property_source_ref(
            property_,
            section_name=property_.key,
            object_id=None,
            entity_id=None,
            solid_id=None,
            side_id=None,
        ),
        reason="top-level property is outside the imported-map model",
    )


def _import_side(
    block: RawVMFBlock,
    *,
    entity_id: str | None,
    solid_id: str | None,
    occurrence: int,
    builder: _ImportBuilder,
) -> ImportedSide:
    side_id = _first_property_value(block, "id")
    source_ref = _source_ref(
        section_name="side",
        span=block.span,
        object_id=side_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=side_id,
        occurrence=occurrence,
    )
    unsupported_occurrences: dict[tuple[str, str | None], int] = {}
    displacement_occurrences: dict[tuple[str, str | None], int] = {}
    displacement_refs: list[SourceRef] = []
    for entry in block.entries:
        if isinstance(entry, RawVMFBlock):
            if entry.name == "dispinfo":
                displacement_refs.append(
                    _source_ref(
                        section_name="dispinfo",
                        span=entry.span,
                        object_id=None,
                        entity_id=entity_id,
                        solid_id=solid_id,
                        side_id=side_id,
                        occurrence=_next_occurrence(
                            displacement_occurrences,
                            "dispinfo",
                            None,
                        ),
                    )
                )
                continue
            unsupported_occurrence = _next_occurrence(
                unsupported_occurrences,
                "unsupported",
                entry.name,
            )
            _record_unsupported_block(
                builder,
                entry,
                parent_kind="side",
                entity_id=entity_id,
                solid_id=solid_id,
                side_id=side_id,
                occurrence=unsupported_occurrence,
            )
    return ImportedSide(
        side_id=side_id,
        properties=_import_properties(
            block,
            section_name="side",
            object_id=side_id,
            entity_id=entity_id,
            solid_id=solid_id,
            side_id=side_id,
        ),
        source_ref=source_ref,
        displacement_refs=tuple(displacement_refs),
    )


def _import_solid(
    block: RawVMFBlock,
    *,
    entity_id: str | None,
    occurrence: int,
    builder: _ImportBuilder,
) -> ImportedSolid:
    solid_id = _first_property_value(block, "id")
    source_ref = _source_ref(
        section_name="solid",
        span=block.span,
        object_id=solid_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=None,
        occurrence=occurrence,
    )
    sides: list[ImportedSide] = []
    side_occurrences: dict[tuple[str, str | None], int] = {}
    unsupported_occurrences: dict[tuple[str, str | None], int] = {}
    for entry in block.entries:
        if not isinstance(entry, RawVMFBlock):
            continue
        if entry.name == "side":
            side_id = _first_property_value(entry, "id")
            sides.append(
                _import_side(
                    entry,
                    entity_id=entity_id,
                    solid_id=solid_id,
                    occurrence=_next_occurrence(side_occurrences, "side", side_id),
                    builder=builder,
                )
            )
            continue
        unsupported_occurrence = _next_occurrence(
            unsupported_occurrences,
            "unsupported",
            entry.name,
        )
        _record_unsupported_block(
            builder,
            entry,
            parent_kind="solid",
            entity_id=entity_id,
            solid_id=solid_id,
            side_id=None,
            occurrence=unsupported_occurrence,
        )
    return ImportedSolid(
        solid_id=solid_id,
        properties=_import_properties(
            block,
            section_name="solid",
            object_id=solid_id,
            entity_id=entity_id,
            solid_id=solid_id,
            side_id=None,
        ),
        sides=tuple(sides),
        source_ref=source_ref,
    )


def _import_entity(
    block: RawVMFBlock,
    *,
    occurrence: int,
    builder: _ImportBuilder,
) -> ImportedEntity:
    entity_id = _first_property_value(block, "id")
    source_ref = _source_ref(
        section_name="entity",
        span=block.span,
        object_id=entity_id,
        entity_id=entity_id,
        solid_id=None,
        side_id=None,
        occurrence=occurrence,
    )
    solids: list[ImportedSolid] = []
    solid_occurrences: dict[tuple[str, str | None], int] = {}
    unsupported_occurrences: dict[tuple[str, str | None], int] = {}
    for entry in block.entries:
        if not isinstance(entry, RawVMFBlock):
            continue
        if entry.name == "solid":
            solid_id = _first_property_value(entry, "id")
            solids.append(
                _import_solid(
                    entry,
                    entity_id=entity_id,
                    occurrence=_next_occurrence(solid_occurrences, "solid", solid_id),
                    builder=builder,
                )
            )
            continue
        unsupported_occurrence = _next_occurrence(
            unsupported_occurrences,
            "unsupported",
            entry.name,
        )
        _record_unsupported_block(
            builder,
            entry,
            parent_kind="entity",
            entity_id=entity_id,
            solid_id=None,
            side_id=None,
            occurrence=unsupported_occurrence,
        )
    return ImportedEntity(
        entity_id=entity_id,
        properties=_import_properties(
            block,
            section_name="entity",
            object_id=entity_id,
            entity_id=entity_id,
            solid_id=None,
            side_id=None,
        ),
        solids=tuple(solids),
        source_ref=source_ref,
    )


def _import_world(
    block: RawVMFBlock,
    *,
    builder: _ImportBuilder,
) -> ImportedWorld:
    world_id = _first_property_value(block, "id")
    source_ref = _source_ref(
        section_name="world",
        span=block.span,
        object_id=world_id,
        entity_id=None,
        solid_id=None,
        side_id=None,
        occurrence=0,
    )
    solids: list[ImportedSolid] = []
    solid_occurrences: dict[tuple[str, str | None], int] = {}
    unsupported_occurrences: dict[tuple[str, str | None], int] = {}
    for entry in block.entries:
        if not isinstance(entry, RawVMFBlock):
            continue
        if entry.name == "solid":
            solid_id = _first_property_value(entry, "id")
            solids.append(
                _import_solid(
                    entry,
                    entity_id=None,
                    occurrence=_next_occurrence(solid_occurrences, "solid", solid_id),
                    builder=builder,
                )
            )
            continue
        unsupported_occurrence = _next_occurrence(
            unsupported_occurrences,
            "unsupported",
            entry.name,
        )
        _record_unsupported_block(
            builder,
            entry,
            parent_kind="world",
            entity_id=None,
            solid_id=None,
            side_id=None,
            occurrence=unsupported_occurrence,
        )
    return ImportedWorld(
        world_id=world_id,
        properties=_import_properties(
            block,
            section_name="world",
            object_id=world_id,
            entity_id=None,
            solid_id=None,
            side_id=None,
        ),
        solids=tuple(solids),
        source_ref=source_ref,
    )


def _document_source_ref(document: RawVMFDocument) -> SourceRef:
    return _source_ref(
        section_name="document",
        span=document.span,
        object_id=None,
        entity_id=None,
        solid_id=None,
        side_id=None,
        occurrence=0,
    )


def _iter_blocks(entries: Iterable[RawVMFEntry], name: str) -> tuple[RawVMFBlock, ...]:
    return tuple(
        entry
        for entry in entries
        if isinstance(entry, RawVMFBlock) and entry.name == name
    )


def read_imported_map(document: RawVMFDocument) -> ImportResult:
    """Read selected VMF structure without interpreting geometry or entities."""

    world_blocks = _iter_blocks(document.entries, "world")
    document_ref = _document_source_ref(document)
    if not world_blocks:
        return ImportResult(
            scene=None,
            diagnostics=(
                ImportDiagnostic(
                    code=VMF_IMPORT_WORLD_MISSING,
                    severity=ImportSeverity.ERROR,
                    message="VMF document has no top-level world section",
                    source_ref=document_ref,
                ),
            ),
        )
    if len(world_blocks) > 1:
        duplicate_ref = _source_ref(
            section_name="world",
            span=world_blocks[1].span,
            object_id=_first_property_value(world_blocks[1], "id"),
            entity_id=None,
            solid_id=None,
            side_id=None,
            occurrence=1,
        )
        return ImportResult(
            scene=None,
            diagnostics=(
                ImportDiagnostic(
                    code=VMF_IMPORT_MULTIPLE_WORLDS,
                    severity=ImportSeverity.ERROR,
                    message="VMF document has more than one top-level world section",
                    source_ref=duplicate_ref,
                ),
            ),
        )

    builder = _ImportBuilder()
    world: ImportedWorld | None = None
    entities: list[ImportedEntity] = []
    entity_occurrences: dict[tuple[str, str | None], int] = {}
    top_level_unsupported_occurrences: dict[tuple[str, str | None], int] = {}

    for entry in document.entries:
        if isinstance(entry, RawVMFProperty):
            _record_unsupported_property(builder, entry)
            continue
        if entry.name == "world":
            world = _import_world(entry, builder=builder)
            continue
        if entry.name == "entity":
            entity_id = _first_property_value(entry, "id")
            entities.append(
                _import_entity(
                    entry,
                    occurrence=_next_occurrence(entity_occurrences, "entity", entity_id),
                    builder=builder,
                )
            )
            continue
        unsupported_occurrence = _next_occurrence(
            top_level_unsupported_occurrences,
            "unsupported",
            entry.name,
        )
        _record_unsupported_block(
            builder,
            entry,
            parent_kind="document",
            entity_id=None,
            solid_id=None,
            side_id=None,
            occurrence=unsupported_occurrence,
        )

    assert world is not None
    return ImportResult(
        scene=ImportedMapScene(
            world=world,
            entities=tuple(entities),
            unsupported_sections=tuple(builder.unsupported_sections),
        ),
        diagnostics=tuple(builder.diagnostics),
    )


def read_imported_map_text(text: str) -> ImportResult:
    """Parse VMF text and translate it into the minimal imported-map model."""

    return read_imported_map(parse_vmf_text(text))


def read_imported_map_file_document(path: str | Path) -> ImportedMapFileDocument:
    """Read, decode, and import one VMF from one immutable text snapshot.

    ``newline=""`` is intentional: the parser and source-context display use
    the exact decoded text, including CRLF line endings.
    """

    source_path = Path(path)
    with source_path.open("r", encoding="utf-8", newline="") as source_file:
        text = source_file.read()
    import_result = read_imported_map_text(text)
    source_document = ImportedVMFSourceDocument(
        path=source_path,
        text=text,
        encoding="utf-8",
        line_start_offsets=_line_start_offsets(text),
    )
    return ImportedMapFileDocument(
        source_document=source_document,
        imported_scene=import_result.scene,
        diagnostics=import_result.diagnostics,
    )


def read_imported_map_file(path: str | Path) -> ImportResult:
    """Compatibility wrapper preserving the existing file-reader result."""

    document = read_imported_map_file_document(path)
    return ImportResult(
        scene=document.imported_scene,
        diagnostics=document.diagnostics,
    )


__all__ = [
    "VMF_IMPORT_MULTIPLE_WORLDS",
    "VMF_IMPORT_UNSUPPORTED_NESTED_SECTION",
    "VMF_IMPORT_UNSUPPORTED_SECTION",
    "VMF_IMPORT_WORLD_MISSING",
    "read_imported_map_file_document",
    "read_imported_map_file",
    "read_imported_map",
    "read_imported_map_text",
]
