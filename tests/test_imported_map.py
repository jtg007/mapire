"""PHA-B1 tests for the minimal immutable imported VMF scene model."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from core.imported_map import (
    ImportSeverity,
    ImportedMapScene,
    SourceRef,
)
from source.vmf_import import (
    VMF_IMPORT_MULTIPLE_WORLDS,
    VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
    VMF_IMPORT_UNSUPPORTED_SECTION,
    VMF_IMPORT_WORLD_MISSING,
    read_imported_map,
    read_imported_map_text,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "vmf"


def _fixture(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


def _read_fixture(name: str):
    return read_imported_map_text(_fixture(name))


def test_world_direct_properties_and_world_solids_preserve_order() -> None:
    result = _read_fixture("import_world_only.vmf")

    assert result.scene is not None
    world = result.scene.world
    assert world.world_id == "1"
    assert [(property_.key, property_.value) for property_ in world.properties] == [
        ("id", "1"),
        ("world_note", "kept"),
        ("world_note", "kept_again"),
    ]
    assert [solid.solid_id for solid in world.solids] == ["10"]
    assert [side.side_id for side in world.solids[0].sides] == ["100", "101"]


def test_top_level_entities_preserve_order_and_duplicate_properties() -> None:
    result = _read_fixture("import_point_entities.vmf")

    assert result.scene is not None
    assert [entity.entity_id for entity in result.scene.entities] == ["100", "101"]
    assert [
        (property_.key, property_.value)
        for property_ in result.scene.entities[0].properties
        if property_.key == "targetname"
    ] == [("targetname", "first"), ("targetname", "first_duplicate")]
    assert (
        result.scene.entities[0].properties[-1].key,
        result.scene.entities[0].properties[-1].value,
    ) == ("unknown_entity_property", "preserve_me")


def test_brush_entity_solids_and_side_raw_strings_are_structural_only() -> None:
    result = _read_fixture("import_brush_entity.vmf")

    assert result.scene is not None
    entity = result.scene.entities[0]
    assert entity.solids[0].solid_id == "20"
    assert len(entity.solids[0].sides) == 2
    side_properties = entity.solids[0].sides[1].properties
    assert [(property_.key, property_.value) for property_ in side_properties] == [
        ("id", "202"),
        ("uaxis", "[1 0 0 0] 0.25"),
        ("vaxis", "[0 1 0 0] 0.25"),
        ("rotation", "90"),
        ("lightmapscale", "16"),
        ("smoothing_groups", "0"),
    ]


def test_solids_and_sides_are_not_restricted_to_six_and_duplicate_ids_survive() -> None:
    result = _read_fixture("import_duplicate_ids.vmf")

    assert result.scene is not None
    solids = result.scene.world.solids
    assert [solid.solid_id for solid in solids] == ["12", "12"]
    assert [solid.source_ref.occurrence for solid in solids] == [0, 1]
    assert [solid.sides[0].side_id for solid in solids] == ["30", "30"]
    assert [solid.sides[0].source_ref.occurrence for solid in solids] == [0, 0]

    many_sides = read_imported_map_text(
        'world { "id" "1" solid { "id" "2" '
        'side { "id" "1" } side { "id" "2" } side { "id" "3" } '
        'side { "id" "4" } side { "id" "5" } side { "id" "6" } '
        'side { "id" "7" } } }'
    )
    assert many_sides.scene is not None
    assert len(many_sides.scene.world.solids[0].sides) == 7


def test_missing_ids_remain_none_and_have_deterministic_occurrences() -> None:
    first = _read_fixture("import_missing_ids.vmf")
    second = _read_fixture("import_missing_ids.vmf")

    assert first == second
    assert first.scene is not None
    entity = first.scene.entities[0]
    assert entity.entity_id is None
    assert entity.source_ref.object_id is None
    assert entity.source_ref.occurrence == 0
    assert entity.solids[0].solid_id is None
    assert entity.solids[0].source_ref.occurrence == 0
    assert entity.solids[0].sides[0].side_id is None
    assert entity.solids[0].sides[0].source_ref.occurrence == 0


def test_source_spans_survive_raw_to_typed_conversion() -> None:
    result = _read_fixture("import_world_only.vmf")

    assert result.scene is not None
    world = result.scene.world
    solid = world.solids[0]
    side = solid.sides[0]
    assert world.source_ref.line_start == 1
    assert world.source_ref.column_start == 1
    assert world.source_ref.line_end == 21
    assert solid.source_ref.line_start == 6
    assert solid.source_ref.column_start == 5
    assert side.source_ref.line_start == 10
    assert side.source_ref.column_start == 9
    assert side.properties[1].source_ref.line_start == 13
    assert side.properties[1].source_ref.column_start == 13
    assert side.properties[1].source_ref.line_end == 13
    assert side.properties[1].source_ref.column_end == 46


def test_unsupported_top_level_and_nested_sections_are_reported_with_provenance() -> None:
    result = _read_fixture("import_unsupported_blocks.vmf")

    assert result.scene is not None
    names = [section.name for section in result.scene.unsupported_sections]
    assert names == [
        "versioninfo",
        "cameras",
        "editor",
        "unknown_solid_block",
        "unknown_side_block",
        "unknown_world_block",
        "unknown_entity_block",
    ]
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_IMPORT_UNSUPPORTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
        VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
    ]
    assert result.diagnostics[0].severity is ImportSeverity.INFO
    assert result.diagnostics[2].severity is ImportSeverity.WARNING
    assert result.scene.world.solids[0].sides[0].properties[0].value == "100"
    displacement_refs = result.scene.world.solids[0].sides[0].displacement_refs
    assert len(displacement_refs) == 1
    assert displacement_refs[0].section_name == "dispinfo"
    assert displacement_refs[0].line_start == 26
    assert all(section.name != "dispinfo" for section in result.scene.unsupported_sections)
    assert all(section.name != "power" for section in result.scene.unsupported_sections)
    assert result.scene.unsupported_sections[4].source_ref.line_start == 30


def test_missing_world_returns_exact_stable_diagnostic() -> None:
    result = _read_fixture("import_missing_world.vmf")

    assert result.scene is None
    assert len(result.diagnostics) == 1
    diagnostic = result.diagnostics[0]
    assert diagnostic.code == VMF_IMPORT_WORLD_MISSING
    assert diagnostic.severity is ImportSeverity.ERROR
    assert diagnostic.message == "VMF document has no top-level world section"
    assert diagnostic.source_ref.section_name == "document"
    assert diagnostic.source_ref.line_start == 1
    assert diagnostic.source_ref.column_start == 1


def test_multiple_worlds_returns_exact_stable_diagnostic_without_choosing_one() -> None:
    result = _read_fixture("import_multiple_worlds.vmf")

    assert result.scene is None
    assert len(result.diagnostics) == 1
    diagnostic = result.diagnostics[0]
    assert diagnostic.code == VMF_IMPORT_MULTIPLE_WORLDS
    assert diagnostic.severity is ImportSeverity.ERROR
    assert diagnostic.message == "VMF document has more than one top-level world section"
    assert diagnostic.source_ref.section_name == "world"
    assert diagnostic.source_ref.line_start == 5


def test_reading_does_not_mutate_raw_document_and_repeated_read_is_equal() -> None:
    from source.vmf_import import parse_vmf_text

    raw_text = _fixture("import_unsupported_blocks.vmf")
    raw_document = parse_vmf_text(raw_text)
    before = raw_document

    first = read_imported_map(raw_document)
    second = read_imported_map(raw_document)

    assert raw_document == before
    assert first == second


def test_imported_model_is_immutable_and_core_has_no_parser_dependency() -> None:
    source_ref = SourceRef("test", None, None, None, None, 0, 1, 1, 1, 1)
    with pytest.raises(FrozenInstanceError):
        source_ref.section_name = "changed"  # type: ignore[misc]

    assert ImportedMapScene.__module__ == "core.imported_map.model"
