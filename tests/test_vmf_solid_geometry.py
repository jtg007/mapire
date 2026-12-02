"""PHA-C2 tests for ordered imported solid plane sets."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from core.imported_map import (
    ImportedProperty,
    ImportedSide,
    ImportedSolid,
    ImportedSolidPlane,
    ImportSeverity,
    SourceRef,
    SolidPlaneSet,
)
from source.vmf_import import (
    VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
    VMF_GEOMETRY_PLANE_DEGENERATE,
    VMF_GEOMETRY_PLANE_MISSING,
    VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    VMF_GEOMETRY_SOLID_HAS_NO_SIDES,
    parse_imported_side_plane,
    parse_imported_solid_planes,
)


VALID_PLANE = "(0 0 0) (128 0 0) (128 128 0)"
MALFORMED_PLANE = "(0 0 0) (128 0) (128 128 0)"
DEGENERATE_PLANE = "(0 0 0) (1 0 0) (2 0 0)"


def _ref(
    *,
    section_name: str,
    object_id: str | None,
    entity_id: str | None = "entity-1",
    solid_id: str | None = "solid-1",
    side_id: str | None = None,
    occurrence: int = 0,
    line: int = 1,
) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=side_id,
        occurrence=occurrence,
        line_start=line,
        column_start=1,
        line_end=line,
        column_end=30,
    )


def _solid(
    *side_values: str | tuple[str, ...] | None,
    solid_id: str | None = "solid-1",
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    entity_id: str | None = "entity-1",
) -> ImportedSolid:
    solid_ref = _ref(
        section_name="solid",
        object_id=solid_id,
        entity_id=entity_id,
        solid_id=solid_id,
        occurrence=5,
        line=2,
    )
    side_ids = side_ids or tuple(f"side-{index}" for index in range(len(side_values)))
    side_occurrences = side_occurrences or tuple(0 for _ in side_values)
    sides: list[ImportedSide] = []
    for index, value in enumerate(side_values):
        side_id = side_ids[index]
        occurrence = side_occurrences[index]
        side_ref = _ref(
            section_name="side",
            object_id=side_id,
            entity_id=entity_id,
            solid_id=solid_id,
            side_id=side_id,
            occurrence=occurrence,
            line=10 + index,
        )
        if value is None:
            properties: tuple[ImportedProperty, ...] = ()
        else:
            values = (value,) if isinstance(value, str) else value
            properties = tuple(
                ImportedProperty(
                    key="plane",
                    value=plane_value,
                    source_ref=_ref(
                        section_name="side",
                        object_id=side_id,
                        entity_id=entity_id,
                        solid_id=solid_id,
                        side_id=side_id,
                        occurrence=occurrence,
                        line=20 + index + property_index,
                    ),
                )
                for property_index, plane_value in enumerate(values)
            )
        sides.append(
            ImportedSide(side_id=side_id, properties=properties, source_ref=side_ref)
        )
    return ImportedSolid(
        solid_id=solid_id,
        properties=(),
        sides=tuple(sides),
        source_ref=solid_ref,
    )


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def test_valid_six_side_solid_returns_one_plane_per_side() -> None:
    solid = _solid(VALID_PLANE, VALID_PLANE, VALID_PLANE, VALID_PLANE, VALID_PLANE, VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.diagnostics == ()
    assert result.plane_set is not None
    assert len(result.plane_set.planes) == 6
    assert [entry.side.side_id for entry in result.plane_set.planes] == [
        "side-0",
        "side-1",
        "side-2",
        "side-3",
        "side-4",
        "side-5",
    ]


@pytest.mark.parametrize("side_count", (4, 5, 7))
def test_valid_solid_is_not_restricted_to_six_sides(side_count: int) -> None:
    solid = _solid(*(VALID_PLANE for _ in range(side_count)))

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is not None
    assert len(result.plane_set.planes) == side_count


def test_side_and_plane_order_match_the_imported_solid() -> None:
    solid = _solid(
        "(0 0 0) (1 0 0) (1 1 0)",
        "(0 0 1) (1 0 1) (1 1 1)",
        "(0 0 2) (1 0 2) (1 1 2)",
    )

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is not None
    assert [entry.side for entry in result.plane_set.planes] == list(solid.sides)
    assert [entry.plane.point_a.z for entry in result.plane_set.planes] == [0.0, 1.0, 2.0]


def test_solid_and_every_side_source_ref_are_preserved() -> None:
    solid = _solid(VALID_PLANE, VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is not None
    assert result.plane_set.solid_ref is solid.source_ref
    assert [entry.source_ref for entry in result.plane_set.planes] == [
        side.source_ref for side in solid.sides
    ]


def test_missing_solid_and_side_ids_remain_none() -> None:
    solid = _solid(
        VALID_PLANE,
        solid_id=None,
        side_ids=(None,),
        entity_id=None,
    )

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is not None
    assert solid.solid_id is None
    assert solid.source_ref.object_id is None
    assert result.plane_set.solid_ref.solid_id is None
    assert solid.sides[0].side_id is None
    assert result.plane_set.planes[0].source_ref.object_id is None
    assert result.plane_set.planes[0].source_ref.entity_id is None


def test_duplicate_side_ids_remain_distinguishable_by_occurrence() -> None:
    solid = _solid(
        VALID_PLANE,
        VALID_PLANE,
        side_ids=("same-side", "same-side"),
        side_occurrences=(0, 1),
    )

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is not None
    assert [entry.source_ref.object_id for entry in result.plane_set.planes] == [
        "same-side",
        "same-side",
    ]
    assert [entry.source_ref.occurrence for entry in result.plane_set.planes] == [0, 1]


def test_solid_with_zero_sides_has_stable_solid_diagnostic() -> None:
    solid = _solid()

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (VMF_GEOMETRY_SOLID_HAS_NO_SIDES,)
    assert result.diagnostics[0].severity is ImportSeverity.ERROR
    assert result.diagnostics[0].source_ref == solid.source_ref


def test_one_missing_plane_prevents_complete_set_and_keeps_side_provenance() -> None:
    solid = _solid(VALID_PLANE, None, VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_MISSING,)
    assert result.diagnostics[0].source_ref == solid.sides[1].source_ref


def test_multiple_missing_planes_are_all_aggregated_in_side_order() -> None:
    solid = _solid(None, VALID_PLANE, None, None)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (
        VMF_GEOMETRY_PLANE_MISSING,
        VMF_GEOMETRY_PLANE_MISSING,
        VMF_GEOMETRY_PLANE_MISSING,
    )
    assert [diagnostic.source_ref for diagnostic in result.diagnostics] == [
        solid.sides[0].source_ref,
        solid.sides[2].source_ref,
        solid.sides[3].source_ref,
    ]


def test_duplicate_plane_property_is_rejected_without_choosing_one() -> None:
    solid = _solid(VALID_PLANE, (VALID_PLANE, VALID_PLANE), VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,)
    assert result.diagnostics[0].source_ref == solid.sides[1].source_ref


def test_malformed_plane_does_not_stop_later_sides() -> None:
    solid = _solid(VALID_PLANE, MALFORMED_PLANE, VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_SYNTAX_INVALID,)
    assert result.diagnostics[0].source_ref == solid.sides[1].properties[0].source_ref


def test_multiple_malformed_planes_are_aggregated_in_side_order() -> None:
    solid = _solid(MALFORMED_PLANE, VALID_PLANE, MALFORMED_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (
        VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
        VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    )
    assert [diagnostic.source_ref for diagnostic in result.diagnostics] == [
        solid.sides[0].properties[0].source_ref,
        solid.sides[2].properties[0].source_ref,
    ]


def test_degenerate_plane_does_not_stop_later_sides() -> None:
    solid = _solid(VALID_PLANE, DEGENERATE_PLANE, VALID_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_DEGENERATE,)
    assert result.diagnostics[0].source_ref == solid.sides[1].properties[0].source_ref


def test_all_side_diagnostics_are_aggregated_in_parser_order() -> None:
    solid = _solid(None, (VALID_PLANE, VALID_PLANE), DEGENERATE_PLANE, MALFORMED_PLANE)

    result = parse_imported_solid_planes(solid)

    assert result.plane_set is None
    assert _codes(result) == (
        VMF_GEOMETRY_PLANE_MISSING,
        VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
        VMF_GEOMETRY_PLANE_DEGENERATE,
        VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    )


def test_repeated_parsing_is_equal_and_original_solid_is_unchanged() -> None:
    solid = _solid(VALID_PLANE, None, DEGENERATE_PLANE)
    before = solid

    first = parse_imported_solid_planes(solid)
    second = parse_imported_solid_planes(solid)

    assert first == second
    assert solid == before
    assert solid.sides[0].properties[0].value == VALID_PLANE
    assert solid.sides[1].properties == ()


def test_existing_side_plane_parser_behavior_is_used_unchanged() -> None:
    solid = _solid(VALID_PLANE, None)

    side_result = parse_imported_side_plane(solid.sides[1])
    solid_result = parse_imported_solid_planes(solid)

    assert solid_result.diagnostics == side_result.diagnostics
    assert solid_result.diagnostics[0].code == VMF_GEOMETRY_PLANE_MISSING


def test_result_models_and_imported_objects_are_immutable() -> None:
    solid = _solid(VALID_PLANE)
    result = parse_imported_solid_planes(solid)
    assert result.plane_set is not None

    with pytest.raises(FrozenInstanceError):
        result.plane_set.solid_ref = solid.source_ref  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.plane_set.planes[0].side = solid.sides[0]  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        solid.sides[0].properties = ()  # type: ignore[misc]

    assert isinstance(result.plane_set, SolidPlaneSet)
    assert isinstance(result.plane_set.planes[0], ImportedSolidPlane)
