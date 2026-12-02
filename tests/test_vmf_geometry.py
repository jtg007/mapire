"""PHA-C1 tests for imported VMF brush-plane interpretation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from core.imported_map import (
    ImportedProperty,
    ImportedSide,
    ImportSeverity,
    Plane3D,
    Point3D,
    SourceRef,
    Vector3D,
)
from source.vmf_import import (
    VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
    VMF_GEOMETRY_PLANE_DEGENERATE,
    VMF_GEOMETRY_PLANE_MISSING,
    VMF_GEOMETRY_PLANE_NONFINITE,
    VMF_GEOMETRY_PLANE_NUMBER_INVALID,
    VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    parse_imported_side_plane,
    parse_plane_value,
    read_imported_map_text,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "vmf"


def _source_ref(
    *,
    section_name: str = "side",
    object_id: str | None = "side-7",
    entity_id: str | None = "entity-2",
    solid_id: str | None = "solid-3",
    side_id: str | None = "side-7",
    occurrence: int = 4,
    line_start: int = 10,
    column_start: int = 8,
    line_end: int = 10,
    column_end: int = 46,
) -> SourceRef:
    return SourceRef(
        section_name,
        object_id,
        entity_id,
        solid_id,
        side_id,
        occurrence,
        line_start,
        column_start,
        line_end,
        column_end,
    )


def _side(*values: str, source_ref: SourceRef | None = None) -> ImportedSide:
    side_ref = source_ref or _source_ref()
    properties = tuple(
        ImportedProperty(
            key="plane",
            value=value,
            source_ref=SourceRef(
                "side",
                side_ref.object_id,
                side_ref.entity_id,
                side_ref.solid_id,
                side_ref.side_id,
                side_ref.occurrence,
                side_ref.line_start + index,
                side_ref.column_start,
                side_ref.line_end + index,
                side_ref.column_end,
            ),
        )
        for index, value in enumerate(values)
    )
    return ImportedSide(
        side_id=side_ref.side_id,
        properties=properties,
        source_ref=side_ref,
    )


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def test_valid_integer_plane_has_expected_points_normal_and_distance() -> None:
    result = parse_plane_value("(0 0 0) (128 0 0) (128 128 0)")

    assert result.diagnostics == ()
    assert result.plane == Plane3D(
        Point3D(0.0, 0.0, 0.0),
        Point3D(128.0, 0.0, 0.0),
        Point3D(128.0, 128.0, 0.0),
        Vector3D(0.0, 0.0, 1.0),
        0.0,
    )


def test_negative_and_decimal_coordinates_are_supported() -> None:
    result = parse_plane_value("(-1.25 -2 3.5) (4.75 -2 3.5) (4.75 6.5 3.5)")

    assert result.diagnostics == ()
    assert result.plane is not None
    assert result.plane.point_a == Point3D(-1.25, -2.0, 3.5)
    assert result.plane.normal == Vector3D(0.0, 0.0, 1.0)
    assert result.plane.distance == pytest.approx(3.5)


def test_surrounding_and_internal_whitespace_is_supported() -> None:
    result = parse_plane_value(
        " \t( 0   0\n0 )\t(128\t0 0)  (128  128\t0) \n"
    )

    assert result.diagnostics == ()
    assert result.plane is not None
    assert result.plane.normal == Vector3D(0.0, 0.0, 1.0)


def test_source_point_order_is_preserved_and_controls_orientation() -> None:
    forward = parse_plane_value("(10 20 30) (11 20 30) (11 21 30)").plane
    reverse = parse_plane_value("(10 20 30) (11 21 30) (11 20 30)").plane

    assert forward is not None
    assert reverse is not None
    assert forward.point_a == Point3D(10.0, 20.0, 30.0)
    assert forward.point_b == Point3D(11.0, 20.0, 30.0)
    assert forward.point_c == Point3D(11.0, 21.0, 30.0)
    assert forward.normal == Vector3D(0.0, 0.0, 1.0)
    assert reverse.normal == Vector3D(0.0, 0.0, -1.0)
    assert forward.distance == pytest.approx(30.0)
    assert reverse.distance == pytest.approx(-30.0)


def test_repeated_parsing_is_equal_and_does_not_change_input() -> None:
    value = "(0 0 0) (128 0 0) (128 128 0)"
    before = value

    first = parse_plane_value(value)
    second = parse_plane_value(value)

    assert value == before
    assert first == second


@pytest.mark.parametrize(
    ("value", "code"),
    (
        ("0 0 0) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_SYNTAX_INVALID),
        ("(0 0 0) (1 0 0) (0 1 0", VMF_GEOMETRY_PLANE_SYNTAX_INVALID),
        ("(0 0) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_SYNTAX_INVALID),
        ("(0 0 0 1) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_SYNTAX_INVALID),
        (
            "(0 0 0) (1 0 0) (0 1 0) trailing",
            VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
        ),
        (
            "embedded (0 0 0) (1 0 0) (0 1 0)",
            VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
        ),
        ("(0 0 nope) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_NUMBER_INVALID),
        ("(0 0 nan) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_NONFINITE),
        ("(0 0 +inf) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_NONFINITE),
        ("(0 0 -inf) (1 0 0) (0 1 0)", VMF_GEOMETRY_PLANE_NONFINITE),
    ),
)
def test_malformed_plane_values_have_exact_diagnostics(value: str, code: str) -> None:
    result = parse_plane_value(value)

    assert result.plane is None
    assert _codes(result) == (code,)
    assert result.diagnostics[0].severity is ImportSeverity.ERROR


@pytest.mark.parametrize(
    "value",
    (
        "(0 0 0) (0 0 0) (0 1 0)",
        "(0 0 0) (1 0 0) (0 0 0)",
        "(0 0 0) (0 0 0) (0 0 0)",
        "(0 0 0) (1 0 0) (2 0 0)",
    ),
)
def test_repeated_or_collinear_points_are_degenerate(value: str) -> None:
    result = parse_plane_value(value)

    assert result.plane is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_DEGENERATE,)


def test_parse_diagnostic_retains_the_supplied_source_ref() -> None:
    source_ref = _source_ref(occurrence=9, line_start=22, line_end=22)

    result = parse_plane_value("(0 0 invalid) (1 0 0) (0 1 0)", source_ref=source_ref)

    assert result.diagnostics[0].source_ref == source_ref
    assert result.diagnostics[0].source_ref.entity_id == "entity-2"
    assert result.diagnostics[0].source_ref.solid_id == "solid-3"
    assert result.diagnostics[0].source_ref.side_id == "side-7"
    assert result.diagnostics[0].source_ref.occurrence == 9
    assert result.diagnostics[0].source_ref.line_start == 22
    assert result.diagnostics[0].source_ref.column_start == 8


def test_imported_side_helper_parses_existing_fixture_side() -> None:
    text = (FIXTURE_DIR / "import_brush_entity.vmf").read_text(encoding="utf-8")
    imported = read_imported_map_text(text)
    assert imported.scene is not None
    side = imported.scene.entities[0].solids[0].sides[0]

    result = parse_imported_side_plane(side)

    assert result.diagnostics == ()
    assert result.plane is not None
    assert result.plane.normal == Vector3D(0.0, 0.0, 1.0)
    assert result.plane.distance == pytest.approx(0.0)


def test_imported_side_without_plane_reports_missing() -> None:
    source_ref = _source_ref()

    result = parse_imported_side_plane(
        ImportedSide(side_id="side-7", properties=(), source_ref=source_ref)
    )

    assert _codes(result) == (VMF_GEOMETRY_PLANE_MISSING,)
    assert result.diagnostics[0].source_ref == source_ref


def test_imported_side_with_duplicate_planes_is_rejected_with_both_refs() -> None:
    source_ref = _source_ref()
    side = _side(
        "(0 0 0) (1 0 0) (0 1 0)",
        "(0 0 1) (1 0 1) (0 1 1)",
        source_ref=source_ref,
    )

    result = parse_imported_side_plane(side)

    assert _codes(result) == (VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,)
    assert result.diagnostics[0].source_ref == source_ref
    assert result.diagnostics[0].related_source_refs == tuple(
        property_.source_ref for property_ in side.properties
    )


def test_raw_side_properties_remain_unchanged_after_parsing() -> None:
    side = _side("(0 0 0) (1 0 0) (0 1 0)")
    before = side

    result = parse_imported_side_plane(side)

    assert result.plane is not None
    assert side == before
    assert side.properties[0].key == "plane"
    assert side.properties[0].value == "(0 0 0) (1 0 0) (0 1 0)"


def test_imported_geometry_objects_are_immutable() -> None:
    point = Point3D(1.0, 2.0, 3.0)
    plane = parse_plane_value("(0 0 0) (1 0 0) (0 1 0)").plane
    assert plane is not None

    with pytest.raises(FrozenInstanceError):
        point.x = 9.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        plane.distance = 9.0  # type: ignore[misc]
