"""Interpret VMF side plane properties into neutral geometry values."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from core.imported_map import (
    DegeneratePlaneError,
    GeometryDiagnostic,
    ImportSeverity,
    ImportedSide,
    Plane3D,
    Point3D,
    SourceRef,
)


VMF_GEOMETRY_PLANE_MISSING = "VMF_GEOMETRY_PLANE_MISSING"
VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES = "VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES"
VMF_GEOMETRY_PLANE_SYNTAX_INVALID = "VMF_GEOMETRY_PLANE_SYNTAX_INVALID"
VMF_GEOMETRY_PLANE_NUMBER_INVALID = "VMF_GEOMETRY_PLANE_NUMBER_INVALID"
VMF_GEOMETRY_PLANE_NONFINITE = "VMF_GEOMETRY_PLANE_NONFINITE"
VMF_GEOMETRY_PLANE_DEGENERATE = "VMF_GEOMETRY_PLANE_DEGENERATE"


_PLANE_GROUPS_RE = re.compile(
    r"\A\s*(\([^()]*\))\s+(\([^()]*\))\s+(\([^()]*\))\s*\Z",
    re.DOTALL,
)
_NUMBER_LITERAL_RE = re.compile(
    r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?\Z"
)


@dataclass(frozen=True)
class PlaneParseResult:
    """The parsed plane, or deterministic diagnostics when parsing failed."""

    plane: Plane3D | None
    diagnostics: tuple[GeometryDiagnostic, ...]


def _error(
    code: str,
    message: str,
    source_ref: SourceRef | None,
    *,
    related_source_refs: tuple[SourceRef, ...] = (),
) -> PlaneParseResult:
    return PlaneParseResult(
        plane=None,
        diagnostics=(
            GeometryDiagnostic(
                code=code,
                severity=ImportSeverity.ERROR,
                message=message,
                source_ref=source_ref,
                related_source_refs=related_source_refs,
            ),
        ),
    )


def _parse_point(group: str) -> tuple[Point3D | None, PlaneParseResult | None]:
    coordinates = group[1:-1].split()
    if len(coordinates) != 3:
        return None, _error(
            VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
            "VMF plane points must contain exactly three coordinates",
            None,
        )

    parsed: list[float] = []
    for coordinate in coordinates:
        if not _NUMBER_LITERAL_RE.fullmatch(coordinate):
            try:
                number = float(coordinate)
            except (TypeError, ValueError):
                return None, _error(
                    VMF_GEOMETRY_PLANE_NUMBER_INVALID,
                    "VMF plane coordinate is not numeric",
                    None,
                )
            if not math.isfinite(number):
                return None, _error(
                    VMF_GEOMETRY_PLANE_NONFINITE,
                    "VMF plane coordinates must be finite",
                    None,
                )
            return None, _error(
                VMF_GEOMETRY_PLANE_NUMBER_INVALID,
                "VMF plane coordinate is not numeric",
                None,
            )

        number = float(coordinate)
        if not math.isfinite(number):
            return None, _error(
                VMF_GEOMETRY_PLANE_NONFINITE,
                "VMF plane coordinates must be finite",
                None,
            )
        parsed.append(number)

    return Point3D(*parsed), None


def parse_plane_value(
    value: str,
    *,
    source_ref: SourceRef | None = None,
) -> PlaneParseResult:
    """Parse three strict VMF ``(x y z)`` point groups into a plane.

    Whitespace around the complete value, between point groups, and between
    coordinates is accepted.  The input is not modified or normalized.
    """

    if not isinstance(value, str):
        return _error(
            VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
            "VMF plane value must be a string",
            source_ref,
        )

    match = _PLANE_GROUPS_RE.fullmatch(value)
    if match is None:
        return _error(
            VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
            "VMF plane value must contain exactly three parenthesized points",
            source_ref,
        )

    points: list[Point3D] = []
    for group in match.groups():
        point, error = _parse_point(group)
        if error is not None:
            return PlaneParseResult(
                plane=None,
                diagnostics=tuple(
                    GeometryDiagnostic(
                        code=diagnostic.code,
                        severity=diagnostic.severity,
                        message=diagnostic.message,
                        source_ref=source_ref,
                        related_source_refs=diagnostic.related_source_refs,
                    )
                    for diagnostic in error.diagnostics
                ),
            )
        assert point is not None
        points.append(point)

    try:
        plane = Plane3D.from_points(*points)
    except DegeneratePlaneError:
        return _error(
            VMF_GEOMETRY_PLANE_DEGENERATE,
            "VMF plane points are degenerate and do not define a plane",
            source_ref,
        )

    if not (
        math.isfinite(plane.normal.x)
        and math.isfinite(plane.normal.y)
        and math.isfinite(plane.normal.z)
        and math.isfinite(plane.distance)
    ):
        return _error(
            VMF_GEOMETRY_PLANE_NONFINITE,
            "VMF plane result must be finite",
            source_ref,
        )
    return PlaneParseResult(plane=plane, diagnostics=())


def parse_imported_side_plane(side: ImportedSide) -> PlaneParseResult:
    """Read the direct ``plane`` property of one imported side.

    The structural side and its raw properties remain untouched.  A duplicate
    property is rejected rather than selecting one occurrence.
    """

    plane_properties = tuple(
        property_ for property_ in side.properties if property_.key == "plane"
    )
    if not plane_properties:
        return _error(
            VMF_GEOMETRY_PLANE_MISSING,
            'Imported side has no direct "plane" property',
            side.source_ref,
        )
    if len(plane_properties) > 1:
        return _error(
            VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
            'Imported side has multiple direct "plane" properties',
            side.source_ref,
            related_source_refs=tuple(property_.source_ref for property_ in plane_properties),
        )

    return parse_plane_value(
        plane_properties[0].value,
        source_ref=plane_properties[0].source_ref,
    )


def parse_side_plane(side: ImportedSide) -> PlaneParseResult:
    """Alias for :func:`parse_imported_side_plane` with a concise name."""

    return parse_imported_side_plane(side)


__all__ = [
    "GeometryDiagnostic",
    "PlaneParseResult",
    "VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES",
    "VMF_GEOMETRY_PLANE_DEGENERATE",
    "VMF_GEOMETRY_PLANE_MISSING",
    "VMF_GEOMETRY_PLANE_NONFINITE",
    "VMF_GEOMETRY_PLANE_NUMBER_INVALID",
    "VMF_GEOMETRY_PLANE_SYNTAX_INVALID",
    "parse_imported_side_plane",
    "parse_plane_value",
    "parse_side_plane",
]
