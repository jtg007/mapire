"""Aggregate parsed VMF side planes for one imported solid."""

from __future__ import annotations

from dataclasses import dataclass

from core.imported_map import (
    ImportedSolid,
    ImportedSolidPlane,
    ImportSeverity,
    SolidPlaneSet,
)

from .geometry_reader import GeometryDiagnostic, parse_imported_side_plane


VMF_GEOMETRY_SOLID_HAS_NO_SIDES = "VMF_GEOMETRY_SOLID_HAS_NO_SIDES"


@dataclass(frozen=True)
class SolidPlaneParseResult:
    """A complete ordered solid plane set, or all diagnostics for its sides."""

    plane_set: SolidPlaneSet | None
    diagnostics: tuple[GeometryDiagnostic, ...]


def parse_imported_solid_planes(solid: ImportedSolid) -> SolidPlaneParseResult:
    """Parse every side plane in source order without mutating ``solid``.

    The result is all-or-nothing: any side diagnostic prevents a complete
    ``SolidPlaneSet``.  Remaining sides are still inspected so diagnostics are
    complete and deterministic.
    """

    if not solid.sides:
        return SolidPlaneParseResult(
            plane_set=None,
            diagnostics=(
                GeometryDiagnostic(
                    code=VMF_GEOMETRY_SOLID_HAS_NO_SIDES,
                    severity=ImportSeverity.ERROR,
                    message="Imported solid has no sides",
                    source_ref=solid.source_ref,
                ),
            ),
        )

    parsed_planes: list[ImportedSolidPlane] = []
    diagnostics: list[GeometryDiagnostic] = []
    for side in solid.sides:
        side_result = parse_imported_side_plane(side)
        diagnostics.extend(side_result.diagnostics)
        if side_result.plane is not None:
            parsed_planes.append(
                ImportedSolidPlane(
                    side=side,
                    plane=side_result.plane,
                    source_ref=side.source_ref,
                )
            )

    if diagnostics:
        return SolidPlaneParseResult(plane_set=None, diagnostics=tuple(diagnostics))

    return SolidPlaneParseResult(
        plane_set=SolidPlaneSet(
            solid_ref=solid.source_ref,
            planes=tuple(parsed_planes),
        ),
        diagnostics=(),
    )


__all__ = [
    "SolidPlaneParseResult",
    "VMF_GEOMETRY_SOLID_HAS_NO_SIDES",
    "parse_imported_solid_planes",
]
