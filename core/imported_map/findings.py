"""User-facing findings derived from imported-map geometry analysis.

PHA-C6A deliberately consumes the immutable C5B result only.  It does not
parse VMF data, call an analysis stage, or recompute any geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic
from .map_analysis import (
    ImportedMapGeometryAnalysisResult,
    ImportedMapSolidGeometryAnalysisEntry,
    ImportedSolidOwnerKind,
    validate_imported_map_geometry_analysis_coverage,
)
from .model import SourceRef


IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED = (
    "IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED"
)


class ImportedMapGeometryFindingSeverity(str, Enum):
    """Stable severity for one user-facing imported-geometry finding."""

    ERROR = "error"
    WARNING = "warning"


class ImportedMapGeometryFindingScope(str, Enum):
    """Stable scope for one user-facing imported-geometry finding."""

    MAP = "map"
    SOLID = "solid"


@dataclass(frozen=True)
class ImportedMapGeometryFinding:
    """One user-facing interpretation of a retained analysis outcome."""

    finding_index: int
    code: str
    severity: ImportedMapGeometryFindingSeverity
    scope: ImportedMapGeometryFindingScope
    title: str
    explanation: str
    suggested_action: str | None
    solid_entry: ImportedMapSolidGeometryAnalysisEntry | None
    diagnostic: GeometryDiagnostic | None


@dataclass(frozen=True)
class ImportedMapGeometryFindings:
    """Immutable ordered findings derived from one C5B map result."""

    source_map_analysis: ImportedMapGeometryAnalysisResult
    findings: tuple[ImportedMapGeometryFinding, ...]
    solid_findings: tuple[ImportedMapGeometryFinding, ...]
    map_findings: tuple[ImportedMapGeometryFinding, ...]
    finding_count: int
    solid_finding_count: int
    map_finding_count: int
    error_count: int
    warning_count: int
    affected_solid_count: int
    has_errors: bool
    has_warnings: bool


def _source_ref_span_contains(outer: SourceRef, inner: SourceRef) -> bool:
    """Return whether one retained one-based half-open span contains another."""

    try:
        return (
            (outer.line_start, outer.column_start)
            <= (inner.line_start, inner.column_start)
            and (inner.line_end, inner.column_end)
            <= (outer.line_end, outer.column_end)
            and (
                (outer.line_start, outer.column_start)
                != (inner.line_start, inner.column_start)
                or (outer.line_end, outer.column_end)
                != (inner.line_end, inner.column_end)
            )
        )
    except TypeError:
        return False


def resolve_imported_map_geometry_finding_source_ref(
    finding: ImportedMapGeometryFinding,
) -> SourceRef | None:
    """Resolve the most specific retained source provenance for one finding.

    Solid diagnostics retain the primary reference and, for diagnostics such
    as duplicate properties, more specific related references.  A contained
    related span is preferred to the diagnostic's broader primary span.  If a
    diagnostic has no source span, its related span or the retained solid span
    is used.  Map-level findings intentionally never select an arbitrary
    source location.
    """

    if finding.scope is ImportedMapGeometryFindingScope.MAP:
        return None
    diagnostic = finding.diagnostic
    if diagnostic is not None:
        primary = diagnostic.source_ref
        related = tuple(
            reference
            for reference in diagnostic.related_source_refs
            if isinstance(reference, SourceRef)
        )
        if isinstance(primary, SourceRef):
            for reference in related:
                if _source_ref_span_contains(primary, reference):
                    return reference
            return primary
        if related:
            return related[0]
    entry = finding.solid_entry
    if entry is None:
        return None
    solid_ref = entry.imported_solid.source_ref
    return solid_ref if isinstance(solid_ref, SourceRef) else None


# This is a tuple rather than a mutable registry.  The source-layer plane
# parser owns six of these codes, so their stable spellings are repeated here
# instead of importing Source into Core.
_KNOWN_DIAGNOSTIC_FINDING_TEXT: tuple[tuple[str, str, str, str], ...] = (
    (
        "VMF_GEOMETRY_PLANE_MISSING",
        "Invalid brush plane",
        "The affected brush side has no plane definition, so its geometry cannot be reconstructed.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES",
        "Invalid brush plane",
        "The affected brush side contains multiple plane definitions, so the source is ambiguous.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_PLANE_SYNTAX_INVALID",
        "Invalid brush plane",
        "The affected brush side plane could not be read as three parenthesized points.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_PLANE_NUMBER_INVALID",
        "Invalid brush plane",
        "The affected brush side plane contains a coordinate that is not numeric.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_PLANE_NONFINITE",
        "Invalid brush plane",
        "The affected brush side plane contains non-finite geometry.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_PLANE_DEGENERATE",
        "Invalid brush plane",
        "The affected brush side points do not define a usable plane.",
        "Repair or recreate the affected brush side in Hammer.",
    ),
    (
        "VMF_GEOMETRY_SOLID_HAS_NO_SIDES",
        "Brush geometry is incomplete",
        "The imported brush has no sides to define its geometry.",
        "Repair or recreate the affected brush geometry.",
    ),
    (
        "VMF_GEOMETRY_INTERSECTION_NONFINITE",
        "Brush planes do not form a stable corner",
        "Three brush planes produced a non-finite intersection point.",
        "Inspect parallel, duplicate, or malformed brush planes.",
    ),
    (
        "VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID",
        "Invalid geometry analysis tolerance",
        "The configured determinant tolerance is invalid.",
        "Correct the analysis configuration and run the analysis again.",
    ),
    (
        "VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION",
        "Brush planes do not form a stable corner",
        "Three brush planes do not have a unique finite intersection.",
        "Inspect parallel, duplicate, or malformed brush planes.",
    ),
    (
        "VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID",
        "Invalid geometry analysis tolerance",
        "The configured plane-classification tolerance is invalid.",
        "Correct the analysis configuration and run the analysis again.",
    ),
    (
        "VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE",
        "Brush plane classification failed",
        "A candidate-to-plane classification produced non-finite geometry.",
        "Inspect the affected brush planes and candidate geometry.",
    ),
    (
        "VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS",
        "Brush geometry is incomplete",
        "The brush has fewer than three planes available for corner generation.",
        "Repair or recreate the affected brush geometry.",
    ),
    (
        "VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES",
        "Brush planes are unavailable",
        "No planes were available to classify an intersection candidate.",
        "Repair or recreate the affected brush geometry.",
    ),
    (
        "VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH",
        "Geometry provenance does not match",
        "An intersection candidate belongs to a different solid than the plane set.",
        "Inspect the imported solid provenance and rebuild the affected brush geometry.",
    ),
    (
        "VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS",
        "Brush candidate has no plane relations",
        "An intersection candidate has no plane relations for containment evaluation.",
        "Inspect the affected brush planes and rebuild the brush if necessary.",
    ),
    (
        "VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID",
        "Invalid geometry analysis tolerance",
        "The configured candidate-position tolerance is invalid.",
        "Correct the analysis configuration and run the analysis again.",
    ),
    (
        "VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE",
        "Brush vertex candidate is not finite",
        "A provisional brush vertex candidate contains non-finite coordinates.",
        "Inspect and repair the affected brush geometry.",
    ),
    (
        "VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES",
        "Plane does not form a usable face",
        "Fewer than three provisional vertices were found for the plane.",
        "Repair or close the brush geometry.",
    ),
    (
        "VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID",
        "Invalid geometry analysis tolerance",
        "The configured polygon tolerance is invalid.",
        "Correct the analysis configuration and run the analysis again.",
    ),
    (
        "VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA",
        "Face has no usable area",
        "The reconstructed face has zero or below-tolerance area.",
        "Remove collinear geometry or rebuild the face.",
    ),
    (
        "VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION",
        "Face polygon intersects itself",
        "The face boundary contains a non-adjacent self-intersection.",
        "Rebuild the face so its boundary forms one simple polygon.",
    ),
    (
        "VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX",
        "Face polygon is non-convex",
        "The face boundary contains turns in conflicting directions.",
        "Reshape the face or split the geometry.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES",
        "Brush geometry is incomplete",
        "No provisional face passed the face-geometry checks for this brush.",
        "Repair or close the brush geometry.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET",
        "Brush geometry is incomplete",
        "One or more source faces are unavailable or failed validation.",
        "Repair or close the affected brush faces.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES",
        "Brush is open",
        "One or more edges belong to only one face.",
        "Close the missing side or rebuild the brush.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES",
        "Brush has non-manifold edges",
        "An edge is shared by more than two faces.",
        "Split or rebuild overlapping brush geometry.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT",
        "Brush face orientation is inconsistent",
        "Shared brush edges have conflicting face directions.",
        "Rebuild the affected faces or brush.",
    ),
    (
        "VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED",
        "Brush contains disconnected face groups",
        "The participating faces form more than one disconnected group.",
        "Separate the geometry into individual brushes.",
    ),
    (
        "VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID",
        "Invalid geometry analysis tolerance",
        "The configured volume tolerance is invalid.",
        "Correct the analysis configuration and run the analysis again.",
    ),
    (
        "VMF_GEOMETRY_SOLID_NOT_CONVEX",
        "Brush is not convex",
        "At least one reconstructed vertex lies outside a configured brush half-space.",
        "Split the geometry into convex brushes.",
    ),
    (
        "VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE",
        "Brush has no usable enclosed volume",
        "The reconstructed brush does not enclose a volume above the configured tolerance.",
        "Rebuild or expand the brush so it encloses a non-zero volume.",
    ),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _non_negative_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_map_analysis(
    map_analysis: ImportedMapGeometryAnalysisResult,
) -> None:
    """Reject inconsistent C5B structure before constructing any findings."""

    entries = map_analysis.solid_entries
    _require(isinstance(entries, tuple), "map-analysis solid entries must be a tuple")
    _require(
        isinstance(map_analysis.diagnostics, tuple),
        "map-analysis diagnostics must be a tuple",
    )
    _require(
        map_analysis.solid_count == len(entries),
        "map-analysis solid count does not match solid entries",
    )

    world_count = 0
    entity_count = 0
    completed_count = 0
    spatial_count = 0
    valid_solid_count = 0
    diagnosed_solid_count = 0
    flattened_diagnostics: list[GeometryDiagnostic] = []

    for expected_index, entry in enumerate(entries):
        _require(
            entry.analysis_index == expected_index,
            "map-analysis entry indices do not match tuple order",
        )
        _non_negative_count(
            entry.solid_index_within_owner,
            "map-analysis solid indices",
        )
        _require(
            entry.analysis.imported_solid is entry.imported_solid,
            "map-analysis entry does not retain its analyzed solid",
        )
        _require(
            entry.analysis.config is map_analysis.config,
            "map-analysis entry does not retain the map configuration",
        )
        _require(
            isinstance(entry.analysis.diagnostics, tuple),
            "solid-analysis diagnostics must be a tuple",
        )
        flattened_diagnostics.extend(entry.analysis.diagnostics)

        if entry.owner_kind is ImportedSolidOwnerKind.WORLD:
            world_count += 1
            _require(
                entry.entity_index is None and entry.owner_entity is None,
                "world entries must not carry an entity owner",
            )
            _require(
                entry.solid_index_within_owner
                < len(map_analysis.imported_scene.world.solids),
                "world solid index is outside the imported scene",
            )
            _require(
                map_analysis.imported_scene.world.solids[
                    entry.solid_index_within_owner
                ]
                is entry.imported_solid,
                "world solid provenance does not match scene order",
            )
        elif entry.owner_kind is ImportedSolidOwnerKind.BRUSH_ENTITY:
            entity_count += 1
            _require(
                isinstance(entry.entity_index, int)
                and not isinstance(entry.entity_index, bool),
                "brush-entity entries must carry an integer entity index",
            )
            _require(
                0 <= entry.entity_index < len(map_analysis.imported_scene.entities),
                "entity index is outside the imported scene",
            )
            expected_entity = map_analysis.imported_scene.entities[entry.entity_index]
            _require(
                entry.owner_entity is expected_entity,
                "brush-entity provenance does not retain the scene entity",
            )
            _require(
                entry.solid_index_within_owner < len(expected_entity.solids),
                "entity solid index is outside the imported scene",
            )
            _require(
                expected_entity.solids[entry.solid_index_within_owner]
                is entry.imported_solid,
                "entity solid provenance does not match scene order",
            )
        else:
            raise ValueError("map-analysis entry has an unknown owner kind")

        if entry.analysis.completed_all_stages:
            completed_count += 1
        if (
            entry.analysis.spatial_summary_result is not None
            and entry.analysis.spatial_summary_result.summary is not None
        ):
            spatial_count += 1
        if (
            entry.analysis.solid_validation_result is not None
            and entry.analysis.solid_validation_result.validation is not None
            and entry.analysis.solid_validation_result.validation.forms_closed_convex_non_degenerate_solid_candidate
        ):
            valid_solid_count += 1
        if entry.analysis.diagnostics:
            diagnosed_solid_count += 1

    _require(
        tuple(flattened_diagnostics) == map_analysis.diagnostics,
        "map-analysis diagnostics do not match the ordered per-solid diagnostics",
    )
    _require(
        all(
            retained is flattened
            for retained, flattened in zip(
                map_analysis.diagnostics,
                flattened_diagnostics,
            )
        ),
        "map-analysis diagnostics do not retain the original diagnostic objects",
    )
    _require(
        map_analysis.world_solid_count == world_count,
        "map-analysis world solid count is inconsistent",
    )
    _require(
        map_analysis.brush_entity_solid_count == entity_count,
        "map-analysis brush-entity solid count is inconsistent",
    )
    _require(
        map_analysis.solid_count == world_count + entity_count,
        "map-analysis owner counts do not match solid count",
    )
    _require(
        map_analysis.completed_pipeline_solid_count == completed_count,
        "map-analysis completed-pipeline count is inconsistent",
    )
    _require(
        map_analysis.spatial_summary_solid_count == spatial_count,
        "map-analysis spatial-summary count is inconsistent",
    )
    _require(
        map_analysis.closed_convex_non_degenerate_candidate_count == valid_solid_count,
        "map-analysis valid-solid count is inconsistent",
    )
    _require(
        map_analysis.solids_with_diagnostics_count == diagnosed_solid_count,
        "map-analysis diagnosed-solid count is inconsistent",
    )

    for name in (
        "world_solid_count",
        "brush_entity_solid_count",
        "solid_count",
        "completed_pipeline_solid_count",
        "spatial_summary_solid_count",
        "closed_convex_non_degenerate_candidate_count",
        "solids_with_diagnostics_count",
        "bounds_contributing_solid_count",
        "bounds_excluded_solid_count",
    ):
        _non_negative_count(getattr(map_analysis, name), name)
    _require(
        map_analysis.bounds_contributing_solid_count
        + map_analysis.bounds_excluded_solid_count
        == map_analysis.solid_count,
        "map-analysis bounds contribution and exclusion counts are inconsistent",
    )
    _require(
        map_analysis.bounds_contributing_solid_count
        == map_analysis.spatial_summary_solid_count,
        "map-analysis bounds contribution does not match spatial summaries",
    )
    _require(
        map_analysis.bounds_cover_all_solids
        == (
            map_analysis.solid_count > 0
            and map_analysis.bounds_contributing_solid_count
            == map_analysis.solid_count
        ),
        "map-analysis bounds coverage flag is inconsistent",
    )
    _require(
        (map_analysis.map_bounds is not None)
        == (map_analysis.bounds_contributing_solid_count > 0),
        "map-analysis bounds object is inconsistent with contribution count",
    )
    validate_imported_map_geometry_analysis_coverage(map_analysis)


def _known_finding_text(
    code: str,
) -> tuple[str, str, str] | None:
    for known_code, title, explanation, action in _KNOWN_DIAGNOSTIC_FINDING_TEXT:
        if code == known_code:
            return title, explanation, action
    return None


def _diagnostic_finding_text(
    diagnostic: GeometryDiagnostic,
) -> tuple[str, str, str]:
    known = _known_finding_text(diagnostic.code)
    if known is not None:
        return known
    message = diagnostic.message.strip()
    explanation = (
        f"The geometry analysis reported: {message}"
        if message
        else "The imported solid has an unrecognized geometry analysis issue."
    )
    return (
        "Geometry analysis issue",
        explanation,
        "Inspect the affected imported geometry.",
    )


def _bounds_finding(
    map_analysis: ImportedMapGeometryAnalysisResult,
) -> tuple[str, str, str, str] | None:
    if map_analysis.solid_count == 0 or map_analysis.bounds_cover_all_solids:
        return None
    if map_analysis.bounds_contributing_solid_count == 0:
        return (
            "IMPORTED_MAP_GEOMETRY_BOUNDS_UNAVAILABLE",
            "Map bounds are unavailable",
            "None of the imported solids produced a usable spatial summary.",
            "Resolve the solid geometry findings before relying on map bounds.",
        )
    return (
        "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL",
        "Map bounds are only partial",
        (
            "The aggregate bounds include "
            f"{map_analysis.bounds_contributing_solid_count} of "
            f"{map_analysis.solid_count} solids with usable spatial summaries; "
            f"{map_analysis.bounds_excluded_solid_count} solids are excluded."
        ),
        "Resolve excluded solid findings before using the bounds for framing or map-wide analysis.",
    )


def _displacement_finding(
    map_analysis: ImportedMapGeometryAnalysisResult,
) -> tuple[str, str, str, str] | None:
    coverage = map_analysis.coverage
    if coverage.displacement_side_count == 0:
        return None
    return (
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
        "Displacement surfaces were not validated",
        (
            "The map contains "
            f"{coverage.displacement_side_count} displacement definition(s) across "
            f"{coverage.displacement_affected_solid_count} solid(s). Base brush "
            "planes were analyzed, but displacement mesh vertices, seams, and "
            "surface shape were not validated."
        ),
        "Inspect displacement surfaces in Hammer or the game before relying on "
        "this report as complete map-geometry validation.",
    )


def build_imported_map_geometry_findings(
    map_analysis: ImportedMapGeometryAnalysisResult,
) -> ImportedMapGeometryFindings:
    """Translate one immutable C5B result into ordered user-facing findings."""

    _validate_map_analysis(map_analysis)

    solid_findings: list[ImportedMapGeometryFinding] = []
    for entry in map_analysis.solid_entries:
        for diagnostic in entry.analysis.diagnostics:
            title, explanation, action = _diagnostic_finding_text(diagnostic)
            solid_findings.append(
                ImportedMapGeometryFinding(
                    finding_index=len(solid_findings),
                    code=diagnostic.code,
                    severity=ImportedMapGeometryFindingSeverity.ERROR,
                    scope=ImportedMapGeometryFindingScope.SOLID,
                    title=title,
                    explanation=explanation,
                    suggested_action=action,
                    solid_entry=entry,
                    diagnostic=diagnostic,
                )
            )

    map_findings: list[ImportedMapGeometryFinding] = []
    displacement_finding = _displacement_finding(map_analysis)
    if displacement_finding is not None:
        code, title, explanation, action = displacement_finding
        map_findings.append(
            ImportedMapGeometryFinding(
                finding_index=len(solid_findings) + len(map_findings),
                code=code,
                severity=ImportedMapGeometryFindingSeverity.WARNING,
                scope=ImportedMapGeometryFindingScope.MAP,
                title=title,
                explanation=explanation,
                suggested_action=action,
                solid_entry=None,
                diagnostic=None,
            )
        )
    bounds_finding = _bounds_finding(map_analysis)
    if bounds_finding is not None:
        code, title, explanation, action = bounds_finding
        map_findings.append(
            ImportedMapGeometryFinding(
                finding_index=len(solid_findings) + len(map_findings),
                code=code,
                severity=ImportedMapGeometryFindingSeverity.WARNING,
                scope=ImportedMapGeometryFindingScope.MAP,
                title=title,
                explanation=explanation,
                suggested_action=action,
                solid_entry=None,
                diagnostic=None,
            )
        )

    solid_findings_tuple = tuple(solid_findings)
    map_findings_tuple = tuple(map_findings)
    findings = solid_findings_tuple + map_findings_tuple
    error_count = sum(
        finding.severity is ImportedMapGeometryFindingSeverity.ERROR
        for finding in findings
    )
    warning_count = sum(
        finding.severity is ImportedMapGeometryFindingSeverity.WARNING
        for finding in findings
    )
    affected_solid_count = len(
        {
            entry.analysis_index
            for entry in map_analysis.solid_entries
            if entry.analysis.diagnostics
        }
    )
    result = ImportedMapGeometryFindings(
        source_map_analysis=map_analysis,
        findings=findings,
        solid_findings=solid_findings_tuple,
        map_findings=map_findings_tuple,
        finding_count=len(findings),
        solid_finding_count=len(solid_findings_tuple),
        map_finding_count=len(map_findings_tuple),
        error_count=error_count,
        warning_count=warning_count,
        affected_solid_count=affected_solid_count,
        has_errors=error_count > 0,
        has_warnings=warning_count > 0,
    )
    _require(
        result.finding_count == len(result.findings),
        "finding count does not match findings tuple",
    )
    _require(
        result.solid_finding_count
        == len(result.solid_findings)
        == len(map_analysis.diagnostics),
        "solid finding count does not match map diagnostics",
    )
    _require(
        result.map_finding_count == len(result.map_findings),
        "map finding count does not match map findings tuple",
    )
    _require(
        result.finding_count == result.solid_finding_count + result.map_finding_count,
        "finding count does not match scope counts",
    )
    _require(
        result.error_count == sum(
            finding.severity is ImportedMapGeometryFindingSeverity.ERROR
            for finding in result.findings
        ),
        "error count does not match findings",
    )
    _require(
        result.warning_count == sum(
            finding.severity is ImportedMapGeometryFindingSeverity.WARNING
            for finding in result.findings
        ),
        "warning count does not match findings",
    )
    _require(
        all(finding in result.findings for finding in result.solid_findings),
        "solid findings are not retained in the ordered findings tuple",
    )
    _require(
        all(finding in result.findings for finding in result.map_findings),
        "map findings are not retained in the ordered findings tuple",
    )
    _require(
        tuple(finding.finding_index for finding in result.findings)
        == tuple(range(result.finding_count)),
        "finding indices are not sequential",
    )
    return result


def format_imported_map_geometry_finding_owner(
    finding: ImportedMapGeometryFinding,
) -> str:
    """Return the stable user-facing owner label for one finding."""

    if finding.scope is ImportedMapGeometryFindingScope.MAP:
        return "Map"
    entry = finding.solid_entry
    if entry is None:
        raise ValueError("solid finding is missing its source solid entry")
    if entry.owner_kind is ImportedSolidOwnerKind.WORLD:
        return f"World solid {entry.solid_index_within_owner}"
    if entry.owner_kind is ImportedSolidOwnerKind.BRUSH_ENTITY:
        if entry.entity_index is None:
            raise ValueError("brush-entity finding is missing its entity index")
        return f"Entity {entry.entity_index}, solid {entry.solid_index_within_owner}"
    raise ValueError("finding has an unknown solid owner kind")


def _count_label(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def render_imported_map_geometry_findings_text(
    findings: ImportedMapGeometryFindings,
) -> str:
    """Render retained findings as a deterministic plain-text report."""

    source = findings.source_map_analysis
    lines = [
        "Imported map geometry findings",
        f"Solids: {source.solid_count}",
    ]
    if findings.finding_count == 0:
        lines.append("Findings: none")
    else:
        summary_parts: list[str] = []
        if findings.error_count:
            summary_parts.append(
                f"{findings.error_count} "
                + _count_label(findings.error_count, "error", "errors")
            )
        if findings.warning_count:
            summary_parts.append(
                f"{findings.warning_count} "
                + _count_label(findings.warning_count, "warning", "warnings")
            )
        lines.append(f"Findings: {', '.join(summary_parts)}")

    if source.solid_count == 0 or source.bounds_contributing_solid_count == 0:
        lines.append("Bounds coverage: unavailable")
    else:
        lines.append(
            "Bounds coverage: "
            f"{source.bounds_contributing_solid_count} of {source.solid_count} solids"
        )

    if not findings.findings:
        lines.append("No geometry findings.")
        return "\n".join(lines)

    for finding in findings.findings:
        lines.extend(
            (
                "",
                f"[{finding.severity.value.upper()}] "
                f"{format_imported_map_geometry_finding_owner(finding)}: "
                f"{finding.title}",
            )
        )
        for explanation_line in finding.explanation.splitlines():
            lines.append(f"  {explanation_line}")
        if finding.suggested_action is not None:
            lines.append(f"  Suggested action: {finding.suggested_action}")
        lines.append(f"  Code: {finding.code}")

    return "\n".join(lines)


__all__ = [
    "IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED",
    "ImportedMapGeometryFinding",
    "ImportedMapGeometryFindingScope",
    "ImportedMapGeometryFindingSeverity",
    "ImportedMapGeometryFindings",
    "build_imported_map_geometry_findings",
    "format_imported_map_geometry_finding_owner",
    "render_imported_map_geometry_findings_text",
    "resolve_imported_map_geometry_finding_source_ref",
]
