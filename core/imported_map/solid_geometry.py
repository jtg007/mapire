"""Immutable parsed-plane collections for one imported solid."""

from __future__ import annotations

import math
from itertools import combinations
from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic, ImportSeverity
from .geometry import (
    Plane3D,
    Point3D,
    PointPlaneRelation,
    Vector3D,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
    _point_values_are_finite,
    _valid_epsilon,
    classify_point_against_plane,
    intersect_three_planes,
)
from .model import ImportedSide, SourceRef


class InteriorHalfSpace(str, Enum):
    """The explicit half-space policy used by the V2 writer."""

    POSITIVE = "positive"


@dataclass(frozen=True)
class ImportedSolidPlane:
    """One parsed side plane together with its original side provenance."""

    side: ImportedSide
    plane: Plane3D
    source_ref: SourceRef


@dataclass(frozen=True)
class SolidPlaneSet:
    """An ordered collection of parsed side planes for one imported solid.

    This is only a side-plane collection.  It is not a reconstructed brush and
    makes no claim about intersections, convexity, closure, bounds, or
    collision.
    """

    solid_ref: SourceRef
    planes: tuple[ImportedSolidPlane, ...]


VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS = (
    "VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS"
)
VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES = (
    "VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES"
)
VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH = "VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH"
VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS = (
    "VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS"
)
VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID = (
    "VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID"
)
VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE = (
    "VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE"
)
VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES = (
    "VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES"
)


@dataclass(frozen=True)
class SolidPlaneIntersectionCandidate:
    """One raw point from one ordered three-plane combination."""

    point: Point3D
    plane_indices: tuple[int, int, int]
    planes: tuple[ImportedSolidPlane, ImportedSolidPlane, ImportedSolidPlane]
    solid_ref: SourceRef


@dataclass(frozen=True)
class SolidIntersectionCandidateResult:
    """Raw candidates and deterministic accounting for one plane set."""

    candidates: tuple[SolidPlaneIntersectionCandidate, ...]
    examined_triplet_count: int
    skipped_non_unique_triplet_count: int
    failed_triplet_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class CandidatePlaneRelation:
    """One candidate relation to one source-ordered solid plane."""

    plane_index: int
    solid_plane: ImportedSolidPlane
    relation: PointPlaneRelation
    signed_distance: float


@dataclass(frozen=True)
class CandidatePlaneClassificationSet:
    """Complete ordered plane relations for one intersection candidate."""

    candidate: SolidPlaneIntersectionCandidate
    solid_ref: SourceRef
    relations: tuple[CandidatePlaneRelation, ...]
    negative_count: int
    on_plane_count: int
    positive_count: int


@dataclass(frozen=True)
class CandidatePlaneClassificationResult:
    """Complete candidate relations or deterministic diagnostics."""

    classification_set: CandidatePlaneClassificationSet | None
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class ViolatingPlaneRelation:
    """One source-order plane relation that violates positive containment."""

    plane_index: int
    relation: CandidatePlaneRelation


@dataclass(frozen=True)
class CandidateHalfSpaceEvaluation:
    """Containment facts for one complete candidate classification set."""

    candidate: SolidPlaneIntersectionCandidate
    solid_ref: SourceRef
    interior_half_space: InteriorHalfSpace
    satisfies_all_half_spaces: bool
    relation_count: int
    interior_relation_count: int
    boundary_relation_count: int
    violating_relation_count: int
    violating_relations: tuple[ViolatingPlaneRelation, ...]


@dataclass(frozen=True)
class CandidateHalfSpaceEvaluationResult:
    """The containment evaluation, or a structured input diagnostic."""

    evaluation: CandidateHalfSpaceEvaluation | None
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class SolidCandidateClassificationEntry:
    """One source-ordered candidate and its complete classification result."""

    candidate_index: int
    candidate: SolidPlaneIntersectionCandidate
    result: CandidatePlaneClassificationResult


@dataclass(frozen=True)
class SolidCandidateClassificationBatchResult:
    """A complete ordered report for all raw candidates of one solid."""

    solid_ref: SourceRef
    entries: tuple[SolidCandidateClassificationEntry, ...]
    candidate_count: int
    successful_classification_count: int
    failed_classification_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class SolidCandidateContainmentEntry:
    """One retained classification entry and its containment result."""

    candidate_index: int
    classification_entry: SolidCandidateClassificationEntry
    evaluation_result: CandidateHalfSpaceEvaluationResult | None


@dataclass(frozen=True)
class SolidCandidateContainmentBatchResult:
    """Ordered containment results for every candidate classification entry."""

    solid_ref: SourceRef
    entries: tuple[SolidCandidateContainmentEntry, ...]
    candidate_count: int
    evaluated_candidate_count: int
    satisfying_candidate_count: int
    violating_candidate_count: int
    failed_candidate_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class SolidCandidateContainmentPartition:
    """Immutable ordered partition of all containment outcome entries."""

    solid_ref: SourceRef
    all_entries: tuple[SolidCandidateContainmentEntry, ...]
    satisfying_entries: tuple[SolidCandidateContainmentEntry, ...]
    violating_entries: tuple[SolidCandidateContainmentEntry, ...]
    failed_entries: tuple[SolidCandidateContainmentEntry, ...]
    candidate_count: int
    satisfying_candidate_count: int
    violating_candidate_count: int
    failed_candidate_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class SatisfyingCandidatePositionGroup:
    """One representative-based group of satisfying candidate positions."""

    group_index: int
    canonical_entry: SolidCandidateContainmentEntry
    canonical_point: Point3D
    member_entries: tuple[SolidCandidateContainmentEntry, ...]
    member_count: int
    duplicate_entry_count: int


@dataclass(frozen=True)
class SatisfyingCandidatePositionGrouping:
    """Complete deterministic grouping of satisfying candidate entries."""

    solid_ref: SourceRef
    source_partition: SolidCandidateContainmentPartition
    position_epsilon: float
    groups: tuple[SatisfyingCandidatePositionGroup, ...]
    canonical_entries: tuple[SolidCandidateContainmentEntry, ...]
    satisfying_entry_count: int
    unique_position_count: int
    duplicate_entry_count: int


@dataclass(frozen=True)
class SatisfyingCandidatePositionGroupingResult:
    """Position grouping or deterministic input diagnostics."""

    grouping: SatisfyingCandidatePositionGrouping | None
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class ImportedSolidVertexCandidate:
    """One provisional vertex candidate materialized from a position group."""

    vertex_index: int
    point: Point3D
    source_group: SatisfyingCandidatePositionGroup


@dataclass(frozen=True)
class ImportedSolidVertexCandidateSet:
    """Ordered provisional vertex candidates for one imported solid grouping."""

    solid_ref: SourceRef
    source_grouping: SatisfyingCandidatePositionGrouping
    vertex_candidates: tuple[ImportedSolidVertexCandidate, ...]
    vertex_candidate_count: int
    source_satisfying_entry_count: int
    duplicate_source_entry_count: int


@dataclass(frozen=True)
class ImportedSolidVertexCandidatePlaneIncidence:
    """Existing plane relations described for one provisional vertex candidate.

    This is a descriptive view of the candidate's complete canonical
    classification.  It does not reclassify the point or establish a final
    brush vertex, face ownership, or solid validity.
    """

    vertex_candidate: ImportedSolidVertexCandidate
    classification_set: CandidatePlaneClassificationSet
    all_relations: tuple[CandidatePlaneRelation, ...]
    incident_relations: tuple[CandidatePlaneRelation, ...]
    positive_relations: tuple[CandidatePlaneRelation, ...]
    negative_relations: tuple[CandidatePlaneRelation, ...]
    incident_plane_indices: tuple[int, ...]
    relation_count: int
    incident_plane_count: int
    positive_relation_count: int
    negative_relation_count: int


@dataclass(frozen=True)
class ImportedSolidVertexCandidatePlaneIncidenceSet:
    """Ordered descriptive incidence results for one candidate set."""

    solid_ref: SourceRef
    source_vertex_candidate_set: ImportedSolidVertexCandidateSet
    incidences: tuple[ImportedSolidVertexCandidatePlaneIncidence, ...]
    vertex_candidate_count: int
    incidence_description_count: int


@dataclass(frozen=True)
class ImportedSolidPlaneIncidentVertexCandidate:
    """One provisional vertex candidate incident to one solid plane."""

    vertex_index: int
    vertex_candidate: ImportedSolidVertexCandidate
    vertex_incidence: ImportedSolidVertexCandidatePlaneIncidence
    plane_relation: CandidatePlaneRelation


@dataclass(frozen=True)
class ImportedSolidPlaneVertexCandidateIncidence:
    """Descriptive provisional vertex incidence for one ordered solid plane."""

    plane_index: int
    solid_plane: ImportedSolidPlane
    incident_vertices: tuple[ImportedSolidPlaneIncidentVertexCandidate, ...]
    incident_vertex_count: int


@dataclass(frozen=True)
class ImportedSolidPlaneVertexCandidateIncidenceSet:
    """Ordered descriptive plane-to-vertex incidence for one solid."""

    solid_ref: SourceRef
    source_plane_set: SolidPlaneSet
    source_vertex_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet
    plane_incidences: tuple[ImportedSolidPlaneVertexCandidateIncidence, ...]
    plane_count: int
    vertex_candidate_count: int
    total_incidence_count: int
    planes_without_incident_vertices_count: int


@dataclass(frozen=True)
class ImportedSolidFaceCandidate:
    """One provisional angular ordering of candidates on one source plane.

    This model records an ordered candidate cycle only.  It is not a final
    VMF face and makes no claim about polygon validity, winding, topology,
    closure, convexity, or collision.
    """

    face_candidate_index: int
    plane_index: int
    solid_plane: ImportedSolidPlane
    source_plane_incidence: ImportedSolidPlaneVertexCandidateIncidence
    centroid: Point3D
    basis_u: Vector3D
    basis_v: Vector3D
    ordered_incident_vertices: tuple[ImportedSolidPlaneIncidentVertexCandidate, ...]
    vertex_count: int


@dataclass(frozen=True)
class ImportedSolidFaceCandidateBuildEntry:
    """One source-plane result entry, with an optional provisional candidate."""

    plane_index: int
    source_plane_incidence: ImportedSolidPlaneVertexCandidateIncidence
    face_candidate: ImportedSolidFaceCandidate | None
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class ImportedSolidFaceCandidateBuildResult:
    """Complete ordered C4A results for every source plane incidence."""

    solid_ref: SourceRef
    source_plane_incidence_set: ImportedSolidPlaneVertexCandidateIncidenceSet
    entries: tuple[ImportedSolidFaceCandidateBuildEntry, ...]
    face_candidates: tuple[ImportedSolidFaceCandidate, ...]
    plane_count: int
    face_candidate_count: int
    unavailable_face_candidate_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


def _solid_intersection_error(
    code: str,
    message: str,
) -> GeometryDiagnostic:
    return GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=message,
        source_ref=None,
    )


def enumerate_solid_plane_intersections(
    plane_set: SolidPlaneSet,
    *,
    determinant_epsilon: float,
) -> SolidIntersectionCandidateResult:
    """Enumerate all raw three-plane intersection candidates.

    Combinations use increasing source-plane indices.  A singular combination
    is expected during enumeration and is counted without emitting a repeated
    diagnostic.  Other intersection diagnostics are retained, and no
    containment or candidate deduplication is performed.
    """

    if len(plane_set.planes) < 3:
        return SolidIntersectionCandidateResult(
            candidates=(),
            examined_triplet_count=0,
            skipped_non_unique_triplet_count=0,
            failed_triplet_count=0,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS,
                    "SolidPlaneSet has fewer than three planes for intersection enumeration",
                ),
            ),
        )

    if _valid_epsilon(determinant_epsilon) is None:
        return SolidIntersectionCandidateResult(
            candidates=(),
            examined_triplet_count=0,
            skipped_non_unique_triplet_count=0,
            failed_triplet_count=0,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
                    "determinant_epsilon must be a finite non-negative number",
                ),
            ),
        )

    candidates: list[SolidPlaneIntersectionCandidate] = []
    diagnostics: list[GeometryDiagnostic] = []
    examined_triplet_count = 0
    skipped_non_unique_triplet_count = 0
    failed_triplet_count = 0

    for indices in combinations(range(len(plane_set.planes)), 3):
        examined_triplet_count += 1
        entries = tuple(plane_set.planes[index] for index in indices)
        intersection = intersect_three_planes(
            entries[0].plane,
            entries[1].plane,
            entries[2].plane,
            determinant_epsilon=determinant_epsilon,
        )
        if intersection.point is not None and not intersection.diagnostics:
            candidates.append(
                SolidPlaneIntersectionCandidate(
                    point=intersection.point,
                    plane_indices=indices,
                    planes=entries,
                    solid_ref=plane_set.solid_ref,
                )
            )
            continue

        if intersection.diagnostics and all(
            diagnostic.code == VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION
            for diagnostic in intersection.diagnostics
        ):
            skipped_non_unique_triplet_count += 1
            continue

        failed_triplet_count += 1
        diagnostics.extend(intersection.diagnostics)

    return SolidIntersectionCandidateResult(
        candidates=tuple(candidates),
        examined_triplet_count=examined_triplet_count,
        skipped_non_unique_triplet_count=skipped_non_unique_triplet_count,
        failed_triplet_count=failed_triplet_count,
        diagnostics=tuple(diagnostics),
    )


def classify_intersection_candidate_against_solid_planes(
    candidate: SolidPlaneIntersectionCandidate,
    plane_set: SolidPlaneSet,
    *,
    epsilon: float,
) -> CandidatePlaneClassificationResult:
    """Classify one candidate against every plane in source order.

    The returned relations describe only the candidate's signed side of each
    oriented plane.  They do not interpret any side as a solid interior and
    do not produce a containment or validity verdict.
    """

    if not plane_set.planes:
        return CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,
                    "SolidPlaneSet has no planes for candidate classification",
                ),
            ),
        )

    if candidate.solid_ref != plane_set.solid_ref:
        return CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
                    "candidate and SolidPlaneSet have different solid provenance",
                ),
            ),
        )

    if _valid_epsilon(epsilon) is None:
        return CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
                    "epsilon must be a finite non-negative number",
                ),
            ),
        )

    if not _point_values_are_finite(candidate.point):
        return CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
                    "candidate point must contain only finite values",
                ),
            ),
        )

    relations: list[CandidatePlaneRelation] = []
    diagnostics: list[GeometryDiagnostic] = []
    negative_count = 0
    on_plane_count = 0
    positive_count = 0

    for plane_index, solid_plane in enumerate(plane_set.planes):
        classification = classify_point_against_plane(
            candidate.point,
            solid_plane.plane,
            epsilon=epsilon,
        )
        if classification.diagnostics:
            diagnostics.extend(classification.diagnostics)
            continue

        if classification.relation is None or classification.signed_distance is None:
            diagnostics.append(
                _solid_intersection_error(
                    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
                    "plane classification did not produce a complete relation",
                )
            )
            continue

        relations.append(
            CandidatePlaneRelation(
                plane_index=plane_index,
                solid_plane=solid_plane,
                relation=classification.relation,
                signed_distance=classification.signed_distance,
            )
        )
        if classification.relation is PointPlaneRelation.NEGATIVE:
            negative_count += 1
        elif classification.relation is PointPlaneRelation.ON_PLANE:
            on_plane_count += 1
        else:
            positive_count += 1

    if diagnostics:
        return CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=tuple(diagnostics),
        )

    return CandidatePlaneClassificationResult(
        classification_set=CandidatePlaneClassificationSet(
            candidate=candidate,
            solid_ref=plane_set.solid_ref,
            relations=tuple(relations),
            negative_count=negative_count,
            on_plane_count=on_plane_count,
            positive_count=positive_count,
        ),
        diagnostics=(),
    )


def evaluate_candidate_positive_halfspace_containment(
    classification_set: CandidatePlaneClassificationSet,
) -> CandidateHalfSpaceEvaluationResult:
    """Evaluate one complete classification set against positive half-spaces.

    This function consumes the already computed relation values and signed
    distances. It does not reclassify the candidate point, accept an epsilon,
    enumerate candidates, or perform geometric reconstruction.
    """

    if not classification_set.relations:
        return CandidateHalfSpaceEvaluationResult(
            evaluation=None,
            diagnostics=(
                GeometryDiagnostic(
                    code=VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
                    severity=ImportSeverity.ERROR,
                    message=(
                        "CandidatePlaneClassificationSet has no plane relations "
                        "for positive half-space containment evaluation"
                    ),
                    source_ref=classification_set.solid_ref,
                ),
            ),
        )

    interior_relation_count = sum(
        relation.relation is PointPlaneRelation.POSITIVE
        for relation in classification_set.relations
    )
    boundary_relation_count = sum(
        relation.relation is PointPlaneRelation.ON_PLANE
        for relation in classification_set.relations
    )
    violating_relations = tuple(
        ViolatingPlaneRelation(
            plane_index=relation.plane_index,
            relation=relation,
        )
        for relation in classification_set.relations
        if relation.relation is PointPlaneRelation.NEGATIVE
    )
    relation_count = len(classification_set.relations)

    return CandidateHalfSpaceEvaluationResult(
        evaluation=CandidateHalfSpaceEvaluation(
            candidate=classification_set.candidate,
            solid_ref=classification_set.solid_ref,
            interior_half_space=InteriorHalfSpace.POSITIVE,
            satisfies_all_half_spaces=not violating_relations,
            relation_count=relation_count,
            interior_relation_count=interior_relation_count,
            boundary_relation_count=boundary_relation_count,
            violating_relation_count=len(violating_relations),
            violating_relations=violating_relations,
        ),
        diagnostics=(),
    )


def classify_solid_intersection_candidates(
    candidate_result: SolidIntersectionCandidateResult,
    plane_set: SolidPlaneSet,
    *,
    epsilon: float,
) -> SolidCandidateClassificationBatchResult:
    """Classify every raw candidate in source order.

    Every input candidate receives one entry, including candidates whose
    single-candidate classification has diagnostics.  This batch report does
    not filter candidates or interpret any relation pattern as containment.
    """

    candidate_count = len(candidate_result.candidates)

    if not candidate_count:
        return SolidCandidateClassificationBatchResult(
            solid_ref=plane_set.solid_ref,
            entries=(),
            candidate_count=0,
            successful_classification_count=0,
            failed_classification_count=0,
            diagnostics=(),
        )

    candidate_refs = {candidate.solid_ref for candidate in candidate_result.candidates}
    if len(candidate_refs) == 1 and next(iter(candidate_refs)) != plane_set.solid_ref:
        return SolidCandidateClassificationBatchResult(
            solid_ref=plane_set.solid_ref,
            entries=(),
            candidate_count=candidate_count,
            successful_classification_count=0,
            failed_classification_count=candidate_count,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
                    "candidate result and SolidPlaneSet have different solid provenance",
                ),
            ),
        )

    if _valid_epsilon(epsilon) is None:
        return SolidCandidateClassificationBatchResult(
            solid_ref=plane_set.solid_ref,
            entries=(),
            candidate_count=candidate_count,
            successful_classification_count=0,
            failed_classification_count=candidate_count,
            diagnostics=(
                _solid_intersection_error(
                    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
                    "epsilon must be a finite non-negative number",
                ),
            ),
        )

    entries: list[SolidCandidateClassificationEntry] = []
    diagnostics: list[GeometryDiagnostic] = list(candidate_result.diagnostics)
    successful_classification_count = 0
    failed_classification_count = 0

    for candidate_index, candidate in enumerate(candidate_result.candidates):
        classification = classify_intersection_candidate_against_solid_planes(
            candidate,
            plane_set,
            epsilon=epsilon,
        )
        entries.append(
            SolidCandidateClassificationEntry(
                candidate_index=candidate_index,
                candidate=candidate,
                result=classification,
            )
        )
        diagnostics.extend(classification.diagnostics)
        if classification.classification_set is None:
            failed_classification_count += 1
        else:
            successful_classification_count += 1

    return SolidCandidateClassificationBatchResult(
        solid_ref=plane_set.solid_ref,
        entries=tuple(entries),
        candidate_count=candidate_count,
        successful_classification_count=successful_classification_count,
        failed_classification_count=failed_classification_count,
        diagnostics=tuple(diagnostics),
    )


def _unrepresented_batch_diagnostics(
    classification_batch: SolidCandidateClassificationBatchResult,
) -> tuple[GeometryDiagnostic, ...]:
    """Retain batch diagnostics not already carried by an entry result."""

    entry_diagnostics = [
        diagnostic
        for entry in classification_batch.entries
        for diagnostic in entry.result.diagnostics
    ]
    unrepresented: list[GeometryDiagnostic] = []
    for diagnostic in classification_batch.diagnostics:
        matching_index = next(
            (
                index
                for index, entry_diagnostic in enumerate(entry_diagnostics)
                if entry_diagnostic == diagnostic
            ),
            None,
        )
        if matching_index is None:
            unrepresented.append(diagnostic)
        else:
            entry_diagnostics.pop(matching_index)
    return tuple(unrepresented)


def evaluate_solid_candidate_halfspace_containment(
    classification_batch: SolidCandidateClassificationBatchResult,
) -> SolidCandidateContainmentBatchResult:
    """Evaluate every classified candidate without filtering or deduplication.

    Each input classification entry produces exactly one output entry. A
    failed classification is retained without invoking the single-candidate
    evaluator. A successful containment evaluation with a violation remains a
    successful evaluation and is counted separately from processing failure.
    """

    containment_entries: list[SolidCandidateContainmentEntry] = []
    diagnostics: list[GeometryDiagnostic] = list(
        _unrepresented_batch_diagnostics(classification_batch)
    )
    evaluated_candidate_count = 0
    satisfying_candidate_count = 0
    violating_candidate_count = 0
    failed_candidate_count = 0

    for classification_entry in classification_batch.entries:
        classification_result = classification_entry.result
        diagnostics.extend(classification_result.diagnostics)

        if classification_result.classification_set is None:
            failed_candidate_count += 1
            evaluation_result = None
        else:
            evaluation_result = evaluate_candidate_positive_halfspace_containment(
                classification_result.classification_set
            )
            diagnostics.extend(evaluation_result.diagnostics)
            if evaluation_result.evaluation is None:
                failed_candidate_count += 1
            else:
                evaluated_candidate_count += 1
                if evaluation_result.evaluation.satisfies_all_half_spaces:
                    satisfying_candidate_count += 1
                else:
                    violating_candidate_count += 1

        containment_entries.append(
            SolidCandidateContainmentEntry(
                candidate_index=classification_entry.candidate_index,
                classification_entry=classification_entry,
                evaluation_result=evaluation_result,
            )
        )

    candidate_count = len(containment_entries)
    return SolidCandidateContainmentBatchResult(
        solid_ref=classification_batch.solid_ref,
        entries=tuple(containment_entries),
        candidate_count=candidate_count,
        evaluated_candidate_count=evaluated_candidate_count,
        satisfying_candidate_count=satisfying_candidate_count,
        violating_candidate_count=violating_candidate_count,
        failed_candidate_count=failed_candidate_count,
        diagnostics=tuple(diagnostics),
    )


def partition_solid_candidate_containment(
    batch_result: SolidCandidateContainmentBatchResult,
) -> SolidCandidateContainmentPartition:
    """Partition retained containment entries without recomputing geometry.

    Input entries remain available in ``all_entries`` and are also placed in
    exactly one outcome tuple. A satisfying or violating classification is
    partitioned only from its existing containment result; missing or failed
    results remain in ``failed_entries``.
    """

    satisfying_entries: list[SolidCandidateContainmentEntry] = []
    violating_entries: list[SolidCandidateContainmentEntry] = []
    failed_entries: list[SolidCandidateContainmentEntry] = []

    for entry in batch_result.entries:
        evaluation_result = entry.evaluation_result
        if (
            entry.classification_entry.result.classification_set is None
            or evaluation_result is None
            or evaluation_result.evaluation is None
        ):
            failed_entries.append(entry)
        elif evaluation_result.evaluation.satisfies_all_half_spaces is True:
            satisfying_entries.append(entry)
        elif evaluation_result.evaluation.satisfies_all_half_spaces is False:
            violating_entries.append(entry)
        else:
            failed_entries.append(entry)

    all_entries = batch_result.entries
    return SolidCandidateContainmentPartition(
        solid_ref=batch_result.solid_ref,
        all_entries=all_entries,
        satisfying_entries=tuple(satisfying_entries),
        violating_entries=tuple(violating_entries),
        failed_entries=tuple(failed_entries),
        candidate_count=len(all_entries),
        satisfying_candidate_count=len(satisfying_entries),
        violating_candidate_count=len(violating_entries),
        failed_candidate_count=len(failed_entries),
        diagnostics=batch_result.diagnostics,
    )


def _candidate_position_error(
    code: str,
    message: str,
    source_ref: SourceRef,
) -> GeometryDiagnostic:
    return GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=message,
        source_ref=source_ref,
    )


def _candidate_point_distance(left: Point3D, right: Point3D) -> float:
    return math.dist(
        (left.x, left.y, left.z),
        (right.x, right.y, right.z),
    )


def group_satisfying_candidate_positions(
    partition: SolidCandidateContainmentPartition,
    *,
    position_epsilon: float,
) -> SatisfyingCandidatePositionGroupingResult:
    """Group satisfying entries against first-match canonical points.

    Only ``partition.satisfying_entries`` participate. Groups are created and
    compared in source order, and membership is tested against each group's
    unchanged first member rather than transitively against other members.
    """

    valid_position_epsilon = _valid_epsilon(position_epsilon)
    if valid_position_epsilon is None:
        return SatisfyingCandidatePositionGroupingResult(
            grouping=None,
            diagnostics=partition.diagnostics
            + (
                _candidate_position_error(
                    VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID,
                    "position_epsilon must be a finite non-negative number",
                    partition.solid_ref,
                ),
            ),
        )

    nonfinite_entries = tuple(
        entry
        for entry in partition.satisfying_entries
        if not _point_values_are_finite(
            entry.classification_entry.candidate.point
        )
    )
    if nonfinite_entries:
        return SatisfyingCandidatePositionGroupingResult(
            grouping=None,
            diagnostics=partition.diagnostics
            + tuple(
                _candidate_position_error(
                    VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
                    "satisfying candidate point must contain only finite values",
                    entry.classification_entry.candidate.solid_ref,
                )
                for entry in nonfinite_entries
            ),
        )

    canonical_points: list[Point3D] = []
    group_members: list[list[SolidCandidateContainmentEntry]] = []

    for entry in partition.satisfying_entries:
        point = entry.classification_entry.candidate.point
        matching_group_index: int | None = None
        for group_index, canonical_point in enumerate(canonical_points):
            if _candidate_point_distance(point, canonical_point) <= valid_position_epsilon:
                matching_group_index = group_index
                break

        if matching_group_index is None:
            canonical_points.append(point)
            group_members.append([entry])
        else:
            group_members[matching_group_index].append(entry)

    groups = tuple(
        SatisfyingCandidatePositionGroup(
            group_index=group_index,
            canonical_entry=members[0],
            canonical_point=canonical_points[group_index],
            member_entries=tuple(members),
            member_count=len(members),
            duplicate_entry_count=len(members) - 1,
        )
        for group_index, members in enumerate(group_members)
    )
    canonical_entries = tuple(group.canonical_entry for group in groups)
    satisfying_entry_count = len(partition.satisfying_entries)
    unique_position_count = len(groups)

    return SatisfyingCandidatePositionGroupingResult(
        grouping=SatisfyingCandidatePositionGrouping(
            solid_ref=partition.solid_ref,
            source_partition=partition,
            position_epsilon=valid_position_epsilon,
            groups=groups,
            canonical_entries=canonical_entries,
            satisfying_entry_count=satisfying_entry_count,
            unique_position_count=unique_position_count,
            duplicate_entry_count=satisfying_entry_count - unique_position_count,
        ),
        diagnostics=partition.diagnostics,
    )


def materialize_imported_solid_vertex_candidates(
    grouping: SatisfyingCandidatePositionGrouping,
) -> ImportedSolidVertexCandidateSet:
    """Materialize one provisional vertex candidate per existing group.

    This operation preserves group order and each group's exact canonical
    point. It performs no coordinate processing, validation, or reconstruction.
    """

    vertex_candidates = tuple(
        ImportedSolidVertexCandidate(
            vertex_index=vertex_index,
            point=group.canonical_point,
            source_group=group,
        )
        for vertex_index, group in enumerate(grouping.groups)
    )
    return ImportedSolidVertexCandidateSet(
        solid_ref=grouping.solid_ref,
        source_grouping=grouping,
        vertex_candidates=vertex_candidates,
        vertex_candidate_count=len(vertex_candidates),
        source_satisfying_entry_count=grouping.satisfying_entry_count,
        duplicate_source_entry_count=grouping.duplicate_entry_count,
    )


def describe_imported_solid_vertex_candidate_plane_incidence(
    vertex_candidate: ImportedSolidVertexCandidate,
) -> ImportedSolidVertexCandidatePlaneIncidence:
    """Describe ON_PLANE relations from one candidate's canonical classification.

    The candidate must come from a complete classification path.  Relations
    are retained in their existing source order and are never recomputed.
    """

    classification_set = (
        vertex_candidate.source_group.canonical_entry.classification_entry.result.classification_set
    )
    if classification_set is None:
        raise ValueError(
            "vertex candidate canonical source entry has no complete classification"
        )

    all_relations = classification_set.relations
    incident_relations = tuple(
        relation
        for relation in all_relations
        if relation.relation is PointPlaneRelation.ON_PLANE
    )
    positive_relations = tuple(
        relation
        for relation in all_relations
        if relation.relation is PointPlaneRelation.POSITIVE
    )
    negative_relations = tuple(
        relation
        for relation in all_relations
        if relation.relation is PointPlaneRelation.NEGATIVE
    )
    incident_plane_indices = tuple(
        relation.plane_index for relation in incident_relations
    )

    return ImportedSolidVertexCandidatePlaneIncidence(
        vertex_candidate=vertex_candidate,
        classification_set=classification_set,
        all_relations=all_relations,
        incident_relations=incident_relations,
        positive_relations=positive_relations,
        negative_relations=negative_relations,
        incident_plane_indices=incident_plane_indices,
        relation_count=len(all_relations),
        incident_plane_count=len(incident_relations),
        positive_relation_count=len(positive_relations),
        negative_relation_count=len(negative_relations),
    )


def describe_imported_solid_vertex_candidate_set_plane_incidence(
    vertex_candidate_set: ImportedSolidVertexCandidateSet,
) -> ImportedSolidVertexCandidatePlaneIncidenceSet:
    """Describe every candidate once, preserving source-set order and identity.

    The existing single-candidate description owns all classification
    preconditions.  If one candidate does not satisfy that precondition, its
    existing ``ValueError`` propagates and no partial result is returned.
    """

    incidences = tuple(
        describe_imported_solid_vertex_candidate_plane_incidence(vertex_candidate)
        for vertex_candidate in vertex_candidate_set.vertex_candidates
    )
    vertex_candidate_count = len(vertex_candidate_set.vertex_candidates)
    return ImportedSolidVertexCandidatePlaneIncidenceSet(
        solid_ref=vertex_candidate_set.solid_ref,
        source_vertex_candidate_set=vertex_candidate_set,
        incidences=incidences,
        vertex_candidate_count=vertex_candidate_count,
        incidence_description_count=len(incidences),
    )


def describe_imported_solid_plane_vertex_candidate_incidence(
    plane_set: SolidPlaneSet,
    vertex_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet,
) -> ImportedSolidPlaneVertexCandidateIncidenceSet:
    """Invert existing ON_PLANE incidence into ordered plane entries.

    This consumes only retained plane and incidence models.  Structural
    provenance errors raise ``ValueError`` before any result is returned.
    """

    source_vertex_candidate_set = vertex_incidence_set.source_vertex_candidate_set
    if plane_set.solid_ref != vertex_incidence_set.solid_ref:
        raise ValueError(
            "plane set and vertex incidence set must refer to the same solid"
        )
    if source_vertex_candidate_set.solid_ref != vertex_incidence_set.solid_ref:
        raise ValueError(
            "vertex incidence source candidate set has different solid provenance"
        )

    source_candidates = source_vertex_candidate_set.vertex_candidates
    incidences = vertex_incidence_set.incidences
    if vertex_incidence_set.vertex_candidate_count != len(incidences):
        raise ValueError(
            "vertex incidence candidate count does not match incidence entries"
        )
    if source_vertex_candidate_set.vertex_candidate_count != len(source_candidates):
        raise ValueError(
            "source vertex candidate count does not match candidate entries"
        )
    if len(source_candidates) != len(incidences):
        raise ValueError(
            "source candidate and incidence entry counts must match"
        )

    for vertex_index, (source_candidate, incidence) in enumerate(
        zip(source_candidates, incidences)
    ):
        if incidence.vertex_candidate is not source_candidate:
            raise ValueError(
                "vertex incidence candidate does not match source candidate order"
            )
        if incidence.vertex_candidate.vertex_index != vertex_index:
            raise ValueError(
                "vertex candidate index does not match source candidate order"
            )

    if not plane_set.planes and incidences:
        raise ValueError(
            "non-empty vertex incidence set cannot map to an empty plane set"
        )

    plane_members: list[list[ImportedSolidPlaneIncidentVertexCandidate]] = [
        [] for _ in plane_set.planes
    ]
    for incidence in incidences:
        retained_relations = incidence.all_relations
        seen_plane_indices: set[int] = set()
        for relation in incidence.incident_relations:
            plane_index = relation.plane_index
            if not 0 <= plane_index < len(plane_set.planes):
                raise ValueError(
                    "incident relation plane index is outside the plane set"
                )
            if relation.relation is not PointPlaneRelation.ON_PLANE:
                raise ValueError(
                    "incident vertex relation must have ON_PLANE classification"
                )
            if relation.solid_plane != plane_set.planes[plane_index]:
                raise ValueError(
                    "incident relation solid plane does not match plane set"
                )
            if not any(relation is retained for retained in retained_relations):
                raise ValueError(
                    "incident relation is not retained by its vertex incidence"
                )
            if plane_index in seen_plane_indices:
                raise ValueError(
                    "vertex incidence contains duplicate relation for one plane"
                )
            seen_plane_indices.add(plane_index)
            plane_members[plane_index].append(
                ImportedSolidPlaneIncidentVertexCandidate(
                    vertex_index=incidence.vertex_candidate.vertex_index,
                    vertex_candidate=incidence.vertex_candidate,
                    vertex_incidence=incidence,
                    plane_relation=relation,
                )
            )

    plane_incidences = tuple(
        ImportedSolidPlaneVertexCandidateIncidence(
            plane_index=plane_index,
            solid_plane=solid_plane,
            incident_vertices=tuple(plane_members[plane_index]),
            incident_vertex_count=len(plane_members[plane_index]),
        )
        for plane_index, solid_plane in enumerate(plane_set.planes)
    )
    total_incidence_count = sum(
        incidence.incident_vertex_count for incidence in plane_incidences
    )
    return ImportedSolidPlaneVertexCandidateIncidenceSet(
        solid_ref=plane_set.solid_ref,
        source_plane_set=plane_set,
        source_vertex_incidence_set=vertex_incidence_set,
        plane_incidences=plane_incidences,
        plane_count=len(plane_incidences),
        vertex_candidate_count=len(incidences),
        total_incidence_count=total_incidence_count,
        planes_without_incident_vertices_count=sum(
            incidence.incident_vertex_count == 0
            for incidence in plane_incidences
        ),
    )


def _face_candidate_error(
    code: str,
    message: str,
    source_ref: SourceRef,
) -> GeometryDiagnostic:
    return GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=message,
        source_ref=source_ref,
    )


def _vector_dot(left: Vector3D, right: Vector3D) -> float:
    return left.x * right.x + left.y * right.y + left.z * right.z


def _vector_cross(left: Vector3D, right: Vector3D) -> Vector3D:
    return Vector3D(
        left.y * right.z - left.z * right.y,
        left.z * right.x - left.x * right.z,
        left.x * right.y - left.y * right.x,
    )


def _face_candidate_plane_basis(plane: Plane3D) -> tuple[Vector3D, Vector3D]:
    """Return the fixed-axis basis required for C4A angular ordering."""

    normal = plane.normal
    try:
        normal_values = (normal.x, normal.y, normal.z)
        if not all(math.isfinite(value) for value in normal_values):
            raise ValueError("source plane normal must contain only finite values")
    except (AttributeError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith(
            "source plane normal"
        ):
            raise
        raise ValueError("source plane normal must contain only finite values") from error

    normal_length = math.sqrt(_vector_dot(normal, normal))
    if not math.isfinite(normal_length) or normal_length == 0.0:
        raise ValueError("source plane normal must be finite and non-zero")

    helper_axes = (
        Vector3D(1.0, 0.0, 0.0),
        Vector3D(0.0, 1.0, 0.0),
        Vector3D(0.0, 0.0, 1.0),
    )
    helper_axis = min(
        helper_axes,
        key=lambda axis: abs(_vector_dot(axis, normal)),
    )
    unnormalized_u = _vector_cross(helper_axis, normal)
    u_length = math.sqrt(_vector_dot(unnormalized_u, unnormalized_u))
    if not math.isfinite(u_length) or u_length == 0.0:
        raise ValueError("source plane normal cannot produce a plane-local basis")

    basis_u = Vector3D(
        unnormalized_u.x / u_length,
        unnormalized_u.y / u_length,
        unnormalized_u.z / u_length,
    )
    basis_v = _vector_cross(normal, basis_u)
    basis_values = (
        basis_u.x,
        basis_u.y,
        basis_u.z,
        basis_v.x,
        basis_v.y,
        basis_v.z,
    )
    if not all(math.isfinite(value) for value in basis_values):
        raise ValueError("source plane normal produced non-finite basis values")
    return basis_u, basis_v


def _face_candidate_centroid(
    incident_vertices: tuple[ImportedSolidPlaneIncidentVertexCandidate, ...],
) -> Point3D:
    """Return the arithmetic centroid without changing any source point."""

    point_values = []
    for incident_vertex in incident_vertices:
        point = incident_vertex.vertex_candidate.point
        if not _point_values_are_finite(point):
            raise ValueError(
                "incident vertex candidate points must contain only finite values"
            )
        point_values.append(point)

    count = len(point_values)
    centroid = Point3D(
        sum(point.x for point in point_values) / count,
        sum(point.y for point in point_values) / count,
        sum(point.z for point in point_values) / count,
    )
    if not _point_values_are_finite(centroid):
        raise ValueError("incident vertex candidate centroid must be finite")
    return centroid


def build_imported_solid_face_candidates(
    plane_incidence_set: ImportedSolidPlaneVertexCandidateIncidenceSet,
) -> ImportedSolidFaceCandidateBuildResult:
    """Build ordered provisional face candidates directly from C3M incidence.

    Every source-plane incidence produces one result entry.  A plane with at
    least three incident provisional vertex candidates receives one candidate;
    smaller incidence sets remain represented with a descriptive diagnostic.
    The produced cycle is counter-clockwise in the local basis when viewed
    from the positive source-plane normal side, but is not final VMF winding.
    """

    source_plane_incidences = plane_incidence_set.plane_incidences
    if plane_incidence_set.plane_count != len(source_plane_incidences):
        raise ValueError(
            "plane incidence count does not match plane incidence entries"
        )

    entries: list[ImportedSolidFaceCandidateBuildEntry] = []
    face_candidates: list[ImportedSolidFaceCandidate] = []
    diagnostics: list[GeometryDiagnostic] = []

    for plane_index, source_plane_incidence in enumerate(source_plane_incidences):
        if source_plane_incidence.plane_index != plane_index:
            raise ValueError(
                "source plane incidence index does not match source order"
            )
        incident_vertices = source_plane_incidence.incident_vertices
        if source_plane_incidence.incident_vertex_count != len(incident_vertices):
            raise ValueError(
                "incident vertex count does not match incident vertex entries"
            )

        if len(incident_vertices) < 3:
            diagnostic = _face_candidate_error(
                VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
                (
                    f"source plane index {plane_index} has "
                    f"{len(incident_vertices)} incident provisional vertex candidates; "
                    "at least 3 are required for a provisional face candidate"
                ),
                source_plane_incidence.solid_plane.source_ref,
            )
            entry = ImportedSolidFaceCandidateBuildEntry(
                plane_index=plane_index,
                source_plane_incidence=source_plane_incidence,
                face_candidate=None,
                diagnostics=(diagnostic,),
            )
            entries.append(entry)
            diagnostics.append(diagnostic)
            continue

        centroid = _face_candidate_centroid(incident_vertices)
        basis_u, basis_v = _face_candidate_plane_basis(
            source_plane_incidence.solid_plane.plane
        )

        sortable_vertices: list[
            tuple[
                float,
                float,
                int,
                int,
                ImportedSolidPlaneIncidentVertexCandidate,
            ]
        ] = []
        for source_order, incident_vertex in enumerate(incident_vertices):
            point = incident_vertex.vertex_candidate.point
            delta = Vector3D(
                point.x - centroid.x,
                point.y - centroid.y,
                point.z - centroid.z,
            )
            projected_u = _vector_dot(delta, basis_u)
            projected_v = _vector_dot(delta, basis_v)
            angle = math.atan2(projected_v, projected_u)
            radius_squared = (
                projected_u * projected_u + projected_v * projected_v
            )
            if not all(
                math.isfinite(value)
                for value in (projected_u, projected_v, angle, radius_squared)
            ):
                raise ValueError(
                    "incident vertex candidate projection must be finite"
                )
            sortable_vertices.append(
                (
                    angle,
                    radius_squared,
                    incident_vertex.vertex_index,
                    source_order,
                    incident_vertex,
                )
            )

        sortable_vertices.sort(key=lambda item: item[:4])
        ordered_incident_vertices = tuple(
            item[4] for item in sortable_vertices
        )
        face_candidate = ImportedSolidFaceCandidate(
            face_candidate_index=len(face_candidates),
            plane_index=plane_index,
            solid_plane=source_plane_incidence.solid_plane,
            source_plane_incidence=source_plane_incidence,
            centroid=centroid,
            basis_u=basis_u,
            basis_v=basis_v,
            ordered_incident_vertices=ordered_incident_vertices,
            vertex_count=len(ordered_incident_vertices),
        )
        face_candidates.append(face_candidate)
        entries.append(
            ImportedSolidFaceCandidateBuildEntry(
                plane_index=plane_index,
                source_plane_incidence=source_plane_incidence,
                face_candidate=face_candidate,
                diagnostics=(),
            )
        )

    plane_count = len(entries)
    return ImportedSolidFaceCandidateBuildResult(
        solid_ref=plane_incidence_set.solid_ref,
        source_plane_incidence_set=plane_incidence_set,
        entries=tuple(entries),
        face_candidates=tuple(face_candidates),
        plane_count=plane_count,
        face_candidate_count=len(face_candidates),
        unavailable_face_candidate_count=plane_count - len(face_candidates),
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "ImportedSolidPlane",
    "SolidIntersectionCandidateResult",
    "CandidatePlaneClassificationResult",
    "CandidatePlaneClassificationSet",
    "CandidatePlaneRelation",
    "CandidateHalfSpaceEvaluation",
    "CandidateHalfSpaceEvaluationResult",
    "InteriorHalfSpace",
    "ViolatingPlaneRelation",
    "SolidCandidateClassificationBatchResult",
    "SolidCandidateClassificationEntry",
    "SolidCandidateContainmentBatchResult",
    "SolidCandidateContainmentEntry",
    "SolidCandidateContainmentPartition",
    "SatisfyingCandidatePositionGroup",
    "SatisfyingCandidatePositionGrouping",
    "SatisfyingCandidatePositionGroupingResult",
    "ImportedSolidVertexCandidate",
    "ImportedSolidVertexCandidateSet",
    "ImportedSolidVertexCandidatePlaneIncidence",
    "ImportedSolidVertexCandidatePlaneIncidenceSet",
    "ImportedSolidPlaneIncidentVertexCandidate",
    "ImportedSolidPlaneVertexCandidateIncidence",
    "ImportedSolidPlaneVertexCandidateIncidenceSet",
    "ImportedSolidFaceCandidate",
    "ImportedSolidFaceCandidateBuildEntry",
    "ImportedSolidFaceCandidateBuildResult",
    "SolidPlaneIntersectionCandidate",
    "SolidPlaneSet",
    "VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES",
    "VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS",
    "VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH",
    "VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS",
    "classify_intersection_candidate_against_solid_planes",
    "classify_solid_intersection_candidates",
    "enumerate_solid_plane_intersections",
    "evaluate_candidate_positive_halfspace_containment",
    "evaluate_solid_candidate_halfspace_containment",
    "group_satisfying_candidate_positions",
    "materialize_imported_solid_vertex_candidates",
    "describe_imported_solid_vertex_candidate_plane_incidence",
    "describe_imported_solid_vertex_candidate_set_plane_incidence",
    "describe_imported_solid_plane_vertex_candidate_incidence",
    "build_imported_solid_face_candidates",
    "partition_solid_candidate_containment",
    "VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID",
    "VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE",
    "VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES",
]
