"""Immutable models for one imported-solid geometry analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .diagnostics import GeometryDiagnostic
from .model import ImportedSolid
from .solid_geometry import (
    ImportedSolidFaceCandidateBuildResult,
    ImportedSolidPlaneVertexCandidateIncidenceSet,
    ImportedSolidVertexCandidatePlaneIncidenceSet,
    SolidCandidateClassificationBatchResult,
    SolidCandidateContainmentBatchResult,
    SolidCandidateContainmentPartition,
    SolidIntersectionCandidateResult,
    SatisfyingCandidatePositionGroupingResult,
    ImportedSolidVertexCandidateSet,
)
from .face_validation import ImportedSolidFaceCandidateValidationResult
from .solid_bounds import ImportedSolidSpatialSummaryResult
from .solid_validation import ImportedSolidGeometryValidationResult
from .shell_topology import ImportedSolidShellTopologyResult


@dataclass(frozen=True)
class ImportedSolidGeometryAnalysisConfig:
    """Explicit tolerances forwarded to their owning geometry stages."""

    determinant_epsilon: float
    classification_epsilon: float
    position_epsilon: float
    polygon_epsilon: float
    volume_epsilon: float


@dataclass(frozen=True)
class ImportedSolidGeometryAnalysisResult:
    """All results reached by one ordered imported-solid analysis pipeline.

    ``plane_parse_result`` is deliberately opaque to Core because the parser
    result is owned by ``source.vmf_import``.  The Source orchestration stores
    the exact parser result here without making Core depend on Source.
    """

    imported_solid: ImportedSolid
    config: ImportedSolidGeometryAnalysisConfig
    plane_parse_result: Any
    intersection_candidate_result: SolidIntersectionCandidateResult | None
    candidate_classification_result: SolidCandidateClassificationBatchResult | None
    containment_result: SolidCandidateContainmentBatchResult | None
    containment_partition: SolidCandidateContainmentPartition | None
    position_grouping_result: SatisfyingCandidatePositionGroupingResult | None
    vertex_candidate_set: ImportedSolidVertexCandidateSet | None
    vertex_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet | None
    plane_incidence_set: ImportedSolidPlaneVertexCandidateIncidenceSet | None
    face_candidate_build_result: ImportedSolidFaceCandidateBuildResult | None
    face_validation_result: ImportedSolidFaceCandidateValidationResult | None
    shell_topology_result: ImportedSolidShellTopologyResult | None
    solid_validation_result: ImportedSolidGeometryValidationResult | None
    spatial_summary_result: ImportedSolidSpatialSummaryResult | None
    diagnostics: tuple[GeometryDiagnostic, ...]
    completed_all_stages: bool


__all__ = [
    "ImportedSolidGeometryAnalysisConfig",
    "ImportedSolidGeometryAnalysisResult",
]
