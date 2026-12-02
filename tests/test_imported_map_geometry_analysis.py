"""Focused PHA-C5B tests for all imported-solid orchestration."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

import source.vmf_import.map_analysis as map_analysis_module
from core.imported_map import (
    GeometryDiagnostic,
    ImportedEntity,
    ImportedMapGeometryDiagnosticCodeCount,
    ImportedMapScene,
    ImportedSolidOwnerKind,
    ImportedWorld,
    SourceRef,
)
from source.vmf_import import (
    ImportedSolidGeometryAnalysisConfig,
    analyze_imported_map_geometry,
    analyze_imported_solid_geometry,
)
from tests.test_imported_solid_geometry_analysis import (
    CUBE_PLANE_VALUES,
    _solid,
)


def _ref(section_name: str, object_id: str | None, *, line: int) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id=None,
        solid_id=None,
        side_id=None,
        occurrence=0,
        line_start=line,
        column_start=1,
        line_end=line,
        column_end=80,
    )


def _box_values(
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
) -> tuple[str, ...]:
    x0, y0, z0 = minimum
    x1, y1, z1 = maximum

    def plane(*points: tuple[float, float, float]) -> str:
        return " ".join(
            "(" + " ".join(str(coordinate) for coordinate in point) + ")"
            for point in points
        )

    return (
        plane((x0, y1, z1), (x1, y1, z1), (x1, y0, z1)),
        plane((x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
        plane((x0, y1, z1), (x0, y0, z1), (x0, y0, z0)),
        plane((x1, y1, z0), (x1, y0, z0), (x1, y0, z1)),
        plane((x1, y1, z1), (x0, y1, z1), (x0, y1, z0)),
        plane((x1, y0, z0), (x0, y0, z0), (x0, y0, z1)),
    )


def _box_solid(
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
):
    return _solid(_box_values(minimum, maximum))


def _entity(solids, *, entity_id: str | None, line: int) -> ImportedEntity:
    return ImportedEntity(
        entity_id=entity_id,
        properties=(),
        solids=tuple(solids),
        source_ref=_ref("entity", entity_id, line=line),
    )


def _scene(*, world_solids=(), entities=()) -> ImportedMapScene:
    return ImportedMapScene(
        world=ImportedWorld(
            world_id="world-1",
            properties=(),
            solids=tuple(world_solids),
            source_ref=_ref("world", "world-1", line=1),
        ),
        entities=tuple(entities),
        unsupported_sections=(),
    )


def _config() -> ImportedSolidGeometryAnalysisConfig:
    return ImportedSolidGeometryAnalysisConfig(
        determinant_epsilon=0.0,
        classification_epsilon=1e-9,
        position_epsilon=1e-9,
        polygon_epsilon=1e-9,
        volume_epsilon=1e-9,
    )


def test_empty_scene_has_zero_counts_and_no_bounds_or_diagnostics() -> None:
    scene = _scene()

    result = analyze_imported_map_geometry(scene, config=_config())

    assert result.imported_scene is scene
    assert result.solid_entries == ()
    assert result.map_bounds is None
    assert result.diagnostics == ()
    assert result.diagnostic_code_counts == ()
    assert result.world_solid_count == 0
    assert result.brush_entity_solid_count == 0
    assert result.solid_count == 0
    assert result.completed_pipeline_solid_count == 0
    assert result.spatial_summary_solid_count == 0
    assert result.closed_convex_non_degenerate_candidate_count == 0
    assert result.solids_with_diagnostics_count == 0
    assert result.bounds_contributing_solid_count == 0
    assert result.bounds_excluded_solid_count == 0
    assert result.bounds_cover_all_solids is False


def test_two_valid_cubes_produce_expected_map_bounds() -> None:
    cube_a = _box_solid((0, 0, 0), (128, 128, 128))
    cube_b = _box_solid((256, -64, 32), (320, 64, 96))
    scene = _scene(world_solids=(cube_a,), entities=(_entity((cube_b,), entity_id="e-1", line=20),))

    result = analyze_imported_map_geometry(scene, config=_config())

    assert result.solid_count == 2
    assert result.world_solid_count == 1
    assert result.brush_entity_solid_count == 1
    assert result.completed_pipeline_solid_count == 2
    assert result.spatial_summary_solid_count == 2
    assert result.closed_convex_non_degenerate_candidate_count == 2
    assert result.bounds_contributing_solid_count == 2
    assert result.bounds_excluded_solid_count == 0
    assert result.bounds_cover_all_solids is True
    assert result.diagnostics == ()
    assert result.map_bounds is not None
    assert result.map_bounds.minimum.x == 0
    assert result.map_bounds.minimum.y == -64
    assert result.map_bounds.minimum.z == 0
    assert result.map_bounds.maximum.x == 320
    assert result.map_bounds.maximum.y == 128
    assert result.map_bounds.maximum.z == 128
    assert result.map_bounds.size.x == 320
    assert result.map_bounds.size.y == 192
    assert result.map_bounds.size.z == 128
    assert result.map_bounds.center.x == 160
    assert result.map_bounds.center.y == 32
    assert result.map_bounds.center.z == 64


def test_scene_order_is_world_then_entity_then_solid_order() -> None:
    world_first, world_second = _solid(), _box_solid((200, 0, 0), (328, 128, 128))
    entity_a_first = _box_solid((400, 0, 0), (528, 128, 128))
    entity_a_second = _box_solid((600, 0, 0), (728, 128, 128))
    entity_b_first = _box_solid((800, 0, 0), (928, 128, 128))
    entity_a = _entity((entity_a_first, entity_a_second), entity_id="a", line=20)
    entity_b = _entity((entity_b_first,), entity_id="b", line=30)
    scene = _scene(
        world_solids=(world_first, world_second),
        entities=(entity_a, entity_b),
    )

    result = analyze_imported_map_geometry(scene, config=_config())

    assert [entry.analysis_index for entry in result.solid_entries] == [0, 1, 2, 3, 4]
    assert [entry.owner_kind for entry in result.solid_entries] == [
        ImportedSolidOwnerKind.WORLD,
        ImportedSolidOwnerKind.WORLD,
        ImportedSolidOwnerKind.BRUSH_ENTITY,
        ImportedSolidOwnerKind.BRUSH_ENTITY,
        ImportedSolidOwnerKind.BRUSH_ENTITY,
    ]
    assert [entry.entity_index for entry in result.solid_entries] == [None, None, 0, 0, 1]
    assert [entry.solid_index_within_owner for entry in result.solid_entries] == [0, 1, 0, 1, 0]
    assert [entry.imported_solid for entry in result.solid_entries] == [
        world_first,
        world_second,
        entity_a_first,
        entity_a_second,
        entity_b_first,
    ]
    assert result.solid_count == 5


def test_entities_without_solids_do_not_create_entries() -> None:
    entity_without_solids = _entity((), entity_id="empty", line=20)
    solid_entity = _entity((_solid(),), entity_id="solid-owner", line=30)

    result = analyze_imported_map_geometry(
        _scene(entities=(entity_without_solids, solid_entity)),
        config=_config(),
    )

    assert result.solid_count == 1
    assert result.brush_entity_solid_count == 1
    assert result.solid_entries[0].owner_entity is solid_entity
    assert result.solid_entries[0].entity_index == 1


def test_missing_and_duplicate_ids_remain_supported_and_distinguishable() -> None:
    missing = replace(
        _solid(),
        solid_id=None,
        source_ref=replace(_solid().source_ref, object_id=None, solid_id=None),
    )
    duplicate_a = _solid()
    duplicate_b = _solid()
    entity = _entity((missing, duplicate_a, duplicate_b), entity_id="same", line=20)

    result = analyze_imported_map_geometry(_scene(entities=(entity,)), config=_config())

    assert [entry.imported_solid for entry in result.solid_entries] == [missing, duplicate_a, duplicate_b]
    assert result.solid_entries[0].imported_solid.solid_id is None
    assert result.solid_entries[1].imported_solid.solid_id == result.solid_entries[2].imported_solid.solid_id
    assert [entry.solid_index_within_owner for entry in result.solid_entries] == [0, 1, 2]


def test_c5a_is_called_once_per_solid_in_map_order_with_same_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solids = (_solid(), _box_solid((256, 0, 0), (384, 128, 128)))
    entity = _entity((solids[1],), entity_id="e-1", line=20)
    scene = _scene(world_solids=(solids[0],), entities=(entity,))
    original = map_analysis_module.analyze_imported_solid_geometry
    seen: list[tuple[object, object]] = []

    def wrapped(solid, *, config):
        seen.append((solid, config))
        return original(solid, config=config)

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", wrapped)
    config = _config()
    result = analyze_imported_map_geometry(scene, config=config)

    assert [solid for solid, _ in seen] == list(solids)
    assert all(seen_config is config for _, seen_config in seen)
    assert result.config is config
    assert len(seen) == result.solid_count == 2


def test_map_orchestrator_does_not_call_individual_geometry_stages() -> None:
    source_path = map_analysis_module.__file__
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")
    forbidden = (
        "parse_imported_solid_planes",
        "enumerate_solid_plane_intersections",
        "classify_solid_intersection_candidates",
        "evaluate_solid_candidate_halfspace_containment",
        "group_satisfying_candidate_positions",
        "validate_imported_solid_face_candidates",
        "validate_imported_solid_shell_topology",
        "validate_imported_solid_convexity_and_volume",
        "compute_imported_solid_spatial_summary",
    )
    assert all(name not in source for name in forbidden)
    assert "analyze_imported_solid_geometry" in source


def test_normal_failures_do_not_stop_later_solids_or_create_synthetic_diagnostics() -> None:
    valid_a = _solid()
    open_solid = _solid(CUBE_PLANE_VALUES[:-1])
    parse_failure = _solid((CUBE_PLANE_VALUES[0], None, *CUBE_PLANE_VALUES[2:]))
    valid_b = _box_solid((256, -64, 32), (320, 64, 96))
    scene = _scene(world_solids=(valid_a, open_solid, parse_failure, valid_b))

    result = analyze_imported_map_geometry(scene, config=_config())

    assert len(result.solid_entries) == 4
    assert result.spatial_summary_solid_count == 2
    assert result.bounds_contributing_solid_count == 2
    assert result.bounds_excluded_solid_count == 2
    assert result.bounds_cover_all_solids is False
    assert result.solid_entries[0].analysis.completed_all_stages
    assert result.solid_entries[3].analysis.completed_all_stages
    assert result.solid_entries[1].analysis.spatial_summary_result is not None
    assert result.solid_entries[1].analysis.spatial_summary_result.summary is None
    assert result.solid_entries[2].analysis.plane_parse_result.plane_set is None
    assert result.diagnostics
    assert any(
        diagnostic.source_ref == parse_failure.sides[1].source_ref
        for diagnostic in result.diagnostics
    )
    assert all("MAP_" not in diagnostic.code for diagnostic in result.diagnostics)


def test_structural_value_error_propagates_without_partial_map_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = map_analysis_module.analyze_imported_solid_geometry
    expected = ValueError("structural corruption")
    calls = []

    def fail_on_second(solid, *, config):
        calls.append(solid)
        if len(calls) == 2:
            raise expected
        return original(solid, config=config)

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", fail_on_second)
    with pytest.raises(ValueError) as raised:
        analyze_imported_map_geometry(
            _scene(world_solids=(_solid(), _box_solid((256, 0, 0), (384, 128, 128)))),
            config=_config(),
        )

    assert raised.value is expected
    assert len(calls) == 2


def test_exact_solid_owner_and_c5a_result_objects_are_retained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solid = _solid()
    entity = _entity((solid,), entity_id="owner", line=20)
    scene = _scene(entities=(entity,))
    original = map_analysis_module.analyze_imported_solid_geometry
    captured = {}

    def wrapped(imported_solid, *, config):
        analysis = original(imported_solid, config=config)
        captured["analysis"] = analysis
        return analysis

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", wrapped)
    result = analyze_imported_map_geometry(scene, config=_config())

    entry = result.solid_entries[0]
    assert entry.imported_solid is solid
    assert entry.owner_entity is entity
    assert entry.analysis is captured["analysis"]
    assert result.imported_scene.world is scene.world
    assert result.imported_scene.entities[0] is entity


def test_no_spatial_summaries_produce_no_bounds() -> None:
    scene = _scene(
        world_solids=(
            _solid(CUBE_PLANE_VALUES[:-1]),
            _solid((CUBE_PLANE_VALUES[0], None, *CUBE_PLANE_VALUES[2:])),
        )
    )

    result = analyze_imported_map_geometry(scene, config=_config())

    assert result.solid_count == 2
    assert result.spatial_summary_solid_count == 0
    assert result.map_bounds is None
    assert result.bounds_contributing_solid_count == 0
    assert result.bounds_excluded_solid_count == 2
    assert result.bounds_cover_all_solids is False


def test_one_summary_reproduces_existing_solid_bounds_and_negative_coordinates() -> None:
    solid = _box_solid((-200.5, -300.25, -10.125), (-72.5, -172.25, 117.875))

    result = analyze_imported_map_geometry(_scene(world_solids=(solid,)), config=_config())

    assert result.map_bounds is not None
    assert result.map_bounds.minimum.x == -200.5
    assert result.map_bounds.minimum.y == -300.25
    assert result.map_bounds.minimum.z == -10.125
    assert result.map_bounds.maximum.x == -72.5
    assert result.map_bounds.maximum.y == -172.25
    assert result.map_bounds.maximum.z == 117.875
    assert result.map_bounds.size.x == 128
    assert result.map_bounds.size.y == 128
    assert result.map_bounds.size.z == 128
    assert result.bounds_cover_all_solids is True


def test_partial_summaries_are_explicitly_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _solid()
    second = _box_solid((256, 0, 0), (384, 128, 128))
    original = map_analysis_module.analyze_imported_solid_geometry

    def only_first_summary(solid, *, config):
        analysis = original(solid, config=config)
        if solid is second:
            assert analysis.spatial_summary_result is not None
            return replace(
                analysis,
                spatial_summary_result=replace(
                    analysis.spatial_summary_result,
                    summary=None,
                ),
            )
        return analysis

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", only_first_summary)
    result = analyze_imported_map_geometry(
        _scene(world_solids=(first, second)),
        config=_config(),
    )

    assert result.map_bounds is not None
    assert result.map_bounds.minimum.x == 0
    assert result.map_bounds.maximum.x == 128
    assert result.spatial_summary_solid_count == 1
    assert result.bounds_contributing_solid_count == 1
    assert result.bounds_excluded_solid_count == 1
    assert result.bounds_cover_all_solids is False


def test_bounds_union_uses_only_existing_c4e_summaries() -> None:
    first = _box_solid((-64, -64, -64), (64, 64, 64))
    second = _box_solid((128, -32, 16), (192, 32, 48))

    result = analyze_imported_map_geometry(
        _scene(world_solids=(first, second)),
        config=_config(),
    )

    assert result.map_bounds is not None
    assert result.map_bounds.minimum.x == -64
    assert result.map_bounds.minimum.y == -64
    assert result.map_bounds.minimum.z == -64
    assert result.map_bounds.maximum.x == 192
    assert result.map_bounds.maximum.y == 64
    assert result.map_bounds.maximum.z == 64


def test_diagnostics_flatten_in_solid_order_without_global_deduplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solids = (_solid(), _box_solid((256, 0, 0), (384, 128, 128)))
    scene = _scene(world_solids=solids)
    original = map_analysis_module.analyze_imported_solid_geometry
    shared = GeometryDiagnostic("SHARED", "error", "same", None)
    second_only = GeometryDiagnostic("SECOND", "warning", "second", None)
    calls = 0

    def with_diagnostics(solid, *, config):
        nonlocal calls
        calls += 1
        analysis = original(solid, config=config)
        diagnostics = (shared,) if calls == 1 else (shared, second_only)
        return replace(analysis, diagnostics=diagnostics)

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", with_diagnostics)
    result = analyze_imported_map_geometry(scene, config=_config())

    assert result.diagnostics == (shared, shared, second_only)
    assert result.diagnostic_code_counts == (
        ImportedMapGeometryDiagnosticCodeCount("SHARED", 2),
        ImportedMapGeometryDiagnosticCodeCount("SECOND", 1),
    )
    assert result.solids_with_diagnostics_count == 2


def test_count_invariants_follow_retained_c5a_results() -> None:
    valid = _solid()
    open_solid = _solid(CUBE_PLANE_VALUES[:-1])
    parse_failure = _solid((CUBE_PLANE_VALUES[0], None, *CUBE_PLANE_VALUES[2:]))
    result = analyze_imported_map_geometry(
        _scene(world_solids=(valid, open_solid, parse_failure)),
        config=_config(),
    )

    assert result.solid_count == len(result.solid_entries)
    assert result.solid_count == result.world_solid_count + result.brush_entity_solid_count
    assert result.completed_pipeline_solid_count == sum(
        entry.analysis.completed_all_stages for entry in result.solid_entries
    )
    assert result.spatial_summary_solid_count == sum(
        entry.analysis.spatial_summary_result is not None
        and entry.analysis.spatial_summary_result.summary is not None
        for entry in result.solid_entries
    )
    assert result.closed_convex_non_degenerate_candidate_count == sum(
        entry.analysis.solid_validation_result is not None
        and entry.analysis.solid_validation_result.validation is not None
        and entry.analysis.solid_validation_result.validation.forms_closed_convex_non_degenerate_solid_candidate
        for entry in result.solid_entries
    )
    assert result.solids_with_diagnostics_count == sum(
        bool(entry.analysis.diagnostics) for entry in result.solid_entries
    )


def test_manual_c5a_traversal_parity_and_input_read_only() -> None:
    first = _solid()
    second = _box_solid((256, -64, 32), (320, 64, 96))
    entity = _entity((second,), entity_id="entity-1", line=20)
    scene = _scene(world_solids=(first,), entities=(entity,))
    before = scene
    config = _config()
    manual_analyses = tuple(
        analyze_imported_solid_geometry(solid, config=config)
        for solid in (first, second)
    )

    result = analyze_imported_map_geometry(scene, config=config)

    assert tuple(entry.analysis for entry in result.solid_entries) == manual_analyses
    assert result.diagnostics == tuple(
        diagnostic
        for analysis in manual_analyses
        for diagnostic in analysis.diagnostics
    )
    assert result.imported_scene is before
    assert scene.world.solids == (first,)
    assert scene.entities[0].solids == (second,)


def test_map_result_and_diagnostic_count_models_are_immutable_and_deterministic() -> None:
    scene = _scene(world_solids=(_solid(),))
    config = _config()
    first = analyze_imported_map_geometry(scene, config=config)
    second = analyze_imported_map_geometry(scene, config=config)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.solid_count = 4  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        ImportedMapGeometryDiagnosticCodeCount("X", 1).count = 2  # type: ignore[misc]


def test_entity_coordinates_are_used_without_origin_transformation() -> None:
    solid = _box_solid((256, -64, 32), (320, 64, 96))
    entity = _entity((solid,), entity_id="translated-looking", line=20)

    result = analyze_imported_map_geometry(_scene(entities=(entity,)), config=_config())

    assert result.map_bounds is not None
    assert result.map_bounds.minimum.x == 256
    assert result.map_bounds.minimum.y == -64
    assert result.map_bounds.minimum.z == 32
    assert result.map_bounds.maximum.x == 320
    assert result.map_bounds.maximum.y == 64
    assert result.map_bounds.maximum.z == 96
