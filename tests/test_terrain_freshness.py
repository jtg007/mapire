"""Problem B regression: terrain-relevant core commands must invalidate stale terrain.

The freshness rule lives in the core command layer (``core.commands`` clears
the retained ``TerrainResult`` whenever generation inputs change), so direct
headless use gets the same protection as the GUI controller.  Exports reject
a non-committed ``TerrainResult`` instead of regenerating silently.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from core import (
    AddJunction,
    AddResource,
    AddRoute,
    AddRouteWithConnections,
    Base,
    Faction,
    GridSampling,
    History,
    Junction,
    MoveJunction,
    MoveResource,
    MoveRoute,
    Point2D,
    ProjectState,
    RemoveJunction,
    RemoveResource,
    RemoveRoute,
    ReplaceTerrainWorkflow,
    Resource,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    SetBase,
    SetMapDimensions,
    SetMinimapSettings,
    SetSeed,
    SetTerrainAnalysisSettings,
    SetTerrainSettings,
    TerrainAnalysisSettings,
    TerrainSettings,
    TerrainStyle,
    UpdateRoute,
    ensure_valid,
    generate_terrain,
    load_project,
    save_project,
)
from source import (
    SourceExportError,
    SourceExportSettings,
    build_empires_starter_document,
    build_vmf_document,
)

from .fixtures.project import phase1_project


def _committed_state() -> tuple[History, object]:
    """Return a headless history with freshly committed canyon terrain."""

    base = replace(
        phase1_project(),
        map_name="freshness_fixture",
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON, terrain_height_hu=512.0),
    )
    history = History(ensure_valid(base))
    terrain = generate_terrain(history.state, sampling=GridSampling(9, 7))
    history.execute(ReplaceTerrainWorkflow(replace(history.state, terrain_result=None), terrain))
    assert history.state.terrain_result is not None
    return history, terrain


def _settings() -> SourceExportSettings:
    return SourceExportSettings(
        power=2,
        tiles_x=1,
        tiles_y=1,
        base_brush_depth_hu=64.0,
        material="dev/dev_measuregeneric01",
    )


def test_route_width_change_invalidates_committed_terrain() -> None:
    history, terrain = _committed_state()
    route = next(r for r in history.state.routes if r.route_id == "route-main")

    after = history.execute(UpdateRoute(replace(route, width_hu=route.width_hu + 256.0)))

    assert after.terrain_result is None
    ensure_valid(after)  # the cleared state itself stays valid
    # At production-like resolution the widened corridor changes the surface.
    assert generate_terrain(after, sampling=GridSampling(65, 33)) != terrain


def test_starter_and_normal_export_reject_stale_terrain_result() -> None:
    history, terrain = _committed_state()
    route = next(r for r in history.state.routes if r.route_id == "route-main")
    stale_state = history.execute(UpdateRoute(replace(route, width_hu=route.width_hu + 256.0)))
    assert stale_state.terrain_result is None

    with pytest.raises(SourceExportError, match="stale_terrain_result"):
        build_vmf_document(stale_state, terrain, _settings())
    assert stale_state.terrain_result is None  # no silent regeneration

    starter = build_empires_starter_document(stale_state, terrain)
    assert not starter.success


def test_committed_terrain_exports_on_both_paths() -> None:
    history, _ = _committed_state()
    state = history.state
    assert state.terrain_result is not None

    document = build_vmf_document(state, state.terrain_result, _settings())
    assert len(document.world.solids) == 1

    starter = build_empires_starter_document(state, state.terrain_result)
    assert starter.success or starter.diagnostics


@pytest.mark.parametrize(
    "make_command",
    [
        lambda s: SetBase(Base(Faction.BE, s.be_base.x + 100.0, s.be_base.y)),
        lambda s: AddResource(Resource("fresh-res", 0.0, 0.0)),
        lambda s: RemoveResource("resource-1"),
        lambda s: MoveResource("resource-1", -1400.0, -500.0),
        lambda s: RemoveRoute("route-side-north"),
        lambda s: MoveRoute("route-side-north", 50.0, 0.0),
        lambda s: AddRoute(
            Route("fresh-route", RouteType.SIDE, (Point2D(-3000, 0), Point2D(3000, 0)), 256.0)
        ),
        lambda s: AddJunction(Junction("fresh-junction", 100.0, 100.0)),
        lambda s: SetMapDimensions(s.map_width_hu + 512.0, s.map_height_hu),
        lambda s: SetSeed(s.seed + 1),
        lambda s: SetTerrainSettings(replace(s.terrain_settings, terrain_height_hu=1024.0)),
    ],
    ids=[
        "set-base",
        "add-resource",
        "remove-resource",
        "move-resource",
        "remove-route",
        "move-route",
        "add-route",
        "add-junction",
        "map-dimensions",
        "seed",
        "terrain-settings",
    ],
)
def test_terrain_relevant_commands_invalidate(make_command) -> None:
    history, _ = _committed_state()
    try:
        command = make_command(history.state)
    except StopIteration:
        pytest.skip("fixture lacks a junction for this variant")
    after = history.execute(command)
    assert after.terrain_result is None


def test_moving_a_committed_junction_invalidates() -> None:
    base = replace(
        phase1_project(), junctions=(Junction("pinned", 0.0, 0.0),)
    )
    history = History(ensure_valid(base))
    terrain = generate_terrain(history.state, sampling=GridSampling(9, 7))
    history.execute(ReplaceTerrainWorkflow(replace(history.state, terrain_result=None), terrain))
    moved = history.execute(MoveJunction("pinned", 400.0, -300.0))
    assert moved.terrain_result is None
    assert history.undo().terrain_result == terrain


def test_unreferenced_junction_commands_invalidate_conservatively() -> None:
    history, _ = _committed_state()
    with_junction = history.execute(AddJunction(Junction("loose", 2000.0, 1500.0)))
    assert with_junction.terrain_result is None

    history2, _ = _committed_state()
    committed_with_junction = replace(
        history2.state, junctions=history2.state.junctions + (Junction("loose", 2000.0, 1500.0),)
    )
    history3 = History(ensure_valid(committed_with_junction))
    terrain = generate_terrain(history3.state, sampling=GridSampling(9, 7))
    history3.execute(ReplaceTerrainWorkflow(replace(history3.state, terrain_result=None), terrain))
    removed = history3.execute(RemoveJunction("loose"))
    assert removed.terrain_result is None


def test_non_generation_edits_preserve_committed_terrain() -> None:
    history, terrain = _committed_state()

    after_minimap = history.execute(SetMinimapSettings(640, 480))
    assert after_minimap.terrain_result == terrain

    after_analysis = history.execute(
        SetTerrainAnalysisSettings(TerrainAnalysisSettings(max_slope_degrees=30.0))
    )
    assert after_analysis.terrain_result == terrain


def test_undo_redo_restore_freshness_consistently() -> None:
    history, terrain = _committed_state()
    route = next(r for r in history.state.routes if r.route_id == "route-main")
    history.execute(UpdateRoute(replace(route, width_hu=route.width_hu + 256.0)))
    assert history.state.terrain_result is None

    assert history.undo().terrain_result == terrain
    assert history.redo().terrain_result is None
    assert history.undo().terrain_result == terrain


def test_save_load_preserves_freshness_without_resurrection(tmp_path) -> None:
    history, terrain = _committed_state()
    route = next(r for r in history.state.routes if r.route_id == "route-main")
    stale = history.execute(UpdateRoute(replace(route, width_hu=route.width_hu + 256.0)))

    fresh_path = tmp_path / "fresh.tgv2.json"
    save_project(history.undo(), fresh_path)
    assert load_project(fresh_path).terrain_result == terrain

    stale_path = tmp_path / "stale.tgv2.json"
    save_project(stale, stale_path)
    reloaded = load_project(stale_path)
    assert reloaded.terrain_result is None
    with pytest.raises(SourceExportError, match="stale_terrain_result"):
        build_vmf_document(reloaded, terrain, _settings())


def test_branch_attachment_invalidates_through_core_history() -> None:
    history, _ = _committed_state()
    target = next(r for r in history.state.routes if r.route_id == "route-main")
    # Branching requires explicit endpoints; authoring them is itself a
    # terrain-relevant edit, so recommit before attaching the branch.
    connected = replace(
        target,
        start_endpoint=RouteEndpoint.base(Faction.BE),
        end_endpoint=RouteEndpoint.base(Faction.NF),
    )
    history.execute(UpdateRoute(connected))
    assert history.state.terrain_result is None
    fresh = generate_terrain(history.state, sampling=GridSampling(9, 7))
    history.execute(ReplaceTerrainWorkflow(replace(history.state, terrain_result=None), fresh))
    target = next(r for r in history.state.routes if r.route_id == "route-main")
    midpoint = target.points[len(target.points) // 2]
    command = AddRouteWithConnections(
        "branch",
        RouteType.SIDE,
        (midpoint, Point2D(midpoint.x, midpoint.y + 800.0)),
        256.0,
        RouteAttachment(target.route_id, midpoint),
        RouteEndpoint.base(Faction.NF),
    )
    after = history.execute(command)
    assert after.terrain_result is None
    assert any(r.route_id == "branch" for r in after.routes)


def test_no_automatic_regeneration_on_export() -> None:
    history, terrain = _committed_state()
    route = next(r for r in history.state.routes if r.route_id == "route-main")
    stale = history.execute(UpdateRoute(replace(route, width_hu=route.width_hu + 256.0)))

    with pytest.raises(SourceExportError, match="stale_terrain_result"):
        build_vmf_document(stale, terrain, _settings())
    # The failed export leaves the state untouched: still no terrain, and the
    # only way back is the explicit generation workflow.
    assert history.state.terrain_result is None
    fresh = generate_terrain(history.state, sampling=GridSampling(9, 7))
    recommitted = history.execute(
        ReplaceTerrainWorkflow(replace(history.state, terrain_result=None), fresh)
    )
    assert recommitted.terrain_result == fresh
    assert len(build_vmf_document(recommitted, fresh, _settings()).world.solids) == 1


def test_controller_draft_keeps_snapshot_until_commit() -> None:
    pytest.importorskip("PySide6.QtCore", reason="GUI controller needs Qt")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ui.project_controller import ProjectController

    base = replace(
        phase1_project(),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON, terrain_height_hu=512.0),
    )
    controller = ProjectController(ensure_valid(base))
    terrain = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    controller.commit_terrain_workflow(controller.generation_state, terrain)
    assert controller.state.terrain_result == terrain

    route = next(r for r in controller.state.routes if r.route_id == "route-main")
    controller.update_route(replace(route, width_hu=route.width_hu + 256.0))

    # Single-stack history updates state immediately (clearing state.terrain_result)
    # while retaining the last generated snapshot for viewport preview until commit.
    assert controller.state.terrain_result is None
    assert controller.terrain_result == terrain
    assert controller.terrain_generation_pending
    with pytest.raises(SourceExportError, match="stale_terrain_result"):
        build_vmf_document(controller.state, terrain, _settings())

    controller.undo()  # discards the draft
    assert not controller.terrain_generation_pending
    assert controller.state.terrain_result == terrain
    assert len(build_vmf_document(controller.state, terrain, _settings()).world.solids) == 1
