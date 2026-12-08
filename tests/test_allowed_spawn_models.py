"""Domain & headless UI tests for per-map Allowed Spawn Models filtering."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import (
    ALLOWED_SPAWN_PROP_KINDS,
    AllowedSpawnModels,
    ManualProp,
    MapZone,
    MapZoneKind,
    Point2D,
    PropZone,
    PropZoneKind,
    ReplaceTerrain,
    SetAllowedSpawnModels,
    generate_terrain,
    load_project,
    project_from_dict,
    project_to_dict,
    validate_project_state,
)
from core.errors import SerializationError
from core.props import PropPlacement, all_prop_placements
from source import EmpiresStarterProfile, build_empires_starter_document
from source.preview_assets import resolve_prop_instances
from source.prop_catalog import (
    ECOLOGY_TREE_CLUSTER_MODELS,
    build_prop_entities,
    resolve_prop_model,
    resolve_prop_model_or_none,
)
from source.vmf.ids import DeterministicIdAllocator
from ui.appearance_worker import appearance_prop_key
from ui.project_controller import ProjectController

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Persistence, backwards compatibility, and validation
# ---------------------------------------------------------------------------

def test_allowed_spawn_models_json_roundtrip_and_legacy_defaults() -> None:
    base = load_project(EXAMPLE)
    assert base.allowed_spawn_models.is_default()
    default_payload = project_to_dict(base)
    assert "allowed_spawn_models" not in default_payload

    # Older JSON without the field loads cleanly with default unfiltered settings
    reloaded_default = project_from_dict(default_payload)
    assert reloaded_default.allowed_spawn_models == AllowedSpawnModels()
    assert reloaded_default.allowed_spawn_models.is_default()

    # Non-default selection (including explicitly empty lists -> 0 props) roundtrips losslessly
    custom = AllowedSpawnModels(
        cliff_rock=("canyonrocks/rockcliff_cluster01b@skin2", "canyonrocks/rockcliff_cluster02a@skin2"),
        rock_large=(),
        rock_medium=(),
        bush=("common/props_foliage/lake/ferna",),
    )
    updated = SetAllowedSpawnModels(custom).apply(base)
    payload = project_to_dict(updated)
    assert payload["allowed_spawn_models"] == {
        "cliff_rock": ["canyonrocks/rockcliff_cluster01b@skin2", "canyonrocks/rockcliff_cluster02a@skin2"],
        "rock_large": [],
        "rock_medium": [],
        "bush": ["common/props_foliage/lake/ferna"],
    }
    reloaded = project_from_dict(payload)
    assert reloaded.allowed_spawn_models == custom
    assert reloaded.allowed_spawn_models.is_kind_disabled("rock_large")
    assert reloaded.allowed_spawn_models.is_kind_disabled("rock_medium")
    assert not reloaded.allowed_spawn_models.is_kind_disabled("cliff_rock")
    assert reloaded.allowed_spawn_models.models_for_kind("tree") is None


def test_allowed_spawn_models_rejects_banned_and_unknown_keys() -> None:
    base = load_project(EXAMPLE)
    bad = replace(
        base,
        allowed_spawn_models=AllowedSpawnModels(
            cliff_rock=("canyonrocks/rockcliff_cluster01b@skin0",),
            tree=("common/props_foliage/trees/lighttree04a",),
        ),
    )
    issues = validate_project_state(bad)
    codes = {i.code for i in issues}
    assert "invalid_model_id" in codes

    payload = project_to_dict(base)
    payload["allowed_spawn_models"] = {"unknown_kind": []}
    with pytest.raises(SerializationError):
        project_from_dict(payload)


# ---------------------------------------------------------------------------
# 2. Generator filtering, 0-selected edge case, and Preview = Export parity
# ---------------------------------------------------------------------------

def test_zero_selected_models_spawns_zero_procedural_props_without_crashing() -> None:
    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    field = terrain.heightfield
    committed = ReplaceTerrain(terrain).apply(base)

    # Disable every single procedural prop kind (0 models allowed across all 6 kinds)
    all_off = AllowedSpawnModels(**{kind: () for kind in ALLOWED_SPAWN_PROP_KINDS})
    disabled_state = SetAllowedSpawnModels(all_off).apply(committed)

    assert all_prop_placements(disabled_state, field) == ()
    for kind in ALLOWED_SPAWN_PROP_KINDS:
        assert resolve_prop_model_or_none(kind, 39043, allowed_spawn_models=all_off) is None
        # Non-optional resolve_prop_model must also never crash with ZeroDivisionError
        fallback = resolve_prop_model(kind, 39043, allowed_spawn_models=all_off)
        assert fallback.model.endswith(".mdl")

    # Defensive guard: even raw placements passed directly to build_prop_entities / resolve_prop_instances skip cleanly
    raw = (
        PropPlacement("cliff_rock", 39043, 0.0, 0.0, 45.0, "cliff"),
        PropPlacement("rock_large", 32794, 200.0, 0.0, 90.0, "talus"),
        PropPlacement("tree", 0, -200.0, 0.0, 15.0, "plateau"),
    )
    entities = build_prop_entities(
        raw,
        field,
        DeterministicIdAllocator(),
        ecology="temperate_canyon",
        include_lighting_origins=False,
        allowed_spawn_models=all_off,
    )
    assert entities == ()
    preview = resolve_prop_instances(
        disabled_state,
        field,
        EmpiresStarterProfile(prop_density=1.0),
        raw,
    )
    assert preview == ()

    # Defensive guard: allow-list containing only banned entries also skips cleanly without ZeroDivisionError
    only_banned = AllowedSpawnModels(tree=("common/props_foliage/trees/lighttree04a",))
    assert resolve_prop_model_or_none("tree", 0, allowed_spawn_models=only_banned) is None


def test_cliff_rocks_only_and_subset_filtering_preview_equals_export() -> None:
    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    field = terrain.heightfield
    committed = ReplaceTerrain(terrain).apply(base)

    # Real user scenario ("emp_wanderfault"): allow only 2 specific Cliff Rocks, 0 Boulders, 1 Tree model
    chosen_cliffs = (
        "canyonrocks/rockcliff_cluster01b@skin2",
        "canyonrocks/rockcliff_cluster02a@skin2",
    )
    chosen_tree = ("custom/rappe/props_foliage/trees/rappe_pine01",)
    filtered = SetAllowedSpawnModels(
        AllowedSpawnModels(
            cliff_rock=chosen_cliffs,
            rock_large=(),
            rock_medium=(),
            tree=chosen_tree,
        )
    ).apply(committed)

    placements = all_prop_placements(filtered, field)
    assert any(p.kind_id == "cliff_rock" for p in placements)
    assert not any(p.kind_id in ("rock_large", "rock_medium") for p in placements)

    profile = EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=False)
    preview = resolve_prop_instances(filtered, field, profile, placements)
    entities = [
        e
        for e in build_prop_entities(
            placements,
            field,
            DeterministicIdAllocator(),
            ecology="temperate_canyon",
            include_lighting_origins=False,
            category_models=filtered.prop_category_models,
            allowed_spawn_models=filtered.allowed_spawn_models,
            catalog_version=filtered.prop_catalog_version,
        )
        if e.classname == "prop_static"
    ]
    assert len(preview) == len(entities) == len(placements)

    expected_cliff_mdls = {
        "models/canyonrocks/rockcliff_cluster01b.mdl",
        "models/canyonrocks/rockcliff_cluster02a.mdl",
    }
    cluster_mdls = {m.model for ms in ECOLOGY_TREE_CLUSTER_MODELS.values() for m in ms}
    for placement, inst, ent in zip(placements, preview, entities, strict=True):
        kv = dict(ent.properties)
        assert inst.model_path == kv["model"]
        assert str(inst.skin) == kv["skin"]
        if placement.kind_id == "cliff_rock":
            assert inst.model_path in expected_cliff_mdls
            assert inst.skin == 2
        if placement.kind_id == "tree":
            assert inst.model_path == "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl"
            assert inst.model_path not in cluster_mdls

    # Starter VMF export also excludes disabled boulders and honors subset allow-list
    doc = build_empires_starter_document(filtered, terrain, profile).require_document()
    exported_mdls = {dict(e.properties)["model"] for e in doc.entities if e.classname == "prop_static"}
    assert not any("rocklarge_" in m or "rockmedium_" in m for m in exported_mdls)
    assert exported_mdls & expected_cliff_mdls


# ---------------------------------------------------------------------------
# 3. Non-destructive update on existing maps (terrain/routes/zones/manual_props) + Undo/Redo
# ---------------------------------------------------------------------------

def test_changing_allowed_spawn_models_is_non_destructive_and_supports_undo_redo() -> None:
    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    # Simulate hand-sculpted heightfield modification
    sculpted_vals = terrain.heightfield.values.copy()
    sculpted_vals[32, 32] += 180.0
    sculpted_terrain = replace(
        terrain,
        heightfield=replace(terrain.heightfield, values=sculpted_vals),
    )

    manual_boulder = ManualProp("manual-boulder-1", "rock_large", 400.0, -400.0, 25.0, variant=32794)
    pzone = PropZone(
        "pz-1",
        PropZoneKind.ROCK,
        (Point2D(-600.0, -600.0), Point2D(-200.0, -600.0), Point2D(-200.0, -200.0)),
    )
    mzone = MapZone(
        "mz-1",
        next(iter(MapZoneKind)),
        (Point2D(200.0, 200.0), Point2D(600.0, 200.0), Point2D(600.0, 600.0)),
    )
    initial = replace(
        base,
        terrain_result=sculpted_terrain,
        manual_props=(manual_boulder,),
        prop_zones=(pzone,),
        map_zones=(mzone,),
    )
    ctrl = ProjectController(initial)
    before_placements = ctrl.prop_placements()
    assert any(p.kind_id == "rock_large" and p.zone != "manual" for p in before_placements)
    assert any(p.placement_id == "manual-boulder-1" for p in before_placements)

    # Disable all procedural boulders (rock_large + rock_medium)
    ctrl.set_allowed_spawn_models(AllowedSpawnModels(rock_large=(), rock_medium=()))

    # Terrain (hand-sculpted!), routes, zones, and manual_props MUST remain 100% untouched
    assert ctrl.state.terrain_result is sculpted_terrain
    assert np.array_equal(ctrl.state.terrain_result.heightfield.values, sculpted_vals)
    assert ctrl.state.routes == initial.routes
    assert ctrl.state.prop_zones == initial.prop_zones
    assert ctrl.state.map_zones == initial.map_zones
    assert ctrl.state.manual_props == (manual_boulder,)

    after_placements = ctrl.prop_placements()
    # Zero procedural rock_large / rock_medium remain, while manual_boulder survives intact!
    assert not any(p.kind_id in ("rock_large", "rock_medium") and p.zone != "manual" for p in after_placements)
    assert any(p.placement_id == "manual-boulder-1" and p.zone == "manual" for p in after_placements)

    # Manual boulder also survives in 3D preview and VMF export
    profile = EmpiresStarterProfile(prop_density=1.0)
    preview = resolve_prop_instances(ctrl.state, sculpted_terrain.heightfield, profile, after_placements)
    assert any(abs(inst.x - 400.0) < 1e-3 and abs(inst.y + 400.0) < 1e-3 for inst in preview)

    # Undo restores procedural boulders; Redo strips them again cleanly
    ctrl.undo()
    assert ctrl.state.allowed_spawn_models.is_default()
    assert ctrl.state.terrain_result is sculpted_terrain
    assert any(p.kind_id == "rock_large" and p.zone != "manual" for p in ctrl.prop_placements())

    ctrl.redo()
    assert ctrl.state.allowed_spawn_models.is_kind_disabled("rock_large")
    assert not any(p.kind_id == "rock_large" and p.zone != "manual" for p in ctrl.prop_placements())
    assert any(p.placement_id == "manual-boulder-1" for p in ctrl.prop_placements())


# ---------------------------------------------------------------------------
# 4. Headless UI workflow & architectural boundary check
# ---------------------------------------------------------------------------

def test_allowed_spawn_models_widget_has_zero_source_imports() -> None:
    widget_path = REPO_ROOT / "ui" / "allowed_spawn_models_widget.py"
    tree = ast.parse(widget_path.read_text(encoding="utf-8"), filename=str(widget_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in {"source", "tools"}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".", 1)[0] not in {"source", "tools"}


def test_allowed_spawn_models_ui_workflow_undo_redo_and_cache_invalidation() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.terrain_panel import TerrainWorkflowPanel

    _app = QApplication.instance() or QApplication([])

    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    manual = ManualProp("mp-keep", "rock_large", 300.0, 300.0, 0.0, variant=0)
    ctrl = ProjectController(replace(base, terrain_result=terrain, manual_props=(manual,)))

    panel = TerrainWorkflowPanel(ctrl)
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)

    simple_w = panel.simple_panel.allowed_spawn_models_widget
    expert_w = panel.settings_panel.allowed_spawn_models_widget

    # Compact & collapsed by default
    assert not simple_w.is_expanded()
    assert simple_w.body_frame.isHidden()
    assert "All default" in simple_w.toggle_button.text()
    assert "All default" in expert_w.toggle_button.text()

    # Expand and verify clear Cliff Rock vs Boulder labels
    simple_w.toggle_button.click()
    assert simple_w.is_expanded()
    assert not simple_w.body_frame.isHidden()
    cliff_cb = simple_w.checkbox_for("cliff_rock", "canyonrocks/rockcliff_cluster01b@skin2")
    boulder_cb = simple_w.checkbox_for("rock_large", "common/props_foliage/lake/rocklarge_a")
    assert cliff_cb is not None and "Cliff Rock" in cliff_cb.text()
    assert boulder_cb is not None and "Large Boulder" in boulder_cb.text()

    # Disable all Large Boulders and Small Boulders via quick None toggles
    simple_w.set_kind_all("rock_large", False)
    simple_w.set_kind_all("rock_medium", False)
    assert ctrl.state.allowed_spawn_models.is_kind_disabled("rock_large")
    assert ctrl.state.allowed_spawn_models.is_kind_disabled("rock_medium")
    assert ctrl.state.allowed_spawn_models.models_for_kind("cliff_rock") is None
    assert ctrl.state.terrain_result is terrain
    assert ctrl.state.manual_props == (manual,)

    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Rocks: 4/10" in simple_w.toggle_button.text()
    assert "Rocks: 4/10" in expert_w.toggle_button.text()

    # Disable entire Rocks group in 1 click -> 0 procedural rocks, summary shows Rocks: Off
    simple_w.set_group_all("rocks", False)
    assert ctrl.state.allowed_spawn_models.is_kind_disabled("cliff_rock")
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Rocks: Off" in simple_w.toggle_button.text()

    # Reset restores defaults
    simple_w.reset_all()
    assert ctrl.state.allowed_spawn_models.is_default()
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "All default" in simple_w.toggle_button.text()

    # Undo restores previous filtered state cleanly
    ctrl.undo()
    assert ctrl.state.allowed_spawn_models.is_kind_disabled("cliff_rock")
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Rocks: Off" in simple_w.toggle_button.text()

    # MainWindow 3D scene key and 2D appearance_prop_key both invalidate when allowed_spawn_models changes
    win = MainWindow(ProjectController(replace(base, terrain_result=terrain)), settings=None, game_dir=None)
    try:
        win._ensure_viewport_3d()
        win._sync_viewport_3d_scene()
        scene_key_before = win.session.last_synced_viewport_3d_key
        app_key_before = appearance_prop_key(win.controller.state)

        win.controller.set_allowed_spawn_models(AllowedSpawnModels(rock_large=(), rock_medium=()))
        win._sync_viewport_3d_scene()
        assert win.session.last_synced_viewport_3d_key != scene_key_before
        assert appearance_prop_key(win.controller.state) != app_key_before
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()
