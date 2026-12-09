"""Domain & headless UI tests for per-map Allowed Spawn Models filtering."""

from __future__ import annotations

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
    TerrainStyle,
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
# 4. Non-Canyon biomes (Coast / Highlands / Islands) Cliff-Rocks-Only & Unified 3D Dialog
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("style", "ecology", "expected_skin"),
    (
        (TerrainStyle.COAST, "maritime_coast", 3),
        (TerrainStyle.HIGHLANDS, "alpine_highlands", 3),
        (TerrainStyle.ISLANDS, "tropical_archipelago", 3),
        (TerrainStyle.MESA, "arid_mesa", 2),
    ),
)
def test_cliff_rocks_only_filters_round_boulders_out_of_non_canyon_biomes_while_keeping_defaults_stable(
    style: TerrainStyle,
    ecology: str,
    expected_skin: int,
) -> None:
    """Disabling Boulders must strip round lake/rocklarge_* models even on Coast/Highlands/Islands cliffs,
    while untouched maps (AllowedSpawnModels()) keep exact v1 catalog slots unchanged."""

    from source.prop_catalog import ECOLOGY_PROP_MODELS, spawn_model_catalog_for_ecology

    # 1) UI catalog for Cliff Rocks never lists round lake/rocklarge_* boulders on any biome
    ui_catalog = spawn_model_catalog_for_ecology(ecology)
    cliff_ids = [mid for mid, _lbl in ui_catalog["cliff_rock"]]
    assert len(cliff_ids) == 4
    assert all("rockcliff_cluster" in mid for mid in cliff_ids)
    assert not any("rocklarge_" in mid for mid in cliff_ids)

    # 2) Untouched default map keeps its exact v1 slot models (zero drift on existing saved maps!)
    default_slot0 = resolve_prop_model("cliff_rock", 0, ecology=ecology)
    assert default_slot0.model == ECOLOGY_PROP_MODELS[ecology]["cliff_rock"][0].model

    # 3) "Cliff rocks only" (rock_large=(), rock_medium=()) resolves 100% genuine rockcliff_cluster* models
    cliff_only = AllowedSpawnModels(rock_large=(), rock_medium=())
    for variant in (0, 1, 2, 3, 17, 32794, 39043):
        pm = resolve_prop_model_or_none("cliff_rock", variant, ecology=ecology, allowed_spawn_models=cliff_only)
        assert pm is not None
        assert "rockcliff_cluster" in pm.model
        assert "rocklarge_" not in pm.model
        assert pm.skin == expected_skin
        assert resolve_prop_model_or_none("rock_large", variant, ecology=ecology, allowed_spawn_models=cliff_only) is None
        assert resolve_prop_model_or_none("rock_medium", variant, ecology=ecology, allowed_spawn_models=cliff_only) is None

    # End-to-end before-creating workflow: configure Cliff Rocks Only BEFORE generate_terrain()
    base = load_project(EXAMPLE)
    pre_configured = replace(
        base,
        terrain_settings=replace(base.terrain_settings, style=style),
        allowed_spawn_models=cliff_only,
    )
    terrain = generate_terrain(pre_configured, grid_width=65, grid_height=65)
    placements = all_prop_placements(pre_configured, terrain.heightfield)
    assert not any(p.kind_id in ("rock_large", "rock_medium") for p in placements)
    preview = resolve_prop_instances(
        pre_configured,
        terrain.heightfield,
        EmpiresStarterProfile(prop_density=1.0),
        placements,
    )
    assert not any("rocklarge_" in inst.model_path or "rockmedium_" in inst.model_path for inst in preview)


def test_unified_prop_models_dialog_workflow_before_and_after_loading_map() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.prop_categories_dialog import PROP_SPAWN_CATEGORIES, PropCategoriesDialog
    from ui.project_controller import new_project_state
    from ui.terrain_panel import TerrainWorkflowPanel

    _app = QApplication.instance() or QApplication([])

    # A) Before creating a map (new_project_state(), terrain_result is None):
    fresh_ctrl = ProjectController(new_project_state())
    assert fresh_ctrl.state.terrain_result is None
    pre_dlg = PropCategoriesDialog(
        fresh_ctrl.state.prop_category_models,
        allowed_models=fresh_ctrl.state.allowed_spawn_models,
        ecology="alpine_highlands",
    )
    try:
        assert pre_dlg.category_list.count() == 6
        # Checkboxes are all checked by default and live 3D preview is active
        assert pre_dlg.model_list.item(0).checkState() == Qt.CheckState.Checked
        assert pre_dlg.preview_3d._entry is not None
        assert "Cliff Rock" in pre_dlg.model_list.item(0).text()

        # Click "Cliff Rocks Only" preset -> disables Large & Small Boulders
        pre_dlg.cliff_rocks_only_button.click()
        fresh_ctrl.set_allowed_spawn_models(pre_dlg.result_allowed_models())
        assert fresh_ctrl.state.allowed_spawn_models == AllowedSpawnModels(rock_large=(), rock_medium=())
    finally:
        pre_dlg.close()

    # B) After loading an existing map with sculpted terrain & manual props:
    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    manual = ManualProp("mp-keep", "rock_large", 300.0, 300.0, 0.0, variant=0)
    ctrl = ProjectController(replace(base, terrain_result=terrain, manual_props=(manual,)))

    panel = TerrainWorkflowPanel(ctrl)
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Biome defaults" in panel.simple_panel.prop_categories_button.text()
    assert "Biome defaults" in panel.settings_panel.prop_categories_button.text()

    dlg = PropCategoriesDialog(
        ctrl.state.prop_category_models,
        allowed_models=ctrl.state.allowed_spawn_models,
        ecology="temperate_canyon",
    )
    try:
        # Uncheck 2 of the 4 Cliff Rocks via checkbox API and disable Large & Small Boulders
        assert dlg.set_model_checked("cliff_rock", "canyonrocks/rockcliff_cluster02b@skin2", False)
        assert dlg.set_model_checked("cliff_rock", "canyonrocks/rockcliff_cluster02c@skin2", False)
        dlg.set_category_all("rock_large", False)
        dlg.set_category_all("rock_medium", False)
        panel.settings_panel.commit_allowed_spawn_models(dlg.result_allowed_models())
    finally:
        dlg.close()

    assert ctrl.state.terrain_result is terrain
    assert ctrl.state.manual_props == (manual,)
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Cliff rocks only (2/4)" in panel.simple_panel.prop_categories_button.text()
    assert "Cliff rocks only (2/4)" in panel.settings_panel.prop_categories_button.text()

    # Disable all rocks -> summary reads Rocks: Off
    ctrl.set_allowed_spawn_models(AllowedSpawnModels(cliff_rock=(), rock_large=(), rock_medium=()))
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Rocks: Off" in panel.simple_panel.prop_categories_button.text()

    # Undo restores Cliff rocks only (2/4) cleanly
    ctrl.undo()
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Cliff rocks only (2/4)" in panel.simple_panel.prop_categories_button.text()

    # MainWindow 3D scene key and 2D appearance_prop_key both invalidate when allowed_spawn_models changes
    win = MainWindow(ProjectController(replace(base, terrain_result=terrain)), settings=None, game_dir=None)
    try:
        assert PROP_SPAWN_CATEGORIES[0] == "cliff_rock"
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


def test_allowed_spawn_models_updates_unpinned_manual_and_moved_trees_plus_ghost_while_keeping_pins_and_disabled() -> None:
    """Unchecking a tree model (e.g. Poplar 01A) must update Auto manual/sprayed/moved trees and 3D ghosts,
    while keeping explicitly pinned models untouched and never deleting manual props when a kind is Off."""

    from core.layout import GeneratedPropOverride
    from source.prop_catalog import spawn_model_catalog_for_ecology
    from ui.vpk_asset_worker import resolve_prop_ghost_spec

    base = load_project(EXAMPLE)
    terrain = generate_terrain(base, grid_width=65, grid_height=65)
    field = terrain.heightfield
    profile = EmpiresStarterProfile(prop_density=1.0)

    # variant=2 in temperate_canyon tree_small is Poplar 01A; variant=5 in tree is Orex Broadleaf skin 1.
    auto_small_tree = ManualProp("manual-auto-poplar", "tree_small", 250.0, 250.0, 30.0, variant=2)
    auto_large_tree = ManualProp("manual-auto-orex1", "tree", 500.0, 250.0, 60.0, variant=5)
    pinned_poplar = ManualProp(
        "manual-pinned-poplar",
        "tree_small",
        750.0,
        250.0,
        90.0,
        variant=2,
        model_path="models/common/props_foliage/trees/poplar01a.mdl",
    )
    auto_boulder = ManualProp("manual-auto-boulder", "rock_large", 1000.0, 250.0, 15.0, variant=0)

    # Also promote one generated small tree into a moved GeneratedPropOverride (zone="manual", unpinned Auto).
    moved_tree_override = GeneratedPropOverride(
        source_id="generated:fake-small-tree",
        replacement=ManualProp("generated:fake-small-tree", "tree_small", -250.0, -250.0, 120.0, variant=2),
    )

    state_before = replace(
        base,
        terrain_result=terrain,
        manual_props=(auto_small_tree, auto_large_tree, pinned_poplar, auto_boulder),
        generated_prop_overrides=(moved_tree_override,),
    )
    placements_before = all_prop_placements(state_before, field)
    preview_before = resolve_prop_instances(state_before, field, profile, placements_before)
    by_xy_before = {(round(inst.x), round(inst.y)): inst for inst in preview_before}
    assert by_xy_before[(250, 250)].model_path == "models/common/props_foliage/trees/poplar01a.mdl"
    assert by_xy_before[(-250, -250)].model_path == "models/common/props_foliage/trees/poplar01a.mdl"
    assert (by_xy_before[(500, 250)].model_path, by_xy_before[(500, 250)].skin) == (
        "models/common/props_foliage/trees/tree_orex_static.mdl",
        1,
    )

    # Filter exactly like the user screenshot: Small Trees (4/5, Poplar 01A unchecked),
    # Large Trees (5/6, Orex skin 1 unchecked), Large/Small Boulders Off.
    cat = spawn_model_catalog_for_ecology("temperate_canyon")
    allowed = AllowedSpawnModels(
        rock_large=(),
        rock_medium=(),
        tree=tuple(mid for mid, _lbl in cat["tree"] if mid != "common/props_foliage/trees/tree_orex_static@skin1"),
        tree_small=tuple(mid for mid, _lbl in cat["tree_small"] if "poplar01a" not in mid),
    )
    state_after = SetAllowedSpawnModels(allowed).apply(state_before)
    placements_after = all_prop_placements(state_after, field)
    preview_after = resolve_prop_instances(state_after, field, profile, placements_after)
    entities_after = [
        e
        for e in build_prop_entities(
            placements_after,
            field,
            DeterministicIdAllocator(),
            ecology="temperate_canyon",
            include_lighting_origins=False,
            category_models=state_after.prop_category_models,
            allowed_spawn_models=state_after.allowed_spawn_models,
            catalog_version=state_after.prop_catalog_version,
        )
        if e.classname == "prop_static"
    ]
    assert len(preview_after) == len(entities_after) == len(placements_after)

    # 100% Preview = Export parity for every single prop
    for inst, ent in zip(preview_after, entities_after, strict=True):
        kv = dict(ent.properties)
        assert inst.model_path == kv["model"]
        assert str(inst.skin) == kv["skin"]

    by_xy_after = {(round(inst.x), round(inst.y)): inst for inst in preview_after}
    # Auto manual small tree & moved small tree override no longer spawn unchecked Poplar 01A
    assert by_xy_after[(250, 250)].model_path != "models/common/props_foliage/trees/poplar01a.mdl"
    assert by_xy_after[(-250, -250)].model_path != "models/common/props_foliage/trees/poplar01a.mdl"
    # Auto manual large tree no longer spawns unchecked Orex skin 1
    assert (by_xy_after[(500, 250)].model_path, by_xy_after[(500, 250)].skin) != (
        "models/common/props_foliage/trees/tree_orex_static.mdl",
        1,
    )
    # Explicitly pinned Poplar 01A stays pinned
    assert by_xy_after[(750, 250)].model_path == "models/common/props_foliage/trees/poplar01a.mdl"
    # Manual boulder survives even though rock_large is disabled (Off)
    assert (1000, 250) in by_xy_after
    # Zero unpinned poplars anywhere in the scene
    poplar_coords = [
        (round(inst.x), round(inst.y))
        for inst in preview_after
        if "poplar01a" in inst.model_path
    ]
    assert poplar_coords == [(750, 250)]

    # 3D placement ghost also matches the filtered model (never previews unchecked Poplar 01A)
    ghost = resolve_prop_ghost_spec(state_after, "tree_small", variant=2)
    assert ghost.model_path == by_xy_after[(250, 250)].model_path
    assert "poplar01a" not in ghost.model_path

