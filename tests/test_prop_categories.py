"""Domain tests for AP-4 Track 4b: per-category automatic prop model selection, banned-model
enforcement, Preview = Export parity, and PropCategoriesDialog UI workflow.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from core import (
    PROP_CATEGORY_KEYS,
    PropCategoryModels,
    ReplaceTerrain,
    SetPropCategoryModels,
    generate_terrain,
    load_project,
)
from core.props import PropPlacement, all_prop_placements
from source import EmpiresStarterProfile, build_empires_starter_document
from source.preview_assets import resolve_prop_instances
from source.prop_catalog import (
    BANNED_PROP_MODEL_SUBSTRINGS,
    ECOLOGY_TREE_CLUSTER_MODELS,
    build_prop_entities,
    default_category_models_for_ecology,
    is_banned_prop_model,
    resolve_prop_model,
)
from source.vmf.ids import DeterministicIdAllocator
from ui.project_controller import ProjectController

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"


# ---------------------------------------------------------------------------
# 1. Catalog resolution, banned-model guard, and cliff_rock -> rock_large map
# ---------------------------------------------------------------------------

def test_resolve_prop_model_respects_category_models_and_priority() -> None:
    custom = PropCategoryModels(
        tree_small=("models/common/props_foliage/trees/poplar01a.mdl",),
        tree=(
            "models/common/props_foliage/trees/palm01a.mdl",
            "models/common/props_foliage/trees/palm01b.mdl",
        ),
        rock_medium=("models/common/props_foliage/lake/rockmedium_varb.mdl",),
        rock_large=("models/canyonrocks/rockcliff_cluster02a.mdl",),
        bush=("models/common/props_foliage/lake/ferna.mdl",),
    )

    assert resolve_prop_model("tree_small", 3, category_models=custom).model == "models/common/props_foliage/trees/poplar01a.mdl"
    assert resolve_prop_model("tree", 0, category_models=custom).model == "models/common/props_foliage/trees/palm01a.mdl"
    assert resolve_prop_model("tree", 1, category_models=custom).model == "models/common/props_foliage/trees/palm01b.mdl"
    assert resolve_prop_model("rock_medium", 5, category_models=custom).model == "models/common/props_foliage/lake/rockmedium_varb.mdl"
    assert resolve_prop_model("bush", 2, category_models=custom).model == "models/common/props_foliage/lake/ferna.mdl"

    # rock_large governs both rock_large AND cliff_rock, and rockcliff_cluster NEVER uses broken $ssbump skin 0.
    for kind in ("rock_large", "cliff_rock"):
        pm = resolve_prop_model(kind, 0, ecology="temperate_canyon", category_models=custom)
        assert pm.model == "models/canyonrocks/rockcliff_cluster02a.mdl"
        assert pm.skin == 2
        pm_coast = resolve_prop_model(kind, 0, ecology="maritime_coast", category_models=custom)
        assert pm_coast.skin == 3

    # Explicit per-placement model_path overrides category_models.
    explicit = resolve_prop_model(
        "tree",
        0,
        category_models=custom,
        model_path="models/custom/rappe/props_foliage/trees/rappe_fir01.mdl",
    )
    assert explicit.model == "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl"


def test_category_models_defensively_ignore_banned_models() -> None:
    # Construct bypassing validation directly to verify catalog-level defense in depth.
    unsafe = PropCategoryModels(
        tree=("models/common/props_foliage/trees/lighttree04a.mdl",),
        bush=("models/common/props_foliage/shrubs/bigbush1a.mdl",),
        tree_small=("models/palms/palm01.mdl",),
    )
    for kind in ("tree", "bush", "tree_small"):
        resolved = resolve_prop_model(kind, 0, ecology="temperate_canyon", category_models=unsafe)
        assert not is_banned_prop_model(resolved.model, resolved.skin)
        for bad in BANNED_PROP_MODEL_SUBSTRINGS:
            assert bad not in resolved.model.lower()


def test_default_category_models_for_ecology_covers_all_5_categories_cleanly() -> None:
    for eco in ("temperate_canyon", "maritime_coast", "tropical_archipelago", "alpine_highlands", "arid_mesa"):
        defaults = default_category_models_for_ecology(eco)
        assert set(defaults.keys()) == set(PROP_CATEGORY_KEYS)
        for key, paths in defaults.items():
            assert len(paths) >= 1, f"{eco}.{key} has no default models"
            for p in paths:
                safe_skin = 2 if "rockcliff_cluster" in p else 0
                assert not is_banned_prop_model(p, safe_skin)


# ---------------------------------------------------------------------------
# 2. Preview = Export Parity (3D preview vs build_prop_entities & Starter VMF)
# ---------------------------------------------------------------------------

def test_prop_category_models_preview_equals_export_parity() -> None:
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    field = terrain.heightfield
    custom = PropCategoryModels(
        tree_small=("models/common/props_foliage/trees/poplar01a.mdl",),
        tree=("models/common/props_foliage/trees/palm01a.mdl",),
        rock_medium=("models/common/props_foliage/lake/rockmedium_varc.mdl",),
        rock_large=("models/canyonrocks/rockcliff_cluster02b.mdl",),
        bush=("models/common/props_foliage/lake/fernb.mdl",),
    )
    tuned = ReplaceTerrain(terrain).apply(SetPropCategoryModels(custom).apply(state))

    # Build placements including a gentle plateau tree (variant % 4 == 0) to verify cluster promotion is skipped.
    placements = (
        PropPlacement("tree", 0, 0.0, 0.0, 45.0, "plateau"),
        PropPlacement("tree_small", 1, 200.0, 100.0, 90.0, "cover"),
        PropPlacement("rock_medium", 2, -200.0, 100.0, 120.0, "talus"),
        PropPlacement("rock_large", 3, 300.0, -200.0, 180.0, "talus"),
        PropPlacement("cliff_rock", 4, -300.0, -200.0, 270.0, "cliff"),
        PropPlacement("bush", 5, 100.0, 300.0, 15.0, "floor"),
    )
    profile = EmpiresStarterProfile(prop_density=1.0)
    preview = resolve_prop_instances(tuned, field, profile, placements)
    entities = build_prop_entities(
        placements,
        field,
        DeterministicIdAllocator(),
        ecology="temperate_canyon",
        include_lighting_origins=False,
        category_models=tuned.prop_category_models,
    )
    prop_entities = [e for e in entities if e.classname == "prop_static"]
    assert len(preview) == len(prop_entities) == len(placements)

    cluster_paths = {m.model for ms in ECOLOGY_TREE_CLUSTER_MODELS.values() for m in ms}
    for inst, ent in zip(preview, prop_entities):
        kv = dict(ent.properties)
        assert inst.model_path == kv["model"]
        assert str(inst.skin) == kv["skin"]
        assert inst.model_path not in cluster_paths
        if "rockcliff_cluster" in inst.model_path:
            assert inst.skin != 0

    # End-to-end starter VMF export uses the custom models too.
    doc = build_empires_starter_document(
        tuned,
        terrain,
        EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=False),
    ).require_document()
    exported_models = {dict(e.properties)["model"] for e in doc.entities if e.classname == "prop_static"}
    assert "models/common/props_foliage/trees/palm01a.mdl" in exported_models
    assert "models/common/props_foliage/lake/fernb.mdl" in exported_models
    # Every exported rockcliff_cluster must keep safe non-zero skin.
    for e in doc.entities:
        if e.classname == "prop_static":
            kv = dict(e.properties)
            if "rockcliff_cluster" in kv["model"].lower():
                assert kv["skin"] != "0"


# ---------------------------------------------------------------------------
# 3. UI Dialog, Multi-Select Picker & Terrain Panel Integration
# ---------------------------------------------------------------------------

def test_prop_categories_dialog_and_terrain_panel_workflow() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from core import AllowedSpawnModels
    from ui.prop_categories_dialog import (
        PROP_SPAWN_CATEGORIES,
        PropCategoriesDialog,
        summarize_prop_spawn_settings,
    )
    from ui.prop_picker_dialog import PropPickerDialog
    from ui.terrain_panel import TerrainWorkflowPanel

    _app = QApplication.instance() or QApplication([])

    # Multi-select PropPickerDialog works cleanly and hides banned models.
    picker = PropPickerDialog(
        current_kind_id="rock_large",
        multi_select=True,
        allow_auto_button=False,
        include_cliff_with_large_rock=True,
    )
    assert picker.auto_button.isHidden()
    assert picker.list_widget.count() >= 4
    picker.list_widget.item(0).setSelected(True)
    picker.list_widget.item(1).setSelected(True)
    picker._accept_current()
    assert len(picker.selected_model_paths) == 2

    # Unified PropCategoriesDialog manages all 6 categories (Cliff Rocks separated from Boulders),
    # has checkboxes + live 3D preview, rejects banned models, reorders, removes custom additions & resets.
    dlg = PropCategoriesDialog(AllowedSpawnModels(), ecology="temperate_canyon")
    assert dlg.category_list.count() == 6
    assert tuple(
        dlg.category_list.item(i).data(256)  # Qt.ItemDataRole.UserRole
        for i in range(dlg.category_list.count())
    ) == PROP_SPAWN_CATEGORIES

    # Disable default trees first, then add 2 custom VPK models (banned & duplicate rejected).
    dlg.set_category_all("tree", False)
    added = dlg.add_models_to_category(
        "tree",
        [
            "models/common/props_foliage/trees/palm01a.mdl",
            "models/common/props_foliage/trees/lighttree04a.mdl",  # banned -> rejected
            "models/common/props_foliage/trees/palm01b.mdl",
            "models/common/props_foliage/trees/palm01a.mdl",  # duplicate -> ignored
        ],
    )
    assert added == 2
    assert dlg.result_allowed_models().tree == (
        "common/props_foliage/trees/palm01a",
        "common/props_foliage/trees/palm01b",
    )

    # Switch to 'tree' category, select second custom item (last row) and move it up.
    dlg.category_list.setCurrentRow(PROP_SPAWN_CATEGORIES.index("tree"))
    last_row = dlg.model_list.count() - 1
    dlg.model_list.setCurrentRow(last_row)
    assert dlg.preview_3d._entry is not None
    dlg.move_up_button.click()
    assert dlg.result_allowed_models().tree == (
        "common/props_foliage/trees/palm01b",
        "common/props_foliage/trees/palm01a",
    )

    # Remove selected custom item & reset category back to biome defaults.
    dlg.remove_button.click()
    assert dlg.result_allowed_models().tree == ("common/props_foliage/trees/palm01a",)
    dlg.reset_category_button.click()
    assert dlg.result_allowed_models().tree is None

    # One-click "Cliff Rocks Only" preset disables Large & Small Boulders and keeps Cliff Rocks.
    dlg.apply_rock_preset("cliff_only")
    allowed = dlg.result_allowed_models()
    assert allowed.cliff_rock is None
    assert allowed.rock_large == ()
    assert allowed.rock_medium == ()
    assert summarize_prop_spawn_settings(allowed) == "Cliff rocks only"

    # Committing through ProjectController preserves terrain_result and updates single panel button + undo/redo.
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    panel = TerrainWorkflowPanel(ctrl)
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Biome defaults" in panel.settings_panel.prop_categories_button.text()
    assert "Biome defaults" in panel.simple_panel.prop_categories_button.text()
    assert not hasattr(panel.simple_panel, "allowed_spawn_models_widget")
    assert not hasattr(panel.settings_panel, "allowed_spawn_models_widget")

    ctrl.set_allowed_spawn_models(allowed)
    assert ctrl.state.terrain_result is terrain
    panel.refresh(ctrl.state, terrain, None, False, draft_state=ctrl.draft_state)
    assert "Cliff rocks only" in panel.settings_panel.prop_categories_button.text()
    assert "Cliff rocks only" in panel.simple_panel.prop_categories_button.text()

    ctrl.undo()
    assert ctrl.state.allowed_spawn_models.is_default()
    dlg.reset_all_button.click()
    assert dlg.result_allowed_models().is_default()

    # MainWindow._sync_viewport_3d_scene refreshes when allowed_spawn_models or prop_category_models changes.
    from ui.main_window import MainWindow

    win = MainWindow(ProjectController(replace(state, terrain_result=terrain)), settings=None, game_dir=None)
    try:
        win._ensure_viewport_3d()
        win._sync_viewport_3d_scene()
        key_before = win.session.last_synced_viewport_3d_key
        win.controller.set_allowed_spawn_models(AllowedSpawnModels(rock_large=(), rock_medium=()))
        win._sync_viewport_3d_scene()
        assert win.session.last_synced_viewport_3d_key != key_before
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()
        dlg.close()
        picker.close()
