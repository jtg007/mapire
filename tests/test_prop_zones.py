"""Domain, Preview=Export, VPK Prop Picker & Multi-Select tests for V2 Foliage/Prop Zones (Paket 2)."""

from __future__ import annotations

from dataclasses import replace
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from core import (
    CoreError,
    FoliageEraseStroke,
    ManualProp,
    Point2D,
    ProjectState,
    PropZone,
    PropZoneKind,
    SymmetryMode,
    load_project,
    point_in_polygon,
    save_project,
)
from core.project_state import generation_inputs
from core.props import MAX_PROPS, PropSettings, all_prop_placements
from core.terrain.generator import generate_terrain
from source.preview_assets import resolve_prop_instances
from source.prop_catalog import (
    BANNED_PROP_MODEL_SUBSTRINGS,
    audited_prop_catalog_entries,
    build_prop_entities,
    is_banned_prop_model,
)
from source.skybox_assets import gui_starter_profile
from source.vmf.ids import DeterministicIdAllocator
from ui.project_controller import ProjectController, new_project_state
from ui.prop_brush_tool import (
    PropToolMode,
    build_erase_strokes_symmetric,
    build_prop_zones_symmetric,
    collect_erased_manual_prop_ids,
    generate_spray_props,
    selections_in_world_box,
)
from ui.prop_picker_dialog import PropPickerDialog
from ui.tools import Selection


@pytest.fixture(scope="module")
def app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def _canyon_state_with_terrain(seed: int = 23) -> ProjectState:
    base = replace(new_project_state(), seed=seed)
    terrain = generate_terrain(base)
    return replace(base, terrain_result=terrain)


def _prop_settings_for(state: ProjectState) -> PropSettings:
    profile = gui_starter_profile(state)
    return PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset))


def test_prop_zones_exclusion_and_additive_forest_rock_determinism_and_no_regen():
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    controller = ProjectController(state)
    initial_terrain = controller.terrain_result
    initial_gen = generation_inputs(controller.state)

    prop_settings = _prop_settings_for(controller.state)
    base_props = all_prop_placements(controller.state, hf, prop_settings)
    assert controller.prop_placements() == base_props

    # 1) Large EXCLUSION polygon clears every procedural prop strictly inside it
    excl_poly = (
        Point2D(-2500.0, -2500.0),
        Point2D(2500.0, -2500.0),
        Point2D(2500.0, 2500.0),
        Point2D(-2500.0, 2500.0),
    )
    excl_zone = PropZone(zone_id="pzone-1", kind=PropZoneKind.EXCLUSION, points=excl_poly)
    controller.add_prop_zones((excl_zone,))

    # Never invalidates terrain_result or generation_inputs!
    assert controller.terrain_result is initial_terrain
    assert not controller.terrain_generation_pending
    assert generation_inputs(controller.state) == initial_gen

    after_excl = all_prop_placements(controller.state, hf, prop_settings)
    assert controller.prop_placements() == after_excl
    for p in after_excl:
        assert not point_in_polygon(p.x, p.y, excl_poly)

    # 2) Additive FOREST + ROCK polygon zones (outside exclusion clearing) populate deterministically
    forest_poly = (
        Point2D(-4800.0, -4200.0),
        Point2D(-2800.0, -4200.0),
        Point2D(-2800.0, -2200.0),
        Point2D(-4800.0, -2200.0),
    )
    rock_poly = (
        Point2D(2800.0, 2200.0),
        Point2D(4800.0, 2200.0),
        Point2D(4800.0, 4200.0),
        Point2D(2800.0, 4200.0),
    )
    zones = (
        PropZone(zone_id="pzone-2", kind=PropZoneKind.FOREST, points=forest_poly, density=1.8),
        PropZone(zone_id="pzone-3", kind=PropZoneKind.ROCK, points=rock_poly, density=1.8),
    )
    controller.add_prop_zones(zones)
    after_add = all_prop_placements(controller.state, hf, prop_settings)
    assert controller.prop_placements() == after_add
    assert all_prop_placements(controller.state, hf, prop_settings) == after_add

    forest_added = [p for p in after_add if p.zone == "prop_zone:forest"]
    rock_added = [p for p in after_add if p.zone == "prop_zone:rock"]
    assert len(forest_added) >= 3
    assert all(point_in_polygon(p.x, p.y, forest_poly) for p in forest_added)
    assert all(p.kind_id in ("tree", "tree_small", "bush") for p in forest_added)
    assert len(rock_added) >= 2
    assert all(point_in_polygon(p.x, p.y, rock_poly) for p in rock_added)
    assert all(p.kind_id in ("rock_large", "rock_medium") for p in rock_added)
    assert len(after_add) <= min(MAX_PROPS, 3600)


def test_foliage_erase_brush_clears_procedural_and_manual_props_with_single_undo():
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    controller = ProjectController(state)

    # Pick an existing procedural prop and also add a manual prop right beside it
    base_props = controller.prop_placements()
    assert len(base_props) > 0
    target = base_props[0]
    manual = controller.add_manual_prop("tree", target.x + 20.0, target.y + 20.0, yaw_degrees=35.0)
    assert any(p.prop_id == manual.prop_id for p in controller.state.manual_props)

    strokes = build_erase_strokes_symmetric((Point2D(target.x, target.y),), radius_hu=420.0, symmetry_mode=SymmetryMode.OFF)
    erased_ids = collect_erased_manual_prop_ids(controller.state, strokes)
    assert manual.prop_id in erased_ids

    controller.add_foliage_erase_strokes(strokes, remove_manual_prop_ids=erased_ids)
    # Manual prop removed & procedural prop at target suppressed
    assert all(p.prop_id != manual.prop_id for p in controller.state.manual_props)
    remaining = controller.prop_placements()
    prop_settings = _prop_settings_for(controller.state)
    assert remaining == all_prop_placements(controller.state, hf, prop_settings)
    assert all((p.x - target.x) ** 2 + (p.y - target.y) ** 2 > (380.0 ** 2) for p in remaining)

    # Single Ctrl+Z restores both the manual prop and the erased procedural foliage!
    controller.undo()
    assert any(p.prop_id == manual.prop_id for p in controller.state.manual_props)
    assert len(controller.state.foliage_erase_strokes) == 0


def test_prop_spray_respects_spacing_and_4way_symmetry():
    sprayed = generate_spray_props(
        (Point2D(1600.0, 1200.0), Point2D(2200.0, 1400.0)),
        radius_hu=640.0,
        density=1.2,
        kind_id="tree_small",
        model_path="models/props_foliage/tree_pine04.mdl",
        z_offset_hu=-6.0,
        symmetry_mode=SymmetryMode.QUAD_XY,
        existing_prop_ids=(),
        seed=42,
    )
    assert len(sprayed) >= 4
    # Multiples of 4 for symmetric placement away from axes
    assert len(sprayed) % 4 == 0
    assert all(p.model_path == "models/props_foliage/tree_pine04.mdl" for p in sprayed)
    assert all(p.z_offset_hu == pytest.approx(-6.0) for p in sprayed)

    # Repeatability
    sprayed_again = generate_spray_props(
        (Point2D(1600.0, 1200.0), Point2D(2200.0, 1400.0)),
        radius_hu=640.0,
        density=1.2,
        kind_id="tree_small",
        model_path="models/props_foliage/tree_pine04.mdl",
        z_offset_hu=-6.0,
        symmetry_mode=SymmetryMode.QUAD_XY,
        existing_prop_ids=(),
        seed=42,
    )
    assert sprayed == sprayed_again


def test_audited_prop_catalog_bans_broken_models_and_preview_equals_export(tmp_path):
    entries = audited_prop_catalog_entries()
    assert len(entries) >= 30
    for entry in entries:
        assert not is_banned_prop_model(entry.model_path, entry.skin)
        for banned in BANNED_PROP_MODEL_SUBSTRINGS:
            assert banned not in entry.model_path.lower()

    # Explicitly banned broken models (including skin 0 on rockcliff_cluster*) must be rejected
    assert is_banned_prop_model("models/props_foliage/lighttree04a.mdl")
    assert is_banned_prop_model("models/props_foliage/palms/palm01.mdl")
    assert is_banned_prop_model("models/canyonrocks/rockcliff_cluster01b.mdl", skin=0)
    assert not is_banned_prop_model("models/canyonrocks/rockcliff_cluster01b.mdl", skin=2)

    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    profile = gui_starter_profile(state)
    controller = ProjectController(state)

    with pytest.raises(CoreError):
        controller.add_manual_prop("tree", 0.0, 0.0, model_path="models/props_foliage/lighttree04a.mdl")
    with pytest.raises(CoreError):
        controller.add_manual_prop("tree", 0.0, 0.0, model_path="models/props_foliage/palms/palm02.mdl")

    # Valid explicit model_path roundtrips cleanly through JSON and renders identically in Preview & Export
    pinned_model = entries[0].model_path
    pinned_kind = entries[0].kind_id
    mp = controller.add_manual_prop(
        pinned_kind,
        256.0,
        -256.0,
        yaw_degrees=123.0,
        model_path=pinned_model,
    )
    assert mp.model_path == pinned_model

    # Save / Load JSON roundtrip for ManualProp.model_path, PropZone, FoliageEraseStroke
    zones = build_prop_zones_symmetric(
        PropZoneKind.BUSH,
        (Point2D(800.0, 800.0), Point2D(1600.0, 800.0), Point2D(1600.0, 1600.0)),
        1.2,
        SymmetryMode.POINT_180,
        (),
    )
    controller.add_prop_zones(zones)
    controller.add_foliage_erase_strokes(
        (FoliageEraseStroke(points=(Point2D(-1800.0, -1800.0),), radius_hu=320.0),)
    )
    save_path = tmp_path / "prop_zones_project.json"
    save_project(controller.state, save_path)
    loaded = load_project(save_path)
    assert loaded.manual_props == controller.state.manual_props
    assert loaded.prop_zones == controller.state.prop_zones
    assert loaded.foliage_erase_strokes == controller.state.foliage_erase_strokes

    # Exact Preview = Export parity for explicit model_path
    prop_settings = _prop_settings_for(loaded)
    placements = all_prop_placements(loaded, hf, prop_settings)
    preview_instances = resolve_prop_instances(loaded, hf, profile, placements)
    export_entities = build_prop_entities(
        placements,
        hf,
        DeterministicIdAllocator(),
        ecology=loaded.terrain_settings.style.value.lower(),
    )
    static_entities = [e for e in export_entities if e.classname == "prop_static"]
    assert len(preview_instances) == len(static_entities)
    assert any(inst.model_path == pinned_model for inst in preview_instances)
    assert any(dict(ent.properties)["model"] == pinned_model for ent in static_entities)

    # Check foliage export flags on every foliage entity
    foliage_entries = {e.model_path for e in entries if e.is_foliage}
    for ent in static_entities:
        props_map = dict(ent.properties)
        if props_map["model"] in foliage_entries:
            assert props_map.get("disableselfshadowing") == "1"
            assert props_map.get("ignorenormals") == "1"


def test_prop_picker_dialog_search_filter_and_selection(app):
    dlg = PropPickerDialog(game_dir=None, current_kind_id="tree")
    assert dlg.list_widget.count() > 0

    dlg.search_edit.setText("pine")
    assert dlg.list_widget.count() > 0
    for row in range(dlg.list_widget.count()):
        assert "pine" in dlg.list_widget.item(row).text().lower()

    dlg.search_edit.setText("")
    dlg.kind_combo.setCurrentIndex(dlg.kind_combo.findData("rock_large"))
    assert dlg.list_widget.count() > 0
    dlg.list_widget.setCurrentRow(0)
    assert dlg.selected_kind_id == "rock_large"
    assert dlg.selected_model_path is not None and dlg.selected_model_path.endswith(".mdl")

    # Auto mode clears explicit model_path
    dlg._accept_auto()
    assert dlg.cleared_to_auto
    assert dlg.selected_model_path is None


def test_multi_select_move_rotate_delete_single_undo():
    state = _canyon_state_with_terrain()
    controller = ProjectController(state)

    p1 = controller.add_manual_prop("rock_medium", 200.0, 200.0, yaw_degrees=10.0)
    p2 = controller.add_manual_prop("rock_medium", 400.0, 200.0, yaw_degrees=40.0)
    sels = selections_in_world_box(controller, 100.0, 100.0, 500.0, 300.0)
    assert Selection.prop(p1.prop_id) in sels
    assert Selection.prop(p2.prop_id) in sels

    group = (Selection.prop(p1.prop_id), Selection.prop(p2.prop_id))

    # Group Move in 1 atomic Undo step
    controller.move_selections(group, 150.0, -50.0)
    assert controller.prop(p1.prop_id).x == pytest.approx(350.0)
    assert controller.prop(p1.prop_id).y == pytest.approx(150.0)
    assert controller.prop(p2.prop_id).x == pytest.approx(550.0)
    assert controller.prop(p2.prop_id).y == pytest.approx(150.0)

    controller.undo()
    assert controller.prop(p1.prop_id).x == pytest.approx(200.0)
    assert controller.prop(p2.prop_id).x == pytest.approx(400.0)

    # Group Rotate in 1 atomic Undo step
    controller.rotate_prop_selections(group, 45.0)
    assert controller.prop(p1.prop_id).yaw_degrees == pytest.approx(55.0)
    assert controller.prop(p2.prop_id).yaw_degrees == pytest.approx(85.0)
    controller.undo()
    assert controller.prop(p1.prop_id).yaw_degrees == pytest.approx(10.0)
    assert controller.prop(p2.prop_id).yaw_degrees == pytest.approx(40.0)

    # Group Delete in 1 atomic Undo step
    controller.delete_selections(group)
    assert not controller.selection_exists(Selection.prop(p1.prop_id))
    assert not controller.selection_exists(Selection.prop(p2.prop_id))
    controller.undo()
    assert controller.selection_exists(Selection.prop(p1.prop_id))
    assert controller.selection_exists(Selection.prop(p2.prop_id))


def test_prop_zone_and_spray_respect_structures_water_and_symmetry_cap():
    from core import StructureKind, StructurePrefab, point_inside_structure_footprint

    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    bunker = StructurePrefab(
        "bk-zone", StructureKind.BUNKER, 0.0, 0.0, yaw_degrees=0.0, length_hu=640.0, width_hu=640.0, height_hu=256.0
    )
    zone = PropZone(
        zone_id="pz-over-bunker",
        kind=PropZoneKind.FOREST,
        points=(Point2D(-900.0, -900.0), Point2D(900.0, -900.0), Point2D(900.0, 900.0), Point2D(-900.0, 900.0)),
        density=1.5,
    )
    with_both = replace(state, structures=(bunker,), prop_zones=(zone,))
    placements = all_prop_placements(with_both, hf, _prop_settings_for(with_both))
    for p in placements:
        assert not point_inside_structure_footprint(bunker, p.x, p.y, margin_hu=0.0)

    # Spray with QUAD_XY never truncates mid-symmetry-group (count always divisible by 4 when away from axes)
    sprayed = generate_spray_props(
        (Point2D(1600.0, 1200.0), Point2D(2800.0, 2200.0)),
        radius_hu=640.0,
        density=2.0,
        kind_id="tree_small",
        model_path=None,
        z_offset_hu=0.0,
        symmetry_mode=SymmetryMode.QUAD_XY,
        existing_prop_ids=(),
        max_new_props=10,
        seed=17,
        field=hf,
        water_level_hu=state.terrain_result.water_level_hu,
        state=with_both,
    )
    assert len(sprayed) % 4 == 0
    for p in sprayed:
        assert not point_inside_structure_footprint(bunker, p.x, p.y, margin_hu=0.0)
