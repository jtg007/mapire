"""Domain & UI tests for optional base starter buildings, visibility in 2D/3D, and BaseStarterOptionsWidget."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    GridSampling,
    ProjectState,
    RemoveBase,
    SetBase,
    SetStarterBuildingOverride,
    StarterBuildingKind,
    StarterBuildingOverride,
    StarterBuildingPreset,
    SymmetryMode,
    generate_terrain,
    resolve_starter_building_plans_2d,
    starter_building_preset_for_faction,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, resolve_starter_buildings
from tests.test_vmf_sculpt_wave3 import _write_two_tile_disp_vmf
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool, Selection


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def test_fresh_project_single_and_dual_base_resolve_full_starter_buildings_in_2d_and_3d() -> None:
    """Placing BE Base or NF Base on a fresh project immediately resolves CV + Barracks + Refinery."""

    state = new_project_state()
    assert state.starter_building_overrides == ()
    assert starter_building_preset_for_faction(state.starter_building_overrides, Faction.BE) is StarterBuildingPreset.FULL
    assert starter_building_preset_for_faction(state.starter_building_overrides, Faction.NF) is StarterBuildingPreset.FULL

    # Generate terrain BEFORE placing any base (simulating placing a base on existing uneven terrain)
    terrain = generate_terrain(state, sampling=GridSampling(33, 33))
    state = SetBase(Base(Faction.BE, -4096.0, 0.0)).apply(state)

    # Single base (BE only): 2D plans AND 3D resolved starter buildings must immediately include CV + Rax + Ref!
    plans_2d_single = resolve_starter_building_plans_2d(state)
    assert {(p.faction, p.kind) for p in plans_2d_single} == {
        (Faction.BE, StarterBuildingKind.COMMANDER),
        (Faction.BE, StarterBuildingKind.BARRACKS),
        (Faction.BE, StarterBuildingKind.REFINERY),
    }
    resolved_3d_single = resolve_starter_buildings(state, terrain.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert {(r.faction, r.kind) for r in resolved_3d_single} == {
        (Faction.BE, StarterBuildingKind.COMMANDER),
        (Faction.BE, StarterBuildingKind.BARRACKS),
        (Faction.BE, StarterBuildingKind.REFINERY),
    }

    # Add NF Base -> both teams immediately resolve full starter sets in 2D and 3D
    state_both = SetBase(Base(Faction.NF, 4096.0, 0.0)).apply(state)
    plans_2d_both = resolve_starter_building_plans_2d(state_both)
    assert {(p.faction, p.kind) for p in plans_2d_both} == {
        (Faction.BE, StarterBuildingKind.COMMANDER),
        (Faction.BE, StarterBuildingKind.BARRACKS),
        (Faction.BE, StarterBuildingKind.REFINERY),
        (Faction.NF, StarterBuildingKind.COMMANDER),
        (Faction.NF, StarterBuildingKind.BARRACKS),
        (Faction.NF, StarterBuildingKind.REFINERY),
    }
    terrain_both = generate_terrain(state_both, sampling=GridSampling(33, 33))
    resolved_3d_both = resolve_starter_buildings(state_both, terrain_both.heightfield, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert {(r.faction, r.kind) for r in resolved_3d_both} == {
        (Faction.BE, StarterBuildingKind.COMMANDER),
        (Faction.BE, StarterBuildingKind.BARRACKS),
        (Faction.BE, StarterBuildingKind.REFINERY),
        (Faction.NF, StarterBuildingKind.COMMANDER),
        (Faction.NF, StarterBuildingKind.BARRACKS),
        (Faction.NF, StarterBuildingKind.REFINERY),
    }


def test_remove_base_clears_orphaned_starter_overrides_and_undo_restores_atomically() -> None:
    """Removing a base must not leave orphaned deleted/moved starter overrides behind for re-placed bases."""

    ctrl = ProjectController(new_project_state())
    ctrl.set_base(Faction.BE, -4096.0, 0.0)
    ctrl.set_base(Faction.NF, 4096.0, 0.0)
    ctrl.update_starter_building(Faction.BE, StarterBuildingKind.BARRACKS, deleted=True)
    ctrl.update_starter_building(Faction.BE, StarterBuildingKind.COMMANDER, x=-3800.0, y=128.0)
    ctrl.update_starter_building(Faction.NF, StarterBuildingKind.REFINERY, deleted=True)
    assert len([o for o in ctrl.state.starter_building_overrides if o.faction is Faction.BE]) == 2
    assert len([o for o in ctrl.state.starter_building_overrides if o.faction is Faction.NF]) == 1

    # Remove BE base -> BE overrides are cleared, NF overrides stay untouched
    ctrl.remove_base(Faction.BE)
    assert ctrl.state.be_base is None
    assert not any(o.faction is Faction.BE for o in ctrl.state.starter_building_overrides)
    assert any(o.faction is Faction.NF and o.kind is StarterBuildingKind.REFINERY and o.deleted for o in ctrl.state.starter_building_overrides)

    # Re-place BE base -> full starter buildings appear immediately (no stale deleted Barracks!)
    ctrl.set_base(Faction.BE, -3584.0, 512.0)
    be_plans = [p for p in resolve_starter_building_plans_2d(ctrl.state) if p.faction is Faction.BE]
    assert {p.kind for p in be_plans} == {
        StarterBuildingKind.COMMANDER,
        StarterBuildingKind.BARRACKS,
        StarterBuildingKind.REFINERY,
    }

    # Undo SetBase + Undo RemoveBase restores BE base AND its original overrides atomically!
    ctrl.undo()
    assert ctrl.state.be_base is None
    ctrl.undo()
    assert ctrl.state.be_base is not None
    assert len([o for o in ctrl.state.starter_building_overrides if o.faction is Faction.BE]) == 2


def test_base_starter_options_widget_presets_reset_undo_redo_and_visibility(app: QApplication, tmp_path: Path) -> None:
    """BaseStarterOptionsWidget toggles presets & Reset Buildings with Undo/Redo and exact bar visibility."""

    ctrl = ProjectController(new_project_state())
    ctrl.set_base(Faction.BE, -4096.0, 0.0)
    ctrl.set_base(Faction.NF, 4096.0, 0.0)
    ctrl.replace_terrain(generate_terrain(ctrl.state, sampling=GridSampling(25, 25)))

    win = MainWindow(ctrl, settings=None)
    win.resize(1360, 820)
    win.show()
    app.processEvents()
    try:
        ed = win.map_editor
        bar2d = ed.tool_options_bar
        w2d = bar2d.base_starter_options

        # 1) SELECT with no selection / RESOURCE / MEASURE -> docked bar stays calmly visible (0px jump) with idle hint
        ed.set_tool(EditorTool.SELECT)
        ed._set_selection(None)
        app.processEvents()
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True

        ed.set_tool(EditorTool.RESOURCE)
        app.processEvents()
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True

        ed.set_tool(EditorTool.MEASURE)
        app.processEvents()
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True

        # 2) BE_BASE active -> tool_options_bar & BaseStarterOptionsWidget visible, Full checked, Reset disabled
        ed.set_tool(EditorTool.BE_BASE)
        app.processEvents()
        assert bar2d.isVisible() is True
        assert w2d.isVisible() is True
        assert w2d.faction is Faction.BE
        assert w2d.starter_label.text() == "BE Starter:"
        assert w2d.preset_buttons[StarterBuildingPreset.FULL].isChecked() is True
        assert w2d.preset_buttons[StarterBuildingPreset.COMMANDER_ONLY].isChecked() is False
        assert w2d.preset_buttons[StarterBuildingPreset.EMPTY].isChecked() is False
        assert w2d.reset_buildings_button.isEnabled() is False

        # Switch to 3D so we verify live 2D + 3D state parity simultaneously
        ed.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        bar3d = vp.tool_options_bar
        w3d = bar3d.base_starter_options
        assert bar3d.isVisible() is True
        assert w3d.isVisible() is True
        assert {"BE:commander", "BE:barracks", "BE:refinery"}.issubset(vp._ghost_gizmo_3d._starter_by_id.keys())

        # 3) 1-click toggle to Empty -> BE starter buildings vanish in 2D & 3D, NF remains intact
        w3d.preset_buttons[StarterBuildingPreset.EMPTY].click()
        app.processEvents()
        assert w3d.preset_buttons[StarterBuildingPreset.EMPTY].isChecked() is True
        assert w2d.preset_buttons[StarterBuildingPreset.EMPTY].isChecked() is True
        assert w3d.reset_buildings_button.isEnabled() is True
        assert [p for p in resolve_starter_building_plans_2d(ctrl.state) if p.faction is Faction.BE] == []
        assert not any(k.startswith("BE:") for k in vp._ghost_gizmo_3d._starter_by_id)
        assert {"NF:commander", "NF:barracks", "NF:refinery"}.issubset(vp._ghost_gizmo_3d._starter_by_id.keys())

        # 1-click toggle to CV only -> only BE Command Vehicle appears in 2D & 3D
        w3d.preset_buttons[StarterBuildingPreset.COMMANDER_ONLY].click()
        app.processEvents()
        assert w3d.preset_buttons[StarterBuildingPreset.COMMANDER_ONLY].isChecked() is True
        assert [p.kind for p in resolve_starter_building_plans_2d(ctrl.state) if p.faction is Faction.BE] == [
            StarterBuildingKind.COMMANDER
        ]
        assert {k for k in vp._ghost_gizmo_3d._starter_by_id if k.startswith("BE:")} == {"BE:commander"}

        # Undo -> returns to Empty; Undo again -> returns to Full!
        ctrl.undo()
        app.processEvents()
        assert w3d.preset_buttons[StarterBuildingPreset.EMPTY].isChecked() is True
        assert not any(k.startswith("BE:") for k in vp._ghost_gizmo_3d._starter_by_id)

        ctrl.undo()
        app.processEvents()
        assert w3d.preset_buttons[StarterBuildingPreset.FULL].isChecked() is True
        assert w3d.reset_buildings_button.isEnabled() is False
        assert {"BE:commander", "BE:barracks", "BE:refinery"}.issubset(vp._ghost_gizmo_3d._starter_by_id.keys())

        # Redo -> returns to Empty; 1-click Full -> restores Full cleanly with empty overrides
        ctrl.redo()
        app.processEvents()
        assert w3d.preset_buttons[StarterBuildingPreset.EMPTY].isChecked() is True
        w3d.preset_buttons[StarterBuildingPreset.FULL].click()
        app.processEvents()
        assert ctrl.state.starter_building_overrides == ()
        assert w3d.preset_buttons[StarterBuildingPreset.FULL].isChecked() is True
        assert w3d.reset_buildings_button.isEnabled() is False

        # 4) AP 10d individual edit/delete -> Reset Buildings restores full starter set + Undo/Redo!
        ctrl.update_starter_building(Faction.BE, StarterBuildingKind.COMMANDER, deleted=True)
        ctrl.update_starter_building(Faction.BE, StarterBuildingKind.BARRACKS, x=-4700.0, y=640.0, yaw_degrees=35.0)
        app.processEvents()
        assert w3d.current_preset is None
        assert all(not btn.isChecked() for btn in w3d.preset_buttons.values())
        assert w3d.reset_buildings_button.isEnabled() is True
        assert "BE:commander" not in vp._ghost_gizmo_3d._starter_by_id

        # Select BE base in SELECT mode -> BaseStarterOptionsWidget stays visible and Reset Buildings works
        ed.set_tool(EditorTool.SELECT)
        ed._set_selection(Selection.base("BE"))
        vp._set_selection_3d(Selection.base("BE"))
        app.processEvents()
        assert not bar2d.isHidden()
        assert not w2d.isHidden()
        assert bar3d.isVisible() is True
        assert w3d.isVisible() is True
        assert w3d.reset_buildings_button.isEnabled() is True

        # Also visible when a single starter building is selected in SELECT mode
        vp._set_selection_3d(Selection.starter_building("BE:barracks"))
        app.processEvents()
        assert bar3d.isVisible() is True
        assert w3d.isVisible() is True
        assert w3d.faction is Faction.BE

        # Click Reset Buildings -> restores full BE starter set including deleted Command Vehicle!
        w3d.reset_buildings_button.click()
        app.processEvents()
        assert ctrl.state.starter_building_overrides == ()
        assert w3d.preset_buttons[StarterBuildingPreset.FULL].isChecked() is True
        assert w3d.reset_buildings_button.isEnabled() is False
        assert {"BE:commander", "BE:barracks", "BE:refinery"}.issubset(vp._ghost_gizmo_3d._starter_by_id.keys())

        # Undo Reset Buildings -> re-applies deleted CV & moved Barracks; Redo -> restores full set again
        ctrl.undo()
        app.processEvents()
        assert "BE:commander" not in vp._ghost_gizmo_3d._starter_by_id
        assert w3d.reset_buildings_button.isEnabled() is True
        ctrl.redo()
        app.processEvents()
        assert "BE:commander" in vp._ghost_gizmo_3d._starter_by_id
        assert w3d.reset_buildings_button.isEnabled() is False

        # Switch back to 2D Layout view with selected base -> bar2d & w2d visibly shown
        ed.set_view_mode(VIEW_LAYOUT, user=True)
        ed._set_selection(Selection.base("BE"))
        app.processEvents()
        assert bar2d.isVisible() is True
        assert w2d.isVisible() is True

        # Symmetry ON applies preset to BOTH teams in 1 Undo step
        ed.set_symmetry_mode(SymmetryMode.POINT_180)
        ed.set_tool(EditorTool.BE_BASE)
        app.processEvents()
        assert w2d.starter_label.text() == "Starter:"
        w2d.preset_buttons[StarterBuildingPreset.COMMANDER_ONLY].click()
        app.processEvents()
        assert {p.building_id for p in resolve_starter_building_plans_2d(ctrl.state)} == {
            "BE:commander",
            "NF:commander",
        }
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.starter_building_overrides == ()
        ed.set_symmetry_mode(SymmetryMode.OFF)

        # Clearing selection in SELECT mode keeps docked bar calmly visible (0px jump) with idle hint
        ed.set_tool(EditorTool.SELECT)
        ed._set_selection(None)
        vp._set_selection_3d(None)
        app.processEvents()
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True
        assert bar3d.isVisibleTo(vp) is True
        assert bar3d.idle_hint_label.isVisibleTo(bar3d) is True

        # 5) VMF-Overlay mode cleanly gates procedural BaseStarterOptionsWidget off and shows VMF quick-place bar
        disp_vmf = _write_two_tile_disp_vmf(tmp_path / "base_starter_vmf_gate.vmf")
        win.open_vmf_scene(disp_vmf, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()
        ed.set_tool(EditorTool.BE_BASE)
        app.processEvents()
        assert w2d.isVisible() is False
        assert bar2d.isVisible() is True
        assert bar2d.vmf_base_options.isVisible() is True
    finally:
        win.project_controller._saved_state = win.project_controller.document_state
        win._confirm_discard_if_dirty = lambda: True
        win.close()
