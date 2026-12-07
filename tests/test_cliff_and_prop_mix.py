"""Domain tests for Stufe 4: weighted prop cluster ratios, VPK discovery filter, and SculptKind.CLIFF."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from core import (
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    SculptKind,
    SculptStroke,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    apply_prop_zones_and_erases,
    apply_sculpt_strokes,
    deserialize_project,
    generate_terrain,
    propose_cliff_face_rocks,
    serialize_project,
)
from source.prop_catalog import is_banned_prop_model
from ui.prop_brush_tool import build_sculpt_strokes_symmetric, generate_spray_props


def _flat_state() -> tuple[ProjectState, object]:
    state = ProjectState(
        map_name="stufe4_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=11,
        be_base=Base(Faction.BE, -3200.0, -3200.0),
        nf_base=Base(Faction.NF, 3200.0, 3200.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    return replace(state, terrain_result=terrain), terrain


def test_weighted_prop_zone_mix_respects_ratios_and_serializes() -> None:
    state, terrain = _flat_state()
    mix = (
        PropMixEntry("tree", "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl", 0.75),
        PropMixEntry("rock_large", "models/common/props_foliage/lake/rocklarge_a.mdl", 0.25),
    )
    zone = PropZone(
        zone_id="pzone-1",
        kind=PropZoneKind.FOREST,
        points=(
            Point2D(-2000.0, -2000.0),
            Point2D(2000.0, -2000.0),
            Point2D(2000.0, 2000.0),
            Point2D(-2000.0, 2000.0),
        ),
        density=2.5,
        mix=mix,
    )
    state_with_zone = replace(state, prop_zones=(zone,))
    assert deserialize_project(serialize_project(state_with_zone)) == state_with_zone

    placements = apply_prop_zones_and_erases(state_with_zone, terrain.heightfield, ())
    assert len(placements) >= 20
    counts = Counter(p.kind_id for p in placements)
    assert counts["tree"] > counts["rock_large"] > 0
    # Randomized angles span multiple quadrants.
    yaws = [p.yaw_degrees for p in placements]
    assert max(yaws) - min(yaws) > 180.0
    assert all(p.model_path in (mix[0].model_path, mix[1].model_path) for p in placements)


def test_spray_props_weighted_mix_and_random_angles() -> None:
    mix = (
        PropMixEntry("tree", None, 3.0),
        PropMixEntry("bush", None, 1.0),
    )
    props = generate_spray_props(
        (Point2D(-1000.0, 0.0), Point2D(1000.0, 0.0)),
        radius_hu=600.0,
        density=2.0,
        kind_id="tree",
        model_path=None,
        z_offset_hu=0.0,
        symmetry_mode=SymmetryMode.OFF,
        existing_prop_ids=(),
        seed=42,
        mix=mix,
    )
    assert len(props) >= 8
    kinds = {p.kind_id for p in props}
    assert "tree" in kinds
    assert len({round(p.yaw_degrees, 1) for p in props}) >= 5


def test_cliff_escarpment_carves_asymmetric_step_and_respects_mirror_symmetry() -> None:
    state, terrain = _flat_state()
    hf = terrain.heightfield
    # Draw from (-1024, 0) -> (1024, 0): left side (+Y) rises, right side (-Y) stays low.
    stroke = SculptStroke(
        kind=SculptKind.CLIFF,
        points=(Point2D(-1024.0, 0.0), Point2D(1024.0, 0.0)),
        radius_hu=768.0,
        strength=256.0,
    )
    vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, (stroke,))
    carved = HeightField(vals, hf.world_width_hu, hf.world_height_hu)
    assert carved.sample_world(0.0, 320.0) > 120.0
    assert carved.sample_world(0.0, -320.0) < 20.0

    # Mirror X reverses the mirrored polyline so the same +Y side stays elevated on both halves.
    sym_strokes = build_sculpt_strokes_symmetric(
        SculptKind.CLIFF,
        (Point2D(-2048.0, 0.0), Point2D(-512.0, 0.0)),
        radius_hu=640.0,
        strength=220.0,
        target_height_hu=None,
        symmetry_mode=SymmetryMode.MIRROR_X,
    )
    assert len(sym_strokes) == 2
    sym_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, sym_strokes)
    sym_hf = HeightField(sym_vals, hf.world_width_hu, hf.world_height_hu)
    assert abs(sym_hf.sample_world(-1280.0, 256.0) - sym_hf.sample_world(1280.0, 256.0)) < 1e-6


def test_propose_cliff_face_rocks_excludes_banned_models() -> None:
    state, terrain = _flat_state()
    rocks = propose_cliff_face_rocks(
        terrain.heightfield,
        (Point2D(-1024.0, 0.0), Point2D(1024.0, 0.0)),
        radius_hu=512.0,
        seed=7,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert len(rocks) >= 4
    for prop in rocks:
        assert prop.kind_id == "cliff_rock"
        assert prop.model_path is not None
        assert not is_banned_prop_model(prop.model_path, skin=2)


def test_cliff_sculpt_2d_hover_banner_and_drag_no_keyerror() -> None:
    from PySide6.QtWidgets import QApplication

    from core import GridSampling, Point2D, SculptKind, generate_terrain
    from ui.map_editor import MapEditor
    from ui.project_controller import ProjectController, new_project_state
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state())
    ctrl.replace_terrain(generate_terrain(ctrl.state, sampling=GridSampling(33, 33)))
    editor = MapEditor(ctrl)
    editor.resize(800, 600)
    editor.show()
    try:
        editor.set_tool(EditorTool.SCULPT)
        editor.tool_options_bar._set_sculpt_kind(SculptKind.CLIFF)
        editor._hover_world = Point2D(0.0, 0.0)
        editor._hover_screen = editor.transform.world_to_screen(Point2D(0.0, 0.0))
        app.processEvents()
        # Banner, cursor action tag, and paintEvent must not raise KeyError for SculptKind.CLIFF.
        banner = editor.active_context()
        assert "cliff" in banner[1].lower()
        assert editor._hover_action_text() is not None
        pix = editor.grab()
        assert not pix.isNull()
    finally:
        editor.close()


def test_prop_mix_dialog_accept_emits_prop_options_changed(monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication, QDialog

    from ui.map_overlay import MapToolOptionsBar
    import ui.prop_mix_dialog as mix_mod

    _app = QApplication.instance() or QApplication([])
    bar = MapToolOptionsBar()
    emitted: list[bool] = []
    bar.prop_options_changed.connect(lambda: emitted.append(True))

    class _FakeDialog:
        def __init__(self, current, parent=None) -> None:
            self._current = current

        def exec(self) -> int:
            return int(QDialog.DialogCode.Accepted)

        def mix_entries(self) -> tuple:
            return (("tree", 0.7), ("bush", 0.3))

    monkeypatch.setattr(mix_mod, "PropMixDialog", _FakeDialog)
    try:
        bar._open_prop_mix_dialog()
        assert bar.prop_mix == (("tree", 0.7), ("bush", 0.3))
        assert len(emitted) == 1
        assert "Mix (2)" in bar.prop_mix_button.text()
    finally:
        bar.close()
