from __future__ import annotations

from dataclasses import replace

import pytest

from core import (
    BorderStyle,
    History,
    SerializationError,
    SetBorderStyle,
    generate_terrain,
    project_from_dict,
    project_to_dict,
)
from tests.fixtures.project import phase1_project


def test_border_style_command_is_undoable_and_preserves_terrain_inputs() -> None:
    initial = phase1_project()
    terrain = generate_terrain(initial)
    initial = replace(initial, terrain_result=terrain)
    history = History(initial)
    changed = history.execute(SetBorderStyle(BorderStyle.FORTIFIED_WALL))
    assert changed.border_style is BorderStyle.FORTIFIED_WALL
    assert changed.terrain_result is terrain
    assert history.undo() == initial
    assert history.redo() == changed


def test_border_style_round_trips_and_missing_field_defaults_to_rock_edge() -> None:
    state = replace(phase1_project(), border_style=BorderStyle.FORTIFIED_WALL)
    payload = project_to_dict(state)
    assert project_from_dict(payload).border_style is BorderStyle.FORTIFIED_WALL
    del payload["border_style"]
    assert project_from_dict(payload).border_style is BorderStyle.ROCK_EDGE


def test_unknown_border_style_is_rejected() -> None:
    payload = project_to_dict(phase1_project())
    payload["border_style"] = "water"
    with pytest.raises(SerializationError) as error:
        project_from_dict(payload)
    assert error.value.code == "invalid_enum"


def test_border_style_combo_uses_command_and_preview_changes_visibly() -> None:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from ui import ProjectController
    from ui.terrain_panel import TerrainPreviewWidget, TerrainSettingsPanel

    app = QApplication.instance() or QApplication([])
    controller = ProjectController(phase1_project())
    panel = TerrainSettingsPanel(controller)
    panel.set_state(controller.state)
    index = panel.border_style_combo.findData(BorderStyle.FORTIFIED_WALL)
    panel.border_style_combo.setCurrentIndex(index)
    app.processEvents()
    assert controller.state.border_style is BorderStyle.FORTIFIED_WALL
    assert controller.can_undo
    assert panel.border_style_combo.currentData() is BorderStyle.FORTIFIED_WALL

    widget = TerrainPreviewWidget()
    widget.resize(320, 240)
    widget.set_project_state(controller.state)
    fortified = QImage(widget.size(), QImage.Format.Format_ARGB32)
    widget.render(fortified)
    widget.set_project_state(replace(controller.state, border_style=BorderStyle.ROCK_EDGE))
    rock = QImage(widget.size(), QImage.Format.Format_ARGB32)
    widget.render(rock)
    assert fortified != rock


def test_rock_edge_hull_opens_2_to_4_procedural_vistas_sealed_with_skybox_and_clips() -> None:
    import numpy as np

    from core.terrain.heightfield import HeightField
    from core.terrain.skybox_ring import procedural_vista_openings
    from source.world_hull import HULL_CEILING_CLEARANCE_HU, HULL_FLOOR_CLEARANCE_HU, build_world_hull

    # Build a synthetic ridge-rimmed heightfield with natural saddle dips on the borders.
    xs = np.linspace(-8192.0, 8192.0, 65)
    ys = np.linspace(-6144.0, 6144.0, 49)
    gx, gy = np.meshgrid(xs, ys)
    vals = 500.0 + 180.0 * np.sin(gx / 2400.0) + 140.0 * np.cos(gy / 2000.0)
    field = HeightField(values=vals, world_width_hu=16384.0, world_height_hu=12288.0)

    openings_a = procedural_vista_openings(field, seed=1337)
    openings_b = procedural_vista_openings(field, seed=1337)
    assert openings_a == openings_b
    assert 2 <= len(openings_a) <= 4
    # Multiple different edges opened for natural panoramic vistas.
    assert len({op.edge for op in openings_a}) >= 2

    hull = build_world_hull(
        field,
        BorderStyle.ROCK_EDGE,
        first_id=100,
        visgroup_id=2,
        tiles_x=16,
        tiles_y=12,
        seed=1337,
    )
    clip_solids = [s for s in hull if all(side.material == "tools/toolsclip" for side in s.sides)]
    full_sky_solids = [s for s in hull if all(side.material == "tools/toolsskybox" for side in s.sides)]
    rock_solids = [
        s for s in hull if any(side.material == "common/terrain/terrain_rock_02" for side in s.sides)
    ]

    # One tools/toolsclip barrier per procedural vista opening so players/vehicles cannot leave the map.
    assert len(clip_solids) == len(openings_a)
    # Full-height skybox brushes include floor + ceiling (2) PLUS at least one opened vista span per opening.
    assert len(full_sky_solids) >= 2 + len(openings_a)
    # Remaining closed rock spans still exist around the perimeter.
    assert len(rock_solids) > 10

    # Leak-tight check: every vista skybox wall spans full floor..ceiling, and every clip brush covers full height.
    expected_floor = float(vals.min()) - HULL_FLOOR_CLEARANCE_HU
    expected_ceiling = float(vals.max()) + HULL_CEILING_CLEARANCE_HU
    for sky_wall in full_sky_solids[2:]:
        zs = [pt.z for side in sky_wall.sides for pt in side.plane]
        assert min(zs) == pytest.approx(expected_floor)
        assert max(zs) == pytest.approx(expected_ceiling)
    for clip in clip_solids:
        zs = [pt.z for side in clip.sides for pt in side.plane]
        assert min(zs) <= float(vals.min()) - 256.0 + 1e-6
        assert max(zs) == pytest.approx(expected_ceiling)

    # Fortified wall remains fully enclosed with zero vista clip brushes.
    fort_hull = build_world_hull(
        field,
        BorderStyle.FORTIFIED_WALL,
        first_id=100,
        visgroup_id=2,
        tiles_x=16,
        tiles_y=12,
        seed=1337,
    )
    assert not any(side.material == "tools/toolsclip" for s in fort_hull for side in s.sides)
