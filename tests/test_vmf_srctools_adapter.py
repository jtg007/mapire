"""Contract and regression tests for srctools adapter, bounded History, visible VMF preview errors, and VMF sculpt cancel."""

from __future__ import annotations

import ast
import math
from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent
from PySide6.QtWidgets import QApplication
import pytest
from srctools import Keyvalues, VMF

from core import AddResource, ProjectState, Resource
from core.history import DEFAULT_MAX_HISTORY_DEPTH, History
from source.vmf_scene import export_vmf_with_overlay, load_vmf_scene
from source.vmf_scene.srctools_adapter import (
    SrctoolsContractError,
    apply_displacement_deltas_to_side,
    ensure_world_solid_visgroups,
    get_displacement_vertices,
    index_displacement_sides,
)
from tests.fixtures.project import phase1_project
from tests.test_offline_invariants import _write_combined_synthetic_vmf
from ui.main_window import MainWindow
from ui.map_editor import EditorTool
from ui.project_controller import ProjectController


REPO_ROOT = Path(__file__).resolve().parents[1]


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_exporter_and_loader_never_touch_private_srctools_disp_verts() -> None:
    """exporter.py and loader.py must route displacement access strictly through srctools_adapter without _disp_verts."""

    for rel in ("source/vmf_scene/exporter.py", "source/vmf_scene/loader.py", "source/vmf_scene/srctools_adapter.py"):
        source_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=rel)
        private_attrs = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "_disp_verts"
        ]
        assert not private_attrs, f"{rel} still accesses private srctools attribute _disp_verts"


def test_srctools_adapter_public_displacement_access_and_delta_roundtrip(tmp_path: Path) -> None:
    """get_displacement_vertices and apply_displacement_deltas_to_side work via public Side[x, y] and roundtrip losslessly."""

    vmf_path = _write_combined_synthetic_vmf(tmp_path / "disp_contract.vmf")
    vmf = VMF.parse(Keyvalues.parse(vmf_path.read_text(encoding="utf-8")))

    disp_map = index_displacement_sides(vmf)
    assert set(disp_map.keys()) == {100, 200}

    side100 = disp_map[100]
    verts = get_displacement_vertices(side100)
    assert verts is not None
    assert len(verts) == 25  # power 2 -> 5x5

    # Non-displacement side returns None cleanly.
    non_disp = next(s for s in vmf.brushes[0].sides if not s.is_disp)
    assert get_displacement_vertices(non_disp) is None

    # Mutate Z and alpha through adapter, export, and re-parse.
    modified = apply_displacement_deltas_to_side(
        side100,
        dz_by_index={"0": 42.5, "12": -18.25},
        d_alpha_by_index={"0": 0.5, "12": 2.0},
    )
    assert modified is True
    reparsed = VMF.parse(Keyvalues.parse(vmf.export(inc_version=False)))
    reparsed_verts = get_displacement_vertices(index_displacement_sides(reparsed)[100])
    assert reparsed_verts is not None
    v0 = reparsed_verts[0]
    v12 = reparsed_verts[12]
    assert math.isclose(float(v0.normal.z) * float(v0.distance), 42.5, abs_tol=1e-3)
    assert math.isclose(float(v12.normal.z) * float(v12.distance), -18.25, abs_tol=1e-3)
    assert math.isclose(float(v0.alpha), 127.5, abs_tol=1e-3)
    assert math.isclose(float(v12.alpha), 255.0, abs_tol=1e-3)


def test_srctools_adapter_raises_contract_error_on_broken_displacement_side() -> None:
    """If a side reports is_disp=True with valid disp_size>=3 but breaks Side[x, y], SrctoolsContractError is raised."""

    class BrokenDispSide:
        is_disp = True
        disp_size = 5

        def __getitem__(self, pos: tuple[int, int]):
            raise TypeError("broken srctools indexing")

    with pytest.raises(SrctoolsContractError):
        get_displacement_vertices(BrokenDispSide())  # type: ignore[arg-type]


def test_structured_world_solid_visgroups_handles_missing_color_reordered_editor_and_hidden() -> None:
    """Visgroup attachment on world solids must NOT rely on a 'color' line or fixed editor key order."""

    raw_vmf = """versioninfo
{
\t"editorversion" "400"
}
visgroups
{
\tvisgroup
\t{
\t\t"name" "mapire_block_zones"
\t\t"visgroupid" "9"
\t\t"color" "220 75 110"
\t}
}
world
{
\t"id" "1"
\t"classname" "worldspawn"
\tsolid
\t{
\t\t"id" "10"
\t\tside
\t\t{
\t\t\t"id" "100"
\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"
\t\t\t"material" "TOOLS/TOOLSCLIP"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t}
\t\teditor
\t\t{
\t\t\t"visgroupshown" "1"
\t\t\t"visgroupautoshown" "1"
\t\t}
\t}
\tsolid
\t{
\t\t"id" "11"
\t\tside
\t\t{
\t\t\t"id" "101"
\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"
\t\t\t"material" "TOOLS/TOOLSCLIP"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t}
\t}
\thidden
\t{
\t\tsolid
\t\t{
\t\t\t"id" "12"
\t\t\tside
\t\t\t{
\t\t\t\t"id" "102"
\t\t\t\t"plane" "(0 64 64) (64 64 64) (64 0 64)"
\t\t\t\t"material" "TOOLS/TOOLSCLIP"
\t\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t}
\t\t\teditor
\t\t\t{
\t\t\t\t"visgroupshown" "0"
\t\t\t}
\t\t}
\t}
}
"""
    updated = ensure_world_solid_visgroups(raw_vmf, {10: (9,), 11: (9,), 12: (9,)})
    # Idempotent on second application (never duplicates visgroupid).
    assert ensure_world_solid_visgroups(updated, {10: (9,), 11: (9,), 12: (9,)}) == updated

    parsed = VMF.parse(Keyvalues.parse(updated))
    by_id = {int(s.id): s for s in parsed.brushes}
    assert 9 in by_id[10].visgroup_ids
    assert 9 in by_id[11].visgroup_ids
    assert 9 in by_id[12].visgroup_ids
    assert by_id[12].hidden is True


def test_history_enforces_bounded_undo_depth() -> None:
    """core.history.History bounds undo snapshots by default (max_depth=200) to prevent unbounded RAM growth."""

    base = phase1_project()
    default_hist = History(base)
    assert default_hist.max_depth == DEFAULT_MAX_HISTORY_DEPTH == 200

    bounded = History(base, max_depth=4)
    for idx in range(7):
        bounded.execute(AddResource(Resource(f"r_cap_{idx}", float(-2000 + idx * 400), 500.0)))

    assert len(bounded.state.resources) == len(base.resources) + 7
    undo_steps = 0
    while bounded.can_undo:
        bounded.undo()
        undo_steps += 1
    assert undo_steps == 4
    assert len(bounded.state.resources) == len(base.resources) + 3

    with pytest.raises(ValueError, match="max_depth"):
        History(base, max_depth=0)


def test_open_vmf_scene_surfaces_visible_warning_on_preview_package_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MainWindow.open_vmf_scene must log and show a visible status warning when preview asset decoding fails."""

    _app()
    vmf_path = _write_combined_synthetic_vmf(tmp_path / "preview_fail.vmf")

    def boom_preview(*_args, **_kwargs):
        raise RuntimeError("corrupt VPK header")

    monkeypatch.setattr(
        "source.vmf_scene.vmf_preview_assets.build_vmf_preview_package",
        boom_preview,
    )

    win = MainWindow(ProjectController(ProjectState(map_name="preview_fail", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        with caplog.at_level("WARNING"):
            win.open_vmf_scene(vmf_path, use_disk_cache=False)
            win.wait_for_pending_io()
        status_text = win.statusBar().currentMessage()
        assert "Warning" in status_text or "warning" in status_text.lower()
        assert "corrupt VPK header" in status_text
        assert any("corrupt VPK header" in rec.getMessage() for rec in caplog.records)
    finally:
        win.close()


def test_vmf_sculpt_escape_and_focus_loss_cancel_uncommitted_preview(tmp_path: Path) -> None:
    """Pressing Esc or losing focus during a live VMF sculpt drag discards uncommitted dabs via cancel_vmf_displacement_preview."""

    _app()
    vmf_path = _write_combined_synthetic_vmf(tmp_path / "sculpt_cancel.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="preview_fail", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        backend = win.scene_controller.vmf_backend
        assert backend is not None

        verts_before = backend.displacement_engine.current_channels_readonly()[0].copy()
        base_z_sum = float(verts_before[:, 2].sum())

        # Ensure 3D viewport is created and in SCULPT tool.
        vp = win._ensure_viewport_3d()
        win.map_editor.set_tool(EditorTool.SCULPT)
        vp.set_tool(EditorTool.SCULPT, emit=False)

        # 1) Simulate in-progress 3D VMF sculpt drag + Escape cancellation.
        vp.canvas._vmf_sculpt_active = True
        vp.canvas._vmf_sculpt_last_xy = (0.0, 0.0)
        win._vmf_presenter.on_sculpt_dab_3d("raise", 0.0, 0.0, 512.0, 120.0, None)
        assert float(backend.displacement_engine.current_channels_readonly()[0][:, 2].sum()) > base_z_sum + 20.0
        assert vp.has_active_gesture() is True

        vp.handle_escape()
        assert vp.canvas._vmf_sculpt_active is False
        assert float(backend.displacement_engine.current_channels_readonly()[0][:, 2].sum()) == pytest.approx(base_z_sum)
        assert backend.overlay.displacement_deltas == ()
        assert not backend.history.can_undo

        # 2) Simulate in-progress 3D VMF sculpt drag + focusOutEvent cancellation.
        vp.canvas._vmf_sculpt_active = True
        vp.canvas._vmf_sculpt_last_xy = (0.0, 0.0)
        win._vmf_presenter.on_sculpt_dab_3d("raise", 0.0, 0.0, 512.0, 120.0, None)
        assert float(backend.displacement_engine.current_channels_readonly()[0][:, 2].sum()) > base_z_sum + 20.0

        vp.canvas.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.ActiveWindowFocusReason))
        assert vp.canvas._vmf_sculpt_active is False
        assert float(backend.displacement_engine.current_channels_readonly()[0][:, 2].sum()) == pytest.approx(base_z_sum)
        assert backend.overlay.displacement_deltas == ()

        # 3) Simulate in-progress 2D VMF sculpt drag + Escape and focusOutEvent cancellation.
        win.map_editor._vmf_sculpt_points = [(0.0, 0.0), (128.0, 0.0)]
        assert win.map_editor.has_active_gesture() is True
        win.map_editor.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert win.map_editor._vmf_sculpt_points is None
        assert backend.overlay.displacement_deltas == ()

        win.map_editor._vmf_sculpt_points = [(0.0, 0.0)]
        win.map_editor.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.ActiveWindowFocusReason))
        assert win.map_editor._vmf_sculpt_points is None
    finally:
        win.close()
