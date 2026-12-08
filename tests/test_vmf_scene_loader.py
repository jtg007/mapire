"""Wave 1 acceptance tests: VMF loader, 3D skybox filtering, BSPSource cleanup, empty roundtrip, VBSP delta, and GUI."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from core.analysis import analyze_scene
from source.compiler import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity
from source.vmf_scene import (
    compare_vbsp_results,
    compare_vmf_structure,
    export_vmf_readonly_roundtrip,
    load_vmf_scene,
)
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state

TROPIC_VMF = Path("temp/emp_tropicvendetta_rc4_d.vmf")
MOUNTAIN_VMF = Path("temp/emp_s_mountain_pass_a1_v7b_global_smooth_cliff_feet.vmf")


def _box_solid_vmf(
    solid_id: int,
    first_side_id: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    material: str,
) -> str:
    # Standard axis-aligned box with Hammer CW-from-outside plane triplets
    sides = [
        (f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),  # top
        (f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),  # bottom
        (f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),  # left
        (f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),  # right
        (f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),  # back
        (f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),  # front
    ]
    blocks = []
    for offset, (plane, uax, vax) in enumerate(sides):
        blocks.append(
            f"""\t\tside
\t\t{{
\t\t\t"id" "{first_side_id + offset}"
\t\t\t"plane" "{plane}"
\t\t\t"material" "{material}"
\t\t\t"uaxis" "{uax}"
\t\t\t"vaxis" "{vax}"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}"""
        )
    return "\tsolid\n\t{\n\t\t\"id\" \"" + str(solid_id) + "\"\n" + "\n".join(blocks) + "\n\t}"


def _write_synthetic_bspsource_vmf(path: Path) -> Path:
    world_solids = "\n".join(
        [
            # Playable floor: -1024..1024, z=-64..0
            _box_solid_vmf(10, 100, -1024, -1024, -64, 1024, 1024, 0, "nature/grassfloor002a"),
            # Playerclip volume above floor (must NOT count as floor, must appear as inspection layer)
            _box_solid_vmf(11, 110, -256, -256, 0, 256, 256, 128, "tools/toolsplayerclip"),
            # Blockbullets volume
            _box_solid_vmf(12, 120, 300, -100, 0, 400, 100, 96, "tools/toolsblockbullets"),
            # Micro-brush (< 1 HU on all axes, BSPSource artifact -> skipped non-fatally)
            _box_solid_vmf(13, 130, 10, 10, 0, 10.4, 10.4, 0.4, "concrete/concretewall001a"),
            # Isolated 3D skybox room far below at z=-8000 (custom prefix common/tools/toolsskybox)
            _box_solid_vmf(14, 140, -256, -256, -8256, 256, 256, -7744, "common/tools/toolsskybox"),
            _box_solid_vmf(15, 150, -128, -128, -8100, 128, 128, -8050, "nature/grassfloor002a"),
        ]
    )
    comm_restrict_solid = _box_solid_vmf(20, 200, -900, -900, 0, -200, 900, 256, "tools/toolstrigger")
    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "6412"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
{world_solids}
}}
entity
{{
\t"id" "50"
\t"classname" "sky_camera"
\t"scale" "16"
\t"origin" "0 0 -8000"
}}
entity
{{
\t"id" "51"
\t"classname" "emp_info_params"
\t"NFRes" "450"
\t"ImpRes" "450"
\t"AllowedTeams" "0"
\t"origin" "0 0 64"
}}
entity
{{
\t"id" "52"
\t"classname" "emp_imp_commander"
\t"origin" "-512 0 16"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "53"
\t"classname" "emp_nf_commander"
\t"origin" "512 0 16"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "54"
\t"classname" "emp_info_player_NF"
\t"spawnEnabled" "1"
\t"pointNumber" "1"
\t"origin" "480 64 16"
}}
entity
{{
\t"id" "55"
\t"classname" "emp_resource_point"
\t"targetname" "res_mid"
\t"ResourcesSecond" "1.5"
\t"origin" "0 256 16"
\tconnections
\t{{
\t\t"OnEnable" "res_prop_mid,InputEnable,,0,-1"
\t}}
}}
entity
{{
\t"id" "56"
\t"classname" "func_instance"
\t"file" "instances/bunker_tower.vmf"
\t"origin" "128 -256 32"
}}
entity
{{
\t"id" "57"
\t"classname" "emp_comm_restrict"
{comm_restrict_solid}
}}
entity
{{
\t"id" "58"
\t"classname" "prop_static"
\t"model" "models/missing_custom/rock_xyz.mdl"
\t"origin" "0 -128 0"
\t"angles" "0 45 0"
}}
"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


def test_synthetic_vmf_skybox_tools_instance_microbrush_and_roundtrip(tmp_path: Path):
    src_vmf = _write_synthetic_bspsource_vmf(tmp_path / "synthetic_emp.vmf")
    orig_sha = hashlib.sha256(src_vmf.read_bytes()).hexdigest()

    backend = load_vmf_scene(src_vmf, game_dir=None, use_disk_cache=False)
    st = backend.base_data.stats
    bounds = backend.surface.bounds

    # 1. 3D skybox at z=-8000 must be filtered out and not distort playable bounds!
    assert st.skybox_solids_filtered >= 2
    assert bounds.min_z >= -128.0
    assert bounds.max_z <= 64.0
    assert abs(bounds.width_hu - 2048.0) < 4.0

    # 2. BSPSource micro-brush (< 1 HU) skipped gracefully with non-fatal warning
    assert st.micro_brushes_skipped == 1
    warn_codes = {w.code for w in backend.load_warnings()}
    assert "MICRO_BRUSHES_SKIPPED" in warn_codes
    assert "FUNC_INSTANCE_DETECTED" in warn_codes
    assert "MISSING_MDL_ASSETS" in warn_codes

    # 3. Clip / blockbullets / comm_restrict / func_instance exposed as inspection layers, NOT floor
    cats = {v.category for v in backend.inspection_volumes()}
    assert {"playerclip", "blockbullets", "comm_restrict", "func_instance"}.issubset(cats)
    # Ground at (0, 0) must be z=0 (floor), NOT z=128 (top of playerclip!)
    g_mid = backend.surface.sample_ground(0.0, 0.0)
    assert g_mid is not None and abs(g_mid.z - 0.0) < 0.5

    # 4. Analysis respects emp_comm_restrict over BE base (-512, 0)
    from core.analysis import measure_build_areas_scene

    report = analyze_scene(backend)
    assert report.comm_restrict_cell_count > 0
    local_ba, local_restr = measure_build_areas_scene(backend, base_radius_hu=400.0)
    assert local_restr > 0
    by_base = {b.label: b.side_hu for b in local_ba.bases}
    assert by_base["commander-NF"] > by_base["commander-BE"]

    # 5. Non-destructive export refuses to overwrite source and preserves casing + outputs losslessly
    with pytest.raises(ValueError):
        export_vmf_readonly_roundtrip(src_vmf, src_vmf)
    exported = export_vmf_readonly_roundtrip(src_vmf, tmp_path / "synthetic_emp_mapire.vmf")
    assert hashlib.sha256(src_vmf.read_bytes()).hexdigest() == orig_sha
    diff = compare_vmf_structure(src_vmf, exported)
    assert diff.is_lossless, f"Roundtrip diff not lossless: {diff}"
    exp_text = exported.read_text(encoding="utf-8")
    assert '"emp_info_player_NF"' in exp_text
    assert '"NFRes"' in exp_text
    assert '"ResourcesSecond"' in exp_text
    assert '"OnEnable"' in exp_text


def test_vbsp_compile_delta_comparison():
    base_with_preexisting_leak = CompileResult(
        success=False,
        stage=CompileStage.VBSP,
        return_code=0,
        command=("vbsp",),
        stdout="**** leaked ****\nAreaportal brush 12 touches 1 area",
        stderr="",
        output_bsp_path=None,
        duration_seconds=1.0,
        diagnostics=(CompileDiagnostic("leak_detected", "pre-existing leak", DiagnosticSeverity.WARNING),),
    )
    same_exported = base_with_preexisting_leak
    assert compare_vbsp_results(base_with_preexisting_leak, same_exported).no_regressions is True

    regressed = CompileResult(
        success=False,
        stage=CompileStage.VBSP,
        return_code=1,
        command=("vbsp",),
        stdout="**** leaked ****\nAreaportal brush 12 touches 1 area\nAreaportal brush 99 invalid",
        stderr="Fatal error: bad displacement",
        output_bsp_path=None,
        duration_seconds=1.0,
        diagnostics=(CompileDiagnostic("displacement_error", "bad disp", DiagnosticSeverity.ERROR),),
    )
    delta = compare_vbsp_results(base_with_preexisting_leak, regressed)
    assert delta.no_regressions is False
    assert "displacement_error" in delta.new_error_codes
    assert len(delta.new_areaportal_errors) == 1


@pytest.mark.parametrize("vmf_path", [TROPIC_VMF, MOUNTAIN_VMF])
def test_real_empires_vmf_load_analysis_and_lossless_roundtrip(vmf_path: Path, tmp_path: Path):
    if not vmf_path.is_file():
        pytest.skip(f"Local real Empires VMF not present: {vmf_path}")

    backend = load_vmf_scene(vmf_path, use_disk_cache=False)
    st = backend.base_data.stats
    bounds = backend.surface.bounds

    # 3D skybox filtered out cleanly (neither bounds nor Z distorted by sky_camera at -6510 / -12000)
    assert st.skybox_solids_filtered > 0
    assert bounds.min_z > -2500.0
    assert st.triangles > 10_000

    # Lossless empty roundtrip (0 lost brushes, displacements, entities, outputs, casing)
    out = export_vmf_readonly_roundtrip(vmf_path, tmp_path / f"{vmf_path.stem}_mapire.vmf")
    diff = compare_vmf_structure(vmf_path, out)
    assert diff.is_lossless, f"Roundtrip diff on {vmf_path.name}: {diff}"

    # Plausible measured analyses
    report = analyze_scene(backend)
    assert report.relief.elevation_range_hu > 100.0
    assert 0.0 < report.corridors.traversable_fraction <= 1.0
    assert len(report.build_areas.bases) == 2
    assert len(report.sightlines.observers) >= 2
    if vmf_path == TROPIC_VMF:
        assert report.comm_restrict_cell_count > 0


def test_gui_read_only_vmf_mode_locks_generators_and_fast_static_pan_zoom(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    del app
    target_vmf = TROPIC_VMF if TROPIC_VMF.is_file() else _write_synthetic_bspsource_vmf(tmp_path / "gui_test.vmf")

    controller = ProjectController(new_project_state())
    win = MainWindow(controller, game_dir=None)
    win.resize(1200, 800)
    win.show()
    QApplication.processEvents()

    # Regression: unlaid-out VmfInspectorPanel must NEVER sit over File/Edit in the menu bar!
    mb = win.menuBar()
    for menu_action in mb.actions()[:2]:
        pt = mb.mapTo(win, mb.actionGeometry(menu_action).center())
        assert win.childAt(pt) is mb, f"Menu '{menu_action.text()}' obscured by {win.childAt(pt)}"

    # Single authoritative VMF entry point: File -> open_vmf_scene (legacy analyze_vmf_geometry removed)
    assert "analyze_vmf_geometry" not in win._actions
    assert not hasattr(win, "imported_geometry_panel")
    assert "Overlay" in win._actions["open_vmf_scene"].text()

    # Open read-only VMF scene (also proves srctools parsing is immune to Qt LC_NUMERIC!)
    from ui.map_overlay import VIEW_3D, VIEW_TERRAIN
    from ui.tools import EditorTool

    win.map_editor.set_tool(EditorTool.SIDE_ROUTE)
    win.open_vmf_scene(target_vmf, use_disk_cache=False)
    win.wait_for_pending_io()
    assert win.scene_controller.is_external_scene_active is True
    assert win.scene_controller.vmf_backend is not None
    assert win.scene_controller.vmf_backend.base_data.stats.skybox_solids_filtered > 0
    assert win.scene_controller.vmf_backend.surface.bounds.min_z > -2500.0
    # Procedural tools disabled & tool reset to SELECT; warnings list wraps text
    assert win.map_editor.current_tool is EditorTool.SELECT
    assert win.tool_rail.button_for_tool(EditorTool.SELECT).isEnabled() is True
    assert win.tool_rail.button_for_tool(EditorTool.MEASURE).isEnabled() is True
    assert win.tool_rail.button_for_tool(EditorTool.SIDE_ROUTE).isEnabled() is True
    assert win.map_editor.tool_actions[EditorTool.SIDE_ROUTE].isEnabled() is True
    assert win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].isEnabled() is False
    assert win.map_editor.tool_options_bar.submode_bar.is_tool_enabled(EditorTool.CURVE_ROUTE) is False
    assert win.vmf_inspector_panel.warnings_list.wordWrap() is True
    # 3D view button must be enabled and switching to 3D must succeed cleanly
    assert win.map_editor.view_switch.buttons[VIEW_3D].isEnabled() is True
    win.map_editor.set_view_mode(VIEW_3D, user=True)
    assert win.viewport_3d is not None
    assert win.map_stack.currentWidget() is win.viewport_3d
    win.map_editor.set_view_mode(VIEW_TERRAIN, user=True)
    assert win.map_stack.currentWidget() is win.map_editor
    assert win._actions["generate_terrain"].isEnabled() is False
    assert win._actions["compare_seeds"].isEnabled() is False
    assert win._actions["export_vmf_scene"].isEnabled() is True
    assert win._actions["close_vmf_scene"].isEnabled() is True
    assert win.terrain_workflow_panel.isEnabled() is False

    # Measure warm 2D frame time during pan/zoom with static background cache
    editor = win.map_editor
    editor.resize(QSize(1024, 768))
    canvas = QImage(1024, 768, QImage.Format.Format_ARGB32)
    # First paint populates static pixmap cache
    editor.render(canvas)

    frame_times_ms: list[float] = []
    for step in range(5):
        editor.transform.pan(12.0, -8.0)
        editor.transform.zoom_at(1.05 if step % 2 == 0 else 0.96, 512.0, 384.0)
        t0 = time.perf_counter()
        editor.render(canvas)
        frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_frame_ms = sorted(frame_times_ms)[len(frame_times_ms) // 2]
    assert median_frame_ms < 50.0, f"2D static-cache pan/zoom frame too slow: {median_frame_ms:.1f} ms"

    # Toggle inspection layers and verify clean return to procedural mode
    win._on_vmf_inspection_layers_changed(frozenset({"playerclip", "comm_restrict"}))
    assert "playerclip" in win.scene_controller.enabled_inspection_layers

    win._close_vmf_scene()
    QApplication.processEvents()
    assert win.scene_controller.is_external_scene_active is False
    assert win._actions["generate_terrain"].isEnabled() is True
    assert win.terrain_workflow_panel.isEnabled() is True
    # Menu bar must still be unobstructed after closing the VMF tab
    for menu_action in mb.actions()[:2]:
        pt = mb.mapTo(win, mb.actionGeometry(menu_action).center())
        assert win.childAt(pt) is mb, f"Menu '{menu_action.text()}' obscured after close by {win.childAt(pt)}"
    win.close()
