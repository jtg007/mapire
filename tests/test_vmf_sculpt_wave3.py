"""Wave 3 tests: non-destructive VMF displacement sculpting, alpha painting, seam stitching, base/resource/plot tools & export (D-162)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from core.scene import default_sidecar_path, save_overlay_sidecar
from source.vmf_scene import (
    compare_vmf_structure,
    export_vmf_with_overlay,
    load_vmf_scene,
)

_TROPIC_VMF = Path("temp/emp_tropicvendetta_rc4_d.vmf")


def _disp_rows(power: int, *, normal: str = "0 0 1", dist: str = "0", alpha: str = "0") -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines = []
    d_lines = []
    a_lines = []
    for r in range(size):
        n_vals = " ".join([normal] * size)
        d_vals = " ".join([dist] * size)
        a_vals = " ".join([alpha] * size)
        n_lines.append(f'\t\t\t\t"row{r}" "{n_vals}"')
        d_lines.append(f'\t\t\t\t"row{r}" "{d_vals}"')
        a_lines.append(f'\t\t\t\t"row{r}" "{a_vals}"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _write_two_tile_disp_vmf(path: Path) -> Path:
    """Create a clean 2-displacement VMF sharing a seam along X = 0 (Power 2: 5x5 each)."""
    n_txt, d_txt, a_txt = _disp_rows(2)

    def _tile_solid(solid_id: int, side_base: int, x0: int, x1: int) -> str:
        return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{side_base}"
\t\t\t"plane" "({x0} 512 0) ({x1} 512 0) ({x1} -512 0)"
\t\t\t"material" "NATURE/BLENDGRASSGRAVEL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "2"
\t\t\t\t"startposition" "[{x0} -512 0]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{d_txt}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{n_txt.replace('0 0 1', '0 0 0')}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{a_txt}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0} -512 -64) ({x1} -512 -64) ({x1} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0} 512 0) ({x0} -512 0) ({x0} -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1} -512 0) ({x1} 512 0) ({x1} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1} 512 0) ({x0} 512 0) ({x0} 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x0} -512 0) ({x1} -512 0) ({x1} -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""

    text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8864"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"classname" "worldspawn"
\t"skyname" "empsky_day3_"
{_tile_solid(10, 100, -1024, 0)}
{_tile_solid(11, 200, 0, 1024)}
}}
entity
{{
\t"id" "301"
\t"classname" "emp_imp_commander"
\t"origin" "-512 0 0"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "302"
\t"classname" "emp_nf_commander"
\t"origin" "512 0 0"
\t"angles" "0 180 0"
}}
"""
    path.write_text(text, encoding="utf-8")
    return path


def test_vmf_displacement_sculpt_seam_stitch_undo_sidecar_and_export(tmp_path: Path) -> None:
    src = _write_two_tile_disp_vmf(tmp_path / "seam_test.vmf")
    orig_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    be = load_vmf_scene(src, load_sidecar=False)
    assert be.capabilities.supports_displacement_deltas is True
    assert be.displacement_engine.patch_count == 2
    assert be.displacement_engine.seam_group_count == 5  # 5 shared edge vertices along X=0

    # Sculpt right across the shared seam at (0, 0)
    assert be.apply_displacement_stroke("raise", ((0.0, 0.0),), radius_hu=640.0, strength=180.0)
    assert len(be.overlay.displacement_deltas) == 2

    # Verify zero seam crack between left and right displacement along X=0
    verts, _norms, alphas = be.displacement_engine.current_channels_readonly()
    for members, _same_mat in be.displacement_engine._seam_groups:
        zs = verts[members, 2]
        assert float(zs.max() - zs.min()) < 1e-4

    hit_center = be.surface.sample_ground(0.0, 0.0)
    assert hit_center is not None and hit_center.z > 40.0
    raised_z = hit_center.z

    # Paint blend alpha across the seam
    assert be.apply_displacement_stroke("alpha_raise", ((0.0, 0.0),), radius_hu=640.0, strength=100.0)
    verts2, _n2, alphas2 = be.displacement_engine.current_channels_readonly()
    assert float(alphas2.max()) > 0.15
    for members, same_mat in be.displacement_engine._seam_groups:
        if same_mat:
            als = alphas2[members]
            assert float(als.max() - als.min()) < 1e-4

    # Save sidecar -> reload VMF -> verify exact sculpted height & alpha restored!
    sc_path = default_sidecar_path(src)
    save_overlay_sidecar(be.overlay, sc_path)
    reloaded = load_vmf_scene(src, load_sidecar=True)
    hit_reloaded = reloaded.surface.sample_ground(0.0, 0.0)
    assert hit_reloaded is not None
    assert math.isclose(hit_reloaded.z, raised_z, abs_tol=0.1)
    assert float(reloaded.displacement_engine.current_channels_readonly()[2].max()) > 0.15

    # Merge export twice -> deterministic bytes, original untouched, and exported VMF carries exact sculpted Z/alpha!
    out1 = tmp_path / "seam_test_mapire_1.vmf"
    out2 = tmp_path / "seam_test_mapire_2.vmf"
    rep1 = export_vmf_with_overlay(src, be.overlay, output_vmf_path=out1)
    rep2 = export_vmf_with_overlay(src, be.overlay, output_vmf_path=out2)
    assert rep1.displacements_edited_count == 2
    assert out1.read_bytes() == out2.read_bytes()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_sha

    diff = compare_vmf_structure(src, out1)
    assert diff.is_lossless

    exported_scene = load_vmf_scene(out1, load_sidecar=False)
    hit_exp = exported_scene.surface.sample_ground(0.0, 0.0)
    assert hit_exp is not None
    assert math.isclose(hit_exp.z, raised_z, abs_tol=0.25)
    assert float(exported_scene.displacement_engine.current_channels_readonly()[2].max()) > 0.15

    # Undo/Redo and Clear Sculpt
    assert be.undo()  # undoes alpha paint
    assert float(be.displacement_engine.current_channels_readonly()[2].max()) < 1e-4
    assert be.undo()  # undoes raise
    hit_orig = be.surface.sample_ground(0.0, 0.0)
    assert hit_orig is not None and abs(hit_orig.z) < 1e-2
    assert be.redo()
    assert be.clear_displacement_deltas()
    assert not be.overlay.displacement_deltas


def test_vmf_build_plot_plateau_commander_and_resource_tools(tmp_path: Path) -> None:
    src = _write_two_tile_disp_vmf(tmp_path / "tools_test.vmf")
    be = load_vmf_scene(src, load_sidecar=False)

    # Plateau raises a flat-topped region
    assert be.apply_displacement_stroke("plateau", ((0.0, 0.0),), radius_hu=512.0, strength=96.0, target_z=128.0)
    hit_top = be.surface.sample_ground(0.0, 0.0)
    assert hit_top is not None and hit_top.z > 80.0

    # Build plot flattens back to target Z=20
    assert be.apply_displacement_stroke("build_plot", ((0.0, 0.0),), radius_hu=512.0, strength=100.0, target_z=20.0)
    hit_flat = be.surface.sample_ground(0.0, 0.0)
    assert hit_flat is not None and math.isclose(hit_flat.z, 20.0, abs_tol=1.0)

    # Move BE commander -> updates anchors live
    moved_be = be.place_faction_commander("BE", -256.0, 128.0)
    assert moved_be.classname.lower() == "emp_imp_commander"
    assert math.isclose(moved_be.origin[0], -256.0, abs_tol=1e-2)
    be_anchor = next(a for a in be.analysis_anchors().bases if a.faction == "BE")
    assert math.isclose(be_anchor.x, -256.0, abs_tol=1e-2)

    # Add resource node -> creates linked resource_point + resource_point_prop with OnDisable/OnEnable in 1 undo step
    pt_obj, prop_obj = be.add_resource_node(128.0, -128.0)
    assert pt_obj.classname == "emp_resource_point"
    assert prop_obj.classname == "emp_resource_point_prop"
    assert prop_obj.model == "models/props_wasteland/rockcliff01b.mdl"
    exported_vmf = tmp_path / "tools_test_res_mapire.vmf"
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=exported_vmf)
    exported_text = exported_vmf.read_text(encoding="utf-8")
    prop_tname = dict(prop_obj.kv)["targetname"]
    assert f'"OnDisable" "{prop_tname},InputDisable,,0,-1"' in exported_text
    assert f'"OnEnable" "{prop_tname},InputEnable,,0,-1"' in exported_text
    assert be.undo()
    assert be.objects.get(pt_obj.object_id) is None
    assert be.objects.get(prop_obj.object_id) is None


@pytest.mark.skipif(not _TROPIC_VMF.is_file(), reason="Real tropicvendetta VMF not present")
def test_real_tropicvendetta_sculpt_and_lossless_export(tmp_path: Path) -> None:
    be = load_vmf_scene(_TROPIC_VMF, load_sidecar=False)
    assert be.displacement_engine.patch_count == 256
    assert be.displacement_engine.seam_group_count > 1000

    hit_before = be.surface.sample_ground(0.0, 0.0)
    assert hit_before is not None
    assert be.preview_displacement_brush("raise", 0.0, 0.0, radius_hu=1024.0, strength=120.0)
    assert be.commit_displacement_preview()
    hit_after = be.surface.sample_ground(0.0, 0.0)
    assert hit_after is not None and hit_after.z > hit_before.z + 20.0

    out = tmp_path / "tropic_sculpted_mapire.vmf"
    rep = export_vmf_with_overlay(_TROPIC_VMF, be.overlay, output_vmf_path=out)
    assert rep.displacements_edited_count >= 1
    assert compare_vmf_structure(_TROPIC_VMF, out).is_lossless


def test_gui_wave3_vmf_tools_unlocked_and_interactive(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from core import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    assert app is not None
    src = _write_two_tile_disp_vmf(tmp_path / "gui_wave3.vmf")

    win = MainWindow(ProjectController(ProjectState(map_name="gui_wave3", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(src, use_disk_cache=False)
        win.wait_for_pending_io()
        assert win.tool_rail.button_for_tool(EditorTool.DELETE) is None
        for tool in (
            EditorTool.SELECT,
            EditorTool.BE_BASE,
            EditorTool.NF_BASE,
            EditorTool.RESOURCE,
            EditorTool.BUILD_PLOT,
            EditorTool.PROP,
            EditorTool.WALKABILITY_ZONE,
            EditorTool.SCULPT,
            EditorTool.MEASURE,
        ):
            assert win.tool_rail.button_for_tool(tool).isEnabled(), f"Expected group for {tool} enabled in VMF mode"
            assert win.map_editor.tool_actions[tool].isEnabled(), f"Expected action for {tool} enabled in VMF mode"

        # Live 3D sculpt dab + commit + build plot + base + resource + clear
        win._vmf_presenter.on_sculpt_dab_3d("raise", 0.0, 0.0, 512.0, 96.0, None)
        win._vmf_presenter.on_sculpt_committed_3d()
        assert len(win.scene_controller.vmf_backend.overlay.displacement_deltas) == 2
        assert win.vmf_inspector_panel.scene_tab.clear_sculpts_btn.isEnabled()

        win._vmf_presenter.on_base_3d("BE", -192.0, 64.0, 10.0)
        win._vmf_presenter.on_resource_3d(256.0, -64.0, 10.0)
        win._vmf_presenter.on_build_plot_2d(0.0, 0.0, 384.0)
        win._vmf_presenter.on_clear_sculpts()
        assert not win.scene_controller.vmf_backend.overlay.displacement_deltas
    finally:
        win.close()
