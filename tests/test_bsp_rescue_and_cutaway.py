"""Etappe 3 regression suite: 1-Click BSP-Rescue, 2D/3D Z-Cutaway, and Hammer-style Quick-Hide.

Verifies:
1. 1-Click BSP-Rescue:
   - Detects Power-4 displacements, banned prop models, ``rockcliff_cluster*`` skin 0,
     unsafe ``farz="-1"`` / missing Master ``env_fog_controller``, ``sky_camera`` divided-by-16
     fog mismatch, and sunken/floating team spawns.
   - Applies ALL fixes in strictly ONE atomic Undo step, is idempotent on re-check, reverts
     cleanly in 1 Undo, preserves the original base VMF untouched on disk, and enforces Hard
     Source Engine Rules in non-destructive VMF export (``farz >= 49152``, ``fogenable "1"``,
     ``spawnflags "1"``, 1:1 unscaled ``sky_camera`` fog never divided by 16).
   - MainWindow runs the check asynchronously off-main-thread after load and wires both the
     Check-tab rescue banner and top VMF mode banner pill synchronously with Undo/Redo.
2. Z-Cutaway (2D & 3D):
   - ``ZCutawayState`` bounds/clamping/reset + ``uCutawayEnabled``/``uCutawayZ`` across all 6 GLSL shaders.
   - Slices a multi-story bunker roof in 2D CPU TopDown rendering AND 3D BVH raycast (passing
     straight through the sliced roof to hit the interior floor) while skipping rooftop entities
     above ``cut_z`` in 2D/3D picking & marquee — without altering exported VMF geometry.
   - 2D and 3D 28 px ``Z-Cut`` header controls stay 1:1 synchronized in ``MainWindow``.
3. Hammer++-style Quick-Hide (``H`` / ``Shift+H`` / ``Alt+H``):
   - Hides/isolates selected entities AND world/detail solids in ``O(M)`` with ZERO ``TriangleBVH``
     rebuild (``bvh_after is bvh_before``), updating ``display_mesh``, ``VmfMaterialBatch``
     vertices, 3D BVH raycast passthrough, 2D TopDown CPU render, 2D/3D picking & marquee,
     and keeping VMF export completely unaltered.
   - ``MainWindow`` shortcuts obey text-input focus guards, context-menu actions (Hide/Isolate/
     Unhide All + Hide/Isolate Solid), and the clickable ``Hidden · Alt+H`` mode-banner pill.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core import ProjectState
from core.scene import (
    DEFAULT_SAFE_FARZ_HU,
    EntityOverride,
    VmfOverlayDocument,
    VmfQuickHideState,
    analyze_vmf_bsp_rescue,
    apply_bsp_rescue,
    filter_material_batch_vertices_by_side_ids,
    project_vmf_objects_in_screen_rect_3d,
    quick_hide_prune,
    save_overlay_sidecar,
    vmf_objects_in_world_box,
)
from source.vmf_scene import (
    build_vmf_preview_package,
    export_vmf_with_overlay,
    load_vmf_scene,
)
from source.vmf_scene.exporter import parse_vmf_file
from ui.gl_scene_3d import COLOR_FRAG, PROP_FRAG, TERRAIN_FRAG, VMF_MAT_FRAG, WATER_FRAG
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.project_controller import ProjectController
from ui.theme import apply_theme
from ui.transforms import ScreenPoint, WorldScreenTransform
from ui.viewport_header_style import HEADER_CONTROL_HEIGHT
from ui.vmf_selection_2d import pick_vmf_object_2d
from ui.vmf_topdown_renderer import _TOPDOWN_WATER_FRAG, render_vmf_topdown_cpu
from ui.z_cutaway_controller import ZCutawayState


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    apply_theme(app)
    return app


def _make_box_solid(
    solid_id: int,
    side_start: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    *,
    mat: str = "DEV/DEV_MEASUREGENERIC01B",
    disp_power: int | None = None,
    disp_z_bump: float = 0.0,
) -> str:
    disp_block = ""
    if disp_power is not None:
        size = (2**disp_power) + 1
        norm_rows = []
        dist_rows = []
        off_rows = []
        off_n_rows = []
        alpha_rows = []
        tag_rows = []
        for y in range(size):
            norm_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 1" for _ in range(size))}"')
            dists = [
                f"{max(0.0, disp_z_bump * (1.0 - abs((x / (size - 1)) - 0.5) - abs((y / (size - 1)) - 0.5))):.2f}"
                for x in range(size)
            ]
            dist_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join(dists)}"')
            off_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 0" for _ in range(size))}"')
            off_n_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 1" for _ in range(size))}"')
            alpha_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0" for _ in range(size))}"')
        for y in range(size - 1):
            tag_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("9 9" for _ in range(size - 1))}"')
        disp_block = (
            "\t\t\tdispinfo\n\t\t\t{\n"
            f'\t\t\t\t"power" "{disp_power}"\n'
            f'\t\t\t\t"startposition" "[{x0} {y1} {z1}]"\n'
            '\t\t\t\t"flags" "0"\n'
            '\t\t\t\t"elevation" "0"\n'
            '\t\t\t\t"subdiv" "0"\n'
            "\t\t\t\tnormals\n\t\t\t\t{\n" + "\n".join(norm_rows) + "\n\t\t\t\t}\n"
            "\t\t\t\tdistances\n\t\t\t\t{\n" + "\n".join(dist_rows) + "\n\t\t\t\t}\n"
            "\t\t\t\toffsets\n\t\t\t\t{\n" + "\n".join(off_rows) + "\n\t\t\t\t}\n"
            "\t\t\t\toffset_normals\n\t\t\t\t{\n" + "\n".join(off_n_rows) + "\n\t\t\t\t}\n"
            "\t\t\t\talphas\n\t\t\t\t{\n" + "\n".join(alpha_rows) + "\n\t\t\t\t}\n"
            "\t\t\t\ttriangle_tags\n\t\t\t\t{\n" + "\n".join(tag_rows) + "\n\t\t\t\t}\n"
            '\t\t\t\tallowed_verts\n\t\t\t\t{\n\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"\n\t\t\t\t}\n'
            "\t\t\t}\n"
        )
    sides = [
        (side_start + 0, f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25", disp_block),
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25", ""),
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 3, f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
    ]
    body = []
    for sid, plane, uaxis, vaxis, dblk in sides:
        body.append(
            "\t\tside\n\t\t{\n"
            f'\t\t\t"id" "{sid}"\n'
            f'\t\t\t"plane" "{plane}"\n'
            f'\t\t\t"material" "{mat}"\n'
            f'\t\t\t"uaxis" "{uaxis}"\n'
            f'\t\t\t"vaxis" "{vaxis}"\n'
            '\t\t\t"rotation" "0"\n'
            '\t\t\t"lightmapscale" "16"\n'
            '\t\t\t"smoothing_groups" "0"\n'
            f"{dblk}"
            "\t\t}\n"
        )
    return f'\tsolid\n\t{{\n\t\t"id" "{solid_id}"\n' + "".join(body) + "\t}\n"


def _write_broken_decompiled_bsp_vmf(path: Path) -> Path:
    """Write a synthetic VMF exhibiting all 1-Click BSP-Rescue artifacts & Hard-Rule violations."""
    floor_solid = _make_box_solid(1, 10, -2048, -2048, -64, 2048, 2048, 0)
    p4_solid = _make_box_solid(2, 20, -1024, 512, -64, 1024, 1536, 0, disp_power=4, disp_z_bump=64.0)
    sky_room = _make_box_solid(3, 30, 6000, 6000, 6000, 6512, 6512, 6512, mat="TOOLS/TOOLSSKYBOX")
    vmf_text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "empsky_day3_"\n'
        f"{floor_solid}{p4_solid}{sky_room}"
        "}\n"
        'entity\n{\n\t"id" "101"\n\t"classname" "env_fog_controller"\n'
        '\t"origin" "0 0 128"\n\t"fogenable" "0"\n\t"spawnflags" "0"\n'
        '\t"fogcolor" "174 202 230"\n\t"fogstart" "4000"\n\t"fogend" "24000"\n'
        '\t"fogmaxdensity" "0.85"\n\t"farz" "-1"\n}\n'
        'entity\n{\n\t"id" "102"\n\t"classname" "sky_camera"\n'
        '\t"origin" "6256 6256 6256"\n\t"scale" "16"\n\t"fogenable" "1"\n'
        '\t"fogcolor" "174 202 230"\n\t"fogstart" "250"\n\t"fogend" "1500"\n}\n'
        'entity\n{\n\t"id" "103"\n\t"classname" "prop_static"\n'
        '\t"origin" "-512 -512 0"\n\t"angles" "0 0 0"\n'
        '\t"model" "models/common/props_foliage/trees/lighttree04a.mdl"\n}\n'
        'entity\n{\n\t"id" "104"\n\t"classname" "prop_static"\n'
        '\t"origin" "512 -512 0"\n\t"angles" "0 90 0"\n\t"skin" "0"\n'
        '\t"model" "models/props_wasteland/rockcliff_cluster01a.mdl"\n}\n'
        'entity\n{\n\t"id" "105"\n\t"classname" "emp_info_player_imp"\n'
        '\t"origin" "-256 -256 -20"\n\t"angles" "0 0 0"\n}\n'
        'entity\n{\n\t"id" "106"\n\t"classname" "emp_info_player_nf"\n'
        '\t"origin" "256 -256 180"\n\t"angles" "0 180 0"\n}\n'
    )
    path.write_text(vmf_text, encoding="utf-8")
    return path


def _write_bunker_cutaway_vmf(path: Path) -> Path:
    """Write a two-level bunker VMF (floor Z=0..16, roof Z=240..256, interior + rooftop entities)."""
    floor_solid = _make_box_solid(10, 100, -1024, -1024, 0, 1024, 1024, 16, mat="DEV/DEV_MEASUREGENERIC01B")
    roof_solid = _make_box_solid(20, 200, -512, -512, 240, 512, 512, 256, mat="CONCRETE/CONCRETEFLOOR001A")
    wall_n = _make_box_solid(21, 210, -512, 496, 16, 512, 512, 240, mat="CONCRETE/CONCRETEWALL001A")
    vmf_text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "empsky_day3_"\n'
        f"{floor_solid}{roof_solid}{wall_n}"
        "}\n"
        'entity\n{\n\t"id" "301"\n\t"classname" "env_fog_controller"\n'
        '\t"origin" "0 0 64"\n\t"fogenable" "1"\n\t"spawnflags" "1"\n'
        '\t"fogcolor" "174 202 230"\n\t"fogstart" "4000"\n\t"fogend" "24000"\n'
        '\t"farz" "65536"\n}\n'
        'entity\n{\n\t"id" "302"\n\t"classname" "emp_info_player_imp"\n'
        '\t"targetname" "bunker_interior_spawn"\n\t"origin" "0 0 24"\n\t"angles" "0 0 0"\n}\n'
        'entity\n{\n\t"id" "303"\n\t"classname" "prop_static"\n'
        '\t"targetname" "bunker_roof_crate"\n\t"origin" "0 0 264"\n\t"angles" "0 45 0"\n'
        '\t"model" "models/imperial/props/imp_crate1.mdl"\n}\n'
        'entity\n{\n\t"id" "304"\n\t"classname" "emp_resource_point"\n'
        '\t"targetname" "courtyard_res"\n\t"origin" "768 0 20"\n\t"angles" "0 0 0"\n}\n'
    )
    path.write_text(vmf_text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. 1-Click BSP-Rescue (Core + Hard Rules + Export + MainWindow Async)
# ---------------------------------------------------------------------------


def test_bsp_rescue_detects_all_artifacts_and_repairs_in_one_atomic_undo(tmp_path: Path) -> None:
    vmf_path = _write_broken_decompiled_bsp_vmf(tmp_path / "emp_decompiled_rescue.vmf")
    orig_bytes = vmf_path.read_bytes()
    be = load_vmf_scene(vmf_path, use_disk_cache=False)

    report = analyze_vmf_bsp_rescue(be, is_bsp_import=True)
    assert report.needs_repair is True
    codes = {f.code for f in report.findings}
    assert {
        "power4_displacements",
        "banned_props",
        "rockcliff_skin0",
        "unsafe_farz",
        "sky_camera_fog_mismatch",
        "stuck_spawns",
    }.issubset(codes)
    assert report.power4_count == 1
    assert len(report.banned_prop_ids) == 1
    assert len(report.rockcliff_skin0_ids) == 1
    assert len(report.stuck_spawn_ids) == 2

    undo_before = be.history.undo_depth
    res = apply_bsp_rescue(be, report)
    assert res.applied is True
    # Strictly ONE atomic Undo step!
    assert be.history.undo_depth == undo_before + 1
    assert res.enabled_power4_sanitizer is True
    assert res.enabled_banned_prop_sanitizer is True
    assert res.rockcliff_skin0_fixed == 1
    assert res.farz_set_hu is not None and res.farz_set_hu >= DEFAULT_SAFE_FARZ_HU
    assert res.sky_camera_fog_synced is True
    assert res.spawns_unstuck == 2

    # Immediate live overlay checks
    san = be.overlay.sanitizer_ops
    assert san is not None
    assert san.downsample_power4_displacements is True
    assert san.replace_banned_props is True
    assert san.patch_rockcliff_skin0 is True

    wov = be.overlay.world_overrides
    assert wov is not None
    assert wov.fog_enabled is True
    assert wov.fog_master is True
    assert wov.farz is not None and wov.farz >= DEFAULT_SAFE_FARZ_HU
    assert wov.sync_sky_camera_fog is True

    rock_obj = next(o for o in be.objects.active_objects() if o.hammer_id == 104)
    assert dict((k.lower(), v) for k, v in rock_obj.kv).get("skin") == "2"

    be_spawn = next(o for o in be.objects.active_objects() if o.hammer_id == 105)
    nf_spawn = next(o for o in be.objects.active_objects() if o.hammer_id == 106)
    assert be_spawn.origin[2] == pytest.approx(8.0, abs=0.5)
    assert nf_spawn.origin[2] == pytest.approx(8.0, abs=0.5)

    # Idempotency: re-analyzing after repair reports zero remaining issues
    after_report = analyze_vmf_bsp_rescue(be, is_bsp_import=True)
    assert after_report.needs_repair is False

    # Non-destructive VMF export enforces Hard Source Engine Rules while base VMF stays byte-identical
    out_vmf = tmp_path / "emp_decompiled_rescue_out.vmf"
    export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=out_vmf)
    assert vmf_path.read_bytes() == orig_bytes

    parsed = parse_vmf_file(out_vmf)
    # 1) No Power-4 displacements remain (downsampled to Power-3)
    disp_powers = [int(side.disp_power) for solid in parsed.brushes for side in solid.sides if side.is_disp]
    assert disp_powers and all(p <= 3 for p in disp_powers)
    # 2) Banned prop replaced; rockcliff skin patched to 2
    prop_models = [str(e.get("model", "")).lower() for e in parsed.entities if e.get("classname", "").lower() == "prop_static"]
    assert not any("lighttree04a.mdl" in m for m in prop_models)
    rock_ent = next(e for e in parsed.entities if "rockcliff_cluster" in str(e.get("model", "")).lower())
    assert str(rock_ent.get("skin", "0")) == "2"
    # 3) Hard Source Engine Rules: env_fog_controller Master + fogenable=1 + farz >= 49152 (NEVER -1)
    fog_ent = next(e for e in parsed.entities if e.get("classname", "").lower() == "env_fog_controller")
    assert str(fog_ent.get("fogenable")) == "1"
    assert (int(fog_ent.get("spawnflags", "0")) & 1) == 1
    assert int(float(fog_ent.get("farz", "0"))) >= DEFAULT_SAFE_FARZ_HU
    # 4) Hard Source Engine Rules: sky_camera carries EXACT undivided 1:1 world-unit fog distances (NEVER / 16)
    sky_cam = next(e for e in parsed.entities if e.get("classname", "").lower() == "sky_camera")
    assert str(sky_cam.get("fogenable")) == "1"
    assert float(sky_cam.get("fogstart", "0")) == pytest.approx(float(fog_ent.get("fogstart", "0")), abs=1.0)
    assert float(sky_cam.get("fogend", "0")) == pytest.approx(float(fog_ent.get("fogend", "0")), abs=1.0)
    assert float(sky_cam.get("fogend", "0")) > 5000.0  # definitely not divided by 16 (1500)

    # Single atomic Undo restores EVERYTHING cleanly
    assert be.undo() is True
    assert be.history.undo_depth == undo_before
    undone_report = analyze_vmf_bsp_rescue(be, is_bsp_import=True)
    assert undone_report.needs_repair is True
    assert len(undone_report.findings) == len(report.findings)


def test_main_window_async_bsp_rescue_banners_repair_and_undo_sync(tmp_path: Path) -> None:
    app = _app()
    vmf_path = _write_broken_decompiled_bsp_vmf(tmp_path / "emp_ui_bsp_rescue.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="rescue_ui", map_width_hu=8192.0, map_height_hu=8192.0)), settings=None)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        wf_svc = win.workspace.vmf_editing.workflow
        rep = wf_svc.last_bsp_rescue_report
        assert rep is not None and rep.needs_repair is True

        # Both Check-tab rescue banner and subtle top VMF mode banner pill are active
        check_tab = win.vmf_inspector_panel.check_tab
        assert check_tab.bsp_rescue_banner.isHidden() is False
        assert "fixable issue" in check_tab.bsp_rescue_label.text()
        assert win.vmf_mode_banner.bsp_rescue_button.isHidden() is False
        assert f"({rep.finding_count})" in win.vmf_mode_banner.bsp_rescue_button.text()

        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        undo_before = be.history.undo_depth

        # 1-Click Empires-Repair via Check-tab button (re-checks off-main-thread)
        check_tab.bsp_rescue_btn.click()
        win.wait_for_pending_io()
        app.processEvents()
        assert be.history.undo_depth == undo_before + 1
        assert check_tab.bsp_rescue_banner.isHidden() is True
        assert win.vmf_mode_banner.bsp_rescue_button.isHidden() is True
        assert wf_svc.last_bsp_rescue_report is not None and wf_svc.last_bsp_rescue_report.needs_repair is False

        # Single Undo brings both banners back via async debounced rescue re-check
        assert win.workspace.undo() is True
        win._vmf_presenter.sync_views(refresh_panel=True)
        win.wait_for_pending_io()
        app.processEvents()
        assert check_tab.bsp_rescue_banner.isHidden() is False
        assert win.vmf_mode_banner.bsp_rescue_button.isHidden() is False
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# 2. Z-Cutaway (2D & 3D)
# ---------------------------------------------------------------------------


def test_z_cutaway_state_bounds_and_shader_uniforms() -> None:
    st = ZCutawayState.for_bounds(0.0, 512.0)
    assert st.enabled is False
    assert st.effective_cut_z() is None
    assert st.min_z_hu <= 0.0 and st.max_z_hu >= 512.0

    sliced = st.with_cut_z(128.0)
    assert sliced.enabled is True
    assert sliced.effective_cut_z() == pytest.approx(128.0)

    nudged = sliced.nudged(-64.0)
    assert nudged.effective_cut_z() == pytest.approx(64.0)

    off = nudged.reset()
    assert off.enabled is False and off.effective_cut_z() is None

    # Every GL 3.3 shader carries raw-HU uCutawayEnabled & uCutawayZ discard logic
    for name, src in (
        ("VMF_MAT_FRAG", VMF_MAT_FRAG),
        ("PROP_FRAG", PROP_FRAG),
        ("COLOR_FRAG", COLOR_FRAG),
        ("TERRAIN_FRAG", TERRAIN_FRAG),
        ("WATER_FRAG", WATER_FRAG),
        ("_TOPDOWN_WATER_FRAG", _TOPDOWN_WATER_FRAG),
    ):
        assert "uCutawayEnabled" in src, f"{name} missing uCutawayEnabled"
        assert "uCutawayZ" in src, f"{name} missing uCutawayZ"
        assert "discard;" in src, f"{name} missing discard"


def test_z_cutaway_slices_bunker_roof_in_2d_cpu_topdown_and_3d_bvh_raycast(tmp_path: Path) -> None:
    _app()
    vmf_path = _write_bunker_cutaway_vmf(tmp_path / "emp_bunker_cutaway.vmf")
    be = load_vmf_scene(vmf_path, use_disk_cache=False)
    overlay_before = be.overlay

    # 1) 3D BVH raycast from above hits roof at Z=256 when cutaway is off,
    #    and passes straight through sliced roof to hit interior floor at Z=16 when max_z=128
    hit_roof = be.surface.raycast((0.0, 0.0, 600.0), (0.0, 0.0, -1.0), 2000.0)
    assert hit_roof is not None
    assert hit_roof.z == pytest.approx(256.0, abs=1.0)

    hit_floor = be.surface.raycast((0.0, 0.0, 600.0), (0.0, 0.0, -1.0), 2000.0, max_z=128.0)
    assert hit_floor is not None
    assert hit_floor.z == pytest.approx(16.0, abs=1.0)

    # 2) 2D CPU TopDown render visibly removes roof above Z=128 to reveal lower floor underneath
    img_full = render_vmf_topdown_cpu(be, cutaway_z=None)
    img_cut = render_vmf_topdown_cpu(be, cutaway_z=128.0)
    cx, cy = img_full.width() // 2, img_full.height() // 2
    c_full = img_full.pixelColor(cx, cy)
    c_cut = img_cut.pixelColor(cx, cy)
    assert (c_full.red(), c_full.green(), c_full.blue()) != (c_cut.red(), c_cut.green(), c_cut.blue())

    # 3) 2D entity picking & marquee honor max_z=128 (interior spawn Z=24 included; rooftop prop Z=264 skipped)
    interior = next(o for o in be.objects.active_objects() if o.hammer_id == 302)
    rooftop = next(o for o in be.objects.active_objects() if o.hammer_id == 303)

    box_all = vmf_objects_in_world_box(be, -256.0, -256.0, 256.0, 256.0, include_props=True)
    assert interior.object_id in box_all and rooftop.object_id in box_all
    box_cut = vmf_objects_in_world_box(be, -256.0, -256.0, 256.0, 256.0, include_props=True, max_z=128.0)
    assert interior.object_id in box_cut and rooftop.object_id not in box_cut

    tf = WorldScreenTransform(2048.0, 2048.0, 512.0, 512.0)
    picked_cut = pick_vmf_object_2d(
        be, tf, ScreenPoint(256.0, 256.0),
        show_props=True, prop_kinds=frozenset(("prop",)), screen_point_cls=ScreenPoint, max_z=128.0,
    )
    assert picked_cut == interior.object_id

    # 4) Export invariance: overlay and exported solids remain completely unaltered
    assert be.overlay == overlay_before
    out_vmf = tmp_path / "emp_bunker_cutaway_export.vmf"
    export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=out_vmf)
    parsed = parse_vmf_file(out_vmf)
    assert len(parsed.brushes) == 3  # floor + roof + north wall all intact


def test_z_cutaway_2d_and_3d_header_controls_stay_synchronized(tmp_path: Path) -> None:
    app = _app()
    vmf_path = _write_bunker_cutaway_vmf(tmp_path / "emp_bunker_sync.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="cutaway_sync", map_width_hu=8192.0, map_height_hu=8192.0)), settings=None)
    win.resize(1440, 860)
    win.show()
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        me = win.map_editor
        assert me.z_cutaway_button.height() == HEADER_CONTROL_HEIGHT
        assert me.effective_cutaway_z() is None

        # Switch to 3D and slide Z-Cutaway to 128 HU
        me.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        assert vp.z_cutaway_button.height() == HEADER_CONTROL_HEIGHT

        vp.z_cutaway_button.z_slider.setValue(128)
        app.processEvents()
        assert vp.effective_cutaway_z() == pytest.approx(128.0)
        assert me.effective_cutaway_z() == pytest.approx(128.0)
        assert "128" in vp.z_cutaway_button.text()
        assert "128" in me.z_cutaway_button.text()
        assert vp.z_cutaway_button.isChecked() is True
        assert me.z_cutaway_button.isChecked() is True

        # Disable from 2D -> 3D disables in lockstep
        me.z_cutaway_button.reset_button.click()
        app.processEvents()
        assert me.effective_cutaway_z() is None
        assert vp.effective_cutaway_z() is None
        assert me.z_cutaway_button.text() == "Z-Cut"
        assert vp.z_cutaway_button.text() == "Z-Cut"
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# 3. Hammer++-Style Quick-Hide (H / Shift+H / Alt+H)
# ---------------------------------------------------------------------------


def test_quick_hide_entities_and_solids_om_zero_bvh_rebuild_and_raycast_passthrough(tmp_path: Path) -> None:
    _app()
    vmf_path = _write_bunker_cutaway_vmf(tmp_path / "emp_bunker_quickhide.vmf")
    be = load_vmf_scene(vmf_path, use_disk_cache=False)
    pkg = build_vmf_preview_package(be, game_dir=None, max_texture_px=128)

    bvh_before = be.surface.bvh
    base_tris = be.surface.triangle_mesh.triangle_count
    overlay_before = be.overlay
    undo_before = be.history.undo_depth

    # Identify roof solid via top-down raycast
    hit_roof = be.surface.raycast((0.0, 0.0, 600.0), (0.0, 0.0, -1.0), 2000.0)
    assert hit_roof is not None and hit_roof.z == pytest.approx(256.0, abs=1.0)
    roof_side_id = int(hit_roof.source_id)
    roof_solid_sides = be.solid_side_ids_for_side(roof_side_id)
    assert len(roof_solid_sides) == 6  # all 6 faces of the roof brush solid

    # Hide entire roof solid in O(M) — ZERO BVH rebuild
    assert be.quick_hide(side_ids=(roof_side_id,)) is True
    assert be.surface.bvh is bvh_before
    assert be.surface.triangle_mesh.triangle_count < base_tris
    assert be.overlay == overlay_before
    assert be.history.undo_depth == undo_before

    # Textured VmfMaterialBatch vertices filter cleanly in O(M) using source_side_ids
    total_batch_verts_before = sum(b.vertex_count for b in pkg.material_batches)
    total_batch_verts_after = 0
    for batch in pkg.material_batches:
        assert batch.source_side_ids is not None
        _fv, vc = filter_material_batch_vertices_by_side_ids(
            batch.vertices,
            batch.source_side_ids,
            hidden_side_ids=be.effective_hidden_side_ids(),
            isolated_side_ids=be.effective_isolated_side_ids(),
        )
        total_batch_verts_after += vc
    assert total_batch_verts_after < total_batch_verts_before

    # 3D BVH raycast passes straight through hidden roof solid to hit interior floor (Z=16)
    hit_after_hide = be.surface.raycast(
        (0.0, 0.0, 600.0),
        (0.0, 0.0, -1.0),
        2000.0,
        skip_source_ids=be.effective_hidden_side_ids(),
        allow_source_ids=be.effective_isolated_side_ids(),
    )
    assert hit_after_hide is not None
    assert hit_after_hide.z == pytest.approx(16.0, abs=1.0)

    # 2D CPU TopDown render immediately reflects the hidden roof solid
    img_hidden_roof = render_vmf_topdown_cpu(be)
    assert be.quick_unhide_all() is True
    img_full = render_vmf_topdown_cpu(be)
    cx, cy = img_full.width() // 2, img_full.height() // 2
    assert img_hidden_roof.pixelColor(cx, cy) != img_full.pixelColor(cx, cy)
    assert be.surface.triangle_mesh.triangle_count == base_tris
    assert be.surface.bvh is bvh_before

    # Entity Hide & Isolate exclude hidden entities from 2D/3D marquee & picking
    interior = next(o for o in be.objects.active_objects() if o.hammer_id == 302)
    rooftop = next(o for o in be.objects.active_objects() if o.hammer_id == 303)
    res_node = next(o for o in be.objects.active_objects() if o.hammer_id == 304)

    assert be.quick_hide(object_ids=(rooftop.object_id,)) is True
    assert rooftop.object_id in be.visgroup_hidden_object_ids()
    assert rooftop.object_id not in vmf_objects_in_world_box(be, -2048.0, -2048.0, 2048.0, 2048.0, include_props=True)

    # Isolate ONLY interior entity -> rooftop, resource node, and brush solids all hidden in view
    assert be.quick_isolate(object_ids=(interior.object_id,)) is True
    assert be.surface.bvh is bvh_before
    hidden_ids = be.visgroup_hidden_object_ids()
    assert interior.object_id not in hidden_ids
    assert rooftop.object_id in hidden_ids
    assert res_node.object_id in hidden_ids
    assert be.surface.triangle_mesh.triangle_count == 0
    # 3D screen-rect marquee honors Quick-Hide isolation
    id_mvp = np.eye(4, dtype=np.float64)
    id_mvp[0, 0] = 1.0 / 2048.0
    id_mvp[1, 1] = 1.0 / 2048.0
    id_mvp[2, 2] = 1.0 / 2048.0
    hits_3d = project_vmf_objects_in_screen_rect_3d(be, id_mvp, 1.0, 512.0, 512.0, (0.0, 0.0, 512.0, 512.0), include_props=True)
    assert hits_3d == (interior.object_id,)

    # Unhide All restores full scene & export remains completely unaffected
    assert be.quick_unhide_all() is True
    assert be.surface.triangle_mesh.triangle_count == base_tris
    assert be.visgroup_hidden_object_ids() == frozenset()
    assert be.surface.bvh is bvh_before
    assert be.overlay == overlay_before
    assert be.history.undo_depth == undo_before


def test_main_window_quick_hide_shortcuts_text_guard_context_menu_and_banner_pill(tmp_path: Path) -> None:
    app = _app()
    vmf_path = _write_bunker_cutaway_vmf(tmp_path / "emp_bunker_qh_ui.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="qh_ui", map_width_hu=8192.0, map_height_hu=8192.0)), settings=None)
    win.resize(1360, 840)
    win.show()
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        rooftop = next(o for o in be.objects.active_objects() if o.hammer_id == 303)
        interior = next(o for o in be.objects.active_objects() if o.hammer_id == 302)

        win.workspace.scene_controller.select_objects((rooftop.object_id,))
        win._vmf_presenter.sync_views(refresh_panel=True)
        app.processEvents()

        # Text-input focus guard: typing while Outliner search has focus MUST NOT trigger Quick-Hide
        search_edit = win.vmf_inspector_panel.outliner_panel.search_edit
        search_edit.setFocus()
        app.processEvents()
        assert win._studio_tabs.trigger_quick_hide_shortcut("hide") is False
        assert rooftop.object_id not in be.visgroup_hidden_object_ids()

        # Focus viewport -> H hides selected rooftop prop, clears selection, and reveals top banner pill
        win.map_editor.setFocus()
        app.processEvents()
        assert win._studio_tabs.trigger_quick_hide_shortcut("hide") is True
        app.processEvents()
        assert rooftop.object_id in be.visgroup_hidden_object_ids()
        assert win.workspace.scene_controller.selected_object_ids == ()
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is False
        assert "Alt+H" in win.vmf_mode_banner.quick_hide_button.text()

        # Empty-ground context menu now exposes Unhide All (Alt+H)
        empty_menu = win._studio_tabs.context_menu_controller.build_menu_for_context(
            world_xyz=(0.0, 0.0, 16.0), is_3d=False
        )
        action_keys = [a.data() for a in empty_menu.actions() if a.data()]
        assert "unhide_all" in action_keys

        # Clicking the mode-banner pill reveals all hidden items and hides the pill
        win.vmf_mode_banner.quick_hide_button.click()
        app.processEvents()
        assert be.quick_hide_active is False
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is True

        # Context-menu Isolate (Shift+H) isolates selected interior spawn, then Alt+H restores all
        win.workspace.scene_controller.select_objects((interior.object_id,))
        win._vmf_presenter.sync_views(refresh_panel=True)
        sel_menu = win._studio_tabs.context_menu_controller.build_menu_for_context(
            world_xyz=interior.origin, is_3d=False
        )
        iso_act = next(a for a in sel_menu.actions() if a.data() == "isolate")
        iso_act.trigger()
        app.processEvents()
        assert be.quick_hide_state.isolated_active is True
        assert interior.object_id not in be.visgroup_hidden_object_ids()
        assert rooftop.object_id in be.visgroup_hidden_object_ids()
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is False

        assert win._studio_tabs.trigger_quick_hide_shortcut("unhide") is True
        app.processEvents()
        assert be.quick_hide_active is False
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is True
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


def test_quick_hide_lifecycle_reset_on_unified_open_mode_switch_and_pruned_on_smart_rebase(tmp_path: Path) -> None:
    """Quick-Hide resets deterministically on Unified-Open/mode/file switches and prunes dead IDs on Smart-Rebase."""
    # 1) Pure-core quick_hide_prune drops non-existent IDs & prevents empty-isolation blackouts
    st_hid = VmfQuickHideState(
        hidden_object_ids=frozenset({"ent_keep", "ent_dead"}),
        hidden_side_ids=frozenset({10, 999}),
    )
    pruned = quick_hide_prune(
        st_hid,
        valid_object_ids=frozenset({"ent_keep"}),
        valid_side_ids=frozenset({10, 11}),
    )
    assert pruned.hidden_object_ids == frozenset({"ent_keep"})
    assert pruned.hidden_side_ids == frozenset({10})

    st_iso_dead = VmfQuickHideState(
        isolated_active=True,
        isolated_object_ids=frozenset({"ent_gone"}),
        isolated_side_ids=frozenset({999}),
    )
    pruned_iso = quick_hide_prune(
        st_iso_dead,
        valid_object_ids=frozenset({"ent_keep"}),
        valid_side_ids=frozenset({10}),
    )
    assert pruned_iso == VmfQuickHideState()
    assert pruned_iso.is_active is False

    # 2) Unified-Open (.vmf A -> *.mapire.json sidecar -> Smart-Rebase -> .vmf B -> .json project)
    app = _app()
    vmf_a = _write_bunker_cutaway_vmf(tmp_path / "emp_qh_lifecycle_a.vmf")
    vmf_b = _write_bunker_cutaway_vmf(tmp_path / "emp_qh_lifecycle_b.vmf")
    sidecar_path = tmp_path / "emp_qh_lifecycle_a.mapire.json"
    proj_path = tmp_path / "proc_proj.json"
    ProjectController(ProjectState(map_name="proc_proj", map_width_hu=8192.0, map_height_hu=8192.0)).save(proj_path)

    win = MainWindow(ProjectController(ProjectState(map_name="qh_lc", map_width_hu=8192.0, map_height_hu=8192.0)), settings=None)
    win.resize(1360, 840)
    win.show()
    try:
        assert win.open_workspace_file(vmf_a, check_dirty=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        be_a = win.workspace.scene_controller.vmf_backend
        assert be_a is not None
        rooftop = next(o for o in be_a.objects.active_objects() if o.hammer_id == 303)
        interior = next(o for o in be_a.objects.active_objects() if o.hammer_id == 302)

        # Hide an added entity and then delete it -> pruned automatically so Quick-Hide clears
        added = win.workspace.scene_controller.add_entity("prop_static", (64.0, 64.0, 16.0), ground_snap=False)
        assert added is not None
        assert be_a.quick_hide(object_ids=(added.object_id,)) is True
        assert added.object_id in be_a.quick_hide_state.hidden_object_ids
        assert win.workspace.scene_controller.delete_object(added.object_id) is True
        assert be_a.quick_hide_active is False

        # Isolate rooftop entity, then Smart-Rebase remaps an orphaned delete override onto rooftop (#303)
        # -> rooftop ceases to exist -> Quick-Hide prunes & auto-unhides (no empty-scene blackout!)
        orphan_doc = VmfOverlayDocument(
            source_vmf=vmf_a.name,
            source_vmf_sha256="0" * 64,
            entity_overrides=(EntityOverride(hammer_id=9999, op="delete"),),
        )
        be_a.apply_overlay(orphan_doc, record_history=True)
        assert be_a.quick_isolate(object_ids=(rooftop.object_id,)) is True
        assert be_a.quick_hide_state.isolated_active is True
        res = win.workspace.vmf_editing.workflow.apply_rebase({9999: 303}, update_sha256=True)
        assert res is not None and res.rematched_count == 1
        assert be_a.objects.get(rooftop.object_id) is None
        assert be_a.quick_hide_active is False
        assert be_a.visgroup_hidden_object_ids() == frozenset()

        # Quick-Hide interior entity & roof solid, then Unified-Open sidecar *.mapire.json -> deterministic reset
        save_overlay_sidecar(
            VmfOverlayDocument(source_vmf=vmf_a.name, source_vmf_sha256=be_a.base_data.source_vmf_sha256),
            sidecar_path,
        )
        hit_roof = be_a.surface.raycast((0.0, 0.0, 600.0), (0.0, 0.0, -1.0), 2000.0)
        assert hit_roof is not None
        assert be_a.quick_hide(object_ids=(interior.object_id,), side_ids=(int(hit_roof.source_id),)) is True
        win._vmf_presenter.sync_views(refresh_panel=True)
        app.processEvents()
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is False

        assert win.open_workspace_file(sidecar_path, check_dirty=False) is True
        app.processEvents()
        assert be_a.quick_hide_active is False
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is True

        # Hide again on VMF A, then Unified-Open VMF B -> old backend cleared, new backend & banner clean
        assert be_a.quick_hide(object_ids=(interior.object_id,)) is True
        win._vmf_presenter.sync_views(refresh_panel=True)
        app.processEvents()
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is False

        assert win.open_workspace_file(vmf_b, check_dirty=False) is True
        win.wait_for_pending_io()
        app.processEvents()
        be_b = win.workspace.scene_controller.vmf_backend
        assert be_b is not None and be_b is not be_a
        assert be_a.quick_hide_active is False
        assert be_b.quick_hide_active is False
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is True

        # Hide on VMF B, then Unified-Open procedural .json -> mode switch clears Quick-Hide & banner
        b_ent = next(o for o in be_b.objects.active_objects() if o.hammer_id == 302)
        assert be_b.quick_hide(object_ids=(b_ent.object_id,)) is True
        win._vmf_presenter.sync_views(refresh_panel=True)
        app.processEvents()
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is False

        assert win.open_workspace_file(proj_path, check_dirty=False) is True
        app.processEvents()
        assert win.session.is_vmf_overlay_mode is False
        assert be_b.quick_hide_active is False
        assert win.vmf_mode_banner.quick_hide_button.isHidden() is True
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


def test_quick_hide_advances_visgroup_revision_without_material_revision_churn(tmp_path: Path) -> None:
    """Headless regression: H / Shift+H / Alt+H and visgroup filters bump visgroup_revision, never material_revision."""
    from ui.viewport_3d_scene_sync import build_scene_overlay_sync_key

    vmf_path = _write_bunker_cutaway_vmf(tmp_path / "emp_bunker_visgroup_rev.vmf")
    be = load_vmf_scene(vmf_path, use_disk_cache=False)
    rooftop = next(o for o in be.objects.active_objects() if o.hammer_id == 303)
    interior = next(o for o in be.objects.active_objects() if o.hammer_id == 302)
    base_tris = be.surface.triangle_mesh.triangle_count

    vg0 = be.visgroup_revision
    mat0 = be.material_revision
    sync0 = build_scene_overlay_sync_key(
        be,
        selected_object_id=None,
        selected_object_ids=(),
        selected_mprefab_id=None,
        inspection_layers=frozenset(),
    )
    assert sync0.visgroup_rev == vg0

    # H (Hide entity) -> visgroup_revision +1, material_revision unchanged
    assert be.quick_hide(object_ids=(rooftop.object_id,)) is True
    assert be.visgroup_revision == vg0 + 1
    assert be.material_revision == mat0
    assert (
        build_scene_overlay_sync_key(
            be,
            selected_object_id=None,
            selected_object_ids=(),
            selected_mprefab_id=None,
            inspection_layers=frozenset(),
        ).visgroup_rev
        == vg0 + 1
    )

    # Shift+H (Isolate entity) -> hides world solids in O(M), visgroup_revision +1, material_revision unchanged
    assert be.quick_isolate(object_ids=(interior.object_id,)) is True
    assert be.visgroup_revision == vg0 + 2
    assert be.material_revision == mat0
    assert be.surface.triangle_mesh.triangle_count == 0
    assert (
        build_scene_overlay_sync_key(
            be,
            selected_object_id=interior.object_id,
            selected_object_ids=(interior.object_id,),
            selected_mprefab_id=None,
            inspection_layers=frozenset(),
        ).visgroup_rev
        == vg0 + 2
    )

    # Alt+H (Unhide All) -> restores world solids immediately, visgroup_revision +1, material_revision unchanged
    assert be.quick_unhide_all() is True
    assert be.visgroup_revision == vg0 + 3
    assert be.material_revision == mat0
    assert be.quick_hide_active is False
    assert be.surface.triangle_mesh.triangle_count == base_tris
    assert (
        build_scene_overlay_sync_key(
            be,
            selected_object_id=None,
            selected_object_ids=(),
            selected_mprefab_id=None,
            inspection_layers=frozenset(),
        ).visgroup_rev
        == vg0 + 3
    )

    # Base visgroup filter toggle/reset also bumps visgroup_revision without material_revision churn
    assert be.set_visgroup_filter(hidden_ids=(1,)) is True
    assert be.visgroup_revision == vg0 + 4
    assert be.material_revision == mat0
    assert be.reset_visgroup_filter() is True
    assert be.visgroup_revision == vg0 + 5
    assert be.material_revision == mat0

