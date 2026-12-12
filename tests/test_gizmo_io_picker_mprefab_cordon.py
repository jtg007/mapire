"""Etappe 5 comprehensive regression suite: 3D Transform Gizmo, Visual I/O Pipette, VMF .mprefab & Cordon Box.

Verifies all Etappe 5 deliverables end-to-end:
1. OpenGL 3.3 3D Transform Gizmo, Wall/Ceiling Normal-Snap & Inline Brush Face UV Align:
   - Pure-core ray hit-testing (X/Y/Z axes, XY/XZ/YZ planes, Pitch/Yaw/Roll rings, center hub),
     Ctrl 16-HU / 15-deg snapping, and surface normal alignment (floor, vertical wall, ceiling).
   - FaceMaterialOverride UV shift/scale/rotation sidecar persistence, live mesh UV transform,
     and lossless VMF export onto ``side.uaxis`` / ``side.vaxis`` / ``side.ham_rot``.
2. Visual 2D/3D Entity I/O Pipette:
   - Existing targetname read + deterministic unique slug auto-naming in 1 atomic Undo step.
   - Authentic Empires 2.39 & Source 2013 FGD Input/Output suggestions.
   - Offscreen Qt 2D/3D click pick preserving source selection + Escape cancel.
3. Blender ``.mprefab`` Unlocked in VMF/BSP Mode + ``Carve Cliff Pocket``:
   - VMF placement with mirror axis + BE <-> NF counterpart swap, rotation, ``.blend`` hot-reload
     metadata sync, unified 2D/3D selection/move/delete, and non-destructive VMF displacement
     cliff-pocket carving with seam stitching and 1-Undo revert.
   - Offscreen Qt ``MainWindow._start_mprefab_placement`` unlocked in VMF mode, 0-disk-I/O 3D
     hover ghost, context menu ``Carve Cliff Pocket``, and VMF merge export.
4. Region-Compile / Cordon-Box & ``Fast Region (Cordon)`` Compile Profile:
   - ``VmfCordonBox`` sidecar round-trip, 2D & 3D 64-HU snapped handle drag math.
   - ``apply_cordon_region_to_vmf`` solid/entity slicing, 6 non-overlapping watertight
     ``TOOLS/TOOLSSKYBOX`` seal slabs, Hard Source Engine Rules preservation (``env_fog_controller``
     ``fogenable 1``, ``spawnflags 1``, ``farz >= 49152``; ``sky_camera`` 1:1 fog), and guaranteed
     BE & NF test spawns.
   - ``CompileProfile.FAST_REGION_CORDON`` compile preparation staging ``_cordon.vmf`` cleanly.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication
from srctools import Output, VMF, Vec

from core import MprefabDefinition, MprefabVisBlocker, MprefabZone, ProjectState
from core.scene import (
    FaceMaterialOverride,
    SceneBounds,
    VmfCordonBox,
    VmfMirrorAxis,
    VmfOverlayDocument,
    VmfSelectionRef,
    align_entity_to_surface_normal,
    apply_face_material_overrides_to_mesh,
    apply_uv_override_to_axes,
    begin_gizmo_drag,
    carve_vmf_mprefab_cliff_pocket,
    compute_gizmo_scale_hu,
    compute_surface_snap_origin,
    default_cordon_for_bounds,
    drag_cordon_handle_2d,
    drag_cordon_handle_3d,
    evaluate_gizmo_drag,
    fit_cordon_around_points,
    get_side_material_override,
    hit_test_cordon_handle_2d,
    hit_test_cordon_handle_3d,
    hit_test_transform_gizmo,
    hit_test_vmf_non_entity_2d,
    load_overlay_sidecar,
    place_vmf_mprefab_in_overlay,
    refresh_vmf_mprefabs_from_definition,
    resolve_io_picked_target,
    rotate_vmf_mprefab_in_overlay,
    save_overlay_sidecar,
    suggest_fgd_inputs_for_classname,
    suggest_fgd_outputs_for_classname,
    upsert_side_uv_override,
)
from source.compiler import CompileProfile, get_compile_profile_spec, parse_compile_profile
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.vmf_scene import (
    VISGROUP_MAPIRE_CORDON,
    apply_cordon_region_to_vmf,
    export_vmf_with_overlay,
    load_vmf_scene,
    parse_vmf_file,
)
from source.vmf_scene._locale import c_numeric_locale
from source.vmf_scene.srctools_adapter import export_vmf_text
from ui.main_window import MainWindow
from ui.mprefab_viewport_bridge import MprefabPlacementState
from ui.project_controller import ProjectController
from ui.theme import apply_theme
from ui.transform_gizmo_3d import TransformGizmo3DController
from ui.vmf_mprefab_bridge import build_vmf_mprefab_hover_ghost_3d, build_vmf_mprefab_placed_render_3d


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    apply_theme(app)
    return app


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _disp_rows_sloped(power: int) -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines, d_lines, a_lines = [], [], []
    for r in range(size):
        n_lines.append(f'\t\t\t\t"row{r}" "' + " ".join(["0 0 1"] * size) + '"')
        # Sloped cliff rising toward column 0 so carving a cliff pocket produces strong Z deltas
        d_lines.append(f'\t\t\t\t"row{r}" "' + " ".join([f"{160 - 24 * c}" for c in range(size)]) + '"')
        a_lines.append(f'\t\t\t\t"row{r}" "' + " ".join(["0"] * size) + '"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _disp_tile_vmf_block(solid_id: int, side_base: int, x0: int, x1: int) -> str:
    n_txt, d_txt, a_txt = _disp_rows_sloped(2)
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
{n_txt.replace("0 0 1", "0 0 0")}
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
\t\t\t"plane" "({x1} 512 -64) ({x1} -512 -64) ({x1} -512 0)"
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
\t\t\t"plane" "({x1} -512 -64) ({x0} -512 -64) ({x0} -512 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""


def _write_etappe5_vmf(
    tmp_path: Path,
    name: str = "emp_etappe5_studio",
    *,
    with_displacements: bool = True,
    with_sky_camera: bool = False,
) -> Path:
    """Create a rich synthetic Empires VMF with brushes, Power-2 displacements, lights, doors, and fog."""
    with c_numeric_locale():
        vmf = VMF()
        vmf.spawn["skyname"] = "sky_day01_01"

        # Central playable floor brush: X[-1024..1024], Y[-1024..1024], Z[-64..0]
        floor = vmf.make_prism(Vec(-1024, -1024, -64), Vec(1024, 1024, 0), mat="concrete/concretefloor001a")
        vmf.add_brush(floor.solid)

        # Far outer brush (outside a central 2048x2048 cordon box) at X[4096..5120]
        far_block = vmf.make_prism(Vec(4096, 4096, -64), Vec(5120, 5120, 256), mat="concrete/concretewall001a")
        vmf.add_brush(far_block.solid)

        # Entities inside center
        vmf.create_ent(
            classname="light_environment",
            origin="4500 4500 512",  # deliberately outside center to test cordon controller re-anchoring!
            pitch="-45",
            angles="0 135 0",
            _light="255 245 225 600",
            _ambient="110 130 160 140",
        )
        vmf.create_ent(
            classname="env_fog_controller",
            origin="4500 4500 480",
            fogenable="0",
            spawnflags="0",
            farz="-1",
            fogstart="2000",
            fogend="12000",
        )
        if with_sky_camera:
            vmf.create_ent(
                classname="sky_camera",
                origin="0 0 512",
                scale="16",
                fogenable="1",
                fogstart="125",
                fogend="750",
            )
        vmf.create_ent(
            classname="emp_cap_point",
            origin="-256 0 32",
            targetname="north_cap",
        )
        # Unnamed door & named lamp for I/O Pipette tests
        vmf.create_ent(
            classname="prop_door_rotating",
            origin="256 0 64",
            model="models/props_c17/door01_left.mdl",
        )

        vmf.create_ent(
            classname="light_spot",
            origin="0 256 192",
            angles="0 90 0",
            pitch="-60",
            _light="255 210 140 500",
            _cone="45",
            _inner_cone="30",
        )
        # Far outside entity that MUST be culled by central cordon
        vmf.create_ent(
            classname="prop_static",
            origin="4600 4600 256",
            model="models/props_c17/oildrum001.mdl",
        )

        text = export_vmf_text(vmf, inc_version=False)
        if with_displacements:
            disp_blocks = "\n".join(
                (
                    _disp_tile_vmf_block(901, 9001, -512, 0),
                    _disp_tile_vmf_block(902, 9011, 0, 512),
                )
            )
            # Inject the 2 displacement solids into world { ... } right before its closing brace
            marker = "\n}\nentity\n"
            assert marker in text
            text = text.replace(marker, f"\n{disp_blocks}\n}}\nentity\n", 1)
    path = tmp_path / f"{name}.vmf"
    path.write_text(text, encoding="utf-8")
    return path


def _sample_mprefab_def(
    asset_id: str = "be_bunker_01",
    *,
    counterpart: str = "",
    bundle_path: str = "",
) -> MprefabDefinition:
    return MprefabDefinition(
        asset_id=asset_id,
        model_path=f"models/mapire_custom/{asset_id}/{asset_id}.mdl",
        bundle_path=bundle_path,
        bounds_min_hu=(-128.0, -96.0, 0.0),
        bounds_max_hu=(128.0, 96.0, 144.0),
        collision_solid_count=2,
        vis_blockers=(MprefabVisBlocker(name="vis_core", min_hu=(-112.0, -80.0, 0.0), max_hu=(112.0, 80.0, 128.0)),),
        zones=(MprefabZone(name="nobuild", zone_type="no_build", min_hu=(-128.0, -96.0, 0.0), max_hu=(128.0, 96.0, 144.0)),),
        counterpart_asset_id=counterpart,
    )


# ---------------------------------------------------------------------------
# 1) 3D Transform Gizmo, Normal-Snap & Inline Brush Face UV Align
# ---------------------------------------------------------------------------


def test_transform_gizmo_axis_plane_rotate_snap_and_normal_align() -> None:
    origin = (100.0, 200.0, 64.0)
    scale = compute_gizmo_scale_hu((700.0, 200.0, 364.0), origin)
    assert 60.0 <= scale <= 400.0

    # Ray aimed cleanly at +Z arrow tip hits axis_z
    z_tip = (origin[0], origin[1], origin[2] + scale * 0.72)
    ro = (origin[0] + 400.0, origin[1], z_tip[2])
    rd = (-1.0, 0.0, 0.0)
    hit = hit_test_transform_gizmo(ro, rd, origin, scale, mode="universal")
    assert hit is not None
    assert hit.handle == "z"

    # Dragging +Z upward by ~50 HU with 16-HU Ctrl snap locks to +48 HU
    sess = begin_gizmo_drag("z", ro, rd, origin, (0.0, 45.0, 0.0), scale)
    new_orig, _new_ang, hud = evaluate_gizmo_drag(
        sess,
        (ro[0], ro[1], ro[2] + 50.0),
        rd,
        snap_step_hu=16.0,
    )
    assert new_orig[0] == pytest.approx(origin[0], abs=1e-4)
    assert new_orig[1] == pytest.approx(origin[1], abs=1e-4)
    assert new_orig[2] == pytest.approx(origin[2] + 48.0, abs=1e-4)
    assert "48" in hud

    # Rotate-only mode ignores translation arrows and hits yaw ring (rot_z)
    ring_pt = (origin[0] + scale * 0.92, origin[1], origin[2])
    rot_hit = hit_test_transform_gizmo(
        (ring_pt[0], ring_pt[1], ring_pt[2] + 400.0),
        (0.0, 0.0, -1.0),
        origin,
        scale,
        mode="rotate",
    )
    assert rot_hit is not None
    assert rot_hit.handle == "rot_z"

    # Wall & Ceiling Normal-Snap
    wall_ang = align_entity_to_surface_normal((1.0, 0.0, 0.0), classname="light_spot", current_yaw_deg=0.0)
    assert abs(wall_ang[0]) < 1.0  # horizontal wall normal -> ~0 pitch
    assert abs(wall_ang[1]) < 1.0  # pointing along +X
    ceil_ang = align_entity_to_surface_normal((0.0, 0.0, -1.0), classname="light_spot", current_yaw_deg=35.0)
    assert ceil_ang[0] == pytest.approx(90.0, abs=1.0) or ceil_ang[0] == pytest.approx(-90.0, abs=1.0)
    ceil_orig = compute_surface_snap_origin((10.0, 20.0, 256.0), (0.0, 0.0, -1.0), classname="light_spot")
    assert ceil_orig[2] < 256.0  # offset away from ceiling into interior

    # TransformGizmo3DController mode & normal-snap state
    ctrl = TransformGizmo3DController()
    ctrl.set_mode("rotate")
    assert ctrl.mode == "rotate"
    ctrl.set_normal_snap_enabled(True)
    assert ctrl.normal_snap_enabled is True


def test_inline_brush_face_uv_align_sidecar_mesh_and_vmf_export(tmp_path: Path) -> None:
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_uv_align", with_displacements=False)
    orig_sha = _sha256(vmf_path)
    be = load_vmf_scene(vmf_path)
    side_id = int(be.surface.triangle_mesh.source_ids[0])
    assert side_id > 0

    # Pure-core UV transform math verification
    uv_ov = FaceMaterialOverride(
        scope="side",
        side_id=side_id,
        target_material="concrete/concretefloor001a",
        u_shift=32.0,
        v_shift=-16.0,
        u_scale=0.5,
        v_scale=0.25,
        rotation_deg=90.0,
    )
    u_vec, u_off, u_sc, v_vec, v_off, v_sc, rot_out = apply_uv_override_to_axes(
        (1.0, 0.0, 0.0),
        0.0,
        0.25,
        (0.0, -1.0, 0.0),
        0.0,
        0.25,
        uv_ov,
    )
    assert math.hypot(*u_vec) == pytest.approx(1.0, abs=1e-5)
    assert math.hypot(*v_vec) == pytest.approx(1.0, abs=1e-5)
    assert abs(u_vec[0] * v_vec[0] + u_vec[1] * v_vec[1] + u_vec[2] * v_vec[2]) < 1e-5
    assert u_off == pytest.approx(32.0)
    assert v_off == pytest.approx(-16.0)
    assert u_sc == pytest.approx(0.5)
    assert v_sc == pytest.approx(0.25)
    assert rot_out == pytest.approx(90.0)

    # Upsert UV override on side_id and round-trip via *.mapire.json
    updated_doc = upsert_side_uv_override(
        be.overlay,
        side_id,
        "concrete/concretefloor001a",
        u_shift=48.0,
        v_shift=24.0,
        u_scale=0.5,
        v_scale=0.5,
        rotation_deg=45.0,
    )
    be.apply_overlay(updated_doc, record_history=True)
    ov_entry = get_side_material_override(be.overlay, side_id)
    assert ov_entry is not None
    assert ov_entry.has_uv_override is True
    assert ov_entry.u_shift == pytest.approx(48.0)
    assert ov_entry.rotation_deg == pytest.approx(45.0)

    sc_path = save_overlay_sidecar(be.overlay, tmp_path / "emp_uv_align.mapire.json")
    loaded_doc = load_overlay_sidecar(sc_path)
    loaded_ov = get_side_material_override(loaded_doc, side_id)
    assert loaded_ov is not None
    assert loaded_ov.u_shift == pytest.approx(48.0)
    assert loaded_ov.v_shift == pytest.approx(24.0)
    assert loaded_ov.u_scale == pytest.approx(0.5)
    assert loaded_ov.rotation_deg == pytest.approx(45.0)

    # Live mesh UV update produces finite shifted coordinates
    patched_mesh = apply_face_material_overrides_to_mesh(be.base_data.mesh, loaded_doc.face_material_overrides)
    assert patched_mesh.vertex_uvs is not None
    assert np.all(np.isfinite(patched_mesh.vertex_uvs))

    # Non-destructive VMF export applies UV shift/scale/rotation onto target side
    out_vmf = tmp_path / "emp_uv_align_mapire.vmf"
    rep = export_vmf_with_overlay(vmf_path, loaded_doc, output_vmf_path=out_vmf)
    assert rep.faces_material_edited_count >= 1
    assert _sha256(vmf_path) == orig_sha

    parsed = parse_vmf_file(out_vmf)
    exported_side = next(
        (s for sol in parsed.brushes for s in sol.sides if int(s.id) == side_id),
        None,
    )
    assert exported_side is not None
    assert exported_side.uaxis.offset == pytest.approx(48.0, abs=1e-2)
    assert exported_side.vaxis.offset == pytest.approx(24.0, abs=1e-2)
    assert exported_side.uaxis.scale == pytest.approx(0.5, abs=1e-3)
    assert exported_side.ham_rot == pytest.approx(45.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 2) Visual 2D/3D Entity I/O Pipette
# ---------------------------------------------------------------------------


def test_visual_entity_io_pipette_existing_auto_name_fgd_and_qt_selection_preservation(tmp_path: Path) -> None:
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_io_pipette", with_displacements=False)
    be = load_vmf_scene(vmf_path)

    cap_obj = next(o for o in be.objects.active_objects() if o.classname == "emp_cap_point")
    door_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_door_rotating")
    spot_obj = next(o for o in be.objects.active_objects() if o.classname == "light_spot")

    # Authentic Empires & Source 2013 FGD suggestions
    assert "InputNFOwnership" in suggest_fgd_inputs_for_classname("emp_cap_point")
    assert "OnNFCap" in suggest_fgd_outputs_for_classname("emp_cap_point")
    assert "Open" in suggest_fgd_inputs_for_classname("prop_door_rotating")
    assert "TurnOn" in suggest_fgd_inputs_for_classname("light_spot")

    # Picking already-named entity returns targetname with zero overlay mutation
    res_named, doc_named = resolve_io_picked_target(be, cap_obj.object_id, auto_assign_targetname=True)
    assert res_named is not None
    assert res_named.targetname == "north_cap"
    assert res_named.auto_named is False
    assert doc_named is None

    # Picking unnamed door with auto_assign_targetname=True assigns unique deterministic slug
    res_door, doc_door = resolve_io_picked_target(be, door_obj.object_id, auto_assign_targetname=True)
    assert res_door is not None
    assert res_door.auto_named is True
    assert res_door.targetname == "door_rotating_01"
    assert "Open" in res_door.suggested_inputs
    assert doc_door is not None

    # Offscreen Qt MainWindow end-to-end: picking target does NOT alter active source selection
    app = _app()
    win = MainWindow(
        ProjectController(ProjectState(map_name="io_pick_qt", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
    )
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        be_live = win.workspace.scene_controller.vmf_backend
        assert be_live is not None
        live_cap = next(o for o in be_live.objects.active_objects() if o.classname == "emp_cap_point")
        live_door = next(o for o in be_live.objects.active_objects() if o.classname == "prop_door_rotating")
        live_spot = next(o for o in be_live.objects.active_objects() if o.classname == "light_spot")

        win._vmf_presenter.on_object_selected(live_cap.object_id)
        app.processEvents()
        io_ed = win.vmf_inspector_panel.io_editor
        io_ed.target_pick_btn.setChecked(True)
        app.processEvents()
        assert win.map_editor._vmf_io_pick_active is True

        # Simulate 2D pipette click on unnamed prop_door_rotating
        win.map_editor.vmf_io_target_picked.emit(live_door.object_id)
        app.processEvents()

        assert win.map_editor._vmf_io_pick_active is False
        assert win.workspace.scene_controller.selected_object_id == live_cap.object_id  # source preserved!
        assert io_ed.target_combo.currentText() == "door_rotating_01"
        assert io_ed.input_combo.currentText() == "Open"

        # 1 Undo cleanly reverts the auto-assigned targetname
        assert win.workspace.undo() is True
        app.processEvents()
        reverted_door = be_live.objects.get(live_door.object_id)
        assert reverted_door is not None
        assert dict(reverted_door.kv).get("targetname", "") == ""

        # Escape cancels pick mode cleanly
        io_ed.target_pick_btn.setChecked(True)
        app.processEvents()
        assert win.map_editor._vmf_io_pick_active is True
        win.map_editor.handle_escape()
        app.processEvents()
        assert win.map_editor._vmf_io_pick_active is False
        assert io_ed.target_pick_btn.isChecked() is False

        # Second pick on light_spot suggests TurnOn
        io_ed.target_pick_btn.setChecked(True)
        win.map_editor.vmf_io_target_picked.emit(live_spot.object_id)
        app.processEvents()
        assert io_ed.input_combo.currentText() == "TurnOn"
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# 3) Blender .mprefab Unlocked in VMF Mode + Carve Cliff Pocket
# ---------------------------------------------------------------------------


def test_vmf_mprefab_placement_mirror_hot_reload_pocket_carve_and_export(tmp_path: Path) -> None:
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_vmf_mprefab", with_displacements=True)
    orig_sha = _sha256(vmf_path)
    be = load_vmf_scene(vmf_path)
    assert be.displacement_engine.has_displacements

    be_def = _sample_mprefab_def("be_bunker_01", counterpart="nf_bunker_01")
    nf_def = _sample_mprefab_def("nf_bunker_01", counterpart="be_bunker_01")
    def_map = {be_def.asset_id: be_def, nf_def.asset_id: nf_def}

    # Place with mirror_x enabled -> primary BE + mirrored NF counterpart in 1 overlay update
    axis = VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0)
    nxt_doc, placed = place_vmf_mprefab_in_overlay(
        be,
        be_def,
        (-256.0, 0.0, 0.0),
        yaw_degrees=0.0,
        mirror_axis=axis,
        definitions_by_id=def_map,
    )
    assert len(placed) == 2
    assert placed[0].asset_id == "be_bunker_01"
    assert placed[1].asset_id == "nf_bunker_01"
    assert placed[1].origin[0] == pytest.approx(256.0, abs=1.0)
    be.apply_overlay(nxt_doc, record_history=True)

    # Unified 2D hit-test & rotation
    hit_ref = hit_test_vmf_non_entity_2d(be.overlay, placed[0].origin[0], placed[0].origin[1])
    assert hit_ref == VmfSelectionRef("mprefab", placed[0].instance_id)

    rot_doc, rotated = rotate_vmf_mprefab_in_overlay(be.overlay, placed[0].instance_id, 45.0)
    assert rotated is not None and rotated.angles[1] == pytest.approx(45.0)
    be.apply_overlay(rot_doc, record_history=True)

    # .blend hot-reload sync updates bounds while preserving origin & angles
    reloaded_def = MprefabDefinition(
        asset_id="be_bunker_01",
        bundle_path="",
        model_path=be_def.model_path,
        bounds_min_hu=(-192.0, -128.0, 0.0),
        bounds_max_hu=(192.0, 128.0, 192.0),
        collision_solid_count=3,
    )
    ref_doc, ref_cnt = refresh_vmf_mprefabs_from_definition(be.overlay, reloaded_def)
    assert ref_cnt == 1
    be.apply_overlay(ref_doc, record_history=True)
    ref_inst = next(m for m in be.overlay.mprefab_instances() if m.instance_id == placed[0].instance_id)
    assert ref_inst.bounds_max_hu == (192.0, 128.0, 192.0)
    assert ref_inst.angles[1] == pytest.approx(45.0)

    # Carve Cliff Pocket directly on VMF displacements (non-destructive displacement_deltas, 1 Undo!)
    assert len(be.overlay.displacement_deltas) == 0
    carved_verts = carve_vmf_mprefab_cliff_pocket(be, placed[0].instance_id, record_history=True)
    assert carved_verts > 0
    assert len(be.overlay.displacement_deltas) >= 1

    # 1 Undo cleanly reverts the cliff pocket
    assert be.undo() is True
    assert len(be.overlay.displacement_deltas) == 0
    assert be.redo() is True
    assert len(be.overlay.displacement_deltas) >= 1

    # 3D render & 0-disk-I/O hover ghost builders work cleanly in VMF mode
    groups, fb_mesh = build_vmf_mprefab_placed_render_3d(be, selected_id=placed[0].instance_id)
    assert be_def.model_path in groups
    assert fb_mesh is not None and fb_mesh.vertex_count > 0
    ghosts, ghost_mesh = build_vmf_mprefab_hover_ghost_3d(
        be,
        (be_def, nf_def),
        MprefabPlacementState(active_asset_id="be_bunker_01", yaw_degrees=30.0),
        (-128.0, 64.0, 128.0),
        mirror_axis=axis,
        has_cached_fn=lambda _m, _s: True,
    )
    assert len(ghosts) == 2
    assert ghost_mesh is not None and ghost_mesh.vertex_count > 0

    # Non-destructive VMF merge export emits prop_static + VIS/zone brushes + sculpted displacements
    out_vmf = tmp_path / "emp_vmf_mprefab_mapire.vmf"
    rep = export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=out_vmf)
    assert rep.mprefabs_added_count == 2
    assert rep.displacements_edited_count >= 1
    assert _sha256(vmf_path) == orig_sha


def test_main_window_unlocks_mprefab_placement_and_carve_context_menu_in_vmf_mode(tmp_path: Path) -> None:
    app = _app()
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_vmf_mprefab_gui", with_displacements=True)
    be_def = _sample_mprefab_def("be_bunker_01")
    ctrl = ProjectController(
        ProjectState(map_name="vmf_mp_gui", map_width_hu=8192.0, map_height_hu=8192.0, mprefab_definitions=(be_def,))
    )
    win = MainWindow(ctrl, settings=None)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        # _start_mprefab_placement is UNLOCKED in VMF mode (no longer blocked!)
        win._start_mprefab_placement("be_bunker_01")
        app.processEvents()
        assert win.map_editor._mprefab_placement.active_asset_id == "be_bunker_01"

        # Place in 2D via signal -> adds VmfMprefabInstance and selects it
        win.map_editor.vmf_mprefab_place_requested.emit("be_bunker_01", -128.0, 0.0, 0.0, 0.0)
        app.processEvents()
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        assert len(be.overlay.mprefab_instances()) == 1
        inst_id = be.overlay.mprefab_instances()[0].instance_id
        assert win.workspace.vmf_editing.selection.active_selection_ref == VmfSelectionRef("mprefab", inst_id)

        # Context menu exposes Carve Cliff Pocket action for selected VMF .mprefab
        menu = win._studio_tabs.context_menu_controller.build_menu_for_context(
            world_xyz=(-128.0, 0.0, 128.0), is_3d=False
        )
        keys = [act.data() for act in menu.actions() if act.data()]
        assert "carve_cliff_pocket" in keys

        # Triggering Carve Cliff Pocket modifies VMF displacements non-destructively
        updated_verts = win._vmf_presenter.selection_presenter.on_carve_mprefab_cliff_pocket(inst_id)
        assert updated_verts > 0
        assert len(be.overlay.displacement_deltas) >= 1
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# 4) Region-Compile / Cordon-Box & Fast Region (Cordon) Compile Profile
# ---------------------------------------------------------------------------


def test_cordon_box_core_handles_sidecar_and_watertight_skybox_seal(tmp_path: Path) -> None:
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_cordon_test", with_displacements=False, with_sky_camera=True)
    orig_sha = _sha256(vmf_path)

    # 1) Pure-core construction, 2D & 3D 64-HU snapped handle drag math
    bounds = SceneBounds(-4096.0, 4096.0, -4096.0, 4096.0, -256.0, 1024.0)
    box = default_cordon_for_bounds(bounds, enabled=True)
    assert box.enabled is True
    assert box.width_hu >= 512.0 and box.depth_hu >= 512.0 and box.height_hu >= 384.0

    # 2D corner hit-test & drag
    hit2d = hit_test_cordon_handle_2d(box, box.max_xyz[0], box.max_xyz[1], handle_radius_hu=96.0)
    assert hit2d == "max_x_max_y"
    resized_2d = drag_cordon_handle_2d(
        box,
        "max_x_max_y",
        (box.max_xyz[0], box.max_xyz[1]),
        (box.max_xyz[0] + 190.0, box.max_xyz[1] - 130.0),
        snap_grid_hu=64.0,
    )
    assert resized_2d.max_xyz[0] == pytest.approx(box.max_xyz[0] + 192.0)
    assert resized_2d.max_xyz[1] == pytest.approx(box.max_xyz[1] - 128.0)

    # 3D top face handle hit-test & drag
    cx, cy, _cz = box.center_xyz
    hit3d = hit_test_cordon_handle_3d(
        box,
        (cx + 500.0, cy, box.max_xyz[2]),
        (-1.0, 0.0, 0.0),
        handle_radius_hu=128.0,
    )
    assert hit3d == "max_z"
    resized_3d = drag_cordon_handle_3d(
        box,
        "max_z",
        (cx + 500.0, cy, box.max_xyz[2]),
        (-1.0, 0.0, 0.0),
        (cx + 500.0, cy, box.max_xyz[2] + 250.0),
        (-1.0, 0.0, 0.0),
        snap_grid_hu=64.0,
    )
    assert resized_3d.max_xyz[2] == pytest.approx(box.max_xyz[2] + 256.0)

    # Fit around selection points
    fitted = fit_cordon_around_points([(0.0, 0.0, 32.0), (256.0, 128.0, 64.0)], bounds, enabled=True)
    assert fitted is not None and fitted.contains_point((128.0, 64.0, 48.0))

    # 2) Sidecar JSON persistence round-trip
    cordon = VmfCordonBox(enabled=True, min_xyz=(-1024.0, -1024.0, -128.0), max_xyz=(1024.0, 1024.0, 768.0))
    ov = VmfOverlayDocument(source_vmf="emp_cordon_test.vmf", source_vmf_sha256=orig_sha, cordon=cordon)
    assert ov.is_empty is False
    sc_path = save_overlay_sidecar(ov, tmp_path / "emp_cordon_test.mapire.json")
    reloaded_ov = load_overlay_sidecar(sc_path)
    assert reloaded_ov.cordon == cordon

    # 3) Source VMF slicing, 6-slab watertight skybox seal, Hard Source Engine Rules & test spawns
    out_cordon_vmf = tmp_path / "emp_cordon_test_cordon.vmf"
    rep = export_vmf_with_overlay(vmf_path, ov, output_vmf_path=out_cordon_vmf, apply_cordon=True)
    assert rep.cordon_applied is True
    assert rep.cordon_summary is not None
    assert rep.cordon_summary.skybox_seal_solids_added == 6
    assert rep.cordon_summary.removed_world_solids == 1  # far_block removed!
    assert rep.cordon_summary.removed_entities >= 1  # far prop_static removed!
    assert rep.cordon_summary.test_spawns_added == 2  # BE & NF test spawns created!
    assert VISGROUP_MAPIRE_CORDON in rep.visgroups_written
    assert _sha256(vmf_path) == orig_sha  # original VMF strictly untouched!

    # Inspect exported VMF directly for watertight skybox seal + Hard Source Engine Rules
    parsed = parse_vmf_file(out_cordon_vmf)
    sky_solids = [
        sol for sol in parsed.brushes if all(s.mat.upper() == "TOOLS/TOOLSSKYBOX" for s in sol.sides)
    ]
    assert len(sky_solids) == 6
    # Verify ZERO pairwise overlap between the 6 skybox seal slabs (strictly disjoint interiors)
    boxes = [sol.get_bbox() for sol in sky_solids]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a0, a1 = boxes[i]
            b0, b1 = boxes[j]
            ox = min(a1.x, b1.x) - max(a0.x, b0.x)
            oy = min(a1.y, b1.y) - max(a0.y, b0.y)
            oz = min(a1.z, b1.z) - max(a0.z, b0.z)
            assert not (ox > 0.5 and oy > 0.5 and oz > 0.5), f"Overlapping cordon seal slabs {i} & {j}"

    # Global controllers preserved & re-anchored inside sealed hull
    fog = next(e for e in parsed.entities if e["classname"] == "env_fog_controller")
    assert fog["fogenable"] == "1"
    assert (int(fog["spawnflags"]) & 1) == 1
    assert float(fog["farz"]) >= 49152.0
    fog_orig = tuple(float(v) for v in fog["origin"].split())
    assert cordon.contains_point(fog_orig)

    # Retained sky_camera carries 1:1 undivided world-unit fog distances from env_fog_controller
    sky_cam = next(e for e in parsed.entities if e["classname"] == "sky_camera")
    assert sky_cam["fogstart"] == fog["fogstart"]
    assert sky_cam["fogend"] == fog["fogend"]

    # Both BE & NF spawns present inside cordon
    be_spawns = [e for e in parsed.entities if e["classname"] == "emp_info_player_imp"]
    nf_spawns = [e for e in parsed.entities if e["classname"] == "emp_info_player_nf"]
    assert len(be_spawns) >= 1 and len(nf_spawns) >= 1
    assert cordon.contains_point(tuple(float(v) for v in be_spawns[0]["origin"].split()))
    assert cordon.contains_point(tuple(float(v) for v in nf_spawns[0]["origin"].split()))

    # Far prop_static outside cordon was stripped
    assert not any(e["classname"] == "prop_static" for e in parsed.entities)


def test_fast_region_cordon_compile_profile_and_staged_prep(tmp_path: Path) -> None:
    assert parse_compile_profile("fast_region_cordon") is CompileProfile.FAST_REGION_CORDON
    spec = get_compile_profile_spec(CompileProfile.FAST_REGION_CORDON)
    assert spec.cordon_only is True
    assert spec.vvis_fast is True
    assert spec.vrad_fast is True
    assert spec.hdr is True

    vmf_path = _write_etappe5_vmf(tmp_path, "emp_cordon_prep", with_displacements=False)
    orig_sha = _sha256(vmf_path)
    game_dir = tmp_path / "Empires" / "empires"
    (game_dir / "maps").mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    bin_dir = tmp_path / "Empires" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for exe in ("vbsp.exe", "vvis.exe", "vrad.exe"):
        (bin_dir / exe).write_bytes(b"MZ")

    svc = ExportAndCompileService()
    cordon_disabled = VmfOverlayDocument(source_vmf="emp_cordon_prep.vmf", source_vmf_sha256=orig_sha)
    res_fail = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_cordon_prep",
            source_vmf_path=vmf_path,
            overlay=cordon_disabled,
            compiler_executable=bin_dir / "vbsp.exe",
            game_dir=game_dir,
            compile_profile=CompileProfile.FAST_REGION_CORDON,
            staging_base_dir=tmp_path / "stage_disabled",
            host_platform="Windows",
        )
    )
    assert res_fail.success is False
    assert "Cordon Box" in (res_fail.error_message or "")

    cordon_enabled = VmfOverlayDocument(
        source_vmf="emp_cordon_prep.vmf",
        source_vmf_sha256=orig_sha,
        cordon=VmfCordonBox(enabled=True, min_xyz=(-1024.0, -1024.0, -128.0), max_xyz=(1024.0, 1024.0, 768.0)),
    )
    res_ok = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_cordon_prep",
            source_vmf_path=vmf_path,
            overlay=cordon_enabled,
            compiler_executable=bin_dir / "vbsp.exe",
            game_dir=game_dir,
            compile_profile=CompileProfile.FAST_REGION_CORDON,
            staging_base_dir=tmp_path / "stage_ok",
            host_platform="Windows",
        )
    )
    assert res_ok.success is True and res_ok.job is not None
    assert res_ok.job.clean_map_name.endswith("_cordon")
    assert res_ok.job.vmf_export_result is not None
    assert res_ok.job.vmf_export_result.report.cordon_applied is True
    assert res_ok.job.lighting_request is not None
    assert res_ok.job.lighting_request.fast is True
    assert res_ok.job.lighting_request.vrad_fast is True
    assert _sha256(vmf_path) == orig_sha


def test_etappe5_visual_polish_regressions(tmp_path: Path) -> None:
    """Guard Triple-A visual fixes: drawer '&' escaping, banner elision, 3D cordon buffers, I/O pick width & mprefab clear."""
    from PySide6.QtWidgets import QSizePolicy

    from ui.collapsible_drawer import CollapsibleAdvancedSection
    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D
    from ui.project_controller import ProjectController
    from ui.studio_tab_pages import VmfOverlayModeBanner
    from ui.vmf_cordon_overlay import _build_cordon_3d_buffers

    app = _app()

    # 1) Single '&' auto-escaped to '&&' in CollapsibleAdvancedSection without double-escaping '&&'
    dr_single = CollapsibleAdvancedSection("3D Face Eyedropper & UV Align")
    assert "&&" in dr_single.toggle_button.text()
    assert dr_single.title == "3D Face Eyedropper & UV Align"
    dr_double = CollapsibleAdvancedSection("Scene Analysis && Load Warnings")
    assert dr_double.toggle_button.text().count("&&") == 1
    assert "&&&" not in dr_double.toggle_button.text()

    # 2) Top-bar VMF banner keeps normal long names intact and elides extreme names cleanly
    banner = VmfOverlayModeBanner()
    banner.set_vmf_active(True, "emp_cyclopean_decompiled")
    assert "emp_cyclopean_decompiled" in banner.scene_label.text()
    banner.set_vmf_active(True, "emp_ultra_extraordinarily_long_custom_map_filename_revision_99")
    assert banner.scene_label.text().endswith("…")

    # 3) 3D Cordon overlay builds shaded solid beams/corners/octahedrons + translucent walls + crosshair anchors
    cordon = VmfCordonBox(enabled=True, min_xyz=(-1024.0, -1024.0, -128.0), max_xyz=(1024.0, 1024.0, 768.0))
    solid_arr, wall_arr, line_arr = _build_cordon_3d_buffers(cordon, hovered_handle="max_x")
    assert solid_arr.shape[0] > 0 and wall_arr.shape[0] > 0 and line_arr.shape[0] > 0

    # 4) Selecting a VMF entity clears stale 3D .mprefab highlight + I/O Pick button never collapses
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_visual_polish", with_displacements=False)
    mp_def = _sample_mprefab_def("be_wall_01")
    state = ProjectState(
        map_name="visual_polish_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        mprefab_definitions=(mp_def,),
    )
    win = MainWindow(ProjectController(state), settings=None)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        io_btn = win.vmf_inspector_panel.io_editor.target_pick_btn
        assert io_btn.sizeHint().width() >= 48
        assert io_btn.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Fixed

        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win._viewport_3d
        assert vp is not None
        win._vmf_presenter.selection_presenter.on_mprefab_place_3d("be_wall_01", 128.0, 64.0, 0.0, 0.0, 0.0)
        app.processEvents()
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        mp_id = be.overlay.mprefab_instances()[0].instance_id
        win._vmf_presenter.selection_presenter.on_vmf_ref_selected("mprefab", mp_id)
        assert vp.canvas._vmf_selected_mprefab_id == mp_id

        ent_id = be.objects.active_objects()[0].object_id
        win._vmf_presenter.on_object_selected(ent_id)
        assert vp.canvas._vmf_selected_mprefab_id is None
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        app.processEvents()


def test_procedural_prop_and_mprefab_placement_immediately_activates_sleek_3d_gizmo() -> None:
    from core import Point2D, ReplaceTerrain, generate_random_layout, generate_terrain
    from ui.map_overlay import MapOverlayFlags
    from ui.procedural_gizmo_bridge_3d import PROCEDURAL_GIZMO_HANDLES, commit_procedural_gizmo_drag
    from ui.tools import EditorTool, SelectionKind
    from ui.transform_gizmo_3d import build_transform_gizmo_vertices
    from ui.viewport_3d import TerrainViewport3D

    app = _app()
    base = ProjectState(
        map_name="proc_gizmo_test",
        map_width_hu=16000.0,
        map_height_hu=16000.0,
        mprefab_definitions=(_sample_mprefab_def("be_bunker_01"),),
    )
    st = generate_random_layout(base, seed=7)
    tr = generate_terrain(st, grid_width=65, grid_height=65)
    st = ReplaceTerrain(tr).apply(st)

    ctrl = ProjectController(st)
    vp = TerrainViewport3D(ctrl)
    vp.resize(960, 640)
    vp.set_scene(ctrl.state, tr, MapOverlayFlags())
    vp.show()
    app.processEvents()
    try:
        # 1) Placing a ManualProp in PROP mode immediately selects it and resolves the 3D gizmo
        vp.set_tool(EditorTool.PROP)
        vp._place_manual_prop_3d(Point2D(128.0, -64.0), None)
        app.processEvents()
        assert vp.selection is not None and vp.selection.kind is SelectionKind.PROP
        gizmo = vp.canvas._transform_gizmo_3d
        full = gizmo._resolve_full_target(vp.canvas)
        assert full is not None
        oid, origin, angles, _cname, proc_target, allowed = full
        assert oid == vp.selection.object_id
        assert proc_target is not None
        assert allowed == PROCEDURAL_GIZMO_HANDLES

        # 2) Procedural allowed_handles ignores pitch/roll/center_normal and picks yaw ring (rot_z)
        sc = 120.0
        diag = sc * 0.86 * math.sqrt(0.5)
        yaw_hit = hit_test_transform_gizmo(
            (origin[0] + diag, origin[1] - diag, origin[2] + 300.0),
            (0.0, 0.0, -1.0),
            origin,
            sc,
            mode="universal",
            allowed_handles=PROCEDURAL_GIZMO_HANDLES,
        )
        assert yaw_hit is not None and yaw_hit.handle == "rot_z"
        pitch_probe = hit_test_transform_gizmo(
            (origin[0] + sc * 0.60, origin[1] + 300.0, origin[2] + sc * 0.60),
            (0.0, -1.0, 0.0),
            origin,
            sc,
            mode="rotate",
            allowed_handles=PROCEDURAL_GIZMO_HANDLES,
        )
        assert pitch_probe is None

        # 3) Committing a Yaw rotation + Z lift updates ManualProp in 1 Undo step
        assert commit_procedural_gizmo_drag(vp.canvas, proc_target, "rot_z", origin, (0.0, 90.0, 0.0))
        assert ctrl.prop(oid).yaw_degrees == pytest.approx(90.0, abs=0.5)
        ctrl.undo()
        assert ctrl.prop(oid).yaw_degrees == pytest.approx(angles[1], abs=0.5)

        full2 = gizmo._resolve_full_target(vp.canvas)
        assert full2 is not None and full2[4] is not None
        assert commit_procedural_gizmo_drag(
            vp.canvas,
            full2[4],
            "z",
            (origin[0], origin[1], origin[2] + 48.0),
            angles,
        )
        assert ctrl.prop(oid).z_offset_hu == pytest.approx(48.0, abs=0.5)

        # 4) Placing a Blender .mprefab in PROP mode immediately selects it and resolves the 3D gizmo
        vp.start_mprefab_placement("be_bunker_01")
        app.processEvents()
        assert vp._prop_snap_3d.handle_press_mprefab_3d(vp, Point2D(-256.0, 256.0), None)
        app.processEvents()
        assert vp.selection is not None and vp.selection.kind is SelectionKind.MPREFAB
        mp_full = gizmo._resolve_full_target(vp.canvas)
        assert mp_full is not None and mp_full[0] == vp.selection.object_id and mp_full[4] is not None

        # 5) Sleek architectural geometry builds cleanly with active rotation wedge + focus dimming
        op_idle, tr_idle = build_transform_gizmo_vertices(mode="universal", allowed_handles=PROCEDURAL_GIZMO_HANDLES)
        op_rot, tr_rot = build_transform_gizmo_vertices(
            mode="universal",
            hover_handle="rot_z",
            active_handle="rot_z",
            allowed_handles=PROCEDURAL_GIZMO_HANDLES,
            rotation_arc=("rot_z", 0.0, 45.0),
        )
        assert op_idle.shape[0] > 0 and tr_idle.shape[0] > 0
        assert tr_rot.shape[0] > tr_idle.shape[0]
    finally:
        vp.close()
        app.processEvents()


def test_vmf_mode_restores_blender_prefabs_under_props_and_quick_place(tmp_path: Path) -> None:
    """In VMF mode, Blender Prefabs (.mprefab) must be accessible from Props tool bar & Quick Place drawer."""
    from ui.map_overlay import VIEW_3D
    from ui.tools import EditorTool

    app = _app()
    vmf_path = _write_etappe5_vmf(tmp_path, "emp_vmf_props_mprefab", with_displacements=False)
    mp_def = _sample_mprefab_def("be_wall_01")
    state = ProjectState(
        map_name="vmf_props_mprefab_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        mprefab_definitions=(mp_def,),
    )
    win = MainWindow(ProjectController(state), settings=None)
    try:
        scene_tab = win.vmf_inspector_panel.scene_tab
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        # Spy on _open_blender_prefabs_dialog without blocking on modal exec()
        opened_calls: list[str] = []
        win._open_blender_prefabs_dialog = lambda: opened_calls.append("opened")  # type: ignore[method-assign]

        # 1) Right sidebar Quick Place & Terrain Sculpt exposes enabled Blender Prefabs button
        assert scene_tab.blender_prefabs_btn.isEnabled() is True
        assert scene_tab.blender_prefabs_btn.text() == "Blender Prefabs…"
        scene_tab.blender_prefabs_btn.click()
        app.processEvents()
        assert len(opened_calls) == 1

        # 2) Selecting Props (O) in 2D VMF mode exposes Blender Prefabs… in VmfToolOptionsStrip
        win.map_editor.set_tool(EditorTool.PROP)
        app.processEvents()
        strip_2d = win.map_editor.tool_options_bar.vmf_options_strip
        assert not strip_2d.isHidden()
        assert not strip_2d.props_container.isHidden()
        assert not strip_2d.blender_prefabs_button.isHidden()
        assert strip_2d.blender_prefabs_button.text() == "Blender Prefabs…"
        strip_2d.blender_prefabs_button.click()
        app.processEvents()
        assert len(opened_calls) == 2

        # Mode visibility parity: hidden in spray/foliage, visible again in single
        strip_2d.set_prop_mode("spray")
        assert strip_2d.blender_prefabs_button.isHidden()
        strip_2d.set_prop_mode("foliage")
        assert strip_2d.blender_prefabs_button.isHidden()
        strip_2d.set_prop_mode("single")
        assert not strip_2d.blender_prefabs_button.isHidden()

        # 3) Switching to 3D VMF mode exposes Blender Prefabs… on 3D Props strip too
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win._viewport_3d
        assert vp is not None
        strip_3d = vp.tool_options_bar.vmf_options_strip
        assert not strip_3d.isHidden()
        assert not strip_3d.props_container.isHidden()
        assert not strip_3d.blender_prefabs_button.isHidden()
        strip_3d.blender_prefabs_button.click()
        app.processEvents()
        assert len(opened_calls) == 3

        # 4) Active .mprefab placement cleanly hides VmfToolOptionsStrip (no duplicate bottom strips!)
        win._start_mprefab_placement("be_wall_01")
        app.processEvents()
        assert not vp.tool_options_bar.mprefab_placement_chip.isHidden()
        assert strip_3d.isHidden()
        assert not win.map_editor.tool_options_bar.mprefab_placement_chip.isHidden()
        assert strip_2d.isHidden()

        # 5) Cancelling .mprefab placement cleanly restores Props VmfToolOptionsStrip with Blender Prefabs…
        vp.cancel_mprefab_placement()
        win.map_editor.cancel_mprefab_placement()
        app.processEvents()
        assert vp.tool_options_bar.mprefab_placement_chip.isHidden()
        assert not strip_3d.isHidden()
        assert not strip_3d.blender_prefabs_button.isHidden()
        assert not strip_2d.isHidden()
        assert not strip_2d.blender_prefabs_button.isHidden()

        # 6) Closing VMF disables Quick Place Blender Prefabs button alongside the other VMF buttons
        scene_tab.set_scene(None)
        assert scene_tab.blender_prefabs_btn.isEnabled() is False
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        app.processEvents()
