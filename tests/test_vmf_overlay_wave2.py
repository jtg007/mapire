"""Wave-2 acceptance tests: sidecar *.mapire.json, reconciliation, 3D procedural zones,
deterministic merged VMF export with Visgroups, Undo/Redo, and real-map performance benchmark (D-161).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import pytest
from srctools import VMF

from core.scene import (
    AddedEntity,
    EntityOverride,
    OVERLAY_SCHEMA_VERSION,
    ProceduralZone,
    VmfOverlayDocument,
    default_sidecar_path,
    load_overlay_sidecar,
    reconcile_overlay_with_base,
    save_overlay_sidecar,
)
from source.game_paths import find_empires_game_dir
from source.vmf_scene import (
    VISGROUP_MAPIRE_EDITS,
    VISGROUP_MAPIRE_PROCEDURAL,
    build_vmf_prop_overlay,
    export_vmf_with_overlay,
    load_vmf_scene,
    parse_vmf_file,
    summarize_vmf_structure,
)

_TROPIC_VMF = Path("temp/emp_tropicvendetta_rc4_d.vmf")
_MOUNTAIN_VMF = Path("temp/emp_s_mountain_pass_a1_v7b_global_smooth_cliff_feet.vmf")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_clean_reference_vmf(path: Path) -> Path:
    """Create a guaranteed-clean minimal Source VMF with floor brush, water brush, props & I/O."""
    vmf = VMF()
    # Flat floor world brush: X [-1024, 1024], Y [-1024, 1024], Z [-64, 0]
    floor = vmf.make_prism((-1024, -1024, -64), (1024, 1024, 0), mat="common/concrete/concretewall05b")
    vmf.add_brush(floor.solid)
    # Water brush in south-east corner: X [512, 1024], Y [-1024, -512], Z [-8, 32]
    water = vmf.make_prism((512, -1024, -8), (1024, -512, 32), mat="nature/water_canals_water2")
    vmf.add_brush(water.solid)

    # 3 static props + 1 logic entity with mixed-case keys & output
    p1 = vmf.create_ent(
        "prop_static",
        origin="0 0 0",
        angles="0 45 0",
        model="models/canyonrocks/rockcliff_cluster03a.mdl",
        solid="6",
    )
    p2 = vmf.create_ent(
        "prop_static",
        origin="-300 200 0",
        angles="0 90 0",
        model="models/canyonrocks/rockcliff_cluster03b.mdl",
        solid="6",
    )
    p3 = vmf.create_ent(
        "prop_static",
        origin="300 300 0",
        angles="0 180 0",
        model="models/canyonrocks/rockcliff_cluster03c.mdl",
        solid="6",
    )
    # Untouched entity with mixed-case custom key to verify casing preservation
    relay = vmf.create_ent(
        "logic_relay",
        origin="0 400 32",
        targetname="KeepMyRelay",
        StartDisabled="0",
    )
    assert p1.id != p2.id != p3.id != relay.id
    path.write_text(vmf.export(inc_version=False), encoding="utf-8", newline="\n")
    return path


def test_sidecar_json_roundtrip_and_reconciliation(tmp_path: Path) -> None:
    doc = VmfOverlayDocument(
        source_vmf="emp_test.vmf",
        source_vmf_sha256="abc123def456",
        entity_overrides=(
            EntityOverride(hammer_id=101, op="move", origin=(10.5, -20.0, 64.0), angles=(0.0, 90.0, 0.0)),
            EntityOverride(hammer_id=102, op="delete"),
            EntityOverride(hammer_id=103, op="set_kv", values=(("disableshadows", "1"), ("fademaxdist", "3500"))),
            EntityOverride(hammer_id=9999, op="move", origin=(1.0, 2.0, 3.0)),
        ),
        added_entities=(
            AddedEntity(
                entity_id="add_0001",
                classname="prop_static",
                origin=(256.0, 128.0, 0.0),
                angles=(0.0, 135.0, 0.0),
                model="models/canyonrocks/rockcliff_cluster03a.mdl",
                keyvalues=(("solid", "6"),),
            ),
        ),
        procedural_zones=(
            ProceduralZone(
                zone_id="zone_01",
                polygon=((-400.0, -400.0), (400.0, -400.0), (400.0, 400.0), (-400.0, 400.0)),
                rule_preset="temperate_forest",
                seed=123,
                density=1.2,
                min_spacing_hu=180.0,
                max_slope_deg=25.0,
            ),
        ),
        displacement_deltas=({"side_id": 500, "power": 3, "dz": {"0_0": 12.0}},),
    )

    sc_path = default_sidecar_path(tmp_path / "emp_test.vmf")
    assert sc_path.name == "emp_test.mapire.json"
    save_overlay_sidecar(doc, sc_path)
    loaded = load_overlay_sidecar(sc_path)
    assert loaded.schema_version == OVERLAY_SCHEMA_VERSION
    assert loaded == doc

    # Reconcile against changed SHA-256 and missing Hammer ID 9999
    recon = reconcile_overlay_with_base(
        loaded,
        base_sha256="different_sha256_hash",
        base_hammer_ids=frozenset({101, 102, 103}),
    )
    assert recon.sha256_matches is False
    assert recon.applied_override_count == 3
    assert len(recon.conflicts) == 1
    assert recon.conflicts[0].hammer_id == 9999
    codes = {w.code for w in recon.warnings}
    assert "VMF_SHA256_MISMATCH" in codes
    assert "OVERLAY_ORPHANED_HAMMER_IDS" in codes


def test_clean_reference_vmf_full_wave2_workflow_and_deterministic_merge(tmp_path: Path) -> None:
    src_vmf = _write_clean_reference_vmf(tmp_path / "clean_ref.vmf")
    orig_sha = _sha256_file(src_vmf)
    orig_summary = summarize_vmf_structure(src_vmf)

    backend = load_vmf_scene(src_vmf, use_disk_cache=False, load_sidecar=False)
    props = [o for o in backend.objects.active_objects() if o.classname == "prop_static"]
    assert len(props) == 3
    p_move, p_kv, p_del = props[0], props[1], props[2]

    # 1) Move prop with ground snap + rotate
    moved = backend.move_object(
        p_move.object_id,
        origin=(128.0, -128.0, 50.0),
        angles=(0.0, 180.0, 0.0),
        ground_snap=True,
    )
    assert moved is not None
    assert moved.origin_layer == "override"
    assert abs(moved.origin[0] - 128.0) < 0.01
    assert abs(moved.origin[2] - 0.0) < 0.5  # snapped back to Z=0 floor

    # 2) Edit KV on second prop
    kv_edited = backend.set_object_kv(p_kv.object_id, {"disableshadows": "1", "fademaxdist": "3200"})
    assert kv_edited is not None
    assert dict(kv_edited.kv)["disableshadows"] == "1"

    # 3) Delete third prop + test Undo/Redo
    assert backend.delete_object(p_del.object_id) is True
    assert backend.objects.get(p_del.object_id) is None
    assert backend.undo() is True
    assert backend.objects.get(p_del.object_id) is not None
    assert backend.redo() is True
    assert backend.objects.get(p_del.object_id) is None

    # 4) Add new prop_static ground-snapped onto floor
    added = backend.add_entity(
        "prop_static",
        (-512.0, -256.0, 200.0),
        angles=(0.0, 60.0, 0.0),
        model="models/canyonrocks/rockcliff_cluster03a.mdl",
        keyvalues=(("solid", "6"),),
        ground_snap=True,
    )
    assert added.origin_layer == "added"
    assert abs(added.origin[2] - 0.0) < 0.5

    # 5) Create procedural polygon zone overlapping dry floor + water corner -> water excluded!
    zone = ProceduralZone(
        zone_id="zone_01",
        polygon=((-700.0, -700.0), (900.0, -700.0), (900.0, 200.0), (-700.0, 200.0)),
        rule_preset="boulder_field",
        seed=77,
        density=1.2,
        min_spacing_hu=200.0,
        max_slope_deg=35.0,
    )
    proc_objs = backend.upsert_procedural_zone(zone)
    assert len(proc_objs) >= 3
    for po in proc_objs:
        # Must never spawn inside the SE water brush (X in [512, 1024], Y in [-1024, -512])
        in_water_rect = (512.0 <= po.origin[0] <= 1024.0) and (-1024.0 <= po.origin[1] <= -512.0)
        assert not in_water_rect, f"Procedural prop spawned in water at {po.origin}"

    # 6) Save sidecar, reload fresh VMF + sidecar -> identical state & procedural count
    sc_path = default_sidecar_path(src_vmf)
    save_overlay_sidecar(backend.overlay, sc_path)
    reloaded = load_vmf_scene(src_vmf, use_disk_cache=False, load_sidecar=True)
    assert reloaded.overlay == backend.overlay
    assert len(reloaded.evaluated_procedural_objects()) == len(proc_objs)

    # 7) Export twice -> byte-identical, original untouched, Visgroups & casing verified
    out1 = tmp_path / "clean_ref_mapire_1.vmf"
    out2 = tmp_path / "clean_ref_mapire_2.vmf"
    with pytest.raises(ValueError):
        export_vmf_with_overlay(src_vmf, backend.overlay, output_vmf_path=src_vmf)

    rep1 = export_vmf_with_overlay(
        src_vmf,
        backend.overlay,
        procedural_objects=backend.evaluated_procedural_objects(),
        output_vmf_path=out1,
    )
    rep2 = export_vmf_with_overlay(
        src_vmf,
        backend.overlay,
        procedural_objects=backend.evaluated_procedural_objects(),
        output_vmf_path=out2,
    )
    assert _sha256_file(src_vmf) == orig_sha, "Original VMF was modified!"
    assert _sha256_file(out1) == _sha256_file(out2), "Merged VMF export is not deterministic!"
    assert rep1.moved_count == 1
    assert rep1.kv_edited_count == 1
    assert rep1.deleted_count == 1
    assert rep1.added_count == 1
    assert rep1.procedural_count == len(proc_objs)
    assert VISGROUP_MAPIRE_EDITS in rep1.visgroups_written
    assert VISGROUP_MAPIRE_PROCEDURAL in rep1.visgroups_written

    # Inspect exported VMF with srctools
    exp_vmf = parse_vmf_file(out1)
    exp_summary = summarize_vmf_structure(out1)
    assert exp_summary.total_brushes == orig_summary.total_brushes
    assert exp_summary.entities == orig_summary.entities - 1 + 1 + len(proc_objs)

    vg_by_name = {vg.name: vg.id for vg in exp_vmf.vis_tree}
    assert VISGROUP_MAPIRE_EDITS in vg_by_name
    assert VISGROUP_MAPIRE_PROCEDURAL in vg_by_name
    edit_vg_id = vg_by_name[VISGROUP_MAPIRE_EDITS]
    proc_vg_id = vg_by_name[VISGROUP_MAPIRE_PROCEDURAL]

    # Verify untouched logic_relay kept exact original key casing ("StartDisabled")
    relays = [e for e in exp_vmf.entities if e.get("classname") == "logic_relay"]
    assert len(relays) == 1
    assert "StartDisabled" in relays[0]
    assert edit_vg_id not in relays[0].visgroup_ids

    # Verify visgroup tagging
    ents_in_edits = [e for e in exp_vmf.entities if edit_vg_id in e.visgroup_ids]
    ents_in_proc = [e for e in exp_vmf.entities if proc_vg_id in e.visgroup_ids]
    assert len(ents_in_edits) == 3  # 1 moved + 1 kv_edited + 1 added
    assert len(ents_in_proc) == len(proc_objs)


@pytest.mark.skipif(not _TROPIC_VMF.is_file(), reason="Real Empires test VMF not present")
def test_real_tropicvendetta_prop_move_perf_and_merge_export(tmp_path: Path) -> None:
    """Acceptance benchmark on large real Empires VMF: prop drag < 100 ms wall, < 50 ms stall."""
    game_dir = find_empires_game_dir()
    orig_sha = _sha256_file(_TROPIC_VMF)
    backend = load_vmf_scene(_TROPIC_VMF, game_dir=game_dir, load_sidecar=False)

    # Pick a real static prop from tropicvendetta (471 props, 87,521 triangles)
    props = [o for o in backend.objects.active_objects() if o.kind == "prop" and o.hammer_id is not None]
    assert len(props) >= 100
    target = props[10]

    # Add a procedural zone first to prove moving a prop does NOT re-evaluate untouched zones
    zone = ProceduralZone(
        zone_id="zone_01",
        polygon=((-2000.0, -2000.0), (2000.0, -2000.0), (2000.0, 2000.0), (-2000.0, 2000.0)),
        rule_preset="tropical_cover",
        seed=42,
        density=0.8,
        min_spacing_hu=260.0,
        max_slope_deg=26.0,
    )
    proc_objs = backend.upsert_procedural_zone(zone)
    assert len(proc_objs) > 0

    # Warm the model availability lookup cache once (as happens on initial VMF load)
    build_vmf_prop_overlay(backend, game_dir=game_dir)

    # Measure 10 consecutive interactive prop-drag moves + overlay prop rebuild
    step_ms: list[float] = []
    ox, oy, oz = target.origin
    for i in range(1, 11):
        t0 = time.perf_counter()
        backend.move_object(
            target.object_id,
            origin=(ox + i * 24.0, oy + i * 16.0, oz),
            ground_snap=True,
            record_history=(i == 10),
        )
        build_vmf_prop_overlay(backend, game_dir=game_dir)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_ms.append(dt_ms)

    max_ms = max(step_ms)
    mean_ms = sum(step_ms) / len(step_ms)
    assert max_ms < 50.0, f"Prop drag stall too high on tropicvendetta: max={max_ms:.2f}ms mean={mean_ms:.2f}ms"
    assert mean_ms < 25.0

    # Merged export on real 7 MB decompiled VMF preserves all brushes, displacements & outputs
    orig_sum = summarize_vmf_structure(_TROPIC_VMF)
    out_vmf = tmp_path / "emp_tropicvendetta_rc4_d_mapire.vmf"
    rep = export_vmf_with_overlay(
        _TROPIC_VMF,
        backend.overlay,
        procedural_objects=backend.evaluated_procedural_objects(),
        output_vmf_path=out_vmf,
    )
    assert _sha256_file(_TROPIC_VMF) == orig_sha
    exp_sum = summarize_vmf_structure(out_vmf)
    assert exp_sum.total_brushes == orig_sum.total_brushes
    assert exp_sum.displacements == orig_sum.displacements
    assert exp_sum.entity_outputs == orig_sum.entity_outputs
    assert exp_sum.entities == orig_sum.entities + rep.procedural_count
    assert rep.moved_count == 1
    assert VISGROUP_MAPIRE_EDITS in rep.visgroups_written
    assert VISGROUP_MAPIRE_PROCEDURAL in rep.visgroups_written


def test_mainwindow_wave2_overlay_editing_workflow(tmp_path: Path) -> None:
    """End-to-end MainWindow GUI integration test for Wave-2 non-destructive VMF editing."""
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state
    from ui.tools import EditorTool

    _app = QApplication.instance() or QApplication([])
    del _app
    src = _write_clean_reference_vmf(tmp_path / "gui_wave2.vmf")
    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    win.resize(1200, 800)
    win.open_vmf_scene(src, use_disk_cache=False)
    win.wait_for_pending_io()
    try:
        sc = win.scene_controller
        assert sc.is_external_scene_active
        # Wave-2 tools enabled declaratively via SceneCapabilities (Delete lives contextually in selection bar)
        assert win.tool_rail.button_for_tool(EditorTool.SELECT).isEnabled() is True
        assert win.tool_rail.button_for_tool(EditorTool.PROP).isEnabled() is True
        assert win.tool_rail.button_for_tool(EditorTool.DELETE) is None
        assert win.tool_rail.button_for_tool(EditorTool.MEASURE).isEnabled() is True
        assert win.tool_rail.button_for_tool(EditorTool.SIDE_ROUTE).isEnabled() is True
        assert win.map_editor.tool_actions[EditorTool.SIDE_ROUTE].isEnabled() is True
        assert win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].isEnabled() is False
        assert win.tool_rail.is_submode_enabled(EditorTool.CURVE_ROUTE) is False

        props = [o for o in sc.vmf_backend.objects.active_objects() if o.classname == "prop_static"]
        assert len(props) == 3
        win._vmf_presenter.on_object_selected(props[0].object_id)
        assert sc.selected_object_id == props[0].object_id
        assert win.map_editor.tool_options_bar.selection_chip.isVisibleTo(win.map_editor.tool_options_bar)
        win._vmf_presenter.on_object_moved_2d(props[0].object_id, 200.0, -100.0, True)
        win._vmf_presenter.on_entity_kv_changed(props[0].object_id, {"disableshadows": "1"})
        win._vmf_presenter.on_place_2d(-200.0, 150.0)
        win._vmf_presenter.on_create_center_zone()

        assert win._save_project() is True
        assert sc.sidecar_path is not None and sc.sidecar_path.is_file()
        assert win._actions["undo"].isEnabled() is True
        win._undo()
        assert win._actions["redo"].isEnabled() is True
        win._redo()

        out_vmf = sc.export_vmf_scene(tmp_path / "gui_wave2_mapire.vmf")
        assert out_vmf.is_file()
        assert sc.last_export_report is not None
        assert sc.last_export_report.moved_count == 1
        assert sc.last_export_report.added_count == 1
        assert sc.last_export_report.procedural_count > 0

        # Regression: 3D viewport prop picking & surface raycast must work via camera.ray_from_screen
        import numpy as np
        from PySide6.QtCore import QPointF
        from ui.map_overlay import VIEW_3D

        win.map_editor.set_view_mode(VIEW_3D, user=True)
        vp3d = win.viewport_3d
        assert vp3d is not None
        cv = vp3d.canvas
        cv.resize(1200, 800)
        target_obj = sc.vmf_backend.objects.get(props[2].object_id)
        assert target_obj is not None
        mvp = cv.camera.mvp_matrix(1200.0 / 800.0)
        ox, oy, oz = target_obj.origin
        cz = oz + (
            0.5 * (target_obj.bounds_min[2] + target_obj.bounds_max[2])
            if (target_obj.bounds_min is not None and target_obj.bounds_max is not None)
            else 36.0
        )
        clip = mvp @ np.array([ox, oy, cz, 1.0], dtype=np.float64)
        ndc = clip[:3] / clip[3]
        sx = (ndc[0] + 1.0) * 0.5 * 1200.0
        sy = (1.0 - ndc[1]) * 0.5 * 800.0
        picked_oid = cv._pick_vmf_object(QPointF(sx, sy))
        assert picked_oid == target_obj.object_id, f"Expected {target_obj.object_id}, got {picked_oid}"
        surf_hit = cv._pick_vmf_surface(QPointF(sx, sy))
        assert surf_hit is not None

        win._close_vmf_scene()
        assert not sc.is_external_scene_active
    finally:
        win.close()

