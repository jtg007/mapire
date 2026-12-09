"""Comprehensive tests for VMF 1: FGD KV Inspector, Outliner, Diff/Trash, Multi-Select & 1-Undo Batch Edit."""

from __future__ import annotations

import math
from pathlib import Path
import textwrap

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import pytest

from core.scene import (
    VmfOutlinerFilter,
    align_angles_to_normal,
    align_to_surface_normal_batch,
    build_entity_kv_rows,
    compute_vmf_overlay_diff,
    delete_objects,
    duplicate_objects,
    parse_spawnflags_int,
    query_vmf_entities,
    randomize_yaw_batch,
    reset_object_kv,
    select_matching_object_ids,
    set_kv_batch,
    snap_to_ground_batch,
    source_angles_up_vector,
    swap_model_batch,
    toggle_spawnflag_bit,
    vmf_objects_in_world_box,
)
from source.vmf_scene import (
    EmpiresEntityMapping,
    export_vmf_with_overlay,
    load_vmf_scene,
    parse_vmf_file,
)


def _write_rich_vmf(path: Path, *, tilted_floor: bool = False) -> Path:
    """Write a small valid Source VMF with brushes, props, gameplay & logical entities."""
    # Optional tilted brush top plane (tilted ~20 deg around Y axis so normal != (0,0,1))
    if tilted_floor:
        # Top face z = 128 + 0.25 * x -> at x=-1024 z=-128, at x=1024 z=384; bottom at z=-512
        z_neg = -128
        z_pos = 384
        z_bot = -512
        top_plane = f"(-1024 1024 {z_neg}) (1024 1024 {z_pos}) (1024 -1024 {z_pos})"
        north_plane = f"(-1024 1024 {z_neg}) (-1024 1024 {z_bot}) (1024 1024 {z_bot})"
        south_plane = f"(1024 -1024 {z_pos}) (1024 -1024 {z_bot}) (-1024 -1024 {z_bot})"
        west_plane = f"(-1024 -1024 {z_neg}) (-1024 -1024 {z_bot}) (-1024 1024 {z_bot})"
        east_plane = f"(1024 1024 {z_pos}) (1024 1024 {z_bot}) (1024 -1024 {z_bot})"
        bot_plane = f"(-1024 -1024 {z_bot}) (1024 -1024 {z_bot}) (1024 1024 {z_bot})"
    else:
        top_plane = "(-1024 1024 64) (1024 1024 64) (1024 -1024 64)"
        north_plane = "(-1024 1024 64) (-1024 1024 -64) (1024 1024 -64)"
        south_plane = "(1024 -1024 64) (1024 -1024 -64) (-1024 -1024 -64)"
        west_plane = "(-1024 -1024 64) (-1024 -1024 -64) (-1024 1024 -64)"
        east_plane = "(1024 1024 64) (1024 1024 -64) (1024 -1024 -64)"
        bot_plane = "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"

    vmf_text = textwrap.dedent(
        f"""\
        versioninfo
        {{
        \t"editorversion" "400"
        \t"editorbuild" "8000"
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
        \tsolid
        \t{{
        \t\t"id" "2"
        \t\tside
        \t\t{{
        \t\t\t"id" "1"
        \t\t\t"plane" "{top_plane}"
        \t\t\t"material" "NATURE/GRASSFLOOR002A"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t\tside
        \t\t{{
        \t\t\t"id" "2"
        \t\t\t"plane" "{bot_plane}"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t\tside
        \t\t{{
        \t\t\t"id" "3"
        \t\t\t"plane" "{west_plane}"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t\tside
        \t\t{{
        \t\t\t"id" "4"
        \t\t\t"plane" "{east_plane}"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t\tside
        \t\t{{
        \t\t\t"id" "5"
        \t\t\t"plane" "{north_plane}"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t\tside
        \t\t{{
        \t\t\t"id" "6"
        \t\t\t"plane" "{south_plane}"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}}
        \t}}
        }}
        entity
        {{
        \t"id" "10"
        \t"classname" "prop_static"
        \t"targetname" "rock_north"
        \t"origin" "-256 128 240"
        \t"angles" "0 30 0"
        \t"model" "models/props_wasteland/rockgranite02a.mdl"
        \t"solid" "6"
        \t"skin" "0"
        }}
        entity
        {{
        \t"id" "11"
        \t"classname" "prop_static"
        \t"targetname" "rock_south"
        \t"origin" "128 -128 260"
        \t"angles" "0 90 0"
        \t"model" "models/props_wasteland/rockgranite02a.mdl"
        \t"solid" "6"
        \t"skin" "0"
        }}
        entity
        {{
        \t"id" "12"
        \t"classname" "prop_static"
        \t"targetname" "crate_center"
        \t"origin" "0 0 180"
        \t"angles" "0 0 0"
        \t"model" "models/props_junk/wood_crate001a.mdl"
        \t"solid" "6"
        }}
        entity
        {{
        \t"id" "20"
        \t"classname" "emp_imp_commander"
        \t"origin" "-512 0 72"
        \t"angles" "0 0 0"
        }}
        entity
        {{
        \t"id" "30"
        \t"classname" "emp_info_params"
        \t"targetname" "match_rules"
        \t"origin" "0 0 320"
        \t"nfres" "400"
        \t"impres" "400"
        \t"AllowedTeams" "0"
        }}
        entity
        {{
        \t"id" "31"
        \t"classname" "env_fog_controller"
        \t"targetname" "map_fog"
        \t"origin" "64 0 320"
        \t"fogenable" "1"
        \t"fogstart" "1024"
        \t"fogend" "8192"
        \t"farz" "49152"
        \t"spawnflags" "0"
        }}
        entity
        {{
        \t"id" "32"
        \t"classname" "light_environment"
        \t"origin" "128 0 320"
        \t"pitch" "-45"
        \t"_light" "255 245 225 400"
        }}
        entity
        {{
        \t"id" "33"
        \t"classname" "logic_relay"
        \t"targetname" "round_start_relay"
        \t"origin" "192 0 320"
        }}
        """
    )
    path.write_text(vmf_text, encoding="utf-8")
    return path


def _write_synthetic_fgd_bundle(tmp_path: Path) -> Path:
    """Create base.fgd + broken halflife2.fgd + empires.fgd to verify resilient parsing."""
    (tmp_path / "base.fgd").write_text(
        textwrap.dedent(
            """\
            @BaseClass = Targetname
            [
                targetname(target_source) : "Name" : : "The name other entities refer to."
            ]

            @PointClass base(Targetname) = env_fog_controller : "Fog controller"
            [
                fogenable(choices) : "Fog Enable" : 1 =
                [
                    0 : "No"
                    1 : "Yes"
                ]
                farz(float) : "Far Z Clip Plane" : 49152 : "Clip plane distance."
                spawnflags(flags) =
                [
                    1 : "Master" : 0
                ]
            ]

            @PointClass = prop_static : "Static prop"
            [
                model(studio) : "World Model" : "" : "MDL path"
                solid(choices) : "Collisions" : 6 =
                [
                    0 : "Not Solid"
                    2 : "Bounding Box"
                    6 : "VPhysics"
                ]
                fademindist(float) : "Start Fade Dist" : -1
            ]
            """
        ),
        encoding="utf-8",
    )
    # Intentionally broken Valve include (mirrors real Empires halflife2.fgd quirk)
    (tmp_path / "halflife2.fgd").write_text("@PointClass broken(( = bad_ent []\n", encoding="utf-8")

    fgd_path = tmp_path / "empires.fgd"
    fgd_path.write_text(
        textwrap.dedent(
            """\
            @include "base.fgd"
            @include "halflife2.fgd"

            @PointClass base(Targetname, MissingWeaponBase) = emp_info_params : "Empires map rules"
            [
                AllowedTeams(choices) : "Allowed Teams" : 0 =
                [
                    0 : "NF vs BE"
                    1 : "NF Only"
                    2 : "BE Only"
                ]
                nfres(integer) : "NF Resources" : 400 : "Starting NF resources."
                spawnflags(flags) =
                [
                    1 : "Disable Vehicles" : 0
                    2 : "Classic Infantry" : 1
                ]
            ]
            """
        ),
        encoding="utf-8",
    )
    return fgd_path


# ---------------------------------------------------------------------- VMF 1a: FGD Metadata & KV Inspector


def test_fgd_resilient_parse_extracts_choices_defaults_and_spawnflags(tmp_path: Path) -> None:
    fgd_path = _write_synthetic_fgd_bundle(tmp_path)
    mapping = EmpiresEntityMapping.from_fgd(fgd_path)
    catalog = mapping.to_metadata_catalog()

    # Valid base.fgd entities survived even though halflife2.fgd had a syntax error
    fog = catalog.get("env_fog_controller")
    assert fog is not None
    assert fog.kv_by_name("targetname") is not None  # inherited from @BaseClass Targetname
    fogenable = fog.kv_by_name("fogenable")
    assert fogenable is not None
    assert fogenable.value_type == "choices"
    assert [(c.value, c.label) for c in fogenable.choices] == [("0", "No"), ("1", "Yes")]
    assert [(sf.bit, sf.label) for sf in fog.spawnflags] == [(1, "Master")]

    params = catalog.get("emp_info_params")
    assert params is not None
    assert params.kv_by_name("targetname") is not None
    teams = params.kv_by_name("AllowedTeams")
    assert teams is not None and len(teams.choices) == 3
    nfres = params.kv_by_name("nfres")
    assert nfres is not None and nfres.value_type == "integer" and nfres.default == "400"
    assert [(sf.bit, sf.label, sf.default_on) for sf in params.spawnflags] == [
        (1, "Disable Vehicles", False),
        (2, "Classic Infantry", True),
    ]

    prop = catalog.get("prop_static")
    assert prop is not None
    solid = prop.kv_by_name("solid")
    assert solid is not None and solid.default == "6"
    assert [c.value for c in solid.choices] == ["0", "2", "6"]


def test_single_kv_reset_preserves_other_kvs_and_move_override(tmp_path: Path) -> None:
    vmf_path = _write_rich_vmf(tmp_path / "reset_kv.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    backend.move_object("vmf:10", origin=(-200.0, 100.0, 64.0), angles=(12.0, 45.0, -8.0))
    backend.set_object_kv("vmf:10", {"fademaxdist": "3500", "disableshadows": "1"})

    obj = backend.objects.get("vmf:10")
    base_obj = backend.base_object_by_hammer_id(10)
    assert obj is not None and base_obj is not None
    rows_before = {r.key.lower(): r for r in build_entity_kv_rows(obj, base_obj=base_obj)}
    assert rows_before["fademaxdist"].is_overridden is True
    assert rows_before["disableshadows"].is_overridden is True
    assert rows_before["solid"].is_overridden is False

    # Reset ONLY fademaxdist -> disableshadows AND move/angles must remain intact
    updated = reset_object_kv(backend, "vmf:10", "fademaxdist")
    assert updated is not None
    kv_after = {k.lower(): v for k, v in updated.kv}
    assert "fademaxdist" not in kv_after
    assert kv_after["disableshadows"] == "1"
    assert updated.angles == (12.0, 45.0, -8.0)
    assert updated.origin == (-200.0, 100.0, 64.0)

    # Single Undo brings fademaxdist right back
    assert backend.undo() is True
    undone = backend.objects.get("vmf:10")
    assert undone is not None
    assert dict(undone.kv).get("fademaxdist") == "3500"


# ---------------------------------------------------------------------- VMF 1b: Outliner & Diff / Trash


def test_outliner_filters_logical_entities_and_diff_tracks_deleted_restore(tmp_path: Path) -> None:
    vmf_path = _write_rich_vmf(tmp_path / "outliner.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Logical / invisible entities are immediately queryable
    logical = query_vmf_entities(backend, VmfOutlinerFilter(role="logical"))
    logical_classes = {it.classname for it in logical}
    assert {"emp_info_params", "env_fog_controller", "light_environment", "logic_relay"} <= logical_classes

    # Multi-token search matches targetname + classname + hammer id
    found = query_vmf_entities(backend, VmfOutlinerFilter(search_text="fog #31"))
    assert [it.object_id for it in found] == ["vmf:31"]

    # Faction filter finds BE commander
    be_items = query_vmf_entities(backend, VmfOutlinerFilter(faction="BE"))
    assert [it.classname for it in be_items] == ["emp_imp_commander"]

    # Mutate scene: move #10, KV-edit #31, delete #12, add new entity
    backend.move_object("vmf:10", origin=(-220.0, 128.0, 64.0), angles=(5.0, 60.0, -3.0))
    backend.set_object_kv("vmf:31", {"spawnflags": "1"})
    assert backend.delete_object("vmf:12") is True
    added = backend.add_entity("env_cubemap", (32.0, 32.0, 128.0), ground_snap=False)

    # Layer filter finds only overrides vs added
    assert {it.object_id for it in query_vmf_entities(backend, VmfOutlinerFilter(layer="override"))} == {
        "vmf:10",
        "vmf:31",
    }
    assert {it.object_id for it in query_vmf_entities(backend, VmfOutlinerFilter(layer="added"))} == {
        added.object_id,
    }

    diff = compute_vmf_overlay_diff(backend)
    by_id = {d.object_id: d for d in diff}
    assert by_id["vmf:10"].diff_kind == "moved"
    assert by_id["vmf:31"].diff_kind == "kv_edited"
    assert by_id["vmf:12"].diff_kind == "deleted"
    assert by_id["vmf:12"].can_restore_base is True
    assert by_id[added.object_id].diff_kind == "added"

    # Restore deleted base entity #12 individually
    assert backend.objects.get("vmf:12") is None
    assert backend.restore_base_object(12) is True
    restored = backend.objects.get("vmf:12")
    assert restored is not None and restored.classname == "prop_static"
    assert "vmf:12" not in {d.object_id for d in compute_vmf_overlay_diff(backend)}


# ---------------------------------------------------------------------- VMF 1c: Multi-Select & 1-Undo Batch Ops


def test_matching_selection_box_select_and_atomic_batch_ops_with_1_undo(tmp_path: Path) -> None:
    vmf_path = _write_rich_vmf(tmp_path / "batch_sloped.vmf", tilted_floor=True)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Same model selects both rockgranite02a props (#10 and #11)
    same_mdl = select_matching_object_ids(backend, ("vmf:10",), by="model")
    assert same_mdl == ("vmf:10", "vmf:11")

    # Same classname selects all 3 prop_static entities (#10, #11, #12)
    same_cls = select_matching_object_ids(backend, ("vmf:10",), by="classname")
    assert same_cls == ("vmf:10", "vmf:11", "vmf:12")

    # 2D world box selects only entities in [-300..150, -150..150]
    box_hits = vmf_objects_in_world_box(backend, -300.0, -150.0, 150.0, 150.0, include_props=True)
    assert {"vmf:10", "vmf:11", "vmf:12"} <= set(box_hits)
    assert "vmf:20" not in box_hits  # commander at X=-512

    # 1) Atomic Duplicate (1 Undo removes ALL copies)
    dup_res = duplicate_objects(backend, ("vmf:10", "vmf:11"), offset_xy=(64.0, 0.0), ground_snap=True)
    assert dup_res.changed_count == 2
    assert len(dup_res.affected_ids) == 2
    for cid in dup_res.affected_ids:
        copied = backend.objects.get(cid)
        assert copied is not None and copied.origin_layer == "added"
        assert copied.model == "models/props_wasteland/rockgranite02a.mdl"
    assert backend.undo() is True
    assert all(backend.objects.get(cid) is None for cid in dup_res.affected_ids)

    # 2) Atomic Batch KV Edit (1 Undo reverts all 3 props)
    kv_res = set_kv_batch(
        backend,
        ("vmf:10", "vmf:11", "vmf:12"),
        {"fademindist": "2400", "fademaxdist": "4200", "disableshadows": "1"},
    )
    assert kv_res.changed_count == 3
    for oid in ("vmf:10", "vmf:11", "vmf:12"):
        kv = dict(backend.objects.get(oid).kv)
        assert kv["fademindist"] == "2400" and kv["fademaxdist"] == "4200" and kv["disableshadows"] == "1"
    assert backend.undo() is True
    assert "fademaxdist" not in dict(backend.objects.get("vmf:10").kv)
    assert "fademaxdist" not in dict(backend.objects.get("vmf:11").kv)

    # 3) Atomic Model Swap with foliage flags (1 Undo reverts all)
    swap_res = swap_model_batch(
        backend,
        ("vmf:10", "vmf:11"),
        "models/props_foliage/tree_pine04.mdl",
        skin=1,
        apply_foliage_flags=True,
    )
    assert swap_res.changed_count == 2
    for oid in ("vmf:10", "vmf:11"):
        o = backend.objects.get(oid)
        assert o is not None and o.model == "models/props_foliage/tree_pine04.mdl"
        kv = dict(o.kv)
        assert kv["skin"] == "1" and kv["disableselfshadowing"] == "1" and kv["ignorenormals"] == "1"
    assert backend.undo() is True
    assert backend.objects.get("vmf:10").model == "models/props_wasteland/rockgranite02a.mdl"

    # 4) Atomic Random Yaw (deterministic with seed, preserves Pitch & Roll)
    backend.move_object("vmf:10", angles=(11.0, 30.0, -7.0))
    ry_res = randomize_yaw_batch(backend, ("vmf:10", "vmf:11"), seed=1337)
    assert ry_res.changed_count == 2
    o10 = backend.objects.get("vmf:10")
    assert o10 is not None and o10.angles[0] == 11.0 and o10.angles[2] == -7.0
    assert o10.angles[1] != 30.0
    assert backend.undo() is True
    assert backend.objects.get("vmf:10").angles == (11.0, 30.0, -7.0)

    # 5) Atomic Snap-to-Ground on tilted brush floor
    snap_res = snap_to_ground_batch(backend, ("vmf:10", "vmf:11"))
    assert snap_res.changed_count == 2
    for oid in ("vmf:10", "vmf:11"):
        o = backend.objects.get(oid)
        hit = backend.surface.sample_ground(o.origin[0], o.origin[1], ref_z=o.origin[2])
        assert hit is not None
        assert abs(o.origin[2] - hit.z) < 0.25

    # 6) Atomic Align-to-Surface-Normal (verify Source Up vector matches tilted normal!)
    align_res = align_to_surface_normal_batch(backend, ("vmf:10", "vmf:11"))
    assert align_res.changed_count == 2
    for oid in ("vmf:10", "vmf:11"):
        o = backend.objects.get(oid)
        hit = backend.surface.sample_ground(o.origin[0], o.origin[1], ref_z=o.origin[2])
        assert hit is not None
        up = source_angles_up_vector(o.angles)
        dot = up[0] * hit.normal[0] + up[1] * hit.normal[1] + up[2] * hit.normal[2]
        assert dot > 0.999, f"Expected aligned Up {up} to match surface normal {hit.normal} (dot={dot})"
    assert backend.undo() is True

    # 7) Atomic Batch Delete (1 Undo restores all deleted entities)
    del_res = delete_objects(backend, ("vmf:10", "vmf:11"))
    assert del_res.changed_count == 2
    assert backend.objects.get("vmf:10") is None and backend.objects.get("vmf:11") is None
    assert backend.undo() is True
    assert backend.objects.get("vmf:10") is not None and backend.objects.get("vmf:11") is not None


@pytest.mark.parametrize("yaw_deg", [0.0, 37.5, 90.0, 145.0, 225.0, 315.0])
@pytest.mark.parametrize("normal", [(0.0, 0.0, 1.0), (0.35, 0.0, 0.9367), (-0.25, 0.4, 0.8818), (0.2, -0.5, 0.8426)])
def test_align_angles_to_normal_reconstructs_exact_source_up(
    yaw_deg: float, normal: tuple[float, float, float]
) -> None:
    angles = align_angles_to_normal(yaw_deg, normal)
    up = source_angles_up_vector(angles)
    nlen = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
    nx, ny, nz = normal[0] / nlen, normal[1] / nlen, normal[2] / nlen
    dot = up[0] * nx + up[1] * ny + up[2] * nz
    assert dot > 0.9999


# ---------------------------------------------------------------------- End-to-End GUI & Deterministic Export


def test_gui_outliner_fgd_kv_spawnflags_ctrl_d_and_deterministic_export(tmp_path: Path) -> None:
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController, new_project_state

    app = QApplication.instance() or QApplication([])
    fgd_path = _write_synthetic_fgd_bundle(tmp_path)
    vmf_path = _write_rich_vmf(tmp_path / "gui_vmf1.vmf")
    orig_bytes = vmf_path.read_bytes()

    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    try:
        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        win.wait_for_pending_io()
        assert win.session.is_vmf_overlay_mode is True

        # Inject synthetic FGD catalog onto scene controller & inspector (zero disk I/O in test)
        cat = EmpiresEntityMapping.from_fgd(fgd_path).to_metadata_catalog()
        win.scene_controller._entity_catalog = cat
        win._vmf_presenter.sync_views(refresh_panel=True)

        panel = win.vmf_inspector_panel

        # 1) Search Outliner for logical env_fog_controller and toggle Master spawnflag bit 1
        panel.outliner_panel.search_edit.setText("env_fog")
        items = panel.outliner_panel.visible_outliner_items()
        assert [it.object_id for it in items] == ["vmf:31"]

        win._vmf_presenter.on_objects_selected(("vmf:31",))
        assert panel.kv_editor.spawnflags_box.isHidden() is False
        assert len(panel.kv_editor._spawnflag_checks) == 1
        bit, cb = panel.kv_editor._spawnflag_checks[0]
        assert bit == 1 and cb.isChecked() is False
        cb.setChecked(True)
        fog_obj = win.scene_controller.vmf_backend.objects.get("vmf:31")
        assert fog_obj is not None and parse_spawnflags_int(dict(fog_obj.kv)) == 1
        assert toggle_spawnflag_bit(1, 1, False) == 0

        # 2) Select prop #10, set full Pitch / Yaw / Roll, verify FGD choices combo for 'solid'
        panel.outliner_panel.search_edit.clear()
        win._vmf_presenter.on_object_selected("vmf:10")
        panel.spin_pitch.setValue(14.5)
        panel.spin_yaw.setValue(125.0)
        panel.spin_roll.setValue(-9.5)
        panel.apply_tf_btn.click()
        p10 = win.scene_controller.vmf_backend.objects.get("vmf:10")
        assert p10 is not None and p10.angles == (14.5, 125.0, -9.5)

        panel.kv_key_combo.setCurrentText("solid")
        assert panel.kv_editor.kv_val_stack.currentIndex() == 1  # FGD choices combo active
        panel.kv_editor.kv_choices_combo.setCurrentIndex(0)      # "0 — Not Solid"
        panel.kv_apply_btn.click()
        assert dict(win.scene_controller.vmf_backend.objects.get("vmf:10").kv)["solid"] == "0"

        # Single-KV reset via KV editor resets an overridden KV without losing Pitch/Yaw/Roll
        panel.kv_key_combo.setCurrentText("fademaxdist")
        panel.kv_val_edit.setText("2800")
        panel.kv_apply_btn.click()
        assert dict(win.scene_controller.vmf_backend.objects.get("vmf:10").kv)["fademaxdist"] == "2800"
        panel.kv_editor.kv_reset_btn.click()
        assert "fademaxdist" not in dict(win.scene_controller.vmf_backend.objects.get("vmf:10").kv)
        assert win.scene_controller.vmf_backend.objects.get("vmf:10").angles == (14.5, 125.0, -9.5)

        # Outliner double-click focuses 2D camera cleanly
        panel.outliner_panel.focus_object_requested.emit("vmf:11")
        assert win.scene_controller.selected_object_id == "vmf:11"

        # 2D Shift-click toggle adds #10 to #11 in multi-select
        win.map_editor.vmf_object_toggled.emit("vmf:10")
        assert set(win.scene_controller.selected_object_ids) == {"vmf:10", "vmf:11"}

        # 3) Multi-select Same Model -> #10 and #11, trigger Ctrl+D duplicate action
        win._vmf_presenter.on_object_selected("vmf:10")
        win._vmf_presenter.on_select_matching("model")
        assert set(win.scene_controller.selected_object_ids) == {"vmf:10", "vmf:11"}
        assert set(win.map_editor._vmf_selected_object_ids) == {"vmf:10", "vmf:11"}

        win._actions["duplicate"].trigger()
        dup_ids = win.scene_controller.selected_object_ids
        assert len(dup_ids) == 2
        assert all(did.startswith("add_") for did in dup_ids)

        # Batch KV edit on the 2 duplicates via Batch Edit bar
        panel.batch_edit_bar.batch_kv_key.setCurrentText("fademaxdist")
        panel.batch_edit_bar.batch_kv_val.setText("3000")
        panel.batch_edit_bar.batch_kv_apply_btn.click()
        for did in dup_ids:
            assert dict(win.scene_controller.vmf_backend.objects.get(did).kv)["fademaxdist"] == "3000"

        # 4) Delete #12 and restore it via Diff & Trash tab
        win._vmf_presenter.on_object_delete("vmf:12")
        assert win.scene_controller.vmf_backend.objects.get("vmf:12") is None
        panel.outliner_panel.diff_filter_combo.setCurrentIndex(1)  # Deleted (Trash)
        trash_entries = panel.outliner_panel.visible_diff_entries()
        assert [e.hammer_id for e in trash_entries] == [12]
        panel.outliner_panel.diff_list.setCurrentRow(0)
        panel.outliner_panel.diff_restore_btn.click()
        assert win.scene_controller.vmf_backend.objects.get("vmf:12") is not None

        # 5) Deterministic non-destructive export (byte-identical across two exports; original untouched)
        be = win.scene_controller.vmf_backend
        out_a = tmp_path / "export_a.vmf"
        out_b = tmp_path / "export_b.vmf"
        export_vmf_with_overlay(vmf_path, be.overlay, procedural_objects=be.evaluated_procedural_objects(), output_vmf_path=out_a)
        export_vmf_with_overlay(vmf_path, be.overlay, procedural_objects=be.evaluated_procedural_objects(), output_vmf_path=out_b)
        assert out_a.read_bytes() == out_b.read_bytes()
        assert vmf_path.read_bytes() == orig_bytes

        # Verify exported VMF carries Pitch/Yaw/Roll, spawnflags, solid override, and duplicates
        exported_vmf = parse_vmf_file(out_a)
        by_hid = {int(e.id): e for e in exported_vmf.entities if str(e.id).isdigit()}
        assert by_hid[10]["angles"] == "14.5 125 -9.5"
        assert by_hid[10]["solid"] == "0"
        assert by_hid[31]["spawnflags"] == "1"
        faded_dups = [e for e in exported_vmf.entities if e.get("fademaxdist") == "3000"]
        assert len(faded_dups) == 2
    finally:
        win.close()
        app.processEvents()
