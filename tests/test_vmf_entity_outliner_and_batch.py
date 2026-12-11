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

        # 2) Select prop #10, set full Pitch / Yaw / Roll (zero-Apply live preview + coalesced 1-Undo commit)
        panel.outliner_panel.search_edit.clear()
        win._vmf_presenter.on_object_selected("vmf:10")
        undo_before_tf = win.scene_controller.vmf_backend.history.undo_depth
        panel.kv_editor.spin_pitch.setValue(14.5)
        panel.kv_editor.spin_yaw.setValue(125.0)
        panel.kv_editor.spin_roll.setValue(-9.5)
        # Live preview already updates backend before editingFinished
        p10_live = win.scene_controller.vmf_backend.objects.get("vmf:10")
        assert p10_live is not None and p10_live.angles == (14.5, 125.0, -9.5)
        panel.kv_editor.spin_roll.editingFinished.emit()
        assert win.scene_controller.vmf_backend.history.undo_depth == undo_before_tf + 1
        p10 = win.scene_controller.vmf_backend.objects.get("vmf:10")
        assert p10 is not None and p10.angles == (14.5, 125.0, -9.5)

        panel.kv_editor.kv_key_combo.setCurrentText("solid")
        assert panel.kv_editor.kv_val_stack.currentIndex() == 1  # FGD choices combo active
        panel.kv_editor.kv_choices_combo.setCurrentIndex(0)      # "0 — Not Solid" auto-commits live
        assert dict(win.scene_controller.vmf_backend.objects.get("vmf:10").kv)["solid"] == "0"

        # Single-KV reset via KV editor resets an overridden KV without losing Pitch/Yaw/Roll
        panel.kv_editor.kv_key_combo.setCurrentText("fademaxdist")
        panel.kv_editor.kv_val_edit.setText("2800")
        panel.kv_editor.kv_val_edit.editingFinished.emit()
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


def test_empires_match_setup_has_no_unlaid_out_floating_combos(tmp_path: Path) -> None:
    """Every QComboBox inside VmfEmpiresPanel.params_widget must live in a layout and never overlap status text."""

    from PySide6.QtWidgets import QComboBox, QLayout

    from core.scene import read_vmf_empires_map_setup
    from ui.vmf_inspector_panel import VmfInspectorPanel

    app = QApplication.instance() or QApplication([])
    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    panel = VmfInspectorPanel()
    try:
        panel.set_scene(backend, None)
        panel.empires_panel.set_map_setup(read_vmf_empires_map_setup(backend))
        panel.resize(400, 960)
        panel.show()
        app.processEvents()

        params_box = panel.empires_panel.params_widget

        def _layout_widgets(lay: QLayout) -> set[int]:
            found: set[int] = set()
            for i in range(lay.count()):
                it = lay.itemAt(i)
                if it is None:
                    continue
                if it.widget() is not None:
                    found.add(id(it.widget()))
                elif it.layout() is not None:
                    found.update(_layout_widgets(it.layout()))
            return found

        laid_out = _layout_widgets(params_box.layout())
        status_rect = panel.empires_panel.params_status_label.geometry()
        for combo in params_box.findChildren(QComboBox):
            assert id(combo) in laid_out, f"Orphan unlaid-out QComboBox in params_widget: {combo}"
            assert not combo.geometry().intersects(status_rect), (
                f"Combo {combo.currentText()!r} overlaps params_status_label: "
                f"{combo.geometry()} vs {status_rect}"
            )
    finally:
        panel.close()
        app.processEvents()


def test_kv_table_state_column_never_overlaps_override_button_and_added_text(tmp_path: Path) -> None:
    """Switching between Added and Overridden entities must never leave stale item text behind Ovr buttons."""

    from ui.vmf_inspector_panel import VmfInspectorPanel

    app = QApplication.instance() or QApplication([])
    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    added_prop = backend.add_entity("prop_static", (128.0, 128.0, 64.0), model="models/props/rock01.mdl")
    backend.set_object_kv("vmf:10", {"disableselfshadowing": "1", "ignorenormals": "1"})
    base_overridden = backend.objects.get("vmf:10")
    assert base_overridden is not None

    panel = VmfInspectorPanel()
    try:
        panel.set_scene(backend, None)
        table = panel.kv_editor.kv_table

        def _assert_clean_state_column() -> None:
            for r in range(table.rowCount()):
                w = table.cellWidget(r, 2)
                it = table.item(r, 2)
                txt = it.text() if it is not None else ""
                if w is not None:
                    assert txt == "", f"Row {r} has both cellWidget and non-empty item text {txt!r}"
                    assert w.objectName() == "kvResetCellButton"
                else:
                    assert txt != "", f"Row {r} has neither cellWidget nor state text"

        # Transition 1: Added -> Overridden Base (reproduces the stale 'Added' behind 'Ovr ↺' bug)
        panel.set_selected_objects(added_prop, (added_prop,))
        _assert_clean_state_column()
        assert all(table.cellWidget(r, 2) is None for r in range(table.rowCount()))

        panel.set_selected_objects(base_overridden, (base_overridden,))
        _assert_clean_state_column()
        assert any(table.cellWidget(r, 2) is not None for r in range(table.rowCount()))

        # Transition 2: Overridden Base -> Added (must remove previous cellWidgets cleanly)
        panel.set_selected_objects(added_prop, (added_prop,))
        _assert_clean_state_column()
        assert all(table.cellWidget(r, 2) is None for r in range(table.rowCount()))
    finally:
        panel.close()
        app.processEvents()


def test_single_selected_vmf_prop_exposes_model_swap_and_select_all_same(tmp_path: Path) -> None:
    """Selecting 1 VMF prop surfaces Swap Model (3D) + Select All Same (N) right inside the Inspector."""

    from ui.vmf_inspector_panel import VmfInspectorPanel

    app = QApplication.instance() or QApplication([])
    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    prop10 = backend.objects.get("vmf:10")
    prop12 = backend.objects.get("vmf:12")
    non_model = next(o for o in backend.objects.active_objects() if not o.model and not o.classname.startswith("prop_"))
    assert prop10 is not None and prop12 is not None

    panel = VmfInspectorPanel()
    try:
        panel.set_scene(backend, None)
        panel.resize(400, 960)
        panel.show()
        app.processEvents()

        browse_hits: list[bool] = []
        same_hits: list[bool] = []
        panel.browse_swap_model_requested.connect(lambda: browse_hits.append(True))
        panel.select_same_model_requested.connect(lambda: same_hits.append(True))

        # 1) Single prop with 2 matching instances (#10 and #11)
        panel.set_selected_objects(prop10, (prop10,))
        app.processEvents()
        assert panel.scene_tab.context_stack.currentIndex() == 1
        assert panel.single_model_bar.isVisible() is True
        assert panel.single_model_bar.swap_model_btn.isEnabled() is True
        assert panel.single_model_bar.select_same_model_btn.isEnabled() is True
        assert "(2)" in panel.single_model_bar.select_same_model_btn.text()

        panel.single_model_bar.swap_model_btn.click()
        panel.single_model_bar.select_same_model_btn.click()
        assert len(browse_hits) == 1
        assert len(same_hits) == 1

        # 2) Unique prop model (#12) -> swap enabled, select-same disabled cleanly
        panel.set_selected_objects(prop12, (prop12,))
        app.processEvents()
        assert panel.single_model_bar.isVisible() is True
        assert panel.single_model_bar.swap_model_btn.isEnabled() is True
        assert panel.single_model_bar.select_same_model_btn.isEnabled() is False

        # 3) Non-model entity -> single_model_bar hidden cleanly
        panel.set_selected_objects(non_model, (non_model,))
        app.processEvents()
        assert panel.single_model_bar.isVisible() is False

        # 4) Brush model (*N) -> single_model_bar hidden (only real .mdl / prop_* get model swap)
        from core.scene import SceneObject

        brush_trig = SceneObject(
            object_id="vmf:999",
            kind="entity",
            classname="trigger_multiple",
            origin=(0.0, 0.0, 64.0),
            bounds_min=(-64.0, -64.0, 0.0),
            bounds_max=(64.0, 64.0, 128.0),
            model="*5",
        )
        panel.set_selected_objects(brush_trig, (brush_trig,))
        app.processEvents()
        assert panel.single_model_bar.isVisible() is False
    finally:
        panel.model_preview_3d.cleanup()
        panel.close()
        app.processEvents()


def test_batch_edit_context_stack_collapses_height_and_buttons_never_clip(tmp_path: Path) -> None:
    """Switching Single -> Multi must collapse context_stack height (zero empty void) with unclipped buttons."""

    from PySide6.QtWidgets import QScrollArea

    from ui.collapsible_drawer import ActivePageStack
    from ui.vmf_inspector_panel import VmfInspectorPanel

    app = QApplication.instance() or QApplication([])
    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    prop10 = backend.objects.get("vmf:10")
    prop11 = backend.objects.get("vmf:11")
    assert prop10 is not None and prop11 is not None

    panel = VmfInspectorPanel()
    slot = ActivePageStack()
    slot.addWidget(panel.scene_tab)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(slot)
    try:
        panel.set_scene(backend, None)
        scroll.resize(392, 820)
        scroll.show()
        app.processEvents()

        panel.set_selected_objects(prop10, (prop10,))
        app.processEvents()
        single_h = panel.scene_tab.context_stack.height()

        panel.set_selected_objects(prop10, (prop10, prop11))
        app.processEvents()
        multi_h = panel.scene_tab.context_stack.height()

        assert single_h > 360
        assert multi_h < 320, f"Hidden single page inflated multi context_stack height to {multi_h}px"
        assert panel.batch_edit_bar.dup_btn.width() >= panel.batch_edit_bar.dup_btn.minimumSizeHint().width()
        assert panel.batch_edit_bar.delete_btn.width() >= panel.batch_edit_bar.delete_btn.minimumSizeHint().width()
    finally:
        panel.model_preview_3d.cleanup()
        scroll.close()
        panel.close()
        app.processEvents()


def test_inspector_3d_preview_renders_mdl_brush_light_and_hides_on_empty(tmp_path: Path) -> None:
    """InspectorModelPreview3DWidget renders live 3D previews for MDL, brush, light & multi-select, and hides when empty."""

    import numpy as np

    from core.scene import SceneObject
    from source.mdl_read import ModelMaterial, ModelSubmesh, ParsedModel
    from ui.vmf_inspector_panel import VmfInspectorPanel
    from ui.vpk_asset_worker import build_inspector_preview_mesh

    app = QApplication.instance() or QApplication([])
    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    prop10 = backend.objects.get("vmf:10")
    prop11 = backend.objects.get("vmf:11")
    assert prop10 is not None and prop11 is not None

    # Synthetic textured ParsedModel to verify UV-sampled VTF extraction & tri_no_cull without requiring VPKs.
    tex = np.zeros((4, 4, 4), dtype=np.uint8)
    tex[:, :, 0] = 60
    tex[:, :, 1] = 180
    tex[:, :, 2] = 90
    tex[:, :, 3] = 255
    verts = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25],
            [64.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.75, 0.25],
            [32.0, 64.0, 96.0, 0.0, 0.0, 1.0, 0.50, 0.75],
        ],
        dtype=np.float32,
    )
    parsed = ParsedModel(
        model_path="models/test/tree_demo.mdl",
        submeshes=(
            ModelSubmesh(
                vertices=verts,
                indices=np.array([0, 1, 2], dtype=np.uint32),
                material_name="test/foliage",
                material=ModelMaterial(name="test/foliage", rgba=tex, alpha_test=True),
            ),
        ),
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(64.0, 64.0, 96.0),
    )
    built = build_inspector_preview_mesh(parsed, skin=0)
    assert built is not None
    assert built.total_tris == 1
    assert len(built.submeshes) == 1
    assert built.tri_no_cull is not None and bool(built.tri_no_cull[0]) is True
    assert built.tri_rgb[0, 1] > 0.65

    # Verify per-pixel textured Z-buffer rasterizer renders real VTF pixels over transparent background
    from ui.inspector_preview_raster import rasterize_textured_preview_zbuffer

    zimg = rasterize_textured_preview_zbuffer(built, width=160, height=120, yaw=0.68, pitch=0.34, zoom=1.0)
    assert not zimg.isNull() and zimg.width() == 160 and zimg.height() == 120
    # Corner (0, 0) must stay transparent so the antialiased studio backdrop shows through
    assert zimg.pixelColor(0, 0).alpha() == 0
    # At least one covered pixel must carry opaque VTF green dominance
    opaque_green = sum(
        1
        for y in range(20, 100, 2)
        for x in range(30, 130, 2)
        if zimg.pixelColor(x, y).alpha() == 255 and zimg.pixelColor(x, y).green() > zimg.pixelColor(x, y).red()
    )
    assert opaque_green > 20

    panel = VmfInspectorPanel()
    try:
        panel.set_scene(backend, None)
        panel.resize(400, 900)
        panel.show()
        app.processEvents()

        prev = panel.model_preview_3d
        # Default OFF: stays hidden even when a prop is selected until the user toggles 3D ON
        assert panel.is_3d_preview_enabled is False
        assert panel.scene_tab.preview_3d_toggle_btn.isChecked() is False
        assert prev.isVisible() is False

        panel.set_selected_objects(prop10, (prop10,))
        app.processEvents()
        assert prev.isVisible() is False

        # Toggle 3D preview ON -> immediately displays the selected prop preview
        panel.scene_tab.preview_3d_toggle_btn.click()
        app.processEvents()
        assert panel.is_3d_preview_enabled is True
        assert prev.isVisible() is True
        prev.set_preview_mesh_direct(built, title="tree_demo.mdl")
        img_mdl = prev.grab()
        assert not img_mdl.isNull() and img_mdl.height() == 184

        prev.spin_toggle_btn.click()
        assert prev._spinning is False
        prev.spin_toggle_btn.click()
        assert prev._spinning is True

        # 2) Multi-select shared model -> shows ×2 count badge
        panel.set_selected_objects(prop10, (prop10, prop11))
        app.processEvents()
        assert prev.isVisible() is True
        assert prev._count_badge == "×2"

        # 3) Light entity -> directional sun orb & ray
        light_ent = SceneObject(
            object_id="vmf:777",
            kind="entity",
            classname="light_environment",
            origin=(0.0, 0.0, 256.0),
            angles=(0.0, 120.0, 0.0),
            kv=(("_light", "255 210 140 400"), ("pitch", "-40")),
        )
        panel.set_selected_objects(light_ent, (light_ent,))
        app.processEvents()
        assert prev.isVisible() is True
        assert prev._mesh is not None and prev._mesh.total_tris > 100
        assert "RGB (255, 210, 140)" in prev._subtitle_hint
        assert not prev.grab().isNull()

        # 4) Brush trigger -> shaded 3D volume with true dimensions
        trig = SceneObject(
            object_id="vmf:778",
            kind="entity",
            classname="trigger_multiple",
            origin=(0.0, 0.0, 80.0),
            bounds_min=(-128.0, -64.0, 0.0),
            bounds_max=(128.0, 64.0, 160.0),
            model="*5",
        )
        panel.set_selected_objects(trig, (trig,))
        app.processEvents()
        assert prev.isVisible() is True
        assert "256 × 128 × 160 HU" in prev._size_badge
        assert not prev.grab().isNull()

        # 5) Toggle 3D preview back OFF -> immediately collapses even with active selection
        panel.scene_tab.preview_3d_toggle_btn.click()
        app.processEvents()
        assert panel.is_3d_preview_enabled is False
        assert prev.isVisible() is False

        # 6) Empty selection while ON -> cleanly collapsed
        panel.set_3d_preview_enabled(True, persist=False)
        panel.set_selected_objects(None, ())
        app.processEvents()
        assert prev.isVisible() is False
    finally:
        panel.model_preview_3d.cleanup()
        panel.close()
        app.processEvents()


def test_vmf_colored_layers_blend_and_mprefab_placement_with_prior_selection(tmp_path: Path) -> None:
    """Translucent tool_overlay in VMF mode must blend without NameError, and placing a Blender .mprefab must ignore stale VMF selection gizmos."""

    from types import SimpleNamespace

    from PySide6.QtCore import QPointF

    from ui.gl_scene_3d import GL_BLEND, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA
    from ui.mprefab_viewport_bridge import MprefabPlacementState, MprefabViewportBridge3D
    from ui.tools import EditorTool
    from ui.transform_gizmo_3d import TransformGizmo3DController
    from ui.viewport_3d_vmf_mesh import draw_colored_layers_3d
    from ui.vmf_sculpt_tools_3d import handle_vmf_canvas_press_3d

    # 1) Verify draw_colored_layers_3d enables/disables GL_BLEND cleanly on translucent tool_overlay
    gl_calls: list[tuple[str, tuple[object, ...]]] = []

    class _FakeGL:
        def glUniformMatrix4fv(self, *_a): pass
        def glUniform3f(self, *_a): pass
        def glUniform1f(self, *_a): pass
        def glUniform1i(self, *_a): pass
        def glEnable(self, cap): gl_calls.append(("enable", (cap,)))
        def glDisable(self, cap): gl_calls.append(("disable", (cap,)))
        def glBlendFunc(self, s, d): gl_calls.append(("blendfunc", (s, d)))
        def glDepthMask(self, flag): gl_calls.append(("depthmask", (flag,)))
        def glDrawArrays(self, mode, first, count): gl_calls.append(("draw", (mode, first, count)))

    class _FakeProg:
        def bind(self): return True
        def release(self): pass
        def uniformLocation(self, name): return 1
        def attributeLocation(self, name): return 0
        def setUniformValue(self, *_a): pass
        def enableAttributeArray(self, *_a): pass
        def disableAttributeArray(self, *_a): pass
        def setAttributeBuffer(self, *_a): pass

    class _FakeVbo:
        def bind(self): return True
        def release(self): pass

    backend = load_vmf_scene(_write_rich_vmf(tmp_path / "rich.vmf"))
    fake_canvas = SimpleNamespace(
        _scene_backend=backend,
        _color_prog=_FakeProg(),
        _layer_vbos={"tool_overlay": (_FakeVbo(), 12)},
        _accent_lights=SimpleNamespace(upload_uniforms=lambda *_a, **_k: None, clear_uniforms=lambda *_a, **_k: None),
        _shadow_map=SimpleNamespace(available=False),
        _collision_ghost_3d=None,
        _playtest_active=False,
        in_game_mode=False,
        show_props=True,
        show_markers=True,
        show_fog=True,
        z_scale=1.0,
        cutaway_enabled=False,
        cutaway_max_z_hu=0.0,
    )
    vec = SimpleNamespace(x=lambda: 0.0, y=lambda: 0.0, z=lambda: 1.0)
    draw_colored_layers_3d(
        fake_canvas,
        _FakeGL(),
        q_mvp=object(),
        sun_vec=vec,
        eye_vec=vec,
        fog_vec=vec,
        dyn_fog_start=1000.0,
        dyn_fog_end=10000.0,
        shadows_on=False,
        q_light_mvp=object(),
        shadow_texel=0.0,
        used_textured_horizon=True,
        used_real_props=True,
        used_real_vehicle=False,
    )
    assert ("enable", (GL_BLEND,)) in gl_calls
    assert ("blendfunc", (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)) in gl_calls
    assert ("depthmask", (False,)) in gl_calls
    assert ("depthmask", (True,)) in gl_calls
    assert ("disable", (GL_BLEND,)) in gl_calls

    # 2) Verify stale VMF entity selection gizmo is suppressed while placing a Blender .mprefab
    mp_bridge = MprefabViewportBridge3D()
    mp_bridge.placement = MprefabPlacementState(active_asset_id="nf_wall_large_01", yaw_degrees=90.0, z_offset_hu=8.0)

    gizmo = TransformGizmo3DController()
    placed_emits: list[tuple[object, ...]] = []
    gizmo_drag_attempted: list[bool] = []

    class _TrapGizmo:
        def try_begin_drag(self, *_a, **_k):
            gizmo_drag_attempted.append(True)
            return True

    press_canvas = SimpleNamespace(
        _scene_backend=backend,
        _edit_tool=EditorTool.PROP,
        _selected_scene_object_ids=("vmf:10",),
        _mprefab_3d=mp_bridge,
        _transform_gizmo_3d=_TrapGizmo(),
        _vmf_face_pick_active=False,
        _vmf_io_pick_active=False,
        _pick_vmf_surface=lambda _pos: (128.0, 256.0, 64.0),
        vmf_mprefab_place_requested=SimpleNamespace(emit=lambda *a: placed_emits.append(a)),
        vmf_place_requested=SimpleNamespace(emit=lambda *a: None),
        parentWidget=lambda: None,
    )
    assert gizmo._resolve_full_target(press_canvas) is None
    fake_event = SimpleNamespace(position=lambda: QPointF(100.0, 100.0))
    handle_vmf_canvas_press_3d(press_canvas, fake_event, Qt.KeyboardModifier.NoModifier, object)
    assert not gizmo_drag_attempted, "Stale VMF entity gizmo must never hijack .mprefab placement clicks"
    assert placed_emits == [("nf_wall_large_01", 128.0, 256.0, 64.0, 90.0, 8.0)]
