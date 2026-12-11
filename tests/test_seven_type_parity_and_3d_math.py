"""Comprehensive Wave 3 regression suite: 7-type VMF parity, Single Selection Truth, Symmetry & 3D/Source Math.

Covers:
1. Canonical ``PICKABLE_VMF_ENTITY_KINDS`` (``cap_point``, ``overview``, ``light``, ``instance``) and
   3D single-click picking across all 7 ``VmfSelectionRef`` kinds.
2. 3D Transform Gizmo parity across all 7 kinds: allowed handles (hiding rotation rings on
   ``block_volume``, ``overlay_route``, ``procedural_zone``), real surface/apex Z descriptors,
   ``VmfBlockVolume`` Z-move/paste, and atomic 1-Undo multi-selection move.
3. Quick-Hide (``H`` / ``Shift+H`` / ``Alt+H``) for all 7 kinds across 2D/3D pick, marquee, and visibility,
   including non-entity ``H`` priority over background brushes.
4. Z-Cutaway shader uniforms (``uCutawayEnabled`` / ``uCutawayZ``) & 2D/3D pick/marquee passthrough.
5. 2D/3D ``Alt+Click`` quick-erase including ``.mprefab`` in ``PROP`` tool, routes, procedural zones,
   and exact concave polygon ``contains_xy`` hit-testing.
6. Unified 7-type Pure-Core Symmetry Engine (``vmf_symmetry.py``): ``swap_faction=True/False``,
   existing-scene & on-axis deduplication, 7-type Sym-Delete, and commander single-faction guard.
7. 3D & Source Engine Math:
   - World-axis gizmo rotation rings at ``Yaw=90°`` & ``Yaw=180°`` + gimbal lock at ``±90°``,
   - Full 3D orientation mirroring (``mirror_angles_3d``) + involution,
   - VRAD-exact ``light_spot`` / ``light_environment`` ``pitch="0"`` fallback (``angles="45 90 0"``)
     and atomic ``pitch`` synchronization on ceiling/wall Normal-Snap,
   - Unified-Open ``VMF A -> VMF B`` zero-orphan state, sidecar ``VmfMirrorAxis`` persistence outside
     ``OverlayHistory``, and Undo/Redo + Smart-Rebase selection/Quick-Hide reconciliation,
   - Unified displacement normal normalization in the 5-ray interior test (overhangs & inverted windings).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from core.mprefab import MprefabDefinition, MprefabVisBlocker
from core.project_state import ProjectState
from core.scene.bvh import TriangleMeshData
from core.scene.bvh_composite import CompositeBVH
from core.scene.overlay import (
    AddedEntity,
    ProceduralZone,
    VmfBlockVolume,
    VmfOverlayDocument,
    VmfOverlayRoute,
)
from core.scene.overlay_history import default_sidecar_path, load_overlay_sidecar, save_overlay_sidecar
from core.scene.transform_gizmo import (
    ROTATE_RING_HANDLES,
    align_entity_to_surface_normal,
    begin_gizmo_drag,
    compute_gizmo_ring_delta_deg,
    evaluate_gizmo_drag,
    rotate_source_angles_world_axis,
)
from core.scene.vmf_balance_audit import VmfMirrorAxis
from core.scene.vmf_collision_ghost import (
    evaluate_playtest_spawn_hull,
    evaluate_vmf_entity_placement_hull,
)
from core.scene.vmf_entity_pick_index import get_entity_pick_index_3d
from core.scene.vmf_lights import parse_vmf_light_entity, resolve_source_light_direction
from core.scene.vmf_math import kv_ci, source_angles_to_matrix
from core.scene.vmf_mprefab import (
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    place_vmf_mprefab_in_overlay,
    upsert_vmf_mprefab,
)
from core.scene.vmf_object_adapters import (
    apply_vmf_gizmo_transform_in_overlay,
    describe_vmf_object,
    is_vmf_ref_visible,
    project_vmf_refs_in_screen_rect_3d,
    resolve_vmf_gizmo_target,
    resolve_vmf_refs_in_world_box_2d,
)
from core.scene.vmf_selection import (
    PICKABLE_VMF_ENTITY_KINDS,
    VmfSelectionRef,
    copy_vmf_selection_to_clipboard,
    describe_vmf_selection_ref,
    hit_test_vmf_non_entity_2d,
    hit_test_vmf_non_entity_3d,
    move_vmf_selection_ref,
    paste_vmf_clipboard_at,
    project_vmf_objects_in_screen_rect_3d,
)
from core.scene.vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    extract_vmf_instances,
    extract_vmf_structures,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from core.scene.vmf_symmetry import (
    append_mirrored_commander_to_doc,
    expand_vmf_refs_with_mirror_partners,
    mirror_angles_3d,
    mirror_selection_in_overlay,
)
from source.vmf_scene import load_vmf_scene
from ui.project_controller import ProjectController
from ui.main_window import MainWindow
from ui.tools import EditorTool
from ui.vmf_picking_3d import pick_vmf_non_entity_3d
from ui.vmf_viewport_3d_controller import handle_canvas_alt_quick_erase_3d
from ui.vmf_selection_2d import resolve_vmf_marquee_selection
from ui.vmf_structures_overlay_3d import _FRAG_SRC as _STRUCT_FRAG_SRC

ALL_SEVEN_KINDS: tuple[str, ...] = (
    "entity",
    "block_volume",
    "overlay_route",
    "procedural_zone",
    "structure",
    "instance",
    "mprefab",
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_box_brush_text(
    solid_id: int,
    first_side_id: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    mat: str = "concrete/concretefloor001a",
) -> str:
    s = first_side_id
    return (
        f'\tsolid\n\t{{\n\t\t"id" "{solid_id}"\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s}"\n'
        f'\t\t\t"plane" "({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s + 1}"\n'
        f'\t\t\t"plane" "({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s + 2}"\n'
        f'\t\t\t"plane" "({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[0 1 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s + 3}"\n'
        f'\t\t\t"plane" "({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[0 1 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s + 4}"\n'
        f'\t\t\t"plane" "({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{s + 5}"\n'
        f'\t\t\t"plane" "({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})"\n'
        f'\t\t\t"material" "{mat}"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 0 -1 0] 0.25"\n\t\t}}\n'
        f"\t}}\n"
    )


def _write_parity_arena_vmf(path: Path, *, floor_z: float = 128.0, extra_id_offset: int = 0) -> Path:
    """Write a clean VMF arena with floor at *floor_z* and all pickable entity kinds."""
    off = int(extra_id_offset)
    floor_brush = _write_box_brush_text(2, 10, -2048.0, -2048.0, floor_z - 64.0, 2048.0, 2048.0, floor_z)
    text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"mapversion" "1"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky_day01_01"\n'
        f"{floor_brush}"
        "}\n"
        f'entity\n{{\n\t"id" "{100 + off}"\n\t"classname" "emp_info_player_imp"\n'
        f'\t"origin" "-512 -256 {floor_z + 8.0}"\n\t"angles" "0 45 0"\n}}\n'
        f'entity\n{{\n\t"id" "{101 + off}"\n\t"classname" "emp_cap_point"\n'
        f'\t"origin" "0 -512 {floor_z + 16.0}"\n\t"angles" "0 0 0"\n}}\n'
        f'entity\n{{\n\t"id" "{102 + off}"\n\t"classname" "emp_info_params"\n'
        f'\t"origin" "256 -512 {floor_z + 32.0}"\n\t"angles" "0 0 0"\n}}\n'
        f'entity\n{{\n\t"id" "{103 + off}"\n\t"classname" "light_environment"\n'
        f'\t"origin" "512 -512 {floor_z + 192.0}"\n\t"angles" "0 120 0"\n\t"pitch" "-45"\n'
        f'\t"_light" "255 240 200 400"\n}}\n'
        f'entity\n{{\n\t"id" "{104 + off}"\n\t"classname" "env_fog_controller"\n'
        f'\t"origin" "768 -512 {floor_z + 96.0}"\n\t"fogenable" "1"\n\t"spawnflags" "1"\n\t"farz" "49152"\n}}\n'
        f'entity\n{{\n\t"id" "{105 + off}"\n\t"classname" "func_instance"\n'
        f'\t"origin" "1024 -512 {floor_z + 16.0}"\n\t"angles" "0 90 0"\n\t"file" "prefabs/tower.vmf"\n}}\n'
        f'entity\n{{\n\t"id" "{106 + off}"\n\t"classname" "light_spot"\n'
        f'\t"origin" "0 0 {floor_z + 220.0}"\n\t"angles" "0 30 0"\n\t"pitch" "-45"\n'
        f'\t"_light" "255 210 150 450"\n\t"_cone" "55"\n\t"_inner_cone" "35"\n}}\n'
    )
    path.write_text(text, encoding="utf-8")
    return path


def _make_mprefab_defs() -> dict[str, MprefabDefinition]:
    be = MprefabDefinition(
        asset_id="be_wall_01",
        bundle_path="be_wall_01.mprefab",
        model_path="models/mapire_custom/be_wall_01/be_wall_01.mdl",
        bounds_min_hu=(-128.0, -64.0, 0.0),
        bounds_max_hu=(128.0, 64.0, 128.0),
        collision_solid_count=1,
        vis_blockers=(MprefabVisBlocker("core", (-112.0, -48.0, 0.0), (112.0, 48.0, 112.0)),),
        counterpart_asset_id="nf_wall_01",
    )
    nf = MprefabDefinition(
        asset_id="nf_wall_01",
        bundle_path="nf_wall_01.mprefab",
        model_path="models/mapire_custom/nf_wall_01/nf_wall_01.mdl",
        bounds_min_hu=(-128.0, -64.0, 0.0),
        bounds_max_hu=(128.0, 64.0, 128.0),
        collision_solid_count=1,
        vis_blockers=(MprefabVisBlocker("core", (-112.0, -48.0, 0.0), (112.0, 48.0, 112.0)),),
        counterpart_asset_id="be_wall_01",
    )
    return {be.asset_id: be, nf.asset_id: nf}


def _populate_all_seven_types(be, *, floor_z: float = 128.0) -> dict[str, VmfSelectionRef]:
    """Populate *be* with one cleanly separated object of each of the 7 ``VmfSelectionRef`` kinds on X < 0."""
    doc = be.overlay
    # 1) entity (BE spawn on X < 0)
    ent_ref = VmfSelectionRef("entity", "vmf:100")

    # 2) block_volume (non-axis-aligned polygon on X < 0)
    vol = VmfBlockVolume(
        volume_id="block_001",
        bounds_min=(-960.0, 128.0, floor_z),
        bounds_max=(-704.0, 384.0, floor_z + 128.0),
        material="tools/toolsclip",
        label="Clip West",
        points_xy=((-960.0, 128.0), (-704.0, 128.0), (-704.0, 256.0), (-832.0, 256.0), (-832.0, 384.0), (-960.0, 384.0)),
    )
    doc = doc.with_block_volumes((vol,))

    # 3) overlay_route
    route = VmfOverlayRoute(
        route_id="route_01",
        points=((-640.0, 640.0), (-384.0, 640.0), (-256.0, 768.0)),
        width_hu=128.0,
    )
    doc = doc.with_route(route)

    # 4) procedural_zone
    pzone = ProceduralZone(
        zone_id="zone_01",
        name="West Pines",
        polygon=((-960.0, -768.0), (-704.0, -768.0), (-704.0, -512.0), (-960.0, -512.0)),
    )
    doc = doc.with_procedural_zone(pzone)

    # 5) structure
    st = VmfBrushStructure(
        structure_id="struct_001",
        kind="bunker",
        origin=(-448.0, 256.0, floor_z),
        yaw_degrees=30.0,
        length_hu=256.0,
        width_hu=192.0,
        height_hu=128.0,
    )
    doc = upsert_vmf_structure(doc, st)

    # 6) instance
    inst = VmfPrefabInstance(
        instance_id="inst_001",
        file="prefabs/outpost.vmf",
        origin=(-256.0, -256.0, floor_z),
        angles=(0.0, 60.0, 0.0),
        bounds_half_extents=(96.0, 96.0, 64.0),
    )
    doc = upsert_vmf_instance(doc, inst)

    # 7) mprefab
    mp = VmfMprefabInstance(
        instance_id="mprefab_001",
        asset_id="be_wall_01",
        bundle_path="be_wall_01.mprefab",
        model_path="models/mapire_custom/be_wall_01/be_wall_01.mdl",
        origin=(-512.0, 0.0, floor_z),
        angles=(0.0, 15.0, 0.0),
        bounds_min_hu=(-128.0, -64.0, 0.0),
        bounds_max_hu=(128.0, 64.0, 128.0),
    )
    doc = upsert_vmf_mprefab(doc, mp)

    be.apply_overlay(doc, record_history=True)
    return {
        "entity": ent_ref,
        "block_volume": VmfSelectionRef("block_volume", vol.volume_id),
        "overlay_route": VmfSelectionRef("overlay_route", route.route_id),
        "procedural_zone": VmfSelectionRef("procedural_zone", pzone.zone_id),
        "structure": VmfSelectionRef("structure", st.structure_id),
        "instance": VmfSelectionRef("instance", inst.instance_id),
        "mprefab": VmfSelectionRef("mprefab", mp.instance_id),
    }


def _ortho_top_down_mvp(half_extent: float = 1400.0) -> np.ndarray:
    """Simple orthographic top-down MVP mapping ``[-half_extent, +half_extent]`` -> NDC ``[-1, 1]``."""
    s = 1.0 / float(half_extent)
    return np.array(
        [
            [s, 0.0, 0.0, 0.0],
            [0.0, s, 0.0, 0.0],
            [0.0, 0.0, 1e-4, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _ray_down_at_ref(be, ref: VmfSelectionRef) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return ``(ray_origin, ray_dir, surface_hit_xyz)`` aiming straight down at an interior point of *ref*."""
    if ref.kind == "block_volume":
        # Inside L-shape arm ((-960..-704, 128..256))
        px, py, pz = -880.0, 192.0, 128.0
    else:
        desc = describe_vmf_object(be, ref)
        assert desc is not None
        px, py, pz = desc.origin
    return (px, py, pz + 600.0), (0.0, 0.0, -1.0), (px, py, pz)


# ======================================================================
# 1. Parameterized 7-Type Parity Matrix
# ======================================================================


def test_canonical_pickable_entity_kinds_pick_cap_overview_light_and_instance_in_3d(tmp_path: Path) -> None:
    for required_kind in ("cap_point", "overview", "light", "instance"):
        assert required_kind in PICKABLE_VMF_ENTITY_KINDS

    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "pick_kinds.vmf"))
    idx = get_entity_pick_index_3d(be)
    for hid in (100, 101, 102, 103, 104, 105, 106):
        oid = f"vmf:{hid}"
        obj = be.objects.get(oid)
        assert obj is not None
        ox, oy, oz = obj.origin
        picked = idx.pick_ray((ox, oy, oz + 500.0), (0.0, 0.0, -1.0), show_props=True)
        assert picked == oid, f"Expected 3D single-click to pick {obj.classname} ({oid}), got {picked!r}"


@pytest.mark.parametrize("kind", ALL_SEVEN_KINDS)
def test_seven_types_3d_pick_descriptor_and_real_surface_z(tmp_path: Path, kind: str) -> None:
    floor_z = 128.0
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / f"pick_{kind}.vmf", floor_z=floor_z))
    refs = _populate_all_seven_types(be, floor_z=floor_z)
    ref = refs[kind]

    summary = describe_vmf_selection_ref(be, ref)
    assert summary is not None
    _label, origin = summary
    # Routes and procedural zones MUST derive a real surface/apex Z (not hard-coded 0.0!).
    assert origin[2] >= floor_z - 4.0

    ro, rd, surf_hit = _ray_down_at_ref(be, ref)
    if kind == "entity":
        picked = get_entity_pick_index_3d(be).pick_ray(ro, rd, show_props=True)
        assert picked == ref.item_id
    else:
        hit_ref = hit_test_vmf_non_entity_3d(be.overlay, ro, rd, surf_hit)
        assert hit_ref == ref


@pytest.mark.parametrize("kind", ALL_SEVEN_KINDS)
def test_seven_types_3d_gizmo_handles_and_single_move(tmp_path: Path, kind: str) -> None:
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / f"gizmo_{kind}.vmf"))
    refs = _populate_all_seven_types(be)
    ref = refs[kind]

    target = resolve_vmf_gizmo_target(be, (ref,))
    assert target is not None
    assert target.primary_ref == ref
    if kind in ("block_volume", "overlay_route", "procedural_zone"):
        assert not (target.allowed_handles & frozenset(ROTATE_RING_HANDLES))
    else:
        assert "rot_z" in target.allowed_handles

    before = describe_vmf_object(be, ref)
    assert before is not None
    hist_before = be.history.undo_depth
    ok = apply_vmf_gizmo_transform_in_overlay(
        be,
        (ref,),
        delta_xyz=(96.0, -48.0, 32.0),
        origin=(before.origin[0] + 96.0, before.origin[1] - 48.0, before.origin[2] + 32.0),
        record_history=True,
    )
    assert ok is True
    assert be.history.undo_depth == hist_before + 1
    after = describe_vmf_object(be, ref)
    assert after is not None
    assert after.origin[0] == pytest.approx(before.origin[0] + 96.0, abs=1.0)
    assert after.origin[1] == pytest.approx(before.origin[1] - 48.0, abs=1.0)
    if kind in ("entity", "block_volume", "structure", "instance", "mprefab"):
        assert after.origin[2] == pytest.approx(before.origin[2] + 32.0, abs=1.0)


def test_block_volume_z_translation_in_move_and_paste_plus_atomic_multi_select_move(tmp_path: Path) -> None:
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "multi_gizmo.vmf"))
    refs = _populate_all_seven_types(be)

    # 1) BlockVolume Z move & Z paste preserve dz on bounds_min[2] / bounds_max[2]
    vol_ref = refs["block_volume"]
    vol0 = be.overlay.block_volumes()[0]
    vcx = 0.5 * (vol0.bounds_min[0] + vol0.bounds_max[0])
    vcy = 0.5 * (vol0.bounds_min[1] + vol0.bounds_max[1])
    vcz = 0.5 * (vol0.bounds_min[2] + vol0.bounds_max[2])
    assert move_vmf_selection_ref(be, vol_ref, (vcx, vcy, vcz + 64.0), ground_snap=False)
    vol1 = be.overlay.block_volumes()[0]
    assert vol1.bounds_min[2] == pytest.approx(vol0.bounds_min[2] + 64.0, abs=1e-4)
    assert vol1.bounds_max[2] == pytest.approx(vol0.bounds_max[2] + 64.0, abs=1e-4)

    clip = copy_vmf_selection_to_clipboard(be, (vol_ref,))
    assert clip is not None
    v1_cz = 0.5 * (vol1.bounds_min[2] + vol1.bounds_max[2])
    pasted = paste_vmf_clipboard_at(be, clip, (300.0, 300.0, v1_cz + 100.0), ground_snap=False)
    assert len(pasted) == 1 and pasted[0].kind == "block_volume"
    pasted_vol = next(v for v in be.overlay.block_volumes() if v.volume_id == pasted[0].item_id)
    assert pasted_vol.bounds_min[2] == pytest.approx(vol1.bounds_min[2] + 100.0, abs=1e-4)
    assert pasted_vol.bounds_max[2] == pytest.approx(vol1.bounds_max[2] + 100.0, abs=1e-4)

    # 2) Atomic 1-Undo multi-select gizmo move across ALL 7 object types simultaneously!
    all_refs = tuple(refs[k] for k in ALL_SEVEN_KINDS)
    before_origins = {r: describe_vmf_object(be, r).origin for r in all_refs}
    undo_depth = be.history.undo_depth
    assert apply_vmf_gizmo_transform_in_overlay(be, all_refs, delta_xyz=(128.0, -64.0, 48.0), record_history=True)
    assert be.history.undo_depth == undo_depth + 1
    for r in all_refs:
        cur = describe_vmf_object(be, r)
        assert cur is not None
        assert cur.origin[0] == pytest.approx(before_origins[r][0] + 128.0, abs=1.0)
        assert cur.origin[1] == pytest.approx(before_origins[r][1] - 64.0, abs=1.0)
        if r.kind in ("entity", "block_volume", "structure", "instance", "mprefab"):
            assert cur.origin[2] == pytest.approx(before_origins[r][2] + 48.0, abs=1.0)

    # Single Undo restores ALL 7 objects atomically!
    assert be.undo() is True
    for r in all_refs:
        restored = describe_vmf_object(be, r)
        assert restored is not None
        assert restored.origin == pytest.approx(before_origins[r], abs=1.0)


@pytest.mark.parametrize("kind", ALL_SEVEN_KINDS)
def test_seven_types_quick_hide_isolate_and_unhide_parity(tmp_path: Path, kind: str) -> None:
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / f"qh_{kind}.vmf"))
    refs = _populate_all_seven_types(be)
    ref = refs[kind]
    mvp = _ortho_top_down_mvp(1400.0)
    ro, rd, surf_hit = _ray_down_at_ref(be, ref)

    assert is_vmf_ref_visible(be, ref) is True
    assert ref in resolve_vmf_refs_in_world_box_2d(be, -1400.0, -1400.0, 1400.0, 1400.0)
    assert ref in project_vmf_refs_in_screen_rect_3d(be, mvp, 1.0, 800.0, 800.0, (0.0, 0.0, 800.0, 800.0))

    # Hide (H)
    be.quick_hide(refs=(ref,))
    assert is_vmf_ref_visible(be, ref) is False
    assert ref not in resolve_vmf_refs_in_world_box_2d(be, -1400.0, -1400.0, 1400.0, 1400.0)
    assert ref not in project_vmf_refs_in_screen_rect_3d(be, mvp, 1.0, 800.0, 800.0, (0.0, 0.0, 800.0, 800.0))
    if kind != "entity":
        assert hit_test_vmf_non_entity_2d(be.overlay, surf_hit[0], surf_hit[1], quick_hide=be.quick_hide_state) != ref
        assert hit_test_vmf_non_entity_3d(be.overlay, ro, rd, surf_hit, quick_hide=be.quick_hide_state) != ref

    # Unhide All (Alt+H)
    be.quick_unhide_all()
    assert is_vmf_ref_visible(be, ref) is True

    # Isolate (Shift+H)
    be.quick_isolate(refs=(ref,))
    assert is_vmf_ref_visible(be, ref) is True
    for other_k, other_ref in refs.items():
        if other_k != kind:
            assert is_vmf_ref_visible(be, other_ref) is False

    be.quick_unhide_all()
    assert all(is_vmf_ref_visible(be, r) for r in refs.values())


def test_quick_hide_h_key_hides_selected_non_entity_not_background_brush(tmp_path: Path) -> None:
    _app()
    vmf_path = _write_parity_arena_vmf(tmp_path / "qh_non_ent_ui.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="qh_ui", map_width_hu=4096.0, map_height_hu=4096.0)))
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        be = win.scene_controller.vmf_backend
        assert be is not None
        refs = _populate_all_seven_types(be)
        struct_ref = refs["structure"]
        win.scene_controller.select_refs((struct_ref,))
        assert win.scene_controller.selected_refs == (struct_ref,)

        # Pressing H hides the selected structure ref, NOT the background brush side behind it!
        assert win._vmf_presenter.workflow_presenter.on_quick_hide(fallback_side_id=10) is True
        assert struct_ref in be.quick_hide_state.hidden_refs
        assert len(be.quick_hide_state.hidden_side_ids) == 0

        # Alt+H restores it cleanly
        win._vmf_presenter.workflow_presenter.on_quick_unhide_all()
        assert not be.quick_hide_state.is_active
    finally:
        win.close()


def test_z_cutaway_shader_uniforms_pick_passthrough_and_2d_3d_marquee(tmp_path: Path) -> None:
    # 1) VmfStructuresOverlay3DRenderer fragment shader binds uCutawayEnabled + uCutawayZ
    assert "uniform int uCutawayEnabled" in _STRUCT_FRAG_SRC
    assert "uniform float uCutawayZ" in _STRUCT_FRAG_SRC

    floor_z = 128.0
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "cutaway.vmf", floor_z=floor_z))
    refs = _populate_all_seven_types(be, floor_z=floor_z)

    # Stack an elevated roof structure (z=360..488) directly over an interior structure (z=128..256)
    doc = be.overlay
    roof_st = VmfBrushStructure(
        structure_id="struct_roof",
        kind="bunker",
        origin=(512.0, 512.0, 360.0),
        yaw_degrees=0.0,
        length_hu=256.0,
        width_hu=256.0,
        height_hu=128.0,
    )
    inner_st = VmfBrushStructure(
        structure_id="struct_inner",
        kind="bunker",
        origin=(512.0, 512.0, floor_z),
        yaw_degrees=0.0,
        length_hu=192.0,
        width_hu=192.0,
        height_hu=128.0,
    )
    doc = upsert_vmf_structure(upsert_vmf_structure(doc, roof_st), inner_st)
    be.apply_overlay(doc, record_history=False)

    ro, rd = (512.0, 512.0, 900.0), (0.0, 0.0, -1.0)
    assert hit_test_vmf_non_entity_3d(be.overlay, ro, rd, max_z=None) == VmfSelectionRef("structure", "struct_roof")
    # With Z-Cutaway at 300 HU, the roof structure is sliced away and clicks pass straight into the interior!
    assert hit_test_vmf_non_entity_3d(be.overlay, ro, rd, max_z=300.0) == VmfSelectionRef("structure", "struct_inner")
    assert hit_test_vmf_non_entity_2d(be.overlay, 512.0, 512.0, max_z=300.0) == VmfSelectionRef("structure", "struct_inner")

    # 2D & 3D Marquee capture all 7 visible types and exclude cut-away roof_st
    mvp = _ortho_top_down_mvp(1400.0)
    marquee_3d = project_vmf_objects_in_screen_rect_3d(
        be, mvp, 1.0, 800.0, 800.0, (0.0, 0.0, 800.0, 800.0), max_z=300.0, return_refs=True
    )
    for k, r in refs.items():
        assert r in marquee_3d, f"3D marquee missed {k} ({r})"
    assert VmfSelectionRef("structure", "struct_roof") not in marquee_3d
    assert VmfSelectionRef("structure", "struct_inner") in marquee_3d

    # 2D marquee via resolve_vmf_marquee_selection(..., return_refs=True)
    class _IdentityTransform:
        def screen_to_world(self, pt):
            return SimpleNamespace(x=pt.x, y=pt.y)

        def world_to_screen(self, pt):
            return SimpleNamespace(x=pt.x, y=pt.y)

    marquee_2d = resolve_vmf_marquee_selection(
        be,
        _IdentityTransform(),
        SimpleNamespace(x=-1400.0, y=-1400.0),
        SimpleNamespace(x=1400.0, y=1400.0),
        include_props=True,
        max_z=300.0,
        return_refs=True,
    )
    for k, r in refs.items():
        assert r in marquee_2d, f"2D marquee missed {k} ({r})"
    assert VmfSelectionRef("structure", "struct_roof") not in marquee_2d


def test_alt_click_quick_erase_mprefab_in_prop_tool_and_concave_polygon_volume(tmp_path: Path) -> None:
    floor_z = 128.0
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "alt_erase.vmf", floor_z=floor_z))
    refs = _populate_all_seven_types(be, floor_z=floor_z)

    # 1) Concave L-shaped VmfBlockVolume: notch (-768, 320) is inside AABB but OUTSIDE polygon!
    vol = be.overlay.block_volumes()[0]
    assert vol.contains_xy(-768.0, 320.0) is False
    assert vol.contains_xy(-896.0, 320.0) is True
    assert hit_test_vmf_non_entity_2d(be.overlay, -768.0, 320.0) is None
    assert hit_test_vmf_non_entity_2d(be.overlay, -896.0, 320.0) == refs["block_volume"]

    # 2) 3D Alt+Click quick-erase: .mprefab is erasable directly in EditorTool.PROP!
    emitted_refs: list[VmfSelectionRef] = []

    class _DummySignal:
        def emit(self, *args) -> None:
            emitted_refs.append(VmfSelectionRef(args[0], args[1]) if len(args) == 2 else args[0])

    def _make_canvas(tool: EditorTool, world_pt: tuple[float, float, float]):
        wx, wy, wz = world_pt
        return SimpleNamespace(
            _scene_backend=be,
            _edit_tool=tool,
            _z_cutaway_enabled=False,
            _z_cutaway_hu=10000.0,
            width=lambda: 1280,
            height=lambda: 720,
            camera=SimpleNamespace(
                ray_from_screen=lambda *_a: (np.array([wx, wy, wz + 600.0]), np.array([0.0, 0.0, -1.0]))
            ),
            parentWidget=lambda: None,
            _pick_vmf_object=lambda _pos: None,
            _pick_vmf_surface=lambda _pos: (wx, wy, wz),
            z_scale=1.0,
            _selection_3d=SimpleNamespace(vmf_ref_delete_requested=_DummySignal()),
            vmf_object_delete_requested=_DummySignal(),
            vmf_block_zone_erase_requested=_DummySignal(),
        )

    mp_canvas = _make_canvas(EditorTool.PROP, (-512.0, 0.0, floor_z))
    assert handle_canvas_alt_quick_erase_3d(mp_canvas, QPointF(0.0, 0.0), object) is True
    assert emitted_refs[-1] == refs["mprefab"]

    # ProceduralZone in PROP tool and OverlayRoute in ROAD tool are also erasable via Alt+Click
    pz_canvas = _make_canvas(EditorTool.PROP, (-832.0, -640.0, floor_z))
    assert handle_canvas_alt_quick_erase_3d(pz_canvas, QPointF(0.0, 0.0), object) is True
    assert emitted_refs[-1] == refs["procedural_zone"]

    rt_canvas = _make_canvas(EditorTool.MAIN_ROUTE, (-512.0, 640.0, floor_z))
    assert handle_canvas_alt_quick_erase_3d(rt_canvas, QPointF(0.0, 0.0), object) is True
    assert emitted_refs[-1] == refs["overlay_route"]

    # Clicking inside concave L-polygon notch does NOT erase block_volume in 3D either!
    notch_canvas = _make_canvas(EditorTool.SELECT, (-768.0, 320.0, floor_z))
    assert handle_canvas_alt_quick_erase_3d(notch_canvas, QPointF(0.0, 0.0), object) is False


def test_seven_types_symmetry_swap_faction_dedupe_sym_delete_and_commander_guard(tmp_path: Path) -> None:
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "symmetry.vmf"))
    refs = _populate_all_seven_types(be)
    defs = _make_mprefab_defs()

    axis_no_swap = VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0, swap_faction=False)
    axis_swap = VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0, swap_faction=True)

    # 1) place_vmf_mprefab_in_overlay strictly respects axis.swap_faction!
    _doc_ns, placed_ns = place_vmf_mprefab_in_overlay(
        be, defs["be_wall_01"], (-640.0, 512.0, 128.0), mirror_axis=axis_no_swap, definitions_by_id=defs
    )
    assert len(placed_ns) == 2
    assert placed_ns[1].asset_id == "be_wall_01"  # NO forced BE->NF swap when swap_faction=False!

    _doc_sw, placed_sw = place_vmf_mprefab_in_overlay(
        be, defs["be_wall_01"], (-640.0, 512.0, 128.0), mirror_axis=axis_swap, definitions_by_id=defs
    )
    assert len(placed_sw) == 2
    assert placed_sw[1].asset_id == "nf_wall_01"

    # 2) Mirror Selected across ALL 7 object types with swap_faction=True
    all_refs = tuple(refs[k] for k in ALL_SEVEN_KINDS)
    doc_mirrored, created_refs = mirror_selection_in_overlay(
        be, all_refs, axis_swap, definitions_by_id=defs, return_refs=True
    )
    be.apply_overlay(doc_mirrored, record_history=True)
    assert {r.kind for r in created_refs} == set(ALL_SEVEN_KINDS)

    # Verify BE->NF faction swaps on mirrored entity + mprefab
    mir_ent_ref = next(r for r in created_refs if r.kind == "entity")
    mir_ent = be.objects.get(mir_ent_ref.item_id)
    assert mir_ent is not None and mir_ent.classname == "emp_info_player_nf"
    mir_mp_ref = next(r for r in created_refs if r.kind == "mprefab")
    mir_mp = next(m for m in extract_vmf_mprefabs(be.overlay) if m.instance_id == mir_mp_ref.item_id)
    assert mir_mp.asset_id == "nf_wall_01"

    # 3) Existing-scene deduplication: re-running Mirror Selected produces ZERO duplicates!
    doc_again, created_again = mirror_selection_in_overlay(
        be, all_refs, axis_swap, definitions_by_id=defs, return_refs=True
    )
    assert created_again == ()
    assert doc_again == be.overlay

    # 4) On-axis self-deduplication: object at x=0 produces ZERO self-duplicates!
    on_axis_ref = VmfSelectionRef("entity", "vmf:101")  # emp_cap_point at x=0
    _doc_self, created_self = mirror_selection_in_overlay(be, (on_axis_ref,), axis_swap, return_refs=True)
    assert created_self == ()

    # 5) Sym-Delete partner discovery covers ALL 7 kinds (including faction-swapped counterparts, routes, zones, polygon volumes)
    expanded = expand_vmf_refs_with_mirror_partners(be, all_refs, axis_swap)
    for orig_r, mir_r in zip(all_refs, created_refs):
        assert orig_r in expanded
    for mir_r in created_refs:
        assert mir_r in expanded, f"Sym-Delete missed mirror partner {mir_r}"

    # 6) Commander symmetry guard: NEVER create 2 commanders of the same faction!
    doc_cmd_no_swap = append_mirrored_commander_to_doc(
        be.overlay, be.surface, be.objects.active_objects(), "BE", -768.0, 0.0, 128.0, axis_no_swap
    )
    assert not any(e.classname == "emp_imp_commander" for e in doc_cmd_no_swap.added_entities)
    assert not any(e.classname == "emp_nf_commander" for e in doc_cmd_no_swap.added_entities)

    doc_cmd_swap = append_mirrored_commander_to_doc(
        be.overlay, be.surface, be.objects.active_objects(), "BE", -768.0, 0.0, 128.0, axis_swap
    )
    assert any(e.classname == "emp_nf_commander" for e in doc_cmd_swap.added_entities)


# ======================================================================
# 2. Targeted 3D / Source Math & Single-Selection-Truth Tests
# ======================================================================


def test_world_axis_gizmo_rotation_at_yaw_90_180_and_gimbal_lock() -> None:
    origin = (0.0, 0.0, 100.0)
    scale = 100.0

    # A) Yaw = 180° (facing -X): dragging rot_y (+30° around world +Y) MUST lift forward (-1, 0, 0) UP (+Z)!
    ro_start = (0.0, 400.0, 100.0 + 86.0)  # along +Z (u_ax of rot_y)
    rd_y = (0.0, -1.0, 0.0)
    sess_y = begin_gizmo_drag("rot_y", ro_start, rd_y, origin, (0.0, 180.0, 0.0), scale)
    rad30 = math.radians(30.0)
    # Move +30° from u=(0,0,1) toward v=(1,0,0) -> (sin 30, 0, cos 30)
    ro_end = (86.0 * math.sin(rad30), 400.0, 100.0 + 86.0 * math.cos(rad30))
    _orig, ang_y180, _hud = evaluate_gizmo_drag(sess_y, ro_end, rd_y)
    delta_ring = compute_gizmo_ring_delta_deg(sess_y, ro_end, rd_y)
    assert delta_ring == pytest.approx(30.0, abs=0.2)
    fwd_y180 = source_angles_to_matrix(ang_y180)[:, 0]
    assert fwd_y180 == pytest.approx((-math.cos(rad30), 0.0, math.sin(rad30)), abs=1e-3)
    assert ang_y180[0] == pytest.approx(-30.0, abs=0.2)  # negative pitch lifts -X up, NOT backwards!

    # B) Yaw = 90° (facing +Y): dragging rot_x (+30° around world +X) MUST tilt forward (0, 1, 0) UP (+Z)!
    ro_x_start = (400.0, 86.0, 100.0)  # along +Y (u_ax of rot_x)
    rd_x = (-1.0, 0.0, 0.0)
    sess_x = begin_gizmo_drag("rot_x", ro_x_start, rd_x, origin, (0.0, 90.0, 0.0), scale)
    ro_x_end = (400.0, 86.0 * math.cos(rad30), 100.0 + 86.0 * math.sin(rad30))
    _orig, ang_y90, _hud = evaluate_gizmo_drag(sess_x, ro_x_end, rd_x)
    fwd_y90 = source_angles_to_matrix(ang_y90)[:, 0]
    assert fwd_y90 == pytest.approx((0.0, math.cos(rad30), math.sin(rad30)), abs=1e-3)
    assert ang_y90[0] == pytest.approx(-30.0, abs=0.2)

    # C) Gimbal lock at ±90° pitch stays finite and preserves exact 3D orientation matrix!
    for start_ang in ((90.0, 35.0, 0.0), (-90.0, 145.0, 0.0)):
        rot_out = rotate_source_angles_world_axis(start_ang, (0.0, 0.0, 1.0), 45.0)
        assert all(math.isfinite(c) for c in rot_out)
        r_actual = source_angles_to_matrix(rot_out)
        r_start = source_angles_to_matrix(start_ang)
        c45, s45 = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
        rz45 = np.array([[c45, -s45, 0.0], [s45, c45, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(r_actual, rz45 @ r_start, atol=1e-3)


def test_full_3d_orientation_mirroring_geometry_and_involution() -> None:
    angles = (25.0, 40.0, 15.0)
    r0 = source_angles_to_matrix(angles)
    for mode in ("mirror_x", "mirror_y", "point_180", "custom_line"):
        axis = VmfMirrorAxis(enabled=True, mode=mode, center_x=0.0, center_y=0.0, angle_deg=30.0)
        mirrored = mirror_angles_3d(angles, axis)
        # Double reflection MUST return exact original 3D orientation matrix (involution)!
        twice = mirror_angles_3d(mirrored, axis)
        assert np.allclose(source_angles_to_matrix(twice), r0, atol=1e-3), f"Involution failed for {mode}"
        if mode == "mirror_x":
            rm = source_angles_to_matrix(mirrored)
            # Forward vector reflects X only: (-fx, fy, fz)
            assert rm[:, 0] == pytest.approx((-r0[0, 0], r0[1, 0], r0[2, 0]), abs=1e-3)
            # Up vector reflects X only: (-ux, uy, uz)
            assert rm[:, 2] == pytest.approx((-r0[0, 2], r0[1, 2], r0[2, 2]), abs=1e-3)


def test_vrad_light_spot_pitch_zero_fallback_and_ceiling_normal_snap_atomic_sync(tmp_path: Path) -> None:
    # 1) VRAD-exact pitch="0" fallback: if (!pitch) pitch = angles[0]
    dir_p0, eff_p0, eff_y0 = resolve_source_light_direction((45.0, 90.0, 0.0), pitch_kv="0")
    assert eff_p0 == pytest.approx(-45.0, abs=1e-4)
    assert eff_y0 == pytest.approx(90.0, abs=1e-4)
    assert dir_p0 == pytest.approx((0.0, math.cos(math.radians(45.0)), -math.sin(math.radians(45.0))), abs=1e-5)

    # 2) Ceiling Normal-Snap on a catalog light_spot (initially pitch="-45", angles="0 30 0")
    be = load_vmf_scene(_write_parity_arena_vmf(tmp_path / "spot_snap.vmf"))
    spot = be.objects.get("vmf:106")
    assert spot is not None
    assert kv_ci(spot.kv).get("pitch") == "-45"

    ceil_ang = align_entity_to_surface_normal((0.0, 0.0, -1.0), classname="light_spot", current_yaw_deg=30.0)
    undo_before = be.history.undo_depth
    updated = be.move_object(
        spot.object_id,
        origin=(0.0, 0.0, 340.0),
        angles=ceil_ang,
        record_history=True,
        sync_light_pitch=True,
    )
    assert updated is not None
    # Strictly 1 atomic Undo step updates BOTH angles AND pitch KV!
    assert be.history.undo_depth == undo_before + 1
    assert kv_ci(updated.kv).get("pitch") == "-90"
    parsed_ceil = parse_vmf_light_entity(updated)
    assert parsed_ceil is not None
    assert parsed_ceil.dir_xyz == pytest.approx((0.0, 0.0, -1.0), abs=1e-5)
    assert parsed_ceil.pitch_degrees == pytest.approx(-90.0, abs=1e-4)

    # Wall Normal-Snap (+X normal) resets pitch KV to "0" so beam aims straight along +X (1, 0, 0)
    wall_ang = align_entity_to_surface_normal((1.0, 0.0, 0.0), classname="light_spot", current_yaw_deg=30.0)
    updated_wall = be.move_object(
        spot.object_id,
        origin=(12.0, 0.0, 220.0),
        angles=wall_ang,
        record_history=True,
        sync_light_pitch=True,
    )
    assert updated_wall is not None
    assert kv_ci(updated_wall.kv).get("pitch") == "0"
    parsed_wall = parse_vmf_light_entity(updated_wall)
    assert parsed_wall is not None
    assert parsed_wall.dir_xyz == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)

    # Undo cleanly reverts wall -> ceiling -> original pitch="-45"
    assert be.undo() is True
    assert kv_ci(be.objects.get("vmf:106").kv).get("pitch") == "-90"
    assert be.undo() is True
    assert kv_ci(be.objects.get("vmf:106").kv).get("pitch") == "-45"


def test_unified_open_vmf_a_to_vmf_b_zero_orphan_state_and_sidecar_mirror_axis(tmp_path: Path) -> None:
    _app()
    vmf_a = _write_parity_arena_vmf(tmp_path / "arena_a.vmf", extra_id_offset=0)
    vmf_b = _write_parity_arena_vmf(tmp_path / "arena_b.vmf", extra_id_offset=500)

    win = MainWindow(ProjectController(ProjectState(map_name="switch_test", map_width_hu=4096.0, map_height_hu=4096.0)))
    try:
        # 1) Open VMF A and set selection, Quick-Hide, transient report, and custom MirrorAxis
        win.open_vmf_scene(vmf_a, use_disk_cache=False)
        win.wait_for_pending_io()
        be_a = win.scene_controller.vmf_backend
        assert be_a is not None
        refs_a = _populate_all_seven_types(be_a)

        win.scene_controller.select_refs((refs_a["entity"], refs_a["structure"], refs_a["mprefab"]))
        be_a.quick_hide(refs=(refs_a["block_volume"],))
        custom_axis = VmfMirrorAxis(enabled=True, mode="mirror_y", center_x=64.0, center_y=-32.0, swap_faction=False)
        undo_before_axis = be_a.history.undo_depth
        win._vmf_presenter.empires_presenter.on_mirror_axis_changed(custom_axis)
        # MirrorAxis MUST NOT push an undo step onto OverlayHistory!
        assert be_a.history.undo_depth == undo_before_axis
        assert win._workspace.vmf_editing.empires.mirror_axis == custom_axis

        # Persist VMF A sidecar and verify mirror_axis round-trips cleanly
        sidecar_a = save_overlay_sidecar(be_a.overlay, default_sidecar_path(vmf_a))
        loaded_a = load_overlay_sidecar(sidecar_a)
        assert loaded_a.mirror_axis == custom_axis

        # 2) Direct Unified-Open VMF A -> VMF B (NO close_vmf_scene in between!)
        win.open_vmf_scene(vmf_b, use_disk_cache=False)
        win.wait_for_pending_io()
        be_b = win.scene_controller.vmf_backend
        assert be_b is not None

        # ZERO orphaned selections, Quick-Hide states, or stale MirrorAxis from VMF A!
        assert win.scene_controller.selected_refs == ()
        assert win.scene_controller.selected_object_ids == ()
        assert not be_b.quick_hide_state.is_active
        assert win._workspace.vmf_editing.empires.mirror_axis == VmfMirrorAxis()

        # 3) Re-opening VMF A restores its persisted MirrorAxis from sidecar
        win.open_vmf_scene(vmf_a, use_disk_cache=False)
        win.wait_for_pending_io()
        assert win._workspace.vmf_editing.empires.mirror_axis == custom_axis
    finally:
        win.close()


def test_displacement_overhang_and_inverted_winding_five_ray_interior_test() -> None:
    """Unified displacement normal normalization prevents false 'Inside solid displacement brush' alarms."""
    # Build a synthetic CompositeBVH with:
    # 1) Walkable flat displacement floor at z=0 ([-1024..1024] x [-1024..1024], inverted winding nz=-1!)
    # 2) Overhead displacement overhang at z=220 directly above (0, 0) (upward winding nz=+1 AND inverted nz=-1!)
    # 3) Inverted-winding displacement hillside at x=+260..+460 rising from z=0 to z=160
    # 4) Closed solid world pillar box at x=-460..-340, y=-60..+60, z=0..200
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    kinds: list[int] = []
    sids: list[int] = []

    def _add_quad(p0, p1, p2, p3, kind: int, sid: int, *, invert: bool = False) -> None:
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        if invert:
            tris.extend([(base, base + 2, base + 1), (base, base + 3, base + 2)])
        else:
            tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        kinds.extend([kind, kind])
        sids.extend([sid, sid])

    # Floor at z=0 with INVERTED displacement winding (raw normal = (0, 0, -1))
    _add_quad(
        (-1024.0, -1024.0, 0.0),
        (1024.0, -1024.0, 0.0),
        (1024.0, 1024.0, 0.0),
        (-1024.0, 1024.0, 0.0),
        TriangleMeshData.KIND_DISPLACEMENT,
        1,
        invert=True,
    )
    # Overhead displacement cliff overhang at z=220 above (0, 0) (raw normal = (0, 0, +1))
    _add_quad(
        (-128.0, -128.0, 220.0),
        (128.0, -128.0, 220.0),
        (128.0, 128.0, 220.0),
        (-128.0, 128.0, 220.0),
        TriangleMeshData.KIND_DISPLACEMENT,
        2,
        invert=False,
    )
    # Inverted-winding displacement hillside rising toward +X (at x=+260..+460, z=0..160)
    _add_quad(
        (260.0, -256.0, 0.0),
        (460.0, -256.0, 160.0),
        (460.0, 256.0, 160.0),
        (260.0, 256.0, 0.0),
        TriangleMeshData.KIND_DISPLACEMENT,
        3,
        invert=True,
    )
    # Closed solid world brush pillar at x=-460..-340, y=-60..+60, z=0..200 (outward normals)
    px0, px1, py0, py1, pz0, pz1 = -460.0, -340.0, -60.0, 60.0, 0.0, 200.0
    _add_quad((px0, py0, pz1), (px1, py0, pz1), (px1, py1, pz1), (px0, py1, pz1), TriangleMeshData.KIND_WORLD_BRUSH, 10)
    _add_quad((px0, py1, pz0), (px1, py1, pz0), (px1, py0, pz0), (px0, py0, pz0), TriangleMeshData.KIND_WORLD_BRUSH, 11)
    _add_quad((px1, py0, pz0), (px1, py1, pz0), (px1, py1, pz1), (px1, py0, pz1), TriangleMeshData.KIND_WORLD_BRUSH, 12)
    _add_quad((px0, py1, pz0), (px0, py0, pz0), (px0, py0, pz1), (px0, py1, pz1), TriangleMeshData.KIND_WORLD_BRUSH, 13)
    _add_quad((px0, py1, pz1), (px1, py1, pz1), (px1, py1, pz0), (px0, py1, pz0), TriangleMeshData.KIND_WORLD_BRUSH, 14)
    _add_quad((px1, py0, pz1), (px0, py0, pz1), (px0, py0, pz0), (px1, py0, pz0), TriangleMeshData.KIND_WORLD_BRUSH, 15)

    v_arr = np.asarray(verts, dtype=np.float32)
    t_arr = np.asarray(tris, dtype=np.int32)
    mesh = TriangleMeshData(
        vertices=v_arr,
        indices=t_arr,
        surface_kinds=np.asarray(kinds, dtype=np.uint8),
        source_ids=np.asarray(sids, dtype=np.int32),
        face_colors=np.ones((len(tris), 3), dtype=np.float32),
    )
    bvh = CompositeBVH.from_mesh(mesh)
    fake_backend = SimpleNamespace(
        surface=SimpleNamespace(bvh=bvh, bounds=bvh.bounds),
        inspection_volumes=lambda: (),
        objects=SimpleNamespace(query_radius=lambda *_a, **_k: ()),
    )

    # 1) Standing on inverted-winding floor directly underneath overhead displacement overhang + facing inverted hillside:
    ev_overhang = evaluate_vmf_entity_placement_hull(fake_backend, "emp_info_player_imp", (0.0, 0.0, 0.0))
    assert ev_overhang.ok is True, f"False alarm under displacement overhang: {ev_overhang.reason}"
    ev_walk = evaluate_playtest_spawn_hull(fake_backend, (0.0, 0.0, 0.0), mode="walk")
    assert ev_walk.ok is True, f"False playtest alarm under displacement overhang: {ev_walk.reason}"

    # 2) Buried deeply underneath the displacement terrain (z=-200, no floor below) MUST still be rejected!
    ev_buried = evaluate_vmf_entity_placement_hull(fake_backend, "emp_info_player_imp", (0.0, 0.0, -200.0))
    assert ev_buried.ok is False
    assert "Inside solid displacement" in ev_buried.reason

    # 3) Inside the closed solid world brush pillar MUST still be rejected!
    ev_pillar = evaluate_vmf_entity_placement_hull(fake_backend, "emp_info_player_imp", (-400.0, 0.0, 20.0))
    assert ev_pillar.ok is False
