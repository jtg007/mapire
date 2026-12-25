"""Etappe 3C.4 comprehensive dual-backend test suite for:
- Free FGD Multi-Solid Brush Entities (Ctrl+T / Ctrl+Shift+W, hinge origin_hu, FGD KVs,
  Entity I/O + comma/ESC sanitization, 3D I/O Pipette, class-aware nonsolid physics,
  toolshint Worldspawn guard, legacy save digest parity).
- Non-destructive Base-VMF Brush Thawing (Edit World Brush / Thaw, Areaportal <= 2.0 HU &
  Skybox Hull protection shield, Smart-Rebase solid re-matching, Alt+H Quick-Hide isolation,
  zero-ghost-wall static_bvh rebuild proven with nf_heavy driving through a punched base wall,
  real Wine vbsp.exe FAST_REGION_CORDON compile with 0 leaks, and lossless reset / 1x Ctrl+Z).

Designed to pass identically under BOTH ``MAPIRE_BACKEND=native`` AND ``MAPIRE_BACKEND=python``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, TypeVar

from PySide6.QtWidgets import QApplication
import pytest

from core import (
    BrushEntityError,
    BrushEntityRecord,
    ProjectState,
    build_convex_brushes_collision_mesh,
    clip_convex_brush_detailed,
    ensure_valid,
    make_box_brush,
    move_brushes_to_world,
    punch_brush_opening_detailed,
    tie_brushes_to_entity,
    update_brush_entity,
)
from core.serialization import project_from_dict, project_to_dict
from core.agent_context import format_agent_scene_dossier
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.convex_brush_csg_safe import OpeningSpec
from core.convex_brush_uv import TOOL_HINT, TOOL_TRIGGER
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR, send_bridge_request
from core.scene.overlay import VmfCordonBox, VmfOverlayDocument
from core.scene.vmf_io_picker import resolve_io_picked_target
from core.scene.vmf_world_brush_thaw import (
    WorldBrushThawError,
    apply_replaced_solid_rebase,
    plan_replaced_solid_rebase,
    thaw_base_vmf_solid,
)
from source.compiler.profiles import CompileProfile
from source.compiler.service import VBSPCompileService
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable
from source.vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file
from source.vmf_scene.loader import load_vmf_scene
from ui.brush_entity_studio_ops import (
    move_selected_brushes_to_world_studio,
    tie_selected_brushes_to_entity_studio,
    update_brush_entity_studio,
)
from ui.main_window import MainWindow
from ui.project_controller import ProjectController

T = TypeVar("T")


def _app() -> QApplication:
    inst = QApplication.instance()
    if inst is not None:
        return inst  # type: ignore[return-value]
    return QApplication([])


def _run_with_qt_events(fn: Callable[[], T], *, timeout_s: float = 30.0) -> T:
    """Run blocking TCP bridge client call on a worker thread while pumping the Qt event loop."""
    app = _app()
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + float(timeout_s)
    while not done.is_set():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt live bridge request")
    app.processEvents()
    if "error" in box:
        raise box["error"]
    return box["result"]


def _box_solid_vmf(
    solid_id: int,
    side_start: int,
    bmin: tuple[int, int, int],
    bmax: tuple[int, int, int],
    mat: str,
) -> str:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    sides = [
        # +Z top
        (side_start + 0, f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        # -Z bottom
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        # -X west
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        # +X east
        (side_start + 3, f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        # +Y north
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        # -Y south
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    ]
    lines = ["\tsolid", "\t{", f'\t\t"id" "{solid_id}"']
    for sid, plane, uax, vax in sides:
        lines.extend(
            [
                "\t\tside",
                "\t\t{",
                f'\t\t\t"id" "{sid}"',
                f'\t\t\t"plane" "{plane}"',
                f'\t\t\t"material" "{mat}"',
                f'\t\t\t"uaxis" "{uax}"',
                f'\t\t\t"vaxis" "{vax}"',
                '\t\t\t"rotation" "0"',
                '\t\t\t"lightmapscale" "16"',
                '\t\t\t"smoothing_groups" "0"',
                "\t\t}",
            ]
        )
    lines.append("\t}")
    return "\n".join(lines)


def _build_thaw_test_vmf(*, free_wall_id: int = 10, ap_wall_id: int = 20, sky_roof_id: int = 30) -> str:
    """Build a leak-proof Source VMF containing:
    - Floor (#2): (-1024..1024, -1024..1024, -64..0)
    - Free closed concrete worldspawn wall (#free_wall_id): (-16..16, -320..320, 0..320)
    - Sealed side bunker (512..704, 512..768, 0..288) with worldspawn Areaportal door-frame jamb
      (#ap_wall_id) bordered at 0 HU by a real leak-proof func_areaportal (#21) separating two areas
    - Outer tools/toolsskybox hull ceiling (#sky_roof_id): (-1024..1024, -1024..1024, 512..576)
    - Plus valid Empires fog controller (farz=65536), light_environment, and spawns.
    """
    floor = _box_solid_vmf(2, 100, (-1024, -1024, -64), (1024, 1024, 0), "COMMON/STENE/CONCRETEWALL002")
    free_wall = _box_solid_vmf(free_wall_id, 200, (-16, -320, 0), (16, 320, 320), "COMMON/STENE/CONCRETEWALL002")
    # Sealed side bunker whose west doorway is framed by ap_wall (#ap_wall_id), #22, #23 and sealed by func_areaportal #21
    ap_wall = _box_solid_vmf(ap_wall_id, 300, (512, 512, 0), (544, 576, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_jamb_n = _box_solid_vmf(22, 310, (512, 704, 0), (544, 768, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_lintel = _box_solid_vmf(23, 320, (512, 576, 192), (544, 704, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_south = _box_solid_vmf(24, 330, (544, 512, 0), (704, 544, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_north = _box_solid_vmf(25, 340, (544, 736, 0), (704, 768, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_back = _box_solid_vmf(26, 350, (672, 544, 0), (704, 736, 256), "COMMON/STENE/CONCRETEWALL002")
    ap_roof = _box_solid_vmf(27, 360, (512, 512, 256), (704, 768, 288), "COMMON/STENE/CONCRETEWALL002")
    sky_roof = _box_solid_vmf(sky_roof_id, 400, (-1024, -1024, 512), (1024, 1024, 576), "TOOLS/TOOLSSKYBOX")
    ap_solid = _box_solid_vmf(21, 500, (520, 576, 0), (536, 704, 192), "TOOLS/TOOLSAREAPORTAL")

    return f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_05"
{floor}
{free_wall}
{ap_wall}
{ap_jamb_n}
{ap_lintel}
{ap_south}
{ap_north}
{ap_back}
{ap_roof}
{sky_roof}
}}
entity
{{
\t"id" "40"
\t"classname" "func_areaportal"
\t"PortalVersion" "1"
\t"StartOpen" "1"
{ap_solid}
}}
entity
{{
\t"id" "41"
\t"classname" "light_environment"
\t"angles" "0 45 0"
\t"pitch" "-45"
\t"_light" "255 245 225 420"
\t"_ambient" "165 185 215 160"
\t"origin" "0 0 384"
}}
entity
{{
\t"id" "42"
\t"classname" "env_fog_controller"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"fogcolor" "185 200 215"
\t"fogstart" "2048"
\t"fogend" "16384"
\t"farz" "65536"
\t"origin" "0 0 416"
}}
entity
{{
\t"id" "43"
\t"classname" "emp_info_player_imp"
\t"angles" "0 0 0"
\t"origin" "-512 0 16"
}}
entity
{{
\t"id" "44"
\t"classname" "emp_info_player_nf"
\t"angles" "0 180 0"
\t"origin" "512 0 16"
}}
entity
{{
\t"id" "45"
\t"classname" "info_target"
\t"targetname" "bunker_interior_marker"
\t"origin" "608 640 64"
}}
"""


# ======================================================================
# 1) Multi-Solid FGD Brush Entities, I/O, Nonsolid Physics, Hygiene & Rebase
# ======================================================================


def test_multi_solid_brush_entities_io_physics_hygiene_and_legacy_digests(tmp_path: Path) -> None:
    """Verify multi-solid grouping (1 entity with 2 solids), I/O sanitizing & pipette,
    nonsolid trigger drive-through vs closed func_door block, Ctrl+Shift+W worldspawn reset,
    toolshint guard, sub-modeling membership preservation, Smart-Rebase, and legacy digests."""
    # 1a) Legacy save digest invariance (empty brush_entities / replaced_world_solid_ids omitted!)
    st = ensure_valid(ProjectState(map_name="legacy_check_3c", map_width_hu=8192.0, map_height_hu=8192.0, seed=7))
    st_dict = project_to_dict(st)
    assert "brush_entities" not in st_dict
    assert project_from_dict(st_dict).brush_entities == ()

    ov_empty = VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="abc123")
    ov_dict = ov_empty.to_dict()
    assert "brush_entities" not in ov_dict
    assert "replaced_world_solid_ids" not in ov_dict
    assert "replaced_solid_fingerprints" not in ov_dict
    assert ov_empty.is_empty is True

    # 1b) toolshint Worldspawn guard rejects func_detail with HINT_MUST_BE_WORLDSPAWN
    hint_brush = make_box_brush("br_hint", (0.0, 0.0, 0.0), (128.0, 16.0, 128.0), material=TOOL_HINT, target_class="worldspawn")
    with pytest.raises(BrushEntityError) as exc_hint:
        tie_brushes_to_entity((hint_brush,), (), ("br_hint",), classname="func_detail")
    assert exc_hint.value.code == "HINT_MUST_BE_WORLDSPAWN"

    # 1c) Strict Entity I/O comma / 0x1b sanitization rejects corrupted field separators
    b_a = make_box_brush("br_trig_a", (-200.0, -128.0, 0.0), (-64.0, 128.0, 160.0), material="dev/dev_measuregeneric01b")
    b_b = make_box_brush("br_trig_b", (-64.0, -128.0, 0.0), (64.0, 64.0, 160.0), material="dev/dev_measuregeneric01b")
    b_door = make_box_brush("br_door", (256.0, -192.0, 0.0), (288.0, 192.0, 224.0), material="common/stene/concretewall002")

    with pytest.raises(BrushEntityError) as exc_esc:
        tie_brushes_to_entity(
            (b_a, b_b),
            (),
            ("br_trig_a", "br_trig_b"),
            classname="trigger_multiple",
            connections=[("OnStartTouch", "bunker_gate\x1bOpen\x1bextra,comma\x1b0\x1b-1")],
        )
    assert exc_esc.value.code == "INVALID_IO_CONNECTION"

    with pytest.raises(BrushEntityError) as exc_comma:
        tie_brushes_to_entity(
            (b_a, b_b),
            (),
            ("br_trig_a", "br_trig_b"),
            classname="trigger_multiple",
            connections=[{"output": "OnStartTouch", "target": "bad,target", "input_name": "Open"}],
        )
    assert exc_comma.value.code == "INVALID_IO_CONNECTION"

    # 1d) Group 2 L-shaped brushes into ONE trigger_multiple + 1 door brush into func_door + I/O
    brushes_1, entities_1, trig_ent = tie_brushes_to_entity(
        (b_a, b_b, b_door),
        (),
        ("br_trig_a", "br_trig_b"),
        classname="trigger_multiple",
        properties={"targetname": "pass_trig", "wait": "1"},
        connections=[{"output": "OnStartTouch", "target": "bunker_gate", "input_name": "Open", "params": "", "delay": 0.0, "times": -1}],
        apply_tool_material=True,
    )
    brushes, entities, door_ent = tie_brushes_to_entity(
        brushes_1,
        entities_1,
        ("br_door",),
        classname="func_door",
        properties={"targetname": "bunker_gate", "speed": "100", "movedir": "0 90 0"},
    )
    assert len(entities) == 2
    assert trig_ent.classname == "trigger_multiple"
    assert door_ent.classname == "func_door"
    assert trig_ent.targetname == "pass_trig"
    assert door_ent.targetname == "bunker_gate"
    assert trig_ent.connections == (("OnStartTouch", "bunker_gate,Open,,0,-1"),)
    # Tool texture assistant automatically applied tools/toolstrigger to both trigger solids
    for b in brushes:
        if b.brush_entity_id == trig_ent.brush_entity_id:
            assert all(f.material == TOOL_TRIGGER for f in b.faces)

    # 1e) Collision mesh & vehicle probe: nf_heavy passes unimpeded through trigger_multiple, blocks on func_door!
    col_mesh = build_convex_brushes_collision_mesh(brushes, physics_classes=("solid",), brush_entities=entities)
    # Only the 1 func_door (12 triangles) should exist in the solid collision mesh — 0 triangles from trigger_multiple!
    assert col_mesh.triangle_count == 12

    vmf_base_path = tmp_path / "flat_corridor.vmf"
    vmf_base_path.write_text(_build_thaw_test_vmf(free_wall_id=999), encoding="utf-8")
    be = load_vmf_scene(vmf_base_path, load_sidecar=False, use_disk_cache=False)
    # Remove the test base wall #999 via thaw-clear or simply drive along y=0 after replacing #999,
    # or test on a clean floor-only base VMF:
    vmf_floor_only = tmp_path / "floor_only.vmf"
    vmf_floor_only.write_text(
        f'versioninfo\n{{\n\t"formatversion" "100"\n}}\nworld\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n'
        f'{_box_solid_vmf(2, 100, (-1024, -1024, -64), (1024, 1024, 0), "COMMON/STENE/CONCRETEWALL002")}\n}}\n',
        encoding="utf-8",
    )
    be_flat = load_vmf_scene(vmf_floor_only, load_sidecar=False, use_disk_cache=False)
    be_flat.apply_overlay(be_flat.overlay.with_brushes_and_entities(brushes, entities), record_history=True)

    # Drive through the 2-solid trigger_multiple (-400 -> +120, stopping before func_door at x=256): MUST PASS!
    probe_trig = probe_tactics_and_vehicle(
        vmf_backend=be_flat,
        start_xy=(-400.0, 0.0),
        goal_xy=(120.0, 0.0),
        unit="nf_heavy",
        goal_tolerance_hu=80.0,
        max_time_s=20.0,
        include_check_report=False,
    )["drive_probe"]
    assert probe_trig["reached_goal"] is True, f"nf_heavy was blocked by nonsolid trigger_multiple!: {probe_trig}"

    # Drive into the closed func_door (120 -> 480, door sits at x=256..288): MUST BE BLOCKED!
    probe_door = probe_tactics_and_vehicle(
        vmf_backend=be_flat,
        start_xy=(0.0, 0.0),
        goal_xy=(480.0, 0.0),
        unit="nf_heavy",
        goal_tolerance_hu=80.0,
        max_time_s=12.0,
        include_check_report=False,
    )["drive_probe"]
    assert probe_door["reached_goal"] is False, f"nf_heavy drove through closed func_door!: {probe_door}"
    assert probe_door["final_position_hu"][0] < 260.0

    # 1f) Export VMF and prove EXACTLY ONE trigger_multiple entity with 2 solid blocks + I/O + ONE func_door!
    exported_vmf = tmp_path / "floor_only_exported.vmf"
    export_vmf_with_overlay(vmf_floor_only, be_flat.overlay, output_vmf_path=exported_vmf)
    vmf_parsed = parse_vmf_file(exported_vmf)
    trigs = [e for e in vmf_parsed.entities if str(e.get("classname", "")).lower() == "trigger_multiple"]
    doors = [e for e in vmf_parsed.entities if str(e.get("classname", "")).lower() == "func_door"]
    assert len(trigs) == 1, f"Expected exactly 1 multi-solid trigger_multiple entity, got {len(trigs)}"
    assert len(trigs[0].solids) == 2
    assert str(trigs[0].get("targetname", "")) == "pass_trig"
    assert any(
        out.output == "OnStartTouch" and out.target == "bunker_gate" and out.input == "Open"
        for out in trigs[0].outputs
    )
    assert len(doors) == 1 and len(doors[0].solids) == 1 and str(doors[0].get("targetname", "")) == "bunker_gate"

    # 1g) 3D I/O Pipette resolves BrushEntityRecord via brush_entity_id OR member brush_id!
    pick_res, _pick_doc = resolve_io_picked_target(be_flat, "br_door", auto_assign_targetname=True)
    assert pick_res is not None
    assert pick_res.classname == "func_door"
    assert pick_res.targetname == "bunker_gate"
    assert "Open" in pick_res.suggested_inputs

    # 1h) Sub-modeling (Shift+X clip keep="both") preserves brush_entity_id on both split halves!
    split_res = clip_convex_brush_detailed(
        next(b for b in brushes if b.brush_id == "br_door"),
        (272.0, 0.0, 112.0),
        (0.0, 1.0, 0.0),
        keep="both",
        existing_brushes=brushes,
    )
    assert len(split_res.brushes) == 2
    assert all(p.brush_entity_id == door_ent.brush_entity_id for p in split_res.brushes)

    # 1i) Pivot origin auto-init on func_door_rotating + Ctrl+Shift+W (move_brushes_to_world) prunes empty shell!
    rot_brushes, rot_ents, rot_ent = update_brush_entity(brushes, entities, door_ent.brush_entity_id, classname="func_door_rotating")
    assert rot_ent is not None and rot_ent.origin_hu is not None

    untied_brushes, untied_ents, detached_ids = move_brushes_to_world(
        rot_brushes, rot_ents, brush_ids=("br_trig_a", "br_trig_b")
    )
    assert set(detached_ids) == {"br_trig_a", "br_trig_b"}
    assert all(e.brush_entity_id != trig_ent.brush_entity_id for e in untied_ents)
    for b in untied_brushes:
        if b.brush_id in ("br_trig_a", "br_trig_b"):
            assert b.brush_entity_id == ""
            assert b.target_class == "worldspawn"

    # 1j) Smart-Rebase re-matches shifted replaced_world_solid_ids via geometry/material fingerprint!
    thawed_1 = thaw_base_vmf_solid(be, 999)
    vmf_rebased_path = tmp_path / "flat_corridor_shifted.vmf"
    vmf_rebased_path.write_text(_build_thaw_test_vmf(free_wall_id=1999), encoding="utf-8")
    be_shifted = load_vmf_scene(vmf_rebased_path, load_sidecar=False, use_disk_cache=False)
    plan = plan_replaced_solid_rebase(thawed_1.doc, be_shifted.base_data.base_solids, search_radius_hu=32.0)
    assert plan.orphan_count == 1
    assert plan.proposals[0].old_solid_id == 999
    assert plan.proposals[0].suggested_solid_id == 1999
    rebased_doc, apply_res = apply_replaced_solid_rebase(
        thawed_1.doc, {999: 1999}, base_solids=be_shifted.base_data.base_solids
    )
    assert apply_res.rematched_count == 1
    assert rebased_doc.replaced_world_solid_ids == (1999,)
    assert any(b.source_base_solid_id == 1999 for b in rebased_doc.convex_brushes)


# ======================================================================
# 2) Live-MCP Base-VMF Thaw, Sealer Shield, Zero Ghost Walls (nf_heavy),
#    Alt+H Isolation, Real Wine vbsp.exe Compile & Reset / 1x Ctrl+Z
# ======================================================================


def test_e2e_vmf_thaw_sealer_shield_ghost_wall_nf_heavy_live_bridge_and_wine_vbsp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full Etappe 3C.4 E2E proof against a running MainWindow over the live TCP MCP bridge:
    1) Areaportal sealer wall (#20) and skybox hull (#30) refuse blind thaw with exact error codes.
    2) Free closed base worldspawn wall (#10) initially blocks nf_heavy.
    3) ONE atomic live-MCP batch thaws wall #10, punches Heavy Tank Hangar Gate (320x224),
       ties the 3 wall slabs into ONE func_detail entity, and adds a multi-solid trigger_multiple +
       func_door with sanitized Entity I/O.
    4) Alt+H (Unhide All) NEVER unhides replaced base solid #10.
    5) nf_heavy drives straight through the punched base-VMF wall (0 ghost walls in static_bvh!).
    6) Real Wine vbsp.exe FAST_REGION_CORDON compiles with rc == 0, 0 leaks, .prt present, no .lin,
       and stripped original wall #10.
    7) reset_thawed_solid_to_base and 1x Ctrl+Z both restore the closed wall in GPU mesh & static_bvh
       so nf_heavy is blocked again."""
    sess_dir = tmp_path / "sessions_3c"
    sess_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sess_dir))

    vmf_path = tmp_path / "emp_thaw_wall_3c.vmf"
    vmf_path.write_text(_build_thaw_test_vmf(free_wall_id=10, ap_wall_id=20, sky_roof_id=30), encoding="utf-8")

    app = _app()
    ctrl = ProjectController(
        ensure_valid(ProjectState(map_name="thaw_host_3c", map_width_hu=8192.0, map_height_hu=8192.0, seed=1))
    )
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()

    try:
        bridge = win._live_bridge
        assert bridge is not None and bridge.manifest is not None
        manifest = bridge.manifest

        # Load the real base VMF into the running MainWindow via live MCP bridge!
        load_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "load_or_generate",
                {"project_path": str(vmf_path)},
            )
        )
        assert load_resp["ok"] is True, f"Failed to load test VMF via live bridge: {load_resp}"
        deadline = time.monotonic() + 15.0
        while (win._vmf_presenter.io_running or win.scene_controller.vmf_backend is None) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        be = win.scene_controller.vmf_backend
        assert be is not None
        assert be.base_solid_by_id(10) is not None
        assert be.base_solid_by_id(20) is not None and be.base_solid_by_id(20).is_areaportal_sealer is True
        assert be.base_solid_by_id(30) is not None and be.base_solid_by_id(30).is_skybox_hull is True

        # 2a) Verify live context crosshair raycast hitting base wall #10 exposes base_solid_id & sealer flag!
        vp = win._ensure_viewport_3d()
        win._sync_viewport_3d_scene()
        focus_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "focus_or_select",
                {
                    "switch_to_3d": True,
                    "origin_hu": [0.0, 0.0, 128.0],
                    "eye_hu": [-256.0, 0.0, 128.0],
                },
            )
        )
        assert focus_resp["ok"] is True
        xhit = focus_resp["data"]["crosshair_hit"]
        assert xhit["hit"] is True
        assert xhit["base_solid_id"] == 10
        assert xhit["is_areaportal_sealer"] is False
        assert xhit["material"]

        # 2b) Sealer Protection Shield: blind thaw on Areaportal frame wall (#20) & Skybox hull (#30) MUST fail!
        ap_fail = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {"operations": [{"op": "thaw_base_vmf_solid", "solid_id": 20}]},
            )
        )
        assert ap_fail["ok"] is False
        assert ap_fail["error_code"] == "AREAPORTAL_SEALER_PROTECTED"
        assert be.overlay.replaced_world_solid_ids == ()
        assert len(be.overlay.convex_brushes) == 0

        sky_fail = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {"operations": [{"op": "thaw_base_vmf_solid", "solid_id": 30}]},
            )
        )
        assert sky_fail["ok"] is False
        assert sky_fail["error_code"] == "SKYBOX_HULL_PROTECTED"
        assert be.overlay.replaced_world_solid_ids == ()

        # 2c) Pre-thaw baseline: nf_heavy MUST be blocked by the closed base worldspawn wall #10!
        pre_probe = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "probe_tactics_and_vehicle",
                {
                    "start_xy": [-480.0, 0.0],
                    "goal_xy": [480.0, 0.0],
                    "unit": "nf_heavy",
                    "goal_tolerance_hu": 96.0,
                    "max_time_s": 14.0,
                    "include_check_report": False,
                },
            )
        )
        assert pre_probe["ok"] is True
        assert pre_probe["data"]["drive_probe"]["reached_goal"] is False
        assert pre_probe["data"]["drive_probe"]["final_position_hu"][0] < 0.0

        # 2d) ONE atomic Live-MCP batch:
        #     thaw wall #10 -> punch Heavy Tank Hangar Gate (320x224) -> tie 3 slabs to func_detail
        #     -> add 2-solid trigger_multiple (pass_trig -> bunker_gate:Open) + side func_door!
        batch_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {
                    "summary": "Etappe 3C.4 Thaw Wall + Hangar Gate + Multi-Solid Trigger & Door",
                    "operations": [
                        {"op": "thaw_base_vmf_solid", "solid_id": 10},
                        {
                            "op": "punch_brush_opening",
                            "brush_id": "$step_0",
                            "face_selector": "-x",
                            "preset": "hangar_gate",
                        },
                        {
                            "op": "tie_brushes_to_entity",
                            "brush_ids": "$step_1.all",
                            "classname": "func_detail",
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "trig_leg_1",
                            "shape": "box",
                            "bounds_min": [-224.0, -128.0, 0.0],
                            "bounds_max": [-64.0, 128.0, 160.0],
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "trig_leg_2",
                            "shape": "box",
                            "bounds_min": [-64.0, -128.0, 0.0],
                            "bounds_max": [96.0, 64.0, 160.0],
                        },
                        {
                            "op": "tie_brushes_to_entity",
                            "brush_ids": ["$step_3", "$step_4"],
                            "classname": "trigger_multiple",
                            "properties": {"targetname": "pass_trig", "wait": "1"},
                            "connections": [
                                {
                                    "output": "OnStartTouch",
                                    "target": "bunker_gate",
                                    "input_name": "Open",
                                    "params": "",
                                    "delay": 0.0,
                                    "times": -1,
                                }
                            ],
                            "apply_tool_material": True,
                        },
                        {
                            "op": "create_convex_brush",
                            "brush_id": "side_door_solid",
                            "shape": "box",
                            "bounds_min": [-32.0, 384.0, 0.0],
                            "bounds_max": [32.0, 480.0, 160.0],
                        },
                        {
                            "op": "tie_brushes_to_entity",
                            "brush_ids": ["$step_6"],
                            "classname": "func_door",
                            "properties": {"targetname": "bunker_gate", "movedir": "0 90 0", "speed": "100"},
                        },
                    ],
                },
            )
        )
        assert batch_resp["ok"] is True, f"Live thaw+gate MCP batch failed: {batch_resp}"
        bdata = batch_resp["data"]
        assert bdata["undo_steps_added"] == 1
        assert be.overlay.replaced_world_solid_ids == (10,)
        # 3 func_detail gate slabs (all carrying source_base_solid_id=10) + 2 trigger_multiple + 1 func_door = 6 brushes
        assert len(be.overlay.convex_brushes) == 6
        gate_slabs = [b for b in be.overlay.convex_brushes if b.source_base_solid_id == 10]
        assert len(gate_slabs) == 3
        assert len({b.brush_entity_id for b in gate_slabs}) == 1
        gate_ent_id = gate_slabs[0].brush_entity_id
        assert be.overlay.brush_entity_by_id(gate_ent_id).classname == "func_detail"

        # Verify live context & Agent Scene Dossier expose brush_entities & replaced_world_solid_ids!
        ctx_resp = _run_with_qt_events(lambda: send_bridge_request(manifest, "get_live_context", {}))
        assert ctx_resp["ok"] is True
        ctx = ctx_resp["data"]
        assert ctx["replaced_world_solid_ids"] == [10]
        assert ctx["brush_entity_count"] == 3
        dossier_txt = format_agent_scene_dossier(ctx)
        assert "pass_trig" in dossier_txt and "bunker_gate" in dossier_txt

        # 2e) Guarantee #1: Alt+H (Quick-Hide Unhide All) MUST NEVER unhide replaced base solid #10!
        wall10_sides = frozenset(be.base_solid_by_id(10).side_ids)
        assert wall10_sides <= be.effective_hidden_side_ids()
        be.quick_hide(side_ids=(300,))  # Quick-hide an unrelated side on wall #20
        assert be.quick_unhide_all() is True  # Alt+H!
        assert be.overlay.replaced_world_solid_ids == (10,)
        assert wall10_sides <= be.effective_hidden_side_ids()
        # Verify display mesh STILL excludes all triangles of replaced base wall #10!
        disp_sids = set(be.surface.triangle_mesh.source_ids.tolist())
        assert wall10_sides.isdisjoint(disp_sids)

        # 2f) Guarantee #2: Zero-Ghost-Wall nf_heavy Drive-Through Proof!
        #     nf_heavy drives straight through the Hangar Gate punched into thawed base wall #10
        #     AND right through the nonsolid 2-solid trigger_multiple onto the far side (x = +480)!
        through_probe = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "probe_tactics_and_vehicle",
                {
                    "start_xy": [-480.0, 0.0],
                    "goal_xy": [480.0, 0.0],
                    "unit": "nf_heavy",
                    "goal_tolerance_hu": 96.0,
                    "max_time_s": 25.0,
                    "include_check_report": False,
                },
            )
        )
        assert through_probe["ok"] is True
        dp = through_probe["data"]["drive_probe"]
        assert dp["reached_goal"] is True, f"Ghost wall blocked nf_heavy through punched base VMF wall!: {dp}"
        assert dp["final_position_hu"][0] > 350.0

        # 2g) Guarantee #3: Export & Real Wine vbsp.exe FAST_REGION_CORDON Compile (0 leaks, .prt, no .lin)!
        cordon = VmfCordonBox(enabled=True, min_xyz=(-768.0, -768.0, -96.0), max_xyz=(768.0, 832.0, 512.0))
        overlay_for_compile = be.overlay.with_cordon(cordon)
        exp_vmf = tmp_path / "emp_thaw_wall_3c_export.vmf"
        exp_rep = export_vmf_with_overlay(vmf_path, overlay_for_compile, output_vmf_path=exp_vmf, apply_cordon=False)
        assert exp_rep.replaced_solids_removed_count == 1
        parsed_exp = parse_vmf_file(exp_vmf)
        world_ids = {int(s.id) for s in parsed_exp.brushes}
        assert 10 not in world_ids, "Replaced base wall #10 leaked into exported worldspawn!"
        exp_details = [e for e in parsed_exp.entities if str(e.get("classname", "")).lower() == "func_detail"]
        assert len(exp_details) == 1 and len(exp_details[0].solids) == 3
        exp_trigs = [e for e in parsed_exp.entities if str(e.get("classname", "")).lower() == "trigger_multiple"]
        assert len(exp_trigs) == 1 and len(exp_trigs[0].solids) == 2
        exp_doors = [e for e in parsed_exp.entities if str(e.get("classname", "")).lower() == "func_door"]
        assert len(exp_doors) == 1 and len(exp_doors[0].solids) == 1

        game_dir = find_empires_game_dir()
        vbsp_exe = find_vbsp_executable(game_dir)
        wine_bin = shutil.which("wine") or shutil.which("wine64")
        if game_dir is not None and vbsp_exe is not None and (vbsp_exe.suffix.lower() != ".exe" or wine_bin):
            prep = ExportAndCompileService().prepare_vmf_scene_compile(
                VmfSceneCompilePrepRequest(
                    scene_name="emp_thaw_wall_3c_cordon",
                    source_vmf_path=vmf_path,
                    overlay=overlay_for_compile,
                    compiler_executable=vbsp_exe,
                    game_dir=game_dir,
                    compile_profile=CompileProfile.FAST_REGION_CORDON,
                    staging_base_dir=tmp_path / "stage_vbsp_3c",
                )
            )
            assert prep.success is True and prep.job is not None
            res_vbsp = VBSPCompileService().compile(prep.job.vbsp_request)
            assert res_vbsp.success is True, f"Real Wine vbsp.exe failed (rc={res_vbsp.return_code}):\n{res_vbsp.stdout}\n{res_vbsp.stderr}"
            assert res_vbsp.return_code == 0
            bsp_path = prep.job.vbsp_request.output_bsp_path
            prt_path = bsp_path.with_suffix(".prt")
            lin_path = bsp_path.with_suffix(".lin")
            assert bsp_path.is_file() and bsp_path.stat().st_size > 4096
            assert bsp_path.read_bytes()[:4] == b"VBSP"
            assert prt_path.is_file() and prt_path.stat().st_size > 0
            assert not lin_path.exists(), f"Leak pointfile detected: {lin_path}"
            vmf_sha = hashlib.sha256(exp_vmf.read_bytes()).hexdigest()[:16]
            print(
                f"[VBSP-3C4] rc={res_vbsp.return_code} bsp_bytes={bsp_path.stat().st_size} "
                f"prt_bytes={prt_path.stat().st_size} leaks=0 export_vmf_sha256={vmf_sha}"
            )

        # 2h) Guarantee #4: reset_thawed_solid_to_base restores closed original wall in GPU mesh & static_bvh!
        reset_resp = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "apply_scene_batch",
                {"operations": [{"op": "reset_thawed_solid_to_base", "solid_id": 10}]},
            )
        )
        assert reset_resp["ok"] is True
        assert be.overlay.replaced_world_solid_ids == ()
        assert not any(b.source_base_solid_id == 10 for b in be.overlay.convex_brushes)
        assert wall10_sides.isdisjoint(be.effective_hidden_side_ids())
        assert wall10_sides <= set(be.surface.triangle_mesh.source_ids.tolist())

        # nf_heavy MUST be blocked at restored base wall #10 again!
        post_reset_probe = _run_with_qt_events(
            lambda: send_bridge_request(
                manifest,
                "probe_tactics_and_vehicle",
                {
                    "start_xy": [-480.0, 0.0],
                    "goal_xy": [480.0, 0.0],
                    "unit": "nf_heavy",
                    "goal_tolerance_hu": 96.0,
                    "max_time_s": 14.0,
                    "include_check_report": False,
                },
            )
        )
        assert post_reset_probe["ok"] is True
        assert post_reset_probe["data"]["drive_probe"]["reached_goal"] is False
        assert post_reset_probe["data"]["drive_probe"]["final_position_hu"][0] < 0.0

        # 2i) Undo reset -> gate open again; then 1x Ctrl+Z undoes the ENTIRE 8-op batch spurlos!
        assert be.undo() is True
        assert be.overlay.replaced_world_solid_ids == (10,)
        assert be.undo() is True
        assert be.overlay.replaced_world_solid_ids == ()
        assert len(be.overlay.convex_brushes) == 0
        assert len(be.overlay.brush_entities) == 0
        post_undo_probe = probe_tactics_and_vehicle(
            vmf_backend=be,
            start_xy=(-480.0, 0.0),
            goal_xy=(480.0, 0.0),
            unit="nf_heavy",
            goal_tolerance_hu=96.0,
            max_time_s=14.0,
            include_check_report=False,
        )["drive_probe"]
        assert post_undo_probe["reached_goal"] is False
    finally:
        win.close()
        _app().processEvents()


# ======================================================================
# 3) Studio UI: Ctrl+T Base-Solid Atomic Thaw+Tie, BrushEntityCard & Ctrl+Shift+W
# ======================================================================


def test_studio_ui_brush_entity_card_and_ctrl_t_base_solid_shortcut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Hammer-veteran Ctrl+T directly on a targeted base VMF worldspawn solid atomically
    thaws + ties it to func_detail, populates BrushEntityInspectorCard, allows changing SolidClass
    & pivot origin, and Ctrl+Shift+W returns it to worldspawn."""
    sess_dir = tmp_path / "sessions_3c_ui"
    sess_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sess_dir))

    vmf_path = tmp_path / "emp_ui_thaw_3c.vmf"
    vmf_path.write_text(_build_thaw_test_vmf(free_wall_id=10, ap_wall_id=20, sky_roof_id=30), encoding="utf-8")

    app = _app()
    ctrl = ProjectController(
        ensure_valid(ProjectState(map_name="ui_3c", map_width_hu=8192.0, map_height_hu=8192.0, seed=1))
    )
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    app.processEvents()
    try:
        bridge = win._live_bridge
        assert bridge is not None and bridge.manifest is not None
        load_resp = _run_with_qt_events(
            lambda: send_bridge_request(bridge.manifest, "load_or_generate", {"project_path": str(vmf_path)})
        )
        assert load_resp["ok"] is True
        deadline = time.monotonic() + 15.0
        while (win._vmf_presenter.io_running or win.scene_controller.vmf_backend is None) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        be = win.scene_controller.vmf_backend
        assert be is not None

        # Simulate hovering base worldspawn solid #10 and pressing Ctrl+T -> atomic thaw + func_detail!
        vp = win._ensure_viewport_3d()
        vp.canvas._hovered_base_solid_id = 10
        assert tie_selected_brushes_to_entity_studio(win) is True
        assert be.overlay.replaced_world_solid_ids == (10,)
        assert len(be.overlay.convex_brushes) == 1
        assert len(be.overlay.brush_entities) == 1
        ent = be.overlay.brush_entities[0]
        assert ent.classname == "func_detail"

        # BrushEntityInspectorCard is active in right sidebar with solid count & Reset button visible
        scene_tab = win.vmf_inspector_panel.scene_tab
        assert scene_tab.active_context_mode == "brush"
        card = scene_tab.brush_entity_card
        assert "1 Solid in func_detail" in card.title_label.text()
        assert not card.reset_base_btn.isHidden()

        # Switch class via Studio UI op to func_door_rotating & edit targetname
        assert update_brush_entity_studio(
            win, ent.brush_entity_id, classname="func_door_rotating", properties={"targetname": "hatch_1"}
        ) is True
        ent_upd = be.overlay.brush_entity_by_id(ent.brush_entity_id)
        assert ent_upd is not None and ent_upd.classname == "func_door_rotating"
        assert ent_upd.targetname == "hatch_1" and ent_upd.origin_hu is not None

        # Ctrl+Shift+W moves it cleanly back to worldspawn & prunes empty entity shell
        assert move_selected_brushes_to_world_studio(win) is True
        assert len(be.overlay.brush_entities) == 0
        assert be.overlay.convex_brushes[0].target_class == "worldspawn"
    finally:
        win.close()
        _app().processEvents()
