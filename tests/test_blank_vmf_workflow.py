"""Blank VMF (Hammer Void) end-to-end tests & Hard Acceptance Gate (Stage 1C).

Verifies:
1. Persistent blank VMF writer (Windows/Linux path safety, no silent overwrite, valid srctools parse).
2. VIS-helper batch ops (place_vis_helper / delete_vis_helper) ACID commit, Undo, and VMF export.
3. Batch ops catalog stays strictly under the 6 KB inline budget.
4. GUI ``new_blank_vmf_action`` creates persistent VMF + sidecar and triggers open.
5. Hard Stage-1 Git-Checkpoint Acceptance Gate:
   Build a small watertight Empires test arena completely from 0 via MCP
   (floor, 4 walls, skybox ceiling, emp_info_params, 2 team spawns, lighting),
   verify Leak Radar transitions (NO_SEALING_GEOMETRY -> NO_ENTITIES -> SEALED_OK),
   verify dynamic bounds & Empires Commander Overview auto-growth, Save -> Close -> Reload,
   and run a real Source full compile (vbsp.exe + vvis.exe + vrad.exe via Wine) with
   exit code 0, 0 leaks, and a valid compiled .bsp!
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agent_batch_catalog import BATCH_OPS_CATALOG_BUDGET_BYTES, serialize_batch_ops_catalog
from core.scene.interfaces import SceneBounds
from core.scene.overlay import default_sidecar_path, save_overlay_sidecar
from core.scene.vmf_empires_params import read_vmf_empires_overview
from source.compiler import current_host_platform, resolve_vbsp_launcher
from source.game_paths import find_empires_game_dir, find_vbsp_executable, is_empires_game_dir
from source.vmf_scene import (
    DEFAULT_BLANK_VMF_SKYNAME,
    export_vmf_with_overlay,
    parse_vmf_file,
    summarize_vmf_structure,
    validate_blank_vmf_target_path,
    write_blank_vmf_file,
)
from tools.mcp_router import MapireMcpRouter

STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"


def _make_isolated_router(tmp_path: Path) -> MapireMcpRouter:
    return MapireMcpRouter(sessions_dir=tmp_path / "no_live_sessions")


def test_blank_vmf_writer_validation_and_no_silent_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "emp_scratch_test.vmf"
    res = write_blank_vmf_file(target, structural_grid_hu=16)
    assert res.vmf_path == target.resolve()
    assert res.vmf_path.is_file()
    assert res.sidecar_path is not None and res.sidecar_path.is_file()
    assert res.skyname == DEFAULT_BLANK_VMF_SKYNAME
    assert res.structural_grid_hu == 16

    # Valid srctools parse with 0 solids and 0 entities.
    parsed = parse_vmf_file(res.vmf_path)
    assert len(parsed.brushes) == 0
    assert len(parsed.entities) == 0
    assert str(parsed.spawn.get("skyname")) == DEFAULT_BLANK_VMF_SKYNAME

    # Must refuse silent overwrite unless overwrite=True.
    with pytest.raises(FileExistsError):
        write_blank_vmf_file(target, structural_grid_hu=32, overwrite=False)

    res2 = write_blank_vmf_file(target, skyname="empsky_day1", structural_grid_hu=32, overwrite=True)
    assert res2.structural_grid_hu == 32

    # Cross-platform filename guards (Windows reserved names & forbidden chars).
    for bad in ("CON.vmf", "nul.vmf", "aux", "COM1.vmf", "bad:name.vmf", "bad?map.vmf"):
        with pytest.raises(ValueError):
            validate_blank_vmf_target_path(tmp_path / bad)


def test_batch_ops_catalog_stays_under_budget_with_vis_helpers() -> None:
    compact = serialize_batch_ops_catalog(detail="compact")
    raw = json.dumps(compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(raw) <= BATCH_OPS_CATALOG_BUDGET_BYTES, f"Catalog exceeded budget: {len(raw)} B"

    q_res = serialize_batch_ops_catalog(query="vis_helper", detail="full")
    names = {op["op"] for op in q_res["ops"]}
    assert "place_vis_helper" in names
    assert "delete_vis_helper" in names


def test_place_and_delete_vis_helper_batch_ops_and_export(tmp_path: Path) -> None:
    router = _make_isolated_router(tmp_path)
    saves = tmp_path / "saves"
    created = router.call_tool(
        "mapire_load_or_generate",
        {"blank_vmf": True, "map_name": "emp_vis_test", "saves_root": str(saves), "structural_grid_hu": 16},
    )
    assert created["ok"] is True

    # Dry-run first (0 mutation).
    dry = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": True,
            "operations": [
                {
                    "op": "place_vis_helper",
                    "kind": "hint_plane",
                    "bounds_min": [-256, -256, 256],
                    "bounds_max": [256, 256, 320],
                    "label": "Main hint cap",
                },
                {
                    "op": "place_vis_helper",
                    "kind": "vis_blocker",
                    "bounds_min": [-64, -256, 0],
                    "bounds_max": [64, 256, 192],
                },
                {
                    "op": "place_vis_helper",
                    "kind": "func_viscluster",
                    "bounds_min": [-256, -256, 320],
                    "bounds_max": [256, 256, 512],
                },
            ],
        },
    )
    assert dry["ok"] is True
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    assert len(be.overlay.vis_helper_volumes) == 0

    # Commit atomically.
    committed = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": False,
            "operations": [
                {
                    "op": "place_vis_helper",
                    "volume_id": "vh_hint",
                    "kind": "hint_plane",
                    "bounds_min": [-256, -256, 256],
                    "bounds_max": [256, 256, 320],
                },
                {
                    "op": "place_vis_helper",
                    "volume_id": "vh_block",
                    "kind": "vis_blocker",
                    "bounds_min": [-64, -256, 0],
                    "bounds_max": [64, 256, 192],
                },
                {
                    "op": "place_vis_helper",
                    "volume_id": "vh_cluster",
                    "kind": "func_viscluster",
                    "bounds_min": [-256, -256, 320],
                    "bounds_max": [256, 256, 512],
                },
            ],
        },
    )
    assert committed["ok"] is True
    assert len(be.overlay.vis_helper_volumes) == 3

    # Export to VMF and verify VIS helpers materialized cleanly.
    exported_vmf = tmp_path / "emp_vis_test_mapire.vmf"
    rep = export_vmf_with_overlay(be.base_data.source_vmf_path, be.overlay, output_vmf_path=exported_vmf)
    assert rep.vis_helpers_added_count == 3
    summ = summarize_vmf_structure(exported_vmf)
    assert summ.world_brushes == 2  # hint_plane + vis_blocker
    assert any(cls == "func_viscluster" and cnt == 1 for cls, cnt in summ.entity_classnames_exact)

    # Delete one VIS helper via batch op.
    deleted = router.call_tool(
        "mapire_apply_scene_batch",
        {"dry_run": False, "operations": [{"op": "delete_vis_helper", "volume_id": "vh_block"}]},
    )
    assert deleted["ok"] is True
    assert [v.volume_id for v in be.overlay.vis_helper_volumes] == ["vh_cluster", "vh_hint"]


def test_gui_new_blank_vmf_action_creates_persistent_vmf_and_opens(tmp_path: Path) -> None:
    from ui.main_window_file_ops import new_blank_vmf_action
    from ui.workspace_coordinator import WorkspaceCoordinator

    coord = WorkspaceCoordinator()
    target = tmp_path / "gui_blank_arena.vmf"
    opened: list[Path] = []
    messages: list[str] = []

    class _FakeFileDialog:
        @staticmethod
        def getSaveFileName(*_a, **_kw):
            return (str(target), "Source VMF Maps (*.vmf)")

    class _FakeInputDialog:
        @staticmethod
        def getItem(*_a, **_kw):
            return ("32 HU", True)

    class _FakeStatusBar:
        def showMessage(self, msg: str, _ms: int = 0) -> None:
            messages.append(msg)

    fake_win = SimpleNamespace(
        _terrain_bridge=SimpleNamespace(running=False),
        io_busy=False,
        session=SimpleNamespace(is_vmf_overlay_mode=False),
        _confirm_discard_for_mode=lambda _m: True,
        _confirm_discard_if_dirty=lambda: True,
        _workspace=coord,
        open_vmf_scene=lambda p: opened.append(Path(p)),
        statusBar=lambda: _FakeStatusBar(),
    )

    out = new_blank_vmf_action(
        fake_win,  # type: ignore[arg-type]
        file_dialog_cls=_FakeFileDialog,
        input_dialog_cls=_FakeInputDialog,
    )
    assert out == target.resolve()
    assert target.is_file()
    assert default_sidecar_path(target).is_file()
    assert opened == [target.resolve()]
    assert any("32 HU" in m for m in messages)


def test_hard_acceptance_mcp_blank_vmf_arena_save_reload_and_real_wine_vbsp_vvis_vrad_compile(
    tmp_path: Path,
) -> None:
    """HARD STAGE-1 ACCEPTANCE GATE:
    Build a sealed arena completely from 0 via MCP -> verify Leak Radar progression ->
    verify dynamic bounds & Empires overview -> Save/Close/Reload -> real Wine vbsp+vvis+vrad compile!
    """
    router = _make_isolated_router(tmp_path)
    saves_root = tmp_path / "saves"
    game_dir = find_empires_game_dir()

    # ------------------------------------------------------------------
    # Step 0: Start from 0 (blank_vmf=True, 16 HU structural grid)
    # ------------------------------------------------------------------
    init_args: dict[str, object] = {
        "blank_vmf": True,
        "map_name": "emp_blank_arena_qa",
        "saves_root": str(saves_root),
        "structural_grid_hu": 16,
    }
    if game_dir is not None and is_empires_game_dir(game_dir):
        init_args["game_dir"] = str(game_dir)

    res0 = router.call_tool("mapire_load_or_generate", init_args)
    assert res0["ok"] is True
    assert res0["blank_vmf"] is True
    assert res0["workflow"] == "vmf_overlay"
    assert res0["structural_grid_hu"] == 16
    assert res0["sealing_solid_count"] == 0
    assert res0["entity_count"] == 0

    base_vmf = Path(res0["document_path"])
    assert base_vmf.is_file()
    assert default_sidecar_path(base_vmf).is_file()

    # Refuses silent overwrite when overwrite=False.
    with pytest.raises(FileExistsError):
        router.call_tool("mapire_load_or_generate", init_args)

    # Guardians on truly empty VMF: NOT green!
    g0 = router.call_tool("mapire_run_studio_guardians", {"include_clearance": False, "compact_inline": False})
    assert g0["leak_radar"]["code"] == "NO_SEALING_GEOMETRY"
    assert g0["leak_radar"]["has_leak"] is False
    assert g0["leak_radar"]["seal_verified"] is False
    assert g0["summary"]["seal_verified"] is False

    # ------------------------------------------------------------------
    # Step 1: Hammer Phase 1 — Structural Greybox (Floor, 4 Walls, Skybox Ceiling)
    # ------------------------------------------------------------------
    # Include slight float noise on north wall to prove 16-HU structural grid snapping works cleanly!
    phase1 = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": False,
            "run_guardians": True,
            "rollback_on_new_leaks_or_splitters": True,
            "operations": [
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_floor",
                    "target_class": "worldspawn",
                    "material": STOCK_CONCRETE,
                    "bounds_min": [-512, -512, -32],
                    "bounds_max": [512, 512, 0],
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_wall_north",
                    "target_class": "worldspawn",
                    "material": STOCK_CONCRETE,
                    "bounds_min": [-511.7, 480.3, 0.2],
                    "bounds_max": [512.2, 511.9, 320.1],
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_wall_south",
                    "target_class": "worldspawn",
                    "material": STOCK_CONCRETE,
                    "bounds_min": [-512, -512, 0],
                    "bounds_max": [512, -480, 320],
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_wall_east",
                    "target_class": "worldspawn",
                    "material": STOCK_CONCRETE,
                    "bounds_min": [480, -480, 0],
                    "bounds_max": [512, 480, 320],
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_wall_west",
                    "target_class": "worldspawn",
                    "material": STOCK_CONCRETE,
                    "bounds_min": [-512, -480, 0],
                    "bounds_max": [-480, 480, 320],
                },
                {
                    "op": "create_convex_brush",
                    "brush_id": "arena_sky_ceiling",
                    "target_class": "worldspawn",
                    "material": STOCK_SKY,
                    "bounds_min": [-512, -512, 320],
                    "bounds_max": [512, 512, 352],
                },
            ],
        },
    )
    assert phase1["ok"] is True

    # Dynamic bounds + topology + Empires Commander Overview all grew synchronously.
    topo = router.read_resource("mapire://scene/topology")
    assert topo["effective_bounds_hu"] == {
        "min_hu": [-512.0, -512.0, -32.0],
        "max_hu": [512.0, 512.0, 352.0],
    }
    assert topo["structural_grid_hu"] == 16
    assert topo["overview_bounds_aligned"] is True

    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None
    assert be.surface.bounds == SceneBounds(-512.0, 512.0, -512.0, 512.0, -32.0, 352.0)
    ov = read_vmf_empires_overview(be)
    assert ov.min_bounds_x <= -512.0 and ov.max_bounds_x >= 512.0
    assert ov.min_bounds_y >= 512.0 and ov.max_bounds_y <= -512.0

    # Leak Radar after sealing room with 0 entities: NO_ENTITIES + NOT green!
    g1 = router.call_tool("mapire_run_studio_guardians", {"include_clearance": False, "compact_inline": False})
    assert g1["leak_radar"]["code"] == "NO_ENTITIES"
    assert g1["leak_radar"]["has_leak"] is False
    assert g1["leak_radar"]["seal_verified"] is False
    assert g1["summary"]["seal_verified"] is False

    # ------------------------------------------------------------------
    # Step 2: Hammer Phase 2 — emp_info_params, 2 Team Spawns & Lighting
    # ------------------------------------------------------------------
    phase2 = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "dry_run": False,
            "run_guardians": True,
            "rollback_on_new_leaks_or_splitters": True,
            "operations": [
                {
                    "op": "place_entity",
                    "classname": "emp_info_params",
                    "origin": [0, 0, 128],
                    "keyvalues": {
                        "AllowedTeams": "0",
                        "ImpReinf": "200",
                        "NFReinf": "200",
                        "ImpRes": "400",
                        "NFRes": "400",
                        "commander": "0",
                    },
                },
                {
                    "op": "place_entity",
                    "classname": "emp_info_player_imp",
                    "origin": [-256, 0, 32],
                    "angles": [0, 0, 0],
                },
                {
                    "op": "place_entity",
                    "classname": "emp_info_player_nf",
                    "origin": [256, 0, 32],
                    "angles": [0, 180, 0],
                },
                {
                    "op": "place_entity",
                    "classname": "light",
                    "origin": [0, 0, 240],
                    "keyvalues": {"_light": "255 245 230 350"},
                },
                {
                    "op": "set_atmosphere",
                    "skyname": DEFAULT_BLANK_VMF_SKYNAME,
                    "sun_pitch": -45,
                    "sun_yaw": 135,
                    "sun_light": "255 244 220 550",
                    "ambient_light": "150 175 205 220",
                    "fog_color": "180 195 210",
                    "fog_start": 2048,
                    "fog_end": 16384,
                    "farz": 65536,
                },
            ],
        },
    )
    assert phase2["ok"] is True

    # Live Leak Radar is NOW GREEN (SEALED_OK, 0 leaks, 0 VIS splitters)!
    g2 = router.call_tool("mapire_run_studio_guardians", {"include_clearance": False, "compact_inline": False})
    assert g2["leak_radar"]["code"] == "SEALED_OK"
    assert g2["leak_radar"]["has_leak"] is False
    assert g2["leak_radar"]["seal_verified"] is True
    assert g2["summary"]["seal_verified"] is True
    assert g2["summary"]["vis_splitter_count"] == 0
    assert g2["summary"]["total_issues"] == 0

    # ------------------------------------------------------------------
    # Step 3: Save -> Close -> Reload parity
    # ------------------------------------------------------------------
    save_overlay_sidecar(be.overlay, default_sidecar_path(base_vmf))
    router._session._coordinator.close_vmf_scene()
    assert router._session._coordinator.session.is_vmf_overlay_mode is False

    reopened = router._headless_open_vmf(str(base_vmf), game_dir=str(game_dir) if game_dir else None)
    assert reopened["ok"] is True
    be2 = router._session._coordinator.session.scene_controller.vmf_backend
    assert be2 is not None
    assert len(be2.overlay.convex_brushes) == 6
    assert be2.overlay.structural_grid_hu == 16
    assert be2.surface.bounds == SceneBounds(-512.0, 512.0, -512.0, 512.0, -32.0, 352.0)

    g3 = router.call_tool("mapire_run_studio_guardians", {"include_clearance": False, "compact_inline": False})
    assert g3["leak_radar"]["code"] == "SEALED_OK"
    assert g3["summary"]["seal_verified"] is True

    # ------------------------------------------------------------------
    # Step 4: Real Source Engine Full Compile (vbsp.exe + vvis.exe + vrad.exe)
    # ------------------------------------------------------------------
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game_dir not installed on this host")
    vbsp = find_vbsp_executable(game_dir)
    if vbsp is None:
        pytest.skip("vbsp.exe not installed on this host")
    launcher = resolve_vbsp_launcher(vbsp, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Wine/compiler launcher unavailable: {launcher.diagnostic_message}")

    comp_stage = tmp_path / "compile_out"
    comp_res = router.call_tool(
        "mapire_audit_and_compile",
        {
            "profile": "FAST_HDR",
            "run_compile": True,
            "output_dir": str(comp_stage),
        },
    )
    assert comp_res["ok"] is True
    comp = comp_res["compile"]
    assert comp["executed"] is True, comp
    assert comp["succeeded"] is True, comp
    assert comp["return_code"] == 0, comp
    assert comp["leak_pointfile_present"] is False, comp
    assert comp["lighting_requested"] is True, comp
    assert comp["vvis_ran"] is True, comp
    assert comp["vrad_ran"] is True, comp
    bsp_path = Path(comp["bsp_path"])
    assert bsp_path.is_file() and bsp_path.stat().st_size > 4096
    assert comp["bsp_budget"] is not None and comp["bsp_budget"]["ok"] is True
