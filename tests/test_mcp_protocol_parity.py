"""Paket C regression tests: MCP protocol maturity, live/headless parity, off-GUI GLB compile, and progress heartbeats."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, TypeVar

from PIL import Image
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    Faction,
    ProjectState,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
)
from core.collision_validation import ERR_GLB_COLLISION_CONCAVE_HULL
from core.live_bridge_protocol import ERR_LOCKED_BY_USER, SESSIONS_DIR_ENV_VAR
from source.compiler import CompileStage
from source.export_and_compile_service import ExportAndCompileService
from tests.test_direct_glb_import import _build_archway_glb, _make_mock_studiomdl_runner
from tools import mapire_mcp
from tools.mapire_mcp import (
    ALL_TOOL_NAMES,
    MapireMcpServer,
    PAYLOAD_MODE_ENV_VAR,
    PROMPT_NAMES,
    SERVER_INSTRUCTIONS,
)
from tools.mcp_router import MapireMcpRouter
from tools.mcp_warm_session import WarmMapireSession
from ui.main_window import MainWindow
from ui.project_controller import ProjectController
from ui.workspace_coordinator import WorkspaceCoordinator

T = TypeVar("T")

_SIMPLE_SEALED_VMF = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_05"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "1"
\t\t\t"plane" "(-1024 1024 0) (1024 1024 0) (1024 -1024 0)"
\t\t\t"material" "CONCRETE/CONCRETEFLOOR001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "2"
\t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "3"
\t\t\t"plane" "(-1024 1024 0) (-1024 -1024 0) (-1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "4"
\t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "5"
\t\t\t"plane" "(1024 1024 0) (-1024 1024 0) (-1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "6"
\t\t\t"plane" "(-1024 -1024 0) (1024 -1024 0) (1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
}
entity
{
\t"id" "10"
\t"classname" "info_player_start"
\t"origin" "0 0 32"
\t"angles" "0 0 0"
}
"""


def _ensure_qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _flat_state(name: str = "emp_paket_c") -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name=name,
            seed=19,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            be_base=Base(Faction.BE, -2400.0, 0.0, radius_hu=768.0),
            nf_base=Base(Faction.NF, 2400.0, 0.0, radius_hu=768.0),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=TerrainSettings(
                style=TerrainStyle.HIGHLANDS,
                wall_shape=WallShape.CLIFF,
                tree_amount=0.0,
                rock_amount=0.0,
                bush_amount=0.0,
                field_tree_amount=0.0,
            ),
        )
    )


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 15.0) -> T:
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for live TCP worker while pumping Qt event loop")
    t.join(timeout=1.0)
    app.processEvents()
    if "error" in box:
        raise box["error"]
    return box["value"]


def _make_headless_router(tmp_path: Path) -> MapireMcpRouter:
    return MapireMcpRouter(
        session=WarmMapireSession(),
        sessions_dir=tmp_path / "empty_sessions",
        default_execution_mode="headless",
        use_catalog_disk_cache=False,
    )


# ------------------------------------------------------------------ C1: Protocol Maturity


def test_c1_initialize_instructions_annotations_templates_and_prompts(tmp_path: Path) -> None:
    router = _make_headless_router(tmp_path)
    srv = MapireMcpServer(router=router)
    try:
        init = srv.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
        )
        assert init is not None
        res = init["result"]
        assert res["capabilities"]["prompts"] == {"listChanged": False}
        instr = res["instructions"]
        assert instr == SERVER_INSTRUCTIONS
        lines = [ln for ln in instr.splitlines() if ln.strip()]
        assert 10 <= len(lines) <= 20
        for token in ("farz >= 49152", "sky_camera", "dry_run", "mapire_apply_scene_batch", "mapire_sample_surface"):
            assert token in instr

        # Tool annotations on all 20 tools
        tlist = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert tlist is not None
        tools = {t["name"]: t for t in tlist["result"]["tools"]}
        assert set(tools.keys()) == ALL_TOOL_NAMES
        for name, tdef in tools.items():
            ann = tdef.get("annotations")
            assert isinstance(ann, dict), f"Missing annotations on {name}"
            for key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
                assert isinstance(ann.get(key), bool), f"Missing bool {key} on {name}"
            assert ann["openWorldHint"] is False

        for ro_tool in (
            "mapire_bridge_status",
            "mapire_get_live_context",
            "mapire_get_scene_and_pockets",
            "mapire_probe_tactics_and_vehicle",
            "mapire_run_studio_guardians",
            "mapire_simulate_io_logic",
            "mapire_sample_surface",
            "mapire_capture_live_views",
        ):
            assert tools[ro_tool]["annotations"]["readOnlyHint"] is True
            assert tools[ro_tool]["annotations"]["destructiveHint"] is False
        for dest_tool in ("mapire_apply_scene_batch", "mapire_load_or_generate", "mapire_patch_bsp_entities"):
            assert tools[dest_tool]["annotations"]["destructiveHint"] is True
            assert tools[dest_tool]["annotations"]["readOnlyHint"] is False

        # Resource templates include tag, detail, limit and scene/objects
        tpls = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/templates/list", "params": {}})
        assert tpls is not None
        uris = [t["uriTemplate"] for t in tpls["result"]["resourceTemplates"]]
        cat_tpl = next(u for u in uris if u.startswith("mapire://catalog/{kind}"))
        assert "tag={tag}" in cat_tpl and "detail={detail}" in cat_tpl and "limit={limit}" in cat_tpl
        assert any(u.startswith("mapire://scene/objects?") for u in uris)

        # Prompts list & get
        plist = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "prompts/list", "params": {}})
        assert plist is not None
        pnames = {p["name"] for p in plist["result"]["prompts"]}
        assert pnames == PROMPT_NAMES
        assert pnames == {
            "blank_vmf_hammer_workflow",
            "clean_canvas_alpine_stage",
            "leak_and_vis_triage",
            "io_and_clearance_audit",
        }

        for pname, args in (
            ("blank_vmf_hammer_workflow", {"map_name": "emp_test_void", "structural_grid_hu": "32"}),
            ("clean_canvas_alpine_stage", {"map_name": "emp_alpine_c", "seed": "77"}),
            ("leak_and_vis_triage", {"vehicle": "be_heavy", "focus_sector": "C4"}),
            ("io_and_clearance_audit", {"vehicle": "nf_apc", "horizon_sec": "90", "build_check_building": "barracks"}),
        ):
            pget = srv.handle_message(
                {"jsonrpc": "2.0", "id": 5, "method": "prompts/get", "params": {"name": pname, "arguments": args}}
            )
            assert pget is not None and "result" in pget
            msgs = pget["result"]["messages"]
            assert len(msgs) == 1 and msgs[0]["role"] == "user"
            assert msgs[0]["content"]["type"] == "text"
            for val in args.values():
                assert str(val) in msgs[0]["content"]["text"]

        # Error handling on unknown/invalid prompts/get
        bad_p = srv.handle_message({"jsonrpc": "2.0", "id": 6, "method": "prompts/get", "params": {"name": "no_such_prompt"}})
        assert bad_p is not None and bad_p["error"]["code"] == -32602
        bad_args = srv.handle_message(
            {"jsonrpc": "2.0", "id": 7, "method": "prompts/get", "params": {"name": "leak_and_vis_triage", "arguments": "nope"}}
        )
        assert bad_args is not None and bad_args["error"]["code"] == -32602
    finally:
        srv.dispose()


def test_c1_payload_modes_and_load_or_generate_mode_enum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    router = _make_headless_router(tmp_path)
    try:
        # 1) mode='blank_vmf' & mode='open' & mode='clean_canvas' & invalid mode
        blank_vmf = tmp_path / "mode_blank.vmf"
        r_blank = router.call_tool(
            "mapire_load_or_generate",
            {"mode": "blank_vmf", "export_vmf_path": str(blank_vmf), "structural_grid_hu": 32},
        )
        assert r_blank["ok"] is True
        assert r_blank["blank_vmf"] is True
        assert r_blank["structural_grid_hu"] == 32
        assert blank_vmf.is_file()

        r_open = router.call_tool("mapire_load_or_generate", {"mode": "open", "project_path": str(blank_vmf)})
        assert r_open["ok"] is True
        assert r_open["workflow"] == "vmf_overlay"

        with pytest.raises(ValueError, match="project_path is required"):
            router.call_tool("mapire_load_or_generate", {"mode": "open"})

        with pytest.raises(ValueError, match="Unsupported mode"):
            router.call_tool("mapire_load_or_generate", {"mode": "totally_invalid"})

        r_gen = router.call_tool(
            "mapire_load_or_generate",
            {"mode": "generate", "archetype": "highlands", "seed": 11, "width_hu": 4096.0, "height_hu": 4096.0, "target_mode": "procedural"},
        )
        assert r_gen["ok"] is True

        # 2) Payload modes: dual (default), text_only (via capability), compact_text (via env var)
        srv_dual = MapireMcpServer(router=router)
        dual_resp = srv_dual.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mapire_get_live_context", "arguments": {}}}
        )
        assert dual_resp is not None
        assert "structuredContent" in dual_resp["result"]
        assert json.loads(dual_resp["result"]["content"][0]["text"]) == dual_resp["result"]["structuredContent"]

        # Capability negotiation -> text_only omits structuredContent (halves wire bytes)
        srv_dual.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"capabilities": {"experimental": {"mapire": {"payloadMode": "text_only"}}}},
            }
        )
        assert srv_dual.payload_mode == "text_only"
        txt_resp = srv_dual.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mapire_get_live_context", "arguments": {}}}
        )
        assert txt_resp is not None
        assert "structuredContent" not in txt_resp["result"]
        assert json.loads(txt_resp["result"]["content"][0]["text"])["ok"] is True

        # Env var -> compact_text keeps full structuredContent while shrinking large text block
        monkeypatch.setenv(PAYLOAD_MODE_ENV_VAR, "compact_text")
        srv_cmp = MapireMcpServer(router=router)
        assert srv_cmp.payload_mode == "compact_text"
        cmp_resp = srv_cmp.handle_message(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mapire_get_live_context", "arguments": {"full_snapshot": True}}}
        )
        assert cmp_resp is not None
        assert "structuredContent" in cmp_resp["result"]
        txt_obj = json.loads(cmp_resp["result"]["content"][0]["text"])
        assert txt_obj["structured"] is True
        assert len(cmp_resp["result"]["content"][0]["text"]) < len(json.dumps(cmp_resp["result"]["structuredContent"]))
    finally:
        router.dispose()


# ------------------------------------------------------------------ C2: Headless VMF Capture & Visual Sheet


def test_c2_headless_vmf_capture_and_visual_sheet(tmp_path: Path) -> None:
    router = _make_headless_router(tmp_path)
    srv = MapireMcpServer(router=router)
    try:
        vmf_path = tmp_path / "headless_vis.vmf"
        vmf_path.write_text(_SIMPLE_SEALED_VMF, encoding="utf-8")
        opened = router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})
        assert opened["ok"] is True and opened["workflow"] == "vmf_overlay"

        # Add a brush and entity so VMF overlay has concrete geometry
        batch = router.call_tool(
            "mapire_apply_scene_batch",
            {
                "operations": [
                    {
                        "op": "create_convex_brush",
                        "brush_id": "vmf_bunker",
                        "bounds_min": [-192, -192, 0],
                        "bounds_max": [192, 192, 128],
                        "material": "concrete/concretewall002a",
                    },
                    {"op": "place_entity", "classname": "info_player_start", "origin": [256, 0, 32]},
                ]
            },
        )
        assert batch["ok"] is True

        # 1) Headless capture in vmf_overlay mode (ref target + z_cutaway)
        cap = router.call_tool(
            "mapire_capture_live_views",
            {
                "include_current_view": True,
                "cameras": [{"ref": {"kind": "convex_brush", "item_id": "vmf_bunker"}}],
                "z_cutaway": {"enabled": True, "cut_z_hu": 96.0},
                "width": 384,
                "height": 216,
                "output_dir": str(tmp_path / "vmf_caps"),
            },
        )
        assert cap["ok"] is True
        assert cap["workflow"] == "vmf_overlay"
        assert cap["view_count"] == 2
        assert cap["views"][1]["resolved_from"] == "ref:convex_brush:vmf_bunker"
        for view in cap["views"]:
            p = Path(view["png_path"])
            assert p.is_file()
            with Image.open(p) as im:
                assert im.size == (384, 216)

        # 2) Headless 2x2 visual contact sheet in vmf_overlay mode + inline JPEG block
        sheet_png = tmp_path / "vmf_sheet.png"
        sheet_resp = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "mapire_render_visual_sheet",
                    "arguments": {
                        "output_png": str(sheet_png),
                        "panel_width": 360,
                        "panel_height": 200,
                        "return_inline_images": True,
                    },
                },
            }
        )
        assert sheet_resp is not None
        sc = sheet_resp["result"]["structuredContent"]
        assert sc["ok"] is True
        assert sc["workflow"] == "vmf_overlay"
        assert sc["brush_count"] == 1
        assert len(sc["cameras_used"]) == 4
        assert sheet_png.is_file()
        with Image.open(sheet_png) as im:
            assert im.size == (720, 434)
        blocks = sheet_resp["result"]["content"]
        assert len(blocks) == 2 and blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/jpeg"
    finally:
        srv.dispose()


# ------------------------------------------------------------------ C2: Live Batch FGD Guardians + Off-GUI Live Compile


def test_c2_live_batch_fgd_guardians_and_off_gui_live_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _ensure_qapp()
    sessions_dir = tmp_path / "live_c2_sessions"
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf_path = tmp_path / "live_c2.vmf"
    vmf_path.write_text(_SIMPLE_SEALED_VMF, encoding="utf-8")

    st = _flat_state("emp_live_c2")
    tr = generate_terrain(st)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    router = MapireMcpRouter(sessions_dir=sessions_dir, use_catalog_disk_cache=False)
    try:
        assert win.open_workspace_file(vmf_path, interactive_bsp=False, check_dirty=False) is True
        if win._vmf_presenter.io_running:
            win._vmf_presenter.wait_for_io()
        app.processEvents()

        # 1) Live batch with run_guardians=True attaches FGD schema findings on BOTH dry_run and commit!
        # Placing a @SolidClass ('func_door') as a point entity has 0 solids -> deterministic FGD schema finding.
        rev_before = int(win.session.scene_revision)
        dry_fgd = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "operations": [{"op": "place_entity", "classname": "func_door", "origin": [64, 64, 32]}],
                    "dry_run": True,
                    "run_guardians": True,
                },
            ),
        )
        assert dry_fgd["ok"] is True
        assert dry_fgd["execution_mode"] == "live_gui"
        assert dry_fgd["dry_run"] is True
        assert "_batch_fgd_schema_inputs" not in dry_fgd
        assert dry_fgd["guardians"]["summary"]["fgd_schema_issue_count"] >= 1
        assert dry_fgd["guardians"]["fgd_schema_issues"]
        assert int(win.session.scene_revision) == rev_before
        assert win.session.is_dirty is False

        commit_fgd = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "operations": [{"op": "place_entity", "classname": "func_door", "origin": [64, 64, 32]}],
                    "run_guardians": True,
                },
            ),
        )
        assert commit_fgd["ok"] is True
        assert commit_fgd["execution_mode"] == "live_gui"
        assert "_batch_fgd_schema_inputs" not in commit_fgd
        assert commit_fgd["guardians"]["summary"]["fgd_schema_issue_count"] >= 1
        assert commit_fgd["guardians"]["fgd_schema_issues"]
        assert win.session.is_dirty is True
        rev_after_edit = int(win.session.scene_revision)

        # 2) Live mapire_audit_and_compile(run_compile=True) executes off-GUI without calling live GUI compile!
        fake_game = tmp_path / "fake_empires"
        fake_game.mkdir()
        (fake_game / "gameinfo.txt").write_text('"GameInfo"\n{\n\tgame "Empires"\n}\n', encoding="utf-8")
        fake_vbsp = tmp_path / "vbsp.exe"
        fake_vbsp.write_bytes(b"MZ")
        win.workspace.set_game_dir(fake_game)
        app.processEvents()

        gui_compile_calls = 0

        def _forbid_gui_compile(*_a: Any, **_kw: Any) -> Any:
            nonlocal gui_compile_calls
            gui_compile_calls += 1
            raise AssertionError("Live GUI WorkspaceCoordinator must NEVER execute compile on the main thread!")

        monkeypatch.setattr(win.workspace, "execute_compile_job", _forbid_gui_compile)
        fake_res = SimpleNamespace(launcher=(), wine_executable=None, command_prefix=(), ready=True, reason="")
        monkeypatch.setattr(
            ExportAndCompileService,
            "validate_compile_toolchain",
            lambda _self, *_a, **_kw: (fake_res, None, None),
        )

        off_gui_calls: list[dict[str, Any]] = []
        orig_find_vbsp = WorkspaceCoordinator.find_vbsp_executable

        def _mock_find_vbsp(self_coord: WorkspaceCoordinator, gd: Path | None = None) -> Path | None:
            if self_coord is win.workspace:
                return orig_find_vbsp(self_coord, gd)
            return fake_vbsp

        def _mock_off_gui_exec(self_coord: WorkspaceCoordinator, job: Any) -> tuple[Any, Any]:
            assert self_coord is not win.workspace
            # Verify the off-GUI coordinator received the UNSAVED live overlay entity AND exported it to the staged VMF!
            be = self_coord.session.scene_controller.vmf_backend
            staged_vmf = Path(job.vbsp_request.input_vmf_path)
            assert staged_vmf.is_file()
            if be is not None:
                assert any(e.classname == "func_door" for e in be.overlay.added_entities)
                assert '"func_door"' in staged_vmf.read_text(encoding="utf-8")
            out_bsp = staged_vmf.with_suffix(".bsp")
            out_bsp.write_bytes(b"VBSP_FAKE")
            off_gui_calls.append({"staged_vmf": str(staged_vmf), "is_vmf": be is not None})
            cr = SimpleNamespace(
                output_bsp_path=out_bsp,
                stage=CompileStage.OUTPUT_VALIDATION,
                return_code=0,
                leak_pointfile_path=None,
                stdout="portalclusters 12\nbuildfacelights done\n",
                performance_report=None,
                diagnostics=(),
            )
            executed = SimpleNamespace(compile_result=cr)
            summary = SimpleNamespace(succeeded=True, status_message="Compile OK", error_headline=None)
            return executed, summary

        monkeypatch.setattr(WorkspaceCoordinator, "find_vbsp_executable", _mock_find_vbsp)
        monkeypatch.setattr(WorkspaceCoordinator, "execute_compile_job", _mock_off_gui_exec)
        monkeypatch.setattr("tools.mcp_parity_ops._measure_bsp_dict", lambda bsp, ok: {"ok": True, "warnings": [], "usages": {}})

        # Fast audit (run_compile=False) skips off-GUI compile
        audit_only = _run_while_pumping_qt(
            app,
            lambda: router.call_tool("mapire_audit_and_compile", {"run_compile": False, "profile": "FAST_HDR"}),
        )
        assert audit_only["ok"] is True
        assert audit_only["execution_mode"] == "live_gui"
        assert audit_only["compile"]["executed"] is False
        assert "_compile_snapshot" not in audit_only
        assert len(off_gui_calls) == 0

        # Full live compile (run_compile=True) executes off-GUI with exact unsaved overlay state
        compile_res = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_audit_and_compile",
                {"run_compile": True, "profile": "FAST_HDR", "output_dir": str(tmp_path / "live_compile_out")},
            ),
        )
        assert compile_res["ok"] is True
        assert compile_res["execution_mode"] == "live_gui"
        assert compile_res["compile_executed_off_gui"] is True
        assert "_compile_snapshot" not in compile_res
        assert compile_res["compile"]["executed"] is True
        assert compile_res["compile"]["succeeded"] is True
        assert compile_res["compile"]["vvis_ran"] is True
        assert compile_res["compile"]["vrad_ran"] is True
        assert Path(compile_res["compile"]["bsp_path"]).is_file()
        assert gui_compile_calls == 0
        assert len(off_gui_calls) == 1
        # Live Studio dirty state & revision remain untouched!
        assert win.session.is_dirty is True
        assert int(win.session.scene_revision) == rev_after_edit

        # 3) Procedural live off-GUI compile parity too!
        win.close_vmf_scene(check_dirty=False)
        app.processEvents()
        proc_compile = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_audit_and_compile",
                {"run_compile": True, "profile": "FAST_DRAFT", "output_dir": str(tmp_path / "live_proc_compile")},
            ),
        )
        assert proc_compile["ok"] is True
        assert proc_compile["execution_mode"] == "live_gui"
        assert proc_compile["workflow"] == "procedural"
        assert proc_compile["compile_executed_off_gui"] is True
        assert proc_compile["compile"]["executed"] is True
        assert proc_compile["compile"]["succeeded"] is True
        assert Path(proc_compile["compile"]["bsp_path"]).is_file()
        assert gui_compile_calls == 0
        assert len(off_gui_calls) == 2 and off_gui_calls[1]["is_vmf"] is False
    finally:
        router.dispose()
        win.close()
        app.processEvents()


# ------------------------------------------------------------------ C3: Off-GUI Live GLB Compile & Progress Notifications


def test_c3_live_glb_compile_off_gui_and_lock_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _ensure_qapp()
    sessions_dir = tmp_path / "live_c3_sessions"
    cache_root = tmp_path / "c3_glb_cache"
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    good_glb = tmp_path / "c3_gate.glb"
    bad_glb = tmp_path / "c3_bad.glb"
    good_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=False))
    bad_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=True))

    st = _flat_state("emp_live_c3")
    tr = generate_terrain(st)
    ctrl = ProjectController(st)
    ctrl.replace_terrain(tr)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]

    # Trap GUI main-thread GLB compilation: MUST NEVER be called when routed through MCP!
    def _forbid_gui_glb_compile(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Live Studio GUI thread must NEVER invoke compile_glb_to_mprefab during MCP calls!")

    monkeypatch.setattr(win._mprefab_service, "compile_glb_to_mprefab", _forbid_gui_glb_compile)

    router = MapireMcpRouter(
        sessions_dir=sessions_dir,
        use_catalog_disk_cache=False,
        glb_compile_runner=_make_mock_studiomdl_runner(0x55667788),
    )
    try:
        app.processEvents()

        # 1) audit_only rejects bad concave GLB completely off-GUI
        aud = _run_while_pumping_qt(
            app,
            lambda: router.call_tool("mapire_import_glb", {"glb_path": str(bad_glb), "audit_only": True}),
        )
        assert aud["ok"] is False
        assert aud["execution_mode"] == "live_gui"
        assert aud["audited_off_gui"] is True
        assert aud["error_code"] == ERR_GLB_COLLISION_CONCAVE_HULL

        # 2) mapire_import_glb compiles off-GUI, then registers & places in Live Studio
        imp = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_import_glb",
                {
                    "glb_path": str(good_glb),
                    "cache_root": str(cache_root),
                    "place": True,
                    "x": 128.0,
                    "y": -64.0,
                    "scale": 1.25,
                    "carve_pocket": False,
                    "mirror": False,
                },
            ),
        )
        assert imp["ok"] is True
        assert imp["execution_mode"] == "live_gui"
        assert imp["compiled_off_gui"] is True
        assert imp["placement"]["ok"] is True
        assert imp["placement"]["scale"] == 1.25
        assert len(ctrl.state.mprefab_instances) == 1

        # 3) mapire_place_or_hot_reload_mprefab with direct .glb compiles off-GUI
        placed = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_place_or_hot_reload_mprefab",
                {
                    "mprefab_path": str(good_glb),
                    "x": -256.0,
                    "y": 128.0,
                    "scale": 0.80,
                    "carve_pocket": False,
                    "mirror": False,
                },
            ),
        )
        assert placed["ok"] is True
        assert placed["execution_mode"] == "live_gui"
        assert placed["compiled_off_gui"] is True
        assert placed["scale"] == 0.80
        assert len(ctrl.state.mprefab_instances) == 2

        # 4) mapire_apply_scene_batch with .glb precompiles off-GUI (commit + invalid dry_run)
        batch_ok = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "operations": [
                        {"op": "place_mprefab", "glb_path": str(good_glb), "origin": [0.0, 256.0, 0.0], "carve_pocket": False, "mirror": False}
                    ],
                },
            ),
        )
        assert batch_ok["ok"] is True
        assert batch_ok["execution_mode"] == "live_gui"
        assert batch_ok["compiled_off_gui"] is True
        assert len(ctrl.state.mprefab_instances) == 3

        batch_bad = _run_while_pumping_qt(
            app,
            lambda: router.call_tool(
                "mapire_apply_scene_batch",
                {
                    "dry_run": True,
                    "operations": [{"op": "place_mprefab", "glb_path": str(bad_glb), "origin": [0.0, 0.0, 0.0]}],
                },
            ),
        )
        assert batch_bad["ok"] is False
        assert batch_bad["dry_run"] is True
        assert batch_bad["compiled_off_gui"] is True
        assert batch_bad["error_code"] == ERR_GLB_COLLISION_CONCAVE_HULL

        # 5) Studio [Lock] STILL blocks live mutating mapire_import_glb
        win.live_bridge.set_studio_locked(True)
        locked = _run_while_pumping_qt(
            app,
            lambda: router.call_tool("mapire_import_glb", {"glb_path": str(good_glb), "cache_root": str(cache_root)}),
        )
        assert locked["ok"] is False
        assert locked["error_code"] == ERR_LOCKED_BY_USER
    finally:
        win.live_bridge.set_studio_locked(False)
        win._mprefab_prefetcher.wait_for_idle(5000)
        router.dispose()
        win.close()
        app.processEvents()


def test_c3_mcp_progress_notifications_over_stdio_and_lsp_framing(tmp_path: Path) -> None:
    router = _make_headless_router(tmp_path)
    orig_call = router.call_tool

    def _slow_heavy_call(name: str, args: Any) -> dict[str, Any]:
        if name == "mapire_audit_and_compile":
            time.sleep(0.11)
            return {"ok": True, "execution_mode": "headless_warm", "compile": {"executed": True, "succeeded": True}}
        return orig_call(name, args)

    router.call_tool = _slow_heavy_call  # type: ignore[method-assign]
    srv = MapireMcpServer(router=router, progress_interval_s=0.025)
    try:
        # 1) JSONL stdio framing: heavy tool with _meta.progressToken emits start + heartbeat + completion BEFORE response
        req_stream = (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 101,
                    "method": "tools/call",
                    "params": {
                        "name": "mapire_audit_and_compile",
                        "arguments": {"run_compile": True},
                        "_meta": {"progressToken": "tok-compile-1"},
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 102,
                    "method": "tools/call",
                    "params": {
                        "name": "mapire_bridge_status",
                        "arguments": {},
                        "_meta": {"progressToken": "tok-fast-ignored"},
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 103,
                    "method": "tools/call",
                    "params": {"name": "mapire_audit_and_compile", "arguments": {"run_compile": True}},
                }
            )
            + "\n"
        ).encode("utf-8")
        out_buf = io.BytesIO()
        assert mapire_mcp.serve_stdio(io.BytesIO(req_stream), out_buf, server=srv) == 0
        frames = [json.loads(ln) for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]

        idx_resp_101 = next(i for i, f in enumerate(frames) if f.get("id") == 101)
        notes_101 = [f for f in frames[:idx_resp_101] if f.get("method") == "notifications/progress"]
        assert len(notes_101) >= 3  # started (0), >= 1 heartbeat, completed (total=progress)
        progress_vals = [n["params"]["progress"] for n in notes_101]
        assert progress_vals[0] == 0
        assert progress_vals == sorted(progress_vals) and len(set(progress_vals)) == len(progress_vals)
        assert all(n["params"]["progressToken"] == "tok-compile-1" for n in notes_101)
        assert notes_101[-1]["params"]["total"] == notes_101[-1]["params"]["progress"]

        # No progress notifications after id=101 (fast tool id=102 and no-token id=103 emit 0)
        later_notes = [f for f in frames[idx_resp_101 + 1 :] if f.get("method") == "notifications/progress"]
        assert later_notes == []
        assert any(f.get("id") == 102 and f["result"]["structuredContent"]["ok"] is True for f in frames)
        assert any(f.get("id") == 103 and f["result"]["structuredContent"]["ok"] is True for f in frames)

        # 2) Content-Length (LSP) framing with integer progressToken
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 201,
                "method": "tools/call",
                "params": {
                    "name": "mapire_audit_and_compile",
                    "arguments": {"run_compile": True},
                    "_meta": {"progressToken": 42},
                },
            }
        ).encode("utf-8")
        lsp_in = io.BytesIO(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        lsp_out = io.BytesIO()
        assert mapire_mcp.serve_stdio(lsp_in, lsp_out, server=srv) == 0

        # Parse all Content-Length frames cleanly (verifies thread-safe non-interleaved writes)
        parsed_lsp: list[dict[str, Any]] = []
        reader = io.BytesIO(lsp_out.getvalue())
        while True:
            msg, framing = mapire_mcp._read_msg(reader)
            if msg is None:
                break
            assert framing == "lsp"
            parsed_lsp.append(msg)
        assert parsed_lsp[-1]["id"] == 201
        lsp_notes = [m for m in parsed_lsp[:-1] if m.get("method") == "notifications/progress"]
        assert len(lsp_notes) >= 3
        assert all(m["params"]["progressToken"] == 42 for m in lsp_notes)
    finally:
        srv.dispose()
