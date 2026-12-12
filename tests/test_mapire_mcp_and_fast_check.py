"""Tests for native ``tools/mapire_mcp.py`` MCP server and ``tools/fast_check.py`` two-stage gate."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from PIL import Image
import pytest

from tools import fast_check, mapire_mcp

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TOOL_NAMES = {
    "mapire_load_or_generate",
    "mapire_get_scene_and_pockets",
    "mapire_place_or_hot_reload_mprefab",
    "mapire_render_visual_sheet",
    "mapire_audit_and_compile",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic_wall_mprefab(tmp_path: Path, asset_id: str = "studio_wall_01") -> Path:
    model_rel = f"models/mapire_custom/{asset_id}/{asset_id}.mdl"
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": "prefab",
        "scale": {"mode": "metric", "hu_per_blender_unit": 39.3700787},
        "bounds_hu": {"min": [-48.0, -256.0, -40.0], "max": [48.0, 256.0, 192.0], "size": [96.0, 512.0, 232.0]},
        "ground_origin_hu": [0.0, 0.0, 0.0],
        "model_path": model_rel,
        "surfaceprop": "concrete",
        "geometry": {"triangle_count": 32, "lod0_vertices": 64, "material_count": 1, "mdl_version": 48, "mdl_checksum": 42},
        "collision": {"mode": "concave", "solid_count": 1, "auto_generated": False, "phy_concave_flag": True, "surfaceprop": "concrete"},
        "materials": [],
        "pak_files": [model_rel],
        "vis_blockers": [
            {
                "name": "vis_core",
                "material": "tools/toolsnodraw",
                "min_hu": [-40.0, -240.0, 0.0],
                "max_hu": [40.0, 240.0, 176.0],
                "size_hu": [80.0, 480.0, 176.0],
            }
        ],
        "zones": [
            {
                "name": "comm_restrict_core",
                "zone_type": "comm_restrict",
                "min_hu": [-48.0, -256.0, 0.0],
                "max_hu": [48.0, 256.0, 192.0],
                "size_hu": [96.0, 512.0, 192.0],
                "vertices_hu": [],
            }
        ],
    }
    out = tmp_path / f"{asset_id}.mprefab"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        zf.writestr(f"game/{model_rel}", b"IDST" + b"\x00" * 240)
    return out


# ------------------------------------------------------------------ Ratchet & Fast-Check Tests


def test_mapire_mcp_stays_strictly_under_800_lines() -> None:
    mcp_path = REPO_ROOT / "tools" / "mapire_mcp.py"
    line_count = len(mcp_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 800, f"tools/mapire_mcp.py has {line_count} lines (must stay < 800)"


def test_fast_check_resolves_graphify_affected_targets_and_always_includes_boundaries(tmp_path: Path) -> None:
    # 1) Deterministic graphify traversal on a synthetic workspace (independent of gitignored local graphify-out/).
    for rel_file, content in (
        ("core/terrain/prefab_pocket.py", "def carve_pocket():\n    return 1\n"),
        ("tests/test_core_boundaries.py", "def test_ok():\n    assert True\n"),
        ("tests/test_prefab_pockets.py", "def test_pocket():\n    assert True\n"),
        ("tests/test_unrelated.py", "def test_other():\n    assert True\n"),
    ):
        target = tmp_path / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    graph_file = tmp_path / "graphify-out" / "graph.json"
    graph_file.parent.mkdir(parents=True, exist_ok=True)
    graph_file.write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "n_pocket", "source_file": "core/terrain/prefab_pocket.py"},
                    {"id": "n_test_pocket", "source_file": "tests/test_prefab_pockets.py"},
                ],
                "links": [
                    {"source": "n_test_pocket", "target": "n_pocket", "relation": "calls"},
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    plan_synth = fast_check.resolve_affected_tests(["core/terrain/prefab_pocket.py"], root=tmp_path)
    assert plan_synth.used_graphify is True
    assert plan_synth.selected_tests == (
        fast_check.BOUNDARY_TEST,
        "tests/test_prefab_pockets.py",
    )

    # 2) Real repository resolution works both with local graphify-out/graph.json and in clean CI checkouts.
    has_repo_graph = (REPO_ROOT / fast_check.DEFAULT_GRAPH_REL).is_file()
    plan_geom = fast_check.resolve_affected_tests(["core/mprefab_geometry.py"], root=REPO_ROOT)
    assert plan_geom.used_graphify is has_repo_graph
    assert fast_check.BOUNDARY_TEST in plan_geom.selected_tests
    assert "tests/test_mprefab_pipeline.py" in plan_geom.selected_tests

    plan_pocket = fast_check.resolve_affected_tests(["core/terrain/prefab_pocket.py"], root=REPO_ROOT)
    assert plan_pocket.used_graphify is has_repo_graph
    assert fast_check.BOUNDARY_TEST in plan_pocket.selected_tests
    assert "tests/test_prefab_pockets.py" in plan_pocket.selected_tests

    plan_empty = fast_check.resolve_affected_tests([], root=REPO_ROOT)
    assert plan_empty.selected_tests == (fast_check.BOUNDARY_TEST,)


def test_fast_check_ast_fallback_without_graph_and_full_dry_run_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan_no_graph = fast_check.resolve_affected_tests(
        ["tools/ci_test_shards.py"],
        root=REPO_ROOT,
        graph_rel="graphify-out/nonexistent_graph.json",
    )
    assert plan_no_graph.used_graphify is False
    assert fast_check.BOUNDARY_TEST in plan_no_graph.selected_tests
    assert "tests/test_ci_sharding.py" in plan_no_graph.selected_tests

    rc = fast_check.main(["--full", "--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "full"
    assert any("release_smoke" in step for step in payload["steps"])
    assert any("--smoke-check" in step for step in payload["steps"])


# ------------------------------------------------------------------ JSON-RPC 2.0 / MCP Protocol Tests


def test_mcp_handshake_tools_list_and_both_stdio_framings() -> None:
    # 1) Newline-delimited JSON-RPC framing (standard MCP stdio).
    requests_jsonl = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}) + "\n"
    ).encode("utf-8")
    out_buf = io.BytesIO()
    rc = mapire_mcp.serve_stdio(io.BytesIO(requests_jsonl), out_buf)
    assert rc == 0
    lines = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 3  # notification produces no response
    assert lines[0]["id"] == 1
    assert lines[0]["result"]["serverInfo"]["name"] == "mapire-mcp"
    assert lines[0]["result"]["protocolVersion"] == "2024-11-05"
    assert lines[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    tool_names = {t["name"] for t in lines[2]["result"]["tools"]}
    assert tool_names == EXPECTED_TOOL_NAMES

    # 2) Content-Length (LSP-style) framing compatibility.
    body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}}).encode("utf-8")
    framed_in = io.BytesIO(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    framed_out = io.BytesIO()
    assert mapire_mcp.serve_stdio(framed_in, framed_out) == 0
    raw = framed_out.getvalue()
    assert raw.startswith(b"Content-Length:")
    header_bytes, payload_bytes = raw.split(b"\r\n\r\n", 1)
    assert int(header_bytes.split(b":", 1)[1].strip()) == len(payload_bytes)
    resp = json.loads(payload_bytes.decode("utf-8"))
    assert resp["id"] == 9
    assert {t["name"] for t in resp["result"]["tools"]} == EXPECTED_TOOL_NAMES


# ------------------------------------------------------------------ End-to-End Warm Session Workflow


def test_mcp_warm_workflow_pockets_place_hot_reload_visual_sheet_and_audit(tmp_path: Path) -> None:
    """Warm end-to-end MCP flow against a self-contained synthetic .mprefab fixture (read-only)."""

    synthetic_prefab = _make_synthetic_wall_mprefab(tmp_path, "studio_wall_01")
    before_sha = _sha256(synthetic_prefab)
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "tools" / "mapire_mcp.py")],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def rpc(msg: dict[str, object]) -> dict[str, object] | None:
        proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        proc.stdin.flush()
        if "id" not in msg:
            return None
        raw_line = proc.stdout.readline()
        assert raw_line, f"MCP server closed stdout unexpectedly; stderr={proc.stderr.read().decode('utf-8', 'replace')}"
        return json.loads(raw_line.decode("utf-8"))

    try:
        # 1) Handshake & tools/list
        init_resp = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "mapire-mcp"
        rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        list_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        assert {t["name"] for t in list_resp["result"]["tools"]} == EXPECTED_TOOL_NAMES

        # 2) Generate canyon into warm RAM
        gen_resp = rpc({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "mapire_load_or_generate", "arguments": {"archetype": "canyon", "seed": 42, "symmetry_mode": "point_180", "width_hu": 16384.0, "height_hu": 16384.0}},
        })
        assert gen_resp is not None and gen_resp["result"]["isError"] is False
        gen_data = gen_resp["result"]["structuredContent"]
        assert gen_data["ok"] is True
        assert gen_data["archetype"] == "canyon"

        # 3) Inspect scene blueprint, lighting vector, and terrain palette
        scene_resp = rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mapire_get_scene_and_pockets", "arguments": {}}})
        assert scene_resp is not None and scene_resp["result"]["isError"] is False
        sc = scene_resp["result"]["structuredContent"]
        for key in ("pitch", "yaw", "light_rgb", "ambient_rgb", "direction_xyz"):
            assert key in sc["lighting"]
        assert len(sc["lighting"]["light_rgb"]) == 3
        assert len(sc["lighting"]["ambient_rgb"]) == 3
        assert sc["palette"]["preset_key"] == "canyon_grass"
        assert sc["palette"]["floor_primary"]["hex"].startswith("#")
        assert sc["palette"]["cliff_rock"]["hex"].startswith("#")

        # 4) Place synthetic studio_wall_01.mprefab with carve_pocket=True & mirror=True
        place_resp = rpc({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {
                "name": "mapire_place_or_hot_reload_mprefab",
                "arguments": {
                    "mprefab_path": str(synthetic_prefab),
                    "x": -1800.0,
                    "y": 600.0,
                    "yaw": 180.0,
                    "carve_pocket": True,
                    "mirror": True,
                },
            },
        })
        assert place_resp is not None and place_resp["result"]["isError"] is False
        pl = place_resp["result"]["structuredContent"]
        assert pl["ok"] is True
        assert pl["action"] == "placed"
        assert pl["asset_id"] == "studio_wall_01"
        assert pl["carved_pocket_strokes"] >= 2
        assert len(pl["instances"]) == 2
        assert pl["build_check"]["ok"] is True
        assert pl["build_check"]["all_inscribed_vis_valid"] is True
        assert pl["build_check"]["registered_mprefab_obbs"] == gen_data["mprefab_count"] + 2
        for inst_rep in pl["instances"]:
            vis = inst_rep["inscribed_world_vis_aabb"]
            assert vis["declared_count"] >= 1
            assert vis["valid_count"] == vis["declared_count"]
            assert vis["all_valid"] is True
            for box in vis["boxes"]:
                for coord in (*box["min"], *box["max"]):
                    assert abs(coord % 16.0) < 1e-6  # strict 16-HU VBSP grid snap
            assert inst_rep["build_check_probe"]["blocks_building_inside"] is True

        # 5) Hot-reload at the same coordinates updates cleanly without duplicating instances
        hot_resp = rpc({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {
                "name": "mapire_place_or_hot_reload_mprefab",
                "arguments": {
                    "mprefab_path": str(synthetic_prefab),
                    "x": -1800.0,
                    "y": 600.0,
                    "yaw": 180.0,
                    "carve_pocket": False,
                    "mirror": True,
                },
            },
        })
        assert hot_resp is not None and hot_resp["result"]["isError"] is False
        hot = hot_resp["result"]["structuredContent"]
        assert hot["action"] == "hot_reloaded"
        assert hot["build_check"]["registered_mprefab_obbs"] == gen_data["mprefab_count"] + 2

        # 6) Render 4-camera contact sheet twice in the same warm session
        sheet1_path = tmp_path / "sheet_1.png"
        sheet2_path = tmp_path / "sheet_2.png"
        sh1_resp = rpc({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "mapire_render_visual_sheet", "arguments": {"output_png": str(sheet1_path), "panel_width": 640, "panel_height": 360}},
        })
        assert sh1_resp is not None and sh1_resp["result"]["isError"] is False
        sh1 = sh1_resp["result"]["structuredContent"]
        assert sh1["ok"] is True
        assert len(sh1["cameras_used"]) == 4
        assert sheet1_path.is_file()
        with Image.open(sheet1_path) as img1:
            assert img1.size == (1280, 754)

        sh2_resp = rpc({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "mapire_render_visual_sheet", "arguments": {"output_png": str(sheet2_path), "panel_width": 640, "panel_height": 360}},
        })
        assert sh2_resp is not None and sh2_resp["result"]["isError"] is False
        sh2 = sh2_resp["result"]["structuredContent"]
        assert sh2["ok"] is True
        assert sh2["total_seconds"] < 1.5
        assert sheet2_path.is_file()

        # 7) Budget / Symmetry / VIS audit (offline, no compile)
        aud_resp = rpc({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "mapire_audit_and_compile", "arguments": {"profile": "FAST_HDR", "capture_ingame": False}},
        })
        assert aud_resp is not None and aud_resp["result"]["isError"] is False
        aud = aud_resp["result"]["structuredContent"]
        assert aud["ok"] is True
        assert aud["budget_audit"]["ok"] is True
        assert aud["symmetry_audit"]["max_mprefab_error_hu"] <= 0.1
        assert aud["vis_audit"]["mprefab_vis_inscribed_valid"] == aud["vis_audit"]["mprefab_vis_declared"]
        assert aud["compile"]["executed"] is False
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0

    # Read-only guarantee on input bundle artifact.
    assert _sha256(synthetic_prefab) == before_sha
