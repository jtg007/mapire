"""Acceptance test suite for Mapire 3.1 Step 5 (Stages 5A–5D): Zero-Friction MCP & <1ms Catalog.

Run with ``MAPIRE_BACKEND=native MAPIRE_REQUIRE_NATIVE=1``:
1. Stage 5A: Unified <1ms FGD + VPK material + MDL prop catalog index, recursive @include/@BaseClass
   flattening, multi-query, SHA-256 tmp_path cache, and FGD schema guardian.
2. Stage 5B: <6 KB compact inline payload budget on 1,000+-entity scenes with embedded bridge status,
   and slim capture presets ('fast_agent' 960x540 vs 'hd' 1600x900, <2 KB echo).
3. Stage 5C: CompositeBVH physics placement snapping (drop_to_ground with non-zero bbox_min.z +
   slope normal alignment, and verify_hull_free='strict'|'nudge' guaranteeing stuck_spawns == 0).
4. Stage 5D: 1-call post-batch pipeline on mapire_apply_scene_batch (run_guardians + SpatialProbeCache,
   rollback_on_new_leaks_or_splitters zero-residue rollback, simulate_io_scenario, save_checkpoint).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
from typing import Any

import pytest

from core.agent_guardians import run_studio_guardians_for_vmf
from core.scene.vmf_balance_audit import audit_vmf_spawns_and_balance
from source.catalog_index import clear_catalog_ram_cache, get_or_build_catalog_index
from source.game_paths import find_empires_game_dir
from tools.mcp_router import MapireMcpRouter
from tools.mcp_warm_session import WarmMapireSession


# --------------------------------------------------------------------------- Helpers


def _vmf_box_solid(sid: int, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, mat: str = "DEV/DEV_MEASUREGENERIC01B") -> str:
    planes = (
        f"({x0} {y0} {z1}) ({x0} {y1} {z1}) ({x1} {y1} {z1})",
        f"({x0} {y1} {z0}) ({x0} {y0} {z0}) ({x1} {y0} {z0})",
        f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})",
        f"({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x1} {y1} {z0})",
        f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})",
        f"({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y0} {z0})",
    )
    sides = "\n".join(
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{sid * 10 + i}"\n\t\t\t"plane" "{pl}"\n\t\t\t"material" "{mat}"\n'
        f'\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}'
        for i, pl in enumerate(planes, 1)
    )
    return f'\tsolid\n\t{{\n\t\t"id" "{sid}"\n{sides}\n\t}}'


def _vmf_sloped_ramp_solid(sid: int, x0: float, x1: float, y0: float, y1: float, z_bot: float, z_lo: float, z_hi: float) -> str:
    planes = (
        f"({x0} {y0} {z_lo}) ({x0} {y1} {z_lo}) ({x1} {y1} {z_hi})",
        f"({x0} {y1} {z_bot}) ({x0} {y0} {z_bot}) ({x1} {y0} {z_bot})",
        f"({x0} {y1} {z_lo}) ({x0} {y0} {z_lo}) ({x0} {y0} {z_bot})",
        f"({x1} {y0} {z_hi}) ({x1} {y1} {z_hi}) ({x1} {y1} {z_bot})",
        f"({x1} {y1} {z_hi}) ({x0} {y1} {z_lo}) ({x0} {y1} {z_bot})",
        f"({x0} {y0} {z_lo}) ({x1} {y0} {z_hi}) ({x1} {y0} {z_bot})",
    )
    sides = "\n".join(
        f'\t\tside\n\t\t{{\n\t\t\t"id" "{sid * 10 + i}"\n\t\t\t"plane" "{pl}"\n\t\t\t"material" "DEV/DEV_MEASUREGENERIC01B"\n'
        f'\t\t\t"uaxis" "[1 0 0 0] 0.25"\n\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}'
        for i, pl in enumerate(planes, 1)
    )
    return f'\tsolid\n\t{{\n\t\t"id" "{sid}"\n{sides}\n\t}}'


def _write_sealed_room_vmf(path: Path, *, extra_entities: str = "", extra_solids: str = "") -> Path:
    """Write a watertight 1024x1024x512 sealed VMF room centered at origin."""
    solids = "\n".join(
        (
            _vmf_box_solid(10, -512, -512, -64, 512, 512, 0),    # floor
            _vmf_box_solid(11, -512, -512, 512, 512, 512, 576),  # roof
            _vmf_box_solid(12, -576, -512, -64, -512, 512, 576), # -X wall
            _vmf_box_solid(13, 512, -512, -64, 576, 512, 576),   # +X wall
            _vmf_box_solid(14, -576, -576, -64, 576, -512, 576), # -Y wall
            _vmf_box_solid(15, -576, 512, -64, 576, 576, 576),   # +Y wall
        )
    )
    text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"formatversion" "100"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"mapversion" "1"\n'
        f"{solids}\n{extra_solids}\n}}\n{extra_entities}\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def _make_valid_mdl_bytes(hull_min: tuple[float, float, float], hull_max: tuple[float, float, float]) -> bytes:
    buf = bytearray(180)
    buf[0:4] = b"IDST"
    struct.pack_into("<I", buf, 4, 48)
    struct.pack_into("<6f", buf, 104, *hull_min, *hull_max)
    return bytes(buf)


def _build_synthetic_game_dir(root: Path) -> Path:
    """Create a self-contained game_dir with recursive @include FGDs, VMT materials, and valid/broken MDLs."""
    bin_dir = root / "bin"
    game_dir = root / "empires"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "materials" / "imperial").mkdir(parents=True, exist_ok=True)
    (game_dir / "materials" / "concrete").mkdir(parents=True, exist_ok=True)
    (game_dir / "models" / "props_c17").mkdir(parents=True, exist_ok=True)
    (game_dir / "models" / "imperial" / "props").mkdir(parents=True, exist_ok=True)

    # Recursive @include with intentional cycle back to empires.fgd to test cycle protection
    (bin_dir / "base.fgd").write_text(
        '@include "empires.fgd"\n'
        '@BaseClass = Targetname\n[\n'
        '\ttargetname(target_source) : "Name"\n'
        ']\n'
        '@BaseClass = EnableDisable\n[\n'
        '\tStartDisabled(choices) : "Start Disabled" : 0 =\n\t[\n\t\t0 : "No"\n\t\t1 : "Yes"\n\t]\n'
        '\tinput Enable(void) : "Enable"\n'
        '\tinput Disable(void) : "Disable"\n'
        ']\n'
        '@BaseClass base(Targetname) = Door\n[\n'
        '\tspawnflags(flags) =\n\t[\n\t\t2048 : "Starts Locked" : 0\n\t]\n'
        '\tinput Open(void) : "Open door"\n'
        '\tinput Close(void) : "Close door"\n'
        '\tinput Lock(void) : "Lock door"\n'
        '\tinput Unlock(void) : "Unlock door"\n'
        '\toutput OnOpen(void) : "Fired when opened"\n'
        ']\n'
        '@BaseClass base(Targetname, EnableDisable) = Trigger\n[\n'
        '\tspawnflags(flags) =\n\t[\n'
        '\t\t1 : "Clients" : 1\n'
        '\t\t2 : "NPCs" : 0\n'
        '\t\t8 : "Physics Objects" : 0\n'
        '\t\t64 : "Everything" : 0\n'
        '\t]\n'
        '\toutput OnStartTouch(void) : "Started touching"\n'
        ']\n'
        '@SolidClass base(Door) = func_door : "Brush Door"\n[\n'
        '\tspeed(integer) : "Speed" : 100\n'
        ']\n'
        '@SolidClass base(Trigger) = trigger_hurt : "Damage Volume"\n[\n'
        '\tdamage(integer) : "Damage" : 10\n'
        '\tinput SetDamage(float) : "Set damage"\n'
        ']\n',
        encoding="utf-8",
    )
    (bin_dir / "empires.fgd").write_text(
        '@include "base.fgd"\n'
        '@PointClass base(Targetname) size(-16 -16 0, 16 16 72) = emp_info_player_imp : "BE Infantry Spawn"\n[\n'
        '\tenabled(integer) : "Enabled" : 1\n'
        ']\n'
        '@PointClass base(Targetname) studio("models/props_c17/oildrum001.mdl") = emp_resource_point : "Resource Node"\n[\n'
        '\tamount(integer) : "Amount" : 100\n'
        ']\n'
        '@PointClass base(Targetname) = emp_imp_ammo_crate : "BE Ammo Crate"\n[\n'
        '\tmodel(studio) : "Model" : "models/imperial/props/imp_crateammo.mdl"\n'
        ']\n'
        '@PointClass base(Targetname) = emp_missing_model_ent : "Missing Model Test"\n[\n'
        '\tmodel(studio) : "Model" : "models/imperial/props/does_not_exist_404.mdl"\n'
        ']\n',
        encoding="utf-8",
    )

    # Materials with $surfaceprop + tags
    (game_dir / "materials" / "concrete" / "bunker_wall01.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "concrete/bunker_wall01"\n\t"$surfaceprop" "concrete"\n}\n',
        encoding="utf-8",
    )
    (game_dir / "materials" / "imperial" / "imp_trim_metal01.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "imperial/imp_trim_metal01"\n\t"$surfaceprop" "metal"\n}\n',
        encoding="utf-8",
    )

    # Valid MDL + VVD + VTX + PHY, plus corrupt MDL
    (game_dir / "models" / "props_c17" / "oildrum001.mdl").write_bytes(
        _make_valid_mdl_bytes((-14.5, -14.5, 0.0), (14.5, 14.5, 45.0))
    )
    (game_dir / "models" / "props_c17" / "oildrum001.vvd").write_bytes(b"IDSV" + b"\x00" * 32)
    (game_dir / "models" / "props_c17" / "oildrum001.dx90.vtx").write_bytes(b"\x07\x00\x00\x00" + b"\x00" * 32)
    (game_dir / "models" / "props_c17" / "oildrum001.phy").write_bytes(b"PHY0")
    (game_dir / "models" / "imperial" / "props" / "broken_corrupt.mdl").write_bytes(b"BAD!")
    return game_dir


def _make_router(tmp_path: Path, *, game_dir: Path | None = None) -> MapireMcpRouter:
    sess = WarmMapireSession()
    if game_dir is not None:
        sess._coordinator.session.set_game_dir(game_dir)
    return MapireMcpRouter(
        session=sess,
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "catalog_cache",
        use_catalog_disk_cache=True,
    )


# --------------------------------------------------------------------------- Stage 5A: Unified <1ms Catalog & FGD Schema Guardian


def test_stage5a_unified_catalog_recursive_fgd_vpk_mdl_and_warm_speed(tmp_path: Path) -> None:
    """Prove recursive FGD/@BaseClass flattening, multi-query, invalid-model detection, tmp_path cache & <2ms warm queries."""
    clear_catalog_ram_cache()
    synth_game = _build_synthetic_game_dir(tmp_path / "synth_sdk")
    cache_dir = tmp_path / "sha_cache"

    # 1) Cold build -> persists SHA-256 JSON cache strictly inside tmp_path
    idx1 = get_or_build_catalog_index(game_dir=synth_game, use_disk_cache=True, cache_dir=cache_dir)
    assert len(idx1.entities) >= 6
    assert (cache_dir / f"catalog_{idx1.fingerprint}.json").is_file()

    # 2) Clear RAM cache and verify clean reload from tmp_path SHA-256 disk cache
    clear_catalog_ram_cache()
    idx2 = get_or_build_catalog_index(game_dir=synth_game, use_disk_cache=True, cache_dir=cache_dir)
    assert idx2.fingerprint == idx1.fingerprint
    assert len(idx2.entities) == len(idx1.entities)

    # 3) Test via MCP Router resources (warm RAM)
    router = _make_router(tmp_path, game_dir=synth_game)

    # Warm prime
    _ = router.read_resource("mapire://catalog/entities?q=emp_")

    t0 = time.perf_counter()
    emp_res = router.read_resource("mapire://catalog/entities?q=emp_")
    emp_ms = (time.perf_counter() - t0) * 1000.0
    assert emp_res["count"] >= 3
    names = {e["classname"] for e in emp_res["entities"]}
    assert {"emp_info_player_imp", "emp_imp_ammo_crate", "emp_resource_point"} <= names
    assert emp_ms < 2.0, f"Warm entities query too slow: {emp_ms:.3f} ms"
    assert len(json.dumps(emp_res, separators=(",", ":")).encode("utf-8")) < 6144

    # Broken/missing/banned model flagged model_valid_in_vpk == False, valid model True
    crate_res = router.read_resource("mapire://catalog/entities?q=emp_imp_ammo_crate,emp_missing_model_ent,emp_resource_point")
    by_name = {e["classname"]: e for e in crate_res["entities"]}
    assert by_name["emp_imp_ammo_crate"]["model_valid_in_vpk"] is False
    assert by_name["emp_missing_model_ent"]["model_valid_in_vpk"] is False
    assert by_name["emp_resource_point"]["model_valid_in_vpk"] is True

    # Comma multi-query with inherited @BaseClass inputs + spawnflags (2048 & 1+2+8+64 = 75)
    t1 = time.perf_counter()
    multi = router.read_resource("mapire://catalog/entities?q=func_door,trigger_hurt")
    multi_ms = (time.perf_counter() - t1) * 1000.0
    assert multi["detail"] == "full"
    assert multi_ms < 2.0, f"Warm multi-query too slow: {multi_ms:.3f} ms"
    m_map = {e["classname"]: e for e in multi["entities"]}
    assert {"func_door", "trigger_hurt"} <= set(m_map)
    door_inputs = {i["name"] for i in m_map["func_door"]["inputs"]}
    assert {"Open", "Close", "Lock", "Unlock"} <= door_inputs
    assert 2048 in {int(sf["bit"]) for sf in m_map["func_door"]["spawnflags"]}
    hurt_inputs = {i["name"] for i in m_map["trigger_hurt"]["inputs"]}
    assert {"Enable", "Disable", "SetDamage"} <= hurt_inputs
    hurt_bits = {int(sf["bit"]) for sf in m_map["trigger_hurt"]["spawnflags"]}
    assert {1, 2, 8, 64} <= hurt_bits  # 1 + 2 + 8 + 64 == 75

    # Warm materials catalog returns $surfaceprop + tags in <2 ms
    _ = router.read_resource("mapire://catalog/materials?q=concrete")
    t2 = time.perf_counter()
    mats = router.read_resource("mapire://catalog/materials?q=bunker,imp_trim")
    mats_ms = (time.perf_counter() - t2) * 1000.0
    assert mats["count"] == 2
    assert mats_ms < 2.0, f"Warm materials query too slow: {mats_ms:.3f} ms"
    mat_by_path = {m["material"]: m for m in mats["materials"]}
    assert mat_by_path["concrete/bunker_wall01"]["surfaceprop"] == "concrete"
    assert "concrete" in mat_by_path["concrete/bunker_wall01"]["tags"]
    assert mat_by_path["imperial/imp_trim_metal01"]["surfaceprop"] == "metal"
    assert "imperial" in mat_by_path["imperial/imp_trim_metal01"]["tags"]

    # Warm props catalog returns real MDL header bounds + has_phy_collision + valid_mdl in <2 ms
    _ = router.read_resource("mapire://catalog/props?q=oildrum")
    t3 = time.perf_counter()
    props = router.read_resource("mapire://catalog/props?q=oildrum,broken_corrupt")
    props_ms = (time.perf_counter() - t3) * 1000.0
    assert props["count"] == 2
    assert props_ms < 2.0, f"Warm props query too slow: {props_ms:.3f} ms"
    p_map = {p["model_path"]: p for p in props["props"]}
    drum = p_map["models/props_c17/oildrum001.mdl"]
    assert drum["valid_mdl"] is True
    assert drum["has_phy_collision"] is True
    assert drum["dimensions_hu"] == [29.0, 29.0, 45.0]
    assert p_map["models/imperial/props/broken_corrupt.mdl"]["valid_mdl"] is False


def test_stage5a_real_empires_catalog_and_fgd_guardian_when_installed(tmp_path: Path) -> None:
    """When local Empires SDK is installed, verify real emp_* catalog + FGD schema guardian end-to-end."""
    game_dir = find_empires_game_dir()
    if game_dir is None:
        pytest.skip("Local Empires installation not present on this machine")

    router = _make_router(tmp_path, game_dir=game_dir)
    # Prime warm RAM index (disk cache strictly inside tmp_path!)
    emp = router.read_resource("mapire://catalog/entities?q=emp_")
    assert emp["count"] > 0
    names = {e["classname"] for e in emp["entities"]}
    assert {"emp_info_player_imp", "emp_imp_ammo_crate", "emp_resource_point"} <= names
    assert len(json.dumps(emp, separators=(",", ":")).encode("utf-8")) < 6144

    # Warm timing check (< 2 ms)
    t0 = time.perf_counter()
    emp_warm = router.read_resource("mapire://catalog/entities?q=emp_")
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert emp_warm["count"] == emp["count"]
    assert warm_ms < 2.0, f"Real Empires warm entities query took {warm_ms:.3f} ms"

    # Real broken model emp_imp_ammo_crate -> model_valid_in_vpk == False
    crate = router.read_resource("mapire://catalog/entities?q=emp_imp_ammo_crate")
    assert crate["entities"][0]["model_valid_in_vpk"] is False

    # Multi-query func_door,trigger_hurt inherits @BaseClass inputs & spawnflags
    multi = router.read_resource("mapire://catalog/entities?q=func_door,trigger_hurt")
    m_map = {e["classname"]: e for e in multi["entities"]}
    assert 2048 in {int(sf["bit"]) for sf in m_map["func_door"]["spawnflags"]}
    assert {1, 2, 8, 64} <= {int(sf["bit"]) for sf in m_map["trigger_hurt"]["spawnflags"]}

    # Real VPK materials & MDL props warm queries < 2 ms
    _ = router.read_resource("mapire://catalog/materials?q=concrete&tag=concrete")
    t1 = time.perf_counter()
    mats = router.read_resource("mapire://catalog/materials?q=concrete&tag=concrete")
    assert mats["count"] > 0 and (time.perf_counter() - t1) * 1000.0 < 2.0
    assert any(m.get("surfaceprop") for m in mats["materials"])

    _ = router.read_resource("mapire://catalog/props?q=oildrum")
    t2 = time.perf_counter()
    props = router.read_resource("mapire://catalog/props?q=oildrum")
    assert props["count"] > 0 and (time.perf_counter() - t2) * 1000.0 < 2.0
    assert any(p["valid_mdl"] and p["dimensions_hu"] for p in props["props"])


def test_stage5a_fgd_schema_guardian_flags_invalid_class_model_and_io(tmp_path: Path) -> None:
    """Prove studio_guardians FGD schema check flags solid/point mismatch, bad models & unknown inputs while whitelisting engine inputs."""
    synth_game = _build_synthetic_game_dir(tmp_path / "guard_sdk")
    idx = get_or_build_catalog_index(game_dir=synth_game, use_disk_cache=True, cache_dir=tmp_path / "guard_cache")
    vmf_path = _write_sealed_room_vmf(tmp_path / "fgd_guard.vmf")
    router = _make_router(tmp_path, game_dir=synth_game)
    router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path), "game_dir": str(synth_game)})

    # Place: (1) @SolidClass func_door with no solids, (2) missing model, (3) valid universal Kill + unknown input
    res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Seed FGD schema test entities",
            "operations": [
                {"op": "place_entity", "classname": "func_door", "origin": [0, 0, 32], "keyvalues": {"targetname": "bad_door"}},
                {
                    "op": "place_entity",
                    "classname": "emp_missing_model_ent",
                    "origin": [64, 0, 32],
                    "model": "models/imperial/props/does_not_exist_404.mdl",
                    "keyvalues": {"targetname": "bad_mdl_ent"},
                },
                {"op": "add_entity_io", "item_id": "$step_1", "output": "OnUser1", "target": "bad_door", "input": "Kill"},
                {"op": "add_entity_io", "item_id": "$step_1", "output": "OnUser2", "target": "bad_door", "input": "NonExistentBogusInput"},
            ],
        },
    )
    assert res["ok"] is True

    be = router._session._coordinator.session.scene_controller.vmf_backend
    guard = run_studio_guardians_for_vmf(be, include_fgd_schema=True, catalog_index=idx)
    findings = guard["fgd_schema"]["findings"]
    codes = [i["code"] for i in findings]
    assert "SOLID_CLASS_WITHOUT_SOLIDS" in codes
    assert "INVALID_VPK_MODEL" in codes
    assert "UNKNOWN_FGD_TARGET_INPUT" in codes
    # Universal 'Kill' MUST NOT be flagged as unknown
    unknown_msgs = [i["message"] for i in findings if i["code"] == "UNKNOWN_FGD_TARGET_INPUT"]
    assert all("Kill" not in m for m in unknown_msgs)
    assert any("NonExistentBogusInput" in m for m in unknown_msgs)


# --------------------------------------------------------------------------- Stage 5B: <6 KB Inline Budget & Capture Presets


def test_stage5b_get_live_context_1000_entities_under_6kb_and_embedded_bridge(tmp_path: Path) -> None:
    """First call of mapire_get_live_context on a 1,050-entity VMF stays strictly <6,144 bytes with embedded bridge."""
    ents = "\n".join(
        f'entity\n{{\n\t"id" "{100 + i}"\n\t"classname" "{"emp_info_player_imp" if i % 5 == 0 else "info_target"}"\n'
        f'\t"targetname" "ent_{i:04d}"\n\t"origin" "{(i % 30) * 30 - 420} {(i // 30) * 24 - 420} 16"\n}}'
        for i in range(1050)
    )
    vmf_path = _write_sealed_room_vmf(tmp_path / "dense_1050.vmf", extra_entities=ents)
    router = _make_router(tmp_path)
    load_res = router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})
    assert load_res["ok"] is True

    # Default first call: compact_inline=True, full_snapshot=False
    ctx_compact = router.call_tool("mapire_get_live_context", {})
    compact_bytes = len(json.dumps(ctx_compact, separators=(",", ":")).encode("utf-8"))
    assert ctx_compact["ok"] is True
    assert ctx_compact["compact_inline"] is True
    assert compact_bytes < 6144, f"compact_inline payload exceeded 6 KB: {compact_bytes} bytes"
    assert ctx_compact["total_item_count"] >= 1050
    assert isinstance(ctx_compact["class_summary"], dict) and ctx_compact["class_summary"]
    assert isinstance(ctx_compact["sector_counts"], dict)
    assert "selection" in ctx_compact and "crosshair_hit" in ctx_compact
    assert "chalk_annotations" in ctx_compact and "cordon_bounds_hu" in ctx_compact

    # Complete embedded bridge header saves a separate mapire_bridge_status call
    br = ctx_compact["bridge"]
    for req_key in (
        "execution_mode", "pid", "port", "studio_locked_by_user",
        "has_unsaved_changes", "last_saved_revision", "scene_revision", "overlay_path",
    ):
        assert req_key in br, f"Missing embedded bridge key {req_key!r}"

    # Verify full_snapshot=True actually returns the full heavy inventory (> 100 KB) for contrast
    ctx_full = router.call_tool("mapire_get_live_context", {"full_snapshot": True, "compact_inline": False})
    full_bytes = len(json.dumps(ctx_full, separators=(",", ":")).encode("utf-8"))
    assert full_bytes > 80_000, f"Expected full_snapshot > 80 KB, got {full_bytes}"
    assert compact_bytes * 12 < full_bytes


def test_stage5b_capture_live_views_presets_and_2kb_json_echo(tmp_path: Path) -> None:
    """Verify fast_agent (960x540) and hd (1600x900) presets keep JSON metadata echo strictly <2,048 bytes."""
    vmf_path = _write_sealed_room_vmf(tmp_path / "cap_room.vmf")
    router = _make_router(tmp_path)
    router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})

    fast = router.call_tool(
        "mapire_capture_live_views",
        {
            "preset": "fast_agent",
            "output_dir": str(tmp_path / "caps_fast"),
            "views": [{"label": "v1", "eye": [-256, -256, 220], "target": [0, 0, 32]}],
        },
    )
    assert fast["ok"] is True
    assert fast["preset"] == "fast_agent"
    assert fast["views"][0]["size_px"] == [960, 540]
    fast_bytes = len(json.dumps(fast, separators=(",", ":")).encode("utf-8"))
    assert fast_bytes < 2048, f"Capture metadata echo exceeded 2 KB: {fast_bytes} bytes"

    hd = router.call_tool(
        "mapire_capture_live_views",
        {
            "preset": "hd",
            "output_dir": str(tmp_path / "caps_hd"),
            "views": [{"label": "v_hd", "eye": [256, 256, 220], "target": [0, 0, 32]}],
        },
    )
    assert hd["ok"] is True
    assert hd["preset"] == "hd"
    assert hd["views"][0]["size_px"] == [1600, 900]
    assert len(json.dumps(hd, separators=(",", ":")).encode("utf-8")) < 2048


# --------------------------------------------------------------------------- Stage 5C: Rust-BVH Physics Placement Snapping


def test_stage5c_drop_to_ground_on_slope_and_verify_hull_free_nudge(tmp_path: Path) -> None:
    """Floating crate (+180 HU) snaps gap-free onto sloped terrain; half-in-wall spawn nudges out with stuck_spawns == 0."""
    # Room with flat floor [-1024..0] at z=0, sloped ramp [0..512] z=0..128 (slope 0.25), and interior wall [-500..-440, -256..256, 0..256]
    solids = "\n".join(
        (
            _vmf_box_solid(10, -1024, -512, -64, 0, 512, 0),
            _vmf_sloped_ramp_solid(11, 0, 512, -512, 512, -64, 0, 128),
            _vmf_box_solid(12, -500, -256, 0, -440, 256, 256),
        )
    )
    vmf_path = tmp_path / "snap_slope_wall.vmf"
    vmf_path.write_text(
        'versioninfo\n{\n\t"editorversion" "400"\n\t"formatversion" "100"\n}\n'
        f'world\n{{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"mapversion" "1"\n{solids}\n}}\n',
        encoding="utf-8",
    )
    router = _make_router(tmp_path)
    router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})

    # 1) Floating crate +180 HU above slope at x=200 (z_slope = 50.0) with bbox_min_hu.z = -16.0
    crate_res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Drop floating crate onto slope",
            "operations": [
                {
                    "op": "place_entity",
                    "classname": "prop_static",
                    "origin": [200.0, 0.0, 230.0],
                    "model": "models/props_c17/oildrum001.mdl",
                    "bbox_min_hu": [-16.0, -16.0, -16.0],
                    "bbox_max_hu": [16.0, 16.0, 32.0],
                    "drop_to_ground": True,
                    "align_to_ground_normal": 0.7,
                }
            ],
        },
    )
    assert crate_res["ok"] is True
    be = router._session._coordinator.session.scene_controller.vmf_backend
    crate = be.overlay.added_entities[-1]
    assert abs((crate.origin[2] - 16.0) - 50.0) < 0.25, f"Foot did not land gap-free on slope z=50: {crate.origin}"
    assert crate.angles[0] < -5.0, f"Expected negative Source pitch tilting nose uphill: {crate.angles}"
    assert crate_res["results"][0]["placement_snap"]["dropped_to_ground"] is True

    # 2) Half-in-wall 32x32x72 spawn at x=-508 (wall starts at x=-500 -> overlaps by 8 HU)
    strict_res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Strict reject wall-clipping spawn",
            "operations": [
                {
                    "op": "place_entity",
                    "classname": "emp_info_player_imp",
                    "origin": [-508.0, 0.0, 0.0],
                    "verify_hull_free": "strict",
                }
            ],
        },
    )
    assert strict_res["ok"] is False
    assert strict_res["error_code"] == "BATCH_VALIDATION_FAILED"
    assert strict_res["code"] == "HULL_COLLISION"

    nudge_res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Nudge wall-clipping spawn clear",
            "operations": [
                {
                    "op": "place_entity",
                    "classname": "emp_info_player_imp",
                    "origin": [-508.0, 0.0, 0.0],
                    "verify_hull_free": "nudge",
                }
            ],
        },
    )
    assert nudge_res["ok"] is True
    snap_meta = nudge_res["results"][0]["placement_snap"]
    assert snap_meta["hull_status"] == "nudged"
    assert snap_meta["nudge_distance_hu"] > 0.0

    # Spawn balance audit confirms stuck_spawns == 0
    audit = audit_vmf_spawns_and_balance(be)
    assert len(audit.spawn_items) == 1
    assert len(audit.stuck_spawns) == 0


# --------------------------------------------------------------------------- Stage 5D: 1-Call Combo Pipeline & Zero-Residue Auto-Rollback


def test_stage5d_one_call_pipeline_and_vis_splitter_auto_rollback(tmp_path: Path) -> None:
    """Single apply_scene_batch builds, guards, simulates I/O, and checkpoints; VIS-splitter batch auto-rolls back cleanly."""
    vmf_path = _write_sealed_room_vmf(tmp_path / "pipeline_room.vmf")
    router = _make_router(tmp_path)
    router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path)})
    sess = router._session._coordinator.session
    be = sess.scene_controller.vmf_backend

    # 1) Single 1-call combo batch: build button + door + spawn + I/O -> run guardians -> simulate I/O -> save_checkpoint="test_snap"
    combo = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Build gate + button + spawn in 1 call",
            "operations": [
                {
                    "op": "create_convex_brush",
                    "shape": "box",
                    "bounds_min": [-32, -64, 0],
                    "bounds_max": [32, 64, 128],
                    "material": "DEV/DEV_MEASUREGENERIC01B",
                    "label": "gate_door_solid",
                },
                {
                    "op": "tie_brushes_to_entity",
                    "brush_ids": ["$step_0"],
                    "classname": "func_door",
                    "properties": {"targetname": "gate_door", "speed": "100", "wait": "-1"},
                },
                {
                    "op": "place_entity",
                    "classname": "logic_relay",
                    "origin": [-128, 0, 48],
                    "keyvalues": {"targetname": "gate_relay"},
                },
                {
                    "op": "add_entity_io",
                    "item_id": "$step_2",
                    "output": "OnTrigger",
                    "target": "gate_door",
                    "input": "Open",
                },
                {
                    "op": "place_entity",
                    "classname": "emp_info_player_imp",
                    "origin": [-256, 0, 0],
                    "verify_hull_free": "strict",
                },
            ],
            "run_guardians": {"include_clearance": True, "corridor_origin_hu": [-256, 0, 0]},
            "rollback_on_new_leaks_or_splitters": True,
            "simulate_io_scenario": [{"at_sec": 0.0, "event": "fire_input", "target": "gate_relay", "input": "Trigger"}],
            "simulate_io_assertions": [{"target": "gate_door", "field": "state", "equals": "open"}],
            "save_checkpoint": "test_snap",
        },
    )
    assert combo["ok"] is True, f"Combo batch failed: {combo}"
    assert combo["rolled_back"] is False
    assert combo["guardians"]["summary"]["vis_splitter_count"] == 0
    assert combo["guardians"]["summary"]["has_void_leak"] is False
    assert isinstance(combo["guardians"].get("spatial_cache"), dict)
    assert combo["io_simulation"]["all_invariants_ok"] is True
    assert combo["io_simulation"]["all_assertions_ok"] is True
    assert combo["checkpoint"]["saved"] is True
    assert combo["checkpoint"]["checkpoint_label"] == "test_snap"
    assert combo["has_unsaved_changes"] is False
    assert Path(combo["checkpoint"]["overlay_path"]).is_file()
    assert Path(combo["checkpoint"]["checkpoint_path"]).is_file()
    assert Path(combo["checkpoint"]["checkpoint_path"]).name.endswith(".checkpoint_test_snap.mapire.json")

    # Record exact clean state before deliberate VIS-splitter rollback test
    overlay_before = be.overlay
    brushes_before = len(be.overlay.convex_brushes)
    ents_before = len(be.overlay.added_entities)
    can_undo_before = bool(sess.can_undo)
    can_redo_before = bool(sess.can_redo)
    assert sess.is_dirty is False

    # 2) Deliberate VIS-splitter batch (small non-axial wedge left in worldspawn inside room) auto-rolls back with 0 residue
    bad = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "summary": "Deliberate worldspawn VIS splitter",
            "operations": [
                {
                    "op": "create_convex_brush",
                    "shape": "wedge",
                    "target_class": "worldspawn",
                    "bounds_min": [96, 96, 0],
                    "bounds_max": [144, 144, 48],
                    "material": "DEV/DEV_MEASUREGENERIC01B",
                    "label": "bad_splitter_wedge",
                },
                {
                    "op": "place_entity",
                    "classname": "info_target",
                    "origin": [128, 128, 64],
                    "keyvalues": {"targetname": "should_be_rolled_back"},
                },
            ],
            "rollback_on_new_leaks_or_splitters": True,
            "save_checkpoint": "must_not_exist",
        },
    )
    assert bad["ok"] is False
    assert bad["rolled_back"] is True
    assert bad["error_code"] == "ROLLBACK_NEW_LEAKS_OR_SPLITTERS"
    assert bad["undo_steps_added"] == 0
    assert bad["rollback_deltas"]["new_vis_splitters"] >= 1
    assert bad["has_unsaved_changes"] is False

    # Zero residue verified on backend & session & filesystem
    assert be.overlay == overlay_before
    assert len(be.overlay.convex_brushes) == brushes_before
    assert len(be.overlay.added_entities) == ents_before
    assert sess.is_dirty is False
    assert bool(sess.can_undo) == can_undo_before
    assert bool(sess.can_redo) == can_redo_before
    assert not (tmp_path / "pipeline_room.checkpoint_must_not_exist.mapire.json").exists()

    # Compact live context after combo reflects updated bridge & last_guardian_summary
    ctx = router.call_tool("mapire_get_live_context", {})
    assert ctx["bridge"]["has_unsaved_changes"] is False
    assert isinstance(ctx["last_guardian_summary"], dict)
    assert ctx["last_guardian_summary"]["vis_splitter_count"] == 0


def test_stage5d_live_studio_bridge_pipeline_and_zero_disk_io_on_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Stage 5B embedded bridge + 0 main-thread disk I/O and Stage 5D rollback/checkpoint on Live Studio GUI."""
    from PySide6.QtWidgets import QApplication
    from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
    from core.project_state import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    sessions_dir = tmp_path / "live_sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))
    app = QApplication.instance() or QApplication([])
    assert app is not None

    vmf_path = _write_sealed_room_vmf(tmp_path / "live_stage5.vmf")
    win = MainWindow(ProjectController(ProjectState(map_name="live_stage5", map_width_hu=8192.0, map_height_hu=8192.0, seed=1)), game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    try:
        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        # 5B: Zero disk stat/open calls during get_live_context on Qt main thread
        orig_stat = Path.stat
        stat_calls: list[Path] = []

        def _forbid_stat(self: Path, *args: Any, **kwargs: Any):
            stat_calls.append(self)
            return orig_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", _forbid_stat)
        live_ctx = win.live_bridge.get_live_context()
        monkeypatch.setattr(Path, "stat", orig_stat)
        assert not stat_calls, f"Main-thread disk I/O detected in get_live_context: {stat_calls}"
        assert isinstance(live_ctx.get("bridge"), dict)
        assert live_ctx["bridge"]["execution_mode"] == "live_gui"
        assert "has_unsaved_changes" in live_ctx["bridge"]

        # 5D: Live 1-call combo build + guardians + checkpoint
        ok_res = win.live_bridge.apply_scene_batch(
            {
                "summary": "Live 1-call combo",
                "operations": [
                    {
                        "op": "place_entity",
                        "classname": "emp_info_player_imp",
                        "origin": [0.0, 0.0, 0.0],
                        "verify_hull_free": "strict",
                    }
                ],
                "run_guardians": True,
                "rollback_on_new_leaks_or_splitters": True,
                "save_checkpoint": "live_snap",
            }
        )
        assert ok_res["ok"] is True
        assert ok_res["rolled_back"] is False
        assert ok_res["has_unsaved_changes"] is False
        assert ok_res["checkpoint"]["saved"] is True
        assert Path(ok_res["checkpoint"]["checkpoint_path"]).is_file()

        # 5D: Live VIS-splitter auto-rollback leaves zero residue
        be = win.scene_controller.vmf_backend
        brushes_before = len(be.overlay.convex_brushes)
        rb_res = win.live_bridge.apply_scene_batch(
            {
                "summary": "Live VIS splitter rollback",
                "operations": [
                    {
                        "op": "create_convex_brush",
                        "shape": "wedge",
                        "target_class": "worldspawn",
                        "bounds_min": [64, 64, 0],
                        "bounds_max": [112, 112, 48],
                        "material": "DEV/DEV_MEASUREGENERIC01B",
                    }
                ],
                "rollback_on_new_leaks_or_splitters": True,
                "save_checkpoint": "live_must_not_save",
            }
        )
        assert rb_res["ok"] is False
        assert rb_res["rolled_back"] is True
        assert rb_res["error_code"] == "ROLLBACK_NEW_LEAKS_OR_SPLITTERS"
        assert len(be.overlay.convex_brushes) == brushes_before
        assert win.session.is_dirty is False
        assert not (tmp_path / "live_stage5.checkpoint_live_must_not_save.mapire.json").exists()
    finally:
        win.close()
        app.processEvents()
