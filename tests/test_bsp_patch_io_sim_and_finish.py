"""Acceptance suite for Mapire 3.1 Schritt 4: Server-Blitz-Werkzeuge.

Verifies all three productivity tools end-to-end (including native Rust BVH backend
under ``MAPIRE_BACKEND=native MAPIRE_REQUIRE_NATIVE=1`` and real compiled Source 2013
``.bsp`` via Wine/native ``vbsp.exe`` when available):

1. ``mapire_patch_bsp_entities`` (``< 1 s`` Lump-0 Entity Hotpatcher):
   - Patches ``CompareValue`` (12 -> 10) and lights in a real compiled ``.bsp`` with a
     non-empty ``Lump 40`` ``pakfile`` in ``< 0.2 s`` while proving 100 % bit-identical
     preservation of all 63 other lumps (geometry, lightmaps, visibility, ``sprp``,
     ``pakfile``) and atomic ``.bsp.bak`` backup.
   - Cleanly rejects uncompiled brush entities, added world solids, or resized brush
     solids with ``BSP_RECOMPILE_REQUIRED_BRUSH_GEOMETRY_CHANGED`` (leaving ``.bsp``
     untouched).
   - Verifies ``in_place``, ``relocated_tail``, ``tail_reuse``, ``dry_run``, duplicate
     ESC-delimited I/O preservation, and MCP JSON-RPC dispatch.
2. ``mapire_simulate_io_logic`` (Deterministic Source 2013 Entity I/O Simulator):
   - Simulates a complete 3-Zone Empires Seeder circuit across ``4 -> 12 -> 22 -> 8``
     players via both the auto-counter timer path AND direct plugin trigger
     ``emp_mf_unlock_zone3`` (cascading into Zone 2) -> proves 100 % one-way stability
     (``wait=-1`` doors never reclose, buildlocks never re-enable, ``spawnflags & 1``
     relays fire strictly once, 0 broken targets).
   - Proves ``spawnflags & 2048`` (Starts Locked) door failure detection, ``math_counter``
     bounds, ``logic_auto`` spawn, ``max_events`` loop protection, broken-target reporting,
     and MCP JSON-RPC dispatch (inline entities & compiled ``bsp_path``).
3. ``auto_place_atmosphere_nodes`` & ``optimize_brush_lightmap_scales`` (Etappe 4.3):
   - Roof-aware BVH placement of visor-height (``+64 HU``) indoor/outdoor ``env_cubemap``s
     and paired indoor/outdoor ``env_soundscape`` transitions with ``0`` duplicates on
     repeat invocation and ``180°`` rotational symmetry support.
   - Adaptive ``lightmapscale`` (``8`` embrasures/interiors, ``16`` normal near,
     ``32``/``64`` large/distant retaining walls & foundations), leaving ``tools/*`` and
     skybox faces 100 % untouched and respecting VBSP's 126-luxel limit.
   - Atomic ``1× Ctrl+Z`` Undo on both VMF-Overlay and Procedural scenes, with ``0`` leaks
     and ``0`` VIS-splitters introduced.
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
import os
from pathlib import Path
import struct
from typing import Any
import zipfile

import pytest

from core import (
    Base,
    BrushEntityRecord,
    Faction,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    ensure_valid,
    generate_terrain,
    make_box_brush,
)
from core.agent_scene_batch import (
    validate_and_build_procedural_batch,
    validate_and_build_vmf_batch,
)
from core.atmosphere_finish import (
    DEFAULT_INDOOR_SOUNDSCAPE,
    DEFAULT_OUTDOOR_SOUNDSCAPE,
    VISOR_HEIGHT_HU,
)
from core.convex_brush_uv import is_tool_material
from core.io_logic_simulator import SimEntitySpec, simulate_io_logic
from core.live_leak_radar import scan_live_leaks_for_vmf
from core.native_backend import active_native_backend
from core.scene.vmf_io_types import EntityOutputEntry
from core.vis_and_portal_guardian import scan_vis_splitters_for_vmf
from source.bsp_entity_patch import (
    BspEntityPatchError,
    ERR_BRUSH_GEOMETRY_CHANGED,
    ERR_ENTITY_NOT_FOUND,
    parse_bsp_entity_lump,
    patch_bsp_entities,
    read_bsp_raw_lumps,
)
from source.compiler import (
    CompileProfile,
    PakRequest,
    VBSPCompileService,
    current_host_platform,
    pack_custom_assets,
    resolve_vbsp_launcher,
)
from source.compiler.pakfile import (
    HEADER_LUMPS,
    HEADER_SIZE,
    LUMP_ENTITIES,
    LUMP_PAKFILE,
    build_pakfile,
)
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable, is_empires_game_dir
from source.vmf_scene import load_vmf_scene
from tools.mapire_mcp import MapireMcpServer
from ui.project_controller import ProjectController


STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"
STOCK_NODRAW = "TOOLS/TOOLSNODRAW"
STOCK_CLIP = "TOOLS/TOOLSCLIP"
STOCK_SKYNAME = "empsky_day1"


# ======================================================================
# Shared helpers
# ======================================================================


def _box_solid_vmf(
    solid_id: int,
    side_base: int,
    x0: int,
    y0: int,
    z0: int,
    x1: int,
    y1: int,
    z1: int,
    material: str,
    lightmapscale: int = 16,
) -> str:
    planes = (
        f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})",
        f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})",
        f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})",
        f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})",
        f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})",
        f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})",
    )
    axes = (
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    )
    sides = []
    for k, (pl, (ua, va)) in enumerate(zip(planes, axes)):
        sides.append(
            f"""\t\tside
\t\t{{
\t\t\t"id" "{side_base + k}"
\t\t\t"plane" "{pl}"
\t\t\t"material" "{material}"
\t\t\t"uaxis" "{ua}"
\t\t\t"vaxis" "{va}"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "{lightmapscale}"
\t\t\t"smoothing_groups" "0"
\t\t}}"""
        )
    return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
{chr(10).join(sides)}
\t}}"""


def _write_sealed_seeder_test_vmf(
    path: Path,
    *,
    compare_value: str = "12",
    light_color: str = "255 60 60 200",
    door_x1: int = 128,
    extra_world_solid: bool = False,
) -> Path:
    world_solids = [
        _box_solid_vmf(10, 100, -512, -512, -32, 512, 512, 0, STOCK_CONCRETE),
        _box_solid_vmf(11, 110, -512, -512, 256, 512, 512, 288, STOCK_SKY),
        _box_solid_vmf(12, 120, -544, -512, -32, -512, 512, 288, STOCK_CONCRETE),
        _box_solid_vmf(13, 130, 512, -512, -32, 544, 512, 288, STOCK_CONCRETE),
        _box_solid_vmf(14, 140, -512, -544, -32, 512, -512, 288, STOCK_CONCRETE),
        _box_solid_vmf(15, 150, -512, 512, -32, 512, 544, 288, STOCK_CONCRETE),
    ]
    if extra_world_solid:
        world_solids.append(_box_solid_vmf(19, 190, -64, -64, 0, 64, 64, 96, STOCK_CONCRETE))

    door_solid = _box_solid_vmf(20, 200, 64, -32, 0, door_x1, 32, 128, STOCK_CONCRETE)
    text = f"""versioninfo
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
\t"skyname" "{STOCK_SKYNAME}"
{chr(10).join(world_solids)}
}}
entity
{{
\t"id" "501"
\t"classname" "emp_info_player_imp"
\t"origin" "-256 0 32"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "502"
\t"classname" "emp_info_player_nf"
\t"origin" "256 0 32"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "503"
\t"classname" "logic_compare"
\t"targetname" "emp_mf_zone2_compare"
\t"InitialValue" "0"
\t"CompareValue" "{compare_value}"
\t"origin" "0 -128 96"
\tconnections
\t{{
\t\t"OnEqualTo" "emp_mf_unlock_zone2,Trigger,,0,-1"
\t\t"OnGreaterThan" "emp_mf_unlock_zone2,Trigger,,0,-1"
\t}}
}}
entity
{{
\t"id" "504"
\t"classname" "logic_relay"
\t"targetname" "emp_mf_unlock_zone2"
\t"spawnflags" "1"
\t"origin" "0 -64 96"
\tconnections
\t{{
\t\t"OnTrigger" "emp_mf_z2_doors,Open,,0.1,-1"
\t\t"OnTrigger" "emp_mf_z2_light,TurnOff,,0,-1"
\t}}
}}
entity
{{
\t"id" "505"
\t"classname" "light"
\t"targetname" "emp_mf_z2_light"
\t"_light" "{light_color}"
\t"origin" "0 0 180"
}}
entity
{{
\t"id" "506"
\t"classname" "func_door"
\t"targetname" "emp_mf_z2_doors"
\t"movedir" "-90 0 0"
\t"speed" "96"
\t"wait" "-1"
\t"spawnflags" "0"
{door_solid}
}}
"""
    path.write_text(text, encoding="utf-8")
    return path


def _build_synthetic_bsp(
    entities_text: str,
    *,
    lump0_at_tail: bool = False,
    pak_entries: dict[str, bytes] | None = None,
) -> bytes:
    """Build a valid synthetic Valve BSP v20 with Lump 1, 8, 14, 18, 35 (sprp), 40 (pakfile), 53."""
    l0 = entities_text.encode("utf-8") + b"\x00"
    l1_planes = b"PLANES_DATA_" * 16
    l8_ldr = b"LDR_LIGHTMAP" * 32
    l53_hdr = b"HDR_LIGHTMAP" * 32
    # 2 dmodels: *0 (worldspawn) + *1 (func_door)
    dmodel_0 = struct.pack("<3f3f3fiii", -512, -512, -32, 512, 512, 288, 0, 0, 0, 0, 0, 0)
    dmodel_1 = struct.pack("<3f3f3fiii", 64, -32, 0, 128, 32, 128, 0, 0, 0, 0, 0, 0)
    l14_models = dmodel_0 + dmodel_1
    l18_brushes = b"\x00" * (12 * 7)
    pak_bytes = build_pakfile(
        pak_entries
        or {
            "models/custom/nf_wall_large_01.mdl": b"IDST_CUSTOM_HERO_WALL_PAYLOAD" * 8,
            "materials/custom/nf_wall_large_01.vmt": b'"VertexLitGeneric" { "$basetexture" "custom/nf_wall" }',
        }
    )

    data = bytearray(HEADER_SIZE)
    data[:8] = b"VBSP" + struct.pack("<i", 20)
    table: dict[int, tuple[int, int]] = {}

    def _append_lump(idx: int, payload: bytes) -> None:
        data.extend(b"\x00" * ((-len(data)) % 4))
        table[idx] = (len(data), len(payload))
        data.extend(payload)

    if not lump0_at_tail:
        _append_lump(LUMP_ENTITIES, l0)
    _append_lump(1, l1_planes)
    _append_lump(8, l8_ldr)
    _append_lump(14, l14_models)
    _append_lump(18, l18_brushes)
    _append_lump(53, l53_hdr)

    # Lump 35 (LUMP_GAME_LUMP) containing an absolute file offset to sprp!
    data.extend(b"\x00" * ((-len(data)) % 4))
    game_off = len(data)
    sprp = struct.pack("<i", 1) + b"models/custom/nf_wall_large_01.mdl".ljust(128, b"\x00")
    sprp_off = game_off + 4 + 16
    game_payload = (
        struct.pack("<i", 1)
        + struct.pack("<iHHii", int.from_bytes(b"sprp", "big"), 0, 10, sprp_off, len(sprp))
        + sprp
    )
    table[35] = (game_off, len(game_payload))
    data.extend(game_payload)

    _append_lump(LUMP_PAKFILE, pak_bytes)
    if lump0_at_tail:
        _append_lump(LUMP_ENTITIES, l0)

    for idx, (off, ln) in table.items():
        struct.pack_into("<iiii", data, 8 + idx * 16, off, ln, 0, 0)
    return bytes(data)


def _require_wine_vbsp_toolchain() -> tuple[Path, Path, Any]:
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game directory not available on this machine")
    vbsp_exe = find_vbsp_executable(game_dir)
    if vbsp_exe is None:
        pytest.skip("vbsp.exe not available")
    launcher = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Wine/compiler launcher not ready: {launcher.diagnostic_message}")
    return game_dir, vbsp_exe, launcher


def _read_pak_zip(bsp_bytes: bytes, lumps: list[tuple[int, int, int, int]]) -> dict[str, bytes]:
    off, ln, _, _ = lumps[LUMP_PAKFILE]
    assert ln > 0
    with zipfile.ZipFile(io.BytesIO(bsp_bytes[off : off + ln])) as zf:
        return {info.filename: zf.read(info) for info in zf.infolist()}


def _kv_map(ent: list[tuple[str, str]]) -> dict[str, str]:
    return {k.lower(): v for k, v in ent}


def _find_ent(entities: list[list[tuple[str, str]]], targetname: str) -> list[tuple[str, str]]:
    for ent in entities:
        if _kv_map(ent).get("targetname", "").lower() == targetname.lower():
            return ent
    raise AssertionError(f"Entity {targetname!r} not found in BSP Lump 0")


def _mcp_call(server: MapireMcpServer, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    assert resp is not None
    content = resp["result"]["content"][0]["text"]
    return json.loads(content)


def _build_3zone_seeder_entities(*, unlock_before_open: bool = True) -> list[dict[str, Any]]:
    """Build a full 3-zone Empires seeder circuit matching emp_mountain_fortress semantics."""
    z2_conns = []
    z3_conns = [
        {"output": "OnTrigger", "target": "emp_mf_unlock_zone2", "input_name": "Trigger", "params": "", "delay": 0.0, "times": -1},
    ]
    if unlock_before_open:
        z2_conns.append({"output": "OnTrigger", "target": "emp_mf_z2_doors", "input_name": "Unlock", "params": "", "delay": 0.0, "times": -1})
        z3_conns.append({"output": "OnTrigger", "target": "emp_mf_z3_doors", "input_name": "Unlock", "params": "", "delay": 0.0, "times": -1})
    z2_conns.extend(
        [
            {"output": "OnTrigger", "target": "emp_mf_z2_doors", "input_name": "Open", "params": "", "delay": 0.1, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z2_buildlock", "input_name": "Disable", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z2_light_red", "input_name": "TurnOff", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z2_light_open", "input_name": "TurnOn", "params": "", "delay": 0.1, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z2_siren", "input_name": "PlaySound", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z2_text", "input_name": "Display", "params": "", "delay": 0.0, "times": -1},
        ]
    )
    z3_conns.extend(
        [
            {"output": "OnTrigger", "target": "emp_mf_z3_doors", "input_name": "Open", "params": "", "delay": 0.1, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z3_buildlock", "input_name": "Disable", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z3_light_red", "input_name": "TurnOff", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z3_light_open", "input_name": "TurnOn", "params": "", "delay": 0.1, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z3_siren", "input_name": "PlaySound", "params": "", "delay": 0.0, "times": -1},
            {"output": "OnTrigger", "target": "emp_mf_z3_text", "input_name": "Display", "params": "", "delay": 0.0, "times": -1},
        ]
    )
    return [
        {
            "entity_id": "seeder_auto",
            "classname": "logic_auto",
            "keyvalues": {"spawnflags": "1"},
            "connections": [
                {"output": "OnMapSpawn", "target": "emp_mf_autoseed_timer", "input_name": "Enable", "params": "", "delay": 0.0, "times": -1},
            ],
        },
        {
            "entity_id": "seeder_timer",
            "classname": "logic_timer",
            "targetname": "emp_mf_autoseed_timer",
            "keyvalues": {"RefireTime": "10", "StartDisabled": "0"},
            "connections": [
                {"output": "OnTimer", "target": "emp_mf_zone_counter", "input_name": "CountPlayersInZone", "params": "", "delay": 0.0, "times": -1},
            ],
        },
        {
            "entity_id": "seeder_zone",
            "classname": "game_zone_player",
            "targetname": "emp_mf_zone_counter",
            "connections": [
                {"output": "PlayersInCount", "target": "emp_mf_zone2_compare", "input_name": "SetValueCompare", "params": "", "delay": 0.0, "times": -1},
                {"output": "PlayersInCount", "target": "emp_mf_zone3_compare", "input_name": "SetValueCompare", "params": "", "delay": 0.0, "times": -1},
            ],
        },
        {
            "entity_id": "seeder_cmp2",
            "classname": "logic_compare",
            "targetname": "emp_mf_zone2_compare",
            "keyvalues": {"InitialValue": "0", "CompareValue": "12"},
            "connections": [
                {"output": "OnEqualTo", "target": "emp_mf_unlock_zone2", "input_name": "Trigger", "params": "", "delay": 0.0, "times": -1},
                {"output": "OnGreaterThan", "target": "emp_mf_unlock_zone2", "input_name": "Trigger", "params": "", "delay": 0.0, "times": -1},
            ],
        },
        {
            "entity_id": "seeder_cmp3",
            "classname": "logic_compare",
            "targetname": "emp_mf_zone3_compare",
            "keyvalues": {"InitialValue": "0", "CompareValue": "22"},
            "connections": [
                {"output": "OnEqualTo", "target": "emp_mf_unlock_zone3", "input_name": "Trigger", "params": "", "delay": 0.0, "times": -1},
                {"output": "OnGreaterThan", "target": "emp_mf_unlock_zone3", "input_name": "Trigger", "params": "", "delay": 0.0, "times": -1},
            ],
        },
        {
            "entity_id": "seeder_rel2",
            "classname": "logic_relay",
            "targetname": "emp_mf_unlock_zone2",
            "keyvalues": {"spawnflags": "1", "StartDisabled": "0"},
            "connections": z2_conns,
        },
        {
            "entity_id": "seeder_rel3",
            "classname": "logic_relay",
            "targetname": "emp_mf_unlock_zone3",
            "keyvalues": {"spawnflags": "1", "StartDisabled": "0"},
            "connections": z3_conns,
        },
        {"entity_id": "z2_door_a", "classname": "func_door", "targetname": "emp_mf_z2_doors", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"entity_id": "z2_door_b", "classname": "func_door", "targetname": "emp_mf_z2_doors", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"entity_id": "z3_door_a", "classname": "func_door", "targetname": "emp_mf_z3_doors", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"entity_id": "z3_door_b", "classname": "func_door", "targetname": "emp_mf_z3_doors", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"entity_id": "z2_block", "classname": "func_brush", "targetname": "emp_mf_z2_buildlock", "keyvalues": {"Solidity": "0", "StartDisabled": "0"}},
        {"entity_id": "z3_block", "classname": "func_brush", "targetname": "emp_mf_z3_buildlock", "keyvalues": {"Solidity": "0", "StartDisabled": "0"}},
        {"entity_id": "z2_lr", "classname": "light", "targetname": "emp_mf_z2_light_red", "keyvalues": {"spawnflags": "0"}},
        {"entity_id": "z2_lo", "classname": "light", "targetname": "emp_mf_z2_light_open", "keyvalues": {"spawnflags": "1"}},
        {"entity_id": "z3_lr", "classname": "light", "targetname": "emp_mf_z3_light_red", "keyvalues": {"spawnflags": "0"}},
        {"entity_id": "z3_lo", "classname": "light", "targetname": "emp_mf_z3_light_open", "keyvalues": {"spawnflags": "1"}},
        {"entity_id": "z2_siren", "classname": "ambient_generic", "targetname": "emp_mf_z2_siren", "keyvalues": {"message": "ambient/alarms/klaxon1.wav"}},
        {"entity_id": "z3_siren", "classname": "ambient_generic", "targetname": "emp_mf_z3_siren", "keyvalues": {"message": "ambient/alarms/klaxon1.wav"}},
        {"entity_id": "z2_txt", "classname": "game_text", "targetname": "emp_mf_z2_text", "keyvalues": {"message": "ZONE 2 UNLOCKED"}},
        {"entity_id": "z3_txt", "classname": "game_text", "targetname": "emp_mf_z3_text", "keyvalues": {"message": "ZONE 3 UNLOCKED"}},
    ]


# ======================================================================
# 1. Etappe 4.1: < 1 s BSP Lump-0 Entity Hotpatcher (Real VBSP + Synthetic)
# ======================================================================


def test_real_compiled_bsp_lump0_hotpatch_preserves_all_other_lumps_and_pakfile(tmp_path: Path) -> None:
    """Real Wine/native vbsp.exe proof: patch CompareValue (12->10) & light in < 0.2 s with bit-identical pakfile."""
    game_dir, vbsp_exe, launcher = _require_wine_vbsp_toolchain()

    vmf_base = _write_sealed_seeder_test_vmf(tmp_path / "emp_lump0_test.vmf")
    backend = load_vmf_scene(vmf_base, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)

    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_lump0_test",
            source_vmf_path=vmf_base,
            overlay=backend.overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.QUICK_HDR,
            staging_base_dir=tmp_path / "stage",
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
    )
    assert prep.success is True and prep.job is not None
    vbsp_res = VBSPCompileService().compile(replace(prep.job.vbsp_request, reject_leaks=True))
    assert vbsp_res.success is True and vbsp_res.output_bsp_path is not None
    bsp_path = vbsp_res.output_bsp_path
    assert bsp_path.is_file()

    # Embed a non-empty Lump 40 pakfile carrying custom hero/mprefab entries!
    hero_mdl_bytes = b"IDST_REAL_BSP_MPREFAB_HERO_MODEL" * 32
    hero_vmt_bytes = b'"VertexLitGeneric"\n{\n\t"$basetexture" "custom/hero_bunker"\n}\n'
    pak_res = pack_custom_assets(
        PakRequest(
            bsp_path=bsp_path,
            game_path=game_dir,
            extra_pak_entries=(
                ("models/custom/hero_bunker.mdl", hero_mdl_bytes),
                ("materials/custom/hero_bunker.vmt", hero_vmt_bytes),
            ),
        )
    )
    assert pak_res.success is True and pak_res.pakfile_bytes > 0

    orig_ver, orig_bytes, orig_lumps = read_bsp_raw_lumps(bsp_path)
    assert orig_ver in (19, 20, 21)
    assert orig_lumps[LUMP_PAKFILE][1] > 0

    # Hotpatch CompareValue 12 -> 10, tweak existing light & baked func_door speed, and add a new fill light!
    patch_res = patch_bsp_entities(
        bsp_path,
        entity_overrides={
            "emp_mf_zone2_compare": {"CompareValue": "10"},
            "emp_mf_z2_light": {"_light": "120 255 120 240"},
            "emp_mf_z2_doors": {"speed": "128"},
        },
        add_entities=[
            {
                "classname": "light",
                "targetname": "emp_mf_z2_fill_light",
                "origin": [0, 128, 160],
                "keyvalues": {"_light": "255 240 200 180"},
            }
        ],
        create_backup=True,
    )
    assert patch_res.ok is True
    assert patch_res.elapsed_ms < 200.0, f"Expected < 200 ms hotpatch, got {patch_res.elapsed_ms:.2f} ms"
    assert patch_res.preserved_other_lumps == HEADER_LUMPS - 1
    assert patch_res.backup_path is not None and patch_res.backup_path.is_file()
    assert patch_res.backup_path.read_bytes() == orig_bytes

    # Prove ALL 63 other lumps (geometry, lightmaps, visibility, sprp, pakfile) are 100 % bit-identical!
    new_ver, new_bytes, new_lumps = read_bsp_raw_lumps(bsp_path)
    assert new_ver == orig_ver
    for lump_idx in range(HEADER_LUMPS):
        if lump_idx == LUMP_ENTITIES:
            continue
        assert new_lumps[lump_idx] == orig_lumps[lump_idx], f"Lump {lump_idx} header changed!"
        off, ln, _, _ = orig_lumps[lump_idx]
        assert new_bytes[off : off + ln] == orig_bytes[off : off + ln], f"Lump {lump_idx} bytes mutated!"

    # Verify pakfile ZIP still unpacks identical custom entries
    pak_contents = _read_pak_zip(new_bytes, new_lumps)
    assert pak_contents["models/custom/hero_bunker.mdl"] == hero_mdl_bytes
    assert pak_contents["materials/custom/hero_bunker.vmt"] == hero_vmt_bytes

    # Verify Lump-0 entity changes & preserved I/O + baked *model
    l0_off, l0_len, _, _ = new_lumps[LUMP_ENTITIES]
    ents = parse_bsp_entity_lump(new_bytes[l0_off : l0_off + l0_len])
    cmp_ent = _find_ent(ents, "emp_mf_zone2_compare")
    assert _kv_map(cmp_ent)["comparevalue"] == "10"
    assert any(
        k == "OnGreaterThan" and "emp_mf_unlock_zone2" in v and ("," in v or "\x1b" in v)
        for k, v in cmp_ent
    )
    print(f"[BSP_HOTPATCH_METRIC] real_compiled_bsp_patch_ms={patch_res.elapsed_ms:.3f} pakfile_bytes={patch_res.pakfile_bytes}")
    assert _kv_map(_find_ent(ents, "emp_mf_z2_light"))["_light"] == "120 255 120 240"
    assert _kv_map(_find_ent(ents, "emp_mf_z2_fill_light"))["_light"] == "255 240 200 180"
    door_kv = _kv_map(_find_ent(ents, "emp_mf_z2_doors"))
    assert door_kv["speed"] == "128"
    assert door_kv["model"].startswith("*") and door_kv["model"][1:].isdigit()

    # Safety Guardrail 1: uncompiled brush entity without baked *model MUST be rejected!
    snapshot_before_reject = bsp_path.read_bytes()
    with pytest.raises(BspEntityPatchError) as exc1:
        patch_bsp_entities(
            bsp_path,
            add_entities=[{"classname": "func_brush", "targetname": "unbaked_wall"}],
        )
    assert exc1.value.code == ERR_BRUSH_GEOMETRY_CHANGED
    assert bsp_path.read_bytes() == snapshot_before_reject

    # Safety Guardrail 2: VMF with an added uncompiled world solid MUST be rejected!
    vmf_added_world = _write_sealed_seeder_test_vmf(
        tmp_path / "emp_lump0_extra_solid.vmf",
        compare_value="10",
        extra_world_solid=True,
    )
    with pytest.raises(BspEntityPatchError) as exc2:
        patch_bsp_entities(bsp_path, vmf_path=vmf_added_world)
    assert exc2.value.code == ERR_BRUSH_GEOMETRY_CHANGED
    assert bsp_path.read_bytes() == snapshot_before_reject

    # Safety Guardrail 3: VMF with resized func_door solid MUST be rejected!
    vmf_resized_door = _write_sealed_seeder_test_vmf(
        tmp_path / "emp_lump0_resized_door.vmf",
        compare_value="10",
        door_x1=192,
    )
    with pytest.raises(BspEntityPatchError) as exc3:
        patch_bsp_entities(bsp_path, vmf_path=vmf_resized_door)
    assert exc3.value.code == ERR_BRUSH_GEOMETRY_CHANGED
    assert bsp_path.read_bytes() == snapshot_before_reject

    # Valid VMF entity-only sync (identical solids, CompareValue changed to 8) MUST succeed!
    vmf_entity_only = _write_sealed_seeder_test_vmf(
        tmp_path / "emp_lump0_entity_only.vmf",
        compare_value="8",
        light_color="80 200 255 260",
    )
    sync_res = patch_bsp_entities(bsp_path, vmf_path=vmf_entity_only, create_backup=False)
    assert sync_res.ok is True and sync_res.elapsed_ms < 200.0
    _, synced_bytes, synced_lumps = read_bsp_raw_lumps(bsp_path)
    s0_off, s0_len, _, _ = synced_lumps[LUMP_ENTITIES]
    synced_ents = parse_bsp_entity_lump(synced_bytes[s0_off : s0_off + s0_len])
    assert _kv_map(_find_ent(synced_ents, "emp_mf_zone2_compare"))["comparevalue"] == "8"
    assert _kv_map(_find_ent(synced_ents, "emp_mf_z2_light"))["_light"] == "80 200 255 260"


def test_bsp_lump0_in_place_relocate_tail_reuse_and_mcp_dispatch(tmp_path: Path) -> None:
    """Verify in_place, relocated_tail, tail_reuse, dry_run, strict_targets & MCP mapire_patch_bsp_entities."""
    base_l0 = (
        '{\n"classname" "worldspawn"\n"skyname" "empsky_day1"\n}\n'
        '{\n"classname" "logic_compare"\n"targetname" "emp_mf_zone2_compare"\n'
        '"CompareValue" "12"\n"OnEqualTo" "emp_mf_unlock_zone2\x1bTrigger\x1b\x1b0\x1b-1"\n'
        '"OnGreaterThan" "emp_mf_unlock_zone2\x1bTrigger\x1b\x1b0\x1b-1"\n}\n'
        '{\n"classname" "light"\n"targetname" "emp_mf_z2_light"\n"_light" "255 60 60 200"\n}\n'
        '{\n"classname" "func_door"\n"targetname" "emp_mf_z2_doors"\n"model" "*1"\n"wait" "-1"\n}\n'
    )
    bsp_path = tmp_path / "synth_test.bsp"
    orig_bytes = _build_synthetic_bsp(base_l0, lump0_at_tail=False)
    bsp_path.write_bytes(orig_bytes)
    _, _, orig_lumps = read_bsp_raw_lumps(bsp_path)

    # 1) Smaller/equal edit -> in_place
    r1 = patch_bsp_entities(
        bsp_path,
        entity_overrides={"emp_mf_zone2_compare": {"CompareValue": "10"}},
        create_backup=True,
    )
    assert r1.ok and r1.placement_mode == "in_place" and r1.elapsed_ms < 200.0
    assert (tmp_path / "synth_test.bsp.bak").read_bytes() == orig_bytes

    # 2) Growing Lump 0 past original span -> relocated_tail (4-byte aligned, Lump 35/40 untouched!)
    r2 = patch_bsp_entities(
        bsp_path,
        add_entities=[
            {"classname": "light", "targetname": f"extra_light_{i}", "origin": [i * 32, 0, 128], "keyvalues": {"_light": "255 255 255 200"}}
            for i in range(6)
        ],
        create_backup=False,
    )
    assert r2.ok and r2.placement_mode == "relocated_tail" and r2.lump0_offset % 4 == 0
    _, b2, l2 = read_bsp_raw_lumps(bsp_path)
    for idx in range(1, HEADER_LUMPS):
        assert l2[idx] == orig_lumps[idx]
        off, ln, _, _ = orig_lumps[idx]
        assert b2[off : off + ln] == orig_bytes[off : off + ln]

    # 3) Subsequent edit at tail -> tail_reuse (no unbounded file growth!)
    r3 = patch_bsp_entities(
        bsp_path,
        delete_targetnames=["extra_light_5"],
        create_backup=False,
    )
    assert r3.ok and r3.placement_mode == "tail_reuse" and r3.deleted_entities == 1

    # 4) dry_run leaves disk untouched & strict_targets raises ERR_ENTITY_NOT_FOUND
    before_dry = bsp_path.read_bytes()
    r_dry = patch_bsp_entities(
        bsp_path,
        entity_overrides={"emp_mf_zone2_compare": {"CompareValue": "99"}},
        dry_run=True,
    )
    assert r_dry.ok and r_dry.dry_run is True and r_dry.placement_mode == "dry_run"
    assert bsp_path.read_bytes() == before_dry

    with pytest.raises(BspEntityPatchError) as exc_nf:
        patch_bsp_entities(bsp_path, entity_overrides={"nonexistent_ent": {"CompareValue": "1"}}, strict_targets=True)
    assert exc_nf.value.code == ERR_ENTITY_NOT_FOUND

    # 5) MCP JSON-RPC tool dispatch (success + structured error guardrail)
    server = MapireMcpServer()
    mcp_ok = _mcp_call(
        server,
        "mapire_patch_bsp_entities",
        {
            "bsp_path": str(bsp_path),
            "entity_overrides": {"emp_mf_zone2_compare": {"CompareValue": "11"}},
            "create_backup": False,
        },
    )
    assert mcp_ok["ok"] is True and mcp_ok["elapsed_ms"] < 200.0
    assert mcp_ok["pakfile_bytes"] == orig_lumps[LUMP_PAKFILE][1]

    mcp_err = _mcp_call(
        server,
        "mapire_patch_bsp_entities",
        {
            "bsp_path": str(bsp_path),
            "add_entities": [{"classname": "trigger_multiple", "targetname": "bad_uncompiled_trigger"}],
        },
    )
    assert mcp_err["ok"] is False and mcp_err["error_code"] == ERR_BRUSH_GEOMETRY_CHANGED


# ======================================================================
# 2. Etappe 4.2: Deterministic Entity I/O Simulator (3-Zone Seeder)
# ======================================================================


def test_io_simulator_3zone_seeder_auto_counter_one_way_stability() -> None:
    """Simulate 4 -> 12 -> 22 -> 8 players via auto-counter: prove strict one-way stability."""
    entities = _build_3zone_seeder_entities(unlock_before_open=True)

    # Phase 1: 4 players only -> both Zone 2 and Zone 3 remain closed & locked!
    r_low = simulate_io_logic(
        entities,
        stimuli=[
            {"at_sec": 0.0, "event": "map_spawn"},
            {"at_sec": 2.0, "player_count": 4},
        ],
        horizon_sec=15.0,
    )
    assert r_low["all_invariants_ok"] is True
    assert all(d["state"] == "closed" for d in r_low["final_state"]["emp_mf_z2_doors"]["instances"])
    assert all(d["state"] == "closed" for d in r_low["final_state"]["emp_mf_z3_doors"]["instances"])
    assert r_low["final_state"]["emp_mf_z2_buildlock"]["disabled"] is False
    assert r_low["final_state"]["emp_mf_z3_buildlock"]["disabled"] is False

    # Phase 2: 4 -> 12 players -> Zone 2 unlocks, Zone 3 stays closed!
    r_mid = simulate_io_logic(
        entities,
        stimuli=[
            {"at_sec": 0.0, "event": "map_spawn"},
            {"at_sec": 2.0, "player_count": 4},
            {"at_sec": 15.0, "player_count": 12},
        ],
        horizon_sec=25.0,
    )
    assert r_mid["all_invariants_ok"] is True
    assert all(d["state"] == "open" for d in r_mid["final_state"]["emp_mf_z2_doors"]["instances"])
    assert r_mid["final_state"]["emp_mf_z2_buildlock"]["disabled"] is True
    assert r_mid["final_state"]["emp_mf_z2_buildlock"]["is_solid"] is False
    assert all(d["state"] == "closed" for d in r_mid["final_state"]["emp_mf_z3_doors"]["instances"])

    # Phase 3: Full 4 -> 12 -> 22 -> 8 ramp-up & drop -> BOTH zones stay 100 % open!
    r_full = simulate_io_logic(
        entities,
        stimuli=[
            {"at_sec": 0.0, "event": "map_spawn"},
            {"at_sec": 2.0, "player_count": 4},
            {"at_sec": 15.0, "player_count": 12},
            {"at_sec": 28.0, "player_count": 22},
            {"at_sec": 42.0, "player_count": 8},
        ],
        horizon_sec=65.0,
        assertions=[
            {"target": "emp_mf_z2_doors", "field": "state", "equals": "open"},
            {"target": "emp_mf_z3_doors", "field": "state", "equals": "open"},
            {"target": "emp_mf_z2_buildlock", "field": "disabled", "equals": True},
            {"target": "emp_mf_z3_buildlock", "field": "disabled", "equals": True},
            {"target": "emp_mf_unlock_zone2", "field": "trigger_count", "equals": 1},
            {"target": "emp_mf_unlock_zone3", "field": "trigger_count", "equals": 1},
            {"target": "emp_mf_z2_light_red", "field": "on", "equals": False},
            {"target": "emp_mf_z2_light_open", "field": "on", "equals": True},
            {"target": "emp_mf_z3_light_red", "field": "on", "equals": False},
            {"target": "emp_mf_z3_light_open", "field": "on", "equals": True},
            {"target": "emp_mf_z2_siren", "field": "play_count", "equals": 1},
            {"target": "emp_mf_z3_siren", "field": "play_count", "equals": 1},
            {"target": "emp_mf_z2_text", "field": "display_count", "equals": 1},
            {"target": "emp_mf_z3_text", "field": "display_count", "equals": 1},
        ],
    )
    assert r_full["ok"] is True
    assert r_full["all_invariants_ok"] is True
    assert r_full["all_assertions_ok"] is True
    assert r_full["final_player_count"] == 8
    assert r_full["warnings"] == []
    assert r_full["broken_targets"] == []
    assert r_full["invariants"]["one_way_doors_never_reclosed"]["ok"] is True
    assert r_full["invariants"]["buildlocks_never_reenabled"]["ok"] is True


def test_io_simulator_plugin_relay_zone3_cascade_to_zone2_one_way() -> None:
    """Plugin trigger emp_mf_unlock_zone3 at 4 players cascades into Zone 2 & stays one-way at 2 players."""
    entities = _build_3zone_seeder_entities(unlock_before_open=True)
    res = simulate_io_logic(
        entities,
        stimuli=[
            {"at_sec": 0.0, "event": "map_spawn"},
            {"at_sec": 2.0, "player_count": 4},
            {"at_sec": 5.0, "event": "fire_input", "target": "emp_mf_unlock_zone3", "input": "Trigger"},
            {"at_sec": 18.0, "player_count": 8},
            {"at_sec": 25.0, "event": "fire_input", "target": "emp_mf_unlock_zone3", "input": "Trigger"},
            {"at_sec": 35.0, "player_count": 2},
        ],
        horizon_sec=50.0,
        assertions=[
            {"target": "emp_mf_z2_doors", "field": "state", "equals": "open"},
            {"target": "emp_mf_z3_doors", "field": "state", "equals": "open"},
            {"target": "emp_mf_z2_buildlock", "field": "disabled", "equals": True},
            {"target": "emp_mf_z3_buildlock", "field": "disabled", "equals": True},
            {"target": "emp_mf_unlock_zone2", "field": "trigger_count", "equals": 1},
            {"target": "emp_mf_unlock_zone3", "field": "trigger_count", "equals": 1},
            {"target": "emp_mf_z2_siren", "field": "play_count", "equals": 1},
            {"target": "emp_mf_z3_siren", "field": "play_count", "equals": 1},
        ],
    )
    assert res["all_invariants_ok"] is True
    assert res["all_assertions_ok"] is True
    assert res["final_player_count"] == 2
    assert res["warnings"] == []


def test_io_simulator_locked_door_guard_math_counter_loop_and_mcp(tmp_path: Path) -> None:
    """Verify Starts-Locked detection, math_counter, infinite-loop guard, broken targets & MCP dispatch."""
    # 1) Starts Locked (spawnflags=2048) without Unlock -> catches real Source 2013 door block!
    locked_entities = _build_3zone_seeder_entities(unlock_before_open=False)
    r_locked = simulate_io_logic(
        locked_entities,
        stimuli=[
            {"at_sec": 0.0, "event": "map_spawn"},
            {"at_sec": 5.0, "player_count": 24},
        ],
        horizon_sec=25.0,
    )
    assert r_locked["invariants"]["no_locked_door_open_failures"]["ok"] is False
    assert set(r_locked["invariants"]["no_locked_door_open_failures"]["blocked_doors"]) == {
        "emp_mf_z2_doors",
        "emp_mf_z3_doors",
    }
    assert all(d["state"] == "closed" for d in r_locked["final_state"]["emp_mf_z2_doors"]["instances"])

    # 2) math_counter (Add/Subtract/OnHitMax/OnHitMin) + broken target detection
    counter_ents = [
        SimEntitySpec(
            "mc1",
            "math_counter",
            "cap_counter",
            keyvalues=(("startvalue", "0"), ("min", "0"), ("max", "2")),
            connections=(
                EntityOutputEntry("OnHitMax", "victory_light", "TurnOn", "", 0.0, -1),
                EntityOutputEntry("OnHitMin", "ghost_missing_target", "Trigger", "", 0.0, -1),
            ),
        ),
        SimEntitySpec("lt1", "light", "victory_light", keyvalues=(("spawnflags", "1"),)),
    ]
    r_mc = simulate_io_logic(
        counter_ents,
        stimuli=[
            {"at_sec": 1.0, "event": "fire_input", "target": "cap_counter", "input": "Add", "params": "1"},
            {"at_sec": 2.0, "event": "fire_input", "target": "cap_counter", "input": "Add", "params": "1"},
        ],
    )
    assert r_mc["final_state"]["cap_counter"]["value"] == 2.0
    assert r_mc["final_state"]["victory_light"]["on"] is True
    assert r_mc["invariants"]["no_broken_targets"]["ok"] is False
    assert r_mc["broken_targets"][0]["target"] == "ghost_missing_target"

    # 3) Infinite loop guard (ping-pong relays halted cleanly at max_events=25)
    loop_ents = [
        {
            "classname": "logic_relay",
            "targetname": "ping",
            "connections": [{"output": "OnTrigger", "target": "pong", "input_name": "Trigger", "delay": 0.0}],
        },
        {
            "classname": "logic_relay",
            "targetname": "pong",
            "connections": [{"output": "OnTrigger", "target": "ping", "input_name": "Trigger", "delay": 0.0}],
        },
    ]
    r_loop = simulate_io_logic(
        loop_ents,
        stimuli=[{"at_sec": 0.0, "event": "fire_input", "target": "ping", "input": "Trigger"}],
        max_events=25,
    )
    assert r_loop["loop_guard_triggered"] is True
    assert r_loop["processed_events"] == 25
    assert r_loop["invariants"]["no_infinite_loop"]["ok"] is False

    # 4) MCP JSON-RPC dispatch: both direct entities & reading from a compiled .bsp Lump 0
    server = MapireMcpServer()
    mcp_inline = _mcp_call(
        server,
        "mapire_simulate_io_logic",
        {
            "entities": _build_3zone_seeder_entities(unlock_before_open=True),
            "stimuli": [
                {"at_sec": 0.0, "event": "map_spawn"},
                {"at_sec": 5.0, "event": "fire_input", "target": "emp_mf_unlock_zone3", "input": "Trigger"},
            ],
            "horizon_sec": 15.0,
        },
    )
    assert mcp_inline["ok"] is True and mcp_inline["all_invariants_ok"] is True

    bsp_l0 = (
        '{\n"classname" "worldspawn"\n}\n'
        '{\n"classname" "logic_auto"\n"OnMapSpawn" "gate_door\x1bOpen\x1b\x1b0.5\x1b-1"\n}\n'
        '{\n"classname" "func_door"\n"targetname" "gate_door"\n"model" "*1"\n"wait" "-1"\n"spawnflags" "0"\n}\n'
    )
    sim_bsp = tmp_path / "sim_source.bsp"
    sim_bsp.write_bytes(_build_synthetic_bsp(bsp_l0))
    mcp_bsp = _mcp_call(
        server,
        "mapire_simulate_io_logic",
        {
            "bsp_path": str(sim_bsp),
            "stimuli": [{"at_sec": 0.0, "event": "map_spawn"}],
            "assertions": [{"target": "gate_door", "field": "state", "equals": "open"}],
        },
    )
    assert mcp_bsp["ok"] is True
    assert mcp_bsp["all_invariants_ok"] is True
    assert mcp_bsp["all_assertions_ok"] is True


# ======================================================================
# 3. Etappe 4.3: Roof-Aware Atmosphere Nodes & Adaptive Lightmap Scales
# ======================================================================


def _write_sealed_bunker_and_courtyard_vmf(path: Path) -> Path:
    """Write a sealed VMF shell enclosing an open courtyard (skybox ceiling at Z=1536) for Etappe 4.3."""
    world_solids = [
        _box_solid_vmf(10, 100, -4096, -4096, -64, 4096, 4096, 0, STOCK_CONCRETE, 32),  # ground slab
        _box_solid_vmf(11, 110, -4096, -4096, 1536, 4096, 4096, 1600, STOCK_SKY, 64),  # sky ceiling
        _box_solid_vmf(12, 120, -4160, -4096, -64, -4096, 4096, 1600, STOCK_SKY, 64),  # west sky
        _box_solid_vmf(13, 130, 4096, -4096, -64, 4160, 4096, 1600, STOCK_SKY, 64),    # east sky
        _box_solid_vmf(14, 140, -4096, -4160, -64, 4096, -4096, 1600, STOCK_SKY, 64),  # south sky
        _box_solid_vmf(15, 150, -4096, 4096, -64, 4096, 4160, 1600, STOCK_SKY, 64),    # north sky
    ]
    text = f"""versioninfo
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
\t"skyname" "{STOCK_SKYNAME}"
{chr(10).join(world_solids)}
}}
entity
{{
\t"id" "600"
\t"classname" "emp_info_player_imp"
\t"origin" "0 -900 32"
\t"angles" "0 90 0"
}}
entity
{{
\t"id" "601"
\t"classname" "emp_info_player_nf"
\t"origin" "0 900 32"
\t"angles" "0 -90 0"
}}
"""
    path.write_text(text, encoding="utf-8")
    return path


def test_atmosphere_nodes_and_lightmap_scales_vmf_and_procedural_native(tmp_path: Path) -> None:
    """Verify Etappe 4.3 on VMF-Overlay & Procedural: 0 dupes, indoor/outdoor split, tools/* untouched, 0 leaks, 0 VIS splitters."""
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"

    # ------------------------------------------------------------------
    # Part A: VMF-Overlay sealed courtyard + roofed bunker + distant wall
    # ------------------------------------------------------------------
    vmf_path = _write_sealed_bunker_and_courtyard_vmf(tmp_path / "emp_finish_qa.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Add roofed bunker + embrasure (func_detail for 0 VIS splitters!), normal near wall,
    # distant retaining wall, and tools/toolsnodraw + tools/toolsskybox brushes.
    bunker_brushes = (
        make_box_brush("br_bunker_floor", (-512, -512, 0), (512, 512, 32), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("br_bunker_roof", (-512, -512, 224), (512, 512, 256), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("br_bunker_embrasure", (-64, 480, 96), (64, 512, 160), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("br_near_wall", (-256, 1024, 0), (256, 1088, 192), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("br_distant_retaining", (2400, -1024, 0), (2656, 1024, 768), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("br_tool_nodraw", (-128, -960, 0), (128, -896, 128), material=STOCK_NODRAW, target_class="func_detail"),
        make_box_brush("br_tool_clip", (192, -960, 0), (320, -896, 128), material=STOCK_CLIP, target_class="func_detail"),
    )
    pre_tool_scales = {
        b.brush_id: [f.lightmap_scale for f in b.faces]
        for b in bunker_brushes
        if b.brush_id in ("br_tool_nodraw", "br_tool_clip")
    }
    backend.apply_overlay(
        replace(backend.overlay, convex_brushes=bunker_brushes),
    )
    ov_before_batch = backend.overlay
    assert backend.history.can_undo is True

    # Execute BOTH Etappe 4.3 ops atomically in 1x ACID batch (1x Ctrl+Z)!
    next_ov, step_results = validate_and_build_vmf_batch(
        backend,
        [
            {
                "op": "auto_place_atmosphere_nodes",
                "scan_cell_hu": 256.0,
                "bounds_xy": [-1400.0, -1400.0, 1400.0, 1400.0],
                "anchor_points_hu": [[0.0, 0.0, 32.0], [0.0, 900.0, 0.0]],
                "min_cubemap_spacing_hu": 512.0,
                "min_indoor_cubemap_spacing_hu": 384.0,
                "min_soundscape_spacing_hu": 512.0,
            },
            {
                "op": "optimize_brush_lightmap_scales",
                "distant_radius_hu": 1200.0,
            },
        ],
    )
    backend.apply_overlay(next_ov)
    r_atmo, r_lm = step_results[0], step_results[1]

    # 1) Cubemaps placed at visor height (+64 HU) in BOTH indoor bunker and outdoor courtyard
    assert r_atmo["cubemaps_created"] >= 2
    assert r_atmo["indoor_cubemaps_created"] >= 1
    assert r_atmo["outdoor_cubemaps_created"] >= 1
    cms = [e for e in backend.overlay.added_entities if e.classname == "env_cubemap"]
    assert len(cms) == r_atmo["cubemaps_created"]
    indoor_cms = [e for e in cms if -512 <= e.origin[0] <= 512 and -512 <= e.origin[1] <= 512]
    assert indoor_cms, "Expected at least one indoor env_cubemap inside the roofed bunker"
    assert all(abs(e.origin[2] - (32.0 + VISOR_HEIGHT_HU)) <= 4.0 for e in indoor_cms)

    # 2) Paired indoor vs outdoor env_soundscapes cleanly separated across the roof boundary!
    assert r_atmo["soundscapes_created"] >= 2
    assert r_atmo["indoor_soundscapes_created"] >= 1
    assert r_atmo["outdoor_soundscapes_created"] >= 1
    assert r_atmo["indoor_soundscapes_created"] == r_atmo["outdoor_soundscapes_created"]
    ssc = [e for e in backend.overlay.added_entities if e.classname == "env_soundscape"]
    in_ssc = [e for e in ssc if dict(e.keyvalues).get("soundscape") == DEFAULT_INDOOR_SOUNDSCAPE]
    out_ssc = [e for e in ssc if dict(e.keyvalues).get("soundscape") == DEFAULT_OUTDOOR_SOUNDSCAPE]
    assert in_ssc and out_ssc
    assert all(-512.0 <= e.origin[0] <= 512.0 and -512.0 <= e.origin[1] <= 512.0 for e in in_ssc)
    assert all(not (-512.0 <= e.origin[0] <= 512.0 and -512.0 <= e.origin[1] <= 512.0) for e in out_ssc)

    # 3) Repeat call MUST produce 0 duplicate cubemaps & 0 duplicate soundscapes!
    ov_repeat, rep_res = validate_and_build_vmf_batch(
        backend,
        [
            {
                "op": "auto_place_atmosphere_nodes",
                "scan_cell_hu": 256.0,
                "bounds_xy": [-1400.0, -1400.0, 1400.0, 1400.0],
                "anchor_points_hu": [[0.0, 0.0, 32.0], [0.0, 900.0, 0.0]],
                "min_cubemap_spacing_hu": 512.0,
                "min_indoor_cubemap_spacing_hu": 384.0,
                "min_soundscape_spacing_hu": 512.0,
            }
        ],
    )
    assert rep_res[0]["cubemaps_created"] == 0
    assert rep_res[0]["soundscapes_created"] == 0
    assert len(ov_repeat.added_entities) == len(backend.overlay.added_entities)

    # 4) Adaptive lightmapscale: 8 at embrasure/interior, 16 near, 32/64 distant retaining, tools/* untouched!
    assert r_lm["faces_updated"] > 0
    assert r_lm["tool_faces_skipped"] >= 12
    assert r_lm["luxel_savings_pct"] > 0.0
    by_id = {b.brush_id: b for b in backend.overlay.convex_brushes}
    assert any(f.lightmap_scale == 8 for f in by_id["br_bunker_embrasure"].faces if not is_tool_material(f.material))
    assert any(f.lightmap_scale == 16 for f in by_id["br_near_wall"].faces if not is_tool_material(f.material))
    assert any(f.lightmap_scale in (32, 64) for f in by_id["br_distant_retaining"].faces if not is_tool_material(f.material))
    for tid, orig_scales in pre_tool_scales.items():
        assert [f.lightmap_scale for f in by_id[tid].faces] == orig_scales

    # 5) 0 Leaks & 0 VIS-splitters introduced by Etappe 4.3!
    leak_report = scan_live_leaks_for_vmf(backend)
    assert leak_report.has_leak is False, f"Unexpected leak after finish batch: {leak_report}"
    vis_report = scan_vis_splitters_for_vmf(backend)
    assert len(vis_report.findings) == 0, f"Unexpected VIS splitters: {vis_report.findings}"

    # 6) 1× Ctrl+Z Undo restores exact pre-batch state atomically!
    assert backend.undo() is True
    assert backend.overlay == ov_before_batch

    # ------------------------------------------------------------------
    # Part B: Procedural scene with 180° rotational symmetry & 1× Ctrl+Z
    # ------------------------------------------------------------------
    state = ensure_valid(
        ProjectState(
            map_name="emp_finish_proc",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=42,
            be_base=Base(Faction.BE, -1600.0, -1600.0),
            nf_base=Base(Faction.NF, 1600.0, 1600.0),
            resources=(Resource("r_mid", 0.0, 0.0),),
            routes=(),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
            symmetry_mode=SymmetryMode.POINT_180,
        )
    )
    terrain_res = generate_terrain(state)
    z_g = float(terrain_res.heightfield.sample_world(768.0, 768.0))
    z_m = float(terrain_res.heightfield.sample_world(-768.0, -768.0))
    proc_brushes = (
        make_box_brush("p_floor", (512, 512, z_g), (1024, 1024, z_g + 32), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_roof", (512, 512, z_g + 224), (1024, 1024, z_g + 256), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_emb", (704, 992, z_g + 96), (832, 1024, z_g + 160), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_floor_m", (-1024, -1024, z_m), (-512, -512, z_m + 32), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_roof_m", (-1024, -1024, z_m + 224), (-512, -512, z_m + 256), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_distant", (2600, -1024, 0), (2856, 1024, 768), material=STOCK_CONCRETE, target_class="func_detail"),
        make_box_brush("p_sky", (-256, -256, 1024), (256, 256, 1088), material=STOCK_SKY, target_class="worldspawn"),
    )
    p_sky_orig = [f.lightmap_scale for f in proc_brushes[-1].faces]
    state = replace(state, convex_brushes=proc_brushes)
    ctrl = ProjectController(state)

    cmd, p_results = validate_and_build_procedural_batch(
        ctrl.state,
        terrain_res,
        [
            {
                "op": "auto_place_atmosphere_nodes",
                "scan_cell_hu": 256.0,
                "bounds_xy": [-1400.0, -1400.0, 1400.0, 1400.0],
                "anchor_points_hu": [[768.0, 768.0, z_g + 32.0]],
                "mirror_180": True,
            },
            {
                "op": "optimize_brush_lightmap_scales",
                "distant_radius_hu": 1200.0,
                "mirror_180": True,
            },
        ],
    )
    ctrl.execute(cmd)
    assert p_results[0]["cubemaps_created"] >= 2
    assert p_results[0]["indoor_cubemaps_created"] >= 2  # original + 180° mirrored indoor bunker!
    assert p_results[0]["soundscapes_created"] >= 2
    assert p_results[1]["faces_updated"] > 0

    # Skybox brush faces untouched!
    p_sky_after = next(b for b in ctrl.state.convex_brushes if b.brush_id == "p_sky")
    assert [f.lightmap_scale for f in p_sky_after.faces] == p_sky_orig

    # Repeat call on procedural state -> 0 duplicate cubemaps & 0 duplicate soundscapes!
    _cmd2, p_rep = validate_and_build_procedural_batch(
        ctrl.state,
        terrain_res,
        [
            {
                "op": "auto_place_atmosphere_nodes",
                "scan_cell_hu": 256.0,
                "bounds_xy": [-1400.0, -1400.0, 1400.0, 1400.0],
                "anchor_points_hu": [[768.0, 768.0, z_g + 32.0]],
                "mirror_180": True,
            }
        ],
    )
    assert p_rep[0]["cubemaps_created"] == 0
    assert p_rep[0]["soundscapes_created"] == 0

    # 1× Ctrl+Z Undo restores exact pre-batch state!
    assert ctrl.undo() == state
    assert ctrl.state == state


def test_io_logic_simulator_supports_native_empires_playercount_listener() -> None:
    """Native Empires 2.39 ``emp_logic_playercount_listener`` drives 4->16->28p 3-zone seeder chains."""
    from core.scene.vmf_io_picker import suggest_fgd_inputs_for_classname, suggest_fgd_outputs_for_classname

    assert "OutValue" in suggest_fgd_outputs_for_classname("emp_logic_playercount_listener")
    assert "Disable" in suggest_fgd_inputs_for_classname("emp_logic_playercount_listener")
    assert "SetValueCompare" in suggest_fgd_inputs_for_classname("logic_compare")
    assert "OnGreaterThan" in suggest_fgd_outputs_for_classname("logic_compare")

    entities = [
        {
            "classname": "emp_logic_playercount_listener",
            "targetname": "seeder_pc",
            "keyvalues": {"TeamNum": "0", "AliveOnly": "0", "StartDisabled": "0"},
            "connections": [
                {"output": "OutValue", "target": "cmp_zone2", "input_name": "SetValueCompare", "delay": 0.0},
                {"output": "OutValue", "target": "cmp_zone3", "input_name": "SetValueCompare", "delay": 0.0},
            ],
        },
        {
            "classname": "logic_compare",
            "targetname": "cmp_zone2",
            "keyvalues": {"InitialValue": "0", "CompareValue": "14"},
            "connections": [
                {"output": "OnGreaterThan", "target": "rel_unlock_z2", "input_name": "Trigger", "delay": 0.0},
            ],
        },
        {
            "classname": "logic_compare",
            "targetname": "cmp_zone3",
            "keyvalues": {"InitialValue": "0", "CompareValue": "24"},
            "connections": [
                {"output": "OnGreaterThan", "target": "rel_unlock_z3", "input_name": "Trigger", "delay": 0.0},
            ],
        },
        {
            "classname": "logic_relay",
            "targetname": "rel_unlock_z2",
            "keyvalues": {"spawnflags": "1"},
            "connections": [
                {"output": "OnTrigger", "target": "door_z2", "input_name": "Unlock", "delay": 0.0},
                {"output": "OnTrigger", "target": "door_z2", "input_name": "Open", "delay": 0.1},
                {"output": "OnTrigger", "target": "lock_z2", "input_name": "Disable", "delay": 0.1},
            ],
        },
        {
            "classname": "logic_relay",
            "targetname": "rel_unlock_z3",
            "keyvalues": {"spawnflags": "1"},
            "connections": [
                {"output": "OnTrigger", "target": "door_z3", "input_name": "Unlock", "delay": 0.0},
                {"output": "OnTrigger", "target": "door_z3", "input_name": "Open", "delay": 0.1},
                {"output": "OnTrigger", "target": "lock_z3", "input_name": "Disable", "delay": 0.1},
            ],
        },
        {"classname": "func_door", "targetname": "door_z2", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"classname": "func_door", "targetname": "door_z3", "keyvalues": {"wait": "-1", "spawnflags": "2048"}},
        {"classname": "func_brush", "targetname": "lock_z2", "keyvalues": {"StartDisabled": "0", "Solidity": "0"}},
        {"classname": "func_brush", "targetname": "lock_z3", "keyvalues": {"StartDisabled": "0", "Solidity": "0"}},
    ]

    # 8 players -> both doors stay closed
    r8 = simulate_io_logic(entities, stimuli=[{"at_sec": 1.0, "player_count": 8}])
    assert r8["all_invariants_ok"] is True
    assert r8["final_state"]["door_z2"]["state"] == "closed"
    assert r8["final_state"]["door_z3"]["state"] == "closed"
    assert r8["final_state"]["seeder_pc"]["emit_count"] == 1

    # 8 -> 16 -> 28 -> 6 players -> Zone 2 & Zone 3 unlock one-way and NEVER re-close!
    r_full = simulate_io_logic(
        entities,
        stimuli=[
            {"at_sec": 1.0, "player_count": 8},
            {"at_sec": 5.0, "player_count": 16},
            {"at_sec": 10.0, "player_count": 28},
            {"at_sec": 20.0, "player_count": 6},
        ],
    )
    assert r_full["all_invariants_ok"] is True
    assert r_full["final_state"]["door_z2"]["state"] == "open"
    assert r_full["final_state"]["door_z3"]["state"] == "open"
    assert r_full["final_state"]["lock_z2"]["is_solid"] is False
    assert r_full["final_state"]["lock_z3"]["is_solid"] is False
    assert r_full["final_state"]["seeder_pc"]["emit_count"] == 4
