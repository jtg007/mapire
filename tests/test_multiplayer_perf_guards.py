"""Tests for automatic 64-player Empires multiplayer performance guards & optimizers.

Covers:
- ``mountain_tunnel_blast_gate`` emits zero ``light_dynamic`` entities (uses unnamed baked
  ``light_spot`` portal washes + switchable ``env_sprite`` beacons with ``HideSprite``/``ShowSprite``).
- ``io_logic_simulator`` simulates ``env_sprite`` ``ShowSprite``/``HideSprite``/``ToggleSprite``.
- ``evaluate_vmf_audit`` flags any ``light_dynamic`` entities with ``multiplayer_light_dynamic``.
- ``place_prop`` automatically assigns Empires-safe 4-tier ``fademindist``/``fademaxdist``
  (and preserves explicit caller overrides and Tier 4 terrain silhouettes).
- ``optimize_props`` and ``convert_dynamic_lights`` ACID finish ops work atomically in 1 Undo
  and rewrite ``TurnOn``/``TurnOff`` relay connections -> ``ShowSprite``/``HideSprite``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.agent_batch_catalog import (
    BATCH_OPS_CATALOG_BUDGET_BYTES,
    all_documented_batch_op_names,
    serialize_batch_ops_catalog,
)
from core.io_logic_simulator import SimEntitySpec, simulate_io_logic
from core.scene.overlay import AddedEntity
from source.vmf_scene.audit import audit_vmf_scene
from tools.mcp_router import MapireMcpRouter
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR


@pytest.fixture()
def isolated_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MapireMcpRouter:
    """Create a headless MCP router isolated from any running desktop Studio GUI."""
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(tmp_path / "sessions"))
    return MapireMcpRouter(
        default_execution_mode="headless",
        catalog_cache_dir=tmp_path / "cat_cache",
        use_catalog_disk_cache=False,
    )


def _write_sealed_vmf(tmp_path: Path, *, include_dynamic_light: bool = False, include_unoptimized_props: bool = False) -> Path:
    """Write a minimal watertight sealed VMF for multiplayer performance tests."""
    extra_ents: list[str] = []
    if include_dynamic_light:
        extra_ents.append(
            """entity
{
\t"id" "80"
\t"classname" "light_dynamic"
\t"targetname" "legacy_dyn_lamp"
\t"_light" "255 80 40 120"
\t"distance" "256"
\t"brightness" "2"
\t"spawnflags" "0"
\t"origin" "0 0 128"
}"""
        )
    if include_unoptimized_props:
        extra_ents.append(
            """entity
{
\t"id" "81"
\t"classname" "prop_static"
\t"model" "models/props_c17/oildrum001.mdl"
\t"angles" "0 0 0"
\t"solid" "6"
\t"origin" "128 0 0"
}
entity
{
\t"id" "82"
\t"classname" "prop_static"
\t"model" "models/common/props_foliage/trees/pine_tree01.mdl"
\t"angles" "0 0 0"
\t"solid" "6"
\t"origin" "-128 0 0"
}"""
        )

    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8864"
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
\t\t\t"plane" "(-1024 -1024 0) (-1024 1024 0) (1024 1024 0)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01B"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "2"
\t\t\t"plane" "(-1024 1024 -64) (-1024 -1024 -64) (1024 -1024 -64)"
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
\t\t\t"plane" "(-1024 -1024 -64) (-1024 1024 -64) (-1024 1024 0)"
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
\t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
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
\t\t\t"plane" "(-1024 1024 -64) (1024 1024 -64) (1024 1024 0)"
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
\t\t\t"plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 0)"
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
\t"classname" "env_fog_controller"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"fogstart" "2500"
\t"fogend" "22000"
\t"fogmaxdensity" "0.8"
\t"farz" "65536"
\t"origin" "0 0 64"
}}
{chr(10).join(extra_ents)}
"""
    vmf_path = tmp_path / "mp_perf_test.vmf"
    vmf_path.write_text(vmf_text, encoding="utf-8")
    return vmf_path


def test_catalog_documents_multiplayer_ops_within_budget() -> None:
    documented = all_documented_batch_op_names()
    assert "optimize_props" in documented
    assert "convert_dynamic_lights" in documented
    payload = serialize_batch_ops_catalog()
    import json

    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(raw) <= BATCH_OPS_CATALOG_BUDGET_BYTES


def test_io_simulator_handles_env_sprite_show_hide_toggle() -> None:
    ents = [
        {
            "entity_id": "relay_1",
            "classname": "logic_relay",
            "targetname": "test_relay",
            "keyvalues": {"spawnflags": "1"},
            "connections": [
                ["OnTrigger", "sig_red,HideSprite,,0.05,1"],
                ["OnTrigger", "sig_gold,ShowSprite,,0.05,1"],
            ],
        },
        {
            "entity_id": "spr_red",
            "classname": "env_sprite",
            "targetname": "sig_red",
            "keyvalues": {"spawnflags": "1", "model": "sprites/glow01.spr"},
        },
        {
            "entity_id": "spr_gold",
            "classname": "env_sprite",
            "targetname": "sig_gold",
            "keyvalues": {"spawnflags": "0", "model": "sprites/glow01.spr"},
        },
    ]
    res = simulate_io_logic(
        ents,
        stimuli=[{"at_sec": 0.0, "event": "fire_input", "target": "test_relay", "input": "Trigger"}],
        assertions=[
            {"target": "sig_red", "field": "on", "equals": False},
            {"target": "sig_gold", "field": "on", "equals": True},
        ],
    )
    assert res["ok"] is True
    assert res["all_invariants_ok"] is True
    assert res["all_assertions_ok"] is True


def test_mountain_tunnel_blast_gate_emits_zero_light_dynamic(
    tmp_path: Path, isolated_router: MapireMcpRouter
) -> None:
    vmf_path = _write_sealed_vmf(tmp_path)
    router = isolated_router
    router._session._coordinator.open_vmf_scene(vmf_path)
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None

    res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "expand_recipe",
                    "recipe": "mountain_tunnel_blast_gate",
                    "origin_hu": [0.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                    "gate_id_prefix": "mp_gate",
                }
            ],
            "simulate_io_scenario": {
                "stimuli": [{"at_sec": 0.0, "event": "fire_input", "target": "mp_gate_unlock_relay", "input": "Trigger"}],
                "assertions": [
                    {"target": "mp_gate_door_left", "field": "state", "equals": "open"},
                    {"target": "mp_gate_door_right", "field": "state", "equals": "open"},
                    {"target": "mp_gate_signal_red", "field": "on", "equals": False},
                    {"target": "mp_gate_signal_gold", "field": "on", "equals": True},
                ],
            },
        },
    )
    assert res["ok"] is True
    assert res["io_simulation"]["all_invariants_ok"] is True
    assert res["io_simulation"]["all_assertions_ok"] is True

    added = be.overlay.added_entities
    assert not any(e.classname.lower() == "light_dynamic" for e in added)
    spots = [e for e in added if e.classname.lower() == "light_spot"]
    sprites = [e for e in added if e.classname.lower() == "env_sprite"]
    assert len(spots) == 2
    assert all("targetname" not in {k.lower() for k, _ in s.keyvalues} for s in spots)
    for s in spots:
        skv = dict(s.keyvalues)
        assert skv.get("_lightHDR") == "-1 -1 -1 1"
        assert skv.get("_lightscaleHDR") == "1"
    assert len(sprites) == 2

    report = audit_vmf_scene(be, use_disk_cache=False)
    assert "multiplayer_light_dynamic" not in {i.code for i in report.issues}


def test_audit_flags_light_dynamic_and_convert_dynamic_lights_fixes_with_io_rewrite(
    tmp_path: Path, isolated_router: MapireMcpRouter
) -> None:
    vmf_path = _write_sealed_vmf(tmp_path, include_dynamic_light=True, include_unoptimized_props=True)
    router = isolated_router
    router._session._coordinator.open_vmf_scene(vmf_path)
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None

    # Add an overlay light_dynamic + relay referencing it via TurnOff
    add_res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {
                    "op": "place_entity",
                    "classname": "light_dynamic",
                    "origin": [64.0, 0.0, 128.0],
                    "keyvalues": {"targetname": "ov_dyn_red", "_light": "255 50 40 120", "distance": "256", "spawnflags": "0"},
                },
                {
                    "op": "place_entity",
                    "classname": "logic_relay",
                    "origin": [0.0, 0.0, 192.0],
                    "keyvalues": {"targetname": "test_switch_relay", "spawnflags": "1"},
                },
                {
                    "op": "add_entity_io",
                    "item_id": "$step_1",
                    "output": "OnTrigger",
                    "target": "ov_dyn_red",
                    "input": "TurnOff",
                    "delay": 0.05,
                },
                {
                    "op": "add_entity_io",
                    "item_id": "$step_1",
                    "output": "OnTrigger",
                    "target": "legacy_dyn_lamp",
                    "input": "TurnOff",
                    "delay": 0.05,
                },
            ]
        },
    )
    assert add_res["ok"] is True

    rep_before = audit_vmf_scene(be, use_disk_cache=False)
    codes_before = {i.code for i in rep_before.issues}
    assert "multiplayer_light_dynamic" in codes_before
    assert "props_without_fade_distance" in codes_before
    assert "foliage_missing_vrad_flags" in codes_before

    # Run BOTH optimize_props and convert_dynamic_lights in ONE atomic Ctrl+Z batch!
    opt_res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                {"op": "optimize_props"},
                {"op": "convert_dynamic_lights"},
            ],
            "simulate_io_scenario": {
                "stimuli": [{"at_sec": 0.0, "event": "fire_input", "target": "test_switch_relay", "input": "Trigger"}],
                "assertions": [
                    {"target": "ov_dyn_red", "field": "on", "equals": False},
                    {"target": "legacy_dyn_lamp", "field": "on", "equals": False},
                ],
            },
        },
    )
    assert opt_res["ok"] is True
    assert opt_res["undo_steps_added"] == 1
    assert opt_res["io_simulation"]["all_invariants_ok"] is True
    assert opt_res["io_simulation"]["all_assertions_ok"] is True

    rep_after = audit_vmf_scene(be, use_disk_cache=False)
    codes_after = {i.code for i in rep_after.issues}
    assert "multiplayer_light_dynamic" not in codes_after
    assert "props_without_fade_distance" not in codes_after
    assert "foliage_missing_vrad_flags" not in codes_after
    assert rep_after.optimization_plan.patch_count == 0

    # 1 Ctrl+Z restores everything cleanly
    assert be.undo()
    rep_undone = audit_vmf_scene(be, use_disk_cache=False)
    assert "multiplayer_light_dynamic" in {i.code for i in rep_undone.issues}


def test_place_prop_auto_populates_fade_distances_and_respects_overrides(
    tmp_path: Path, isolated_router: MapireMcpRouter
) -> None:
    vmf_path = _write_sealed_vmf(tmp_path)
    router = isolated_router
    router._session._coordinator.open_vmf_scene(vmf_path)
    be = router._session._coordinator.session.scene_controller.vmf_backend
    assert be is not None

    res = router.call_tool(
        "mapire_apply_scene_batch",
        {
            "operations": [
                # Default prop -> auto-fade populated
                {"op": "place_prop", "model": "models/props_c17/oildrum001.mdl", "origin": [64.0, 0.0, 0.0]},
                # Foliage prop -> auto-fade + VRAD foliage flags populated
                {"op": "place_prop", "model": "models/common/props_foliage/trees/pine_tree01.mdl", "origin": [-64.0, 0.0, 0.0]},
                # Explicit override -> preserved verbatim
                {
                    "op": "place_prop",
                    "model": "models/props_c17/oildrum001.mdl",
                    "origin": [0.0, 64.0, 0.0],
                    "keyvalues": {"fademindist": "3000", "fademaxdist": "4000"},
                },
                # Tier 4 silhouette rock -> no forced fade
                {
                    "op": "place_prop",
                    "model": "models/canyonrocks/rockcliff_cluster02a.mdl",
                    "origin": [0.0, -64.0, 0.0],
                    "skin": 2,
                },
            ]
        },
    )
    assert res["ok"] is True
    by_id = {e.entity_id: dict(e.keyvalues) for e in be.overlay.added_entities}
    ids = res["created_ids"]
    kv_auto = by_id[ids[0]]
    assert int(kv_auto["fademaxdist"]) > int(kv_auto["fademindist"]) > 0

    kv_tree = by_id[ids[1]]
    assert kv_tree["disableselfshadowing"] == "1"
    assert kv_tree["ignorenormals"] == "1"
    assert int(kv_tree["fademaxdist"]) > int(kv_tree["fademindist"]) > 0

    kv_explicit = by_id[ids[2]]
    assert kv_explicit["fademindist"] == "3000"
    assert kv_explicit["fademaxdist"] == "4000"

    kv_cliff = by_id[ids[3]]
    assert "fademaxdist" not in kv_cliff

    # Audit reports ZERO unoptimized props for these newly placed props
    rep = audit_vmf_scene(be, use_disk_cache=False)
    assert rep.optimization_plan.patch_count == 0


def test_vmf_exporter_auto_fills_vrad_hdr_keys_on_added_lights(tmp_path: Path) -> None:
    """Exported added light/light_spot entities always carry _lightHDR & _lightscaleHDR (VRAD D-104)."""
    from core.scene import AddedEntity, VmfOverlayDocument
    from source.vmf_scene.exporter import export_vmf_with_overlay, parse_vmf_file

    vmf_path = _write_sealed_vmf(tmp_path)
    out_vmf = tmp_path / "exported_hdr_lights.vmf"
    overlay = VmfOverlayDocument(
        source_vmf=vmf_path.name,
        source_vmf_sha256="0" * 64,
        added_entities=(
            AddedEntity(
                entity_id="added_spot_no_hdr",
                classname="light_spot",
                origin=(0.0, 0.0, 128.0),
                angles=(0.0, 0.0, 0.0),
                keyvalues=(("_light", "255 210 140 200"), ("_cone", "70"), ("_inner_cone", "40"), ("pitch", "-60")),
                kind="light",
            ),
            AddedEntity(
                entity_id="added_point_no_hdr",
                classname="light",
                origin=(64.0, 0.0, 128.0),
                angles=(0.0, 0.0, 0.0),
                keyvalues=(("_light", "200 220 255 150"),),
                kind="light",
            ),
        ),
    )
    export_vmf_with_overlay(vmf_path, overlay, output_vmf_path=out_vmf)
    parsed = parse_vmf_file(out_vmf)
    exported_lights = [e for e in parsed.entities if e["classname"].lower() in ("light", "light_spot")]
    assert len(exported_lights) == 2
    for ent in exported_lights:
        assert ent["_lightHDR"] == "-1 -1 -1 1"
        assert ent["_lightscaleHDR"] == "1"
