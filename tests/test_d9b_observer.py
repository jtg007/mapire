"""Focused PHA-D9B safety and observer tests; no server or bot is launched."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.runtime_isolation import (
    Listener, parse_safety_reply, safety_corrections, safety_query, verify_isolation,
)
from tools.spawn_observer import (
    BOT_COMMANDS, CALLBACK_INTERFACE, PLAYER_INTERFACE, SpawnProbe, client_evidence,
    parse_observations, plugin_loaded, round_evidence,
)


def _sample(t: float, client: int, team: int, *, dead: bool, observer: bool, health: int = 100,
            fake: bool = True, hltv: bool = False, origin=None) -> dict:
    return {"event": "sample", "t": t, "client": client, "connected": True,
            "fake": fake, "hltv": hltv, "team": team, "dead": dead,
            "observer": observer, "health": health,
            "origin": [float(client), 2.0, 3.0] if origin is None else origin}


def _records() -> tuple[dict, ...]:
    records = [
        {"event": "plugin_loaded", "t": 0.0, "callback_interface": CALLBACK_INTERFACE, "player_interface": PLAYER_INTERFACE},
        {"event": "level_init", "t": 0.1},
        {"event": "server_activate", "t": 0.2},
        {"event": "connect", "t": 1.0, "client": 1},
        {"event": "connect", "t": 1.1, "client": 2},
        _sample(1.2, 1, 2, dead=True, observer=True), _sample(1.3, 2, 3, dead=True, observer=True),
        _sample(2.0, 1, 2, dead=False, observer=False), _sample(2.1, 2, 3, dead=False, observer=False),
    ]
    for i in range(1, 23):
        records.extend((_sample(2.0 + i * 0.5, 1, 2, dead=False, observer=False),
                        _sample(2.1 + i * 0.5, 2, 3, dead=False, observer=False)))
    return tuple(records)


def test_safety_query_is_framed_and_corrections_are_narrow() -> None:
    commands = safety_query("abc_1")
    assert commands == ("echo TG_SAFETY_BEGIN_abc_1", "sv_lan", "tv_enable", "sv_cheats", "sv_password", "echo TG_SAFETY_END_abc_1")
    assert safety_corrections("tg_123456789012")[:3] == ("sv_lan 1", "tv_enable 0", "sv_cheats 0")
    text = "\n".join(("TG_SAFETY_BEGIN_abc_1", '"sv_lan" = "1"', '"tv_enable" = "0"', '"sv_cheats" = "0"', '"sv_password" = "tg_123456789012"', "TG_SAFETY_END_abc_1"))
    assert parse_safety_reply(text, "abc_1")["sv_lan"] == "1"
    assert parse_safety_reply(text[:-3], "abc_1") is None


def test_isolation_rejects_public_listener_and_wrong_effective_values() -> None:
    listeners = (Listener("udp", "0.0.0.0", 34000), Listener("udp", "127.0.0.1", 34000))
    proof = verify_isolation({"sv_lan": "1", "tv_enable": "0", "sv_cheats": "0", "sv_password": "secretpassword"}, listeners, port=34000, password="secretpassword", command=("-insecure", "-nomaster"))
    assert not proof.verified and any("non-loopback" in item for item in proof.errors)
    assert proof.portable()["listeners"][0]["address"]


def test_private_namespace_wildcard_is_recorded_but_not_public() -> None:
    listeners = (Listener("udp", "0.0.0.0", 26900), Listener("udp", "127.0.0.1", 34000))
    proof = verify_isolation({"sv_lan": "1", "tv_enable": "0", "sv_cheats": "0", "sv_password": "secretpassword"}, listeners, port=34000, password="secretpassword", command=("-insecure", "-nomaster"), private_namespace=True)
    assert proof.verified


def test_observer_parser_strips_private_fields_and_rejects_bad_interfaces() -> None:
    line = {"event": "plugin_loaded", "t": 0, "callback_interface": CALLBACK_INTERFACE,
            "player_interface": PLAYER_INTERFACE, "steamid": "STEAM_0:1:123"}
    parsed = parse_observations(json.dumps(line) + "\n")
    assert "steamid" not in parsed[0]
    line["callback_interface"] = "private"
    with pytest.raises(ValueError):
        parse_observations(json.dumps(line) + "\n")


def test_plugin_sequence_requires_callback_and_player_interfaces() -> None:
    assert plugin_loaded(_records())
    altered = list(_records())
    altered[0] = {**altered[0], "callback_interface": "private"}
    assert not plugin_loaded(tuple(altered))


def test_both_factions_require_real_transition_health_origin_and_ten_seconds() -> None:
    evidence = client_evidence(_records())
    assert evidence["verified"]
    assert evidence["factions"] == {"NF": {"verified": True, "clients": [1]}, "BE": {"verified": True, "clients": [2]}}
    assert all(item["spawn_transitions"] for item in evidence["clients"])
    assert all(item["survival_seconds"] >= 10 for item in evidence["clients"])


@pytest.mark.parametrize("change", ("wrong_team", "no_transition", "invalid_origin", "real_client"))
def test_spawn_evidence_rejects_each_missing_requirement(change: str) -> None:
    records = list(_records())
    if change == "wrong_team":
        records = [{**r, "team": 4} if r.get("client") == 2 and r["event"] == "sample" else r for r in records]
    elif change == "no_transition":
        records = [{**r, "dead": True, "observer": True} if r.get("client") == 1 and r["event"] == "sample" else r for r in records]
    elif change == "invalid_origin":
        records = [{**r, "origin": None} if r.get("client") == 1 and r.get("dead") is False else r for r in records]
    else:
        records = [{**r, "fake": False} if r.get("client") == 1 and r["event"] == "sample" else r for r in records]
    evidence = client_evidence(tuple(records))
    assert not evidence["verified"]


def test_round_evidence_accepts_named_phase_or_strict_direct_spawn() -> None:
    text = "Setting game phase: GAME_PHASE_VOTE\nSetting game phase: GAME_PHASE_TACTICS\nSetting game phase: GAME_PHASE_GAME\n"
    assert round_evidence(text, _records())["result"] == "ROUND INITIALIZATION VERIFIED"
    assert round_evidence("phase 4\n", _records())["result"] == "ROUND INITIALIZATION VERIFIED"
    assert round_evidence("phase 4\n", tuple(_records()[:3]))["result"] == "ROUND INITIALIZATION NOT VERIFIED"


def test_probe_authorizes_exact_faction_commands_only_after_safety(tmp_path: Path) -> None:
    output = tmp_path / "observer.jsonl"
    output.write_text("\n".join(json.dumps(r) for r in _records() if r["event"] not in {"connect", "sample"}) + "\n", encoding="utf-8")
    probe = SpawnProbe(output, bots=True)
    probe.refresh("bot_add_nf : cmd\nbot_add_imp : cmd\n")
    assert probe.on_verified(1.0, commands=BOT_COMMANDS) == ("sv_cheats 1",)
    assert probe.expected_cheats == "1"
    assert probe.on_verified(1.1, commands=BOT_COMMANDS) == (*BOT_COMMANDS, "sv_cheats 0")
    assert probe.commands_used == list(BOT_COMMANDS)


def test_generated_map_is_refused_by_observer() -> None:
    with pytest.raises(ValueError):
        SpawnProbe(Path("/tmp/not-used"), bots=True, map_name="tg_runtime_smoke_fake")


def test_generated_map_requires_explicit_non_official_mode() -> None:
    probe = SpawnProbe(Path("/tmp/not-used"), bots=True, map_name="tg_runtime_smoke_fake", official_only=False)
    assert probe.map_name == "tg_runtime_smoke_fake"
