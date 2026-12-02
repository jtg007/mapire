"""Focused safety and evidence tests for the manual client boundary."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

if sys.platform == "win32":
    pytest.skip(
        "Linux srcds_run manual client harness uses POSIX shell scripts",
        allow_module_level=True,
    )

from tools.manual_client_test import (
    DEFAULT_BIND,
    DEFAULT_PORT,
    build_manual_client_plan,
    parse_manual_client_evidence,
)
from source import EmpiresStarterProfile


def _server_root(tmp_path: Path) -> Path:
    root = tmp_path / "isolated server"
    (root / "empires" / "maps").mkdir(parents=True)
    (root / "empires" / "gameinfo.txt").write_text("GameInfo", encoding="utf-8")
    srcds = root / "srcds_run"
    srcds.write_text("#!/bin/sh\n", encoding="utf-8")
    srcds.chmod(0o700)
    return root


def test_manual_plan_is_shell_free_and_uses_verified_local_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _server_root(tmp_path)
    monkeypatch.setattr("tools.manual_client_test._port_available", lambda _address, _port: True)
    plan = build_manual_client_plan(server_root=root, output=tmp_path / "external")
    assert plan.bind_address == DEFAULT_BIND
    assert plan.port == DEFAULT_PORT
    assert "-insecure" in plan.command
    assert "-nomaster" in plan.command
    assert "-nohltv" in plan.command
    assert "shell=True" not in repr(plan.command)
    assert plan.command[plan.command.index("-ip") + 1] == DEFAULT_BIND


def test_manual_plan_rejects_public_bind_and_repo_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _server_root(tmp_path)
    monkeypatch.setattr("tools.manual_client_test._port_available", lambda _address, _port: True)
    with pytest.raises(ValueError, match="private local address"):
        build_manual_client_plan(server_root=root, output=tmp_path / "external", bind_address="8.8.8.8")
    with pytest.raises(ValueError, match="outside the repository"):
        build_manual_client_plan(server_root=root, output=Path(__file__).resolve().parents[1])


def test_text_client_plan_is_shell_free_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _server_root(tmp_path)
    client = tmp_path / "Empires" / "hl2.exe"
    client.parent.mkdir()
    client.write_bytes(b"client")
    launcher = tmp_path / "protontricks-launch"
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    launcher.chmod(0o700)
    monkeypatch.setattr("tools.manual_client_test._port_available", lambda _address, _port: True)
    plan = build_manual_client_plan(
        server_root=root,
        output=tmp_path / "external",
        text_client=True,
        client_executable=client,
        client_launcher=(str(launcher),),
    )
    assert plan.client_command is not None
    assert "+connect" in plan.client_command
    assert plan.portable()["client_mode"] == "text"


def test_barracks_spawn_profile_disables_only_optional_player_entities() -> None:
    profile = EmpiresStarterProfile(spawn_count_per_faction=0)
    assert profile.spawn_count_per_faction == 0


def test_manual_plan_refuses_existing_map_and_port_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _server_root(tmp_path)
    (root / "empires" / "maps" / "tg_manual_client_v2.bsp").write_bytes(b"owned by someone else")
    monkeypatch.setattr("tools.manual_client_test._port_available", lambda _address, _port: True)
    with pytest.raises(FileExistsError):
        build_manual_client_plan(server_root=root, output=tmp_path / "external")
    (root / "empires" / "maps" / "tg_manual_client_v2.bsp").unlink()
    monkeypatch.setattr("tools.manual_client_test._port_available", lambda _address, _port: False)
    with pytest.raises(OSError, match="already in use"):
        build_manual_client_plan(server_root=root, output=tmp_path / "external")


def test_evidence_distinguishes_connection_team_class_and_alive_spawn() -> None:
    text = "\n".join(
        (
            'Started map "tg_manual_client_v2"',
            'Client "human" connected',
            'state reason=frame userid=7 index=1 game_time=3.0 team=2 health=0 life_state=1 class_known=0 class=-1 origin=(0 0 0)',
            'state reason=frame userid=7 index=1 game_time=4.0 team=2 health=100 life_state=0 class_known=1 class=3 fake_client_flag=0 origin=(10 20 30)',
        )
    )
    evidence = parse_manual_client_evidence(text, map_name="tg_manual_client_v2")
    assert evidence.map_loaded
    assert evidence.client_connected
    assert evidence.team_selected and evidence.teams_observed == (2,)
    assert evidence.class_selected and evidence.classes_observed == (3,)
    assert evidence.player_spawned_alive
    assert evidence.first_spawn_origin == (10.0, 20.0, 30.0)


def test_evidence_does_not_promote_map_or_team_to_spawn() -> None:
    evidence = parse_manual_client_evidence(
        'Started map "tg_manual_client_v2"\nClient connected\nstate userid=7 team=2 health=0 life_state=1 class_known=0 class=-1 fake_client_flag=0 origin=(0 0 0)',
        map_name="tg_manual_client_v2",
    )
    assert evidence.map_loaded and evidence.client_connected and evidence.team_selected
    assert not evidence.class_selected
    assert not evidence.player_spawned_alive


def test_evidence_accepts_recorder_and_admin_state_field_order() -> None:
    text = "\n".join(
        (
            'Hook_LevelInit(tg_manual_client_v2)',
            'Client "text-client" connected',
            'state reason=frame userid=7 index=1 game_time=4.0 team=2 health=100 life_state=0 class=3 fake_client_flag=0 origin=(1.0 2.0 3.0)',
            'Empires Admin Control state userid=7 index=1 alive=1 team=2 health=100 class_known=1 class=3 life_state_known=1 life_state=0 origin=(1.0 2.0 3.0)',
        )
    )
    evidence = parse_manual_client_evidence(text, map_name="tg_manual_client_v2", client_mode="text")
    assert evidence.highest_stage == "TEXT CLIENT SPAWN VERIFIED"
    assert evidence.spawn_samples == 1
