"""PHA-D7 official-package discovery and PTY-control tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Linux srcds_run PTY control harness requires POSIX shell and PTY",
)

import tools.runtime_smoke as smoke
from tools.runtime_smoke import (
    ConsoleStatus,
    OfficialControlResult,
    ProcessOutcome,
    RuntimeResolution,
    RuntimeLogResult,
    RuntimeLevel,
    build_runtime_plan,
    build_runtime_command,
    cleanup_deployment,
    discover_runtime,
    parse_console_status,
    run_bounded_process,
    validate_console_status,
)


def _executable(path: Path, content: str) -> Path:
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _elf32(path: Path) -> Path:
    path.write_bytes(b"\x7fELF\x01\x01\x01\x00" + b"\0" * 64)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _official_package(tmp_path: Path, *, app_id: int = 460040) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "Empires Dedicated Server"
    game = root / "empires"
    (game / "maps").mkdir(parents=True)
    (game / "cfg").mkdir()
    (game / "bin").mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo" { "game" "Empires" }\n', encoding="utf-8")
    (game / "steam.inf").write_text(f"ProductName=empires\nServerAppId={app_id}\n", encoding="utf-8")
    (root / "srcds_run").write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
    (root / "srcds_run").chmod((root / "srcds_run").stat().st_mode | stat.S_IXUSR)
    server = _elf32(root / "srcds_linux")
    _elf32(root / "empires/bin/server_srv.so")
    steamclient = _elf32(root / "steamclient.so")
    compiler = _executable(tmp_path / "vbsp", "#!/bin/sh\nexit 0\n")
    return root, game, server, steamclient


def _pty_server(tmp_path: Path, *, ignore_quit: bool = False) -> Path:
    return _executable(
        tmp_path / "fake official srcds",
        f"""
        #!/usr/bin/env python3
        import os, socket, sys, time
        args = sys.argv
        map_name = args[args.index('+map') + 1]
        port = int(args[args.index('-port') + 1])
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.bind(('127.0.0.1', port))
        sv_lan, tv_enable, sv_cheats = '1', '0', '0'
        password = args[args.index('+sv_password') + 1]
        marker = os.environ.get('COMMAND_MARKER')
        stage_marker = os.environ.get('STAGE_MARKER')
        print('server_srv.so loaded for "Empires"', flush=True)
        time.sleep(0.05)
        for line in sys.stdin:
            command = line.strip()
            if marker:
                with open(marker, 'a', encoding='utf-8') as output:
                    output.write(command + '\\n')
            if command == 'status':
                if stage_marker:
                    with open(stage_marker, 'w', encoding='utf-8') as output:
                        output.write(str(os.path.isfile(os.path.join(os.environ['HOME'], '.steam/sdk32/steamclient.so'))))
                print('hostname: Test Empires Server', flush=True)
                print('udp/ip  : 127.0.0.1:' + args[args.index('-port') + 1], flush=True)
                print('map     : ' + map_name + ' at: 0 x, 0 y, 0 z', flush=True)
                print('Protocol version: 24', flush=True)
                print('Server AppID: 460040', flush=True)
            elif command.startswith('echo TG_SAFETY_BEGIN_'):
                print(command[5:], flush=True)
            elif command.startswith('echo TG_SAFETY_END_'):
                print(command[5:], flush=True)
            elif command == 'sv_lan':
                print('"sv_lan" = "' + sv_lan + '"', flush=True)
            elif command == 'tv_enable':
                print('"tv_enable" = "' + tv_enable + '"', flush=True)
            elif command == 'sv_cheats':
                print('"sv_cheats" = "' + sv_cheats + '"', flush=True)
            elif command == 'sv_password':
                print('"sv_password" = "' + password + '"', flush=True)
            elif command.startswith('sv_lan '):
                sv_lan = command.split()[1]
            elif command.startswith('tv_enable '):
                tv_enable = command.split()[1]
            elif command.startswith('sv_cheats '):
                sv_cheats = command.split()[1]
            elif command.startswith('sv_password '):
                password = command.split()[1]
            elif command == 'version':
                print('version : 2.39.4.3522/24 3522 insecure', flush=True)
            elif command == 'quit':
                if {ignore_quit!r}:
                    time.sleep(60)
                print('quit accepted', flush=True)
                break
        udp.close()
        """,
    )


def _official_resolution(tmp_path: Path, *, map_name: str = "emp_canyon", ignore_quit: bool = False) -> tuple[RuntimeResolution, Path, Path]:
    root, game, _server, steamclient = _official_package(tmp_path)
    fake = _pty_server(tmp_path, ignore_quit=ignore_quit)
    resolution = RuntimeResolution(
        available=True,
        server_path=root / "srcds_linux",
        game_path=game,
        maps_path=game / "maps",
        compiler_path=tmp_path / "vbsp",
        vendor_launcher=(str(fake),),
        server_mode="official-native",
        package_root=root,
        steamclient_path=steamclient,
        official_package=True,
    )
    return resolution, game, fake


def _plan(tmp_path: Path, *, map_name: str = "emp_canyon", timeout: float = 2.0, ignore_quit: bool = False):
    resolution, game, fake = _official_resolution(tmp_path, map_name=map_name, ignore_quit=ignore_quit)
    run_root = tmp_path / "run"
    run_root.mkdir()
    plan = build_runtime_plan(resolution, map_name=map_name, run_root=run_root, timeout_seconds=timeout, allow_existing_map=True)
    return plan, resolution, game, fake, run_root


def test_official_discovery_requires_package_markers_and_vendor_launcher(tmp_path: Path) -> None:
    root, game, server, steamclient = _official_package(tmp_path)
    compiler = _executable(tmp_path / "vbsp", "#!/bin/sh\nexit 0\n")
    resolution = discover_runtime(server=server, game=game, compiler=compiler)
    assert resolution.available
    assert resolution.official_package
    assert resolution.server_path == server
    assert resolution.vendor_launcher == (str(root / "srcds_run"),)
    assert resolution.steamclient_path == steamclient
    assert resolution.server_mode == "official-native"


def test_old_sdk_named_srcds_linux_is_rejected_without_server_srv(tmp_path: Path) -> None:
    root, game, server, _steamclient = _official_package(tmp_path)
    (root / "empires/bin/server_srv.so").unlink()
    compiler = _executable(tmp_path / "vbsp", "#!/bin/sh\nexit 0\n")
    resolution = discover_runtime(server=server, game=game, compiler=compiler)
    assert not resolution.available
    assert resolution.diagnostic and resolution.diagnostic.code == "official_server_package_invalid"


def test_wrong_server_app_id_is_rejected(tmp_path: Path) -> None:
    _root, game, server, _steamclient = _official_package(tmp_path, app_id=17740)
    compiler = _executable(tmp_path / "vbsp", "#!/bin/sh\nexit 0\n")
    resolution = discover_runtime(server=server, game=game, compiler=compiler)
    assert not resolution.available
    assert resolution.diagnostic and resolution.diagnostic.code == "official_app_id_missing"


def test_package_staging_and_vendor_command_are_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, resolution, _game, _fake, run_root = _plan(tmp_path)
    marker = tmp_path / "staging-marker"
    stage_marker = tmp_path / "stage-proof"
    monkeypatch.setenv("COMMAND_MARKER", str(marker))
    monkeypatch.setenv("STAGE_MARKER", str(stage_marker))
    outcome = run_bounded_process(plan, run_root=run_root, env=os.environ)
    assert outcome.console_status and outcome.console_status.app_id == 460040
    assert "status" in outcome.commands_sent and "version" in outcome.commands_sent
    assert marker.read_text(encoding="utf-8").splitlines()[:2] == ["status", "version"]
    assert stage_marker.read_text(encoding="utf-8") == "True"
    assert not (run_root / "runtime_env").exists()
    assert plan.command[0] == str(resolution.vendor_launcher[0])
    assert plan.steamclient_path and plan.steamclient_path.name == "steamclient.so"


def test_console_status_parses_name_protocol_map_port_and_app_id() -> None:
    status = parse_console_status(
        "hostname: Empires Server\n"
        "udp/ip  : 127.0.0.1:46001  (public ip: 192.0.2.1)\n"
        "map     : emp_canyon at: 0 x, 0 y, 0 z\n"
        "Protocol version:           24   # high-level protocol\nServer AppID: 460040\n"
    )
    assert status == ConsoleStatus("Empires Server", 24, "127.0.0.1:46001", "emp_canyon", 460040)
    assert not validate_console_status(status, expected_map="emp_canyon", expected_port=46001)


def test_wrong_map_and_wrong_app_id_are_structured_failures() -> None:
    status = ConsoleStatus("Empires", 24, "127.0.0.1:46001", "other_map", 17740)
    codes = {item.code for item in validate_console_status(status, expected_map="emp_canyon", expected_port=46001)}
    assert codes == {"wrong_map", "status_app_id_mismatch"}


def test_pty_stability_gate_is_measured_after_successful_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _fake, run_root = _plan(tmp_path, timeout=1.0)
    monkeypatch.setattr(smoke, "_PTY_STABLE_SECONDS", 0.1)
    outcome = run_bounded_process(plan, run_root=run_root, env={})
    assert outcome.stable_seconds >= 0.1
    assert outcome.graceful_shutdown
    assert not outcome.forced_termination


def test_pty_quit_is_sent_and_no_process_remains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _fake, run_root = _plan(tmp_path, timeout=1.0)
    monkeypatch.setattr(smoke, "_PTY_STABLE_SECONDS", 0.05)
    outcome = run_bounded_process(plan, run_root=run_root, env={})
    assert outcome.commands_sent[-1] == "quit"
    assert outcome.graceful_shutdown and not outcome.remaining_processes


def test_pty_forced_cleanup_handles_server_ignoring_quit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _fake, run_root = _plan(tmp_path, timeout=0.25, ignore_quit=True)
    monkeypatch.setattr(smoke, "_PTY_STABLE_SECONDS", 5.0)
    outcome = run_bounded_process(plan, run_root=run_root, env={})
    assert outcome.timed_out and outcome.forced_termination
    assert not outcome.remaining_processes


def test_a2s_is_not_required_when_pty_status_proves_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _fake, run_root = _plan(tmp_path, timeout=1.0)
    monkeypatch.setattr(smoke, "_PTY_STABLE_SECONDS", 0.05)
    outcome = run_bounded_process(plan, run_root=run_root, env={})
    assert outcome.console_status and outcome.console_status.map_name == "emp_canyon"
    assert outcome.graceful_shutdown


def test_official_control_plan_never_deploys_or_overwrites_official_map(tmp_path: Path) -> None:
    plan, _resolution, game, _fake, _run_root = _plan(tmp_path, map_name="emp_canyon")
    (game / "maps/emp_canyon.bsp").write_bytes(b"official")
    assert plan.deploy_paths == ()
    assert plan.remove_paths == ()
    cleanup = cleanup_deployment(plan)
    assert cleanup.success and (game / "maps/emp_canyon.bsp").read_bytes() == b"official"


def test_failed_official_control_stops_before_generated_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolution, _game, _fake = _official_resolution(tmp_path)
    control_root = tmp_path / "control"
    control_root.mkdir()
    process = ProcessOutcome(1, False, True, False, (), control_root / "stdout.log", control_root / "stderr.log", ())
    runtime_log = RuntimeLogResult("emp_canyon", (), (), (), (), (), ())
    failed = OfficialControlResult(False, "OFFICIAL MAP LOAD FAILED", runtime_log, process, (smoke.RuntimeDiagnostic("status_unavailable", "test"),))
    monkeypatch.setattr(smoke, "discover_runtime", lambda **_kwargs: resolution)
    monkeypatch.setattr(smoke, "_run_official_control", lambda *_args, **_kwargs: failed)
    monkeypatch.setattr(smoke, "_build_fixture", lambda _run_root: pytest.fail("generated fixture must not run after failed control"))
    result = smoke.run_runtime_smoke(output=tmp_path / "external", timeout_seconds=1.0, run_id="gate", server=resolution.server_path, game=resolution.game_path, compiler=resolution.compiler_path)
    assert not result.success and result.classification == "OFFICIAL MAP LOAD FAILED"
    assert result.official_control is failed


def test_generated_plan_keeps_unique_deployment_and_refuses_existing_target(tmp_path: Path) -> None:
    plan, resolution, game, _fake, run_root = _plan(tmp_path, map_name="tg_runtime_smoke_test_generated")
    plan = build_runtime_plan(resolution, map_name=plan.map_name, run_root=run_root)
    assert plan.deploy_paths == (game / "maps/tg_runtime_smoke_test_generated.bsp",)
    target = plan.deploy_paths[0]
    target.write_bytes(b"preexisting")
    with pytest.raises(FileExistsError):
        build_runtime_plan(resolution, map_name=plan.map_name, run_root=run_root)


def test_portable_plan_and_report_do_not_expose_private_paths(tmp_path: Path) -> None:
    plan, _resolution, _game, _fake, run_root = _plan(tmp_path)
    portable = plan.portable(run_root)
    encoded = json.dumps(portable)
    assert str(tmp_path) not in encoded
    assert "<temporary password>" in encoded
    assert portable["pty_console_control"] is True


def test_console_status_missing_fields_is_not_silent() -> None:
    diagnostics = validate_console_status(None, expected_map="emp_canyon", expected_port=46001)
    assert diagnostics[0].code == "status_unavailable"


def test_vendor_command_is_argument_vector_without_shell_joining(tmp_path: Path) -> None:
    plan, resolution, game, _fake, _run_root = _plan(tmp_path)
    command = build_runtime_command(resolution, map_name=plan.map_name, port=plan.port, password="secret")
    assert command[0] == str(resolution.vendor_launcher[0])
    assert command[command.index("-game") + 1] == str(game)
    assert command[command.index("+map") + 1] == plan.map_name
    assert all(";" not in item for item in command)
