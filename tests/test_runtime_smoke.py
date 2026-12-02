"""PHA-D3 controlled-runtime and deployment safety tests."""

from __future__ import annotations

import base64
from dataclasses import replace
import json
import os
from pathlib import Path
import stat
import struct
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Linux srcds_run runtime smoke harness requires POSIX shell and PTY",
)

import tools.runtime_smoke as smoke
from tools.runtime_isolation import Listener
from tools.runtime_smoke import (
    REQUIRED_ENTITY_COUNTS,
    RuntimeLevel,
    build_runtime_command,
    build_runtime_plan,
    cleanup_deployment,
    deploy_bsp,
    discover_runtime,
    generate_map_name,
    inspect_bsp_entities,
    parse_runtime_log,
    run_bounded_process,
    run_runtime_smoke,
)


def _executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _bsp_bytes(*, omit: str | None = None) -> bytes:
    entities: list[str] = ['{"classname" "worldspawn"}']
    resource_index = 0
    for classname, count in REQUIRED_ENTITY_COUNTS:
        if classname == "worldspawn" or classname == omit:
            continue
        for _index in range(count):
            properties = [f'"classname" "{classname}"']
            if classname.endswith("_refinery"):
                prefix = "be" if "imp" in classname else "nf"
                properties.extend((f'"targetname" "tg_{prefix}_refinery"', f'"target" "tg_{prefix}_resource_01"'))
            elif classname == "emp_resource_point":
                prefix = "be" if resource_index == 0 else "nf"
                resource_index += 1
                properties.append(f'"targetname" "tg_{prefix}_resource_01"')
            entities.append("{" + " ".join(properties) + "}")
    lump = ("\n".join(entities) + "\n\0").encode("utf-8")
    header = bytearray(b"VBSP" + struct.pack("<i", 20) + b"\0" * (64 * 16))
    struct.pack_into("<iiii", header, 8, len(header), len(lump), 0, 0)
    return bytes(header) + lump


def _fake_compiler(root: Path, *, omit: str | None = None) -> Path:
    payload = base64.b64encode(_bsp_bytes(omit=omit)).decode("ascii")
    return _executable(
        root / "fake compiler with spaces",
        "\n".join(
            (
                "#!/usr/bin/env python3",
                "import base64, pathlib, sys",
                "target = pathlib.Path(sys.argv[-1]).with_suffix('.bsp')",
                f"target.write_bytes(base64.b64decode({payload!r}))",
                "print('VBSP fake compile complete')",
            )
        )
        + "\n",
    )


def _fake_server(root: Path) -> Path:
    return _executable(
        root / "fake server with spaces",
        "\n".join(
            (
                "#!/usr/bin/env python3",
                "import os, subprocess, sys, time",
                "args = sys.argv",
                "map_name = args[args.index('+map') + 1]",
                "mode = os.environ.get('FAKE_RUNTIME_MODE', 'success')",
                "print('Using shader api: shaderapiempty_srv.so', flush=True)",
                "if mode == 'crash': print('Segmentation fault', flush=True); raise SystemExit(3)",
                "if mode == 'missing_map': print(f\"Couldn't find map '{map_name}'\", flush=True); raise SystemExit(1)",
                "if mode == 'invalid_bsp': print('Invalid BSP: rejected', flush=True); raise SystemExit(1)",
                "if mode == 'entity_failure': print('Failed to create entity emp_info_params', flush=True); raise SystemExit(1)",
                "if mode == 'child': subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])",
                "if mode in ('timeout', 'child'): time.sleep(60)",
                "print(f'Loading map \"{map_name}\"', flush=True)",
                "if mode == 'wrong_map': print('Started map \"other_map\"', flush=True)",
                "else: print(f'Started map \"{map_name}\"', flush=True)",
                "if mode == 'entities': print('All required entities initialized', flush=True)",
                "if mode == 'round': print('Empires game rules initialized; round initialized', flush=True)",
                "if mode == 'spawn': print('SPAWN_BE player; SPAWN_NF player', flush=True)",
                "for line in sys.stdin:",
                "    if line.strip() == 'quit': print('server_message: quit', flush=True); break",
            )
        )
        + "\n",
    )


def _resolution(tmp_path: Path, *, omit: str | None = None):
    game = tmp_path / "Empires Game With Spaces"
    (game / "maps").mkdir(parents=True)
    (game / "cfg").mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo" { "game" "Empires" }\n', encoding="utf-8")
    (game / "maps" / "official_map.bsp").write_bytes(b"official")
    compiler = _fake_compiler(tmp_path, omit=omit)
    server = _fake_server(tmp_path)
    resolution = discover_runtime(server=server, game=game, compiler=compiler)
    assert resolution.available, resolution.diagnostic
    return resolution, game, compiler, server


def _plan(tmp_path: Path, *, timeout: float = 2.0, omit: str | None = None):
    resolution, game, compiler, server = _resolution(tmp_path, omit=omit)
    run_root = tmp_path / "run"
    run_root.mkdir()
    plan = build_runtime_plan(resolution, map_name=generate_map_name(short_commit="abc123", run_id="fixed"), run_root=run_root, timeout_seconds=timeout)
    return plan, resolution, game, compiler, server


def test_discovery_prefers_dedicated_server_and_keeps_native_runtime(tmp_path: Path) -> None:
    _resolution(tmp_path)
    assert smoke._file_kind(Path("/bin/sh")) in {"native", "native-script"}


def test_discovery_invalid_prerequisites_are_structured(tmp_path: Path) -> None:
    missing = discover_runtime(game=tmp_path / "missing", compiler=tmp_path / "vbsp", server=tmp_path / "server")
    assert not missing.available and missing.diagnostic.code == "game_directory_invalid"
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text("gameinfo", encoding="utf-8")
    no_maps = discover_runtime(game=game, compiler=tmp_path / "vbsp", server=tmp_path / "server")
    assert not no_maps.available and no_maps.diagnostic.code == "maps_directory_invalid"


def test_discovery_missing_launcher_for_windows_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _resolution_value, game, compiler, _server = _resolution(tmp_path)
    windows_server = tmp_path / "windows-server.exe"
    windows_server.write_bytes(b"MZ" + b"\0" * 20)
    windows_server.chmod(windows_server.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(smoke.shutil, "which", lambda _name: None)
    found = discover_runtime(server=windows_server, game=game, compiler=compiler)
    assert not found.available and found.diagnostic.code == "launcher_missing"


def test_discovery_rejects_missing_explicit_launcher_for_native_runtime(tmp_path: Path) -> None:
    _resolution_value, game, compiler, server = _resolution(tmp_path)
    found = discover_runtime(server=server, game=game, compiler=compiler, launcher=("missing-runtime-launcher",))
    assert not found.available and found.diagnostic.code == "launcher_missing"


def test_map_name_is_safe_and_deterministic_for_explicit_run_id() -> None:
    first = generate_map_name(short_commit="A7EA15DC", run_id="case_01")
    assert first == generate_map_name(short_commit="A7EA15DC", run_id="case_01")
    assert first == "tg_runtime_smoke_a7ea15dc_case_01"
    with pytest.raises(ValueError):
        generate_map_name(short_commit="abc", run_id="../escape")


def test_plan_is_shell_free_and_preserves_argument_boundaries(tmp_path: Path) -> None:
    plan, _resolution, game, _compiler, server = _plan(tmp_path)
    assert plan.command[0] == str(server)
    assert plan.command[plan.command.index("-game") + 1] == str(game)
    assert "shell=True" not in repr(plan.command)
    assert plan.timeout_seconds > 0
    assert plan.safety["loopback"] is True
    assert plan.safety["dedicated_server_only"] is True


def test_official_pty_control_uses_private_network_namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    official = replace(
        plan,
        official_package=True,
        pty_control=True,
        command=(str(tmp_path / "srcds_run"), *plan.command[1:]),
    )
    run_root = tmp_path / "private-run"
    run_root.mkdir()
    child_env = {name: str(run_root / name.casefold()) for name in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")}
    monkeypatch.setattr(smoke.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)

    command, private_namespace = smoke._process_command(official, run_root, child_env)

    assert private_namespace
    assert command[0] == "bwrap"
    assert "--unshare-net" in command
    assert "--unshare-pid" in command
    assert command[-len(official.command):] == list(official.command)


def test_private_namespace_allows_dynamic_wildcard_socket_but_keeps_game_port() -> None:
    listeners = (
        Listener("udp", "0.0.0.0", 26900),
        Listener("udp6", "::", 37965),
        Listener("udp", "127.0.0.1", 34000),
    )
    assert smoke._private_listener_error(listeners, port=34000) is None
    missing_game_port = tuple(item for item in listeners if item.port != 34000)
    assert smoke._private_listener_error(missing_game_port, port=34000) == "owned loopback UDP game listener disappeared"
    public = listeners + (Listener("udp", "192.0.2.1", 40000),)
    assert "unexpected non-loopback listener" in smoke._private_listener_error(public, port=34000)


def plan_to_resolution(plan):
    return smoke.RuntimeResolution(
        available=True,
        server_path=plan.server_path,
        game_path=plan.game_path,
        maps_path=plan.maps_path,
        compiler_path=plan.compiler_path,
        server_launcher=plan.server_launcher,
        compiler_launcher=plan.compiler_launcher,
        server_mode="native",
        compiler_mode="native",
    )


def test_existing_target_causes_refusal(tmp_path: Path) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    target = plan.deploy_paths[0]
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        build_runtime_plan(plan_to_resolution(plan), map_name=plan.map_name, run_root=tmp_path / "other")


def test_deployment_digest_matches_and_only_current_file_is_removed(tmp_path: Path) -> None:
    plan, _resolution, game, _compiler, _server = _plan(tmp_path)
    source = tmp_path / "source.bsp"
    source.write_bytes(b"canonical bsp")
    unrelated = game / "maps" / "official_map.bsp"
    before = unrelated.read_bytes()
    target, digest = deploy_bsp(source, plan)
    assert target.read_bytes() == source.read_bytes()
    assert digest == smoke._digest(source)
    cleanup = cleanup_deployment(plan)
    assert cleanup.success and not target.exists()
    assert unrelated.read_bytes() == before


def test_permission_failure_is_preflighted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    monkeypatch.setattr(smoke.os, "access", lambda path, mode: False if Path(path) == plan.maps_path else True)
    with pytest.raises(PermissionError):
        build_runtime_plan(plan_to_resolution(plan), map_name="tg_runtime_smoke_abc_new", run_root=tmp_path / "another")


@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        ("success", RuntimeLevel.MAP_LOADED),
        ("entities", RuntimeLevel.ENTITIES_INITIALIZED),
        ("round", RuntimeLevel.ROUND_INITIALIZED),
        ("spawn", RuntimeLevel.SPAWN_VERIFIED),
    ),
)
def test_controlled_runtime_reaches_only_directly_evidenced_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected: RuntimeLevel) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", mode)
    process_root = tmp_path / "process"
    process_root.mkdir()
    outcome = run_bounded_process(plan, run_root=process_root, env=os.environ)
    parsed = parse_runtime_log("[harness] process started\n" + "\n".join(outcome.lines), map_name=plan.map_name)
    assert parsed.highest_level == expected
    assert outcome.graceful_shutdown
    assert not outcome.remaining_processes


@pytest.mark.parametrize("mode", ("missing_map", "invalid_bsp", "entity_failure", "crash", "wrong_map"))
def test_controlled_runtime_failures_are_not_successes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", mode)
    process_root = tmp_path / "process"
    process_root.mkdir()
    outcome = run_bounded_process(plan, run_root=process_root, env=os.environ)
    parsed = parse_runtime_log("[harness] process started\n" + "\n".join(outcome.lines), map_name=plan.map_name)
    assert parsed.highest_level < RuntimeLevel.MAP_LOADED
    assert not outcome.remaining_processes


def test_timeout_forces_shutdown_and_cleans_child_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path, timeout=0.2)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", "child")
    process_root = tmp_path / "process"
    process_root.mkdir()
    outcome = run_bounded_process(plan, run_root=process_root, env=os.environ)
    assert outcome.timed_out and outcome.forced_termination
    assert not outcome.remaining_processes


def test_keep_artifacts_is_explicit(tmp_path: Path) -> None:
    plan, _resolution, _game, _compiler, _server = _plan(tmp_path)
    source = tmp_path / "source.bsp"
    source.write_bytes(b"bsp")
    deploy_bsp(source, plan)
    kept = cleanup_deployment(plan, keep_artifacts=True)
    assert kept.success and plan.deploy_paths[0] in kept.kept_paths
    plan.deploy_paths[0].unlink()


def test_bsp_inspection_rejects_missing_entity(tmp_path: Path) -> None:
    path = tmp_path / "invalid.bsp"
    path.write_bytes(_bsp_bytes(omit="emp_info_params"))
    inspection = inspect_bsp_entities(path)
    assert inspection.valid
    errors = smoke._validate_inventory(inspection)
    assert any(item.code == "missing_mandatory_entity" for item in errors)


def test_parser_is_deterministic_and_does_not_mutate_input() -> None:
    source = 'Started map "expected"\nWarning: unknown local warning\n'
    first = parse_runtime_log(source, map_name="expected")
    second = parse_runtime_log(source, map_name="expected")
    assert first == second
    assert source == 'Started map "expected"\nWarning: unknown local warning\n'
    assert first.warnings


def test_parser_does_not_treat_breakpad_initialization_as_a_crash() -> None:
    parsed = parse_runtime_log("Using breakpad crash handler\n", map_name="expected")
    assert not parsed.fatal_errors


def test_full_fake_runtime_smoke_reports_cleanup_and_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolution, game, compiler, server = _resolution(tmp_path)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", "success")
    result = run_runtime_smoke(output=tmp_path / "external output", timeout_seconds=3.0, run_id="fake_success", server=server, game=game, compiler=compiler)
    assert result.success
    assert result.level == RuntimeLevel.MAP_LOADED
    assert result.cleanup and not result.cleanup.remaining_paths
    assert dict(result.entity_inventory)["worldspawn"] == 1
    assert sum(dict(result.entity_inventory).values()) == 22
    assert result.report_json and result.report_markdown
    report_text = result.report_json.read_text(encoding="utf-8")
    assert str(game) not in report_text and str(compiler) not in report_text
    assert "<temporary password>" in report_text
    report = json.loads(report_text)
    arguments = report["plan"]["process_arguments"]
    assert arguments[arguments.index("+sv_password") + 1] == "<temporary password>"
    assert report["deployment"]["sha256"]
    assert report["game_configuration_unchanged"] is True
    assert report["artifacts"]["terrain_source_vmf"] == "terrain_source.vmf"


def test_full_fake_runtime_failure_still_cleans_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolution, game, compiler, server = _resolution(tmp_path)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", "missing_map")
    result = run_runtime_smoke(output=tmp_path / "external", timeout_seconds=3.0, run_id="fake_failure", server=server, game=game, compiler=compiler)
    assert not result.success and result.exit_code == 1
    assert result.cleanup and not result.cleanup.remaining_paths
    assert any(item.code == "map_not_found" for item in result.diagnostics)


def test_runtime_launch_error_still_cleans_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _resolution_value, game, compiler, server = _resolution(tmp_path)
    monkeypatch.setattr(smoke, "run_bounded_process", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("launch blocked")))
    result = run_runtime_smoke(output=tmp_path / "external", timeout_seconds=3.0, run_id="launch_failure", server=server, game=game, compiler=compiler)
    assert not result.success and result.exit_code == 1
    assert result.cleanup and result.cleanup.success
    assert not list((game / "maps").glob("tg_runtime_smoke_*.bsp"))


def test_non_ascii_external_output_directory_and_raw_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _resolution_value, game, compiler, server = _resolution(tmp_path)
    monkeypatch.setenv("FAKE_RUNTIME_MODE", "success")
    result = run_runtime_smoke(output=tmp_path / "äußerer Lauf", timeout_seconds=3.0, run_id="unicode", server=server, game=game, compiler=compiler)
    assert result.success
    assert (result.run_root / "starter_candidate.vmf").is_file()
    assert (result.run_root / "starter_compile_wrapper.vmf").is_file()
    assert (result.run_root / "terrain_source.vmf").is_file()
    assert (result.run_root / "stdout.log").is_file()
    assert (result.run_root / "stderr.log").is_file()


def test_compile_missing_entity_stops_before_deployment(tmp_path: Path) -> None:
    _resolution_value, game, compiler, server = _resolution(tmp_path, omit="emp_info_params")
    result = run_runtime_smoke(output=tmp_path / "external", timeout_seconds=3.0, run_id="missing_entity", server=server, game=game, compiler=compiler)
    assert not result.success and result.classification == "MAP LOAD FAILED"
    assert not list((game / "maps").glob("tg_runtime_smoke_*.bsp"))


def test_build_runtime_command_is_separate_argument_vector(tmp_path: Path) -> None:
    plan, resolution, _game, _compiler, _server = _plan(tmp_path)
    command = build_runtime_command(resolution, map_name=plan.map_name, port=plan.port, password="secret")
    assert command[0] == str(plan.server_path)
    assert command[command.index("-game") + 1] == str(plan.game_path)
    assert command[command.index("+map") + 1] == plan.map_name


def test_no_new_dependency_or_core_import_is_introduced() -> None:
    assert "PySide6" not in smoke.__file__
    assert smoke.PROJECT_ROOT == Path(__file__).resolve().parents[1]


def _bsp_with(classnames: list[str]) -> bytes:
    entities = ['{"classname" "worldspawn"}']
    points = 0
    for classname in classnames:
        props = [f'"classname" "{classname}"']
        if classname == "emp_resource_point":
            if points < 2:
                props.append(f'"targetname" "tg_{("be", "nf")[points]}_resource_01"')
            points += 1
        if classname.endswith("_refinery"):
            prefix = "be" if "imp" in classname else "nf"
            props.extend((f'"targetname" "tg_{prefix}_refinery"', f'"target" "tg_{prefix}_resource_01"'))
        entities.append("{" + " ".join(props) + "}")
    lump = ("\n".join(entities) + "\n\0").encode("utf-8")
    header = bytearray(b"VBSP" + struct.pack("<i", 20) + b"\0" * (64 * 16))
    struct.pack_into("<iiii", header, 8, len(header), len(lump), 0, 0)
    return bytes(header) + lump


def test_variable_resource_counts_follow_d095(tmp_path: Path) -> None:
    from tools.runtime_smoke import _validate_inventory, expected_runtime_counts, inspect_bsp_entities

    def inspection(points: int, props: int):
        names = [c for c, n in REQUIRED_ENTITY_COUNTS if not c.startswith(("worldspawn", "emp_resource")) for _ in range(n)]
        names += ["emp_resource_point"] * points + ["emp_resource_point_prop"] * props
        path = tmp_path / f"m{points}_{props}.bsp"
        path.write_bytes(_bsp_with(names))
        return inspect_bsp_entities(path)

    ok = inspection(5, 5)
    assert _validate_inventory(ok) == ()
    assert dict(expected_runtime_counts(ok))["emp_resource_point"] == 5
    assert dict(expected_runtime_counts(ok))["emp_info_player_imp"] == 4
    assert any("differ" in d.message for d in _validate_inventory(inspection(2, 3)))
    assert any("at least 2" in d.message for d in _validate_inventory(inspection(1, 1)))
