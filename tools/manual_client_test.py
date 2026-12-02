#!/usr/bin/env python3
"""Bounded manual Empires client test for the isolated native test server.

This module is deliberately a tool-layer adapter.  It reuses the existing
fixture builder, Starter Candidate export, VBSP service, and BSP inspection
from :mod:`tools.runtime_smoke`.  The optional text-client mode starts the
installed real Empires client and uses the already-installed SourceMod test
aid only to control that connected human client; none of that enters the
product backend.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import ipaddress
import json
import math
import os
try:
    import pty
except ImportError:  # Windows has no POSIX pty/termios
    pty = None  # type: ignore[assignment]
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Iterable, Mapping, Sequence, TextIO

from source import EmpiresStarterProfile
from source.compiler import VBSPCompileRequest, VBSPCompileService
from src.steam_paths import find_empires_path as _find_empires_path
from tools import runtime_smoke


def _default_client_executable() -> Path:
    env = os.environ.get("EMPIRES_CLIENT_EXECUTABLE")
    if env:
        return Path(env)
    found = _find_empires_path()
    if found:
        return Path(found) / "hl2.exe"
    return Path("hl2.exe")


DEFAULT_SERVER_ROOT = Path(os.environ.get("EMPIRES_TEST_SERVER", "empires-test-server"))
DEFAULT_BIND = os.environ.get("EMPIRES_BIND_HOST", "127.0.0.1")
DEFAULT_PORT = 49925
DEFAULT_MAP = "tg_manual_client_v2"
DEFAULT_CLIENT_EXECUTABLE = _default_client_executable()
DEFAULT_CLIENT_LAUNCHER = ("protontricks-launch",)
DEFAULT_CLIENT_APPID = "17740"
DEFAULT_PROTON_VERSION = "Proton 10.0"
_SAFE_NAME = re.compile(r"^[a-z0-9_]+$")
_MAP_LOAD = re.compile(r'\b(?:Loading map|Started map)\s+["\']([^"\']+)["\']', re.I)
_MAP_HOOK = re.compile(r"\bHook_LevelInit\(([^)]+)\)", re.I)
_CLIENT_CONNECTED = re.compile(r"(?:client|player).{0,80}(?:connected|joined|putclientinserver)", re.I)
_CLIENT_ENTERED = re.compile(r"\bentered the game\b", re.I)
_STATUS_ROW = re.compile(
    r'^\s*#\s*(?P<userid>\d+)\s+"(?P<name>[^"]*)"[^\n]*\b(?P<state>spawning|active|connected)\b',
    re.I | re.M,
)
_STATE_LINE = re.compile(r"\bstate\b[^\n]*\borigin=\(([^)]+)\)", re.I)
_KEY_VALUE = re.compile(r"\b(?P<key>[a-z_]+)=(?P<value>[^\s]+)", re.I)


@dataclass(frozen=True)
class ManualClientPlan:
    server_root: Path
    game_path: Path
    maps_path: Path
    server_path: Path
    map_name: str
    bind_address: str
    port: int
    timeout_seconds: float
    output: Path
    deploy_path: Path
    command: tuple[str, ...]
    plugin_log: Path | None = None
    client_command: tuple[str, ...] | None = None
    client_root: Path | None = None
    client_proton_version: str | None = None

    def portable(self) -> dict[str, object]:
        return {
            "server_root": "<isolated native test server>",
            "game_directory": "<isolated native test server>/empires",
            "map_name": self.map_name,
            "bind_address": self.bind_address,
            "port": self.port,
            "timeout_seconds": self.timeout_seconds,
            "command": [self._portable_arg(item) for item in self.command],
            "deploy_path": f"empires/maps/{self.map_name}.bsp",
            "plugin_log": "<external plugin log>" if self.plugin_log else None,
            "client_command": [self._portable_arg(item) for item in self.client_command]
            if self.client_command else None,
            "client_mode": "text" if self.client_command else "manual",
        }

    def _portable_arg(self, value: str) -> str:
        if value == os.fspath(self.server_root):
            return "<isolated native test server>"
        if value == os.fspath(self.game_path):
            return "<isolated native test server>/empires"
        if self.client_root is not None and value == os.fspath(self.client_root):
            return "<Empires client directory>"
        if self.client_root is not None and value.startswith(os.fspath(self.client_root) + os.sep):
            return "<Empires client directory>" + value[len(os.fspath(self.client_root)):]
        return value


@dataclass(frozen=True)
class ManualClientEvidence:
    map_loaded: bool
    map_name: str | None
    client_connected: bool
    team_selected: bool
    teams_observed: tuple[int, ...]
    class_selected: bool
    classes_observed: tuple[int, ...]
    player_spawned_alive: bool
    spawn_samples: int
    first_spawn_origin: tuple[float, float, float] | None
    first_spawn_team: int | None
    first_spawn_class: int | None
    source_lines: int
    client_mode: str = "manual"

    @property
    def highest_stage(self) -> str:
        if self.player_spawned_alive:
            return "TEXT CLIENT SPAWN VERIFIED" if self.client_mode == "text" else "HUMAN SPAWN VERIFIED"
        if self.class_selected:
            return "CLASS SELECTION OBSERVED"
        if self.team_selected:
            return "TEAM SELECTION OBSERVED"
        if self.client_connected:
            return "CLIENT CONNECTED"
        if self.map_loaded:
            return "MAP LOAD VERIFIED"
        return "NO CLIENT EVIDENCE"

    def to_dict(self) -> dict[str, object]:
        return {
            "map_loaded": self.map_loaded,
            "map_name": self.map_name,
            "client_connected": self.client_connected,
            "team_selected": self.team_selected,
            "teams_observed": list(self.teams_observed),
            "class_selected": self.class_selected,
            "classes_observed": list(self.classes_observed),
            "player_spawned_alive": self.player_spawned_alive,
            "spawn_samples": self.spawn_samples,
            "first_spawn_origin": list(self.first_spawn_origin) if self.first_spawn_origin else None,
            "first_spawn_team": self.first_spawn_team,
            "first_spawn_class": self.first_spawn_class,
            "highest_stage": self.highest_stage,
            "source_lines": self.source_lines,
            "client_mode": self.client_mode,
        }


def _validate_external_output(path: Path, server_root: Path) -> None:
    resolved = path.expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[1]
    server_resolved = server_root.resolve()
    if resolved == repo_root or repo_root in resolved.parents:
        raise ValueError("output must be outside the repository")
    if resolved == server_resolved or server_resolved in resolved.parents:
        raise ValueError("output must be outside the isolated server")


def _port_available(address: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind((address, port))
        except OSError:
            return False
    return True


def build_manual_client_plan(
    *,
    server_root: Path = DEFAULT_SERVER_ROOT,
    output: Path,
    map_name: str = DEFAULT_MAP,
    bind_address: str = DEFAULT_BIND,
    port: int = DEFAULT_PORT,
    timeout_seconds: float = 300.0,
    plugin_log: Path | None = None,
    text_client: bool = False,
    client_executable: Path = DEFAULT_CLIENT_EXECUTABLE,
    client_launcher: Sequence[str] = DEFAULT_CLIENT_LAUNCHER,
    client_appid: str = DEFAULT_CLIENT_APPID,
    proton_version: str = DEFAULT_PROTON_VERSION,
) -> ManualClientPlan:
    """Validate the controlled host-visible manual-client boundary."""

    server_root = Path(server_root).expanduser().resolve()
    game_path = server_root / "empires"
    maps_path = game_path / "maps"
    server_path = server_root / "srcds_run"
    if not server_path.is_file() or not os.access(server_path, os.X_OK):
        raise ValueError("isolated server srcds_run is missing or not executable")
    if not (game_path / "gameinfo.txt").is_file() or not maps_path.is_dir():
        raise ValueError("isolated server game directory is incomplete")
    try:
        parsed_address = ipaddress.ip_address(bind_address)
    except ValueError as error:
        raise ValueError("bind_address must be an IP address") from error
    if not parsed_address.is_private:
        raise ValueError("manual client bind must use a private local address")
    if not 1024 <= int(port) <= 65535:
        raise ValueError("port must be in the user-port range")
    if not _SAFE_NAME.fullmatch(map_name) or ".." in map_name:
        raise ValueError("map name is unsafe")
    if not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")
    output = Path(output).expanduser()
    _validate_external_output(output, server_root)
    output.mkdir(parents=True, exist_ok=True)
    deploy_path = maps_path / f"{map_name}.bsp"
    if any(path.exists() or path.is_symlink() for path in maps_path.glob(f"{map_name}.*")):
        raise FileExistsError(f"map artifact already exists: {map_name}")
    if not _port_available(bind_address, int(port)):
        raise OSError(f"manual client port is already in use: {bind_address}:{port}")
    client_command: tuple[str, ...] | None = None
    client_root: Path | None = None
    if text_client:
        client_executable = Path(client_executable).expanduser().resolve()
        client_root = client_executable.parent
        if not client_executable.is_file():
            raise ValueError(f"text client executable is missing: {client_executable}")
        if not client_launcher:
            raise ValueError("text client launcher must not be empty")
        launcher = shutil.which(client_launcher[0]) if not os.path.isabs(client_launcher[0]) else client_launcher[0]
        if launcher is None or not Path(launcher).is_file():
            raise ValueError(f"text client launcher is missing: {client_launcher[0]}")
        if not client_appid.isdigit():
            raise ValueError("text client app id must be numeric")
        client_command = tuple(client_launcher) + (
            "--appid", client_appid, "--cwd-app", os.fspath(client_executable),
            "-game", "empires", "-textmode", "-console", "-novid", "-nojoy",
            "-nocrashdialog", "-condebug", "+connect", f"{bind_address}:{int(port)}",
        )
    command = (
        os.fspath(server_path), "-norestart", "-console", "-condebug", "-game", "empires",
        "-insecure", "-nomaster", "-nohltv", "-nojoy", "-ip", bind_address, "-port", str(port),
        "+sv_lan", "1", "+tv_enable", "0", "+sv_cheats", "0", "+map", map_name,
    )
    return ManualClientPlan(
        server_root=server_root,
        game_path=game_path,
        maps_path=maps_path,
        server_path=server_path,
        map_name=map_name,
        bind_address=bind_address,
        port=int(port),
        timeout_seconds=float(timeout_seconds),
        output=output,
        deploy_path=deploy_path,
        command=command,
        plugin_log=Path(plugin_log).expanduser() if plugin_log else None,
        client_command=client_command,
        client_root=client_root,
        client_proton_version=proton_version if client_command else None,
    )


def parse_manual_client_evidence(
    text: str, *, map_name: str, client_mode: str = "manual"
) -> ManualClientEvidence:
    """Classify only explicit server/plugin observations; never infer spawn."""

    map_names = tuple((*_MAP_LOAD.findall(text), *_MAP_HOOK.findall(text)))
    map_loaded = map_name in map_names
    connected = bool(_CLIENT_CONNECTED.search(text))
    teams: set[int] = set()
    classes: set[int] = set()
    samples = 0
    first_origin: tuple[float, float, float] | None = None
    first_team: int | None = None
    first_class: int | None = None
    for state_match in _STATE_LINE.finditer(text):
        fields = {match.group("key").lower(): match.group("value") for match in _KEY_VALUE.finditer(state_match.group(0))}
        required = ("userid", "team", "health", "life_state", "class")
        if any(key not in fields for key in required):
            continue
        connected = True
        team = int(fields["team"])
        class_id = int(fields["class"])
        if team in (2, 3):
            teams.add(team)
        class_known = fields.get("class_known", "1") == "1"
        desired_class = int(fields.get("class_desired", "0"))
        observed_class = desired_class if desired_class > 0 else (class_id if fields["life_state"] == "0" else 0)
        if class_known and observed_class > 0 and team in (2, 3):
            classes.add(observed_class)
        try:
            origin = tuple(float(value) for value in state_match.group(1).split())
        except ValueError:
            continue
        if len(origin) != 3:
            continue
        fake_flag = fields.get("fake_client_flag")
        human_evidence = fake_flag == "0"
        alive = human_evidence and fields["life_state"] == "0" and int(fields["health"]) > 0
        finite = all(math.isfinite(value) for value in origin)
        if alive and finite and team in (2, 3):
            samples += 1
            if first_origin is None:
                first_origin = origin
                first_team = team
                first_class = class_id if class_known else None
    return ManualClientEvidence(
        map_loaded=map_loaded,
        map_name=map_names[-1] if map_names else None,
        client_connected=connected,
        team_selected=bool(teams),
        teams_observed=tuple(sorted(teams)),
        class_selected=bool(classes),
        classes_observed=tuple(sorted(classes)),
        player_spawned_alive=samples > 0 and bool(classes),
        spawn_samples=samples,
        first_spawn_origin=first_origin,
        first_spawn_team=first_team,
        first_spawn_class=first_class,
        source_lines=len(text.splitlines()),
        client_mode=client_mode,
    )


def _read_text(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _write_report(plan: ManualClientPlan, evidence: ManualClientEvidence, *, status: str, error: str | None = None) -> Path:
    payload = {
        "schema": "terrain-generator-v2-manual-client-test-1",
        "status": status,
        "plan": plan.portable(),
        "evidence": evidence.to_dict(),
        "error": error,
        "cleanup_scope": [f"empires/maps/{plan.map_name}.bsp", "run-owned external artifacts", "run-owned server process"],
        "human_validation": "Client connection, team/class selection, and alive state require direct client use and server/plugin evidence.",
    }
    target = plan.output / "manual-client-test-report.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = plan.output / "manual-client-test-report.md"
    markdown.write_text(
        "# Manual Empires client test\n\n"
        f"- Status: **{status}**\n"
        f"- Map: `{plan.map_name}`\n"
        f"- Bind: `{plan.bind_address}:{plan.port}`\n"
        f"- Highest direct stage: **{evidence.highest_stage}**\n"
        f"- Human spawn: `{evidence.player_spawned_alive}`\n\n"
        "The report distinguishes client connection, team/class observations, and a direct alive player state.\n",
        encoding="utf-8",
    )
    return target


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGINT)
            else:
                process.terminate()
            process.wait(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass
    if process.poll() is None:
        process.wait(timeout=5.0)


def _send_server_command(
    process: subprocess.Popen[str], command: str, console: TextIO | int | None = None
) -> None:
    if process.poll() is not None:
        return
    try:
        if isinstance(console, int):
            os.write(console, (command + "\n").encode("utf-8"))
        elif console is not None:
            console.write(command + "\n")
            console.flush()
        elif process.stdin is not None:
            process.stdin.write(command + "\n")
            process.stdin.flush()
    except (BrokenPipeError, OSError):
        return


def _combined_log_suffix(paths: Iterable[Path | None], offsets: Mapping[Path, int]) -> str:
    return "\n".join(
        _read_text(path)[offsets.get(path, 0):] if path is not None else ""
        for path in paths
    )


def _drain_pty_output(master_fd: int, target: TextIO) -> None:
    """Copy available server console output from the PTY into the run log."""

    while True:
        try:
            data = os.read(master_fd, 65536)
        except (BlockingIOError, OSError):
            return
        if not data:
            return
        target.write(data.decode("utf-8", errors="replace"))
        target.flush()


def run_manual_client_test(
    *,
    compiler: Path,
    compiler_launcher: Sequence[str] = ("proton",),
    plan: ManualClientPlan,
    starter_profile: EmpiresStarterProfile = EmpiresStarterProfile(),
    operator_input: TextIO | None = None,
    operator_output: TextIO | None = None,
) -> ManualClientEvidence:
    """Compile, deploy, start, and interactively supervise one local session."""

    operator_input = operator_input or sys.stdin
    operator_output = operator_output or sys.stdout
    plan.output.mkdir(parents=True, exist_ok=True)
    state, _terrain, _terrain_path, _candidate_path, wrapper_path, expected, _digests, _starter = runtime_smoke._build_fixture(
        plan.output,
        starter_profile=starter_profile,
    )
    compile_result = VBSPCompileService().compile(VBSPCompileRequest(
        input_vmf_path=wrapper_path,
        compiler_executable=Path(compiler),
        game_path=plan.game_path,
        launcher=tuple(compiler_launcher),
        timeout_seconds=plan.timeout_seconds,
        working_directory=plan.output,
        reject_leaks=True,
    ))
    if not compile_result.success or compile_result.output_bsp_path is None:
        evidence = ManualClientEvidence(
            False, None, False, False, (), False, (), False, 0, None, None, None, 0,
            "text" if plan.client_command else "manual",
        )
        _write_report(plan, evidence, status="COMPILE FAILED", error=str(compile_result.diagnostics))
        raise RuntimeError(f"VBSP compile failed: {compile_result.diagnostics}")
    inspection = runtime_smoke.inspect_bsp_entities(compile_result.output_bsp_path)
    if not inspection.valid or dict(inspection.entity_counts) != dict(expected):
        evidence = ManualClientEvidence(
            False, None, False, False, (), False, (), False, 0, None, None, None, 0,
            "text" if plan.client_command else "manual",
        )
        _write_report(plan, evidence, status="STRUCTURAL PREFLIGHT FAILED", error="starter entity inventory mismatch")
        raise RuntimeError("starter BSP entity inventory mismatch")
    shutil.copy2(compile_result.output_bsp_path, plan.deploy_path)
    stdout_path = plan.output / "server-stdout.log"
    stderr_path = plan.output / "server-stderr.log"
    client_stdout_path = plan.output / "text-client-stdout.log"
    client_stderr_path = plan.output / "text-client-stderr.log"
    process: subprocess.Popen[str] | None = None
    client_process: subprocess.Popen[str] | None = None
    client_userid: int | None = None
    server_console: TextIO | int | None = None
    server_slave: int | None = None
    client_console: TextIO | int | None = None
    client_slave: int | None = None
    try:
        env = dict(os.environ)
        env["SteamAppId"] = "17740"
        env["SteamGameId"] = "17740"
        env["LD_LIBRARY_PATH"] = os.pathsep.join((os.fspath(plan.server_root / "bin"), env.get("LD_LIBRARY_PATH", "")))
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            log_sources: tuple[Path, ...] = (
                stdout_path,
                stderr_path,
                plan.game_path / "console.log",
                plan.server_root / "bin" / "console.log",
            )
            evidence_sources: list[Path] = list(log_sources)
            if plan.plugin_log is not None:
                evidence_sources.append(plan.plugin_log)
            source_offsets = {path: len(_read_text(path)) for path in evidence_sources}
            if os.name == "posix":
                server_master, server_slave = pty.openpty()
                server_console = server_master
                server_stdin = server_slave
                os.set_blocking(server_master, False)
            else:
                server_stdin = subprocess.PIPE
            process = subprocess.Popen(
                list(plan.command), cwd=plan.server_root, env=env, stdin=server_stdin,
                stdout=server_slave if server_slave is not None else stdout,
                stderr=server_slave if server_slave is not None else stderr,
                text=False, shell=False, start_new_session=(os.name == "posix"),
            )
            if server_slave is not None:
                os.close(server_slave)
                server_slave = None
            deadline = time.monotonic() + min(60.0, plan.timeout_seconds)
            _send_server_command(process, "sv_lan 1", server_console)
            _send_server_command(process, "tv_enable 0", server_console)
            _send_server_command(process, "sv_cheats 0", server_console)
            ready = False
            while time.monotonic() < deadline and process.poll() is None:
                if isinstance(server_console, int):
                    _drain_pty_output(server_console, stdout)
                combined = _combined_log_suffix(log_sources, source_offsets)
                if plan.map_name in (*_MAP_LOAD.findall(combined), *_MAP_HOOK.findall(combined)):
                    ready = True
                    break
                time.sleep(0.25)
            if process.poll() is not None:
                raise RuntimeError(f"server exited before map load: {process.returncode}")
            if not ready:
                raise RuntimeError("server did not provide direct map-load evidence before timeout")
            if plan.client_command is None:
                print(f"SERVER READY: connect {plan.bind_address}:{plan.port}", file=operator_output, flush=True)
                print("Start the client now. After connect, use the server console commands requested below.", file=operator_output, flush=True)
                print("Type server commands one per line; type :stop after the human spawn is evidenced.", file=operator_output, flush=True)
                start = time.monotonic()
                while process.poll() is None and time.monotonic() - start < plan.timeout_seconds:
                    line = operator_input.readline()
                    if not line:
                        break
                    command = line.strip()
                    if command == ":stop":
                        break
                    if command:
                        _send_server_command(process, command, server_console)
                combined = _combined_log_suffix(evidence_sources, source_offsets)
                evidence = parse_manual_client_evidence(combined, map_name=plan.map_name)
                _write_report(plan, evidence, status="COMPLETED")
                return evidence

            client_stdout_path.touch()
            client_stderr_path.touch()
            source_offsets[client_stdout_path] = 0
            source_offsets[client_stderr_path] = 0
            evidence_sources.extend((client_stdout_path, client_stderr_path))
            client_env = dict(os.environ)
            client_env["PROTON_VERSION"] = plan.client_proton_version or DEFAULT_PROTON_VERSION
            if os.name == "posix":
                client_master, client_slave = pty.openpty()
                client_console = client_master
                os.set_blocking(client_master, False)
                client_stdin = client_slave
            else:
                client_stdin = subprocess.PIPE
            client_process = subprocess.Popen(
                list(plan.client_command),
                cwd=plan.client_root,
                env=client_env,
                stdin=client_stdin,
                stdout=client_slave if client_slave is not None else client_stdout_path.open("w", encoding="utf-8"),
                stderr=client_stderr_path.open("w", encoding="utf-8"),
                text=False,
                shell=False,
                start_new_session=(os.name == "posix"),
            )
            if client_slave is not None:
                os.close(client_slave)
                client_slave = None
            print(f"TEXT CLIENT STARTED: connect {plan.bind_address}:{plan.port}", file=operator_output, flush=True)
            auto_deadline = time.monotonic() + plan.timeout_seconds
            next_status = 0.0
            next_action = 0.0
            action_index = 0
            actions: tuple[str, ...] = ()
            client_actions: tuple[str, ...] = ()
            client_action_index = 0
            next_client_action = 0.0
            while time.monotonic() < auto_deadline and process.poll() is None:
                now = time.monotonic()
                if isinstance(server_console, int):
                    _drain_pty_output(server_console, stdout)
                if isinstance(client_console, int):
                    with client_stdout_path.open("a", encoding="utf-8") as client_stdout:
                        _drain_pty_output(client_console, client_stdout)
                combined = _combined_log_suffix(evidence_sources, source_offsets)
                if client_userid is None:
                    if now >= next_status:
                        _send_server_command(process, "status", server_console)
                        next_status = now + 1.0
                    status_rows = list(_STATUS_ROW.finditer(combined))
                    if status_rows and (
                        _CLIENT_ENTERED.search(combined)
                        or status_rows[-1].group("state").lower() == "active"
                    ):
                        client_userid = int(status_rows[-1].group("userid"))
                        print(f"TEXT CLIENT ACTIVE: userid {client_userid}", file=operator_output, flush=True)
                        actions = (
                            "sm_tc_arm 120",
                            f"sm_emp_record_engineer {client_userid} start",
                            f"sm_emp_team {client_userid} 2",
                            f"sm_tc_exec {client_userid} changeclass 3",
                            f"sm_tc_clientcmd {client_userid} acceptLoadout",
                            f"sm_tc_exec {client_userid} emp_spawn_select 32",
                        )
                        client_actions = (
                            "jointeam 2",
                            "changeclass 3",
                            "acceptLoadout",
                            "emp_spawn_select 32",
                            "+attack",
                            "-attack",
                        )
                        next_action = now
                        next_client_action = now + 2.0
                elif now >= next_action and action_index < len(actions):
                    action = actions[action_index]
                    print(f"TEXT CLIENT COMMAND: {action}", file=operator_output, flush=True)
                    _send_server_command(process, action, server_console)
                    action_index += 1
                    next_action = now + 1.5
                elif now >= next_status:
                    _send_server_command(process, "status", server_console)
                    _send_server_command(process, f"sm_emp_state {client_userid}", server_console)
                    next_status = now + 1.0
                if client_action_index < len(client_actions) and now >= next_client_action:
                    client_action = client_actions[client_action_index]
                    print(f"TEXT CLIENT INPUT: {client_action}", file=operator_output, flush=True)
                    _send_server_command(client_process, client_action, client_console)
                    client_action_index += 1
                    next_client_action = now + 1.0
                evidence = parse_manual_client_evidence(
                    combined, map_name=plan.map_name, client_mode="text"
                )
                if evidence.player_spawned_alive:
                    break
                if client_process.poll() is not None and not evidence.client_connected:
                    break
                time.sleep(0.25)
            combined = _combined_log_suffix(evidence_sources, source_offsets)
            evidence = parse_manual_client_evidence(
                combined, map_name=plan.map_name, client_mode="text"
            )
            if client_userid is not None:
                _send_server_command(process, f"sm_emp_record_engineer {client_userid} stop", server_console)
            status = "TEXT CLIENT SPAWN VERIFIED" if evidence.player_spawned_alive else "TEXT CLIENT TEST INCOMPLETE"
            _write_report(plan, evidence, status=status)
            return evidence
    finally:
        if isinstance(server_console, int):
            try:
                os.close(server_console)
            except OSError:
                pass
        elif server_console is not None:
            server_console.close()
        if isinstance(client_console, int):
            try:
                os.close(client_console)
            except OSError:
                pass
        elif client_console is not None:
            client_console.close()
        if client_slave is not None:
            try:
                os.close(client_slave)
            except OSError:
                pass
        if server_slave is not None:
            try:
                os.close(server_slave)
            except OSError:
                pass
        if client_process is not None:
            _terminate(client_process)
        if process is not None:
            _terminate(process)
        if plan.deploy_path.exists() or plan.deploy_path.is_symlink():
            plan.deploy_path.unlink()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a bounded Empires client/spawn test")
    parser.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--compiler-launcher", action="append", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plugin-log", type=Path)
    parser.add_argument("--text-client", action="store_true", help="launch and drive the real text-mode client automatically")
    parser.add_argument("--client-executable", type=Path, default=DEFAULT_CLIENT_EXECUTABLE)
    parser.add_argument("--client-launcher", action="append", default=None)
    parser.add_argument("--client-appid", default=DEFAULT_CLIENT_APPID)
    parser.add_argument("--proton-version", default=DEFAULT_PROTON_VERSION)
    parser.add_argument("--map-name", default=DEFAULT_MAP)
    parser.add_argument("--bind", default=DEFAULT_BIND)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--spawn-count-per-faction",
        type=int,
        choices=range(0, 5),
        default=0,
        help="number of optional emp_info_player_* entities per faction (0 uses Barracks spawning)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        plan = build_manual_client_plan(
            server_root=args.server_root, output=args.output, map_name=args.map_name,
            bind_address=args.bind, port=args.port, timeout_seconds=args.timeout,
            plugin_log=args.plugin_log,
            text_client=args.text_client,
            client_executable=args.client_executable,
            client_launcher=tuple(args.client_launcher or DEFAULT_CLIENT_LAUNCHER),
            client_appid=args.client_appid,
            proton_version=args.proton_version,
        )
        evidence = run_manual_client_test(
            compiler=args.compiler,
            compiler_launcher=tuple(args.compiler_launcher or ("wine",)),
            plan=plan,
            starter_profile=EmpiresStarterProfile(spawn_count_per_faction=args.spawn_count_per_faction),
        )
    except (OSError, ValueError, FileExistsError, RuntimeError) as error:
        print(f"Manual client test failed: {error}", file=sys.stderr)
        return 1
    print(f"Manual client test: {evidence.highest_stage}")
    print(f"Report: {plan.output / 'manual-client-test-report.json'}")
    return 0 if evidence.player_spawned_alive else 1


if __name__ == "__main__":
    raise SystemExit(main())
