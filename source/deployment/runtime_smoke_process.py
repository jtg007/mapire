"""Bounded process/PTY supervision, BSP deployment, and official-control runs."""

from __future__ import annotations

from dataclasses import replace
import ipaddress
import os
from pathlib import Path
try:
    import pty
except ImportError:  # pragma: no cover - official control is POSIX-only
    pty = None  # type: ignore[assignment]
import select
import shutil
import signal
import statistics
import subprocess
import threading
import time
import uuid
from typing import Mapping, Sequence

from . import runtime_smoke_models as _models
from .runtime_isolation import (
    SafetyProof,
    owned_listeners,
    parse_safety_reply,
    process_group_members,
    safety_corrections,
    safety_query,
    verify_isolation,
)
from .runtime_smoke_discovery import _digest, _file_kind, build_runtime_plan
from .runtime_smoke_evidence import (
    _apply_console_status,
    _enrich_runtime_log,
    parse_console_capabilities,
    parse_console_status,
    parse_runtime_log,
    validate_console_status,
)
from .runtime_smoke_models import (
    CleanupResult,
    ConsoleCapabilities,
    ConsoleStatus,
    ENTITY_EDICT_DUMP_COMMAND,
    OfficialControlResult,
    ProcessOutcome,
    RuntimeDiagnostic,
    RuntimeLevel,
    RuntimePlan,
    RuntimeResolution,
    SAFE_CONSOLE_DISCOVERY_COMMANDS,
)
from .spawn_observer import SpawnProbe


def _snapshot_files(root: Path) -> dict[str, tuple[int, int, str]]:
    result: dict[str, tuple[int, int, str]] = {}
    for relative_root in (Path("gameinfo.txt"), Path("cfg")):
        target = root / relative_root
        candidates = (target,) if target.is_file() else tuple(target.rglob("*") if target.is_dir() else ())
        for path in candidates:
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                result[rel] = (path.stat().st_size, path.stat().st_mtime_ns, _digest(path))
    return result


def _snapshot_logs(log_dir: Path) -> dict[Path, tuple[int, int, str]]:
    if not log_dir.is_dir():
        return {}
    result: dict[Path, tuple[int, int, str]] = {}
    for path in log_dir.iterdir():
        if path.is_file():
            stat_result = path.stat()
            result[path] = (stat_result.st_size, stat_result.st_mtime_ns, _digest(path))
    return result


def _copy_changed_logs(log_dir: Path, before: Mapping[Path, tuple[int, int, str]], target: Path) -> tuple[Path, ...]:
    target.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    if not log_dir.is_dir():
        return ()
    for path in log_dir.iterdir():
        if not path.is_file():
            continue
        stat_result = path.stat()
        current = (stat_result.st_size, stat_result.st_mtime_ns, _digest(path))
        if before.get(path) == current:
            continue
        destination = target / path.name
        shutil.copy2(path, destination)
        copied.append(destination)
    return tuple(sorted(copied))


def _reader(stream, path: Path, lines: list[str], lock: threading.Lock) -> None:
    try:
        with path.open("w", encoding="utf-8", errors="replace", newline="\n") as output:
            for line in iter(stream.readline, ""):
                output.write(line)
                output.flush()
                with lock:
                    lines.append(line)
    finally:
        stream.close()


def _remaining_processes(pid: int) -> tuple[int, ...]:
    if Path("/proc").is_dir():
        return process_group_members(pid)
    children_file = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        children = tuple(int(item) for item in children_file.read_text(encoding="ascii").split())
    except (OSError, ValueError):
        children = ()
    remaining: list[int] = []
    for child in (pid, *children):
        try:
            os.kill(child, 0)
        except OSError:
            continue
        remaining.append(child)
    return tuple(sorted(set(remaining)))


def _process_resource_sample(pid: int) -> dict[str, int] | None:
    """Read bounded local process observations without adding a dependency."""
    try:
        fields = Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()
        rss_pages = int(fields[1])
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        rss_bytes = rss_pages * page_size
        process_count = len(_remaining_processes(pid))
    except (OSError, ValueError, IndexError):
        return None
    return {"rss_bytes": rss_bytes, "process_count": process_count}


def _resource_observation(samples: Sequence[dict[str, int]]) -> dict[str, object] | None:
    if not samples:
        return None
    rss = [item["rss_bytes"] for item in samples]
    counts = [item["process_count"] for item in samples]
    return {
        "sample_count": len(samples),
        "rss_bytes": {"min": min(rss), "max": max(rss), "median": statistics.median(rss)},
        "process_count": {"min": min(counts), "max": max(counts), "median": statistics.median(counts)},
        "final": samples[-1],
    }


def _stop_process(process: subprocess.Popen[str], *, grace_seconds: float = 2.0) -> tuple[bool, bool, int | None]:
    if process.poll() is not None:
        return False, False, process.returncode
    graceful = False
    try:
        if process.stdin is not None:
            process.stdin.write("quit\n")
            process.stdin.flush()
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)
        graceful = process.poll() is not None
    except (BrokenPipeError, OSError):
        graceful = False
    if process.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass
            process.wait(timeout=grace_seconds)
        return graceful, True, process.returncode
    return graceful, False, process.returncode


def _prepare_child_environment(plan: RuntimePlan, run_root: Path, env: Mapping[str, str]) -> tuple[dict[str, str], Path]:
    child_env = dict(env)
    if plan.official_package:
        for key in tuple(child_env):
            if key.lower().startswith(("steam", "wine", "proton")) or key in {
                "LD_PRELOAD", "LD_LIBRARY_PATH", "FORCE", "DISPLAY", "WAYLAND_DISPLAY",
                "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
            }:
                child_env.pop(key)
    isolated = run_root / "runtime_env"
    for name in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        value = isolated / name.casefold()
        value.mkdir(parents=True, exist_ok=True)
        child_env[name] = os.fspath(value)
    if plan.steamclient_path is not None:
        if not plan.steamclient_path.is_file():
            raise FileNotFoundError(f"package steamclient.so is missing: {plan.steamclient_path}")
        staged = isolated / "home/.steam/sdk32/steamclient.so"
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plan.steamclient_path, staged)
    if _file_kind(plan.server_path) == "native" and (plan.server_path.parent / "bin").is_dir():
        child_env["LD_LIBRARY_PATH"] = os.pathsep.join((os.fspath(plan.server_path.parent / "bin"), child_env.get("LD_LIBRARY_PATH", "")))
    return child_env, isolated


def _process_command(plan: RuntimePlan, run_root: Path, child_env: Mapping[str, str]) -> tuple[list[str], bool]:
    """Run official-package control inside the same private net boundary as D9."""

    if not plan.official_package or not plan.command or Path(plan.command[0]).name.casefold() != "srcds_run":
        return list(plan.command), False
    if os.name != "posix" or not shutil.which("bwrap"):
        raise OSError("official runtime control requires bubblewrap private namespace support")
    command = [
        "bwrap",
        "--die-with-parent",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--ro-bind", "/", "/",
        "--tmpfs", "/tmp",
        "--bind", os.fspath(run_root), os.fspath(run_root),
        "--proc", "/proc",
        "--dev", "/dev",
    ]
    for name in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        command.extend(("--setenv", name, child_env[name]))
    command.extend((
        "--setenv", "TG_D9B_PRIVATE_NAMESPACE", "1",
        "--chdir", os.fspath(plan.server_path.parent),
        "--",
        *plan.command,
    ))
    return command, True


def _private_listener_error(listeners: Sequence[object], *, port: int) -> str | None:
    """Allow only dynamic wildcard sockets inside the private namespace."""

    if not any(
        getattr(item, "protocol", None) == "udp"
        and getattr(item, "address", None) == "127.0.0.1"
        and getattr(item, "port", None) == port
        for item in listeners
    ):
        return "owned loopback UDP game listener disappeared"
    for item in listeners:
        address = getattr(item, "address", None)
        if address is not None and not ipaddress.ip_address(address).is_loopback and address not in {"0.0.0.0", "::"}:
            return f"unexpected non-loopback listener: {getattr(item, 'protocol', 'unknown')}/{address}/{getattr(item, 'port', 0)}"
    return None


def _write_process_logs(stdout_path: Path, stderr_path: Path, stdout_text: str, stderr_text: str) -> tuple[str, ...]:
    stdout_path.write_text(stdout_text, encoding="utf-8", errors="replace", newline="\n")
    stderr_path.write_text(stderr_text, encoding="utf-8", errors="replace", newline="\n")
    return tuple(stdout_text.splitlines()) + tuple(stderr_text.splitlines())


def _read_pty_fd(fd: int) -> bytes:
    try:
        return os.read(fd, 65536)
    except BlockingIOError:
        return b""
    except OSError as error:
        # Linux PTY masters report EIO after the slave closes.
        if getattr(error, "errno", None) in {5, 9}:
            return b""
        raise


def _drain_pty(master_fd: int, stderr_fd: int | None, stdout_chunks: list[bytes], stderr_chunks: list[bytes]) -> None:
    descriptors = [master_fd]
    if stderr_fd is not None:
        descriptors.append(stderr_fd)
    for _index in range(32):
        readable, _, _ = select.select(descriptors, [], [], 0.0)
        if not readable:
            return
        for descriptor in readable:
            data = _read_pty_fd(descriptor)
            if not data:
                if descriptor in descriptors:
                    descriptors.remove(descriptor)
                continue
            if descriptor == master_fd:
                stdout_chunks.append(data)
            else:
                stderr_chunks.append(data)
        if not descriptors:
            return


def _stop_pty_process(process: subprocess.Popen[bytes], master_fd: int, stderr_fd: int | None, stdout_chunks: list[bytes], stderr_chunks: list[bytes], *, grace_seconds: float = 4.0) -> tuple[bool, bool, int | None, tuple[str, ...]]:
    commands: list[str] = []
    if process.poll() is None:
        try:
            os.write(master_fd, b"quit\n")
            commands.append("quit")
        except OSError:
            pass
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline and process.poll() is None:
            _drain_pty(master_fd, stderr_fd, stdout_chunks, stderr_chunks)
            time.sleep(0.05)
    graceful = process.poll() is not None
    forced = False
    if process.poll() is None or _remaining_processes(process.pid):
        forced = True
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass
            process.wait(timeout=grace_seconds)
    _drain_pty(master_fd, stderr_fd, stdout_chunks, stderr_chunks)
    # A wrapper may exit before its grandchildren. Never equate wrapper exit
    # with process-group cleanup.
    if _remaining_processes(process.pid):
        forced = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        end = time.monotonic() + grace_seconds
        while _remaining_processes(process.pid) and time.monotonic() < end:
            time.sleep(0.05)
    return graceful, forced, process.returncode, tuple(commands)


def _run_pty_process(plan: RuntimePlan, *, run_root: Path, env: Mapping[str, str], probe: SpawnProbe | None = None,
                     capture_metrics: bool = False) -> ProcessOutcome:
    if os.name != "posix" or pty is None:
        raise OSError("PTY console control is only available on POSIX hosts")
    child_env, isolated = _prepare_child_environment(plan, run_root, env)
    process_command, private_namespace = _process_command(plan, run_root, child_env)
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"
    master_fd, slave_fd = pty.openpty()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    commands: list[str] = []
    process: subprocess.Popen[bytes] | None = None
    timed_out = False
    ready = False
    status_since: float | None = None
    status: ConsoleStatus | None = None
    status_diagnostics: tuple[RuntimeDiagnostic, ...] = ()
    capabilities = ConsoleCapabilities()
    discovery_sent = False
    entity_dump_sent = False
    safety_history: list[dict] = []
    proof = SafetyProof()
    password = plan.command[plan.command.index("+sv_password") + 1]
    corrected = False
    query_token: str | None = None
    query_deadline = 0.0
    query_due = 0.0
    query_index = 0
    started = time.monotonic()
    stable_seconds = 0.0
    combined = ""
    resource_samples: list[dict[str, int]] = []

    def send(items: Sequence[str]) -> None:
        os.write(master_fd, ("\n".join(items) + "\n").encode("utf-8"))
        commands.extend("sv_password <temporary password>" if c.startswith("sv_password ") else c for c in items)

    def query(now: float) -> None:
        nonlocal query_token, query_deadline, query_index
        query_index += 1
        query_token = f"{query_index}_{uuid.uuid4().hex[:8]}"
        send(safety_query(query_token))
        query_deadline = now + 3.0
    try:
        process = subprocess.Popen(
            process_command,
            cwd=plan.server_path.parent,
            env=child_env,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=subprocess.PIPE,
            shell=False,
            start_new_session=True,
            close_fds=True,
        )
        os.close(slave_fd)
        slave_fd = -1
        os.set_blocking(master_fd, False)
        if process.stderr is not None:
            os.set_blocking(process.stderr.fileno(), False)
        deadline = time.monotonic() + plan.timeout_seconds
        command_due = time.monotonic() + min(2.0, max(0.2, plan.timeout_seconds / 10.0))
        while process.poll() is None and time.monotonic() < deadline:
            _drain_pty(master_fd, process.stderr.fileno() if process.stderr is not None else None, stdout_chunks, stderr_chunks)
            if capture_metrics:
                sample = _process_resource_sample(process.pid)
                if sample is not None:
                    resource_samples.append(sample)
            stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
            stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            combined = stdout_text + "\n" + stderr_text
            if not discovery_sent and time.monotonic() >= command_due:
                send(("status", "version", *SAFE_CONSOLE_DISCOVERY_COMMANDS))
                discovery_sent = True
            capabilities = parse_console_capabilities(combined)
            if (
                discovery_sent
                and not entity_dump_sent
                and plan.map_name != "emp_canyon"
                and proof.verified
                and ENTITY_EDICT_DUMP_COMMAND in capabilities.commands
            ):
                # ``find_ent`` and ``ent_dump`` are cheat-gated on this
                # package.  The non-cheat edict listing is the only automatic
                # inventory probe; no cvar is changed to bypass that policy.
                inspection_commands = (ENTITY_EDICT_DUMP_COMMAND,)
                os.write(master_fd, ("\n".join(inspection_commands) + "\n").encode("ascii"))
                commands.extend(inspection_commands)
                entity_dump_sent = True
            parsed_status = parse_console_status(combined)
            if parsed_status is not None:
                status = parsed_status
                status_diagnostics = validate_console_status(status, expected_map=plan.map_name, expected_port=plan.port)
                if not status_diagnostics and status_since is None:
                    status_since = time.monotonic()
            now = time.monotonic()
            if status_diagnostics:
                break
            try:
                if probe is not None:
                    probe.refresh(combined)
                if status_since is not None and not corrected:
                    send(safety_corrections(password))
                    query(now)
                    corrected = True
                if query_token is not None:
                    values = parse_safety_reply(stdout_text, query_token)
                    if values is not None:
                        proof = verify_isolation(values, owned_listeners(process.pid), port=plan.port,
                            password=password, command=plan.command,
                            expected_cheats=probe.expected_cheats if probe else "0",
                            private_namespace=private_namespace)
                        safety_history.append({"t": now - started, **proof.portable()})
                        query_token = None
                        if not proof.verified:
                            status_diagnostics = (RuntimeDiagnostic("runtime_isolation_failed", "; ".join(proof.errors)),)
                            break
                        actions = (probe.on_verified(
                            now - started, commands=capabilities.commands,
                            map_status_confirmed=status is not None and not status_diagnostics)
                            if probe else ())
                        if actions:
                            send(actions)
                            query(now)
                        query_due = now + 2.0
                    elif now >= query_deadline:
                        status_diagnostics = (RuntimeDiagnostic("runtime_isolation_unavailable", "fresh effective safety cvar response missing"),)
                        break
                if corrected and query_token is None and now >= query_due:
                    send(("status", "version"))
                    query(now)
                if proof.verified:
                    current_listeners = owned_listeners(process.pid)
                    if private_namespace:
                        listener_error = _private_listener_error(current_listeners, port=plan.port)
                        if listener_error is not None:
                            status_diagnostics = (RuntimeDiagnostic("listener_changed", listener_error),)
                            safety_history.append({"t": now - started, "verified": False,
                                                   "listeners": [vars(item) for item in current_listeners]})
                            break
                        if current_listeners != proof.listeners:
                            proof = replace(proof, listeners=current_listeners)
                            safety_history.append({"t": now - started, "verified": True,
                                                   "listeners": [vars(item) for item in current_listeners]})
                    elif current_listeners != proof.listeners:
                        status_diagnostics = (RuntimeDiagnostic("listener_changed", "owned listener inventory changed after isolation proof"),)
                        safety_history.append({"t": now - started, "verified": False,
                                               "listeners": [vars(item) for item in current_listeners]})
                        break
            except (OSError, ValueError) as error:
                status_diagnostics = (RuntimeDiagnostic("observer_or_isolation_failed", str(error)),)
                break
            if (status_since is not None and now - status_since >= _models._PTY_STABLE_SECONDS
                and proof.verified and dict(proof.cvars).get("sv_cheats") == "0" and query_token is None
                and (probe is None or probe.ready)):
                stable_seconds = now - status_since
                ready = True
                break
            time.sleep(0.05)
        if process.poll() is None and not ready and not status_diagnostics:
            timed_out = True
        if probe is not None and process.poll() is None:
            send(("sv_cheats 0",))  # Also restore on every failure/timeout path.
        graceful, forced, return_code, stop_commands = _stop_pty_process(
            process,
            master_fd,
            process.stderr.fileno() if process.stderr is not None else None,
            stdout_chunks,
            stderr_chunks,
        )
        commands.extend(stop_commands)
        stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        lines = _write_process_logs(stdout_path, stderr_path, stdout_text, stderr_text)
        if capture_metrics:
            sample = _process_resource_sample(process.pid)
            if sample is not None:
                resource_samples.append(sample)
        return ProcessOutcome(
            return_code=return_code,
            timed_out=timed_out,
            graceful_shutdown=graceful,
            forced_termination=forced,
            remaining_processes=_remaining_processes(process.pid),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            lines=lines,
            console_status=status,
            status_diagnostics=status_diagnostics or ((RuntimeDiagnostic("status_unavailable", "PTY status response did not contain all required fields"),) if not status else ()),
            commands_sent=tuple(commands),
            stable_seconds=stable_seconds,
            console_capabilities=capabilities,
            safety_history=tuple(safety_history),
            observer=probe.portable() if probe else None,
            resource_observation=_resource_observation(resource_samples),
        )
    except BaseException:
        if process is not None:
            if probe is not None and process.poll() is None:
                try:
                    send(("sv_cheats 0",))
                except OSError:
                    pass
            _stop_pty_process(process, master_fd, process.stderr.fileno() if process.stderr is not None else None, stdout_chunks, stderr_chunks)
        raise
    finally:
        if slave_fd != -1:
            os.close(slave_fd)
        os.close(master_fd)
        if process is not None and process.stderr is not None:
            process.stderr.close()
        shutil.rmtree(isolated)


def run_bounded_process(plan: RuntimePlan, *, run_root: Path, env: Mapping[str, str], probe: SpawnProbe | None = None,
                        capture_metrics: bool = False) -> ProcessOutcome:
    if plan.pty_control:
        return _run_pty_process(plan, run_root=run_root, env=env, probe=probe, capture_metrics=capture_metrics)
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"
    child_env, isolated = _prepare_child_environment(plan, run_root, env)
    try:
        process = subprocess.Popen(
            list(plan.command),
            cwd=plan.server_path.parent,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            shell=False,
            start_new_session=(os.name == "posix"),
        )
    except OSError:
        try:
            shutil.rmtree(isolated)
        except OSError:
            pass
        raise
    lines: list[str] = []
    lock = threading.Lock()
    stdout_thread = threading.Thread(target=_reader, args=(process.stdout, stdout_path, lines, lock), daemon=True)
    stderr_thread = threading.Thread(target=_reader, args=(process.stderr, stderr_path, lines, lock), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    deadline = time.monotonic() + plan.timeout_seconds
    timed_out = False
    stable_since: float | None = None
    readiness_observed = False
    try:
        while process.poll() is None and time.monotonic() < deadline:
            with lock:
                current_text = "\n".join(lines)
            parsed = parse_runtime_log(current_text, map_name=plan.map_name)
            if parsed.highest_level >= RuntimeLevel.MAP_LOADED and not parsed.fatal_errors:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= 0.5:
                    readiness_observed = True
                    break
            time.sleep(0.05)
    except BaseException:
        _stop_process(process)
        stdout_thread.join(timeout=2.0)
        stderr_thread.join(timeout=2.0)
        try:
            shutil.rmtree(isolated)
        except OSError:
            pass
        raise
    if process.poll() is None and not readiness_observed:
        timed_out = True
    graceful, forced, return_code = _stop_process(process)
    stdout_thread.join(timeout=2.0)
    stderr_thread.join(timeout=2.0)
    outcome = ProcessOutcome(
        return_code=return_code,
        timed_out=timed_out,
        graceful_shutdown=graceful,
        forced_termination=forced,
        remaining_processes=_remaining_processes(process.pid),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        lines=tuple(lines),
    )
    try:
        shutil.rmtree(isolated)
    except OSError:
        pass
    return outcome


def deploy_bsp(source: Path, plan: RuntimePlan) -> tuple[Path, str]:
    target = plan.deploy_paths[0]
    if target.exists() or target.is_symlink():
        raise FileExistsError("refusing to overwrite deployment target")
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise RuntimeError("unsafe or missing maps directory")
    source_digest = _digest(source)
    with source.open("rb") as source_stream, target.open("xb") as target_stream:
        shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
    source_unchanged = _digest(source) == source_digest
    if not source_unchanged or target.stat().st_size != source.stat().st_size or _digest(target) != source_digest:
        raise RuntimeError("deployed BSP size or digest does not match source")
    return target, source_digest


def cleanup_deployment(plan: RuntimePlan, *, keep_artifacts: bool = False) -> CleanupResult:
    removed: list[Path] = []
    kept: list[Path] = []
    errors: list[RuntimeDiagnostic] = []
    for path in plan.remove_paths:
        if keep_artifacts:
            if path.exists():
                kept.append(path)
            continue
        try:
            if path.exists() or path.is_symlink():
                path.unlink()
                removed.append(path)
        except OSError as error:
            errors.append(RuntimeDiagnostic("cleanup_failure", f"could not remove {path}: {error}"))
    remaining = tuple(path for path in plan.remove_paths if path.exists() or path.is_symlink())
    if remaining and not keep_artifacts:
        errors.append(RuntimeDiagnostic("cleanup_failure", "deployed smoke files remain after cleanup"))
    return CleanupResult(not errors and (not remaining or keep_artifacts), tuple(removed), remaining, tuple(kept), tuple(errors))


def _snapshot_ephemeral_files(plan: RuntimePlan) -> tuple[Path, ...]:
    candidates = (
        plan.server_path.parent / "steam_appid.txt",
        plan.game_path / "steam_appid.txt",
        plan.game_path / "maps/graphs" / f"{plan.map_name}.ain",
    )
    return tuple(path for path in candidates if path.exists() or path.is_symlink())


def _new_runtime_log_paths(plan: RuntimePlan, before: Mapping[Path, tuple[int, int, str]]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for log_dir in (plan.game_path / "logs", plan.server_path.parent / "logs"):
        if not log_dir.is_dir():
            continue
        for path in log_dir.iterdir():
            if path.is_file() and path not in before:
                paths.append(path)
    return tuple(dict.fromkeys(paths))


def _cleanup_runtime_side_effects(
    plan: RuntimePlan,
    *,
    before_ephemeral: Sequence[Path],
    before_logs: Mapping[Path, tuple[int, int, str]],
) -> tuple[RuntimeDiagnostic, ...]:
    diagnostics: list[RuntimeDiagnostic] = []
    preserved = set(before_ephemeral)
    for path in _snapshot_ephemeral_files(plan):
        if path in preserved:
            continue
        try:
            path.unlink()
        except OSError as error:
            diagnostics.append(RuntimeDiagnostic("cleanup_failure", f"could not remove run-created file {path}: {error}"))
    for path in _new_runtime_log_paths(plan, before_logs):
        try:
            path.unlink()
        except OSError as error:
            diagnostics.append(RuntimeDiagnostic("cleanup_failure", f"could not remove run-created log {path}: {error}"))
    return tuple(diagnostics)


def _collect_runtime_logs(plan: RuntimePlan, before_logs: Mapping[Path, tuple[int, int, str]], target: Path) -> tuple[Path, ...]:
    copied = list(_copy_changed_logs(plan.game_path / "logs", before_logs, target))
    root_logs = plan.server_path.parent / "logs"
    if root_logs != plan.game_path / "logs":
        copied.extend(_copy_changed_logs(root_logs, before_logs, target))
    return tuple(dict.fromkeys(copied))


def _run_official_control(resolution: RuntimeResolution, *, run_root: Path, timeout_seconds: float) -> OfficialControlResult:
    control_root = run_root / "official_control"
    control_root.mkdir(parents=True, exist_ok=True)
    plan = build_runtime_plan(
        resolution,
        map_name="emp_canyon",
        run_root=control_root,
        timeout_seconds=timeout_seconds,
        allow_existing_map=True,
    )
    before_logs: dict[Path, tuple[int, int, str]] = {}
    for log_dir in (plan.game_path / "logs", plan.server_path.parent / "logs"):
        before_logs.update(_snapshot_logs(log_dir))
    before_ephemeral = _snapshot_ephemeral_files(plan)
    process = run_bounded_process(plan, run_root=control_root, env=os.environ)
    changed_logs = _collect_runtime_logs(plan, before_logs, control_root / "runtime_logs")
    combined = "[harness] process started\n" + "\n".join(process.lines)
    runtime_log = parse_runtime_log(
        combined,
        map_name="emp_canyon",
        raw_log_evidence_paths=(process.stdout_path, process.stderr_path, *changed_logs),
        shutdown_result="graceful" if process.graceful_shutdown else "forced" if process.forced_termination else "not attempted",
    )
    runtime_log = _apply_console_status(runtime_log, process, map_name="emp_canyon")
    runtime_log = _enrich_runtime_log(runtime_log, process)
    diagnostics = list(runtime_log.fatal_errors)
    diagnostics.extend(process.status_diagnostics)
    if process.timed_out:
        diagnostics.append(RuntimeDiagnostic("process_timeout", "official control exceeded the finite timeout"))
    graceful_evidence = process.graceful_shutdown or "server_message: \"quit\"" in combined or "Server Quit" in combined
    if process.return_code not in (0, None) and not runtime_log.fatal_errors and not graceful_evidence:
        diagnostics.append(RuntimeDiagnostic("server_crash", f"official control exited with return code {process.return_code}"))
    if process.remaining_processes:
        diagnostics.append(RuntimeDiagnostic("child_process_remaining", f"remaining process IDs: {process.remaining_processes}"))
    diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
    success = not diagnostics and runtime_log.status_verified and process.stable_seconds >= _models._PTY_STABLE_SECONDS
    classification = "OFFICIAL MAP LOAD VERIFIED BY CONSOLE" if success else "OFFICIAL MAP LOAD FAILED"
    return OfficialControlResult(
        success,
        classification,
        runtime_log,
        process,
        tuple(diagnostics),
        runtime_log.entity_evidence,
        runtime_log.round_evidence,
    )
