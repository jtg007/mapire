"""Cross-platform cancellable subprocess runner for VBSP/VVIS/VRAD (Windows & Linux/Wine)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event
from time import monotonic


@dataclass(frozen=True)
class ProcessOutcome:
    """Structured result of one cancellable external compiler process."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False


def _drain_and_close_pipes(proc: subprocess.Popen[str]) -> tuple[str, str]:
    """Drain remaining output and ensure pipes are closed even if a child (e.g. wineserver) lingers."""

    stdout = ""
    stderr = ""
    try:
        out, err = proc.communicate(timeout=2.0)
        stdout = out or ""
        stderr = err or ""
    except subprocess.TimeoutExpired:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    except OSError:
        pass
    return stdout, stderr


def terminate_process_tree(proc: subprocess.Popen[str]) -> tuple[str, str]:
    """Terminate *proc* and any child processes cleanly on Windows and POSIX/Wine."""

    if proc.poll() is None:
        if sys.platform == "win32":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=5.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.SubprocessError):
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
    return _drain_and_close_pipes(proc)


def run_cancellable_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    timeout_seconds: float | None,
    cancel_event: Event,
    creationflags: int = 0,
    poll_interval_s: float = 0.15,
) -> ProcessOutcome:
    """Run *command* with cooperative cancellation via *cancel_event* and timeout support."""

    if cancel_event.is_set():
        return ProcessOutcome(None, "", "", cancelled=True)

    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "shell": False,
        "cwd": os.fspath(cwd),
    }
    if env is not None:
        popen_kwargs["env"] = env
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = int(creationflags) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc: subprocess.Popen[str] = subprocess.Popen(list(command), **popen_kwargs)  # type: ignore[arg-type]
    deadline = (monotonic() + float(timeout_seconds)) if timeout_seconds is not None else None
    interval = max(0.02, float(poll_interval_s))

    while True:
        if cancel_event.is_set():
            stdout, stderr = terminate_process_tree(proc)
            return ProcessOutcome(proc.returncode, stdout, stderr, cancelled=True)

        slice_timeout = interval
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0.0:
                stdout, stderr = terminate_process_tree(proc)
                return ProcessOutcome(proc.returncode, stdout, stderr, timed_out=True)
            slice_timeout = min(interval, max(0.01, remaining))

        try:
            stdout, stderr = proc.communicate(timeout=slice_timeout)
            return ProcessOutcome(proc.returncode, stdout or "", stderr or "")
        except subprocess.TimeoutExpired:
            continue


__all__ = [
    "ProcessOutcome",
    "run_cancellable_process",
    "terminate_process_tree",
]
