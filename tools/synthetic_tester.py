"""Offline, archive-based synthetic external tester harness for V2.

The harness deliberately drives the release launcher and the existing Qt
widgets/actions.  It is acceptance evidence for repeatable product workflows,
not a replacement for human usability, Hammer, or in-game testing.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import random
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Iterator, Sequence

from .prepare_release import prepare_archive
from core.release_info import load_release_info, source_commit


REPORT_FORMAT = "terrain-generator-v2-synthetic-tester-report"
REPORT_VERSION = 2
HARNESS_VERSION = "PHA-C8L"
DISCLAIMER = (
    "This is an automated synthetic tester result and does not replace human "
    "usability, Hammer, or in-game testing. Human review is required "
    "before release promotion."
)


class SyntheticTestStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_TESTED = "NOT_TESTED"
    ENVIRONMENT_ISSUE = "ENVIRONMENT_ISSUE"
    EXPECTED_LIMITATION = "EXPECTED_LIMITATION"
    HARNESS_ERROR = "HARNESS_ERROR"


class SyntheticIssueClassification(str, Enum):
    PRODUCT_DEFECT = "PRODUCT_DEFECT"
    ENVIRONMENT_ISSUE = "ENVIRONMENT_ISSUE"
    EXPECTED_LIMITATION = "EXPECTED_LIMITATION"
    OPTIONAL_TOOL_UNAVAILABLE = "OPTIONAL_TOOL_UNAVAILABLE"
    HARNESS_FAILURE = "HARNESS_FAILURE"
    NOT_REPRODUCED = "NOT_REPRODUCED"


@dataclass(frozen=True)
class SyntheticTesterScenario:
    scenario_id: str
    tester_persona: str
    description: str
    required: bool


@dataclass(frozen=True)
class SyntheticTesterStepResult:
    step_id: str
    status: SyntheticTestStatus
    duration_seconds: float
    message: str
    evidence_paths: tuple[Path, ...] = ()
    classification: SyntheticIssueClassification | None = None


@dataclass(frozen=True)
class SyntheticTesterScenarioResult:
    scenario: SyntheticTesterScenario
    steps: tuple[SyntheticTesterStepResult, ...]
    overall_status: SyntheticTestStatus


@dataclass(frozen=True)
class SyntheticRepairResult:
    """One executable repair-path observation for the synthetic environment."""

    path_id: str
    status: SyntheticTestStatus
    classification: SyntheticIssueClassification | None
    environment_identity_before: str
    environment_identity_after: str
    environment_retained: bool
    requirements_path: str
    final_health: str
    launch_available: bool
    message: str
    evidence_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SyntheticLifecycleObservation:
    """Bounded before/after Qt lifecycle evidence for one workflow phase."""

    phase: str
    before: dict[str, object]
    after: dict[str, object]
    qt_messages: tuple[str, ...] = ()
    no_active_workers: bool = True
    no_stale_busy_state: bool = True
    duplicate_signal_invocations: int = 0
    duplicate_artifact_rows: int = 0
    unexpected_history_entries: int = 0
    rss_before_kb: int | None = None
    rss_after_kb: int | None = None
    classification: SyntheticIssueClassification | None = None


@dataclass(frozen=True)
class SyntheticFailureResult:
    """One controlled failure matrix row."""

    failure_id: str
    boundary: str
    status: SyntheticTestStatus
    classification: SyntheticIssueClassification | None
    message: str
    state_preserved: bool
    artifact_preserved: bool
    worker_clean: bool
    busy_cleared: bool
    injection_restored: bool
    evidence_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SyntheticRandomCaseResult:
    """Portable evidence for one deterministic public-control random case."""

    case_index: int
    root_seed: int
    settings: dict[str, object]
    terrain_digest: str | None
    analysis_digest: str | None
    minimap_digest: str | None
    serialized_project_digest: str | None
    vmf_digest: str | None
    duration_seconds: float
    classification: SyntheticIssueClassification | None
    status: SyntheticTestStatus
    reproduction: str
    evidence_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SyntheticRealVBSPResult:
    """Result of the optional real compiler scenario."""

    requested: bool
    status: SyntheticTestStatus
    classification: SyntheticIssueClassification | None
    compiler_mode: str | None
    compiler_path: str | None
    duration_seconds: float | None
    bsp_path: Path | None
    message: str
    evidence_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SyntheticArtifact:
    artifact_type: str
    relative_path: str
    size_bytes: int
    sha256: str
    scenario_id: str
    current_state: str
    verified: bool


@dataclass(frozen=True)
class SyntheticTesterRunResult:
    release_version: str
    source_commit: str | None
    scenarios: tuple[SyntheticTesterScenarioResult, ...]
    started_at: str
    completed_at: str
    artifacts: tuple[SyntheticArtifact, ...] = ()
    recommendation: str = "HARNESS_INCONCLUSIVE"
    release_mode: str = "archive"
    random_seed: int | None = None
    harness_version: str = HARNESS_VERSION
    command_options: tuple[str, ...] = ()
    repeat_count: int = 0
    random_case_count: int = 0
    repair_results: tuple[SyntheticRepairResult, ...] = ()
    failure_matrix: tuple[SyntheticFailureResult, ...] = ()
    lifecycle_observations: tuple[SyntheticLifecycleObservation, ...] = ()
    randomized_cases: tuple[SyntheticRandomCaseResult, ...] = ()
    real_vbsp: SyntheticRealVBSPResult | None = None
    issue_classifications: tuple[SyntheticIssueClassification, ...] = ()
    rss_observations: tuple[dict[str, object], ...] = ()
    isolation: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SyntheticTesterConfig:
    release_root: Path
    run_root: Path
    scenario: str = "full"
    repeat: int = 10
    with_real_vbsp: bool = False
    random_cases: int = 0
    random_seed: int | None = None
    command_options: tuple[str, ...] = ()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return "external/" + path.name


def _artifact(root: Path, path: Path, scenario_id: str, artifact_type: str, *, current: str = "current") -> SyntheticArtifact:
    return SyntheticArtifact(artifact_type, _relative(root, path), path.stat().st_size, _sha256(path), scenario_id, current, True)


@contextmanager
def _isolated_environment(root: Path) -> Iterator[None]:
    """Isolate all launcher/application user state under one external run."""

    paths = {
        "HOME": root / "home",
        "TMPDIR": root / "tmp",
        "XDG_CONFIG_HOME": root / "xdg" / "config",
        "XDG_CACHE_HOME": root / "xdg" / "cache",
        "XDG_DATA_HOME": root / "xdg" / "data",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    previous = {key: os.environ.get(key) for key in paths}
    os.environ.update({key: str(path) for key, path in paths.items()})
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _step(
    step_id: str,
    action: Callable[[], tuple[str, tuple[Path, ...]]],
    *,
    success_classification: SyntheticIssueClassification | None = None,
) -> SyntheticTesterStepResult:
    started = time.monotonic()
    try:
        message, evidence = action()
        return SyntheticTesterStepResult(
            step_id,
            SyntheticTestStatus.PASS,
            time.monotonic() - started,
            message,
            evidence,
            success_classification,
        )
    except AssertionError as error:
        return SyntheticTesterStepResult(step_id, SyntheticTestStatus.FAIL, time.monotonic() - started, str(error), classification=SyntheticIssueClassification.PRODUCT_DEFECT)
    except (OSError, RuntimeError, ValueError) as error:
        return SyntheticTesterStepResult(step_id, SyntheticTestStatus.HARNESS_ERROR, time.monotonic() - started, str(error), classification=SyntheticIssueClassification.HARNESS_FAILURE)


def _overall(steps: Sequence[SyntheticTesterStepResult]) -> SyntheticTestStatus:
    statuses = {step.status for step in steps}
    if SyntheticTestStatus.HARNESS_ERROR in statuses:
        return SyntheticTestStatus.HARNESS_ERROR
    if SyntheticTestStatus.FAIL in statuses:
        return SyntheticTestStatus.FAIL
    if SyntheticTestStatus.ENVIRONMENT_ISSUE in statuses:
        return SyntheticTestStatus.ENVIRONMENT_ISSUE
    if all(status is SyntheticTestStatus.NOT_TESTED for status in statuses):
        return SyntheticTestStatus.NOT_TESTED
    return SyntheticTestStatus.PASS


@contextmanager
def _dialog_answers(*, open_paths: Sequence[Path] = (), save_paths: Sequence[Path] = (), directories: Sequence[Path] = ()) -> Iterator[None]:
    """Use the product's normal dialog entry points with deterministic answers."""

    from PySide6.QtWidgets import QFileDialog, QMessageBox

    open_values, save_values, directory_values = iter(open_paths), iter(save_paths), iter(directories)
    old_open, old_save, old_directory, old_question, old_warning = (
        QFileDialog.getOpenFileName,
        QFileDialog.getSaveFileName,
        QFileDialog.getExistingDirectory,
        QMessageBox.question,
        QMessageBox.warning,
    )
    QFileDialog.getOpenFileName = staticmethod(lambda *args, **kwargs: (str(next(open_values, Path())), ""))
    QFileDialog.getSaveFileName = staticmethod(lambda *args, **kwargs: (str(next(save_values, Path())), ""))
    QFileDialog.getExistingDirectory = staticmethod(lambda *args, **kwargs: str(next(directory_values, Path())))
    QMessageBox.question = staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    QMessageBox.warning = staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    try:
        yield
    finally:
        QFileDialog.getOpenFileName, QFileDialog.getSaveFileName = old_open, old_save
        QFileDialog.getExistingDirectory, QMessageBox.question, QMessageBox.warning = old_directory, old_question, old_warning


@contextmanager
def _quiet_dialogs() -> Iterator[list[tuple[str, str]]]:
    from PySide6.QtWidgets import QMessageBox

    messages: list[tuple[str, str]] = []
    old_critical = QMessageBox.critical
    QMessageBox.critical = staticmethod(lambda _parent, title, message: messages.append((title, message)))
    try:
        yield messages
    finally:
        QMessageBox.critical = old_critical


def _action(window: Any, text: str) -> Any:
    from PySide6.QtGui import QAction

    for candidate in window.findChildren(QAction):
        if candidate.text() == text:
            return candidate
    raise RuntimeError(f"public action was not found: {text}")


def _wait_until(app: Any, predicate: Callable[[], bool], label: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    if not predicate():
        raise AssertionError(f"timed out waiting for {label}")


def _screenshot(widget: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not widget.grab().save(str(path), "PNG"):
        raise RuntimeError(f"could not save screenshot: {path.name}")
    return path


def _stable_state_digest(state: Any) -> str:
    from core import serialize_project

    return hashlib.sha256(serialize_project(state).encode("utf-8")).hexdigest()


def _controlled_compiler(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\nfrom pathlib import Path\nimport sys\nPath(sys.argv[-1]).with_suffix('.bsp').write_bytes(b'BSP synthetic')\n",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o755)


def _failing_compiler(path: Path, *, message: str = "synthetic compiler failure") -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"print({message!r}, file=sys.stderr)\n"
        "raise SystemExit(17)\n",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o755)


def _timeout_compiler(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import time\n"
        "time.sleep(30.0)\n",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o755)


@contextmanager
def _temporary_patch(module: Any, name: str, replacement: Any) -> Iterator[None]:
    """Replace one existing callable boundary and always restore it."""

    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def _rss_kb() -> int | None:
    """Read process RSS without adding a runtime dependency."""

    status_path = Path("/proc/self/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                fields = line.split()
                return int(fields[1]) if len(fields) >= 2 else None
    except (OSError, ValueError):
        return None
    return None


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_json(value: Any) -> str:
    """Hash JSON-compatible values with stable ordering and no paths."""

    def normalize(item: Any) -> Any:
        if isinstance(item, Enum):
            return item.value
        if isinstance(item, Path):
            return item.as_posix()
        if isinstance(item, dict):
            return {str(key): normalize(value) for key, value in sorted(item.items(), key=lambda pair: str(pair[0]))}
        if isinstance(item, (tuple, list)):
            return [normalize(value) for value in item]
        if hasattr(item, "tolist"):
            return normalize(item.tolist())
        if hasattr(item, "__dataclass_fields__"):
            return normalize(asdict(item))
        if isinstance(item, float):
            return item if item == item and abs(item) != float("inf") else str(item)
        return item

    rendered = json.dumps(normalize(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _digest_bytes(rendered.encode("utf-8"))


def _terrain_digest(terrain: Any) -> str:
    values = terrain.heightfield.values
    return _digest_bytes(values.tobytes(order="C") + _digest_json(terrain.metadata).encode("ascii"))


def _minimap_digest(minimap: Any) -> str:
    return _digest_bytes(minimap.image.tobytes(order="C"))


def _history_length(controller: Any) -> int:
    history = getattr(controller, "_history", None)
    undo_stack = getattr(history, "_undo_stack", ())
    return len(undo_stack)


def _lifecycle_snapshot(window: Any) -> dict[str, object]:
    """Collect diagnostics only; this does not drive or mutate product state."""

    panel = window.imported_geometry_panel
    # QThread is imported lazily so this helper remains harmless in report-only tests.
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QWidget
    all_threads = tuple(window.findChildren(QThread))
    return {
        "generation_worker_active": window._generation_worker is not None,
        "generation_thread_running": bool(window._generation_thread and window._generation_thread.isRunning()),
        "export_worker_active": window._export_presenter.export_worker is not None,
        "export_thread_running": bool(window._export_presenter.export_thread and window._export_presenter.export_thread.isRunning()),
        "vmf_io_worker_active": window._vmf_presenter.io_running,
        "vmf_io_thread_running": bool(window._vmf_presenter.io_thread and window._vmf_presenter.io_thread.isRunning()),
        "compile_worker_active": window._compile_worker is not None,
        "compile_thread_running": bool(window._compile_thread and window._compile_thread.isRunning()),
        "imported_analysis_worker_active": panel._analysis_worker is not None,
        "imported_analysis_thread_running": bool(panel._analysis_thread and panel._analysis_thread.isRunning()),
        "active_qthreads": sum(1 for thread in all_threads if thread.isRunning()),
        "busy_flags": {
            "generation": bool(window._generation_running),
            "export": bool(window._export_presenter.export_running),
            "vmf_io": bool(window._vmf_presenter.io_running),
            "compile": bool(window.session.compile_state.running),
            "imported_analysis": bool(panel.analysis_running),
        },
        "visible_modal_dialogs": sum(
            1
            for widget in window.findChildren(QWidget)
            if widget.isVisible() and widget.isModal()
        ),
        "artifact_row_count": sum(
            1
            for value in (
                window.session.artifacts.project_path,
                window.session.artifacts.minimap_path,
                window.session.artifacts.terrain_vmf_path,
                window.session.artifacts.compile_input_vmf_path,
                window.session.artifacts.bsp_path,
            )
            if value is not None
        ),
        "history_length": _history_length(window.controller),
    }


def _no_active_workers(snapshot: dict[str, object]) -> bool:
    return not any(
        bool(snapshot.get(key))
        for key in (
            "generation_worker_active",
            "generation_thread_running",
            "export_worker_active",
            "export_thread_running",
            "vmf_io_worker_active",
            "vmf_io_thread_running",
            "compile_worker_active",
            "compile_thread_running",
            "imported_analysis_worker_active",
            "imported_analysis_thread_running",
            "active_qthreads",
        )
    )


def _record_lifecycle(
    phase: str,
    before: dict[str, object],
    after: dict[str, object],
    messages: Sequence[str],
    *,
    expected_history_delta: int | None = None,
    expected_artifact_delta: int = 0,
    signal_invocations: int = 0,
) -> SyntheticLifecycleObservation:
    history_delta = int(after["history_length"]) - int(before["history_length"])
    unexpected_history = 0 if expected_history_delta is None else max(0, history_delta - expected_history_delta)
    stale_busy = any(bool(value) for value in dict(after["busy_flags"]).values())
    duplicate_artifacts = max(
        0,
        int(after["artifact_row_count"])
        - int(before["artifact_row_count"])
        - expected_artifact_delta,
    )
    return SyntheticLifecycleObservation(
        phase=phase,
        before=before,
        after=after,
        qt_messages=tuple(messages),
        no_active_workers=_no_active_workers(after),
        no_stale_busy_state=not stale_busy,
        duplicate_signal_invocations=max(0, signal_invocations - 1),
        duplicate_artifact_rows=duplicate_artifacts,
        unexpected_history_entries=unexpected_history,
        rss_before_kb=before.get("rss_kb") if isinstance(before.get("rss_kb"), int) else None,
        rss_after_kb=after.get("rss_kb") if isinstance(after.get("rss_kb"), int) else None,
        classification=(
            SyntheticIssueClassification.HARNESS_FAILURE
            if (
                messages
                or not _no_active_workers(after)
                or stale_busy
                or int(after["visible_modal_dialogs"]) > 0
                or unexpected_history
                or duplicate_artifacts
                or signal_invocations > 1
            )
            else None
        ),
    )


def random_case_configurations(count: int, seed: int) -> tuple[dict[str, object], ...]:
    """Return a deterministic, conservative sequence of public UI values."""

    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
        raise ValueError("random case count must be between 1 and 100")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("random seed must be an integer")
    rng = random.Random(seed)
    styles = ("FLAT", "CANYON", "HILLS")
    walls = ("GENTLE", "CLIFF")
    variations = ("SMOOTH", "ROUGH")
    cases: list[dict[str, object]] = []
    for index in range(count):
        cases.append(
            {
                "case_index": index + 1,
                "style": rng.choice(styles),
                "seed": rng.randint(-2_000_000, 2_000_000),
                "map_width_hu": rng.choice((1024.0, 1280.0, 1536.0)),
                "map_height_hu": rng.choice((768.0, 960.0, 1024.0)),
                "terrain_height_hu": rng.choice((32.0, 64.0, 128.0, 192.0)),
                "wall_shape": rng.choice(walls),
                "variation": rng.choice(variations),
                "route_width_hu": rng.choice((96.0, 128.0, 160.0)),
                "slope_threshold_degrees": rng.choice((30.0, 45.0, 60.0)),
                "minimap_width_px": rng.choice((128, 160, 192)),
                "minimap_height_px": rng.choice((96, 128, 160)),
            }
        )
    return tuple(cases)


_REPAIR_FAKE_INTERPRETER = r'''#!/bin/sh
set -eu

state_file="${FAKE_STATE_FILE:?FAKE_STATE_FILE is required}"
event_log="${FAKE_EVENT_LOG:?FAKE_EVENT_LOG is required}"

state_value() {
    key="$1"
    sed -n "s/^${key}=//p" "$state_file" | head -n 1
}

state_has() {
    needle="$1"
    values=",$(state_value "$2"),"
    case "$values" in
        *,"$needle",*) return 0 ;;
        *) return 1 ;;
    esac
}

emit_import() {
    label="$1"
    import_name="$2"
    package_name="$3"
    status="ok"
    detail=""
    if state_has "$label" broken; then
        status="broken"
        detail="controlled broken import for $import_name"
    elif state_has "$label" missing; then
        status="missing"
        detail="No module named '$import_name'"
    fi
    version=""
    if [ "$status" = "ok" ] && [ "$package_name" != "project module" ]; then
        version="synthetic"
    fi
    printf 'import\t%s\t%s\t%s\t%s\t%s\n' "$label" "$import_name" "$package_name" "$status" "$version"
    if [ -n "$detail" ]; then
        printf 'detail\t%s\t%s\n' "$label" "$detail"
    fi
}

if [ "${1:-}" = "--version" ]; then
    printf 'Python %s\n' "$(state_value version)"
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "tools.v2_environment" ]; then
    printf 'interpreter\t%s\n' "$0"
    printf 'python_version\t%s\n' "$(state_value version)"
    printf 'python_compatible\tyes\n'
    printf 'minimum_python\t3.11\n'
    emit_import PySide6 PySide6 PySide6
    emit_import PIL PIL Pillow
    emit_import numpy numpy numpy
    emit_import srctools srctools srctools
    emit_import ui ui 'project module'
    if [ "$(state_value health)" = "healthy" ]; then
        printf 'healthy\tyes\n'
    else
        printf 'healthy\tno\n'
    fi
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
    {
        printf 'pip'
        for argument in "$@"; do printf ' <%s>' "$argument"; done
        printf '\n'
    } >> "$event_log"
    if [ "$(state_value installer)" = "fail" ]; then
        printf 'controlled offline installer failure\n' >&2
        exit 42
    fi
    after_install="$(state_value after_install)"
    if [ -n "$after_install" ]; then
        sed -i "s/^health=.*/health=$after_install/" "$state_file"
    else
        sed -i 's/^health=.*/health=healthy/' "$state_file"
        sed -i 's/^missing=.*/missing=/' "$state_file"
        sed -i 's/^broken=.*/broken=/' "$state_file"
    fi
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "ui" ]; then
    {
        printf 'run'
        for argument in "$@"; do printf ' <%s>' "$argument"; done
        printf '\n'
    } >> "$event_log"
    exit 0
fi

if [ "${1:-}" = "-m" ] && [ "${2:-}" = "venv" ]; then
    target="$3"
    mkdir -p "$target/bin"
    cp "$0" "$target/bin/python"
    cp "$0" "$target/bin/pip"
    chmod +x "$target/bin/python" "$target/bin/pip"
    exit 0
fi

printf 'unexpected repair fake interpreter invocation' >&2
exit 97
'''


def _environment_identity(path: Path) -> str:
    try:
        stat_result = path.stat()
    except OSError:
        return "missing"
    return f"{path.resolve()}:{stat_result.st_dev}:{stat_result.st_ino}"


def _write_repair_fixture(root: Path, *, installer: str = "ok") -> tuple[Path, Path, Path]:
    """Create a controlled interpreter fixture, never a real Python environment."""

    fake_bin = root / "fake-tools"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_python = fake_bin / "python3"
    fake_python.write_text(_REPAIR_FAKE_INTERPRETER, encoding="utf-8", newline="\n")
    fake_python.chmod(0o755)
    state = root / "repair-state.txt"
    state.write_text(
        "\n".join(
            (
                "version=3.14.7",
                "health=broken",
                "missing=PySide6,PIL",
                "broken=numpy",
                f"installer={installer}",
                "after_install=",
            )
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    events = root / "repair-events.log"
    venv = root / "venv"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    for name in ("python", "pip"):
        target = venv_bin / name
        shutil.copy2(fake_python, target)
        target.chmod(0o755)
    (venv / "environment-sentinel.txt").write_text("retained", encoding="utf-8")
    return state, events, venv


def _run_repair_command(root: Path, command: str, state: Path, events: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.update(
        {
            "FAKE_STATE_FILE": str(state),
            "FAKE_EVENT_LOG": str(events),
            "PATH": f"{root / 'fake-tools'}{os.pathsep}{environment.get('PATH', '')}",
            "NO_COLOR": "1",
        }
    )
    return subprocess.run(
        ["bash", str(root / "terrain.sh"), command],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_repair_persona(config: SyntheticTesterConfig) -> tuple[SyntheticTesterScenarioResult, tuple[SyntheticRepairResult, ...], tuple[SyntheticArtifact, ...]]:
    """Exercise public Doctor/repair/launch commands with controlled boundaries."""

    root = config.run_root / "repair"
    root.mkdir(parents=True, exist_ok=True)
    # A separate copy keeps the primary extracted release pristine while still
    # exercising the exact archive launcher and its project-local environment.
    release_copy = root / "release"
    shutil.copytree(config.release_root, release_copy)
    steps: list[SyntheticTesterStepResult] = []
    repairs: list[SyntheticRepairResult] = []
    artifacts: list[SyntheticArtifact] = []

    for path_id, installer in (("successful-repair", "ok"), ("failed-repair", "fail")):
        case_root = root / path_id
        shutil.copytree(release_copy, case_root)
        state, events, venv = _write_repair_fixture(case_root, installer=installer)
        identity_before = _environment_identity(venv)
        sentinel = venv / "environment-sentinel.txt"
        initial_doctor = _run_repair_command(case_root, "--doctor", state, events)
        launch_before = _run_repair_command(case_root, "--gui", state, events)
        repair = _run_repair_command(case_root, "--repair-v2", state, events)
        final_doctor = _run_repair_command(case_root, "--doctor", state, events)
        launch_after = _run_repair_command(case_root, "--gui", state, events)
        identity_after = _environment_identity(venv)
        event_text = events.read_text(encoding="utf-8") if events.exists() else ""
        log_path = root / f"{path_id}.log"
        log_path.write_text(
            "\n".join(
                (
                    "initial doctor:", initial_doctor.stdout + initial_doctor.stderr,
                    "launch before repair:", launch_before.stdout + launch_before.stderr,
                    "repair:", repair.stdout + repair.stderr,
                    "final doctor:", final_doctor.stdout + final_doctor.stderr,
                    "launch after repair:", launch_after.stdout + launch_after.stderr,
                    "events:", event_text,
                )
            ),
            encoding="utf-8",
            newline="\n",
        )
        requirements_path = (case_root / "config" / "requirements.txt").as_posix()
        expected_missing = "PySide6: MISSING" in initial_doctor.stdout and "PIL: MISSING" in initial_doctor.stdout
        expected_broken = "numpy: BROKEN" in initial_doctor.stdout
        launch_blocked = launch_before.returncode == 1 and "V2 launch blocked" in launch_before.stdout
        retained = identity_before == identity_after and sentinel.is_file()
        if installer == "ok":
            passed = (
                initial_doctor.returncode == 1
                and expected_missing
                and expected_broken
                and launch_blocked
                and repair.returncode == 0
                and final_doctor.returncode == 0
                and "Environment is healthy" in final_doctor.stdout
                and launch_after.returncode == 0
                and retained
                and f"<-r> <{requirements_path}>" in event_text
            )
            status = SyntheticTestStatus.PASS if passed else SyntheticTestStatus.FAIL
            classification = None if passed else SyntheticIssueClassification.HARNESS_FAILURE
            message = "in-place repair reused the environment and restored a healthy launch" if passed else "successful repair contract was not established"
            steps.extend(
                [
                    _step_result("repair_detect_incomplete", path_id, passed, "Doctor listed missing and broken imports."),
                    _step_result("repair_success", path_id, passed, message),
                ]
            )
            repairs.append(
                SyntheticRepairResult(
                    path_id=path_id,
                    status=status,
                    classification=classification,
                    environment_identity_before=identity_before,
                    environment_identity_after=identity_after,
                    environment_retained=retained,
                    requirements_path=_relative(config.run_root, case_root / "config" / "requirements.txt"),
                    final_health="healthy" if final_doctor.returncode == 0 else "unhealthy",
                    launch_available=launch_after.returncode == 0,
                    message=message,
                    evidence_paths=(log_path,),
                )
            )
        else:
            expected_failure = (
                initial_doctor.returncode == 1
                and repair.returncode != 0
                and "V2 dependency installation failed" in repair.stdout
                and final_doctor.returncode == 1
                and "Environment requires repair" in final_doctor.stdout
                and launch_after.returncode == 1
                and retained
                and "run <-m> <ui>" not in event_text
            )
            status = SyntheticTestStatus.ENVIRONMENT_ISSUE if expected_failure else SyntheticTestStatus.HARNESS_ERROR
            classification = SyntheticIssueClassification.ENVIRONMENT_ISSUE if expected_failure else SyntheticIssueClassification.HARNESS_FAILURE
            message = "installer failure retained the environment and left V2 unhealthy" if expected_failure else "installer failure contract was not established"
            steps.append(_step_result("repair_failure_retained", path_id, expected_failure, message))
            repairs.append(
                SyntheticRepairResult(
                    path_id=path_id,
                    status=status,
                    classification=classification,
                    environment_identity_before=identity_before,
                    environment_identity_after=identity_after,
                    environment_retained=retained,
                    requirements_path=_relative(config.run_root, case_root / "config" / "requirements.txt"),
                    final_health="unhealthy" if final_doctor.returncode != 0 else "healthy",
                    launch_available=launch_after.returncode == 0,
                    message=message,
                    evidence_paths=(log_path,),
                )
            )
        artifacts.append(_artifact(config.run_root, log_path, "environment-repair", "repair_log"))

    scenario = SyntheticTesterScenario(
        "environment-repair",
        "Incomplete environment and repair tester",
        "Public Doctor, in-place repair, final health check, and post-repair launch",
        True,
    )
    overall = SyntheticTestStatus.PASS if all(step.status is SyntheticTestStatus.PASS for step in steps) else SyntheticTestStatus.HARNESS_ERROR
    return SyntheticTesterScenarioResult(scenario, tuple(steps), overall), tuple(repairs), tuple(artifacts)


def _step_result(step_id: str, path_id: str, passed: bool, message: str) -> SyntheticTesterStepResult:
    return SyntheticTesterStepResult(
        f"{path_id}:{step_id}",
        SyntheticTestStatus.PASS if passed else SyntheticTestStatus.FAIL,
        0.0,
        message,
        classification=None if passed else SyntheticIssueClassification.HARNESS_FAILURE,
    )


def _run_gui_workflow(
    config: SyntheticTesterConfig,
    example: Path,
    scenario_id: str,
    *,
    repeats: int,
) -> tuple[list[SyntheticTesterStepResult], list[SyntheticArtifact], list[SyntheticLifecycleObservation]]:
    """Drive the public Qt workflow and record bounded worker lifecycle evidence."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt, qInstallMessageHandler
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from core import TerrainStyle, TerrainVariation, WallShape, load_project
    from core.imported_map import (
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
        ImportedSolidGeometryAnalysisConfig,
        build_imported_map_geometry_findings,
    )
    from source.vmf_import import analyze_imported_map_geometry, read_imported_map_file
    from ui import ProjectController, new_project_state
    from ui.main_window import MainWindow

    artifact_root = config.run_root / "artifacts" / scenario_id
    artifact_root.mkdir(parents=True, exist_ok=True)
    screenshots = config.run_root / "screenshots" / scenario_id
    project_path = artifact_root / "saved-project.tgv2.json"
    minimap_path = artifact_root / "minimap.png"
    vmf_path = artifact_root / "terrain.vmf"
    compiler_path = artifact_root / "controlled-vbsp"
    game_path = artifact_root / "game"
    game_path.mkdir(parents=True, exist_ok=True)
    (game_path / "gameinfo.txt").write_text("gameinfo\n", encoding="utf-8", newline="\n")
    _controlled_compiler(compiler_path)
    version_log = config.run_root / "logs" / f"{scenario_id}-version.log"
    version_log.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(
        ["bash", str(config.release_root / "terrain.sh"), "--version"],
        cwd=config.release_root,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    version_log.write_text(version.stdout + version.stderr, encoding="utf-8", newline="\n")
    if version.returncode != 0 or config.release_root.name not in str(config.release_root):
        raise RuntimeError("archive version command did not complete")

    app = QApplication.instance() or QApplication([])
    window = MainWindow(ProjectController(new_project_state()))
    window.show()
    app.processEvents()
    steps: list[SyntheticTesterStepResult] = []
    artifacts: list[SyntheticArtifact] = []
    lifecycle: list[SyntheticLifecycleObservation] = []
    dialog_messages: list[tuple[str, str]] = []
    qt_messages: list[str] = []
    old_critical = QMessageBox.critical
    old_qt_handler = qInstallMessageHandler(
        lambda mode, context, message: qt_messages.append(f"{mode}: {message}")
    )
    QMessageBox.critical = staticmethod(
        lambda _parent, title, message: dialog_messages.append((title, message))
    )

    def snapshot() -> dict[str, object]:
        window._rush_bridge.wait_for_rush_timing()
        value = _lifecycle_snapshot(window)
        value["rss_kb"] = _rss_kb()
        return value

    def relevant_messages(start: int) -> tuple[str, ...]:
        return tuple(
            item
            for item in qt_messages[start:]
            if any(token in item.casefold() for token in ("qthread", "thread", "destroyed", "lifecycle"))
        )

    def generate_public(label: str, screenshot_name: str | None = None) -> tuple[str, tuple[Path, ...]]:
        before = snapshot()
        message_start = len(qt_messages)
        old_terrain = window.controller.terrain_result
        signal_count: list[int] = []
        QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
        worker = window._generation_worker
        if worker is None:
            raise AssertionError(f"{label}: public Generate Terrain did not start a worker")
        worker.finished.connect(lambda: signal_count.append(1))
        _wait_until(
            app,
            lambda: not window._generation_running and window._generation_worker is None,
            f"{label} generation cleanup",
        )
        if window.controller.terrain_result is old_terrain or window.controller.terrain_result is None:
            raise AssertionError(f"{label}: public generation did not commit a new terrain snapshot")
        after = snapshot()
        lifecycle.append(
            _record_lifecycle(
                f"{label}:generation",
                before,
                after,
                relevant_messages(message_start),
                expected_history_delta=1,
                signal_invocations=len(signal_count),
            )
        )
        evidence = (( _screenshot(window, screenshots / screenshot_name),) if screenshot_name else ())
        return f"{label} generated through the public asynchronous control", evidence

    def save_public(path: Path, *, as_new: bool = False) -> tuple[str, tuple[Path, ...]]:
        if as_new:
            with _dialog_answers(save_paths=(path,)):
                _action(window, "Save As…").trigger()
        else:
            _action(window, "Save").trigger()
        app.processEvents()
        if not path.is_file():
            raise AssertionError(f"public Save did not create {path.name}")
        return "project saved through the public action", (path,)

    def export_public(kind: str, path: Path) -> tuple[str, tuple[Path, ...]]:
        action_name = "Export Minimap…" if kind == "minimap" else "Export Terrain VMF…"
        with _dialog_answers(save_paths=(path,)):
            _action(window, action_name).trigger()
        _wait_until(
            app,
            lambda: not window._export_presenter.export_running,
            f"{kind} export worker cleanup",
        )
        if not path.is_file():
            raise AssertionError(f"public {kind} export did not create {path.name}")
        return f"public {kind} export completed", (path,)

    def compile_public(path: Path, *, expected_success: bool = True) -> tuple[str, tuple[Path, ...]]:
        raw_before = path.read_bytes()
        before = snapshot()
        message_start = len(qt_messages)
        signal_count: list[int] = []
        with _dialog_answers(open_paths=(compiler_path,), directories=(game_path,)):
            _action(window, "Compile Terrain VMF…").trigger()
        worker = window._compile_worker
        if worker is None:
            raise AssertionError("public Compile Terrain VMF did not start a worker")
        worker.finished.connect(lambda: signal_count.append(1))
        _wait_until(
            app,
            lambda: not window.session.compile_state.running and window._compile_worker is None,
            "compile worker cleanup",
        )
        result = window.session.artifacts.compile_result
        if result is None:
            raise AssertionError("compile worker did not return a structured result")
        wrapper = window.session.artifacts.compile_input_vmf_path
        if path.read_bytes() != raw_before:
            raise AssertionError("compile modified the raw VMF")
        if expected_success:
            if not result.success or result.output_bsp_path is None or not result.output_bsp_path.is_file():
                raise AssertionError("controlled compile did not register a non-empty BSP")
            if wrapper is None or not wrapper.is_file():
                raise AssertionError("compile wrapper was not retained")
            evidence = (result.output_bsp_path, wrapper)
            message = "controlled compiler completed through the public asynchronous Compile action"
            expected_artifacts = 2
        else:
            if result.success or window.session.artifacts.bsp_path is not None:
                raise AssertionError("failed compiler was reported as a successful BSP")
            evidence = (wrapper,) if wrapper is not None and wrapper.is_file() else ()
            message = "controlled compiler failure returned a structured non-success result"
            expected_artifacts = 1
        after = snapshot()
        lifecycle.append(
            _record_lifecycle(
                "compile",
                before,
                after,
                relevant_messages(message_start),
                expected_artifact_delta=expected_artifacts,
                signal_invocations=len(signal_count),
            )
        )
        return message, evidence

    def imported_public(path: Path, screenshot_name: str | None = None) -> tuple[str, tuple[Path, ...]]:
        imported = read_imported_map_file(path)
        if imported.scene is None:
            raise AssertionError("exported VMF did not re-import")
        findings = build_imported_map_geometry_findings(
            analyze_imported_map_geometry(
                imported.scene,
                config=ImportedSolidGeometryAnalysisConfig(1e-9, 1e-8, 1e-8, 1e-8, 1e-8),
            )
        )
        if findings.error_count:
            raise AssertionError("unexpected imported base-brush geometry error")
        if IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED not in {
            item.code for item in findings.map_findings
        }:
            raise AssertionError("expected displacement coverage warning missing")
        panel = window.imported_geometry_panel
        panel.set_vmf_path(path)
        for edit in panel.tolerance_edits.values():
            edit.setText("0.00000001")
        before = snapshot()
        message_start = len(qt_messages)
        signal_count: list[int] = []
        panel.analysis_finished.connect(lambda: signal_count.append(1))
        if not panel.analyze_selected_file():
            raise AssertionError("GUI imported findings panel refused exported VMF")
        _wait_until(app, lambda: not panel.analysis_running and panel._analysis_thread is None, "imported analysis cleanup")
        if panel.state is None or panel.state.findings.error_count:
            raise AssertionError("GUI imported findings did not preserve successful QA")
        after = snapshot()
        lifecycle.append(
            _record_lifecycle(
                "imported-analysis",
                before,
                after,
                relevant_messages(message_start),
                signal_invocations=len(signal_count),
            )
        )
        evidence = (( _screenshot(panel, screenshots / screenshot_name),) if screenshot_name else ())
        return "headless and asynchronous GUI imported QA reported expected coverage limitation", evidence

    try:
        steps.append(_step("version", lambda: ("archive version command completed", (version_log,))))
        steps.append(_step("empty_application", lambda: ("empty V2 window shown", (_screenshot(window, screenshots / "empty.png"),))))
        with _dialog_answers(open_paths=(example,)):
            _action(window, "Open…").trigger()
        loaded_example = load_project(example)
        if window.controller.state.map_name != loaded_example.map_name:
            raise AssertionError("public Open action did not load the selected example")
        if _stable_state_digest(window.controller.state) != _stable_state_digest(loaded_example):
            raise AssertionError("public Open action did not restore the exact committed example state")
        settings = window.terrain_workflow_panel.settings_panel
        if (
            settings.seed_spin.value() != loaded_example.seed
            or settings.map_width_spin.value() != loaded_example.map_width_hu
            or settings.map_height_spin.value() != loaded_example.map_height_hu
            or settings.style_combo.currentData() is not loaded_example.terrain_settings.style
            or settings.wall_combo.currentData() is not loaded_example.terrain_settings.wall_shape
            or settings.variation_combo.currentData() is not loaded_example.terrain_settings.variation
            or settings.terrain_height_spin.value() != loaded_example.terrain_settings.terrain_height_hu
            or settings.route_width_spin.value() != loaded_example.terrain_settings.default_route_width_hu
            or settings.analysis_slope_spin.value() != (loaded_example.terrain_analysis_settings.max_slope_degrees or 0.0)
            or settings.minimap_width_spin.value() != loaded_example.minimap_width_px
            or settings.minimap_height_spin.value() != loaded_example.minimap_height_px
        ):
            raise AssertionError("public Open action did not restore exact typed control values")
        steps.append(_step("restore_committed_example", lambda: ("example state and typed controls restored exactly", ())))
        steps.append(_step("open_example", lambda: ("example opened through the public action", (_screenshot(window, screenshots / "example-loaded.png"),))))

        steps.append(_step("generate_terrain", lambda: generate_public("primary", "terrain-generated.png")))
        terrain_a = window.controller.terrain_result
        digest_a = _stable_state_digest(window.controller.state)
        steps.append(_step("save_project", lambda: save_public(project_path, as_new=True)))
        steps.append(_step("export_minimap", lambda: export_public("minimap", minimap_path)))
        steps.append(_step("export_vmf", lambda: export_public("vmf", vmf_path)))
        steps.append(_step("controlled_compile", lambda: compile_public(vmf_path)))
        steps.append(
            _step(
                "imported_vmf_qa",
                lambda: imported_public(vmf_path, "imported-findings.png"),
                success_classification=SyntheticIssueClassification.EXPECTED_LIMITATION,
            )
        )

        def make_stale() -> tuple[str, tuple[Path, ...]]:
            settings = window.terrain_workflow_panel.settings_panel
            settings.seed_spin.setValue(int(settings.seed_spin.value()) + 1)
            settings.seed_spin.editingFinished.emit()
            if not window.controller.terrain_generation_pending:
                raise AssertionError("settings edit did not visibly create stale terrain draft")
            if window.controller.terrain_result is not terrain_a:
                raise AssertionError("stale draft replaced committed terrain")
            return "stale draft is editable while committed terrain remains visible", (_screenshot(window, screenshots / "stale-draft.png"),)

        steps.append(_step("observe_stale_draft", make_stale))
        steps.append(_step("regenerate_terrain", lambda: generate_public("regeneration", "regenerated.png")))
        digest_b = _stable_state_digest(window.controller.state)
        if digest_a == digest_b:
            raise AssertionError("changed intended seed did not alter committed state")
        _action(window, "Undo").trigger()
        _wait_until(app, lambda: _stable_state_digest(window.controller.state) == digest_a, "Undo A")
        steps.append(_step("undo_exact_a", lambda: ("Undo restored exact terrain A", (_screenshot(window, screenshots / "undo-a.png"),))))
        _action(window, "Redo").trigger()
        _wait_until(app, lambda: _stable_state_digest(window.controller.state) == digest_b, "Redo B")
        steps.append(_step("redo_exact_b", lambda: ("Redo restored exact terrain B", (_screenshot(window, screenshots / "redo-b.png"),))))
        steps.append(_step("save_regenerated", lambda: save_public(project_path)))
        with _dialog_answers(open_paths=(project_path,)):
            _action(window, "Open…").trigger()
        if _stable_state_digest(window.controller.state) != digest_b:
            raise AssertionError("save/open did not preserve exact committed terrain B")
        steps.append(_step("reopen_exact_b", lambda: ("save/open preserved committed state B", (project_path,))))

        for repeat_index in range(repeats):
            repeat_project = artifact_root / f"repeat-{repeat_index + 1:02d}.tgv2.json"
            repeat_minimap = artifact_root / f"repeat-{repeat_index + 1:02d}.png"
            repeat_vmf = artifact_root / f"repeat-{repeat_index + 1:02d}.vmf"
            old_digest = _stable_state_digest(window.controller.state)
            steps.append(_step(f"repeat_{repeat_index + 1:02d}_workflow", lambda index=repeat_index: generate_public(f"repeat-{index + 1:02d}")))
            if _stable_state_digest(window.controller.state) != old_digest:
                raise AssertionError("equal generation input produced a different project digest")
            steps.append(_step(f"repeat_{repeat_index + 1:02d}_save_open", lambda path=repeat_project: save_public(path, as_new=True)))
            with _dialog_answers(open_paths=(repeat_project,)):
                _action(window, "Open…").trigger()
            steps.append(_step(f"repeat_{repeat_index + 1:02d}_minimap", lambda path=repeat_minimap: export_public("minimap", path)))
            steps.append(_step(f"repeat_{repeat_index + 1:02d}_vmf", lambda path=repeat_vmf: export_public("vmf", path)))
            steps.append(_step(f"repeat_{repeat_index + 1:02d}_compile", lambda path=repeat_vmf: compile_public(path)))
            steps.append(
                _step(
                    f"repeat_{repeat_index + 1:02d}_import",
                    lambda path=repeat_vmf: imported_public(path),
                    success_classification=SyntheticIssueClassification.EXPECTED_LIMITATION,
                )
            )
        steps.append(_step("bounded_repetition", lambda: (f"{repeats} full generation/analysis/export/compile/import cycles completed", (artifact_root,))))
    finally:
        QMessageBox.critical = old_critical
        qInstallMessageHandler(old_qt_handler)
        qt_log = config.run_root / "logs" / f"{scenario_id}-qt.log"
        qt_log.write_text("\n".join(qt_messages) + "\n", encoding="utf-8", newline="\n")
        with _dialog_answers():
            window.close()
        window.deleteLater()
        app.processEvents()

    for path in sorted(artifact_root.rglob("*")):
        if not path.is_file() or path.name in {"controlled-vbsp", "gameinfo.txt"}:
            continue
        if path.suffix == ".png":
            kind = "minimap_png" if path.parent == artifact_root else "screenshot"
        elif path.suffix == ".vmf":
            kind = "terrain_vmf" if ".compile-smoke" not in path.name else "compile_wrapper_vmf"
        elif path.suffix == ".bsp":
            kind = "bsp"
        elif path.suffix == ".json":
            kind = "project_json"
        else:
            continue
        artifacts.append(_artifact(config.run_root, path, scenario_id, kind))
    artifacts.append(_artifact(config.run_root, version_log, scenario_id, "version_log"))
    artifacts.append(_artifact(config.run_root, config.run_root / "logs" / f"{scenario_id}-qt.log", scenario_id, "qt_log"))
    return steps, artifacts, lifecycle


def _run_random_gui_cases(
    config: SyntheticTesterConfig,
    example: Path,
) -> tuple[SyntheticTesterScenarioResult, tuple[SyntheticRandomCaseResult, ...], tuple[SyntheticArtifact, ...], tuple[SyntheticLifecycleObservation, ...]]:
    """Run bounded random configurations through the public controls and workers."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt, qInstallMessageHandler
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from core import TerrainStyle, TerrainVariation, WallShape, load_project
    from core.imported_map import (
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
        ImportedSolidGeometryAnalysisConfig,
        build_imported_map_geometry_findings,
    )
    from source.vmf_import import analyze_imported_map_geometry, read_imported_map_file
    from ui import ProjectController, new_project_state
    from ui.main_window import MainWindow

    if config.random_cases < 1 or config.random_seed is None:
        raise ValueError("random GUI runner requires a positive case count and an integer seed")
    cases = random_case_configurations(config.random_cases, config.random_seed)
    scenario_id = "randomized-gui"
    artifact_root = config.run_root / "artifacts" / scenario_id
    artifact_root.mkdir(parents=True, exist_ok=True)
    screenshots = config.run_root / "screenshots" / scenario_id
    app = QApplication.instance() or QApplication([])
    window = MainWindow(ProjectController(new_project_state()))
    window.show()
    app.processEvents()
    steps: list[SyntheticTesterStepResult] = []
    results: list[SyntheticRandomCaseResult] = []
    artifacts: list[SyntheticArtifact] = []
    lifecycle: list[SyntheticLifecycleObservation] = []
    qt_messages: list[str] = []
    dialog_messages: list[tuple[str, str]] = []
    old_critical = QMessageBox.critical
    old_qt_handler = qInstallMessageHandler(
        lambda mode, context, message: qt_messages.append(f"{mode}: {message}")
    )
    QMessageBox.critical = staticmethod(
        lambda _parent, title, message: dialog_messages.append((title, message))
    )

    def snapshot() -> dict[str, object]:
        window._rush_bridge.wait_for_rush_timing()
        value = _lifecycle_snapshot(window)
        value["rss_kb"] = _rss_kb()
        return value

    def relevant_messages(start: int) -> tuple[str, ...]:
        return tuple(
            item
            for item in qt_messages[start:]
            if any(token in item.casefold() for token in ("qthread", "thread", "destroyed", "lifecycle"))
        )

    def set_case_values(values: dict[str, object]) -> None:
        settings = window.terrain_workflow_panel.settings_panel
        style = TerrainStyle[str(values["style"])]
        wall = WallShape[str(values["wall_shape"])]
        variation = TerrainVariation[str(values["variation"])]
        for combo, value, label in (
            (settings.style_combo, style, "style"),
            (settings.wall_combo, wall, "wall shape"),
            (settings.variation_combo, variation, "variation"),
        ):
            index = combo.findData(value)
            if index < 0:
                raise AssertionError(f"random case has no public {label} value: {value}")
            combo.setCurrentIndex(index)
        for control, key in (
            (settings.seed_spin, "seed"),
            (settings.map_width_spin, "map_width_hu"),
            (settings.map_height_spin, "map_height_hu"),
            (settings.terrain_height_spin, "terrain_height_hu"),
            (settings.route_width_spin, "route_width_hu"),
            (settings.analysis_slope_spin, "slope_threshold_degrees"),
            (settings.minimap_width_spin, "minimap_width_px"),
            (settings.minimap_height_spin, "minimap_height_px"),
        ):
            control.setValue(values[key])
            control.editingFinished.emit()
        draft = window.controller.draft_state
        if draft.seed != values["seed"]:
            raise AssertionError("public seed control did not create the requested typed draft")
        if (draft.map_width_hu, draft.map_height_hu) != (values["map_width_hu"], values["map_height_hu"]):
            raise AssertionError("public map dimension controls did not create the requested typed draft")
        settings_state = draft.terrain_settings
        if (
            settings_state.style is not style
            or settings_state.wall_shape is not wall
            or settings_state.variation is not variation
            or settings_state.terrain_height_hu != values["terrain_height_hu"]
            or settings_state.default_route_width_hu != values["route_width_hu"]
        ):
            raise AssertionError("public terrain controls did not create the requested typed draft")
        if draft.terrain_analysis_settings.max_slope_degrees != values["slope_threshold_degrees"]:
            raise AssertionError("public slope control did not create the requested typed draft")
        if (draft.minimap_width_px, draft.minimap_height_px) != (
            values["minimap_width_px"], values["minimap_height_px"]
        ):
            raise AssertionError("public minimap controls did not create the requested typed draft")

    try:
        with _dialog_answers(open_paths=(example,)):
            _action(window, "Open…").trigger()
        if window.controller.state.map_name != load_project(example).map_name:
            raise AssertionError("random runner could not open its valid example through the public action")

        for values in cases:
            index = int(values["case_index"])
            started = time.monotonic()
            case_root = artifact_root / f"case-{index:03d}"
            case_root.mkdir(parents=True, exist_ok=True)
            project_path = case_root / "project.tgv2.json"
            minimap_path = case_root / "minimap.png"
            vmf_path = case_root / "terrain.vmf"
            case_evidence: list[Path] = []
            try:
                set_case_values(values)
                before = snapshot()
                message_start = len(qt_messages)
                signal_count: list[int] = []
                old_terrain = window.controller.terrain_result
                QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
                worker = window._generation_worker
                if worker is None:
                    raise AssertionError("random public generation did not start a worker")
                worker.finished.connect(lambda: signal_count.append(1))
                _wait_until(app, lambda: not window._generation_running and window._generation_worker is None, f"random case {index} generation")
                if window.controller.terrain_result is None or window.controller.terrain_result is old_terrain:
                    raise AssertionError("random public generation did not commit a new terrain")
                after = snapshot()
                lifecycle.append(
                    _record_lifecycle(
                        f"random-case-{index:03d}:generation",
                        before,
                        after,
                        relevant_messages(message_start),
                        expected_history_delta=1,
                        signal_invocations=len(signal_count),
                    )
                )
                terrain = window.controller.terrain_result
                terrain_digest = _terrain_digest(terrain)
                analysis_digest = _digest_json(window.controller.terrain_analysis)
                minimap_digest = _minimap_digest(window.controller.minimap_result)
                with _dialog_answers(save_paths=(project_path,)):
                    _action(window, "Save As…").trigger()
                if not project_path.is_file():
                    raise AssertionError("random public Save As did not create the project")
                case_evidence.append(project_path)
                serialized_digest = _digest_bytes(project_path.read_bytes())
                with _dialog_answers(open_paths=(project_path,)):
                    _action(window, "Open…").trigger()
                if _stable_state_digest(window.controller.state) != _stable_state_digest(load_project(project_path)):
                    raise AssertionError("random save/open did not restore the exact committed project")
                with _dialog_answers(save_paths=(minimap_path,)):
                    _action(window, "Export Minimap…").trigger()
                with _dialog_answers(save_paths=(vmf_path,)):
                    _action(window, "Export Terrain VMF…").trigger()
                if not minimap_path.is_file() or not vmf_path.is_file():
                    raise AssertionError("random public export did not create both artifacts")
                case_evidence.extend((minimap_path, vmf_path))
                imported = read_imported_map_file(vmf_path)
                if imported.scene is None:
                    raise AssertionError("random exported VMF did not re-import")
                findings = build_imported_map_geometry_findings(
                    analyze_imported_map_geometry(
                        imported.scene,
                        config=ImportedSolidGeometryAnalysisConfig(1e-9, 1e-8, 1e-8, 1e-8, 1e-8),
                    )
                )
                if findings.error_count:
                    raise AssertionError("random exported VMF contained an unexpected imported geometry error")
                if IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED not in {
                    item.code for item in findings.map_findings
                }:
                    raise AssertionError("random exported VMF did not report the expected displacement limitation")
                panel = window.imported_geometry_panel
                panel.set_vmf_path(vmf_path)
                for edit in panel.tolerance_edits.values():
                    edit.setText("0.00000001")
                before = snapshot()
                message_start = len(qt_messages)
                imported_signal_count: list[int] = []
                panel.analysis_finished.connect(lambda: imported_signal_count.append(1))
                if not panel.analyze_selected_file():
                    raise AssertionError("random GUI imported analysis rejected a valid VMF")
                _wait_until(app, lambda: not panel.analysis_running and panel._analysis_thread is None, f"random case {index} imported analysis")
                if panel.state is None or panel.state.findings.error_count:
                    raise AssertionError("random GUI imported analysis returned an unexpected error")
                after = snapshot()
                lifecycle.append(
                    _record_lifecycle(
                        f"random-case-{index:03d}:imported-analysis",
                        before,
                        after,
                        relevant_messages(message_start),
                        signal_invocations=len(imported_signal_count),
                    )
                )
                screenshot = _screenshot(window, screenshots / f"case-{index:03d}.png")
                case_evidence.append(screenshot)
                results.append(
                    SyntheticRandomCaseResult(
                        case_index=index,
                        root_seed=config.random_seed,
                        settings=dict(values),
                        terrain_digest=terrain_digest,
                        analysis_digest=analysis_digest,
                        minimap_digest=minimap_digest,
                        serialized_project_digest=serialized_digest,
                        vmf_digest=_sha256(vmf_path),
                        duration_seconds=time.monotonic() - started,
                        classification=None,
                        status=SyntheticTestStatus.PASS,
                        reproduction=f"--random-cases {config.random_cases} --seed {config.random_seed} (case {index})",
                        evidence_paths=tuple(case_evidence),
                    )
                )
                steps.append(SyntheticTesterStepResult(f"random-case-{index:03d}", SyntheticTestStatus.PASS, time.monotonic() - started, "valid public-control random case completed", tuple(case_evidence)))
            except AssertionError as error:
                steps.append(SyntheticTesterStepResult(f"random-case-{index:03d}", SyntheticTestStatus.FAIL, time.monotonic() - started, str(error), tuple(case_evidence), SyntheticIssueClassification.PRODUCT_DEFECT))
                results.append(
                    SyntheticRandomCaseResult(
                        case_index=index,
                        root_seed=config.random_seed,
                        settings=dict(values),
                        terrain_digest=None,
                        analysis_digest=None,
                        minimap_digest=None,
                        serialized_project_digest=None,
                        vmf_digest=None,
                        duration_seconds=time.monotonic() - started,
                        classification=SyntheticIssueClassification.PRODUCT_DEFECT,
                        status=SyntheticTestStatus.FAIL,
                        reproduction=f"--random-cases {config.random_cases} --seed {config.random_seed} (case {index})",
                        evidence_paths=tuple(case_evidence),
                    )
                )
            except Exception as error:
                steps.append(SyntheticTesterStepResult(f"random-case-{index:03d}", SyntheticTestStatus.HARNESS_ERROR, time.monotonic() - started, f"{type(error).__name__}: {error}", tuple(case_evidence), SyntheticIssueClassification.HARNESS_FAILURE))
                results.append(
                    SyntheticRandomCaseResult(
                        case_index=index,
                        root_seed=config.random_seed,
                        settings=dict(values),
                        terrain_digest=None,
                        analysis_digest=None,
                        minimap_digest=None,
                        serialized_project_digest=None,
                        vmf_digest=None,
                        duration_seconds=time.monotonic() - started,
                        classification=SyntheticIssueClassification.HARNESS_FAILURE,
                        status=SyntheticTestStatus.HARNESS_ERROR,
                        reproduction=f"--random-cases {config.random_cases} --seed {config.random_seed} (case {index})",
                        evidence_paths=tuple(case_evidence),
                    )
                )
    finally:
        QMessageBox.critical = old_critical
        qInstallMessageHandler(old_qt_handler)
        qt_log = config.run_root / "logs" / "randomized-gui-qt.log"
        qt_log.parent.mkdir(parents=True, exist_ok=True)
        qt_log.write_text("\n".join(qt_messages) + "\n", encoding="utf-8", newline="\n")
        with _dialog_answers():
            window.close()
        window.deleteLater()
        app.processEvents()

    for path in sorted(artifact_root.rglob("*")):
        if not path.is_file():
            continue
        kind = {
            ".json": "random_project_json",
            ".png": "random_screenshot_or_minimap",
            ".vmf": "random_terrain_vmf",
        }.get(path.suffix)
        if kind:
            artifacts.append(_artifact(config.run_root, path, scenario_id, kind))
    artifacts.append(_artifact(config.run_root, config.run_root / "logs" / "randomized-gui-qt.log", scenario_id, "qt_log"))
    scenario = SyntheticTesterScenario(
        scenario_id,
        "Deterministic randomized GUI tester",
        f"{config.random_cases} valid public-control cases generated from seed {config.random_seed}",
        True,
    )
    return SyntheticTesterScenarioResult(scenario, tuple(steps), _overall(steps)), tuple(results), tuple(artifacts), tuple(lifecycle)


def _run_failure_matrix(
    config: SyntheticTesterConfig,
) -> tuple[SyntheticTesterScenarioResult, tuple[SyntheticFailureResult, ...], tuple[SyntheticArtifact, ...], tuple[SyntheticLifecycleObservation, ...]]:
    """Exercise existing public error handlers with one controlled fault at a time."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt, qInstallMessageHandler
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from core.minimap.results import MinimapResult
    from source import export_and_compile_service as export_service_module
    from source.compiler import VBSPCompileService
    from ui import ProjectController, new_project_state
    from ui import compile_worker as compile_worker_module
    from ui import terrain_worker as terrain_worker_module
    from ui import imported_geometry_worker as imported_worker_module
    from ui.main_window import MainWindow

    artifact_root = config.run_root / "artifacts" / "controlled-failures"
    artifact_root.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    failures: list[SyntheticFailureResult] = []
    steps: list[SyntheticTesterStepResult] = []
    artifacts: list[SyntheticArtifact] = []
    lifecycle: list[SyntheticLifecycleObservation] = []
    qt_messages: list[str] = []
    dialog_messages: list[tuple[str, str]] = []
    old_critical = QMessageBox.critical
    old_qt_handler = qInstallMessageHandler(
        lambda mode, context, message: qt_messages.append(f"{mode}: {message}")
    )
    QMessageBox.critical = staticmethod(
        lambda _parent, title, message: dialog_messages.append((title, message))
    )

    def snapshot(window: MainWindow) -> dict[str, object]:
        window._rush_bridge.wait_for_rush_timing()
        value = _lifecycle_snapshot(window)
        value["rss_kb"] = _rss_kb()
        return value

    def relevant_messages(start: int) -> tuple[str, ...]:
        return tuple(
            item
            for item in qt_messages[start:]
            if any(token in item.casefold() for token in ("qthread", "thread", "destroyed", "lifecycle"))
        )

    def prepare_window(case_id: str, *, commit_draft: bool) -> tuple[MainWindow, object, str, Path]:
        case_root = artifact_root / case_id
        case_root.mkdir(parents=True, exist_ok=True)
        controller = ProjectController(new_project_state(map_width_hu=1280.0, map_height_hu=768.0))
        window = MainWindow(controller)
        window.show()
        app.processEvents()
        QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
        worker = window._generation_worker
        if worker is None:
            raise AssertionError(f"{case_id}: could not generate committed terrain A")
        _wait_until(app, lambda: not window._generation_running and window._generation_worker is None, f"{case_id} terrain A generation")
        terrain_a = controller.terrain_result
        if terrain_a is None:
            raise AssertionError(f"{case_id}: public generation did not commit terrain A")
        settings = window.terrain_workflow_panel.settings_panel
        settings.seed_spin.setValue(int(settings.seed_spin.value()) + 1)
        settings.seed_spin.editingFinished.emit()
        if not controller.terrain_generation_pending:
            raise AssertionError(f"{case_id}: could not create draft B from committed terrain A")
        if commit_draft:
            old_terrain = controller.terrain_result
            QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
            worker = window._generation_worker
            if worker is None:
                raise AssertionError(f"{case_id}: could not commit draft B")
            _wait_until(app, lambda: not window._generation_running and window._generation_worker is None, f"{case_id} draft generation")
            if controller.terrain_result is None or controller.terrain_result is old_terrain:
                raise AssertionError(f"{case_id}: draft B was not committed")
        return window, terrain_a, _stable_state_digest(controller.state), case_root

    def cleanup_window(window: MainWindow, case_root: Path) -> None:
        if window.controller.dirty:
            window.controller.save(case_root / "cleanup.tgv2.json")
        with _dialog_answers():
            window.close()
        window.deleteLater()
        app.processEvents()

    def record_case(
        failure_id: str,
        boundary: str,
        started: float,
        case_root: Path,
        *,
        state_preserved: bool,
        artifact_preserved: bool,
        worker_clean: bool,
        busy_cleared: bool,
        injection_restored: bool,
        error: str | None = None,
    ) -> None:
        passed = all((state_preserved, artifact_preserved, worker_clean, busy_cleared, injection_restored))
        message = error or (
            "controlled failure was handled without replacing committed state or registering a false artifact"
        )
        case_log = case_root / f"{failure_id}.json"
        case_log.write_text(
            json.dumps(
                {
                    "failure_id": failure_id,
                    "boundary": boundary,
                    "message": message,
                    "state_preserved": state_preserved,
                    "artifact_preserved": artifact_preserved,
                    "worker_clean": worker_clean,
                    "busy_cleared": busy_cleared,
                    "injection_restored": injection_restored,
                    "dialog_messages": dialog_messages[-4:],
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        evidence_paths = tuple(path for path in sorted(case_root.rglob("*")) if path.is_file())
        result = SyntheticFailureResult(
            failure_id=failure_id,
            boundary=boundary,
            status=SyntheticTestStatus.PASS if passed else SyntheticTestStatus.FAIL,
            classification=None if passed else SyntheticIssueClassification.PRODUCT_DEFECT,
            message=message,
            state_preserved=state_preserved,
            artifact_preserved=artifact_preserved,
            worker_clean=worker_clean,
            busy_cleared=busy_cleared,
            injection_restored=injection_restored,
            evidence_paths=evidence_paths,
        )
        failures.append(result)
        steps.append(
            SyntheticTesterStepResult(
                failure_id,
                result.status,
                time.monotonic() - started,
                message,
                result.evidence_paths,
                result.classification,
            )
        )

    def generation_fault(failure_id: str, boundary: str, target: str) -> None:
        started = time.monotonic()
        window, terrain_a, digest_a, case_root = prepare_window(failure_id, commit_draft=False)
        analysis_a = window.controller.terrain_analysis
        minimap_a = window.controller.minimap_result
        before = snapshot(window)
        message_start = len(qt_messages)
        original = getattr(terrain_worker_module, target)
        try:
            with _temporary_patch(terrain_worker_module, target, lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(f"controlled {boundary} failure"))):
                QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
                worker = window._generation_worker
                if worker is None:
                    raise AssertionError("public generation did not start injected worker")
                _wait_until(app, lambda: not window._generation_running and window._generation_worker is None, f"{failure_id} cleanup")
            injection_restored = getattr(terrain_worker_module, target) is original
            after = snapshot(window)
            lifecycle.append(
                _record_lifecycle(
                    failure_id,
                    before,
                    after,
                    relevant_messages(message_start),
                    expected_history_delta=0,
                    signal_invocations=1,
                )
            )
            record_case(
                failure_id,
                boundary,
                started,
                case_root,
                state_preserved=(
                    _stable_state_digest(window.controller.state) == digest_a
                    and window.controller.terrain_result is terrain_a
                    and window.controller.terrain_analysis is analysis_a
                    and window.controller.minimap_result is minimap_a
                    and window.controller.terrain_generation_pending
                ),
                artifact_preserved=window.session.artifacts.bsp_path is None and window.session.artifacts.terrain_vmf_path is None,
                worker_clean=_no_active_workers(after),
                busy_cleared=not any(dict(after["busy_flags"]).values()),
                injection_restored=injection_restored,
                error=None if dialog_messages and boundary in dialog_messages[-1][1] else None,
            )
        except Exception as error:
            record_case(failure_id, boundary, started, case_root, state_preserved=False, artifact_preserved=False, worker_clean=False, busy_cleared=False, injection_restored=getattr(terrain_worker_module, target) is original, error=str(error))
        finally:
            cleanup_window(window, case_root)

    def export_fault(failure_id: str, boundary: str, target: str, kind: str) -> None:
        started = time.monotonic()
        window, _terrain_a, digest_b, case_root = prepare_window(failure_id, commit_draft=True)
        prior_path = case_root / f"prior.{kind}"
        failed_path = case_root / f"failed.{kind}"
        with _dialog_answers(save_paths=(prior_path,)):
            _action(window, "Export Minimap…" if kind == "png" else "Export Terrain VMF…").trigger()
        _wait_until(app, lambda: not window._export_presenter.export_running, f"{failure_id} prior export")
        if not prior_path.is_file():
            cleanup_window(window, case_root)
            raise AssertionError(f"{failure_id}: could not create prior artifact")
        original = getattr(MinimapResult, target) if target else getattr(export_service_module, "write_vmf_file")
        replacement = lambda *args, **kwargs: (_ for _ in ()).throw(OSError(f"controlled {boundary} failure"))
        module = MinimapResult if target else export_service_module
        name = target or "write_vmf_file"
        before = snapshot(window)
        try:
            with _temporary_patch(module, name, replacement):
                with _dialog_answers(save_paths=(failed_path,)):
                    _action(window, "Export Minimap…" if kind == "png" else "Export Terrain VMF…").trigger()
                _wait_until(app, lambda: not window._export_presenter.export_running, f"{failure_id} failed export")
            injection_restored = getattr(module, name) is original
            after = snapshot(window)
            if failed_path.exists():
                raise AssertionError("failed exporter left a partial output")
            current_prior = window.session.artifacts.minimap_path if kind == "png" else window.session.artifacts.terrain_vmf_path
            record_case(
                failure_id,
                boundary,
                started,
                case_root,
                state_preserved=_stable_state_digest(window.controller.state) == digest_b,
                artifact_preserved=current_prior == prior_path and prior_path.is_file(),
                worker_clean=_no_active_workers(after),
                busy_cleared=not any(dict(after["busy_flags"]).values()),
                injection_restored=injection_restored,
            )
        except Exception as error:
            record_case(failure_id, boundary, started, case_root, state_preserved=False, artifact_preserved=False, worker_clean=False, busy_cleared=False, injection_restored=getattr(module, name) is original, error=str(error))
        finally:
            cleanup_window(window, case_root)

    def compile_fault(failure_id: str, *, timeout: bool) -> None:
        started = time.monotonic()
        window, _terrain_a, digest_b, case_root = prepare_window(failure_id, commit_draft=True)
        success_compiler = case_root / "success-vbsp"
        _controlled_compiler(success_compiler)
        game_path = case_root / "game"
        game_path.mkdir(exist_ok=True)
        (game_path / "gameinfo.txt").write_text("gameinfo\n", encoding="utf-8", newline="\n")
        prior_vmf = case_root / "prior.vmf"
        failed_vmf = case_root / "failed.vmf"
        with _dialog_answers(save_paths=(prior_vmf,)):
            _action(window, "Export Terrain VMF…").trigger()
        _wait_until(app, lambda: not window._export_presenter.export_running, f"{failure_id} prior vmf export")
        with _dialog_answers(open_paths=(success_compiler,), directories=(game_path,)):
            _action(window, "Compile Terrain VMF…").trigger()
        _wait_until(app, lambda: not window.session.compile_state.running and window._compile_worker is None, f"{failure_id} prior compile")
        prior_bsp = window.session.artifacts.bsp_path
        if prior_bsp is None or not prior_bsp.is_file():
            cleanup_window(window, case_root)
            raise AssertionError(f"{failure_id}: could not create prior BSP")
        with _dialog_answers(save_paths=(failed_vmf,)):
            _action(window, "Export Terrain VMF…").trigger()
        _wait_until(app, lambda: not window._export_presenter.export_running, f"{failure_id} second vmf export")
        if timeout:
            compiler = case_root / "timeout-vbsp"
            _timeout_compiler(compiler)

            class TimeoutService:
                def compile(self, request):
                    return VBSPCompileService().compile(replace(request, timeout_seconds=0.1))

            replacement_service: object = TimeoutService
        else:
            compiler = case_root / "failing-vbsp"
            _failing_compiler(compiler)
            replacement_service = VBSPCompileService
        original_service = compile_worker_module.VBSPCompileService
        before = snapshot(window)
        message_start = len(qt_messages)
        try:
            with _temporary_patch(compile_worker_module, "VBSPCompileService", replacement_service):
                with _dialog_answers(open_paths=(compiler,), directories=(game_path,)):
                    _action(window, "Compile Terrain VMF…").trigger()
                worker = window._compile_worker
                if worker is None:
                    raise AssertionError("public compile did not start injected compiler worker")
                _wait_until(app, lambda: not window.session.compile_state.running and window._compile_worker is None, f"{failure_id} cleanup")
            after = snapshot(window)
            result = window.session.artifacts.compile_result
            injection_restored = compile_worker_module.VBSPCompileService is original_service
            record_case(
                failure_id,
                "compiler timeout" if timeout else "compiler process failure",
                started,
                case_root,
                state_preserved=_stable_state_digest(window.controller.state) == digest_b,
                artifact_preserved=window.session.artifacts.bsp_path == prior_bsp and prior_bsp.is_file() and result is not None and not result.success,
                worker_clean=_no_active_workers(after),
                busy_cleared=not any(dict(after["busy_flags"]).values()),
                injection_restored=injection_restored,
            )
            lifecycle.append(_record_lifecycle(failure_id, before, after, relevant_messages(message_start), expected_artifact_delta=1, signal_invocations=1))
        except Exception as error:
            record_case(failure_id, "compiler timeout" if timeout else "compiler process failure", started, case_root, state_preserved=False, artifact_preserved=False, worker_clean=False, busy_cleared=False, injection_restored=compile_worker_module.VBSPCompileService is original_service, error=str(error))
        finally:
            cleanup_window(window, case_root)

    def imported_fault() -> None:
        failure_id = "imported-analysis-failure"
        started = time.monotonic()
        window, _terrain_a, digest_b, case_root = prepare_window(failure_id, commit_draft=True)
        vmf_path = case_root / "source.vmf"
        with _dialog_answers(save_paths=(vmf_path,)):
            _action(window, "Export Terrain VMF…").trigger()
        source_before = vmf_path.read_bytes()
        panel = window.imported_geometry_panel
        panel.set_vmf_path(vmf_path)
        for edit in panel.tolerance_edits.values():
            edit.setText("0.00000001")
        before = snapshot(window)
        message_start = len(qt_messages)
        original = imported_worker_module.analyze_imported_map_geometry
        try:
            with _temporary_patch(imported_worker_module, "analyze_imported_map_geometry", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("controlled imported analysis failure"))):
                if not panel.analyze_selected_file():
                    raise AssertionError("public imported analysis refused injected request")
                _wait_until(app, lambda: not panel.analysis_running and panel._analysis_thread is None, "imported failure cleanup")
            after = snapshot(window)
            record_case(
                failure_id,
                "imported VMF analysis",
                started,
                case_root,
                state_preserved=_stable_state_digest(window.controller.state) == digest_b and vmf_path.read_bytes() == source_before,
                artifact_preserved=True,
                worker_clean=_no_active_workers(after),
                busy_cleared=not any(dict(after["busy_flags"]).values()),
                injection_restored=imported_worker_module.analyze_imported_map_geometry is original,
            )
            lifecycle.append(_record_lifecycle(failure_id, before, after, relevant_messages(message_start), signal_invocations=1))
        except Exception as error:
            record_case(failure_id, "imported VMF analysis", started, case_root, state_preserved=False, artifact_preserved=False, worker_clean=False, busy_cleared=False, injection_restored=imported_worker_module.analyze_imported_map_geometry is original, error=str(error))
        finally:
            cleanup_window(window, case_root)

    try:
        for failure_id, boundary, target in (
            ("generator-failure", "terrain generator", "generate_terrain"),
            ("analysis-failure", "terrain analysis", "analyze_terrain"),
            ("minimap-render-failure", "minimap rendering", "render_minimap"),
        ):
            generation_fault(failure_id, boundary, target)
        export_fault("minimap-export-failure", "minimap file export", "save_png", "png")
        export_fault("vmf-export-failure", "VMF export", "", "vmf")
        compile_fault("compiler-process-failure", timeout=False)
        compile_fault("compiler-timeout", timeout=True)
        imported_fault()
    finally:
        QMessageBox.critical = old_critical
        qInstallMessageHandler(old_qt_handler)

    for case_root in sorted(artifact_root.iterdir()):
        if not case_root.is_dir():
            continue
        for path in sorted(case_root.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".vmf", ".bsp", ".png"}:
                artifacts.append(_artifact(config.run_root, path, "controlled-failures", "failure_artifact"))
    scenario = SyntheticTesterScenario(
        "controlled-failures",
        "Controlled failure tester",
        "One injected failure at each existing workflow boundary, with state and cleanup assertions",
        True,
    )
    return SyntheticTesterScenarioResult(scenario, tuple(steps), _overall(steps)), tuple(failures), tuple(artifacts), tuple(lifecycle)


def _real_vbsp_configuration() -> tuple[Path | None, Path | None, tuple[str, ...] | None]:
    """Read explicit local real-compiler inputs without discovering user data."""

    compiler_text = os.environ.get("TERRAIN_VBSP", "").strip()
    game_text = (
        os.environ.get("TERRAIN_VBSP_GAME", "").strip()
        or os.environ.get("TERRAIN_GAME", "").strip()
    )
    launcher_text = (
        os.environ.get("TERRAIN_VBSP_LAUNCHER", "").strip()
        or os.environ.get("TERRAIN_WINE", "").strip()
    )
    try:
        launcher = tuple(shlex.split(launcher_text)) if launcher_text else None
    except ValueError as error:
        raise ValueError(f"invalid TERRAIN_VBSP_LAUNCHER: {error}") from error
    return (
        Path(compiler_text).expanduser().resolve() if compiler_text else None,
        Path(game_text).expanduser().resolve() if game_text else None,
        launcher,
    )


def _run_real_vbsp_scenario(
    config: SyntheticTesterConfig,
    example: Path,
) -> tuple[SyntheticTesterScenarioResult, SyntheticRealVBSPResult, tuple[SyntheticArtifact, ...]]:
    """Run one opt-in real VBSP through the same public GUI compile action."""

    scenario_id = "real-vbsp"
    artifact_root = config.run_root / "artifacts" / scenario_id
    artifact_root.mkdir(parents=True, exist_ok=True)
    if not config.with_real_vbsp:
        result = SyntheticRealVBSPResult(
            requested=False,
            status=SyntheticTestStatus.NOT_TESTED,
            classification=SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
            compiler_mode=None,
            compiler_path=None,
            duration_seconds=None,
            bsp_path=None,
            message="not requested; optional real Wine/VBSP acceptance was not run",
        )
        step = SyntheticTesterStepResult(
            "real_vbsp",
            result.status,
            0.0,
            result.message,
            classification=result.classification,
        )
        scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
        return SyntheticTesterScenarioResult(scenario, (step,), result.status), result, ()

    try:
        compiler_path, game_path, configured_launcher = _real_vbsp_configuration()
    except ValueError as error:
        result = SyntheticRealVBSPResult(
            requested=True,
            status=SyntheticTestStatus.NOT_TESTED,
            classification=SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
            compiler_mode=None,
            compiler_path=None,
            duration_seconds=None,
            bsp_path=None,
            message=str(error),
        )
        step = SyntheticTesterStepResult("real_vbsp", result.status, 0.0, result.message, classification=result.classification)
        scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
        return SyntheticTesterScenarioResult(scenario, (step,), result.status), result, ()

    if compiler_path is None or game_path is None:
        result = SyntheticRealVBSPResult(
            requested=True,
            status=SyntheticTestStatus.NOT_TESTED,
            classification=SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
            compiler_mode=None,
            compiler_path=compiler_path.as_posix() if compiler_path else None,
            duration_seconds=None,
            bsp_path=None,
            message=(
                "optional real VBSP was requested but TERRAIN_VBSP and "
                "TERRAIN_VBSP_GAME were not both configured"
            ),
        )
        step = SyntheticTesterStepResult("real_vbsp", result.status, 0.0, result.message, classification=result.classification)
        scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
        return SyntheticTesterScenarioResult(scenario, (step,), result.status), result, ()

    missing = []
    if not compiler_path.is_file():
        missing.append("configured VBSP executable is not a file")
    if not game_path.is_dir() or not (game_path / "gameinfo.txt").is_file():
        missing.append("configured game directory is missing gameinfo.txt")
    if missing:
        result = SyntheticRealVBSPResult(
            requested=True,
            status=SyntheticTestStatus.NOT_TESTED,
            classification=SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
            compiler_mode=None,
            compiler_path=compiler_path.as_posix(),
            duration_seconds=None,
            bsp_path=None,
            message="; ".join(missing),
        )
        step = SyntheticTesterStepResult("real_vbsp", result.status, 0.0, result.message, classification=result.classification)
        scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
        return SyntheticTesterScenarioResult(scenario, (step,), result.status), result, ()

    # Keep the outer wait finite and aligned with VBSPCompileRequest's
    # existing public-service default; the GUI compile path owns the request.
    timeout_seconds = 300.0

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt, qInstallMessageHandler
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from core import load_project
    from ui import ProjectController, new_project_state
    from ui.main_window import MainWindow
    from source.compiler import resolve_vbsp_launcher

    resolution = resolve_vbsp_launcher(
        compiler_path,
        host_platform=platform.system(),
        configured_launcher=configured_launcher,
    )
    if not resolution.available:
        result = SyntheticRealVBSPResult(
            requested=True,
            status=SyntheticTestStatus.NOT_TESTED,
            classification=SyntheticIssueClassification.OPTIONAL_TOOL_UNAVAILABLE,
            compiler_mode=resolution.mode.value,
            compiler_path=compiler_path.as_posix(),
            duration_seconds=None,
            bsp_path=None,
            message=resolution.diagnostic_message or "configured real VBSP launcher is unavailable",
        )
        step = SyntheticTesterStepResult("real_vbsp", result.status, 0.0, result.message, classification=result.classification)
        scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
        return SyntheticTesterScenarioResult(scenario, (step,), result.status), result, ()

    screenshots = config.run_root / "screenshots" / scenario_id
    vmf_path = artifact_root / "real-terrain.vmf"
    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        ProjectController(new_project_state()),
        host_platform=platform.system(),
        configured_launcher=resolution.launcher,
    )
    window.show()
    app.processEvents()
    qt_messages: list[str] = []
    dialog_messages: list[tuple[str, str]] = []
    old_critical = QMessageBox.critical
    old_qt_handler = qInstallMessageHandler(lambda mode, context, message: qt_messages.append(f"{mode}: {message}"))
    QMessageBox.critical = staticmethod(lambda _parent, title, message: dialog_messages.append((title, message)))
    started = time.monotonic()
    artifacts: list[SyntheticArtifact] = []
    status = SyntheticTestStatus.HARNESS_ERROR
    classification = SyntheticIssueClassification.HARNESS_FAILURE
    message = "real VBSP public workflow did not complete"
    bsp_path: Path | None = None
    try:
        with _dialog_answers(open_paths=(example,)):
            _action(window, "Open…").trigger()
        if window.controller.state.map_name != load_project(example).map_name:
            raise AssertionError("real VBSP workflow could not open the release example")
        QTest.mouseClick(window.terrain_workflow_panel.generate_button, Qt.MouseButton.LeftButton)
        if window._generation_worker is None:
            raise AssertionError("real VBSP public generation did not start")
        _wait_until(app, lambda: not window._generation_running and window._generation_worker is None, "real VBSP generation")
        with _dialog_answers(save_paths=(vmf_path,)):
            _action(window, "Export Terrain VMF…").trigger()
        if not vmf_path.is_file():
            raise AssertionError("real VBSP public VMF export did not create its input")
        raw_vmf_digest = _sha256(vmf_path)
        with _dialog_answers(open_paths=(compiler_path,), directories=(game_path,)):
            _action(window, "Compile Terrain VMF…").trigger()
        if window._compile_worker is None:
            raise AssertionError("real VBSP public compile did not start")
        _wait_until(app, lambda: not window.session.compile_state.running and window._compile_worker is None, "real VBSP compile", timeout=max(timeout_seconds + 5.0, 20.0))
        compile_result = window.session.artifacts.compile_result
        if compile_result is None:
            raise AssertionError("real VBSP did not return a structured result")
        if not compile_result.success or compile_result.output_bsp_path is None or not compile_result.output_bsp_path.is_file():
            raise AssertionError("real VBSP returned a non-success result")
        if _sha256(vmf_path) != raw_vmf_digest:
            raise AssertionError("real VBSP public compile modified the raw VMF")
        bsp_path = compile_result.output_bsp_path
        status = SyntheticTestStatus.PASS
        classification = None
        message = f"real {resolution.mode.value} VBSP completed through the public Compile Terrain VMF action"
        screenshot_path = _screenshot(window, screenshots / "real-compile.png")
        artifacts.extend(
            (
                _artifact(config.run_root, vmf_path, scenario_id, "real_vmf"),
                _artifact(config.run_root, bsp_path, scenario_id, "real_bsp"),
                _artifact(config.run_root, screenshot_path, scenario_id, "screenshot"),
            )
        )
    except AssertionError as error:
        status = SyntheticTestStatus.FAIL
        classification = SyntheticIssueClassification.PRODUCT_DEFECT
        message = str(error)
    except Exception as error:
        status = SyntheticTestStatus.HARNESS_ERROR
        classification = SyntheticIssueClassification.HARNESS_FAILURE
        message = f"{type(error).__name__}: {error}"
    finally:
        QMessageBox.critical = old_critical
        qInstallMessageHandler(old_qt_handler)
        qt_log = config.run_root / "logs" / "real-vbsp-qt.log"
        qt_log.parent.mkdir(parents=True, exist_ok=True)
        qt_log.write_text("\n".join(qt_messages) + "\n", encoding="utf-8", newline="\n")
        with _dialog_answers():
            window.close()
        window.deleteLater()
        app.processEvents()
    log_path = config.run_root / "logs" / "real-vbsp-qt.log"
    if log_path.is_file():
        artifacts.append(_artifact(config.run_root, log_path, scenario_id, "qt_log"))
    result = SyntheticRealVBSPResult(
        requested=True,
        status=status,
        classification=classification,
        compiler_mode=resolution.mode.value,
        compiler_path=compiler_path.as_posix(),
        duration_seconds=time.monotonic() - started,
        bsp_path=bsp_path,
        message=message,
        evidence_paths=tuple(
            Path(item.relative_path)
            for item in artifacts
            if item.scenario_id == scenario_id
        ),
    )
    step = SyntheticTesterStepResult(
        "real_vbsp",
        status,
        result.duration_seconds or 0.0,
        message,
        tuple(Path(item.relative_path) for item in artifacts if item.scenario_id == scenario_id),
        classification,
    )
    scenario = SyntheticTesterScenario(scenario_id, "Optional local compiler tester", "One real Wine/VBSP acceptance compile", False)
    return SyntheticTesterScenarioResult(scenario, (step,), status), result, tuple(artifacts)


def _recommendation(
    scenarios: Sequence[SyntheticTesterScenarioResult],
    real_vbsp: SyntheticRealVBSPResult | None,
) -> str:
    """Map required outcomes and optional-tool gaps to deterministic RC advice."""

    required_statuses = [item.overall_status for item in scenarios if item.scenario.required]
    if not required_statuses or any(status is SyntheticTestStatus.HARNESS_ERROR for status in required_statuses):
        return "HARNESS_INCONCLUSIVE"
    if any(status is SyntheticTestStatus.ENVIRONMENT_ISSUE for status in required_statuses):
        return "HARNESS_INCONCLUSIVE"
    if any(status is SyntheticTestStatus.FAIL for status in required_statuses):
        return "AUTOMATED_RC_FAIL"
    if real_vbsp is not None:
        if real_vbsp.status is SyntheticTestStatus.HARNESS_ERROR:
            return "HARNESS_INCONCLUSIVE"
        if real_vbsp.status is SyntheticTestStatus.FAIL:
            return "AUTOMATED_RC_FAIL"
        if real_vbsp.status is not SyntheticTestStatus.PASS:
            return "AUTOMATED_RC_PASS_WITH_OPTIONAL_GAPS"
    return "AUTOMATED_RC_PASS"


def _issue_classifications(
    scenarios: Sequence[SyntheticTesterScenarioResult],
    repairs: Sequence[SyntheticRepairResult],
    failures: Sequence[SyntheticFailureResult],
    lifecycle: Sequence[SyntheticLifecycleObservation],
    random_cases: Sequence[SyntheticRandomCaseResult],
    real_vbsp: SyntheticRealVBSPResult | None,
) -> tuple[SyntheticIssueClassification, ...]:
    values: list[SyntheticIssueClassification] = []
    for scenario in scenarios:
        for step in scenario.steps:
            if step.classification is not None and step.classification not in values:
                values.append(step.classification)
    for item in (*repairs, *failures, *lifecycle, *random_cases):
        classification = item.classification
        if classification is not None and classification not in values:
            values.append(classification)
    if real_vbsp is not None and real_vbsp.classification is not None and real_vbsp.classification not in values:
        values.append(real_vbsp.classification)
    return tuple(values)


def _inner_run(config: SyntheticTesterConfig) -> SyntheticTesterRunResult:
    started = _utc_now()
    config.run_root.mkdir(parents=True, exist_ok=True)
    # The orchestrator is loaded from the invoking checkout, but every product
    # import below must resolve from the extracted release under test.  Clear
    # only package roots that the public workflow loads; Core never imports
    # this harness.
    release_import_root = str(config.release_root)
    if release_import_root not in sys.path:
        sys.path.insert(0, release_import_root)
    for module_name in tuple(sys.modules):
        if module_name == "core" or module_name.startswith("core.") or module_name == "source" or module_name.startswith("source.") or module_name == "ui" or module_name.startswith("ui."):
            del sys.modules[module_name]
    release_info = load_release_info(config.release_root)
    scenarios: list[SyntheticTesterScenarioResult] = []
    artifacts: list[SyntheticArtifact] = []
    repairs: tuple[SyntheticRepairResult, ...] = ()
    failures: tuple[SyntheticFailureResult, ...] = ()
    lifecycle: list[SyntheticLifecycleObservation] = []
    randomized: tuple[SyntheticRandomCaseResult, ...] = ()
    real_result: SyntheticRealVBSPResult | None = None
    examples = config.release_root / "examples" / "v2"
    selected = [examples / "tester_quick_flat.tgv2.json"] if config.scenario == "quick" else [examples / "tester_quick_flat.tgv2.json", examples / "tester_hills_reference.tgv2.json"]
    for example in selected:
        scenario = SyntheticTesterScenario("quick-flat" if "quick" in example.name else "hills-reference", "Clean external technical tester", f"Public GUI workflow using {example.name}", True)
        before = example.read_bytes()
        try:
            steps, produced, observations = _run_gui_workflow(config, example, scenario.scenario_id, repeats=config.repeat)
            lifecycle.extend(observations)
            if example.read_bytes() != before:
                steps.append(SyntheticTesterStepResult("example_immutable", SyntheticTestStatus.FAIL, 0.0, "release example was modified", classification=SyntheticIssueClassification.PRODUCT_DEFECT))
            else:
                steps.append(SyntheticTesterStepResult("example_immutable", SyntheticTestStatus.PASS, 0.0, "release example remained unchanged"))
            artifacts.extend(produced)
        except Exception as error:
            steps = [SyntheticTesterStepResult("gui_workflow", SyntheticTestStatus.HARNESS_ERROR, 0.0, f"{type(error).__name__}: {error}", classification=SyntheticIssueClassification.HARNESS_FAILURE)]
        scenarios.append(SyntheticTesterScenarioResult(scenario, tuple(steps), _overall(steps)))
    if config.scenario == "full":
        repair_scenario, repairs, repair_artifacts = _run_repair_persona(config)
        scenarios.append(repair_scenario)
        artifacts.extend(repair_artifacts)
        failure_scenario, failures, failure_artifacts, failure_lifecycle = _run_failure_matrix(config)
        scenarios.append(failure_scenario)
        artifacts.extend(failure_artifacts)
        lifecycle.extend(failure_lifecycle)
    if config.random_cases:
        random_scenario, randomized, random_artifacts, random_lifecycle = _run_random_gui_cases(config, selected[-1])
        scenarios.append(random_scenario)
        artifacts.extend(random_artifacts)
        lifecycle.extend(random_lifecycle)
    real_scenario, real_result, real_artifacts = _run_real_vbsp_scenario(config, selected[-1])
    scenarios.append(real_scenario)
    artifacts.extend(real_artifacts)
    rss_observations = tuple(
        {
            "phase": observation.phase,
            "before_kb": observation.rss_before_kb,
            "after_kb": observation.rss_after_kb,
            "delta_kb": (
                observation.rss_after_kb - observation.rss_before_kb
                if observation.rss_before_kb is not None and observation.rss_after_kb is not None
                else None
            ),
        }
        for observation in lifecycle
    )
    recommendation = _recommendation(scenarios, real_result)
    return SyntheticTesterRunResult(
        release_version=release_info.release_identifier,
        source_commit=source_commit(config.release_root),
        scenarios=tuple(scenarios),
        started_at=started,
        completed_at=_utc_now(),
        artifacts=tuple(artifacts),
        recommendation=recommendation,
        release_mode="archive",
        random_seed=config.random_seed,
        harness_version=HARNESS_VERSION,
        command_options=config.command_options,
        repeat_count=config.repeat,
        random_case_count=config.random_cases,
        repair_results=repairs,
        failure_matrix=failures,
        lifecycle_observations=tuple(lifecycle),
        randomized_cases=randomized,
        real_vbsp=real_result,
        issue_classifications=_issue_classifications(scenarios, repairs, failures, lifecycle, randomized, real_result),
        rss_observations=rss_observations,
        isolation={
            "release_archive_extracted": True,
            "external_run_root": True,
            "isolated_home_xdg_tmp": True,
            "network_access": "not used",
            "repository_write_access": False,
        },
    )


def _portable_result(result: SyntheticTesterRunResult) -> dict[str, Any]:
    def path(value: Path) -> str:
        return value.as_posix()
    payload = asdict(result, dict_factory=dict)
    decoded = json.loads(json.dumps(payload, default=lambda value: value.value if isinstance(value, Enum) else path(value)))

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            return re.sub(
                r"(?<![A-Za-z0-9_])(?:/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._+%=-]+)*|[A-Za-z]:[\\/][^\s:'\")]+)",
                "<redacted-path>",
                value,
            )
        return value

    return scrub(decoded)


def validate_report(payload: dict[str, Any]) -> None:
    required = {"format", "schema_version", "synthetic_tester_result", "release", "host", "scenarios", "overall_result", "disclaimer"}
    missing = required - set(payload)
    if missing or payload.get("format") != REPORT_FORMAT or payload.get("schema_version") != REPORT_VERSION:
        raise ValueError(f"invalid synthetic report structure: missing {sorted(missing)}")
    if payload["disclaimer"] != DISCLAIMER:
        raise ValueError("synthetic report disclaimer is missing or altered")
    portable = json.dumps(payload, ensure_ascii=False)
    if "/home/" in portable or "/run/media/" in portable or "\\\\Users\\" in portable:
        raise ValueError("portable report contains a developer absolute path")


def write_reports(result: SyntheticTesterRunResult, root: Path) -> tuple[Path, Path]:
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    details = _portable_result(result)
    payload = {
        "format": REPORT_FORMAT,
        "schema_version": REPORT_VERSION,
        "synthetic_tester_result": True,
        "disclaimer": DISCLAIMER,
        "harness": {
            "version": details["harness_version"],
            "command_options": details["command_options"],
            "release_mode": details["release_mode"],
        },
        "release": {"version": result.release_version, "source_commit": result.source_commit, "execution_mode": result.release_mode},
        "host": {"platform": platform.platform(), "python": platform.python_version(), "qt_platform": os.environ.get("QT_QPA_PLATFORM", "default")},
        "scenarios": details["scenarios"],
        "personas": details["scenarios"],
        "artifacts": details["artifacts"],
        "overall_result": result.recommendation,
        "started_at": result.started_at,
        "completed_at": result.completed_at,
        "random_seed": result.random_seed,
        "repeat_count": result.repeat_count,
        "random_case_count": result.random_case_count,
        "repair_results": details["repair_results"],
        "failure_matrix": details["failure_matrix"],
        "worker_lifecycle": details["lifecycle_observations"],
        "rss_observations": details["rss_observations"],
        "randomized_cases": details["randomized_cases"],
        "real_vbsp": details["real_vbsp"],
        "issue_classifications": details["issue_classifications"],
        "isolation": details["isolation"],
    }
    validate_report(payload)
    json_path = report_dir / "synthetic-tester-report.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    rows = [
        "# Synthetic tester result",
        "",
        DISCLAIMER,
        "",
        f"Overall result: **{result.recommendation}**",
        "",
        f"Harness: `{result.harness_version}` · schema `{REPORT_VERSION}` · release `{result.release_version}`",
        f"Source commit: `{result.source_commit or 'unknown'}` · mode `{result.release_mode}`",
        f"Command options: `{shlex.join(str(value) for value in details['command_options']) if details['command_options'] else '(default)'}` · repeats: `{result.repeat_count}` · random cases: `{result.random_case_count}` · seed: `{result.random_seed if result.random_seed is not None else '(none)'}`",
        "",
        "## Personas and scenarios",
        "",
        "| Persona / scenario | Required | Result |",
        "| --- | --- | --- |",
    ]
    rows.extend(
        f"| {item.scenario.tester_persona} — {item.scenario.scenario_id} | {'yes' if item.scenario.required else 'no'} | {item.overall_status.value} |"
        for item in result.scenarios
    )
    rows.extend(["", "## Environment repair", "", "| Path | Status | Health | Retained | Launch |", "| --- | --- | --- | --- | --- |"])
    rows.extend(
        f"| {item.path_id} | {item.status.value} | {item.final_health} | {'yes' if item.environment_retained else 'no'} | {'yes' if item.launch_available else 'no'} |"
        for item in result.repair_results
    )
    rows.extend(["", "## Controlled failure matrix", "", "| Boundary | Status | State | Artifact | Workers | Busy | Injection restored |", "| --- | --- | --- | --- | --- | --- | --- |"])
    rows.extend(
        f"| {item.boundary} | {item.status.value} | {'yes' if item.state_preserved else 'no'} | {'yes' if item.artifact_preserved else 'no'} | {'yes' if item.worker_clean else 'no'} | {'yes' if item.busy_cleared else 'no'} | {'yes' if item.injection_restored else 'no'} |"
        for item in result.failure_matrix
    )
    rows.extend(["", "## Worker/Qt lifecycle", "", f"{len(result.lifecycle_observations)} bounded before/after observations were recorded.", ""])
    rows.extend(
        f"- `{item.phase}`: workers clean=`{item.no_active_workers}`, busy clear=`{item.no_stale_busy_state}`, Qt messages=`{len(item.qt_messages)}`, duplicate signals=`{item.duplicate_signal_invocations}`, duplicate artifacts=`{item.duplicate_artifact_rows}`, unexpected history=`{item.unexpected_history_entries}`"
        for item in result.lifecycle_observations
    )
    rows.extend(["", "## Randomized GUI cases", "", f"{len(result.randomized_cases)} cases recorded.", ""])
    rows.extend(
        f"- case `{item.case_index}`: `{item.status.value}` · terrain `{item.terrain_digest or '-'}` · VMF `{item.vmf_digest or '-'}` · reproduce `{item.reproduction}`"
        for item in result.randomized_cases
    )
    if result.real_vbsp is not None:
        real_details = details["real_vbsp"]
        rows.extend(["", "## Optional real VBSP", "", f"`{result.real_vbsp.status.value}` — {real_details['message'] if isinstance(real_details, dict) else result.real_vbsp.message}"])
    present_classifications = set(result.issue_classifications)
    rows.extend(["", "## Classifications", "", "Product defects, environment issues, expected limitations, optional-tool gaps, harness failures, and non-reproduced observations are kept distinct.", ""])
    for classification in SyntheticIssueClassification:
        rows.append(
            f"- `{classification.value}`: {'recorded' if classification in present_classifications else 'none recorded'}"
        )
    rows.extend(["", "## Retained failure artifacts", "", f"{sum(bool(item.evidence_paths) for item in result.failure_matrix)} failure rows retained external evidence.", "", "## Artifacts", "", f"{len(result.artifacts)} recorded artifacts. Paths are relative to this synthetic run directory.", "", "Human testing is still required for usability and in-game validation."])
    markdown_path = report_dir / "synthetic-tester-report.md"
    markdown_path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    return json_path, markdown_path


def _archive_run(config: SyntheticTesterConfig) -> SyntheticTesterRunResult:
    archive = config.run_root / "release" / "terrain-generator-v2.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    prepare_archive(config.release_root, archive, overwrite=True)
    extraction = config.run_root / "release" / "extracted"
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(extraction, filter="data")
    candidates = [path for path in extraction.iterdir() if path.is_dir()]
    if len(candidates) != 1:
        raise RuntimeError("release archive extraction did not contain exactly one release root")
    extracted = candidates[0]
    manifest = extracted / "release" / "manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8"))["release_identifier"] != load_release_info(config.release_root).release_identifier:
        raise RuntimeError("extracted release manifest/version verification failed")
    log_root = config.run_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    # Run the public launcher diagnosis against the fresh archive before any
    # Python product import.  A missing archive-local environment is the
    # expected clean-tester starting point, not a product failure.
    doctor = subprocess.run(
        ["bash", str(extracted / "terrain.sh"), "--doctor"],
        cwd=extracted,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    doctor_log = log_root / "archive-doctor.log"
    doctor_log.write_text(doctor.stdout + doctor.stderr, encoding="utf-8", newline="\n")
    if doctor.returncode != 1 or "Project environment is missing" not in doctor.stdout:
        raise RuntimeError("fresh extracted release Doctor did not report its missing local environment")
    child_config = SyntheticTesterConfig(
        extracted,
        config.run_root,
        config.scenario,
        config.repeat,
        config.with_real_vbsp,
        config.random_cases,
        config.random_seed,
        config.command_options,
    )
    result = _inner_run(child_config)
    environment_scenario = SyntheticTesterScenario("clean-release-diagnosis", "First-run environment tester", "Fresh archive public Doctor diagnosis", True)
    environment_step = SyntheticTesterStepResult("doctor_missing_environment", SyntheticTestStatus.PASS, 0.0, "Archive launcher reported the expected missing local environment and setup path.", (doctor_log,))
    scenarios = (SyntheticTesterScenarioResult(environment_scenario, (environment_step,), SyntheticTestStatus.PASS), *result.scenarios)
    artifacts = (*result.artifacts, _artifact(config.run_root, doctor_log, environment_scenario.scenario_id, "launcher_log"))
    recommendation = _recommendation(scenarios, result.real_vbsp)
    return replace(
        result,
        scenarios=scenarios,
        artifacts=artifacts,
        recommendation=recommendation,
        release_mode="prepared_release_archive",
        command_options=config.command_options,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated Terrain Generator V2 synthetic external-tester scenarios")
    parser.add_argument("--scenario", choices=("quick", "full"), default="full")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--with-real-vbsp", action="store_true")
    parser.add_argument("--random-cases", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[1])
    command_options = tuple(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command_options)
    if (
        args.repeat < 1
        or args.repeat > 100
        or (args.random_cases is not None and not 1 <= args.random_cases <= 100)
    ):
        print("synthetic tester: invalid bounded repeat/random-cases value", file=sys.stderr)
        return 2
    root = args.release_root.resolve()
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="terrain-generator-v2-synthetic-"))
    if root == output or root in output.parents:
        print("synthetic tester: output must be outside the repository", file=sys.stderr)
        return 2
    random_cases = args.random_cases or 0
    random_seed = args.seed if random_cases else None
    if random_cases and random_seed is None:
        random_seed = 12345
    config = SyntheticTesterConfig(
        root,
        output,
        args.scenario,
        args.repeat,
        args.with_real_vbsp,
        random_cases,
        random_seed,
        command_options,
    )
    try:
        with _isolated_environment(output):
            result = _archive_run(config)
            json_path, markdown_path = write_reports(result, output)
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as error:
        print(f"Synthetic tester result: HARNESS_ERROR: {error}", file=sys.stderr)
        return 2
    print("Synthetic tester result")
    print(DISCLAIMER)
    print(f"Overall: {result.recommendation}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    if result.recommendation == "AUTOMATED_RC_FAIL":
        return 1
    if result.recommendation == "HARNESS_INCONCLUSIVE":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
