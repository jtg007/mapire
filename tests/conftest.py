"""Shared pytest hooks, hermetic xdist worker isolation, and deterministic Qt teardown."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import tempfile

import pytest

_WORKER_ISOLATION_ROOT: Path | None = None
_WORKER_QSETTINGS_DIR: Path | None = None
_CONFIGURED_QSETTINGS_DIR: Path | None = None

_ISOLATED_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("APPDATA", "appdata"),
    ("LOCALAPPDATA", "localappdata"),
    ("XDG_CONFIG_HOME", "xdg_config"),
    ("XDG_CACHE_HOME", "xdg_cache"),
    ("XDG_DATA_HOME", "xdg_data"),
    ("TMPDIR", "tmp"),
    ("TEMP", "tmp"),
    ("TMP", "tmp"),
)

_WIDGET_SHUTDOWN_HOOKS: tuple[str, ...] = (
    "_shutdown_background_workers",
    "shutdown",
    "shutdown_workers",
    "cleanup",
    "wait_for_shutdown",
    "wait_finished",
)


def pytest_configure(config: pytest.Config) -> None:
    """Enforce headless Qt offscreen mode and UTF-8 subprocess defaults before collection."""

    del config
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("PYTHONUTF8", "1")


def _configure_isolated_qsettings(settings_dir: Path | None = None) -> None:
    """Force Qt ``QSettings`` to INI format inside the worker-private directory."""

    global _CONFIGURED_QSETTINGS_DIR
    target_dir = settings_dir if settings_dir is not None else _WORKER_QSETTINGS_DIR
    if target_dir is None or "PySide6.QtCore" not in sys.modules:
        return
    if _CONFIGURED_QSETTINGS_DIR == target_dir:
        return
    from PySide6.QtCore import QSettings

    target_dir.mkdir(parents=True, exist_ok=True)
    path_str = str(target_dir)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for fmt in (QSettings.Format.IniFormat, QSettings.Format.NativeFormat):
        QSettings.setPath(fmt, QSettings.Scope.UserScope, path_str)
        QSettings.setPath(fmt, QSettings.Scope.SystemScope, path_str)
    _CONFIGURED_QSETTINGS_DIR = target_dir


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Ensure lazily-imported ``PySide6.QtCore`` always inherits worker ``QSettings`` isolation."""

    del item
    _configure_isolated_qsettings()


def _snapshot_top_level_ids() -> frozenset[int]:
    if "PySide6.QtWidgets" not in sys.modules:
        return frozenset()
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return frozenset()
    return frozenset(id(widget) for widget in app.topLevelWidgets())


def _invoke_widget_shutdown_hooks(widget: object) -> None:
    """Invoke any idempotent worker/GL/timer shutdown hooks before closing a top-level widget."""

    for hook_name in _WIDGET_SHUTDOWN_HOOKS:
        hook = getattr(widget, hook_name, None)
        if callable(hook):
            try:
                hook()
            except RuntimeError:
                pass


def cleanup_qt_top_level_widgets(*, exclude_ids: frozenset[int] = frozenset()) -> None:
    """Close, shut down, ``deleteLater()``, and flush ``DeferredDelete`` for top-level Qt widgets.

    Prevents closed ``MainWindow`` trees (~1,300 widgets each), active ``QTimer``s,
    background ``QThread``s, and offscreen GL handles from accumulating or crashing
    C++ destructors across ``pytest-xdist`` worker lifetimes without setting
    ``WA_DeleteOnClose`` on the production ``MainWindow``.
    """

    if "PySide6.QtWidgets" not in sys.modules:
        return
    import shiboken6
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    widgets = [
        widget
        for widget in list(app.topLevelWidgets())
        if id(widget) not in exclude_ids and shiboken6.isValid(widget)
    ]
    # Close child top-level dialogs before their parent windows, and only call deleteLater()
    # on widgets whose parent is not also being deleted (avoids double DeferredDelete on Windows Qt 6.12).
    scheduled_ids = {id(w) for w in widgets}
    ordered = sorted(widgets, key=lambda w: 0 if w.parent() is not None else 1)
    for widget in ordered:
        if not shiboken6.isValid(widget):
            continue
        if hasattr(widget, "_confirm_discard_if_dirty"):
            try:
                widget._confirm_discard_if_dirty = lambda: True
            except (AttributeError, TypeError):
                pass
        _invoke_widget_shutdown_hooks(widget)
        if not shiboken6.isValid(widget):
            continue
        try:
            widget.close()
        except RuntimeError:
            pass
        if shiboken6.isValid(widget):
            parent = widget.parent()
            if parent is None or id(parent) not in scheduled_ids:
                widget.deleteLater()
    if not exclude_ids:
        for window in list(app.topLevelWindows()):
            if shiboken6.isValid(window):
                try:
                    window.close()
                except RuntimeError:
                    pass
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    gc.collect()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def worker_isolation_root() -> Path | None:
    """Return the active per-worker isolated root directory, if initialized."""

    return _WORKER_ISOLATION_ROOT


@pytest.fixture(scope="session", autouse=True)
def _isolate_xdist_worker_environment(tmp_path_factory: pytest.TempPathFactory):
    """Isolate AppData/XDG caches, temp dir, and ``QSettings`` strictly per xdist worker."""

    global _WORKER_ISOLATION_ROOT, _WORKER_QSETTINGS_DIR, _CONFIGURED_QSETTINGS_DIR
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "main")
    worker_root = tmp_path_factory.mktemp(f"worker_env_{worker_id}")
    qsettings_dir = worker_root / "qsettings"
    qsettings_dir.mkdir(parents=True, exist_ok=True)

    previous_env: dict[str, str | None] = {}
    for env_key, subdir_name in _ISOLATED_ENV_VARS:
        subdir = worker_root / subdir_name
        subdir.mkdir(parents=True, exist_ok=True)
        previous_env[env_key] = os.environ.get(env_key)
        os.environ[env_key] = str(subdir)

    previous_tempdir = tempfile.tempdir
    tempfile.tempdir = str(worker_root / "tmp")
    _WORKER_ISOLATION_ROOT = worker_root
    _WORKER_QSETTINGS_DIR = qsettings_dir
    _CONFIGURED_QSETTINGS_DIR = None
    _configure_isolated_qsettings(qsettings_dir)

    try:
        yield worker_root
    finally:
        # Drain all remaining Qt widgets/threads before worker teardown and Python atexit.
        cleanup_qt_top_level_widgets()
        tempfile.tempdir = previous_tempdir
        for env_key, previous_value in previous_env.items():
            if previous_value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = previous_value
        _WORKER_ISOLATION_ROOT = None
        _WORKER_QSETTINGS_DIR = None
        _CONFIGURED_QSETTINGS_DIR = None


@pytest.fixture(autouse=True)
def _preserve_working_directory():
    """Restore process CWD after each test so ``os.chdir`` cannot leak across tests."""

    original_cwd = Path.cwd()
    yield
    if Path.cwd() != original_cwd and original_cwd.is_dir():
        os.chdir(original_cwd)


@pytest.fixture(autouse=True)
def _cleanup_qt_widgets_after_test():
    _configure_isolated_qsettings()
    before_ids = _snapshot_top_level_ids()
    yield
    _configure_isolated_qsettings()
    cleanup_qt_top_level_widgets(exclude_ids=before_ids)


@pytest.fixture(scope="module", autouse=True)
def _cleanup_qt_widgets_after_module():
    before_ids = _snapshot_top_level_ids()
    yield
    cleanup_qt_top_level_widgets(exclude_ids=before_ids)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Final Qt widget/event flush prior to worker interpreter exit (prevents Windows C++ exit AV)."""

    del session, exitstatus
    cleanup_qt_top_level_widgets()
