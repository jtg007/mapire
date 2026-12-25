"""Executable entry point for the Mapire desktop editor."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from PySide6.QtCore import QCoreApplication, QEvent, QLoggingCategory, QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from core.release_info import load_release_info, version_text

from .branding import mapire_icon
from .main_window import MainWindow
from .project_controller import ProjectController, new_project_state
from .theme import apply_theme


def _configure_windows_app_id(app_id: str) -> None:
    """Set the Windows AppUserModelID so taskbar pinning uses the Mapire icon."""

    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except (AttributeError, OSError):
        pass


def _configure_desktop_opengl() -> None:
    """Force Desktop OpenGL before QApplication creation (required for 3.3 Core on Windows)."""

    if QCoreApplication.instance() is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)


def _configure_linux_qt_logging() -> None:
    """Silence benign KDE Frameworks 6 KDirModel filter warnings in native file dialogs.

    User-supplied ``QT_LOGGING_RULES`` environment variables still take precedence in Qt.
    """

    if not sys.platform.startswith("linux"):
        return
    QLoggingCategory.setFilterRules("kf.kio.widgets.kdirmodel.warning=false")


def _run_smoke_check() -> int:
    """Bounded offline self-check used to verify source and frozen executables."""

    from dataclasses import replace

    from core import GridSampling, analyze_terrain, generate_terrain
    from core.native_backend import (
        configured_backend_mode,
        is_frozen_build,
        is_native_env_required,
        require_native_backend,
    )
    from source import SourceExportSettings, build_vmf_document

    if is_frozen_build() or is_native_env_required() or configured_backend_mode() == "native":
        require_native_backend()
        for cap in ("textures", "vmf_scan", "geometry", "spatial"):
            require_native_backend(capability=cap)

    release_info = load_release_info()
    state = new_project_state()
    terrain = generate_terrain(state, sampling=GridSampling(9, 7))
    state = replace(state, terrain_result=terrain)
    analysis = analyze_terrain(state, terrain, settings=state.terrain_analysis_settings)
    if analysis is None:
        raise RuntimeError("terrain analysis returned None")
    doc = build_vmf_document(
        state,
        terrain,
        SourceExportSettings(
            power=2,
            tiles_x=1,
            tiles_y=1,
            base_brush_depth_hu=max(1.0, terrain.max_height_hu - terrain.min_height_hu + 1.0),
            material="dev/dev_measuregeneric01",
        ),
    )
    if not doc.world.solids:
        raise RuntimeError("generated VMF document contained no world solids")

    _configure_desktop_opengl()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName(release_info.product_name)
    app.setApplicationVersion(release_info.release_identifier)
    app.setWindowIcon(mapire_icon())
    apply_theme(app)
    window = MainWindow(ProjectController(state))
    window.close()
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    print(f"{release_info.display_name} smoke check: PASS")
    return 0


def _parse_cli_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="mapire",
        description="Mapire -- Empires Source Engine procedural map generator & non-destructive VMF editor",
        add_help=True,
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print Mapire version metadata and exit.",
    )
    parser.add_argument(
        "--smoke-check",
        action="store_true",
        help="Run a bounded offline GUI/export self-check and exit.",
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Optional project (.json), Source map (.vmf), or compiled BSP (.bsp) to open on startup.",
    )
    return parser.parse_known_args(list(argv))


def _open_startup_file(window: MainWindow, raw_path: str) -> None:
    target = Path(raw_path)
    if not target.is_file():
        QMessageBox.warning(window, "File not found", f"Could not find file:\n{target}")
        return
    window.open_workspace_file(target, interactive_bsp=False, check_dirty=False)


def _configure_stdio_streams() -> None:
    """Guard stdout/stderr against cp1252 UnicodeEncodeError on Windows consoles."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_streams()
    cli_argv = sys.argv[1:] if argv is None else list(argv)
    args, qt_args = _parse_cli_args(cli_argv)

    if args.version:
        print(version_text())
        return 0
    if args.smoke_check:
        return _run_smoke_check()

    release_info = load_release_info()
    _configure_windows_app_id(f"{release_info.product_name}.Editor")
    _configure_desktop_opengl()
    _configure_linux_qt_logging()
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(release_info.product_name)
    app.setApplicationVersion(release_info.release_identifier)
    if sys.platform.startswith("linux"):
        app.setDesktopFileName("mapire")
    app.setWindowIcon(mapire_icon())
    apply_theme(app)
    window = MainWindow(
        ProjectController(new_project_state()),
        settings=QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "TerrainGeneratorV2", "editor"),
    )
    if args.file:
        _open_startup_file(window, args.file)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
