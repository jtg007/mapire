"""Executable entry point for the Mapire desktop editor."""

from __future__ import annotations

import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from tools.release_info import load_release_info

from .branding import mapire_icon
from .main_window import MainWindow
from .project_controller import ProjectController, new_project_state
from .theme import apply_theme


def main() -> int:
    release_info = load_release_info()
    app = QApplication(sys.argv)
    app.setApplicationName(release_info.product_name)
    app.setApplicationVersion(release_info.release_identifier)
    app.setWindowIcon(mapire_icon())
    apply_theme(app)
    window = MainWindow(
        ProjectController(new_project_state()),
        settings=QSettings("TerrainGeneratorV2", "editor"),
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
