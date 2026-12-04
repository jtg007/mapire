from __future__ import annotations

import ast
from pathlib import Path


FORBIDDEN_IMPORT_ROOTS = {
    "PySide6",
    "Qt",
    "vmflib",
    "pyqtgraph",
    "OpenGL",
    "source",
    "src",
    "ui",
    "steam_paths",
    "terrain_pipeline",
    "qt_widgets",
    "compiler",
    "deployment",
}


def _import_root(module_name: str) -> str:
    return module_name.split(".", 1)[0]


def test_core_has_no_forbidden_framework_or_v1_imports() -> None:
    core_root = Path(__file__).parents[1] / "core"

    for source_path in sorted(core_root.rglob("*.py")):
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported = [node.module]
            else:
                continue
            forbidden = {_import_root(name) for name in imported} & FORBIDDEN_IMPORT_ROOTS
            assert not forbidden, f"{source_path} imports forbidden modules: {sorted(forbidden)}"
