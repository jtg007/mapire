"""Four-layer architecture AST boundary tests (core / source / ui / tools).

Enforces the layer guardrails documented in ``AGENTS.md`` with zero exceptions:
- ``core/`` must stay completely free of Qt, OpenGL, ``srctools``, ``source/``,
  ``ui/``, ``tools/``, and legacy V1 modules.
- ``source/`` must never import ``ui/``, Qt/OpenGL, or ``tools/``.
- ``ui/`` must never import ``tools/``.
"""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORT_ROOTS = {
    "PySide6",
    "Qt",
    "vmflib",
    "pyqtgraph",
    "OpenGL",
    "srctools",
    "source",
    "src",
    "ui",
    "tools",
    "steam_paths",
    "terrain_pipeline",
    "qt_widgets",
    "compiler",
    "deployment",
}

SOURCE_FORBIDDEN_ROOTS = frozenset(
    {
        "PySide6",
        "Qt",
        "OpenGL",
        "qt_widgets",
        "ui",
        "tools",
    }
)

UI_FORBIDDEN_ROOTS = frozenset({"tools"})


def _import_root(module_name: str) -> str:
    return module_name.split(".", 1)[0]


def _collect_forbidden_imports(
    layer_dir: Path,
    forbidden_roots: set[str] | frozenset[str],
) -> set[tuple[str, str]]:
    """Return ``(repo_relative_posix_path, target_module)`` pairs matching ``forbidden_roots``."""

    violations: set[tuple[str, str]] = set()
    for source_path in sorted(layer_dir.rglob("*.py")):
        rel_path = source_path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _import_root(alias.name) in forbidden_roots:
                        violations.add((rel_path, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if _import_root(node.module) not in forbidden_roots:
                    continue
                if "." not in node.module:
                    for alias in node.names:
                        target = f"{node.module}.{alias.name}" if alias.name != "*" else node.module
                        violations.add((rel_path, target))
                else:
                    violations.add((rel_path, node.module))
    return violations


def test_core_has_no_forbidden_framework_or_v1_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "core", FORBIDDEN_IMPORT_ROOTS)
    assert not violations, f"core/ imports forbidden modules: {sorted(violations)}"


def test_source_has_no_ui_qt_or_tools_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "source", SOURCE_FORBIDDEN_ROOTS)
    assert not violations, f"source/ imports forbidden UI/Qt/GL/tools modules: {sorted(violations)}"


def test_ui_has_no_tools_imports() -> None:
    violations = _collect_forbidden_imports(REPO_ROOT / "ui", UI_FORBIDDEN_ROOTS)
    assert not violations, f"ui/ imports forbidden tools modules: {sorted(violations)}"
