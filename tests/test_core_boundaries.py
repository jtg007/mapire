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

SOURCE_SERVICE_MODULES: dict[str, str] = {
    "source/compile_job_runner.py": "PreparedCompileJob",
    "source/export_and_compile_service.py": "ExportAndCompileService",
    "source/vmf_scene_io_service.py": "VmfSceneIoService",
}

UI_APPLICATION_MODULES: dict[str, str] = {
    "ui/editor_session.py": "EditorSession",
    "ui/workspace_coordinator.py": "WorkspaceCoordinator",
    "ui/project_controller.py": "ProjectController",
    "ui/scene_controller.py": "SceneController",
    "ui/derived_view_cache.py": "DerivedViewCache",
}

ALLOWED_HEADLESS_UI_MODULES = frozenset(
    {
        "ui.derived_view_cache",
        "ui.editor_session",
        "ui.project_controller",
        "ui.scene_controller",
        "ui.tools",
        "ui.walkability_view",
        "ui.workspace_coordinator",
    }
)

UI_WIDGET_FORBIDDEN_TOKENS = (
    "main_window",
    "map_editor",
    "viewport_3d",
    "panel",
    "dock",
    "dialog",
    "widget",
    "worker",
    "inspector_ui",
    "map_overlay",
    "selection_context_bar",
    "tool_options_bar",
    "simple_mode",
    "notifications",
    "branding",
    "theme",
)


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


def _resolve_all_imports_in_file(source_path: Path) -> set[str]:
    """Resolve every absolute and package-relative import target inside *source_path*."""

    rel_parts = source_path.relative_to(REPO_ROOT).with_suffix("").parts
    pkg_parts = rel_parts[:-1]
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if not node.module:
                    continue
                targets.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        targets.add(f"{node.module}.{alias.name}")
            else:
                up = node.level - 1
                anchor = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
                base_parts = (*anchor, *node.module.split(".")) if node.module else anchor
                base_mod = ".".join(base_parts)
                if base_mod:
                    targets.add(base_mod)
                for alias in node.names:
                    if alias.name != "*":
                        candidate = f"{base_mod}.{alias.name}" if base_mod else alias.name
                        targets.add(candidate)
    return targets


def _defined_class_names(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def test_source_services_have_no_ui_qt_or_tools_imports() -> None:
    """ExportAndCompileService and VmfSceneIoService must stay 100% free of ui/PySide6/Qt/tools."""

    forbidden_roots = {"ui", "PySide6", "Qt", "QtWidgets", "QtCore", "QtGui", "OpenGL", "qt_widgets", "tools"}
    violations: list[tuple[str, str]] = []
    for rel_path, expected_cls in SOURCE_SERVICE_MODULES.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required service module: {rel_path}"
        assert expected_cls in _defined_class_names(path), f"{rel_path} must define {expected_cls}"
        for target in sorted(_resolve_all_imports_in_file(path)):
            if _import_root(target) in forbidden_roots:
                violations.append((rel_path, target))
    assert not violations, f"Source services import forbidden UI/Qt/tools modules: {violations}"


def test_editor_session_and_workspace_coordinator_have_no_qt_or_widget_imports() -> None:
    """EditorSession/WorkspaceCoordinator (and all headless UI sibling helpers) must stay free of Qt & widgets."""

    forbidden_roots = {"PySide6", "Qt", "QtWidgets", "QtCore", "QtGui", "QtOpenGL", "OpenGL", "qt_widgets", "tools"}
    violations: list[tuple[str, str]] = []

    for rel_path, expected_cls in UI_APPLICATION_MODULES.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required application module: {rel_path}"
        assert expected_cls in _defined_class_names(path), f"{rel_path} must define {expected_cls}"

    # Verify both the application layer modules and every module in ALLOWED_HEADLESS_UI_MODULES
    # so transitive widget/Qt coupling through a sibling helper is impossible.
    modules_to_audit = {
        *(REPO_ROOT / rel for rel in UI_APPLICATION_MODULES),
        *(REPO_ROOT / f"{mod.replace('.', '/')}.py" for mod in ALLOWED_HEADLESS_UI_MODULES),
    }
    for path in sorted(modules_to_audit):
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        for target in sorted(_resolve_all_imports_in_file(path)):
            root = _import_root(target)
            if root in forbidden_roots:
                violations.append((rel_path, target))
                continue
            if root == "ui":
                parts = target.split(".")
                if len(parts) == 1:
                    # Importing bare ``ui`` executes ``ui/__init__.py`` which pulls Qt panels!
                    violations.append((rel_path, target))
                    continue
                ui_submodule = f"ui.{parts[1]}"
                if ui_submodule not in ALLOWED_HEADLESS_UI_MODULES:
                    violations.append((rel_path, target))
                    continue
                if any(tok in parts[1] for tok in UI_WIDGET_FORBIDDEN_TOKENS):
                    violations.append((rel_path, target))
    assert not violations, (
        f"Headless EditorSession/WorkspaceCoordinator layer coupled to Qt or UI widgets: {violations}"
    )
