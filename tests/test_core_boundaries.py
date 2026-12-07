"""Four-layer architecture AST boundary tests (core / source / ui / tools).

Enforces the layer guardrails documented in ``AGENTS.md``:
- ``core/`` must stay completely free of Qt, OpenGL, ``srctools``, ``source/``,
  ``ui/``, ``tools/``, and legacy V1 modules.
- ``source/`` must never import ``ui/``, Qt/OpenGL, or ``tools/``.
- ``ui/`` must never import ``tools/``.

For the 3 pre-existing ``tools`` imports scheduled for removal in Stage 4
(``AUDIT_REPORT.md``), an explicit temporary ratchet allowlist permits ONLY
those exact edges and fails immediately on any new violation or stale entry.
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

SOURCE_STRICT_FORBIDDEN_ROOTS = frozenset(
    {
        "PySide6",
        "Qt",
        "OpenGL",
        "qt_widgets",
        "ui",
    }
)

# Temporary Stage-2 ratchet allowlist for pre-existing cross-layer `tools`
# imports. Zero new violations are permitted; Stage 4 eliminates these 3 legacy
# edges and removes this allowlist entirely (see AUDIT_REPORT.md Stage 2 & 4).
LEGACY_SOURCE_TOOLS_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("source/deployment/service.py", "tools.runtime_smoke"),
    }
)

LEGACY_UI_TOOLS_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("ui/app.py", "tools.release_info"),
        ("ui/main_window.py", "tools.release_info"),
    }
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


def test_source_has_no_ui_qt_or_new_tools_imports() -> None:
    strict_violations = _collect_forbidden_imports(REPO_ROOT / "source", SOURCE_STRICT_FORBIDDEN_ROOTS)
    assert not strict_violations, f"source/ imports forbidden UI/Qt/GL modules: {sorted(strict_violations)}"

    tools_imports = _collect_forbidden_imports(REPO_ROOT / "source", frozenset({"tools"}))
    unexpected = tools_imports - LEGACY_SOURCE_TOOLS_ALLOWLIST
    assert not unexpected, f"source/ introduced forbidden tools imports: {sorted(unexpected)}"
    stale = LEGACY_SOURCE_TOOLS_ALLOWLIST - tools_imports
    assert not stale, f"Remove resolved entries from LEGACY_SOURCE_TOOLS_ALLOWLIST: {sorted(stale)}"


def test_ui_has_no_new_tools_imports() -> None:
    tools_imports = _collect_forbidden_imports(REPO_ROOT / "ui", frozenset({"tools"}))
    unexpected = tools_imports - LEGACY_UI_TOOLS_ALLOWLIST
    assert not unexpected, f"ui/ introduced forbidden tools imports: {sorted(unexpected)}"
    stale = LEGACY_UI_TOOLS_ALLOWLIST - tools_imports
    assert not stale, f"Remove resolved entries from LEGACY_UI_TOOLS_ALLOWLIST: {sorted(stale)}"


def test_stage4_boundary_ratchet_is_capped_to_three_legacy_edges() -> None:
    total_legacy = LEGACY_SOURCE_TOOLS_ALLOWLIST | LEGACY_UI_TOOLS_ALLOWLIST
    assert len(total_legacy) == 3
