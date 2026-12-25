#!/usr/bin/env python3
"""Graphify-backed fast test gate for rapid development iterations without losing safety.

Two-stage workflow:
- **Fast gate (default)**: discovers changed files via ``git diff`` (staged, unstaged, and
  untracked, or against ``--base``), traverses ``graphify-out/graph.json`` (with an AST
  fallback for brand-new or unindexed modules) to find directly and indirectly affected
  modules/tests, and **always** runs ``tests/test_core_boundaries.py`` plus all impacted
  target tests via ``pytest -n 4`` in seconds.
- **Full gate (``--full``)**: enforces the complete pre-completion suite (all 1,900+
  tests with ``pytest -n 4``, ``python -m tools.release_smoke``, and
  ``python -m ui --smoke-check``).

Usage::

    .venv/bin/python -m tools.fast_check
    .venv/bin/python -m tools.fast_check --dry-run
    .venv/bin/python -m tools.fast_check --base HEAD~1
    .venv/bin/python -m tools.fast_check core/terrain/mountain_fortress.py
    .venv/bin/python -m tools.fast_check --full
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_TEST = "tests/test_core_boundaries.py"
DEFAULT_GRAPH_REL = "graphify-out/graph.json"
DEFAULT_WORKERS = min(6, max(4, (os.cpu_count() or 4) // 2))
DEFAULT_DEPTH = 2
DEFAULT_HUB_FANOUT = 18
DEFAULT_HANG_TIMEOUT_SEC = 120

_DEPENDENCY_RELATIONS = frozenset(
    {
        "calls",
        "indirect_call",
        "imports",
        "imports_from",
        "inherits",
        "implements",
        "uses",
        "references",
        "re_exports",
    }
)
_IGNORED_ROOT_DIRS = frozenset(
    {".git", ".venv", ".pytest_cache", "__pycache__", "build", "dist", "graphify-out", "temp"}
)
_CODE_LAYERS = ("core", "source", "ui", "tools")


@dataclass(frozen=True)
class FastCheckPlan:
    """Deterministic resolution result for one fast-gate run."""

    changed_files: tuple[str, ...]
    affected_modules: tuple[str, ...]
    selected_tests: tuple[str, ...]
    used_graphify: bool
    graph_stale: bool
    graph_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed_files": list(self.changed_files),
            "affected_modules": list(self.affected_modules),
            "selected_tests": list(self.selected_tests),
            "used_graphify": self.used_graphify,
            "graph_stale": self.graph_stale,
            "graph_path": self.graph_path,
        }


def _normalize_rel_path(raw: str, root: Path) -> str | None:
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return None
    else:
        rel = cleaned.lstrip("./")
    if not rel or rel.startswith("../"):
        return None
    first = rel.split("/", 1)[0]
    if first in _IGNORED_ROOT_DIRS:
        return None
    return rel


def _run_git(root: Path, args: Sequence[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.returncode, proc.stdout
    except OSError:
        return 1, ""


def detect_changed_files(root: Path = REPO_ROOT, *, base_ref: str | None = None) -> tuple[str, ...]:
    """Return sorted POSIX-relative paths changed in the working tree or since ``base_ref``."""

    found: set[str] = set()
    if base_ref:
        rc, out = _run_git(root, ("diff", "--name-only", base_ref))
        if rc == 0:
            for line in out.splitlines():
                rel = _normalize_rel_path(line, root)
                if rel:
                    found.add(rel)
    else:
        for git_args in (
            ("diff", "--name-only"),
            ("diff", "--cached", "--name-only"),
            ("ls-files", "--others", "--exclude-standard"),
        ):
            rc, out = _run_git(root, git_args)
            if rc == 0:
                for line in out.splitlines():
                    rel = _normalize_rel_path(line, root)
                    if rel:
                        found.add(rel)
    return tuple(sorted(found))


def _load_graphify_index(
    root: Path,
    graph_rel: str = DEFAULT_GRAPH_REL,
) -> tuple[dict[str, str], dict[str, set[str]], dict[str, set[str]], bool, str | None]:
    """Load ``graphify-out/graph.json`` into symbol->file, file->symbols, and reverse edges."""

    graph_path = (root / graph_rel).resolve()
    if not graph_path.is_file():
        return {}, {}, {}, False, None
    try:
        payload = json.loads(graph_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, {}, {}, False, None

    node_file: dict[str, str] = {}
    file_nodes: dict[str, set[str]] = defaultdict(set)
    for node in payload.get("nodes", ()):
        nid = node.get("id")
        sf = node.get("source_file")
        if isinstance(nid, str) and isinstance(sf, str) and sf:
            norm = sf.replace("\\", "/")
            node_file[nid] = norm
            file_nodes[norm].add(nid)

    rev_edges: dict[str, set[str]] = defaultdict(set)
    for link in payload.get("links", ()):
        if link.get("relation") not in _DEPENDENCY_RELATIONS:
            continue
        src = link.get("source")
        tgt = link.get("target")
        if isinstance(src, str) and isinstance(tgt, str) and src != tgt:
            rev_edges[tgt].add(src)

    stale = False
    built_commit = payload.get("built_at_commit")
    if isinstance(built_commit, str) and built_commit:
        rc, head_out = _run_git(root, ("rev-parse", "HEAD"))
        if rc == 0 and head_out.strip() and head_out.strip() != built_commit.strip():
            stale = True

    return node_file, file_nodes, rev_edges, stale, str(graph_path)


def _extract_imports_and_symbols(py_path: Path) -> tuple[set[str], set[str]]:
    """Parse ``py_path`` once and return ``(imported_modules, imported_symbol_names)``."""

    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set(), set()
    mods: set[str] = set()
    syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module)
            for alias in node.names:
                if alias.name != "*":
                    syms.add(alias.name)
                    if node.module:
                        mods.add(f"{node.module}.{alias.name}")
    return mods, syms


def _extract_public_symbols(py_path: Path) -> set[str]:
    """Return top-level public classes, functions, and uppercase constants defined in ``py_path``."""

    if not py_path.is_file() or py_path.suffix != ".py":
        return set()
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                out.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_") and target.id.isupper():
                    out.add(target.id)
    return out


def _module_dotted_name(rel_posix: str) -> str | None:
    if not rel_posix.endswith(".py"):
        return None
    no_ext = rel_posix[:-3]
    if no_ext.endswith("/__init__"):
        no_ext = no_ext[: -len("/__init__")]
    return no_ext.replace("/", ".")


def _index_test_files(root: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    test_imports: dict[str, set[str]] = {}
    test_symbols: dict[str, set[str]] = {}
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return test_imports, test_symbols
    for path in sorted(tests_dir.glob("test_*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        mods, syms = _extract_imports_and_symbols(path)
        test_imports[rel] = mods
        test_symbols[rel] = syms
    return test_imports, test_symbols


def _ast_direct_importers(root: Path, target_dotted_names: set[str]) -> set[str]:
    """Fallback AST scan for direct importers when a file is new or missing from graphify."""

    if not target_dotted_names:
        return set()
    importers: set[str] = set()
    for layer in _CODE_LAYERS:
        layer_dir = root / layer
        if not layer_dir.is_dir():
            continue
        for py_path in layer_dir.rglob("*.py"):
            rel = py_path.relative_to(root).as_posix()
            mods, _ = _extract_imports_and_symbols(py_path)
            if any(
                mod == tgt or mod.startswith(f"{tgt}.")
                for tgt in target_dotted_names
                for mod in mods
            ):
                importers.add(rel)
    return importers


def resolve_affected_tests(
    changed_files: Sequence[str],
    *,
    root: Path = REPO_ROOT,
    graph_rel: str = DEFAULT_GRAPH_REL,
    depth: int = DEFAULT_DEPTH,
    hub_fanout: int = DEFAULT_HUB_FANOUT,
) -> FastCheckPlan:
    """Resolve directly & indirectly affected modules and pytest targets using graphify + AST."""

    root = Path(root).resolve()
    normalized_changed = tuple(
        sorted({rel for raw in changed_files if (rel := _normalize_rel_path(raw, root)) is not None})
    )
    node_file, file_nodes, rev_edges, graph_stale, graph_path = _load_graphify_index(root, graph_rel)
    used_graphify = graph_path is not None

    affected_modules: set[str] = set()
    direct_non_hub_modules: set[str] = set()
    selected_tests: set[str] = set()
    boundary_path = root / BOUNDARY_TEST
    if boundary_path.is_file():
        selected_tests.add(BOUNDARY_TEST)

    unindexed_dotted: set[str] = set()
    changed_code_files: list[str] = []

    def _file_fanout(rel_file: str) -> int:
        return sum(len(rev_edges.get(n, ())) for n in file_nodes.get(rel_file, ()))

    for rel in normalized_changed:
        if not rel.endswith(".py"):
            continue
        if rel.startswith("tests/test_"):
            if (root / rel).is_file():
                selected_tests.add(rel)
            continue
        if rel.startswith("tests/"):
            # Editing shared test helper/conftest affects tests importing it.
            changed_code_files.append(rel)
            continue
        affected_modules.add(rel)
        changed_code_files.append(rel)

        # 1) Reverse traversal through graphify knowledge graph (with mega-hub damping).
        seeds = set(file_nodes.get(rel, ()))
        if not seeds:
            dotted = _module_dotted_name(rel)
            if dotted:
                unindexed_dotted.add(dotted)
            continue
        visited = set(seeds)
        queue: deque[tuple[str, int]] = deque((nid, 0) for nid in seeds)
        while queue:
            nid, cur_d = queue.popleft()
            if cur_d >= depth:
                continue
            callers = rev_edges.get(nid, ())
            if cur_d > 0 and len(callers) > hub_fanout:
                continue
            for src in callers:
                if src in visited:
                    continue
                visited.add(src)
                sf = node_file.get(src, "")
                if not sf or not sf.endswith(".py"):
                    continue
                if sf.startswith("tests/test_"):
                    if (root / sf).is_file():
                        selected_tests.add(sf)
                    continue
                affected_modules.add(sf)
                if cur_d == 0 and not sf.endswith("/__init__.py") and _file_fanout(sf) <= hub_fanout * 3:
                    direct_non_hub_modules.add(sf)
                if not sf.endswith("/__init__.py"):
                    queue.append((src, cur_d + 1))

    # 2) AST fallback for newly added / unindexed Python files.
    if unindexed_dotted:
        ast_importers = _ast_direct_importers(root, unindexed_dotted)
        affected_modules.update(ast_importers)
        direct_non_hub_modules.update(m for m in ast_importers if not m.endswith("/__init__.py"))

    # 3) Fast AST import, re-exported symbol, and stem cross-check against tests/test_*.py.
    if changed_code_files or direct_non_hub_modules:
        test_imports, test_symbols = _index_test_files(root)
        # Match modules against changed files + non-hub direct importers (avoids pulling
        # every test when a leaf module is merely wired into generator.py or project_state.py).
        match_modules = {
            m
            for m in (*changed_code_files, *direct_non_hub_modules)
            if m.endswith(".py") and not m.endswith("/__init__.py")
        }
        dotted_targets = {d for m in match_modules if (d := _module_dotted_name(m))}
        # Public symbols come strictly from directly changed files to keep signal sharp.
        direct_symbols: set[str] = set()
        direct_stems: set[str] = set()
        for rel in changed_code_files:
            direct_symbols.update(_extract_public_symbols(root / rel))
            stem = Path(rel).stem
            if len(stem) >= 5 and stem != "__init__":
                direct_stems.add(stem)

        for test_rel, mods in test_imports.items():
            if any(mod in dotted_targets or any(mod.startswith(f"{t}.") for t in dotted_targets) for mod in mods):
                selected_tests.add(test_rel)
                continue
            if direct_symbols and (direct_symbols & test_symbols[test_rel]):
                selected_tests.add(test_rel)
                continue
            test_stem = Path(test_rel).stem
            if any(stem in test_stem for stem in direct_stems):
                selected_tests.add(test_rel)

    return FastCheckPlan(
        changed_files=normalized_changed,
        affected_modules=tuple(sorted(affected_modules)),
        selected_tests=tuple(sorted(selected_tests)),
        used_graphify=used_graphify,
        graph_stale=graph_stale,
        graph_path=graph_path,
    )


def _test_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def _run_step(label: str, cmd: Sequence[str], *, root: Path, env: dict[str, str]) -> int:
    print(f"\n==> {label}", flush=True)
    print(f"    {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    rc = int(subprocess.run(list(cmd), cwd=root, env=env, check=False).returncode)
    elapsed = time.perf_counter() - t0
    status = "PASS" if rc == 0 else f"FAIL (exit {rc})"
    print(f"<== {label}: {status} in {elapsed:.2f}s", flush=True)
    return rc


def run_full_gate(
    *,
    root: Path = REPO_ROOT,
    workers: int = DEFAULT_WORKERS,
    extra_pytest_args: Sequence[str] = (),
) -> int:
    """Execute the complete pre-completion gate: full pytest suite + release_smoke + ui smoke."""

    env = _test_env()
    steps: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            f"Full pytest suite (-n {workers}, worksteal)",
            (
                sys.executable,
                "-m",
                "pytest",
                "-n",
                str(max(1, int(workers))),
                "--dist",
                "worksteal",
                "-o",
                f"faulthandler_timeout={DEFAULT_HANG_TIMEOUT_SEC}",
                "-q",
                *extra_pytest_args,
            ),
        ),
        (
            "Release offline smoke (tools.release_smoke)",
            (sys.executable, "-m", "tools.release_smoke"),
        ),
        (
            "UI offscreen smoke (python -m ui --smoke-check)",
            (sys.executable, "-m", "ui", "--smoke-check"),
        ),
    )
    total_t0 = time.perf_counter()
    for label, cmd in steps:
        rc = _run_step(label, cmd, root=root, env=env)
        if rc != 0:
            return rc
    print(f"\nFULL GATE PASSED in {time.perf_counter() - total_t0:.2f}s", flush=True)
    return 0


def run_fast_gate(
    plan: FastCheckPlan,
    *,
    root: Path = REPO_ROOT,
    workers: int = DEFAULT_WORKERS,
    extra_pytest_args: Sequence[str] = (),
) -> int:
    """Run ``tests/test_core_boundaries.py`` plus all impacted target tests with ``pytest -n``."""

    if not plan.selected_tests:
        print("No tests selected to run.", flush=True)
        return 0
    env = _test_env()
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-n",
        str(max(1, int(workers))),
        "--dist",
        "worksteal",
        "-o",
        f"faulthandler_timeout={DEFAULT_HANG_TIMEOUT_SEC}",
        "-q",
        *plan.selected_tests,
        *extra_pytest_args,
    ]
    return _run_step(
        f"Fast gate ({len(plan.selected_tests)} test file(s), -n {workers})",
        cmd,
        root=root,
        env=env,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Graphify-backed fast development gate (or --full completion gate)."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional explicit changed file paths (defaults to git diff + untracked files).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the full 1,900+ pytest suite + tools.release_smoke + ui --smoke-check.",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Git ref to diff against (e.g. HEAD~1 or origin/main) instead of working tree.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help=f"Reverse traversal depth in graphify-out/graph.json (default: {DEFAULT_DEPTH}).",
    )
    parser.add_argument(
        "-n",
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"pytest-xdist worker count (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved modules and target tests without executing pytest.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output resolution plan as JSON (implies --dry-run unless combined with execution).",
    )
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    root = Path(args.root).resolve()
    if args.full:
        if args.dry_run or args.json:
            payload = {
                "mode": "full",
                "steps": [
                    f"pytest -n {args.workers} -q",
                    "python -m tools.release_smoke",
                    "python -m ui --smoke-check",
                ],
            }
            print(json.dumps(payload, indent=2) if args.json else payload)
            return 0
        return run_full_gate(root=root, workers=args.workers, extra_pytest_args=extra)

    changed = tuple(args.paths) if args.paths else detect_changed_files(root, base_ref=args.base)
    plan = resolve_affected_tests(changed, root=root, depth=max(1, int(args.depth)))

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
        if args.dry_run:
            return 0
    else:
        graph_note = "graphify" if plan.used_graphify else "AST fallback"
        if plan.graph_stale:
            graph_note += " (stale vs HEAD — run `graphify update .`)"
        print(
            f"fast_check [{graph_note}]: {len(plan.changed_files)} changed, "
            f"{len(plan.affected_modules)} affected module(s), "
            f"{len(plan.selected_tests)} test file(s)",
            flush=True,
        )
        for test_file in plan.selected_tests:
            print(f"  - {test_file}", flush=True)
        if args.dry_run:
            return 0

    return run_fast_gate(plan, root=root, workers=args.workers, extra_pytest_args=extra)


if __name__ == "__main__":
    raise SystemExit(main())
