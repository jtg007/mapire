"""Fast local AST/static Windows-CI guardrail (runs in < 1s on Linux and Windows).

Catches common Windows CI regressions locally BEFORE pushing:
1. Missing explicit encoding (``utf-8`` / explicit deterministic encoding) on text file I/O
   (``open``, ``read_text``, ``write_text``, ``Path.open`` in text mode, ``os.fdopen`` in
   text mode) and ``mkstemp(text=True)`` across ``core/``, ``source/``, ``ui/``, ``tools/``,
   and ``tests/``.
2. Unsafe ``NamedTemporaryFile`` usage (missing ``delete=False`` or reopening ``.name``
   while the handle is still open -> ``WinError 32`` / ``PermissionError`` on Windows),
   unclosed ``PIL.Image.open`` / ``zipfile.ZipFile`` / ``open`` handles outside ``with``,
   and raw ``os.replace`` outside ``core/atomic_io.py``.
3. Unauthorized ``win32`` platform ``skipif`` / ``pytest.skip`` bandaids in ``tests/``
   and weakened CI workflow flags (missing ``PYTHONUTF8``, ``PYTHONFAULTHANDLER``,
   ``-ra --tb=short``, or ``continue-on-error`` / disabled xdist).
4. Missing deterministic ``.gitattributes`` LF/CRLF rules.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS: tuple[str, ...] = ("core", "source", "ui", "tools", "tests")
RUNTIME_AND_TOOL_ROOTS: frozenset[str] = frozenset({"core", "source", "ui", "tools"})

# Explicit, strictly reviewed allowlist of pure POSIX/Linux-only tests (shell scripts,
# PTY harness, POSIX chmod mode bits, or Linux AppDir symlinks). UI/OpenGL/I/O tests
# MUST NEVER be added here.
ALLOWED_POSIX_ONLY_WIN32_SKIPS: dict[tuple[str, str], str] = {
    (
        "tests/test_atomic_io.py",
        "test_atomic_replace_normalizes_0600_tempfiles_and_preserves_existing_posix_mode",
    ): "Verifies POSIX chmod 0o600/0o644 permission bits",
    (
        "tests/test_launcher_bootstrap.py",
        "<module>",
    ): "Exercises Linux bash script terrain.sh",
    (
        "tests/test_linux_packaging.py",
        "test_build_appimage_strips_host_gpu_libs_and_assembles_appdir",
    ): "Verifies Linux AppDir symlinks",
    (
        "tests/test_release_candidate.py",
        "test_quickstart_commands_are_present_in_launcher_help",
    ): "Exercises Linux bash script terrain.sh --help",
    (
        "tests/test_runtime_smoke.py",
        "<module>",
    ): "Exercises Linux srcds_run bash/PTY runtime smoke harness",
    (
        "tests/test_runtime_smoke_official.py",
        "<module>",
    ): "Exercises Linux srcds_run PTY control harness",
}

_NON_FILE_OPEN_RECEIVERS: frozenset[str] = frozenset(
    {
        "Image",
        "webbrowser",
        "gzip",
        "bz2",
        "lzma",
        "tarfile",
        "zipfile",
        "zf",
        "z",
        "archive",
        "pak",
        "vpk",
        "VPK",
        "bsp_zip",
        "dbm",
        "shelve",
        "urllib",
        "opener",
        "buf",
        "controller",
        "reopened",
        "self",
    }
)
_NON_FILE_OPEN_ATTR_RECEIVERS: frozenset[str] = frozenset(
    {"controller", "project_controller", "_workspace", "workspace"}
)
_TEXT_OPEN_MODES: frozenset[str] = frozenset({"r", "w", "a", "x", "r+", "w+", "a+", "rt", "wt", "at", "xt"})
_EXPLICIT_PORTABLE_ENCODINGS: frozenset[str] = frozenset(
    {"utf-8", "utf8", "utf-8-sig", "utf_8", "utf_8_sig", "ascii", "latin-1", "latin1", "iso-8859-1"}
)
_WIN_PLATFORM_TOKEN_RE = re.compile(r"\b(win32|windows|nt)\b", re.IGNORECASE)

# Fast literal pre-filters keep the full-repo guard well under 1 second while
# guaranteeing zero false negatives (every AST target contains at least one substring).
_TEXT_IO_TOKENS: tuple[str, ...] = ("read_text(", "write_text(", "open(", "fdopen(", "mkstemp(")
_HANDLE_TOKENS: tuple[str, ...] = ("NamedTemporaryFile(", "ZipFile(", "Image.open(", "os.replace(", "open(")
_SKIP_TOKENS: tuple[str, ...] = ("skipif(", ".skip(")


def _has_any_token(source: str, tokens: tuple[str, ...]) -> bool:
    return any(tok in source for tok in tokens)


@lru_cache(maxsize=1)
def _repo_python_sources() -> tuple[tuple[str, str], ...]:
    items: list[tuple[str, str]] = []
    for folder in SCAN_ROOTS:
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for py_path in sorted(base.rglob("*.py")):
            if py_path.is_file():
                rel = py_path.relative_to(REPO_ROOT).as_posix()
                items.append((rel, py_path.read_text(encoding="utf-8")))
    return tuple(items)


@lru_cache(maxsize=512)
def _parse_cached(rel: str, source: str) -> ast.Module:
    return ast.parse(source, filename=rel)


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kw_node(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _call_is_named_temporary_file(call: ast.Call) -> bool:
    fn = call.func
    return (isinstance(fn, ast.Name) and fn.id == "NamedTemporaryFile") or (
        isinstance(fn, ast.Attribute) and fn.attr == "NamedTemporaryFile"
    )


def _is_pure_path_capture(expr: ast.AST, var_name: str) -> bool:
    """Return True for benign ``p = var.name`` or ``p = Path(var.name)`` assignments."""

    if isinstance(expr, ast.Attribute) and expr.attr == "name" and isinstance(expr.value, ast.Name):
        return expr.value.id == var_name
    if isinstance(expr, ast.Call) and len(expr.args) == 1 and not expr.keywords:
        fn = expr.func
        is_path_ctor = (isinstance(fn, ast.Name) and fn.id in ("Path", "str")) or (
            isinstance(fn, ast.Attribute) and fn.attr == "Path"
        )
        if is_path_ctor:
            return _is_pure_path_capture(expr.args[0], var_name)
    return False


def scan_text_io_violations(rel: str, tree: ast.Module) -> list[str]:
    """Scan one parsed module for missing UTF-8/portable encoding or ``mkstemp(text=True)``."""

    violations: list[str] = []
    top_dir = rel.split("/", 1)[0]

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        enc_node = _kw_node(node, "encoding")
        has_encoding = enc_node is not None

        if isinstance(fn, ast.Attribute) and fn.attr in ("read_text", "write_text"):
            if not has_encoding:
                violations.append(f"{rel}:{node.lineno}: .{fn.attr}() missing explicit encoding='utf-8'")
            else:
                lit = _const_str(enc_node)
                if lit is not None and lit.lower() not in _EXPLICIT_PORTABLE_ENCODINGS and top_dir != "tests":
                    violations.append(f"{rel}:{node.lineno}: .{fn.attr}(encoding={lit!r}) uses non-portable encoding")
            continue

        if isinstance(fn, ast.Name) and fn.id == "open":
            mode_node = _kw_node(node, "mode") or (node.args[1] if len(node.args) >= 2 else None)
            mode_val = _const_str(mode_node)
            is_binary = mode_val is not None and "b" in mode_val
            if not is_binary and not has_encoding:
                violations.append(f"{rel}:{node.lineno}: open() in text mode missing explicit encoding='utf-8'")
            continue

        if isinstance(fn, ast.Attribute) and fn.attr == "open":
            if isinstance(fn.value, ast.Name) and fn.value.id in _NON_FILE_OPEN_RECEIVERS:
                continue
            if isinstance(fn.value, ast.Attribute) and fn.value.attr in _NON_FILE_OPEN_ATTR_RECEIVERS:
                continue
            mode_node = _kw_node(node, "mode") or (node.args[0] if len(node.args) >= 1 else None)
            mode_val = _const_str(mode_node)
            if mode_val is not None and "b" in mode_val:
                continue
            if mode_val is None or mode_val in _TEXT_OPEN_MODES:
                if not has_encoding:
                    violations.append(f"{rel}:{node.lineno}: .open() in text mode missing explicit encoding='utf-8'")
            continue

        if isinstance(fn, ast.Attribute) and fn.attr == "fdopen":
            mode_node = _kw_node(node, "mode") or (node.args[1] if len(node.args) >= 2 else None)
            mode_val = _const_str(mode_node)
            is_binary = mode_val is not None and "b" in mode_val
            if not is_binary and not has_encoding:
                violations.append(f"{rel}:{node.lineno}: os.fdopen() in text mode missing explicit encoding='utf-8'")
            if (
                top_dir in ("core", "source")
                and mode_val is not None
                and any(ch in mode_val for ch in "wax")
                and "b" not in mode_val
                and _kw_node(node, "newline") is None
            ):
                violations.append(f"{rel}:{node.lineno}: os.fdopen({mode_val!r}) missing explicit newline='\\n'")
            continue

        if (isinstance(fn, ast.Name) and fn.id == "mkstemp") or (
            isinstance(fn, ast.Attribute) and fn.attr == "mkstemp"
        ):
            text_kw = _kw_node(node, "text")
            if isinstance(text_kw, ast.Constant) and text_kw.value is True:
                violations.append(f"{rel}:{node.lineno}: mkstemp(text=True) breaks LF determinism on Windows")

    return violations


class _HandleVisitor(ast.NodeVisitor):
    """Single-pass AST visitor checking Windows file-handle & NamedTemporaryFile rules."""

    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.top_dir = rel.split("/", 1)[0]
        self.violations: list[str] = []
        self._in_with_item = False

    def visit_With(self, node: ast.With) -> None:  # noqa: N802 - ast API
        ntf_vars: list[str] = []
        for item in node.items:
            prev = self._in_with_item
            self._in_with_item = True
            self.visit(item.context_expr)
            self._in_with_item = prev
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
            if (
                isinstance(item.context_expr, ast.Call)
                and _call_is_named_temporary_file(item.context_expr)
                and isinstance(item.optional_vars, ast.Name)
            ):
                ntf_vars.append(item.optional_vars.id)

        for var_name in ntf_vars:
            captured_aliases: set[str] = set()
            for body_stmt in node.body:
                if (
                    isinstance(body_stmt, ast.Assign)
                    and len(body_stmt.targets) == 1
                    and isinstance(body_stmt.targets[0], ast.Name)
                    and _is_pure_path_capture(body_stmt.value, var_name)
                ):
                    captured_aliases.add(body_stmt.targets[0].id)
                    continue
                for inner in ast.walk(body_stmt):
                    if (
                        isinstance(inner, ast.Attribute)
                        and inner.attr == "name"
                        and isinstance(inner.value, ast.Name)
                        and inner.value.id == var_name
                    ):
                        self.violations.append(
                            f"{self.rel}:{inner.lineno}: using {var_name}.name while NamedTemporaryFile is still open (WinError 32 on Windows)"
                        )
                    elif (
                        captured_aliases
                        and isinstance(inner, ast.Name)
                        and isinstance(inner.ctx, ast.Load)
                        and inner.id in captured_aliases
                    ):
                        self.violations.append(
                            f"{self.rel}:{inner.lineno}: using captured temp path '{inner.id}' while NamedTemporaryFile is still open (WinError 32 on Windows)"
                        )
        for body_stmt in node.body:
            self.visit(body_stmt)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802 - ast API
        fn = node.func
        if _call_is_named_temporary_file(node):
            del_kw = _kw_node(node, "delete")
            if not (isinstance(del_kw, ast.Constant) and del_kw.value is False):
                self.violations.append(
                    f"{self.rel}:{node.lineno}: NamedTemporaryFile() must pass delete=False (and clean up after closing) for Windows safety"
                )
        if isinstance(fn, ast.Name) and fn.id == "open" and not self._in_with_item:
            self.violations.append(f"{self.rel}:{node.lineno}: open() must be managed inside a 'with' context manager")
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "open"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "Image"
            and not self._in_with_item
        ):
            self.violations.append(
                f"{self.rel}:{node.lineno}: Image.open() must be managed inside a 'with' block to release Windows file handles"
            )
        if (
            (isinstance(fn, ast.Name) and fn.id == "ZipFile")
            or (isinstance(fn, ast.Attribute) and fn.attr == "ZipFile")
        ) and not self._in_with_item:
            self.violations.append(
                f"{self.rel}:{node.lineno}: ZipFile() must be managed inside a 'with' block to prevent Windows file locks"
            )
        if (
            self.top_dir in RUNTIME_AND_TOOL_ROOTS
            and self.rel != "core/atomic_io.py"
            and isinstance(fn, ast.Attribute)
            and fn.attr == "replace"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "os"
        ):
            self.violations.append(
                f"{self.rel}:{node.lineno}: raw os.replace() forbidden outside core/atomic_io.py; use core.atomic_io.atomic_replace"
            )
        self.generic_visit(node)


def scan_handle_and_tempfile_violations(rel: str, tree: ast.Module) -> list[str]:
    """Scan one parsed module for Windows file-lock traps (NamedTemporaryFile, unclosed handles, raw os.replace)."""

    visitor = _HandleVisitor(rel)
    visitor.visit(tree)
    return visitor.violations


def scan_win32_skip_violations(rel: str, tree: ast.Module) -> list[str]:
    """Block unauthorized ``win32`` skipif / pytest.skip bandaids in ``tests/``."""

    if not rel.startswith("tests/") or rel == "tests/test_windows_ci_guard.py":
        return []
    violations: list[str] = []

    def _mentions_win_platform(expr: ast.AST) -> bool:
        return bool(_WIN_PLATFORM_TOKEN_RE.search(ast.unparse(expr)))

    def _check_skip_call(call: ast.Call, scope_name: str) -> None:
        fn = call.func
        is_skipif = (isinstance(fn, ast.Attribute) and fn.attr == "skipif") or (
            isinstance(fn, ast.Name) and fn.id == "skipif"
        )
        is_runtime_skip = isinstance(fn, ast.Attribute) and fn.attr == "skip" and (
            isinstance(fn.value, ast.Name) and fn.value.id == "pytest"
        )
        if not (is_skipif or is_runtime_skip):
            return
        cond_node = call.args[0] if call.args else _kw_node(call, "condition")
        if cond_node is None and is_runtime_skip:
            return
        if cond_node is not None and _mentions_win_platform(cond_node):
            if (rel, scope_name) not in ALLOWED_POSIX_ONLY_WIN32_SKIPS:
                violations.append(
                    f"{rel}:{call.lineno}: unauthorized Windows skip in '{scope_name}': {ast.unparse(call)}"
                )

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if "pytestmark" in targets:
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call):
                        _check_skip_call(sub, "<module>")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in stmt.decorator_list:
                if isinstance(dec, ast.Call):
                    _check_skip_call(dec, stmt.name)
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.If) and _mentions_win_platform(sub.test):
                    for inner in ast.walk(ast.Module(body=sub.body, type_ignores=[])):
                        if (
                            isinstance(inner, ast.Call)
                            and isinstance(inner.func, ast.Attribute)
                            and inner.func.attr == "skip"
                            and isinstance(inner.func.value, ast.Name)
                            and inner.func.value.id == "pytest"
                        ):
                            if (rel, stmt.name) not in ALLOWED_POSIX_ONLY_WIN32_SKIPS:
                                violations.append(
                                    f"{rel}:{inner.lineno}: unauthorized runtime win32 pytest.skip() in '{stmt.name}'"
                                )

    return violations


# ------------------------------------------------------------------ Repository Guard Tests


def test_all_python_text_io_specifies_explicit_utf8_encoding() -> None:
    """Every text file open/read_text/write_text/fdopen across the repo must specify UTF-8."""

    violations: list[str] = []
    for rel, source in _repo_python_sources():
        if not _has_any_token(source, _TEXT_IO_TOKENS):
            continue
        violations.extend(scan_text_io_violations(rel, _parse_cached(rel, source)))
    assert violations == [], "Windows UTF-8 / LF text-I/O guard violations:\n" + "\n".join(violations)


def test_named_temporary_file_and_file_handles_are_windows_safe() -> None:
    """NamedTemporaryFile, Image.open, ZipFile, open, and atomic replaces must avoid Windows locks."""

    violations: list[str] = []
    for rel, source in _repo_python_sources():
        if not _has_any_token(source, _HANDLE_TOKENS):
            continue
        violations.extend(scan_handle_and_tempfile_violations(rel, _parse_cached(rel, source)))
    assert violations == [], "Windows file-handle / tempfile guard violations:\n" + "\n".join(violations)


def test_no_forbidden_win32_skipif_bandaids_or_ci_workarounds() -> None:
    """Block unauthorized win32 skips in tests/ and enforce crash diagnostics & xdist in CI workflow."""

    violations: list[str] = []
    for rel, source in _repo_python_sources():
        if not rel.startswith("tests/") or not _has_any_token(source, _SKIP_TOKENS):
            continue
        if not _WIN_PLATFORM_TOKEN_RE.search(source):
            continue
        violations.extend(scan_win32_skip_violations(rel, _parse_cached(rel, source)))
    assert violations == [], "Forbidden Windows skipif bandaids detected:\n" + "\n".join(violations)

    # Every allowlisted entry must still correspond to a real file in the repository.
    for (rel_path, _scope), reason in ALLOWED_POSIX_ONLY_WIN32_SKIPS.items():
        assert (REPO_ROOT / rel_path).is_file(), f"Stale allowlist entry: {rel_path} ({reason})"

    workflow_path = REPO_ROOT / ".github" / "workflows" / "build.yml"
    workflow_text = workflow_path.read_text(encoding="utf-8")
    assert "continue-on-error: true" not in workflow_text, "continue-on-error bandaids are forbidden in CI"
    assert 'PYTHONUTF8: "1"' in workflow_text, "CI test workflow must enable PYTHONUTF8=1"
    assert 'PYTHONFAULTHANDLER: "1"' in workflow_text, "CI test workflow must enable PYTHONFAULTHANDLER=1"
    assert "-ra --tb=short" in workflow_text, "CI pytest invocations must use '-ra --tb=short' for clear diagnostics"
    assert "-n 2" in workflow_text or "-n 4" in workflow_text, "pytest-xdist parallelism must remain enabled on CI"


def test_gitattributes_enforces_deterministic_lf_and_windows_crlf() -> None:
    """Verify .gitattributes enforces LF for code/JSON/VMF fixtures and CRLF only for Windows scripts."""

    attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for required_rule in (
        "*.py text eol=lf",
        "*.json text eol=lf",
        "*.vmf text eol=lf",
        "*.vmt text eol=lf",
        "*.bat text eol=crlf",
        "*.ps1 text eol=crlf",
        "*.iss text eol=crlf",
        "graphify-out/graph.json merge=graphify",
    ):
        assert required_rule in attrs, f"Missing .gitattributes rule: {required_rule!r}"


def test_guard_helpers_catch_synthetic_windows_violations() -> None:
    """Self-test the AST guards against synthetic Windows traps so silent false negatives are impossible."""

    bad_io = ast.parse(
        "from pathlib import Path\n"
        "import tempfile\n"
        "Path('a.txt').read_text()\n"
        "Path('b.txt').write_text('hi')\n"
        "with open('c.txt', 'r') as f:\n    pass\n"
        "tempfile.mkstemp(text=True)\n"
    )
    io_hits = scan_text_io_violations("core/example.py", bad_io)
    assert len(io_hits) == 4

    bad_handles = ast.parse(
        "import os, tempfile, zipfile\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "with tempfile.NamedTemporaryFile() as fh:\n"
        "    p = Path(fh.name)\n"
        "    p.read_bytes()\n"
        "img = Image.open('x.png')\n"
        "zf = zipfile.ZipFile('a.zip')\n"
        "os.replace('a', 'b')\n"
    )
    handle_hits = scan_handle_and_tempfile_violations("source/example.py", bad_handles)
    assert len(handle_hits) == 5

    bad_skip = ast.parse(
        "import sys, pytest\n"
        "@pytest.mark.skipif(sys.platform == 'win32', reason='flaky on windows')\n"
        "def test_bad_ui():\n"
        "    assert True\n"
        "def test_bad_runtime_skip():\n"
        "    if sys.platform == 'win32':\n"
        "        pytest.skip('nope')\n"
    )
    skip_hits = scan_win32_skip_violations("tests/test_example_ui.py", bad_skip)
    assert len(skip_hits) == 2
