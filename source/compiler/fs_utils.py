"""Cross-platform atomic file replacement, unlink retry, and compile-artifact cleanup.

On Windows, antivirus (Defender) and Explorer frequently hold brief sharing locks
(WinError 5 / 32 / 33) on freshly written 40-60 MB BSP/VMF/temp files. Centralizing
bounded retries here keeps compile, pakfile, export, and deploy paths reliable on
both Windows and Linux.
"""

from __future__ import annotations

from collections.abc import Mapping
import os  # kept as module attribute for monkeypatch compatibility in compiler tests
from pathlib import Path
import sys  # kept as module attribute for monkeypatch compatibility in compiler tests
import time  # kept as module attribute for monkeypatch compatibility in compiler tests

from core.atomic_io import (
    atomic_replace,
    atomic_write_bytes,
    atomic_write_text,
    is_retryable_windows_lock,
    safe_unlink,
)

_INTERMEDIATE_SUFFIXES = (".bsp", ".prt", ".lin", ".log")


def _points_inside_bundle(value: str, bundle_roots: tuple[str, ...]) -> bool:
    if not value or not bundle_roots:
        return False
    for entry in value.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned:
            continue
        for root in bundle_roots:
            if cleaned == root or cleaned.startswith(root + os.sep) or cleaned.startswith(root + "/"):
                return True
    return False


def clean_host_subprocess_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment sanitized for launching host tools from a Linux bundle.

    Inside a PyInstaller binary or Linux AppImage, ``LD_LIBRARY_PATH`` and Qt plugin
    paths point into the frozen bundle.  External host tools (``wine``, ``steam``,
    ``xdg-open``, ``hl2_linux``) must run with the host's original library search path
    to avoid glibc/OpenSSL/Qt ABI mismatches.
    """

    env = dict(os.environ if environ is None else environ)
    if sys.platform == "win32":
        return env

    is_frozen = bool(getattr(sys, "frozen", False))
    in_appimage = any(
        key in env
        for key in ("APPIMAGE", "APPDIR", "MAPIRE_ORIG_LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG")
    )
    if not is_frozen and not in_appimage:
        return env

    if "MAPIRE_ORIG_LD_LIBRARY_PATH" in env:
        orig_ld = env["MAPIRE_ORIG_LD_LIBRARY_PATH"]
        if orig_ld:
            env["LD_LIBRARY_PATH"] = orig_ld
        else:
            env.pop("LD_LIBRARY_PATH", None)
    elif "LD_LIBRARY_PATH_ORIG" in env:
        orig_ld = env["LD_LIBRARY_PATH_ORIG"]
        if orig_ld:
            env["LD_LIBRARY_PATH"] = orig_ld
        else:
            env.pop("LD_LIBRARY_PATH", None)
    elif is_frozen:
        env.pop("LD_LIBRARY_PATH", None)

    if "MAPIRE_ORIG_QT_PLUGIN_PATH" in env:
        orig_qt = env["MAPIRE_ORIG_QT_PLUGIN_PATH"]
        if orig_qt:
            env["QT_PLUGIN_PATH"] = orig_qt
        else:
            env.pop("QT_PLUGIN_PATH", None)

    bundle_roots = tuple(
        root.rstrip("/\\")
        for root in (
            str(getattr(sys, "_MEIPASS", "") or ""),
            str(env.get("APPDIR", "") or ""),
        )
        if root.strip()
    )
    for var in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "PYTHONHOME", "PYTHONPATH"):
        if var in env and _points_inside_bundle(env[var], bundle_roots):
            env.pop(var, None)

    return env


def cleanup_compile_artifacts(vmf_path: Path, *, strict_bsp: bool = False) -> None:
    """Remove stale intermediate compile artifacts for wrapper *vmf_path*.

    Cleans ``.bsp``, ``.prt``, ``.lin``, ``.log`` and any extensionless BSP output.
    When *strict_bsp* is True, an unremovable lock on ``.bsp`` raises ``OSError`` so
    callers can surface an actionable error instead of hitting ``output_bsp_exists``.
    """

    bsp_path = vmf_path.with_suffix(".bsp")
    safe_unlink(bsp_path, ignore_errors=not strict_bsp)
    for suffix in _INTERMEDIATE_SUFFIXES:
        if suffix == ".bsp":
            continue
        safe_unlink(vmf_path.with_suffix(suffix), ignore_errors=True)
    extensionless = vmf_path.with_suffix("")
    if extensionless != vmf_path and extensionless.is_file():
        safe_unlink(extensionless, ignore_errors=not strict_bsp)


__all__ = [
    "atomic_replace",
    "atomic_write_bytes",
    "atomic_write_text",
    "clean_host_subprocess_env",
    "cleanup_compile_artifacts",
    "is_retryable_windows_lock",
    "safe_unlink",
]
