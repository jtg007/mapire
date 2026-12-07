"""Cross-platform atomic file replacement, unlink retry, and compile-artifact cleanup.

On Windows, antivirus (Defender) and Explorer frequently hold brief sharing locks
(WinError 5 / 32 / 33) on freshly written 40-60 MB BSP/VMF/temp files. Centralizing
bounded retries here keeps compile, pakfile, export, and deploy paths reliable on
both Windows and Linux.
"""

from __future__ import annotations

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
    "cleanup_compile_artifacts",
    "is_retryable_windows_lock",
    "safe_unlink",
]
