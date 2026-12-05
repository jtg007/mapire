"""Cross-platform atomic file replacement, unlink retry, and compile-artifact cleanup.

On Windows, antivirus (Defender) and Explorer frequently hold brief sharing locks
(WinError 5 / 32 / 33) on freshly written 40-60 MB BSP/VMF/temp files. Centralizing
bounded retries here keeps compile, pakfile, export, and deploy paths reliable on
both Windows and Linux.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

_RETRYABLE_WINERRORS = frozenset({5, 32, 33})
_INTERMEDIATE_SUFFIXES = (".bsp", ".prt", ".lin", ".log")


def is_retryable_windows_lock(error: OSError) -> bool:
    """Return True when *error* looks like a transient Windows file-sharing lock."""

    if sys.platform != "win32":
        return False
    if isinstance(error, PermissionError):
        return True
    return getattr(error, "winerror", None) in _RETRYABLE_WINERRORS


def atomic_replace(
    src: Path,
    dst: Path,
    *,
    retries: int = 20,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.35,
) -> None:
    """Atomically replace *dst* with *src*, retrying transient Windows file locks."""

    attempts = max(1, int(retries))
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except OSError as error:
            last_error = error
            if attempt + 1 >= attempts or not is_retryable_windows_lock(error):
                raise
            delay = min(max_delay_s, base_delay_s * (attempt + 1))
            time.sleep(delay)
    if last_error is not None:  # pragma: no cover - defensive
        raise last_error


def safe_unlink(
    path: Path,
    *,
    retries: int = 12,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.25,
    ignore_errors: bool = False,
) -> bool:
    """Remove *path* if it exists, retrying transient Windows file locks.

    Returns True if the file is absent afterwards (deleted or already missing),
    or False if *ignore_errors* is True and removal still failed.
    """

    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError as error:
            if attempt + 1 >= attempts or not is_retryable_windows_lock(error):
                if ignore_errors:
                    return False
                raise
            delay = min(max_delay_s, base_delay_s * (attempt + 1))
            time.sleep(delay)
    return not path.exists()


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
    "cleanup_compile_artifacts",
    "is_retryable_windows_lock",
    "safe_unlink",
]
