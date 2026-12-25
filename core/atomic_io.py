"""Layer-neutral cross-platform atomic file replacement, temp writers, and unlink retry.

Guarantees identical durability and permission semantics across Windows and Linux:
- On Windows: bounded retry with linear backoff when antivirus (Defender) or Explorer
  holds a brief sharing lock (``PermissionError`` / ``WinError 5, 32, 33``) during
  ``os.replace`` or ``Path.unlink``.
- On POSIX: normalizes permissions on freshly created ``0o600`` temporary files
  (``mkstemp`` / ``NamedTemporaryFile``) to ``0o644`` for new targets, or preserves
  the existing destination file's mode bits when overwriting.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from typing import Callable

_RETRYABLE_WINERRORS = frozenset({5, 32, 33})
SleepFn = Callable[[float], None]


def is_retryable_windows_lock(error: OSError) -> bool:
    """Return True when *error* looks like a transient Windows file-sharing lock."""

    if sys.platform != "win32":
        return False
    if isinstance(error, PermissionError):
        return True
    return getattr(error, "winerror", None) in _RETRYABLE_WINERRORS


def _apply_posix_target_mode(
    src_path: Path,
    dst_path: Path,
    *,
    default_posix_mode: int = 0o644,
    preserve_mode: bool = True,
) -> None:
    if sys.platform == "win32":
        return
    target_mode: int | None = None
    if preserve_mode:
        try:
            if dst_path.exists():
                target_mode = stat.S_IMODE(dst_path.stat().st_mode)
        except OSError:
            target_mode = None
    if target_mode is None:
        target_mode = default_posix_mode
    try:
        os.chmod(src_path, target_mode)
    except OSError:
        # Mounted non-POSIX filesystems (e.g. FAT/NTFS without chmod support) may reject chmod.
        pass


def atomic_replace(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    retries: int = 20,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.35,
    default_posix_mode: int = 0o644,
    preserve_mode: bool = True,
    sleep_fn: SleepFn | None = None,
) -> None:
    """Atomically replace *dst* with *src*, preserving/normalizing POSIX modes and retrying Windows locks."""

    src_path = Path(src)
    dst_path = Path(dst)
    _apply_posix_target_mode(
        src_path,
        dst_path,
        default_posix_mode=default_posix_mode,
        preserve_mode=preserve_mode,
    )

    attempts = max(1, int(retries))
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            os.replace(src_path, dst_path)
            return
        except OSError as error:
            last_error = error
            if attempt + 1 >= attempts or not is_retryable_windows_lock(error):
                raise
            delay = min(max_delay_s, base_delay_s * (attempt + 1))
            if sleep_fn is not None:
                sleep_fn(delay)
            else:
                time.sleep(delay)
    if last_error is not None:  # pragma: no cover - defensive
        raise last_error


def safe_unlink(
    path: str | os.PathLike[str],
    *,
    retries: int = 12,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.25,
    ignore_errors: bool = False,
    sleep_fn: SleepFn | None = None,
) -> bool:
    """Remove *path* if it exists, retrying transient Windows file locks."""

    target = Path(path)
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            target.unlink(missing_ok=True)
            return True
        except OSError as error:
            if attempt + 1 >= attempts or not is_retryable_windows_lock(error):
                if ignore_errors:
                    return False
                raise
            delay = min(max_delay_s, base_delay_s * (attempt + 1))
            if sleep_fn is not None:
                sleep_fn(delay)
            else:
                time.sleep(delay)
    return not target.exists()


def atomic_write_bytes(
    path: str | os.PathLike[str],
    data: bytes,
    *,
    create_parents: bool = True,
    fsync: bool = True,
    retries: int = 20,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.35,
    default_posix_mode: int = 0o644,
    preserve_mode: bool = True,
    sleep_fn: SleepFn | None = None,
) -> Path:
    """Atomically write *data* to *path* via unique sibling ``mkstemp`` + ``fsync`` + :func:`atomic_replace`."""

    target = Path(path)
    if create_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        atomic_replace(
            tmp_path,
            target,
            retries=retries,
            base_delay_s=base_delay_s,
            max_delay_s=max_delay_s,
            default_posix_mode=default_posix_mode,
            preserve_mode=preserve_mode,
            sleep_fn=sleep_fn,
        )
    except BaseException:
        safe_unlink(tmp_path, ignore_errors=True, sleep_fn=sleep_fn)
        raise
    return target


def atomic_write_text(
    path: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = "\n",
    create_parents: bool = True,
    fsync: bool = True,
    retries: int = 20,
    base_delay_s: float = 0.05,
    max_delay_s: float = 0.35,
    default_posix_mode: int = 0o644,
    preserve_mode: bool = True,
    sleep_fn: SleepFn | None = None,
) -> Path:
    """Atomically write *text* to *path* via unique sibling ``mkstemp`` + ``fsync`` + :func:`atomic_replace`."""

    target = Path(path)
    if create_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as stream:
            stream.write(text)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        atomic_replace(
            tmp_path,
            target,
            retries=retries,
            base_delay_s=base_delay_s,
            max_delay_s=max_delay_s,
            default_posix_mode=default_posix_mode,
            preserve_mode=preserve_mode,
            sleep_fn=sleep_fn,
        )
    except BaseException:
        safe_unlink(tmp_path, ignore_errors=True, sleep_fn=sleep_fn)
        raise
    return target


def prune_temp_capture_dirs(
    base_dir: str | os.PathLike[str],
    *,
    prefixes: tuple[str, ...] = ("capture_", "headless_"),
    keep_latest: int = 16,
    exclude: str | os.PathLike[str] | None = None,
) -> int:
    """Keep only the newest *keep_latest* auto-created capture directories under *base_dir* (cross-platform)."""

    root = Path(base_dir)
    if not root.is_dir():
        return 0
    keep = max(0, int(keep_latest))
    excl_resolved = Path(exclude).resolve() if exclude is not None else None
    candidates: list[tuple[int, str, Path]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.is_dir():
            continue
        if prefixes and not any(entry.name.startswith(p) for p in prefixes):
            continue
        try:
            resolved = entry.resolve()
        except OSError:
            resolved = entry
        if excl_resolved is not None and resolved == excl_resolved:
            continue
        try:
            mtime_ns = int(entry.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        candidates.append((mtime_ns, entry.name, entry))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    older_budget = max(0, keep - (1 if excl_resolved is not None else 0))
    removed = 0
    for _mtime, _name, target in candidates[older_budget:]:
        try:
            shutil.rmtree(target, ignore_errors=True)
            if not target.exists():
                removed += 1
        except OSError:
            pass
    return removed


__all__ = [
    "atomic_replace",
    "atomic_write_bytes",
    "atomic_write_text",
    "is_retryable_windows_lock",
    "prune_temp_capture_dirs",
    "safe_unlink",
]
