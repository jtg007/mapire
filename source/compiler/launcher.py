"""Deterministic platform-aware launch policy for the V2 VBSP service."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import platform as _platform
import shutil
from typing import Sequence


class VBSPLaunchMode(str, Enum):
    """Resolved process mode for one VBSP invocation."""

    NATIVE = "native"
    WINE = "wine"
    EXPLICIT = "explicit"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class VBSPLaunchResolution:
    """Immutable launch decision shown by the GUI and copied into a request."""

    launcher: tuple[str, ...]
    mode: VBSPLaunchMode
    compiler_path: Path
    display_text: str
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None

    @property
    def available(self) -> bool:
        """Whether this resolution can be passed to the compile worker."""

        return self.mode is not VBSPLaunchMode.UNAVAILABLE

    @property
    def error(self) -> tuple[str, str] | None:
        """Return the structured unavailable reason, if there is one."""

        if self.diagnostic_code is None or self.diagnostic_message is None:
            return None
        return self.diagnostic_code, self.diagnostic_message


def _unavailable(compiler_path: Path, code: str, message: str) -> VBSPLaunchResolution:
    return VBSPLaunchResolution(
        launcher=(),
        mode=VBSPLaunchMode.UNAVAILABLE,
        compiler_path=compiler_path,
        display_text=f"Unavailable — {message}",
        diagnostic_code=code,
        diagnostic_message=message,
    )


def _is_windows_host(host_platform: str) -> bool:
    normalized = host_platform.strip().casefold()
    return normalized in {"windows", "win32", "cygwin", "msys"} or normalized.startswith("win")


def _compiler_is_windows_program(compiler_path: Path) -> bool:
    """Classify a compiler without starting it.

    A readable ``MZ`` header is the strongest local evidence.  The ``.exe``
    suffix remains a deliberate compatibility fallback because the existing
    Empires toolchain and its smoke fixtures use Windows-named files that may
    be represented by a test double without a PE payload.
    """

    try:
        with compiler_path.open("rb") as stream:
            signature = stream.read(2)
    except OSError:
        signature = b""
    if signature == b"MZ":
        return True
    if signature in {b"\x7fE", b"\xfe\xed", b"\xce\xfa", b"\xcf\xfa", b"\xca\xfe", b"\xbe\xba"}:
        return False
    return compiler_path.suffix.casefold() == ".exe"


def _launcher_executable_is_available(executable: str) -> bool:
    """Check only the launch executable; flags are intentionally opaque."""

    if not executable:
        return False
    if os.path.isabs(executable) or os.sep in executable or (os.altsep and os.altsep in executable):
        return Path(executable).is_file()
    return shutil.which(executable) is not None


def _normalize_launcher(configured_launcher: Sequence[str] | None) -> tuple[str, ...] | None:
    if configured_launcher is None:
        return None
    if isinstance(configured_launcher, (str, bytes)):
        return ()
    try:
        launcher = tuple(os.fspath(argument) for argument in configured_launcher)
    except (TypeError, ValueError):
        return ()
    if any(not argument for argument in launcher):
        return ()
    return launcher


def resolve_vbsp_launcher(
    compiler_path: Path,
    *,
    host_platform: str,
    configured_launcher: tuple[str, ...] | None = None,
    wine_executable: str | Path | None = None,
) -> VBSPLaunchResolution:
    """Resolve the shell-free launcher tuple for a selected VBSP executable.

    ``configured_launcher`` is an explicit override for advanced callers and
    is preserved byte-for-byte as an argument tuple after path-like values are
    converted with ``os.fspath``.  When it is omitted, Auto selects native
    execution on Windows and for native non-Windows binaries, or the first
    available ``wine``/``wine64`` command for a Windows compiler on a
    non-Windows host.
    """

    compiler_path = Path(compiler_path)
    if not compiler_path.is_file():
        return _unavailable(compiler_path, "compiler_missing", "the selected VBSP executable does not exist")

    launcher = _normalize_launcher(configured_launcher)
    if launcher == () and configured_launcher not in (None, ()):
        return _unavailable(compiler_path, "invalid_launcher", "the configured launcher must contain non-empty arguments")
    if launcher is not None:
        if launcher and not _launcher_executable_is_available(launcher[0]):
            return _unavailable(
                compiler_path,
                "launcher_unavailable",
                f"the configured launcher executable was not found: {launcher[0]}",
            )
        if not launcher:
            return VBSPLaunchResolution(launcher=(), mode=VBSPLaunchMode.NATIVE, compiler_path=compiler_path, display_text="Native")
        basename = Path(launcher[0]).name.casefold()
        mode = VBSPLaunchMode.WINE if basename in {"wine", "wine64", "wine-preloader"} else VBSPLaunchMode.EXPLICIT
        label = "Wine" if mode is VBSPLaunchMode.WINE else f"Explicit launcher — {launcher[0]}"
        return VBSPLaunchResolution(launcher=launcher, mode=mode, compiler_path=compiler_path, display_text=label)

    if _is_windows_host(host_platform) or not _compiler_is_windows_program(compiler_path):
        return VBSPLaunchResolution(launcher=(), mode=VBSPLaunchMode.NATIVE, compiler_path=compiler_path, display_text="Native")

    if wine_executable is not None:
        wine = os.fspath(wine_executable)
        if _launcher_executable_is_available(wine):
            return VBSPLaunchResolution(
                launcher=(wine,),
                mode=VBSPLaunchMode.WINE,
                compiler_path=compiler_path,
                display_text=f"Wine — {wine}",
            )
    else:
        for command in ("wine", "wine64"):
            # ``shutil.which`` already guarantees that the returned path is
            # executable.  Keeping the returned spelling also makes the
            # exact launcher visible and preserves deterministic test doubles.
            wine = shutil.which(command)
            if wine:
                return VBSPLaunchResolution(
                    launcher=(wine,),
                    mode=VBSPLaunchMode.WINE,
                    compiler_path=compiler_path,
                    display_text=f"Wine — {wine}",
                )
    return _unavailable(
        compiler_path,
        "wine_unavailable",
        "the selected VBSP executable is a Windows program, but no Wine launcher was found; install Wine or select a native compiler",
    )


def current_host_platform() -> str:
    """Return the host name through Python's platform API for UI adapters."""

    return _platform.system()


__all__ = [
    "VBSPLaunchMode",
    "VBSPLaunchResolution",
    "current_host_platform",
    "resolve_vbsp_launcher",
]
