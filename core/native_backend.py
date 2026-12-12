"""Central backend dispatcher & diagnostics for the native Rust extension (`mapire_native`).

Controls backend selection via ``MAPIRE_BACKEND``:
- ``auto`` (default): uses ``mapire_native`` when installed and ABI-compatible;
  falls back to the pure-Python/NumPy reference in source checkouts.
- ``native``: requires ``mapire_native`` and raises :class:`NativeBackendUnavailableError`
  if missing or incompatible.
- ``python``: forces the pure-Python/NumPy reference (for parity testing and
  source-checkout debugging).

Hard release invariant (no silent fallback in packaged builds):
- In frozen builds (``sys.frozen`` — PyInstaller ``.exe`` / Linux ``AppImage``) or
  when ``MAPIRE_REQUIRE_NATIVE=1`` is set, missing or ABI-incompatible ``mapire_native``
  always fails hard instead of silently falling back to Python.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
import sys
from types import ModuleType
from typing import Literal

BackendMode = Literal["auto", "native", "python"]
ActiveBackend = Literal["native", "python"]

BACKEND_ENV_VAR = "MAPIRE_BACKEND"
REQUIRE_NATIVE_ENV_VAR = "MAPIRE_REQUIRE_NATIVE"
NATIVE_MODULE_NAME = "mapire_native"
EXPECTED_ABI_VERSION = 1

_VALID_MODES: frozenset[str] = frozenset({"auto", "native", "python"})
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class NativeBackendUnavailableError(ImportError):
    """Raised when ``mapire_native`` is required but unavailable or ABI-incompatible."""


@dataclass(frozen=True)
class NativeModuleProbe:
    """Cached low-level probe result for importing and validating ``mapire_native``."""

    module: ModuleType | None
    version: str | None
    abi_version: int | None
    abi_compatible: bool
    capabilities: tuple[str, ...]
    profile: str | None
    error: str | None


_CACHED_PROBE: NativeModuleProbe | None = None


def reset_native_backend_cache() -> None:
    """Clear the cached module probe (intended for tests toggling import state)."""

    global _CACHED_PROBE
    _CACHED_PROBE = None


def is_frozen_build() -> bool:
    """Return True when running inside a packaged PyInstaller / AppImage bundle."""

    return bool(getattr(sys, "frozen", False))


def is_native_env_required() -> bool:
    """Return True when ``MAPIRE_REQUIRE_NATIVE`` is enabled in the environment."""

    raw = os.environ.get(REQUIRE_NATIVE_ENV_VAR, "").strip().lower()
    return raw in _TRUTHY_VALUES


def configured_backend_mode() -> BackendMode:
    """Return the normalized ``MAPIRE_BACKEND`` setting (``auto``, ``native``, or ``python``)."""

    raw = os.environ.get(BACKEND_ENV_VAR, "auto").strip().lower()
    if not raw:
        return "auto"
    if raw not in _VALID_MODES:
        raise ValueError(
            f"Invalid {BACKEND_ENV_VAR}={raw!r}; expected one of 'auto', 'native', or 'python'."
        )
    return raw  # type: ignore[return-value]


def _probe_native_module() -> NativeModuleProbe:
    global _CACHED_PROBE
    if _CACHED_PROBE is not None:
        return _CACHED_PROBE

    try:
        mod = importlib.import_module(NATIVE_MODULE_NAME)
    except Exception as exc:
        probe = NativeModuleProbe(
            module=None,
            version=None,
            abi_version=None,
            abi_compatible=False,
            capabilities=(),
            profile=None,
            error=f"{type(exc).__name__}: {exc}",
        )
        _CACHED_PROBE = probe
        return probe

    version_raw = getattr(mod, "__version__", None)
    version = str(version_raw) if version_raw is not None else None

    abi_raw = getattr(mod, "ABI_VERSION", None)
    abi_version = int(abi_raw) if isinstance(abi_raw, int) and not isinstance(abi_raw, bool) else None
    abi_ok = abi_version == EXPECTED_ABI_VERSION

    caps_raw = getattr(mod, "CAPABILITIES", ())
    capabilities = tuple(str(item) for item in caps_raw) if isinstance(caps_raw, (tuple, list)) else ()

    profile_raw = getattr(mod, "BUILD_PROFILE", None)
    profile = str(profile_raw) if profile_raw is not None else None

    error: str | None = None
    if not abi_ok:
        error = (
            f"{NATIVE_MODULE_NAME} ABI mismatch: found ABI_VERSION={abi_version!r}, "
            f"expected {EXPECTED_ABI_VERSION}"
        )
    else:
        self_test = getattr(mod, "self_test", None)
        if not callable(self_test):
            abi_ok = False
            error = f"{NATIVE_MODULE_NAME} is missing required self_test() entrypoint"
        else:
            try:
                ok = bool(self_test())
            except Exception as exc:
                ok = False
                error = f"{NATIVE_MODULE_NAME}.self_test() raised {type(exc).__name__}: {exc}"
            if not ok:
                abi_ok = False
                if error is None:
                    error = f"{NATIVE_MODULE_NAME}.self_test() returned False"

    probe = NativeModuleProbe(
        module=mod if abi_ok else None,
        version=version,
        abi_version=abi_version,
        abi_compatible=abi_ok,
        capabilities=capabilities,
        profile=profile,
        error=error,
    )
    _CACHED_PROBE = probe
    return probe


def _format_unavailable_message(probe: NativeModuleProbe, *, reason_prefix: str) -> str:
    detail = probe.error or "module could not be loaded"
    return (
        f"{reason_prefix}: {detail}. "
        f"Build/install native/mapire_native (e.g. `./terrain.sh --build-native` on Linux or "
        f"`.\\terrain.ps1 -BuildNative` on Windows)."
    )


def load_native_module(*, required: bool = False) -> ModuleType | None:
    """Return the validated ``mapire_native`` module if active, or ``None`` for Python fallback.

    Raises :class:`NativeBackendUnavailableError` whenever native execution is required
    (``required=True``, ``MAPIRE_BACKEND=native``, ``MAPIRE_REQUIRE_NATIVE=1``, or
    packaged ``sys.frozen`` builds under non-explicit-python mode).
    """

    mode = configured_backend_mode()
    frozen = is_frozen_build()
    env_required = is_native_env_required()

    if mode == "python":
        if required or frozen or env_required:
            raise NativeBackendUnavailableError(
                f"Native backend is required (required={required}, frozen={frozen}, "
                f"{REQUIRE_NATIVE_ENV_VAR}={env_required}), but {BACKEND_ENV_VAR}='python' was requested."
            )
        return None

    strict = required or mode == "native" or frozen or env_required
    probe = _probe_native_module()
    if probe.module is not None:
        return probe.module
    if strict:
        prefix = (
            "Packaged Mapire build requires mapire_native"
            if frozen
            else f"Native backend required ({BACKEND_ENV_VAR}={mode})"
        )
        raise NativeBackendUnavailableError(_format_unavailable_message(probe, reason_prefix=prefix))
    return None


def require_native_backend(*, capability: str | None = None) -> ModuleType:
    """Enforce that ``mapire_native`` is loaded, ABI-valid, and provides optional *capability*."""

    mod = load_native_module(required=True)
    assert mod is not None
    if capability is not None:
        probe = _probe_native_module()
        if capability not in probe.capabilities or not hasattr(mod, capability):
            raise NativeBackendUnavailableError(
                f"{NATIVE_MODULE_NAME} v{probe.version} (ABI v{probe.abi_version}) "
                f"does not expose required capability {capability!r} "
                f"(available: {probe.capabilities!r})."
            )
    return mod


def get_native_submodule(name: str, *, required: bool = False) -> ModuleType | None:
    """Return a compiled submodule of ``mapire_native`` (e.g. ``'textures'``) or ``None``."""

    mod = load_native_module(required=required)
    if mod is None:
        return None
    sub = getattr(mod, name, None)
    if sub is None:
        if required or configured_backend_mode() == "native":
            raise NativeBackendUnavailableError(
                f"{NATIVE_MODULE_NAME} is loaded but does not provide submodule {name!r}."
            )
        return None
    return sub


def active_native_backend(*, capability: str | None = None) -> ActiveBackend:
    """Return ``'native'`` when ``mapire_native`` (and optional *capability*) is active, else ``'python'``."""

    if capability is None:
        return "native" if load_native_module(required=False) is not None else "python"
    return "native" if get_native_submodule(capability, required=False) is not None else "python"


def native_backend_diagnostics() -> dict[str, object]:
    """Return a read-only diagnostic snapshot of native backend status, ABI, and capabilities."""

    frozen = is_frozen_build()
    env_required = is_native_env_required()
    mode_error: str | None = None
    try:
        mode: str = configured_backend_mode()
    except ValueError as exc:
        mode = os.environ.get(BACKEND_ENV_VAR, "").strip() or "invalid"
        mode_error = str(exc)

    probe = _probe_native_module()
    available = probe.module is not None
    active: ActiveBackend = "native" if (mode != "python" and available and mode_error is None) else "python"
    native_required = frozen or env_required or mode == "native"

    status: str
    if mode_error is not None:
        status = "broken"
    elif mode == "python":
        status = "disabled_by_env"
    elif available:
        status = "ok"
    elif probe.version is not None or (probe.error and "ModuleNotFoundError" not in probe.error):
        status = "broken"
    else:
        status = "missing"

    return {
        "module": NATIVE_MODULE_NAME,
        "status": status,
        "active_backend": active,
        "configured_mode": mode,
        "frozen": frozen,
        "native_required": native_required,
        "available": available,
        "version": probe.version,
        "abi_version": probe.abi_version,
        "expected_abi_version": EXPECTED_ABI_VERSION,
        "abi_compatible": probe.abi_compatible,
        "capabilities": probe.capabilities,
        "profile": probe.profile,
        "error": mode_error or probe.error,
    }


__all__ = [
    "ActiveBackend",
    "BACKEND_ENV_VAR",
    "BackendMode",
    "EXPECTED_ABI_VERSION",
    "NATIVE_MODULE_NAME",
    "NativeBackendUnavailableError",
    "NativeModuleProbe",
    "REQUIRE_NATIVE_ENV_VAR",
    "active_native_backend",
    "configured_backend_mode",
    "get_native_submodule",
    "is_frozen_build",
    "is_native_env_required",
    "load_native_module",
    "native_backend_diagnostics",
    "require_native_backend",
    "reset_native_backend_cache",
]
