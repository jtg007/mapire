"""Tests for core.native_backend dispatcher, ABI/frozen enforcement, and CI/packaging guards."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core import native_backend as nb

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_native_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nb.BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv(nb.REQUIRE_NATIVE_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    nb.reset_native_backend_cache()
    yield
    nb.reset_native_backend_cache()


def test_backend_mode_parsing_and_invalid_env_value(monkeypatch: pytest.MonkeyPatch) -> None:
    assert nb.configured_backend_mode() == "auto"

    for raw, expected in (("AUTO", "auto"), ("native", "native"), (" Python ", "python"), ("", "auto")):
        monkeypatch.setenv(nb.BACKEND_ENV_VAR, raw)
        assert nb.configured_backend_mode() == expected

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "cuda")
    with pytest.raises(ValueError, match="MAPIRE_BACKEND"):
        nb.configured_backend_mode()


def test_source_checkout_auto_falls_back_cleanly_when_native_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(_name: str):
        raise ModuleNotFoundError("No module named 'mapire_native'", name="mapire_native")

    monkeypatch.setattr(nb.importlib, "import_module", _missing)
    nb.reset_native_backend_cache()

    assert nb.load_native_module() is None
    assert nb.active_native_backend() == "python"
    diag = nb.native_backend_diagnostics()
    assert diag["status"] == "missing"
    assert diag["active_backend"] == "python"
    assert diag["available"] is False


def test_strict_modes_and_frozen_builds_fail_hard_when_native_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(_name: str):
        raise ModuleNotFoundError("No module named 'mapire_native'", name="mapire_native")

    monkeypatch.setattr(nb.importlib, "import_module", _missing)

    # 1) Explicit MAPIRE_BACKEND=native fails hard
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "native")
    nb.reset_native_backend_cache()
    with pytest.raises(nb.NativeBackendUnavailableError, match="mapire_native"):
        nb.load_native_module()

    # 2) MAPIRE_REQUIRE_NATIVE=1 fails hard even under auto
    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "auto")
    monkeypatch.setenv(nb.REQUIRE_NATIVE_ENV_VAR, "1")
    nb.reset_native_backend_cache()
    with pytest.raises(nb.NativeBackendUnavailableError, match="mapire_native"):
        nb.load_native_module()

    # 3) Packaged frozen builds (sys.frozen=True) MUST fail hard under auto and python
    monkeypatch.delenv(nb.REQUIRE_NATIVE_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    nb.reset_native_backend_cache()
    with pytest.raises(nb.NativeBackendUnavailableError, match="Packaged Mapire build requires mapire_native"):
        nb.load_native_module()

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    nb.reset_native_backend_cache()
    with pytest.raises(nb.NativeBackendUnavailableError, match="frozen=True"):
        nb.load_native_module()


def test_abi_mismatch_and_failed_self_test_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_abi = SimpleNamespace(
        __version__="0.1.0",
        ABI_VERSION=999,
        BUILD_PROFILE="release",
        CAPABILITIES=(),
        self_test=lambda: True,
    )
    monkeypatch.setattr(nb.importlib, "import_module", lambda _name: bad_abi)
    nb.reset_native_backend_cache()
    assert nb.load_native_module() is None
    diag = nb.native_backend_diagnostics()
    assert diag["status"] == "broken"
    assert diag["abi_compatible"] is False
    assert "ABI mismatch" in str(diag["error"])
    with pytest.raises(nb.NativeBackendUnavailableError, match="ABI mismatch"):
        nb.require_native_backend()

    bad_self_test = SimpleNamespace(
        __version__="0.1.0",
        ABI_VERSION=nb.EXPECTED_ABI_VERSION,
        BUILD_PROFILE="release",
        CAPABILITIES=(),
        self_test=lambda: False,
    )
    monkeypatch.setattr(nb.importlib, "import_module", lambda _name: bad_self_test)
    nb.reset_native_backend_cache()
    with pytest.raises(nb.NativeBackendUnavailableError, match="self_test"):
        nb.require_native_backend()


def test_python_env_override_disables_native_in_source_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = SimpleNamespace(
        __version__="0.1.0",
        ABI_VERSION=nb.EXPECTED_ABI_VERSION,
        BUILD_PROFILE="release",
        CAPABILITIES=("textures",),
        textures=SimpleNamespace(),
        self_test=lambda: True,
    )
    monkeypatch.setattr(nb.importlib, "import_module", lambda _name: fake_mod)
    nb.reset_native_backend_cache()

    assert nb.active_native_backend() == "native"
    assert nb.active_native_backend(capability="textures") == "native"
    assert nb.get_native_submodule("textures") is fake_mod.textures

    monkeypatch.setenv(nb.BACKEND_ENV_VAR, "python")
    assert nb.load_native_module() is None
    assert nb.active_native_backend() == "python"
    assert nb.active_native_backend(capability="textures") == "python"
    diag = nb.native_backend_diagnostics()
    assert diag["status"] == "disabled_by_env"
    assert diag["active_backend"] == "python"


def test_compiled_native_extension_loads_and_passes_diagnostics() -> None:
    mod = nb.require_native_backend()
    assert mod.ABI_VERSION == nb.EXPECTED_ABI_VERSION
    assert mod.self_test() is True
    info = mod.backend_info()
    assert info["name"] == "mapire_native"
    assert info["abi3"] == "py311"
    assert info["abi_version"] == nb.EXPECTED_ABI_VERSION

    diag = nb.native_backend_diagnostics()
    assert diag["status"] == "ok"
    assert diag["active_backend"] == "native"
    assert diag["abi_compatible"] is True


def test_release_smoke_require_native_passes_and_fails_hard_when_disabled() -> None:
    clean_env = {k: v for k, v in nb.os.environ.items() if k != nb.BACKEND_ENV_VAR}
    ok_res = subprocess.run(
        [sys.executable, "-m", "tools.release_smoke", "--require-native"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    assert "Native backend: PASS (mapire_native" in ok_res.stdout

    env = dict(nb.os.environ)
    env["MAPIRE_BACKEND"] = "python"
    fail_res = subprocess.run(
        [sys.executable, "-m", "tools.release_smoke", "--require-native"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert fail_res.returncode != 0
    assert "V2 release smoke: FAIL" in fail_res.stderr


def test_appimage_and_ci_workflow_enforce_native_packaging_without_docker_wheel_build(tmp_path: Path) -> None:
    import build_appimage

    assert not build_appimage.is_excluded_host_lib("mapire_native.abi3.so")

    fake_dist = tmp_path / "dist" / "Mapire"
    internal = fake_dist / "_internal"
    internal.mkdir(parents=True)
    fake_exe = fake_dist / "Mapire"
    fake_exe.write_bytes(b"#!/bin/sh\nexit 0\n")
    if sys.platform != "win32":
        fake_exe.chmod(0o755)

    # Without mapire_native*.so, require_native=True must fail hard.
    with pytest.raises(RuntimeError, match="mapire_native"):
        build_appimage.assemble_appdir(
            fake_dist,
            tmp_path / "AppDirMissing",
            bundle_xcb_libs=False,
            require_native=True,
        )

    # With mapire_native.abi3.so present, assemble_appdir preserves it cleanly.
    native_so = internal / "mapire_native" / "mapire_native.abi3.so"
    native_so.parent.mkdir(parents=True, exist_ok=True)
    native_so.write_bytes(b"\x7fELF-fake-native")
    if sys.platform != "win32":
        appdir = build_appimage.assemble_appdir(
            fake_dist,
            tmp_path / "AppDirPresent",
            bundle_xcb_libs=False,
            require_native=True,
        )
        assert (appdir / "usr" / "lib" / "mapire" / "_internal" / "mapire_native" / "mapire_native.abi3.so").is_file()

    # CI workflow builds Linux wheel directly on ubuntu-22.04 (no Docker) and enforces --require-native.
    wf_text = (REPO_ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "build-native-wheels:" in wf_text
    assert "os: ubuntu-22.04" in wf_text
    assert "os: windows-latest" in wf_text
    assert "--compatibility manylinux_2_35" in wf_text
    assert "python -m tools.release_smoke --require-native" in wf_text
    assert 'MAPIRE_REQUIRE_NATIVE: "1"' in wf_text
    wheel_job_block = wf_text.split("build-native-wheels:", 1)[1].split("\n  smoke:", 1)[0]
    assert "docker run" not in wheel_job_block
    assert "container:" not in wheel_job_block

    # Launchers expose --build-native / -BuildNative and never invoke Docker.
    sh_text = (REPO_ROOT / "terrain.sh").read_text(encoding="utf-8")
    ps1_text = (REPO_ROOT / "terrain.ps1").read_text(encoding="utf-8")
    assert "--build-native" in sh_text
    assert "docker run" not in sh_text.lower()
    assert "docker build" not in sh_text.lower()
    assert "[switch]$BuildNative" in ps1_text
    assert "docker run" not in ps1_text.lower()
    assert "docker build" not in ps1_text.lower()
