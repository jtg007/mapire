"""PHA-C8I tests for deterministic, Qt-free VBSP launch resolution."""

from __future__ import annotations

from pathlib import Path

from source.compiler import VBSPLaunchMode, resolve_vbsp_launcher


def _compiler(tmp_path: Path, name: str = "vbsp.exe", payload: bytes = b"MZ fake PE") -> Path:
    path = tmp_path / name
    path.write_bytes(payload)
    return path


def test_windows_host_keeps_windows_compiler_native(tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Windows")

    assert resolution.available
    assert resolution.mode is VBSPLaunchMode.NATIVE
    assert resolution.launcher == ()
    assert resolution.display_text == "Native"


def test_linux_host_uses_discovered_wine_for_pe_compiler(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: "/usr/bin/wine" if name == "wine" else None)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert resolution.mode is VBSPLaunchMode.WINE
    assert resolution.launcher == ("/usr/bin/wine",)
    assert resolution.display_text == "Wine — /usr/bin/wine"


def test_linux_host_keeps_native_compiler_native(tmp_path: Path) -> None:
    compiler = _compiler(tmp_path, "vbsp", b"\x7fELF native compiler")

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert resolution.mode is VBSPLaunchMode.NATIVE
    assert resolution.launcher == ()


def test_linux_host_keeps_macho_compiler_native(tmp_path: Path) -> None:
    compiler = _compiler(tmp_path, "vbsp.macho", b"\xcf\xfa\xed\xfe native compiler")

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert resolution.mode is VBSPLaunchMode.NATIVE
    assert resolution.launcher == ()


def test_unknown_binary_with_exe_suffix_follows_existing_windows_tool_convention(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path, payload=b"test double")
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: "/opt/wine/bin/wine" if name == "wine" else None)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert resolution.mode is VBSPLaunchMode.WINE
    assert resolution.launcher == ("/opt/wine/bin/wine",)


def test_explicit_launcher_is_preserved_without_auto_prepend(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: "/usr/bin/wine" if name == "wine" else None)
    configured = ("wine", "--debug=-all")

    resolution = resolve_vbsp_launcher(
        compiler,
        host_platform="Linux",
        configured_launcher=configured,
    )

    assert resolution.mode is VBSPLaunchMode.WINE
    assert resolution.launcher == configured


def test_explicit_native_empty_launcher_is_preserved(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: None)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux", configured_launcher=())

    assert resolution.available
    assert resolution.mode is VBSPLaunchMode.NATIVE
    assert resolution.launcher == ()


def test_missing_wine_is_structured_and_does_not_start_any_program(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)
    calls = []
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: calls.append(name) or None)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert not resolution.available
    assert resolution.mode is VBSPLaunchMode.UNAVAILABLE
    assert resolution.launcher == ()
    assert resolution.error == (
        "wine_unavailable",
        "the selected VBSP executable is a Windows program, but no Wine launcher was found; install Wine or select a native compiler",
    )
    assert calls == ["wine", "wine64"]


def test_invalid_explicit_launcher_is_rejected_structurally(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path)
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: None)

    resolution = resolve_vbsp_launcher(compiler, host_platform="Linux", configured_launcher=("missing-launcher",))

    assert not resolution.available
    assert resolution.mode is VBSPLaunchMode.UNAVAILABLE
    assert resolution.diagnostic_code == "launcher_unavailable"


def test_explicit_path_launcher_and_paths_with_spaces_remain_single_arguments(tmp_path: Path) -> None:
    root = tmp_path / "build with spaces.and.dots"
    root.mkdir()
    launcher = root / "wine launcher"
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    compiler = _compiler(root, "vbsp.release-candidate.exe")

    resolution = resolve_vbsp_launcher(
        compiler,
        host_platform="Linux",
        configured_launcher=(str(launcher), "--flag with spaces"),
    )

    assert resolution.available
    assert resolution.launcher == (str(launcher), "--flag with spaces")
    assert resolution.compiler_path == compiler


def test_resolution_is_deterministic_and_immutable(monkeypatch, tmp_path: Path) -> None:
    compiler = _compiler(tmp_path, "vbsp.release-candidate.exe")
    monkeypatch.setattr("source.compiler.launcher.shutil.which", lambda name: "/usr/bin/wine" if name == "wine" else None)

    first = resolve_vbsp_launcher(compiler, host_platform="Linux")
    second = resolve_vbsp_launcher(compiler, host_platform="Linux")

    assert first == second
    assert first.launcher == ("/usr/bin/wine",)
    try:
        first.launcher = ()  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("launch resolutions must be immutable")
