"""Focused tests for Linux AppImage packaging assets, host env sanitization, and AppDir assembly."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile

import pytest

from source.compiler.fs_utils import clean_host_subprocess_env
from tools.prepare_release import prepare_archive
from tools.release_info import load_release_info

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_linux_packaging_assets_and_desktop_entry() -> None:
    import build_appimage

    desktop = REPO_ROOT / "packaging" / "linux" / "mapire.desktop"
    apprun = REPO_ROOT / "packaging" / "linux" / "AppRun"
    assert (REPO_ROOT / "build_appimage.py").is_file()
    assert desktop.is_file()
    assert apprun.is_file()

    desktop_text = desktop.read_text(encoding="utf-8")
    assert "[Desktop Entry]" in desktop_text
    assert "Name=Mapire" in desktop_text
    assert "Exec=Mapire %F" in desktop_text
    assert "Icon=mapire" in desktop_text

    validator = shutil.which("desktop-file-validate")
    if validator and sys.platform.startswith("linux"):
        res = subprocess.run([validator, str(desktop)], capture_output=True, text=True, encoding="utf-8", check=False)
        assert res.returncode == 0, res.stdout + res.stderr

    apprun_text = apprun.read_text(encoding="utf-8")
    assert apprun_text.startswith("#!/bin/sh\n")
    assert "MAPIRE_ORIG_LD_LIBRARY_PATH" in apprun_text
    assert 'exec "$HERE/usr/lib/mapire/Mapire" "$@"' in apprun_text
    if sys.platform != "win32":
        assert apprun.stat().st_mode & stat.S_IXUSR
        chk = subprocess.run(["sh", "-n", str(apprun)], capture_output=True, text=True, encoding="utf-8", check=False)
        assert chk.returncode == 0, chk.stderr

    info = load_release_info(REPO_ROOT)
    assert build_appimage.appimage_filename(info) == f"Mapire-{info.release_identifier}-Linux-x86_64.AppImage"


def test_build_appimage_host_lib_filter_and_icon_extraction(tmp_path: Path) -> None:
    from PIL import Image

    import build_appimage

    assert build_appimage.is_excluded_host_lib("libGL.so.1")
    assert build_appimage.is_excluded_host_lib("libEGL.so.1")
    assert build_appimage.is_excluded_host_lib("libstdc++.so.6")
    assert build_appimage.is_excluded_host_lib("libdrm_amdgpu.so.1")
    assert not build_appimage.is_excluded_host_lib("libQt6Core.so.6")
    assert not build_appimage.is_excluded_host_lib("libpython3.12.so.1.0")
    assert not build_appimage.is_excluded_host_lib("libxcb-cursor.so.0")

    icon_out = build_appimage.extract_linux_icon_png(
        REPO_ROOT / "packaging" / "windows" / "mapire.ico",
        tmp_path / "mapire.png",
        size=256,
    )
    with Image.open(icon_out) as png:
        assert png.format == "PNG"
        assert png.size == (256, 256)
        assert png.mode == "RGBA"


@pytest.mark.skipif(sys.platform == "win32", reason="Linux AppDir symlinks require a POSIX filesystem")
def test_build_appimage_strips_host_gpu_libs_and_assembles_appdir(tmp_path: Path) -> None:
    from PIL import Image

    import build_appimage

    fake_dist = tmp_path / "dist" / "Mapire"
    internal = fake_dist / "_internal"
    internal.mkdir(parents=True)
    fake_exe = fake_dist / "Mapire"
    fake_exe.write_bytes(b"#!/bin/sh\nexit 0\n")
    fake_exe.chmod(0o755)
    (internal / "libGL.so.1").write_bytes(b"host-gl")
    (internal / "libstdc++.so.6").write_bytes(b"host-stdcpp")
    (internal / "libQt6Core.so.6").write_bytes(b"bundled-qt")

    appdir = tmp_path / "Mapire.AppDir"
    build_appimage.assemble_appdir(fake_dist, appdir, bundle_xcb_libs=False)

    assert (appdir / "AppRun").is_file()
    assert (appdir / "mapire.desktop").is_file()
    assert (appdir / "usr" / "share" / "applications" / "mapire.desktop").is_file()
    assert (appdir / "usr" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "mapire.svg").is_file()
    assert (appdir / ".DirIcon").is_symlink()
    assert (appdir / "usr" / "bin" / "Mapire").is_symlink()

    with Image.open(appdir / "mapire.png") as png:
        assert png.format == "PNG"
        assert png.size == (256, 256)
        assert png.mode == "RGBA"

    bundled_internal = appdir / "usr" / "lib" / "mapire" / "_internal"
    assert not (bundled_internal / "libGL.so.1").exists()
    assert not (bundled_internal / "libstdc++.so.6").exists()
    assert (bundled_internal / "libQt6Core.so.6").is_file()


def test_clean_host_subprocess_env_restores_linux_appimage_and_pyinstaller_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("source.compiler.fs_utils.sys.platform", "linux")
    monkeypatch.setattr("source.compiler.fs_utils.sys.frozen", True, raising=False)
    monkeypatch.setattr("source.compiler.fs_utils.sys._MEIPASS", "/tmp/.mount_Mapire/usr/lib/mapire/_internal", raising=False)

    appimage_env = {
        "APPIMAGE": "/home/user/Mapire-Linux-x86_64.AppImage",
        "APPDIR": "/tmp/.mount_Mapire",
        "LD_LIBRARY_PATH": "/tmp/.mount_Mapire/usr/lib/mapire/_internal:/tmp/.mount_Mapire/usr/lib:/opt/host/lib",
        "LD_LIBRARY_PATH_ORIG": "/tmp/.mount_Mapire/usr/lib:/opt/host/lib",
        "MAPIRE_ORIG_LD_LIBRARY_PATH": "/opt/host/lib",
        "MAPIRE_ORIG_QT_PLUGIN_PATH": "",
        "QT_PLUGIN_PATH": "/tmp/.mount_Mapire/usr/lib/mapire/_internal/PySide6/Qt/plugins",
        "PYTHONHOME": "/tmp/.mount_Mapire/usr/lib/mapire/_internal",
    }
    cleaned = clean_host_subprocess_env(appimage_env)
    assert cleaned["LD_LIBRARY_PATH"] == "/opt/host/lib"
    assert "QT_PLUGIN_PATH" not in cleaned
    assert "PYTHONHOME" not in cleaned

    # When original host LD_LIBRARY_PATH was empty, LD_LIBRARY_PATH is removed cleanly for Wine/Steam.
    empty_orig = dict(appimage_env, MAPIRE_ORIG_LD_LIBRARY_PATH="")
    cleaned_empty = clean_host_subprocess_env(empty_orig)
    assert "LD_LIBRARY_PATH" not in cleaned_empty

    # Plain PyInstaller binary without AppRun restores LD_LIBRARY_PATH_ORIG.
    pyi_only = {
        "LD_LIBRARY_PATH": "/tmp/_MEI/lib",
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
    }
    assert clean_host_subprocess_env(pyi_only)["LD_LIBRARY_PATH"] == "/usr/local/lib"


def test_source_release_archive_includes_linux_appimage_packaging(tmp_path: Path) -> None:
    archive_path = tmp_path / "mapire-src.tar.gz"
    prepare_archive(REPO_ROOT, archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        names = tuple(member.name for member in archive.getmembers())
    for expected_suffix in (
        "/build_appimage.py",
        "/packaging/linux/mapire.desktop",
        "/packaging/linux/AppRun",
    ):
        assert any(name.endswith(expected_suffix) for name in names), f"Missing {expected_suffix} in archive"


def test_mapire_spec_bundles_all_runtime_pyside6_modules_without_excluding_them() -> None:
    """Every PySide6.* module imported by runtime code must be bundled (never excluded) in mapire.spec."""

    import ast

    runtime_pyside: set[str] = set()
    for pkg in ("core", "source", "ui", "packaging"):
        for py_path in sorted((REPO_ROOT / pkg).rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("PySide6."):
                    runtime_pyside.add(".".join(node.module.split(".")[:2]))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("PySide6."):
                            runtime_pyside.add(".".join(alias.name.split(".")[:2]))

    assert "PySide6.QtOpenGLWidgets" in runtime_pyside

    spec_tree = ast.parse((REPO_ROOT / "mapire.spec").read_text(encoding="utf-8"))

    def _string_literals_in_assign(target_name: str) -> set[str]:
        found: set[str] = set()
        for node in spec_tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
                val = node.value
            elif (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets)
            ):
                val = node.value
            else:
                continue
            if val is not None:
                for sub in ast.walk(val):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        found.add(sub.value)
        return found

    hidden = _string_literals_in_assign("hiddenimports")
    excluded = _string_literals_in_assign("excludes")

    missing = sorted(runtime_pyside - hidden)
    accidentally_excluded = sorted(runtime_pyside & excluded)
    assert not missing, f"Runtime PySide6 modules missing from mapire.spec hiddenimports: {missing}"
    assert not accidentally_excluded, f"Runtime PySide6 modules excluded in mapire.spec: {accidentally_excluded}"


def test_mapire_spec_bundles_svg_pil_native_and_all_subpackages() -> None:
    """Verify mapire.spec covers Etappe 1-3 QtSvg/QtNetwork/PIL/mapire_native hiddenimports and package roots."""

    import ast

    spec_text = (REPO_ROOT / "mapire.spec").read_text(encoding="utf-8")
    spec_tree = ast.parse(spec_text)

    def _string_literals_in_assign(target_name: str) -> set[str]:
        found: set[str] = set()
        for node in spec_tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
                val = node.value
            elif (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets)
            ):
                val = node.value
            else:
                continue
            if val is not None:
                for sub in ast.walk(val):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        found.add(sub.value)
        return found

    hidden = _string_literals_in_assign("hiddenimports")
    excluded = _string_literals_in_assign("excludes")

    required_hidden = {
        "PySide6.QtNetwork",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSvg",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageFont",
        "PIL.BmpImagePlugin",
        "PIL.JpegImagePlugin",
        "PIL.PngImagePlugin",
        "PIL.WebPImagePlugin",
    }
    assert required_hidden.issubset(hidden), f"Missing required hiddenimports: {sorted(required_hidden - hidden)}"
    assert "PySide6.QtSvg" not in excluded, "PySide6.QtSvg must not be excluded when ui/assets/*.svg are bundled"
    assert "PySide6.QtNetwork" not in excluded

    for pkg in ("core", "source", "ui", "mapire_native"):
        assert f'collect_submodules("{pkg}")' in spec_text, f"mapire.spec must call collect_submodules({pkg!r})"

    missing_init: list[str] = []
    for pkg in ("core", "source", "ui"):
        for directory in sorted((REPO_ROOT / pkg).rglob("*")):
            if directory.is_dir() and directory.name != "__pycache__" and any(directory.glob("*.py")):
                if not (directory / "__init__.py").is_file():
                    missing_init.append(directory.relative_to(REPO_ROOT).as_posix())
    assert not missing_init, f"Subpackage directories missing __init__.py (skipped by PyInstaller collect_submodules): {missing_init}"
