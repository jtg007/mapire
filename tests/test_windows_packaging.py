"""Focused tests for Windows compatibility, frozen PyInstaller paths, and packaging assets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.app_paths import user_cache_dir, user_config_dir
from source.compiler.service import _compiler_subprocess_kwargs
from source.game_paths import steam_library_paths
from tools.release_info import load_release_info, repository_root, source_commit

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_app_paths_posix_preserves_existing_defaults_and_xdg(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    assert user_config_dir("terrain_generator", platform="linux", environ={}, home=fake_home) == (
        fake_home / ".config" / "terrain_generator"
    )
    assert user_cache_dir("terrain_generator", platform="linux", environ={}, home=fake_home) == (
        fake_home / ".cache" / "terrain_generator"
    )
    assert user_cache_dir("mapire", platform="linux", environ={}, home=fake_home) == (
        fake_home / ".cache" / "mapire"
    )

    xdg_env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg_cache"),
    }
    assert user_config_dir("terrain_generator", platform="linux", environ=xdg_env, home=fake_home) == (
        tmp_path / "xdg_cfg" / "terrain_generator"
    )
    assert user_cache_dir("terrain_generator", platform="linux", environ=xdg_env, home=fake_home) == (
        tmp_path / "xdg_cache" / "terrain_generator"
    )


def test_app_paths_windows_uses_appdata_and_localappdata(tmp_path: Path) -> None:
    fake_home = tmp_path / "user"
    env = {
        "APPDATA": str(tmp_path / "Roaming"),
        "LOCALAPPDATA": str(tmp_path / "Local"),
    }
    assert user_config_dir("terrain_generator", platform="win32", environ=env, home=fake_home) == (
        tmp_path / "Roaming" / "Mapire"
    )
    assert user_cache_dir("terrain_generator", platform="win32", environ=env, home=fake_home) == (
        tmp_path / "Local" / "Mapire" / "Cache"
    )
    assert user_config_dir("terrain_generator", platform="win32", environ={}, home=fake_home) == (
        fake_home / "AppData" / "Roaming" / "Mapire"
    )
    assert user_cache_dir("terrain_generator", platform="win32", environ={}, home=fake_home) == (
        fake_home / "AppData" / "Local" / "Mapire" / "Cache"
    )


def test_compiler_subprocess_kwargs_configures_windows_safely(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bin_dir = tmp_path / "Empires" / "bin"
    bin_dir.mkdir(parents=True)
    compiler = bin_dir / "vbsp.exe"
    cwd = tmp_path / "maps"
    cwd.mkdir()

    monkeypatch.setattr("source.compiler.service.sys.platform", "win32")
    monkeypatch.setattr("source.compiler.service.subprocess.CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setenv("PATH", r"C:\Windows\System32")

    kwargs = _compiler_subprocess_kwargs(compiler, cwd=cwd, timeout_seconds=45.0)

    assert kwargs["shell"] is False
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["creationflags"] == 0x08000000
    assert kwargs["cwd"] == cwd
    assert kwargs["timeout"] == 45.0
    assert kwargs["env"]["PATH"].startswith(str(bin_dir) + os.pathsep)


def test_frozen_release_info_resolves_meipass_and_bundled_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bundle = tmp_path / "_MEI12345"
    (bundle / "config").mkdir(parents=True)
    (bundle / "release").mkdir(parents=True)
    (bundle / "config" / "release.json").write_text(
        (REPO_ROOT / "config" / "release.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (bundle / "release" / "manifest.json").write_text(
        json.dumps({"source_commit": "abc1234"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)

    assert repository_root() == bundle.resolve()
    info = load_release_info()
    assert info.product_name == "Mapire"
    assert source_commit() == "abc1234"


def test_steam_library_paths_parses_windows_vdf_and_deduplicates(tmp_path: Path) -> None:
    steam_root = tmp_path / "Steam"
    (steam_root / "steamapps").mkdir(parents=True)
    (steam_root / "steamapps" / "libraryfolders.vdf").write_text(
        '"libraryfolders"\n{\n'
        '  "0" { "path" "C:\\\\Program Files (x86)\\\\Steam" }\n'
        '  "1" { "path" "D:\\\\SteamLibrary" }\n'
        '  "2" { "path" "D:\\\\SteamLibrary" }\n'
        '}\n',
        encoding="utf-8",
    )
    libs = steam_library_paths([steam_root, steam_root])
    as_posix = [p.as_posix() for p in libs]
    assert as_posix.count("D:/SteamLibrary") == 1
    assert "C:/Program Files (x86)/Steam" in as_posix


def test_ui_cli_version_and_smoke_check() -> None:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"

    ver = subprocess.run(
        [sys.executable, "-m", "ui", "--version"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert ver.returncode == 0
    info = load_release_info(REPO_ROOT)
    assert info.product_name in ver.stdout
    assert info.release_identifier in ver.stdout

    smoke = subprocess.run(
        [sys.executable, "-m", "ui", "--smoke-check"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert smoke.returncode == 0
    assert "smoke check: PASS" in smoke.stdout


def test_windows_packaging_artifacts_and_version_file(tmp_path: Path) -> None:
    from PIL import Image

    import build_exe

    assert (REPO_ROOT / "mapire.spec").is_file()
    assert (REPO_ROOT / "packaging" / "mapire_entry.py").is_file()
    assert (REPO_ROOT / "packaging" / "windows" / "mapire.iss").is_file()
    assert (REPO_ROOT / "terrain.ps1").is_file()
    assert (REPO_ROOT / "mapire.bat").is_file()

    ico_path = REPO_ROOT / "packaging" / "windows" / "mapire.ico"
    assert ico_path.is_file()
    with Image.open(ico_path) as icon:
        assert icon.format == "ICO"
        sizes = set(icon.info.get("sizes", ()))
        assert (16, 16) in sizes
        assert (256, 256) in sizes

    info = load_release_info(REPO_ROOT)
    ver_file = build_exe._write_windows_version_file(info, tmp_path / "version_info.txt")
    text = ver_file.read_text(encoding="utf-8")
    assert f"StringStruct('ProductName', '{info.product_name}')" in text
    assert f"StringStruct('ProductVersion', '{info.release_identifier}')" in text
    assert f"StringStruct('OriginalFilename', '{info.product_name}.exe')" in text

    iss_text = (REPO_ROOT / "packaging" / "windows" / "mapire.iss").read_text(encoding="utf-8")
    assert r"Software\Classes\.tgv2.json" not in iss_text
    assert r"Software\Classes\.json\OpenWithProgids" in iss_text
    assert r"Software\Classes\.vmf\OpenWithProgids" in iss_text


def test_source_release_archive_includes_windows_entrypoints(tmp_path: Path) -> None:
    import tarfile

    from tools.prepare_release import prepare_archive

    archive_path = tmp_path / "mapire-src.tar.gz"
    prepare_archive(REPO_ROOT, archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        names = tuple(member.name for member in archive.getmembers())
    for expected_suffix in (
        "/terrain.sh",
        "/terrain.ps1",
        "/mapire.bat",
        "/build_exe.py",
        "/mapire.spec",
        "/packaging/mapire_entry.py",
        "/packaging/windows/mapire.iss",
        "/packaging/windows/mapire.ico",
    ):
        assert any(name.endswith(expected_suffix) for name in names), f"Missing {expected_suffix} in archive"
