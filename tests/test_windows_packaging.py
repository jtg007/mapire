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


def test_runtime_text_io_always_specifies_utf8_and_binary_mkstemp() -> None:
    """Guard against Windows cp1252 decode crashes and CRT O_TEXT CRLF corruption."""
    import ast

    violations: list[str] = []
    scan_paths: list[Path] = []
    for folder in ("core", "source", "ui"):
        scan_paths.extend(sorted((REPO_ROOT / folder).rglob("*.py")))
    scan_paths.append(REPO_ROOT / "build_exe.py")

    for py_file in scan_paths:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            kw_names = {kw.arg for kw in node.keywords if kw.arg}

            if fn_name in ("read_text", "write_text") and "encoding" not in kw_names:
                violations.append(f"{rel}:{node.lineno}: {fn_name}() missing explicit encoding")
            if isinstance(fn, ast.Name) and fn.id == "open":
                is_binary = False
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    is_binary = "b" in node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        is_binary = "b" in kw.value.value
                if not is_binary and "encoding" not in kw_names:
                    violations.append(f"{rel}:{node.lineno}: open() in text mode missing explicit encoding")
            if fn_name == "mkstemp":
                for kw in node.keywords:
                    if kw.arg == "text" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(f"{rel}:{node.lineno}: mkstemp(text=True) breaks LF determinism on Windows")

    assert violations == [], "Windows encoding/CRLF violations:\n" + "\n".join(violations)


def test_windows_native_compile_and_launch_commands_handle_spaces(tmp_path: Path) -> None:
    """Verify native Windows compiler & hl2.exe/Steam command vectors preserve spaces without Wine or shell=True."""
    from source.compiler.game_launch import GameLaunchMode, GameLaunchOptions, resolve_empires_launch_plan
    from source.compiler.launcher import VBSPLaunchMode, resolve_vbsp_launcher
    from source.compiler.lighting import LightingCompileRequest
    from source.compiler.service import VBSPCompileRequest

    steam_root = tmp_path / "Program Files (x86)" / "Steam"
    empires_root = steam_root / "steamapps" / "common" / "Empires"
    bin_dir = empires_root / "bin"
    game_dir = empires_root / "empires"
    maps_dir = game_dir / "maps"
    bin_dir.mkdir(parents=True)
    maps_dir.mkdir(parents=True)

    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}\n', encoding="utf-8")
    vbsp = bin_dir / "vbsp.exe"
    vvis = bin_dir / "vvis.exe"
    vrad = bin_dir / "vrad.exe"
    hl2 = empires_root / "hl2.exe"
    steam_exe = steam_root / "steam.exe"
    for exe in (vbsp, vvis, vrad, hl2, steam_exe):
        exe.write_bytes(b"MZ" + b"\x00" * 30)

    vmf = tmp_path / "My Maps" / "emp_win_test.vmf"
    vmf.parent.mkdir(parents=True)
    vmf.write_text("world {}\n", encoding="utf-8")
    bsp = maps_dir / "emp_win_test.bsp"
    bsp.write_bytes(b"VBSP" + b"\x00" * 64)

    res = resolve_vbsp_launcher(vbsp, host_platform="Windows")
    assert res.available
    assert res.mode is VBSPLaunchMode.NATIVE
    assert res.launcher == ()

    vbsp_req = VBSPCompileRequest(input_vmf_path=vmf, compiler_executable=vbsp, game_path=game_dir, launcher=res.launcher)
    assert vbsp_req.command[0] == os.fspath(vbsp)
    assert "-game" in vbsp_req.command
    assert os.fspath(game_dir) in vbsp_req.command
    assert vbsp_req.command[-1] == os.fspath(vmf)

    light_req = LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game_dir,
        launcher=res.launcher,
    )
    vvis_cmd = light_req.command(vvis)
    vrad_cmd = light_req.command(vrad)
    assert vvis_cmd[0] == os.fspath(vvis)
    assert vrad_cmd[0] == os.fspath(vrad)
    assert os.fspath(game_dir) in vrad_cmd

    plan_steam = resolve_empires_launch_plan(
        game_dir,
        "emp_win_test",
        host_platform="Windows",
        steam_executable=steam_exe,
        options=GameLaunchOptions(prefer_steam=True),
    )
    assert plan_steam.available
    assert plan_steam.mode is GameLaunchMode.STEAM_CLI
    assert plan_steam.command[0] == os.fspath(steam_exe)

    plan_direct = resolve_empires_launch_plan(
        game_dir,
        "emp_win_test",
        host_platform="Windows",
        client_executable=hl2,
        options=GameLaunchOptions(prefer_steam=False),
    )
    assert plan_direct.available
    assert plan_direct.mode is GameLaunchMode.WINDOWS_DIRECT
    assert plan_direct.command[0] == os.fspath(hl2)
    assert ("SteamAppId", "17740") in plan_direct.env_overrides


def test_windows_backslash_paths_normalized_to_posix_in_pakfile_and_gameinfo(tmp_path: Path) -> None:
    """Source pakfile ZIP entries and gameinfo.txt SearchPaths never leak Windows backslashes."""
    import zipfile

    from source.compiler.pakfile import OfficialContent, build_pakfile

    # 1) build_pakfile normalizes Windows backslashes and casing to lowercase POSIX entries
    pak_bytes = build_pakfile(
        {
            r"Materials\Terrain_Generator\Cliff_Blend.VMT": b"vmt",
            r"\Models\Props_Rocks\Boulder01.MDL": b"mdl",
        }
    )
    import io

    with zipfile.ZipFile(io.BytesIO(pak_bytes), "r") as zf:
        names = zf.namelist()
    assert names == [
        "materials/terrain_generator/cliff_blend.vmt",
        "models/props_rocks/boulder01.mdl",
    ]
    assert all("\\" not in n for n in names)

    # 2) OfficialContent resolves Windows-backslash SearchPaths in gameinfo.txt on any OS
    engine_root = tmp_path / "Empires"
    game_dir = engine_root / "empires"
    hl2_mat = engine_root / "hl2" / "materials" / "concrete"
    game_dir.mkdir(parents=True)
    hl2_mat.mkdir(parents=True)
    (hl2_mat / "floor01.vmt").write_text('"LightmappedGeneric" {}\n', encoding="utf-8")
    (game_dir / "gameinfo.txt").write_text(
        '"GameInfo"\n{\n  FileSystem\n  {\n    SearchPaths\n    {\n'
        '      Game |all_source_engine_paths|hl2\n'
        '      Game |all_source_engine_paths|hl2\\materials\n'
        '    }\n  }\n}\n',
        encoding="utf-8",
    )
    official = OfficialContent(game_dir)
    assert official.contains("materials/concrete/floor01.vmt")


def test_asset_bounds_and_preset_caches_survive_transient_winerror_32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """StudioMDL disk cache, texture presets, and minimap PNG survive transient Windows sharing locks."""
    import numpy as np

    import core.atomic_io as atomic_io
    from core.minimap.results import MinimapMetadata, MinimapResult
    from core.minimap.transform import MinimapTransform, MinimapViewport
    from core.texture_settings import TextureSlots, save_custom_preset
    from source.vmf_scene.asset_bounds import ModelBoundsResolver

    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(src, dst):
        attempts["count"] += 1
        if attempts["count"] % 2 == 1:
            err = PermissionError(13, "The process cannot access the file because it is being used by another process")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return real_replace(src, dst)

    monkeypatch.setattr(atomic_io.sys, "platform", "win32")
    monkeypatch.setattr(atomic_io.os, "replace", flaky_replace)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda _s: None)

    # 1) ModelBoundsResolver.flush_cache uses atomic_write_text with WinError 32 retry
    cache_path = tmp_path / "bounds_cache.json"
    resolver = ModelBoundsResolver(cache_path=cache_path, use_disk_cache=True)
    resolver._disk_cache["sig:models/test.mdl"] = {"min": [0, 0, 0], "max": [1, 1, 1], "source": "mdl_hull", "is_fallback": False}
    resolver._cache_dirty = True
    resolver.flush_cache()
    assert cache_path.is_file()
    assert not resolver._cache_dirty

    # 2) Custom texture preset save uses atomic_replace with WinError 32 retry
    presets_path = tmp_path / "custom_presets.json"
    save_custom_preset("Win × Test", TextureSlots(), path=presets_path)
    assert "Win × Test" in presets_path.read_text(encoding="utf-8")

    # 3) MinimapResult.save_png uses atomic_replace with WinError 32 retry
    from core.minimap.settings import MinimapSettings

    png_path = tmp_path / "overview.png"
    tf = MinimapTransform.for_map(1024.0, 1024.0, MinimapSettings(64, 64))
    res = MinimapResult(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        transform=tf,
        metadata=MinimapMetadata(0.0, 0.0, True, (), ()),
    )
    res.save_png(png_path, overwrite=True)
    assert png_path.is_file()
    assert attempts["count"] >= 6


def test_frozen_qa_scenarios_resolves_from_meipass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bundled QA scenarios resolve from sys._MEIPASS when running as a frozen PyInstaller executable."""
    import shutil
    from source import qa_scenarios

    bundle = tmp_path / "_MEI_QA"
    dst_dir = bundle / "source" / "qa_scenarios"
    dst_dir.parent.mkdir(parents=True)
    shutil.copytree(REPO_ROOT / "source" / "qa_scenarios", dst_dir)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)

    assert qa_scenarios._scenario_dir() == dst_dir.resolve()
    scenarios = qa_scenarios.list_qa_scenarios()
    assert len(scenarios) >= 1

