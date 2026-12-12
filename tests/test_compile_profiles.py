"""Domain tests for Compile Profiles (Fast Draft vs. Final HDR Release) and Launch Map in Empires."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from source.compiler import (
    BSP_HEADER_MAGIC,
    CompileProfile,
    DEFAULT_COMPILE_PROFILE,
    EMPIRES_STEAM_APP_ID,
    GameLaunchMode,
    LightingCompileRequest,
    get_compile_profile_spec,
    launch_map_in_empires,
    parse_compile_profile,
    resolve_empires_launch_plan,
    validate_bsp_file,
)
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state


def _write_fake_bsp(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BSP_HEADER_MAGIC + b"\x14\x00\x00\x00" + b"\x00" * 128)
    return path


def _make_fake_empires_root(tmp_path: Path, *, with_hl2_exe: bool = True, with_hl2_sh: bool = False) -> Path:
    empires_root = tmp_path / "Empires"
    game_dir = empires_root / "empires"
    (game_dir / "maps").mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    if with_hl2_exe:
        (empires_root / "hl2.exe").write_bytes(b"MZ" + b"\x00" * 64)
    if with_hl2_sh:
        (empires_root / "hl2.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    return game_dir


def test_compile_profiles_001_fast_draft_vs_final_hdr_flags(tmp_path: Path) -> None:
    game_dir = _make_fake_empires_root(tmp_path)
    bsp = _write_fake_bsp(game_dir / "maps" / "emp_test_canyon.bsp")
    vvis = tmp_path / "vvis.exe"
    vrad = tmp_path / "vrad.exe"
    vvis.write_bytes(b"MZ")
    vrad.write_bytes(b"MZ")

    draft = LightingCompileRequest.from_profile(
        CompileProfile.FAST_DRAFT,
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game_dir,
    )
    assert draft.compile_profile is CompileProfile.FAST_DRAFT
    assert draft.fast is True
    assert draft.vrad_fast is False
    assert draft.hdr is True
    assert draft.static_prop_lighting is False
    draft_vvis = draft.command(vvis)
    draft_vrad = draft.command(vrad)
    assert "-fast" in draft_vvis
    assert "-fast" not in draft_vrad
    assert "-both" in draft_vrad
    assert "-StaticPropPolys" not in draft_vrad

    final = LightingCompileRequest.from_profile(
        CompileProfile.FINAL_HDR,
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game_dir,
    )
    assert final.compile_profile is CompileProfile.FINAL_HDR
    assert final.fast is False
    assert final.vrad_fast is False
    assert final.hdr is True
    assert final.static_prop_lighting is True
    final_vvis = final.command(vvis)
    final_vrad = final.command(vrad)
    assert "-fast" not in final_vvis
    assert "-fast" not in final_vrad
    assert "-both" in final_vrad
    assert "-StaticPropLighting" in final_vrad
    assert "-StaticPropPolys" in final_vrad
    assert "-textureshadows" in final_vrad

    assert parse_compile_profile("fast_draft") is CompileProfile.FAST_DRAFT
    assert parse_compile_profile("FINAL_HDR") is CompileProfile.FINAL_HDR
    assert parse_compile_profile("unknown") is DEFAULT_COMPILE_PROFILE
    assert get_compile_profile_spec(CompileProfile.FAST_DRAFT).enable_vis_optimization is True


def test_compile_profiles_002_launch_plan_windows_and_linux_resolution(tmp_path: Path) -> None:
    game_dir = _make_fake_empires_root(tmp_path, with_hl2_exe=True, with_hl2_sh=True)
    bsp = _write_fake_bsp(game_dir / "maps" / "emp_canyon_qa.bsp")
    fake_steam = tmp_path / "fake_steam"
    fake_steam.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_xdg = tmp_path / "fake_xdg_open"
    fake_xdg.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_wine = tmp_path / "fake_wine"
    fake_wine.write_text("#!/bin/sh\n", encoding="utf-8")

    # Windows Steam-first launch when Steam CLI is available
    from source.compiler import GameLaunchOptions

    win_steam_plan = resolve_empires_launch_plan(
        game_dir, "emp_canyon_qa", host_platform="Windows", steam_executable=fake_steam
    )
    assert win_steam_plan.available
    assert win_steam_plan.mode is GameLaunchMode.STEAM_CLI
    assert "-applaunch" in win_steam_plan.command
    assert win_steam_plan.command[-2:] == ("+map", "emp_canyon_qa")

    # Windows direct hl2.exe opt-in launch (includes -hijack for fast re-launch)
    win_plan = resolve_empires_launch_plan(
        game_dir,
        "emp_canyon_qa",
        host_platform="Windows",
        options=GameLaunchOptions(prefer_steam=False),
    )
    assert win_plan.available
    assert win_plan.mode is GameLaunchMode.WINDOWS_DIRECT
    assert win_plan.command[0].endswith("hl2.exe")
    assert ("-game", "./empires") == win_plan.command[1:3]
    assert "-steam" in win_plan.command
    assert "-forceallmips" in win_plan.command
    assert "-hijack" in win_plan.command
    assert win_plan.command[-2:] == ("+map", "emp_canyon_qa")
    assert ("SteamAppId", EMPIRES_STEAM_APP_ID) in win_plan.env_overrides
    assert win_plan.bsp_path == bsp

    # Linux Steam CLI launch
    lin_steam = resolve_empires_launch_plan(
        game_dir, "emp_canyon_qa", host_platform="Linux", steam_executable=fake_steam
    )
    assert lin_steam.available
    assert lin_steam.mode is GameLaunchMode.STEAM_CLI
    assert lin_steam.command[:3] == (str(fake_steam), "-applaunch", EMPIRES_STEAM_APP_ID)
    assert lin_steam.command[-2:] == ("+map", "emp_canyon_qa")

    # Linux xdg-open Steam URI preferred ahead of native hl2.sh when Steam CLI is absent (e.g. Flatpak Steam)
    lin_uri_preferred = resolve_empires_launch_plan(
        game_dir,
        "emp_canyon_qa",
        host_platform="Linux",
        steam_executable="",
        xdg_open_executable=fake_xdg,
    )
    assert lin_uri_preferred.available
    assert lin_uri_preferred.mode is GameLaunchMode.STEAM_URI

    # Linux native binary fallback when both Steam CLI and xdg-open are absent
    lin_native = resolve_empires_launch_plan(
        game_dir,
        "emp_canyon_qa",
        host_platform="Linux",
        steam_executable="",
        xdg_open_executable="",
    )
    assert lin_native.available
    assert lin_native.mode is GameLaunchMode.NATIVE_LINUX
    assert lin_native.command[0].endswith("hl2.sh")
    assert ("-game", "./empires") == lin_native.command[1:3]

    # Linux xdg-open Steam URI fallback when neither Steam CLI nor native binary exists
    game_dir_win_only = _make_fake_empires_root(tmp_path / "win_only", with_hl2_exe=True, with_hl2_sh=False)
    _write_fake_bsp(game_dir_win_only / "maps" / "emp_canyon_qa.bsp")
    lin_uri = resolve_empires_launch_plan(
        game_dir_win_only,
        "emp_canyon_qa",
        host_platform="Linux",
        steam_executable="",
        xdg_open_executable=fake_xdg,
    )
    assert lin_uri.available
    assert lin_uri.mode is GameLaunchMode.STEAM_URI
    assert f"steam://rungameid/{EMPIRES_STEAM_APP_ID}//" in lin_uri.command[1]
    assert "+map%20emp_canyon_qa" in lin_uri.command[1]

    # Linux Wine fallback when Steam & xdg-open absent
    lin_wine = resolve_empires_launch_plan(
        game_dir_win_only,
        "emp_canyon_qa",
        host_platform="Linux",
        steam_executable="",
        xdg_open_executable="",
        wine_executable=fake_wine,
    )
    assert lin_wine.available
    assert lin_wine.mode is GameLaunchMode.WINE
    assert lin_wine.command[0] == str(fake_wine)
    assert lin_wine.command[1].endswith("hl2.exe")


def test_compile_profiles_003_launch_validation_and_shell_free_spawn(tmp_path: Path) -> None:
    game_dir = _make_fake_empires_root(tmp_path, with_hl2_exe=True)

    # Reject shell/console injection in map name
    bad_name = resolve_empires_launch_plan(game_dir, "emp_test; quit", host_platform="Windows")
    assert not bad_name.available
    assert bad_name.diagnostic_code == "invalid_map_name"

    # Reject missing BSP
    missing = resolve_empires_launch_plan(game_dir, "emp_missing", host_platform="Windows")
    assert not missing.available
    assert missing.diagnostic_code == "bsp_missing"

    # Reject corrupt/non-VBSP header
    bad_bsp = game_dir / "maps" / "emp_corrupt.bsp"
    bad_bsp.write_bytes(b"NOPE" + b"\x00" * 64)
    ok, code, _msg = validate_bsp_file(bad_bsp)
    assert not ok and code == "bsp_invalid_header"
    corrupt_plan = resolve_empires_launch_plan(game_dir, "emp_corrupt", host_platform="Windows")
    assert not corrupt_plan.available
    assert corrupt_plan.diagnostic_code == "bsp_invalid_header"

    # Launch uses shell=False and injects SteamAppId
    valid_bsp = _write_fake_bsp(game_dir / "maps" / "emp_valid.bsp")
    plan = resolve_empires_launch_plan(game_dir, "emp_valid", deployed_bsp_path=valid_bsp, host_platform="Windows")
    assert plan.available

    captured: dict[str, object] = {}

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(pid=4242)

    outcome = launch_map_in_empires(plan, popen_fn=_fake_popen)
    assert outcome.launched is True
    assert outcome.pid == 4242
    assert captured["kwargs"]["shell"] is False  # type: ignore[index]
    assert captured["kwargs"]["env"]["SteamAppId"] == EMPIRES_STEAM_APP_ID  # type: ignore[index]


def test_compile_profiles_004_main_window_profile_persistence_and_launch_button(tmp_path: Path) -> None:
    _app = QApplication.instance() or QApplication([])
    game_dir = _make_fake_empires_root(tmp_path, with_hl2_exe=True)
    bsp = _write_fake_bsp(game_dir / "maps" / "emp_gui_launch.bsp")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)

    controller = ProjectController(new_project_state())
    win = MainWindow(controller, settings=settings, game_dir=game_dir, host_platform="Windows")
    try:
        assert win.terrain_workflow_panel.compile_profile is DEFAULT_COMPILE_PROFILE
        assert win.terrain_workflow_panel.launch_empires_button.isEnabled() is False

        # Switch compile profile and verify persistence
        idx = win.terrain_workflow_panel.compile_profile_combo.findData(CompileProfile.FAST_DRAFT.value)
        assert idx >= 0
        win.terrain_workflow_panel.compile_profile_combo.setCurrentIndex(idx)
        assert win.session.compile_profile is CompileProfile.FAST_DRAFT
        assert settings.value("compile/profile", "", type=str) == CompileProfile.FAST_DRAFT.value

        # Once a valid deployed BSP exists, Launch Map in Empires enables and invokes popen_fn safely
        launched_cmds: list[list[str]] = []
        win._game_popen_fn = lambda cmd, **kwargs: (launched_cmds.append(list(cmd)), SimpleNamespace(pid=999))[1]
        win.session.update_artifacts(replace(win.session.artifacts, deployed_bsp_path=bsp))
        win._refresh()
        assert win.terrain_workflow_panel.launch_empires_button.isEnabled() is True
        assert win._actions["launch_empires"].isEnabled() is True

        win.terrain_workflow_panel.launch_empires_button.click()
        assert len(launched_cmds) == 1
        assert launched_cmds[0][-2:] == ["+map", "emp_gui_launch"]
    finally:
        win.close()


def test_compile_profiles_005_session_restart_bsp_discovery_and_deploy_warning(tmp_path: Path) -> None:
    from source.compiler import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity

    _app = QApplication.instance() or QApplication([])
    game_dir = _make_fake_empires_root(tmp_path, with_hl2_exe=True)
    state = replace(new_project_state(), map_name="emp_restart_test")
    _write_fake_bsp(game_dir / "maps" / "emp_restart_test.bsp")
    settings = QSettings(str(tmp_path / "settings2.ini"), QSettings.Format.IniFormat)

    win = MainWindow(ProjectController(state), settings=settings, game_dir=game_dir, host_platform="Windows")
    try:
        # Even with deployed_bsp_path=None (fresh session), MainWindow discovers existing deployed BSP
        assert win.session.artifacts.deployed_bsp_path is None
        plan = win._workspace.current_empires_launch_plan()
        assert plan is not None and plan.available
        assert plan.map_name == "emp_restart_test"

        # client_deploy_failed diagnostic surfaces warning dialog & status bar warning
        fake_res = CompileResult(
            success=True,
            stage=CompileStage.VBSP,
            return_code=0,
            command=("vbsp.exe",),
            stdout="",
            stderr="",
            output_bsp_path=tmp_path / "emp_restart_test.bsp",
            duration_seconds=1.2,
            diagnostics=(
                CompileDiagnostic(
                    "client_deploy_failed",
                    "PermissionError: file locked by hl2.exe",
                    DiagnosticSeverity.WARNING,
                ),
            ),
        )
        win.session.set_compile_state(
            replace(win.session.compile_state, target_kind="starter", artifact_target="starter")
        )
        win._export_presenter.on_compile_succeeded(fake_res)
        assert win._compile_warning_dialog is not None
        assert "failed" in win.statusBar().currentMessage().lower()
    finally:
        win.close()
