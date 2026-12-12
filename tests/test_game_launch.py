"""Cross-platform tests for Steam-first Empires launching, GameLaunchOptions, and LaunchOptionsDialog."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from source.compiler.game_launch import (
    BSP_HEADER_MAGIC,
    DISPLAY_MODE_BORDERLESS,
    DISPLAY_MODE_FULLSCREEN,
    DISPLAY_MODE_STEAM_DEFAULT,
    DISPLAY_MODE_WINDOWED,
    EMPIRES_STEAM_APP_ID,
    GameLaunchMode,
    GameLaunchOptions,
    launch_empires_map,
    launch_map_in_empires,
    parse_extra_launch_args,
    plan_empires_launch,
    resolve_empires_launch_plan,
    validate_extra_launch_args,
)


def _write_valid_bsp(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BSP_HEADER_MAGIC + b"\x14\x00\x00\x00" + b"\x00" * 128)
    return path


def _make_steam_empires_tree(
    tmp_path: Path,
    *,
    with_steam_exe: bool = True,
    with_hl2_exe: bool = True,
    with_hl2_sh: bool = False,
) -> tuple[Path, Path]:
    steam_root = tmp_path / "Steam"
    empires_root = steam_root / "steamapps" / "common" / "Empires"
    game_dir = empires_root / "empires"
    (game_dir / "maps").mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    steam_exe = steam_root / "steam.exe"
    if with_steam_exe:
        steam_exe.write_bytes(b"MZ" + b"\x00" * 32)
    if with_hl2_exe:
        (empires_root / "hl2.exe").write_bytes(b"MZ" + b"\x00" * 32)
    if with_hl2_sh:
        (empires_root / "hl2.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    return game_dir, steam_exe


def test_windows_prefers_steam_cli_over_direct_hl2_exe(tmp_path: Path) -> None:
    game_dir, steam_exe = _make_steam_empires_tree(tmp_path, with_steam_exe=True, with_hl2_exe=True)
    _write_valid_bsp(game_dir / "maps" / "emp_canyon_test.bsp")

    # Auto-discovers steam.exe from ancestor Steam library root and prefers Steam over hl2.exe!
    plan = resolve_empires_launch_plan(game_dir, "emp_canyon_test", host_platform="Windows")
    assert plan.available
    assert plan.mode is GameLaunchMode.STEAM_CLI
    assert Path(plan.command[0]) == steam_exe
    assert plan.command[1:3] == ("-applaunch", EMPIRES_STEAM_APP_ID)
    assert "-console" in plan.command
    assert "-novid" in plan.command
    assert "-hijack" not in plan.command
    assert plan.command[-2:] == ("+map", "emp_canyon_test")

    # Also works via explicit steam_executable and plan_empires_launch alias.
    explicit_steam = tmp_path / "custom_steam.exe"
    explicit_steam.write_bytes(b"MZ")
    plan2 = plan_empires_launch(
        game_dir, "emp_canyon_test", host_platform="Windows", steam_executable=explicit_steam
    )
    assert plan2.mode is GameLaunchMode.STEAM_CLI
    assert Path(plan2.command[0]) == explicit_steam


def test_windows_steam_uri_fallback_and_direct_hl2_opt_in_and_fallback(tmp_path: Path) -> None:
    game_dir, _steam_exe = _make_steam_empires_tree(tmp_path, with_steam_exe=False, with_hl2_exe=True)
    _write_valid_bsp(game_dir / "maps" / "emp_coast_test.bsp")
    fake_rundll = tmp_path / "rundll32.exe"
    fake_rundll.write_bytes(b"MZ")

    # When steam.exe is absent but Windows URI handler exists, prefer Steam URI over direct hl2.exe.
    uri_plan = resolve_empires_launch_plan(
        game_dir,
        "emp_coast_test",
        host_platform="Windows",
        steam_executable="",
        uri_handler_executable=fake_rundll,
        options=GameLaunchOptions(display_mode=DISPLAY_MODE_BORDERLESS, width=1920, height=1080),
    )
    assert uri_plan.available
    assert uri_plan.mode is GameLaunchMode.STEAM_URI
    assert uri_plan.command[:2] == (str(fake_rundll), "url.dll,FileProtocolHandler")
    assert uri_plan.command[2].startswith(f"steam://rungameid/{EMPIRES_STEAM_APP_ID}//")
    assert "-windowed%20-noborder%20-w%201920%20-h%201080%20+map%20emp_coast_test" in uri_plan.command[2]

    # When neither Steam CLI nor URI handler is available, cleanly falls back to direct hl2.exe.
    fallback_plan = resolve_empires_launch_plan(
        game_dir,
        "emp_coast_test",
        host_platform="Windows",
        steam_executable="",
        uri_handler_executable="",
    )
    assert fallback_plan.available
    assert fallback_plan.mode is GameLaunchMode.WINDOWS_DIRECT
    assert fallback_plan.command[0].endswith("hl2.exe")
    assert "-hijack" in fallback_plan.command

    # Explicit prefer_steam=False selects direct hl2.exe even when steam.exe is present!
    game_dir_both, steam_exe = _make_steam_empires_tree(tmp_path / "both", with_steam_exe=True, with_hl2_exe=True)
    _write_valid_bsp(game_dir_both / "maps" / "emp_direct.bsp")
    direct_plan = resolve_empires_launch_plan(
        game_dir_both,
        "emp_direct",
        host_platform="Windows",
        steam_executable=steam_exe,
        options=GameLaunchOptions(prefer_steam=False, display_mode=DISPLAY_MODE_WINDOWED, width=1600, height=900),
    )
    assert direct_plan.available
    assert direct_plan.mode is GameLaunchMode.WINDOWS_DIRECT
    assert direct_plan.command[0].endswith("hl2.exe")
    assert direct_plan.command[1:3] == ("-game", "./empires")
    assert "-steam" in direct_plan.command
    assert "-forceallmips" in direct_plan.command
    assert ("+r_hunkalloclightmaps", "0") == direct_plan.command[
        direct_plan.command.index("+r_hunkalloclightmaps") : direct_plan.command.index("+r_hunkalloclightmaps") + 2
    ]
    assert ("-windowed", "-w", "1600", "-h", "900", "+map", "emp_direct") == direct_plan.command[-7:]
    assert ("SteamAppId", EMPIRES_STEAM_APP_ID) in direct_plan.env_overrides

    # Default Steam launch emits NO resolution or display-mode flags so Empires' saved video settings apply.
    default_steam = resolve_empires_launch_plan(
        game_dir_both,
        "emp_direct",
        host_platform="Windows",
        steam_executable=steam_exe,
    )
    for flag in ("-w", "-h", "-windowed", "-noborder", "-fullscreen"):
        assert flag not in default_steam.command


def test_linux_respects_prefer_steam_and_options(tmp_path: Path) -> None:
    game_dir, _ = _make_steam_empires_tree(tmp_path, with_steam_exe=False, with_hl2_exe=True, with_hl2_sh=True)
    _write_valid_bsp(game_dir / "maps" / "emp_linux.bsp")
    fake_steam = tmp_path / "bin" / "steam"
    fake_steam.parent.mkdir(parents=True, exist_ok=True)
    fake_steam.write_text("#!/bin/sh\n", encoding="utf-8")

    steam_plan = resolve_empires_launch_plan(
        game_dir,
        "emp_linux",
        host_platform="Linux",
        steam_executable=fake_steam,
        options=GameLaunchOptions(display_mode=DISPLAY_MODE_FULLSCREEN, width=2560, height=1440, prefer_steam=True),
    )
    assert steam_plan.mode is GameLaunchMode.STEAM_CLI
    assert ("-fullscreen", "-w", "2560", "-h", "1440", "+map", "emp_linux") == steam_plan.command[-7:]

    native_plan = resolve_empires_launch_plan(
        game_dir,
        "emp_linux",
        host_platform="Linux",
        steam_executable=fake_steam,
        options=GameLaunchOptions(prefer_steam=False),
    )
    assert native_plan.mode is GameLaunchMode.NATIVE_LINUX
    assert native_plan.command[0].endswith("hl2.sh")


def test_game_launch_options_display_modes_resolution_extra_args_and_json_roundtrip(tmp_path: Path) -> None:
    # Display modes
    assert GameLaunchOptions(display_mode=DISPLAY_MODE_STEAM_DEFAULT).to_cli_args() == ()
    assert GameLaunchOptions(display_mode=DISPLAY_MODE_WINDOWED).to_cli_args() == ("-windowed",)
    assert GameLaunchOptions(display_mode=DISPLAY_MODE_BORDERLESS).to_cli_args() == ("-windowed", "-noborder")
    assert GameLaunchOptions(display_mode=DISPLAY_MODE_FULLSCREEN).to_cli_args() == ("-fullscreen",)

    # Resolution emitted only when both width and height are set
    assert GameLaunchOptions(width=1920, height=1080).to_cli_args() == ("-w", "1920", "-h", "1080")
    assert GameLaunchOptions(width=1920, height=None).to_cli_args() == ()
    assert GameLaunchOptions(width=None, height=1080).to_cli_args() == ()

    # Validation of invalid mode / bounds
    with pytest.raises(ValueError):
        GameLaunchOptions(display_mode="invalid_mode")
    with pytest.raises(ValueError):
        GameLaunchOptions(width=100, height=1080)
    with pytest.raises(ValueError):
        GameLaunchOptions(width=1920, height=99999)

    # Extra args parsing via shlex.split and deduplication of -console/-novid
    assert parse_extra_launch_args('-high -threads 4 +sv_cheats 1 +hostname "My Map"') == (
        "-high", "-threads", "4", "+sv_cheats", "1", "+hostname", "My Map",
    )
    opts = GameLaunchOptions(
        display_mode=DISPLAY_MODE_BORDERLESS,
        width=1920,
        height=1080,
        extra_args="-novid -dxlevel 95 +mat_hdr_level 2",
        prefer_steam=True,
    )
    assert opts.to_cli_args() == ("-windowed", "-noborder", "-w", "1920", "-h", "1080", "-novid", "-dxlevel", "95", "+mat_hdr_level", "2")

    # JSON round-trip & resilient deserialization
    encoded = json.dumps(opts.to_dict())
    assert GameLaunchOptions.from_dict(json.loads(encoded)) == opts
    assert GameLaunchOptions.from_dict(None) == GameLaunchOptions()
    corrupt = GameLaunchOptions.from_dict({
        "display_mode": "bogus",
        "width": "not_an_int",
        "height": -5,
        "extra_args": "-high; rm -rf /",
        "prefer_steam": "false",
    })
    assert corrupt.display_mode == DISPLAY_MODE_STEAM_DEFAULT
    assert corrupt.width is None and corrupt.height is None
    assert corrupt.extra_args == ""
    assert corrupt.prefer_steam is False

    # Shell injection & metacharacter rejection
    for bad in (
        "-high; calc.exe",
        "-high | cat",
        "-high && whoami",
        "-high `id`",
        "-high $(id)",
        "-high > out.txt",
        "-high\n-novid",
        "-high\x00-novid",
        '-unclosed "quote',
    ):
        ok, msg = validate_extra_launch_args(bad)
        assert not ok and msg
        with pytest.raises(ValueError):
            parse_extra_launch_args(bad)

    # Plan returns structured unavailable error on bad extra_args and deduplicates -novid on valid args
    game_dir, steam_exe = _make_steam_empires_tree(tmp_path)
    _write_valid_bsp(game_dir / "maps" / "emp_args.bsp")

    bad_plan = resolve_empires_launch_plan(
        game_dir, "emp_args", host_platform="Windows", steam_executable=steam_exe,
        options=GameLaunchOptions(extra_args="-high; quit"),
    )
    assert not bad_plan.available
    assert bad_plan.diagnostic_code == "invalid_launch_options"

    good_plan = resolve_empires_launch_plan(
        game_dir, "emp_args", host_platform="Windows", steam_executable=steam_exe, options=opts
    )
    assert good_plan.available
    assert good_plan.command.count("-novid") == 1
    assert "-dxlevel" in good_plan.command and "95" in good_plan.command


def test_launch_empires_map_helper_uses_shell_free_popen(tmp_path: Path) -> None:
    game_dir, steam_exe = _make_steam_empires_tree(tmp_path)
    _write_valid_bsp(game_dir / "maps" / "emp_spawn.bsp")
    captured: list[tuple[list[str], dict[str, object]]] = []

    def _fake_popen(cmd, **kwargs):
        captured.append((list(cmd), kwargs))
        return SimpleNamespace(pid=7777)

    opts = GameLaunchOptions(display_mode=DISPLAY_MODE_WINDOWED, width=1280, height=720, extra_args="-high")
    result = launch_empires_map(
        game_dir,
        "emp_spawn",
        options=opts,
        host_platform="Windows",
        steam_executable=steam_exe,
        popen_fn=_fake_popen,
    )
    assert result.launched is True
    assert result.pid == 7777
    assert result.plan.mode is GameLaunchMode.STEAM_CLI
    assert len(captured) == 1
    cmd, kwargs = captured[0]
    assert kwargs["shell"] is False
    assert cmd[:3] == [str(steam_exe), "-applaunch", EMPIRES_STEAM_APP_ID]
    assert cmd[-8:] == ["-windowed", "-w", "1280", "-h", "720", "-high", "+map", "emp_spawn"]

    # Also supports launching an already-built GameLaunchPlan directly.
    result2 = launch_empires_map(result.plan, popen_fn=_fake_popen)
    assert result2.launched is True
    assert launch_map_in_empires(result.plan, popen_fn=_fake_popen).launched is True


def test_launch_options_dialog_headless_qt_smoke(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QDialogButtonBox

    from ui.launch_options_dialog import LaunchOptionsDialog

    _app = QApplication.instance() or QApplication([])
    game_dir, _steam_exe = _make_steam_empires_tree(tmp_path)
    _write_valid_bsp(game_dir / "maps" / "emp_ui_test.bsp")

    initial = GameLaunchOptions(
        display_mode=DISPLAY_MODE_BORDERLESS,
        width=1920,
        height=1080,
        extra_args="-high -threads 4",
        prefer_steam=True,
    )
    dlg = LaunchOptionsDialog(initial, map_name="emp_ui_test", game_dir=game_dir, host_platform="Windows")
    try:
        assert dlg.options() == initial
        preview = dlg.preview_command_text()
        assert "-windowed" in preview and "-noborder" in preview
        assert "-w 1920 -h 1080" in preview
        assert "+map emp_ui_test" in preview

        # Switch to custom resolution & direct hl2.exe mode
        custom_idx = dlg.resolution_combo.findData("custom")
        assert custom_idx >= 0
        dlg.resolution_combo.setCurrentIndex(custom_idx)
        assert dlg.width_spin.isEnabled() and dlg.height_spin.isEnabled()
        dlg.width_spin.setValue(1440)
        dlg.height_spin.setValue(900)
        dlg.prefer_steam_checkbox.setChecked(False)

        updated = dlg.options()
        assert updated.width == 1440 and updated.height == 900
        assert updated.prefer_steam is False
        assert "hl2.exe" in dlg.preview_command_text()

        # Invalid extra args disables OK button and shows inline validation error
        ok_btn = dlg.button_box.button(QDialogButtonBox.StandardButton.Ok)
        assert ok_btn is not None and ok_btn.isEnabled()
        dlg.extra_args_edit.setText("-high; bad")
        assert not ok_btn.isEnabled()
        assert not dlg.validation_label.isHidden()

        # Fixing extra args re-enables OK and restores preview
        dlg.extra_args_edit.setText("+sv_cheats 1")
        assert ok_btn.isEnabled()
        assert dlg.validation_label.isHidden()
        assert "+sv_cheats 1" in dlg.preview_command_text()

        # Restore Defaults resets to clean GameLaunchOptions()
        restore_btn = dlg.button_box.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        assert restore_btn is not None
        restore_btn.click()
        assert dlg.options() == GameLaunchOptions()
    finally:
        dlg.close()
