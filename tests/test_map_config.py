"""Unit tests for Empires map config generation, validation, atomic I/O, and MapConfigWidget."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.project_state import MAX_MAP_CONFIG_CHARS
from source.map_config import (
    COMMON_EMPIRES_CVARS,
    MAP_CONFIG_PRESETS,
    default_map_config_template,
    deploy_map_config,
    format_cvar_snippet,
    is_map_config_blank,
    map_config_relative_path,
    normalize_map_config_text,
    render_map_config_preset,
    sanitize_map_name,
    validate_map_config_text,
    write_map_config,
)


REQUIRED_EMPIRES_CVARS = {
    "ef_baseswap",
    "emp_sv_refinery_multiplier",
    "emp_sv_reinforcement_multiplier_be",
    "emp_sv_reinforcement_multiplier_nf",
    "emp_sv_resource_multiplier_be",
    "emp_sv_resource_multiplier_nf",
    "emp_sv_vote_commander_time",
}


def test_common_cvars_and_default_template_document_all_required_convars() -> None:
    catalog_names = {cvar.name for cvar in COMMON_EMPIRES_CVARS}
    assert REQUIRED_EMPIRES_CVARS <= catalog_names

    template = default_map_config_template("Emp Canyon!")
    assert "cfg/maps/emp_canyon.cfg" in template
    assert "\r" not in template
    assert template.endswith("\n")
    for cvar in REQUIRED_EMPIRES_CVARS:
        assert cvar in template

    commented = default_map_config_template("emp_canyon", commented=True)
    assert "// ef_baseswap 0" in commented

    for preset in MAP_CONFIG_PRESETS:
        rendered = render_map_config_preset(preset.preset_id, "emp_test")
        assert rendered.endswith("\n")
        assert "\r" not in rendered

    with pytest.raises(KeyError):
        render_map_config_preset("does_not_exist")

    snippet = format_cvar_snippet("ef_baseswap", "1", include_comment=True)
    assert snippet.startswith("// ")
    assert snippet.endswith("\nef_baseswap 1")


def test_normalization_and_validation_rules() -> None:
    assert sanitize_map_name("  My Canyon Map!  ") == "my_canyon_map"
    assert sanitize_map_name("   ") == "mapire_map"
    assert map_config_relative_path("Emp Coast").as_posix() == "cfg/maps/emp_coast.cfg"

    assert is_map_config_blank("")
    assert is_map_config_blank("  \r\n\t \n ")
    assert not is_map_config_blank("ef_baseswap 0")

    assert normalize_map_config_text("  \r\n ") == ""
    assert normalize_map_config_text("ef_baseswap 0\r\nemp_sv_refinery_multiplier 1.5") == (
        "ef_baseswap 0\nemp_sv_refinery_multiplier 1.5\n"
    )
    assert validate_map_config_text("ef_baseswap 0\n") == ()

    with pytest.raises(TypeError):
        normalize_map_config_text(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NUL"):
        normalize_map_config_text("ef_baseswap 0\0")
    with pytest.raises(ValueError, match="maximum length"):
        normalize_map_config_text("a" * (MAX_MAP_CONFIG_CHARS + 1))
    with pytest.raises(ValueError, match="control"):
        normalize_map_config_text("ef_baseswap \x07")


def test_write_map_config_atomic_blank_handling_and_path_safety(tmp_path: Path) -> None:
    # Blank config skips creation cleanly.
    skipped = write_map_config("emp_canyon", "   \n\t ", tmp_path)
    assert skipped is None
    assert not (tmp_path / "cfg").exists()

    # Non-blank writes UTF-8 with LF endings and no leftover temp files.
    written = write_map_config("Emp Canyon", "ef_baseswap 0\r\nemp_sv_vote_commander_time 60", tmp_path)
    expected = tmp_path / "cfg" / "maps" / "emp_canyon.cfg"
    assert written == expected
    raw = expected.read_bytes()
    assert raw == b"ef_baseswap 0\nemp_sv_vote_commander_time 60\n"
    assert not list(expected.parent.glob(".*.tmp"))

    # Idempotent rewrite with overwrite=False succeeds when bytes match.
    same = write_map_config("emp_canyon", "ef_baseswap 0\nemp_sv_vote_commander_time 60\n", tmp_path, overwrite=False)
    assert same == expected

    # Different content with overwrite=False raises without clobbering.
    with pytest.raises(FileExistsError):
        write_map_config("emp_canyon", "ef_baseswap 1\n", tmp_path, overwrite=False)
    assert expected.read_bytes() == raw

    # remove_if_blank removes stale config cleanly.
    removed = write_map_config("emp_canyon", "   ", tmp_path, remove_if_blank=True)
    assert removed is None
    assert not expected.exists()

    # Path traversal and empty map names are rejected.
    for bad in ("", "   ", "../escape", "sub/map", r"sub\map", "a..b"):
        with pytest.raises(ValueError):
            write_map_config(bad, "ef_baseswap 0\n", tmp_path)


def test_deploy_map_config_writes_game_and_distinct_local_targets(tmp_path: Path) -> None:
    game_dir = tmp_path / "empires"
    local_dir = tmp_path / "export"

    result = deploy_map_config(
        "emp_valley",
        "ef_baseswap 0\r\nemp_sv_refinery_multiplier 1.25",
        game_dir=game_dir,
        local_output_root=local_dir,
    )
    assert result.written
    assert result.game_cfg_path == game_dir / "cfg" / "maps" / "emp_valley.cfg"
    assert result.local_cfg_path == local_dir / "cfg" / "maps" / "emp_valley.cfg"
    assert result.primary_path == result.game_cfg_path
    assert result.game_cfg_path.read_text(encoding="utf-8") == "ef_baseswap 0\nemp_sv_refinery_multiplier 1.25\n"
    assert result.local_cfg_path.read_text(encoding="utf-8") == "ef_baseswap 0\nemp_sv_refinery_multiplier 1.25\n"

    # When both point to the same directory, write once without duplicating local_cfg_path.
    dedup = deploy_map_config(
        "emp_valley",
        "ef_baseswap 1",
        game_dir=game_dir,
        local_output_root=game_dir,
    )
    assert dedup.game_cfg_path == game_dir / "cfg" / "maps" / "emp_valley.cfg"
    assert dedup.local_cfg_path is None
    assert dedup.game_cfg_path.read_text(encoding="utf-8") == "ef_baseswap 1\n"


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    from ui.theme import apply_theme

    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


def test_map_config_widget_api_signals_and_quick_inserts(app) -> None:
    from PySide6.QtGui import QFontDatabase
    from ui.map_config_widget import MapConfigWidget

    widget = MapConfigWidget("Emp Canyon")
    try:
        emitted: list[str] = []
        widget.config_changed.connect(emitted.append)

        assert widget.target_relative_path() == "cfg/maps/emp_canyon.cfg"
        assert "cfg/maps/emp_canyon.cfg" in widget.target_path_label.text()
        assert widget.config_text() == ""
        assert not widget.clear_button.isEnabled()

        # Editor uses portable system fixed font.
        fixed_family = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
        assert widget.editor.font().family() == fixed_family

        # Programmatic set_map_name updates live preview.
        widget.set_map_name("Desert Ridge 2")
        assert widget.target_relative_path() == "cfg/maps/desert_ridge_2.cfg"
        assert "cfg/maps/desert_ridge_2.cfg" in widget.target_path_label.text()

        # Programmatic set_config_text normalizes newlines without emitting config_changed.
        widget.set_config_text("ef_baseswap 1\r\n")
        assert widget.config_text() == "ef_baseswap 1\n"
        assert emitted == []
        assert widget.clear_button.isEnabled()

        # Clear button empties editor and emits config_changed("").
        widget.clear_button.click()
        assert widget.config_text() == ""
        assert emitted[-1] == ""
        assert not widget.clear_button.isEnabled()

        # Insert Empires Template button populates all 7 common ConVars and emits signal.
        widget.insert_template_button.click()
        text = widget.config_text()
        assert "cfg/maps/desert_ridge_2.cfg" in text
        for cvar in REQUIRED_EMPIRES_CVARS:
            assert cvar in text
        assert emitted[-1] == text

        # Quick-insert dropdown appends selected ConVar cleanly.
        idx = widget.cvar_combo.findData("emp_sv_vote_commander_time")
        assert idx >= 0
        widget.cvar_combo.setCurrentIndex(idx)
        before_len = len(emitted)
        widget.insert_cvar_button.click()
        assert len(emitted) == before_len + 1
        assert widget.config_text().rstrip().endswith("emp_sv_vote_commander_time 90")

        # Preset insertion works cleanly when blank and appends cleanly when non-blank.
        widget.clear_config()
        widget.insert_preset("fast_economy")
        assert "emp_sv_refinery_multiplier 1.5" in widget.config_text()

        # Validation warning surfaces cleanly for oversized config.
        widget.set_config_text("x" * (MAX_MAP_CONFIG_CHARS + 10))
        assert not widget.validation_label.isHidden()
        assert "maximum length" in widget.validation_label.text()
    finally:
        widget.close()
