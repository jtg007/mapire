"""Domain tests for VRAD foliage alpha-shadow `.rad` generation and compiler wiring."""

from __future__ import annotations

from pathlib import Path

from source.compiler.foliage_rad import (
    FOLIAGE_RAD_NAME,
    build_foliage_rad_text,
    foliage_rad_model_paths,
    install_foliage_rad,
)
from source.compiler.lighting import LightingCompileRequest
from source.prop_catalog import BANNED_PROP_MODEL_SUBSTRINGS


def test_foliage_rad_lists_verified_foliage_and_excludes_rocks_and_banned_models() -> None:
    paths = foliage_rad_model_paths()
    assert len(paths) >= 15
    assert paths == tuple(sorted(set(paths)))
    assert any("rappe_fir01.mdl" in p for p in paths)
    assert any("orexcluster2a_static.mdl" in p for p in paths)
    assert any("skybox_cheap.mdl" in p for p in paths)
    assert not any("rockcliff" in p or "rocklarge" in p or "rockmedium" in p for p in paths)
    for banned in BANNED_PROP_MODEL_SUBSTRINGS:
        assert not any(banned in p.lower() for p in paths)


def test_foliage_rad_text_and_atomic_idempotent_install(tmp_path: Path) -> None:
    text = build_foliage_rad_text()
    lines = [line for line in text.splitlines() if line]
    assert len(lines) == len(foliage_rad_model_paths())
    assert all(not line.startswith("//") for line in lines)
    assert all(line.startswith("forcetextureshadow ") and line.endswith(".mdl") for line in lines)

    installed = install_foliage_rad(tmp_path)
    assert installed == tmp_path / FOLIAGE_RAD_NAME
    assert installed.read_text(encoding="utf-8") == text
    first_mtime = installed.stat().st_mtime_ns
    assert install_foliage_rad(tmp_path) == installed
    assert installed.stat().st_mtime_ns == first_mtime


def test_lighting_compile_request_passes_lights_flag_to_vrad(tmp_path: Path) -> None:
    vvis = tmp_path / "vvis.exe"
    vrad = tmp_path / "vrad.exe"
    bsp = tmp_path / "map.bsp"
    game = tmp_path / "empires"
    game.mkdir()

    # Before mapire_foliage.rad exists, VRAD command omits -lights.
    req = LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game,
        static_prop_lighting=True,
    )
    assert "-lights" not in req.command(vrad)

    # Once mapire_foliage.rad is installed in game_path, VRAD command includes -textureshadows and -lights.
    install_foliage_rad(game)
    cmd = req.command(vrad)
    assert "-textureshadows" in cmd
    assert "-lights" in cmd
    assert cmd[cmd.index("-lights") + 1] == FOLIAGE_RAD_NAME

    # When static_prop_lighting is disabled, -lights is omitted even if the file exists.
    req_off = LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=vvis,
        vrad_executable=vrad,
        game_path=game,
        static_prop_lighting=False,
    )
    assert "-lights" not in req_off.command(vrad)
