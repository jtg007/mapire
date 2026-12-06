"""Deploy service (D-105): isolated-server guard, idempotence, no overwrite."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from source.deployment import DeployRequest, deploy_map
from source.deployment.map_deploy import assert_not_original_server
from tools import runtime_smoke


@pytest.fixture
def home(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    return fake_home


def _server(root: Path) -> Path:
    (root / "empires" / "maps").mkdir(parents=True)
    return root


def _bsp(tmp_path: Path, data: bytes = b"BSPDATA") -> Path:
    path = tmp_path / "in.bsp"
    path.write_bytes(data)
    return path


def test_success_copies_and_hashes(home, tmp_path):
    server = _server(tmp_path / "srv")
    bsp = _bsp(tmp_path)

    result = deploy_map(DeployRequest(bsp, server, "tg_test"))

    assert result.success and result.diagnostics == ()
    assert result.deployed_bsp_path.read_bytes() == b"BSPDATA"
    assert result.bsp_sha256 == hashlib.sha256(b"BSPDATA").hexdigest()
    assert not list((server / "empires" / "maps").glob(".*.tmp"))


def test_second_deploy_is_idempotent(home, tmp_path):
    server = _server(tmp_path / "srv")
    request = DeployRequest(_bsp(tmp_path), server, "tg_test")
    assert deploy_map(request).success
    assert deploy_map(request).success


def test_different_content_is_never_overwritten(home, tmp_path):
    server = _server(tmp_path / "srv")
    assert deploy_map(DeployRequest(_bsp(tmp_path), server, "tg_test")).success

    result = deploy_map(DeployRequest(_bsp(tmp_path, b"OTHER"), server, "tg_test"))

    assert not result.success
    assert result.diagnostics == ("target_exists_different",)
    assert (server / "empires" / "maps" / "tg_test.bsp").read_bytes() == b"BSPDATA"


def test_missing_bsp_and_missing_server(home, tmp_path):
    server = _server(tmp_path / "srv")
    assert deploy_map(DeployRequest(tmp_path / "nope.bsp", server, "m")).diagnostics == ("bsp_missing",)
    assert deploy_map(DeployRequest(_bsp(tmp_path), tmp_path / "none", "m")).diagnostics == ("server_maps_dir_missing",)


def test_original_server_is_rejected(home, tmp_path):
    original = _server(home / "empires-dedicated-server")

    result = deploy_map(DeployRequest(_bsp(tmp_path), original, "tg_test"))

    assert result.diagnostics == ("original_server_forbidden",)
    assert not (original / "empires" / "maps" / "tg_test.bsp").exists()
    with pytest.raises(ValueError):
        assert_not_original_server(original / "empires")


@pytest.mark.parametrize("name", ["Bad", "a b", "../x", ""])
def test_bad_map_name(home, tmp_path, name):
    with pytest.raises(ValueError):
        DeployRequest(_bsp(tmp_path), tmp_path, name)


def test_nav_is_copied_with_bsp(home, tmp_path):
    server = _server(tmp_path / "srv")
    nav = tmp_path / "in.nav"
    nav.write_bytes(b"NAV")

    result = deploy_map(DeployRequest(_bsp(tmp_path), server, "tg_test", nav_path=nav))

    assert result.success
    assert result.deployed_nav_path.read_bytes() == b"NAV"


def test_runtime_smoke_never_picks_original_server(home, tmp_path):
    original = _server(home / "empires-dedicated-server")
    game, error = runtime_smoke._resolve_game(original / "empires")
    assert game is None and error.code == "original_server_forbidden"


def test_map_config_is_deployed_to_server_and_local_output_atomically(home, tmp_path):
    server = _server(tmp_path / "srv")
    local_out = tmp_path / "local_export"
    bsp = _bsp(tmp_path)
    cfg = "ef_baseswap 0\r\nemp_sv_refinery_multiplier 1.5"

    result = deploy_map(
        DeployRequest(bsp, server, "tg_cfg_map", map_config_text=cfg, local_output_root=local_out)
    )

    assert result.success and result.diagnostics == ()
    expected_cfg = server / "empires" / "cfg" / "maps" / "tg_cfg_map.cfg"
    expected_local = local_out / "cfg" / "maps" / "tg_cfg_map.cfg"
    assert result.map_cfg_path == expected_cfg
    assert result.deployed_cfg_path == expected_cfg
    assert result.local_map_cfg_path == expected_local
    assert expected_cfg.read_bytes() == b"ef_baseswap 0\nemp_sv_refinery_multiplier 1.5\n"
    assert expected_local.read_bytes() == b"ef_baseswap 0\nemp_sv_refinery_multiplier 1.5\n"
    assert result.to_dict()["map_cfg_path"] == str(expected_cfg)
    assert result.to_dict()["local_map_cfg_path"] == str(expected_local)

    # Identical redeploy is idempotent.
    repeat = deploy_map(
        DeployRequest(bsp, server, "tg_cfg_map", map_config_text=cfg, local_output_root=local_out)
    )
    assert repeat.success and repeat.map_cfg_path == expected_cfg


def test_blank_map_config_is_skipped_and_conflict_aborts_entire_deploy(home, tmp_path):
    server = _server(tmp_path / "srv")
    bsp = _bsp(tmp_path)

    # Blank / whitespace map config creates no cfg/maps file.
    blank_res = deploy_map(DeployRequest(bsp, server, "tg_blank", map_config_text="  \r\n\t "))
    assert blank_res.success
    assert blank_res.map_cfg_path is None
    assert not (server / "empires" / "cfg").exists()

    # Pre-existing differing cfg blocks deployment atomically so BSP is not written either.
    conflict_cfg = server / "empires" / "cfg" / "maps" / "tg_conflict.cfg"
    conflict_cfg.parent.mkdir(parents=True)
    conflict_cfg.write_text("ef_baseswap 1\n", encoding="utf-8")

    conflict_res = deploy_map(
        DeployRequest(bsp, server, "tg_conflict", map_config_text="ef_baseswap 0\n")
    )
    assert not conflict_res.success
    assert conflict_res.diagnostics == ("target_exists_different",)
    assert not (server / "empires" / "maps" / "tg_conflict.bsp").exists()
    assert conflict_cfg.read_text(encoding="utf-8") == "ef_baseswap 1\n"

    # Rejects original server as local_output_root too.
    original = _server(home / "empires-dedicated-server")
    orig_res = deploy_map(
        DeployRequest(bsp, server, "tg_orig_local", map_config_text="ef_baseswap 0\n", local_output_root=original)
    )
    assert orig_res.diagnostics == ("original_server_forbidden",)


def test_deployment_gate_writes_map_config_to_game_and_output(home, tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from core import (
        Base,
        Faction,
        GridSampling,
        Point2D,
        ProjectState,
        Resource,
        Route,
        RouteType,
        TerrainSettings,
        TerrainStyle,
        generate_terrain,
    )
    from source.compiler.results import CompileStage
    from source.deployment import DeploymentGateRequest, run_deployment_gate
    import source.deployment.service as deploy_service

    state = ProjectState(
        map_name="emp_gate_cfg",
        map_width_hu=4096.0,
        map_height_hu=2048.0,
        seed=99,
        be_base=Base(Faction.BE, -1400.0, 0.0),
        nf_base=Base(Faction.NF, 1400.0, 0.0),
        resources=(Resource("w", -600.0, 0.0), Resource("e", 600.0, 0.0)),
        routes=(Route("main", RouteType.MAIN, (Point2D(-1400.0, 0.0), Point2D(1400.0, 0.0)), 384.0),),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        map_config_text="ef_baseswap 0\nemp_sv_vote_commander_time 60\n",
    )
    state = replace(state, terrain_result=generate_terrain(state, sampling=GridSampling(33, 17)))

    game_dir = tmp_path / "empires"
    game_dir.mkdir()
    out_dir = tmp_path / "export_out"
    fake_bsp = game_dir / "maps" / "emp_gate_cfg.bsp"

    fake = SimpleNamespace(
        success=True,
        map_name="emp_gate_cfg",
        artifact_digests=(("starter_compile_wrapper.vmf", "vmf-sha"),),
        deployed_bsp_digest="bsp-sha",
        deployed_bsp_path=fake_bsp,
        compile_result=SimpleNamespace(
            success=True,
            stage=CompileStage.VBSP,
            return_code=0,
            output_bsp_path=fake_bsp,
            diagnostics=(),
        ),
        process=SimpleNamespace(
            return_code=0,
            timed_out=False,
            graceful_shutdown=True,
            forced_termination=False,
            remaining_processes=(),
            stable_seconds=1.0,
            console_status=SimpleNamespace(map_name="emp_gate_cfg"),
        ),
        level=runtime_smoke.RuntimeLevel.MAP_LOADED,
        bsp_inspection=SimpleNamespace(valid=True, entity_counts=(("worldspawn", 1),)),
        entity_evidence=None,
        cleanup=SimpleNamespace(success=True, removed_paths=(), remaining_paths=(), kept_paths=()),
        diagnostics=(),
    )
    monkeypatch.setattr(deploy_service.runtime_smoke, "run_runtime_smoke", lambda **kwargs: fake)

    result = run_deployment_gate(
        DeploymentGateRequest(
            project_state=state,
            output=out_dir,
            game=game_dir,
        )
    )
    assert result.success
    assert result.map_cfg_path == game_dir / "cfg" / "maps" / "emp_gate_cfg.cfg"
    assert result.local_map_cfg_path == out_dir / "cfg" / "maps" / "emp_gate_cfg.cfg"
    assert result.map_cfg_path.read_text(encoding="utf-8") == "ef_baseswap 0\nemp_sv_vote_commander_time 60\n"
    assert result.local_map_cfg_path.read_text(encoding="utf-8") == "ef_baseswap 0\nemp_sv_vote_commander_time 60\n"
    assert result.to_dict()["map_cfg_path"] == str(result.map_cfg_path)

    # Dry-run writes nothing even when map_config_text is set.
    dry_game = tmp_path / "dry_game"
    dry_game.mkdir()
    dry_res = run_deployment_gate(
        DeploymentGateRequest(project_state=state, game=dry_game, dry_run=True)
    )
    assert dry_res.success
    assert dry_res.map_cfg_path is None
    assert not (dry_game / "cfg").exists()
