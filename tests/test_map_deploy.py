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
