"""Focused tests for the V2 deployment-gate adapter."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import Base, Faction, GridSampling, Point2D, ProjectState, Resource, Route, RouteType, TerrainSettings, TerrainStyle, generate_terrain
from source.deployment import DeploymentGateRequest, run_deployment_gate
from source.compiler.results import CompileStage
import source.deployment.service as deployment
from tools import runtime_smoke


def _state_with_committed_terrain() -> ProjectState:
    state = ProjectState(
        map_name="deployment_gate_fixture",
        map_width_hu=4096.0,
        map_height_hu=2048.0,
        seed=707,
        be_base=Base(Faction.BE, -1400.0, 0.0),
        nf_base=Base(Faction.NF, 1400.0, 0.0),
        resources=(Resource("gate-west", -700.0, -300.0), Resource("gate-east", 700.0, 300.0)),
        routes=(Route("gate-main", RouteType.MAIN, (Point2D(-1400.0, 0.0), Point2D(0.0, 0.0), Point2D(1400.0, 0.0)), 384.0),),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    return replace(state, terrain_result=generate_terrain(state, sampling=GridSampling(33, 17)))


def test_request_requires_the_exact_committed_terrain_result() -> None:
    with pytest.raises(ValueError, match="committed TerrainResult"):
        DeploymentGateRequest(ProjectState(map_name="missing-terrain"))


def test_gate_forwards_project_state_and_returns_structured_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state_with_committed_terrain()
    fake_bsp = Path("/external/deployment-gate/tg_runtime_smoke_commit_gate.bsp")
    captured: dict[str, object] = {}
    compile_result = SimpleNamespace(
        success=True,
        stage=CompileStage.VBSP,
        return_code=0,
        output_bsp_path=fake_bsp.with_name("wrapper.bsp"),
        diagnostics=(),
    )
    process = SimpleNamespace(
        return_code=0,
        timed_out=False,
        graceful_shutdown=True,
        forced_termination=False,
        remaining_processes=(),
        stable_seconds=2.0,
        console_status=SimpleNamespace(map_name="tg_runtime_smoke_commit_gate"),
    )
    fake = SimpleNamespace(
        success=True,
        map_name="tg_runtime_smoke_commit_gate",
        artifact_digests=(("starter_compile_wrapper.vmf", "vmf-digest"), ("starter_candidate.vmf", "starter-digest")),
        deployed_bsp_digest="bsp-digest",
        deployed_bsp_path=fake_bsp,
        compile_result=compile_result,
        process=process,
        level=runtime_smoke.RuntimeLevel.MAP_LOADED,
        bsp_inspection=SimpleNamespace(valid=True, entity_counts=(("worldspawn", 1),)),
        entity_evidence=None,
        cleanup=SimpleNamespace(success=True, removed_paths=(fake_bsp,), remaining_paths=(), kept_paths=()),
        diagnostics=(),
    )

    def fake_run_runtime_smoke(**kwargs):
        captured.update(kwargs)
        return fake

    monkeypatch.setattr(deployment.runtime_smoke, "run_runtime_smoke", fake_run_runtime_smoke)
    result = run_deployment_gate(
        DeploymentGateRequest(
            project_state=state,
            output=Path("/external/deployment-gate/run"),
            run_id="gate",
            server=Path("/external/deployment-gate/server"),
            game=Path("/external/deployment-gate/game"),
            compiler=Path("/external/deployment-gate/vbsp"),
        )
    )

    assert captured["project_state"] is state
    assert result.success
    assert result.project_seed == 707
    assert result.vmf_hash == "vmf-digest"
    assert result.bsp_hash == "bsp-digest"
    assert result.map_load_result["status"] == "verified"
    assert result.entity_verification["status"] == "verified"
    assert result.cleanup_result["status"] == "success"
    assert result.to_dict()["map_name"] == result.map_name


def test_deployment_service_raises_clear_error_when_runtime_smoke_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    monkeypatch.setattr(deployment, "runtime_smoke", None)
    real_import = builtins.__import__

    def _block_tools(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tools" or name.startswith("tools."):
            raise ModuleNotFoundError("No module named 'tools'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_tools)
    with pytest.raises(RuntimeError, match="tools.runtime_smoke"):
        deployment._require_runtime_smoke()
