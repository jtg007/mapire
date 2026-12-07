"""The V2 deployment gate, built on the existing runtime-smoke service.

This module owns no compiler or server process logic. It validates the
deployment input boundary, supplies committed V2 state to the existing
``tools.runtime_smoke`` orchestration, and exposes the result in a small,
stable machine-readable shape for CLI and future UI callers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

from core import ProjectState

try:
    from tools import runtime_smoke
except ModuleNotFoundError:  # pragma: no cover - optional headless QA tool absent in frozen builds
    runtime_smoke = None  # type: ignore[assignment]


def _require_runtime_smoke():
    global runtime_smoke
    if runtime_smoke is None:
        try:
            from tools import runtime_smoke as _mod
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Deployment gate requires the optional headless QA module 'tools.runtime_smoke', "
                "which is not bundled in standalone desktop builds."
            ) from exc
        runtime_smoke = _mod
    return runtime_smoke

from ..map_config import deploy_map_config, is_map_config_blank, normalize_map_config_text
from .map_deploy import assert_not_original_server


@dataclass(frozen=True)
class DeploymentGateRequest:
    """Explicit inputs for one isolated generated-map deployment gate."""

    project_state: ProjectState
    output: Path | None = None
    timeout_seconds: float = 120.0
    server: Path | None = None
    game: Path | None = None
    compiler: Path | None = None
    launcher: tuple[str, ...] = ()
    run_id: str | None = None
    dry_run: bool = False
    keep_artifacts: bool = False
    map_config_text: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.project_state, ProjectState):
            raise TypeError("project_state must be a ProjectState")
        if self.project_state.terrain_result is None:
            raise ValueError("project_state must contain the committed TerrainResult")
        if not math.isfinite(float(self.timeout_seconds)) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and greater than zero")
        for name in ("output", "server", "game", "compiler"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if isinstance(self.launcher, str):
            raise TypeError("launcher must be a tuple of executable arguments")
        normalized_launcher = tuple(str(argument) for argument in self.launcher)
        if any(not argument for argument in normalized_launcher):
            raise ValueError("launcher arguments must be non-empty")
        object.__setattr__(self, "launcher", normalized_launcher)
        if self.map_config_text is not None:
            normalized_cfg = normalize_map_config_text(self.map_config_text, ensure_trailing_newline=True)
            object.__setattr__(self, "map_config_text", normalized_cfg)


@dataclass(frozen=True)
class DeploymentGateResult:
    """Minimal structured outcome of one deployment-gate attempt."""

    success: bool
    run_id: str
    project_seed: int
    vmf_hash: str | None
    bsp_hash: str | None
    map_name: str
    compile_result: Mapping[str, object]
    deployment_location: str | None
    server_launch_result: Mapping[str, object]
    map_load_result: Mapping[str, object]
    entity_verification: Mapping[str, object]
    cleanup_result: Mapping[str, object]
    failure_reason: str | None
    map_cfg_path: Path | None = None
    local_map_cfg_path: Path | None = None

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible data without leaking the live result object."""

        return {
            "success": self.success,
            "run_id": self.run_id,
            "project_seed": self.project_seed,
            "vmf_hash": self.vmf_hash,
            "bsp_hash": self.bsp_hash,
            "map_name": self.map_name,
            "compile_result": dict(self.compile_result),
            "deployment_location": self.deployment_location,
            "server_launch_result": dict(self.server_launch_result),
            "map_load_result": dict(self.map_load_result),
            "entity_verification": dict(self.entity_verification),
            "cleanup_result": dict(self.cleanup_result),
            "failure_reason": self.failure_reason,
            "map_cfg_path": None if self.map_cfg_path is None else str(self.map_cfg_path),
            "local_map_cfg_path": None if self.local_map_cfg_path is None else str(self.local_map_cfg_path),
        }


def _digest_for(result: runtime_smoke.RuntimeSmokeResult, name: str) -> str | None:
    return dict(result.artifact_digests).get(name)


def _diagnostic_dicts(items: Sequence[object]) -> list[dict[str, object]]:
    return [
        {
            "code": getattr(item, "code", "unknown"),
            "message": getattr(item, "message", str(item)),
            "severity": getattr(item, "severity", "error"),
        }
        for item in items
    ]


def _first_failure(result: runtime_smoke.RuntimeSmokeResult) -> str | None:
    if not result.diagnostics:
        return None
    diagnostic = result.diagnostics[0]
    return f"{diagnostic.code}: {diagnostic.message}"


def _compile_result(result: runtime_smoke.RuntimeSmokeResult) -> dict[str, object]:
    compile_result = result.compile_result
    if compile_result is None:
        return {"status": "not_run", "diagnostics": []}
    return {
        "status": "success" if compile_result.success else "failed",
        "stage": compile_result.stage.value,
        "return_code": compile_result.return_code,
        "input_vmf": "starter_compile_wrapper.vmf",
        "starter_vmf_hash": _digest_for(result, "starter_candidate.vmf"),
        "wrapper_vmf_hash": _digest_for(result, "starter_compile_wrapper.vmf"),
        "bsp_path": compile_result.output_bsp_path.name if compile_result.output_bsp_path else None,
        "diagnostics": _diagnostic_dicts(compile_result.diagnostics),
    }


def _server_launch_result(result: runtime_smoke.RuntimeSmokeResult) -> dict[str, object]:
    process = result.process
    if process is None:
        return {"status": "not_started", "return_code": None, "remaining_processes": []}
    return {
        "status": "started",
        "return_code": process.return_code,
        "timed_out": process.timed_out,
        "graceful_shutdown": process.graceful_shutdown,
        "forced_termination": process.forced_termination,
        "remaining_processes": list(process.remaining_processes),
        "stable_seconds": process.stable_seconds,
    }


def _map_load_result(result: runtime_smoke.RuntimeSmokeResult) -> dict[str, object]:
    process = result.process
    reported_map = None
    if process is not None and process.console_status is not None:
        reported_map = process.console_status.map_name
    rs = _require_runtime_smoke()
    verified = result.level >= rs.RuntimeLevel.MAP_LOADED and reported_map in (None, result.map_name)
    return {
        "status": "verified" if verified else "not_verified",
        "runtime_level": int(result.level),
        "runtime_level_label": rs.LEVEL_LABELS[result.level],
        "expected_map": result.map_name,
        "reported_map": reported_map,
        "identity_source": "console_status" if reported_map else "captured_runtime_log",
        "identity_limitation": (
            None
            if reported_map
            else "server console status was unavailable; identity is based on the exact captured map name and the digest-checked unique deployment"
        ),
    }


def _entity_verification(result: runtime_smoke.RuntimeSmokeResult) -> dict[str, object]:
    inspection = result.bsp_inspection
    evidence = result.entity_evidence
    verified = inspection is not None and inspection.valid and not any(
        item.code == "missing_mandatory_entity" for item in result.diagnostics
    )
    rs = _require_runtime_smoke()
    return {
        "status": "verified" if verified else "not_verified",
        "source": "bsp_entity_lump",
        "expected_counts": dict(evidence.expected_counts) if evidence else dict(rs.REQUIRED_ENTITY_COUNTS),
        "observed_counts": dict(inspection.entity_counts) if inspection else {},
        "runtime_status": evidence.verification if evidence else "not_observed",
    }


def _cleanup_result(result: runtime_smoke.RuntimeSmokeResult) -> dict[str, object]:
    cleanup = result.cleanup
    if cleanup is None:
        return {"status": "not_run", "removed": [], "remaining": []}
    return {
        "status": "success" if cleanup.success else "failed",
        "removed": [path.name for path in cleanup.removed_paths],
        "remaining": [path.name for path in cleanup.remaining_paths],
        "kept": [path.name for path in cleanup.kept_paths],
    }


def _safe_target_dir(candidate: Path | None, *, require_existing: bool = False) -> Path | None:
    if candidate is None:
        return None
    if require_existing and not candidate.is_dir():
        return None
    try:
        assert_not_original_server(candidate)
    except ValueError:
        return None
    return candidate


def _write_gate_map_config(
    request: DeploymentGateRequest,
    runtime_result: runtime_smoke.RuntimeSmokeResult,
) -> tuple[Path | None, Path | None, str | None]:
    """Write ``cfg/maps/<mapname>.cfg`` after a successful non-dry-run deployment gate."""

    effective_cfg = (
        request.project_state.map_config_text
        if request.map_config_text is None
        else request.map_config_text
    )
    if request.dry_run or not runtime_result.success or is_map_config_blank(effective_cfg):
        return None, None, None

    game_dir = _safe_target_dir(request.game, require_existing=True)
    if game_dir is None and request.server is not None:
        game_dir = _safe_target_dir(request.server / "empires", require_existing=True)
    local_dir = _safe_target_dir(request.output, require_existing=False)
    if game_dir is None and local_dir is None:
        return None, None, None

    try:
        cfg_result = deploy_map_config(
            runtime_result.map_name,
            effective_cfg,
            game_dir=game_dir,
            local_output_root=local_dir,
            overwrite=True,
        )
    except (OSError, ValueError) as error:
        return None, None, f"map_config_write_failed: {error}"
    return cfg_result.primary_path, cfg_result.local_cfg_path, None


def _result(
    request: DeploymentGateRequest,
    result: runtime_smoke.RuntimeSmokeResult,
    *,
    map_cfg_path: Path | None = None,
    local_map_cfg_path: Path | None = None,
    cfg_error: str | None = None,
) -> DeploymentGateResult:
    deployment_location = str(result.deployed_bsp_path) if result.deployed_bsp_path else None
    run_id = request.run_id or f"generated:{result.map_name}"
    failure = _first_failure(result) or cfg_error
    return DeploymentGateResult(
        success=bool(result.success and cfg_error is None),
        run_id=run_id,
        project_seed=request.project_state.seed,
        vmf_hash=_digest_for(result, "starter_compile_wrapper.vmf"),
        bsp_hash=result.deployed_bsp_digest,
        map_name=result.map_name,
        compile_result=_compile_result(result),
        deployment_location=deployment_location,
        server_launch_result=_server_launch_result(result),
        map_load_result=_map_load_result(result),
        entity_verification=_entity_verification(result),
        cleanup_result=_cleanup_result(result),
        failure_reason=failure,
        map_cfg_path=map_cfg_path,
        local_map_cfg_path=local_map_cfg_path,
    )


def run_deployment_gate(request: DeploymentGateRequest) -> DeploymentGateResult:
    """Run the existing safe runtime smoke with the supplied committed state."""

    rs = _require_runtime_smoke()
    runtime_result = rs.run_runtime_smoke(
        output=request.output,
        timeout_seconds=request.timeout_seconds,
        dry_run=request.dry_run,
        keep_artifacts=request.keep_artifacts,
        server=request.server,
        game=request.game,
        compiler=request.compiler,
        launcher=request.launcher,
        run_id=request.run_id,
        project_state=request.project_state,
    )
    map_cfg_path, local_map_cfg_path, cfg_error = _write_gate_map_config(request, runtime_result)
    return _result(
        request,
        runtime_result,
        map_cfg_path=map_cfg_path,
        local_map_cfg_path=local_map_cfg_path,
        cfg_error=cfg_error,
    )


__all__ = ["DeploymentGateRequest", "DeploymentGateResult", "run_deployment_gate"]
