"""Headless deployment-gate orchestration for the V2 Source layer."""

from .map_deploy import (
    ORIGINAL_SERVER_MARKER,
    DeployRequest,
    DeployResult,
    assert_not_original_server,
    deploy_map,
)
from .service import DeploymentGateRequest, DeploymentGateResult, run_deployment_gate

__all__ = [
    "ORIGINAL_SERVER_MARKER",
    "DeployRequest",
    "DeployResult",
    "DeploymentGateRequest",
    "DeploymentGateResult",
    "assert_not_original_server",
    "deploy_map",
    "run_deployment_gate",
]
