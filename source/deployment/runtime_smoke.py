"""Safe, bounded Empires runtime smoke orchestration and reporting.

Lives in ``source/deployment/`` so ``source.deployment.service`` and CLI
entrypoints under ``tools/`` share one canonical implementation without any
reverse dependency on ``tools/``.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Sequence

from core import ProjectState

from ..compiler import VBSPCompileRequest, VBSPCompileService
from .runtime_smoke_discovery import (
    _build_fixture,
    _candidate_game_paths,
    _choose_port,
    _count_map,
    _digest,
    _executable,
    _file_kind,
    _fixture_state,
    _git_short_commit,
    _inspect_official_server,
    _is_elf32,
    _is_original_server_path,
    _launcher_available,
    _make_run_root,
    _official_app_id,
    _official_game_paths,
    _official_package_roots,
    _original_server_diagnostic,
    _read_entity_lump,
    _resolve_compiler,
    _resolve_game,
    _resolve_server,
    _steam_library_roots,
    _validate_external_root,
    _validate_inventory,
    build_runtime_command,
    build_runtime_plan,
    discover_runtime,
    generate_map_name,
    inspect_bsp_entities,
)
from .runtime_smoke_evidence import (
    _apply_console_status,
    _console_line,
    _enrich_runtime_log,
    _is_console_listing_line,
    compare_runtime_observations,
    compare_runtime_results,
    parse_console_capabilities,
    parse_console_status,
    parse_round_evidence,
    parse_runtime_entity_evidence,
    parse_runtime_log,
    validate_console_status,
)
from .runtime_smoke_models import (
    BSPInspection,
    CleanupResult,
    ConsoleCapabilities,
    ConsoleStatus,
    ENTITY_DUMP_COMMAND,
    ENTITY_DUMP_TARGETNAMES,
    ENTITY_EDICT_DUMP_COMMAND,
    ENTITY_INVENTORY_COMMAND,
    ENTITY_INVENTORY_QUERIES,
    LEVEL_LABELS,
    OfficialControlResult,
    PROJECT_ROOT,
    ProcessOutcome,
    REQUIRED_ENTITY_COUNTS,
    RUNTIME_ENTITY_COUNTS,
    RoundRuntimeEvidence,
    RuntimeDiagnostic,
    RuntimeEntityEvidence,
    RuntimeLevel,
    RuntimeLogResult,
    RuntimePlan,
    RuntimeResolution,
    RuntimeSmokeResult,
    SAFE_CONSOLE_DISCOVERY_COMMANDS,
    UNSUPPORTED_ENTITY_COMMANDS,
    VARIABLE_RESOURCE_COUNTS,
    _PTY_STABLE_SECONDS,
    _portable_artifact_path,
    _portable_command,
    expected_runtime_counts,
)
from .runtime_smoke_process import (
    _cleanup_runtime_side_effects,
    _collect_runtime_logs,
    _copy_changed_logs,
    _drain_pty,
    _new_runtime_log_paths,
    _prepare_child_environment,
    _private_listener_error,
    _process_command,
    _process_resource_sample,
    _read_pty_fd,
    _reader,
    _remaining_processes,
    _resource_observation,
    _run_official_control,
    _run_pty_process,
    _snapshot_ephemeral_files,
    _snapshot_files,
    _snapshot_logs,
    _stop_process,
    _stop_pty_process,
    _write_process_logs,
    cleanup_deployment,
    deploy_bsp,
    run_bounded_process,
)


def _classify(level: RuntimeLevel, diagnostics: Sequence[RuntimeDiagnostic], *, dry_run: bool = False) -> str:
    codes = {item.code for item in diagnostics}
    if dry_run:
        return "RUNTIME NOT TESTED"
    if {"map_not_found", "bsp_rejected", "missing_mandatory_entity", "invalid_keyvalue", "entity_creation_failure", "round_initialization_failure", "wrong_map", "status_unavailable", "status_address_mismatch", "status_app_id_mismatch", "status_protocol_invalid"} & codes:
        return "MAP LOAD FAILED"
    if {"runtime_library_failure", "server_crash", "process_timeout", "child_process_remaining", "game_configuration_changed"} & codes:
        return "MAP LOAD FAILED" if level >= RuntimeLevel.MAP_LOADED else "RUNTIME LAUNCH FAILED"
    if level == RuntimeLevel.NOT_TESTED:
        return "RUNTIME LAUNCH FAILED"
    if level >= RuntimeLevel.SPAWN_VERIFIED:
        return "SPAWN BEHAVIOR VERIFIED"
    if level >= RuntimeLevel.MAP_LOADED and not diagnostics:
        return "RUNTIME SMOKE PASSED WITH LIMITATIONS"
    if level >= RuntimeLevel.MAP_LOADED:
        return LEVEL_LABELS[level]
    return "RUNTIME LAUNCH FAILED"


def _write_text(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _jsonable_diagnostic(item: RuntimeDiagnostic) -> dict[str, str]:
    return {"code": item.code, "message": item.message, "severity": item.severity}


def _portable_runtime_text(value: str, root: Path, plan: RuntimePlan | None) -> str:
    """Remove known and absolute local paths from portable evidence text."""

    text = value
    paths = [root, PROJECT_ROOT]
    if plan is not None:
        paths.extend((plan.server_path, plan.game_path, plan.maps_path, plan.compiler_path))
    for path in sorted((path for path in paths if path), key=lambda item: len(os.fspath(item)), reverse=True):
        text = text.replace(os.fspath(path), "<local path>")
    text = re.sub(r"(?<![A-Za-z0-9_])/(?:[^\s/]+/)+[^\s/]*", "<absolute path>", text)
    text = re.sub(r"\b[A-Za-z]:\\[^\s]+", "<absolute path>", text)
    return text


def _portable_diagnostic(item: RuntimeDiagnostic, root: Path, plan: RuntimePlan | None) -> dict[str, str]:
    return {"code": item.code, "message": _portable_runtime_text(item.message, root, plan), "severity": item.severity}


def _portable_entity_evidence(evidence: RuntimeEntityEvidence | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "verification": evidence.verification,
        "expected_counts": dict(evidence.expected_counts),
        "observed_counts": dict(evidence.observed_counts),
        "missing_entities": list(evidence.missing_entities),
        "source": evidence.source,
        "inventory_command": evidence.inventory_command,
        "direct_evidence": [_portable_runtime_text(item, root, plan) for item in evidence.direct_evidence],
        "refinery_links": [list(item) for item in evidence.refinery_links],
        "resource_link_result": evidence.resource_link_result,
    }


def _portable_round_evidence(evidence: RoundRuntimeEvidence | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "result": evidence.result,
        "rules_initialized": evidence.rules_initialized,
        "faction_evidence": [_portable_runtime_text(item, root, plan) for item in evidence.faction_evidence],
        "round_markers": [_portable_runtime_text(item, root, plan) for item in evidence.round_markers],
        "reset_events": [_portable_runtime_text(item, root, plan) for item in evidence.reset_events],
        "stable_seconds": evidence.stable_seconds,
    }


def _portable_official_observations(official: OfficialControlResult | None, root: Path, plan: RuntimePlan | None) -> dict[str, object] | None:
    if official is None:
        return None
    runtime_log = official.runtime_log
    return {
        "observed_stages": list(runtime_log.observed_stages),
        "entity_evidence": _portable_entity_evidence(official.entity_evidence, root, plan),
        "round_evidence": _portable_round_evidence(official.round_evidence, root, plan),
        "warnings": [_portable_runtime_text(item, root, plan) for item in runtime_log.warnings],
        "fatal_errors": [_portable_diagnostic(item, root, plan) for item in official.diagnostics],
        "stable_seconds": official.process.stable_seconds,
    }


def _write_reports(result: RuntimeSmokeResult, plan: RuntimePlan | None) -> tuple[Path, Path, Path]:
    root = result.run_root
    runtime_log = result.runtime_log
    cleanup = result.cleanup
    compile_result = result.compile_result
    fresh_lin = tuple(sorted(path for path in root.rglob("*.lin") if path.is_file()))
    compile_payload = None
    if compile_result is not None:
        compile_payload = {
            "success": bool(getattr(compile_result, "success", False)),
            "stage": getattr(getattr(compile_result, "stage", None), "value", None),
            "return_code": getattr(compile_result, "return_code", None),
            "leak_policy": "reject_leaks",
            "fresh_lin_sidecars": [_portable_artifact_path(path, root) for path in fresh_lin],
            "accepted_bsp": _portable_artifact_path(getattr(compile_result, "output_bsp_path", None), root) if getattr(compile_result, "output_bsp_path", None) else None,
        }
    portable = {
        "schema": "terrain-generator-v2-runtime-smoke-3",
        "map_name": result.map_name,
        "success": result.success,
        "exit_code": result.exit_code,
        "runtime_level": int(result.level),
        "runtime_level_label": LEVEL_LABELS[result.level],
        "classification": result.classification,
        "staged_classifications": list(result.staged_classifications),
        "capability_note": "This is staged runtime evidence, not a playable, game-ready, production-ready, or multiplayer-ready claim.",
        "resolution": {
            "available": result.resolution.available,
            "selected_runtime": result.resolution.server_path.name if result.resolution.server_path else None,
            "launcher_mode": result.resolution.server_mode,
            "compiler": result.resolution.compiler_path.name if result.resolution.compiler_path else None,
            "compiler_launcher_mode": result.resolution.compiler_mode,
            "game_directory": "<configured local game directory>" if result.resolution.game_path else None,
            "official_package": result.resolution.official_package,
            "package_root": "<official server package>" if result.resolution.package_root else None,
            "vendor_launcher": "srcds_run" if result.resolution.vendor_launcher else None,
            "steamclient": "package steamclient.so" if result.resolution.steamclient_path else None,
            "evidence": list(result.resolution.evidence),
        },
        "plan": plan.portable(root) if plan else None,
        "compile": compile_payload,
        "artifact_digests": dict(result.artifact_digests),
        "entity_inventory": dict(result.entity_inventory),
        "observed_stages": list(runtime_log.observed_stages) if runtime_log else [],
        "stage_timestamps": list(runtime_log.stage_timestamps) if runtime_log else [],
        "stage_timestamp_basis": "combined captured stdout/stderr line ordinal, not wall-clock time",
        "fatal_errors": [_portable_diagnostic(item, root, plan) for item in result.diagnostics],
        "warnings": [_portable_runtime_text(item, root, plan) for item in result.warnings],
        "entity_messages": [_portable_runtime_text(item, root, plan) for item in (runtime_log.entity_messages if runtime_log else ())],
        "round_messages": [_portable_runtime_text(item, root, plan) for item in (runtime_log.round_messages if runtime_log else ())],
        "entity_verification": result.entity_evidence.verification if result.entity_evidence else "ENTITY INITIALIZATION NOT DIRECTLY OBSERVABLE",
        "expected_runtime_entity_inventory": dict(result.entity_evidence.expected_counts) if result.entity_evidence else dict(RUNTIME_ENTITY_COUNTS),
        "direct_runtime_entity_evidence": [_portable_runtime_text(item, root, plan) for item in (result.entity_evidence.direct_evidence if result.entity_evidence else ())],
        "runtime_entity_observed_counts": dict(result.entity_evidence.observed_counts) if result.entity_evidence else {},
        "resource_link_result": result.entity_evidence.resource_link_result if result.entity_evidence else "RESOURCE LINKS NOT DIRECTLY OBSERVABLE",
        "runtime_refinery_links": [list(item) for item in (result.entity_evidence.refinery_links if result.entity_evidence else ())],
        "round_state_result": result.round_evidence.result if result.round_evidence else "ROUND INITIALIZATION NOT VERIFIED",
        "round_evidence": _portable_round_evidence(result.round_evidence, root, plan),
        "official_observations": _portable_official_observations(result.official_control, root, plan),
        "warning_comparison": {key: [_portable_runtime_text(item, root, plan) for item in values] for key, values in result.warning_comparison},
        "official_generated_comparison": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in result.runtime_comparison
        },
        "official_control": {
            "success": result.official_control.success,
            "classification": result.official_control.classification,
            "map_name": result.official_control.runtime_log.map_name,
            "status_verified": result.official_control.runtime_log.status_verified,
            "stable_seconds": result.official_control.process.stable_seconds,
            "reported_map": result.official_control.process.console_status.map_name if result.official_control.process.console_status else None,
            "reported_app_id": result.official_control.process.console_status.app_id if result.official_control.process.console_status else None,
            "discovered_commands": list(result.official_control.process.console_capabilities.commands),
            "discovered_cvars": list(result.official_control.process.console_capabilities.cvars),
            "commands_sent": list(result.official_control.process.commands_sent),
            "effective_safety": list(result.official_control.process.safety_history),
            "diagnostics": [_portable_diagnostic(item, root, plan) for item in result.official_control.diagnostics],
        } if result.official_control else None,
        "spawn_verification": "SPAWN BEHAVIOR VERIFIED" if result.level >= RuntimeLevel.SPAWN_VERIFIED else "SPAWN BEHAVIOR NOT TESTED",
        "resources_and_buildings": "Presence and links are inventoried; resource generation and building usability are not claimed.",
        "deployment": {
            "path": f"maps/{result.map_name}.bsp" if result.deployed_bsp_path else None,
            "sha256": result.deployed_bsp_digest,
            "source_unchanged": True if result.deployed_bsp_digest else None,
        },
        "game_configuration_unchanged": result.game_configuration_unchanged,
        "process": {
            "return_code": result.process.return_code if result.process else None,
            "timed_out": result.process.timed_out if result.process else False,
            "graceful_shutdown": result.process.graceful_shutdown if result.process else False,
            "forced_termination": result.process.forced_termination if result.process else False,
            "remaining_processes": list(result.process.remaining_processes) if result.process else [],
            "stdout": _portable_artifact_path(result.process.stdout_path, root) if result.process else None,
            "stderr": _portable_artifact_path(result.process.stderr_path, root) if result.process else None,
            "pty_console_control": result.process is not None and bool(result.plan and result.plan.pty_control),
            "commands_sent": list(result.process.commands_sent) if result.process else [],
            "effective_safety": list(result.process.safety_history) if result.process else [],
            "observer": result.process.observer if result.process else None,
            "discovered_commands": list(result.process.console_capabilities.commands) if result.process else [],
            "discovered_cvars": list(result.process.console_capabilities.cvars) if result.process else [],
            "diagnostic_evidence_lines": [_portable_runtime_text(item, root, plan) for item in (result.process.console_capabilities.evidence_lines if result.process else ())],
            "stable_seconds": result.process.stable_seconds if result.process else 0.0,
            "reported_server_name": result.process.console_status.server_name if result.process and result.process.console_status else None,
            "reported_protocol": result.process.console_status.protocol if result.process and result.process.console_status else None,
            "reported_map": result.process.console_status.map_name if result.process and result.process.console_status else None,
            "reported_app_id": result.process.console_status.app_id if result.process and result.process.console_status else None,
        },
        "cleanup": {
            "success": cleanup.success if cleanup else None,
            "removed": [_portable_artifact_path(path, root) for path in cleanup.removed_paths] if cleanup else [],
            "remaining": [f"maps/{result.map_name}.bsp" for _ in cleanup.remaining_paths] if cleanup else [],
            "kept_artifacts": [f"maps/{result.map_name}.bsp" for _ in cleanup.kept_paths] if cleanup else [],
        },
        "artifacts": {
            "terrain_source_vmf": "terrain_source.vmf",
            "starter_candidate_vmf": "starter_candidate.vmf",
            "compile_wrapper_vmf": "starter_compile_wrapper.vmf",
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "runtime_logs": "runtime_logs/",
        },
        "human_validation_required": True,
    }
    json_path = _write_text(root / "runtime-smoke-report.json", json.dumps(portable, indent=2, sort_keys=True) + "\n")
    markdown = [
        "# Empires runtime smoke report",
        "",
        f"- Map: `{result.map_name}`",
        f"- Result: **{result.classification}**",
        f"- Highest staged level: **{LEVEL_LABELS[result.level]}**",
        f"- Exit code: `{result.exit_code}`",
        "",
        "This report intentionally makes no playable, game-ready, production-ready, or multiplayer-ready claim.",
        "",
        "## Stages",
        "",
        *[f"- {item}" for item in result.staged_classifications],
        "",
        "## Runtime and compile",
        "",
        f"- Runtime: `{portable['resolution']['selected_runtime'] or 'not selected'}` ({portable['resolution']['launcher_mode']})",
        f"- Compiler: `{portable['resolution']['compiler'] or 'not selected'}` ({portable['resolution']['compiler_launcher_mode']})",
        f"- Official control: `{portable['official_control']['classification'] if portable['official_control'] else 'not required'}`",
        f"- Official/generated comparison: `{json.dumps(portable['official_generated_comparison'], sort_keys=True)}`",
        f"- Compile success: `{portable['compile']['success'] if portable['compile'] else 'not run'}`",
        f"- Leak policy: `{portable['compile']['leak_policy'] if portable['compile'] else 'not run'}`; fresh `.lin`: `{len(portable['compile']['fresh_lin_sidecars']) if portable['compile'] else 0}`",
        f"- Entity inventory: `{json.dumps(dict(result.entity_inventory), sort_keys=True)}`",
        "",
        "## Safety, shutdown, and cleanup",
        "",
        "- Dedicated server is preferred; full client fallback is not automatic.",
        "- Loopback/LAN, no-master, insecure VAC-free mode, unique port, shell-free arguments, and finite timeout are required by the plan.",
        f"- Shutdown: `{runtime_log.shutdown_result if runtime_log else 'not attempted'}`",
        f"- Cleanup: `{cleanup.success if cleanup else 'not run'}`",
        f"- Remaining deployed files: `{len(cleanup.remaining_paths) if cleanup else 0}`",
        f"- Game configuration unchanged: `{result.game_configuration_unchanged if result.game_configuration_unchanged is not None else 'not checked'}`",
        "",
        "## Evidence and limitations",
        "",
        "- `stdout.log`, `stderr.log`, and `runtime_logs/` retain raw evidence.",
        "- Official-package runs use the vendor `srcds_run`, package `steamclient.so`, isolated HOME, PTY `status`/`version`, live `cmdlist`/`cvarlist` discovery, and a twenty-second post-status stability window.",
        "- Runtime entity proof is separate from compile-time BSP inventory; unsupported mutation commands are never issued.",
        "- Spawn behavior is **SPAWN BEHAVIOR NOT TESTED** without direct player or bot evidence.",
        "- Resource generation, building usability, commander entry, vehicles, construction, and win conditions are outside this smoke.",
        "- Human/in-game validation remains required.",
        "",
        "## Diagnostics",
        "",
        *[f"- `{item.code}`: {item.message}" for item in result.diagnostics],
    ]
    markdown_path = _write_text(root / "runtime-smoke-report.md", "\n".join(markdown) + "\n")
    local_payload = {
        "portable_report": _portable_artifact_path(json_path, root),
        "configured_paths": {
            "server": os.fspath(result.resolution.server_path) if result.resolution.server_path else None,
            "game": os.fspath(result.resolution.game_path) if result.resolution.game_path else None,
            "maps": os.fspath(result.resolution.maps_path) if result.resolution.maps_path else None,
            "compiler": os.fspath(result.resolution.compiler_path) if result.resolution.compiler_path else None,
        },
        "full_command": list(plan.command) if plan else [],
        "diagnostics": [_jsonable_diagnostic(item) for item in result.diagnostics],
        "raw_log_evidence_paths": [os.fspath(path) for path in (runtime_log.raw_log_evidence_paths if runtime_log else ())],
    }
    local_path = _write_text(root / "runtime-smoke-local-diagnostics.json", json.dumps(local_payload, indent=2, sort_keys=True) + "\n")
    return json_path, markdown_path, local_path


def run_runtime_smoke(
    *,
    output: Path | None = None,
    timeout_seconds: float = 120.0,
    dry_run: bool = False,
    keep_artifacts: bool = False,
    server: Path | None = None,
    game: Path | None = None,
    compiler: Path | None = None,
    launcher: Sequence[str] | None = None,
    run_id: str | None = None,
    project_state: ProjectState | None = None,
) -> RuntimeSmokeResult:
    """Run one isolated PHA-D3 smoke, optionally using committed V2 state.

    The historical no-argument path retains its fixed regression fixture.
    ``project_state`` is the deployment-gate path and must contain the exact
    committed ``TerrainResult`` used for starter export.
    """

    resolution = discover_runtime(server=server, game=game, compiler=compiler, launcher=launcher)
    try:
        run_root = _make_run_root(output, resolution.game_path)
    except (OSError, ValueError) as error:
        fallback = Path(output or tempfile.gettempdir())
        diagnostic = RuntimeDiagnostic("harness_failure", str(error))
        return RuntimeSmokeResult(False, 2, RuntimeLevel.NOT_TESTED, "RUNTIME NOT TESTED", (), "", fallback, resolution, diagnostics=(diagnostic,))
    map_name = generate_map_name(short_commit=_git_short_commit(), run_id=run_id)
    diagnostics: list[RuntimeDiagnostic] = []
    if resolution.diagnostic:
        diagnostics.append(resolution.diagnostic)
    plan: RuntimePlan | None = None
    if resolution.available:
        try:
            plan = build_runtime_plan(resolution, map_name=map_name, run_root=run_root, timeout_seconds=timeout_seconds)
        except (OSError, ValueError, FileExistsError, PermissionError) as error:
            diagnostics.append(RuntimeDiagnostic("unsafe_configuration", str(error)))
    if dry_run or plan is None:
        result = RuntimeSmokeResult(
            success=dry_run and not diagnostics,
            exit_code=0 if dry_run and not diagnostics else 2,
            level=RuntimeLevel.NOT_TESTED,
            classification="RUNTIME NOT TESTED",
            staged_classifications=("configuration valid, no runtime launched",) if dry_run and not diagnostics else (),
            map_name=map_name,
            run_root=run_root,
            resolution=resolution,
            plan=plan,
            diagnostics=tuple(diagnostics),
        )
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})

    official_control: OfficialControlResult | None = None
    baseline_config = _snapshot_files(resolution.game_path)
    if resolution.official_package:
        try:
            official_control = _run_official_control(resolution, run_root=run_root, timeout_seconds=timeout_seconds)
        except (OSError, ValueError, FileExistsError, PermissionError) as error:
            diagnostics.append(RuntimeDiagnostic("official_control_failed", str(error)))
        if official_control is None or not official_control.success:
            if official_control is not None:
                diagnostics.extend(official_control.diagnostics)
            result = RuntimeSmokeResult(
                False,
                1,
                RuntimeLevel.NOT_TESTED,
                "OFFICIAL MAP LOAD FAILED",
                (),
                map_name,
                run_root,
                resolution,
                plan=plan,
                official_control=official_control,
                diagnostics=tuple(dict.fromkeys(diagnostics)),
                game_configuration_unchanged=baseline_config == _snapshot_files(resolution.game_path),
            )
            paths = _write_reports(result, plan)
            return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})

    try:
        committed_state, terrain, terrain_path, candidate_path, wrapper_path, expected_inventory, artifact_digests, _starter = _build_fixture(
            run_root,
            project_state=project_state,
        )
    except (OSError, ValueError) as error:  # fixture boundary turns into a structured harness result
        diagnostics.append(RuntimeDiagnostic("generated_map_failed", str(error)))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, diagnostics=tuple(diagnostics))
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    compile_request = VBSPCompileRequest(
        input_vmf_path=wrapper_path,
        compiler_executable=resolution.compiler_path,
        game_path=resolution.game_path,
        launcher=resolution.compiler_launcher,
        timeout_seconds=timeout_seconds,
        working_directory=run_root,
        reject_leaks=True,
    )
    compile_result = VBSPCompileService().compile(compile_request)
    compile_log = run_root / "compiler-result.json"
    _write_text(
        compile_log,
        json.dumps(
            {
                "success": compile_result.success,
                "stage": compile_result.stage.value,
                "return_code": compile_result.return_code,
                "command": list(compile_result.command),
                "diagnostics": [_jsonable_diagnostic(RuntimeDiagnostic(item.code, item.message, item.severity.value)) for item in compile_result.diagnostics],
                "stdout": compile_result.stdout,
                "stderr": compile_result.stderr,
            },
            indent=2,
        )
        + "\n",
    )
    if not compile_result.success or compile_result.output_bsp_path is None:
        diagnostics.extend(RuntimeDiagnostic(item.code, item.message, item.severity.value) for item in compile_result.diagnostics)
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    if tuple((path.name, _digest(path)) for path in (terrain_path, candidate_path, wrapper_path)) != artifact_digests:
        diagnostics.append(RuntimeDiagnostic("generated_artifact_changed", "terrain source VMF, starter VMF, or compile wrapper changed during compile"))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    inspection = inspect_bsp_entities(compile_result.output_bsp_path)
    diagnostics.extend(_validate_inventory(inspection))
    if diagnostics:
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "MAP LOAD FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    try:
        deployed, bsp_digest = deploy_bsp(compile_result.output_bsp_path, plan)
    except (OSError, RuntimeError, ValueError) as error:
        diagnostics.append(RuntimeDiagnostic("deployment_failed", str(error)))
        result = RuntimeSmokeResult(False, 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, diagnostics=tuple(diagnostics), entity_inventory=expected_inventory, artifact_digests=artifact_digests)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    before_logs: dict[Path, tuple[int, int, str]] = {}
    for log_dir in (resolution.game_path / "logs", resolution.server_path.parent / "logs"):
        before_logs.update(_snapshot_logs(log_dir))
    before_ephemeral = _snapshot_ephemeral_files(plan)
    cleanup_complete = False

    def emergency_cleanup() -> None:
        nonlocal cleanup_complete
        if cleanup_complete:
            return
        cleanup_complete = True
        cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        _cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs)

    atexit.register(emergency_cleanup)
    try:
        process = run_bounded_process(plan, run_root=run_root, env=os.environ)
    except (OSError, ValueError) as error:
        diagnostics.append(RuntimeDiagnostic("runtime_launch_failed", str(error)))
        cleanup = cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        cleanup_complete = True
        atexit.unregister(emergency_cleanup)
        diagnostics.extend(cleanup.diagnostics)
        diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
        result = RuntimeSmokeResult(False, 2 if not cleanup.success else 1, RuntimeLevel.NOT_TESTED, "RUNTIME LAUNCH FAILED", (), map_name, run_root, resolution, plan=plan, compile_result=compile_result, bsp_inspection=inspection, cleanup=cleanup, diagnostics=tuple(diagnostics), entity_inventory=inspection.entity_counts, deployed_bsp_path=deployed, deployed_bsp_digest=bsp_digest, game_configuration_unchanged=baseline_config == _snapshot_files(resolution.game_path), artifact_digests=artifact_digests, official_control=official_control)
        paths = _write_reports(result, plan)
        return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
    except BaseException:
        cleanup_deployment(plan, keep_artifacts=keep_artifacts)
        _cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs)
        cleanup_complete = True
        atexit.unregister(emergency_cleanup)
        raise
    changed_logs = _collect_runtime_logs(plan, before_logs, run_root / "runtime_logs")
    combined = "[harness] process started\n" + "\n".join(process.lines)
    runtime_log = parse_runtime_log(combined, map_name=map_name, raw_log_evidence_paths=(process.stdout_path, process.stderr_path, *changed_logs), shutdown_result="graceful" if process.graceful_shutdown else "forced" if process.forced_termination else "not attempted")
    runtime_log = _apply_console_status(runtime_log, process, map_name=map_name)
    runtime_log = _enrich_runtime_log(runtime_log, process, expected_counts=expected_runtime_counts(inspection))
    if runtime_log.fatal_errors:
        diagnostics.extend(runtime_log.fatal_errors)
    diagnostics.extend(process.status_diagnostics)
    if process.timed_out:
        diagnostics.append(RuntimeDiagnostic("process_timeout", "runtime exceeded the finite timeout"))
    graceful_evidence = process.graceful_shutdown or "server_message: \"quit\"" in combined or "Server Quit" in combined
    if process.return_code not in (0, None) and not runtime_log.fatal_errors and not graceful_evidence:
        diagnostics.append(RuntimeDiagnostic("server_crash", f"runtime exited with return code {process.return_code}"))
    after_config = _snapshot_files(resolution.game_path)
    configuration_unchanged = baseline_config == after_config
    if not configuration_unchanged:
        diagnostics.append(RuntimeDiagnostic("game_configuration_changed", "runtime changed a gameinfo or cfg file"))
    cleanup = cleanup_deployment(plan, keep_artifacts=keep_artifacts)
    cleanup_complete = True
    atexit.unregister(emergency_cleanup)
    diagnostics.extend(cleanup.diagnostics)
    diagnostics.extend(_cleanup_runtime_side_effects(plan, before_ephemeral=before_ephemeral, before_logs=before_logs))
    if process.remaining_processes:
        diagnostics.append(RuntimeDiagnostic("child_process_remaining", f"remaining process IDs: {process.remaining_processes}"))
    level = runtime_log.highest_level
    if process.timed_out:
        level = RuntimeLevel.NOT_TESTED if level < RuntimeLevel.MAP_LOADED else level
    success = not diagnostics and cleanup.success and level >= RuntimeLevel.MAP_LOADED
    classification = _classify(level, diagnostics, dry_run=False)
    if process.timed_out:
        classification = "RUNTIME LAUNCH FAILED" if level < RuntimeLevel.MAP_LOADED else "MAP LOAD FAILED"
    staged = tuple(LEVEL_LABELS[item] for item in RuntimeLevel if item != RuntimeLevel.NOT_TESTED and item <= level)
    result = RuntimeSmokeResult(
        success,
        0 if success else 1,
        level,
        classification,
        staged,
        map_name,
        run_root,
        resolution,
        plan=plan,
        compile_result=compile_result,
        bsp_inspection=inspection,
        runtime_log=runtime_log,
        process=process,
        cleanup=cleanup,
        diagnostics=tuple(diagnostics),
        warnings=runtime_log.warnings,
        entity_inventory=inspection.entity_counts,
        deployed_bsp_path=deployed,
        deployed_bsp_digest=bsp_digest,
        game_configuration_unchanged=configuration_unchanged,
        official_control=official_control,
        entity_evidence=runtime_log.entity_evidence,
        round_evidence=runtime_log.round_evidence,
        warning_comparison=compare_runtime_observations(official_control, runtime_log),
        runtime_comparison=compare_runtime_results(official_control, runtime_log, process),
    )
    paths = _write_reports(result, plan)
    return RuntimeSmokeResult(**{**result.__dict__, "report_json": paths[0], "report_markdown": paths[1], "local_diagnostics": paths[2]})
