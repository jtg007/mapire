#!/usr/bin/env python3
"""Thin CLI and compatibility wrapper for ``source.deployment.runtime_smoke``.

The canonical runtime-smoke discovery, process supervision, evidence parsing,
and reporting logic lives in ``source/deployment/`` so ``source/`` never
imports from ``tools/``.  This module preserves the public CLI entrypoint
(``python -m tools.runtime_smoke`` / ``./terrain.sh --runtime-smoke``) and
re-exports the runtime-smoke API strictly top-down (``tools -> source``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import types
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source.deployment import runtime_smoke as _impl  # noqa: E402
from source.deployment import runtime_smoke_models as _models  # noqa: E402
from source.deployment.runtime_smoke import (  # noqa: E402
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
    _apply_console_status,
    _build_fixture,
    _classify,
    _digest,
    _enrich_runtime_log,
    _file_kind,
    _fixture_state,
    _git_short_commit,
    _make_run_root,
    _portable_artifact_path,
    _portable_command,
    _private_listener_error,
    _process_command,
    _resolve_compiler,
    _resolve_game,
    _resolve_server,
    _run_official_control,
    _run_pty_process,
    _validate_inventory,
    _write_reports,
    build_runtime_command,
    build_runtime_plan,
    cleanup_deployment,
    compare_runtime_observations,
    compare_runtime_results,
    deploy_bsp,
    discover_runtime,
    expected_runtime_counts,
    generate_map_name,
    inspect_bsp_entities,
    parse_console_capabilities,
    parse_console_status,
    parse_round_evidence,
    parse_runtime_entity_evidence,
    parse_runtime_log,
    run_bounded_process,
    run_runtime_smoke,
    validate_console_status,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the optional bounded local Empires PHA-D3 runtime smoke")
    parser.add_argument("--dry-run", action="store_true", help="show and report the safe plan without compiling, deploying, or launching")
    parser.add_argument("--output", type=Path, help="external report/artifact directory")
    parser.add_argument("--timeout", type=float, default=120.0, help="finite runtime/compile timeout in seconds")
    parser.add_argument("--keep-artifacts", action="store_true", help="retain the uniquely deployed BSP for debugging")
    parser.add_argument("--server", type=Path, help="explicit dedicated server executable")
    parser.add_argument("--game", type=Path, help="explicit Empires game directory containing gameinfo.txt")
    parser.add_argument("--compiler", type=Path, help="explicit VBSP executable")
    parser.add_argument("--launcher", action="append", help="explicit launcher argument; repeat for each argument")
    parser.add_argument("--run-id", help="lowercase safe deterministic suffix for tests and reproducible reports")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.timeout <= 0.0 or not np.isfinite(args.timeout):
        print("Invalid --timeout: finite and greater than zero is required", file=sys.stderr)
        return 2
    try:
        result = run_runtime_smoke(
            output=args.output,
            timeout_seconds=args.timeout,
            dry_run=args.dry_run,
            keep_artifacts=args.keep_artifacts,
            server=args.server,
            game=args.game,
            compiler=args.compiler,
            launcher=args.launcher,
            run_id=args.run_id,
        )
    except (OSError, ValueError, FileExistsError, PermissionError) as error:
        print(f"Runtime smoke harness failure: {error}", file=sys.stderr)
        return 2
    print(f"Runtime smoke: {'PASS' if result.success else 'FAIL/NOT TESTED'}")
    print(f"Map: {result.map_name}")
    print(f"Highest verified level: {LEVEL_LABELS[result.level]}")
    print(f"Classification: {result.classification}")
    print(f"JSON report: {result.report_json or result.run_root / 'runtime-smoke-report.json'}")
    print(f"Markdown report: {result.report_markdown or result.run_root / 'runtime-smoke-report.md'}")
    if result.local_diagnostics:
        print(f"Local diagnostics: {result.local_diagnostics}")
    for item in result.diagnostics:
        print(f"{item.severity.upper()} {item.code}: {item.message}", file=sys.stderr)
    return result.exit_code


class _CompatRuntimeSmokeModule(types.ModuleType):
    """Forward test monkeypatches on ``tools.runtime_smoke`` to the canonical implementation."""

    _LOCAL_ONLY = frozenset({"_parse_args", "main", "_CompatRuntimeSmokeModule", "_impl", "_models"})

    def __getattr__(self, name: str) -> object:
        return getattr(_impl, name)

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name.startswith("__") or name in self._LOCAL_ONLY:
            return
        if name == "_PTY_STABLE_SECONDS":
            setattr(_models, name, value)
            setattr(_impl, name, value)
        elif hasattr(_impl, name):
            setattr(_impl, name, value)


if __name__ != "__main__":
    _self_module = sys.modules.get(__name__)
    if _self_module is not None and not isinstance(_self_module, _CompatRuntimeSmokeModule):
        _proxy = _CompatRuntimeSmokeModule(__name__, __doc__)
        _proxy.__dict__.update(_self_module.__dict__)
        sys.modules[__name__] = _proxy


if __name__ == "__main__":
    raise SystemExit(main())
