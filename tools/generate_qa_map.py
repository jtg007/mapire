#!/usr/bin/env python3
"""Generate a configured Empires QA map through the existing V2 pipeline.

Example:
  python -m tools.generate_qa_map --scenario DYNAMIC_BUILDING_OBSTRUCTION \
      --output /tmp/tg_dynamic_qa --compiler /path/to/vbsp.exe \
      --game /path/to/Empires/empires

This tool creates the VMF, overview resources, neutral intended-navigation
graph and scenario manifest. An optional compile uses the existing VBSP service.
Navmesh generation and bot checks live in tools/pipeline.sh (D-105, D-108).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import save_project
from core.terrain.road import RoadProfile, road_mask
from source.compiler import VBSPCompileRequest, VBSPCompileService, current_host_platform, resolve_vbsp_launcher
from source.minimap_overview import (
    OverviewPoint,
    overview_txt_text,
    overview_vmt_text,
    render_overview_image,
    write_vtf_72,
)
from source.qa_scenarios import build_qa_map, list_qa_scenarios, load_qa_scenario
from source.qa_scenarios import starter_profile
from tools.runtime_smoke import inspect_bsp_entities
from tools.qa_map_validation import validate_empires_fgd, validate_required_map_resources


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compare_baseline_nav_artifact(baseline_bundle: Path, current_bsp_sha256: str) -> dict[str, object]:
    """Report whether a saved NAV from an earlier bundle matches this BSP."""

    baseline_bundle = Path(baseline_bundle).resolve()
    manifests = sorted(baseline_bundle.glob("*.scenario.json"))
    if not manifests:
        return {"status": "UNVERIFIED", "baseline_bundle": str(baseline_bundle), "reason": "scenario manifest is missing"}
    try:
        baseline_manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"status": "UNVERIFIED", "baseline_bundle": str(baseline_bundle), "reason": f"scenario manifest could not be read: {error}"}
    artifacts = baseline_manifest.get("generated_artifacts", {})
    baseline_bsp_sha = artifacts.get("bsp_sha256")
    nav_relative = artifacts.get("native_nav")
    nav_path = baseline_bundle / nav_relative if isinstance(nav_relative, str) else None
    expected_nav_sha = artifacts.get("native_nav_sha256")
    nav_matches_bsp_sha = artifacts.get("native_nav_matches_bsp_sha256")
    if not baseline_bsp_sha or nav_path is None or not nav_path.is_file():
        return {
            "status": "UNVERIFIED",
            "baseline_bundle": str(baseline_bundle),
            "reason": "baseline BSP/NAV provenance or NAV file is missing",
        }
    actual_nav_sha = _sha256(nav_path)
    old_nav_valid = actual_nav_sha == expected_nav_sha and nav_matches_bsp_sha == baseline_bsp_sha
    current_matches_baseline_bsp = current_bsp_sha256 == baseline_bsp_sha
    return {
        "status": "STALE" if old_nav_valid and not current_matches_baseline_bsp else ("MATCHES_BSP" if old_nav_valid else "UNVERIFIED"),
        "baseline_bundle": str(baseline_bundle),
        "baseline_bsp_sha256": baseline_bsp_sha,
        "current_bsp_sha256": current_bsp_sha256,
        "baseline_nav_path": str(nav_path),
        "baseline_nav_sha256": actual_nav_sha,
        "baseline_nav_matched_its_bsp": old_nav_valid,
        "reason": (
            "saved NAV is verified for the prior BSP hash, which differs from the updated BSP"
            if old_nav_valid and not current_matches_baseline_bsp
            else "saved NAV provenance is incomplete or its hash does not match the prior BSP"
            if not old_nav_valid
            else "updated BSP hash matches the baseline BSP"
        ),
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _overview_points(build) -> tuple[OverviewPoint, ...]:
    state = build.project_state
    result = [
        OverviewPoint("be_base", state.be_base.x, state.be_base.y),
        OverviewPoint("nf_base", state.nf_base.x, state.nf_base.y),
    ]
    result.extend(OverviewPoint("resource", item.x, item.y) for item in state.resources)
    return tuple(result)


def _write_required_resources(build, output: Path) -> tuple[Path, ...]:
    map_name = build.project_state.map_name
    map_dir = output / "materials" / "maps"
    resource_dir = output / "resource" / "maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    resource_dir.mkdir(parents=True, exist_ok=True)
    route = next(route for route in build.project_state.routes if route.route_id == build.definition.config["route"]["id"])
    preview = build.definition.config["overview_road_preview"]
    profile = RoadProfile(
        shoulder_width_hu=float(preview["shoulder_width_hu"]),
        profile_sigma_hu=float(preview["profile_sigma_hu"]),
    )
    mask = road_mask(build.terrain_result.heightfield, route, profile)
    image = render_overview_image(build.terrain_result.heightfield, mask, _overview_points(build))
    vtf = write_vtf_72(image, map_dir / f"{map_name}.vtf")
    vmt = map_dir / f"{map_name}.vmt"
    descriptor = resource_dir / f"{map_name}.txt"
    _write_text(vmt, overview_vmt_text(map_name) + "\n")
    _write_text(
        descriptor,
        overview_txt_text(map_name, build.project_state.map_width_hu, build.project_state.map_height_hu),
    )
    return vtf, vmt, descriptor


def _compile(build, output: Path, compiler: Path, game: Path, launcher: tuple[str, ...], timeout: float) -> dict[str, object]:
    compile_dir = output / "compile"
    compile_dir.mkdir(parents=True, exist_ok=True)
    vmf_path = compile_dir / f"{build.project_state.map_name}.vmf"
    from source import write_vmf_file

    write_vmf_file(build.starter.require_document(), vmf_path, overwrite=False)
    resolution = resolve_vbsp_launcher(
        compiler,
        host_platform=current_host_platform(),
        configured_launcher=launcher or None,
    )
    if not resolution.available:
        raise RuntimeError(resolution.diagnostic_message or "VBSP launcher is unavailable")
    result = VBSPCompileService().compile(
        VBSPCompileRequest(
            input_vmf_path=vmf_path.resolve(),
            compiler_executable=compiler.resolve(),
            game_path=game.resolve(),
            launcher=resolution.launcher,
            working_directory=compile_dir.resolve(),
            timeout_seconds=timeout,
            reject_leaks=True,
        )
    )
    log_path = compile_dir / "compile.log"
    _write_text(log_path, result.stdout + result.stderr)
    if not result.success or result.output_bsp_path is None:
        details = "; ".join(item.code + ": " + item.message for item in result.diagnostics)
        raise RuntimeError(f"VBSP failed at {result.stage.value} (return code {result.return_code}): {details}")
    inspection = inspect_bsp_entities(result.output_bsp_path)
    if not inspection.valid:
        raise RuntimeError("compiled BSP entity lump could not be validated")
    expected = dict(build.starter.entity_inventory)
    expected["worldspawn"] = 1
    observed = dict(inspection.entity_counts)
    mismatches = {
        classname: {"expected": count, "observed": observed.get(classname, 0)}
        for classname, count in expected.items()
        if observed.get(classname, 0) != count
    }
    blocker = build.definition.config["required_building_type"]
    if observed.get(blocker, 0) != 0:
        mismatches[blocker] = {"expected": 0, "observed": observed.get(blocker, 0)}
    if mismatches:
        raise RuntimeError(f"compiled BSP entity inventory differs from scenario: {mismatches}")
    return {
        "status": "PASS",
        "input_vmf": str(vmf_path),
        "bsp": str(result.output_bsp_path),
        "bsp_bytes": result.output_bsp_path.stat().st_size,
        "bsp_sha256": _sha256(result.output_bsp_path),
        "return_code": result.return_code,
        "stage": result.stage.value,
        "duration_seconds": result.duration_seconds,
        "entity_counts": observed,
        "compile_log": str(log_path),
        "compiler": str(compiler),
        "game": str(game),
    }


def _fgd_path(compiler: Path, game: Path) -> Path:
    candidates = (compiler.parent / "empires.fgd", game.parent / "bin" / "empires.fgd", game / "bin" / "empires.fgd")
    return next((path for path in candidates if path.is_file()), candidates[0])


def generate(
    *,
    scenario_id: str,
    output: Path,
    compiler: Path | None = None,
    game: Path | None = None,
    launcher: tuple[str, ...] = (),
    timeout_seconds: float = 300.0,
    baseline_bundle: Path | None = None,
) -> dict[str, object]:
    """Write a new, non-overwriting scenario bundle and optional compiled BSP."""

    if (compiler is None) != (game is None):
        raise ValueError("--compiler and --game must be supplied together")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing QA output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    definition = load_qa_scenario(scenario_id)
    build = build_qa_map(definition, grid_width=65, grid_height=33)

    project_path = output / f"{build.project_state.map_name}.tgv2.json"
    save_project(build.project_state, project_path)
    vmf_path = output / "mapsource" / f"{build.project_state.map_name}.vmf"
    vmf_path.parent.mkdir(parents=True, exist_ok=True)
    from source import write_vmf_file

    write_vmf_file(build.starter.require_document(), vmf_path, overwrite=False)
    navigation_path = output / f"{build.project_state.map_name}.navigation-intent.json"
    navigation_path.write_bytes(_json_bytes(build.intended_navigation))
    resource_paths = _write_required_resources(build, output)

    # Store the manifest alongside the files it describes and prove that every
    # declared overview resource was actually written before reporting success.
    manifest = dict(build.manifest)
    manifest["generated_artifacts"] = {
        "project": project_path.relative_to(output).as_posix(),
        "vmf": vmf_path.relative_to(output).as_posix(),
        "navigation_intent": navigation_path.relative_to(output).as_posix(),
        "resource_files": [path.relative_to(output).as_posix() for path in resource_paths],
    }
    declared = set(manifest["required_map_resources"][:3])
    written = {path.relative_to(output).as_posix() for path in resource_paths}
    if declared != written:
        raise ValueError("required overview resource list does not match generated files")
    resource_validation: dict[str, object] = {"status": "NOT_RUN", "reason": "--game was not supplied"}
    fgd_validation: dict[str, object] = {"status": "NOT_RUN", "reason": "--compiler was not supplied"}
    if game is not None and compiler is not None:
        resource_validation = validate_required_map_resources(manifest, output, game)
        fgd_validation = validate_empires_fgd(
            build.starter.require_document(),
            _fgd_path(compiler, game),
            required_classes=(build.definition.config["required_building_type"],),
        )
        if resource_validation["status"] != "PASS":
            raise RuntimeError(f"required map resources failed validation: {resource_validation}")
        if fgd_validation["status"] != "PASS":
            raise RuntimeError(f"Empires FGD validation failed: {fgd_validation}")
    manifest["static_validation"]["required_map_resources"] = resource_validation["status"]
    manifest["static_validation"]["empires_fgd_class_and_key_validation"] = fgd_validation["status"]
    manifest_path = output / f"{build.project_state.map_name}.scenario.json"
    manifest_path.write_bytes(_json_bytes(manifest))

    bsp_result: dict[str, object] = {"status": "NOT_RUN"}
    if compiler is not None and game is not None:
        bsp_result = _compile(build, output, compiler, game, launcher, timeout_seconds)
        manifest["generated_artifacts"]["bsp"] = Path(bsp_result["bsp"]).relative_to(output).as_posix()
        manifest["generated_artifacts"]["bsp_sha256"] = bsp_result["bsp_sha256"]
        manifest["static_validation"]["compiled_bsp_entities"] = "PASS"
        manifest_path.write_bytes(_json_bytes(manifest))

    baseline_nav_comparison: dict[str, object] = {"status": "NOT_REQUESTED"}
    if baseline_bundle is not None and bsp_result.get("status") == "PASS":
        baseline_nav_comparison = _compare_baseline_nav_artifact(
            baseline_bundle,
            str(bsp_result["bsp_sha256"]),
        )
        manifest["navigation_artifact_comparison"] = baseline_nav_comparison
        manifest["static_validation"]["navigation_status_for_current_bsp"] = baseline_nav_comparison["status"]
        manifest_path.write_bytes(_json_bytes(manifest))

    native_nav_result: dict[str, object] = {"status": "NOT_RUN", "reason": "native NAV generation was removed (D-108); use tools/pipeline.sh for navmesh and bot checks"}

    report = {
        "qa_map_generator": "PASS" if bsp_result["status"] == "PASS" and resource_validation["status"] == "PASS" and fgd_validation["status"] == "PASS" else "PARTIAL",
        "scenario_type": scenario_id,
        "map_name": build.project_state.map_name,
        "vmf": {"status": "PASS", "path": str(vmf_path), "sha256": _sha256(vmf_path)},
        "bsp": bsp_result,
        "nav": native_nav_result,
        "baseline_nav_comparison": baseline_nav_comparison,
        "scenario_manifest": {"status": "PASS", "path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "static_validation": manifest["static_validation"],
        "empires_fgd_validation": fgd_validation,
        "required_resource_validation": resource_validation,
        "native_route_traversal": "NOT_RUN",
        "native_building_placement": "NOT_RUN; native Empires placement remains authoritative",
    }
    report_path = output / "build_report.json"
    report_path.write_bytes(_json_bytes(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=[identifier for identifier, _ in list_qa_scenarios()])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiler", type=Path)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--launcher", nargs="*", default=[])
    parser.add_argument("--baseline-bundle", type=Path, help="existing QA bundle whose saved BSP/NAV provenance should be compared with the newly compiled BSP")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    try:
        report = generate(
            scenario_id=args.scenario,
            output=args.output,
            compiler=args.compiler,
            game=args.game,
            launcher=tuple(args.launcher),
            timeout_seconds=args.timeout,
            baseline_bundle=args.baseline_bundle,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"QA map generation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["qa_map_generator"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
