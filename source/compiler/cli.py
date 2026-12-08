"""Authoritative cross-platform CLI entrypoint for ``source.compiler`` (Stage 7b).

Invoked directly via ``python -m source.compiler`` and by the platform launchers
(``./terrain.sh --compile`` on Linux, ``.\\terrain.ps1 -Compile`` on Windows).

Routes VMF and V2 project compilation through the exact same headless services as
the GUI (:class:`source.compiler.VBSPCompileService`,
:class:`source.compiler.LightingCompileService`,
:func:`source.compiler.pack_custom_assets`,
:func:`source.compile_job_runner.execute_prepared_compile_job`, and optional
:mod:`source.vmf_scene.compile_delta` baseline regression checks) with zero Qt/UI
or ``tools/`` dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Sequence

from core import ReplaceTerrain, generate_terrain, load_project

from ..compile_job_runner import (
    ExecutedCompileJobResult,
    PreparedCompileJob,
    execute_prepared_compile_job,
    format_compile_failure,
)
from ..deployment import DeployRequest, deploy_map
from ..empires_starter import EmpiresStarterProfile, build_empires_starter_document
from ..export import write_vmf_file
from ..game_paths import (
    ENV_VAR as EMPIRES_GAME_ENV_VAR,
    find_empires_game_dir,
    find_lighting_executables,
    find_vbsp_executable,
    is_empires_game_dir,
)
from ..map_config import sanitize_map_name
from ..material_catalog import MaterialCatalog, MaterialCatalogError
from ..minimap_overview import overview_root_for_vmf, write_overview_assets
from ..skybox_2d import auto_face_size, convert_skybox_panorama, panorama_dimensions
from ..skybox_assets import SKYBOX_GAME_SUBDIR, copy_skybox_files, ensure_skybox_files, starter_profile_for_state
from ..terrain_materials import install_custom_terrain_materials
from .errors import CompileRequestError
from .fs_utils import atomic_replace, cleanup_compile_artifacts, safe_unlink
from .launcher import VBSPLaunchResolution, current_host_platform, resolve_vbsp_launcher
from .lighting import LightingCompileRequest, LightingCompileService
from .pakfile import PakRequest
from .profiles import (
    COMPILE_PROFILE_ORDER,
    DEFAULT_COMPILE_PROFILE,
    CompileProfile,
    get_compile_profile_spec,
    parse_compile_profile,
)
from .results import CompileDiagnostic, DiagnosticSeverity
from .service import VBSPCompileRequest, VBSPCompileService


@dataclass(frozen=True)
class ResolvedCliToolchain:
    """Validated cross-platform compiler, game directory, and launcher tuple."""

    game_dir: Path
    vbsp_executable: Path
    vvis_executable: Path | None
    vrad_executable: Path | None
    launch_resolution: VBSPLaunchResolution


def _find_tool_in_sdk(sdk_dir: Path, stem: str) -> Path | None:
    for name in (f"{stem}.exe", stem):
        candidate = sdk_dir / name
        if candidate.is_file():
            return candidate
    return None


def _resolve_game_dir(
    explicit_game: Path | None,
    sdk_dir: Path | None,
) -> Path | None:
    if explicit_game is not None:
        return explicit_game.expanduser().resolve()
    if sdk_dir is not None:
        sdk_resolved = sdk_dir.expanduser().resolve()
        for candidate in (sdk_resolved.parent / "empires", sdk_resolved / "empires"):
            if is_empires_game_dir(candidate):
                return candidate.resolve()
    for env_key in (EMPIRES_GAME_ENV_VAR, "EMPIRES_GAME_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    detected = find_empires_game_dir()
    return detected.resolve() if detected is not None else None


def resolve_cli_toolchain(
    *,
    game_dir: Path | None = None,
    compiler_path: Path | None = None,
    sdk_dir: Path | None = None,
    configured_launcher: Sequence[str] | None = None,
    wine_executable: Path | str | None = None,
    host_platform: str | None = None,
) -> tuple[ResolvedCliToolchain | None, str | None, str | None]:
    """Validate Empires game directory, VBSP/VVIS/VRAD executables, and launcher policy."""

    resolved_game = _resolve_game_dir(game_dir, sdk_dir)
    if resolved_game is None or not resolved_game.is_dir():
        return (
            None,
            "game_path_missing",
            "Empires game directory not found; pass --game /path/to/Empires/empires or set TG_EMPIRES_GAME_DIR.",
        )
    if not is_empires_game_dir(resolved_game):
        return (
            None,
            "gameinfo_missing",
            f"Game directory does not contain gameinfo.txt: {resolved_game}",
        )

    vbsp_candidate: Path | None = None
    if compiler_path is not None:
        vbsp_candidate = compiler_path.expanduser().resolve()
    elif sdk_dir is not None:
        resolved_sdk = sdk_dir.expanduser().resolve()
        if not resolved_sdk.is_dir():
            return None, "sdk_dir_missing", f"SDK bin directory does not exist: {resolved_sdk}"
        vbsp_candidate = _find_tool_in_sdk(resolved_sdk, "vbsp") or (resolved_sdk / "vbsp.exe")
    else:
        env_vbsp = os.environ.get("TERRAIN_VBSP", "").strip()
        if env_vbsp:
            vbsp_candidate = Path(env_vbsp).expanduser().resolve()
        else:
            found = find_vbsp_executable(resolved_game)
            vbsp_candidate = found.resolve() if found is not None else None

    if vbsp_candidate is None or not vbsp_candidate.is_file():
        detail = f": {vbsp_candidate}" if vbsp_candidate is not None else ""
        return (
            None,
            "compiler_missing",
            f"VBSP executable not found{detail}. Pass --compiler PATH or --sdk DIR.",
        )

    effective_platform = host_platform or current_host_platform()
    launcher_tuple = tuple(configured_launcher) if configured_launcher is not None else None
    resolution = resolve_vbsp_launcher(
        vbsp_candidate,
        host_platform=effective_platform,
        configured_launcher=launcher_tuple,
        wine_executable=wine_executable,
    )
    if not resolution.available:
        return (
            None,
            resolution.diagnostic_code or "launcher_unavailable",
            resolution.diagnostic_message or "Compiler launch is unavailable.",
        )

    vvis, vrad = find_lighting_executables(vbsp_candidate, resolved_game)
    return (
        ResolvedCliToolchain(
            game_dir=resolved_game,
            vbsp_executable=vbsp_candidate,
            vvis_executable=vvis,
            vrad_executable=vrad,
            launch_resolution=resolution,
        ),
        None,
        None,
    )


def _atomic_copy_file(source: Path, target: Path) -> Path:
    try:
        if target.exists() and target.resolve() == source.resolve():
            return target
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst)
        atomic_replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            safe_unlink(temporary_path, ignore_errors=True)
    return target


def _copy_output_artifacts(
    bsp_path: Path,
    overview_root: Path,
    clean_map_name: str,
    output_target: Path,
) -> list[Path]:
    copied: list[Path] = []
    if output_target.suffix.casefold() == ".bsp":
        copied.append(_atomic_copy_file(bsp_path, output_target))
        return copied

    dest_bsp = output_target / "maps" / f"{clean_map_name}.bsp"
    copied.append(_atomic_copy_file(bsp_path, dest_bsp))
    companion_relpaths = (
        Path("materials") / "maps" / f"{clean_map_name}.vmt",
        Path("materials") / "maps" / f"{clean_map_name}.vtf",
        Path("resource") / "maps" / f"{clean_map_name}.txt",
    )
    for rel in companion_relpaths:
        src = overview_root / rel
        if src.is_file():
            copied.append(_atomic_copy_file(src, output_target / rel))
    return copied


def build_arg_parser() -> argparse.ArgumentParser:
    profile_choices = [profile.value for profile in COMPILE_PROFILE_ORDER]
    parser = argparse.ArgumentParser(
        prog="python -m source.compiler",
        description="Compile a VMF or Mapire project (.tgv2.json/.project.json) via the authoritative source.compiler pipeline.",
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to a .vmf file, V2 project .json file, or candidate directory containing *_compile_wrapper.vmf.",
    )
    parser.add_argument(
        "--map-name",
        help="Output/deploy map name (sanitized to [a-z0-9_]; defaults to the input filename stem).",
    )
    parser.add_argument(
        "--game",
        "--empires-path",
        dest="game",
        type=Path,
        help="Empires client game directory (.../Empires/empires containing gameinfo.txt). Auto-detected when omitted.",
    )
    parser.add_argument(
        "--compiler",
        type=Path,
        help="Explicit path to vbsp.exe (or native vbsp executable).",
    )
    parser.add_argument(
        "--sdk",
        type=Path,
        help="Explicit Empires bin directory containing vbsp.exe (compatibility alias for --compiler).",
    )
    parser.add_argument(
        "--launcher",
        action="append",
        default=None,
        metavar="ARG",
        help="Explicit launcher argument(s) prepended to compiler tools (repeatable, e.g. --launcher wine).",
    )
    parser.add_argument(
        "--wine",
        type=Path,
        help="Explicit Wine executable path on Linux when compiling with Windows .exe tools.",
    )
    parser.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_COMPILE_PROFILE.value,
        help=f"VVIS/VRAD compile profile (default: {DEFAULT_COMPILE_PROFILE.value}).",
    )
    parser.add_argument(
        "--vbsp-only",
        action="store_true",
        help="Run VBSP geometry compile only (skip VVIS and VRAD).",
    )
    parser.add_argument(
        "--no-fast",
        action="store_true",
        help="Force full VVIS instead of -fast.",
    )
    leak_group = parser.add_mutually_exclusive_group()
    leak_group.add_argument(
        "--reject-leaks",
        action="store_true",
        help="Fail compile if VBSP reports a verified leak (default for .json project exports).",
    )
    leak_group.add_argument(
        "--allow-leaks",
        action="store_true",
        help="Allow VBSP leaks without failing (default for raw .vmf inputs).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Staging/compile directory (keeps the original input directory clean).",
    )
    parser.add_argument(
        "--output",
        "--custom-output",
        dest="output",
        type=Path,
        help="Copy the compiled BSP to a target .bsp file or output directory (maps/<map-name>.bsp).",
    )
    parser.add_argument(
        "--copy-to-game",
        "--deploy-client",
        dest="copy_to_game",
        action="store_true",
        help="Deploy compiled BSP (and minimap/config if generated) into <game>/maps/.",
    )
    parser.add_argument(
        "--server",
        type=Path,
        help="Optional isolated test server root for source.deployment.deploy_map.",
    )
    parser.add_argument(
        "--no-pak",
        action="store_true",
        help="Skip embedding custom materials, skybox, detail.vbsp, and minimap into the BSP pakfile lump.",
    )
    parser.add_argument(
        "--props",
        type=float,
        default=1.0,
        help="Decoration prop density for .json project inputs (0 = none; default: 1.0).",
    )
    parser.add_argument(
        "--skybox-panorama",
        type=Path,
        help="Optional 360-degree panorama (.hdr/.jpg/.png) for .json project inputs.",
    )
    parser.add_argument(
        "--skyname",
        help="Source skybox name for --skybox-panorama (default: tg_<map-name>_sky).",
    )
    parser.add_argument(
        "--deploy-skybox",
        action="store_true",
        help="Also copy converted skybox files into <game>/materials/skybox/.",
    )
    parser.add_argument(
        "--baseline-vmf",
        type=Path,
        help="Untouched baseline VMF for VBSP compile-delta regression verification (source.vmf_scene.compile_delta).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="VBSP timeout in seconds (default: 900).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print one machine-readable JSON summary to stdout.",
    )
    return parser


def _emit_summary(summary: dict[str, object], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(summary, indent=2))
        return
    if summary.get("success"):
        print(f"Compile succeeded: {summary.get('bsp')}")
        if summary.get("launcher"):
            print(f"Launcher: {summary['launcher']}")
        if summary.get("profile"):
            print(f"Profile: {summary['profile']}")
        if summary.get("pakfile"):
            pak_info = summary["pakfile"]
            if isinstance(pak_info, dict):
                print(
                    f"Pakfile: {len(pak_info.get('packed', []))} packed, "
                    f"{len(pak_info.get('missing', []))} missing"
                )
        if summary.get("delta"):
            delta_info = summary["delta"]
            if isinstance(delta_info, dict):
                print(f"VBSP delta check: no_regressions={delta_info.get('no_regressions')}")
        for deployed in summary.get("deployed_client_paths", ()) or ():
            print(f"Deployed to game: {deployed}")
        for copied in summary.get("output_paths", ()) or ():
            print(f"Copied output: {copied}")
        for diag in summary.get("diagnostics", ()) or ():
            if isinstance(diag, dict):
                print(f"  [{diag.get('severity', 'info')}] {diag.get('code')}: {diag.get('message')}")
        return

    code = summary.get("error_code") or "compile_failed"
    message = summary.get("error") or "Compile failed."
    print(f"Error [{code}]: {message}", file=sys.stderr)
    details = summary.get("details")
    if isinstance(details, str) and details.strip():
        print(details, file=sys.stderr)


def _export_project_input(
    project_path: Path,
    work_dir: Path,
    *,
    clean_map_name: str,
    game_dir: Path,
    profile: CompileProfile,
    prop_density: float,
    skybox_panorama: Path | None,
    skyname_override: str | None,
    deploy_skybox: bool,
) -> tuple[Path, object, object, EmpiresStarterProfile, tuple[Path, ...], dict[str, object] | None]:
    state = load_project(project_path)
    terrain = state.terrain_result or generate_terrain(state)
    if state.terrain_result is None:
        state = ReplaceTerrain(terrain).apply(state)

    profile_spec = get_compile_profile_spec(profile)
    sky_sources: tuple[Path, ...] = ()
    skybox_info: dict[str, object] | None = None
    starter_profile: EmpiresStarterProfile

    if skybox_panorama is not None:
        skyname = skyname_override or f"tg_{clean_map_name}_sky"
        sky_out = work_dir / "skybox"
        sky_face = auto_face_size(panorama_dimensions(skybox_panorama)[0])
        sky_result = convert_skybox_panorama(skybox_panorama, skyname, sky_out, face_size=sky_face)
        sky_sources = (*sky_result.vtf_paths, *sky_result.vmt_paths)
        if deploy_skybox:
            copy_skybox_files(sky_sources, game_dir / SKYBOX_GAME_SUBDIR)
        starter_profile = replace(
            EmpiresStarterProfile(prop_density=prop_density).with_skybox_atmosphere(skyname, sky_result.atmosphere),
            enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
        )
        skybox_info = {
            "skyname": skyname,
            "output_dir": str(sky_out),
            "deployed_to_game": bool(deploy_skybox),
        }
    else:
        starter_profile = replace(
            starter_profile_for_state(state, prop_density),
            enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
        )
        if state.skybox is not None:
            sky_files = ensure_skybox_files(state.skybox)
            sky_sources = tuple(sky_files)
            if deploy_skybox:
                copy_skybox_files(sky_files, game_dir / SKYBOX_GAME_SUBDIR)
            skybox_info = {
                "skyname": state.skybox.skyname,
                "source": "project",
                "output_dir": str(sky_files[0].parent),
                "deployed_to_game": bool(deploy_skybox),
            }

    catalog = None
    if is_empires_game_dir(game_dir):
        try:
            catalog = MaterialCatalog(game_dir)
        except (MaterialCatalogError, OSError):
            catalog = None

    document = build_empires_starter_document(state, terrain, starter_profile, catalog=catalog).require_document()
    work_dir.mkdir(parents=True, exist_ok=True)
    vmf_path = work_dir / f"{clean_map_name}_compile_wrapper.vmf"
    write_vmf_file(document, vmf_path, overwrite=True)
    return vmf_path, state, terrain, starter_profile, sky_sources, skybox_info


def run_cli_compile(
    argv: Sequence[str] | None = None,
    *,
    vbsp_service: VBSPCompileService | None = None,
    lighting_service: LightingCompileService | None = None,
    host_platform: str | None = None,
) -> int:
    """Parse CLI arguments and run the authoritative ``source.compiler`` compile pipeline."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)

    def _fail(code: str, message: str, exit_code: int, **extra: object) -> int:
        payload: dict[str, object] = {
            "success": False,
            "error_code": code,
            "error": message,
            **extra,
        }
        _emit_summary(payload, as_json=as_json)
        return exit_code

    if args.timeout <= 0.0:
        return _fail("invalid_timeout", "--timeout must be greater than zero.", 2)

    target_input = args.target.expanduser().resolve()
    if not target_input.exists():
        return _fail("input_missing", f"Compile target not found: {target_input}", 2)

    baseline_vmf: Path | None = None
    if args.baseline_vmf is not None:
        baseline_vmf = args.baseline_vmf.expanduser().resolve()
        if not baseline_vmf.is_file() or baseline_vmf.suffix.casefold() != ".vmf":
            return _fail("baseline_vmf_invalid", f"Baseline VMF does not exist or is not a .vmf file: {baseline_vmf}", 2)

    if args.skybox_panorama is not None and not args.skybox_panorama.expanduser().is_file():
        return _fail("skybox_panorama_missing", f"Skybox panorama not found: {args.skybox_panorama}", 2)

    toolchain, err_code, err_msg = resolve_cli_toolchain(
        game_dir=args.game,
        compiler_path=args.compiler,
        sdk_dir=args.sdk,
        configured_launcher=args.launcher,
        wine_executable=args.wine,
        host_platform=host_platform,
    )
    if toolchain is None:
        return _fail(err_code or "toolchain_unavailable", err_msg or "Compiler toolchain is unavailable.", 2)

    compile_profile = parse_compile_profile(args.profile)
    profile_spec = get_compile_profile_spec(compile_profile)

    is_project_input = target_input.is_file() and target_input.suffix.casefold() == ".json"
    source_vmf_path: Path
    compile_vmf_path: Path
    overview_root: Path
    staged_in_temp = False
    exported_state = None
    exported_terrain = None
    starter_profile: EmpiresStarterProfile | None = None
    sky_sources: tuple[Path, ...] = ()
    skybox_info: dict[str, object] | None = None

    if is_project_input:
        raw_name = args.map_name or target_input.name.removesuffix(".tgv2.json").removesuffix(".project.json").removesuffix(".json")
        clean_map_name = sanitize_map_name(raw_name)
        work_dir = args.work_dir.expanduser().resolve() if args.work_dir is not None else target_input.parent
        try:
            (
                compile_vmf_path,
                exported_state,
                exported_terrain,
                starter_profile,
                sky_sources,
                skybox_info,
            ) = _export_project_input(
                target_input,
                work_dir,
                clean_map_name=clean_map_name,
                game_dir=toolchain.game_dir,
                profile=compile_profile,
                prop_density=args.props,
                skybox_panorama=args.skybox_panorama.expanduser().resolve() if args.skybox_panorama is not None else None,
                skyname_override=args.skyname,
                deploy_skybox=bool(args.deploy_skybox),
            )
        except Exception as exc:  # noqa: BLE001 - report clean CLI setup error
            return _fail("project_export_failed", f"Failed to export project {target_input}: {exc}", 1)
        source_vmf_path = compile_vmf_path
        overview_root = work_dir
    else:
        if target_input.is_dir():
            candidates = sorted(target_input.glob("*_compile_wrapper.vmf"))
            if len(candidates) != 1:
                return _fail(
                    "candidate_dir_ambiguous",
                    f"Directory must contain exactly one *_compile_wrapper.vmf: {target_input}",
                    2,
                )
            source_vmf_path = candidates[0]
        elif target_input.suffix.casefold() == ".vmf":
            source_vmf_path = target_input
        else:
            return _fail(
                "unsupported_input",
                f"Expected a .vmf file, .json project, or candidate directory: {target_input}",
                2,
            )
        clean_map_name = sanitize_map_name(args.map_name or source_vmf_path.stem)
        if args.work_dir is not None:
            work_dir = args.work_dir.expanduser().resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
            compile_vmf_path = work_dir / source_vmf_path.name
            if compile_vmf_path.resolve() != source_vmf_path.resolve():
                _atomic_copy_file(source_vmf_path, compile_vmf_path)
            overview_root = work_dir
        else:
            compile_vmf_path = source_vmf_path
            overview_root = overview_root_for_vmf(compile_vmf_path, toolchain.game_dir)

    try:
        vmf_text = compile_vmf_path.read_text(encoding="utf-8", errors="replace")
        install_custom_terrain_materials(overview_root, vmf_text, source_game_dir=toolchain.game_dir)
        if sky_sources:
            copy_skybox_files(sky_sources, overview_root / SKYBOX_GAME_SUBDIR)
        if exported_state is not None and exported_terrain is not None:
            write_overview_assets(
                exported_state,
                exported_terrain.heightfield,
                clean_map_name,
                overview_root,
                terrain=exported_terrain,
                texture_game_dir=toolchain.game_dir,
                profile=starter_profile,
            )
    except (CompileRequestError, OSError, ValueError) as exc:
        return _fail("asset_staging_failed", f"Failed to stage compile assets: {exc}", 1)

    try:
        cleanup_compile_artifacts(compile_vmf_path, strict_bsp=True)
    except OSError as lock_error:
        return _fail(
            "bsp_locked",
            f"Previous compiled BSP is locked by another process (close Empires if loaded): {lock_error}",
            1,
        )

    reject_leaks = True if args.reject_leaks else (False if args.allow_leaks else is_project_input)
    vbsp_request = VBSPCompileRequest(
        input_vmf_path=compile_vmf_path,
        compiler_executable=toolchain.vbsp_executable,
        game_path=toolchain.game_dir,
        launcher=toolchain.launch_resolution.launcher,
        timeout_seconds=float(args.timeout),
        working_directory=compile_vmf_path.parent,
        reject_leaks=reject_leaks,
    )

    lighting_request: LightingCompileRequest | None = None
    lighting_warning: CompileDiagnostic | None = None
    if not args.vbsp_only:
        if toolchain.vvis_executable is not None and toolchain.vrad_executable is not None:
            lighting_request = LightingCompileRequest.from_profile(
                compile_profile,
                bsp_path=vbsp_request.output_bsp_path,
                vvis_executable=toolchain.vvis_executable,
                vrad_executable=toolchain.vrad_executable,
                game_path=toolchain.game_dir,
                launcher=toolchain.launch_resolution.launcher,
                working_directory=compile_vmf_path.parent,
            )
            if args.no_fast and lighting_request.fast:
                lighting_request = replace(lighting_request, fast=False)
        else:
            lighting_warning = CompileDiagnostic(
                "lighting_tools_missing",
                "vvis.exe/vrad.exe not found beside VBSP or in the Empires bin folder; the BSP is not lit",
                DiagnosticSeverity.WARNING,
            )

    pak_roots = (
        (overview_root,)
        if overview_root.resolve() == compile_vmf_path.parent.resolve()
        else (overview_root, compile_vmf_path.parent)
    )
    pak_request = (
        None
        if args.no_pak
        else PakRequest(
            bsp_path=vbsp_request.output_bsp_path,
            game_path=toolchain.game_dir,
            search_roots=pak_roots,
            map_name=clean_map_name,
        )
    )
    cubemap_fog = (
        starter_profile.fog_color
        if (exported_state is not None and starter_profile is not None and getattr(exported_state, "auto_cubemaps_enabled", True))
        else None
    )
    deploy_config = (toolchain.game_dir, clean_map_name, overview_root) if args.copy_to_game else None

    job = PreparedCompileJob(
        target_kind="starter" if is_project_input else "terrain",
        artifact_compile_target="starter" if is_project_input else "terrain",
        source_vmf_path=source_vmf_path,
        compile_input_vmf_path=compile_vmf_path,
        clean_map_name=clean_map_name,
        overview_root=overview_root,
        staged_in_temp=staged_in_temp,
        compile_profile=compile_profile,
        compile_profile_label=None if args.vbsp_only else profile_spec.short_label,
        launch_resolution=toolchain.launch_resolution,
        vbsp_request=vbsp_request,
        lighting_request=lighting_request,
        lighting_warning=lighting_warning,
        pak_request=pak_request,
        deploy_config=deploy_config,
        map_config_text=getattr(exported_state, "map_config_text", "") if exported_state is not None else "",
        cubemap_fallback_fog_color=cubemap_fog,
        delta_baseline_vmf_path=baseline_vmf,
        fail_on_delta_regression=baseline_vmf is not None,
    )

    executed: ExecutedCompileJobResult = execute_prepared_compile_job(
        job,
        vbsp_service=vbsp_service,
        lighting_service=lighting_service,
    )
    compile_res = executed.compile_result

    summary: dict[str, object] = {
        "success": compile_res.success,
        "vmf": str(compile_vmf_path),
        "map_name": clean_map_name,
        "game_dir": str(toolchain.game_dir),
        "compiler": str(toolchain.vbsp_executable),
        "launcher": toolchain.launch_resolution.display_text,
        "profile": "vbsp_only" if args.vbsp_only else compile_profile.value,
        "stage": compile_res.stage.value,
        "return_code": compile_res.return_code,
        "duration_seconds": round(compile_res.duration_seconds, 2),
        "diagnostics": [
            {"code": d.code, "message": d.message, "severity": d.severity.value}
            for d in compile_res.diagnostics
        ],
    }
    if skybox_info is not None:
        summary["skybox"] = skybox_info
    if executed.pak_result is not None:
        summary["pakfile"] = executed.pak_result.to_dict()
    if executed.compile_delta_report is not None:
        summary["delta"] = executed.compile_delta_report.to_dict()
    if executed.fallback_cubemaps_added:
        summary["fallback_cubemaps_seeded"] = len(executed.fallback_cubemaps_added)
    if executed.deployed_bundle is not None:
        summary["deployed_client_paths"] = [str(p) for p in executed.deployed_bundle.all_paths]

    if not compile_res.success or compile_res.output_bsp_path is None:
        headline, details = format_compile_failure(compile_res)
        first_code = compile_res.diagnostics[0].code if compile_res.diagnostics else "compile_failed"
        summary["error_code"] = first_code
        summary["error"] = headline
        summary["details"] = details
        _emit_summary(summary, as_json=as_json)
        return 1

    bsp_path = compile_res.output_bsp_path
    summary["bsp"] = str(bsp_path)

    if args.output is not None:
        try:
            copied_paths = _copy_output_artifacts(
                bsp_path,
                overview_root,
                clean_map_name,
                args.output.expanduser().resolve(),
            )
            summary["output_paths"] = [str(p) for p in copied_paths]
        except OSError as exc:
            summary["success"] = False
            summary["error_code"] = "output_copy_failed"
            summary["error"] = f"Failed to copy compiled output to {args.output}: {exc}"
            _emit_summary(summary, as_json=as_json)
            return 1

    if args.server is not None:
        deployed = deploy_map(DeployRequest(bsp_path, args.server.expanduser().resolve(), clean_map_name))
        summary["deploy"] = deployed.to_dict()
        if not deployed.success:
            summary["success"] = False
            summary["error_code"] = "server_deploy_failed"
            summary["error"] = f"Failed to deploy BSP to isolated test server: {args.server}"
            _emit_summary(summary, as_json=as_json)
            return 1

    _emit_summary(summary, as_json=as_json)
    return 0


def _configure_stdio_streams() -> None:
    """Guard stdout/stderr against cp1252 UnicodeEncodeError on Windows consoles."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_streams()
    return run_cli_compile(argv)


__all__ = [
    "ResolvedCliToolchain",
    "build_arg_parser",
    "main",
    "resolve_cli_toolchain",
    "run_cli_compile",
]
