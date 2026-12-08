#!/usr/bin/env python3
"""VMF -> VBSP -> VVIS -> VRAD -> deploy, all through the product services (D-105).

Runs the same services as the GUI (``source.compiler``, ``source.deployment``) and
prints one structured JSON summary; the exit code is 0 only if every stage succeeded.
Compile against the *client* game directory (the server lacks the material VPK, D-097).
Deployment only ever targets the isolated test server, never the original one.

Input is a V2 project file (``*.json``: state -> terrain -> sealed starter VMF, written to
``--work-dir``), a VMF, or a candidate directory containing ``*_compile_wrapper.vmf``.

Usage: tools/build_map.py <project.json|vmf|candidate dir> --map-name tg_medium_stage1h_20261116 [--no-deploy]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source.compiler import (  # noqa: E402
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    current_host_platform,
    pack_custom_assets,
    resolve_vbsp_launcher,
)
from core import ReplaceTerrain, generate_terrain, load_project  # noqa: E402
from source import EmpiresStarterProfile, build_empires_starter_document, write_vmf_file  # noqa: E402
from source.cubemaps import inject_fallback_cubemaps_into_bsp  # noqa: E402
from source.deployment import DeployRequest, deploy_map  # noqa: E402
from source.material_catalog import MaterialCatalog  # noqa: E402
from source.minimap_overview import write_overview_assets  # noqa: E402
from source.skybox_2d import auto_face_size, convert_skybox_panorama, panorama_dimensions  # noqa: E402
from source.skybox_assets import SKYBOX_GAME_SUBDIR, copy_skybox_files, ensure_skybox_files, starter_profile_for_state  # noqa: E402
from source.game_paths import find_empires_game_dir, find_lighting_executables, find_vbsp_executable  # noqa: E402
from source.terrain_materials import install_custom_terrain_materials  # noqa: E402


def _default_game_dir() -> Path:
    env = os.environ.get("EMPIRES_GAME_DIR")
    if env:
        return Path(env)
    found = find_empires_game_dir()
    if found is not None:
        return found
    return Path("empires")


DEFAULT_GAME = _default_game_dir()
DEFAULT_SERVER: Path | None = (
    Path(os.environ["EMPIRES_TEST_SERVER"]) if os.environ.get("EMPIRES_TEST_SERVER") else None
)


def _stage_dict(result) -> dict[str, object]:
    return {
        "stage": result.stage.value,
        "success": result.success,
        "return_code": result.return_code,
        "seconds": round(result.duration_seconds, 1),
        "diagnostics": [d.code for d in result.diagnostics],
    }


def export_project(project: Path, work_dir: Path, prop_density: float = 1.0) -> Path:
    """Export a sealed starter VMF for the saved or deterministically regenerated terrain."""

    return _export_project(project, work_dir, prop_density)[0]


def _export_project(
    project: Path,
    work_dir: Path,
    prop_density: float = 1.0,
    *,
    profile_override: EmpiresStarterProfile | None = None,
    catalog: MaterialCatalog | None = None,
):

    state = load_project(project)
    terrain = state.terrain_result or generate_terrain(state)
    if state.terrain_result is None:
        state = ReplaceTerrain(terrain).apply(state)
    # D-141: without a CLI override the project's own stored skybox (if any) drives the atmosphere.
    profile = profile_override if profile_override is not None else starter_profile_for_state(state, prop_density)
    document = build_empires_starter_document(
        state, terrain, profile, catalog=catalog
    ).require_document()
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / f"{state.map_name}_compile_wrapper.vmf"
    write_vmf_file(document, path, overwrite=True)
    return path, state, terrain


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vmf", type=Path, help="project .json, VMF file or candidate directory with *_compile_wrapper.vmf")
    parser.add_argument("--work-dir", type=Path, help="output folder for the exported VMF/BSP (project input; default: next to the project)")
    parser.add_argument("--map-name", required=True, help="deploy name, ^[a-z0-9_]+$")
    parser.add_argument("--game", type=Path, default=DEFAULT_GAME, help="client game directory (.../Empires/empires)")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER, help="isolated test server root")
    parser.add_argument("--no-deploy", action="store_true")
    parser.add_argument("--props", type=float, default=1.0, help="decoration density (D-117), 0 = none; default 1")
    parser.add_argument("--no-fast", action="store_true", help="full VVIS instead of -fast (VRAD is always full, D-115)")
    parser.add_argument("--skybox-panorama", type=Path, help="optional 360-degree panorama (.hdr/.jpg/.png) for custom 2D skybox + auto-atmosphere (D-140)")
    parser.add_argument("--skyname", help="Source skybox name for --skybox-panorama (default: tg_<map-name>_sky)")
    parser.add_argument("--deploy-skybox", action="store_true", help="write converted 12 skybox files into <game>/materials/skybox/")
    parser.add_argument("--no-pak", action="store_true", help="do not embed custom assets (sky, minimap) into the BSP pakfile (D-152)")
    args = parser.parse_args(argv)

    vmf = args.vmf.resolve()
    game = args.game.resolve()
    skybox_info = None
    profile_override = None
    sky_sources: tuple[Path, ...] = ()
    if args.skybox_panorama is not None:
        skyname = args.skyname or f"tg_{args.map_name}_sky"
        sky_out = ((args.work_dir or vmf.parent).resolve() / "skybox")
        # D-141: face size follows the panorama (8k -> 2048, 4k -> 1024).
        sky_face = auto_face_size(panorama_dimensions(args.skybox_panorama.resolve())[0])
        sky_result = convert_skybox_panorama(args.skybox_panorama.resolve(), skyname, sky_out, face_size=sky_face)
        if args.deploy_skybox:
            import shutil
            sky_target = game / "materials" / "skybox"
            sky_target.mkdir(parents=True, exist_ok=True)
            for src in (*sky_result.vtf_paths, *sky_result.vmt_paths):
                shutil.copy2(src, sky_target / src.name)
        sky_sources = (*sky_result.vtf_paths, *sky_result.vmt_paths)
        profile_override = EmpiresStarterProfile(prop_density=args.props).with_skybox_atmosphere(
            skyname, sky_result.atmosphere
        )
        skybox_info = {
            "skyname": skyname,
            "output_dir": str(sky_out),
            "deployed_to_game": bool(args.deploy_skybox),
            "atmosphere": sky_result.atmosphere.to_dict(),
        }

    exported = None
    if vmf.suffix == ".json":
        catalog = MaterialCatalog(game) if game.is_dir() else None
        vmf, *exported = _export_project(
            vmf,
            (args.work_dir or vmf.parent).resolve(),
            args.props,
            profile_override=profile_override,
            catalog=catalog,
        )
        project_state = exported[0]
        if profile_override is None and project_state.skybox is not None:
            sky_files = ensure_skybox_files(project_state.skybox)
            sky_sources = tuple(sky_files)
            if args.deploy_skybox:
                copy_skybox_files(sky_files, game / SKYBOX_GAME_SUBDIR)
            skybox_info = {
                "skyname": project_state.skybox.skyname,
                "source": "project",
                "output_dir": str(sky_files[0].parent),
                "deployed_to_game": bool(args.deploy_skybox),
            }
    elif vmf.is_dir():
        found = sorted(vmf.glob("*_compile_wrapper.vmf"))
        if len(found) != 1:
            print(json.dumps({"success": False, "error": "need exactly one *_compile_wrapper.vmf"}))
            return 2
        vmf = found[0]
    bin_dir = game.parent / "bin"
    vbsp_exe = find_vbsp_executable(game) or (bin_dir / "vbsp.exe")
    vvis_exe, vrad_exe = find_lighting_executables(vbsp_exe, game)
    vvis_exe = vvis_exe or (vbsp_exe.parent / "vvis.exe")
    vrad_exe = vrad_exe or (vbsp_exe.parent / "vrad.exe")
    launch_resolution = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    summary: dict[str, object] = {"vmf": str(vmf), "stages": []}
    if skybox_info is not None:
        summary["skybox"] = skybox_info
    if not launch_resolution.available:
        summary["error_code"] = launch_resolution.diagnostic_code or "launcher_unavailable"
        summary["error"] = launch_resolution.diagnostic_message or "Compiler launch is unavailable"
        return _finish(summary, False, 2)
    launcher = launch_resolution.launcher

    vbsp = VBSPCompileService().compile(VBSPCompileRequest(
        input_vmf_path=vmf, compiler_executable=vbsp_exe, game_path=game, launcher=launcher,
        timeout_seconds=900, working_directory=vmf.parent, reject_leaks=True,
    ))
    summary["stages"].append(_stage_dict(vbsp))
    if not vbsp.success:
        return _finish(summary, False, 1)

    light = LightingCompileService().compile(LightingCompileRequest(
        bsp_path=vbsp.output_bsp_path, vvis_executable=vvis_exe, vrad_executable=vrad_exe,
        game_path=game, launcher=launcher, fast=not args.no_fast, working_directory=vmf.parent,
    ))
    summary["stages"].extend(_stage_dict(stage) for stage in light.stages)
    if not light.success:
        return _finish(summary, False, 1)
    summary["bsp"] = str(light.output_bsp_path)

    if not args.no_pak:
        # D-152: a shared BSP must be self-contained.  Stage the project's own sky and minimap in game
        # layout beside the BSP, then embed every non-official reference into the pakfile lump.
        asset_root = light.output_bsp_path.parent
        install_custom_terrain_materials(
            asset_root,
            vmf.read_text(encoding="utf-8", errors="replace"),
            source_game_dir=game,
        )
        if sky_sources:
            copy_skybox_files(sky_sources, asset_root / SKYBOX_GAME_SUBDIR)
        if exported:
            write_overview_assets(
                exported[0],
                exported[1].heightfield,
                args.map_name,
                asset_root,
                terrain=exported[1],
                texture_game_dir=game,
                profile=profile_override,
            )
        pak = pack_custom_assets(PakRequest(light.output_bsp_path, game, (asset_root,), args.map_name))
        summary["pakfile"] = pak.to_dict()
        if not pak.success:
            return _finish(summary, False, 1)
        if exported and getattr(exported[0], "auto_cubemaps_enabled", True):
            resolved_profile = (
                profile_override
                if profile_override is not None
                else starter_profile_for_state(exported[0], args.props)
            )
            seeded = inject_fallback_cubemaps_into_bsp(
                light.output_bsp_path,
                map_name=args.map_name,
                fog_color=resolved_profile.fog_color,
                overwrite_existing=False,
            )
            summary["fallback_cubemaps_seeded"] = len(seeded)

    if not args.no_deploy:
        if args.server is None:
            summary["error"] = "Set --server or EMPIRES_TEST_SERVER (or pass --no-deploy)"
            return _finish(summary, False, 2)
        deployed = deploy_map(DeployRequest(light.output_bsp_path, args.server, args.map_name))
        summary["deploy"] = deployed.to_dict()
        if not deployed.success:
            return _finish(summary, False, 1)
        if exported:
            # D-133: own minimap per map on the server and the client (approved 2026-11-30); project input only,
            # because the picture needs the layout and the height field.
            state, terrain = exported
            summary["overview"] = [
                str(path)
                for game_dir in (args.server / "empires", game)
                for path in write_overview_assets(
                    state,
                    terrain.heightfield,
                    args.map_name,
                    game_dir,
                    terrain=terrain,
                    texture_game_dir=game,
                    profile=profile_override,
                )
            ]
    return _finish(summary, True, 0)


def _finish(summary: dict[str, object], success: bool, code: int) -> int:
    summary["success"] = success
    print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
