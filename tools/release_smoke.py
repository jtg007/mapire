"""Bounded offline smoke workflow for the V2 release (non-destructive VMF overlay & Hard Source Engine checks)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import re
import stat
import sys
import tempfile
import tomllib
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402
    CLIP_MATERIAL_ALL,
    GridSampling,
    MinimapSettings,
    ProjectState,
    StructureKind,
    StructurePrefab,
    analyze_rush_timing,
    analyze_terrain,
    generate_terrain,
    load_project,
    render_minimap,
)
from core.native_backend import (  # noqa: E402
    is_native_env_required,
    native_backend_diagnostics,
    require_native_backend,
)
from source import (  # noqa: E402
    DEFAULT_EMPIRES_STARTER_PROFILE,
    SourceExportSettings,
    build_empires_starter_document,
    build_vmf_document,
    write_vmf_file,
)
from source.compiler import VBSPCompileRequest, VBSPCompileService  # noqa: E402
from source.compiler.lighting import DEFAULT_SAFE_FARZ_HU, compute_safe_farz_hu  # noqa: E402
from source.prop_catalog import (  # noqa: E402
    ECOLOGY_PROP_MODELS,
    ECOLOGY_TREE_CLUSTER_MODELS,
    FOLIAGE_KINDS,
    is_banned_prop_model,
)
from source.vmf_scene import (  # noqa: E402
    VISGROUP_MAPIRE_BLOCK_ZONES,
    VISGROUP_MAPIRE_EDITS,
    compare_vmf_structure,
)
from source.vmf_scene_io_service import (  # noqa: E402
    VmfSceneExportRequest,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSidecarLoadRequest,
    VmfSidecarSaveRequest,
)
from tools.release_info import load_release_info  # noqa: E402
from tools.v2_environment import collect_report  # noqa: E402


SMOKE_GRID = GridSampling(grid_width=9, grid_height=7)
SMOKE_EXPORT = SourceExportSettings(
    power=2,
    tiles_x=2,
    tiles_y=1,
    base_brush_depth_hu=512.0,
    material="dev/dev_measuregeneric01",
)


def _example_paths(root: Path) -> tuple[Path, ...]:
    paths = tuple(sorted((root / "examples" / "v2").glob("*.tgv2.json")))
    if len(paths) < 2:
        raise RuntimeError("release smoke requires at least two V2 example projects")
    return paths


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _controlled_compiler(path: Path) -> None:
    path.write_text(
        "\n".join(
            (
                "import sys",
                "from pathlib import Path",
                "input_path = Path(sys.argv[-1])",
                "input_path.with_suffix('.bsp').write_bytes(b'controlled-vbsp-output')",
            )
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _smoke_example(path: Path, temporary_root: Path, vmf_service: VmfSceneIoService) -> Path:
    before = path.read_bytes()
    state = load_project(path)
    _assert(path.read_bytes() == before, f"example changed while loading: {path.name}")
    _assert(isinstance(state, ProjectState), f"example did not load as ProjectState: {path.name}")

    if state.terrain_result is None:
        terrain = generate_terrain(state, sampling=SMOKE_GRID)
        repeat = generate_terrain(state, sampling=SMOKE_GRID)
        _assert(terrain == repeat, f"inputs-only example is not deterministic: {path.name}")
        # The normal export requires the committed snapshot; committing the
        # freshly generated result in memory is the intended workflow.
        state = replace(state, terrain_result=terrain)
    else:
        terrain = state.terrain_result
        reopened = load_project(path)
        _assert(reopened.terrain_result == terrain, f"generated snapshot did not restore: {path.name}")

    analysis = analyze_terrain(state, terrain, settings=state.terrain_analysis_settings)
    _assert(analysis is not None, f"terrain analysis did not return a result: {path.name}")
    minimap = render_minimap(
        state,
        terrain,
        MinimapSettings(state.minimap_width_px, state.minimap_height_px),
    )
    artifact_root = temporary_root / path.stem
    artifact_root.mkdir()
    minimap.save_png(artifact_root / "minimap.png")
    document = build_vmf_document(state, terrain, SMOKE_EXPORT)
    vmf_path = artifact_root / "terrain.vmf"
    write_vmf_file(document, vmf_path)

    loaded = vmf_service.load_scene(
        VmfSceneLoadRequest(
            vmf_path=vmf_path,
            use_disk_cache=False,
            load_sidecar=False,
            build_preview_package=False,
        )
    )
    _assert(
        loaded.backend.displacement_engine.patch_count == SMOKE_EXPORT.tiles_x * SMOKE_EXPORT.tiles_y,
        f"exported example VMF displacement count mismatch: {path.name}",
    )
    _assert(
        loaded.backend.base_data.stats.triangles > 0,
        f"exported example VMF produced zero BVH triangles: {path.name}",
    )
    _assert(
        loaded.analysis_report is not None,
        f"VMF scene analysis did not return a report: {path.name}",
    )
    _assert(path.read_bytes() == before, f"example changed during smoke analysis: {path.name}")
    return vmf_path


def _smoke_vmf_overlay_roundtrip(source_vmf: Path, temporary_root: Path, vmf_service: VmfSceneIoService) -> None:
    """Exercise the authoritative non-destructive VMF scene/overlay lifecycle offline."""

    orig_sha = hashlib.sha256(source_vmf.read_bytes()).hexdigest()
    loaded = vmf_service.load_scene(
        VmfSceneLoadRequest(
            vmf_path=source_vmf,
            use_disk_cache=False,
            load_sidecar=False,
            build_preview_package=False,
        )
    )
    backend = loaded.backend
    _assert(backend.displacement_engine.patch_count >= 2, "overlay smoke requires >= 2 displacement patches")
    _assert(backend.displacement_engine.seam_group_count > 0, "overlay smoke requires stitched displacement seams")

    bounds = backend.surface.bounds
    cx = 0.5 * (bounds.min_x + bounds.max_x)
    cy = 0.5 * (bounds.min_y + bounds.max_y)
    before_hit = backend.surface.sample_ground(cx, cy)
    _assert(before_hit is not None, "overlay smoke could not sample ground center")

    # 1) Non-destructive overlay edits: add entity, sculpt across seam, paint alpha, add clip block zone.
    added = backend.add_entity(
        "prop_static",
        (cx + 128.0, cy, before_hit.z + 32.0),
        angles=(0.0, 90.0, 0.0),
        model="models/canyonrocks/rockcliff_cluster03b.mdl",
        keyvalues=(("skin", "2"), ("solid", "6")),
        ground_snap=True,
    )
    _assert(added.origin_layer == "added", "overlay smoke failed to add prop_static entity")

    sculpted = backend.apply_displacement_stroke("raise", ((cx, cy),), radius_hu=512.0, strength=96.0)
    painted = backend.apply_displacement_stroke("alpha_raise", ((cx, cy),), radius_hu=512.0, strength=80.0)
    _assert(sculpted and painted, "overlay smoke displacement sculpt/alpha stroke did not apply")
    _assert(len(backend.overlay.displacement_deltas) >= 1, "overlay smoke produced no displacement deltas")

    after_hit = backend.surface.sample_ground(cx, cy)
    _assert(after_hit is not None and after_hit.z > before_hit.z + 10.0, "overlay sculpt did not raise center ground")

    block_vol = backend.add_block_volume_box(
        cx - 192.0,
        cy - 192.0,
        cx - 64.0,
        cy - 64.0,
        full_height=True,
        material=CLIP_MATERIAL_ALL,
    )
    _assert(block_vol.material == CLIP_MATERIAL_ALL, "overlay smoke block volume material mismatch")
    _assert(len(backend.overlay.block_volumes()) == 1, "overlay smoke did not record block volume")

    # 2) Sidecar JSON save/load/reconcile roundtrip.
    sidecar_target = temporary_root / "overlay_smoke" / f"{source_vmf.stem}.mapire.json"
    sidecar_target.parent.mkdir(parents=True, exist_ok=True)
    saved_sidecar = vmf_service.save_sidecar(
        VmfSidecarSaveRequest(
            overlay=backend.overlay,
            source_vmf_path=source_vmf,
            target_path=sidecar_target,
        )
    )
    reloaded_sidecar = vmf_service.load_sidecar(VmfSidecarLoadRequest(saved_sidecar.saved_path))
    _assert(
        reloaded_sidecar.overlay.to_dict() == backend.overlay.to_dict(),
        "overlay sidecar roundtrip drifted",
    )
    applied = vmf_service.apply_sidecar(backend, saved_sidecar.saved_path)
    _assert(applied.reconciliation.sha256_matches, "overlay sidecar SHA-256 reconciliation failed")
    _assert(not applied.reconciliation.conflicts, "overlay sidecar reconciliation reported unexpected conflicts")

    # 3) Hard non-destructive guard: exporting onto the original source VMF must fail.
    overwrite_blocked = False
    try:
        vmf_service.export_scene(
            VmfSceneExportRequest(
                source_vmf_path=source_vmf,
                overlay=reloaded_sidecar.overlay,
                output_vmf_path=source_vmf,
            )
        )
    except ValueError:
        overwrite_blocked = True
    _assert(overwrite_blocked, "non-destructive exporter failed to block overwriting source VMF")

    # 4) Deterministic double merge export + original immutability + structural lossless diff.
    out_a = sidecar_target.parent / f"{source_vmf.stem}_mapire_a.vmf"
    out_b = sidecar_target.parent / f"{source_vmf.stem}_mapire_b.vmf"
    res_a = vmf_service.export_scene(
        VmfSceneExportRequest(
            source_vmf_path=source_vmf,
            overlay=reloaded_sidecar.overlay,
            output_vmf_path=out_a,
        )
    )
    res_b = vmf_service.export_scene(
        VmfSceneExportRequest(
            source_vmf_path=source_vmf,
            overlay=reloaded_sidecar.overlay,
            output_vmf_path=out_b,
        )
    )
    _assert(out_a.read_bytes() == out_b.read_bytes(), "non-destructive VMF merge export is not deterministic")
    _assert(
        hashlib.sha256(source_vmf.read_bytes()).hexdigest() == orig_sha,
        "source VMF bytes changed during overlay export",
    )
    _assert(res_a.report.added_count == 1, "merged VMF did not write added entity")
    _assert(res_a.report.displacements_edited_count >= 1, "merged VMF did not write sculpted displacements")
    _assert(res_a.report.block_volumes_added_count == 1, "merged VMF did not write clip block volume")
    _assert(VISGROUP_MAPIRE_EDITS in res_a.report.visgroups_written, "missing Mapire_Edits visgroup")
    _assert(VISGROUP_MAPIRE_BLOCK_ZONES in res_a.report.visgroups_written, "missing Mapire_BlockZones visgroup")
    _assert(res_a.report.visgroups_written == res_b.report.visgroups_written, "visgroups differed across exports")

    diff = compare_vmf_structure(source_vmf, out_a)
    _assert(diff.is_lossless, f"non-destructive VMF overlay export failed structural diff: {diff}")

    # 5) Re-open merged VMF through VmfSceneIoService and verify edits persisted cleanly.
    reloaded = vmf_service.load_scene(
        VmfSceneLoadRequest(
            vmf_path=out_a,
            use_disk_cache=False,
            load_sidecar=False,
            build_preview_package=False,
        )
    )
    reloaded_hit = reloaded.backend.surface.sample_ground(cx, cy)
    _assert(
        reloaded_hit is not None and math.isclose(reloaded_hit.z, after_hit.z, abs_tol=0.5),
        "sculpted ground elevation did not persist across merged VMF reload",
    )
    _assert(
        any(vol.category == "clip" for vol in reloaded.backend.inspection_volumes()),
        "clip block volume missing after merged VMF reload",
    )
    _assert(
        any(obj.classname == "prop_static" for obj in reloaded.backend.objects.active_objects()),
        "added prop_static missing after merged VMF reload",
    )


def _smoke_starter_structures_and_rush(root: Path) -> None:
    """Exercise Empires starter export with 3D skybox, Hard Source rules, StructurePrefab, Auto-VIS & Rush-Timing."""

    canyon_example = root / "examples" / "canyon_paths.project.json"
    state = load_project(canyon_example)
    terrain = generate_terrain(state, sampling=GridSampling(grid_width=65, grid_height=65))
    bridge = StructurePrefab(
        structure_id="smoke_bridge",
        kind=StructureKind.BRIDGE,
        x=0.0,
        y=0.0,
        yaw_degrees=0.0,
        length_hu=1024.0,
        width_hu=384.0,
        height_hu=256.0,
    )
    with_struct = replace(state, terrain_result=terrain, structures=(*state.structures, bridge))
    starter_profile = replace(
        DEFAULT_EMPIRES_STARTER_PROFILE,
        enable_vis_optimization=True,
        enable_3d_skybox=True,
    )
    starter_result = build_empires_starter_document(with_struct, terrain, starter_profile)
    doc = starter_result.require_document()
    _assert(len(doc.entities) > 0, "starter export with structure & Auto-VIS produced no entities")

    # Verify Hard Source Engine Rules #1 (undivided sky_camera fog) & #2 (master fog + safe farz >= 49152).
    fog = dict(next(e for e in doc.entities if e.classname == "env_fog_controller").properties)
    cam = dict(next(e for e in doc.entities if e.classname == "sky_camera").properties)
    min_farz = compute_safe_farz_hu(with_struct.map_width_hu, with_struct.map_height_hu, 4096.0)
    _assert(fog.get("fogenable") == "1" and fog.get("spawnflags") == "1", "env_fog_controller missing master/enable")
    _assert(fog.get("farz") != "-1" and int(fog["farz"]) >= max(DEFAULT_SAFE_FARZ_HU, min_farz), "unsafe fog farz")
    _assert(cam.get("scale") == "16" and cam.get("fogenable") == "1", "sky_camera missing scale=16 or fogenable=1")
    _assert(cam.get("fogstart") == fog.get("fogstart") and cam.get("fogend") == fog.get("fogend"), "sky_camera fog mismatch")

    # Verify Hard Source Engine Rule #4 (no banned props & foliage VRAD flags).
    foliage_models = {
        entry.model.lower()
        for table in ECOLOGY_PROP_MODELS.values()
        for kind_id, entries in table.items()
        if kind_id in FOLIAGE_KINDS
        for entry in entries
    } | {
        entry.model.lower()
        for entries in ECOLOGY_TREE_CLUSTER_MODELS.values()
        for entry in entries
    }
    for ent in doc.entities:
        if ent.classname != "prop_static":
            continue
        props = dict(ent.properties)
        model = props.get("model", "")
        skin = int(props.get("skin", "0"))
        _assert(not is_banned_prop_model(model, skin=skin), f"banned prop exported: {model} skin={skin}")
        if model.lower() in foliage_models:
            _assert(props.get("disableselfshadowing") == "1", f"foliage missing disableselfshadowing=1: {model}")
            _assert(props.get("ignorenormals") == "1", f"foliage missing ignorenormals=1: {model}")

    rush = analyze_rush_timing(with_struct, terrain=terrain)
    _assert(rush is not None and len(rush.targets) > 0, "rush-timing analysis returned no targets")


def _run_controlled_compile(temporary_root: Path) -> None:
    game_path = temporary_root / "game"
    game_path.mkdir()
    (game_path / "gameinfo.txt").write_text("gameinfo\n", encoding="utf-8", newline="\n")
    compiler_path = temporary_root / "controlled_vbsp.py"
    _controlled_compiler(compiler_path)
    vmf_path = next(temporary_root.glob("*/terrain.vmf"))
    result = VBSPCompileService().compile(
        VBSPCompileRequest(
            input_vmf_path=vmf_path,
            compiler_executable=compiler_path,
            game_path=game_path,
            launcher=(sys.executable,),
            working_directory=vmf_path.parent,
            timeout_seconds=10.0,
        )
    )
    _assert(result.success, "controlled compiler service did not complete successfully")
    _assert(result.output_bsp_path is not None and result.output_bsp_path.is_file(), "controlled BSP is missing")


def _smoke_release_packaging_consistency(root: Path) -> str:
    """Verify synchronized version metadata and Windows/PyInstaller packaging files."""

    info = load_release_info(root)
    version = info.release_identifier
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    py_version = str(pyproject.get("project", {}).get("version", "")).strip()
    _assert(
        py_version == version,
        f"pyproject.toml version {py_version!r} does not match config/release.json {version!r}",
    )

    iss_path = root / "packaging" / "windows" / "mapire.iss"
    _assert(iss_path.is_file(), f"missing Inno Setup script: {iss_path}")
    iss_text = iss_path.read_text(encoding="utf-8")
    iss_match = re.search(r'#define\s+MyAppVersion\s+"([^"]+)"', iss_text)
    _assert(iss_match is not None, "packaging/windows/mapire.iss missing MyAppVersion macro")
    assert iss_match is not None
    _assert(
        iss_match.group(1) == version,
        f"mapire.iss MyAppVersion {iss_match.group(1)!r} does not match config/release.json {version!r}",
    )

    for rel in (
        "mapire.spec",
        "build_exe.py",
        "build_appimage.py",
        "packaging/mapire_entry.py",
        "packaging/windows/mapire.ico",
        "packaging/linux/mapire.desktop",
        "packaging/linux/AppRun",
        "config/requirements.txt",
        "terrain.ps1",
        "mapire.bat",
    ):
        _assert((root / rel).is_file(), f"missing required packaging/launcher file: {rel}")

    return info.display_name


def run_release_smoke(root: Path = PROJECT_ROOT, *, require_native: bool = False) -> int:
    """Run the complete offline release workflow in a temporary directory."""

    report = collect_report()
    _assert(report["healthy"] is True, "selected V2 interpreter is not healthy")
    import core, source, ui  # noqa: F401

    enforce_native = bool(require_native or is_native_env_required())
    if enforce_native:
        require_native_backend()
    native_diag = native_backend_diagnostics()

    display_name = _smoke_release_packaging_consistency(root)
    example_paths = _example_paths(root)
    vmf_service = VmfSceneIoService()
    root_resolved = root.resolve()
    with tempfile.TemporaryDirectory(prefix="terrain-generator-v2-release-smoke-") as temporary_name:
        temporary_root = Path(temporary_name).resolve()
        _assert(
            temporary_root != root_resolved and root_resolved not in temporary_root.parents,
            "release smoke temporary directory must be outside the repository",
        )
        exported_vmfs = [_smoke_example(path, temporary_root, vmf_service) for path in example_paths]
        _smoke_vmf_overlay_roundtrip(exported_vmfs[0], temporary_root, vmf_service)
        _smoke_starter_structures_and_rush(root)
        _run_controlled_compile(temporary_root)

    if native_diag["active_backend"] == "native":
        print(
            f"Native backend: PASS (mapire_native v{native_diag['version']}, "
            f"abi v{native_diag['abi_version']})"
        )
    else:
        print(f"Native backend: python fallback (status={native_diag['status']})")
    print(f"Release & packaging consistency: PASS ({display_name})")
    print(f"V2 release smoke: PASS ({len(example_paths)} examples)")
    print("Non-destructive VMF overlay: PASS (load -> sidecar -> deterministic merge -> structural diff)")
    print("Offline: yes; network: not used")
    print("Real Wine/VBSP: optional and not required (use tools/vbsp_smoke.py separately)")
    print("Repository examples: unchanged")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the bounded offline V2 release smoke")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="repository root (default: current checkout)")
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="fail hard unless the compiled mapire_native Rust extension is loaded and passes self-test",
    )
    args = parser.parse_args(argv)
    try:
        return run_release_smoke(args.root, require_native=bool(args.require_native))
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"V2 release smoke: FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
