"""Bounded offline smoke workflow for the V2 limited-tester release."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import stat
import sys
import tempfile
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402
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
from core.imported_map import (  # noqa: E402
    IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
    build_imported_map_geometry_findings,
)
from source import (  # noqa: E402
    DEFAULT_EMPIRES_STARTER_PROFILE,
    SourceExportSettings,
    build_empires_starter_document,
    build_vmf_document,
    write_vmf_file,
)
from source.compiler import VBSPCompileRequest, VBSPCompileService  # noqa: E402
from source.vmf_import import (  # noqa: E402
    ImportedSolidGeometryAnalysisConfig,
    analyze_imported_map_geometry,
    read_imported_map_file,
)
from tools.v2_environment import collect_report  # noqa: E402


SMOKE_GRID = GridSampling(grid_width=9, grid_height=7)
SMOKE_CONFIG = ImportedSolidGeometryAnalysisConfig(
    determinant_epsilon=0.0,
    classification_epsilon=1.0e-9,
    position_epsilon=1.0e-9,
    polygon_epsilon=1.0e-9,
    volume_epsilon=1.0e-9,
)
SMOKE_EXPORT = SourceExportSettings(
    power=2,
    tiles_x=1,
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


def _smoke_example(path: Path, temporary_root: Path) -> None:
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

    imported = read_imported_map_file(vmf_path)
    _assert(imported.scene is not None, f"exported example VMF did not re-import: {path.name}")
    imported_analysis = analyze_imported_map_geometry(imported.scene, config=SMOKE_CONFIG)
    findings = build_imported_map_geometry_findings(imported_analysis)
    _assert(findings.error_count == 0, f"unexpected imported geometry error: {path.name}")
    warning_codes = {finding.code for finding in findings.map_findings}
    _assert(
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED in warning_codes,
        f"expected displacement warning missing: {path.name}",
    )
    _assert(path.read_bytes() == before, f"example changed during smoke analysis: {path.name}")


def _smoke_starter_structures_and_rush(root: Path) -> None:
    """Exercise Empires starter export with a StructurePrefab + Auto-VIS + Rush-Timing analysis."""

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
        enable_3d_skybox=False,
    )
    starter_result = build_empires_starter_document(with_struct, terrain, starter_profile)
    doc = starter_result.require_document()
    _assert(len(doc.entities) > 0, "starter export with structure & Auto-VIS produced no entities")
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


def run_release_smoke(root: Path = PROJECT_ROOT) -> int:
    """Run the complete offline release workflow in a temporary directory."""

    report = collect_report()
    _assert(report["healthy"] is True, "selected V2 interpreter is not healthy")
    import core, source, ui  # noqa: F401

    example_paths = _example_paths(root)
    root_resolved = root.resolve()
    with tempfile.TemporaryDirectory(prefix="terrain-generator-v2-release-smoke-") as temporary_name:
        temporary_root = Path(temporary_name).resolve()
        _assert(
            temporary_root != root_resolved and root_resolved not in temporary_root.parents,
            "release smoke temporary directory must be outside the repository",
        )
        for path in example_paths:
            _smoke_example(path, temporary_root)
        _smoke_starter_structures_and_rush(root)
        _run_controlled_compile(temporary_root)

    print(f"V2 release smoke: PASS ({len(example_paths)} examples)")
    print("Offline: yes; network: not used")
    print("Real Wine/VBSP: optional and not required (use tools/vbsp_smoke.py separately)")
    print("Repository examples: unchanged")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the bounded offline V2 release smoke")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="repository root (default: current checkout)")
    args = parser.parse_args(argv)
    try:
        return run_release_smoke(args.root)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"V2 release smoke: FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
