#!/usr/bin/env python3
"""Opt-in real VBSP smoke matrix for the Phase-7 terrain writer.

The script deliberately requires every machine-specific path as an argument.
It writes each VMF, compiler capture, and resulting BSP only below the caller's
fresh build directory, never into the configured Empires installation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import shlex
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import Base, Faction, HeightField, ProjectState, TerrainSettings, TerrainStyle
from source import SourceExportSettings, build_vmf_document, write_vmf_file
from source.compiler import CompileResult, VBSPCompileRequest, VBSPCompileService
from source.smoke import add_smoke_enclosure


TEST_MATERIAL = "dev/dev_measuregeneric01"


@dataclass(frozen=True)
class SmokeFixture:
    """One deterministic writer input in the required small-to-large order."""

    name: str
    power: int
    tiles_x: int
    tiles_y: int
    heightfield: HeightField

    @property
    def has_negative_distances(self) -> bool:
        return bool(np.any(self.heightfield.values < 0.0))


def _flat_field(width_hu: float, height_hu: float) -> HeightField:
    return HeightField(np.zeros((2, 2), dtype=np.float64), width_hu, height_hu)


def _asymmetric_ramp_field(width_hu: float, height_hu: float) -> HeightField:
    xs = np.linspace(-width_hu / 2.0, width_hu / 2.0, 7)
    ys = np.linspace(-height_hu / 2.0, height_hu / 2.0, 5)
    values = np.array([[0.11 * x + 0.07 * y + 3.25 for x in xs] for y in ys], dtype=np.float64)
    return HeightField(values, width_hu, height_hu)


def smoke_fixtures() -> tuple[SmokeFixture, ...]:
    """Return the mandated fixed progression; do not reorder failures away."""

    return (
        SmokeFixture("smoke_a_single_flat_power2", 2, 1, 1, _flat_field(512.0, 512.0)),
        SmokeFixture("smoke_b_adjacent_flat_power2", 2, 2, 2, _flat_field(512.0, 512.0)),
        SmokeFixture("smoke_c_asymmetric_ramp_power2", 2, 2, 2, _asymmetric_ramp_field(640.0, 384.0)),
        SmokeFixture("smoke_d_negative_xy_power2", 2, 3, 2, _flat_field(768.0, 384.0)),
        SmokeFixture("smoke_e_single_flat_power3", 3, 1, 1, _flat_field(512.0, 512.0)),
        SmokeFixture("smoke_f_single_flat_power4", 4, 1, 1, _flat_field(512.0, 512.0)),
    )


def _state_for(fixture: SmokeFixture) -> ProjectState:
    width_hu = fixture.heightfield.world_width_hu
    height_hu = fixture.heightfield.world_height_hu
    return ProjectState(
        map_name=fixture.name,
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        seed=0,
        be_base=Base(Faction.BE, -width_hu / 4.0, -height_hu / 4.0),
        nf_base=Base(Faction.NF, width_hu / 4.0, height_hu / 4.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def _settings_for(fixture: SmokeFixture) -> SourceExportSettings:
    return SourceExportSettings(
        power=fixture.power,
        tiles_x=fixture.tiles_x,
        tiles_y=fixture.tiles_y,
        base_brush_depth_hu=128.0,
        material=TEST_MATERIAL,
    )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _write_compile_log(path: Path, result: CompileResult) -> None:
    """Write the full captured process record beside its controlled fixture."""

    diagnostic_lines = [f"{item.severity.value}:{item.code}: {item.message}" for item in result.diagnostics]
    content = "\n".join(
        (
            f"success: {result.success}",
            f"stage: {result.stage.value}",
            f"return_code: {result.return_code}",
            f"duration_seconds: {result.duration_seconds:.6f}",
            f"command: {shlex.join(result.command)}",
            f"output_bsp_path: {result.output_bsp_path or ''}",
            "diagnostics:",
            *(diagnostic_lines or ("none",)),
            "stdout:",
            result.stdout,
            "stderr:",
            result.stderr,
            "",
        )
    )
    path.write_text(content, encoding="utf-8", newline="\n")


def run_smoke_matrix(
    *,
    compiler_executable: Path,
    game_path: Path,
    launcher: Sequence[str],
    build_directory: Path,
    timeout_seconds: float | None,
) -> int:
    """Generate and compile fixtures in order, stopping at the first failure."""

    installation_root = game_path.resolve().parent
    if _is_within(build_directory, installation_root):
        print("REFUSED: --build-dir must be outside the Empires installation", file=sys.stderr)
        return 2
    if build_directory.exists() and not build_directory.is_dir():
        print("REFUSED: --build-dir exists but is not a directory", file=sys.stderr)
        return 2
    build_directory.mkdir(parents=True, exist_ok=True)

    service = VBSPCompileService()
    for fixture in smoke_fixtures():
        fixture_directory = build_directory / fixture.name
        if fixture_directory.exists():
            print(f"REFUSED: fixture directory already exists: {fixture.name}", file=sys.stderr)
            return 2
        fixture_directory.mkdir()
        vmf_path = fixture_directory / f"{fixture.name}.vmf"
        document = add_smoke_enclosure(
            build_vmf_document(_state_for(fixture), fixture.heightfield, _settings_for(fixture)),
            fixture.heightfield,
        )
        write_vmf_file(document, vmf_path)
        result = service.compile(
            VBSPCompileRequest(
                input_vmf_path=vmf_path,
                compiler_executable=compiler_executable,
                game_path=game_path,
                launcher=tuple(launcher),
                timeout_seconds=timeout_seconds,
                working_directory=fixture_directory,
            )
        )
        _write_compile_log(fixture_directory / "vbsp.log", result)
        bsp_status = "yes" if result.output_bsp_path is not None else "no"
        negative_status = "; negative distances" if fixture.has_negative_distances else ""
        print(f"{fixture.name}: {'PASS' if result.success else 'FAIL'}; BSP: {bsp_status}{negative_status}")
        if not result.success:
            for diagnostic in result.diagnostics:
                print(f"  {diagnostic.severity.value}:{diagnostic.code}: {diagnostic.message}")
            print(f"Stopped after {fixture.name}; inspect its controlled vbsp.log for full compiler output.")
            return 1
    return 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run opt-in Phase-8 VBSP terrain smoke fixtures")
    parser.add_argument("--compiler", required=True, type=Path, help="explicit VBSP executable path")
    parser.add_argument("--game", required=True, type=Path, help="explicit directory that contains gameinfo.txt")
    parser.add_argument(
        "--launcher",
        action="append",
        default=[],
        metavar="ARG",
        help="prepend one launcher argument; repeat for each argument, for example --launcher wine",
    )
    parser.add_argument("--build-dir", required=True, type=Path, help="fresh controlled output directory outside Empires")
    parser.add_argument("--timeout-seconds", type=float, default=300.0, help="per-fixture timeout; omit no value only when using API")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    return run_smoke_matrix(
        compiler_executable=args.compiler,
        game_path=args.game,
        launcher=args.launcher,
        build_directory=args.build_dir,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
