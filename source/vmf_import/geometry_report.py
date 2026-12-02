"""Headless command for reporting imported VMF geometry findings."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence, TextIO

from core.imported_map import (
    ImportedSolidGeometryAnalysisConfig,
    build_imported_map_geometry_findings,
    render_imported_map_geometry_findings_text,
)

from .map_analysis import analyze_imported_map_geometry
from .reader import read_imported_map_file


class _CommandArgumentError(ValueError):
    """An argparse error that can be rendered as one concise command error."""


class _GeometryReportArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _CommandArgumentError(message)


_EPSILON_OPTIONS = frozenset(
    {
        "--determinant-epsilon",
        "--classification-epsilon",
        "--position-epsilon",
        "--polygon-epsilon",
        "--volume-epsilon",
    }
)


def _finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"{value} is not a floating-point value"
        ) from error
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError(
            f"{value} must be a finite floating-point value"
        )
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = _GeometryReportArgumentParser(
        description=(
            "Analyze one VMF's imported brush geometry and print its findings. "
            "No canonical tolerance defaults exist; all five geometry "
            "tolerances are required finite floats."
        )
    )
    parser.add_argument("vmf_path", type=Path, help="path to exactly one VMF file")
    for option, destination, description in (
        (
            "--determinant-epsilon",
            "determinant_epsilon",
            "required finite determinant tolerance; negative values reach stage validation",
        ),
        (
            "--classification-epsilon",
            "classification_epsilon",
            "required finite plane-classification tolerance; negative values reach stage validation",
        ),
        (
            "--position-epsilon",
            "position_epsilon",
            "required finite candidate-position tolerance; negative values reach stage validation",
        ),
        (
            "--polygon-epsilon",
            "polygon_epsilon",
            "required finite polygon tolerance; negative values reach stage validation",
        ),
        (
            "--volume-epsilon",
            "volume_epsilon",
            "required finite volume tolerance; negative values reach stage validation",
        ),
    ):
        parser.add_argument(
            option,
            dest=destination,
            required=True,
            type=_finite_float,
            metavar="EPSILON",
            help=description,
        )
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    tokens = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    pending_epsilon_option = False
    for token in tokens:
        if (
            pending_epsilon_option
            and token.startswith("-")
            and not token.startswith("--")
        ):
            normalized[-1] = f"{normalized[-1]}={token}"
            pending_epsilon_option = False
            continue
        normalized.append(token)
        pending_epsilon_option = token in _EPSILON_OPTIONS
    return _build_parser().parse_args(normalized)


def _error_message(error: BaseException) -> str:
    message = str(error).strip()
    return message or error.__class__.__name__


def _fail(stderr: TextIO, message: str) -> int:
    stderr.write(f"Geometry report failed: {message}\n")
    return 2


def run_geometry_report_command(
    vmf_path: Path,
    *,
    config: ImportedSolidGeometryAnalysisConfig,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Run one read-only VMF findings report with explicit output streams."""

    try:
        if not vmf_path.exists():
            return _fail(stderr, f"input file does not exist: {vmf_path}")
        if not vmf_path.is_file():
            return _fail(stderr, f"input path is not a regular file: {vmf_path}")
    except OSError as error:
        return _fail(stderr, f"unable to inspect input file: {_error_message(error)}")

    try:
        import_result = read_imported_map_file(vmf_path)
    except (OSError, UnicodeError) as error:
        return _fail(stderr, f"unable to read VMF: {_error_message(error)}")
    except Exception as error:
        return _fail(stderr, f"unable to load VMF: {_error_message(error)}")

    imported_scene = import_result.scene
    if imported_scene is None:
        if import_result.diagnostics:
            detail = import_result.diagnostics[0].message
        else:
            detail = "the importer did not produce an ImportedMapScene"
        return _fail(stderr, f"unable to import VMF: {detail}")

    try:
        map_analysis = analyze_imported_map_geometry(
            imported_scene,
            config=config,
        )
        findings = build_imported_map_geometry_findings(map_analysis)
        report = render_imported_map_geometry_findings_text(findings)
    except ValueError as error:
        return _fail(
            stderr,
            f"imported analysis data is inconsistent: {_error_message(error)}",
        )
    except Exception as error:
        return _fail(stderr, f"unable to analyze VMF: {_error_message(error)}")

    stdout.write(report)
    if not report.endswith("\n"):
        stdout.write("\n")
    return 1 if findings.error_count > 0 else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command arguments and return the stable report exit code."""

    try:
        args = _parse_args(argv)
    except _CommandArgumentError as error:
        return _fail(sys.stderr, str(error))
    except SystemExit as error:
        return int(error.code) if isinstance(error.code, int) else 2

    config = ImportedSolidGeometryAnalysisConfig(
        determinant_epsilon=args.determinant_epsilon,
        classification_epsilon=args.classification_epsilon,
        position_epsilon=args.position_epsilon,
        polygon_epsilon=args.polygon_epsilon,
        volume_epsilon=args.volume_epsilon,
    )
    return run_geometry_report_command(
        args.vmf_path,
        config=config,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "main",
    "run_geometry_report_command",
]
