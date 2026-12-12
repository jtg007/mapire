"""Build a deterministic machine-readable V2 release manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Mapping, Sequence, TextIO

from core.atomic_io import atomic_replace, safe_unlink
from core.release_info import load_release_info, source_commit


CHECK_NAMES: tuple[str, ...] = (
    "standard_suite",
    "offscreen_suite",
    "core_boundary",
    "real_vbsp_matrix",
    "public_gui_real_compile",
)
RELEASE_MATERIALS: tuple[str, ...] = (
    "README.md",
    "wiki/Home.md",
    "wiki/Getting-Started.md",
    "wiki/Known-Limitations.md",
    "wiki/Changelog.md",
)


def _check_record(value: str | None = None) -> dict[str, str | None]:
    if value is None:
        return {"status": "not_run", "result": None}
    return {"status": "recorded", "result": value}


def parse_checks(values: Sequence[str] = ()) -> dict[str, dict[str, str | None]]:
    """Parse repeatable ``name=result`` release-check annotations."""

    records = {name: _check_record() for name in CHECK_NAMES}
    for value in values:
        if "=" not in value:
            raise ValueError("release check must use NAME=RESULT")
        name, result = value.split("=", 1)
        if name not in records:
            raise ValueError(f"unknown release check: {name}")
        if not result.strip():
            raise ValueError(f"release check result is empty: {name}")
        records[name] = _check_record(result)
    return records


def _example_paths(root: Path) -> tuple[str, ...]:
    example_root = root / "examples" / "v2"
    return tuple(
        path.relative_to(root).as_posix()
        for path in sorted(example_root.glob("*.tgv2.json"))
    )


def build_manifest(
    root: Path,
    *,
    checks: Mapping[str, Mapping[str, str | None]] | None = None,
) -> dict[str, object]:
    """Build a manifest without timestamps or machine-specific paths."""

    root = Path(root).resolve()
    info = load_release_info(root)
    check_values = parse_checks() if checks is None else {
        name: dict(value) for name, value in checks.items()
    }
    missing_checks = set(CHECK_NAMES) - set(check_values)
    if missing_checks:
        raise ValueError(f"release manifest is missing checks: {', '.join(sorted(missing_checks))}")
    return {
        "format": "terrain-generator-v2-release-manifest",
        "manifest_version": 1,
        "product_name": info.product_name,
        "release_identifier": info.release_identifier,
        "release_status": info.release_status,
        "source_commit": source_commit(root),
        "python_compatibility": info.python_compatibility,
        "runtime_requirements": info.runtime_requirements,
        "known_limitations": info.known_limitations,
        "release_materials": list(RELEASE_MATERIALS),
        "examples": list(_example_paths(root)),
        "checks": check_values,
        "archive_policy": {
            "deterministic": True,
            "excluded": [
                ".git",
                "venv",
                ".venv",
                "__pycache__",
                ".pytest_cache",
                "output",
                "*.pyc",
                "*.bsp",
                "local maps and compiler paths",
                "AGENTS_old.md",
            ],
            "manifest_path_in_archive": "release/manifest.json",
        },
    }


def manifest_json(manifest: Mapping[str, object]) -> str:
    return json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def write_manifest(manifest: Mapping[str, object], path: Path) -> Path:
    """Write a manifest atomically to an explicit output path."""

    target = Path(path)
    if not target.parent.is_dir():
        raise ValueError(f"manifest output directory does not exist: {target.parent}")
    temporary_path: str | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        temporary_path = temporary_name
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(manifest_json(manifest))
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temporary_path, target)
        temporary_path = None
    except OSError as error:
        raise ValueError(f"could not write release manifest: {error}") from error
    finally:
        if temporary_path is not None:
            safe_unlink(temporary_path, ignore_errors=True)
    return target


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a V2 release manifest")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="write JSON to this path instead of stdout")
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        metavar="NAME=RESULT",
        help="record one release check result; may be repeated",
    )
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(args.repo_root, checks=parse_checks(args.check))
        if args.output is None:
            (stdout or sys.stdout).write(manifest_json(manifest))
        else:
            write_manifest(manifest, args.output)
    except (OSError, ValueError) as error:
        print(f"release manifest failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
