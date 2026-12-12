"""Prepare a deterministic V2 tester archive outside the repository."""

from __future__ import annotations

import argparse
import gzip
import io
import os
from pathlib import Path
import stat
import tarfile
import tempfile
from typing import Sequence

from core.atomic_io import atomic_replace, safe_unlink
from core.release_info import load_release_info
from .release_manifest import build_manifest, manifest_json, parse_checks


ROOT_FILES: tuple[str, ...] = (
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "requirements.txt",
    "terrain.sh",
    "terrain.ps1",
    "mapire.bat",
    "build_exe.py",
    "build_appimage.py",
    "mapire.spec",
)
ROOT_DIRECTORIES: tuple[str, ...] = (
    "config",
    "core",
    "examples",
    "icons",
    "packaging",
    "source",
    "tools",
    "ui",
    "wiki",
)
EXCLUDED_NAMES = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    "ENV",
    "output",
    "build",
    "dist",
    "AGENTS_old.md",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".bsp", ".vmf", ".png", ".raw"}


def _included_files(root: Path) -> tuple[Path, ...]:
    candidates: list[Path] = [root / relative for relative in ROOT_FILES]
    for directory in ROOT_DIRECTORIES:
        base = root / directory
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative_parts = path.relative_to(root).parts
            if any(part in EXCLUDED_NAMES for part in relative_parts):
                continue
            if path.suffix.casefold() in EXCLUDED_SUFFIXES:
                continue
            if path.name == "config.json" or path.name == "manifest.json":
                continue
            candidates.append(path)
    missing = tuple(path.relative_to(root).as_posix() for path in candidates if not path.is_file())
    if missing:
        raise ValueError(f"release archive is missing required files: {', '.join(missing)}")
    unique = {path.resolve(): path for path in candidates}
    return tuple(sorted(unique.values(), key=lambda path: path.relative_to(root).as_posix()))


def _archive_member_name(prefix: str, relative: str) -> str:
    return f"{prefix}/{relative}"


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes, mode: int = 0o644) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    archive.addfile(info, io.BytesIO(data))


def prepare_archive(
    root: Path,
    output: Path,
    *,
    checks: Sequence[str] = (),
    overwrite: bool = False,
) -> Path:
    """Create one reproducible gzip tar archive outside ``root``."""

    root = Path(root).resolve()
    output = Path(output).resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError("release archive output must be outside the repository")
    if output.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite existing archive: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"archive output directory does not exist: {output.parent}")

    info = load_release_info(root)
    prefix = f"terrain-generator-v2-{info.release_identifier}"
    files = _included_files(root)
    manifest = build_manifest(root, checks=parse_checks(checks))
    temporary_path: str | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        temporary_path = temporary_name
        with os.fdopen(descriptor, "wb") as raw_stream:
            with gzip.GzipFile(fileobj=raw_stream, mode="wb", filename="", mtime=0) as gzip_stream:
                with tarfile.open(fileobj=gzip_stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
                    for path in files:
                        relative = path.relative_to(root).as_posix()
                        mode = stat.S_IMODE(path.stat().st_mode) or 0o644
                        _add_bytes(
                            archive,
                            _archive_member_name(prefix, relative),
                            path.read_bytes(),
                            mode,
                        )
                    _add_bytes(
                        archive,
                        _archive_member_name(prefix, "release/manifest.json"),
                        manifest_json(manifest).encode("utf-8"),
                    )
            raw_stream.flush()
            os.fsync(raw_stream.fileno())
        atomic_replace(temporary_path, output)
        temporary_path = None
    except OSError as error:
        raise ValueError(f"could not create release archive: {error}") from error
    finally:
        if temporary_path is not None:
            safe_unlink(temporary_path, ignore_errors=True)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a deterministic V2 tester archive")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="archive path outside the repository")
    parser.add_argument("--overwrite", action="store_true", help="replace the explicit output path")
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        metavar="NAME=RESULT",
        help="record one release check result in the bundled manifest",
    )
    args = parser.parse_args(argv)
    try:
        output = prepare_archive(
            args.repo_root,
            args.output,
            checks=args.check,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError) as error:
        print(f"release archive failed: {error}")
        return 1
    print(f"Release archive created: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
