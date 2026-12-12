#!/usr/bin/env python3
"""Build script for Mapire standalone desktop distributions (PyInstaller).

Usage:
    python build_exe.py                  # Recommended onedir build -> dist/Mapire/
    python build_exe.py --zip            # Build onedir + portable ZIP archive
    python build_exe.py --onefile        # Single-file executable build
    python build_exe.py --debug          # Enable console window for diagnostics
    python build_exe.py --skip-smoke     # Skip post-build headless smoke check
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent
SPEC_FILE = PROJECT_ROOT / "mapire.spec"
ICON_FILE = PROJECT_ROOT / "packaging" / "windows" / "mapire.ico"
STAGING_DIR = PROJECT_ROOT / "build" / "packaging"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.release_info import ReleaseInfo, load_release_info  # noqa: E402
from tools.release_manifest import build_manifest, manifest_json  # noqa: E402


def _parse_version_tuple(version_str: str) -> tuple[int, int, int, int]:
    nums = [int(part) for part in re.findall(r"\d+", version_str)]
    while len(nums) < 4:
        nums.append(0)
    return (nums[0], nums[1], nums[2], nums[3])


def _write_windows_version_file(info: ReleaseInfo, target: Path) -> Path:
    """Generate a PyInstaller Windows VSVersionInfo resource file."""

    vtuple = _parse_version_tuple(info.release_identifier)
    vstr = f"{vtuple[0]}.{vtuple[1]}.{vtuple[2]}.{vtuple[3]}"
    content = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={vtuple},
    prodvers={vtuple},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
            StringStruct('CompanyName', '{info.product_name} Contributors'),
            StringStruct('FileDescription', '{info.product_name} - Empires Source Engine Map Generator & VMF Editor'),
            StringStruct('FileVersion', '{vstr}'),
            StringStruct('InternalName', '{info.product_name}'),
            StringStruct('LegalCopyright', 'MIT License'),
            StringStruct('OriginalFilename', '{info.product_name}.exe'),
            StringStruct('ProductName', '{info.product_name}'),
            StringStruct('ProductVersion', '{info.release_identifier}'),
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return target


def _write_staging_manifest(target: Path) -> Path:
    """Write a build-time ``manifest.json`` so frozen binaries know their source commit."""

    manifest = build_manifest(PROJECT_ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest_json(manifest), encoding="utf-8", newline="\n")
    return target


def _ensure_windows_icon() -> None:
    if ICON_FILE.is_file():
        return
    print("Windows .ico not found — generating from ui/branding.py...")
    from tools.generate_windows_icon import generate_windows_icon

    generate_windows_icon(ICON_FILE)


def _ensure_pyinstaller() -> bool:
    try:
        import PyInstaller

        print(f"PyInstaller found: {PyInstaller.__version__}")
        return True
    except ImportError:
        print("PyInstaller is not installed. Install it with: pip install pyinstaller", file=sys.stderr)
        return False


def _built_executable_path(mode: str) -> Path:
    exe_name = "Mapire.exe" if sys.platform == "win32" else "Mapire"
    dist_dir = PROJECT_ROOT / "dist"
    if mode == "onefile":
        return dist_dir / exe_name
    return dist_dir / "Mapire" / exe_name


def _has_bundled_native_extension(bundle_dir: Path) -> bool:
    """Return True if a PyInstaller onedir bundle contains the compiled mapire_native binary."""

    if not bundle_dir.is_dir():
        return False
    for pattern in ("mapire_native*.pyd", "mapire_native*.so"):
        if any(path.is_file() for path in bundle_dir.rglob(pattern)):
            return True
    return False


def _run_built_smoke_check(executable: Path) -> bool:
    print(f"Running headless smoke check on built executable: {executable}")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    if os.environ.get("MAPIRE_ALLOW_PYTHON_ONLY_BUILD", "0").strip() != "1":
        env["MAPIRE_REQUIRE_NATIVE"] = "1"
    result = subprocess.run(
        [str(executable), "--smoke-check"],
        cwd=executable.parent,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    if result.returncode != 0:
        print(f"Smoke check failed with exit code {result.returncode}", file=sys.stderr)
        return False
    return True


def _create_portable_zip(info: ReleaseInfo, mode: str) -> Path:
    platform_tag = "Windows-x64" if sys.platform == "win32" else sys.platform
    dist_dir = PROJECT_ROOT / "dist"
    zip_name = f"{info.product_name}-{info.release_identifier}-{platform_tag}-Portable.zip"
    zip_path = dist_dir / zip_name

    if mode == "onefile":
        exe = _built_executable_path("onefile")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            archive.write(exe, arcname=f"Mapire/{exe.name}")
    else:
        source_dir = dist_dir / "Mapire"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for item in sorted(source_dir.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(dist_dir)
                    archive.write(item, arcname=rel.as_posix())

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Created portable archive: {zip_path} ({size_mb:.1f} MB)")
    print(f"SHA256: {sha256}")
    return zip_path


def build(
    *,
    mode: str = "onedir",
    debug: bool = False,
    run_smoke: bool = True,
    make_zip: bool = False,
) -> bool:
    info = load_release_info(PROJECT_ROOT)
    print(f"Building {info.display_name} ({mode} mode, platform={sys.platform})...")

    if not _ensure_pyinstaller():
        return False

    if sys.platform == "win32":
        _ensure_windows_icon()

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = _write_staging_manifest(STAGING_DIR / "manifest.json")
    version_path = _write_windows_version_file(info, STAGING_DIR / "version_info.txt")

    env = os.environ.copy()
    env["MAPIRE_BUILD_MODE"] = mode
    env["MAPIRE_BUILD_DEBUG"] = "1" if debug else "0"
    env["MAPIRE_MANIFEST_FILE"] = str(manifest_path)
    env["MAPIRE_VERSION_FILE"] = str(version_path)

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(SPEC_FILE)]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=False)
    if result.returncode != 0:
        print("PyInstaller build failed!", file=sys.stderr)
        return False

    exe_path = _built_executable_path(mode)
    if not exe_path.is_file():
        print(f"Expected executable was not produced: {exe_path}", file=sys.stderr)
        return False

    if mode == "onedir":
        total_bytes = sum(p.stat().st_size for p in exe_path.parent.rglob("*") if p.is_file())
        print(f"Build output: {exe_path.parent} ({total_bytes / (1024 * 1024):.1f} MB uncompressed)")
        if (
            os.environ.get("MAPIRE_ALLOW_PYTHON_ONLY_BUILD", "0").strip() != "1"
            and not _has_bundled_native_extension(exe_path.parent)
        ):
            print(
                f"Packaged bundle is missing compiled mapire_native binary under {exe_path.parent}",
                file=sys.stderr,
            )
            return False
    else:
        print(f"Build output: {exe_path} ({exe_path.stat().st_size / (1024 * 1024):.1f} MB)")

    if run_smoke and not _run_built_smoke_check(exe_path):
        return False

    if make_zip:
        _create_portable_zip(info, mode)

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Mapire standalone executable via PyInstaller")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--onedir",
        action="store_true",
        help="Build as directory bundle (default; fastest startup, fewest antivirus false positives)",
    )
    mode_group.add_argument(
        "--onefile",
        action="store_true",
        help="Build as a single self-extracting executable",
    )
    parser.add_argument("--debug", action="store_true", help="Attach a console window for diagnostics")
    parser.add_argument("--zip", action="store_true", help="Also package a portable ZIP archive in dist/")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip running --smoke-check on the built binary")
    args = parser.parse_args()

    mode = "onefile" if args.onefile else "onedir"
    ok = build(
        mode=mode,
        debug=args.debug,
        run_smoke=not args.skip_smoke,
        make_zip=args.zip,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
