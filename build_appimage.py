#!/usr/bin/env python3
"""Build script for standalone Linux x86_64 AppImage distributions of Mapire.

Wraps the PyInstaller ``onedir`` bundle into a standards-compliant ``Mapire.AppDir``:
- Extracts the 256x256 RGBA desktop icon from ``packaging/windows/mapire.ico`` and
  bundles ``ui/assets/mapire_logo.svg`` for scalable desktop integration.
- Strips host-coupled core system & GPU driver libraries (glibc, libstdc++, Mesa/OpenGL,
  EGL, DRM, X11 core, Wayland core, GTK/GLib/Fontconfig) per the AppImage excludelist
  so hardware OpenGL 3.3 works across distros and GPUs.
- Bundles Qt6 XCB/xkbcommon helper libraries (including ``libxcb-cursor.so.0``) so the
  AppImage launches out-of-the-box on Linux Mint, Ubuntu, Debian, Fedora, and Arch
  without requiring ``apt install libxcb-cursor0``.
- Packages ``dist/Mapire-<version>-Linux-x86_64.AppImage`` via ``appimagetool`` and
  verifies ``--version`` and ``--smoke-check`` under ``APPIMAGE_EXTRACT_AND_RUN=1``.

Usage:
    python build_appimage.py                         # Full build + AppImage + smoke check
    python build_appimage.py --reuse-dist            # Wrap existing dist/Mapire/ bundle
    python build_appimage.py --appdir-only           # Stage Mapire.AppDir without appimagetool
    python build_appimage.py --appimagetool PATH     # Explicit appimagetool executable
    python build_appimage.py --strict-xcb-libs       # Fail if libxcb-cursor.so.0 cannot be bundled
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
LINUX_PACKAGING_DIR = PROJECT_ROOT / "packaging" / "linux"
DESKTOP_FILE = LINUX_PACKAGING_DIR / "mapire.desktop"
APPRUN_FILE = LINUX_PACKAGING_DIR / "AppRun"
WINDOWS_ICON_FILE = PROJECT_ROOT / "packaging" / "windows" / "mapire.ico"
SVG_ICON_FILE = PROJECT_ROOT / "ui" / "assets" / "mapire_logo.svg"
APPDIR_PATH = PROJECT_ROOT / "build" / "appimage" / "Mapire.AppDir"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.release_info import ReleaseInfo, load_release_info  # noqa: E402

# Host-coupled core runtime, GPU driver, display protocol, and desktop theme libraries
# that MUST come from the host OS (aligned with AppImageCommunity/pkg2appimage excludelist).
EXCLUDED_HOST_LIB_PREFIXES: tuple[str, ...] = (
    # Core C / C++ / GCC runtime (bundling breaks newer Mesa DRI drivers via GLIBCXX mismatches)
    "libc.so.",
    "libm.so.",
    "libdl.so.",
    "librt.so.",
    "libpthread.so.",
    "libresolv.so.",
    "libnsl.so.",
    "libutil.so.",
    "libstdc++.so.",
    "libgcc_s.so.",
    "ld-linux-",
    # GPU / OpenGL / EGL / Vulkan / DRM drivers
    "libGL.so.",
    "libGLX.so.",
    "libGLdispatch.so.",
    "libEGL.so.",
    "libOpenGL.so.",
    "libGLESv2.so.",
    "libdrm.so.",
    "libdrm_",
    "libgbm.so.",
    "libvulkan.so.",
    # Core X11 / Wayland client libraries
    "libX11.so.",
    "libX11-xcb.so.",
    "libxcb.so.",
    "libXext.so.",
    "libXau.so.",
    "libXdmcp.so.",
    "libICE.so.",
    "libSM.so.",
    "libwayland-client.so.",
    "libwayland-egl.so.",
    "libwayland-cursor.so.",
    "libwayland-server.so.",
    # Core host font / DBus / GLib / GTK / system libraries
    "libfontconfig.so.",
    "libfreetype.so.",
    "libharfbuzz.so.",
    "libexpat.so.",
    "libuuid.so.",
    "libdbus-1.so.",
    "libglib-2.0.so.",
    "libgobject-2.0.so.",
    "libgio-2.0.so.",
    "libgmodule-2.0.so.",
    "libgthread-2.0.so.",
    "libgtk-3.so.",
    "libgdk-3.so.",
    "libpango-",
    "libpangocairo-",
    "libcairo.so.",
    "libatk-",
    "libsystemd.so.",
    "libudev.so.",
    "libnss_",
    "libcom_err.so.",
    "libgpg-error.so.",
    "libgcrypt.so.",
    "libasound.so.",
    "libpulse",
)

# Qt 6 XCB & xkbcommon helper libraries often absent on fresh Linux Mint / Ubuntu / Debian installs.
BUNDLED_XCB_HELPER_LIBS: tuple[str, ...] = (
    "libxcb-cursor.so.0",
    "libxcb-render-util.so.0",
    "libxcb-image.so.0",
    "libxcb-util.so.1",
    "libxcb-icccm.so.4",
    "libxcb-keysyms.so.1",
    "libxcb-randr.so.0",
    "libxcb-shape.so.0",
    "libxcb-xinerama.so.0",
    "libxcb-xkb.so.1",
    "libxkbcommon.so.0",
    "libxkbcommon-x11.so.0",
)

REQUIRED_XCB_HELPER_LIBS: tuple[str, ...] = ("libxcb-cursor.so.0",)

_HOST_LIB_SEARCH_DIRS: tuple[Path, ...] = (
    Path("/usr/lib/x86_64-linux-gnu"),
    Path("/lib/x86_64-linux-gnu"),
    Path("/usr/lib64"),
    Path("/usr/lib"),
    Path("/lib64"),
    Path("/lib"),
)


def appimage_filename(info: ReleaseInfo, arch: str = "x86_64") -> str:
    return f"{info.product_name}-{info.release_identifier}-Linux-{arch}.AppImage"


def is_excluded_host_lib(filename: str) -> bool:
    """Return True when *filename* is a host-coupled system/GPU library that must not be bundled."""

    return any(filename.startswith(prefix) for prefix in EXCLUDED_HOST_LIB_PREFIXES)


def extract_linux_icon_png(ico_path: Path, output_png: Path, *, size: int = 256) -> Path:
    """Extract a crisp RGBA PNG icon from ``packaging/windows/mapire.ico``."""

    from PIL import Image

    target = Path(output_png)
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(ico_path) as icon:
        image = icon.convert("RGBA")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        image.save(target, format="PNG")
    return target


def strip_excluded_host_libs(bundle_dir: Path) -> list[str]:
    """Remove excluded host system/GPU shared libraries from a PyInstaller bundle directory."""

    removed: list[str] = []
    if not bundle_dir.is_dir():
        return removed
    for path in sorted(bundle_dir.rglob("*.so*")):
        if not (path.is_file() or path.is_symlink()):
            continue
        if is_excluded_host_lib(path.name):
            path.unlink()
            removed.append(path.relative_to(bundle_dir).as_posix())
    return removed


def _parse_ldconfig_paths() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    ldconfig = shutil.which("ldconfig")
    if not ldconfig:
        return mapping
    result = subprocess.run(
        [ldconfig, "-p"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return mapping
    for line in result.stdout.splitlines():
        if "=>" not in line or "x86-64" not in line:
            continue
        left, right = line.split("=>", 1)
        soname = left.strip().split(" ", 1)[0].strip()
        lib_path = Path(right.strip())
        if soname and soname not in mapping and lib_path.is_file():
            mapping[soname] = lib_path
    return mapping


def find_host_shared_library(soname: str, ldconfig_map: dict[str, Path] | None = None) -> Path | None:
    if ldconfig_map and soname in ldconfig_map and ldconfig_map[soname].is_file():
        return ldconfig_map[soname].resolve()
    for directory in _HOST_LIB_SEARCH_DIRS:
        candidate = directory / soname
        if candidate.is_file():
            return candidate.resolve()
    return None


def bundle_xcb_helper_libs(
    target_lib_dir: Path,
    *,
    sonames: tuple[str, ...] = BUNDLED_XCB_HELPER_LIBS,
) -> tuple[list[str], list[str]]:
    """Copy Qt6 XCB/xkbcommon helper libraries into ``AppDir/usr/lib``."""

    target_lib_dir.mkdir(parents=True, exist_ok=True)
    ldconfig_map = _parse_ldconfig_paths()
    bundled: list[str] = []
    missing: list[str] = []
    for soname in sonames:
        source = find_host_shared_library(soname, ldconfig_map)
        if source is None:
            missing.append(soname)
            continue
        destination = target_lib_dir / soname
        shutil.copy2(source, destination)
        bundled.append(soname)
    return bundled, missing


def _validate_desktop_file(desktop_path: Path) -> None:
    validator = shutil.which("desktop-file-validate")
    if not validator:
        return
    result = subprocess.run(
        [validator, str(desktop_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stdout + "\n" + result.stderr).strip()
        raise RuntimeError(f"desktop-file-validate failed for {desktop_path}: {detail}")


def has_bundled_native_extension(bundle_dir: Path) -> bool:
    """Return True if *bundle_dir* contains a compiled Linux ``mapire_native*.so`` extension."""

    if not bundle_dir.is_dir():
        return False
    return any(path.is_file() for path in bundle_dir.rglob("mapire_native*.so"))


def assemble_appdir(
    dist_bundle_dir: Path,
    appdir: Path,
    *,
    bundle_xcb_libs: bool = True,
    strict_xcb_libs: bool = False,
    require_native: bool = False,
) -> Path:
    """Assemble ``Mapire.AppDir`` from a PyInstaller ``onedir`` output directory."""

    if not dist_bundle_dir.is_dir():
        raise FileNotFoundError(f"PyInstaller onedir bundle not found: {dist_bundle_dir}")
    if not DESKTOP_FILE.is_file():
        raise FileNotFoundError(f"Missing Linux desktop entry: {DESKTOP_FILE}")
    if not APPRUN_FILE.is_file():
        raise FileNotFoundError(f"Missing Linux AppRun script: {APPRUN_FILE}")
    if not WINDOWS_ICON_FILE.is_file():
        raise FileNotFoundError(f"Missing icon source: {WINDOWS_ICON_FILE}")

    if appdir.exists():
        shutil.rmtree(appdir)

    usr_bin = appdir / "usr" / "bin"
    usr_lib = appdir / "usr" / "lib"
    app_bundle = usr_lib / "mapire"
    apps_dir = appdir / "usr" / "share" / "applications"
    icons_png_dir = appdir / "usr" / "share" / "icons" / "hicolor" / "256x256" / "apps"
    icons_svg_dir = appdir / "usr" / "share" / "icons" / "hicolor" / "scalable" / "apps"

    for directory in (usr_bin, usr_lib, apps_dir, icons_png_dir, icons_svg_dir):
        directory.mkdir(parents=True, exist_ok=True)

    shutil.copytree(dist_bundle_dir, app_bundle, symlinks=True)

    exe_path = app_bundle / "Mapire"
    if exe_path.is_file():
        exe_path.chmod(exe_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    bin_link = usr_bin / "Mapire"
    bin_link.symlink_to(Path("..") / "lib" / "mapire" / "Mapire")

    removed_libs = strip_excluded_host_libs(app_bundle)
    if removed_libs:
        print(f"Stripped {len(removed_libs)} excluded host system/GPU libs from PyInstaller bundle.")

    if require_native and not has_bundled_native_extension(app_bundle):
        raise RuntimeError(
            f"Linux AppDir bundle at {app_bundle} is missing the compiled mapire_native*.so extension. "
            "Build/install mapire_native before running build_appimage.py."
        )

    if bundle_xcb_libs and sys.platform.startswith("linux"):
        bundled, missing = bundle_xcb_helper_libs(usr_lib)
        print(f"Bundled {len(bundled)} Qt6 XCB/xkbcommon helper libs into AppDir/usr/lib.")
        if missing:
            print(f"Optional host XCB helper libs not found: {', '.join(missing)}")
        missing_required = [lib for lib in REQUIRED_XCB_HELPER_LIBS if lib in missing]
        if strict_xcb_libs and missing_required:
            raise RuntimeError(
                f"Required Qt6 XCB helper libraries were not found on build host: {', '.join(missing_required)}"
            )

    apprun_dst = appdir / "AppRun"
    shutil.copy2(APPRUN_FILE, apprun_dst)
    apprun_dst.chmod(0o755)

    desktop_root = appdir / "mapire.desktop"
    desktop_share = apps_dir / "mapire.desktop"
    shutil.copy2(DESKTOP_FILE, desktop_root)
    shutil.copy2(DESKTOP_FILE, desktop_share)
    _validate_desktop_file(desktop_root)

    icon_root = extract_linux_icon_png(WINDOWS_ICON_FILE, appdir / "mapire.png", size=256)
    shutil.copy2(icon_root, icons_png_dir / "mapire.png")
    (appdir / ".DirIcon").symlink_to("mapire.png")
    if SVG_ICON_FILE.is_file():
        shutil.copy2(SVG_ICON_FILE, icons_svg_dir / "mapire.svg")

    return appdir


def resolve_appimagetool(explicit_path: Path | None = None) -> Path | None:
    if explicit_path is not None:
        candidate = explicit_path.expanduser().resolve()
        return candidate if candidate.is_file() else None
    env_override = os.environ.get("APPIMAGETOOL", "").strip()
    if env_override:
        candidate = Path(env_override).expanduser().resolve()
        if candidate.is_file():
            return candidate
    for name in ("appimagetool", "appimagetool-x86_64.AppImage"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    return None


def _run_appimage_smoke_checks(appimage_path: Path, info: ReleaseInfo) -> bool:
    print(f"Running headless smoke checks on built AppImage: {appimage_path}")
    env = os.environ.copy()
    env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    if os.environ.get("MAPIRE_ALLOW_PYTHON_ONLY_BUILD", "0").strip() != "1":
        env["MAPIRE_REQUIRE_NATIVE"] = "1"

    ver = subprocess.run(
        [str(appimage_path), "--version"],
        cwd=appimage_path.parent,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if ver.stdout.strip():
        print(ver.stdout.strip())
    if ver.stderr.strip():
        print(ver.stderr.strip(), file=sys.stderr)
    if ver.returncode != 0 or info.product_name not in ver.stdout or info.release_identifier not in ver.stdout:
        print(f"AppImage --version check failed (exit={ver.returncode})", file=sys.stderr)
        return False

    smoke = subprocess.run(
        [str(appimage_path), "--smoke-check"],
        cwd=appimage_path.parent,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    if smoke.stdout.strip():
        print(smoke.stdout.strip())
    if smoke.stderr.strip():
        print(smoke.stderr.strip(), file=sys.stderr)
    if smoke.returncode != 0 or "smoke check: PASS" not in smoke.stdout:
        print(f"AppImage --smoke-check failed (exit={smoke.returncode})", file=sys.stderr)
        return False
    return True


def build_appimage(
    *,
    reuse_dist: bool = False,
    appdir_only: bool = False,
    debug: bool = False,
    run_smoke: bool = True,
    strict_xcb_libs: bool = False,
    appimagetool_path: Path | None = None,
) -> bool:
    if not sys.platform.startswith("linux"):
        print("Linux AppImage builds must run on Linux x86_64.", file=sys.stderr)
        return False

    info = load_release_info(PROJECT_ROOT)
    print(f"Building Linux AppImage for {info.display_name}...")

    if not reuse_dist:
        import build_exe

        if not build_exe.build(mode="onedir", debug=debug, run_smoke=False, make_zip=False):
            return False

    dist_bundle = PROJECT_ROOT / "dist" / "Mapire"
    require_native = os.environ.get("MAPIRE_ALLOW_PYTHON_ONLY_BUILD", "0").strip() != "1"
    assemble_appdir(
        dist_bundle,
        APPDIR_PATH,
        bundle_xcb_libs=True,
        strict_xcb_libs=strict_xcb_libs,
        require_native=require_native,
    )
    print(f"Assembled AppDir: {APPDIR_PATH}")
    if appdir_only:
        return True

    tool = resolve_appimagetool(appimagetool_path)
    if tool is None:
        print(
            "appimagetool was not found. Download appimagetool-x86_64.AppImage from "
            "https://github.com/AppImage/appimagetool/releases and pass --appimagetool PATH "
            "(or set APPIMAGETOOL).",
            file=sys.stderr,
        )
        return False

    output_path = PROJECT_ROOT / "dist" / appimage_filename(info, arch="x86_64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    env = os.environ.copy()
    env["ARCH"] = "x86_64"
    env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    cmd = [str(tool), "--no-appstream", str(APPDIR_PATH), str(output_path)]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=False)
    if result.returncode != 0 or not output_path.is_file():
        print("appimagetool failed to build the Linux AppImage.", file=sys.stderr)
        return False

    output_path.chmod(0o755)
    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Created Linux AppImage: {output_path} ({size_mb:.1f} MB)")
    print(f"SHA256: {sha256}")

    if run_smoke and not _run_appimage_smoke_checks(output_path, info):
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Mapire standalone Linux x86_64 AppImage")
    parser.add_argument("--reuse-dist", action="store_true", help="Reuse existing dist/Mapire/ PyInstaller bundle")
    parser.add_argument("--appdir-only", action="store_true", help="Only assemble Mapire.AppDir (skip appimagetool)")
    parser.add_argument("--debug", action="store_true", help="Build PyInstaller binary with console enabled")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip running --version and --smoke-check on AppImage")
    parser.add_argument(
        "--strict-xcb-libs",
        action="store_true",
        help="Fail if required Qt6 XCB helper libraries (libxcb-cursor.so.0) are missing on the build host",
    )
    parser.add_argument("--appimagetool", type=Path, default=None, help="Explicit path to appimagetool executable")
    args = parser.parse_args()

    ok = build_appimage(
        reuse_dist=args.reuse_dist,
        appdir_only=args.appdir_only,
        debug=args.debug,
        run_smoke=not args.skip_smoke,
        strict_xcb_libs=args.strict_xcb_libs,
        appimagetool_path=args.appimagetool,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
