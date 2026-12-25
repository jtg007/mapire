# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Mapire (V2 desktop application).

Standard build (recommended, onedir):
    python build_exe.py
    # or: pyinstaller mapire.spec

Optional environment variables:
    MAPIRE_BUILD_MODE=onedir|onefile   (default: onedir)
    MAPIRE_BUILD_DEBUG=0|1             (default: 0; enables console window)
    MAPIRE_VERSION_FILE=<path>         (Windows version resource file)
    MAPIRE_MANIFEST_FILE=<path>        (release/manifest.json to bundle)

Note: PyInstaller does not cross-compile. Build Windows executables natively
on Windows (or via the GitHub Actions windows-latest workflow).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

block_cipher = None

try:
    PROJECT_ROOT = Path(SPECPATH).resolve()  # type: ignore[name-defined]
except NameError:
    PROJECT_ROOT = Path.cwd().resolve()

build_mode = os.environ.get("MAPIRE_BUILD_MODE", "onedir").strip().lower()
build_debug = os.environ.get("MAPIRE_BUILD_DEBUG", "0").strip() == "1"
version_file_env = os.environ.get("MAPIRE_VERSION_FILE", "").strip()
manifest_file_env = os.environ.get("MAPIRE_MANIFEST_FILE", "").strip()

icon_path = PROJECT_ROOT / "packaging" / "windows" / "mapire.ico"
exe_icon = str(icon_path) if (sys.platform == "win32" and icon_path.is_file()) else None
version_file = version_file_env if (sys.platform == "win32" and version_file_env and Path(version_file_env).is_file()) else None

# Collect srctools data (e.g. fgd.lzma), Cython extensions, and submodules cleanly.
srctools_datas = collect_data_files("srctools")
srctools_binaries = collect_dynamic_libs("srctools")
srctools_hiddenimports = collect_submodules("srctools")

# Packaged desktop builds (Windows .exe / Linux AppImage) MUST embed the native
# Rust acceleration extension (`mapire_native`) with zero silent Python fallback.
allow_python_only = os.environ.get("MAPIRE_ALLOW_PYTHON_ONLY_BUILD", "0").strip() == "1"
native_spec = importlib.util.find_spec("mapire_native")
native_binaries: list[tuple[str, str]] = []
native_hiddenimports: list[str] = []
if native_spec is None or not native_spec.origin:
    if not allow_python_only:
        raise RuntimeError(
            "Packaged Mapire builds require the compiled `mapire_native` Rust extension, "
            "but it is not installed in the build Python environment. "
            "Install the wheel or run `./terrain.sh --build-native` / `.\\terrain.ps1 -BuildNative` first."
        )
else:
    native_hiddenimports = ["mapire_native", *collect_submodules("mapire_native")]
    native_binaries = list(collect_dynamic_libs("mapire_native"))
    native_origin = Path(native_spec.origin).resolve()
    native_pkg_dir = native_origin.parent
    # Ensure compiled abi3 extension files (.pyd / .so) are always explicitly bundled.
    found_ext = False
    for pattern in ("mapire_native*.pyd", "mapire_native*.so"):
        for ext_file in sorted(native_pkg_dir.glob(pattern)):
            if ext_file.is_file():
                found_ext = True
                target_dir = "mapire_native" if native_origin.name == "__init__.py" else "."
                entry = (str(ext_file), target_dir)
                if entry not in native_binaries:
                    native_binaries.append(entry)
    if not found_ext and not allow_python_only:
        raise RuntimeError(
            f"`mapire_native` package was found at {native_pkg_dir}, but no compiled .pyd/.so binary was present."
        )

datas: list[tuple[str, str]] = [
    *srctools_datas,
    (str(PROJECT_ROOT / "config" / "release.json"), "config"),
]

for root_file in ("LICENSE", "README.md"):
    fp = PROJECT_ROOT / root_file
    if fp.is_file():
        datas.append((str(fp), "."))

examples_dir = PROJECT_ROOT / "examples"
if examples_dir.is_dir():
    for example_file in sorted(examples_dir.rglob("*.json")):
        rel_parent = example_file.parent.relative_to(PROJECT_ROOT)
        datas.append((str(example_file), str(rel_parent)))

qa_dir = PROJECT_ROOT / "source" / "qa_scenarios"
if qa_dir.is_dir():
    for qa_file in sorted(qa_dir.rglob("*.json")):
        rel_parent = qa_file.parent.relative_to(PROJECT_ROOT)
        datas.append((str(qa_file), str(rel_parent)))

ui_assets_dir = PROJECT_ROOT / "ui" / "assets"
if ui_assets_dir.is_dir():
    for asset_file in sorted(ui_assets_dir.rglob("*.svg")):
        rel_parent = asset_file.parent.relative_to(PROJECT_ROOT)
        datas.append((str(asset_file), str(rel_parent)))

if manifest_file_env and Path(manifest_file_env).is_file():
    datas.append((manifest_file_env, "release"))

hiddenimports: list[str] = [
    *srctools_hiddenimports,
    *native_hiddenimports,
    *collect_submodules("core"),
    *collect_submodules("source"),
    *collect_submodules("ui"),
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtNetwork",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtSvg",
    "PySide6.QtWidgets",
    "shiboken6",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFilter",
    "PIL.ImageFont",
    "PIL.BmpImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.PngImagePlugin",
    "PIL.WebPImagePlugin",
]

# Exclude unused heavy packages and unneeded Qt6 modules to keep the desktop
# distribution lean and fast while keeping QtCore/QtGui/QtOpenGL/QtOpenGLWidgets/QtWidgets intact.
excludes: list[str] = [
    "scipy",
    "numba",
    "llvmlite",
    "matplotlib",
    "pandas",
    "tkinter",
    "_tkinter",
    "pytest",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtConcurrent",
    "PySide6.QtDataVisualization",
    # Keep PySide6.QtDBus on Linux: Qt6 XCB, Wayland, and XDG portal plugins link libQt6DBus.so.6.
    *(("PySide6.QtDBus",) if sys.platform == "win32" else ()),
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetworkAuth",
    "PySide6.QtNfc",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuickWidgets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    # Keep PySide6.QtSvg: ui/theme.py loads ui/assets/*.svg icons via Qt's qsvg imageformat plugin.
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
]

a = Analysis(
    [str(PROJECT_ROOT / "packaging" / "mapire_entry.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[*srctools_binaries, *native_binaries],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# UPX is intentionally disabled: UPX-packed PyInstaller binaries trigger far
# more Windows Defender false positives, while ZIP / Inno Setup LZMA2 already
# compress the release archive effectively.
if build_mode == "onefile":
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="Mapire",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=build_debug,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=exe_icon,
        version=version_file,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="Mapire",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=build_debug,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=exe_icon,
        version=version_file,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="Mapire",
    )
