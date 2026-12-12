# Getting Started

This guide walks you through installing Mapire, configuring your local Empires game directory for true-to-game previews and compiling, and generating your first map.

---

## Requirements

- **Operating system:** Windows or Linux (desktop display server required for the GUI)
- **Python:** 3.11 or newer (verified on Python 3.14)
- **Python dependencies** (`config/requirements.txt`):
  - `PySide6 >= 6.6` (Qt desktop UI & OpenGL 3.3 viewport)
  - `numpy >= 1.26` (terrain generation, heightfields, analysis, BVH)
  - `Pillow >= 10.0` (minimaps, textures, skybox conversion)
  - `srctools >= 2.7.0` (VMF/VPK/BSP reading & packing)
- **Optional (recommended):**
  - A local **Empires** Steam installation (`.../SteamLibrary/steamapps/common/Empires/empires`) for real VTF textures, StudioMDL 3D props, and compiling
  - Source SDK 2013 compilers (`vbsp.exe`, `vvis.exe`, `vrad.exe`) — run natively on Windows or via `wine` / `wine64` on Linux

---

## Installation

### Windows Standalone Download (Recommended for Windows)

No Python installation is needed. Download the latest Windows x64 release from [**GitHub Releases**](https://github.com/jtg007/mapire/releases/latest):

- **`Mapire-*-Windows-x64-Setup.exe`** — Windows installer with Start Menu entry, optional Desktop shortcut, and Explorer *"Open with"* integration for `.json` project and `.vmf` map files (installs per-user without requiring administrator privileges).
- **`Mapire-*-Windows-x64-Portable.zip`** — portable folder build; extract anywhere and launch `Mapire.exe`.

> **Windows SmartScreen:** Because release builds are currently unsigned open-source binaries, Windows may prompt *"Windows protected your PC"* on first run. Choose **More info → Run anyway**, and optionally verify the download with `SHA256SUMS.txt` from the release page.

On Windows, Mapire automatically detects Steam's **Empires** directory via the Windows Registry (`HKCU\Software\Valve\Steam` / `HKLM\Software\WOW6432Node\Valve\Steam`), runs `vbsp.exe`/`vvis.exe`/`vrad.exe` natively without console pop-ups, and stores caches/presets cleanly under `%APPDATA%\Mapire` and `%LOCALAPPDATA%\Mapire\Cache`.

### Linux Standalone Download (AppImage — Recommended for Linux)

No Python installation or `python3-venv` setup is required. Download **`Mapire-*-Linux-x86_64.AppImage`** from [**GitHub Releases**](https://github.com/jtg007/mapire/releases/latest):

```bash
chmod +x Mapire-*-Linux-x86_64.AppImage
./Mapire-*-Linux-x86_64.AppImage
```

You can also right-click the `.AppImage` file in your file manager (Nemo on Linux Mint, Nautilus, Dolphin) → **Properties → Permissions** tab → check **"Allow executing file as program"** (on Linux Mint: **"Allow this file to run as a program"**), then simply double-click to open. Built against an Ubuntu 22.04 (`glibc 2.35`) baseline with Qt 6 XCB helpers (`libxcb-cursor0`) bundled, so it works out of the box on Linux Mint 21/22, Ubuntu 22.04+, Debian 12+, Fedora, Arch, and SteamOS. If your distribution omits FUSE 2 (`libfuse2`), run with `--appimage-extract-and-run` or install `libfuse2` / `libfuse2t64`.

### Running from Source on Linux: Launcher Script (`terrain.sh`)

Run all commands from the repository root. Mapire manages an isolated project-local virtual environment (`venv`, or an existing `.venv`) and never installs packages globally.

> **Linux Mint / Ubuntu / Debian prerequisite:** Debian-based distributions split Python's `venv` module and Qt 6's XCB cursor library into separate system packages. Install them once before running `--setup-v2`:
>
> ```bash
> sudo apt update && sudo apt install python3-venv libxcb-cursor0
> ```
>
> *(Linux Mint 21.x ships Python 3.10 by default; install Python 3.11+ such as `python3.12` + `python3.12-venv`, or use the standalone Linux AppImage above.)*

```bash
./terrain.sh --doctor        # Read-only diagnostics (installs nothing)
./terrain.sh --setup-v2      # Create local venv and install dependencies
./terrain.sh                 # Launch the Mapire desktop GUI (same as --gui)
```

Useful maintenance and verification commands:

```bash
./terrain.sh --version        # Print Mapire version and git commit
./terrain.sh --repair-v2      # Reinstall missing packages in place
./terrain.sh --recreate-v2    # Recreate the local virtual environment from scratch
./terrain.sh --gui            # Explicitly launch the desktop GUI
./terrain.sh --compile --help # Headless VMF/project compile CLI (source.compiler)
./terrain.sh --smoke-v2       # Run offline release smoke check in a temp directory
./terrain.sh --build-appimage # Build standalone Linux x86_64 AppImage in dist/
```

If you want to specify a particular Python interpreter during setup:

```bash
TERRAIN_PYTHON=/path/to/python3 ./terrain.sh --setup-v2
```

### Windows Source Setup (`terrain.ps1` / `mapire.bat`)

If you prefer running from a Git checkout on Windows (Python 3.11+):

```powershell
.\terrain.ps1 -Doctor        # Print Python & release diagnostics
.\terrain.ps1 -Setup         # Create .venv and install dependencies
.\terrain.ps1                # Launch Mapire desktop GUI (or double-click mapire.bat)
.\terrain.ps1 -Compile --help # Headless VMF/project compile CLI (source.compiler)
.\terrain.ps1 -Smoke         # Run offline release smoke check
.\terrain.ps1 -BuildExe      # Build standalone Mapire.exe + Portable ZIP
```

### Direct Python Setup (Windows / Linux Manual)

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python -m ui
```

---

## Linking Your Empires Installation

To enable **True-to-Game 3D/2D previews** (real VTF ground textures, skybox cubemaps, and StudioMDL trees/rocks/buildings) and **VMF compiling**:

1. Open **View → Empires Game Folder…** in the menu bar.
2. Select your Empires **client** `empires` directory (the folder containing `gameinfo.txt` and the `.vpk` material/model archives, typically `.../SteamLibrary/steamapps/common/Empires/empires`).

> **Note:** Always point Mapire at the **client** `empires` directory rather than a dedicated server directory — dedicated server installs omit client material VPK archives.

Mapire works without an Empires directory too: it cleanly falls back to procedural shading and simplified prop silhouettes until a game directory is configured.

---

## 5-Minute First Map Walkthrough

1. **Launch Mapire** via `./terrain.sh` (or `python -m ui`).
2. **Choose a Landscape** in the right-hand inspector: pick **Canyon**, **Coast**, **Islands**, **Highlands**, or **Mesa**.
3. **Generate a layout & terrain in one click:** click **Layout + Terrain** in the Random row. Mapire builds a symmetric, multi-lane Empires layout tailored to your chosen landscape and automatically picks a verified seed with valid connectivity and drivable slopes.
   - Prefer to keep your current layout and only change the terrain? Click **Reroll Terrain** instead.
4. **Inspect in 2D and 3D:**
   - Press `1` for **Layout 2D**, `2` for **Terrain 2D**, and `3` for **3D OpenGL** (enable **In-Game** in the 3D header for real VTF textures, water reflections, skybox, and StudioMDL props).
   - Press `F` to fit the full map in view.
5. **Tweak your layout:**
   - Press `V` (Select) to drag bases, resources, routes, or props; `C` (Curve Route) to bend roads smoothly; `T` (Sculpt) to raise, lower, flatten, or smooth terrain directly.
   - Click **Fix Sym** in the viewport header at any time to balance both sides symmetrically.
6. **Save & Export:**
   - Save your Mapire project (`Ctrl+S`) as a `.json` project file (`.tgv2.json` / `.project.json` are also supported).
   - Open **Build → Export Empires Starter VMF…** to generate a Hammer-ready Empires VMF, or **Build → Compile Starter Candidate…** to run VBSP + VVIS + VRAD and pack custom assets into the `.bsp`.

---

## Sample Projects

Ready-to-open example projects are bundled in `examples/`:

- `examples/canyon_paths.project.json` — Canyon reference project with multi-lane routes
- `examples/v2/tester_quick_flat.tgv2.json` — Minimal inputs-only project (generate terrain on demand)
- `examples/v2/tester_hills_reference.tgv2.json` — Project with a committed terrain snapshot ready for inspection and export

---

**Next:** [User Interface & Controls](User-Interface-and-Controls.md)
