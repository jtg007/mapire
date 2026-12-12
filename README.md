<div align="center">
  <img src="ui/assets/mapire_logo.svg" alt="Mapire logo" width="96" height="96" />

  <h1>Mapire</h1>

  <p>
    <strong>Design, sculpt, preview, and compile balanced maps for <em>Empires</em> (Source SDK 2013) — without fighting Hammer.</strong>
  </p>

  <p>
    <a href="https://github.com/jtg007/mapire/releases/latest">
      <img src="https://img.shields.io/badge/Download-Windows%20x64-0078D6?style=for-the-badge&amp;logo=windows&amp;logoColor=white" alt="Download for Windows" />
    </a>
    <a href="https://github.com/jtg007/mapire/releases/latest">
      <img src="https://img.shields.io/badge/Download-Linux%20AppImage-FCC624?style=for-the-badge&amp;logo=linux&amp;logoColor=black" alt="Download for Linux AppImage" />
    </a>
    <a href="#how-it-works">
      <img src="https://img.shields.io/badge/Quick_Start-4_Steps-2EA44F?style=for-the-badge" alt="Quick Start" />
    </a>
    <a href="wiki/Home.md">
      <img src="https://img.shields.io/badge/Documentation-Wiki-2F363D?style=for-the-badge&amp;logo=bookstack&amp;logoColor=white" alt="Wiki Documentation" />
    </a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/UI-PySide6%20%2B%20OpenGL%203.3-41CD52?style=flat-square&amp;logo=qt&amp;logoColor=white" alt="PySide6 + OpenGL 3.3" />
    <img src="https://img.shields.io/badge/Engine-Source%20SDK%202013%20(Empires)-5C9CE6?style=flat-square" alt="Source SDK 2013 Empires" />
    <img src="https://img.shields.io/badge/OS-Windows%20%7C%20Linux-555555?style=flat-square" alt="Windows and Linux" />
    <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" />
  </p>

  <p>
    <a href="#download">Download</a> &nbsp;·&nbsp;
    <a href="#how-it-works">How It Works</a> &nbsp;·&nbsp;
    <a href="#features">Features</a> &nbsp;·&nbsp;
    <a href="#run-from-source">Run from Source</a> &nbsp;·&nbsp;
    <a href="#documentation">Wiki</a> &nbsp;·&nbsp;
    <a href="#development">Development</a>
  </p>
</div>

<br />

<p align="center">
  <img src="docs/screenshots/mapire-studio-3d.jpg" alt="Mapire Studio 3D OpenGL viewport editing an Empires VMF map non-destructively with a selected prop_static, live RGB 3D transform gizmo, floating RADAR minimap, 1-Click Empires-Repair banner, and the Precision Studio 4-tab inspector" width="100%" />
  <br />
  <sub><strong>Mapire Studio</strong> — Non-destructive VMF overlay editing in the hardware-accelerated 3D OpenGL viewport with a selected <code>prop_static</code>, live RGB 3D transform gizmo, floating RADAR minimap, 1-Click Empires-Repair diagnostics, and the Precision Studio 4-tab inspector (drag-to-scrub transforms, smart context cards &amp; inline FGD properties).</sub>
</p>

<br />

**Mapire** is a desktop map-authoring studio built specifically for the Source Engine mod **Empires** (2.39.4, SDK 2013). Build brand-new symmetric battlefields from a 2D strategic layout, or open existing `.vmf` maps non-destructively to sculpt terrain and add detail — then export clean Hammer VMFs and compile straight to a playable `.bsp` with **VBSP / VVIS / VRAD**.

| Guarantee | Why it matters |
| :--- | :--- |
| **Deterministic** | Same project state + same seed = exact same terrain, layout, and props every time. |
| **Preview = Export** | The heights and blends you inspect in 2D and 3D are the exact displacement vertices written to `.vmf`. |
| **Non-Destructive VMF** | Existing `.vmf` maps stay untouched on disk; all edits live safely in a `.mapire.json` sidecar until export. |

---

## Download

Get the latest standalone **Windows x64** or **Linux x86_64** release — **no Python installation required**:

> **[Download Latest Release on GitHub →](https://github.com/jtg007/mapire/releases/latest)**

| Platform | Package | Choose this if you want… |
| :--- | :--- | :--- |
| **Windows x64** | **`Mapire-*-Windows-x64-Setup.exe`** | **Recommended on Windows.** Standard installer with Start Menu shortcut, optional Desktop icon, and Explorer *"Open with"* for `.json` projects &amp; `.vmf` maps (no admin rights required). |
| **Windows x64** | **`Mapire-*-Windows-x64-Portable.zip`** | Zero-install portable folder — unzip anywhere and double-click `Mapire.exe`. |
| **Linux x86_64** | **`Mapire-*-Linux-x86_64.AppImage`** | **Recommended on Linux.** Single self-contained executable (Ubuntu 22.04 / Linux Mint 21+, Debian 12+, Fedora, Arch, SteamOS). Right-click the `.AppImage` → **Properties → Permissions** → check *"Allow executing file as program"* (or *"Allow this file to run as a program"* on Linux Mint), then double-click to open — bundles Python, PySide6, and `libxcb-cursor0`. |

> [!TIP]
> **Automatic Steam detection:** Mapire detects your local **Empires** Steam installation automatically on both Windows and Linux so True-to-Game textures, props, and `vbsp.exe` / `vvis.exe` / `vrad.exe` compiling (native on Windows, via Wine on Linux) work out of the box.

<details>
<summary>Windows SmartScreen &amp; Linux AppImage launch notes</summary>
<br />

- **Windows SmartScreen:** Release binaries are currently unsigned open-source builds. On first launch Windows may show <em>"Windows protected your PC"</em> — click <strong>More info → Run anyway</strong>.
- **Linux AppImage:** Right-click the downloaded `.AppImage` → **Properties → Permissions** tab → check **"Allow executing file as program"** (on Linux Mint: **"Allow this file to run as a program"**), then simply double-click to open. Alternatively, run `chmod +x Mapire-*-Linux-x86_64.AppImage && ./Mapire-*-Linux-x86_64.AppImage` in a terminal. If your distro does not ship FUSE 2 (`libfuse2`), run with `--appimage-extract-and-run` or install `libfuse2` / `libfuse2t64`.
- **Integrity:** Every release includes `SHA256SUMS.txt` so you can verify download checksums.

</details>

---

## How It Works

Go from an empty canvas to a compiled, playable Empires map in four steps:

1. **Pick a Landscape & Layout in 2D** — Choose one of 5 curated archetypes (**Canyon**, **Coast**, **Islands**, **Highlands**, or **Mesa**), place BE &amp; NF bases, resource nodes, build plots, and curved routes, and keep both sides fair with live symmetry or 1-click **Fix Sym**.
2. **Generate & Analyze Terrain** — Click **Generate Terrain** (or roll variations with **Reroll Terrain** / **Layout + Terrain**) and inspect tank slopes, walkability, reachability, and sightlines directly on the 5-mode minimap.
3. **Preview, Sculpt & Style in 3D** — Switch to the hardware-accelerated **3D** viewport to sculpt hills, tweak biome texture presets and blend sliders, or drop in a custom 360° panorama skybox with live lighting.
4. **Export & Compile** — Export a Hammer-canonical `.vmf` and run **VBSP / VVIS / VRAD** with automatic BSP asset packing — ready to load in Empires.

> [!NOTE]
> **Editing an existing `.vmf`?** Just open any `.vmf` directly in Mapire (`File → Open`). Your original file is never overwritten — edits are saved in a `.mapire.json` sidecar and cleanly merged when you export.

---

## Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>5 Curated Landscapes</h3>
      <strong>Canyon</strong>, <strong>Coast</strong>, <strong>Islands</strong>, <strong>Highlands</strong>, and <strong>Mesa</strong> — each with tuned geomorphology, biome textures, atmosphere, reflective Source water, and 3D mountain/ocean skyboxes.
    </td>
    <td width="50%" valign="top">
      <h3>True-to-Game 3D Viewport &amp; Playtest</h3>
      OpenGL 3.3 viewport with real-time sun shadows, near-camera grass, native Empires <code>.vtf</code> textures, reflective water, <code>.mdl</code> props, live <strong><code>VIS Blockers</code> overlay</strong> (<code>Preview = Export</code>), and built-in <strong>Walk / Drive Playtest</strong> (<code>F5</code> / <code>Shift+F5</code>, all 14 BE &amp; NF Empires vehicles).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>2D/3D Layout, Bases, Zones &amp; Sculpting</h3>
      Streamlined <strong>8-group tool rail</strong> with terrain-adaptive bases, editable starter buildings/CV, concentric pad resize handles, live <strong>3D StudioMDL prop ghosts</strong>, unified 6-category <strong><code>Prop Models…</code> 3D dialog</strong> (with one-click <em>Cliff Rocks Only</em>), <strong>13 Empires &amp; Bot Zones</strong> (Box &amp; concave Polygon), structure prefabs (<code>U</code>), texture paint (<code>K</code>), 3D sculpt/cliff/ramp brushes, live symmetry, and 1-click <strong>Fix Sym</strong>.
    </td>
    <td width="50%" valign="top">
      <h3>Smart Randomizer &amp; Tactical Overlays</h3>
      Separate <strong>Reroll Terrain</strong> and <strong>Layout + Terrain</strong> generators, pinned/detachable 5-mode minimap dock with <strong>1×–8× zoom</strong> (<code>Ctrl+M</code>), <strong>1×–16× 2D zoom</strong>, consolidated Empires 2.39 <strong>Build Check</strong> (<code>H</code>), <strong>Artillery Range Finder</strong> (<code>Y</code>), rush timing, slope bands, and sightlines.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Textures &amp; 360° Skyboxes</h3>
      6 built-in + custom biome presets, live procedural blend sliders, VPK material browser with thumbnails, batch material search &amp; replace, and a 360° panorama skybox creator (<code>.hdr</code>/<code>.png</code>/<code>.jpg</code>).
    </td>
    <td width="50%" valign="top">
      <h3>Non-Destructive VMF Editor, VIS &amp; Compile Pipeline</h3>
      Full non-destructive <code>.vmf</code> editor (including BSPSource decompiles): FGD KV inspector, searchable outliner, multi-select batch edits, live atmosphere &amp; <code>farz</code>/<code>sky_camera</code> fixes, pre-compile limit &amp; asset auditor, 3D <code>.lin</code> leak viewer, displacement sculpt/alpha paint with auto-regrounding, Entity I/O graph, material swap, VIS helpers, Auto-Cubemaps, BSPSource sanitizer, Hammer++ smart rebase, and <strong>VBSP / VVIS / VRAD</strong> compile with VVIS PVS % &amp; Edict telemetry and automatic BSP pakfile embedding.
    </td>
  </tr>
</table>

---

## Run from Source

Requires **Python 3.11+** on **Windows** or **Linux**. An **Empires** Steam installation is optional (needed only for True-to-Game textures/props and compiling; runs natively on Windows and via Wine on Linux).

### Linux

On **Linux Mint / Ubuntu / Debian**, make sure `python3-venv` and Qt's X11 cursor library are installed first (or use the standalone [Linux AppImage](#download) above):

```bash
sudo apt update && sudo apt install python3-venv libxcb-cursor0   # Mint / Ubuntu / Debian only
./terrain.sh --setup-v2      # Creates a local venv (or reuses .venv) and installs dependencies
./terrain.sh                 # Launches Mapire
```

### Windows

Double-click **`mapire.bat`**, or run in PowerShell:

```powershell
.\terrain.ps1 -Setup         # Creates a local .venv and installs dependencies
.\terrain.ps1                # Launches Mapire
```

<details>
<summary>All launcher commands, direct Python launch &amp; Windows/Linux standalone builds</summary>
<br />

**Linux maintenance &amp; AppImage build:**

```bash
./terrain.sh --doctor         # Read-only environment diagnostics
./terrain.sh --repair-v2      # Reinstall missing packages in place
./terrain.sh --recreate-v2    # Replace the local virtual environment from scratch
./terrain.sh --version        # Show Mapire version and git commit
./terrain.sh --compile --help # Headless VMF/project compile CLI (source.compiler)
./terrain.sh --smoke-v2       # Run offline release smoke check
./terrain.sh --build-appimage # Build standalone dist/Mapire-*-Linux-x86_64.AppImage
```

**Windows PowerShell maintenance &amp; packaging:**

```powershell
.\terrain.ps1 -Doctor        # Read-only Python & release diagnostics
.\terrain.ps1 -Compile --help # Headless VMF/project compile CLI (source.compiler)
.\terrain.ps1 -Smoke         # Run offline release smoke check
.\terrain.ps1 -BuildExe      # Build standalone dist\Mapire\Mapire.exe + Portable ZIP
```

**Direct Python launch (Windows / Linux):**

```bash
pip install -r requirements.txt
python -m ui                 # Optionally pass a .tgv2.json or .vmf file, or --smoke-check
```

</details>

---

## Documentation

Complete user guides and references live in the **[Mapire Wiki](wiki/Home.md)**:

| Guide | What you'll learn |
| :--- | :--- |
| [**Getting Started**](wiki/Getting-Started.md) | Windows install, source setup, linking Empires, and a 5-minute first map walkthrough |
| [**UI &amp; Controls**](wiki/User-Interface-and-Controls.md) | 2D/3D viewport modes, tool rail, keyboard shortcuts, symmetry, `Fix Sym`, and Expert mode |
| [**Landscapes &amp; Water**](wiki/Landscapes-and-Water.md) | All 5 landscape archetypes, Source water engine, 3D skyboxes, and smart randomizer |
| [**Textures &amp; Skyboxes**](wiki/Textures-and-Skyboxes.md) | Biome presets, blend sliders, VPK material browser, batch replace, and 360° skyboxes |
| [**Non-Destructive VMF Editor**](wiki/VMF-Overlay-Editor.md) | Opening `.vmf` maps, `.mapire.json` sidecars, procedural zones, sculpting, and merged export |
| [**Analysis &amp; Verification**](wiki/Analysis-and-Verification.md) | Reachability, vehicle slope bands, sightlines, seed sweeps, and `.nav` checks |
| [**Exporting &amp; Compiling**](wiki/Exporting-and-Compiling.md) | Starter vs. Terrain VMF, VBSP/VVIS/VRAD pipeline, BSP pakfile packing, and CLI tools |
| [**Architecture &amp; Dev**](wiki/Architecture-and-Development.md) | Codebase architecture (`core`, `source`, `ui`, `tools`), testing, and contributing |
| [**Known Limitations**](wiki/Known-Limitations.md) · [**Changelog**](wiki/Changelog.md) | Source SDK 2013 engine limits, scope boundaries, and version history |

---

## Development

<details>
<summary>Repository layout &amp; running the test suite</summary>
<br />

```text
core/       Pure-Python domain logic (layouts, terrain, symmetry, analysis, scene BVH & overlays)
source/     Source Engine I/O (VMF writer/loader, displacements, water, VTF/MDL readers, compiler, pakfile)
ui/         PySide6 desktop studio, OpenGL 3.3 viewport, 2D canvas, branding & panels
config/     Runtime requirements, release metadata, material & skybox catalogs
examples/   Ready-to-open sample Mapire projects (.tgv2.json / .project.json)
packaging/  Windows &amp; Linux PyInstaller entrypoint, desktop/AppRun/icon &amp; Inno Setup installer scripts
tools/      CLI utilities (map builds, navmesh checks, release packaging, smoke tests)
```

Install dev tools (`pip install pytest pytest-xdist`) and run the headless test suite:

```bash
# Linux
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q -n 4

# Windows (PowerShell)
$env:QT_QPA_PLATFORM="offscreen"; python -m pytest tests -q -n 4
```

</details>

---

## License

Mapire is released under the [MIT License](LICENSE).
