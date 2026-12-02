<p align="center">
  <img src="ui/assets/mapire_logo.svg" alt="Mapire logo" width="104" height="104" />
</p>

<h1 align="center">Mapire</h1>

<p align="center">
  <strong>Procedural map generator &amp; non-destructive VMF editor for Empires (Source Engine / SDK 2013)</strong>
</p>

<p align="center">
  <a href="https://github.com/jtg007/mapire/releases/latest">
    <img src="https://img.shields.io/badge/Download-Windows%20x64-0078D6?style=for-the-badge&amp;logo=windows&amp;logoColor=white" alt="Download for Windows" />
  </a>
  <a href="wiki/Home.md">
    <img src="https://img.shields.io/badge/Docs-Wiki-2F363D?style=for-the-badge&amp;logo=bookstack&amp;logoColor=white" alt="Wiki Documentation" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/UI-PySide6%20%2B%20OpenGL%203.3-41CD52?logo=qt&amp;logoColor=white" alt="PySide6 + OpenGL 3.3" />
  <img src="https://img.shields.io/badge/Engine-Source%20SDK%202013%20(Empires)-5C9CE6" alt="Source SDK 2013 Empires" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux%20%7C%20macOS-555555" alt="Windows, Linux, macOS" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

<p align="center">
  <a href="#-download-windows">Download</a> ·
  <a href="#-key-features">Features</a> ·
  <a href="#-run-from-source">Run from Source</a> ·
  <a href="#-documentation-wiki">Wiki</a> ·
  <a href="#-architecture--tests">Development</a>
</p>

---

<p align="center">
  <img src="docs/screenshots/mapire-3d-studio.png" alt="Mapire 3D OpenGL True-to-Game Viewport showing a Coast landscape with Empires textures, reflective ocean water, skybox mountains, props, and dark studio UI" width="100%" />
  <br />
  <em>Mapire in 3D OpenGL True-to-Game mode — real Empires VTF textures, reflective water, 3D skybox horizon, StudioMDL props, and 5-mode interactive minimap.</em>
</p>

**Mapire** is a deterministic desktop map-authoring studio for the Source Engine mod **Empires** (2.39.4, SDK 2013). Design symmetric battle layouts in 2D, generate playable multi-biome terrain with real Source displacements and water, sculpt directly in a True-to-Game OpenGL 3.3 viewport, or open existing `.vmf` maps non-destructively via `.mapire.json` sidecars — then export Hammer-canonical VMFs and compile with **VBSP / VVIS / VRAD** and automatic BSP asset packing.

- **Deterministic:** identical project state and seed always produce the exact same terrain and layout.
- **Preview = Export:** the heights inspected in 2D/3D are the exact displacement vertices written to VMF.
- **Non-destructive VMF editing:** existing `.vmf` files stay untouched on disk while edits live in a sidecar.

<p align="center">
  <img src="docs/screenshots/mapire-2d-terrain.jpg" alt="Mapire 2D Terrain View showing an Islands landscape with BE and NF bases, resource nodes, curved routes, props, and Slope analytical minimap" width="100%" />
  <br />
  <em>Mapire in 2D Terrain view — Islands archetype with symmetric bases, resource nodes, curved routes, props, and live Slope minimap analysis.</em>
</p>

---

## ⬇ Download (Windows)

Grab the latest standalone **Windows x64** release — **no Python installation required**:

👉 **[Download latest Mapire release](https://github.com/jtg007/mapire/releases/latest)**

| Package | Best for |
| :--- | :--- |
| **`Mapire-*-Windows-x64-Setup.exe`** | Standard Windows installer — Start Menu entry, optional Desktop icon, and Explorer *"Open with"* integration for `.json` projects &amp; `.vmf` maps (no admin rights needed for per-user install). |
| **`Mapire-*-Windows-x64-Portable.zip`** | Portable folder — extract anywhere and double-click `Mapire.exe`. |

Mapire automatically detects your Steam **Empires** installation via the Windows Registry and runs `vbsp.exe`, `vvis.exe`, and `vrad.exe` natively.

> **Note on Windows SmartScreen:** Release binaries are currently unsigned open-source builds. On first launch Windows may show *"Windows protected your PC"* — click **More info → Run anyway** (SHA-256 hashes are provided in `SHA256SUMS.txt` on every release).

---

## ✨ Key Features

| Area | What Mapire Gives You |
| :--- | :--- |
| **5 Curated Landscapes** | **Canyon**, **Coast**, **Islands**, **Highlands**, and **Mesa** — tuned geomorphology, biome textures, atmosphere, reflective Source water, and 3D ocean/mountain skyboxes. |
| **2D Layout &amp; 3D Sculpting** | Place BE &amp; NF bases, resource nodes, build plots, curved spline routes, manual props, walkability plateaus, and live 3D sculpt brushes with shared Undo/Redo. |
| **True-to-Game 3D Preview** | Hardware-accelerated OpenGL 3.3 viewport reading native Empires `.vtf` textures, skybox cubemaps, triplanar terrain blends, water reflections, and `.mdl` props directly from your game install. |
| **Smart Random &amp; Symmetry** | Separate **Reroll Terrain** and **Layout + Terrain** generators with automated playability checks, live symmetry modes, and 1-click **Fix Sym** (180°, X/Y, or 4-way). |
| **Non-Destructive VMF Mode** | Open existing `.vmf` maps (including BSPSource decompiles), inspect brushes/displacements/entities with BVH-accelerated tools, add procedural foliage zones, sculpt displacements, and export a cleanly merged VMF. |
| **Textures &amp; Custom Skyboxes** | 6 built-in + custom user biome presets, procedural blend sliders, VPK material browser, 360° panorama skybox creator (`.hdr`/`.png`/`.jpg`) with live lighting preview, and batch material search &amp; replace. |
| **Analysis &amp; Compile Pipeline** | 5-mode analytical minimap (`Terrain`, `Topo`, `Slope`, `Walkable`, `Layout`), reachability, corridor width, vehicle slope bands, sightlines, variant sweeps, VBSP/VVIS/VRAD compiling, and automatic BSP pakfile embedding. |

---

## 🚀 Run from Source

### Linux / macOS

Mapire manages an isolated project-local virtual environment automatically:

```bash
./terrain.sh --setup-v2      # Create local .venv and install dependencies
./terrain.sh                 # Launch Mapire desktop GUI
```

<details>
<summary>More Linux/macOS launcher commands &amp; Windows source setup</summary>

**Linux / macOS maintenance:**

```bash
./terrain.sh --doctor        # Read-only environment diagnostics
./terrain.sh --repair-v2     # Reinstall missing packages in place
./terrain.sh --version       # Show Mapire version and git commit
./terrain.sh --smoke-v2      # Run offline release smoke check
./terrain.sh --legacy-gui    # Launch retained V1 GUI (requires --setup-legacy)
```

**Windows from source (Python 3.11+):** double-click `mapire.bat` or run in PowerShell:

```powershell
.\terrain.ps1 -Doctor        # Read-only Python & release diagnostics
.\terrain.ps1 -Setup         # Create .venv and install dependencies
.\terrain.ps1                # Launch Mapire desktop GUI
.\terrain.ps1 -Smoke         # Run offline release smoke check
.\terrain.ps1 -BuildExe      # Build standalone dist\Mapire\Mapire.exe + Portable ZIP
```

**Direct Python launch (any OS):**

```bash
pip install -r requirements.txt
python -m ui                 # Launch GUI (optionally pass a .tgv2.json or .vmf file, or --smoke-check)
```

**Source requirements:** Python 3.11+ (`PySide6`, `numpy`, `Pillow`, `srctools`), plus an optional local **Empires** Steam installation for True-to-Game previews and VBSP/VVIS/VRAD compiling (native on Windows, Wine on Linux/macOS).

</details>

---

## 📖 Documentation (Wiki)

Full user guides and technical references live in [`wiki/`](wiki/Home.md):

| Guide | Topics |
| :--- | :--- |
| [**Getting Started**](wiki/Getting-Started.md) | Windows download, source setup, linking Empires, and 5-minute first map walkthrough |
| [**UI &amp; Controls**](wiki/User-Interface-and-Controls.md) | 2D/3D views, shortcuts, symmetry, `Fix Sym`, and Expert mode |
| [**Landscapes &amp; Water**](wiki/Landscapes-and-Water.md) | All 5 archetypes, Source water engine, 3D skyboxes, and smart randomizer |
| [**Textures &amp; Skyboxes**](wiki/Textures-and-Skyboxes.md) | Biome presets, blend sliders, VPK browser, batch tools, and 360° skyboxes |
| [**Non-Destructive VMF Editor**](wiki/VMF-Overlay-Editor.md) | Opening VMFs, `.mapire.json` sidecars, procedural zones, sculpting, and merged export |
| [**Analysis &amp; Verification**](wiki/Analysis-and-Verification.md) | Route/terrain metrics, slope bands, sightlines, seed sweeps, and `.nav` checks |
| [**Exporting &amp; Compiling**](wiki/Exporting-and-Compiling.md) | Starter vs. Terrain VMF, VBSP/VVIS/VRAD, BSP pakfile embedding, and CLI tools |
| [**Architecture &amp; Dev**](wiki/Architecture-and-Development.md) | Layer boundaries (`core`, `source`, `ui`, `tools`), testing, and contributing |
| [**Known Limitations**](wiki/Known-Limitations.md) · [**Changelog**](wiki/Changelog.md) | Source SDK 2013 limits, scope boundaries, and release history |

---

## 🛠 Architecture &amp; Tests

```text
core/       Pure-Python domain logic (layouts, terrain, symmetry, analysis, scene BVH & overlays)
source/     Source Engine I/O (VMF writer/loader, displacements, water, VTF/MDL readers, compiler, pakfile)
ui/         PySide6 desktop studio, OpenGL 3.3 viewport, 2D canvas, branding & panels
config/     Runtime requirements, release metadata, material & skybox catalogs
examples/   Ready-to-open sample Mapire projects (.tgv2.json / .project.json)
packaging/  Windows PyInstaller entrypoint, multi-resolution icon & Inno Setup installer script
tools/      CLI utilities (map builds, navmesh checks, release packaging, smoke tests)
```

Install dev dependencies (`pip install pytest pytest-xdist`) and run the automated test suite headless:

```bash
# Linux / macOS
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q -n 4

# Windows (PowerShell)
$env:QT_QPA_PLATFORM="offscreen"; python -m pytest tests -q -n 4
```

---

## License

Mapire is released under the [MIT License](LICENSE).
