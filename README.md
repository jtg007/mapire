<p align="center">
  <img src="ui/assets/mapire_logo.svg" alt="Mapire logo" width="112" height="112" />
</p>

<h1 align="center">Mapire</h1>

<p align="center">
  <strong>Procedural map generator &amp; non-destructive VMF editor for Empires (Source Engine / SDK 2013)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/UI-PySide6%20%2B%20OpenGL%203.3-41CD52?logo=qt&logoColor=white" alt="PySide6 + OpenGL 3.3" />
  <img src="https://img.shields.io/badge/Engine-Source%20SDK%202013%20(Empires%202.39.4)-5C9CE6" alt="Source SDK 2013 Empires" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

**Mapire** is a deterministic, desktop-first map authoring suite for the Source Engine mod **Empires** (2.39.4, SDK 2013). Design strategic layouts in 2D, generate playable multi-biome terrain with real Source displacements and water, preview your map in a true-to-game OpenGL 3.3 viewport using Empires VTF textures and StudioMDL props, or load existing `.vmf` maps non-destructively via JSON sidecar overlays — then export Hammer-canonical VMF files and compile with VBSP, VVIS, VRAD, and automatic BSP asset packing.

> **Core design guarantees:**
> - **Deterministic:** identical project state and seed always produce the exact same terrain and layout.
> - **Preview = Export:** the heights you analyze and inspect in 2D/3D are the exact displacement heights written to VMF.
> - **Non-destructive VMF editing:** existing maps stay untouched on disk while edits live in a clean `.mapire.json` sidecar.

---

## Highlights

| Area | Capabilities |
| :--- | :--- |
| **5 Curated Landscapes** | **Canyon**, **Coast**, **Islands**, **Highlands**, and **Mesa** — each with tuned geomorphology, ecology, biome textures, atmosphere, and optional reflective Source water + 3D ocean/mountain skyboxes. |
| **2D Layout &amp; 3D Sculpting** | Place Brenodi Empire (BE) &amp; Northern Faction (NF) bases, resource nodes, flat build plots, sparse-spline main/side routes with soft curve bending, manual props, walkability toggles, and live terrain sculpt brushes. |
| **True-to-Game 3D &amp; 2D Preview** | Hardware-accelerated OpenGL 3.3 viewport reading native Source `.vtf` textures, skybox cubemaps, triplanar terrain blends, water reflections, and `.mdl` Empires props directly from your Empires install. |
| **Smart Random &amp; Symmetry** | Separate **Reroll Terrain** and **Layout + Terrain** generators with automated playability checks (connectivity, route slopes, dry pads, water ratio). Built-in live symmetry modes + 1-click **Fix Sym** (180° point, X/Y mirror, or 4-way straightening). |
| **Non-Destructive VMF Mode** | Open any existing `.vmf` map (including BSPSource decompiles), inspect brushes/displacements/entities with BVH-accelerated analysis, sculpt displacements, add procedural foliage/cover zones, and export a cleanly merged VMF. |
| **Textures &amp; Skyboxes** | 6 built-in biome texture presets, procedural blend sliders (slope, altitude, ground noise, road wear/tracks), VPK material browser, custom 360° equirectangular skybox creator, and batch texture presets. |
| **Analysis &amp; Verification** | Objective terrain and layout metrics (never arbitrary scores): route reachability, corridor width, vehicle slope bands, buildable area, sightline/exposure checks, seed-sweep Pareto comparison, and offline `.nav` verification tools. |
| **Compile &amp; BSP Packing** | One-click Hammer-canonical VMF export, VBSP/VVIS/VRAD compile pipeline (native on Windows or via Wine on Linux/macOS), and automatic BSP pakfile embedding for custom blends and skyboxes. |

---

## Quick Start

### 1. Set up the local environment

Run from the repository root (uses an isolated project-local virtual environment):

```bash
./terrain.sh --doctor        # Read-only environment check
./terrain.sh --setup-v2      # Create local venv and install dependencies
./terrain.sh                 # Launch Mapire desktop GUI (same as --gui)
```

Other launcher commands:

```bash
./terrain.sh --repair-v2     # Reinstall missing packages in place
./terrain.sh --version       # Show Mapire version and git commit
./terrain.sh --smoke-v2      # Run bounded offline release smoke check
./terrain.sh --legacy-gui    # Launch retained V1 GUI (requires --setup-legacy)
```

### 2. Direct Python launch (without launcher script)

```bash
pip install -r requirements.txt
python -m ui
```

### Requirements

- **Python:** 3.11+ (verified on Python 3.14)
- **Runtime packages:** `PySide6`, `numpy`, `Pillow`, `srctools` (`config/requirements.txt`)
- **Optional (for true-to-game preview &amp; compiling):** a local **Empires** Steam installation (`Empires/empires`), plus Source SDK 2013 compilers (`vbsp.exe`, `vvis.exe`, `vrad.exe`; Wine on Linux/macOS)

---

## Documentation (Wiki)

Full documentation lives in the [`wiki/`](wiki/Home.md) directory (also structured for direct publishing to the GitHub Wiki):

| Page | Description |
| :--- | :--- |
| [**Home**](wiki/Home.md) | Overview, workflow summary, and quick links |
| [**Getting Started**](wiki/Getting-Started.md) | Installation, environment setup, linking your Empires directory, and first map walkthrough |
| [**User Interface &amp; Controls**](wiki/User-Interface-and-Controls.md) | 2D/3D views, tool rail, keyboard shortcuts, symmetry, `Fix Sym`, and Expert mode |
| [**Landscapes, Water &amp; Randomizer**](wiki/Landscapes-and-Water.md) | All 5 landscape archetypes, Source water engine, 3D skybox rings, and smart random generation |
| [**Textures, Materials &amp; Skyboxes**](wiki/Textures-and-Skyboxes.md) | Biome presets, procedural blend look controls, VPK browser, batch tools, and custom 360° skyboxes |
| [**Non-Destructive VMF Editor**](wiki/VMF-Overlay-Editor.md) | Opening existing VMFs, `.mapire.json` sidecars, procedural zones, displacement sculpting, and merged export |
| [**Analysis &amp; Verification**](wiki/Analysis-and-Verification.md) | Layout/terrain metrics, walkability zones, sightlines, seed sweeps, and offline navmesh checks |
| [**Exporting &amp; Compiling**](wiki/Exporting-and-Compiling.md) | Starter VMF vs. Terrain VMF, VBSP/VVIS/VRAD, BSP pakfile embedding, and CLI tools |
| [**Architecture &amp; Development**](wiki/Architecture-and-Development.md) | Module boundaries (`core`, `source`, `ui`, `tools`), testing, and contribution guidelines |
| [**Known Limitations**](wiki/Known-Limitations.md) | Engine constraints, displacement budgets, and deliberate scope boundaries |
| [**Changelog**](wiki/Changelog.md) | Release history and major milestones |

---

## Project Structure

```text
core/       Pure-Python domain logic (project state, layouts, terrain, symmetry, analysis, scene BVH & overlays)
source/     Source Engine I/O (VMF writer/loader, displacements, water, entities, VTF/MDL readers, compiler, BSP pakfile)
ui/         PySide6 desktop application, OpenGL 3.3 viewport, 2D canvas, branding & panels
tools/      CLI utilities (map builds, navmesh checks, material probes, release packaging, screenshot capture)
config/     Runtime requirements, release metadata, material & skybox catalogs
examples/   Sample project files ready to open in Mapire
tests/      Automated pytest suite
wiki/       Full user & developer Wiki (GitHub Wiki-compatible)
```

---

## Running Tests

Install dev dependencies (`pytest`, `pytest-xdist`) and run the headless test suite:

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q -n 4
```

To run a single test module:

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_symmetry_fix.py -q
```

---

## License

Mapire is released under the [MIT License](LICENSE).
