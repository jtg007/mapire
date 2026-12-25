<div align="center">
  <img src="omni/packaging/mapire.svg" alt="Mapire logo" width="88" height="88" />

  <h1>Mapire</h1>

  <p>
    <strong>A modern Source Engine map editor for <em>Empires</em> — brushwork, sculpted landscapes, live tank playtest, and 1-click <code>.bsp</code> compiling in one fast native app.</strong>
  </p>

  <p>
    <a href="https://github.com/jtg007/mapire/releases">
      <img src="https://img.shields.io/badge/Beta-v3.0.0--beta.1-E67E22?style=for-the-badge" alt="Mapire v3.0.0-beta.1" />
    </a>
    <a href="https://github.com/jtg007/mapire/releases">
      <img src="https://img.shields.io/badge/Windows_x64-Download-0078D6?style=for-the-badge&amp;logo=windows&amp;logoColor=white" alt="Download for Windows x64" />
    </a>
    <a href="https://github.com/jtg007/mapire/releases">
      <img src="https://img.shields.io/badge/Linux_x86__64-AppImage-FCC624?style=for-the-badge&amp;logo=linux&amp;logoColor=black" alt="Download Linux AppImage" />
    </a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Rust-2024%20(1.95%2B)-DEA584?style=flat-square&amp;logo=rust&amp;logoColor=black" alt="Rust 2024" />
    <img src="https://img.shields.io/badge/Renderer-wgpu%20%2B%20egui-41CD52?style=flat-square" alt="wgpu + egui" />
    <img src="https://img.shields.io/badge/Game-Empires%20(Source%20SDK%202013)-5C9CE6?style=flat-square" alt="Empires Source SDK 2013" />
    <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux-555555?style=flat-square" alt="Windows and Linux" />
    <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" />
  </p>

  <p>
    <a href="#download">Download</a> &nbsp;·&nbsp;
    <a href="#in-action">In Action</a> &nbsp;·&nbsp;
    <a href="#how-it-works">How It Works</a> &nbsp;·&nbsp;
    <a href="#features">Features</a> &nbsp;·&nbsp;
    <a href="#mcp-integration-optional">AI / MCP</a> &nbsp;·&nbsp;
    <a href="#build-from-source">Build from Source</a>
  </p>
</div>

<br />

<p align="center">
  <img src="docs/screenshots/mapire-3-hero.jpg" alt="Mapire 3 native Rust and wgpu studio editing an Alpine Mountain Fortress battlefield for Empires with snow-capped cliffs, pine forests, NF Barracks, NF Command Vehicle selected with 3D RGB gizmo, live 3D model preview FGD inspector, and 1-click Play compiling" width="100%" />
  <br />
  <sub><strong>Mapire 3</strong> — Native Rust + <code>wgpu</code> studio editing an <em>Empires</em> Alpine battlefield: live 3D model preview &amp; FGD inspector, RGB transform gizmo, custom skyboxes, real-time 64-player vehicle/edict budget (<code>HEALTHY</code>), and 1-click <strong>Play (F9)</strong>.</sub>
</p>

<br />

## What Is Mapire?

**Mapire** is a free, open-source desktop map studio built specifically for **Empires** (Source SDK 2013) on **Windows** and **Linux**.

- **Everything in one studio:** Build sealed brushwork and bunkers, generate or sculpt 6-biome displacement landscapes, drag live 1-stroke rivers and roads, or open existing `.vmf` / `.bsp` maps without touching the originals.
- **Built around Empires:** Live 64-player edict &amp; vehicle budget, Commander build-grid checks, 13 Empires &amp; bot zones, 1024px sector minimaps, and in-editor **Walk / Vehicle Playtest** before you ever compile.
- **Native &amp; self-contained:** Rewritten from scratch in **Rust + `wgpu`** (`omni/`) — fast startup, hardware-accelerated 3D + 4-View rendering, crash-safe autosave, and built-in **VBSP / VVIS / VRAD (`++`)** compiling with automatic BSP asset packing.

> [!NOTE]
> **v3.0.0-beta.1** is the first public beta of the native Mapire 3 studio. It installs cleanly alongside Mapire 2 (`Mapire 3` folder on Windows) and is available in **English** and **German**.

---

## In Action

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <img src="docs/screenshots/mapire-3-minimap.jpg" alt="1024px Empires Minimap Editor with A1-D4 sector grid, contour relief, faction bases, and 1-click FastDL export" width="100%" />
      <br />
      <sub><strong>1024px Empires Minimap &amp; FastDL</strong> — Cartographic sector grid, contour relief, map config/briefing, and atomic <code>.bsp.bz2</code> release bundles.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <img src="docs/screenshots/mapire-3-playtest.jpg" alt="In-editor BE Heavy Tank playtest driving through a sunlit river ford with live speed, slope, belly clearance, and water depth HUD" width="100%" />
      <br />
      <sub><strong>Zero-Compile Vehicle Playtest (<code>Shift+F5</code>)</strong> — Drive all 14 Empires vehicles over roads, slopes, and river fords with live suspension &amp; water-depth telemetry.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <img src="docs/screenshots/mapire-3-lighting-io.jpg" alt="Dusk real-time point lighting, 3D visual Entity I/O arrow OnPressed to Open, inline I/O Editor and Simulator, and FGD Inspector" width="100%" />
      <br />
      <sub><strong>Real-Time Lighting &amp; Visual 3D Entity I/O</strong> — Preview Dusk/Noon lighting and GPU point lights while wiring &amp; simulating Source Entity I/O live in 3D.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <img src="docs/screenshots/mapire-3-luxel-grid.jpg" alt="Inline Face Edit Sheet with smoothing groups, 64p lightmap optimization, and live 3D VRAD Luxel Grid overlay on concrete brushwork" width="100%" />
      <br />
      <sub><strong>Face Edit (<code>Shift+A</code>) &amp; 3D VRAD Luxel Grid</strong> — Inspect lightmap density directly on brushwork, tune smoothing groups, and nodraw hidden faces in 1 click.</sub>
    </td>
  </tr>
</table>

---

## Download

No Rust or Python installation needed — grab a standalone build from GitHub Releases:

> **[Download Mapire v3.0.0-beta.1 on GitHub →](https://github.com/jtg007/mapire/releases)**

| Platform | File | Best for… |
| :--- | :--- | :--- |
| **Windows x64** | **`Mapire-3.0.0-beta.1-windows-x64-setup.exe`** | **Recommended.** Per-user installer (no admin rights needed), Start Menu shortcut, optional Desktop icon, and *"Open with"* for `.vmf` files. |
| **Windows x64** | **`Mapire-3.0.0-beta.1-windows-x64-portable.zip`** | Portable ZIP — extract anywhere and launch `mapire.exe`. |
| **Linux x86_64** | **`Mapire-3.0.0-beta.1-linux-x86_64.AppImage`** | **Recommended.** Single executable for Ubuntu 22.04+ / Mint 21+, Debian 12+, Fedora, Arch, and SteamOS. |
| **Linux x86_64** | **`Mapire-3.0.0-beta.1-linux-x64.tar.gz`** | Plain archive with `mapire`, `mapire-cli`, and license files. |

> [!TIP]
> **Automatic Steam detection:** On first start, Mapire locates your local **Empires** Steam installation and available map compilers automatically, and lets you choose between **Mapire** and **Hammer** keybindings. Empires is only needed for game textures/models, compiling, and launching the game — offline editing works without it.

<details>
<summary>Windows SmartScreen, Linux AppImage &amp; CLI notes</summary>
<br />

- **Windows SmartScreen:** Builds are currently unsigned open-source releases. If Windows shows *"Windows protected your PC"*, click **More info → Run anyway**.
- **Linux AppImage:** Right-click the `.AppImage` → **Properties → Permissions** → enable **"Allow executing file as program"**, then double-click it (or run `chmod +x Mapire-*-linux-x86_64.AppImage && ./Mapire-*-linux-x86_64.AppImage`). On distros without FUSE 2, pass `--appimage-extract-and-run` or use the `.tar.gz`.
- **Command Line:** Every bundle includes `mapire-cli` (`mapire-cli --help`). The Linux AppImage also forwards `run`, `status`, `export`, `import`, `mcp`, `--help`, and `--version` directly to `mapire-cli`.
- **Checksums &amp; Licenses:** Every release includes `SHA256SUMS.txt` and `THIRD-PARTY-LICENSES.txt`.

</details>

---

## How It Works

1. **Start or Import** — Pick a flat canvas, generate a starter battlefield (**Highlands**, **Alpine**, **Canyon**, **Coast**, **Islands**, or **Mesa**), or open any existing `.vmf` / `.bsp` non-destructively.
2. **Build &amp; Sculpt** — Create brushwork (`B`), cut openings, edit faces &amp; Entity I/O, sculpt hills, paint `WorldVertexTransition` textures, or drag live **River** and **Road** strokes with automatic VIS-blocker updates.
3. **Test Live** — Drop into **Walk (`F5`)**, **Vehicle (`Shift+F5`)**, or **Commander (`F6`)** playtest directly in the viewport to check tank clearances, slopes, and river fords — and fix leaks or FGD issues in 1 click.
4. **Compile &amp; Ship (`F9`)** — Run **VBSP / VVIS / VRAD** (or **`++` compilers**), auto-pack custom textures/models/skyboxes into the `.bsp`, render a 1024px Empires minimap, and export FastDL `.bsp.bz2`.

---

## Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Brushwork, CSG &amp; Entity I/O</h3>
      Block, Arch, Polygon, Extrude, 2-Point Clip, Hollow, Stamp Openings, Vertex Snap, Quad-View drafting, Face Edit &amp; 3D Luxel Grid, SmartEdit FGD Inspector, visual 3D Entity I/O wiring &amp; simulator, and <code>func_instance</code> support.
    </td>
    <td width="50%" valign="top">
      <h3>Landscapes, Rivers, Roads &amp; 3D Skyboxes</h3>
      6 terrain archetypes, heightmap import, 1-stroke <strong>River</strong> carving with even 60° valley sides, seamless track-bench <strong>Roads</strong>, Source water with 7-face cubemaps, 3D skybox mountain rings, and a 360° HDR/LDR panorama importer.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Real-Time Viewport &amp; In-Editor Playtest</h3>
      <code>wgpu</code> 3D renderer (Vulkan / DX12 / OpenGL) with sun shadows, native <code>.vtf</code> &amp; blend shaders, <code>.mdl</code> props, per-pixel Z-Cutaway, 3D-Chalk notes (<code>M</code>), and live <strong>Infantry / 14-Vehicle / Commander</strong> playtest.
    </td>
    <td width="50%" valign="top">
      <h3>Empires 2.39 Tactics, Minimap &amp; Checks</h3>
      Commander build-grid heatmaps, <strong>13 Empires &amp; Bot Zones</strong>, symmetry &amp; economy checks, 3D voxel leak radar, <code>.phy</code> collision ghosts, BVH spawn-stuck detection, and an interactive <strong>1024px Minimap Editor</strong>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Asset Pipeline, Propper++ &amp; BSP Rescue</h3>
      Blender <code>.mprefab</code> &amp; <code>.glb</code> StudioMDL import, 1-click <strong>Propper++</strong> brush-to-prop baking, True-Scale <code>.mdl</code>/<code>.phy</code> rebaking, PBR / <code>$ssbump</code> material builder, built-in BSP decompiler &amp; rescue, and FastDL <code>.bsp.bz2</code>.
    </td>
    <td width="50%" valign="top">
      <h3>Safe &amp; Deterministic Architecture</h3>
      All edits flow through one atomic Undo/Redo command list (<code>f64</code> + <code>libm</code> math). Original <code>.vmf</code> files are never modified; <code>.mapire</code> projects use atomic saves and sub-second crash autosave recovery.
    </td>
  </tr>
</table>

---

## MCP Integration (Optional)

Mapire does **not** bundle or require any AI service. If you want to connect an external MCP client (such as Antigravity, Claude Code, Codex, or Cursor), `mapire-cli mcp` exposes a lean **8-tool MCP server** (`overview`, `find`, `describe`, `apply`, `file`, `play`, `look`, `check`):

- **Human-in-the-loop Ghost Preview:** External agents stage edits as translucent cyan ghosts inside the live viewport — nothing changes in your map until you click **Accept**, and every accepted batch is 1 atomic `Ctrl+Z` step.
- **3D Chalk (`M`) &amp; Visual QA:** Mark spots in 3D for an agent to inspect, and capture 4-panel contact sheets directly from the `wgpu` renderer.

```bash
mapire-cli mcp --project my_map.mapire
```

---

## Build from Source

Requires **Rust 1.95+** (`edition = "2024"`) on **Windows** or **Linux**:

```bash
cd omni
cargo run --release --bin mapire          # Launch the GUI
cargo run --release --bin mapire-cli -- --help
```

Build a release folder (`mapire`, `mapire-cli`, `LICENSE.txt`, `THIRD-PARTY-LICENSES.txt`) or run the full verification suite:

```bash
cd omni
cargo xtask dist                          # Outputs omni/target/dist/Mapire-*-<os>-x64/
cargo xtask check                         # Arch, line limits, fmt, clippy, tests & license audit
```

---

## Migrating from Mapire 2

Have existing Mapire 2 `.tgv2.json` projects? Convert them into complete `.vmf` maps (terrain, bases, props, roads, lighting, and custom materials) and import them straight into Mapire 3:

```bash
python -m tools.export_omni_map my_map.tgv2.json
mapire-cli import my_map_omni.vmf my_map.mapire
```

<details>
<summary>Legacy Mapire 2.3 (Python / PySide6) &amp; Repository Layout</summary>
<br />

The previous Python 3.11+ / PySide6 edition (`core/`, `source/`, `ui/`, `native/`, `tools/`) and its **[Wiki](wiki/Home.md)** / **[Changelog](wiki/Changelog.md)** remain in this repository for existing workflows.

```bash
# Linux (Ubuntu / Mint / Debian: sudo apt install python3-venv libxcb-cursor0)
./terrain.sh --setup-v2
./terrain.sh --doctor
./terrain.sh --repair-v2
./terrain.sh

# Windows (PowerShell) or direct Python
.\terrain.ps1 -Setup && .\terrain.ps1
python -m ui
```

```text
omni/       Mapire 3 native Rust + wgpu workspace (10 crates, xtask, Windows/Linux packaging)
core/       Legacy Mapire 2.3 domain logic
source/     Legacy Mapire 2.3 Source Engine I/O & compiler bridge
ui/         Legacy Mapire 2.3 PySide6 + OpenGL 3.3 desktop app
tools/      Migration (export_omni_map.py) & release utilities
wiki/       Documentation & Changelog
```

</details>

---

## License

Released under the [MIT License](LICENSE). *Empires*, *Source*, and *Hammer* belong to their respective owners; Mapire is an independent community project.
