# Welcome to the Mapire Wiki

**Mapire** is a procedural map generator and non-destructive VMF editor built specifically for **Empires** (Source Engine / SDK 2013, version 2.39.4).

Whether you are building a brand-new symmetric Empires battlefield from scratch or refining an existing `.vmf` map without touching the original file, Mapire guides you from 2D strategic layout to true-to-game 3D preview and compiled `.bsp` output.

---

## End-to-End Workflow

```text
1. Layout (2D)          Place BE/NF bases, resources, build plots, routes & props (with Symmetry / Fix Sym)
        ↓
2. Generate Terrain     Pick one of 5 curated landscapes (Canyon, Coast, Islands, Highlands, Mesa) + seed
        ↓
3. Refine & Preview     Sculpt terrain, tune textures/skybox, inspect in True-to-Game OpenGL 3.3 (VTF + MDL)
        ↓
4. Analyze              Check reachability, vehicle slope bands, walkability zones, sightlines & seed sweeps
        ↓
5. Export & Compile     Write Hammer-canonical VMF → compile VBSP / VVIS / VRAD → auto-pack custom assets
```

For existing maps, switch to the **[Non-Destructive VMF Editor](VMF-Overlay-Editor.md)** workflow: open any `.vmf` directly, store edits in a `.mapire.json` sidecar, inspect geometry/entities, sculpt displacements or add foliage zones, and export a cleanly merged VMF.

---

## Core Design Principles

- **Deterministic generation:** The same project file and seed always produce the exact same heightfield, layout, and prop placement.
- **Preview equals export:** The heights analyzed in 2D and rendered in 3D are the exact displacement heights written into the VMF — no lossy intermediate resampling.
- **Measurements over scores:** Analysis panels report verifiable geometric metrics (distances, slope percentages, reachability, buildable area) rather than opaque quality scores.
- **Non-destructive by default:** Existing VMFs are never overwritten in place; edits are tracked in sidecar files and applied on merged export.

---

## Wiki Contents

| Section | What You Will Find |
| :--- | :--- |
| [**Getting Started**](Getting-Started.md) | System requirements, setup commands, linking your Empires game directory, and a 5-minute walkthrough |
| [**User Interface & Controls**](User-Interface-and-Controls.md) | 2D/3D viewport modes, tool rail, keyboard shortcuts, symmetry modes, `Fix Sym`, and Expert mode |
| [**Landscapes, Water & Randomizer**](Landscapes-and-Water.md) | The 5 landscape archetypes, Source water engine, 3D skybox rings, and smart random generation |
| [**Textures, Materials & Skyboxes**](Textures-and-Skyboxes.md) | Biome texture presets, procedural blend look controls, VPK material browser, and custom 360° skyboxes |
| [**Non-Destructive VMF Editor**](VMF-Overlay-Editor.md) | Loading VMFs, `.mapire.json` sidecars, procedural cover zones, displacement sculpting, and merged export |
| [**Analysis & Verification**](Analysis-and-Verification.md) | Layout/terrain analysis, walkability zones, sightlines, seed sweeps, and offline `.nav` verification |
| [**Exporting & Compiling**](Exporting-and-Compiling.md) | Starter VMF vs. Terrain VMF, VBSP/VVIS/VRAD compile pipeline, BSP pakfile packing, and CLI tools |
| [**Architecture & Development**](Architecture-and-Development.md) | Codebase structure (`core`, `source`, `ui`, `tools`), testing, and contributing |
| [**Known Limitations**](Known-Limitations.md) | Source/Empires engine limits, displacement budgets, and explicit scope boundaries |
| [**Changelog**](Changelog.md) | Version history and major milestones |

---

> **Tip for GitHub Wiki publishing:** Every file in this `wiki/` directory uses GitHub Wiki-compatible filenames (`Home.md`, `_Sidebar.md`, and hyphenated page names), so you can copy or push this directory directly into your repository's `.wiki.git` remote.
