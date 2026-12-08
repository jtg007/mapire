# Non-Destructive VMF Editor

In addition to generating new maps from scratch, Mapire can open **any existing Empires `.vmf` file** — including hand-built Hammer maps and BSPSource decompiles — for inspection, true-to-game 2D/3D preview, displacement sculpting, procedural prop/cover painting, Empires &amp; Bot zone authoring, and entity editing, all **without modifying your original VMF file**.

---

## How Non-Destructive Sidecar Overlays Work

1. Open a VMF via **File → Open VMF Scene (Non-Destructive Overlay)…** (loaded asynchronously on a background worker so the UI stays responsive).
2. Mapire parses world brushes, detail brushes, displacements, entities, props, and 3D skyboxes via `srctools` (automatically filtering out `sky_camera` skybox shells so they do not pollute map bounds).
3. All edits you make in Mapire — moved/added/deleted entities, sculpted displacement deltas, road routes, procedural foliage zones, and Empires/Bot map zones — are stored in a companion UTF-8 JSON sidecar next to the map (`<mapname>.mapire.json`), written atomically with cross-platform Windows lock retry. Your original `.vmf` remains byte-for-byte untouched on disk.
4. Mapire tracks the **SHA-256 hash** of the base VMF and reconciles entity overrides by **Hammer ID**:
   - If you later edit the base VMF in Hammer or re-decompile it, Mapire detects the hash change and safely skips any orphaned Hammer IDs with a clear warning instead of corrupting your map.
5. When you are ready to build or hand off to Hammer, use **File → Export VMF Scene (_mapire.vmf)…** (or compile directly inside Mapire) to write a clean, deterministic merged `.vmf` (refusing to overwrite the original source `.vmf`).

---

## True-to-Game 2D &amp; 3D Inspection

When a VMF scene is open, Mapire renders it with full visual parity across both views:

- **2D Top-Down Renderer (`ui/vmf_topdown_renderer.py`):** crisp orthographic rendering of brushes, displacements, water, zones, and entities with toggleable **Inspection Layers** (clips, triggers, nodraw, commander restriction zones, bot navigation zones, spawns, resources, and capture points).
- **3D OpenGL Viewport:** loads real VTF materials and StudioMDL models from your Empires directory and companion `.bsp` pakfiles (with clearly marked fallback boxes if a custom model cannot be found), plus live **Walk / Drive Playtest (`F5` / `Shift+F5`)** directly on the VMF's 3D BVH mesh.
- **BVH-Accelerated Scene Analysis:** runs 3D raycasts, heightfield extraction, slope bands, sightline checks (`L`), Empires 2.39 **Build Check (`H`)** with 3D obstruction testing, and **Artillery Range (`Y`)** across arbitrary brush + displacement geometry.

---

## Editing Features in VMF Mode

### 1. 13 Empires &amp; Bot Map Zones (`Z` — Box &amp; Concave Polygon)

Draw non-destructive invisible World Clips, Empires gameplay brush entities, and Bot Navigation zones directly in 2D or 3D onto any brush or displacement map — persisted in `<mapname>.mapire.json` and exported cleanly into the `mapire_block_zones` visgroup:

| Category | Zone Types | Exported Source Material / Entity |
| :--- | :--- | :--- |
| **World Clips** *(0 entity cost)* | **Block All (Clip)**, **Player Clip (Infantry)**, **Block Bullets (Solid)** | `tools/toolsclip`, `tools/toolsplayerclip`, `tools/toolsblockbullets` |
| **Empires Brush Entities** | **Comm No-Build**, **Eng No-Build**, **No Mines**, **Infantry Restrict**, **Kill / Hazard**, **Vehicle Repair**, **Vehicle Spawn** | `emp_comm_restrict`, `emp_eng_restrict`, `emp_mine_restrict`, `emp_infantry_restrict`, `trigger_hurt` (damage chip), `emp_vehicle_repair_brush`, `emp_vehicle_spawn_brush` (`tools/toolstrigger`) |
| **Bot Navigation Zones** | **Bot Avoid**, **Bot Prefer**, **Bot Block** | `func_nav_avoid`, `func_nav_prefer`, `func_nav_blocker` (`tools/toolstrigger`, team-scoped `All` / `BE` / `NF`) |

- **Shapes (`Box` &amp; `Poly`):** Left-drag rectangular **Box** volumes or click arbitrary **concave Polygons** (L-shapes, U-shapes, angled flanks — `Enter` or double-click to finish, right-click to undo last vertex). Concave polygons are automatically decomposed into minimal convex inward-wound brushes for VBSP (works identically for CW and CCW clicks).
- **Vertical Span (`Roof → Sky` vs. `Full Height`):**
  - **Roof → Sky** *(default)* starts `16 HU` below the clicked/sampled roof or floor surface so blocking a building roof leaves interior rooms beneath walkable.
  - **Full Height** seals from the map floor to the map ceiling.
  - All zone coordinates are automatically clamped within Source VBSP's safe `±16288 HU` bounds so zones near extreme map heights never trigger out-of-range brush errors.
- **Removal &amp; Undo:** Switch to `Unblock (-)` to click-remove any Mapire zone, or select a zone in `Select (V)` and press `Del` / `X` (`Ctrl+Z` undoes cleanly).

### 2. Entity &amp; Prop Overrides (`O`, `B`, `N`, `R`, `V`)
- Select, move, rotate, or non-destructively hide/delete existing props and supported Empires entities directly in 2D or 3D.
- Add new manual props (`O`, with live 3D StudioMDL placement ghosts), `emp_imp_commander` (`B`), `emp_nf_commander` (`N`), and linked `emp_resource_point` + prop pairs (`R`) snapped cleanly onto underlying brush or displacement surfaces.

### 3. Displacement Sculpting, Build Plots &amp; Road Routes (`T`, `P`, `M`/`S`)
- Sculpt existing VMF displacements directly with raise, lower, flatten, and smooth brushes; vertex deltas are stored cleanly in the sidecar and stitched seamlessly across shared displacement edges on merged export.
- Flatten smooth circular build pads (`P`) or trace road routes (`M` / `S`) that export as aligned `info_overlay` strips &amp; displacement blend paths.

### 4. Procedural Foliage &amp; Cover Zones
Paint polygonal **Procedural Zones** onto any part of an existing VMF to populate natural cover automatically while respecting underlying slopes, surfaces, and exclusion margins. Five built-in zone rule presets are included:

| Preset | Purpose |
| :--- | :--- |
| **Temperate Forest &amp; Cover** | Mixed temperate trees, undergrowth, and natural flank cover |
| **Tropical Palms &amp; Ferns** | Palm clusters and tropical foliage for beaches and islands |
| **Coastal Trees &amp; Rocks** | Maritime pines, coastal boulders, and headland cover |
| **Infantry Shrub &amp; Boulder Cover** | Low infantry cover along lanes and sightline breaks |
| **Rocky Cover / Boulders** | Boulder clusters and cliff-foot rock cover |

---

## Diagnostics, Compile &amp; Delta Verification

Mapire reports non-fatal structural findings clearly in the **VMF Inspector** panel:
- Skipped micro-brushes (`< 1 HU`, common in BSPSource decompiles)
- Skipped degenerate/collinear faces
- Presence of Power-4 displacements (flagged as a warning for Empires server compatibility)
- Detected `func_instance` references
- Missing `.mdl` assets (rendered as labeled fallback boxes)
- Filtered 3D skybox solids/entities around `sky_camera`

When compiling a merged VMF via `python -m source.compiler` (or `--baseline-vmf`), Mapire also supports automated **VBSP compile-delta regression checking** (`source/vmf_scene/compile_delta.py`) comparing the untouched baseline VMF against your overlay export.

---

**Next:** [Analysis & Verification](Analysis-and-Verification.md)
