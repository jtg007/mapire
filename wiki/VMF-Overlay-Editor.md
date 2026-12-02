# Non-Destructive VMF Editor

In addition to generating new maps from scratch, Mapire can open **any existing Empires `.vmf` file** — including hand-built Hammer maps and BSPSource decompiles — for inspection, true-to-game 2D/3D preview, displacement sculpting, procedural prop/cover painting, and entity editing, all **without modifying your original VMF file**.

---

## How Non-Destructive Sidecar Overlays Work

1. Open a VMF via **File → Open VMF Scene (Non-Destructive Overlay)…**
2. Mapire parses world brushes, detail brushes, displacements, entities, props, and 3D skyboxes (automatically filtering out `sky_camera` skybox shells so they do not pollute map bounds).
3. All edits you make in Mapire are stored in a companion JSON sidecar next to the map (`<mapname>.mapire.json`) — your base `.vmf` remains untouched on disk.
4. Mapire tracks the **SHA-256 hash** of the base VMF and reconciles entity overrides by **Hammer ID**:
   - If you later edit the base VMF in Hammer or re-decompile it, Mapire detects the hash change and safely skips any orphaned Hammer IDs with a clear warning instead of corrupting your map.
5. When you are ready to build or hand off to Hammer, use **File → Export VMF Scene (_mapire.vmf)…** to write a clean new `.vmf` combining the base map and your sidecar edits.

---

## True-to-Game 2D &amp; 3D Inspection

When a VMF scene is open, Mapire renders it with full visual parity across both views:

- **2D Top-Down Renderer (`ui/vmf_topdown_renderer.py`):** crisp orthographic rendering of brushes, displacements, water, and entities with toggleable **Inspection Layers** (clips, triggers, nodraw, commander restriction zones, spawns, resources, and capture points).
- **3D OpenGL Viewport:** loads real VTF materials and StudioMDL models from your Empires directory and companion `.bsp` pakfiles (with clearly marked fallback boxes if a custom model cannot be found).
- **BVH-Accelerated Scene Analysis:** runs raycasts, heightfield extraction, slope bands, and sightline checks across arbitrary brush + displacement geometry.

---

## Editing Features in VMF Mode

### 1. Entity &amp; Prop Overrides
- Select, move, rotate, or delete existing props and supported Empires entities directly in 2D or 3D.
- Add new manual props snapped cleanly onto underlying brush or displacement surfaces.

### 2. Displacement Sculpting
- Sculpt existing VMF displacements directly with Mapire's raise, lower, flatten, and smooth brushes.
- Vertex deltas are stored cleanly in the sidecar and stitched seamlessly across shared displacement edges on merged export.

### 3. Procedural Foliage &amp; Cover Zones
Paint polygonal **Procedural Zones** onto any part of an existing VMF to populate natural cover automatically while respecting underlying slopes, surfaces, and exclusion margins. Five built-in zone rule presets are included:

| Preset | Purpose |
| :--- | :--- |
| **Temperate Forest &amp; Cover** | Mixed temperate trees, undergrowth, and natural flank cover |
| **Tropical Palms &amp; Ferns** | Palm clusters and tropical foliage for beaches and islands |
| **Coastal Trees &amp; Rocks** | Maritime pines, coastal boulders, and headland cover |
| **Infantry Shrub &amp; Boulder Cover** | Low infantry cover along lanes and sightline breaks |
| **Rocky Cover / Boulders** | Boulder clusters and cliff-foot rock cover |

---

## Diagnostics &amp; Warnings

Mapire reports non-fatal structural findings clearly in the **VMF Inspector** panel:
- Skipped micro-brushes (`< 1 HU`, common in BSPSource decompiles)
- Skipped degenerate/collinear faces
- Presence of Power-4 displacements (flagged as a warning for Empires server compatibility)
- Detected `func_instance` references
- Missing `.mdl` assets (rendered as labeled fallback boxes)
- Filtered 3D skybox solids/entities around `sky_camera`

---

**Next:** [Analysis & Verification](Analysis-and-Verification.md)
