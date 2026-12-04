# User Interface & Controls

Mapire uses a streamlined 3-column desktop layout designed for fast, distraction-free map authoring:

- **Left Tool Rail:** monochrome vector icons with clear text labels and shortcut badges (collapsible to icon-only mode).
- **Center Viewport:** single docked 36 px header bar for view switching (`Layout`, `Terrain`, `3D`), camera presets, overlays, snap, symmetry, and `Fix Sym`, plus a quiet Blender-style live tool hint bar at the bottom.
- **Right Inspector:** flat-sectioned controls for Landscape, Textures, Skybox, Analysis, and Build/Export — or VMF Inspector when working in Non-Destructive VMF mode.

---

## Viewport Modes

Switch between views using the header buttons or number keys:

| Key | Mode | Best For |
| :---: | :--- | :--- |
| `1` | **Layout 2D** | Placing bases, resources, build plots, routes, and checking strategic geometry |
| `2` | **Terrain 2D** | Inspecting true-to-game ground textures, contours, slopes, walkability zones, and sculpting |
| `3` | **3D View** | Hardware-accelerated OpenGL 3.3 preview with **In-Game** mode (VTF terrain, skybox cubemap, reflective water, 3D horizon, and StudioMDL props) and direct 3D editing |
| `F` | **Fit View** | Frame the entire map in the active viewport |

### 3D Camera Controls

- **Orbit / Look:** Left-drag ground (in Select tool) or `Alt` + Left-drag (in any tool); Right-drag + `WASD` / `Q` / `E` to fly (`Shift` fast)
- **Pan:** Middle-drag or `Shift` + Left-drag
- **Zoom &amp; Ground Snap:** Mouse wheel to zoom; press `G` to snap to ground/tank eye height
- **Camera Presets (`Overview ▾`):** jump directly to **Overview**, **BE Base**, **NF Base**, or adjust vertical exaggeration (`Height 1×`)

### Interactive 5-Mode Minimap

The inspector minimap tracks your active viewport rectangle (click or drag to pan instantly) and switches live between 5 analytical views — **Terrain**, **Topo** (256/1024 HU contours + water depth), **Slope** (`≤12°`, `12–25°`, `25–40°`, `>40°`), **Walkable**, and **Layout** — with an independent layout-marker toggle.

---

## Editor Tools & Keyboard Shortcuts

| Key | Tool | Action |
| :---: | :--- | :--- |
| `V` | **Select / Move** | Click to select, drag to move. For selected props, swap model or press `Del` to remove. |
| `B` | **BE Base** | Click to place or move the Brenodi Empire command base. |
| `N` | **NF Base** | Click to place or move the Northern Faction command base. |
| `R` | **Resource** | Click to place a resource node (refinery spot). |
| `P` | **Build Plot** | Click to place a flat build pad for barracks, vehicle factories, or outposts. |
| `O` | **Place Prop** | Click to place a tree, rock, or bush snapped to terrain. Use `[` / `]` to rotate ±15°. |
| `M` | **Main Route** | Click a base, resource, or route to start, then click waypoints or drag freehand. |
| `S` | **Side Route** | Same as Main Route, for narrower flanking corridors. |
| `C` | **Curve Route** | Drag any route segment to bend it smoothly with sparse spline handles. `[` / `]` adjusts bend radius. |
| `Z` | **Walkability Zone** | Click a colored raised plateau to toggle between **Walkable (green)** and **Blocked (red)**. |
| `T` | **Sculpt Terrain** | Drag directly on the terrain to raise, lower, flatten, or smooth. `[` / `]` adjusts brush size. |
| `L` | **Measure / Sightline** | Drag between two points to measure distance, elevation delta, max slope, and line-of-sight occlusion. |
| `X` | **Delete** | Click any resource, build plot, prop, junction, or route to delete it. |
| `Esc` | **Cancel / Reset** | Cancels an in-progress stroke or returns to **Select**. |

### Global Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | New / Open / Save / Save As |
| `Ctrl+Z` | Undo (all layout, sculpt, randomizer, and symmetry actions are atomic) |
| `Ctrl+Shift+Z` or `Ctrl+Y` | Redo |
| `Ctrl+Shift+M` | **Fix Symmetry** |
| `Ctrl+Shift+P` | Toggle Props visibility |
| `Ctrl+Shift+B` | Toggle 3D Skybox overlay visibility |
| `Ctrl+E` | Toggle **Expert Mode** |
| `F1` | Open the built-in **Help → Controls &amp; Tools Guide…** |

---

## Live Symmetry & `Fix Sym`

Empires maps rely on balanced geometry between Brenodi Empire (BE) and Northern Faction (NF). Mapire provides two complementary tools in both the 2D and 3D viewport headers:

### Live Symmetry (`Sym`)

While placing or moving bases, resources, routes, build plots, props, or sculpt strokes, live symmetry mirrors your edits in real time:

- **Off** — free asymmetric editing
- **Point 180° (`POINT_180`)** — rotational symmetry around the map center (ideal for Canyon, Islands, Highlands, Mesa)
- **Mirror X (`MIRROR_X`)** / **Mirror Y (`MIRROR_Y`)** — bilateral reflection across an axis (ideal for Coast)
- **4-Way (`QUAD_XY`)** — simultaneous X and Y mirror symmetry

### One-Click Symmetry Repair (`Fix Sym ▾` / `Ctrl+Shift+M`)

If an existing layout has drifted or was edited asymmetrically, **Fix Sym** measures exact asymmetry across bases, resources, junctions, routes (including spline control points and widths), build plots, manual props, sculpt strokes, and walkability overrides, then repairs the map in a single atomic Undo step:

- **Balance Both (default):** pairs matching features and snaps them to their exact symmetric midpoint while preserving center/axis nodes and single-sided additions.
- **Straighten 4-Way (`↔ X + ↕ Y`):** aligns bases onto the primary axis and enforces full 4-way mirror symmetry.
- **Mirror BE → NF / Mirror NF → BE:** mirrors one faction's half-space cleanly onto the other while keeping crossing routes intact.

`Fix Sym` is **idempotent** (running it twice is a no-op).

---

## Simple Mode vs. Expert Mode (`Ctrl+E`)

- **Simple Mode (default):** landscape preset, size and height, vegetation, layout generator, sky, textures, export and compile.
- **Expert Mode (`Ctrl+E`):** keeps the preset and the layout generator (plus the Barracks-spot and +50% income options) and replaces the sliders with every raw setting, grouped by vegetation, map, routes, ground, walls and checks. Settings the chosen landscape does not use are hidden. It also unlocks the **Expert** menu: terrain-only VMF export, VMF geometry diagnostics, minimap export, QA scenarios and VBSP-only compiles.

### Match start

**Start tickets** (default 400) and **Start resources** (default 1000) set what each team starts the match with. Both teams always get the same amount.

### Vegetation & props

| Control | Effect |
|---|---|
| **All props** | Overall amount; *None* removes every generated prop. |
| **Trees** | Woods on plateaus, map edges and as a narrow line along walls and shores. |
| **Bushes** | Undergrowth and meadow bushes; vehicles drive through them. |
| **Rocks** | Rocks at cliff faces and wall feet. |
| **Field trees** | Single trees and pairs spread loosely over the driving area, fair for both teams. Routes and build pads stay free. |

The sliders only add or remove props; they never re-roll the rest. A generated map updates by itself after each change.

---

**Next:** [Landscapes, Water & Randomizer](Landscapes-and-Water.md)
