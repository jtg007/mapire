# User Interface & Controls

Mapire uses a streamlined 3-column desktop layout designed for fast, distraction-free map authoring:

- **Left Tool Rail:** monochrome vector icons with clear text labels and shortcut badges (collapsible to icon-only mode).
- **Center Viewport:** single docked 36 px header bar for view switching (`Layout`, `Terrain`, `3D`), camera presets, overlays, snap, symmetry, and `Fix Sym`, plus a docked bottom **Studio Context Bar** (`ui/selection_context_bar.py` + `ui/tool_options_bar.py` — showing tool options or inline selection inspectors + `Duplicate`, `Mirror / Sync Sym`, `Focus Camera`, and contextual `Delete`) directly above the live tool hint bar.
- **Right Inspector &amp; Pinned Minimap Dock:** flat-sectioned controls for Landscape, Textures, Skybox, Analysis, and Build/Export (or VMF Inspector in Non-Destructive VMF mode) above a permanently visible, resizable, collapsible/undockable **Minimap Panel** (`Ctrl+M`).

---

## Viewport Modes

Switch between views using the header buttons or number keys:

| Key | Mode | Best For |
| :---: | :--- | :--- |
| `1` | **Layout 2D** | Placing bases, resources, build plots, routes, and checking strategic geometry |
| `2` | **Terrain 2D** | Inspecting true-to-game ground textures, contours, slopes, walkability zones, and sculpting |
| `3` | **3D View** | Hardware-accelerated OpenGL 3.3 preview with **In-Game** mode (VTF terrain, skybox cubemap, reflective water, 3D horizon, and StudioMDL props) and direct 3D editing |
| `F` | **Fit View** | Frame the entire map in the active viewport |

### 3D Camera Controls &amp; Playtest Mode

- **Orbit / Look:** Left-drag ground (in Select tool) or `Alt` + Left-drag (in any tool); Right-drag + `WASD` / `Q` / `E` to fly (`Shift` fast)
- **Pan:** Middle-drag or `Shift` + Left-drag
- **Zoom &amp; Ground Snap:** Mouse wheel to zoom; press `G` to snap to ground/tank eye height
- **Camera Presets (`Overview ▾`):** jump directly to **Overview**, **BE Base**, **NF Base**, or adjust vertical exaggeration (`Height 1×`); toggle **Sun Shadows**, **Grass Preview**, and **Wireframe** in the 3D Overlays popover
- **Walk / Drive Playtest (`F5` / `Shift+F5`):** switch into live infantry walking (`F5`) or test-drive all 14 official BE &amp; NF Empires vehicles (`Shift+F5`, swap vehicles via the 3D header dropdown or `[` / `]`, `R` to unstuck, `Esc` to restore your editor camera)

### Pinned Interactive 5-Mode Minimap (`Ctrl+M`)

The pinned right-hand minimap dock (`View → Minimap Panel` or `Ctrl+M`, collapsible and optionally floatable) tracks your active viewport rectangle (click or drag to pan instantly) and switches live between 5 analytical views — **Terrain**, **Topo** (256/1024 HU contours + water depth), **Slope** (`≤12°`, `12–25°`, `25–40°`, `>40°`), **Walkable**, and **Layout** — with an independent layout-marker toggle.

---

## Editor Tools & Keyboard Shortcuts

| Key | Tool | Action |
| :---: | :--- | :--- |
| `V` | **Select / Move** | Click or marquee-drag to select and move. Selected items open inline editors (Routes, Junctions, Resources, Bases, Build Plots, Prop Zones) plus quick actions (`Duplicate`, `Mirror / Sync Sym`, `Focus Camera`) and contextual **`Delete`** (`Del`, `Backspace`, or `X`) in the bottom context bar. |
| `B` | **BE Base** | Click to place or move the Brenodi Empire command base. |
| `N` | **NF Base** | Click to place or move the Northern Faction command base. |
| `R` | **Resource** | Click to place a resource node (refinery spot). |
| `P` | **Build Plot** | Click to place a flat build pad for barracks, vehicle factories, or outposts. |
| `O` | **Place Prop** | Place single props (3D VPK Picker), spray prop clusters, erase foliage, or draw polygon forest/rock/exclusion zones. Use `[` / `]` to rotate ±15°. |
| `U` | **Structure Prefab** | Place symmetry-aware Tank Bridges, Fortified Bunkers, and Retaining Walls (`func_detail` + accent props). `Q`/`E` or `[` / `]` rotates 15°. |
| `M` | **Main Route** | Click a base, resource, route, or open ground to draw a main lane or ramp (double-click or `Enter` to finish). |
| `S` | **Side Route** | Same as Main Route, for narrower flanking corridors and plateau ramps. |
| `C` | **Curve Route** | Drag any route segment to bend it smoothly with sparse spline handles. `[` / `]` adjusts bend radius. |
| `Z` | **Block Zones** | Paint invisible `tools/toolsclip` block zones or toggle raised plateau walkability (also supports box drags over roofs/buildings in VMF mode). |
| `T` | **Sculpt Terrain** | Raise, lower, flatten, smooth, build plateaus, carve cliffs, grade tank ramps (`A→B`), or roughen relief with `Soft | Linear | Sharp` falloff. `[` / `]` adjusts brush size. |
| `K` | **Paint Textures** | Non-destructively paint Cliff/Rock, restore Grass/Floor, paint Dirt/Gravel, or erase texture paint (no terrain rebuild). `[` / `]` adjusts brush size. |
| `L` | **Measure / Sightline** | Drag between two points to measure distance, elevation delta, max slope, and line-of-sight occlusion. |
| `H` | **Building Visualizer** | Preview real Empires 2.39 BE/NF building collision hulls with live Green/Red fit checks (slope, clearance, routes, water, obstacles). `Q`/`E` or `[` / `]` rotates 15°; click pins a ghost across 2D/3D. |
| `Y` | **Artillery Range** | Display all 4 Empires artillery range rings (Small, Med, HE, Ranged; `sv_gravity = 800`, `15°–85°`), optional `Terrain ΔZ` compensation, and `Min 85°` deadzones. Click pins firing positions across 2D/3D. |
| `Esc` | **Cancel / Reset** | Cancels an in-progress stroke, exits Playtest mode, or returns to **Select**. |

### Global Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | New / Open / Save / Save As |
| `Ctrl+Z` | Undo (all layout, sculpt, paint, randomizer, and symmetry actions are atomic) |
| `Ctrl+Shift+Z` or `Ctrl+Y` | Redo |
| `Del` / `Backspace` / `X` *(in Select)* | Contextually delete the selected object(s) |
| `Ctrl+Shift+M` | **Fix Symmetry** |
| `Ctrl+Shift+P` | Toggle Props visibility |
| `Ctrl+Shift+B` | Toggle 3D Skybox overlay visibility |
| `Ctrl+M` | Toggle pinned **Minimap Panel** |
| `Ctrl+E` | Toggle **Expert Mode** |
| `F5` / `Shift+F5` | Enter 3D **Walk** / **Drive** Playtest mode |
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
