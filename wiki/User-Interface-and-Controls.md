# User Interface & Controls

Mapire uses a streamlined 3-column desktop studio layout designed for fast, distraction-free map authoring:

- **Left 8-Group Tool Rail (`TOOLS`):** 8 logical core tool groups with monochrome vector icons, shortcut badges, independent expandable inline sub-mode drawers, and a compact icon-rail flyout when collapsed.
- **Center Viewport:** unified 36 px studio header bar (`28 px` controls across 2D and 3D with zero layout jump) for view switching (`Layout`, `Terrain`, `Topo`, `3D`), `Fit`, 3D Playtest (`Editor | Walk | Drive`), `Overlays`, `Sym`, `Fix Sym`, and `Snap`, plus a docked bottom **Studio Context Bar** (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`) directly above the quiet live tool-hint status bar.
- **Right Inspector &amp; Pinned Minimap Dock:** flat-sectioned controls for Landscape, Textures (pure surface slots, auto-blend rules, and presets), Skybox, Analysis, and Build/Export (or VMF Inspector in Non-Destructive VMF mode) above a permanently visible, resizable, collapsible, and detachable **Minimap Panel** (`Ctrl+M`) with `1×–8×` zoom and pan.

---

## Viewport Modes

Switch between views using the header buttons or number keys:

| Key | Mode | Best For |
| :---: | :--- | :--- |
| `1` | **Layout 2D** | Placing bases, resources, build plots, routes, and checking strategic geometry |
| `2` | **Terrain 2D** | Inspecting true-to-game ground textures, contours, slopes, zones, and sculpting |
| `3` | **Topo 2D** | Cartographic topographic map with hypsometric relief, adaptive contours, water bathymetry, peaks, and sector grid |
| `4` | **3D View** | Hardware-accelerated OpenGL 3.3 preview with **In-Game** mode (VTF terrain, skybox cubemap, reflective water, 3D horizon, and StudioMDL props) and direct 3D editing |
| `F` | **Fit / Focus** | Frame the whole map in 2D/3D (or focus the active selection from the context bar) |

### 2D Map Navigation

- **Zoom:** Mouse wheel zooms smoothly from **`1×` to `16×`** anchored to the cursor.
- **Pan:** **Right-drag** or **Middle-drag** to pan smoothly with soft bounds at `1×`.
- **Reset / Fit:** **Middle double-click** resets zoom &amp; pan immediately to `1×`, or press **`F`** to fit the map.

### 3D Camera Controls &amp; Playtest Mode

- **Orbit / Look:** Left-drag ground (in Select tool) or `Alt` + Left-drag (in any tool); Right-drag + `WASD` / `Q` / `E` to fly (`Shift` fast).
- **Pan:** Middle-drag or `Shift` + Left-drag.
- **Zoom &amp; Views:** Mouse wheel to zoom; press **`G`** to snap to ground/tank eye height or **`F`** to return to the map overview.
- **3D Overlays &amp; Elevation Scale:** Toggle **Sun Shadows**, **Grass Preview**, **Wireframe**, and **Elevation Scale** (`1× | 1.5× | 2×`) inside the `Overlays` menu. Whenever `Elevation Scale > 1×` is active, a clickable amber warning pill (`Height 1.5× ✕` / `Height 2× ✕`) appears beside `Overlays` to reset straight back to `1×`.
- **Walk / Drive Playtest (`F5` / `Shift+F5`):** Switch into live infantry walking (`F5`, `64 HU` eye height, `WASD` + `Space` + `Ctrl`) or test-drive all 14 official BE &amp; NF Empires vehicles (`Shift+F5`, Wheel / `C` toggles 1st/3rd person, `[` / `]` or the 3D header dropdown cycles vehicles, `R` unstucks, `Esc` restores your editor camera).

### Pinned &amp; Detachable 5-Mode Minimap (`Ctrl+M`)

The right-hand minimap dock (`View → Minimap Panel` or `Ctrl+M`, collapsible and optionally detachable into its own window with full state parity) tracks your active 2D/3D viewport rectangle and switches live between 5 analytical views — **Terrain**, **Topo**, **Slope** (`≤12°`, `12–25°`, `25–40°`, `>40°`), **Walkable**, and **Layout** — with crisp screen-space vector overlays:

- **Zoom (`1×–8×`):** Mouse wheel (cursor-anchored) or header `−` / `+` buttons; click the zoom pill (e.g. `2.5× ✕`) or **Middle double-click** to reset to `1×`.
- **Pan &amp; Jump:** **Right-drag** or **Middle-drag** pans when zoomed in; **Left-click / Left-drag** jumps or scrubs the main 2D/3D camera directly to that map coordinate.
- Exported minimap PNGs/overviews always render cleanly at unscaled `1×`.

---

## 8-Group Left Tool Rail &amp; Keyboard Shortcuts

The left `TOOLS` rail consolidates all editing workflows into **8 core tool groups**. Groups with sub-modes expand inline via their chevron (multiple groups can stay open at once) or open a flyout popup when the rail is collapsed to icons. Every individual direct shortcut remains active:

| Rail Group | Shortcut(s) | Sub-Modes &amp; Capabilities |
| :--- | :---: | :--- |
| **1. Select** | `V` | Click or marquee-drag to select and move objects in 2D/3D. Selected items open inline editors (Routes, Junctions, Resources, Bases, Starter Buildings/CV, Build Plots, Props, Zones) plus quick actions (`Duplicate`, `Mirror / Sync Sym`, `Focus Camera`) and contextual **`Delete`** (`Del`, `Backspace`, or `X`). |
| **2. Bases &amp; Buildings** | `B`, `N`, `U`, `R`, `P` | **Base (`B` BE / `N` NF):** terrain-adaptive bases with concentric flat-pad / smoothing-reach rings, 2D/3D drag resize handles, and **editable starter buildings &amp; Command Vehicle** (`Full` / `CV only` / `Empty` presets, individually movable/rotatable/deletable CV, Barracks &amp; Refinery, plus `Reset Buildings`).<br>**Structures (`U`):** symmetry-aware Tank Bridges, Fortified Bunkers, and Retaining Walls (`Q`/`E` rotates 15°).<br>**Resource (`R`):** refinery resource nodes with pad radius controls.<br>**Build Plot (`P`):** flat build pads for barracks, VF, or outposts. |
| **3. Routes** | `M`, `S`, `C` | **Main (`M`)** &amp; **Side (`S`)** routes (click waypoints, double-click or `Enter` to finish), **Curve (`C`)** smooth spline bending (`[` / `]` bend radius), plus **Road tracks** &amp; **Road overlay width** controls directly in the route context bar. |
| **4. Props** | `O` | Place single props with live **3D StudioMDL placement ghosts** and 3D VPK Picker, spray prop clusters, erase foliage, or draw polygon forest/rock/exclusion zones. `[` / `]` rotates ±15°. |
| **5. Sculpt** | `T` | Raise, lower, flatten, smooth, build plateaus, carve cliffs, grade tank-drivable ramps (`A→B`), or roughen relief with `Soft | Linear | Sharp` falloff and non-destructive manual prop re-grounding. `[` / `]` adjusts brush size. |
| **6. Paint Tex** | `K` | Non-destructively paint Cliff/Rock, restore Grass/Floor, paint Dirt/Gravel, or erase texture paint (no terrain rebuild). `[` / `]` adjusts brush size. |
| **7. Zones** | `Z` | Draw all **13 Empires 2.39 &amp; Bot zone types** as **Brush** *(Block All)*, **Box**, or **concave Polygon** (`Enter` / double-click to finish, right-click to undo last vertex) in 2D &amp; 3D:<br>• **World Clips:** `tools/toolsclip`, `tools/toolsplayerclip`, `tools/toolsblockbullets`<br>• **Empires Brush Entities:** `emp_comm_restrict`, `emp_eng_restrict`, `emp_mine_restrict`, `emp_infantry_restrict`, `trigger_hurt` (configurable damage), `emp_vehicle_repair_brush`, `emp_vehicle_spawn_brush`<br>• **Bot Navigation:** `func_nav_avoid`, `func_nav_prefer`, `func_nav_blocker` (team-scoped `All` / `BE` / `NF`)<br>In VMF Overlay mode, toggle **Roof → Sky** vs **Full Height**. |
| **8. Inspect** | `L`, `H`, `Y` | **Measure (`L`):** 2D/3D distance, elevation delta, max slope, and sightline check.<br>**Build Check (`H`):** consolidated Empires 2.39 building hull validation (`Empires (In-Game)` default vs `Strict (Map-Design)` mode; `Q`/`E` rotates 15°, click pins ghosts across 2D/3D).<br>**Artillery (`Y`):** all 4 Empires artillery range rings (Small, Med, HE, Ranged; `Terrain ΔZ` &amp; `Min 85°` deadzones; click pins firing positions). |

### Global Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | New / Open / Save / Save As |
| `Ctrl+Z` | Undo (all layout, base/starter-building, zone, sculpt, paint, randomizer, and symmetry actions are atomic) |
| `Ctrl+Shift+Z` or `Ctrl+Y` | Redo |
| `Esc` | Cancel active gesture/polygon, exit Playtest mode, or return to **Select** |
| `Del` / `Backspace` / `X` *(in Select)* | Contextually delete the selected object(s) (including bases and starter buildings) |
| `Ctrl+Shift+M` | **Fix Symmetry** |
| `Ctrl+Shift+P` | Toggle Props visibility |
| `Ctrl+Shift+B` | Toggle 3D Skybox overlay visibility |
| `Ctrl+M` | Toggle pinned **Minimap Panel** |
| `Ctrl+E` | Toggle **Expert Mode** |
| `F5` / `Shift+F5` | Enter 3D **Walk** / **Drive** Playtest mode |
| `F1` | Open the built-in **Help → Controls &amp; Tools Guide…** |

---

## Live Symmetry &amp; `Fix Sym`

Empires maps rely on balanced geometry between Brenodi Empire (BE) and Northern Faction (NF). Mapire provides two complementary tools in both the 2D and 3D viewport headers:

### Live Symmetry (`Sym`)

While placing or moving bases, starter buildings/CV, resources, routes, build plots, props, zones, or sculpt strokes, live symmetry mirrors your edits in real time (and automatically swaps `BE ↔ NF` team scope on mirrored zones and faction structures):

- **Off** — free asymmetric editing
- **Point 180° (`POINT_180`)** — rotational symmetry around the map center (ideal for Canyon, Islands, Highlands, Mesa)
- **Mirror X (`MIRROR_X`)** / **Mirror Y (`MIRROR_Y`)** — bilateral reflection across an axis (ideal for Coast)
- **4-Way (`QUAD_XY`)** — simultaneous X and Y mirror symmetry

### One-Click Symmetry Repair (`Fix Sym` / `Ctrl+Shift+M`)

If an existing layout has drifted or was edited asymmetrically, **Fix Sym** measures exact asymmetry across bases, starter buildings, resources, junctions, routes (including spline control points and widths), build plots, manual props, sculpt strokes, and walkability overrides, then repairs the map in a single atomic Undo step:

- **Balance Both (default):** pairs matching features and snaps them to their exact symmetric midpoint while preserving center/axis nodes and single-sided additions.
- **Straighten 4-Way (`↔ X + ↕ Y`):** aligns bases onto the primary axis and enforces full 4-way mirror symmetry.
- **Mirror BE → NF / Mirror NF → BE:** mirrors one faction's half-space cleanly onto the other while keeping crossing routes intact.

`Fix Sym` is **idempotent** (running it twice is a no-op).

---

## Simple Mode vs. Expert Mode (`Ctrl+E`)

- **Simple Mode (default):** landscape preset, size and height, vegetation, layout generator, sky, textures, export and compile.
- **Expert Mode (`Ctrl+E`):** keeps the preset and the layout generator (plus the Barracks-spot and +50% income options) and replaces the sliders with every raw setting, grouped by vegetation, map, routes, ground, walls and checks. Settings the chosen landscape does not use are hidden. It also unlocks the **Expert** menu: layout/terrain analysis, terrain-only VMF export, minimap export, QA scenarios and VBSP-only compiles.

### Match start

**Start tickets** (default 400) and **Start resources** (default 1000) set what each team starts the match with. Both teams always get the same amount.

### Vegetation &amp; props

| Control | Effect |
|---|---|
| **All props** | Overall amount; *None* removes every generated prop. |
| **Trees** | Woods on plateaus, map edges and as a narrow line along walls and shores. |
| **Bushes** | Undergrowth and meadow bushes; vehicles drive through them. |
| **Rocks** | Rocks at cliff faces and wall feet (up to `4.0×`). |
| **Field trees** | Single trees and pairs spread loosely over the driving area, fair for both teams. Routes and build pads stay free. |

The sliders only add or remove props; they never re-roll the rest. A generated map updates by itself after each change.

---

**Next:** [Landscapes, Water & Randomizer](Landscapes-and-Water.md)
