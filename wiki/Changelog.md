# Changelog

Major milestones in **Mapire**'s development, newest first.

---

## v2.1.0 — Studio Polish, 13 Empires &amp; Bot Zones, Editable Bases &amp; V2 Architecture Hardening

### 13 Empires &amp; Bot Map Zones (Procedural &amp; VMF Overlay)
- Expanded the **Zones (`Z`)** tool from plain clip painting to **all 13 verified Empires 2.39 &amp; Bot zone types**:
  - **World Clips:** `tools/toolsclip` (Block All), `tools/toolsplayerclip` (Player Clip), `tools/toolsblockbullets` (Block Bullets).
  - **Empires Brush Entities:** `emp_comm_restrict` (Comm No-Build), `emp_eng_restrict` (Eng No-Build), `emp_mine_restrict` (No Mines), `emp_infantry_restrict` (Infantry Restrict), `trigger_hurt` (Kill / Hazard with damage presets), `emp_vehicle_repair_brush` (Vehicle Repair), `emp_vehicle_spawn_brush` (Vehicle Spawn).
  - **Bot Navigation:** `func_nav_avoid`, `func_nav_prefer`, and `func_nav_blocker` with faction scoping (`All` / `BE` / `NF`, automatic `BE ↔ NF` symmetry swap).
- Added **Box** and **concave Polygon** drawing in 2D and 3D (automatic Hertel-Mehlhorn convex decomposition, CW/CCW winding normalization, exact axis-aligned prism cap planes, and VBSP safe-bounds clamping to `±16288 HU` for both `Roof → Sky` and `Full Height` near extreme heights — verified against real Empires `vbsp.exe`).
- Fixed Zones overlay tinting, added dynamic VMF zone status-bar hints (showing active zone type, Source material/entity, `Box`/`Poly`, height mode, Team, and DMG), and persisted full zone metadata cleanly in `.mapire.json` sidecars.

### Streamlined 8-Group Tool Rail &amp; Unified Studio UI
- Consolidated the 16-button left tool rail into **8 collapsible core tool groups** (`Select`, `Bases &amp; Buildings`, `Routes`, `Props`, `Sculpt`, `Paint Tex`, `Zones`, `Inspect`) with independent expandable inline drawers, sub-icons, chevrons, icon-rail flyout popups, and all 16 direct keyboard shortcuts preserved.
- Unified 2D/3D top bars and the minimap mode bar onto a single calm `28 px` studio design token set (`ui/viewport_header_style.py`), removed the redundant `Overview ▾` menu, moved **Elevation Scale** into `Overlays ▾` with a clickable amber `Height 1.5× / 2× ✕` reset pill, and dissolved the bottom triple bar into a single contextual **Studio Context Bar** (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`).
- Focused the right **Textures** tab purely on surface material slots, auto-blend rules, and presets (moving **Road tracks** &amp; width into the Route context bar).
- Updated the in-app **Controls &amp; Tools Guide (`F1`)** and fixed the VMF Place Prop shortcut hint typo (`(G)` → `(O)`).

### Pinned &amp; Detachable Minimap Zoom (`Ctrl+M`) and 2D Viewport Zoom
- Extracted a pinned, resizable, collapsible, and detachable **5-mode Minimap Dock** (`Ctrl+M`) with cursor-anchored **`1×–8×` zoom**, drag pan, crisp screen-space vector overlays, zoom reset pill, middle double-click reset, and full state parity across detach/re-dock.
- Clamped 2D main viewport zoom to **`1×–16×`** with fixed-`1×` soft pan bounds and middle double-click reset.

### Terrain-Adaptive Bases, Editable Starter Buildings/CV &amp; 3D StudioMDL Ghosts
- Added terrain-adaptive **auto base height** with NF/BE symmetry averaging (eliminating crater/tower artifacts across seeds), `RemoveBase` in 2D/3D, and **concentric double pad rings** (inner flat pad vs. outer harmonic smoothing reach) with interactive 2D/3D resize drag handles (`ui/pad_gizmo_3d.py`).
- Made **starter buildings and Command Vehicles (`emp_*_commander`)** individually selectable, movable, rotatable, and deletable in 2D/3D with `Full` / `CV only` / `Empty` presets and `Reset Buildings` (`BaseStarterOptionsWidget`, `StarterBuildingOverride`, CV-less team export + asymmetry warning).
- Added **live 3D StudioMDL prop placement ghosts** (`ui/ghost_gizmo_3d.py`) with async background VPK prefetching (`ui/vpk_asset_worker.py`, zero disk I/O in `mouseMoveEvent`) and exact `Preview = Export` grounding.

### 3D Sculpt Parity, Performance &amp; Tactical Overlays
- Eliminated 3D sculpt preview/commit drift and post-paint lag via `SculptController3D`, decoupled unsculpted prop caches, incremental 3D updates, debounced background `PostSculptRefreshWorker`, and non-destructive live prop re-grounding.
- Added interactive 2D/3D **Building Visualizer / Build Check (`H`)** backed by consolidated Empires 2.39 rules (`core/empires_build_rules.py`, `Empires (In-Game)` vs. `Strict (Map-Design)` profiles, 3D BVH obstruction check in VMF mode) and **Artillery Range Finder (`Y`)** covering all 4 Empires artillery cannons with `Terrain ΔZ` &amp; `Min 85°` deadzones.
- Added per-route/junction fine-tuning, category prop picker (5 categories), `rock_amount` up to `4.0×`, `SculptFalloff` (`Soft` / `Linear` / `Sharp`), symmetry persistence, Islands beach/causeway/prop refinements, and fixed distinct OpenGL 3.3 texture unit bindings in water shader passes.
- Completed DX9 HDR in-game QA fixing prop physics (`SOLID_BBOX`/`SOLID_NONE`), Coast rocks, and road blends.

### Architecture Stabilization (Stages 1–7c) &amp; Windows / Packaging Hardening
- Completed the full 7-stage V2 architecture stabilization: single-stack `ProjectHistory` + `DerivedViewCache`, headless `EditorSession`/`WorkspaceCoordinator`, `ExportAndCompileService`/`VmfSceneIoService`, thin `< 1,500`-line `MainWindow`, AST 4-layer boundary ratchets, cancellable `QThread` workers for all disk/VPK/VMF/export/compile I/O, unified cross-platform CLI compiler (`python -m source.compiler` / `./terrain.sh --compile` / `.\terrain.ps1 -Compile`), and retirement of the legacy `vmf_import` stack.
- Hardened native **Windows** compatibility and PyInstaller packaging: fixed `mkstemp(text=True)` LF/CRLF determinism in `source/export.py`, migrated all remaining raw `os.replace`/`Path.replace` and cache writes (`asset_bounds.py`, `material_thumbnails.py`, `texture_settings.py`, `minimap/results.py`, `skybox_assets.py`, `skybox_2d.py`) onto `core.atomic_io` with `WinError 32` retry, normalized Windows backslashes in `gameinfo.txt` `SearchPaths`, unified Windows `steam.exe` discovery in `cubemap_builder.py`, made `source/qa_scenarios.py` resolve from `sys._MEIPASS` in frozen builds, and added synchronized version/packaging verification to `tools/release_smoke.py`.

---

## v2.0.0 — Mapire Public Release

### Branding &amp; Studio UI
- Rebranded as **Mapire** with the custom *Faceted Silk* Brenodi/NF vector emblem and unified monochrome vector icon set.
- Redesigned 3-column neutral-dark desktop studio layout with a collapsible labeled tool rail, single docked 36 px viewport header bar, popover camera/overlay menus, bottom Blender-style live tool hint bar, and scrub sliders.

### Symmetry &amp; Layout Authoring
- Added pure-core symmetry measurement and structure-preserving **Fix Sym** (`Ctrl+Shift+M`) supporting **Balance Both**, **Straighten 4-Way (`↔ X + ↕ Y`)**, and **Mirror BE ↔ NF** in one atomic Undo step.
- Added sparse-spline route curves, soft direct route bending (`C`), 1-click route simplification, live auto-updating terrain pads for bases/resources/plots/routes, and interactive 2D/3D prop selection and editing.
- Added split **Reroll Terrain** and **Layout + Terrain** smart randomizer with full-resolution seed verification (connectivity, zero unreachable resources, drivable slopes, dry pads, and balanced water ratio).

### Non-Destructive VMF Editor
- Added non-destructive VMF loading via `srctools` with BVH raycasting, heightfield extraction, 3D skybox filtering, and `.mapire.json` sidecar persistence with SHA-256 &amp; Hammer ID reconciliation.
- Added true-to-game orthographic 2D VMF rendering with toggleable inspection layers, VMF displacement sculpting, 5 procedural foliage/cover zone presets, and merged VMF export.

### Landscapes, Water &amp; True-to-Game Preview
- Introduced 5 curated procedural landscape archetypes (**Canyon**, **Coast**, **Islands**, **Highlands**, **Mesa**) with organic pad transitions, reflective Source water (`source/water.py`), 3D ocean/mountain skybox horizons, and biome VPK ecologies.
- Added pure OpenGL 3.3 Core **True-to-Game 3D Preview** reading native `.vtf` (7.3–7.5) textures, skybox cubemaps, triplanar terrain blends, water reflections, and `.mdl` Empires props directly from the Empires install.
- Added procedural texture look controls (slope, altitude, noise, route/base wear, road tracks &amp; width), zero-seam dual-blend stitching, VPK material browser, batch texture presets, custom 360° equirectangular skybox creator, and automatic BSP pakfile asset embedding.

### Export, Compile &amp; Verification
- Hammer-canonical `dispinfo` export, sealed world hulls, rim styles, visgroups, and unified VBSP + VVIS (`-fast`) + full VRAD compile pipeline.
- Objective layout &amp; terrain analysis, interactive walkability zones (`Z`), sightline/exposure measurement (`L`), seed-sweep Pareto comparison, and offline `.nav` verification utilities (`check_nav.py`, `nav_overview.py`).

---

## Legacy V1 (Historical Predecessor)

The original single-script V1 prototype (removed during the V2 modular rewrite) introduced early canyon heightmap generation, basic VMF displacement export, and `pyqtgraph` 3D preview before the full modular architecture in Mapire V2.
