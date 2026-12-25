# Changelog

Major milestones in **Mapire**'s development, newest first.

---

## v3.0.0-beta.1 — Native Rust + `wgpu` Source Engine &amp; Empires Studio

- **Native Mapire 3 Studio (`omni/`):** Brand-new standalone Rust 2024 + `wgpu` + `egui` desktop editor (`mapire` + `mapire-cli`) for Windows and Linux — zero Python runtime required, deterministic `f64`/`libm` geometry, crash-resilient `.mapire` projects, and non-destructive `.vmf` roundtrip.
- **Full Brushwork, Displacements &amp; Live Terrain Tools:** Hammer-style solid modeling (Block, Arch, Polygon, Extrude, Clip, Hollow, CSG, Face Edit, Entity I/O), 6-biome landscapes (**Highlands**, **Alpine / Mountain Fortress**, **Canyon**, **Coast**, **Islands**, **Mesa**) with "Whole map" &amp; border-closed ridges, live 1-stroke **River** carving with even 60° valley banks and automatic flat-floor conversion, seamless track-bench **Roads**, and automatic VIS-blocker trimming when digging into hills.
- **3D Skyboxes, Water &amp; In-Editor Playtest:** 6-biome 3D skybox outer rings with verified undivided `sky_camera` fog, 360° HDR/LDR panorama importer, Direct3D9 7-face water cubemaps, real-time `wgpu` shadow/WVT preview, and built-in Walk/Drive Playtest (`F5` / `Shift+F5`).
- **Empires 2.39 Authoring, Asset Pipeline &amp; Compiling:** Build-grid heatmaps, 13 Empires &amp; Bot zones, 1024px minimap editor, symmetry/economy/tactical audits, 3D voxel leak radar, Propper++ brush baking, True-Scale `.mdl`/`.phy` rebaking, Blender `.mprefab`/`.glb` StudioMDL import, BSP decompiler &amp; 1-click rescue, FastDL `.bsp.bz2` packaging, and hardened native Windows/Linux `vbsp`/`vvis`/`vrad` (`++`) compilation.
- **Lean 8-Tool MCP Server &amp; Migration:** Compact stdio/IPC MCP server (`mapire-cli mcp`) with live viewport ghost previews, 4-panel visual QA contact sheets, 3D-Chalk (`M`), and Mapire 2 `.tgv2.json` migration (`python -m tools.export_omni_map`).

---

## v2.3.0 — Complete Non-Destructive VMF Editor (VMF 0–6), Map Zones Symmetry &amp; Stability Fixes

### Full Non-Destructive VMF Editor (`VMF 0`–`VMF 6`)
- **FGD KV Inspector, Entity Outliner &amp; Batch Editing (`VMF 1`):** Resilient `base.fgd` + `empires.fgd` metadata parser with `@BaseClass` inheritance, Pitch/Yaw/Roll fields, dynamic spawnflags checkboxes, FGD choices, Base-vs-Override KV table with single-key reset, searchable Entity Outliner (including logical/invisible entities), Overlay Diff &amp; Trash recovery, synchronized 2D/3D/Outliner multi-select (Shift-click &amp; 2D marquee box-select), `Ctrl+D` duplicate, and atomic 1-Undo batch operations (delete, model swap with VRAD foliage flags, batch KV edit, deterministic random yaw, snap-to-ground, align-to-surface-normal).
- **Live Atmosphere, Pre-Compile Limit Auditor &amp; 3D `.lin` Leak Viewer (`VMF 2`):** Non-destructive `world_overrides` sidecar slot patching `skyname`, `light_environment`, `env_sun`, `shadow_control`, `env_fog_controller`, 1:1 unscaled `sky_camera` fog, and `env_tonemap_controller` with live 3D preview and 1-click **Fix `farz` (≥ 49152 HU)** / **Sync `sky_camera` Fog (1:1)** actions; asynchronous Pre-Compile Limit Auditor &amp; 1-Click Prop Optimizer (brushes, brush sides, displacements, Power-4 warning, `prop_static`, networked edicts `/ 2048`, 3-tier missing `.mdl`/`.vmt` check, banned Empires props &amp; `rockcliff_cluster*` skin 0); and X-ray + depth-tested 3D VBSP `.lin` leak pointfile viewer with 1-click Jump to Leak Entity / Void Breach.
- **VMF Sculpt Auto-Regrounding, Paint Tex Parity &amp; Zone/Route Post-Editing (`VMF 3`):** Default-ON automatic prop/entity re-grounding on VMF displacement sculpts (preserving exact local Z offsets in 1 Undo step), `Paint Tex (K)` unlocked on displacement VMFs (`Blend +/-`, `Reset Alpha`, `Auto-Slope`), Grade Ramp / Cliff / Roughen brushes + `Soft`/`Linear`/`Sharp` falloffs with automatic seam stitching, and full post-editing for VMF Map Zones and Overlay Routes.
- **Empires Map Setup, Minimap Export, Entity I/O &amp; Balance Audit (`VMF 4`):** `emp_info_params` / `emp_info_map_overview` editor (`Auto-Fit`) with asynchronous 1-click true-to-game minimap (OpenGL 3.3 top-down textures/props/water + biome-/material-aware CPU fallback, cartographic relief, hollow Empires tactical halos, perimeter-only sector labels) &amp; `.cfg` export; expanded placeable catalog (coupled Capture Points, all 21 `emp_building_*` buildings, crates, spawns, `env_cubemap`, surface-projected `info_overlay`/`infodecal`); non-destructive Entity I/O editor with 2D/3D link arrows and broken-target warnings; and 3D-BVH spawn clearance, 32v32 team-spawn &amp; BE-vs-NF balance audit with 1-click Auto-Unstick Spawns and mirror placement.
- **Material Find/Replace, Displacement Lightmaps, VIS Helpers &amp; Auto-Cubemaps (`VMF 5`):** Asynchronous `MaterialCatalog` + 3-tier `OK`/`MISSING`/`MISSING VTF` inventory with global &amp; 3D face-pick non-destructive material swap, adaptive displacement `lightmapscale` tuning (`16`/`32`/`64` with VBSP luxel safety clamping), non-destructive VIS-helper volumes (`toolsnodraw` blockers, horizontal `toolshint` plane, upper-air `func_viscluster` in `mapire_vis_helpers`), and 3D-BVH Auto-`env_cubemap` placement.
- **Base Visgroups, Structures/`func_instance`, BSPSource Sanitizer &amp; Hammer++ Smart Rebase (`VMF 6`):** View-only base-VMF Hammer visgroup Show/Hide &amp; Isolate (preserving worldspawn solid `visgroupid`s losslessly on export), non-destructive `func_detail` Structures (`U`) and `func_instance` placement, 1-click export-time BSPSource Decompile Sanitizer (seam-safe Power-4 → Power-3 downsampling, banned props, `rockcliff_cluster*` skin 0, prop Z-snapping, `< 1 HU` micro-brush &amp; degenerate solid filtering), and Hammer++ Smart Rebase on `VMF_SHA256_MISMATCH`.

### Map Zones Symmetry, Source Engine &amp; Stability Fixes
- Extended **Fix Symmetry** and inline 2D/3D editing (`team`, `trigger_hurt` damage, `nav_tags` with `+ Tags` quick chips, `BE ↔ NF` partner sync in 1 Undo step) to procedural `map_zones`.
- Switched `emp_comm_restrict` brushes to `tools/toolsnodraw` (eliminating visible yellow trigger blocks in-game) and guarded `resolve_seamless_material()` against blindly wrapping Source 2013 DX9 `WorldVertexTransition` VMTs that use non-`$ssbump` `$bumpmap`/`$bumpmap2` or `$blendmodulatetexture`.
- Deferred off-context OpenGL prop/instance cache teardown until an active context is current, cleaned up `aboutToQuit` signal disconnects in 3D/top-down renderers, silenced benign Linux KDE `KDirModel` dialog warnings, and added `tools/fast_check.py` for graph-backed fast/full verification.

---

## v2.2.0 — High-End VIS &amp; FPS Overhaul, Compile Telemetry &amp; Unified 3D Prop Models Dialog

### High-End VVIS Visibility Architecture &amp; 3D `VIS Blockers` Overlay
- Enabled buried `tools/toolsnodraw` mountain cores by default (`enable_terrain_vis_blockers = True`), upgraded to **4×4 grid-snapped sub-tiles**, tighter 24-HU terrain clearance, 32-HU quantized Z tiers, 2D rectangle merging, map-size-scaled solid budgets (up to 192–224 solids on 24k–28k maps), and continuous sealing to the hull floor beneath coastal/river cells.
- Added a single 128-HU-snapped horizontal **`tools/toolshint`** separation plane (5 other faces `tools/toolsskip`) to trap valley visleaves behind mountain ridges while keeping `func_viscluster` strictly in open upper airspace above terrain crests and structures — cutting real full-VVIS Average PVS Visible on 24k–26k maps from ~95–99.7% down to **~37–44%** with zero leaks, zero invalid solids, and zero terrain penetrations.
- Added live OpenGL 3.3 **`Overlays → VIS Blockers`** (`ui/vis_blocker_overlay_3d.py`, `Preview = Export`) rendering buried `toolsnodraw` mountain cores and the horizontal `toolshint` plane inside the 3D viewport.

### Render &amp; GPU Optimization (Cheap Skybox Water, 4-Tier Prop Fading &amp; Outer-Rim Detail Culling)
- Added dedicated stateless **`$forcecheap 1`** water VMTs (`terrain_generator/water_skybox_*`) for 1:16 3D-skybox ocean strips and secondary water elevations (zero competing `_rt_WaterReflection` / `_rt_WaterRefraction` passes), tightened `water_lod_control` defaults to `1200`/`2400 HU`, and enforced at most one reflective water elevation per map.
- Implemented **Empires-safe 4-tier prop fading &amp; `solid 0` collision hygiene**: Tier 1 bushes (`solid 0`, `disableshadows 1`, `2500–3500 HU`), Tier 2 pure micro-deco fences &amp; overlays (`4500–6500 HU`), Tier 3 solid gameplay cover (`7500–10000 HU` coupled to `fog_end_hu`, trees staggered toward fog), Tier 4 cliff silhouettes (`fademindist -1` unless `fog_max_density >= 0.99`), and `solid 0` on unreachable 3D-skybox and outer-rim vista props.
- Added **adaptive displacement `lightmapscale`** (`16` playable/routes/bases, `32` steep interior cliffs with automatic VBSP 126-luxel safety clamping on wide diagonal slopes, `64` outer-rim mountains &amp; deep seabeds) while preserving full terrain projectile/ray collision (`flags = 0`), assigned `tools/toolsnodraw` to buried structure undersides, and culled detail grass sprites on unreachable outer-rim mountains via `%detailtype`-free **`_nodetail`** material twins embedded automatically in the `.bsp` pakfile.

### Post-Compile VVIS &amp; Empires Edict Budget Telemetry
- Added `source/compiler/telemetry.py` to parse VBSP/VVIS logs (`portalclusters`, `numportals`, `Average PVS Visible (%)`, Full vs. `-fast` mode, multi-unit elapsed duration) and inspect the compiled BSP entity lump for **Empires runtime networked edict usage** against Source's `2,048` ceiling.
- Surfaced compact headlines, full telemetry summaries, and actionable warnings (VVIS `-fast` active, Average PVS Visible > 55%, or `< 1,200` free edicts for 40–64 player matches) directly in the **Artifacts** panel.

### Unified 6-Category `Prop Models…` 3D Dialog (`Cliff Rocks Only`) &amp; Stability Fixes
- Unified per-model spawn filtering into a single 6-category **`Prop Models…`** dialog (`ui/prop_categories_dialog.py`) with live 3D StudioMDL turntable preview, immutable model IDs preventing catalog drift, and one-click **`Cliff Rocks Only`**, **`Boulders Only`**, and **`All Default Rocks`** presets that filter generated boulders cleanly across all biomes without touching the heightfield, routes, or manual props.
- Stabilized distant tree placements via spatial SplitMix64 hashing, fixed 2048 px minimap coordinate alignment, fixed `Fix Sym` freeze on large layouts, dampened zoom-dependent 3D fly/pan speed on large maps, and hardened cross-platform Windows/Ubuntu CI test &amp; release workflows.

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
