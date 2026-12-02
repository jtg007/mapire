# Changelog

Major milestones in **Mapire**'s development, newest first.

---

## Mapire — Public Release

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

The original single-script prototype (`tools/terrain_generator.py`, retained via `./terrain.sh --legacy-gui`) introduced early canyon heightmap generation, basic VMF displacement export, and `pyqtgraph` 3D preview before the full modular rewrite into Mapire.
