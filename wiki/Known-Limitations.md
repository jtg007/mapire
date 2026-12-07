# Known Limitations

Mapire is built for reliability and honest engineering boundaries. Below are the current Source Engine / Empires constraints and deliberate scope boundaries to keep in mind.

---

## Source Engine &amp; Empires Constraints

- **Power 4 displacements are disabled:** Power 4 displacements have been observed to crash the Empires dedicated server on load (`qhull precision error`). Mapire exports safe Power 2 / Power 3 displacements and warns if an opened existing VMF contains Power 4 surfaces.
- **Displacement count budget:** Source SDK 2013 limits a map to 2048 `dispinfo` surfaces. Mapire plans around a 50% mapper reserve (1024 displacements for medium maps) so you have room to add detail in Hammer. Very large maps require wider routes or a coarser displacement tile grid.
- **Client VPKs required for compiling:** Dedicated Empires server installations omit client terrain material VPKs. Always point Mapire at the **Empires client** `empires` directory when compiling with VBSP/VVIS/VRAD.
- **Planar UV projection on extreme cliffs:** Source displacement tiles use planar texture projection, so textures can stretch along near-vertical cliff faces.

---

## Export &amp; Gameplay Scope

- **Starter foundation, not a full Hammer replacement:** **Export Starter VMF** creates a sealed world with terrain, water, 3D skybox, lighting, BE/NF commanders, barracks, refineries, resource nodes, build plots, props, and overview data. Complex custom triggers, scripted objectives, capture-point logic, and hand-crafted architecture remain Hammer's job.
- **Vehicle Factory placement:** Starter exports do not auto-place a Vehicle Factory by default because its exact clearance envelope depends on map layout; place flat **Build Plots** (`P`) where commanders should build factories and outposts.
- **Terrain-only VMF export:** **Expert → Export Terrain VMF** exports displacement/world geometry only with no gameplay entities, and **Expert → Compile Terrain VMF** runs VBSP only (no VVIS or VRAD).
- **Analysis is geometric, not a gameplay guarantee:** Slope bands, sightlines (64 HU eye/target height), and walkability checks measure heightfield geometry only; they do not simulate BSP collision hulls, physics, or Empires combat balance.

---

## Non-Destructive VMF Mode

- **External `func_instance` files:** Detected and flagged as informational markers rather than recursively expanded into editable brushes.
- **Missing custom models:** If an opened VMF references `.mdl` files absent from your map folder, companion `.bsp`, or Empires VPKs, Mapire renders a labeled fallback bounding box and reports a warning rather than failing to load.
- **Read-only legacy VMF geometry validator:** The standalone VMF geometry diagnostic under **Expert → Analyze VMF Geometry** is read-only and counts imported displacements without validating their seam topology.

---

## Platform &amp; Environment

- **Windows &amp; Linux (Wine on Linux):** Mapire targets **Windows** and **Linux**. It runs Windows Source compilers (`vbsp.exe`, `vvis.exe`, `vrad.exe`) natively on Windows and uses the first available `wine` or `wine64` on Linux (Steam Proton prefixes are not auto-configured).
- **Explicit user-triggered game launch &amp; cubemaps:** Exporting and compiling never launch Hammer automatically. Launching the Empires client (**Launch Map in Empires**) or running automated DX9 `buildcubemaps` only happens when explicitly triggered by the user.

---

See also [TODO.md](../TODO.md) for planned feasible alternatives to out-of-scope or engine-blocked requests.

**Next:** [Changelog](Changelog.md)
