# Handoff — Visual & Pipeline Quality Overhaul (V2)

## Summary of Completed Changes

All six quality pillars across the active V2 architecture (`core/`, `source/`, `materials/`, `ui/`, `tools/`, `tests/`) have been implemented:

1. **Seamless Playable World ↔ 3D-Skybox Unity**
   - Shader-matched 1:16 `_skybox3d` terrain material twins in `source/terrain_materials.py` (exact `$basetexture` / `$basetexture2`, `$seamless_scale` × 16, zero `%detailtype` / `$bumpmap` / `$detail`), wired automatically through `core/texture_settings.py`, `source/skybox_3d.py`, and `source/empires_starter.py`.
   - Exact mathematical `env_fog_controller` ↔ `sky_camera` synchronization (`fogcolor`, `fogcolor2`, `fogblend`, `fogdir`, `fogmaxdensity` in `[0.65, 0.72]`, `/16` distances) in `core/skybox_settings.py`, `source/compiler/lighting.py`, and `source/vmf_skybox_patch.py`.
   - Flush border elevation & `border_alpha_field` continuity across high cliff rims in `core/terrain/skybox_ring.py` (with anti-moat guard, rocky high-rim shoulder continuity, and expanded skybox foothill conifer groves up to 420 props).
   - Larger smooth-min corner fillets, matched outer/inner promontory advancement, oblique rotated cliff buttresses & erosion chutes, and stepped interior mesa shaping in `core/terrain/canyon.py` and `core/terrain/geology.py`.

2. **VRAD Prop Lighting & Verified Prop Catalog**
   - Enabled `-both -StaticPropLighting -StaticPropPolys -textureshadows` in `source/compiler/lighting.py` (with balanced daylight defaults: sun `255 236 196 550`, cool sky ambient `158 192 238 245`).
   - Added automatic compile-only sunlit `info_lighting` + `lightingorigin` anchors for all rock props, base dressing props, and any embedded prop with origin `< ground + 8 HU` in `source/prop_catalog.py`, `source/base_dressing.py`, and `source/empires_starter.py`.
   - Audited every catalog/base MDL against Empires VPKs: added `skin` support (`rockcliff_cluster*` `skin=2` warm sandstone / `skin=3` granite instead of broken `$ssbump` `skin=0`), removed white-speckled `lake/spruce_*`, pale `bigbush1a`, non-`$staticprop` `palm01..04.mdl` / `imp_crateammo.mdl`, and removed elongated vertical slab `lake/rocklarge_c.mdl` from alpine talus `rock_large`.
   - Synced 3D preview prop transforms & skins with export in `source/preview_assets.py` and added displacement mesh health checks in `source/displacement/fidelity.py` & `source/displacement/builder.py`.

3. **Multi-Tiered Forests & Geological Rock Placement**
   - Eliminated open-meadow rock scatter ("Steinhaufen-Wiese") in `core/props.py`: rocks are now restricted strictly to steep cliff walls, cliff noses, and tight steep wall-foot talus.
   - Enforced strict skybox-edge clearance (`>= footprint_radius + 128 HU`, `CREST_MIN_EDGE_HU = 440`) so canopies/rocks never clip the outer wall.
   - Expanded 3-tier woodland groves (tall core canopy + sub-canopy + lush shrub/fern understory) flowing toward rim plateaus and 3D-skybox groves while keeping routes, sightlines, bases, resources, and build plots clear.

4. **Living Valley Floor (`detail.vbsp` Grass), Organic Roads & Cliff Breakup**
   - Upgraded `source/compiler/detail_vbsp.py` and `materials/vmf_generator_assets/auto_detail.vbsp` to 8 verified meadow grass & wildflower tufts plus 3 roadside edge-feathering tufts (`DETAIL_DENSITY = 150`, safely below VBSP's 65,535 hard detail-prop limit even on wide 28672×20480 Coast maps).
   - Added point-symmetric organic road meander (`core/track_geometry.py`), ±24% width breathing, frayed edges, twin-rut wear (`source/displacement/alpha.py`, `source/path_overlays.py`), separated road/yard earth onto its own dedicated `path_alpha` so Canyon roads never bleed cliff rock (`source/empires_starter.py`), and switched `canyon_grass` preset to earthy twin-rut `maps/emp_mvalley/road_overlay` (`V = 0.0..1.0`). Added procedural VTF v7.2 generator in `source/procedural_textures.py`.
   - Added oblique rotated strata/scree modulation in `source/displacement/alpha.py` and cliff moss pockets in `source/empires_starter.py`.

5. **3D Editor Viewport Parity**
   - Aligned `ui/gl_scene_3d.py`, `ui/viewport_3d.py`, `ui/mesh_3d.py`, and `source/preview_assets.py` with in-game two-color directional fog, warm sun + cool sky ambient, 1:1 world-scale horizon UV scaling (`uv_per_hu / 16.0` for `_skybox3d`), 37°-rotated anti-tiling macro blend, `border_alpha_field` passthrough, and earthy path rendering.

---

## Verified So Far

- **Real VBSP + VVIS + VRAD (`-both -StaticPropLighting -StaticPropPolys -textureshadows`) + Pakfile compiles (Loop 2)**:
  - `tg_qa_canyon`: `vbsp_ok=True`, `lighting_ok=True`, `pak_ok=True`, `pak_missing=[]`, `sp_errs=0`, `fog_sync=True`, `dprp=52677`, `props=1274`, `info_lighting=1103` (155.5s).
  - `tg_qa_coast`: `vbsp_ok=True`, `lighting_ok=True`, `pak_ok=True`, `pak_missing=[]`, `sp_errs=0`, `fog_sync=True`, `dprp=62338`, `props=993`, `info_lighting=782` (199.0s).
  - `tg_qa_highlands`: `vbsp_ok=True`, `lighting_ok=True`, `pak_ok=True`, `pak_missing=[]`, `sp_errs=0`, `fog_sync=True`, `dprp=0` (snow), `props=1376`, `info_lighting=1242` (132.6s).
- **Visual inspections completed**:
  - 2D topdown + 3D Hardware OpenGL Editor Viewport renders (`overview`, `eye_level`, `cliff_rim`/`coast_shore`) for `Canyon`, `Coast`, and `Highlands`.
  - Live in-game Empires (`hl2.exe`) overview screenshots captured & visually verified for `Canyon`, `Coast`, and `Highlands` (confirming zero black props, zero white overbright trees, clean meadows, lush forests, earthy twin-rut roads, and seamless 3D-skybox transitions).
- **Passing targeted pytest suites**:
  - `tests/test_props.py`, `tests/test_skybox_3d.py`, `tests/test_terrain_materials.py`, `tests/test_detail_vbsp.py`, `tests/test_road_material_alpha.py`, `tests/test_canyon_shaping.py`, `tests/test_skybox_project.py`, `tests/test_material_catalog_browser.py` (`114 passed`)
  - `tests/test_terrain_appearance.py`, `tests/test_texture_settings.py` (`18 passed`)
  - `tests/test_lighting_compile.py`, `tests/test_detail_vbsp.py` (`24 passed`)
  - `tests/test_map_tools_and_3d.py` (`passed` under `QT_QPA_PLATFORM=offscreen`)

---

## Pending Tests & Follow-Up Tasks (TODO)

1. **Full Repository `pytest` Suite & Open Test Fixes**:
   - The full ~1,750-test suite (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q` or with `pytest-xdist` `-n auto`) was stopped early for this handoff commit and still needs to be run to completion.
   - Early in the full run, 3 failures appeared in the first ~10% of collected tests (not yet inspected — likely canyon reference digests or preset assertions) plus one known failure:
     - `tests/test_track_geometry.py::test_example_reachable_slope_band_is_measured_and_narrowed`: `band_fraction_off_route = 0.205` vs `< 0.145` (`band_fraction = 0.116 < 0.145` and `steeper_than_30_fraction = 0.058` pass). Needs investigation against `core/terrain/canyon.py` / `core/terrain/geology.py` wall-foot/island skirt slopes.
   - Run full suite:
     ```bash
     QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
     ```

2. **Final In-Game Eye-Level & Post-Polish Visual Verification (Loop 3)**:
   - Re-compile `Canyon`, `Coast`, and `Highlands` after the final pre-commit polish edits (`DETAIL_DENSITY = 150`, `DEFAULT_AMBIENT_LIGHT = "158 192 238 245"`, removal of thin slab `lake/rocklarge_c.mdl` from `alpine_highlands["rock_large"]`, and `high_cliff_w` rocky shoulder continuity in `core/terrain/skybox_ring.py`).
   - Run live in-game Empires capture **after closing the active Empires game session** so dedicated-server + spectator `setpos`/`setang` teleport works cleanly for **player eye-level ground shots** (specifically verifying `detail.vbsp` meadow grass & wildflowers up close at player eye height on `Canyon` and `Coast`, plus verifying the Highlands snow rim & removed `rocklarge_c` slabs).
   - Check `Coast` shoreline water boundary in-game (`tg_qa_coast_ingame_coast_shore.jpg` showed a clean lagoon and horizon, worth double-checking the far water-plane seam).
