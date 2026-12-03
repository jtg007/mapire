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

1. **Full Repository `pytest` Suite — Exact Failure List (`1757 passed, 4 skipped, 15 failed` pre-ambient-fix -> 14 remaining)**:
   - Run with `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n auto -q`.
   - Exact failures reported by the full suite (full log in session task-779):
     1. `tests/test_base_dressing.py::test_canyon_surface_grounds_bases_and_roads_with_seamless_dirt_while_keeping_cliff_rock` — asserts `surface.alpha_mask.sample_world(base.x, base.y) >= 0.55`, got `0.0` because Loop-2 intentionally separated road/base dirt onto `surface.path_alpha_mask` so cliff rock (`l04_cliff_a01`) no longer bleeds into Canyon roads/bases (update test to check `path_alpha_mask` or `alpha_mask` per tile material).
     2. `tests/test_base_dressing.py::test_default_lighting_balance_lifts_cool_ambient_and_rotates_sun` — `amb_parts[3] = 192 < 200`; **already fixed** in commit `1e864b2` (`DEFAULT_AMBIENT_LIGHT = "158 192 238 245"`, re-verify in next run).
     3. `tests/test_build_areas.py::test_floor_relief_is_bounded_deterministic_point_symmetric_and_keeps_pads_flat` — check impact of `shape_inner_islands_as_mesas` / `canyon.py`.
     4. `tests/test_empires_starter.py::test_atmosphere_entities_follow_the_official_map_pattern` — likely expects old fog/lighting/sky_camera defaults before `fogmaxdensity` / `fogblend` / ambient update.
     5. `tests/test_map_tools_and_3d.py::test_moving_resource_base_and_plot_auto_updates_cleared_terrain` — inspect failure detail.
     6. `tests/test_stage1_export.py::test_default_starter_export_is_aligned_to_core_grid` — likely checks old single UV axis or `prop_count`/`info_lighting`.
     7. `tests/test_terrain_core.py::test_terrain_004_canyon_follows_polyline_not_endpoint_chord` — check impact of `shape_inner_islands_as_mesas` / promontory shaping.
     8. `tests/test_track_geometry.py::test_example_reachable_slope_band_is_measured_and_narrowed` — `band_fraction_off_route = 0.205` vs `< 0.145` (`band_fraction = 0.116 < 0.145` and `steeper_than_30_fraction = 0.058` pass).
     9. `tests/test_wave2_analyzer_speed.py::test_canyon_paths_reference_digests_bit_exact` — expected SHA-256 reference digest update after canyon geometry changes.
     10. `tests/test_wave2_props_speed.py::test_canyon_props_bit_exact_sha256` — expected SHA-256 / count update (`1236` vs old `642` after lush multi-tiered forest overhaul).
     11. `tests/test_wave2_props_speed.py::test_measure_footprints_bit_exact_with_and_without_obstacles` — expected reference digest update.
     12. `tests/test_wave2_props_speed.py::test_measure_footprints_shifted_obstacles_and_incremental_session_exactness` — expected reference digest update.
     13. `tests/test_wave2_props_speed.py::test_canyon_props_and_footprints_speed_budget` — asserts `len(props) == 642` (now `1236`).
     14. `tests/test_world_hull.py::test_perimeter_rims_pair_with_sky_and_cover_all_edges_and_corners` — got `31` solids vs old formula (`world_hull.py` change).
     15. `tests/test_world_hull.py::test_export_texture_frames_are_tangent_for_underlays_and_both_hulls` — asserts every displacement face uses only `[1 0 0 0] 0.25` / `[0 -1 0 0] 0.25`, failing on steep cliff tiles that now get wall-aligned stretch-compensated UV axes in `source/displacement/builder.py`.

2. **Final In-Game Eye-Level & Post-Polish Visual Verification (Loop 3)**:
   - Re-compile `Canyon`, `Coast`, and `Highlands` after the final pre-commit polish edits (`DETAIL_DENSITY = 150`, `DEFAULT_AMBIENT_LIGHT = "158 192 238 245"`, removal of thin slab `lake/rocklarge_c.mdl` from `alpine_highlands["rock_large"]`, and `high_cliff_w` rocky shoulder continuity in `core/terrain/skybox_ring.py`).
   - Run live in-game Empires capture **after closing the active Empires game session** so dedicated-server + spectator `setpos`/`setang` teleport works cleanly for **player eye-level ground shots** (specifically verifying `detail.vbsp` meadow grass & wildflowers up close at player eye height on `Canyon` and `Coast`, plus verifying the Highlands snow rim & removed `rocklarge_c` slabs).
   - Check `Coast` shoreline water boundary in-game (`tg_qa_coast_ingame_coast_shore.jpg` showed a clean lagoon and horizon, worth double-checking the far water-plane seam).
