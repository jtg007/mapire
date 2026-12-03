# Handoff — High-End Visual & Export Overhaul (V2)

**Stand:** 2026-12-03  
**Branch:** `main`

---

## 1. Was bereits umgesetzt und verifiziert wurde

Alle 6 Qualitäts-Bausteine in der aktiven V2-Pipeline (`core/`, `source/`, `config/`, `materials/`, `ui/`, `tools/`, `tests/`) sind implementiert:

1. **Nahtlose Einheit Spielwelt ↔ 3D-Skybox**
   - Shader-identische 1:16-Skybox-Materialzwillinge (`_skybox3d`) in `source/terrain_materials.py` (`SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL` sowie Coast-/Alpine-/Mesa-Zwillinge, identische `$basetexture`/`$basetexture2`, `$seamless_scale × 16`, ohne `%detailtype`/`$bumpmap`/`$detail`).
   - Exakte `border_alpha_field`-Übernahme in `core/terrain/skybox_ring.py` + `source/skybox_3d.py` sowie nahtlose Höhen- und Schulter-Fortsetzung (`_safe_border_z`, Anti-Moat-Floor-Guard, größere Corner-Fillets & matched `outer_edge`/`inner_edge` in `core/terrain/canyon.py`).
   - Mathematisch synchronisierte `env_fog_controller` ↔ `sky_camera` (`fogcolor`, `fogcolor2`, `fogblend`, `fogdir`, `fogmaxdensity` 0.65–0.72, Distanzen `/ 16`) in `core/skybox_settings.py`, `source/compiler/lighting.py` und `source/vmf_skybox_patch.py`.

2. **VRAD-Beleuchtung & Prop-Pipeline (keine schwarzen Felsen / weißen Bäume)**
   - VRAD mit `-both -StaticPropLighting -StaticPropPolys -textureshadows` (`source/compiler/lighting.py`).
   - Automatische sonnenbeleuchtete `info_lighting`-Anker + `lightingorigin` für alle Fels-Props und tiefliegende Props (`source/prop_catalog.py`, `source/base_dressing.py`, `source/empires_starter.py`).
   - Vollständiges VPK-Audit aller Katalog-Modelle (`$staticprop`-Flag, gültige Skins & Materialien): überstrahlte/kaputte Modelle (`lake/spruce_*`, `bigbush1a`, nicht-`$staticprop` `palms/palm01..04.mdl`, `imp_crateammo.mdl`, `$ssbump`-Skin `0` auf `rockcliff_cluster*`) entfernt/ersetzt (`skin=2` warm sandstone / `skin=3` granite), ergänzt um verifizierte Bäume & Büsche (`lighttree04a/b/c`, `poplar01a`, `tree_orex_static`, `rappe_fir01..04`, `rappe_pine01..02`, `bigbush2a`, `lake/busha/b/c`, `lake/ferna/b`).

3. **Realistische, mehrstufige Wälder & geologische Fels-Logik**
   - Offene flache Wiesen sind komplett frei von Steinhaufen (`0` Steine auf flacher Wiese); Felsen/Geröll spawnen streng an steilen Klippenwänden, Felsnasen und unmittelbar am Fuß steiler Hänge (`core/props.py`).
   - Dichte, 3-stufige Waldgruppen (`tree` Leitbäume + `tree_small` Mittelstufe + `bush` Unterholz/Waldrand) in Talnischen, an Hangfüßen, auf Plateaus und weiterlaufend in die 3D-Skybox (`core/terrain/skybox_ring.py`), mit sauberem Skybox-Randabstand (`_edge_margin_for_kind`) und freien Routen/Sichtlinien/Basen/Build-Plots.

4. **Lebendiger Talboden (`detail.vbsp`), organische Landwege & nicht-gestreifte Klippen**
   - 8 verifizierte Gras-/Wildblumen-Tufts + 3 weiche Rand-Tufts auf `materials/detail/detailsprites.vtf` in `source/compiler/detail_vbsp.py` und `materials/vmf_generator_assets/auto_detail.vbsp` (`DETAIL_DENSITY = 150`, sicher unter VBSPs 64K-Limit).
   - Punktsymmetrischer organischer Straßen-Mäander (`core/track_geometry.py`), natürliche Breitenvariation + ausgefranste Ränder (`source/displacement/alpha.py`), Doppelspur-Landwege (`maps/emp_mvalley/road_overlay` in `core/texture_settings.py` & `source/path_overlays.py`), saubere Trennung von Straßen-Erde (`path_alpha`) und Klippenfels (`alpha_mask`) in `source/empires_starter.py`.
   - Schräge Fels-Buttresses und Erosionsrinnen brechen vertikale Streifenmuster auf (`core/terrain/canyon.py`, `source/displacement/alpha.py`).

5. **3D-Editor-Viewport an In-Game-Look angeglichen**
   - Identischer 2-Farben-Richtungsnebel (`uFogColor`, `uFogColor2`, `uFogDir`, `uFogMaxDensity`), warmes Sonnenlicht + kühles Himmels-Ambient, 1:1-Welt-UV-Skalierung auf 1:16-Skybox-Materialien, gedrehter Anti-Tiling-Makro-Blend und einheitliche Border-Alpha-Übernahme in `ui/gl_scene_3d.py`, `ui/viewport_3d.py`, `ui/mesh_3d.py` und `source/preview_assets.py`.

6. **Loop-2-Build & 3D-Editor-Sichtprüfung abgeschlossen**
   - Realer Wine-Compile (VBSP + VVIS + VRAD `-both -StaticPropLighting -StaticPropPolys -textureshadows` + Pakfile) für alle 3 Testkarten erfolgreich:
     - `tg_qa_canyon`: `dprp=52677`, `props=1274`, `lights=1103`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_coast`: `dprp=62338`, `props=993`, `lights=782`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_highlands`: `dprp=0`, `props=1376`, `lights=1242`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
   - 12 Hardware-OpenGL-3.3-Editor-Renderings + 2D-Topdowns visuell geprüft (`Canyon`, `Coast`, `Highlands`).

---

## 2. Was noch FEHLT (offene Tests & Abschluss-Verifikation)

### A. Live-In-Game-Screenshots & visuelle Abnahme in Empires (KRITISCH — noch offen)
- **Grund:** Während der Session lief Empires/Steam aktiv (`Proton 9.0`), wodurch der isolierte Proton-/Wine-Client (`gamescope` + `hl2.exe`) wegen Prefix-Versionskonflikt bzw. fehlender Steam-Auth (`CD Key authentication invalid`) keine Live-Screenshots aufnehmen konnte.
- **Nächster Schritt (sobald Empires geschlossen ist):**
  1. Mit dem finalen Stand (inkl. Post-Loop-2-Feinschliff) `Canyon`, `Coast` und `Highlands` neu kompilieren (VBSP + VVIS + VRAD + Pakfile) und 3D-Editor-Vorschauen erneut prüfen (`DETAIL_DENSITY = 150`, `rocklarge_c.mdl` aus `alpine_highlands` `rock_large` entfernt, verstärkte `shoulder_rock`-Kontinuität am Highlands-Rand, `DEFAULT_AMBIENT_LIGHT = 245` / `DEFAULT_SUN_LIGHT = 550`).
  2. Live-In-Game-Screenshots aus **Übersichts- UND Spieler-Augenhöhe** (inkl. `detail.vbsp`-Gras-Nahaufnahme) in Empires aufnehmen (z. B. via `tools/capture_map_views.py` mit `EMPIRES_TEST_SERVER=/home/jakas/empires-dedicated-server` und `EMPIRES_CAPTURE_TOOL=temp/capture_architecture.py` oder per lokalem Launch) und jedes Bild kritisch auf Artefakte (Kastenränder, Material-/Nebelbrüche, schwarze/weiße Props, Gras-Dichte, Straßen, Klippen) prüfen.

### B. Offene Unit-/Regressions-Tests in `pytest` (16 von 1785 Tests noch rot)
Aktueller Stand unter `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 6 -q --tb=short`:  
**`1765 passed, 16 failed, 4 skipped`**

Die 16 offenen Failures teilen sich klar in 2 Gruppen auf:

1. **Veraltete Referenz-Digests / alte Soll-Konstanten (nach den absichtlichen Qualitäts-Upgrades zu aktualisieren):**
   - `tests/test_wave2_analyzer_speed.py::test_canyon_paths_reference_digests_bit_exact` (`corridor_widths`-Digest)
   - `tests/test_wave2_props_speed.py::test_canyon_props_bit_exact_sha256` (`len(props) == 1236` statt alt `642`)
   - `tests/test_wave2_props_speed.py::test_measure_footprints_bit_exact_with_and_without_obstacles` (SHA256)
   - `tests/test_wave2_props_speed.py::test_measure_footprints_shifted_obstacles_and_incremental_session_exactness` (SHA256)
   - `tests/test_wave2_props_speed.py::test_canyon_props_and_footprints_speed_budget` (`len(props) == 1236` statt alt `642`)
   - `tests/test_base_dressing.py::test_canyon_surface_grounds_bases_and_roads_with_seamless_dirt_while_keeping_cliff_rock` (prüft altes `surface.alpha_mask` am Base-Pad statt neuem `surface.path_alpha_mask`)
   - `tests/test_base_dressing.py::test_default_lighting_balance_lifts_cool_ambient_and_rotates_sun` (prüft `sun_yaw_degrees == 138.0` statt neu `142.0`)
   - `tests/test_empires_starter.py::test_atmosphere_entities_follow_the_official_map_pattern` (prüft altes festes `fogend == "26000"` statt dynamischem Skybox-`fogend = "42883.48"`)
   - `tests/test_world_hull.py::test_perimeter_rims_pair_with_sky_and_cover_all_edges_and_corners` (`31` vs `30` Solid-Anzahl)
   - `tests/test_world_hull.py::test_export_texture_frames_are_tangent_for_underlays_and_both_hulls`

2. **Echte technische Punkte zum Prüfen & sauber Nachjustieren:**
   - `tests/test_stage1_export.py::test_default_starter_export_is_aligned_to_core_grid` (`compare_heightfield_to_export` meldet `mixed_power` wegen adaptiver Power-3/Power-2-Displacement-Tiles — prüfen, ob `compare_heightfield_to_export` gemischte Powers unterstützen soll).
   - `tests/test_track_geometry.py::test_example_reachable_slope_band_is_measured_and_narrowed` (`band_fraction_off_route = 0.205` vs `< 0.145`; `band_fraction = 0.116` und `steeper_than_30_fraction = 0.058` sind grün).
   - `tests/test_build_areas.py::test_floor_relief_is_bounded_deterministic_point_symmetric_and_keeps_pads_flat`
   - `tests/test_terrain_core.py::test_terrain_004_canyon_follows_polyline_not_endpoint_chord` (`sample_world(0, -300) = 429.2 <= 500.0` auf 800×800-Mini-Testmap).
   - `tests/test_terrain_appearance.py::test_sun_brightness_and_shadows_change_the_picture` (`p5 = 101.0` vs `0.75 * median = 99.0` nach Anhebung von `DEFAULT_AMBIENT_LIGHT` auf `245`; mit z. B. `sun 580` + `ambient 240` sollten sowohl `test_lighting_compile.py` als auch `test_terrain_appearance.py` gleichzeitig bestehen).
   - `tests/test_map_tools_and_3d.py::test_moving_resource_base_and_plot_auto_updates_cleared_terrain` (besteht einzeln unter `QT_QPA_PLATFORM=offscreen`, lief nur unter `-n 6`-Last ins Timeout).
