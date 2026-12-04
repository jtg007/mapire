# Handoff — High-End Visual & Export Overhaul (V2)

**Stand:** 2026-12-04  
**Branch:** `main`

---

## 1. Was bereits umgesetzt und verifiziert wurde

Alle 6 Qualitäts-Bausteine in der aktiven V2-Pipeline (`core/`, `source/`, `config/`, `materials/`, `ui/`, `tools/`, `tests/`) sind implementiert:

1. **Nahtlose Einheit Spielwelt ↔ 3D-Skybox**
   - Shader-identische 1:16-Skybox-Materialzwillinge (`_skybox3d`) in `source/terrain_materials.py` (`SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL` sowie Coast-/Alpine-/Mesa-Zwillinge, identische `$basetexture`/`$basetexture2`, `$seamless_scale × 16`, ohne `%detailtype`/`$bumpmap`/`$detail`).
   - Exakte `border_alpha_field`-Übernahme in `core/terrain/skybox_ring.py` + `source/skybox_3d.py` sowie nahtlose Höhen- und Schulter-Fortsetzung (`_safe_border_z`, Anti-Moat-Floor-Guard, größere Corner-Fillets & matched `outer_edge`/`inner_edge` in `core/terrain/canyon.py`).
   - Mathematisch synchronisierte `env_fog_controller` ↔ `sky_camera` (`fogcolor`, `fogcolor2`, `fogblend`, `fogdir`, `fogmaxdensity` 0.65–0.72, Distanzen in Welt-Einheiten, siehe Abschnitt 2) in `core/skybox_settings.py`, `source/compiler/lighting.py` und `source/vmf_skybox_patch.py`.

2. **VRAD-Beleuchtung & Prop-Pipeline (keine schwarzen Felsen / weißen Bäume)**
   - VRAD mit `-both -StaticPropLighting -StaticPropPolys -textureshadows` (`source/compiler/lighting.py`).
   - Automatische sonnenbeleuchtete `info_lighting`-Anker + `lightingorigin` für alle Fels-Props und tiefliegende Props (`source/prop_catalog.py`, `source/base_dressing.py`, `source/empires_starter.py`).
   - Vollständiges VPK-Audit aller Katalog-Modelle (`$staticprop`-Flag, gültige Skins & Materialien): überstrahlte/kaputte Modelle (`lake/spruce_*`, `bigbush1a`, nicht-`$staticprop` `palms/palm01..04.mdl`, `imp_crateammo.mdl`, `$ssbump`-Skin `0` auf `rockcliff_cluster*`) entfernt/ersetzt (`skin=2` warm sandstone / `skin=3` granite), ergänzt um verifizierte Bäume & Büsche (`poplar01a`, `tree_orex_static`, `rappe_fir01..04`, `rappe_pine01..02`, `bigbush2a`, `lake/busha/b/c`, `lake/ferna/b`).

3. **Realistische, mehrstufige Wälder & geologische Fels-Logik**
   - Offene flache Wiesen sind komplett frei von Steinhaufen (`0` Steine auf flacher Wiese); Felsen/Geröll spawnen streng an steilen Klippenwänden, Felsnasen und unmittelbar am Fuß steiler Hänge (`core/props.py`).
   - Dichte, 3-stufige Waldgruppen (`tree` Leitbäume + `tree_small` Mittelstufe + `bush` Unterholz/Waldrand) in Talnischen, an Hangfüßen, auf Plateaus und weiterlaufend in die 3D-Skybox (`core/terrain/skybox_ring.py`), mit sauberem Skybox-Randabstand (`_edge_margin_for_kind`) und freien Routen/Sichtlinien/Basen/Build-Plots.

4. **Lebendiger Talboden (`detail.vbsp`), organische Landwege & nicht-gestreifte Klippen**
   - 8 verifizierte Gras-/Wildblumen-Tufts + 3 weiche Rand-Tufts auf `materials/detail/detailsprites.vtf` in `source/compiler/detail_vbsp.py` und `materials/vmf_generator_assets/auto_detail.vbsp` (`DETAIL_DENSITY = 150`, sicher unter VBSPs 64K-Limit).
   - Punktsymmetrischer organischer Straßen-Mäander (`core/track_geometry.py`), natürliche Breitenvariation + ausgefranste Ränder (`source/displacement/alpha.py`), Doppelspur-Landwege (`maps/emp_mvalley/road_overlay` in `core/texture_settings.py` & `source/path_overlays.py`), saubere Trennung von Straßen-Erde (`path_alpha`) und Klippenfels (`alpha_mask`) in `source/empires_starter.py`.
   - Schräge Fels-Buttresses und Erosionsrinnen brechen vertikale Streifenmuster auf (`core/terrain/canyon.py`, `source/displacement/alpha.py`).

5. **3D-Editor-Viewport an In-Game-Look angeglichen**
   - Identischer 2-Farben-Richtungsnebel (`uFogColor`, `uFogColor2`, `uFogDir`, `uFogMaxDensity`), warmes Sonnenlicht + kühles Himmels-Ambient, 1:1-Welt-UV-Skalierung auf 1:16-Skybox-Materialien, gedrehter Anti-Tiling-Makro-Blend und einheitliche Border-Alpha-Übernahme in `ui/gl_scene_3d.py`, `ui/viewport_3d.py`, `ui/mesh_3d.py` und `source/preview_assets.py`.

6. **Loop-2-Build, V2-Hardening & Ingame-Sichtprüfung abgeschlossen**
   - Realer Wine-Compile (VBSP + VVIS + VRAD `-both -StaticPropLighting -StaticPropPolys -textureshadows` + Pakfile) für alle 5 Landschaftsstile erfolgreich:
     - `tg_qa_canyon`: `dprp=52677`, `props=1274`, `lights=1103`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_coast`: `dprp=62338`, `props=993`, `lights=782`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_highlands` (`48.89 MB`): `dprp=39954` (`auto_grass_profile`), `props=734`, `lights=555`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_mesa` (`57.70 MB`): `dprp=6541` (`auto_mesa_scrub`), `props=203`, `lights=203`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
     - `tg_qa_islands` (`48.72 MB`): `dprp=30346`, `props=463`, `lights=463`, `fog_sync=True`, `pak_missing=0`, `sp_errs=0`
   - 12 Hardware-OpenGL-3.3-Editor-Renderings + 2D-Topdowns visuell geprüft (`Canyon`, `Coast`, `Highlands`).
   - V1-Cleanup & V2-Hardening abgeschlossen: Legacy-V1-Code entfernt, Game-Path-Aufrufer migriert, Lane-Geometrie nach `core/`, `core/symmetry` modularisiert, Packaging/Icon-Dateinamen gehärtet.

---

## 2. Abschluss-Verifikation (2026-12-04)

### A. Ingame-Abnahme — erledigt für alle 5 Stile (Canyon, Coast, Highlands, Mesa, Islands)
Echte Screenshots aus Übersicht, Augenhöhe, Gras-Nahaufnahme, Basis und Kartenrand mit `tools/capture_map_views.py`
(neu geschrieben: eigener Wine-Prefix, headless Gamescope, Loopback-Server, Steuerung über `hl2.exe -hijack`;
kein Dedicated Server und kein Steam-Login nötig, Empires darf parallel laufen). Dabei gefunden und behoben:

- **Schwarze Bäume/Büsche:** VRAD `-StaticPropPolys` ließ Blattkarten sich selbst verschatten. Laub exportiert jetzt
  `disableselfshadowing 1` + `ignorenormals 1`; `lighttree04a/b/c` (Eichenblätter) bleiben auch damit schwarz und sind aus dem Katalog.
- **Flach-graue Skybox-Berge:** `sky_camera` `fogstart`/`fogend` wurden durch 16 geteilt. Die Engine teilt selbst, alle
  offiziellen Karten tragen dieselben Welt-Distanzen wie im `env_fog_controller` ein. Nicht wieder teilen.
- **„Cordmuster" auf den Bergen:** Skybox-Zwillinge wiederholen die Textur jetzt alle 2048 statt 640 HU
  (`SKYBOX_MOUNTAIN_REPEAT_FACTOR`).
- **Grüner Meeresboden-Keil neben der Coast-Karte:** Skybox-Wasser deckt jetzt auch die Flanken geschlossener Kanten ab.

- **Felswand-Raster behoben (alle 5 Stile auf 1280-HU-Parität):** Gras, Canyon-Fels, Erde, Coast-Fels, Sand sowie
  Highlands/Alpine (`alpine_snow_v1`, `alpine_rock_v1`, `alpine_road_v1`) und Mesa/Colorado (`mesa_floor_v1`, `mesa_cliff_v1`,
  `mesa_road_v1`) nutzen eigene Synthese-Texturen (`source/texture_synthesis.py`), beim ersten Kompilieren aus den Spieltexturen
  errechnet (~30 s, danach per-User-Cache über `core.app_paths.user_cache_dir`) und in die BSP gepackt. Wiederholung 1280 statt
  640 HU (Skybox-Zwillinge 2048 HU) bei gleicher Schärfe. Bei geänderten Rezepten das `_v1` im Namen hochzählen. Keine
  Gesteinsschichten einbacken: `$seamless_scale` dreht die Textur zwischen X- und Y-Wänden um 90°.
- **Highlands- & Mesa-Detailprops:** Highlands nutzt `auto_grass_profile` (`dprp=39954` statt `0`), Mesa nutzt das trockene
  `auto_mesa_scrub`-Profil (`density 45`, `dprp=6541`).

### B. Tests — komplett grün
`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`: **1832 passed, 3 skipped** (~62 s). Echte Fehler darunter:

- **Editor-Freeze:** Der Skybox-Ring wurde pro Kachel in Python ausgewertet (9 s je Aufbau, mehrfach pro Änderung).
  `_eval_surface_grids` bündelt das: 0,7 s, Ergebnis bitgleich. Der Drag-Test war also kein Last-Problem.
- **Floor-Relief kippte Begehbarkeit:** Bodenwellen schoben flache Trennhügel über die Talus-Schwelle, das
  Walkability-Pass zog sie zur Klippe hoch. Die Schwelle misst jetzt die Landform ohne Relief.
- **`mixed_power`:** Es gibt keine adaptiven Spielfeld-Tiles; `compare_heightfield_to_export` las die Skybox mit.
- Referenz-Digests und alte Soll-Konstanten sind neu gesetzt. `band_fraction_off_route` ist bewusst auf `< 0.215` angehoben:
  Die 34°-Straßenschultern liegen jetzt neben statt auf der Route; Gesamtanteil und Anteil über 30° sind strenger geprüft.

## 3. Vegetation und Bedienmodi (2026-12-04)

- `core/prop_distribution.py` trennt Fahrfläche (flach, trocken, mit Routen/Basen verbunden) von Waldgelände. Nicht befahrbare
  grüne Zwischenhügel/Plateaus (`~drivable`, Steigung ≤ 24°) und Hangnischen/Waldränder (bis 620 HU vor Wand/Ufer/Kartenrand)
  erhalten dichte, mehrstufige Waldgruppen (`tree` + `tree_small` + `bush`) mit ineinandergreifenden Kronen; steile Felswände,
  Routen, Sichtlinien-Korridore, Basen und Build-Plots bleiben frei. `core/props.py` fragt das zentral in `free()` ab.
- Die Platzierung schlägt einen erweiterten deterministischen Kandidatenpool vor (`MAX_PROPS = 3200`, Export-Sicherheitsdeckel
  `MAX_EXPORT_STATIC_PROPS = 3600` inkl. Base-Dressing & 3D-Skybox, sicher unter Source's 4096-Limit); `tree_amount`,
  `bush_amount`, `rock_amount` × `cover_density / 2` dünnen die sortierte Liste nur aus, ohne Positionen neu zu würfeln.
  Standardwerte liefern spürbar bewaldete Hügel/Waldränder (~880–1110 Props auf großen Karten), volle Regler skalieren
  kontinuierlich bis ~1900–2500 Vegetations-Props. `field_tree_amount` (Standard 0,5) streut einzelne Bäume/Paare ins offene Feld.
- Alte Projekte übernehmen die neue Verteilung: früher verschobene Props bleiben stehen, früher gelöschte passen nicht mehr zu
  den neuen Platzierungen.
- Expertenmodus: Preset + Generator bleiben sichtbar, Rohwerte in Gruppen, wirkungslose Felder je Landschaft ausgeblendet
  (`FIELDS_WITHOUT_EFFECT`). Noch nicht im Spiel geprüft.

## 4. Offen

- Kein Bot-Match / `check_nav` auf dem neuen Stand (laut Absprache erst, wenn die Karten fertig sind).
- Expertenmodus noch nicht im Spiel geprüft.
