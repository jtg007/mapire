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

---

## 5. Next-Level 3-Paket-Ausbau — Session-Handoff (2026-12-04)

**Arbeitsmodus:** Pro Session wird **genau 1 Paket** umgesetzt und vollständig getestet (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`). Nach Abschluss jedes Pakets wird dieser Abschnitt aktualisiert und **pausiert**.

### Paket 1 (Session 1): Echtzeit-Sonnenschatten & „Walk / Tank Test-Drive" — ABGESCHLOSSEN

- **Echtzeit-Directional-Shadow-Mapping & Nahbereichs-Gras (`ui/gl_shadows_3d.py`, `ui/gl_scene_3d.py`, `ui/viewport_3d.py`):**
  - Portables OpenGL-3.3-Core-Shadow-FBO (`QOpenGLFramebufferObject` mit `GL_R32F` + Hardware-Depth, 2048×2048, null `PyOpenGL`-Abhängigkeit, Dirty-Flag-Caching ohne Neu-Render beim Kamera-Orbit/Fahren).
  - Texel-gesnappte orthografische Lichtmatrix (`compute_sun_light_mvp`) über Spielfeld-Bounds inkl. `z_scale`; Shadow-Caster für Terrain-Heightfield, VMF-Batches und StudioMDL-Props (inkl. Alpha-Test-Laub-Silhouetten).
  - 3×3-PCF Soft-Shadow-Sampling (`sampleSunShadowPCF`) in `TERRAIN_FRAG`, `PROP_FRAG`, `WATER_FRAG`, `VMF_MAT_FRAG` und `GRASS_FRAG`.
  - Deterministischer Nahbereichs-Gras-Tuft-Builder (`build_grass_tuft_mesh`, 2 gekreuzte Quads pro Büschel, Wind-Animation, Distanz-Fade 1050..2250 HU analog `cl_detaildist`, Biom-Farbpaletten).
  - Neue persistente Toggles `Sun Shadows` (`viewport3d/sun_shadows`) und `Grass Preview` (`viewport3d/grass_preview`) im 3D-Overlays-Popover (`QSettings`, Standard: aktiv).
- **Deterministische Infanterie- & Heavy-Tank-Testfahrt (`core/playtest_sim.py`, `ui/playtest_mode_3d.py`, `ui/viewport_3d.py`):**
  - 100 % Qt-freies Physikmodell in `core/playtest_sim.py`:
    - **Walk Mode (Infantry):** 64 HU Augenhöhe / 28 HU Ducken (`Ctrl`), Sprint (`Shift`), Sprung (`Space`), 45°-Steigungsgrenze + Abrutschen, Schwimmen ab `water_level_hu`, Kartenrand- & Hindernis-Kollision.
    - **Drive Mode (alle 14 offiziellen Empires-Fahrzeuge, BE & NF — `core/playtest_vehicles.py`, `core/playtest_vehicle_physics.py`):** BE & NF Jeep, APC, AFV / Light Tank, Medium Tank, Heavy Tank, Artillery Tank und Command Vehicle mit echten Ingame-StudioMDL-Modellen (Wanne + unabhängiger Turm + Kanone auf exakten Bone-Pivots aus den VPKs, automatischer Fallback ohne VPKs) sowie exakten Ingame-Werten aus `scripts_dir.vpk` (`scripts/vehicle_engines.txt` Standard-/Jeep-/Commander-Engines: 25–75 mph, 800–2550 HP; `scripts/surfaceproperties.txt` `jeeptire` 1,337 × Terrain 0,80 → kombinierte Reibung `1,034`; `scripts/vehicle_*.txt` `Neutral Turn Factor` & `Seat 1 Min/Max Pitch`; `scripts/*/vehicles/ground/*/*.txt` `massoverride`, `addgravity`, `wheel.radius`, Achsenzahl, `skidallowed`, `degreesSlow`/`degreesFast`, Lenkraten). Mehrachsige Federungs- & Bodenkontakt-Physik ohne falsches Feststecken auf sanften Hügeln/Tälern, echtes Aufsitzen auf scharfen Kuppen (`BEACHED / HIGH-CENTERED`), Steilwand-Stoßfänger-Stopp (`NOSE DIG`), seitliches Abrutschen & Kippgefahr (`SIDE SLIP` / `TIPPING!`), Wasser-Absaufen (`FLOODED`), Ketten-Pivot vs. Rad-Ackermann-Lenkung, Hull-Down-Sichtlinienprüfung (`hull_down_clear`), `R`-Unstuck-Taste, 1:1-Empires-Steuerung (freies Maus-Zielen, mitdrehende Turmkamera bei `A`/`D`, Fadenkreuz + Wannen-/Turm-Ausrichtungsanzeige), `F`/`C`/Mausrad 1st/3rd-Wechsel und Fahrzeugwechsel per Header-Dropdown (`BE Heavy ▾`) oder `[` / `]`.
    - **Sinnvoller Basis-Spawn & Fokus-Stabilität (`find_playtest_spawn_point` in `core/playtest_sim.py`, `ui/playtest_mode_3d.py`, `ui/viewport_3d.py`):** Beim Einstieg aus dem Editor starten BE-Fahrzeuge (und Walk) automatisch auf einer flachen, trockenen Fläche direkt neben der **BE-Basis**, NF-Fahrzeuge direkt neben der **NF-Basis**, jeweils mit Blickrichtung in die offene Lane Richtung Feindbasis/Kartenmitte (Hot-Swap während der Fahrt behält die aktuelle Position). `PlaytestModeBar`-Buttons tragen `NoFocus` und `_GLCanvas3D` hält Tastaturfokus auch nach Dropdown-Auswahl und `Tab`.
  - UI-Integration: Gedockter `Editor | Walk | Drive + Fahrzeug-Dropdown`-Umschalter im 3D-Header (`F5` / `Shift+F5`, `Esc` stellt exakt die vorherige Editor-Kamera + `z_scale` wieder her), physische Scancodes (QWERTY/QWERTZ/AZERTY), Live-Telemetrie-HUD (`PlaytestTelemetryHud`) und Partial-Clip-Repaint-Schutz in `_GLCanvas3D.paintEvent`. Funktioniert auch auf importierten VMF-Szenen.
- **Verifikation Paket 1:**
  - Neue Domain-Tests: `tests/test_playtest_sim.py` und `tests/test_gl_shadows_3d.py`.
  - Echter Hardware-OpenGL-3.3-Check unter Wayland: Shadow-FBO `available=True`, alle Shader kompiliert, sichtbarer Schattenkontrast (`max_diff=128`), 43.200 Gras-Vertices sowie alle 14 BE- & NF-Ingame-Fahrzeug-MDLs (inkl. 3/4-Sichtprüfung von Turm-/Kanonen-Pivots) verifiziert.
  - Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1875 passed, 3 skipped**.

---

### Ingame- & Playtester-Feedback (vor/mit Paket 2 & 3 beheben)

Aus echten Ingame-Tests & Community-Playtester-Rückmeldungen (`emp_procedural_canyon` / `emp_procedural_smallcanyon` / `Xiam`, Windows) stammen **6 konkrete Punkte**:

1. **Fehlender Nebel & schwarzer Far-Clip-Streifen am fernen Kartenrand („Fog is still missing it seems"):**
   - Am hinteren Ende der spielbaren Canyon-Karte zeigt sich im Spiel ein **schwarzer abgeschnittener Streifen** vor den 3D-Skybox-Bergen, und im spielbaren Tal fehlt sichtbarer atmosphärischer Tiefennebel.
   - **Prüfpunkte für Session 2:**
     - Entity-Lump der exportierten/kompilierten `emp_procedural_canyon.bsp` prüfen (`env_fog_controller`: `fogenable "1"`, `spawnflags "1"` (Master), `farz "-1"`, `fogstart`/`fogend`/`fogmaxdensity`; `sky_camera`: ungeteilte Welt-Distanzen, `fogenable "1"`).
     - Prüfen, ob in Empires `env_fog_controller` per `logic_auto` (`TurnOn`) aktiviert werden muss oder warum `fogstart`/`fogend` bzw. `farz` im Spiel nicht greifen (ggf. zu hohe `fogstart`/`fogend`-Werte durch `compute_dynamic_skybox_fog_distances`, sodass im spielbaren Tal kaum Nebel sichtbar ist, sowie Ursache des schwarzen Far-Cutoffs am Canyon-Ende: `farz`, `world_hull`/Skybox-Lücke oder VVIS-Leaf-Culling).
2. **Waldverteilung wirkt noch wie einzeln verstreute Bäume statt kompakter Waldstücke („still feels like scattered trees instead of small patches of forest"):**
   - Die Bäume im Tal stehen trotz höherer Anzahl relativ gleichmäßig verteilt statt in **klaren, dichten Baumgruppen/Wald-Inseln** mit freien Wiesen dazwischen.
   - **Ansatz für Session 2 (passt direkt zu Paket 2 / `core/prop_distribution.py` + V2-Foliage-Zonen):**
     - Stärkeres Cluster-/Grove-Gating (kompakte Wald-Patches mit dicht stehenden Leitbäumen + Mittelstufe + Büschen als Unterholz am Rand, und dazwischen deutlich offenere, baumfreie Wiesenkorridore).
3. **Symmetrisches Löschen bei aktivem Symmetriemodus („I forgot symmetry doesn't delete stuff on both sides so there's a leftover build plot on the right side"):**
   - Ist ein Symmetriemodus aktiv (`180°`, `X`, `Y`), muss das Löschen (`Delete` / `X`) von `BuildPlot`, `Resource`, `ManualProp`, `Junction` und `Route` in 2D **und** 3D auch das gespiegelte Gegenstück auf der anderen Kartenseite mitlöschen (analog zu Platzieren/Verschieben/Breitenänderung, als ein gemeinsamer Undo-Schritt!).
4. **Bäume regenerieren nach dem Löschen von Build Plots nicht zuverlässig + direkter Wald-Radierer („I did manage to clear some areas by putting build plots and then deleting them, it doesn't always regenerate the trees"):**
   - **Bug prüfen (Session 2):** Prüfen, warum das Löschen eines `BuildPlot` nicht immer die prozedurale Baum-/Prop-Verteilung neu berechnet (`ProjectController`, `generation_inputs`, `TerrainWorker` / Prop-Refresh-Pipeline).
   - **UX-Lösung (Paket 2):** Ein direkter **Foliage-Erase-/Exclusion-Brush** (Sperrzonen / Bäume wegradieren mit Live-Symmetrie), damit Mapper keine Build-Plot-Workarounds mehr brauchen, um Lichtungen zu schaffen.
5. **Laufenden Compile abbrechen können („a way to cancel compiling while it's running"):**
   - Während VBSP / VVIS / VRAD läuft (`Compiling... XX%`), braucht die UI einen **Cancel-Compile-Button** (bzw. Klick auf den laufenden Progress-Button), der den aktiven Subprozess sauber plattformübergreifend (Windows native `vbsp.exe`/`vvis.exe`/`vrad.exe` und Linux Wine-Prozessbaum via `Popen` + `terminate()`/`kill()` ohne verwaiste Compiler-Prozesse) abbricht und die UI sauber zurücksetzt. (Kann direkt in Session 2 oder zusammen mit den Compile-Profilen in Paket 3 umgesetzt werden – hoher UX-Nutzen, klein & klar abgegrenzt in `source/compiler/service.py` + `ui/compile_worker.py`!)
6. **Re-Compile-Fehler auf Windows nach Editieren (z. B. Build Plot löschen), der nach Mapire-Neustart sofort verschwindet („Huh, I only removed that plot and now it's failing to compile … Restarted mapire and now it works fine"):**
   - **Beobachtung (Windows, `emp_procedural_smallcanyon_compile_starter.log`):** VBSP, VVIS und der erste VRAD-Durchlauf (`Ready to Finish` + Object-Table) liefen sauber durch; erst danach schlug der Compile-Schritt fehl (z. B. VRAD-HDR, Pakfile-Packing oder Kopieren/Überschreiben der `.bsp` / `.vmf` / `.log`). Nach einem Neustart von Mapire kompilierte exakt dasselbe Projekt fehlerfrei.
   - **Prüfpunkte für Session 2:**
     - Alle Datei-Handles im Compile-, Pakfile-, VPK- und Deploy-Pfad auf Windows-File-Locks prüfen (`source/compiler/service.py`, `source/compiler/pakfile.py`, `source/deployment/`, `ui/compile_worker.py`): bleiben geöffnete Handles, offene Subprocess-Pipes, temporäre `.bsp`/`.vmf`-Dateien oder `QSettings`/Cache-Referenzen nach einem vorherigen Compile in derselben Session offen (`WinError 32` / `PermissionError` beim Überschreiben)?
     - Prüfen, ob das Löschen eines `BuildPlot` im laufenden Zustand veraltete Compile-/Export-Pfade oder -Caches in `MainWindow` / `CompileWorker` zurücklässt und ob die echte Fehlerursache/Exception aus den letzten Log-Zeilen nach VRAD klar im UI-Fehlerdialog angezeigt wird (statt abgeschnittenem Log).

---

### NÄCHSTER SCHRITT → Paket 2 (Session 2): Ingame-Fog/Wald-Patches + Ramp-Brush, Texture-Alpha-Painting & V2-Foliage-Zonen / Prop-Picker

**Ziel:** Volle künstlerische Direktkontrolle im 2D- & 3D-V2-Editor unter strikter Wahrung von `Preview = Export`, Determinismus, Symmetrie (`180°`, `X`, `Y`, `4-way`), Cross-Platform (Windows & Linux) und der Monolith-Grenze (< ~1.000 Zeilen pro neuem Modul).

**Konkrete Bausteine für Session 2:**
1. **Panzertauglicher Ramp-Brush & Roughen-Sculpt (`core/terrain/grade_ramp.py` + `core/terrain/sculpt.py`):**
   - `SculptKind.RAMP` (Klick A → Ziehen B verbindet `z(A)` und `z(B)` mit einstellbarer Breite + C2-Böschungen; 2D/3D-Vorschau zeigt Live-Länge & Steigungswinkel farbcodiert grün ≤ 20° / gelb 20–28° / rot > 28°).
   - `SculptKind.ROUGHEN` (deterministisches lokales fBm-Mikrorelief). Volle Symmetrie + Undo/Redo.
2. **Nicht-destruktives 2D/3D Texture-Alpha-Painting (`core/texture_paint.py` + `core/texture_settings.py` + `core/serialization.py` + `source/displacement/alpha.py` + `source/preview_assets.py`):**
   - Serialisierbare `TexturePaintStroke`-Liste auf `TextureSettings.paint_strokes` (außerhalb von `generation_inputs`, sodass Malen weder Heightfield noch Props invalidiert!).
   - Pinselmodi: *Cliff/Rock malen*, *Grass/Floor wiederherstellen*, *Dirt/Gravel malen* und *Paint radieren*.
   - Exakte `Preview = Export`-Parität: dieselbe Alpha-Auswertung speist GPU-Preview (`source/preview_assets.py`) und VMF-Displacement-Alpha (`source/displacement/alpha.py`).
3. **V2-Polygon-Wald-/Geröllzonen, Prop-Spray-Brush & VPK-Prop-Browser (`core/prop_zones.py`, `ui/prop_brush_tool.py`, `ui/prop_picker_dialog.py`):**
   - Polygon-Zonen (analog `core/scene/procedural_zones.py`) im nativen V2-`ProjectState` (Wald-, Busch-, Fels-, Sperrzonen inkl. Symmetrie & 3600-Static-Prop-Deckel).
   - Optionales explizites `model_path` auf `ManualProp` (`core/layout.py`) + durchsuchbarer 3D-Prop-Picker über alle auditierten Katalog-Modelle (`source/prop_catalog.py`) + Multi-Select-Verschieben/Drehen.
4. **Tests & Session-Gate 2:**
   - Neue Domain-Tests: `tests/test_grade_ramp.py`, `tests/test_texture_paint.py`, `tests/test_prop_zones.py` (inkl. Serialisierungs-Roundtrip & `Preview = Export`-Alpha-Parität).
   - `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` komplett grün.
   - Danach **pausieren** und `HANDOFF.md` für **Paket 3** aktualisieren.

**Copy-&-Paste-Startprompt für Session 2:**
> Lies `AGENTS.md` und Abschnitt 5 von `HANDOFF.md`. Paket 1 ist abgeschlossen. Behebe zuerst die 6 dokumentierten Ingame-/Playtester-Punkte (1. fehlender Nebel + schwarzer Far-Clip-Streifen am Canyon-Ende, 2. dichte Wald-Patches statt gleichmäßig verstreuter Bäume, 3. symmetrisches Löschen bei aktivem Symmetriemodus, 4. zuverlässige Prop-Regeneration nach Build-Plot-Löschung, 5. Cancel-Button zum sauberen Abbrechen laufender Compiles, 6. Windows-Re-Compile-Fehler nach Edit/Plot-Löschung, der erst nach Mapire-Neustart verschwindet — File-Handles/Locks & Compile-State prüfen) und setze danach ausschließlich **Paket 2** (Ramp-/Roughen-Brush, nicht-destruktives 2D/3D Texture-Alpha-Painting mit `Preview = Export` und V2-Foliage-Zonen / Erase-Brush / Prop-Picker) sauber modular um. Verifiziere mit neuen Domain-Tests und der kompletten Pytest-Suite (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`), aktualisiere `HANDOFF.md` mit dem Übergabestand + Startprompt für Paket 3 und pausiere danach.

---

### Danach geplant → Paket 3 (Session 3): Auto-VIS-Blocker, Compile-Profile, Rush-Timing-Analyse & Brücken/Bunker-Prefabs

- `source/vis_optimization.py`: Automatische vergrabene `tools/toolsnodraw`-Kerne in Bergrücken (Weiterentwicklung von `tools/prepare_vis_blockers.py`) + sichere `func_viscluster` über offenen Talbecken.
- `source/compiler/`: Compile-Profile `Fast Draft` (`vvis -fast` / `vrad -fast`) vs. `Final HDR Release` + expliziter 1-Klick-Button „Launch Map in Empires" (Windows & Linux).
- `core/analysis/rush_timing.py`: Fahrzeit-/Rush-Asymmetrie-Analyse (Jeep / Heavy Tank / Infanterie BE vs. NF zu allen Resources).
- `core/structures.py` + `source/structures_vmf.py`: Symmetriefähige Brücken-, Bunker- und Stützmauer-Prefabs (`func_detail` + verifizierte Props) inkl. 2D/3D-Vorschau und Starter-VMF-Export.
