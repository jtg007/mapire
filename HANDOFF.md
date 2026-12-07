# Handoff — High-End Visual & Export Overhaul (V2)

**Stand:** 2026-12-07  
**Branch:** `main`

---

## 0000. AP 1–5 + Vorgezogenes AP 7 (DX9-HDR-QA) Abgeschlossen & Nächster Fokus: Blender ↔ Mapire Bridge + Blender MCP (2026-12-07)

### Aktueller Stand (`main`, AP 1–5 + AP 7 Baseline-QA abgeschlossen)
Alle fünf graphify-priorisierten Arbeitspakete sowie das vorgezogene gebündelte DX9-HDR-Ingame-QA-Gate (AP 7, vor der Blender-Integration) aus `TODO.md` wurden umgesetzt, real in Empires DX9 HDR geprüft und vollständig getestet:
- **AP 1 (`9a0e96c`):** Einheitlicher Schema- & Command-Vertrag (`symmetry_mode`, `default_height_variation_hu`, Pro-Route/Junction-Multiplikatoren & Floor-Undulation, `PropCategoryModels`, `UpdateBuildPlot`, `UpdatePropZone`, `SculptFalloff`).
- **AP 2 (`11737fe`):** Vereinte untere Studio-Kontextleiste (`ui/selection_context_bar.py`), Inline-Editoren für `BuildPlot`, `PropZone`, `Resource.value_multiplier`, Quick Actions (`Duplicate`, `Mirror/Sync Sym`, `Focus Camera`), Sculpt-Falloff-Toggle und Symmetrie-Persistenz.
- **AP 3 (`e393662`):** Gepinntes, skalierbares, einklappbares und abdockbares Minimap-Panel rechts (`ui/minimap_preview.py`, `ui/minimap_dock.py`, `Ctrl+M`).
- **AP 4 (`28f4e67`):** Clearing-Radius `resource_pad_radius_hu`, Projekt-Default `Variation`, Pro-Route/Junction-Feintuning (`core/prop_tuning.py`), `rock_amount` bis `4.0×` und Kategorie-Prop-Picker (`ui/prop_categories_dialog.py`).
- **AP 5 (`6e92e4f`):** Interaktive 2D/3D-Taktik-Overlays:
  - **Building Visualizer (`H`):** `core/analysis/building_visualizer.py` + `ui/building_visualizer_tool.py` — alle 16 BE/NF-Gebäude aus `footprints.py` (`HULLS_HU`) & `scripts/buildings.txt` (`CollisionRadius`/`Height`/`Cost`), drehbarer Grün/Rot-Ghost (`Q`/`E`, `[`/`]`), Pin/Unpin + `Keep Pins` über 2D/3D-Wechsel.
  - **Artillery Range Finder (`Y`):** `core/analysis/artillery_range.py` + `ui/artillery_range_tool.py` — empirisch verifizierte Empires-2.39-Werte (`sv_gravity = 800 HU/s²` aus `empires/bin/server.dll` & `client.dll`; Rohrwinkel `15°–85°` aus `vehicle_*_arty_tank.txt`; 4 Geschütze aus `scripts/vehicle_weapons.txt`: Small `7 563 HU`, Med `10 286 HU`, HE `12 071 HU`, Ranged `16 333 HU`), optionale `Terrain ΔZ`-Höhenkompensation, `Min 85°`-Totzonen, Mehrfach-Pinning & 3D-HUD-Labels.
- **AP 7 — Vorgezogenes gebündeltes DX9-HDR-Ingame-QA-Gate (vor Blender):**
  - Reale `FINAL_HDR`-Kompilierung (`VBSP` + volles `VVIS` + `VRAD -both -StaticPropLighting -StaticPropPolys -textureshadows` + Pakfile + Offline-Fallback-Cubemaps) & Gamescope/Wine-DX9-HDR-Screenshots für zwei 22k×16k-Expertenmodus-Testkarten (`tg_ap7_canyon_expert` mit `rock_amount=3.5`, Lush-Main- vs. Rocky-Flank-Route, `resource_pad_radius_hu=440`, Custom-5-Kategorien inkl. `rockcliff_cluster02a` `skin=2`, `SculptFalloff`; `tg_ap7_coast_maxrock` mit `rock_amount=4.0`, `resource_pad_radius_hu=360`, Custom-Palmen/Farnen/Granitfelsen, Wasser/Cubemaps).
  - **Ergebnis nach Fixes:** `Preview = Export` **0 Abweichungen**; `0.0%` / `0.002%` Zero-HDR-Samples; `physics 0.7%–0.8%` bei aktivem `LUMP_PHYSDISP`; `fog_sync=True`, `farz=49152`, `pak_missing=0`; `client-console.log` **0** `SOLID_VPHYSICS`-Fehler, **0** `Couldn't get HDR` / `defaultcubemap`-Meldungen (`24` / `32` Offline-Fallback-Cubemaps eingepackt), **0** Map-/Material-Fehler; Expertenmodus-UI (`FIELDS_WITHOUT_EFFECT`) verifiziert; `<game>/maps/` sauber.
  - **Behobene QA-Befunde:**
    - `source/prop_catalog.py` & `source/environment_dressing.py`: VPK-`.phy`-Audit aller 60 Katalog-/Akzentmodelle — `rockmedium_varc.mdl` exportiert `SOLID_BBOX` (`"2"`) für echte Kollision, `lake/fence.mdl` `SOLID_NONE` (`"0"`) ohne Engine-Fehler-Spam.
    - `core/props.py` (`_cliff_and_talus_rock_dressing`) & `core/prop_tuning.py` (`extra_rock_dressing`, `boost_local_route_props`): korrekte Coast-X-Spiegelung (`[:, ::-1]` / `(-x, +y)`) + Wasser-Guard (`water_level_hu + 24 HU`, Coast-Felsen bei `rock_amount=4.0` von `20` → `115` trockene Küstenfelsen), und geboostete Büsche bleiben strikt abseits der Fahrbahn (`route_edge_all >= 24 + jitter_margin`, `84 HU` Abstand).
    - `tools/build_map.py`: `inject_fallback_cubemaps_into_bsp` analog zu `ui/compile_worker.py` ergänzt.
    - **Straßen- & Dual-Blend-Qualität (`source/path_overlays.py`, `source/displacement/alpha.py`, `source/empires_starter.py`, `source/export.py`, `source/texture_synthesis.py`, `source/preview_assets.py`, `source/terrain_appearance.py`):** einheitlicher `TRACK_OVERLAY_MEANDER_HU = 120 HU` + 1:1-`explicit_polylines`-Sync zwischen `info_overlay` und optionalem `route_path_width_hu` (0 Versatz, inkl. 2D/3D-`Preview = Export`), kein redundantes Displacement-`track_bed` im Standard-Overlay-Modus, weiches Multi-Ring-Ausblenden in `_stitch_dual_blend_seams` (`d=0/1/2`), Erhalt der `Coast`-Strände bei `route_path_width_hu > 0` sowie Farbabgleich `earth_v3` → `earth_v4` (warmes Lehmbraun passend zu `country_dirt_track`).
- **Verifikation:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **2153 passed, 4 skipped, 0 failed**; `core/`-Purity **0 Verstöße**; `graphify-out/graph.json` synchron. *(Hinweis: Lokale Commits sind aktuell ahead of `origin/main` — noch nicht gepusht.)*

---

### Nächster genehmigter Arbeitsblock (Startpunkt nach Pause): Mapire ↔ Blender Bridge + Blender MCP (Komplettpaket)

**Ziel des Users:** Eigene hochwertige Map-Prefabs (statt Platzhalter-Brushes) mit **Blender + Blender MCP** bauen lassen und Blender sinnvoll direkt mit Mapire verbinden.

#### System-Bestandsaufnahme (bereits vorhanden & verifiziert)
- **Blender 5.3.0** (`/usr/bin/blender`) und **`uvx`** (`/home/jakas/.local/bin/uvx`) sind installiert.
- **`Empires/bin/studiomdl.exe`** liegt direkt neben `vbsp.exe` im Empires-Installationsverzeichnis.
- **Mapire-Bestand:** nativer Python-VTF-7.2-Writer (`source/skybox_2d.py`, `source/texture_synthesis.py`), Windows/Wine-Prozess-Launcher (`source/compiler/launcher.py`, `process_runner.py`), 3D-StudioMDL-Renderer (`source/mdl_read.py`), automatische Erkennung loser `$staticprop`-MDLs unter `empires/models/` (`source/prop_catalog.py:discover_vpk_static_props`) und automatischer BSP-Auto-Packer inkl. `.vvd`/`.dx90.vtx`/`.phy` & `.vmt`/`.vtf` (`source/compiler/pakfile.py:pack_custom_assets`).
- **Architekturvorteil:** Es werden **weder Crowbar noch VTFEdit noch externe Blender-Source-Tools** benötigt — die gesamte `.blend → .smd/.vtf/.vmt/.qc → studiomdl.exe → .mdl`-Pipeline läuft plattformübergreifend (Windows & Linux) direkt über Mapire.

#### Umsetzungsplan für die nächste Session (4 saubere Bausteine, alle neuen Module < 1.000 Zeilen)
1. **Core/Source-Bridge (`source/blender_bridge.py`, neu):**
   - Cross-Platform-Erkennung von `blender` (PATH, Standardpfade Windows/Linux, konfigurierbarer Pfad) und `studiomdl.exe` (`<empires_root>/bin/studiomdl.exe`, nativ auf Windows / Wine/Proton auf Linux).
   - **Mapire → Blender Maßstabs-Template:** generiert/öffnet per `blender --background --python ...` eine `.blend`-Vorlage im exakten Empires-Maßstab (`1 BU = 1 HU`) mit Referenz-Soldat (`72 HU`), Panzer (`220×130 HU`), Fahrspur (`384 HU`) und sauber getrennten Collections `Visual` + `Collision` (optional plus aktuellem Map-Terrain-Ausschnitt als Referenz-`.obj`).
   - **Headless Blender → Source-`.mdl`-Pipeline:**
     - Embedded Blender-Exportskript (`blender --background <file.blend> --python ...`): schreibt `Visual` als Source `.smd` (Normals, UVs, Materialnamen), `Collision` (oder automatische konvexe Sub-Hüllen) als `*_phys.smd` und exportiert/backt Texturen (ImageTexture / Principled BSDF) als PNG.
     - Native Konvertierung der PNGs zu mipmapped Source-`.vtf` + `.vmt` (`VertexLitGeneric`) über Mapires Python-VTF-Writer.
     - Automatische `.qc`-Generierung (`$staticprop`, `$surfaceprop`, `$cdmaterials`, `$collisionmodel` mit `$concave` & `$maxconvexpieces`) + `studiomdl.exe`-Ausführung nach `empires/models/mapire_custom/<name>/` & `empires/materials/models/mapire_custom/<name>/`.
     - Post-Compile-Verifikation über `source/mdl_read.py` (`$staticprop`-Flag, Bounds, Begleitdateien & Materialien) + gezielte Cache-Invalidierung in `prop_catalog` und `mdl_read`.
2. **Agent-/CLI-Brücke (`tools/compile_blender_prefab.py`, neu):**
   - Dünne CLI um `source/blender_bridge.py`, damit der Agent nach dem Modellieren in Blender (via Blender MCP) sofort kompilieren, prüfen und Fehler/Diagnostics auswerten kann.
3. **Editor-UI & Live-Hot-Reload (`ui/blender_prefabs_dialog.py`, neu + dünne Hooks in `ui/main_window.py`, `ui/prop_picker_dialog.py`):**
   - Prefab-Bibliothek (`prefabs/*.blend` + kompilierte `models/mapire_custom/*.mdl`) mit 3D-Vorschau (`PropModelPreview3DWidget`), Buttons **„New in Blender (Empires Scale)“**, **„Send Terrain Slice to Blender“**, **„Compile / Recompile .mdl“** und optionalem **Live-Hot-Reload** (`QFileSystemWatcher` auf `.blend` → automatisches Recompile & Live-Refresh im 2D/3D-Viewport und Prop-Picker).
   - Optional (2. Schritt): Platzhalter-Strukturen (`Bridge`, `Bunker`, `Retaining Wall`, AP 6 `Coast House`) um wählbare Blender-MDL-Assets erweitern.
4. **Blender-MCP-Setup für Antigravity:**
   - `blender-mcp` (`uvx blender-mcp`) in der Antigravity-MCP-Konfiguration einrichten und das Blender-Add-on für Blender 5.3 aktivieren/testen, um direkt im laufenden Blender-Fenster erste echte Empires-Prefabs zu bauen (z. B. Coast House, Bunker, Brücke, Deckung).
5. **Verifikation:**
   - Neue Tests (`tests/test_blender_bridge.py` — SMD/QC/VMT/VTF-Generierung, Path-Sanitizing, Windows/Linux-Arg-Building, Mock- & ggf. Live-Blender-Smoke), `core/`-Purity `0`, `pytest -n 8 -q` grün, `graphify update .`.

*(Danach weiter gemäß `TODO.md`: AP 6 Coast House — direkt als echtes Blender-Prefab — inkl. gezielter Prefab-DX9-HDR-Nachprüfung und optionalem Bot-Match/`check_nav`.)*

---

## 000. Docked Studio Context Bar, Contextual Delete & View Menu Cleanup (2026-12-07)

Die kontextabhängige Werkzeug- und Auswahlleiste wurde als vollwertige, überlappungsfreie Studio-Leiste neu aufgebaut, das Delete-Werkzeug kontextuell in die Auswahlleiste verlagert und das `View`-Menü von Duplikaten bereinigt:

- **Angedockte 40-px-Studio-Kontextleiste (`ui/tool_options_bar.py`, `ui/tool_option_icons.py`, `ui/theme.py`, `ui/inspector_ui.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
  - Ersetzt die schwebende Box über der Kartenkante durch eine bündige, vollbreite Studio-Leiste direkt über dem `ActiveToolBanner` (in 2D und 3D) — ohne Überlappung mit Map-Canvas, `22k × 16k`-Badge oder `MapCursorHud`.
  - 2×-oversampelte Dual-State-Vektor-Icons (automatischer Kontrastwechsel auf aktivem Brenodi-Blau) für alle Sculpt-, Prop-, Struktur-, Block-Zones- und Aktions-Buttons; Biom-Farb-Swatches für alle Texture-Paint-Modi.
  - Einheitliche 26-px-Höhe, eingelassene Segment-Kapseln, 1-px-Trennstriche sowie `ScrubSlider` (mit unterer Akzentlinie, Tabular-Monospace-Werten, Mausrad-Nudging und Doppelklick-Reset) statt klassischer `QLabel + QSlider`-Paare — auch in `RouteInspector`, `JunctionInspector`, `ResourceInspector` und `BaseInspector`.
  - Responsive Dichte: dichte Segmentgruppen wechseln bei schmalen Viewports automatisch in kompakte Icon-Pills; ein rahmenloser Horizontal-Scroll-Container verhindert jegliches Abschneiden.
- **Kontextuelles Löschen statt Seitenleisten-Werkzeug (`ui/map_overlay.py`, `ui/tool_options_bar.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
  - `EditorTool.DELETE` aus der linken Tool-Rail (`MapToolPalette`) und der Tool-Liste im Guide entfernt.
  - Bei Auswahl löschbarer Objekte im Select-Modus (Resource, Build Plot, Prop, Prop-Zone, Structure, Junction, Route, Mehrfachauswahl, VMF-Entity — 2D & 3D) erscheinen links der **Selection-Identity-Chip** mit semantischem Statuspunkt und rechts fest angepinnt der rote **`Delete`**-Button (inkl. Zähler `Delete (N)` bei Mehrfachauswahl; nicht löschbare Bases blenden `Delete` aus).
  - Tastenkürzel `Del`, `Backspace` sowie `X` (im Select-Modus) löschen die Auswahl direkt (undo-fähig mit `Ctrl+Z`).
- **View-Menü bereinigt (`ui/main_window.py`):**
  - Doppelte Einträge `Fit Map`, `Props` und `Skybox` aus dem `View`-Menü entfernt (verbleiben: `Empires Game Folder…`, `Expert mode`); globale Shortcuts `F`, `Ctrl+Shift+P` und `Ctrl+Shift+B` bleiben am Fenster aktiv und zwischen 2D/3D/Overlays synchron.
- **Verifikation:**
  - Neue Tests in `tests/test_tool_options_and_view_menu.py` sowie angepasste Tests in `tests/test_map_tools_and_3d.py`, `tests/test_vmf_overlay_wave2.py` und `tests/test_vmf_sculpt_wave3.py`.
  - `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **2101 passed, 4 skipped, 0 failed**.

### Nächste High-End-UX-Ideen (Backlog)

1. **Obere & untere Auswahl-Leisten komplett vereinen:** Aktuell erscheinen bei Auswahl einer Route sowohl oben der `RouteInspector` (Type, Width, Presets, Variation) als auch unten die Studio-Kontextleiste (Width, Bend, Smooth & simplify, Delete). Alle Auswahl-Inspectors (`Route`, `Resource`, `Junction`, `Base`, `Build Plot`) lassen sich vollständig in die untere Studio-Kontextleiste integrieren, sodass der Viewport beim Anklicken von Objekten oben gar nicht mehr springt und es eine einzige zentrale Kontextleiste gibt.
2. **Inline-Edit für ausgewählte Build Plots & Prop-Zonen:** Bei Auswahl eines `Build Plot` direkt neben `Delete` einen `Radius`-Scrubber und Fraktions-Switch (`Auto | BE | NF`) anzeigen; bei Auswahl einer `Prop Zone` direkt Zonen-Typ (`Forest | Bush | Rock | Exclusion`), `Mix…` und `Density`-Scrubber editierbar machen, statt löschen und neu platzieren zu müssen.
3. **Kontext-Quick-Actions neben `Delete`:** Kompakte Studio-Buttons links neben `Delete` für ausgewählte Objekte: **`Duplicate`** (Objekt klonen), **`Mirror / Sync Sym`** (einzelnes Objekt gezielt auf die symmetrische Gegenseite spiegeln) und **`Focus Camera (F)`** (in 3D direkt zum ausgewählten Objekt fliegen).
4. **Sculpt-Pinsel-Falloff-Presets:** Kompaktes Segment-Toggle (`Soft | Linear | Sharp`) neben `Size` / `Height` in der Sculpt-Leiste für präzisere Kanten- und Übergangskontrolle.

---

## 00. Real Empires DX9 HDR In-Game Audit & Seam Continuity Fixes (2026-12-05)

Eine reale Headless-DX9-HDR-Verifikation in Empires (`tools/capture_map_views.py` via `gamescope` + `wine`) auf prozeduralen Karten (`tg_crit_proc`, `tg_crit_canyon_preset`) und einer VMF-Overlay-Karte (`tg_crit_ov_mapire`) deckte vier Compiler-/In-Game-Fehler sowie vier Naht-Artefakte auf, die alle behoben und per DX9-HDR-Screenshots verifiziert wurden:

- **Compiler, Physik & Assets:**
  - `CompileProfile.FAST_DRAFT` (`source/compiler/profiles.py`): `vrad_fast=False` gesetzt (hält `vvis_fast=True` und ohne `-StaticPropPolys`). Verhindert schwarze Displacement-Randluxel (`49.477` -> `1.899` zero HDR quads; `0` auf dem Canyon-Preset).
  - `skybox_3d_inner_power` (`core/project_state.py`, `core/validation.py`, `core/terrain/skybox_ring.py`, `core/serialization.py`, `ui/skybox_panel.py`): Auf `(2, 3)` begrenzt (Legacy-JSON `4` wird beim Laden sauber auf `3` geklemmt). Power-4-Displacements in der 3D-Skybox deaktivierten global `LUMP_PHYSDISP` in VBSP und ließen `LUMP_PHYSICS` auf `140,2%` (`5,88 MB`) überlaufen; mit Power 3 sinkt `LUMP_PHYSICS` auf `0,3–0,5%` (`11–19 KB`) bei aktivem `LUMP_PHYSDISP`.
  - VMF-Overlay `apply_auto_slope_alpha` (`core/scene/vmf_displacements.py`): Überspringt Pfad-/Seabed-Blends (`_is_path_or_seabed_only_material`), sobald Fels-/Klippen-Patches existieren, damit gemalte Feldwege nicht gelöscht werden.
  - Klippenfelsen (`core/terrain/cliff_escarpment.py`): `CLIFF_FACE_ROCK_MODELS` auf 360°-rundum geschlossene `lake/rocklarge_a/b/c.mdl` umgestellt (keine flachrückigen 500–800-HU-Platten).
- **Spielwelt- & 3D-Skybox-Naht:**
  - `EmpiresStarterProfile.path_material` (`source/empires_starter.py`): Von altem Stock-`generic/l01/blend_dirt01grass_01` auf `SEAMLESS_DIRT_GRASS_MATERIAL` umgestellt, mit separater `path_alpha`-Spur, Dual-Blend-Randnaht-Stitching (`alpha=0`), erdigen Steilufer-Bänken sowie Flächenbalance gegen steile Felswände in `source/export.py:_tile_material`.
  - `_perimeter_rock_alpha_mask` (`source/empires_starter.py`) & `core/terrain/skybox_ring.py`: Bei aktiver 3D-Skybox hangneigungs-gegatet; `shoulder_rock` und `tuck_inside` überschreiben flache grüne Randplateaus nicht mehr zu einem rechteckigen braunen Rahmen (`1:1`-Übernahme von `border_alpha_field` an `dist_out == 0`).
  - `core/terrain/skybox_ring.py`: Glatte $C^1$-Randneigungs-Fortsetzung (`border_slope_lift`) an steilen Randklippen sowie Vista-Opening-Ausschluss im Makro-Randprofil (`_fill_low_gaps_periodic` & `_safe_border_z`) verhindern horizontale Knicke und Gräben hinter Vista-Flanken.
  - `source/displacement/alpha.py`: 3×3-Nachbarschafts-Überbrückung in `slope_alpha_mask` entfernt einzelne grüne Sägezahn-Dreiecke auf diagonalen Klippenstufen.
- **Verifikation:**
  - `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1982 passed, 4 skipped, 0 failed**; `core/`-Reinheitsprüfung **0** Verstöße.
  - Reale Empires-DX9-HDR-Captures (`FINAL_HDR` + `FAST_DRAFT`, `0` VBSP/VVIS/VRAD-Warnungen, `<game>/maps/` sauber).

---

## 0a. Community-Feedback Stufen 1–5 & Full End-to-End Flow Verification (2026-12-05)

Alle 5 Community-Feedback-Ausbaustufen sowie eine vollständige End-to-End-Simulation des gesamten Programmablaufs wurden umgesetzt und verifiziert:

- **Stufe 1 — Styled Terrain VMF, Custom VMTs & Kompakte Basis-Brushes:** `build_styled_terrain_vmf_document` exportiert volle Biom-Materialien/Blends/Texture-Paint, schreibt referenzierte VMTs (`install_custom_terrain_materials`), nutzt kompakte `16 HU`-Basis-Brushes mit `tools/toolsnodraw` auf Nicht-Displacement-Seiten, konfigurierbare Export-Geometrie (`export_disp_power`, `export_tile_width_hu`, `export_brush_depth_hu`) und einen Minimap-Marker-Toggle.
- **Stufe 2 — Custom-Heightmap-Präzision & Archetyp-Blend:** Nord-oben-PNG-Ausrichtung, 16-Bit-Präzision & hochauflösendes `257×257`-Sampling, explizites `water_level_hu` sowie `heightmap_blend` in allen Landschafts-Archetypen.
- **Stufe 3 — 3D-Sculpt-UX & Wireframe:** Inkrementelles 3D-Sculpting unter Erhalt der Spieltextur-Vorschau, 3D-Wireframe-Overlay (`uShowWireframe`, persistent in `QSettings`) und effektive Road-Overlay-Breite in HU im `TexturesPanel`.
- **Stufe 4 — Gewichtete Prop-Cluster, VPK-Discovery & Klippen-Brush:** Gewichtete `PropMixEntry`-Verhältnisse (`PropMixDialog`, `PropZone.mix`, Spray-Brush), VPK-Static-Prop-Filter (`discover_vpk_static_props`) und dediziertes Klippen-Werkzeug (`SculptKind.CLIFF`, `core/terrain/cliff_escarpment.py`, `propose_cliff_face_rocks`).
- **Stufe 5 — Konfigurierbare 3D-Skybox & VMF-Overlay-Ausbau:** Einstellbare 3D-Skybox-Berge (`skybox_3d_enabled`, `skybox_3d_ridge_scale`, `skybox_3d_inner_power` Power 2–3), VMF-Overlay Auto-Slope-Blend-Alpha, VMF-Overlay-Straßenrouten (`core/scene/vmf_routes.py`), 3D-VPK-Prop-Picker im VMF-Modus, 1-Klick-VMF-Overlay-Compile, saubere 3D-Horizont-Isolation sowie Live-3D-Sync-, Artefakt-Invalidierungs- und VMF-Route-Banner-Fixes in `ui/main_window.py`.
- **End-to-End-Verifikation:**
  - `tests/test_full_program_flow.py`: Kompletter prozeduraler Lebenszyklus (2D-Layout, Symmetrie, Generation, 3D-Viewport, Live-3D-Skybox/Export-Sync, Sculpt/Cliff/Ramp, Texture-Paint, Prop-Mix/Erase, Bridge-Prefab, Walk/Tank-Playtest, Save/Reload, Minimap/Terrain-VMF/Starter-VMF inkl. Source-Engine-Regeln) sowie VMF-Overlay-Lebenszyklus grün.
  - CLI & Smoke: `./terrain.sh --version`, `./terrain.sh --doctor`, `python -m ui.app --smoke-check` (**PASS**), `tools/release_smoke.py` (**PASS**).
  - Live Wine-Compile-Simulation (`tg_e2e_flow_sim` + `tg_e2e_overlay_mapire.vmf`): Real-VPK-Vorschau, `VBSP` (`rc=0`, 4,8 s), `VVIS+VRAD` (`FAST_DRAFT`, 13,1 s), `Pakfile` (`packed=8, missing=0`, 39,73 MB BSP), `resolve_empires_launch_plan` (`READY`), und VMF-Overlay-`VBSP` (`rc=0`, 4,7 s).
  - Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1980 passed, 4 skipped, 0 failed** (`64,5 s`); `core/`-Reinheitsprüfung **0** Verstöße.

---

## 0. High-End Polish Pass — Pakete 1–3 (Waves A–C, 2026-12-05)

Alle kritischen Bugs, Paritätslücken und High-End-Verbesserungen aus dem Audit der Pakete 1–3 ([high_end_paket123_audit.md](file:///home/jakas/.gemini/antigravity/brain/05bc2bd7-3d0e-4be0-88ba-a860587306a7/high_end_paket123_audit.md)) wurden umgesetzt und verifiziert:

- **Wave A — Korrektheit, Kollision & Symmetrie-Fundament:**
  - `UnboundLocalError`-Crash beim GUI-Löschen von Strukturen/Prop-Zones in `ui/project_controller.py` behoben; `Preview = Export`-Parität für Auto-Props an Struktur-Footprints hergestellt.
  - Neues Pure-Core-Modul `core/structure_collision.py` (`StructureCollisionIndex`) an `core/playtest_sim.py` (befahrbare Brücken über Wasser/Schluchten, Bunker-Innenboden ohne Dach-Snap, solide Wände, Hull-Down-Nahprüfung, 3rd-Person-Kamera-Raymarch, Artillerie-Kasematten-Yaw `±18°`) und `core/analysis/rush_timing.py` (Brücken über Wasser befahrbar, Stützmauern & `WalkabilityBrushStroke` blockieren Routen, 64-HU-Sampling, Heavy-Tank-bevorzugtes `mid:center`) angebunden.
  - Symmetrie-Spiegelung für `RETAINING_WALL` (`structure_symmetric_yaw`), `QUAD_XY` 2×BE/2×NF-Fraktionsparität, 5-Punkt-Brückenrampen mit eingegrabener Lippe, `SetMapDimensions`-Skalierung/Clamping für alle V2-Layer, `core/symmetry/repair.py` für Strukturen & `ManualProp.model_path`, simultanes symmetrisches Ramp-Batching (`apply_ramp_strokes_batch`) + Prop-Freihaltung auf Rampen sowie Erhalt von `paint_strokes` im Simple Mode & `TexturesPanel._reset_all`.
- **Wave B — Source-Engine- & Export-Härtung:**
  - Matte, VPK-verifizierte Betonmaterialien (`common/stene/concretewall002`, `dirtyconcrete`) ohne ungebakene `$envmap`-Blendung + korrigierte Rampen-UV-Schwelle (`0.55`) in `source/structures_vmf.py`.
  - `_tile_material` in `source/export.py` erhält `DIRT_GRAVEL` auf 12°-Rampen/Bänken; `core/prop_zones.py` & `ui/prop_brush_tool.py` schützen Strukturen/Basen/Wasser/Symmetriegruppen; 2D-Marquee wählt auch Strukturen.
  - HDR-blendende Felsen (`rock_large_000.mdl`, schwebende Mesa-Slabs) entfernt, `cliff_rock`-Yaw-Snap bei manuellen Props behoben, `PropPickerDialog` um Multi-Token- & Skin-Suche erweitert.
  - Minimap rendert Brücken/Bunker/Stützmauern (`source/minimap_overview.py`); `source/vis_optimization.py` klemmt vergrabene `toolsnodraw`-Blocker über `water_level_hu + 16` in Wasserzellen und hebt `func_viscluster` nur noch lokal über überlappenden Strukturen an.
- **Wave C — 3D-Viewport, Editor-UX & Compile/Launch:**
  - VPK-texturierte 3D-Strukturen + StudioMDL-Akzentprops + 3D-Picking/Gold-Highlight/Drag-Ghost (`ui/structure_tool.py`, `ui/viewport_3d.py`); fokussierter Sonnen-Schatten-Frustum für Playtest & Nahzoom, PCF-Schattenempfang auf Strukturen/Fahrzeugen, fokussiertes dichtes Nahkamera-Gras mit Splat-/Struktur-/Exclusion-/Erase-Filter, inkrementelles Live-Texture-Painting.
  - Playtest-Härtung: Baumstamm- & Gebäude-Kollisionen, Wayland-Erkennung + 30%-Deadband-Mausfang, `Shift+F5`-Shortcut, `Alt`/`Tab`-Release-Guard, `z_scale`-Lock, Idle-Wind/Wasser-Animation, kompakter 2-Zeilen-HUD + Fadenkreuz für turmlose Fahrzeuge.
  - Editor & Compile/Launch: Biom-spezifische Paint-Labels (`texture_paint_labels_for_style`), Ramp-Default-Stärke `1.0` + Single-Click-Guard, `[` / `]`-Strukturrotation, `analyze_rush_timing`-Memoisierung & synchronisierte Zellfarben in `AnalysisPanel`, `FAST_DRAFT` mit HDR (`-both`), `-hijack` + `game_path.name` in `game_launch.py`, sichtbare `client_deploy_failed`-Warnung & BSP-Wiedererkennung nach Neustart.
- **Verifikation:**
  - `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`: **1949 passed, 4 skipped, 0 failed** (~80 s).
  - `.venv/bin/python tools/release_smoke.py`: **PASS** (inkl. Starter-Export mit `StructurePrefab` + Auto-VIS + Rush-Timing).
  - `core/`-Reinheitsprüfung: **0** `PySide6`/`source`/`ui`-Imports.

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
  (`FIELDS_WITHOUT_EFFECT`). In AP 7 im Spiel (DX9 HDR) verifiziert.

## 4. Offen

- Kein Bot-Match / `check_nav` auf dem neuen Stand (laut Absprache erst, wenn die Karten fertig sind).
- ~~Expertenmodus noch nicht im Spiel geprüft.~~ *(In AP 7 am 2026-12-07 in Empires DX9 HDR geprüft & abgenommen.)*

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

### Welle 1 — Ingame- & Playtester-Feedback (alle 6 Punkte) — ABGESCHLOSSEN (2026-12-05)

Alle 6 dokumentierten Punkte aus den echten Ingame-Tests & Windows-Playtester-Rückmeldungen (`emp_procedural_canyon` / `emp_procedural_smallcanyon`) wurden ursachenbasiert behoben und verifiziert:

1. **Windows Re-Compile-Fehler & Fehler-Sichtbarkeit (`source/compiler/fs_utils.py`, `source/compiler/pakfile.py`, `source/compiler/detail_vbsp.py`, `source/minimap_overview.py`, `source/export.py`, `source/terrain_materials.py`, `source/skybox_assets.py`, `source/deployment/map_deploy.py`, `ui/main_window.py`):**
   - Stale `*_compile_starter.bsp`/`.prt`/`.lin`/`.log` werden vor jedem Compile via `cleanup_compile_artifacts(..., strict_bsp=True)` entfernt (bisher blockierte eine stehengebliebene `.bsp` jeden 2. Compile in `VBSPCompileService` mit `output_bsp_exists`, während das alte `.log` mit VRAD-Abschluss liegen blieb).
   - Zentrales Windows-Lock-sicheres `atomic_replace` / `safe_unlink` (bis ~4,5–5,5 s Backoff bei `WinError 5/32/33`) in allen Compile-, Pakfile-, VMF-, Material-, Skybox- und Deploy-Pfaden (inkl. Tempfile-Leak-Fix in `detail_vbsp.py`).
   - Nicht-modaler Compile-Fehlerdialog mit Stage, Exit-Code, Diagnostics & Log-Tail (auch im Simple Mode sichtbar), kein stilles Verschlucken von Compile-Ergebnissen bei parallelen Edits, und korrektes `return_code=None` statt VBSPs `0` bei Pakfile-Fehlern.
2. **Cross-Platform Cancel-Compile (`source/compiler/process_runner.py`, `source/compiler/service.py`, `source/compiler/lighting.py`, `source/compiler/pakfile.py`, `ui/compile_worker.py`, `ui/terrain_panel.py`, `ui/main_window.py`):**
   - Kooperativer `cancel_event` über VBSP, VVIS, VRAD, Pakfile und Deploy inkl. Prozessbaum-Abbruch (`taskkill /T /F` auf Windows, `os.killpg` `SIGTERM -> SIGKILL` + Pipe-Close gegen hängenden `wineserver` auf Linux), automatischem Aufräumen partieller Artefakte, `Cancel Compile`-Button & Build-Menü-Eintrag, getrennter VVIS/VRAD-Fortschrittsanzeige sowie sicherem Abbruch in `MainWindow.closeEvent`.
3. **Ingame-Fog & schwarzer Far-Clip-Streifen am Canyon-Ende (`source/compiler/lighting.py`, `source/empires_starter.py`, `source/vmf_skybox_patch.py`, `source/skybox_3d.py`, `ui/gl_scene_3d.py`, `AGENTS.md`):**
   - Disassemblierung von Empires `client.dll` (`CViewRender::GetZFar()`) bestätigte: `farz <= 0` (inkl. `"-1"`) fällt auf `r_mapextents * sqrt(3) ≈ 28.378 HU` zurück und clippt große Karten direkt auf die tiefschwarze untere Hemisphäre von `sky20`. Alle Exporte/Patcher emittieren jetzt ein explizit positives `farz >= 49152` via `compute_safe_farz_hu` (> 3D-Diagonale + 8192 HU); `AGENTS.md` wurde entsprechend aktualisiert.
   - `compute_dynamic_skybox_fog_distances` skaliert nun an der spielbaren Karte (Small `3500..16000`, Medium `3900..20892`, Large `4500..26000` HU statt `~60k–76k HU`), während `fogmaxdensity` (~0,70) die 3D-Skybox-Berge weiter vor flachem Grau schützt. Zusätzlich schließt ein abgesenkter 3D-Skybox-Boden-Underlay das hohle Zentrum als Defense-in-Depth, und `ui/gl_scene_3d.py` nutzt Source's exakte `min(clamp(...), maxDensity)`-Nebelkurve (`Preview = Export`).
4. **Symmetrisches Löschen (`core/symmetry/geometry.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
   - Neue Multi-Mode-Helfer `symmetric_points` & `find_symmetric_routes` (inkl. 4-Way `QUAD_XY`-Fundament für Paket 2).
   - `delete_selection` und `attached_routes_for_selection` respektieren aktives `symmetry_mode` in allen 2D- und 3D-Löschpfaden (`BuildPlot`, `Resource` inkl. gemeinsamer Brückenroute, `Junction`, `ManualProp`, `generated:*`-Prop, `Route`) als ein einziger atomarer `CompoundCommand`-Undo-Schritt inkl. sauberem Clear veralteter Selektionen.
5. **Zuverlässige Prop-Regeneration nach BuildPlot-Löschung (`ui/main_window.py`):**
   - Symmetrisches Löschen beseitigt stehengebliebene Partner-Plots (die über `[::-1, ::-1]` beide Seiten baumfrei hielten).
   - UI-Stale-Lock im `AppearanceWorker` behoben (`_terrain_generation_finished` & `_appearance_finished`), Stage-B1-3D-Prop-Sync in `_terrain_props_ready` ergänzt, Auto-Regen nach `Undo`/`Redo` ergänzt und stilles Abbrechen von `auto=True`-Regens durch ungültige Experten-Formularfelder verhindert.
6. **Kompakte Wald-Patches statt verstreuter Einzelbäume (`core/prop_distribution.py`, `core/props.py`):**
   - Einheitliches `woods`-Feld über `tree_ground_mask`, `_forest_cluster_props` (unkorreliertes `forest_noise` entfernt) und `thin_placements` (`_jitter` `0.22 → 0.04`), schärfere Wald-/Wiesentrennung (`WOOD_WAVELENGTH_HU = 2600`, `WOOD_NOISE_MIN = 0.43`, `ROADSIDE_WOOD_NOISE_MIN = 0.45`, `HILL_WOOD_NOISE_MIN = 0.62`, `WOOD_LINK_HU = 680`, `FIELD_SPOT_AREA_HU2 = 3.0e6`), kompaktere dichtere Groves (`0.56 × footprint` bei `interlock_canopy`) und in `tree_ground` gegatete Roadside-Copses.
- **Verifikation Welle 1:**
  - Neue Domain-Tests: `tests/test_compile_cancel_and_recompile.py`, `tests/test_fog_and_farz.py`, `tests/test_symmetric_delete_and_regen.py` sowie Grove-Kompaktheitstest in `tests/test_prop_distribution.py`.
  - Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1905 passed, 4 skipped** (0 failed).

---

### Welle 2 — Paket 2 (Session 2): Ramp-Brush, Texture-Alpha-Painting & V2-Foliage-Zonen / Erase-Brush / Prop-Picker — ABGESCHLOSSEN (2026-12-05)

Alle 3 künstlerischen Direktkontroll-Bausteine sind modular (< 1.000 Zeilen je neuem Modul), cross-platform (Windows & Linux), mit voller Symmetrie (`180°`, `X`, `Y`, `4-way` `QUAD_XY`) und strikter `Preview = Export`-Parität umgesetzt:

1. **Panzertauglicher Ramp-Brush & Roughen-Sculpt (`core/terrain/grade_ramp.py`, `core/terrain_settings.py`, `core/terrain/sculpt.py`, `ui/map_overlay.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
   - `SculptKind.RAMP`: Klick A → Ziehen B verbindet `z(A)` und `z(B)` mit seitlich flachem Rampendeck (`RAMP_DECK_WIDTH_FRACTION = 0.56`), weichen C2-Quintic-Böschungen und Endübergängen; Live-2D/3D-Vorschau zeigt Länge, `ΔZ` und Steigungswinkel farbcodiert (grün ≤ 20° `Tank OK`, gelb 20–28° `Steep`, rot > 28° `Too steep!`). Validierung erzwingt ≥ 2 Endpunkte.
   - `SculptKind.ROUGHEN`: Deterministisches D4-symmetrisches 3-Oktaven-fBm-Mikrorelief (bit-identisch über `180°`, `MIRROR_X`, `MIRROR_Y` und `QUAD_XY`).
2. **Nicht-destruktives 2D/3D Texture-Alpha-Painting (`core/texture_paint.py`, `core/texture_settings.py`, `core/paint_and_zone_commands.py`, `core/serialization.py`, `source/displacement/alpha.py`, `source/empires_starter.py`, `source/preview_assets.py`, `ui/textures_panel.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
   - `TexturePaintStroke`-Liste auf `TextureSettings.paint_strokes` außerhalb von `generation_inputs` — Malen invalidiert weder Heightfield noch prozedurale Props. Legacy-Alias `BLEND_TO_SECOND` → `CLIFF_ROCK` bleibt abwärtskompatibel.
   - Alle 4 Modi (`CLIFF_ROCK`, `GRASS_FLOOR`, `DIRT_GRAVEL`, `ERASE_PAINT`) fließen über `starter_surface()` 1:1 in den VMF-Displacement-Export, die 2D-Game-Look-Vorschau (`render_terrain_appearance`) und die 3D-GPU-Splat-Textur (inkl. schnellem Live-Drag-Pfad `_GLCanvas3D.update_splat_preview` + vorab geladenen Fallback-Path-Slots).
   - Neues Werkzeug `EditorTool.TEXTURE_PAINT` (Shortcut `K`, eigener Einstieg im `TexturesPanel`, volle `180°`/`X`/`Y`/`4-way`-Symmetrie, atomares Undo/Redo).
3. **V2-Polygon-Foliage-Zonen, Foliage-Erase- & Prop-Spray-Brush, `ManualProp.model_path`, 3D-VPK-Prop-Picker & Multi-Select (`core/prop_zones.py`, `core/layout.py`, `core/props.py`, `core/project_state.py`, `core/symmetry/geometry.py`, `source/prop_catalog.py`, `ui/prop_brush_tool.py`, `ui/prop_picker_dialog.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/main_window.py`):**
   - Native Polygon-Zonen (`PropZoneKind`: `forest`, `bush`, `rock`, `exclusion`) und `FoliageEraseStroke` direkt auf `ProjectState` außerhalb von `generation_inputs` (deterministisch, wasser-/steigungsgeprüft, streng unter dem 3600-Static-Prop-Limit, exakte Parität zwischen `controller.prop_placements()` und `all_prop_placements()`).
   - `ManualProp.model_path` (inkl. strikter Validierung gegen gebannte Broken-Modelle `lighttree04a/b/c`, `palms/palm01..04.mdl`, `lake/spruce_*`, `bigbush1a`, `imp_crateammo`, `$ssbump`-`skin 0` auf `rockcliff_cluster*`) mit 1:1 `Preview = Export`-Parität (`resolve_prop_instances` ↔ `build_prop_entities`, inkl. VRAD-Laubflags `disableselfshadowing 1` / `ignorenormals 1`).
   - Durchsuchbarer 3D-VPK-Prop-Picker (`PropPickerDialog` + interaktive Turntable-`PropModelPreview3DWidget` über alle 38 auditierten Katalog-Modelle inkl. Multi-Kind-Filter `rock_large` / `cliff_rock`).
   - Prop-Submodi `Place` / `Spray` / `Erase` / `Zone`, 2D-Marquee & 2D/3D-Shift-Multi-Select (`move_selections`, `rotate_prop_selections`, `update_prop_selections`, `delete_selections` jeweils als 1 atomarer Undo-Schritt).
4. **Verifikation Paket 2 (Session-Gate 2 & Visuelle Vergleiche):**
   - Neue Domain-Tests: `tests/test_grade_ramp.py` (5 Tests), `tests/test_texture_paint.py` (5 Tests), `tests/test_prop_zones.py` (6 Tests); `tests/test_wave2_props_speed.py` Digest für das neue optionale Feld `PropPlacement.model_path=None` aktualisiert (alle 600 prozeduralen Platzierungen bit-identisch verifiziert).
   - Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1921 passed, 4 skipped** (0 failed).
   - **Visuelle Vorher-/Nachher- & 2D/3D/Export-Vergleiche** mit echter Hardware-OpenGL-3.3-Vorschau + lokalen Empires-VPKs durchgeführt und pixelgenau geprüft:
     1. **Ramp-Brush & Roughen:** Echte 71,2°-Canyon-Klippenwand auf 18,1° fahrbare Panzer-Rampe mit ebenem Deck & weichen C2-Böschungen geglättet + sichtbares D4-Mikrorelief.
     2. **Texture-Alpha-Painting (`Preview = Export`):** `CLIFF_ROCK`, `ERASE_PAINT`-Aussparung, `DIRT_GRAVEL` und `GRASS_FLOOR` auf Felswand deckungsgleich in 3D-OpenGL, 2D-Game-Look und exportierter VMF-`starter_surface()`-Maske (ohne Heightfield-Rebuild).
     3. **Prop-Zonen, Erase & explizite VPK-Modelle:** `EXCLUSION`-Lichtung, dichte `FOREST`-/`ROCK`-Polygonzonen (`600 → 608` Props) und explizit gepinnte StudioMDL-Props (`rappe_fir03.mdl`, `rockcliff_cluster02a.mdl` Skin 2) 1:1 in 3D & 2D.
     4. **3D-VPK-Prop-Picker:** Live-Turntable-StudioMDL-Renderings, Hull-Maße, Filter & VRAD-Flags ohne Clipping/Scrollbars.

---

### In-Game 32×32k HDR-QA-Audit (Playtester-Check) — ABGESCHLOSSEN (2026-12-05)

Kritische Ingame-Abnahme in echtem **Empires DX9 HDR** (`tools/capture_map_views.py`, voller Wine-Compile `VBSP` + `VVIS` + `VRAD -both -StaticPropLighting -StaticPropPolys -textureshadows` + `Pakfile`) auf einer `32000×32000 HU` 3.5-Lane-Canyon-Karte (40–65 Spieler) ergab 4 echte High-End-Mängel, die alle behoben und im Vorher-/Nachher-Ingame-Vergleich verifiziert wurden:

1. **Nebel & FarZ auf 32×32k (`source/compiler/lighting.py`):** Playtester nutzte noch `origin/main` vor Welle 1 (`fogend ~60–76k HU`, `farz "-1"`). Aktueller Stand emittiert synchronisierte `env_fog_controller` ↔ `sky_camera` (`fogstart=4200`, `fogend=24000`, `fogmaxdensity=0.7`, `farz=54272`) mit sauberem blauen Richtungsnebel bis in die 3D-Skybox ohne Far-Clip-Streifen.
2. **Spielbare Tal-Wälder auf Großkarten > 600M HU² (`core/prop_distribution.py`, `core/props.py`):** Flächenskalierung `large_map_forest_scale`, reserviertes `cover`-Kandidatenbudget (≥ 800 Slots) und zonengewichtetes Ranking in `thin_placements` verhindern, dass unerreichbare Außenrand-`crest`-Bäume die spielbaren Tal-Copses verdrängen (Innenraum-Bäume `|x|,|y| ≤ 9000 HU` verdoppelt `120 → 262`, `cover`-Straßenrandwälder `0 → 110`).
3. **Geerdete Canyon-Felsen statt „Stonehenge“-Platten & schneeweißem Stein (`source/prop_catalog.py`, `core/props.py`):** `temperate_canyon` `rock_large`/`rock_medium` nutzen nun 360°-gerundete `lake/rocklarge_*`/`rockmedium_var*`-Findlinge (ohne flachrückige `rockcliff_cluster02/03`-Platten mit `+60/+40/+20 HU` Z-Offset und ohne das in HDR schneeweiß leuchtende `misc/rock_large_000.mdl`); `CLIFF_BENCH_MAX_HEIGHT_FRACTION` auf `0.58` gesenkt, Steigungsschwellen verschärft (`>= 26°` Klippe, `>= 14°`/`>= 7°` Wandfuß) und `cliff_rock` hangabwärts ausgerichtet.
4. **VBSP-Weltgrenze (`source/world_hull.py`, `source/empires_starter.py`):** Hull-Brushes strikt auf `±16352 HU` geklemmt (`< 16384 HU` VBSP-`HashVec`-Limit; realer VBSP-Compile bei `32640×32640 HU` mit `rc=0` verifiziert) inkl. expliziter Export-Warnung bei `> 32640 HU`.
5. **Verifikation:** Neue Regressions-Tests in `tests/test_world_hull.py` und `tests/test_prop_distribution.py`, aktualisierter Referenz-Digest in `tests/test_wave2_props_speed.py`, volle Suite grün: **1924 passed, 4 skipped** (0 failed).

---

### Paket 3 (Session 3): Auto-VIS-Blocker, Compile-Profile, Rush-Timing-Analyse & Brücken/Bunker-Prefabs — ABGESCHLOSSEN (2026-12-05)

Alle 4 Bausteine sind modular (< 850 Zeilen je neuem Modul), cross-platform (Windows & Linux), ohne Qt/Source-I/O in `core/` und unter strikter Wahrung von `Preview = Export` sowie allen Hard-Source-Engine-Regeln (`AGENTS.md`) umgesetzt:

1. **Automatische VIS-Optimierung & Brush-Entity-VMF-Support (`source/vis_optimization.py`, `source/vmf/document.py`, `source/vmf/writer.py`, `source/empires_starter.py`):**
   - `VMFEntity` und `VMFWriter` unterstützen jetzt nativ Brush-Entities (`solids: tuple[Solid, ...]`) inkl. global eindeutiger ID-Validierung und vollständigem `parse_vmf_text`-Roundtrip.
   - `plan_vis_optimization` / `materialize_vis_optimization` liest die exakt emittierten Displacement-Vertices (ignoriert nicht-kollidierende 3D-Skybox-Displacements `flags != 0`), zerlegt massive Bergrücken mehrstufig in überlappungsfreie `tools/toolsnodraw`-Kerne (strikt `>= 128 HU` unter jedem überdeckten Tile-Minimum bis zum Hull-Boden, 64-HU-VIS-Raster, strikt innerhalb `±16352 HU`) und erzeugt gepolsterte `func_viscluster`-Volumen (`tools/toolstrigger`) über offenen Talbecken (1-Tile-Abstand zu Blockern, `>= 128 HU` über Terrain/Wasser/Strukturen, `>= 256 HU` unter Sky-Decke).
   - Im Hammer-Visgroup `VIS-Optimization` integriert (`EmpiresStarterProfile.enable_vis_optimization = True`).
2. **Compile-Profile (`Fast Draft` vs. `Final HDR Release`) & Cross-Platform-1-Klick-Button „Launch Map in Empires" (`source/compiler/profiles.py`, `source/compiler/game_launch.py`, `source/compiler/lighting.py`, `ui/compile_worker.py`, `ui/terrain_panel.py`, `ui/artifacts_panel.py`, `ui/main_window.py`):**
   - `CompileProfile.FAST_DRAFT` (`vvis -fast` + `vrad -fast` LDR für schnelle Layout-/Gameplay-Iterationen) vs. `CompileProfile.FINAL_HDR` (volles VVIS + volles HDR/LDR VRAD `-both -StaticPropLighting -StaticPropPolys -textureshadows`), persistent in `QSettings` (`compile/profile`) und sowohl im Simple- als auch im Expert-Mode direkt neben dem Compile-Button wählbar.
   - `resolve_empires_launch_plan` + `launch_map_in_empires`: validiert Kartenname (`^[a-z0-9_]+$`), Existenz sowie `VBSP`-Header der deployten `.bsp` in `<game>/maps/`, löst shell-frei (`shell=False`) die Plattform-Startmethode auf (Windows direkt `hl2.exe` + `SteamAppId=17740` / Steam-Fallback; Linux Steam CLI `-applaunch 17740` / Native / `xdg-open steam://` / Wine-Fallback) und startet Empires losgelöst über den 1-Klick-Button **„Launch Map in Empires"** (sowie `Build → Launch Map in Empires`).
3. **Rush-Timing- & Balance-Analyse (`core/analysis/rush_timing.py`, `ui/analysis_panel.py`, `ui/main_window.py`):**
   - Deterministische, 100 % Qt-freie gerichtete Dijkstra-Fahr-/Laufzeit-Analyse für **Jeep**, **Heavy Tank** und **Infanterie** (exakte Empires-VPK-Geschwindigkeiten, Steigungs-/Steilhang- und Wat-/Schwimm-Grenzen aus `core/playtest_vehicles.py` & `core/playtest_sim.py`, 3D-Höhenfeld-bewusst inkl. Bergauf-/Bergab-Asymmetrie sowie 2D-Layout-Fallback).
   - Analysiert alle Resources (`Mid`, `BE`, `NF`), Mittelpunkte/Center-Chokes und `BE ↔ NF` Base-Rush inkl. gespiegeltem Natural-Expansion-Pairing, `unit_blocked`-Erkennung bei Steilhängen/Tiefwasser und strukturierter `balance_grade`-Bewertung (`Balanced`, `Minor Bias`, `Imbalanced`, `Incomplete`).
   - Direkt im `AnalysisPanel` als abschneidungsfreie Tabelle (`Target | Role | Jeep (s) | Heavy (s) | Inf (s)`) mit Status-Badge, Hover-Tooltips (Distanz, Δ, max. Steigung) und Balance-Alerts integriert.
4. **Symmetriefähige Brücken-, Bunker- & Stützmauer-Prefabs (`core/structures.py`, `source/structures_vmf.py`, `ui/structure_tool.py`, `ui/tools.py`, `ui/map_overlay.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
   - Drei architektonische Prefabs (`StructureKind.BRIDGE` mit Rampen/Geländern/geerdeten Pfeilern, `StructureKind.BUNKER` mit Fundament-Schürze/Schießscharten/Infanterie-Hintertür/Panzerschutzdach, `StructureKind.RETAINING_WALL` mit Tiefenfundament/Strebepfeilern/Brüstungskappe) als `ProjectState.structures` außerhalb von `generation_inputs` (keine Terrain-Invalidierung beim Platzieren/Verschieben/Drehen/Löschen), voll serialisierbar und mit `180°` / `X` / `Y` / `4-way` `QUAD_XY`-Symmetrie.
   - Einzige gemeinsame 8-Ecken-Prismen-Wahrheit (`build_structure_geometry`) speist 1:1 den VMF-`func_detail`-Export (verifizierte Empires-`LightmappedGeneric`-Materialien + orthonormale Tangenten-UV-Achsen für beliebige Yaw-Winkel + verifizierte `prop_static` + sonnenbeleuchtete `info_lighting`-Anker), die 2D-Vorschau (oberhalb der Routen) und das 3D-OpenGL-Mesh inkl. Echtzeit-Sonnenschattenwurf und 3D-Ray-Picking (`EditorTool.STRUCTURE`, Shortcut `U`, `Q`/`E` bzw. `[`/`]` dreht 15°, atomares Undo/Redo). Prozedurale Props meiden platzierte Struktur-Footprints automatisch.
5. **Verifikation Paket 3 (Session-Gate 3, realer Wine-VBSP/VVIS-Benchmark & visuelle Prüfungen):**
   - Neue Domain-Tests: `tests/test_vis_optimization.py` (4 Tests), `tests/test_compile_profiles.py` (4 Tests), `tests/test_rush_timing.py` (4 Tests), `tests/test_structures.py` (4 Tests).
   - Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q` → **1940 passed, 4 skipped** (0 failed).
   - **Realer Wine-Compile-Benchmark (`examples/canyon_paths.project.json` + 5 symmetrische `func_detail`-Strukturen = 51 gedrehte Solids):**
     - `VBSP`: `rc=0`, 0 Leaks, 0 Brush-/UV-Fehler; `empires.fgd`-Klassenprüfung (`func_detail`, `func_viscluster`): 0 unbekannte Klassen.
     - Auto-VIS (`21` vergrabene `toolsnodraw`-Blocker mit min. `129,7 HU` Überdeckung + `20` `func_viscluster`): `portalclusters` reduziert `561 → 492`, vollständiges Final-HDR-VVIS (`-fast` aus) läuft in `1 s` Kernzeit (`5,47 s` inkl. Wine), Fast-Draft-VRAD in `15,4–17,5 s`.
   - **Visuelle Prüfungen (Hardware-OpenGL 3.3 + Qt-UI):** Auto-VIS-Overlay, 2D/3D-Struktur-Vergleich (Tank Bridge, Bunker, Retaining Wall inkl. PCF-Sonnenschatten & korrigierter Floating-Optionsbar) sowie Balanced-vs.-Imbalanced-Rush-Timing-Panel & Compile-Profil/Launch-Footer visuell abgenommen.

---

**Status Next-Level-3-Paket-Ausbau:** Alle 3 Pakete (Paket 1, Welle 1, Paket 2 inkl. 32×32k-HDR-QA-Audit und Paket 3) sind abgeschlossen und vollständig getestet. Nächster optionaler Schritt: Paket 3 committen und nach Bedarf Ingame-Abnahme / Bot-Match (`check_nav`) durchführen.

- **Offene Alternativen & Scope-Grenzen:** Siehe [TODO.md](TODO.md) für dokumentierte Engine-/Architektur-Grenzen und deren umsetzbare Alternativen.
