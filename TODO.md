# Mapire — Swarm-Ready TODO & Machbare Alternativen

Dieses Dokument organisiert alle offenen Punkte aus dem Community-Feedback (**Xiam** sowie den machbaren Alternativen zu **Gazyi & Сталь**) in **konfliktfreie Swarm-Wellen** mit klaren Worker-Tracks, strikter Datei-Hoheit und Abnahme-Kriterien.

---

## Swarm-Spielregeln (für Coordinator, Worker & Verifier)

1. **Isolierte Arbeitskopien:** Jeder schreibende Worker arbeitet in einer eigenen Arbeitskopie (`workspace: "share"`), startet sauber auf aktuellem `HEAD` und hält sich strikt an `AGENTS.md` (Windows & Linux, `encoding="utf-8"`, `pathlib.Path`, `core/` ohne `PySide6`/`source`/`ui`, `Preview = Export`, Determinismus, Hard Source Engine Rules, keine neuen Monolithen > 1.000 Zeilen).
2. **Strikte Datei-Hoheit (Zero-Conflict-Prinzip):**
   * Ein Worker ändert **nur** Dateien aus seiner `Owned Files`-Liste plus eigene neue/zugehörige Tests.
   * **Gemeinsame Schema-Hotspots** (`core/project_state.py`, `core/serialization.py`, `core/commands.py`, `core/layout.py`, `core/terrain_settings.py`) werden vor dem parallelen Fan-out einmalig in **Phase X.0** durch den Coordinator (oder einen dedizierten Schema-Schritt) festgelegt — alle parallelen Worker programmieren gegen diesen stabilen Vertrag.
   * **Gemeinsame UI-Wiring-Hotspots** (`ui/main_window.py`, `ui/terrain_panel.py`, `ui/artifacts_panel.py`, `ui/map_editor.py`, `ui/viewport_3d.py`) werden innerhalb einer Welle höchstens von **einem** Worker gleichzeitig angefasst; alle anderen Tracks liefern eigenständige Module/Widgets mit klarem Interface, die der Coordinator in **Phase X.2** zusammenführt.
3. **Verifikation je Welle (`@verifier`):**
   * Diff-Review gegen `AGENTS.md` & `Preview = Export`.
   * `core/`-Purity-Check (0 `PySide6`-, `source`- oder `ui`-Imports in `core/`).
   * Vollständige Test-Suite: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`.
   * Wo angegeben: **ein** sequenzieller Wine/Gamescope-Compile-/In-Game-Check am Wellen-Ende (`tools/capture_map_views.py`, niemals mehrere Wine/GPU-Prozesse parallel).
4. **Fortschrittspflege:** Erledigte Punkte direkt in dieser `TODO.md` abhaken (`[x]`), Commit-Messages auf Englisch mit `Changelog:`-Liste gemäß `AGENTS.md`.

---

## Welle 1 — Kritische Bugs, Export-Stabilität, VIS, Map-Config & Cubemaps

*Ziel: Alle Bugs, Export-/Source-Engine-Fixes sowie VIS-/Config-/Cubemap-Features aus dem Xiam-Feedback (vormals Abschnitte A & B).*

### Phase 1.0 — Schema-Vertrag *(Coordinator vor Fan-out)*

* [x] Rückwärtskompatible Felder & Commands in `core/project_state.py`, `core/terrain_settings.py`, `core/serialization.py` und `core/commands.py` ergänzen:
  * Export-Z-Offset (`export_z_offset_hu`, z. B. Default `+1024.0` / konfigurierbar innerhalb der VBSP-Grenze `±16352 HU`)
  * VIS-Blocker-Option für regulären Terrain-VMF-Export (`enable_terrain_vis_blockers`)
  * Map-Config-Text (`map_config_text: str = ""`)
  * Automatisches Cubemap-Handling (`auto_cubemaps_enabled: bool = True`)

### Parallele Worker-Tracks (Welle 1)

#### Track `1a-materials-launch` — Treffer-Partikel-Fix & Steam-Launch
* **Owned Files:** `source/terrain_materials.py`, `source/texture_synthesis.py`, `source/compiler/service.py`, `source/compiler/pakfile.py`, `source/compiler/game_launch.py`, `ui/launch_options_dialog.py` *(neu, eigenständig)*, zugehörige Tests (`tests/test_terrain_materials.py`, `tests/test_game_launch.py`).
* **Nicht anfassen:** `source/export.py`, `source/empires_starter.py`, `ui/main_window.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [x] **Fehlende Treffer-Partikel-Texturen auf generierten/custom Terrain-Materialien beheben:** Reproduzieren und fixen, warum Einschlag-/Treffer-Partikel auf Mapire-Terrain-Texturen fehlende Texturen (Checkerboard) zeigen (`source/terrain_materials.py`, `source/texture_synthesis.py`, `source/compiler/service.py`, `source/compiler/pakfile.py` — u. a. VMT/VTF-Staging während VBSP, `$surfaceprop`/`$surfaceprop2`, VTF-Header/Flags und Pakfile-Einbettung prüfen; bei Rezept-/Formatänderung Versionssuffix `_v*` in `texture_synthesis.py` erhöhen).
  * [x] **„Launch Map in Empires“ Startmodus & Auflösung korrigieren:** Verhindern, dass Empires unter Windows im 640×480-Fullscreen startet (`source/compiler/game_launch.py` bevorzugt unter Windows derzeit direktes `hl2.exe` an Steam vorbei). Bevorzugt über Steam (`-applaunch 17740`, damit Steam-Startoptionen & Grafik-Settings greifen) starten sowie optionale Launch-Parameter (Windowed/Borderless, Auflösung, eigene Flags) konfigurierbar machen (inkl. eigenständigem Settings-Modell/Dialog für Phase 1.2).

#### Track `1b-export-zoffset-vis` — Steilwand-Fels, `(0, 0, 0)`-Z-Offset & VIS-Blocker
* **Owned Files:** `source/export.py`, `source/empires_starter.py`, `source/vis_optimization.py`, `source/skybox_3d.py`, `source/world_hull.py`, `source/water.py`, `source/terrain_appearance.py`, `ui/mesh_3d.py`, `core/validation.py`, zugehörige Tests (`tests/test_vis_optimization.py`, `tests/test_export_z_offset.py`, `tests/test_world_hull.py`, `tests/test_skybox_3d.py`, `tests/test_empires_starter.py`).
* **Nicht anfassen:** `source/terrain_materials.py`, `source/texture_synthesis.py`, `source/deployment/`, `ui/main_window.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [x] **Steilwand-Felstextur neben Straßen/Pfaden reparieren (`Preview = Export`):** Verhindern, dass steile Canyon-Wände neben einer Straße im Spiel plötzlich gestrecktes Gras statt Fels zeigen (`source/export.py`: `_tile_material` / `path_max_slope_degrees` darf Tiles mit steilen Klippenwänden nicht von Grass/Rock auf `path_material` Grass/Dirt umschalten, und `_stitch_dual_blend_seams` darf Klippenkanten nicht hart auf Alpha 0 = Gras setzen; 3D-Vorschau in `ui/mesh_3d.py` / `source/terrain_appearance.py` 1:1 angleichen).
  * [x] **Empires-`(0, 0, 0)`-Ammo-Box-Kollisionsbug absichern:**
    * [x] Konfigurierbaren Export-Z-Offset konsistent für Displacements, Entities, Props, Wasser, Strukturen, VIS-Blocker, Hull und 3D-Skybox innerhalb der VBSP-Grenze `±16352 HU` anwenden, damit spielbare Fahrbahnen nie durch `(0, 0, 0)` verlaufen.
    * [x] Automatische Validierungs-/Export-Warnung in `core/validation.py` einbauen, sobald spielbares Terrain oder Routen nahe Weltkoordinate `(0, 0, 0)` liegen.
  * [x] **Vergrabene `tools/toolsnodraw`-VIS-Blocker in Hügeln/Canyon-Wänden ausbauen:** `source/vis_optimization.py` (im Starter-Export bereits aktiv) auch für den regulären Terrain-VMF-Export (`source/export.py`) optional verfügbar machen, Schwellenwerte/Deckung für kleinere und schmalere Hügel/Wände (`blocker_min_relief_hu`, `blocker_min_tiles`, `blocker_clearance_hu`) verbessern sowie Status-/Statistik-Metadaten für das Export-UI liefern.

#### Track `1c-config-cubemaps` — Map-Config `.cfg` & Automatisches Cubemap-Handling
* **Owned Files:** `source/map_config.py` *(neu)*, `source/cubemaps.py` *(neu)*, `source/compiler/cubemap_builder.py` *(neu)*, `source/water_cubemap.py`, `source/deployment/map_deploy.py`, `source/deployment/service.py`, `ui/map_config_widget.py` *(neu, eigenständig)*, zugehörige Tests (`tests/test_map_config.py`, `tests/test_cubemaps.py`).
* **Nicht anfassen:** `source/export.py`, `source/empires_starter.py`, `ui/main_window.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [x] **Map-Config `cfg/maps/<mapname>.cfg` unterstützen:** Config-Editor-Widget inkl. Vorlage für gängige Empires-ConVars (`ef_baseswap`, `emp_sv_refinery_multiplier`, `emp_sv_reinforcement_multiplier_be/nf`, `emp_sv_resource_multiplier_be/nf`, `emp_sv_vote_commander_time`), das beim Export/Deploy automatisch unter `cfg/maps/<mapname>.cfg` mitgeschrieben wird.
  * [x] **Automatisches Cubemap-Handling *(mit Source-Engine-Einschränkung)*:**
    * *Hinweis:* Source Engine bietet kein Headless-CLI-Tool für `buildcubemaps` — echte Reflexions-Cubemaps kann nur der laufende DX9-Empires-Client rendern.
    * [x] Optionale automatische Platzierung von `env_cubemap`-Entities (Basen, Wasserflächen, zentrale Korridore) als sauberes Generator-Modul (`source/cubemaps.py`), abgesichert mit der prozeduralen Offline-Fallback-Cubemap (`source/water_cubemap.py`-Ansatz), damit ungebackene Maps in DX9 HDR keine Glare-/Checkerboard-Fehler zeigen.
    * [x] Optionalen Post-Compile-Workflow („Build Cubemaps via Empires“) in `source/compiler/cubemap_builder.py` evaluieren/umsetzen, der Empires automatisiert für HDR + LDR `buildcubemaps` startet und anschließend sauber beendet (Windows & Linux/Proton).

#### Track `1d-exclusion-zone` — Exclusion-Zone-Bug End-to-End
* **Owned Files:** `core/prop_zones.py`, `ui/map_editor.py`, `ui/appearance_worker.py`, `ui/viewport_3d.py`, `ui/gl_scene_3d.py`, `ui/main_window.py` *(in Welle 1 exklusiv für Exclusion-Sync)*, zugehörige Tests (`tests/test_exclusion_zones.py` / `tests/test_prop_zones.py`).
* **Nicht anfassen:** `source/export.py`, `source/terrain_materials.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [x] **Exclusion-Zone-Bug beheben:** Sicherstellen, dass `PropZoneKind.EXCLUSION` alle Bäume/Props innerhalb der Zone zuverlässig entfernt (2D, 3D, Appearance-Map und Export) und das Zeichnen einer Exclusion Zone das Aussehen der `'Terrain'`-Ansicht nicht unerwartet verändert.

### Phase 1.2 — Integration & Verifikation *(Coordinator + `@verifier`)*

* [x] Nach Merge von `1a`–`1d`: `source/cubemaps.py` im Starter-Export einhängen sowie UI-Controls für Launch-Optionen, Export-Z-Offset, VIS-Blocker-Status/Toggle, Map-Config-Editor und optionalen „Build Cubemaps“-Workflow sauber in `ui/terrain_panel.py`, `ui/artifacts_panel.py` und `ui/main_window.py` verdrahten.
* [x] `@verifier`: Diff-Review, `core/`-Purity-Check, `pytest -n 8 -q` grün + **1 sequenzieller Wine/Gamescope-Compile-/In-Game-Check** (`tools/capture_map_views.py`) für Treffer-Partikel, Steilwand-Fels neben Straßen, Z-Offset, VIS-Blocker und Cubemap-Fallback.

---

## Neu sortierte Arbeitspakete (Graphify-basiert, Stand 2026-12-07)

*Neuordnung nach `graphify-out/graph.json` (`11.522 Nodes · 43.412 Edges · 0 Import Cycles`): verhindert UI-Doppelarbeit zwischen den alten oberen Inspectoren und der neuen Studio-Kontextleiste, bündelt alle God-Node-Schemaänderungen in einem einzigen Vertrag (AP 1) und schützt große Host-Dateien (`ui/viewport_3d.py`, `ui/map_editor.py`, `ui/main_window.py`, `core/props.py`, `ui/terrain_panel.py`, `ui/tool_options_bar.py`) durch neue schlanke Zielmodule.*

---

### AP 0 — Baseline-Hygiene *(ABGESCHLOSSEN)*

* [x] 19 lokale Commits (`0c493b4`) auf `origin/main` pushen.
* [x] Knowledge Graph via `graphify update .` synchronisieren.

---

### AP 1 — Einheitlicher Schema- & Command-Vertrag *(ABGESCHLOSSEN — Fundament für AP 2 & AP 4)*

* **Owned Files:** `core/project_state.py`, `core/layout.py`, `core/terrain_settings.py`, `core/serialization.py`, `core/commands.py`, `core/layout_tuning_commands.py` *(neu)*, `core/paint_and_zone_commands.py`, `core/validation.py`, `core/terrain/sculpt.py`, `core/terrain/grade_ramp.py`, `core/symmetry/repair.py`, `core/symmetry/quad.py`, `core/__init__.py`, `ui/prop_brush_tool.py`, `tests/test_schema_and_tuning_commands.py`.
* **Aufgaben:**
  * [x] **Symmetrie-Status beim Speichern von Projekten mitpersistieren:** `ProjectState.symmetry_mode: SymmetryMode = SymmetryMode.OFF` (`SymmetryMode` zyklusfrei in `core/layout.py`, re-exportiert über `core/symmetry/types.py`), rückwärtskompatible Serialization (Default weggelassen) & Command `SetSymmetryMode` außerhalb `generation_inputs`.
  * [x] **Projekt-Default für `Variation` (`default_height_variation_hu`):** Konfigurierbarer Default (`0.0` rückwärtskompatibel) auf `ProjectState` außerhalb `generation_inputs` inkl. `SetDefaultHeightVariation` & `ApplyHeightVariationToAll` („Auf alle Routen/Junctions anwenden“).
  * [x] **Pro-Route- & Pro-Junction-Feintuning-Felder:** Rückwärtskompatible Felder auf `Route` & `Junction` (`prop_tree_multiplier`, `prop_rock_multiplier`, `prop_bush_multiplier`, `floor_undulation_hu: float | None = None`) inkl. Validierung, Serialization, `UpdateJunction`, Route-Split (`_split_route`), `AddRouteWithConnections`, `AddSymmetricRouteWithConnections` sowie Symmetrie-Repair (`repair.py`, `quad.py`).
  * [x] **Prop-Modell-Listen pro Kategorie (5 Kategorien):** `PropCategoryModels` (`PROP_CATEGORY_KEYS`: `tree_small`, `tree`, `rock_medium`, `rock_large` inkl. `cliff_rock`-Auflösung, `bush`) auf `ProjectState` außerhalb `generation_inputs` + Serialization + Validierung gegen `_BANNED_MODEL_PATTERNS` + Command `SetPropCategoryModels`.
  * [x] **In-Place-Commands für Studio-Inline-Edits:**
    * `UpdateBuildPlot` in `core/layout_tuning_commands.py` (Radius + Fraktion `faction: Faction | None` inkl. `clear_faction` in einem Undo-Schritt).
    * `UpdatePropZone` in `core/paint_and_zone_commands.py` (`kind`, `density`, `mix`/`clear_mix`, `points`, `seed_offset` außerhalb `generation_inputs`).
  * [x] **Sculpt-Pinsel-Falloff-Presets (`SculptFalloff`):** Rückwärtskompatibles Feld `falloff: SculptFalloff = SculptFalloff.SOFT` (`SOFT` | `LINEAR` | `SHARP`) auf `SculptStroke` inkl. deterministischem `sculpt_falloff_weights` in `core/terrain/sculpt.py` & `grade_ramp.py`, Serialization, Validierung, `fix_symmetry` und `build_sculpt_strokes_symmetric`.
  * [x] **Verifikation:** `Resource.value_multiplier` & `TerrainSettings.resource_pad_radius_hu` Roundtrip-Parität abgesichert; `core/`-Purity-Check 0 Verstöße; `pytest -n 8 -q` → **2109 passed, 4 skipped, 0 failed**.

---

### AP 2 — Einheitliche Studio-Kontextleiste & Auswahl-UX *(ABGESCHLOSSEN — nach AP 1 — verhindert UI-Doppelarbeit vor AP 4)*

* **Owned Files:** `ui/selection_context_bar.py` *(neu, < 800 Z.)*, `ui/tool_options_bar.py` *(entschlacken)*, `ui/inspector_ui.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/main_window.py`, zugehörige Tests (`tests/test_selection_context_bar.py`, bestehende Inspector-/Tool-Bar-Tests).
* **Aufgaben:**
  * [x] **Obere & untere Auswahl-Leisten komplett vereinen:** Auswahl-Sektion aus `ui/tool_options_bar.py` in eigenes Modul `ui/selection_context_bar.py` extrahieren und alle 4 oberen Inspectoren (`RouteInspector`, `JunctionInspector`, `ResourceInspector`, `BaseInspector`) vollständig in die untere angedockte Studio-Kontextleiste integrieren (kein Viewport-Springen oben mehr).
  * [x] **`Resource.value_multiplier` im UI editierbar machen:** Direkt in der Auswahlleiste für 2D & 3D inkl. Symmetrie und Undo/Redo zugänglich machen.
  * [x] **Inline-Edit für ausgewählte `BuildPlot`s & `PropZone`s:** Bei `BuildPlot` direkt neben `Delete` einen `Radius`-Scrubber + Fraktions-Switch (`Auto | BE | NF`); bei `PropZone` direkt Zonen-Typ (`Forest | Bush | Rock | Exclusion`), `Mix…` und `Density`-Scrubber editierbar machen.
  * [x] **Kontext-Quick-Actions neben `Delete`:** Kompakte Studio-Buttons für ausgewählte Objekte: **`Duplicate`**, **`Mirror / Sync Sym`** und **`Focus Camera (F)`** (in 3D zum ausgewählten Objekt fliegen).
  * [x] **Sculpt-Falloff-Presets im UI:** Segment-Toggle (`Soft | Linear | Sharp`) neben `Size`/`Height` in der Sculpt-Sektion verdrahten.
  * [x] **Symmetrie-Status beim Laden automatisch wiederherstellen:** Persistierten `ProjectState.symmetry_mode` beim Öffnen im 2D- und 3D-Editor automatisch aktivieren & bei Änderung mitpersistieren.

---

### AP 3 — Gepinntes, skalierbares Minimap-Panel rechts *(ABGESCHLOSSEN)*

* **Owned Files:** `ui/minimap_preview.py` *(neu)*, `ui/minimap_dock.py` *(neu)*, `ui/terrain_panel.py` *(Widget-Auslagerung)*, `ui/main_window.py` *(Dock/Splitter-Layout)*, `ui/theme.py`, `ui/__init__.py`, zugehörige Tests (`tests/test_minimap_dock.py`).
* **Aufgaben:**
  * [x] `MinimapPreviewWidget` aus dem scrollbaren Terrain-Tab lösen und als eigenes, dauerhaft sichtbares, frei skalierbares Panel rechts (vertikaler `QSplitter` unterhalb der scrollbaren Inspector-Tabs + einklappbarer Header, `View → Minimap Panel` / `Ctrl+M`, optionales Abdocken/Float-Fenster mit Auto-Redock und `QSettings`-Persistenz) umsetzen — gepinnt beim Scrollen durch Parameter & über alle Tabs, inkl. Expert-Modus und sauberer Windows-/Linux-DPI-Skalierung (**2122 passed, 4 skipped**).

---

### AP 4 — Terrain-, Route- & Prop-Feintuning *(ABGESCHLOSSEN — 2133 passed, 4 skipped)*

#### Track `4a-props-terrain-tuning` — Pad-Radius, Default-Variation, Pro-Route-Core/UI & Fels-Skalierung
* **Owned Files:** `core/prop_tuning.py` *(neu, hält `core/props.py` schlank)*, `core/props.py`, `core/prop_distribution.py`, `core/prop_zones.py`, `core/terrain/road.py`, `core/terrain/generator.py`, `core/commands.py`, `core/random_variant.py`, `ui/selection_context_bar.py`, `ui/inspector_ui.py`, `ui/terrain_panel.py`, `ui/simple_mode.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, zugehörige Tests (`tests/test_route_tuning.py`, `tests/test_props.py`).
* **Aufgaben:**
  * [x] **Clearing-/Pad-Radius von Resource Nodes (`resource_pad_radius_hu`):** `340–512 HU` konsistent in `core/prop_zones.py` abstimmen (alle 5 Generatoren & `core/props.py` nutzen es bereits) und als Parameter in `ui/terrain_panel.py` / `ui/simple_mode.py` freischalten.
  * [x] **Projekt-Default für `Variation` (`default_height_variation_hu`):** Im Terrain-/Layout-UI konfigurierbar machen, automatisch auf neu angelegte Routen & Junctions anwenden + Button „Auf alle anwenden“.
  * [x] **Pro-Route- & Pro-Junction-Feintuning (Core + Auswahlleiste):** Individuelle Prop-Multiplikatoren (**Trees**, **Rocks**, **Bushes**) in `core/prop_tuning.py` / `core/props.py` sowie lokale **Floor-Undulation** entlang Routen/Junctions in `core/terrain/road.py` umsetzen und kompakt in `ui/selection_context_bar.py` (mit klarer Abgrenzung zu globaler `Floor undulation` vs. lokaler `Variation`) anbieten.
  * [x] **Fels-Multiplikator (`rock_amount`) hochskalieren (Core + UI):** Dichte-Skalierung in `core/props.py` / `core/prop_tuning.py` sowie Slider-Obergrenze in `ui/terrain_panel.py` und `ui/simple_mode.py` auf `4.0×` analog zu Bäumen anheben (deterministisch, monoton geschachtelt und sicher unter dem Static-Prop-Limit).

#### Track `4b-prop-category-picker` — Prop-Modell-Auswahl pro Kategorie *(parallel zu 4a)*
* **Owned Files:** `source/prop_catalog.py`, `ui/prop_picker_dialog.py`, `ui/prop_categories_dialog.py` *(neu, eigenständig)*, Verdrahtung in `source/empires_starter.py`, `source/preview_assets.py`, `ui/terrain_panel.py`, `ui/simple_mode.py` & `ui/main_window.py`, zugehörige Tests (`tests/test_prop_categories.py`).
* **Aufgaben:**
  * [x] **Prop-Modell-Auswahl pro Kategorie (analog zur Texturauswahl):** Konfigurierbare Modell-Listen (via 3D-VPK-Picker + Reset auf Biom-Default) für **Small Trees** (`tree_small`), **Large Trees** (`tree`), **Small Rocks** (`rock_medium`), **Large Rocks** (`rock_large` / `cliff_rock`) und **Bushes** (`bush`) — unter strikter Beibehaltung der Sperrliste (`BANNED_PROP_MODEL_SUBSTRINGS` / `$ssbump` Skin 0) und voller `Preview = Export`-Parität.

---

### AP 5 — Interaktive Taktik- & Analyse-Overlays 2D/3D *(ABGESCHLOSSEN — 2151 passed, 4 skipped)*

#### Track `5a-building-visualizer` — Interaktiver „Building Visualizer“ (2D & 3D)
* **Owned Files:** `core/analysis/building_visualizer.py` *(neu, pure Core auf Basis `core/analysis/footprints.py`)*, `ui/building_visualizer_tool.py` *(neu, 2D-/3D-Overlay-Renderer + Auswahl-/Rotations-Steuerung)*, dünne Hooks in `ui/tools.py`, `ui/map_overlay.py`, `ui/tool_options_bar.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/main_window.py`, zugehörige Tests (`tests/test_building_visualizer.py`).
* **Aufgaben:**
  * [x] Visuelles Platzierungs-Vorschau-Werkzeug für Empires-Gebäude (Vehicle Factory, Barracks, Refinery, Radar, Armory, Repair Pad, MG/ML Turrets für BE & NF auf Basis der realen VPK-Kollisionshüllen in `core/analysis/footprints.py` + `scripts/buildings.txt`): drehbarer Maus-Ghost (`H`, `Q`/`E`, `[`/`]`, Pin/Unpin inkl. 2D↔3D-Sync) mit Live-Feedback (Grün/Rot) für Hangneigung, Clearance, Routen, Wasser, Block-Zones und Hindernisse (Props, Strukturen, CV-Spawn, Resource-Nodes, angepinnte Ghosts).

#### Track `5b-artillery-range-finder` — Artillery Range Finder (2D & 3D)
* **Owned Files:** `core/analysis/artillery_range.py` *(neu, pure Core-Ballistik)*, `ui/artillery_range_tool.py` *(neu, 2D-/3D-Kreis-/Label-Renderer + Pin-/Toggle-State)*, dünne Hooks in `ui/tools.py`, `ui/map_overlay.py`, `ui/tool_options_bar.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/main_window.py`, zugehörige Tests (`tests/test_artillery_range.py`).
* **Aufgaben:**
  * [x] Interaktives Overlay-Tool (`Y`), das am Mauszeiger (und optional mehrfach fixierbar inkl. 2D↔3D-Sync & Keep-Pins) 4 beschriftete Reichweitenkreise für alle 4 Empires-Artilleriegeschütze einblendet — berechnet aus empirisch gegengeprüften Empires-2.39-Werten (`empires/bin/server.dll` & `client.dll`: `sv_gravity = 800 HU/s²`; `vehicle_imp_arty_tank.txt` & `vehicle_nf_arty_tank.txt`: Rohrwinkel `15°–85°`; `scripts/vehicle_weapons.txt`: Small `7 563 HU`, Medium `10 286 HU`, HE `12 071 HU`, Ranged `16 333 HU`) plus optionaler `Terrain ΔZ`-Höhenkompensation und `Min 85°`-Totzonenanzeige.

---

### AP 7 — Gebündeltes Ingame-QA-Gate (DX9 HDR) *(vorgezogen vor Blender & AP 6 — ABGESCHLOSSEN, 2152 passed, 4 skipped)*

* **Aufgaben:**
  * [x] **Sequenzieller Wine/Gamescope-`FINAL_HDR`-Compile- & In-Game-Check (`tools/capture_map_views.py`):**
    * **Expertenmodus** (UI-`FIELDS_WITHOUT_EFFECT`-Ausblendung + reale `FINAL_HDR`-Kompilierung auf `tg_ap7_canyon_expert` & `tg_ap7_coast_maxrock`), **Kategorie-Props** (alle 5 Kategorien inkl. `rockcliff_cluster02a` mit sicherem `skin=2`, Palmen/Farne/Granit auf Coast), **hochskaliertes `rock_amount` bis `4.0×`**, **Pro-Route-/Junction-Tuning** (begrünte Hauptroute vs. baumfreie Felsflanke), **`resource_pad_radius_hu`** (`440 HU` / `360 HU`), **`SculptFalloff`** und **`Preview = Export`** (0 Abweichungen) in Empires DX9 HDR visuell abgenommen (`0.0%` / `0.002%` Zero-HDR-Samples, `physics 0.7%–0.8%`, `LUMP_PHYSDISP` aktiv, `fog_sync=True`, `farz=49152`, `pak_missing=0`).
    * **Im realen Ingame-Audit gefundene & behobene Bugs:**
      * `source/prop_catalog.py` (`SOLID_BBOX`, `NO_VPHYSICS_PROP_MODELS`, `solid_for_prop_model`) & `source/environment_dressing.py`: `rockmedium_varc.mdl` exportiert `SOLID_BBOX` (`"2"`) und `lake/fence.mdl` `SOLID_NONE` (`"0"`) statt `SOLID_VPHYSICS` ohne `.phy` → **0** `SOLID_VPHYSICS`-Engine-Fehler im Client-Log.
      * `core/props.py` (`_cliff_and_talus_rock_dressing`) & `core/prop_tuning.py` (`extra_rock_dressing`, `boost_local_route_props`): X-Spiegelung (`[:, ::-1]` / `(-x, +y)`) + Wasser-Guard (`water_level_hu + 24 HU`) auf `Coast` (`1.0× → 4.0×` skaliert jetzt von `31` auf `101–115` trockene Küstenfelsen), und geboostete Büsche halten Abstand von Fahrbahnen (`route_edge_all >= 24 + jitter_margin`, `84 HU` Abstand).
      * `tools/build_map.py`: `inject_fallback_cubemaps_into_bsp` analog zu `ui/compile_worker.py` ergänzt → **0** `Couldn't get HDR` / `defaultcubemap`-Meldungen im Client-Log (`24` / `32` Offline-Fallback-Cubemaps eingepackt).
      * **Straßen- & Dual-Blend-Qualität (`source/path_overlays.py`, `source/displacement/alpha.py`, `source/empires_starter.py`, `source/export.py`, `source/texture_synthesis.py`, `source/preview_assets.py`, `source/terrain_appearance.py`):** gemeinsamer `TRACK_OVERLAY_MEANDER_HU = 120 HU` + 1:1-`explicit_polylines`-Sperre zwischen Overlay und optionalem `route_path_width_hu` (kein seitlicher Versatz), kein redundantes Displacement-`track_bed` mehr im Standard-Overlay-Modus (keine Kachel-Abbrüche an Felswänden), Multi-Ring-Kachel-Ausblenden in `_stitch_dual_blend_seams` (`d=0/1/2`), Erhalt der `Coast`-Strände (`beach_sand_mask`) bei `route_path_width_hu > 0` sowie Farbabgleich `earth_v3` → `earth_v4` (`tint=(1.68, 1.76, 2.05)`, warmes Lehmbraun passend zu `country_dirt_track`).
  * [ ] Optional auf dem finalen Stand (nach Blender-Prefabs & AP 6 Coast House): Bot-Match / `check_nav` sowie gezielte Prefab-DX9-HDR-Nachprüfung ausführen.

---

### AP 6 — „Coast House“-Prefab / Hütten-Set *(nach Blender ↔ Mapire Bridge + Blender MCP)*

* **Owned Files:** `core/structures_buildings.py` *(neu, da `core/structures.py` bereits 922 Z. hat)*, `core/structures.py`, `core/structure_collision.py`, `source/structures_vmf.py`, `source/minimap_overview.py`, `ui/structure_tool.py`, zugehörige Tests (`tests/test_coast_house.py`).
* **Aufgaben:**
  * [ ] **„Coast House“ als Option fürs Canyon-/Coast-Biom *(Asset-Hinweis)*:**
    * *Befund aus den Empires-VPKs & `emp_coast.bsp`:* Es existiert kein einzelnes fertiges `coast_house.mdl`; die Küstenhäuser auf `emp_coast` bestehen aus Brush-Geometrie + einzelnen HL2-Fensterprops (`woodwall030b_window03a.mdl` u. a.), während `models_dir.vpk` modulare Holzhütten-Teile (`models/common/props_foliage/lake/cabin_*` + `roof_*`) enthält — ideal als erstes echtes Blender-MCP-Prefab nach Aufbau der Blender-Bridge.
    * [ ] Echtes Blender-`.mdl`-**Coast-House-Prefab** (und/oder parametrisches `func_detail`-/`lake/cabin_*`-Hütten-Set) als platzierbare Option ergänzen (inkl. Playtest-/Rush-Kollision, 3D-Vorschau, Minimap, VMF-Export & DX9-HDR-Abnahme).

---

### AP 8 (Optional) — Erweiterungs-Backlog / Machbare Alternativen (Gazyi & Сталь)

*Alle 4 Tracks sind einzeln ziehbar und untereinander konfliktfrei:*

* **Track `8a-structures-and-cliff-blocks` *(nach AP 6)*:** Weitere parametrische `func_detail`-Struktur-Prefabs (Treppen-/Rampen-Plattformen, Deckungsmauern-Varianten, Wachtürme, Sandsack-Stellungen) sowie optionale in die Klippenwand eingebettete `func_detail`-Felsblöcke / Stützmauer-Segmente für lokale Überhänge (`core/structures_buildings.py`, `core/structure_collision.py`, `source/structures_vmf.py`, `ui/structure_tool.py`).
* **Track `8b-func-instance-workflow`:** Optionaler `func_instance`-Sub-VMF-Export/-Import-Workflow für saubere Arbeitsteilung zwischen Mapire und Hammer++ (`source/vmf_instance.py`, `source/vmf_scene/*`, `core/scene/*`).
* **Track `8c-multi-heightmap-stack`:** Schlanker, formularbasierter Multi-Heightmap-Layer-Stack (`Add` / `Multiply` / `Max` / `Mask`-Blend einer zweiten Detail-Heightmap ohne Node-Graph-UI: `core/terrain/heightmap_layers.py`, `core/terrain/custom_heightmap.py`, `core/terrain/generator.py`).
* **Track `8d-deco-disp-evaluation`:** Read-only Research-Spike zu lokalen hochauflösenden Deko-Displacements ohne Physik-Kollision (`flags = 14`) kombiniert mit `toolsplayerclip`-Brushes inkl. VBSP-`LUMP_PHYSDISP`-Verifikation (`tests/test_deco_displacement_spike.py`).

---

## Referenz — Architektur-Grenzen & bereits erledigte Alternativen (Gazyi & Сталь)

Dieser Abschnitt bewahrt die technischen Begründungen für die 4 nicht direkt umsetzbaren Punkte sowie die bereits abgeschlossenen Alternativen:

1. **Freies CSG-/World-Brush-Editing (Hammer/TrenchBroom-Ersatz):** Bestehende World-Brushes im VMF-Overlay-Modus sind bewusst *read-only*, damit Visleaves, Areaportals und Hint-Brushes komplexer Hammer-Maps niemals beschädigt werden. Ein vollständiger 6-DoF-CSG-Level-Editor liegt außerhalb des Scopes von Mapire; dafür bleibt Hammer++ das richtige Werkzeug. *(Offene Alternativen → Welle 4, Tracks `4a` & `4b`.)*
2. **Gestapelte Multi-Face-Displacement-Brushes (Top + Seitenflächen ab Höhenschwelle):** Mapires gesamter Kern (`HeightField`, Walkability, Rush-Timing, Fahrzeug-Playtest, `Preview = Export`) basiert auf einem einwertigen Höhenfeld `z = f(x, y)`. Zusätzlich näht Source VBSP zwei Displacements nur lückenlos, wenn sich ihre Basis-Brush-Kanten exakt 1:1 treffen (aufgesetzte Klippen-Brushes erzeugen T-Junctions).
   * [x] Dediziertes Klippen-Werkzeug (`SculptKind.CLIFF` im `emp_flat`-Stil) mit scharfer Steilkante, gefällsorientierten UVs und optionaler automatischer `rockcliff_cluster*`-Bestückung *(Stufe 4)*.
   * *(Offene Alternative → Welle 4, Track `4a`.)*
3. **Power-4-Displacements auf dem spielbaren Haupt-Terrain (mit Kollision):** Kollisionsaktive Power-4-Displacements auf dem Spielfeld verursachen in Empires 2.39.4 reproduzierbare `vphysics`/`qhull`-Server-Abstürze beim Laden der Map (`D-101`).
   * [x] Einstellbare Displacement-Power (`2` / `3`), Ziel-Tilegröße und flache Basis-Brushes (`1–16 HU` statt `1870 HU`, `tools/toolsnodraw` auf Nicht-Displacement-Seiten) fürs Haupt-Terrain *(Stufe 1)*.
   * [x] Einstellbare Power `2` / `3` auf dem kollisionsfreien inneren 3D-Skybox-Naht-Ring (`DISP_FLAGS_NO_COLLISION = 14`); Power 4 ist auch dort bewusst gesperrt, weil VBSP beim Vorhandensein eines einzigen Power-4-Displacements global die `LUMP_PHYSDISP`-Kompression abschaltet (`physics 140.2% VERY FULL!`) *(Stufe 5 + DX9-HDR-Audit)*.
   * *(Offene Alternative → Welle 4, Track `4d`.)*
4. **Vollständiger visueller Node-Graph-Editor zum Mischen mehrerer Heightmaps:** Ein kompletter visueller Node-Graph-Editor (à la World Machine / Gaea) wäre ein großes eigenständiges Subsystem außerhalb des Map-Editor-Scopes.
   * [x] Custom-Heightmap direkt als Basis-/Blend-Layer (`heightmap_blend`) innerhalb aller Archetypen (`CANYON`, `COAST`, `ISLANDS`, `HIGHLANDS`, `MESA`) inkl. Wasserlevel, Pads, Routen/Rampen und Biom-Materialien nutzbar machen *(Stufe 2)*.
   * *(Offene Alternative → Welle 4, Track `4c`.)*
