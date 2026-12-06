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
* [ ] `@verifier`: Diff-Review, `core/`-Purity-Check, `pytest -n 8 -q` grün + **1 sequenzieller Wine/Gamescope-Compile-/In-Game-Check** (`tools/capture_map_views.py`) für Treffer-Partikel, Steilwand-Fels neben Straßen, Z-Offset, VIS-Blocker und Cubemap-Fallback. *(Statisches Diff-Review & `core/`-Purity-Check erledigt; `pytest -n 8 -q` + Wine/Gamescope-Check auf Nutzerwunsch vorerst zurückgestellt.)*

---

## Welle 2 — Terrain-, Layout-, Prop-Anpassung, Coast House & Symmetrie-Persistenz

*Ziel: Vollständige Umsetzung von Abschnitt C plus Symmetrie-Persistenz aus Abschnitt D (Xiam-Feedback).*

### Phase 2.0 — Schema-Vertrag *(Coordinator vor Fan-out)*

* [ ] Rückwärtskompatible Datenmodell-, Serialization- & Command-Erweiterungen in `core/layout.py`, `core/terrain_settings.py`, `core/project_state.py`, `core/serialization.py` und `core/commands.py`:
  * [ ] **Symmetrie-Status beim Speichern von Maps/Projekten mitpersistieren:** Aktiven `SymmetryMode` rückwärtskompatibel im `ProjectState` (`core/serialization.py`) speichern.
  * [ ] Konfigurierbaren Projekt-Default für `Variation` (`height_variation`, z. B. `32 HU`) bei neu angelegten Routen und Junctions/Pads (inkl. Command für „Auf alle anwenden“).
  * [ ] Pro-Route- & Pro-Junction-Felder für Prop-Multiplikatoren (**Trees**, **Rocks**, **Bushes**) sowie lokale **Floor-Undulation**.
  * [ ] Projekt-Konfiguration für Prop-Modell-Listen der 5 Kategorien (`tree_small`, `tree`, `rock_medium`, `rock_large`/`cliff_rock`, `bush`) + Sicherstellung der vollen Serialization/Commands für `TerrainSettings.resource_pad_radius_hu`.

### Parallele Worker-Tracks (Welle 2)

#### Track `2a-props-terrain-core` — Prop-Verteilung, Fels-Skalierung, Pad-Radius & Pro-Route-Core
* **Owned Files:** `core/props.py`, `core/prop_distribution.py`, `core/prop_zones.py`, `core/terrain/*` (Pad-Radius & lokale Route-/Junction-Floor-Undulation), zugehörige Tests (`tests/test_props.py`, `tests/test_route_tuning.py`).
* **Nicht anfassen:** `core/structures.py`, `source/prop_catalog.py`, `ui/*`.
* **Aufgaben:**
  * [ ] **Clearing-/Pad-Radius von Resource Nodes im Core abstimmen:** `TerrainSettings.resource_pad_radius_hu` (aktuell `512 HU` Max/Default bis ca. `2/3` ≈ `340 HU` als kompaktes Minimum) durchgängig mit Prop-Clearing in `core/props.py` / `core/prop_zones.py` und den Terrain-Generatoren abstimmen.
  * [ ] **Pro-Route- & Pro-Intersection-Feintuning (Core):** Individuelle Prop-Multiplikatoren (**Trees**, **Rocks**, **Bushes**) in der Prop-Verteilung (`core/props.py`) sowie lokale **Floor-Undulation** pro Route/Junction in `core/terrain/` umsetzen.
  * [ ] **Fels-Multiplikator (`rock_amount`) hochskalieren (Core):** Dichte-Skalierung für Felsen (`core/props.py`) analog zur früheren Baum-Skalierung anheben, sodass hohe Multiplikatoren spürbar mehr Felsen erzeugen (deterministisch innerhalb des Static-Prop-Budgets).

#### Track `2b-prop-category-picker` — Prop-Modell-Auswahl pro Kategorie
* **Owned Files:** `source/prop_catalog.py`, `ui/prop_picker_dialog.py`, `ui/prop_categories_dialog.py` *(neu, eigenständig)*, zugehörige Tests (`tests/test_prop_categories.py`).
* **Nicht anfassen:** `core/props.py`, `core/structures.py`, `ui/terrain_panel.py`, `ui/inspector_ui.py`, `ui/main_window.py`.
* **Aufgaben:**
  * [ ] **Prop-Modell-Auswahl pro Kategorie (analog zur Texturauswahl):** Konfigurierbare Modell-Listen (via 3D-VPK-Picker + Reset auf Biom-Default) für die automatische Bestückung der 5 Kategorien **Small Trees** (`tree_small`), **Large Trees** (`tree`), **Small Rocks** (`rock_medium`), **Large Rocks** (`rock_large` / `cliff_rock`) und **Bushes** (`bush`) umsetzen — unter strikter Beibehaltung der Sperrliste für kaputte VPK-Modelle (`BANNED_PROP_MODEL_SUBSTRINGS` / `$ssbump` Skin 0).

#### Track `2c-coast-house` — „Coast House“-Prefab / Hütten-Set
* **Owned Files:** `core/structures.py`, `core/structure_collision.py`, `source/structures_vmf.py`, `source/minimap_overview.py`, `ui/structure_tool.py`, zugehörige Tests (`tests/test_coast_house.py`).
* **Nicht anfassen:** `core/props.py`, `ui/inspector_ui.py`, `ui/terrain_panel.py`, `ui/main_window.py`.
* **Aufgaben:**
  * [ ] **„Coast House“ als Option fürs Canyon-/Coast-Biom *(Asset-Hinweis)*:**
    * *Befund aus den Empires-VPKs & `emp_coast.bsp`:* Es existiert kein einzelnes fertiges `coast_house.mdl`; die Küstenhäuser auf `emp_coast` bestehen aus Brush-Geometrie + einzelnen HL2-Fensterprops (`woodwall030b_window03a.mdl` u. a.), während `models_dir.vpk` modulare Holzhütten-Teile (`models/common/props_foliage/lake/cabin_*` + `roof_*`) enthält.
    * [ ] Als machbare Umsetzung ein parametrisches `func_detail`-**Coast-House-Prefab** im `emp_coast`-Stil (`core/structures.py` / `source/structures_vmf.py`) und/oder ein zusammengesetztes `lake/cabin_*`-Hütten-Set als platzierbare Option ergänzen (inkl. Kollision, 3D-Vorschau & Minimap).

#### Track `2d-inspector-terrain-ui` — Inspector-, Terrain- & Simple-Mode-UI + Symmetrie-Restore
* **Owned Files:** `ui/inspector_ui.py`, `ui/terrain_panel.py`, `ui/simple_mode.py`, `ui/project_controller.py`, `ui/main_window.py`, zugehörige Tests (`tests/test_inspector_and_terrain_ui.py`).
* **Nicht anfassen:** `core/props.py`, `core/structures.py`, `source/prop_catalog.py`, `ui/prop_picker_dialog.py`.
* **Aufgaben:**
  * [ ] **Resource-Node-Wert im UI editierbar machen:** `Resource.value_multiplier` (bzw. resultierendes `ResourcesSecond`, bereits in `core/layout.py`, `core/serialization.py`, `ui/project_controller.py` und `source/empires_starter.py` vorhanden) im `ResourceInspector` (`ui/inspector_ui.py`) für 2D & 3D inkl. Symmetrie und Undo/Redo zugänglich machen.
  * [ ] **Clearing-/Pad-Radius von Resource Nodes als Parameter im UI freischalten:** `TerrainSettings.resource_pad_radius_hu` (`512 HU` Max/Default bis ca. `340 HU` Minimum) im Terrain-UI anbieten.
  * [ ] **Standardwert für `Variation` (`height_variation`) im UI & Controller verdrahten:** Einstellbaren Projekt-Default (z. B. `32 HU`) für neu angelegte Routen & Junctions/Pads + optional „Auf alle anwenden“ umsetzen.
  * [ ] **Pro-Route- & Pro-Intersection-UI ergänzen:** Individuelle Prop-Multiplikatoren (**Trees**, **Rocks**, **Bushes**) und lokale **Floor-Undulation** in den Inspectoren ergänzen — inkl. klarer Benennung/Tooltip zur Abgrenzung von globaler `Floor undulation` und lokaler `Variation`.
  * [ ] **Fels-Multiplikator (`rock_amount`) im UI hochskalieren:** Obergrenze/Slider in `ui/terrain_panel.py` und `ui/simple_mode.py` analog zur Baum-Skalierung anheben.
  * [ ] **Symmetrie-Status beim Laden wiederherstellen:** Persistierten `SymmetryMode` beim Öffnen im 2D- und 3D-Editor automatisch wiederherstellen.

### Phase 2.2 — Integration & Verifikation *(Coordinator + `@verifier`)*

* [ ] Nach Merge von `2a`–`2d`: Prop-Kategorien-Dialog (`2b`) im Terrain-/Prop-UI verdrahten und in `core/props.py` / `source/empires_starter.py` anbinden; Coast-House-Option (`2c`) im Struktur-Menü prüfen.
* [ ] `@verifier`: Diff-Review, `core/`-Purity-Check, `pytest -n 8 -q` grün, `ui.app --smoke-check` & `tools/release_smoke.py` prüfen.

---

## Welle 3 — Editor-UX & Interaktive Analyse-Werkzeuge

*Ziel: Die 3 unabhängigen UX-/Overlay-Werkzeuge aus Abschnitt D (Xiam-Feedback) — nahezu 100 % parallelisierbar.*

### Parallele Worker-Tracks (Welle 3)

#### Track `3a-minimap-panel` — Gepinntes, skalierbares Minimap-Panel rechts
* **Owned Files:** `ui/minimap_dock.py` *(neu)*, `ui/terrain_panel.py` *(Widget-Auslagerung)*, `ui/main_window.py` *(in Welle 3 exklusiv für Dock/Splitter-Layout)*, zugehörige Tests (`tests/test_minimap_dock.py`).
* **Nicht anfassen:** `core/analysis/*`, `ui/map_editor.py`, `ui/viewport_3d.py`.
* **Aufgaben:**
  * [ ] **Minimap als eigenes, gepinntes & skalierbares Panel rechts:** `MinimapPreviewWidget` aus dem scrollbaren Terrain-Tab lösen und als eigenes, dauerhaft sichtbares Panel (z. B. `QSplitter` / `QDockWidget` rechts) umsetzen, das beim Scrollen durch Parameter gepinnt bleibt und frei in der Größe veränderbar ist (inkl. Expert-Modus, sauber bei Windows- & Linux-DPI-Skalierung).

#### Track `3b-building-visualizer` — Interaktiver „Building Visualizer“ (2D & 3D)
* **Owned Files:** `core/analysis/building_visualizer.py` *(neu, pure Core auf Basis `core/analysis/footprints.py`)*, `ui/building_visualizer_tool.py` *(neu, eigenständige 2D-/3D-Overlay-Renderer + Auswahl-/Rotations-Steuerung)*, zugehörige Tests (`tests/test_building_visualizer.py`).
* **Nicht anfassen:** `ui/main_window.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [ ] **Interaktiver „Building Visualizer“ (2D & 3D):** Visuelles Platzierungs-Vorschau-Werkzeug zur Passformprüfung von Empires-Gebäuden (Vehicle Factory, Barracks, Refinery, Radar, Armory, Repair Pad, Turrets für BE & NF auf Basis der realen VPK-Kollisionshüllen in `core/analysis/footprints.py` + `scripts/buildings.txt`): drehbarer Maus-Ghost mit Live-Feedback (Grün/Rot) für Hangneigung, Clearance, Routen, Wasser und Hindernisse — mit sauberem Hook-Interface für Phase 3.2.

#### Track `3c-artillery-range-finder` — Artillery Range Finder (2D & 3D)
* **Owned Files:** `core/analysis/artillery_range.py` *(neu, pure Core-Ballistik)*, `ui/artillery_range_tool.py` *(neu, eigenständige 2D-/3D-Kreis-/Label-Renderer + Pin-/Toggle-State)*, zugehörige Tests (`tests/test_artillery_range.py`).
* **Nicht anfassen:** `ui/main_window.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/terrain_panel.py`.
* **Aufgaben:**
  * [ ] **Artillery Range Finder (2D & 3D):** Interaktives Overlay-Tool, das am Mauszeiger (und optional fixierbar) 4 beschriftete Reichweitenkreise für alle 4 Empires-Artilleriegeschütze einblendet — berechnet aus den realen Empires-VPK-Werten (`scripts/vehicle_weapons.txt`: Small `Speed 2200 / Gravity 0.8`, Medium `2400 / 0.7`, HE `2600 / 0.7`, Ranged `2800 / 0.6`; **vor Implementierung `sv_gravity` und maximalen Rohrwinkel aus `*_artillerytank.txt` gegenprüfen**) — mit sauberem Hook-Interface für Phase 3.2.

### Phase 3.2 — Integration & Verifikation *(Coordinator + `@verifier`)*

* [ ] Nach Merge von `3a`–`3c`: `building_visualizer_tool` und `artillery_range_tool` minimal-invasiv in `ui/map_editor.py`, `ui/viewport_3d.py` und `ui/main_window.py` einhängen (Toolbar/Menü-Toggles, Maus-Events, 2D- & 3D-Paint-Hooks).
* [ ] `@verifier`: Diff-Review, `core/`-Purity-Check, `pytest -n 8 -q` grün, `ui.app --smoke-check` & 2D/3D-Smoke-Checks.

---

## Welle 4 (Optional) — Machbare Alternativen zu Architektur-Grenzen (Gazyi & Сталь)

*Ziel: Die 5 verbliebenen optionalen Ausbaustufen aus dem früheren Community-Feedback, ebenfalls in konfliktfreie Tracks aufgeteilt.*

### Parallele Worker-Tracks (Welle 4)

#### Track `4a-structures-and-cliff-blocks` — Weitere `func_detail`-Prefabs & Klippen-Überhänge
* **Owned Files:** `core/structures.py`, `core/structure_collision.py`, `source/structures_vmf.py`, `ui/structure_tool.py`, zugehörige Tests.
* **Aufgaben:**
  * [ ] Weitere parametrische `func_detail`-Struktur-Prefabs ergänzen (z. B. Treppen-/Rampen-Plattformen, Deckungsmauern-Varianten, Wachtürme und Sandsack-Stellungen ergänzend zu `Bridge`, `Bunker`, `Retaining Wall`).
  * [ ] Optionale, in die Klippenwand eingebettete `func_detail`-Felsblöcke / Stützmauer-Segmente für lokale Überhänge ohne Aufbrechen des genähten Terrain-Heightfields.

#### Track `4b-func-instance-workflow` — Hammer++-Arbeitsteilung via `func_instance`
* **Owned Files:** `source/vmf_instance.py` *(neu)*, `source/vmf_scene/*`, `core/scene/*`, zugehörige Tests.
* **Aufgaben:**
  * [ ] Optionalen `func_instance`-Sub-VMF-Export/-Import-Workflow für saubere Arbeitsteilung zwischen Mapire und Hammer++ ausbauen.

#### Track `4c-multi-heightmap-stack` — Formularbasierter Multi-Heightmap-Layer-Stack
* **Owned Files:** `core/terrain/heightmap_layers.py` *(neu)*, `core/terrain/custom_heightmap.py`, `core/terrain/generator.py`, `core/terrain_settings.py`, `core/serialization.py`, zugehörige Tests.
* **Aufgaben:**
  * [ ] Schlanken, formularbasierten Multi-Heightmap-Layer-Stack (`Add` / `Multiply` / `Max` / `Mask`-Blend einer zweiten Detail-Heightmap ohne Node-Graph-UI) ergänzen.

#### Track `4d-deco-disp-evaluation` — Research-Spike: Kollisionsfreie Deko-Displacements
* **Owned Files:** Read-only Spike + dokumentierte Bewertung / Prototyp-Test (`tests/test_deco_displacement_spike.py`), kein Eingriff in den Standard-Export ohne Freigabe.
* **Aufgaben:**
  * [ ] Lokale hochauflösende Deko-Displacements ohne Physik-Kollision (`flags = 14`) kombiniert mit darunterliegenden `toolsplayerclip`-Brushes als spätere Option evaluieren (inkl. VBSP-`LUMP_PHYSDISP`-Verifikation).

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
