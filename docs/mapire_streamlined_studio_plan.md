# Mapire „Streamlined Studio“ — Ganzheitlicher UX- & Better-than-Hammer-Plan

Dieser Plan ordnet **die gesamte Mapire-Oberfläche** (Prozeduraler Generator **und** Nicht-destruktiver VMF-/BSP-Editor) unter einer einzigen, ruhigen Bedienlogik neu — **einsteigerfreundlich ohne Zahlenwüste, aber für erfahrene Mapper schneller, direkter und mächtiger als Hammer++**.

> [!IMPORTANT]
> **Realismus- & Architektur-Garantie:** Jedes Feature in diesem Plan baut auf bereits vorhandenen Mapire-Subsystemen (`OpenGL 3.3`, `TriangleBVH`, `VmfOverlaySceneBackend`, `bsp_decompiler.py`, `accent_lights_3d.py`, `ghost_gizmo_3d.py`, `playtest_mode_3d.py`, `mprefab_service.py`) auf und hält sämtliche Schichten-, Cross-Platform- und Zeilenzahl-Ratschen aus [AGENTS.md](../AGENTS.md) und [test_core_boundaries.py](../tests/test_core_boundaries.py) strikt ein.

---

## 1. Die 4 Leitprinzipien für die gesamte App

1. **Ein einziges mentales Modell (Prozedural = VMF/BSP):**
   Egal ob man eine neue Map generiert (`.json`) oder eine bestehende Map umbaut (`.vmf` / `.bsp`): Das Fenster hat **immer dieselben 5 ruhigen Zonen** und rechts **immer dieselben 4 logischen Studio-Tabs** (`Map/Scene` · `World & Style` · `Check` · `Build`). Keine ausgegrauten „toten“ Tabs mehr, kein 15-Boxen-Endlos-Scrollturm mehr.
2. **Progressive Disclosure statt „Expert-Mode-Schock“:**
   Aktuell sprengt `Expert mode` ([main_window.py](../ui/main_window.py#L553-L577)) die rechte Seitenleiste von `470 px` auf `700 px`, klappt 3 rohe Text-Dump-Tabs auf und ersetzt verständliche Regler durch 25+ Roh-Spinboxen.
   **Neu:** Eine einzige, ruhige Seitenleistenbreite (~`440 px`, frei ziehbar). Überall stehen die **wichtigsten 90-%-Regler direkt oben**; Spezial- & Hammer-Unit-Feintuning liegt direkt darunter in ruhigen, einzeln aufklappbaren **`▸ Advanced / Fine-Tune`**-Schubladen (mit blauem Punkt + `↺`-Reset, sobald ein Wert vom Standard abweicht). `Ctrl+E` bleibt als Komfort-Befehl *„Alle Advanced-Sektionen auf-/zuklappen“* erhalten — ohne Layout-Explosion.
3. **Direkt am Objekt arbeiten — Null `Apply`-Buttons, elegantes Löschen, 0 px Viewport-Hüpfen:**
   - **Kein einziger manueller `Apply`-Button** mehr im Inspector/Atmosphäre/Empires-Setup: Jede Änderung wirkt **sofort live im 2D/3D-Viewport** und bündelt sich beim Loslassen (`sliderReleased` / `editingFinished`) zu **1 atomaren `Ctrl+Z`-Schritt**.
   - **Weg mit dem klobigen roten `Delete`-Button unten rechts** ([selection_context_bar.py](../ui/selection_context_bar.py#L1191)) und weg mit dem `40 px`-Rein-/Raus-Ploppen der unteren Leiste ([tool_options_bar.py](../ui/tool_options_bar.py#L1848)): Gelöscht und editiert wird über **`Del` / `Backspace`**, **`Alt + Linksklick`** (Schnellradierer im Platzier-Werkzeug) und ein **knackiges Rechtsklick-Kontextmenü direkt am Mauszeiger**.
4. **Spiele-Intelligenz statt Hammer-Blindflug (Bewusste Scope-Grenzen):**
   - *Was wir bewusst NICHT bauen:* Freies CSG-Zerschneiden bestehender Worldspawn-Brushes (zerstört Visleaves/Areaportals), 1998er 4-Split-Drahtgitter-Fenster, Fake-Echtzeit-VRAD-Radiosity.
   - *Was wir stattdessen liefern:* Drag-&-Drop-`.bsp`-Rescue, Dach-Aufschneiden (`Z-Cut`), `H` Quick-Hide, Live-Spotlights im 3D-Shader, Sofort-Panzer-Playtest am Mauspunkt (`F5`), Live-Kollisions-Ghosts, 3D-Gizmo, I/O-Pipette, Blender-`.mprefab` in VMF/BSP und 5-Sekunden-Region-Compile.

---

## 2. Ziel-Aufbau der Oberfläche (Alle 5 Fenster-Zonen)

```mermaid
flowchart TD
    Top["1. Top Studio Bar: Open (.json/.vmf/.bsp) | Save | Undo/Redo | Search & Command (Ctrl+K) | Mode Chip | Health Pill | Compile & Play"]
    Header["2. Viewport Header (28 px): 2D / Topo / 3D + Fit | Editor / Walk / Drive (F5) | Z-Cutaway | Overlays & Visgroups | Sym | Snap"]
    Rail["3. Left Tool Rail (8 Gruppen): Select (V) | Bases & Buildings (B) | Routes (M) | Props (O) | Sculpt (T) | Paint Tex (K) | Zones (Z) | Inspect (L)"]
    Canvas["2D / 3D Interactive Viewport (0 px Jitter, Rechtsklick-Kontextmenü, 3D-Gizmo, Live-Spotlights, Live-Kollisions-Ghost)"]
    Bottom["4. Bottom Context Bar (fest gedockt, 0 px Sprung): Aktive Werkzeug-Optionen & Inline-ScrubSlider (identisch in Prozedural & VMF!)"]
    Right["5. Right Studio Sidebar (~440 px): 4 feste Workflow-Tabs + gepinntes Minimap-Dock (Ctrl+M)"]

    Top --> Header
    Header --> Canvas
    Rail --> Canvas
    Canvas --> Bottom
    Top --> Right
```

### Die 4 einheitlichen rechten Studio-Tabs (Prozedural vs. VMF/BSP)

| Tab | **Procedural Mode** (Neue Map bauen) | **VMF / BSP Mode** (Bestehende Map / Decompile bearbeiten) |
| :--- | :--- | :--- |
| **1. `Map` / `Scene`** | **Landscape & Layout:**<br>• 6 visuelle Archetyp-Looks, Map-Größe, Seed + `Reroll Terrain` / `Layout + Terrain`<br>• 5 klare Haupt-Regler (*Height, Floor Relief, Resource Pads, All Props, Trees/Rocks*)<br>• `▸ Advanced Shaping & Custom Heightmap` *(ausklappbar statt 700px-Spinbox-Wand; die redundante Graustufen-Box `EXACT TERRAIN PREVIEW` entfällt, da Viewport + Minimap live sind)* | **Outliner & Kontext-Inspector:**<br>• Oben: Durchsuchbarer **Entity-Outliner + Diff/Papierkorb** mit Schnell-Chips (`All`, `Gameplay`, `Props`, `Lights/Logic`, `Edited`)<br>• Unten **1 dynamischer Kontext-Slot** (*0 `Apply`-Buttons!*):<br>  – *Nichts gewählt:* **Empires Match-Setup** (`emp_info_params`: Tickets, Res, Theme) & Szenen-Kurzinfo<br>  – *1 Objekt gewählt:* Live X/Y/Z, Pitch/Yaw/Roll, FGD-Dropdowns/Farben & `I/O`-Verbindungen (mit 3D-Pipette)<br>  – *2+ Objekte gewählt:* **Batch-Edit** (gemeinsame KVs, Model-Swap, Random Yaw, Ground-Snap)<br>  – *Zone / Route / Structure / Face gewählt:* Passender Inline-Inspector |
| **2. `World & Style`** | **Textures + Sky & Light vereint** *(statt 2 getrennter Kurz-Tabs)*:<br>• Biome-Preset, Material-Slots mit VPK-Thumbnails & 4 Auto-Blend-Slider<br>• Skybox-Wahl / 360°-Panorama-Konverter, Sonnenrichtung & Tag/Schatten-Vorschau<br>• `▸ Advanced VTF, Seamless Scale & Fog` | **Atmosphere, Materials & Visibility:**<br>• Live-Skybox, Sonne, Ambient, Fog & Tonemap inkl. 1-Klick `Fix farz (≥ 49152)` & `Sync sky_camera (1:1)`<br>• **Material Find & Replace + 3D-Face-Eyedropper / UV-Shift**<br>• **Hammer Base Visgroups** & **Inspection Layers** (`playerclip`, `triggers`, `restricts`, `areaportals`, `water` mit Treffer-Badges) |
| **3. `Check`** | **Vereinter Gameplay- & Analyse-Check** *(ersetzt die 3 getrennten Tabs `Map check`, `Layout Analysis` und `Terrain Analysis`!)*:<br>• Verständliche Ampel-Karten (*Routen-Redundanz, Rush-Timing, Ressourcen-Fairness, Steigungen, Sightlines* — Klick fokussiert den Ort im Viewport)<br>• `▸ Detailed Route & Slope Telemetry` *(ausklappbar für Zahlen-Profis)* | **Empires-Balance & Source-Engine-Audit:**<br>• *Bei BSP-Import / Hash-Mismatch ganz oben:* **Gelbes 1-Klick-Rescue- / Smart-Rebase-Banner**<br>• **32v32 Spawn- & Balance-Audit** (`Auto-Unstick Spawns`, BE-vs.-NF-Distanzen, Doppelklick fokussiert)<br>• **Engine-Budget-Balken** (`Edicts / 2048`, `Displacements / 2048`, `Brushes / 8192`, `prop_static`) + **1-Klick Prop-Fade & Lightmap/VIS-Optimizer** |
| **4. `Build`** | **Ein einziger, klarer Export- & Compile-Ort** *(entfernt die verwirrenden doppelten Export/Compile-Buttons aus dem `Terrain`-Footer!)*:<br>• Map-Name & Profil (`Fast Draft` · `Final HDR` · `Region Cordon`)<br>• Haupt-CTA: **`▶ Compile & Launch in Empires`** + `Export VMF`<br>• `Map Config (.cfg)`, `Build Cubemaps (DX9)`<br>• `▸ Terrain-Only Export, File Paths & Compiler Log` | **Identischer Build-Tab für VMF / BSP:**<br>• Sidecar-Status (`*.mapire.json`), Profil (`Fast Draft` · `Final HDR` · **`Region Cordon Box`**)<br>• Haupt-CTA: **`▶ Compile BSP & Launch`** + `Export _mapire.vmf`<br>• **1-Klick Minimap (`.vtf`/`.txt`) + `.cfg` Export**<br>• **3D `.lin`-Leak-Navigation** (`Jump to Entity / Void`), `Build Cubemaps` & `▸ Compiler Log` |

---

## 3. Behobene UX-Brüche im Direkt-Workflow (Viewport, Selektion & Löschen)

1. **Kurzer Rechtsklick = Studio-Kontextmenü direkt am Mauszeiger (2D, 3D & Outliner):**
   - `Rechts-Ziehen` (> 4 px) bleibt unverändert Freiflug-Umschauen (3D) bzw. Panning (2D).
   - `Kurzer Rechtsklick` (< 4 px) auf ein Objekt selektiert es und öffnet direkt an der Maus:
     - `Duplicate (Ctrl+D)` · `Copy (Ctrl+C)` · `Mirror Across Axis`
     - `Select Same Model` / `Select Same Class`
     - `Snap to Ground` · `Hide (H)`
     - *(Nur bei editiertem Basis-VMF-Objekt:)* **`↺ Reset to Original VMF`** *(klar getrennt vom kompletten Löschen!)*
     - **`Delete (Del)`**
   - `Kurzer Rechtsklick` auf freien Boden: `Paste Here (Ctrl+V)` · `▶ Spawn & Test Here (F5)` · `Bookmark Camera`.
2. **Ein einziges Selektions- & Lösch-Modell über ALLE Objekttypen in 2D & 3D:**
   - Die bisherigen **4 getrennten VMF-Selektions-Inseln** (Entities vs. 2D-Zonen vs. 2D-Routen vs. Dialog-only-Structures/`func_instance`) werden vereinheitlicht: Props, Entities, Map-Zones (`Z`), Overlay-Routes (`M`), Foliage-Polygone, `func_detail`-Structures (`U`), `func_instance` und `.mprefab` lassen sich in **2D und 3D** direkt per Linksklick (inkl. `Ctrl+Drag` 3D-Box-Select!) auswählen, verschieben und mit **`Del` / `Backspace`** löschen.
   - Im aktiven Platzier-Modus (`Props O`, `Zones Z`, `Structures U`) radiert **`Alt + Linksklick`** das Objekt unter dem Cursor direkt weg — ohne Werkzeugwechsel auf `Select (V)`.
   - Ruhiger, nicht-blockierender Undo-Hinweis in der Statusleiste (*„Deleted 3 props — Ctrl+Z to undo“*), kein roter `Delete`-Button rechts unten mehr.
3. **Freischaltung der unteren `MapToolOptionsBar` im VMF-Modus (Behebung der `not self._vmf_mode`-Blockaden):**
   - In [tool_options_bar.py](../ui/tool_options_bar.py#L1731-L1747) und [selection_context_bar.py](../ui/selection_context_bar.py#L1252) werden die künstlichen VMF-Sperren entfernt bzw. sauber angebunden:
     - **`Props (O)` im VMF-Modus:** Zeigt unten direkt Katalog-Kategorie (Props, Capture Points, Empires-Gebäude, Spawns, Crates, Decals), `Pick 3D…`, **Prop-Spray-Cluster-Pinsel**, Foliage-Polygon-Modus und `Yaw`/`Z`-ScrubSlider.
     - **`Structures (U)` im VMF-Modus:** Zeigt unten direkt den Modus-Wähler (`Structure` | `func_instance` | `Blender .mprefab`) samt Typ/Maßen/`Yaw` — ohne Modal-Dialog-Zwang.
     - **`Routes (M/S)` im VMF-Modus:** Zeigt direkt Straßen-Material, Breite und Decal/Alpha-Optionen schon beim Zeichnen.
     - **`Select (V)` im VMF-Modus:** Zeigt für das markierte Objekt schnelle Inline-`Yaw`- und `Z`-ScrubSlider.
   - Die untere Leiste behält eine feste, ruhige Höhe (`40 px`), sodass der OpenGL-/2D-Viewport beim An- und Abwählen **0 px springt**.
4. **`Ctrl+C` / `Ctrl+V` ans Fadenkreuz, `Shift+Drag`-Klonen, echte VMF-`Sym`-Kopplung & 3D-Flug-Mausrad:**
   - **`Ctrl+C` / `Ctrl+V`** kopiert beliebige Selektionen und fügt sie exakt am aktuellen 2D/3D-Maus-Raycast-Punkt (inkl. Oberflächen-Snapping) ein; **`Shift + Drag`** am Objekt/Gizmo zieht sofort einen Klon heraus.
   - Der **`Sym`-Button** im oberen Viewport-Header steuert im VMF-Modus echt die `VmfMirrorAxis` (inkl. aktivem `Mirror`-Befehl auf Selektionen via `mirror_selection_in_overlay`).
   - Im 3D-Freiflug (`Rechtsklick halten + WASD`) regelt das **Mausrad** stufenlos die Fluggeschwindigkeit (`0.1× – 4.0×` mit kurzem Speed-HUD), statt `camera.zoom()` aufzurufen und die Kamera rückwärts durch Bunkerwände zu drücken ([viewport_3d.py](../ui/viewport_3d.py#L3742-L3753)).

---

## 4. Verbindliche Architektur- & Ratschen-Leitplanken für die Umsetzung

> [!WARNING]
> **Aktueller Ratschen-Füllstand (vor Etappe 0 prüfen!):**
> Mehrere Kernmodule stehen unmittelbar unter ihrer harten Obergrenze in [test_core_boundaries.py](../tests/test_core_boundaries.py#L111-L118):
> - [main_window.py](../ui/main_window.py): **`1.491 / 1.500`** Zeilen (nur 9 Zeilen Luft!)
> - [vmf_overlay_presenter.py](../ui/vmf_overlay_presenter.py): **`994 / 1.000`** Zeilen (nur 6 Zeilen Luft!)
> - [workspace_coordinator.py](../ui/workspace_coordinator.py): **`894 / 900`** Zeilen (nur 6 Zeilen Luft!)
> - [vmf_inspector_panel.py](../ui/vmf_inspector_panel.py): **`983 / 1.000`** Zeilen
> - [editor_session.py](../ui/editor_session.py): **`965 / 1.000`** Zeilen
> - [viewport_3d.py](../ui/viewport_3d.py): **`7.308 / 7.350`** Zeilen (fallende Ratsche — **0 Netto-Wachstum!**)
>
> **Deshalb MUSS Etappe 0 als reiner Struktur-Commit zuerst Kopffreiheit schaffen, und Struktur-Commits dürfen niemals mit Verhaltensänderungen gemischt werden.**

Zusätzliche Pflichtregeln aus [AGENTS.md](../AGENTS.md):
- Alle neuen Module in `core/`, `source/` und `ui/` strikt **`< 1.000` Zeilen** und in `tests/test_core_boundaries.py` registrieren.
- `core/` bleibt 100 % frei von Qt, OpenGL, `srctools`, `source/`, `ui/`, `tools/`; UI-Widgets importieren **`0` direkte `source.*`-Module**; **`0` synchrones Disk-/VPK-/VMF-I/O** auf dem Qt-Main-Thread.
- Cross-Platform Windows & Linux (`pathlib.Path`, `encoding="utf-8"`, `c_numeric_locale()` um alle `srctools`-Pfade, DPI-sichere Qt-Layouts).
- Hard Source Engine Rules unantastbar bewahren (`sky_camera` Fog 1:1 unskaliert nie `/ 16`; `env_fog_controller` Master `spawnflags "1"`, `fogenable "1"`, `farz >= 49152` nie `-1`; VRAD-Foliage-Flags & gebannte Models).

---

## 5. Phased Execution Roadmap (Etappen 0 – 5)

Jede Etappe schließt mit `.venv/bin/python -m tools.fast_check` (und am Ende `.venv/bin/python -m tools.fast_check --full` + `graphify update .`) grün ab.

### Etappe 0 — Reiner Struktur-Commit: Ratschen-Entlastung & Modul-Schnitte *(0 Verhaltensänderung)*
- **Ziel:** Mindestens 250–400 Zeilen Kopffreiheit in allen knappen Dateien schaffen, bevor neues UI-Verhalten einzieht.
- **Schnitte:**
  1. Aus [main_window.py](../ui/main_window.py) das Tab-/Mode-Chrome-Wiring & Viewport-Signal-Forwarding in ein fokussiertes View-Helper-Modul `ui/studio_workspace_tabs.py` (`< 600` Z., 0 Domain-State, 0 `source.*`) extrahieren (`main_window.py` → `< 1.200` Z.).
  2. Aus [vmf_overlay_presenter.py](../ui/vmf_overlay_presenter.py) die Selektions-, Clipboard- und Batch-Delegation in `ui/vmf_selection_presenter.py` (`< 500` Z.) auslagern (`vmf_overlay_presenter.py` → `< 650` Z.).
  3. Aus [vmf_inspector_panel.py](../ui/vmf_inspector_panel.py) die Sektionen in eigenständige Tab-Seiten-Widgets aufteilen (`ui/vmf_scene_tab.py`, `ui/vmf_world_style_tab.py`, `ui/vmf_check_tab.py`, `ui/vmf_build_tab.py`, jeweils `< 600` Z.), wobei bestehende Signal-/Property-Aliase auf `VmfInspectorPanel` für Test-Kompatibilität erhalten bleiben.
  4. Aus [tool_options_bar.py](../ui/tool_options_bar.py) (`1.922` Z.) die VMF-spezifischen Werkzeug-Strips in `ui/vmf_tool_options_strip.py` (`< 600` Z.) vorbereiten.

### Etappe 1 — Das 4-Tab-Studio, Progressive Disclosure & Null-`Apply`-Inspector *(Gesamte App)*
- **Einheitliches Datei-Handling:**
  - `Open… (Ctrl+O)` und Fenster-**Drag & Drop** akzeptieren `.json` (Mapire-Projekt), `.vmf` (Non-Destructive Overlay) und `.bsp` (öffnet `BspImportDialog` bzw. 1-Klick-Decompile). `Save (Ctrl+S)` speichert aktiv `.json` bzw. `*.mapire.json`.
- **4 einheitliche rechte Studio-Tabs für Prozedural & VMF/BSP:**
  - Prozedural: `1. Map` · `2. World & Style` (vereint `Textures` + `Sky & light`) · `3. Check` (vereint `Map check` + ausklappbare Telemetrie aus `Layout/Terrain Analysis`) · `4. Build` (einziger Ort für Export/Compile/Launch/CFG/Cubemaps; doppelter Compile-Footer & redundantes `TerrainPreviewWidget` im `Terrain`-Tab entfallen).
  - VMF/BSP: Schaltet dieselben 4 Tab-Positionen auf `1. Scene` · `2. World & Style` · `3. Check` · `4. Build` um (keine toten ausgegrauten Prozedural-Tabs mehr!) + kompakter Overlay-Modus-Banner oben rechts mit `[✕ Back to Project]`.
- **Neuer Progressive-Disclosure-Modus (ersetzt den 700px-Expert-Sprung):**
  - Wiederverwendbares Widget `CollapsibleAdvancedSection` (`▸ Fine-Tune / Advanced`, merkt sich Open/Closed in `QSettings`, zeigt Reset-Punkt bei Abweichung vom Default).
  - Feste, ruhige Default-Sidebar-Breite (~`440 px`, kein `470 → 700 px`-Splitter-Sprung mehr); `Ctrl+E` klappt alle Advanced-Sektionen auf/zu (kompatibel mit bestehenden `set_expert_mode`-Aufrufen).
- **Kontextsensitiver VMF-Inspector ohne `Apply`-Buttons:**
  - Dynamischer `QStackedWidget`-Slot unter dem Outliner (`0 selektiert` = Empires Match-Params & Welt-Kurzinfo; `1 Objekt` = Transform + FGD-KV + I/O; `2+` = Batch-Edit; `Zone/Route/Structure/Face` = Spezial-Inspector).
  - Alle `Apply`-Buttons in [vmf_fgd_kv_editor.py](../ui/vmf_fgd_kv_editor.py), [vmf_atmosphere_panel.py](../ui/vmf_atmosphere_panel.py) und [vmf_empires_panel.py](../ui/vmf_empires_panel.py) durch Live-Vorschau + entprellten 1-Undo-Commit ersetzen.

### Etappe 2 — Streamlined Viewport, Rechtsklick-Kontextmenü, Universelles Löschen & VMF-Toolbars
- **Ruckelfreie untere Leiste & elegantes Löschen:**
  - `MapToolOptionsBar` dauerhaft ruhig gedockt (`0 px` Viewport-Größensprung beim Selektieren/Abwählen); klobigen roten `Delete`-Button unten rechts entfernen.
  - Neues Modul `ui/viewport_context_menu.py` (`< 500` Z.): Unterscheidet in 2D & 3D sauber zwischen `Rechts-Ziehen` (Pan / 3D-Look) und `kurzem Rechtsklick` (< 4 px) → öffnet kontextsensitives Studio-Menü am Cursor (`Reset to Original VMF`, `Delete`, `Duplicate`, `Copy`, `Paste Here`, `Mirror`, `Select Same Model/Class`, `Snap to Ground`, `Hide`, `Spawn & Test Here`). Auch im Outliner per Rechtsklick verfügbar.
  - `Alt + Linksklick` in `Props (O)`, `Zones (Z)` und `Structures (U)` radiert das getroffene Objekt direkt weg.
- **Einheitliches VMF-Selektions-, Clipboard- & Klon-Modell (2D & 3D):**
  - VMF-Entities, Map-Zones (`VmfBlockVolume`), Overlay-Routes (`VmfOverlayRoute`), Foliage-Polygone, `func_detail`-Structures (`VmfBrushStructure`), `func_instance` und `.mprefab` unter einer gemeinsamen Selektions-Abstraktion in 2D **und** 3D pick-, beweg- und per `Del`/`Backspace` löschbar machen + `Ctrl + Links-Ziehen` für 3D-Marquee-Box-Select.
  - `Ctrl+C` / `Ctrl+V` (Paste exakt an 2D/3D-Mausposition) und `Shift + Drag` (Objekt beim Ziehen klonen) in Prozedural & VMF.
- **Volle Werkzeugleisten- & Kamera-Parität im VMF-Modus:**
  - `not self._vmf_mode`-Sperren in `tool_options_bar.py` / `selection_context_bar.py` auflösen: VMF-Katalog + Prop-Spray-Cluster, Structures/`func_instance`/`.mprefab`-Umschalter, Routen-Materialien und Inline-`Yaw`/`Z`-ScrubSlider direkt unten in der Leiste.
  - Oberen `Sym`-Button direkt mit `VmfMirrorAxis` & `mirror_selection_in_overlay` koppeln; oberen View-Switch im VMF-Modus auf `2D | Topo | 3D` schalten.
  - 3D-Freiflug-Fix in [camera_3d.py](../ui/camera_3d.py) / `viewport_3d.py`: `Rechtsklick halten + Mausrad` skaliert `fly_speed_multiplier` (`0.1× – 4.0×`), ohne `eye()` durch Wände zu verschieben.

### Etappe 3 — „1-Klick BSP-Rescue“ & Innenraum-Röntgenblick (`Z-Cutaway` + `H` Quick-Hide)
- **1-Klick BSP-Rescue:**
  - Nach jedem `.bsp`-Import prüft ein asynchroner Check automatisch Decompile-Artefakte & Hard-Rules und bietet im `Check`-Tab sowie als dezentes Top-Banner **`[1-Klick Empires-Repair]`** an (aktiviert Power-4→Power-3 Sanitizer, ersetzt gebannte Models, fixt `rockcliff_cluster*` Skin 0, setzt sicheres `farz >= 49152` & 1:1 `sky_camera` Fog und zieht steckende Team-Spawns per `Auto-Unstick` auf `+8 HU` — in 1 atomaren Undo-Schritt).
- **Dach-Schnitt (`Z-Cutaway`) in 2D & 3D (`ui/z_cutaway_controller.py` `< 400` Z.):**
  - Kompakter `Z-Cut`-Button/Slider im Viewport-Header: Verwirft im GL-3.3-Fragment-Shader (`worldPos.z > uCutawayZ`) und im 2D-TopDown-Renderer alle Decken/Dächer oberhalb der gewählten Schnitthöhe (bei unverändertem Export), sodass Bunker, Tunnel und mehrstöckige BSP-Gebäude sofort von oben einsehbar und editierbar sind.
- **Hammer++-artiges Quick-Hide (`H` / `Shift+H` / `Alt+H`):**
  - Temporäres, rein view-seitiges Ausblenden (`H`) bzw. Isolieren (`Shift+H`) beliebig markierter Entities und World-/Detail-Solids (und `Alt+H` = alles wieder zeigen) in O(M) ohne BVH-Rebuild — unverzichtbar für dekompilierte `.bsp`-Maps ohne erhaltene Autoren-Visgroups.

### Etappe 4 — `Ctrl+K` Command-Palette, Live-Spotlights in 3D & Live-Gameplay-Feedback
- **`Ctrl+K` Command- & Goto-Palette (`ui/command_palette_popup.py` `< 550` Z.):**
  - Sofortsuche über Werkzeuge, Menü-/Fix-Befehle, platzierbare Katalog-Assets, Materialien, Entities (`targetname`/`classname`), `#HammerID`, Koordinaten `X Y Z` und Minimap-Sektoren (`C4`) + speicherbare 3D-Kamera-Bookmarks (`Ctrl+1..9` / `1..9` im Sidecar).
- **Echtzeit-`light` & `light_spot`-Vorschau im 3D-Viewport:**
  - Vorhandenen GL-3.3-Spotlight-Evaluator [accent_lights_3d.py](../ui/accent_lights_3d.py) an die aktiven `light`- und `light_spot`-Entities der geladenen VMF/BSP anbinden (bis zu 64 nächste Lichter pro Frame): Beim Verschieben, Drehen oder Umfärben einer Lampe bewegt sich der Lichtkegel live über Wände und Böden — ohne VRAD-Compile.
- **Live-Kollisions-Ghost & „Spawn Here“ Playtest:**
  - Beim Platzieren/Ziehen von `emp_info_player_*`, `emp_building_*` und `emp_*_commander` prüft der 3D-Ghost live gegen `core/empires_build_rules.py` & die 32×72-Spieler-Hull auf dem 3D-BVH (Grün = frei, Rot = blockiert inkl. Klartext-Grund am Cursor) + Rechtsklick / `F5` spawnt Infanterie oder jeden der 14 Empires-Panzer exakt am Mauspunkt.

### Etappe 5 — 3D-Transform-Gizmo, I/O-Pipette, Blender `.mprefab` in VMF & 5-Sekunden-Cordon-Compile
- **Echtes 3D-Move/Rotate-Gizmo (`ui/transform_gizmo_3d.py` `< 850` Z., aufbauend auf `ghost_gizmo_3d.py`):**
  - Farbige X/Y/Z-Achsenpfeile (freies Anheben/Absenken in der Luft!) + Ebene-Handles + Pitch/Yaw/Roll-Rotationsringe direkt am selektierten Objekt im 3D-Viewport inkl. Wand-/Decken-Normal-Snap (für Lampen, Rohre, Decals) sowie Inline-Face-UV-Shift/Scale/Rotate für schief dekompilierte Brush-Faces.
- **Visuelle 3D/2D-Pipette für Entity-I/O:**
  - Pipetten-Button im `I/O`-Inspector: Klick im 2D/3D-Viewport direkt auf das Ziel-Entity (Tor, Flagge, Trigger, Licht) trägt `targetname` fehlerfrei ein (bzw. vergibt bei namenlosen Zielen optional automatisch einen eindeutigen `targetname`) und schlägt passende FGD-Inputs vor.
- **Blender `.mprefab` im VMF-/BSP-Modus + `Carve Cliff Pocket`:**
  - Sperre in `_start_mprefab_placement` ([main_window.py](../ui/main_window.py#L945-L948)) aufheben und an den Sidecar-Slot `prefab_instances` (`kind="mprefab"`), 3D-Ghost, `.blend`-Hot-Reload, `Carve Cliff Pocket` auf VMF-Displacements und isoliertes Compile-/Pakfile-Staging anbinden.
- **Region-Compile / Cordon-Box (`core/scene/vmf_cordon.py` + `source/vmf_scene/cordon_export.py`, je `< 500` Z.):**
  - Ziehbare 2D/3D-Cordon-Box im Sidecar; im Compile-Profil **`Fast Region (Cordon)`** schneidet/filtert der temporäre Compile-Export nur den Box-Ausschnitt, versiegelt ihn mit einer `tools/toolsskybox`-Hülle + Test-Spawn und kompiliert + startet Empires in ~5 Sekunden.

---

## 6. Verifikations-Checkliste für jede Etappe

- **Zwischen-Gate nach jedem Commit:** `.venv/bin/python -m tools.fast_check` (prüft automatisch `tests/test_core_boundaries.py` + alle via `graphify` betroffenen Domain-/GUI-Tests).
- **Neue Domain-Tests pro Etappe:**
  - `tests/test_studio_tabs_and_progressive_ui.py` (Etappe 1: 4-Tab-Parität Prozedural/VMF, Advanced-Drawers, Live-Commit ohne `Apply`, `.json`/`.vmf`/`.bsp`-Unified-Open).
  - `tests/test_streamlined_selection_and_context_menu.py` (Etappe 2: Rechtsklick vs. Rechts-Drag, universelles `Del`/`Alt+Klick` über Entities/Zonen/Routen/Structures/Instances, `Ctrl+C`/`Ctrl+V` am Cursor, `Shift+Drag`-Klon, VMF-`Sym`-Kopplung, `Rechtsklick+Wheel`-Flugtempo, `0 px` Bottom-Bar-Stabilität).
  - `tests/test_bsp_rescue_and_cutaway.py` (Etappe 3: 1-Klick-BSP-Rescue-Atomik, `Z-Cutaway` 2D/3D, `H`/`Alt+H`/`Shift+H` Quick-Hide).
  - `tests/test_command_palette_and_live_vmf_lights.py` (Etappe 4: `Ctrl+K` Suche/Goto/Actions, Bookmarks, VMF-`light`/`light_spot` → `AccentLights3DState`, Live-Hull-Check).
  - `tests/test_gizmo_io_picker_mprefab_cordon.py` (Etappe 5: 3D-Gizmo-Achsen/Ringe, I/O-Pipette, `.mprefab` in VMF + Export, Cordon-Region-Export & VBSP-Dichtheit).
- **Abschluss-Gate nach jeder Etappe:** `.venv/bin/python -m tools.fast_check --full` + Visual-QA-Kontaktbogen (`.venv/bin/python -m tools.render_visual_qa ...`) + `graphify update .`.

---

## 7. Kopierfertiger Start-Prompt für den neuen Chat

Sobald der aktuell laufende andere Agent fertig ist und ein sauberer Git-Stand vorliegt, kannst du diesen Prompt direkt in einen **neuen Chat** kopieren:

```text
Bitte setze den Architektur- und UX-Plan aus docs/mapire_streamlined_studio_plan.md schrittweise um.
Prüfe zuerst git status sowie die aktuellen Zeilenzahlen gegen tests/test_core_boundaries.py und starte zwingend mit Etappe 0 (reiner Struktur-Commit für Ratschen-Kopffreiheit ohne Verhaltensänderung), bevor du Etappe 1 bis 5 in sauber getrennten Struktur-/Verhaltens-Commits mit fast_check und graphify update umsetzt.
```
