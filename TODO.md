# Mapire — Roadmap & Offenes Feature-Backlog

**Stand:** 2026-12-07 · Verbindliche Entwicklungs-Leitplanken stehen in [`AGENTS.md`](AGENTS.md).

---

## 1. Abgeschlossener Architektur- & Hygiene-Fahrplan (Etappen 1–7c — ERLEDIGT)

Sämtliche Aufräum-, Test-Gate-, Schichtentkopplungs-, Stabilitäts-, UI-Entflechtungs-, Async-I/O-, CLI-Compile- und Legacy-Ablöse-Etappen aus [`AUDIT_REPORT.md`](AUDIT_REPORT.md) sind **vollständig abgeschlossen** — nicht erneut starten:

- [x] **Etappe 1 (`be4c880`):** Doku, Agent-Leitplanken (`AGENTS.md`, `HANDOFF.md`, `TODO.md`, `README.md`, `wiki/`) & getrackte V1-Root-Altlasten (inkl. `.graphifyignore`).
- [x] **Etappe 2 (`9763248`):** 4-Schichten-AST-Boundary-Tests, Offline-Invarianten-Gate & `Python 3.11+`/`srctools`-Doctor-Vertrag.
- [x] **Etappe 3 (`1b0bba5`):** Verifizierter 0-Caller-Code, `ui/lane_geometry.py`-Shim & `tools/research/`.
- [x] **Etappe 4 (`52d0e93`):** Schicht-Entkopplung (`core/release_info.py`, `source/deployment/`) mit 0 `tools`-Import-Ausnahmen & identische Helfer.
- [x] **Etappe 5 (`97dfddb`):** Windows-sicheres `atomic_write_*`, `srctools`-Adapter, `History`-Limit, sichtbare Preview-Diagnose & Lighting-Parität.
- [x] **Etappen 6a–6c (`b5acd5f`, `b10d5fb`, `841c79c`):** Ein-Stack-`ProjectHistory` + `DerivedViewCache`, Headless `EditorSession`/`WorkspaceCoordinator`, `ExportAndCompileService`/`VmfSceneIoService` & dünne `MainWindow`-View-Shell (`< 1.500` Z., 0 `source.*`/`tools`-Imports, 0 Neben-Caches).
- [x] **Etappen 7a–7c (`84a5ef2`, `8eab4d6`, Abschluss-Commit 7c):** Asynchrone `QThread`-Worker für Main-Thread-I/O, Cross-Platform CLI-Compile-Migration auf `source.compiler` (`./terrain.sh --compile`), vollständige Ablösung des Legacy-`vmf_import`-Stacks inkl. Upgrade von `tools/release_smoke.py` auf den nicht-destruktiven VMF-Overlay-Pfad.

---

## 2. Abgeschlossene Feature-Meilensteine (Kompaktübersicht)

Die folgenden Ausbaustufen wurden vollständig umgesetzt, getestet und in Empires DX9 HDR abgenommen (Details in der Git-Historie):

- [x] **Welle 1:** Treffer-Partikel-Fix, Steam-Launch (`-applaunch 17740`), Steilwand-Fels neben Straßen, Export-Z-Offset gegen `(0, 0, 0)`-Bug, vergrabene `toolsnodraw`-VIS-Blocker, Map-Config (`cfg/maps/<mapname>.cfg`), automatische `env_cubemap`-Platzierung + Offline-Fallback-Cubemap + optionales `buildcubemaps`, Exclusion-Zone-Fix.
- [x] **AP 1–5:** Einheitlicher Schema-/Command-Vertrag (`symmetry_mode`, `default_height_variation_hu`, Pro-Route-/Junction-Multiplikatoren, `PropCategoryModels`, `SculptFalloff`), vereinte untere Studio-Kontextleiste (`ui/selection_context_bar.py`), gepinntes/abdockbares Minimap-Panel (`Ctrl+M`), `resource_pad_radius_hu`, `rock_amount` bis `4.0×`, Kategorie-Prop-Picker, Building Visualizer (`H`) und Artillery Range Finder (`Y`).
- [x] **AP 7 (Baseline-DX9-HDR-QA):** Reale `FINAL_HDR`-Kompilierung & Ingame-Abnahme auf Canyon/Coast inkl. VPK-`.phy`-Audit (`SOLID_BBOX`/`SOLID_NONE`), Coast-Fels-Spiegelung, Fallback-Cubemaps in `tools/build_map.py` und Straßen-/Dual-Blend-Parität (`earth_v4`).

---

## 3. Offenes Feature-Backlog (nach Architektur-Stabilisierung)

### Editor-UX, 3D-Qualität & Empires-Regeltreue (AP 9–14 — Priorisierte Arbeitspakete)

**Empfohlene Umsetzungs-Reihenfolge:**
`AP 9` → `AP 10 (10a+10c → 10b → 10d)` → `AP 11` → `AP 12` → `AP 13` → `AP 14`

*Begründung der Reihenfolge: `AP 9` stabilisiert zuerst den 3D-Sculpt-Kern und das lokale Prop-Re-Grounding; `AP 10` liefert anschließend Base-Höhen, Doppelring-Handles und die in `10d` eingeführte 3D-Ghost-/Gizmo-Schicht, auf der `AP 11` direkt aufbaut. `AP 12` und `AP 14` sind fachlich eigenständig. Struktur-Refactorings (z. B. Extraktionen aus `ui/viewport_3d.py`) und Verhaltensänderungen werden dabei gemäß `AGENTS.md` stets in getrennten Git-Commits gehalten.*

> **Übergreifende Architektur-Leitplanke für AP 9, 10, 11 und 13 — Harte Gott-Klassen-Bremse für `ui/viewport_3d.py` (~7.700+ Zeilen):**
> - **Kein Netto-Wachstum (`Zeilen-Ratsche nach unten`):** `ui/viewport_3d.py` darf in keinem AP netto wachsen; die bestehende Zeilenzahl wird als fallende Ratsche in `tests/test_core_boundaries.py` abgesichert und mit jedem Extraktionsschritt nach unten korrigiert.
> - **Auslagerung in fokussierte `ui/`-Teilmodule (`< 1.000` Zeilen):** Jede neue 3D-Logik — insbesondere **inkrementeller Sculpt-Updater** (AP 9), **3D-Gizmos / Radius-Handles** (AP 10b), **gemeinsame 3D-Ghost-/Gizmo-Schicht & StudioMDL-Ghost-Renderer** (AP 10d & AP 11) sowie **Header-/Overlay-Logik** (AP 13) — **muss** in eigenständige, fokussierte `ui/`-Teilmodule (`< 1.000` Zeilen) ausgelagert werden; `ui/viewport_3d.py` delegiert nur noch und schrumpft sukzessive.
> - **Unveränderte Etappe-1–7c-Grenzen:** Alle bestehenden Guardrails aus `tests/test_core_boundaries.py` bleiben verbindlich — insbesondere `ui/main_window.py < 1.500` Zeilen, fokussierte Helper `< 1.000` Zeilen, **0 `source.*`-Imports in UI-Views/Widgets** (Routing ausschließlich über fokussierte Service-/Adapter-Fassaden bzw. Worker) und **0 Main-Thread-Disk-I/O** (VPK/MDL/VMF/Export/Compile nur über abbrechbare `QThread`-Worker).

#### AP 9 — 3D-Sculpt: Vorschau-Parität, Prop-Schutz & Performance *(Priorität: Hoch)*

- [ ] **9a · Vorschau- vs. Commit-Höhenparität & `Elevation Scale`-Konsistenz (neues fokussiertes `ui/`-Teilmodul `< 1.000` Z. für inkrementellen 3D-Sculpt-Updater; Delegation aus `ui/viewport_3d.py`):**
  - Bug in `_flush_live_sculpt_preview_3d()` beheben — der inkrementelle Live-Drag addiert derzeit alle ~16 ms neue Stützpunkte kumulativ mit voller `strength` auf `_sculpt_working_values` (5×–15× höher als der beim Loslassen einmalig ausgeführte Polyline-`SculptStroke` in `_on_terrain_released()`). Vorschau und Commit müssen exakt dieselbe Höhen-Mathematik verwenden (`Preview = Export`), ohne Höhen-Kollaps beim Loslassen.
  - **Konsistenz bei `Elevation Scale > 1×` prüfen und absichern:** 3D-Raycast-Trefferpunkt, Pinselring-Projektion, angewendetes Höhen-Delta und Live-Sculpt-Vorschau müssen auch bei aktivem `Elevation Scale > 1×` (`1.5×`/`2×`) exakt konsistent zu den unskalierten Welt-HU bleiben.
- [ ] **9b · Prop-Schutz & lokales Re-Grounding beim Sculpten (`core/props.py`, `source/preview_assets.py`, ausgelagerter 3D-Sculpt-Updater):**
  - **Manuelle Props (`user_props` / `ProjectState.manual_props`):** Werden beim Sculpten **niemals gelöscht**, sondern inkl. `z_offset_hu` live (während `set_preview_heightfield()`) und nach Commit exakt auf die neue Geländehöhe **re-grounded**, damit angehobenes Terrain Props nicht optisch verschluckt.
  - **Gecachte prozedurale Basis-Props:** Werden beim Sculpten **nicht** map-weit über `propose_props()` neu ausgewürfelt, sondern **ausschließlich lokal innerhalb der betroffenen Pinsel-AABB** auf neue Z-Höhe und Steigung aktualisiert/validiert (`_filter_props_after_sculpt()`; Entfernung nur bei wirklich unmöglichem Steilhang/Klippenverlust im lokal veränderten Bereich, Props außerhalb der Pinsel-AABB bleiben unberührt).
  - Hang-Absenkung in `source/preview_assets.py` (`sink = min(120.0, 0.5 * footprint * slope)`) für manuelle und kleinere/mittlere Props auf steilen Sculpt-Flanken entschärfen, damit Props nicht im Boden versinken.
- [ ] **9c · 3D-Sculpt Post-Paint-Lag beseitigen & Export-Aktualität garantieren (`ui/derived_view_cache.py`, `ui/project_controller.py`, `source/export_and_compile_service.py`, `ui/main_window.py`, ausgelagerter 3D-Sculpt-Updater):**
  - **Unsculpted-Prop-Cache entkoppeln:** `DerivedViewCache.base_prop_placements()` nicht mehr an `id(terrain)` der gesculpteten Instanz binden, sondern am unveränderten Pre-Sculpt-Höhenfeld/Layout cachen — verhindert ein komplettes `propose_props()`-Rebuild nach jedem einzelnen Pinselstrich.
  - **Inkrementeller 3D-Fast-Path & zwingender Pre-Export-Sync:** Nach `apply_sculpt_strokes()` sofort nur Terrain-Mesh + lokale Props/Schatten-AABB aktualisieren (3D-Skybox-Horizont nur bei Randänderungen). Vom UI-Thread abgekoppelte Analysen (`analyze_terrain()`, `analyze_sightlines()`), Minimaps (`render_minimap()`), Splat- und Gras-Rebuilds laufen **entprellt (debounced) im Hintergrund-Worker** und werden **vor jedem Export/Compile zwingend synchronisiert/aktualisiert** (**0 Risiko für veraltete Exporte**).
- [ ] **Tests:** `tests/test_sculpt.py` (Vorschau == Commit-Höhe inkl. 3D-Raycast/Vorschau bei `Elevation Scale > 1×`, `user_props`/`manual_props` niemals gelöscht & inkl. `z_offset_hu` live re-grounded, lokale Pinsel-AABB-Aktualisierung gecachter Basis-Props ohne map-weites `propose_props`-Rebuild, erzwungener Flush/Sync debounced Analysen/Minimaps vor Export).

#### AP 10 — Basen, Pads & Starter-Gebäude: Krater-Fix, Doppelring-Handles, Entfernen (2D/3D) & 3D-Einzel-Editing *(Priorität: Hoch — 3 getrennte Git-Checkpoints)*

- [ ] **Git-Checkpoint 1 (`10a + 10c`) — Terrain-adaptive Base-Höhe & `RemoveBase` in 2D/3D:**
  - **10a · Krater-/Türme-Fix durch `auto` / terrain-adaptive Base-Höhe (`core/layout.py`, `core/terrain/{highlands,canyon,mesa,coast,islands}.py`, `core/commands.py`, `ui/project_controller.py`):**
    - Ursache: `SetBase` belässt `base.base_height = 0.0`, während die Generatoren jedes `base_pad_radius_hu` (Default `2048 HU`) hart auf feste Tal-Zielhöhen (`Z=0` Canyon, `Z=128` Highlands, `MESA_BASIN_Z_HU` Mesa) ausheben und dabei durch `inter_route_peaks`/Canyonwände schneiden — abseits von Routen entstehen tiefe Steilwand-Krater.
    - Lösung: Base-Höhe standardmäßig auf **`auto` / terrain-adaptiv** stellen — sie wird **dynamisch aus dem Roh-Terrain am Base-Zentrum ermittelt** und bei aktiver Symmetrie **für NF/BE gemittelt**, sodass spätere **Seed-Wechsel keine neuen Krater oder Türme erzeugen** (statt einer eingefrorenen Absolut-Höhe). Ergänzt um einen **optionalen manuellen Höhen-Offset** sowie weichere Hang-Übergänge um isolierte Basen ohne angeschlossene Routen.
  - **10c · Basen in 2D und 3D wieder entfernen (`core/commands.py`, `ui/project_controller.py`, `ui/map_editor.py`, `ui/viewport_3d.py`, `ui/selection_context_bar.py`):**
    - Neuen Undo/Redo-fähigen Command `RemoveBase(faction, cascade_routes=False)` einführen (`ProjectState` unterstützt bereits `be_base=None` / `nf_base=None`).
    - `ProjectController.delete_selection()` und `delete_selections()` für `SelectionKind.BASE` freischalten (altes `Phase 3`-Verbot entfernen), inkl. Bestätigung bei angehängten Routen (analog `RemoveResource`/`RemoveJunction`), Symmetrie-Option sowie Delete-Button, `Del`/`X` und Delete-Tool in 2D und 3D.
- [ ] **Git-Checkpoint 2 (`10b`) — Doppelring-Radien & interaktive Drag-Handles in 2D & 3D:**
  - **10b · Zwei konzentrische Ringe & Live-Drag-Handles (`core/layout.py`, `core/terrain/geology.py`, `ui/mesh_3d.py`, `ui/map_editor.py`, `ui/selection_context_bar.py`, `ui/inspector_ui.py` + neues fokussiertes 3D-Gizmo-/Radius-Handle-Modul `< 1.000` Z.):**
    - **Zwei konzentrische Ringe in 2D & 3D** für Basen, Build Plots, Resources und Junctions (bisher fehlend in 3D):
      - **Innen durchgezogen** = **100 % flaches Bau-Pad** (exakter Nutzkern),
      - **Außen gestrichelt** = **realer harmonischer Glättungs-Auslauf (`reach_scale`)** aus `core/terrain/geology.py` (kein verstecktes Ausheben weit außerhalb des sichtbaren Rings mehr).
    - **Interaktive Drag-Handles in 2D & 3D** (ergänzt um Per-Objekt-Radius-`ScrubSlider` in `SelectionContextBar`): **Live-Preview beim Ziehen** (sofortige Ring-Aktualisierung ohne Rebuild-Hänger), **Generator-Commit erst bei Mouse-Release** (mit Undo/Redo und Symmetrie-Sync).
- [ ] **Git-Checkpoint 3 (`10d`) — Starter-Gebäude inkl. Command Vehicle (`emp_*_commander`) einzeln editierbar:**
  - **10d · Starter-Gebäude & Command Vehicle als selektierbare Overrides (`core/layout.py`, `core/project_state.py`, `core/commands.py`, `core/serialization.py`, `source/empires_starter.py`, `source/preview_assets.py` + gemeinsame 3D-Ghost-/Gizmo-Schicht `< 1.000` Z. mit AP 11):**
    - Starter-Gebäude inkl. **Command Vehicle (`emp_*_commander`: `emp_imp_commander` / `emp_nf_commander`)**, Barracks, Refinery und Vehicle Factory als **einzeln selektierbare, bewegbare, drehbare und löschbare Einträge/Overrides in `ProjectState`** (serialisierbares `StarterBuildingOverride` analog `GeneratedPropOverride` mit `x`, `y`, `yaw_degrees`, `z_offset_hu`, `deleted`, Undo/Redo und „Reset auf Auto-Layout“-Option).
    - **Invariante:** Overrides **überleben Terrain-Regenerationen** (Seed-/Terrain-Wechsel mit sauberem Re-Grounding) und **respektieren aktive Symmetrie**.
    - **Gelöschter Commander:** Ein gelöschtes `emp_*_commander` erzeugt einen **sauberen CV-losen Team-Export** (ohne fehlerhafte/verwaiste Entity-Verweise) plus eine **dezente Asymmetrie-Warnung**, falls nur ein Team ein CV besitzt.
    - 3D-Selection-Picking (Raycast), Auswahl-Highlight, Kontextleiste, Drag-to-Move, Yaw-Drehung und `Del`/`X`-Löschen über die **mit AP 11 geteilte, schlanke 3D-Ghost-/Gizmo-Schicht (`< 1.000` Z.)**; `source/empires_starter.py` und `source/preview_assets.py` konsumieren exakt dieselben Overrides (`Preview = Export`, inkl. korrekter `info_player_*`-Spawns und `emp_resource_point`-Verknüpfung bei verschobener/gelöschter Refinery).
- [ ] **Tests:** `tests/test_base_editing.py` (Checkpoint 1: dynamische `auto`-Höhe mit NF/BE-Symmetrie-Mittelung & Seed-Wechsel ohne Krater/Türme + manueller Offset, `RemoveBase` inkl. Routen-Kaskade/Undo in 2D/3D; Checkpoint 2: Doppelring-Geometrie flaches Pad vs. `reach_scale`-Auslauf & Drag-Handle Live-Preview mit Commit erst bei Mouse-Release; Checkpoint 3: Starter-Building-/CV-Overrides überleben Terrain-Regen, Symmetrie-Sync, sauberer CV-loser Team-Export + Asymmetrie-Warnung bei einseitigem CV).

#### AP 11 — 3D-Prop-Placement: Echte StudioMDL-Modelle als Live-Ghost beim Setzen *(Priorität: Mittel-Hoch — verzahnt mit `10d`)*

- [ ] **Gemeinsame, schlanke 3D-Ghost-/Gizmo-Schicht (`< 1.000` Z., neues `ui/`-Teilmodul; 0 `source.*`-Imports in der View):**
  - Eine einzige fokussierte 3D-Ghost-/Gizmo-Schicht bedient sowohl die **Gebäude-/CV-Manipulation aus `10d`** als auch das **StudioMDL-Prop-Placement aus AP 11** — kein doppelter Render-/Picking-Code und kein Netto-Wachstum in `ui/viewport_3d.py`.
- [ ] **Echtes 3D-StudioMDL-Ghost-Modell (`EditorTool.PROP` / `PropToolMode.PLACE`):**
  - Statt des flachen grünen Bodenrings (`build_brush_ring_mesh`) das echte, aktuell gewählte StudioMDL-`.mdl`-Modell (inkl. `kind_id`, `model_path`, `variant`, `yaw_degrees`, `z_offset_hu`, Bodenkontakt und symmetrischer Spiegel-Ghosts) halbtransparent/getönt live unter dem Cursor rendern.
- [ ] **0 VPK-/MDL-Disk-I/O in `mouseMoveEvent` (`ui/vpk_asset_worker.py` + vorgeladener GPU-Ghost-Mesh-Cache):**
  - GPU-Ghost-Meshes werden über den bestehenden **Async-Worker (`ui/vpk_asset_worker.py`)** vorgeladen — strikt **0 synchrones VPK-/MDL-Disk-I/O in `mouseMoveEvent`** oder auf dem Qt-Main-Thread.
  - Sofortige **Wireframe-BBox** während des Nachladens (und als Fallback ohne gesetztes Empires-`game_dir`); bei geladenem Mesh erfolgen pro Frame **ausschließlich Matrix-Updates** (inkl. Symmetrie-Ghosts).
- [ ] **Tests:** `tests/test_prop_placement_preview.py` (gemeinsame `10d`/AP-11-Ghost-/Gizmo-Schicht, Ghost-Instanz-/Matrix-Auflösung für Einzel-/Symmetrie-Platzierung, Wireframe-BBox-Fallback während Async-Load / ohne `game_dir`, 0 synchrones Disk-I/O im Move-Pfad).

#### AP 12 — Building Visualizer & Build-Areas: Konsolidierte Empires-Regeln *(Priorität: Mittel-Hoch)*

- [ ] **Eine einzige Qt-freie Regel-Quelle `core/empires_build_rules.py` für `core/analysis/building_visualizer.py` & `core/analysis/build_areas.py` (inkl. `ui/building_visualizer_tool.py`):**
  - Sämtliche Bauplatzregeln werden an **einer einzigen Qt-freien Stelle (`core/empires_build_rules.py`)** konsolidiert und speisen sowohl den interaktiven **Building Visualizer** (`core/analysis/building_visualizer.py`) als auch die **Build-Area-Analyse** (`core/analysis/build_areas.py`).
  - Referenz aus `rcbot2-legacy` (`bot_empires_placement_fallback.{h,cpp}` & `reverse-engineering/notes/buildings.md` für `EmpBuildingPlacementRules::GetAllObstructions` `0x387ed0` / `GetBuildingHullTrace` `0x387b30` / `ForUnevenCylinderTraces`):
    - Starres `3.0°`-Steigungslimit (`DEFAULT_BUILD_SLOPE_DEGREES`) und überdimensionierte visuelle MDL-Box + `64 HU` Zwangs-Clearance je Seite durch die echte **achsenparallele 3D-Hull-Box** aus `scripts/buildings.txt` (`origin + CollisionOffset ± CollisionRadius`, `Z = groundZ + offsetZ .. + CollisionHeight` mit `+10 HU` Gebäude- / `+14 HU` Turret-Lift) + **8-Punkt-Kreisring** (`ForCircle(8, CollisionRadius)`, `maxRingDrop ≈ 46–50 HU`, `maxRingRise ≈ 24–32 HU`, gebäudetyp-spezifisches `normalZ`: Turret `0.86` / `~30°`, Armory/Ref `0.90` / `~26°`, Barracks/Radar `0.92` / `~23°`, Repair `0.93` / `~21°`, VF `0.94` / `~20°`) ersetzen.
    - **Straßen/Routen (`ROUTE`)** nicht mehr rot/hard-blocking werten (in Empires normal bebaubares Terrain) → stattdessen optional als gelbe Design-Warnung (`blocking=False`).
    - **Vollständige Kollisionsprüfung in beiden Modi:**
      - **Prozeduraler Modus:** Terrain/World in der 3D-Hull-Box, **Wasser**, Sky/Nodraw sowie **Gebäude- und solide Prop-Kollisionen** nach Maske `0x4600402b` (`MASK_SHOT | CONTENTS_GRATE | CONTENTS_WATER`: `SOLID_BBOX`/`SOLID_VPHYSICS`, nicht `SOLID_NONE`-Büsche; keine `toolsplayerclip`-Walkability-Zonen als Hard-Blocker).
      - **VMF-Overlay-Modus:** Echte **3D-BVH-Abfrage** gegen importierte VMF-World-Brushes/Strukturen, Wasser und solide Entities/Props.
    - **Eigener Refinery-Check inkl. klarer Hinweis-Meldung:** Analog `emp_build 0` Snap auf `emp_resource_point` + 50-HU-Abwärts-Hull-Prüfung ohne allgemeinen 8-Punkt-Steigungsring — inkl. **klarer Hinweis-Meldung für Refineries außerhalb von `emp_resource_point`**.
  - **UI-Modus-Umschalter:** Standardmäßig **`In-Game (Empires)`**; optionaler **`Strict (Map-Design)`**-Modus für optionale Exit-Clearance-/Straßen-/Flachheits-Prüfung.
- [ ] **Tests:** `tests/test_building_visualizer.py` & `build_areas`-Tests erweitern (gemeinsame Qt-freie Regel-Quelle `core/empires_build_rules.py`, Parität zu `bot_empires_placement_fallback_test.cpp`: sanfte Hänge 6–15°, `-50 HU` Klippen-Drop, Wasser-/Gebäude-/Prop-Kollision im prozeduralen Modus, 3D-BVH im VMF-Overlay-Modus, Straße nur Warnung, `SOLID_NONE`-Props ignoriert, Refinery-Pfad inkl. klarer Hinweis-Meldung außerhalb von `emp_resource_point`).

#### AP 13 — Einheitliche Top-Leiste (2D & 3D), Overview-/Elevation-Scale-Bereinigung & Ruhige Studio-Tokens *(Priorität: Mittel)*

- [ ] **13a · Strenge, ruhige Studio-Design-Tokens & einheitliche Top-Leiste (2D & 3D) (`ui/theme.py`, `ui/map_overlay.py`, `ui/playtest_mode_3d.py`, `ui/map_editor.py` + ggf. fokussiertes Header-Helper-Modul `< 1.000` Z. statt Wachstum in `ui/viewport_3d.py`):**
  - Alle Controls der oberen Leiste (`Layout | Terrain | Topo | 3D`, `Fit`, `Editor | Walk | Drive`, Fahrzeug-Picker, `In-Game`, `Overlays`, `Sym`, `Fix Sym`, `Snap`) auf **strenge, ruhige Studio-Design-Tokens** vereinheitlichen: **exakt eine einheitliche Control-Höhe** und **ein einziger Button-/Segment-Stil für die gesamte Top-Leiste in 2D & 3D**, einheitliche Eckenradien und Padding-/Border-Tokens, identischer Active-/Checked-Look für alle Segmented-Controls (kein Stilbruch mehr zwischen hellblau gefülltem `3D` und umrandetem `Editor`), saubere vertikale Trennlinien und einheitliche SVG-Dropdown-Chevrons statt gemischter Unicode-`▾`-Zeichen.
  - **Klare Stilgrenze:** Explizit **keine Farbverläufe, keine Animationen und keine visuelle Übertreibung** — ruhige Profi-Editor-Ästhetik über Windows-DPI-Skalierung und Linux-Font-Metriken hinweg.
  - 2D-Header (`MapEditor`) und 3D-Header (`TerrainViewport3D`) optisch und strukturell deckungsgleich halten.
- [ ] **13b · Overview-Menü bereinigen & klickbare `Elevation Scale > 1×`-Warnpille (`ui/main_window_chrome.py`, Header-Helper / `ui/viewport_3d.py`):**
  - Redundantes `Overview ▾`-Menü aus der Top-Leiste entfernen bzw. entschlacken (`Overview F` ist bereits über `Fit` + `F` abgedeckt, `Ground Level G` über `G` + `Walk`; schnelle Base-Sprünge ins `View`-Menü / Klick auf Base-Marker in der Minimap).
  - **`Elevation Scale` (`Height 1× / 1.5× / 2×`)** in die 3D-Darstellungs-/Overlay-Optionen (`Overlays ▾`) verschieben **und** bei aktivem Wert `> 1×` als dezente, klar lesbare **Warnpille** in der Leiste anzeigen — **Klick auf die Warnpille setzt `Elevation Scale` direkt auf `1×` zurück** (verhindert versehentliches Sculpten bei `2×` Überhöhung).
- [ ] **13c · Zurückhaltendes visuelles Studio-Polish — streng innerhalb der ruhigen Tokens (`ui/theme.py`, `ui/mesh_3d.py`, `ui/selection_context_bar.py`):**
  - Ruhige, hochwertige Tonwert-Hierarchie für Flächen/Kanten/Text, feine Abstände und scharfe SVG-Icons (ohne Farbverläufe, Animationen oder Effekt-Overload).
  - Verfeinerte 3D-Overlays in `ui/mesh_3d.py`: glattere hochaufgelöste Kreise (statt grober 24/40-Segmente), dezente Linienbreiten, harmonisch gedämpfte Farbpalette und klarer Doppelring aus AP 10b (durchgezogener Pad-Kern + gestrichelter Glättungsrand) statt klobiger Ringe/Kegel.
- [ ] **Tests:** `tests/test_camera_3d_controls.py` & UI-Header-Konsistenztests (einheitliche Control-Höhen & einheitlicher Button-/Segment-Stil in 2D/3D, `Elevation Scale`-Platzierung, Klick auf `Elevation Scale > 1×`-Warnpille setzt direkt auf `1×` zurück).

#### AP 14 — Minimap: Zoom & Pan (gepinnt & detached) *(Priorität: Mittel)*

- [ ] **Interaktiver Zoom & Ausschnitt-Pan (`ui/minimap_preview.py`, `ui/minimap_dock.py`):**
  - Mausrad-Zoom um den Cursor (`1.0×–8.0×`) sowie Rechts-/Mittelklick-Drag zum Verschieben des gezoomten Kartenausschnitts direkt in `MinimapPreviewWidget` (wirkt automatisch für gepinnte **und** abgedockte Floating-Minimap).
  - Linksklick/-drag navigiert weiterhin präzise den 2D/3D-Hauptviewport im gezoomten Koordinatensystem; Viewport-Box, Routen, Basen, Topo-Linien und Marker skalieren exakt mit.
  - Kompakte, zum einheitlichen Header-Stil passende Zoom-Controls (`−` / `100%` / `+` + Doppelklick-Reset) in der `MinimapPanel`-Kopfzeile sowie scharfes Rendering/Cropping im Zoom (insb. im großen detached Fenster).
- [ ] **Tests:** `tests/test_minimap_dock.py` (Zoom/Pan-Koordinaten-Roundtrip, Reset, gepinnt & detached).

---

### Blender ↔ Mapire Bridge + Blender MCP

- [ ] **Cross-Platform-Bridge (`source/blender_bridge.py`):** Erkennung von `blender` und `studiomdl.exe` (Windows nativ / Linux Wine), Empires-Maßstabs-Template (`1 BU = 1 HU`, Collections `Visual` + `Collision`), Headless-Export `.blend` → `.smd`/`.vtf`/`.vmt`/`.qc` → `.mdl` samt Post-Compile-Verifikation über `source/mdl_read.py`.
- [ ] **CLI & UI:** Dünne Agent-/CLI-Brücke (`tools/compile_blender_prefab.py`) und Prefab-Bibliothek (`ui/blender_prefabs_dialog.py`) mit 3D-Vorschau und asynchronem Compile-/Hot-Reload-Workflow (ohne Main-Thread-I/O).
- [ ] **Tests:** `tests/test_blender_bridge.py` (SMD/QC/VMT/VTF-Generierung, Pfad-Sanitizing, Windows/Linux-Argumentbau).

### AP 6 — „Coast House“-Prefab / Hütten-Set

- [ ] Platzierbares **Coast-House-Prefab** (als echtes Blender-`.mdl`-Prefab und/oder parametrisches `func_detail`-/`lake/cabin_*`-Hütten-Set in einem neuen schlanken Modul `core/structures_buildings.py`) inkl. Playtest-/Rush-Kollision, 3D-Vorschau, Minimap, VMF-Export, Tests (`tests/test_coast_house.py`) und DX9-HDR-Abnahme.

### AP 7 (Abschluss-QA auf finalem Stand)

- [ ] Nach Blender-Prefabs & AP 6: optionales Bot-Match / `check_nav` sowie gezielte Prefab-DX9-HDR-Nachprüfung (`tools/capture_map_views.py`).

### AP 8 (Optional) — Erweiterungs-Backlog / Machbare Alternativen

*Alle 4 Tracks sind einzeln ziehbar und untereinander konfliktfrei:*

- [ ] **Track `8a-structures-and-cliff-blocks` *(nach AP 6)*:** Weitere parametrische `func_detail`-Struktur-Prefabs (Treppen-/Rampen-Plattformen, Deckungsmauern, Wachtürme, Sandsack-Stellungen) sowie optionale eingebettete `func_detail`-Felsblöcke für lokale Überhänge.
- [ ] **Track `8b-func-instance-workflow`:** Optionaler `func_instance`-Sub-VMF-Export/-Import-Workflow für saubere Arbeitsteilung zwischen Mapire und Hammer++.
- [ ] **Track `8c-multi-heightmap-stack`:** Schlanker, formularbasierter Multi-Heightmap-Layer-Stack (`Add` / `Multiply` / `Max` / `Mask`-Blend einer zweiten Detail-Heightmap ohne Node-Graph-UI).
- [ ] **Track `8d-deco-disp-evaluation`:** Read-only Research-Spike zu lokalen hochauflösenden Deko-Displacements ohne Physik-Kollision (`flags = 14`) kombiniert mit `toolsplayerclip`-Brushes inkl. VBSP-`LUMP_PHYSDISP`-Verifikation.

---

## 4. Referenz — Architektur-Grenzen & erledigte Alternativen

1. **Freies CSG-/World-Brush-Editing (Hammer/TrenchBroom-Ersatz):** Bestehende World-Brushes im VMF-Overlay-Modus bleiben bewusst *read-only*, damit Visleaves, Areaportals und Hint-Brushes komplexer Hammer-Maps nie beschädigt werden; dafür bleibt Hammer++ das richtige Werkzeug. *(Offene Alternativen → AP 8, Tracks `8a` & `8b`.)*
2. **Gestapelte Multi-Face-Displacement-Brushes:** Mapires Kern (`HeightField`, Walkability, Rush-Timing, Playtest, `Preview = Export`) nutzt ein einwertiges Höhenfeld `z = f(x, y)`, und VBSP näht Displacements nur an 1:1-Kanten lückenlos. Umgesetzte Alternative: dediziertes Klippen-Werkzeug (`SculptKind.CLIFF`) mit optionalen `rockcliff_cluster*`-Props. *(Offene Alternative → AP 8, Track `8a`.)*
3. **Power-4-Displacements auf dem spielbaren Haupt-Terrain:** Power-4-Displacements verursachen in Empires 2.39.4 `vphysics`/`qhull`-Abstürze und schalten in VBSP global `LUMP_PHYSDISP` ab. Umgesetzte Alternative: konfigurierbare Power `2`/`3`, Tilegröße und kompakte Basis-Brushes (`1–16 HU`, `tools/toolsnodraw`) inkl. kollisionsfreiem 3D-Skybox-Naht-Ring. *(Offene Alternative → AP 8, Track `8d`.)*
4. **Vollständiger visueller Node-Graph-Editor für Heightmaps:** Liegt außerhalb des Editor-Scopes. Umgesetzte Alternative: Custom-Heightmaps direkt als Basis-/Blend-Layer (`heightmap_blend`) in allen 5 Archetypen. *(Offene Alternative → AP 8, Track `8c`.)*
