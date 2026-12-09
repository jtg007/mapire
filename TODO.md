# Mapire — Roadmap & Offenes Feature-Backlog

**Stand:** 2026-12-09 · **Release:** `v2.2.0` · Verbindliche Entwicklungs-Leitplanken stehen in [`AGENTS.md`](AGENTS.md).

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
- [x] **AP 9–15 + 13 Empires- & Bot-Zonen + 2D-Zoom + Release `2.1.0` Härtung:** 3D-Sculpt-Parität & Performance (AP 9), terrain-adaptive Basen, Doppelring-Handles & einzeln editierbare Starter-Gebäude/CV (AP 10), Live-3D-StudioMDL-Prop-Ghosts (AP 11), konsolidierte Empires-2.39-Bauplatzregeln (AP 12), 8-Gruppen-Werkzeugleiste & bereinigter Textures-Tab (AP 15), einheitliche `28 px`-Top-Leiste & Elevation-Scale-Pille (AP 13), Minimap `1×–8×`-Zoom/Pan (AP 14), 2D-Viewport-Zoom `1×–16×`, alle 13 Empires- & Bot-Zonen inkl. Box/konkaver Polygone & realem Wine-`vbsp.exe`-Härtetest (`±16288 HU`-Clamping), dynamische VMF-Hints & aktualisierte `F1`-Hilfe sowie Windows-/Packaging-Audit.
- [x] **Release `2.2.0` — High-End VIS & FPS Overhaul, Compile-Telemetrie & `Prop Models…`-3D-Dialog:** Default-on vergrabene 4×4-`toolsnodraw`-Bergkerne + horizontale `toolshint`-Trennebene + Upper-Sky-`func_viscluster`, Cheap `$forcecheap 1`-3D-Skybox-Wasser, 4-Stufen-Empires-Prop-Fading & `solid 0`-Vista-Hygiene, adaptives Displacement-`lightmapscale` (`16`/`32`/`64` mit VBSP-126-Luxel-Schutz), `_nodetail`-Außenrand-VMTs inkl. `.bsp`-Pakfile-Audit, VVIS-PVS-%- & Empires-Edict-Budget-Telemetrie (`source/compiler/telemetry.py`), 3D-`Overlays → VIS Blockers` (`ui/vis_blocker_overlay_3d.py`) sowie vereinter 6-Kategorien-`Prop Models…`-3D-Dialog (`Cliff Rocks Only`), 2048-px-Minimap-Fix, `Fix Sym`-Freeze-Fix, SplitMix64-Baumstabilität und Windows/Ubuntu-CI-Fixes.

---

## 3. Abgeschlossene Detail-Pakete (`v2.1.0`, AP 9–15)

*(Vollständig erledigt — für die historische Nachvollziehbarkeit erhalten.)*

### Editor-UX, 3D-Qualität & Empires-Regeltreue (AP 9–15 — Priorisierte Arbeitspakete)

**Empfohlene Umsetzungs-Reihenfolge:**
`AP 9` → `AP 10 (10a+10c → 10b → 10d)` → `AP 11` → `AP 12` → `AP 15 (15a → 15b)` → `AP 13` → `AP 14`

*Begründung der Reihenfolge: `AP 9`–`AP 11` sind bereits abgeschlossen (3D-Sculpt-Kern, lokales Prop-Re-Grounding, Base-Höhen, Doppelring-Handles, Starter-Building-Editing und gemeinsame 3D-Ghost-/Gizmo-Schicht). Als Nächstes konsolidiert `AP 12` die Empires-Bauplatzregeln in einer Qt-freien Regel-Quelle; anschließend räumt `AP 15 (15a → 15b)` **bewusst vor `AP 13`** den `Textures`-Tab und die linke Werkzeugleiste auf 8 logische Kern-Werkzeuge auf, sodass das einheitliche Studio-Design-System in `AP 13` direkt die bereits aufgeräumte 8-Tools-Leiste und Top-Leiste poliert. `AP 14` schließt den Block mit Zoom & Pan in der Minimap ab. Struktur-Refactorings (z. B. Extraktionen aus `ui/viewport_3d.py`) und Verhaltensänderungen werden dabei gemäß `AGENTS.md` stets in getrennten Git-Commits gehalten.*

> **Übergreifende Architektur-Leitplanken für AP 9–15 (verbindlich für Umsetzung & Regression-Schutz):**
> - **Gott-Klassen-Bremse (`ui/viewport_3d.py` & `ui/main_window.py`):**
>   - `ui/viewport_3d.py` (~7.000+ Zeilen; nach AP 11 bei `7.362` Z.) darf in keinem AP netto wachsen; die Zeilenzahl bleibt als fallende Ratsche in `tests/test_core_boundaries.py` abgesichert. Neue 3D-Logik — Sculpt-Updater (`ui/sculpt_controller_3d.py`), 3D-Gizmos/Radius-Handles (`ui/pad_gizmo_3d.py`), gemeinsame 3D-Ghost-/Gizmo-Schicht & StudioMDL-Ghost (`ui/ghost_gizmo_3d.py`) sowie Header-/Overlay-Logik — gehört in fokussierte `ui/`-Module `< 1.000` Zeilen.
>   - `ui/main_window.py` bleibt strikt `< 1.500` Zeilen; Kontextleisten- und Toolgruppen-Logik (insb. für AP 15) gehört in `ui/main_window_chrome.py` oder ein kleines fokussiertes Helper-Modul `< 1.000` Zeilen.
>   - Alle bestehenden AST-Grenzen aus `tests/test_core_boundaries.py` gelten unverändert (`core/` frei von Qt/OpenGL/`source/`/`ui/`/`tools/`, `0` neue direkte `source.*`-Imports in UI-Widgets, `0` Main-Thread-Disk-I/O für VPK/MDL/VMF/Export/Compile).
> - **AP 9 (erledigt — dauerhafte Invarianten):** Manuelle Props beim Sculpten **niemals löschen** (live re-grounden inkl. `z_offset_hu`); gecachte prozedurale Basis-Props nur lokal in der Pinsel-AABB aktualisieren statt map-weitem `propose_props`; abgekoppelte Analysen/Minimap entprellt bzw. zwingend vor Export nachziehen; 3D-Raycast-Parität bei `Elevation Scale > 1×` sichern.
> - **AP 10 (erledigt in 3 Git-Checkpoints — dauerhafte Invarianten):** `10a+10c` adaptive/symmetriegemittelte `auto`-Base-Höhe (seed-stabil, optionaler Offset) + `RemoveBase` in 2D/3D; `10b` zwei konzentrische Clearance-Ringe (flaches Pad vs. `reach_scale`-Auslauf) + 2D/3D-Drag-Handles (Commit erst bei Mouse-Release); `10d` Starter-Gebäude inkl. Commander (`emp_*_commander`) einzeln in `ProjectState` beweg-/dreh-/löschbar (sauberer CV-loser Export + dezente Warnung bei einseitiger CV-Asymmetrie).
> - **AP 11 & AP 12:** Gemeinsame 3D-Ghost-/Gizmo-Schicht (`< 1.000` Z.) mit vorgeladenem Async-GPU-Mesh-Cache (`0` VPK-/MDL-I/O in `mouseMoveEvent`); eine einzige Qt-freie Regel-Quelle `core/empires_build_rules.py` für `building_visualizer.py` und `build_areas.py`.
> - **AP 15 (vor AP 13):** Zweistufiger UI-Cleanup (`15a` `Textures`-Tab → `15b` 8-Tools-Rail) unter Beibehaltung aller Direkt-Shortcuts und sauberer `WorkspaceActionState`-Freigabe für Prozedural- vs. VMF-Overlay-Modus.
> - **AP 13:** Ruhige Studio-Design-Tokens ohne Übertreibung (keine Farbverläufe/Animationen); klickbare `Elevation Scale > 1×`-Reset-Pille; baut direkt auf der bereinigten 8-Tools-Leiste aus AP 15 auf.

#### AP 9 — 3D-Sculpt: Vorschau-Parität, Prop-Schutz & Performance *(ERLEDIGT — Commits `0da290a`, `11a1837`, `7571b63`)*

- [x] **9a · Vorschau- vs. Commit-Höhenparität & `Elevation Scale`-Konsistenz (`ui/sculpt_controller_3d.py` < 1.000 Z., Delegation aus `ui/viewport_3d.py`):**
  - Kumulative Live-Drag-Aufaddierung in `SculptController3D.flush_preview()` durch exakte Polyline-`apply_sculpt_strokes()`-Auswertung ersetzt (`Preview = Export` über alle 8 `SculptKind`s, 3 `SculptFalloff`s & alle Symmetrie-Modi); `_flush_uploads` respektiert `mark_shadows_dirty=False`.
  - `Elevation Scale > 1×` (`1.5×`/`2×`) über `intersect_heightfield`, Pinselring-/Ramp-Ribbon-Offsets, Kamera-Pivot-Reskalierung und unskalierte Welt-HU-Deltas konsistent abgesichert.
- [x] **9b · Prop-Schutz & lokales Re-Grounding beim Sculpten (`core/props.py`, `source/prop_catalog.py`, `source/preview_assets.py`, `ui/mesh_3d.py`, `ui/viewport_3d.py`):**
  - Manuelle Props (`ProjectState.manual_props`) und promovierte `generated_prop_overrides` werden beim Sculpten **niemals gelöscht** und inkl. `z_offset_hu` live (während `set_preview_heightfield()`) sowie nach Commit re-grounded.
  - Enge Changed-Cell-AABB-Vorfilterung in `core.props.filter_props_after_sculpt()` + gemeinsames `source.prop_catalog.compute_prop_grounding_transform()` mit entschärfter Hang-Absenkung für manuelle und kleinere/mittlere Props (`Preview = Export`, inkl. `prop_placements()`-Zone-Parität in 3D).
- [x] **9c · 3D-Sculpt Post-Paint-Lag beseitigt & Export-Aktualität garantiert (`ui/derived_view_cache.py`, `ui/post_sculpt_worker.py`, `ui/project_controller.py`, `ui/workspace_coordinator.py`, `ui/main_window.py`, `ui/viewport_3d.py`):**
  - `DerivedViewCache._unsculpted_base_props_entries` entkoppelt Basis-Props vom gesculpteten `id(terrain)` (0 `propose_props()`-Rebuilds beim Sculpten).
  - Inkrementeller 3D-Post-Sculpt-Fast-Path (Terrain-Mesh + lokale AABB-Props/Schatten sofort; 3D-Skybox-Horizont nur bei Randänderungen; `ui/viewport_3d.py` auf `7.449` Z. reduziert, Ratsche `<= 7.455`) + entprellter `PostSculptRefreshWorker` (`ui/post_sculpt_worker.py`) für Analysen, Minimap, Sightlines, 1024-px-Splat & Gras + zwingender Pre-Export-/Compile-/Save-Flush (`flush_pending_post_sculpt_sync()` / `flush_pending_terrain_views()`).
- [x] **Tests:** `tests/test_sculpt.py` erweitert (Vorschau == Commit über alle 8 Modi, `Elevation Scale > 1×`, manueller Prop-Schutz & Live-Re-Grounding, Unsculpted-Prop-Cache mit 0 `propose_props`-Rebuilds, 3D-Fast-Path/Border-Horizon & zwingender Pre-Export-Flush).

#### AP 10 — Basen, Pads & Starter-Gebäude: Krater-Fix, Doppelring-Handles, Entfernen (2D/3D) & 3D-Einzel-Editing *(ERLEDIGT — Commits `df48463`, `1f8123b`, `978e728`)*

- [x] **Git-Checkpoint 1 (`10a + 10c`) — Terrain-adaptive Base-Höhe & `RemoveBase` in 2D/3D *(ERLEDIGT — Commit `df48463`)*:**
  - **10a · Krater-/Türme-Fix durch `auto` / terrain-adaptive Base-Höhe (`core/layout.py`, `core/terrain/{geology,generator,highlands,canyon,mesa,coast,islands}.py`, `core/serialization.py`, `core/validation.py`, `core/symmetry/{repair,quad}.py`, `ui/inspector_ui.py`):**
    - `Base.auto_height: bool = True` (im JSON bei Default `True` weggelassen für Legacy-Kompatibilität) + dynamisches `resolve_adaptive_base_heights()` mit NF/BE-Symmetrie-Mittelung über alle 5 Archetypen (Seed-Wechsel erzeugen keine neuen Krater/Türme), optionalem manuellem Offset (`base_height`), `BuildPlot`-Höhenvererbung und weicheren per-Stamp-`reach_scales` (`2.2–2.4`) um isolierte Basen (routengebundene `canyon_paths`-SHA256-Digests bleiben bit-identisch).
  - **10c · Basen in 2D und 3D wieder entfernen (`core/commands.py`, `core/navigation.py`, `core/props.py`, `ui/project_controller.py`, `ui/tool_option_icons.py`, `ui/selection_context_bar.py`, `ui/map_editor.py`, `ui/viewport_3d.py`):**
    - Undo/Redo-fähiger Command `RemoveBase(faction, cascade_routes=False)` inkl. Fix für 1-Base-`StopIteration`-Crash in `core/navigation.py`.
    - `SelectionKind.BASE` in `delete_selection()`, `delete_selections()` (inkl. Route-vor-Node-Reihenfolge), `_symmetric_partner_ids()` und `attached_routes_for_selection()` freigeschaltet; Delete-Button, `Del`/`Backspace`/`X`, Delete-Tool und Routen-Kaskaden-Bestätigung in 2D & 3D aktiv (`ui/viewport_3d.py` auf `7.443` Z. gesenkt, Ratsche `<= 7.448`).
- [x] **Git-Checkpoint 2 (`10b`) — Doppelring-Radien & interaktive Drag-Handles in 2D & 3D *(ERLEDIGT — Commit `1f8123b`)*:**
  - **10b · Zwei konzentrische Ringe & Live-Drag-Handles (`core/layout.py`, `core/commands.py`, `core/terrain/geology.py`, `core/terrain/{generator,canyon,highlands,mesa,coast,islands}.py`, `ui/pad_gizmo_3d.py` (735 Z.), `ui/mesh_3d.py`, `ui/map_editor.py`, `ui/selection_context_bar.py`, `ui/inspector_ui.py`, `ui/viewport_3d.py`):**
    - Per-Objekt-`radius_hu`-Overrides auf `Base` & `Resource` (im JSON bei `None` weggelassen für Legacy-Digest-Parität) inkl. Symmetrie-Sync, Validierung und Propagation in alle 5 Landschaftsgeneratoren, Props, Build Plots und Dressing.
    - **Zwei konzentrische Ringe in 2D & 3D** für Basen, Build Plots, Resources und **Junctions** (inkl. 3D-Junction-Beacon): **innen durchgezogen** = exakter 100-%-flacher Pad-Kern (`flat_radius_hu`), **außen gestrichelt** = realer harmonischer Glättungs-Auslauf (`harmonic_pad_smoothing_radius_hu` / `reach_scale`) aus `core/terrain/geology.py`.
    - **Interaktive Drag-Handles in 2D & 3D** (3D komplett im neuen fokussierten Modul `ui/pad_gizmo_3d.py`, `ui/viewport_3d.py` auf `7.398` Z. gesenkt, Ratsche `<= 7.403`) plus Per-Objekt-Radius-`ScrubSlider` + `Auto`-Reset in `SelectionContextBar`: Live-Preview mit Symmetrie-Partner-Vorschau ohne Rebuild-Hänger (`0` Commits während des Ziehens), atomarer Commit + Generator-Rebuild erst bei Mouse-Release.
- [x] **Git-Checkpoint 3 (`10d`) — Starter-Gebäude inkl. Command Vehicle (`emp_*_commander`) einzeln editierbar *(ERLEDIGT — Commit `978e728`)*:**
  - **10d · Starter-Gebäude & Command Vehicle als selektierbare Overrides (`core/layout.py`, `core/project_state.py`, `core/commands.py`, `core/serialization.py`, `core/validation.py`, `core/symmetry/`, `source/empires_starter.py`, `source/base_dressing.py`, `source/preview_assets.py`, `ui/ghost_gizmo_3d.py` (849 Z.), `ui/gl_scene_3d.py`, `ui/selection_context_bar.py`, `ui/viewport_3d.py`):**
    - `StarterBuildingKind`, `StarterBuildingOverride`, `commander_asymmetry_warning` und Undo/Redo-Commands (`Set/Remove/ClearStarterBuildingOverride`) außerhalb von `generation_inputs(state)` (überleben Terrain-/Seed-Regenerationen mit sauberem Re-Grounding, bei leerem Zustand aus kanonischem JSON weggelassen, voll symmetriefähig inkl. `Fix Sym`).
    - Einheitliche Auflösung `resolve_starter_buildings()` in `source/empires_starter.py` für VMF-Export **und** 3D-Preview (`Preview = Export`): verschobene/gedrehte/Z-verschobene/gelöschte Command Vehicles (`emp_imp_commander`/`emp_nf_commander`), Barracks (`emp_info_player_*`-Spawns folgen bzw. fallen sauber auf CV/Base zurück), Refineries (`emp_resource_point` folgt bzw. schaltet `emp_resource_point_prop` bei gelöschter Refinery auf `Enabled "1"`) und Vehicle Factories; gelöschter Commander erzeugt sauberen CV-losen Team-Export plus dezente Asymmetrie-Warnung (`commander_asymmetry`) bei einseitigem CV.
    - Gemeinsame, schlanke 3D-Ghost-/Gizmo-Schicht `ui/ghost_gizmo_3d.py` (`849` Z., `0` `source.*`/tools-Imports, vorbereitet für AP 11) mit 3D-OBB-Raycast-Picking, OBB-/Yaw-Pfeil-Highlight, Live-Drag-Ghosts (transluzenter Cache-Only-Shader in `ui/gl_scene_3d.py`), `[`/`]`-±15°-Drehung, `Del`/`X`-Löschen, `StarterBuildingInlineEditor` (`Yaw`/`Z`/`Reset Auto`) und `Reset Bldgs` im `BaseInspector` (`ui/viewport_3d.py` weiter auf `7.373` Z. gesenkt, Ratsche `<= 7.378`).
- [x] **Tests:** `tests/test_base_editing.py` (Checkpoint 1: dynamische `auto`-Höhe mit NF/BE-Symmetrie-Mittelung & Seed-Wechsel ohne Krater/Türme + manueller Offset, `RemoveBase` inkl. Routen-Kaskade/Undo in 2D/3D; Checkpoint 2: Doppelring-Geometrie flaches Pad vs. `reach_scale`-Auslauf & 2D/3D-Drag-Handle Live-Preview mit Commit erst bei Mouse-Release + Per-Objekt-Radius-`ScrubSlider`; Checkpoint 3: Starter-Building-/CV-Overrides überleben Terrain-Regen mit `Preview = Export`, Symmetrie-Sync, CV-loser Team-Export + Asymmetrie-Warnung, verschobene/gelöschte Barracks & Refinery sowie 3D-OBB-Picking, Live-Drag-Ghosts, Yaw/Z-Editing, Löschen & Reset Auto).

#### AP 11 — 3D-Prop-Placement: Echte StudioMDL-Modelle als Live-Ghost beim Setzen *(ERLEDIGT — Commit `e3843c3`)*

- [x] **Gemeinsame, schlanke 3D-Ghost-/Gizmo-Schicht (`ui/ghost_gizmo_3d.py`, `970` Z., `0` `source.*`-Imports):**
  - Dieselbe fokussierte 3D-Ghost-/Gizmo-Schicht bedient sowohl die **Gebäude-/CV-Manipulation aus `10d`** als auch das **StudioMDL-Prop-Placement (und Prop-Dragging) aus AP 11** inkl. `group_ghosts_for_render()`, `prop_ghost_box_dims()` und weiter abgesenktem `ui/viewport_3d.py` (`7.362` Z., Ratsche `<= 7.367`).
- [x] **Echtes 3D-StudioMDL-Ghost-Modell (`EditorTool.PROP` / `PropToolMode.PLACE` & `SelectionKind.PROP`-Drag):**
  - Statt des flachen grünen Bodenrings (`build_brush_ring_mesh`) wird das echte, aktuell gewählte StudioMDL-`.mdl`-Modell (inkl. `kind_id`, `model_path`, `variant`, `skin`, `yaw_degrees`, `z_offset_hu`, exaktem `Preview = Export`-Bodenkontakt via `resolve_prop_ghost_spec()`/`resolve_prop_ghost_grounding()` und symmetrischer Spiegel-Ghosts mit eigener Tönung/Alpha) halbtransparent live unter dem Cursor gerendert.
- [x] **0 VPK-/MDL-Disk-I/O in `mouseMoveEvent` (`ui/vpk_asset_worker.py` `578` Z. + `GLPropCache`-RAM-Staging in `ui/gl_scene_3d.py`):**
  - `VpkGhostModelPrefetcher` lädt GPU-Ghost-Meshes über den bestehenden Async-Worker (`VpkModelPreviewWorker`, Latest-Wins-Coalescing, sauberer `closeEvent`-Shutdown) off-main-thread vor — strikt **0 synchrones VPK-/MDL-Disk-I/O in `mouseMoveEvent`** oder `paintGL(cache_only=True)`.
  - Sofortige **3D-Wireframe-BBox** während des Nachladens und als Fallback ohne gesetztes Empires-`game_dir`; bei geladenem/gestagtem Mesh erfolgen pro Frame **ausschließlich Matrix-/Uniform-Updates** (0 Wireframe-/VBO-Rebuilds, 0 Instance-VBO-Churn).
- [x] **Tests:** `tests/test_prop_placement_preview.py` (`Preview = Export`-Grounding-Parität über alle Symmetrie-Modi, gemeinsame `10d`/AP-11-Ghost-/Gizmo-Schicht, Wireframe-BBox-Fallback ohne `game_dir` & während deterministischem Async-Load, 0 synchrones Disk-I/O & reine Matrix-Updates im Move-/Drag-Pfad, Coalescing & Shutdown).

#### AP 12 — Building Visualizer & Build-Areas: Konsolidierte Empires-Regeln *(ERLEDIGT)*

- [x] **Eine einzige Qt-freie Regel-Quelle `core/empires_build_rules.py` (mit `core/empires_build_catalog.py`) für `core/analysis/building_visualizer.py`, `core/analysis/build_areas.py` & `core/analysis/scene_analysis.py` (inkl. `ui/building_visualizer_tool.py`):**
  - Sämtliche Bauplatzregeln sind an **einer einzigen Qt-freien Stelle (`core/empires_build_rules.py`, `< 1.000` Z.)** konsolidiert und speisen sowohl den interaktiven **Building Visualizer** (`core/analysis/building_visualizer.py`) als auch die **Build-Area-Analyse** (`core/analysis/build_areas.py`, `core/analysis/scene_analysis.py`) über zwei regelgleiche Pfade (Einzelpunkt + NumPy-vektorisiertes Grid ohne Python-Zellschleifen).
  - Reale Empires-2.39-Regeln im neuen Standardprofil **`EMPIRES_INGAME`**: kompakte `CollisionRadius`-AABB ab `ground_z + 10 HU` (`+14 HU` Turrets) ohne `+64 HU`-Rand, 8-Punkt-Kreisring (`ForCircle(8, CollisionRadius)`, `maxRingDrop 46–50 HU`, `maxRingRise 24–32 HU`), gebäudespezifisches `min_normal_z` (`0.86` Turrets bis `0.94` VF), nicht-blockierende Straßen/Routen (`On road/route`), Kollisionsmaske `0x4600402B` (`tools/toolsplayerclip` & nicht-solide Props ignoriert; Terrain-Durchdringung, Wasser, `tools/toolsclip`/`emp_comm_restrict`/`blockbullets`, Strukturen, Starter-Gebäude/CV & solide Props blockierend inkl. 3D-BVH-AABB-Check `TriangleBVH.query_aabb_obstructions()` im VMF-Overlay-Modus) sowie eigene Refinery-Sonderregel (`emp_build 0`: unbesetzter `emp_resource_point` + 50-HU-Abwärts-Check, klare Gründe `"Requires unoccupied Resource Point"` / `"Resource Point occupied"`).
  - **UI-Modus-Umschalter:** Kompakter Umschalter **`Empires (In-Game)`** (Default) vs. **`Strict (Map-Design)`** in `ui/building_visualizer_tool.py` (`ui/viewport_3d.py` auf `7.353` Z. reduziert, Ratsche `<= 7.353`).
- [x] **Tests:** `tests/test_empires_build_rules.py`, `tests/test_building_visualizer.py`, `tests/test_build_areas.py` & `tests/test_core_boundaries.py` (moderate Hänge > 3°, > 50-HU-Klippen, Straßen-Vertrag In-Game vs. Strict, `CollisionRadius`-AABB vs. `MDL + 64 HU`, Maske `0x4600402B` / `toolsplayerclip` vs. `toolsclip` / Starter-CV / Wasser / 3D-BVH, Refinery-Vertrag sowie 1:1-Einzelpunkt-/Grid-Parität & Performance `< 0,5 s`).

#### AP 15 — Linke Werkzeugleiste bündeln & rechten `Textures`-Tab entschlacken *(ERLEDIGT — vor AP 13)*

- [x] **Git-Checkpoint 1 (`15a`) — Rechten `Textures`-Tab (`ui/textures_panel.py`) auf 100 % Textur-Aufgaben fokussieren:**
  - **Redundanten `TEXTURE PAINT LAYER`-Block entfernen:** Den doppelten Block samt großem `Paint Brush (K)`-Button aus dem `Textures`-Tab gestrichen (das Paint-Werkzeug sitzt in der linken Werkzeugleiste; `Reset` / `Clear paint` bleibt vollständig in der unteren Paint-Kontextleiste in 2D & 3D).
  - **Routen-Optionen ins `Routes`-Werkzeug verschoben:** `Road tracks` und `Road overlay width` aus `ui/textures_panel.py` herausgelöst und über das fokussierte Helper-Modul `ui/route_track_options.py` in die Routen-Kontextleiste (`ui/tool_options_bar.py` für `Main Route`, `Side Route`, `Curve Route`) mit Undo/Redo- & VMF-Overlay-Gating überführt.
  - **Sky-/Light-Seiteneffekte aus Textur-Presets entkoppelt:** `Apply matching sky & light` aus dem `Textures`-Tab entfernt — Presets im `Textures`-Tab ändern ausschließlich Material-Slots & Auto-Blend-Regeln und lassen sämtliche `Sky & light`-Werte unangetastet (volle Abwärtskompatibilität für Alt-JSONs).
  - **Panel-Reihenfolge ohne Abschneiden optimiert:**
    1. `MATERIAL SLOTS` (`Main terrain`, `Paths & bases`, `3D Skybox`) + `Batch / Replace…` & `Reset all`,
    2. `AUTO-BLEND RULES` (`Cliff / slope`, `Altitude layer`, `Ground noise`, `Paths & bases`),
    3. kompakte `TEXTURE PRESETS` (`Apply`, `Save preset…`, `Delete`).
  - **Tests (`15a`):** `tests/test_textures_panel_cleanup.py`, migrierte Textur-/Paint-/Road-Tests und `< 1.000`-Zeilen-Ratsche in `tests/test_core_boundaries.py` (`ui/textures_panel.py`, `ui/route_track_options.py`).
- [x] **Git-Checkpoint 2 (`15b`) — Linke Werkzeugleiste (`TOOLS`) von 16 Einzel-Buttons auf 8 logische Kern-Werkzeuge bündeln (`ui/tool_groups.py`, `ui/tool_submode_bar.py`, `ui/map_overlay.py`, `ui/tool_options_bar.py`, `ui/main_window_chrome.py`, `ui/workspace_coordinator.py`; `ui/main_window.py` `1.426` Z. `< 1.500` Z., `ui/viewport_3d.py` `7.353` Z.):**
  - **8 logische Kern-Werkzeuge in der linken Rail:**
    1. `Select (V)`
    2. `Bases & Buildings (B)` (bündelt `BE Base`, `NF Base`, `Structures`, `Resource`, `Build Plot` über `[BE | NF]`-Team-Schalter und Sub-Modus in der unteren Kontextleiste `ToolSubmodeBar`)
    3. `Routes (M)` (bündelt `Main`, `Side`, `Curve` + `RouteTrackOptionsWidget` aus AP 15a in der Kontextleiste)
    4. `Props (O)` (Umgebungs-Props; Direkt-Shortcut `O` unverändert erhalten)
    5. `Sculpt (T)`
    6. `Paint Tex (K)`
    7. `Zones (Z)` (`Block Zones`)
    8. `Inspect (L)` (bündelt `Measure`, `Build Check` *[umbenannt aus `Buildings`]* und `Artillery`)
  - **Direkt-Shortcuts & `QAction`-Verträge erhalten:** Alle 16 bestehenden Tastenkürzel (`V`, `B`, `N`, `R`, `P`, `O`, `U`, `M`, `S`, `C`, `Z`, `T`, `K`, `L`, `H`, `Y`) bleiben als gegatete `QAction`s (`MapEditor.tool_actions`) aktiv und synchronisieren linke Rail, Kontextleiste und Sitzungs-Sub-Modus-Gedächtnis (`ToolGroupMemory`) ohne Signal-Schleife.
  - **Saubere Modus-Freigabe:** `WorkspaceActionState.allowed_tools` steuert über `sync_workspace_tool_availability()` die Freigabe im Prozedural- vs. VMF-Overlay- und Simple/Expert-Modus konsistent pro Gruppe und Sub-Modus inkl. deterministischem Fallback auf den ersten erlaubten Sub-Modus.
  - **Tests (`15b`):** `tests/test_toolbar_grouping.py` (8 Kern-Werkzeuge, Team-/Sub-Modus-Umschaltung in 2D/3D, Direkt-Shortcuts & Memory, `WorkspaceActionState`-Gating für Prozedural/VMF-Overlay/Simple-Mode) sowie Ratschen in `tests/test_core_boundaries.py` (`ui/tool_groups.py` Qt-frei, `ui/tool_submode_bar.py` `< 1.000` Z., `0` `source.*`/`tools`-Imports).

#### AP 13 — Einheitliche Top-Leiste (2D & 3D), Overview-/Elevation-Scale-Bereinigung & Ruhige Studio-Tokens *(ERLEDIGT)*

- [x] **13a · Strenge, ruhige Studio-Design-Tokens & einheitliche 28-px-Top-Leiste (2D, 3D & Minimap-Modusleiste) (`ui/viewport_header_style.py` < 1.000 Z., `ui/theme.py`, `ui/map_overlay.py`, `ui/map_editor.py`, `ui/playtest_mode_3d.py`, `ui/minimap_dock.py`, `ui/viewport_3d.py`):**
  - Alle Controls der oberen Leiste (`Layout | Terrain | Topo | 3D`, `Fit`, `Editor | Walk | Drive`, Fahrzeug-Picker, `In-Game`, `Overlays`, `Sym`, `Fix Sym`, `Snap`) über ein zentrales `source.*`-/tools-freies Token- und Helper-Modul (`ui/viewport_header_style.py`, `549` Z.) auf **exakt `28 px` Control-Höhe** (`36 px`-Header mit identischen Margins/Spacings in 2D & 3D → 0 px Springen beim Ansichtenwechsel) und **einen einzigen ruhigen Dunkel-Schiefer-Blau-Aktivstil** (1:1 passend zur linken `TOOLS`-Rail, ohne grell-hellblaue Vollflächen-Pills, Farbverläufe, Schatten oder Animationen) vereinheitlicht.
  - Einheitliche 2×-HiDPI-Vektor-Chevrons (`StudioDropdownButton` & `FixSymmetryMenuButton`) für `Overlays`, `Fix Sym` und Fahrzeug-Picker ohne gemischte Unicode-`▾`-Zeichen; `[Editor | Walk | Drive]` in identischer Segment-Optik (`viewportSegmentGroup` + `mapSegmentButton`) wie `[Layout | Terrain | Topo | 3D]`.
  - Minimap-Modusleiste (`Terrain | Topo | Slope | Walkable | Layout` + `Markers`) optisch auf exakt dasselbe ruhige Studio-Token-Set angeglichen (ohne Zoom/Pan-Vorgriff auf AP 14).
- [x] **13b · `Overview ▾`-Menü aufgelöst & klickbare `28 px`-`Elevation Scale > 1×`-Warnpille (`ui/viewport_header_style.py`, `ui/viewport_3d.py`):**
  - Redundantes `Overview ▾`-Menü (`camera_bar`/`camera_menu`/`camera_menu_button`) aus der 3D-Top-Leiste entfernt (`ui/viewport_3d.py` auf `7.350` Z. gesenkt, Ratsche `<= 7.353`); direkte Kamera-Shortcuts `F` (Overview/Focus) und `G` (Ground Level) bleiben voll aktiv.
  - `Elevation Scale` (`1× | 1.5× | 2×`) als eigener Unterabschnitt (`ELEVATION SCALE`, `ElevationScaleMenuRow`) ins 3D-`Overlays`-Menü verschoben und mit der kompakten `28 px`-Amber-Warnpille (`ElevationScaleWarningPill`, `Height 1.5×/2× ✕`) neben `Overlays` gekoppelt — bei `1×` (sowie im In-Game-/Playtest-Lock) ausgeblendet, Einzelklick setzt sofort auf `1×` zurück.
- [x] **13c · Ruhiges Studio-Polish innerhalb derselben Token-Sprache (`ui/viewport_header_style.py`, `ui/theme.py`):**
  - Klare, gut lesbare inaktive Typografie (`#b6bcc8`), einheitliche `1 px`-Vertikaltrennlinien und konsistente `4 px`/`3 px`-Eckenradien über 2D, 3D und Minimap-Modusleiste.
- [x] **Tests:** `tests/test_top_bar_design_and_elevation_pill.py` & Ratsche in `tests/test_core_boundaries.py` (kein `Overview ▾`-Button, `F`/`G`-Shortcuts & 2D↔3D-Wechsel, `Elevation Scale` im `Overlays`-Menü + Amber-Warnpille-Reset, exakte `28 px`-Control-Höhen & 0-px-Sprung zwischen 2D und 3D, Entfernung grell-hellblauer Sonderfarben & Vektor-Chevrons).

#### AP 14 — Minimap: Zoom & Pan (gepinnt & detached) *(ERLEDIGT)*

- [x] **Pure UV-/Welt-Viewport-Mathematik & scharfes Screen-Space-Overlay (`ui/minimap_viewport.py`, `ui/minimap_preview.py`, `ui/minimap_dock.py`, `ui/viewport_header_style.py`):**
  - Headless-, Qt-/source-/tools-freies Modul `ui/minimap_viewport.py` (`< 1.000` Z.) mit deterministischer `Widget-Pixel <-> UV [0..1] <-> Welt (HU)`-Transformation, Cursor-verankertem Mausrad-Zoom (`1.0×–8.0×`, `uv_before == uv_after`), strengem `[0.0, 1.0]`-Rand-Clamping und automatischer Zentrierung bei `1.0×`.
  - Scharfe Sub-Rect-Darstellung (`source_image_rect` + Clipping auf das Kartenrechteck) des gecachten Minimap-Bildes in allen 5 Ansichten (`Terrain`, `Topo`, `Slope`, `Walkable`, `Layout`) mit Screen-Space-Vektor-Overlays (Basen, Ressourcen, Build-Plots, Routen, Topo-Sektorgitter/Gipfel, 2D-/3D-Kamera-Box) — exportierte Minimaps (`render_export_image`) bleiben strikt unskaliert bei `1.0×`.
  - Konfliktfreie Maus-Steuerung (`wheelEvent` mit `event.accept()`, Rechts-/Mittelklick-Drag-Pan mit `ClosedHandCursor` bei `zoom > 1×`, Linksklick/-drag für präzise 2D-/3D-Kamera-Navigation im gezoomten Koordinatensystem, Mittelklick-Doppelklick-Reset) sowie ruhige AP-13-Header-Controls (`−`/`+` + klickbare Reset-Pille `2.5× ✕` mit Tooltip `"Reset minimap zoom to 1×"`) mit 100-%-Zustandserhalt über Detach/Re-Dock und Fenster-Resize.
- [x] **Tests & Ratschen:** `tests/test_minimap_zoom_and_pan.py` (Mathematik, Cursor-Zoom, Clamping, Rechts-/Mittelklick-Pan, Linksklick-2D/3D-Navigation, scharfes Overlay & unskalierter Export, Header-Reset-Pille, Pinned↔Detached-Parität) sowie verschärfte Ratschen in `tests/test_core_boundaries.py` (`VIEWPORT_3D_MAX_LINES = 7350`; `ui/minimap_viewport.py`, `ui/minimap_preview.py`, `ui/minimap_dock.py` `< 1.000` Z., 0 `source.*`/`tools`-Imports, `ui.minimap_viewport` Qt-frei).

---

## 4. Offenes Post-2.2.0-Feature-Backlog

### VMF-Overlay-Editor — Ausbauplan für Mapper (`VMF 0`–`VMF 6`)

**Empfohlene Umsetzungs-Reihenfolge:**
`VMF 0` (Struktur-Vorbereitung) → `VMF 1` → `VMF 2` → `VMF 3` → `VMF 4` → `VMF 5` → `VMF 6`

*Begründung: `VMF 0` schafft als reiner Struktur-Commit zuerst Ratschen-Kopffreiheit (`ui/workspace_coordinator.py` steht bei `993 / 1.000` Z.) und beseitigt die letzten direkten `source.*`-Altimporte in `ui/vmf_inspector_panel.py`. `VMF 1`–`VMF 3` liefern die drei größten Alltags-Quick-Wins für Mapper (Entity-Outliner/FGD-Inspector/Batch/Diff, Live-Atmosphäre/Pre-Compile-Audit/`.lin`-Leak-3D-Viewer, Sculpt-Auto-Re-Grounding/Pinsel-Parität/Zonen-&-Routen-Editing); `VMF 4`–`VMF 6` schließen Empires-Gameplay/I/O, Material-Swap/VIS-Optimierung sowie Visgroups, `func_instance`, BSPSource-Decompile-Sanitizer und Hammer++-Rebase ab. Alle Pakete sind nach `VMF 0` auch einzeln ziehbar.*

> **Verbindliche Architektur- & Schema-Leitplanken für `VMF 0`–`VMF 6`:**
> - **Non-Destructive-Garantie & Sidecar-Kompatibilität (`core/scene/overlay.py`):** Die geladene Original-`.vmf` bleibt stets byte-identisch unberührt. Bestehende `schema_version = 1`-Sidecars (`*.mapire.json`) bleiben 100 % lesbar; neue optionale Slots (`world_overrides`, `face_material_overrides`, `entity_io_overrides`, `vis_helper_volumes`, `sanitizer_ops`, aktivierte `brush_group_ops`/`prefab_instances`) bleiben abwärtskompatibel und deterministisch serialisiert. Alle `srctools`-Lese-/Schreibpfade laufen unter `c_numeric_locale()`.
> - **Ratschen- & Schichtschutz (`tests/test_core_boundaries.py`):**
>   - `ui/workspace_coordinator.py` (`993 / 1.000` Z.) & `ui/editor_session.py` (`955 / 1.000` Z.) nicht weiter aufblähen → neue VMF-Orchestrierung in einen fokussierten Qt-freien Headless-Service `ui/vmf_editing_service.py` (`< 1.000` Z., in `ALLOWED_HEADLESS_UI_MODULES`).
>   - `ui/viewport_3d.py` (`7.348 / 7.350` Z.) darf **nicht** wachsen → neue 3D-Overlays (`.lin`-Leaks, Entity-I/O-Links, Zonen-/Routen-Handles) stets in eigene `< 1.000`-Z.-Module (`ui/vmf_*_overlay_3d.py`).
>   - `ui/map_editor.py` (`7.107` Z.), `core/scene/vmf_backend.py` (`1.263` Z.) und `source/vmf_scene/loader.py` (`1.389` Z.) nicht weiter vergrößern → neue Fachlogik in fokussierte `< 1.000`-Z.-Submodule unter `core/scene/`, `source/vmf_scene/` und `ui/`.
>   - `0` direkte `source.*`-Imports in UI-Widgets und `0` Main-Thread-Disk-I/O (alle VMF-/FGD-/VPK-/Minimap-/Leak-/Export-Zugriffe über `VmfSceneIoService` + abbrechbare `QThread`-Worker).
>   - Struktur-Refactoring (`VMF 0`) und Verhaltensänderungen (`VMF 1`–`VMF 6`) strikt in getrennten Git-Commits halten.

#### `VMF 0` — Struktur-Vorbereitung & Ratschen-Entlastung *(ERLEDIGT — reiner Struktur-Checkpoint vor `VMF 1`)*
- [x] **Alt-Direktimporte in `ui/vmf_inspector_panel.py` entfernen:** `PlaceableCatalogEntry` als reines Core-DTO nach `core/scene/interfaces.py` (`core.scene`) verschoben, Katalogabruf über `VmfSceneIoService.placeable_catalog()` / `VmfEditingService.placeable_catalog()` / `WorkspaceCoordinator.vmf_placeable_catalog()` weitergereicht und `ui/vmf_inspector_panel.py` in die `0 source.*`-Prüfung von `tests/test_core_boundaries.py` aufgenommen.
- [x] **Headless-`ui/vmf_editing_service.py` (`587` Z. `< 1.000`, Qt-frei) extrahieren:** VMF-Overlay-Orchestrierung & Editierdelegation aus `ui/workspace_coordinator.py` herausgelöst (`workspace_coordinator.py` von `993` auf `883` Z. `< 900` gesenkt), `VmfOverlayViewPresenter` an `workspace.vmf_editing` angebunden und `ui.vmf_editing_service` in `UI_APPLICATION_MODULES` / `ALLOWED_HEADLESS_UI_MODULES` + Zeilen-Ratschen (`workspace_coordinator.py < 900`, `vmf_editing_service.py < 1.000`, `vmf_inspector_panel.py < 1.000`) abgesichert.
- [x] **Kleine Hygiene-Bereinigung:** Doppelten Import `from ._locale import c_numeric_locale` in `source/vmf_scene/fgd_mapping.py` (Z. 19–20) entfernt.
- [x] **Verifikation:** `tests/test_core_boundaries.py`, `tests/test_offline_invariants.py`, `tests/test_vmf_*.py`, volle `pytest -n 4`-Suite sowie `release_smoke` & `ui --smoke-check` ohne Verhaltensänderung grün.

#### `VMF 1` — Entity-Outliner, voller FGD-Inspector, Multi-Select, Batch-Edit & Overlay-Diff *(ERLEDIGT — Quick Win #1)*
- [x] **1a · FGD-Metadaten-Vertrag & vollständiger Entity-Inspector (`source/vmf_scene/fgd_mapping.py`, `core/scene/entity_catalog.py`, `core/scene/overlay.py`, `source/vmf_scene_io_service.py`, `ui/vmf_fgd_kv_editor.py` < 1.000 Z.):**
  - `EmpiresEntityMapping` mit fehlertolerantem Einzeln-`@include`-Parsing (`base.fgd` + `empires.fgd`, sichere `@BaseClass`-Vererbung trotz defekter Valve-`halflife2.fgd`) um KV-Datentypen, Default-Werte, `choices`-Optionen und `spawnflags`-Bit-Definitionen erweitert, als reine `core`-DTOs (`EntityMetadataCatalog`) im Background-Worker geladen (0 Main-Thread-I/O) und über eingebaute Empires-/Source-Fallbacks abgesichert.
  - Komplette Keyvalue-Tabelle in `ui/vmf_fgd_kv_editor.py` (Basis-KVs vs. Overlay-Overrides vs. Added klar gekennzeichnet, Einzel-KV-Reset via `VmfOverlayDocument.without_entity_kv()`, FGD-Choices-Dropdown), **Pitch / Yaw / Roll**-Felder sowie dynamische `spawnflags`-Checkboxen.
- [x] **1b · Durchsuchbarer Entity-Outliner & Overlay-Diff / Papierkorb (`core/scene/vmf_query.py`, `ui/vmf_outliner_panel.py` < 1.000 Z.):**
  - Live-Multi-Token-Suche & Filter nach `classname`, `targetname`, `model`, `#id`, Rolle (`All`, `Logical / Invisible`, `Props`, …), Team (`BE`/`NF`/`Neutral`) und Layer (`base` / `override` / `added` / `procedural_zone`) — macht auch unsichtbare/logische Entities (`emp_info_params`, `light_environment`, `env_fog_controller`, `logic_*`, `env_cubemap`) sofort editierbar; Doppelklick fokussiert 2D- & 3D-Kamera.
  - **Overlay-Diff- & Deleted-Entities-Ansicht:** Listet alle `Moved / KV-Edited / Moved+KV / Deleted / Added`-Einträge, ermöglicht Anspringen und Einzel-Wiederherstellung gelöschter/geänderter Basis-Entities (`restore_base_object`).
- [x] **1c · Multi-Select, Duplizieren (`Ctrl+D`) & Batch-Edit (`core/scene/vmf_batch_ops.py`, `ui/vmf_batch_edit_bar.py`, `ui/vmf_selection_2d.py` < 1.000 Z.):**
  - Mehrfachauswahl synchron über Outliner (`ExtendedSelection`), 2D (Shift-Klick & Marquee-Box-Select in `ui/vmf_selection_2d.py`, `ui/map_editor.py` auf `7.093` Z. gesenkt) und 3D (Shift-Klick & Multi-Highlight in `ui/sculpt_controller_3d.py`, `ui/viewport_3d.py` auf `7.334` Z. gesenkt) plus Aktionen „Same Model“ / „Same Class“.
  - Atomare 1-Undo-Batch-Operationen: **Duplizieren (`Ctrl+D` im `Edit`-Menü & Batch-/Kontextleiste)**, **Model tauschen** (inkl. 3D-Picker & Foliage-Flags), Batch-KV-Edit (`fademindist`, `fademaxdist`, `disableshadows`, `disableselfshadowing`, `ignorenormals`, `solid`, `skin`, …), **Random-Yaw** (deterministisch, erhält Pitch/Roll), **Snap-to-Ground**, **Align-to-Surface-Normal** (exaktes Source-Euler-Up) und Multi-Delete.
- [x] **Tests & Ratschen:** `tests/test_vmf_entity_outliner_and_batch.py` (FGD-Choices/Spawnflags, Einzel-KV-Reset, Outliner-Filter inkl. logischer Entities, Pitch/Yaw/Roll, Multi-Select-Batch-1-Undo, Align-Normal-Vektorparität, Deleted-Restore, `Ctrl+D`-GUI-End-to-End, byte-identischer deterministischer Export) sowie `VMF1_UI_VIEW_MODULES`/`VMF1_CORE_MODULES` in `tests/test_core_boundaries.py`.

#### `VMF 2` — Live-Atmosphäre, Skybox, Nebel, Pre-Compile-Audit & 3D-`.lin`-Leak-Viewer *(ERLEDIGT — Quick Win #2)*
- [x] **2a · Live-Atmosphäre-/Skybox-/Fog-Overrides (`core/scene/vmf_atmosphere.py`, `source/vmf_scene/atmosphere_export.py`, `ui/vmf_atmosphere_panel.py` < 1.000 Z.):**
  - Abwärtskompatibler Sidecar-Slot `world_overrides` (`schema_version = 1`, bei leerem Zustand weggelassen) für `world.skyname`, `light_environment` (`pitch`, `angles`, `_light`, `_ambient`), `env_sun`, `shadow_control`, `env_fog_controller` (`fogenable`, `spawnflags`, `fogcolor`, `fogcolor2`, `fogblend`, `fogdir`, `fogstart`, `fogend`, `fogmaxdensity`, `farz`), `sky_camera`-Fog-Sync und `env_tonemap_controller` + `logic_auto` `OnMapSpawn`-I/O (teilt geprüfte Kernlogik mit `source/vmf_skybox_patch.py` & `source/compiler/lighting.py`, inkl. sicherer Auto-Erzeugung an Interior-Point-Entity-Origins).
  - Live-Sonnenrichtung/-Farbe, Ambient, Nebel & asynchroner 3D-Skybox-Wechsel im 3D-Viewport (`apply_vmf_atmosphere_to_canvas` + `VmfSkyboxReloadSnapshot`); 1-Klick-Buttons **„Fix `farz` (≥ 49152 HU)“** und **„Sync `sky_camera` Fog (1:1)“** gemäß Hard Source Engine Rules (nie `/ 16`).
- [x] **2b · Pre-Compile-Limit-Auditor & 1-Klick-Prop-Optimizer (`core/scene/vmf_audit.py`, `source/vmf_scene/audit.py`, `ui/vmf_audit_dialog.py`, `ui/vmf_tools_presenter.py` < 1.000 Z.):**
  - Asynchroner Live-Budget-Check off-main-thread (`VmfSceneAuditSnapshot` via `VmfSceneIoWorker`): Brushes (`/ 8192`), Brush-Sides (`/ 65536`), Displacements (`/ 2048`), Power-4-Warnung, `prop_static`-Anzahl (`/ 4096`), Edict-/Dynamic-Entity-Schätzung (`/ 2048` inkl. 1.200-Free-Headroom-Regel), fehlende `.mdl`/`.vmt`-Assets über 3-Tier-Auflösung, `farz <= 0`-Falle, `sky_camera`-Fog-Mismatch (inkl. `/ 16`-Erkennung), gebannte Props & `rockcliff_cluster*` Skin 0 (inkl. 1-Klick-Skin-Fix).
  - **1-Klick-Prop-Optimizer:** Automatische 4-Tier-`fademindist`/`fademaxdist` anhand der `.mdl`-Bounding-Box (`ModelBoundsResolver`) sowie `disableselfshadowing 1` + `ignorenormals 1` für Foliage-Props als nicht-destruktive Overlay-Overrides in 1 atomaren Undo-Schritt.
- [x] **2c · `.lin`-Leak-Pointfile-Viewer im 3D-Viewport (`source/vmf_scene/leak_pointfile.py`, `ui/vmf_leak_overlay_3d.py` < 1.000 Z.):**
  - Parser für VBSP-`.lin`-Pointfiles inkl. VBSP-Log-Entity-Matching, Auto-Erkennung via `CompileResult.leak_pointfile_path` (auch bei VVIS-Abbruch nach VBSP-Leak) oder manuellem Laden off-main-thread (`VmfLeakLoadSnapshot`), zweistufigem X-Ray + Depth-Tested OpenGL-3.3-Renderer (rote 3D-Leck-Linie + Leak-Entity-/Void-Breach-Marker) und **„Jump to Leak Entity / Jump to Void Breach“**-Navigation (`ui/viewport_3d.py` auf `7.330` Z. gesenkt — 0 Zeilenwachstum).
- [x] **Tests & Ratschen:** `tests/test_vmf_atmosphere_audit_and_leaks.py` (Atmosphäre-Sidecar-Roundtrip, Hard-Rules `farz`/`sky_camera`, byte-identischer Export, Pre-Compile-Audit & 1-Undo-Prop-Fade-Optimizer, `.lin`-Parser, VBSP-Leak-Propagation, 3D-Linien-Mesh, Live-Canvas-Atmosphäre & Headless-GUI-End-to-End) sowie `VMF2_UI_VIEW_MODULES`/`VMF2_CORE_MODULES`/`VMF2_SOURCE_MODULES` in `tests/test_core_boundaries.py`.

#### `VMF 3` — VMF-Terrain-Tiefe: Auto-Re-Grounding, Pinsel-Parität, Zonen- & Routen-Editing *(ERLEDIGT — Quick Win #3)*
- [x] **3a · Automatisches Prop-/Entity-Re-Grounding beim VMF-Sculpten (`core/scene/vmf_reground.py`):**
  - Toggle **„Re-ground props & entities“** (Default aktiv, synchron zwischen `MapToolOptionsBar` in 2D/3D und `VmfInspectorPanel`): Nach jedem Displacement-Sculpt-Commit mit Z-Änderung werden alle Basis-, Override- und Added-Props/-Gameplay-Entities in der geänderten XY-AABB (unter exaktem Erhalt ihres ursprünglichen lokalen Z-Offsets; logische/Sky-/World-Controller-Entities und reine Alpha-Paints bleiben unberührt) atomar per Override im selben 1-Undo-Schritt auf die neue Oberfläche nachgezogen.
- [x] **3b · Volle Pinsel-Parität & `Paint Tex (K)` im VMF-Modus (`core/scene/vmf_displacements.py`, `ui/editor_session.py`, `ui/vmf_sculpt_tools_3d.py` < 1.000 Z., `ui/vmf_route_edit_2d.py` < 1.000 Z.):**
  - `EditorTool.TEXTURE_PAINT` (`K`) für VMF-Szenen **mit Displacements** freigeschaltet (direktes Blend-Alpha-Malen `Blend + (L2)` / `Blend − (L1)` / `Reset Alpha`, Alpha-only-Reset unter Erhalt gesculpteter Höhen + `Auto-Slope`-Button); für reine Brush-VMFs ohne Displacements weiterhin sauber deaktiviert.
  - `VmfDisplacementEngine` um **Grade Ramp** (`ramp` inkl. 2D/3D-Ribbon & Panzer-Steigungs-Badge), **Cliff** (`cliff`), **Roughen/Noise** (`roughen`, deterministisch), `alpha_reset`, `clear_alpha_deltas()` und wählbare `SculptFalloff`-Profile (`SOFT` / `LINEAR` / `SHARP`) erweitert — sämtliche Modi inkl. automatischem Naht-Stitching (`< 1e-4 HU`) in 2D & 3D (`ui/viewport_3d.py` auf `7.248` Z., `ui/map_editor.py` auf `7.035` Z. gesenkt).
- [x] **3c · Nachbearbeitung von Map-Zones (`Z`) & Overlay-Routen (`core/scene/vmf_zone_edit.py`, `ui/vmf_zone_inspector.py` < 1.000 Z., `ui/vmf_route_edit_2d.py` < 1.000 Z.):**
  - Bestehende `VmfBlockVolume`-Zonen in 2D & im eingebetteten `VmfZoneInspectorWidget` selektieren und direkt editieren: **Z-Min/Z-Max** (`±16288 HU` VBSP-geclampt), Polygon-Ecken per 2D-Drag verschieben / per `+`-Kanten-Handle oder Inspector einfügen (auto-promoviert Box zu 4-Ecken-Polygon) / per `Alt+Klick` oder Inspector löschen (`>= 3` Ecken geschützt), Zone-Typ, Team (`ALL`/`BE`/`NF`), `trigger_hurt`-Damage sowie optionales **`nav_tags`**-Eingabe-/Quick-Chip-Feld (`func_nav_avoid`/`func_nav_prefer`, plus kompaktes `nav_tags`-Eingabefeld in der Zones-Kontextleiste für Prozedural- & VMF-Erstellung).
  - Bestehende `VmfOverlayRoute`-Strecken selektieren, Wegpunkte verschieben/einfügen/löschen (`>= 2` geschützt), Breite, Pro-Route-`overlay_material` (`info_overlay`-VMT, abwärtskompatibler Sidecar & VMF-Export), Decal-/Alpha-Flags (inkl. `Repaint Alpha`) ändern oder einzeln löschen — alles atomar in 1 Undo-Schritt.
- [x] **Tests & Ratschen:** `tests/test_vmf_sculpt_reground_and_edit.py` (Auto-Re-Grounding inkl. Offset-Erhalt, Logik-Entity-Ausschluss, Alpha-No-Op & 1-Undo-Atomik; `TEXTURE_PAINT`-Gating mit/ohne Displacements; Ramp/Cliff/Roughen/Falloff/Alpha-Reset; Zonen-Z-/Vertex-/`nav_tags`-Edits + Export; Routen-Waypoint-/Material-/Flag-/Delete-Edits + Export; 2D/3D-GUI-End-to-End) sowie `VMF3_UI_VIEW_MODULES`/`VMF3_CORE_MODULES` in `tests/test_core_boundaries.py`.

#### `VMF 4` — Empires-Gameplay-Suite, Entity-I/O-Visualisierung & Balancing-Tools *(ERLEDIGT)*
- [x] **4a · Empires-Map-Setup & Direkt-Minimap-/Config-Export (`core/scene/vmf_empires_params.py`, `source/vmf_scene/minimap_bridge.py`, `ui/vmf_empires_panel.py` < 1.000 Z., `ui/vmf_empires_service.py` < 1.000 Z. Qt-frei):**
  - Formular-Editor für `emp_info_params` (BE/NF Tickets, Start-Ressourcen, AllowedTeams, Map-Theme, Auto-Research, Commander-Flag, Zeitlimit, Engineer-/Turret-Restriktionen) & `emp_info_map_overview` (quadratische Nord-oben-Welt-Bounds/Scale inkl. `Auto-Fit` aus der Szene, 1-Undo).
  - Asynchroner **1-Klick-Minimap- & Map-Config-Export** (`materials/vgui/maps/<map>.vtf/.vmt`, `materials/maps/<map>.vtf/.vmt`, `resource/maps/<map>.txt`, `cfg/maps/<map>.cfg` inkl. optionalem Empires-`game_dir`-Deploy) über `VmfSceneIoWorker` & `VmfMinimapConfigExportSnapshot` direkt aus der geladenen VMF-Szene (0 Main-Thread-I/O).
- [x] **4b · Vollständiger Empires-Entity- & Decal-Katalog (`source/vmf_scene/zone_catalog.py`, `core/scene/vmf_prefabs.py`, `source/vmf_scene/empires_export.py`):**
  - Vorlagen für **Capture Points** (`emp_cap_point` inkl. exportiertem `tools/toolstrigger`-Brush + `emp_cap_model` mit Neutral/NF/BE-Flaggen + automatisch verdrahteten `OnImpCap`/`OnNFCap`/`OnNeutral`-Outputs in 1 Undo-Schritt), sämtliche **21 Empires-Starter-/Basis-Gebäude** (`emp_building_*` mit verifizierter StudioMDL-Vorschau), BE/NF-Health-/Ammo-Crates, `emp_info_player_imp/nf`, `env_cubemap`, gekoppelte Resource-Node-Paare sowie einzelne **`info_overlay` / `infodecal`**-Decals (auf 3D-Oberflächennormale & getroffene Brush-/Displacement-`side_id`s projiziert) inkl. Kategorie-Filter im Inspector.
- [x] **4c · Entity-I/O (`Connections` / Outputs) Inspector & 2D/3D-Link-Overlay (`core/scene/vmf_io_graph.py`, `ui/vmf_io_editor.py` < 1.000 Z., `ui/vmf_io_overlay_3d.py` < 1.000 Z., `ui/vmf_io_overlay_2d.py` < 1.000 Z., `ui/vmf_empires_presenter.py` < 1.000 Z.):**
  - Basis-VMF-Outputs in `source/vmf_scene/loader.py` extrahiert (`loader.py` gleichzeitig auf `1.374` Z. gesenkt), abwärtskompatibler Sidecar-Slot `entity_io_overrides` (bei leerem Zustand weggelassen) zum nicht-destruktiven Ergänzen/Ersetzen/Entfernen/Wiederherstellen inkl. deterministischem VMF-Export; gestrichelte 2D/3D-I/O-Verbindungspfeile (`Selected` / `All Scene` / `Broken Only` / `Off`) sowie Live-Warnungen & rote Marker bei **gebrochenen `targetname`-Referenzen** nach Delete/Rename.
- [x] **4d · Spawn-, Balancing- & Symmetrie-Audit für VMFs (`core/scene/vmf_balance_audit.py`):**
  - 3D-BVH-Prüfung (`query_aabb_obstructions` + Enclosed-Solid-Raycast + Prop-/Spawn-Overlap-Check) auf steckengebliebene/schwebende `emp_info_player_imp/nf`-Spawns + 1-Klick-**Auto-Unstick** (1 Undo), 32v32-Team-Spawn-Zähler, BE-vs.-NF-Ressourcen-/Flaggen-Distanz- & Asymmetrie-Audit sowie optionales **Spiegel-Platzieren** (`Mirror X`, `Mirror Y`, `180° Point`, `Custom Axis Angle`, `Auto-Detect Axis`, `Swap BE ↔ NF`, `Mirror Selected`, 2D/3D-Achsen-Overlay) in 1 Undo-Schritt.
- [x] **Tests & Ratschen:** `tests/test_vmf_empires_gameplay_and_io.py` (`emp_info_params`/`emp_info_map_overview` + Async-Minimap/VTF-7.2/Config-Export, Capture-Point-Templates + Trigger-Solid-Export, Projected Decals, Entity-I/O-Overrides/Broken-Targets/3D-Mesh, 3D-BVH-Spawn-Stuck/Auto-Unstick/Balance-Audit, Mirror-Symmetrie & Offscreen-Qt-GUI-End-to-End) sowie `VMF4_UI_VIEW_MODULES`/`VMF4_CORE_MODULES`/`VMF4_SOURCE_MODULES` + Qt-freier `ui.vmf_empires_service` in `tests/test_core_boundaries.py`.

#### `VMF 5` — Material-Swap, Displacement-Lightmap-Tuning, VIS-Helper & Auto-Cubemaps
- [ ] **5a · Globales & Face-basiertes Material Suchen & Ersetzen (`core/scene/vmf_materials.py`, `source/vmf_scene/material_export.py`, `ui/vmf_material_swap_dialog.py` < 1.000 Z.):**
  - Inventar aller in der VMF referenzierten Brush-/Displacement-Materialien inkl. Trefferzahl & `MISSING`-Status (`MaterialCatalog`).
  - Nicht-destruktives **Material Suchen & Ersetzen** (map-weit oder per 3D-Klick/Pipette auf einzelne `side_id`s) über `face_material_overrides` im Sidecar mit Live-Vorschau im 2D/3D-Viewport.
- [ ] **5b · Batch-`lightmapscale`-Optimierung für VMF-Displacements (`core/scene/vmf_lightmap_opt.py`):**
  - Adaptive `lightmapscale`-Heuristik (`16`/`32`/`64` inkl. VBSP-126-Luxel-Schutz aus v2.2.0) als nicht-destruktive `side_id`-Overrides auf bestehende VMF-Displacements anwendbar.
- [ ] **5c · VIS-Helper-Volumes & Auto-`env_cubemap`-Planner für VMFs (`source/vmf_scene/vis_helpers_export.py`):**
  - Zusätzliche Overlay-Volumes für **`func_viscluster`** (z. B. oberer Luftraum), vergrabene **`toolsnodraw`-VIS-Blocker** und horizontale **`toolshint`-Ebenen** (eigener Visgroup `mapire_vis_helpers`) plus **Auto-`env_cubemap`-Platzierung** über `source/cubemaps.py` auf Basis von VMF-BVH/Heightfield.
- [ ] **Tests:** `tests/test_vmf_material_swap_and_vis.py` (Face-Material-Override-Export, `MISSING`-Erkennung, Lightmap-Scale-Clamping, `func_viscluster`/`toolshint`/Cubemap-Merge).

#### `VMF 6` — Basis-Visgroups, Structures/`func_instance`, BSPSource-Sanitizer & Hammer++-Rebase
- [ ] **6a · Basis-VMF-Visgroups im 2D/3D-Viewport schalten (`source/vmf_scene/visgroups.py`, `ui/vmf_visgroups_widget.py` < 1.000 Z.):**
  - Vorhandene Hammer-Visgroups der Basis-VMF (Solids & Entities, hierarchisch) beim Laden auslesen und im Inspector zum **Ein-/Ausblenden & Isolieren** anbieten (z. B. Dächer verstecken, nur Clips/Details zeigen); Original-Visgroups bleiben beim Export unverändert.
- [ ] **6b · Structures (`U`), `func_detail`-Deckung & `func_instance`-Support (`core/scene/vmf_structures.py`, `source/vmf_scene/instance_export.py`):**
  - Reservierte Sidecar-Slots `brush_group_ops` und `prefab_instances` in `core/scene/overlay.py` aktivieren: Mapires **Structures (`U`)** (Rampen, Brücken, Mauern, Bunker als `func_detail`) sowie `func_instance`-Referenzen (`file`, `angles`, `replace01..`-Fixups, verzahnt mit Track `8b`) direkt im VMF-Modus platzieren, drehen, bewegen und exportieren.
- [ ] **6c · 1-Klick BSPSource-Decompile-Sanitizer (`core/scene/vmf_sanitizer.py`, `source/vmf_scene/sanitizer_export.py`, `ui/vmf_sanitizer_dialog.py` < 1.000 Z.):**
  - Konfigurierbare, nicht-destruktive Bereinigungsregeln (Dry-Run-Vorschau, im Sidecar gespeichert, erst beim Export angewandt): Power-4-Displacements optional auf sicheres Power-3 heruntersamplen, gebannte Props & `rockcliff_cluster*` Skin 0 ersetzen/patchen, schwebende/vergrabene Props snappen und `< 1 HU` Micro-Brushes / degenerierte Faces optional herausfiltern.
- [ ] **6d · Smart Re-Match bei Hammer++-Rebase (`core/scene/vmf_rebase.py`, `ui/vmf_rebase_dialog.py` < 1.000 Z.):**
  - Bei `VMF_SHA256_MISMATCH` + verwaisten Hammer-IDs automatische Zuordnungsvorschläge via `classname` + nächster `origin` (konfigurierbarer Suchradius, z. B. `≤ 32 HU`) + `model`-Abgleich mit interaktivem Bestätigen / Verwerfen / Hash-Aktualisieren.
- [ ] **Tests:** `tests/test_vmf_visgroups_sanitizer_and_rebase.py` (Visgroup-Filter, `func_detail`/`func_instance`-Export, Power-4→Power-3-Downsample, Banned-Prop-Fix, Smart-Rebase-Matching).

---

### Zones-Follow-ups (`map_zones`, Prozedural & VMF)

- [ ] **`Fix Sym` für `map_zones`:** Symmetrie-Messung und Ein-Klick-Reparatur (`core/symmetry/repair.py`, `core/symmetry/quad.py`) auf `ProjectState.map_zones` ausweiten (inkl. Paarung, Spiegelung und automatischem `BE ↔ NF`-Team-Swap für team-gebundene Zonen).
- [ ] **Optionale Bot-Zone-`tags`-Nachbearbeitung im Prozedural-Modus (`ui/selection_context_bar.py`):** Erstellungs-Feld in `ui/tool_options_bar.py` sowie VMF-Nachbearbeitung inkl. Quick-Chips in `ui/vmf_zone_inspector.py` sind in `VMF 3c` erledigt; offen bleibt optional das Nachbearbeitungs-Feld für bereits gezeichnete prozedurale `map_zones` in `ui/selection_context_bar.py`.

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

## 5. Referenz — Architektur-Grenzen & erledigte Alternativen

1. **Freies CSG-/World-Brush-Editing (Hammer/TrenchBroom-Ersatz):** Bestehende World-Brushes im VMF-Overlay-Modus bleiben bewusst *read-only*, damit Visleaves, Areaportals und Hint-Brushes komplexer Hammer-Maps nie beschädigt werden; dafür bleibt Hammer++ das richtige Werkzeug. *(Offene Alternativen → AP 8, Tracks `8a` & `8b`.)*
2. **Gestapelte Multi-Face-Displacement-Brushes:** Mapires Kern (`HeightField`, Walkability, Rush-Timing, Playtest, `Preview = Export`) nutzt ein einwertiges Höhenfeld `z = f(x, y)`, und VBSP näht Displacements nur an 1:1-Kanten lückenlos. Umgesetzte Alternative: dediziertes Klippen-Werkzeug (`SculptKind.CLIFF`) mit optionalen `rockcliff_cluster*`-Props. *(Offene Alternative → AP 8, Track `8a`.)*
3. **Power-4-Displacements auf dem spielbaren Haupt-Terrain:** Power-4-Displacements verursachen in Empires 2.39.4 `vphysics`/`qhull`-Abstürze und schalten in VBSP global `LUMP_PHYSDISP` ab. Umgesetzte Alternative: konfigurierbare Power `2`/`3`, Tilegröße und kompakte Basis-Brushes (`1–16 HU`, `tools/toolsnodraw`) inkl. kollisionsfreiem 3D-Skybox-Naht-Ring. *(Offene Alternative → AP 8, Track `8d`.)*
4. **Vollständiger visueller Node-Graph-Editor für Heightmaps:** Liegt außerhalb des Editor-Scopes. Umgesetzte Alternative: Custom-Heightmaps direkt als Basis-/Blend-Layer (`heightmap_blend`) in allen 5 Archetypen. *(Offene Alternative → AP 8, Track `8c`.)*
