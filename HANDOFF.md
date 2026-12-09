# Handoff — Mapire (V2)

**Stand:** 2026-12-09 · **Version:** `2.2.0` · **Branch:** `main`

---

## Aktueller Projektstand

Die aktive V2-Architektur (`core/`, `source/`, `ui/`, `tools/`), das komplette **7-Etappen-Architektur-Audit (Etappen 1–7c)**, sämtliche **Studio-UX-, 3D-, Base-, Build-Check- & Minimap-Pakete (AP 1–5, AP 7 Baseline, AP 9–15)**, die **13 Empires- & Bot-Zonen**, das **High-End-VIS-/Render-/Telemetrie-Paket** sowie der vereinte **6-Kategorien-`Prop Models…`-3D-Dialog (`Cliff Rocks Only`)** für **Release `2.2.0`** sind **vollständig abgeschlossen** und auf **Windows & Linux** abgesichert:

- **Umgesetzte Feature-Meilensteine (in `v2.2.0` enthalten):**
  - **High-End-VVIS-, Render- & Telemetrie-Paket (`2.2.0`):** Default-on vergrabene `toolsnodraw`-AABB-Bergkerne (4×4-Sub-Tiles, 24-HU-Clearance, 32-HU-Z-Tiers, 2D-Rechteck-Merging, kartengrößen-skaliertes Budget bis 224 Solids, Coastal-Floor-Sealing), horizontale `toolshint`-Trennebene (128-HU-Snap) & Upper-Sky-`func_viscluster`; dedizierte `$forcecheap 1`-3D-Skybox-Wasser-VMTs (`water_skybox_*`), 4-Stufen-Empires-Prop-Fading & `solid 0`-Vista-Hygiene, adaptives Displacement-`lightmapscale` (`16`/`32`/`64` inkl. VBSP-126-Luxel-Schutz für breite diagonale Steilhänge), `_nodetail`-Außenrand-Zwillings-VMTs (vollständig im `.bsp`-Pakfile), `source/compiler/telemetry.py` (VVIS-PVS-% + Empires-Edict-Budget `/ 2048` im Artifacts-Panel) sowie 3D-`Overlays → VIS Blockers` (`ui/vis_blocker_overlay_3d.py`, `Preview = Export`). End-to-End verifiziert per realem Wine-`vbsp.exe` + vollem `vvis.exe` (ohne `-fast`) u. a. auf `emp_wanderfault_a1.json` (26k×26k HU: PVS von 99,7 % auf 40,5 %, 0 Durchstiche, 52/2048 Edicts).
  - **Vereinter 6-Kategorien-`Prop Models…`-3D-Dialog & Stabilitäts-Fixes (`2.2.0`):** Live-3D-Vorschau, unveränderliche Model-IDs, `Cliff Rocks Only` / `Boulders Only` / `All Default Rocks`-Presets (Heightfield, Routen & `manual_props` 100 % unverändert), räumliche SplitMix64-Baumstabilität, 2048-px-Minimap-Koordinaten, `Fix Sym`-Freeze-Fix, gedämpfte 3D-Kamera auf großen Maps sowie Windows/Ubuntu-CI-Fixes.
  - 5 Landschafts-Archetypen (`Canyon`, `Coast`, `Islands`, `Highlands`, `Mesa`), Custom-Heightmaps, 3D-Skybox-Ringe, reflektierendes Source-Wasser, synthetische 1280-HU-Texturen und `Preview = Export`-Parität.
  - **8-Gruppen-Werkzeugleiste (`TOOLS`)** mit unabhängig aufklappbaren Inline-Sub-Modi, Icon-Rail-Flyout und erhaltenen 16 Direkt-Shortcuts; einheitliche `28 px`-Top-Leiste in 2D, 3D & Minimap (`ui/viewport_header_style.py`), `Elevation Scale` in `Overlays ▾` + klickbare Reset-Pille, entschlackter `Textures`-Tab (`Road tracks` in der Routen-Kontextleiste), vereinte untere Studio-Kontextleiste (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`).
  - **2D- & Minimap-Navigation:** `1×–16×`-Zoom + Soft-Pan-Bounds & Mittelklick-Doppelklick-Reset in 2D; gepinntes/abdockbares 5-Modi-Minimap-Panel (`Ctrl+M`) mit `1×–8×`-Zoom, Drag-Pan, scharfen Vektor-Overlays und Detached-Parität.
  - **Terrain-adaptive Basen, Doppelring-Handles & Starter-Gebäude/CV:** `auto`-Base-Höhe mit NF/BE-Mittelung, `RemoveBase` in 2D/3D, konzentrische Pad-/Auslauf-Ringe mit 2D/3D-Drag-Handles (`ui/pad_gizmo_3d.py`), einzeln editierbare Starter-Gebäude inkl. Command Vehicle (`Full` / `CV only` / `Empty`, `BaseStarterOptionsWidget`, CV-loser Export + Asymmetrie-Warnung).
  - **3D-Sculpt-Parität, Live-StudioMDL-Ghosts & Taktik-Overlays:** `SculptController3D` + entprellter `PostSculptRefreshWorker`, manuelles Prop-Re-Grounding, Live-3D-StudioMDL-Prop-Ghosts (`ui/ghost_gizmo_3d.py`, 0 Disk-I/O in `mouseMoveEvent`), konsolidierte Empires-2.39-Bauplatzregeln (`core/empires_build_rules.py`, `Build Check` `H`), `Artillery Range Finder` (`Y`), 3D-Playtest Walk/Drive (`F5`/`Shift+F5`, alle 14 BE/NF-Fahrzeuge).
  - **13 Empires- & Bot-Zonen (`Z`, Prozedural & VMF-Overlay):** 3 World Clips (`toolsclip`, `toolsplayerclip`, `toolsblockbullets`), 7 Empires-Brush-Entities (`emp_comm_restrict`, `emp_eng_restrict`, `emp_mine_restrict`, `emp_infantry_restrict`, `trigger_hurt`, `emp_vehicle_repair_brush`, `emp_vehicle_spawn_brush`) und 3 Bot-Nav-Zonen (`func_nav_avoid`, `func_nav_prefer`, `func_nav_blocker`), Box & konkave Polygone (CW/CCW-sicher), `Roof → Sky` / `Full Height`, VBSP-Safe-Bounds-Clamping (`±16288 HU`) sowie dynamische VMF-Hinweise & aktualisierte `F1`-Hilfe.
  - **Nicht-destruktiver VMF-Overlay-Editor & Cross-Platform-Compiler:** `source/vmf_scene/` + `core/scene/` + `VmfSceneIoService` mit `.mapire.json`-Sidecar, BVH-Analyse, Displacement-Sculpting, Procedural Zones, Zones und `*_mapire.vmf`-Export; `source.compiler` (GUI & CLI `./terrain.sh --compile` / `.\terrain.ps1 -Compile`), Cancel-Compile, BSP-Pakfile, Offline-Fallback-Cubemaps + `buildcubemaps`, Steam `-applaunch 17740`-Launch.
  - **Windows- & Packaging-Härtung (`2.1.0`):** UTF-8-Pflicht & binäres `mkstemp` (kein Windows-CRT-CRLF-Bruch in `source/export.py`), `core.atomic_io` (`WinError 32`-Retry) über alle verbleibenden Cache-/Export-Schreiber, Backslash-Normalisierung in `gameinfo.txt` `SearchPaths`, vereinheitlichter Windows-`steam.exe`-Lookup, Frozen-`_MEIPASS`-Auflösung für `source/qa_scenarios.py` sowie synchronisierte Versions- & Packaging-Prüfung in `tools/release_smoke.py`.
- **Architektur- & Qualitäts-Ratschen (`v2.2.0`):** `ui/main_window.py` `1.415` Z. (`< 1.500`), `ui/viewport_3d.py` `7.348` Z. (Ratsche `<= 7.350`), `0` Schichtverstöße, `0` Import-Zyklen, `0` Main-Thread-Disk-I/O in UI-Widgets; verifiziert über volle `pytest -n 4`-Suite, `python -m tools.release_smoke`, `python -m ui --smoke-check` (`Mapire 2.2.0`) und `./terrain.sh --doctor`.

---

## Abgeschlossene Architektur-Stabilisierung (Etappen 1–7c — ERLEDIGT)

> **Wichtig für künftige Agenten:** Alle Etappen **1 bis 7c** aus [`AUDIT_REPORT.md`](AUDIT_REPORT.md) sowie **AP 9–15** sind **vollständig umgesetzt und verifiziert** — keinen bereits erledigten Umbau erneut starten! Alle Schichtgrenzen und Zeilen-Ratschen werden dauerhaft durch `tests/test_core_boundaries.py` geschützt.

| Etappe | Commit | Zusammenfassung |
| :--- | :--- | :--- |
| **Etappe 1** | `be4c880` | Doku, Agent-Leitplanken (`AGENTS.md`, `HANDOFF.md`, `TODO.md`, `wiki/`) & tote V1-Root-JSONs bereinigt |
| **Etappe 2** | `9763248` | 4-Schichten-AST-Grenzwächter, Offline-Invarianten-Gate & `Python 3.11+`/`srctools`-Doctor-Vertrag |
| **Etappe 3** | `1b0bba5` | Verifizierten 0-Caller-Code, `ui/lane_geometry.py`-Shim & `tools/research/` bereinigt |
| **Etappe 4** | `52d0e93` | `tools/`-Schichtentkopplung (`core/release_info.py`, `source/deployment/`) mit 0 Allowlist-Ausnahmen |
| **Etappe 5** | `97dfddb` | Windows-sicheres `atomic_write_*`, `srctools`-Adapter, `History`-Limit, sichtbare Preview-Diagnose & Lighting-Parität |
| **Etappe 6a** | `b5acd5f` | Ein-Stack-`ProjectHistory` + `DerivedViewCache` (Schatten-Draft-Stack in `ProjectController` eliminiert) |
| **Etappe 6b** | `b10d5fb` | Headless `EditorSession`, `WorkspaceCoordinator`, `ExportAndCompileService` & `VmfSceneIoService` |
| **Etappe 6c** | `841c79c` | Dünne `MainWindow`-View-Shell (`< 1.500` Z., 0 `source.*`/`tools`-Imports, 0 Neben-Caches) & AST-Ratschen |
| **Etappe 7a** | `84a5ef2` | Asynchrone Main-Thread-I/O-Entlastung über abbrechbare `QThread`-Worker (`vmf_io`, `export_io`, `rush_timing`, `vpk_asset`) |
| **Etappe 7b** | `8eab4d6` | Cross-Platform CLI-Compile-Migration auf `source.compiler` (`./terrain.sh --compile`, `terrain.ps1 -Compile`, `compile_delta`) |
| **Etappe 7c** | `e772ef0` | Legacy-`vmf_import`-Stack abgelöst, Raw-VMF-Parser nach `source/vmf/raw_parser.py` migriert, `tools/release_smoke.py` auf Non-Destructive-VMF-Overlay & Hard-Source-Regeln gehoben |

---

## Offenes Post-2.2.0-Backlog

Alle Details, Architektur-Leitplanken und Abnahmekriterien stehen in [`TODO.md`](TODO.md):

1. **VMF-Overlay-Editor — Ausbauplan für Mapper (`VMF 0`–`VMF 6`):**
   - **`VMF 0` (ERLEDIGT — Commit `8b9d3e9`):** Alt-Direktimporte in `ui/vmf_inspector_panel.py` über `core.scene.PlaceableCatalogEntry` & `VmfSceneIoService.placeable_catalog()` entkoppelt (`0 source.*`-Ratsche aktiv) und VMF-Overlay-Orchestrierung in den Qt-freien Headless-Service `ui/vmf_editing_service.py` ausgelagert (`ui/workspace_coordinator.py` auf `883 / 900` Z. gesenkt).
   - **`VMF 1` (ERLEDIGT — Commit `fb1a757`):** FGD-Metadaten-Vertrag (`core/scene/entity_catalog.py`, fehlertoleranter `empires.fgd`+`base.fgd`-Parser mit `@BaseClass`-Vererbung, Choices, Defaults & Spawnflags, 0 Main-Thread-I/O) + `VmfFgdKvEditor` (komplette KV-Tabelle Base vs. Override inkl. Einzel-KV-Reset, Pitch/Yaw/Roll, Spawnflags-Checkboxen), durchsuchbarer Entity-Outliner inkl. unsichtbarer/logischer Entities & Overlay-Diff/Papierkorb (`core/scene/vmf_query.py`, `ui/vmf_outliner_panel.py`) sowie Multi-Select (Outliner, 2D Shift/Box-Select via `ui/vmf_selection_2d.py`, 3D Shift-Klick, Same Model/Class) + atomare 1-Undo-Batch-Operationen (`core/scene/vmf_batch_ops.py`, `ui/vmf_batch_edit_bar.py`: `Ctrl+D` Duplizieren, Model-Swap, Batch-KV, Random-Yaw, Snap-to-Ground, Align-to-Surface-Normal).
   - **`VMF 2` (ERLEDIGT — Quick Win #2):** Nicht-destruktiver `world_overrides`-Sidecar-Slot (`core/scene/vmf_atmosphere.py`, `source/vmf_scene/atmosphere_export.py`, `ui/vmf_atmosphere_panel.py`) mit Live-3D-Sonne/Nebel/Skybox-Wechsel & 1-Klick-Buttons **„Fix `farz` (≥ 49152 HU)“** / **„Sync `sky_camera` Fog (1:1)“**; asynchroner Pre-Compile-Limit-Auditor & 1-Klick-Prop-Optimizer (`core/scene/vmf_audit.py`, `source/vmf_scene/audit.py`, `ui/vmf_audit_dialog.py`, `ui/vmf_tools_presenter.py`: Brushes/Sides/Displacements/Power-4/`prop_static`/Edicts `/ 2048`, fehlende `.mdl`/`.vmt`, `farz <= 0`, `sky_camera`-`/ 16`-Falle, gebannte Props & `rockcliff_cluster*` Skin 0 + 1-Undo-Fade-/Foliage-Optimizer); sowie 3D-`.lin`-Leak-Pointfile-Viewer (`source/vmf_scene/leak_pointfile.py`, `ui/vmf_leak_overlay_3d.py`, Auto-Erkennung via `CompileResult.leak_pointfile_path` + Jump-to-Entity/Void-Breach bei `0` Zeilenwachstum in `ui/viewport_3d.py`).
   - **Nächster Quick Win (`VMF 3`):** VMF-Sculpt Auto-Re-Grounding (`core/scene/vmf_reground.py`) + `Paint Tex (K)`/Ramp/Cliff-Parität + Zonen-/Routen-Nachbearbeitung inkl. `nav_tags`.
   - **Vertiefung (`VMF 4`–`VMF 6`):** Empires-Map-Setup/Minimap-Export, Capture-Point-/Gebäude-Katalog, Entity-I/O-Visualisierung & Spawn-/Balancing-Audit (`VMF 4`), Material-Swap, Displacement-`lightmapscale`-Tuning & VIS-Helper/Auto-Cubemaps (`VMF 5`), Basis-VMF-Visgroups, Structures/`func_instance`, BSPSource-Decompile-Sanitizer & Hammer++-Smart-Rebase (`VMF 6`).
2. **Zones-Follow-ups (kleine, gezielte UX-/Symmetrie-Ergänzungen):**
   - **`Fix Sym` für `map_zones`:** `core/symmetry/repair.py` & `core/symmetry/quad.py` um symmetrische Paarung, Spiegelung und `BE ↔ NF`-Team-Swap für bestehende `ProjectState.map_zones` erweitern (Live-Symmetrie beim Zeichnen ist bereits aktiv).
   - **Optionale Bot-Zone-`tags`-UI:** Kompaktes Eingabe-/Chip-Feld für das optionale `tags`-Keyvalue von `func_nav_avoid` / `func_nav_prefer` in der Zones-Kontextleiste (Core-Feld `nav_tags`, Sidecar-Persistenz und VMF-Export sind bereits vollständig implementiert).
3. **Mapire ↔ Blender Bridge + Blender MCP:**
   - Cross-Platform-Pipeline (`.blend` → `.smd`/`.vtf`/`.vmt`/`.qc` → `studiomdl.exe` → `.mdl`) ohne externe Tools wie Crowbar/VTFEdit über `source/blender_bridge.py`, dünne CLI (`tools/compile_blender_prefab.py`) und Prefab-Dialog (`ui/blender_prefabs_dialog.py`).
4. **AP 6 — `Coast House`-Prefab / Hütten-Set:**
   - Platzierbares Gebäude-Prefab (vorzugsweise als erstes echtes Blender-`.mdl`-Prefab und/oder parametrisches `func_detail`-Hütten-Set) inkl. Kollision, 3D-Vorschau, Minimap, VMF-Export und DX9-HDR-Prüfung.
5. **AP 7 (Abschluss-QA) & AP 8 (`8a`–`8d`):**
   - Bot-Match / `check_nav` nach Blender-Prefabs & AP 6 sowie einzeln ziehbare Erweiterungs-Tracks `8a` (weitere `func_detail`-Prefabs & Cliff-Blöcke), `8b` (`func_instance`-Sub-VMF-Workflow), `8c` (Multi-Heightmap-Layer-Stack) und `8d` (Research-Spike Deko-Displacements ohne Physik-Kollision).

> **Workflow-Hinweis:** Bei Architekturfragen, Modul-Orientierung und vor Mehrfach-Datei-Edits/Refactorings sinnvoll `graphify` (`GRAPH_REPORT.md`, `query`/`explain`/`outline` sowie `def`/`callers`/`callees`/`importers`/`affected`/`tests`) nutzen (für reine Literal-/Keyvalue-Suchen direkt `rg`); nach Code-Änderungen `graphify update .`, nach wesentlichen Doku-Änderungen `/graphify . --update` ausführen. Alle Ratschen in `tests/test_core_boundaries.py` (`ui/main_window.py < 1.500` [aktuell `1.429`], `ui/viewport_3d.py <= 7.350` [aktuell `7.330`], `ui/workspace_coordinator.py < 900` [aktuell `883`], `ui/vmf_editing_service.py < 1.000` [aktuell `807`], alle `VMF 1`/`VMF 2`-Module `< 1.000`, Headless-UI Qt-frei, `0` `source.*`-Imports in UI-Views inkl. `ui/vmf_inspector_panel.py` & `VMF 1`/`VMF 2`-Widgets) bleiben verbindlich.
