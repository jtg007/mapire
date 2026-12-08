# Handoff — Mapire (V2)

**Stand:** 2026-12-08 · **Branch:** `main`

---

## Aktueller Projektstand

Die aktive V2-Architektur (`core/`, `source/`, `ui/`, `tools/`) sowie das komplette **7-Etappen-Architektur-Audit (Etappen 1–7c)** sind **vollständig abgeschlossen** und auf **Windows & Linux** abgesichert:

- **Umgesetzte Feature-Meilensteine (abgeschlossen & in Empires DX9 HDR geprüft):**
  - 5 Landschafts-Archetypen (`Canyon`, `Coast`, `Islands`, `Highlands`, `Mesa`), Custom-Heightmaps, 3D-Skybox-Ringe, reflektierendes Source-Wasser, synthetische 1280-HU-Texturen und `Preview = Export`-Parität.
  - Einheitliche untere Studio-Kontextleiste (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`), gepinntes/abdockbares Minimap-Panel (`Ctrl+M`), Symmetrie-Persistenz (`180°`, `X`, `Y`, `4-Way`) + idempotentes `Fix Sym`.
  - Pro-Route-/Junction-Feintuning, Kategorie-Prop-Picker (5 Kategorien), `rock_amount` bis `4.0×`, Structure Prefabs (`U`), Texture Paint (`K`), Building Visualizer (`H`), Artillery Range Finder (`Y`) sowie 3D-Playtest Walk/Drive (`F5`/`Shift+F5`, alle 14 BE/NF-Empires-Fahrzeuge).
  - Einziger, autoritativer nicht-destruktiver VMF-Overlay-Editor (`source/vmf_scene/` + `core/scene/` + `VmfSceneIoService`) mit `.mapire.json`-Sidecar, BVH-Analyse, Displacement-Sculpting, Procedural Zones, Block Zones und `*_mapire.vmf`-Export (Legacy-`vmf_import`-Stack in Etappe 7c vollständig abgelöst).
  - Cross-Platform VBSP/VVIS/VRAD-Pipeline (`source.compiler`, GUI & CLI `./terrain.sh --compile` / `python -m source.compiler`, `CompileProfile.FAST_DRAFT` mit `vrad_fast=False` & HDR `-both`, `FINAL_HDR`, Cancel-Compile, BSP-Pakfile, Offline-Fallback-Cubemaps + optionales `buildcubemaps`, Steam `-applaunch 17740`-Launch).
- **Verifizierte Abschluss-Baseline (nach AP 11 komplett):** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 4 -q` (**1.691 passed, 12 skipped, 0 failed**), `.venv/bin/python -m tools.release_smoke` **PASS (< 2 s)**, `python -m ui --smoke-check` **PASS**, `./terrain.sh --doctor` **Healthy**, `ui/viewport_3d.py` auf `7.362` Z. reduziert (fallende Ratsche `<= 7.367`; fokussierte 3D-Teilmodule `ui/pad_gizmo_3d.py` `735` Z., `ui/ghost_gizmo_3d.py` `970` Z. & `ui/vpk_asset_worker.py` `578` Z.), `0` Schichtverstöße, `0` Import-Zyklen.

---

## Abgeschlossene Architektur-Stabilisierung (Etappen 1–7c — ERLEDIGT)

> **Wichtig für künftige Agenten:** Alle Etappen **1 bis 7c** aus [`AUDIT_REPORT.md`](AUDIT_REPORT.md) sind **vollständig umgesetzt und verifiziert** — keinen bereits erledigten Audit-Umbau erneut starten! Alle Schichtgrenzen und Zeilen-Ratschen werden dauerhaft durch `tests/test_core_boundaries.py` geschützt.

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
| **Etappe 7c** | *Abschluss-Commit* | Legacy-`vmf_import`-Stack (`source/vmf_import/`, `core/imported_map/`, `ImportedMapGeometryPanel`) abgelöst, Raw-VMF-Parser nach `source/vmf/raw_parser.py` migriert, `tools/release_smoke.py` auf Non-Destructive-VMF-Overlay & Hard-Source-Regeln gehoben |

---

## Nächster Schwerpunkt: Offenes Feature-Backlog

Nach Abschluss der Architektur-Stabilisierung steht als nächster Haupttrack das priorisierte **Editor-UX-, 3D-Qualitäts- & Empires-Regeltreue-Backlog (AP 9–14)** aus [`TODO.md`](TODO.md) bereit:

**Empfohlene Umsetzungs-Reihenfolge:**
~~`AP 9`~~ *(erledigt)* → ~~`AP 10 (10a+10c → 10b → 10d)`~~ *(erledigt)* → ~~`AP 11`~~ *(erledigt)* → **`AP 12`** → `AP 13` → `AP 14`

> **Verbindliche Architektur-Leitplanke für AP 13 (Gott-Klassen-Bremse für `ui/viewport_3d.py`):**
> `ui/viewport_3d.py` (aktuell `7.362` Zeilen, Ratsche `<= 7.367` in `tests/test_core_boundaries.py`) darf **netto NICHT wachsen** (**Zeilen-Ratsche nach unten** in `tests/test_core_boundaries.py` mit jedem AP weiter absenken). Neue 3D-Logik (Header-/Overlay-Logik in AP 13) **muss** in fokussierte `ui/`-Teilmodule (`< 1.000` Zeilen) ausgelagert werden. Alle bestehenden Etappe-1–7c-Grenzen (`tests/test_core_boundaries.py`, 0 `source.*`-Imports in UI-Views, 0 Main-Thread-Disk-I/O, Struktur- vs. Verhaltensänderungen in getrennten Commits) gelten unverändert.
>
> **Workflow-Hinweis (`graphify` sinnvoll nutzen, wenn erforderlich):** Bei vorhandenem `graphify-out/graph.json` vor größeren Eingriffen oder Modul-Extraktionen (insb. rund um `ui/viewport_3d.py`, `core/props.py`, `core/empires_build_rules.py` und schichtübergreifende AP-Schnitte) gezielt `graphify` (`callers`, `callees`, `importers`, `affected`, `tests`, `outline`, `query`) sowie `graphify-out/GRAPH_REPORT.md` für Blast-Radius- und Abhängigkeits-Checks nutzen — für gezielte String-/Keyvalue-/Config-Suchen bleibt `rg` das direkte Mittel. Nach Abschluss von Code-Änderungen den Graph mit `graphify update .` (nach Doku-Änderungen mit `/graphify . --update`) aktuell halten.

### Priorisierte Arbeitspakete & Etappen-Schnitte (AP 9–14)

1. ~~**AP 9 — 3D-Sculpt (Vorschau-Parität, Prop-Schutz & Performance)**~~ *(ERLEDIGT — `0da290a`, `11a1837`, `7571b63`; `ui/sculpt_controller_3d.py` + `ui/post_sculpt_worker.py` + `ui/viewport_3d.py` auf 7.449 Z. abgesenkt)*
2. ~~**AP 10 — Basen, Pads & Starter-Gebäude (3 getrennte Git-Checkpoints)**~~ *(ERLEDIGT — `df48463`, `1f8123b`, `978e728`; `ui/pad_gizmo_3d.py` + `ui/ghost_gizmo_3d.py` + `ui/viewport_3d.py` auf 7.373 Z. abgesenkt)*:
   - ~~**Checkpoint 1 (`10a + 10c`):**~~ *(ERLEDIGT — Commit `df48463`)* Terrain-adaptive `auto`-Base-Höhe mit NF/BE-Symmetrie-Mittelung, optionalem manuellem Offset & weicheren Hängen über alle 5 Archetypen + Undo/Redo-fähiges `RemoveBase` in 2D & 3D.
   - ~~**Checkpoint 2 (`10b`):**~~ *(ERLEDIGT — Commit `1f8123b`)* Zwei konzentrische Ringe in 2D & 3D (innen durchgezogen = 100 % flaches Bau-Pad; außen gestrichelt = realer harmonischer Glättungs-Auslauf `reach_scale` aus `core/terrain/geology.py`) für Bases, Build Plots, Resources und Junctions + interaktive 2D/3D-Drag-Handles (`ui/pad_gizmo_3d.py`, 735 Z.) & Per-Objekt-Radius-`ScrubSlider` (Live-Preview beim Ziehen, atomarer Commit erst bei Mouse-Release).
   - ~~**Checkpoint 3 (`10d`):**~~ *(ERLEDIGT — Commit `978e728`)* Starter-Gebäude inkl. Command Vehicle (`emp_*_commander`) als einzeln selektierbare, bewegbare, drehbare und löschbare `StarterBuildingOverride`-Einträge (überleben Terrain-Regenerationen, respektieren aktive Symmetrie, CV-loser Team-Export + 1-Team-CV-Asymmetrie-Warnung, bewegte/gelöschte Barracks & Refinery inkl. `emp_info_player_*` & `emp_resource_point`, gemeinsame 3D-Ghost-/Gizmo-Schicht `ui/ghost_gizmo_3d.py` mit `849` Z.).
3. ~~**AP 11 — 3D-Prop-Placement mit echten StudioMDL-Ghosts (verzahnt mit `10d`)**~~ *(ERLEDIGT — Commit `e3843c3`; `ui/ghost_gizmo_3d.py` `970` Z., `ui/vpk_asset_worker.py` `578` Z., `ui/viewport_3d.py` auf `7.362` Z. abgesenkt)*:
   - Gemeinsame 3D-Ghost-/Gizmo-Schicht (`ui/ghost_gizmo_3d.py`, `0` `source.*`-Imports) für `10d`-Gebäude-Manipulation und AP-11-StudioMDL-Prop-Placement & -Dragging inkl. exaktem `Preview = Export`-Grounding & Symmetrie-Spiegel-Ghosts.
   - **0 VPK-/MDL-Disk-I/O in `mouseMoveEvent`:** `VpkGhostModelPrefetcher` + `VpkModelPreviewWorker` (`ui/vpk_asset_worker.py`) & `GLPropCache`-RAM-Staging (`ui/gl_scene_3d.py`), sofortige 3D-Wireframe-BBox während Nachladen / ohne `game_dir`, reine Matrix-Updates bei geladenem Mesh (`tests/test_prop_placement_preview.py`).
4. **AP 12 — Building Visualizer & Build-Areas (Konsolidierte Empires-Regeln):**
   - Eine einzige Qt-freie Regel-Quelle `core/empires_build_rules.py` sowohl für `core/analysis/building_visualizer.py` als auch `core/analysis/build_areas.py` — inkl. Wasser-, Gebäude-/Prop-Kollision im prozeduralen Modus, 3D-BVH im VMF-Overlay-Modus und klarer Hinweis-Meldung für Refineries außerhalb von `emp_resource_point`.
5. **AP 13 — Einheitliche Top-Leiste (2D & 3D) & ruhige Studio-Tokens:**
   - Strenge, ruhige Studio-Design-Tokens (einheitliche Control-Höhe, ein einziger Button-/Segment-Stil für die gesamte Top-Leiste in 2D & 3D, keine Farbverläufe/Animationen/Übertreibung); `Overview ▾` entschlackt, `Elevation Scale` in `Overlays ▾` und aktive `Elevation Scale > 1×`-Warnpille setzt per Klick direkt auf `1×` zurück.
6. **AP 14 — Minimap: Zoom & Pan (gepinnt & detached):**
   - Interaktiver Mausrad-Zoom (`1.0×–8.0×`) & Ausschnitt-Pan in `MinimapPreviewWidget` (gepinnt & abgedockt) inkl. präziser Viewport-Navigation.

### Weiteres Backlog (nach bzw. unabhängig von AP 9–14)

- **Mapire ↔ Blender Bridge + Blender MCP:** Cross-Platform-Pipeline (`.blend` → `.smd`/`.vtf`/`.vmt`/`.qc` → `studiomdl.exe` → `.mdl`) ohne externe Tools wie Crowbar/VTFEdit, über ein schlankes Service-Modul (`source/blender_bridge.py`), dünne CLI (`tools/compile_blender_prefab.py`) und Prefab-Dialog (`ui/blender_prefabs_dialog.py`).
- **AP 6 — `Coast House`-Prefab / Hütten-Set:** Platzierbares Gebäude-Prefab (vorzugsweise als erstes echtes Blender-`.mdl`-Prefab) inkl. Kollision, 3D-Vorschau, Minimap, VMF-Export und DX9-HDR-Prüfung.
- **Abschluss-QA & optionale Erweiterungen (AP 7 / AP 8):** Bot-Match / `check_nav` auf dem finalen Kartenstand sowie einzeln ziehbare Tracks `8a`–`8d` gemäß [`TODO.md`](TODO.md).
