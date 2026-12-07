# Handoff — Mapire (V2)

**Stand:** 2026-12-07 · **Branch:** `main`

---

## Aktueller Projektstand

Die aktive V2-Architektur (`core/`, `source/`, `ui/`, `tools/`) sowie das komplette **7-Etappen-Architektur-Audit (Etappen 1–7c)** sind **vollständig abgeschlossen** und auf **Windows & Linux** abgesichert:

- **Umgesetzte Feature-Meilensteine (abgeschlossen & in Empires DX9 HDR geprüft):**
  - 5 Landschafts-Archetypen (`Canyon`, `Coast`, `Islands`, `Highlands`, `Mesa`), Custom-Heightmaps, 3D-Skybox-Ringe, reflektierendes Source-Wasser, synthetische 1280-HU-Texturen und `Preview = Export`-Parität.
  - Einheitliche untere Studio-Kontextleiste (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`), gepinntes/abdockbares Minimap-Panel (`Ctrl+M`), Symmetrie-Persistenz (`180°`, `X`, `Y`, `4-Way`) + idempotentes `Fix Sym`.
  - Pro-Route-/Junction-Feintuning, Kategorie-Prop-Picker (5 Kategorien), `rock_amount` bis `4.0×`, Structure Prefabs (`U`), Texture Paint (`K`), Building Visualizer (`H`), Artillery Range Finder (`Y`) sowie 3D-Playtest Walk/Drive (`F5`/`Shift+F5`, alle 14 BE/NF-Empires-Fahrzeuge).
  - Einziger, autoritativer nicht-destruktiver VMF-Overlay-Editor (`source/vmf_scene/` + `core/scene/` + `VmfSceneIoService`) mit `.mapire.json`-Sidecar, BVH-Analyse, Displacement-Sculpting, Procedural Zones, Block Zones und `*_mapire.vmf`-Export (Legacy-`vmf_import`-Stack in Etappe 7c vollständig abgelöst).
  - Cross-Platform VBSP/VVIS/VRAD-Pipeline (`source.compiler`, GUI & CLI `./terrain.sh --compile` / `python -m source.compiler`, `CompileProfile.FAST_DRAFT` mit `vrad_fast=False` & HDR `-both`, `FINAL_HDR`, Cancel-Compile, BSP-Pakfile, Offline-Fallback-Cubemaps + optionales `buildcubemaps`, Steam `-applaunch 17740`-Launch).
- **Verifizierte Abschluss-Baseline (nach Etappe 7c):** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 4 -q` (**1.651 passed, 12 skipped, 0 failed**), `.venv/bin/python -m tools.release_smoke` **PASS (< 2 s)**, `python -m ui --smoke-check` **PASS**, `./terrain.sh --doctor` **Healthy**, `0` Schichtverstöße, `0` Import-Zyklen.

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

Nach Abschluss der Architektur-Stabilisierung steht das offene Feature-Backlog aus [`TODO.md`](TODO.md) bereit:

1. **Mapire ↔ Blender Bridge + Blender MCP:** Cross-Platform-Pipeline (`.blend` → `.smd`/`.vtf`/`.vmt`/`.qc` → `studiomdl.exe` → `.mdl`) ohne externe Tools wie Crowbar/VTFEdit, über ein schlankes Service-Modul (`source/blender_bridge.py`), dünne CLI (`tools/compile_blender_prefab.py`) und Prefab-Dialog (`ui/blender_prefabs_dialog.py`).
2. **AP 6 — `Coast House`-Prefab / Hütten-Set:** Platzierbares Gebäude-Prefab (vorzugsweise als erstes echtes Blender-`.mdl`-Prefab) inkl. Kollision, 3D-Vorschau, Minimap, VMF-Export und DX9-HDR-Prüfung.
3. **Abschluss-QA & optionale Erweiterungen (AP 8):** Bot-Match / `check_nav` auf dem finalen Kartenstand sowie einzeln ziehbare Tracks `8a`–`8d` gemäß [`TODO.md`](TODO.md).
