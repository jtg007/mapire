# Handoff — Mapire (V2)

**Stand:** 2026-12-07 · **Branch:** `main`

---

## Aktueller Projektstand

Die aktive V2-Architektur (`core/`, `source/`, `ui/`, `tools/`) steht stabil und verifiziert auf **Windows & Linux**:

- **Umgesetzte Feature-Meilensteine (abgeschlossen & in Empires DX9 HDR geprüft):**
  - 5 Landschafts-Archetypen (`Canyon`, `Coast`, `Islands`, `Highlands`, `Mesa`), Custom-Heightmaps, 3D-Skybox-Ringe, reflektierendes Source-Wasser, synthetische 1280-HU-Texturen und `Preview = Export`-Parität.
  - Einheitliche untere Studio-Kontextleiste (`ui/selection_context_bar.py` + `ui/tool_options_bar.py`), gepinntes/abdockbares Minimap-Panel (`Ctrl+M`), Symmetrie-Persistenz (`180°`, `X`, `Y`, `4-Way`) + idempotentes `Fix Sym`.
  - Pro-Route-/Junction-Feintuning, Kategorie-Prop-Picker (5 Kategorien), `rock_amount` bis `4.0×`, Structure Prefabs (`U`), Texture Paint (`K`), Building Visualizer (`H`), Artillery Range Finder (`Y`) sowie 3D-Playtest Walk/Drive (`F5`/`Shift+F5`, alle 14 BE/NF-Empires-Fahrzeuge).
  - Nicht-destruktiver VMF-Overlay-Editor (`source/vmf_scene/` + `core/scene/`) mit `.mapire.json`-Sidecar, BVH-Analyse, Displacement-Sculpting, Procedural Zones und `*_mapire.vmf`-Export.
  - Cross-Platform VBSP/VVIS/VRAD-Pipeline (`CompileProfile.FAST_DRAFT` mit `vrad_fast=False` & HDR `-both`, `FINAL_HDR`, Cancel-Compile, BSP-Pakfile, Offline-Fallback-Cubemaps + optionales `buildcubemaps`, Steam `-applaunch 17740`-Launch).
- **Verifizierte Baseline:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 4 -q` (**2.153 passed, 4 skipped, 0 failed**), `tools/release_smoke.py` **PASS**, `python -m ui --smoke-check` **PASS**, `core/`-Purity **0 Verstöße**. *(Details früherer Sessions liegen vollständig in der Git-Historie.)*

---

## Verbindlicher nächster Schwerpunkt: Architektur-Stabilisierung (Etappen 1–7)

Vor neuen großen Feature-Blöcken wird der verbindliche, sortenreine 7-Etappen-Plan aus [`AUDIT_REPORT.md`](AUDIT_REPORT.md) abgearbeitet (Struktur-Umbau und Verhaltensänderung strikt getrennt):

- **Etappe 1 (Doku, Agent-Leitplanken & Repo-Hygiene):** abgeschlossen.
- **Nächster Schritt — Etappe 2:** 4-Schichten-Boundary-Test, synthetischer Offline-VMF-Overlay-/Hard-Source-Engine-Invarianten-Check sowie `Python 3.11+`-/`srctools`-Angleichung in `tools/v2_environment.py` (inkl. `tests/test_launcher_bootstrap.py`).
- **Etappen 3–7:** Details, Abnahmekriterien und Ziel-Schnitt (`WorkspaceCoordinator`, Ein-Stack-`ProjectHistory`, `ExportAndCompileService`/`VmfSceneIoService`, dünnes `MainWindow`) werden ausschließlich zentral in [`AUDIT_REPORT.md`](AUDIT_REPORT.md) gepflegt.

---

## Geplanter Feature-Ausbau danach (Backlog)

Nach Abschluss der Architektur-Stabilisierung folgt das offene Feature-Backlog aus [`TODO.md`](TODO.md):

1. **Mapire ↔ Blender Bridge + Blender MCP:** Cross-Platform-Pipeline (`.blend` → `.smd`/`.vtf`/`.vmt`/`.qc` → `studiomdl.exe` → `.mdl`) ohne externe Tools wie Crowbar/VTFEdit, über ein schlankes Service-Modul (`source/blender_bridge.py`), dünne CLI (`tools/compile_blender_prefab.py`) und Prefab-Dialog (`ui/blender_prefabs_dialog.py`).
2. **AP 6 — `Coast House`-Prefab / Hütten-Set:** Platzierbares Gebäude-Prefab (vorzugsweise als erstes echtes Blender-`.mdl`-Prefab) inkl. Kollision, 3D-Vorschau, Minimap, VMF-Export und DX9-HDR-Prüfung.
3. **Abschluss-QA & optionale Erweiterungen (AP 8):** Bot-Match / `check_nav` auf dem finalen Kartenstand sowie einzeln ziehbare Tracks `8a`–`8d` gemäß [`TODO.md`](TODO.md).
