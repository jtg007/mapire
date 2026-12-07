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
