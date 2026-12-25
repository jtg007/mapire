# Architektur-Spezifikation: Direct `.glb`-Import & Echt-Skalierung (Source 2013 / Empires)

**Status:** Spezifikation / Planung (kein Produktivcode in dieser Etappe)  
**Bezug:** `AGENTS.md` (4-Schichten-Grenzen, Determinismus, `Preview = Export`, Windows & Linux)

---

## 1. Zielbild & Grundprinzip

Mapper sollen eigene 3D-Modelle aus Blender **ohne externe Plugins und ohne separates Forge-Repo** direkt in Mapire ziehen (`.glb` / glTF 2.0), live im 3D-Viewport frei positionieren, drehen, spiegeln und **echt vergrößern/verkleinern** können — mit **0 Server-Edicts** (reines `prop_static`), **millimetergenauer Kollision**, sauberer DX9-Beleuchtung und automatischem `.bsp`-Pakfile-Embedding.

Da Empires / Source 2013 MP auf `prop_static` kein `uniformscale` unterstützt und `prop_dynamic` mit `modelscale` weder VPhysics skaliert noch Edict-frei ist, erfolgt echte Skalierung ausschließlich über **deterministisch gebackene, content-gehashte `.mdl`-Varianten** im isolierten Compile-Staging + `.bsp`-Pakfile.

---

## 2. Fünf verbindliche Source-2013-/Empires-Schutzmechanismen

### Schutz 1 — Scale-Quantisierung, Normalen-Mathematik & Brush-Integrität
- **Quantisierungs-Raster (`0.05`-Default):** Der 3D-Scale-Gizmo und Inspector-Eingaben rasten standardmäßig auf diskrete Stufen (z. B. `0.05`-Schritte wie `0.75×`, `1.00×`, `1.40×`; sinnvolle Grenzen z. B. `0.25×`–`4.00×`). Alle Instanzen mit identischer gerasterter Skalierung teilen garantiert **genau eine** gebackene `.mdl` im BSP-Pakfile.
- **Uniform vs. Non-Uniform in `studiomdl.exe`:**
  - **Uniform (`sx == sy == sz`):** `.qc`-Direktive `$scale <f>` zwingend **vor** `$body` und `$collisionmodel` (oder identische Vertex-Vor-Transformation).
  - **Non-Uniform (`sx, sy, sz` getrennt):** `studiomdl.exe`-`$scale` unterstützt kein XYZ-Skalieren — daher werden sämtliche Sicht-`.smd`-Vertices direkt mit `(sx, sy, sz)` transformiert, alle **Vertex-Normalen über die Inverse-Transpose-Matrix `(1/sx, 1/sy, 1/sz)` neu berechnet und renormalisiert**, und sämtliche Kollisions-`.smd`-Vertices identisch transformiert.
- **VMF-Brushes in `.mprefab` (Clips, Zonen, VIS-Blocker, `func_detail`):**
  - **`lightmapscale`-Schutz:** Bei hochskalierten Brushes wird `lightmapscale` proportional zur maximalen Flächen-Skalierung auf sichere Zweierpotenzen hochgezogen (analog VMF-5b VBSP-126-Luxel-Schutz), um VRAD `MAX_MAP_LIGHTING` / `AllocBlock: full` zu verhindern.
  - **Scherungs-/Ebenenschutz:** Ungleichmäßige Skalierung erfolgt immer im **lokalen Prefab-Achsensystem vor der World-Yaw-Rotation**; danach werden alle Brush-Ebenen gegen Kollinearität/Entartung validiert (keine gescherten oder umgestülpten Solids). VIS-Blocker durchlaufen weiterhin den strikten 16-HU-Innen-Snap (`core/mprefab_geometry.py::inscribed_world_vis_aabb`).

### Schutz 2 — Strikte Trennung eigener Assets vs. Stock-VPK-Props (KEIN binäres `.phy`-Patchen!)
- `source/mdl_read.py` liest ausschließlich visuelle Geometrie (`.mdl`, `.vvd`, `.vtx`) und Materialreferenzen — **nicht** die komplette IVPS-Physik-Zerlegung aus `.phy`.
- **Striktes Verbot:** Binäres In-Place-Patchen von `.phy`-Dateien ist verboten (akute Segfault-Gefahr auf Empires-Dedicated-Servern bei Fahrzeug-/Granaten-Kollisionen).
- **Sauberer Weg für Stock-Props (erst Stufe C):** Skalierung vorhandener Empires-/HL2-VPK-Props erfolgt ausschließlich über ein dediziertes, getestetes `.phy`-Convex-Hull-Auslesen → gültige Kollisions-`.smd` mit `$concave` → echter `studiomdl.exe`-Recompile (initial **nur uniform**!) nach bestandenem Physik-Roundtrip-Audit.

### Schutz 3 — Deterministische `.glb` (glTF 2.0 PBR) → Source DX9 (`VertexLitGeneric`) Pipeline
- **Koordinaten & Einheiten:** Zentraler, deterministischer Konverter von **glTF 2.0 (Y-Up, Meter)** nach **Source Engine (Z-Up, Hammer Units)** mit definierbarem Default-Faktor (`1 m ≈ 52.49 HU` bzw. wählbarem `40 / 48 / 52.49 HU/m`-Import-Preset) und Live-**Soldat-(`72 HU`) & Panzer-(`160 HU`)**-Referenz im 3D-Viewport.
- **Textur-Konvertierung (VTF v7.2 + VMT):**
  - Normalmaps: automatischer **Grün-Kanal-Invert** (glTF/OpenGL `+Y` → Source/DirectX `-Y`, `G' = 255 - G`) + VTF-Normalmap-Flag.
  - Automatische **Power-of-Two-Skalierung** (mit konfigurierbarem Max-Cap, z. B. `1024 px`) + vollständige Mipmap-Kette über die bestehenden VTF-Encoder (`source/texture_synthesis.py` / `source/procedural_textures.py`, ergänzt um DXT5-Alpha für Masken).
  - **PBR → DX9 `VertexLitGeneric`-Übersetzung:** Metallic/Roughness-Kanäle werden deterministisch in brauchbare `$basetexture`-Albedo-Aufhellung (verhindert schwarzes Absaufen metallischer Oberflächen in DX9), `$phong 1`, `$phongboost`, `$phongfresnelranges`, `$phongexponenttexture` / `$envmapmask` und sichere `$surfaceprop`-Defaults übersetzt.
- **Offline-/Tool-Unabhängigkeit:** `.glb`-Import, Platzierung, Skalierung, Symmetrie und 3D-Vorschau funktionieren **100 % nativ ohne installiertes `studiomdl.exe`**; `studiomdl.exe` (nativ auf Windows, Wine/Proton auf Linux über `source/compiler/launcher.py`) wird erst beim Export/Compile benötigt.

### Schutz 4 — Kollisions-Sicherheit & `Preview = Export`
- Hochauflösende Sicht-Meshes ohne explizite Kollisions-Hüllen dürfen **niemals blind** als `$collisionmodel` an `studiomdl.exe` übergeben werden (Vermeidung von Shrinkwrap-Gummihäuten über Türen/Bögen sowie Überschreitung des Source-Konvex-Teile-Limits).
- **Verbindliche 3-Wege-Kollisionsregel** inkl. zuschaltbarer **3D-Kollisions-Wireframe-Vorschau** im Viewport (`Preview = Export`):
  1. **Validierte `COL_*` / `UCX_*` Submeshes aus `.glb`:** automatische Konvexitätsprüfung, Winding-Korrektur, Degeneracy-Filter und Teile-Limit-Check (`<= 32` konvexe Hüllen für Empires-Fahrzeugsicherheit, klarer Diagnose-Hinweis bei Überschreitung).
  2. **VMF-Clip-Brushes (begehbare Architektur):** bei begehbaren Gebäuden/Hallen/Brücken optionale Export-Trennung in sichtbares `prop_static` (`solid = 0`) + maßgenaue `tools/toolsclip`-/VMF-Kollisions-Brushes.
  3. **Auto-Convex-Hull / Bounding-Box oder explizit `Not Solid`:** für reine Deko, Felsen und Kleinteile, mit expliziter **Konkavitäts-Warnung** im Import-Dialog, sobald das Mesh hohle Öffnungen/Durchgänge aufweist und keine `COL_*`-Hüllen enthält.

### Schutz 5 — Content-Hash-Cache & Isoliertes Staging (0 ms Rebuild, 0 Verschmutzung von `empires/`)
- **Deterministischer Content-Hash (`SHA-256`):** Schlüssel aus `(Quell-SHA256, gerasterter Scale (sx, sy, sz), Koordinaten-/Einheiten-Preset, Material-Optionen, Kollisions-Modus, Pipeline-Version)`.
- **Cache-Ort:** unter `core.app_paths.user_cache_dir("mapire") / "baked_models"` mit `core.atomic_io.atomic_write_bytes` / `atomic_replace` (Windows-Lock- & xdist-sicher). Unveränderte Modelle kosten bei Region-/Cordon-/Test-Compiles (auch unter Linux/Wine) **0 ms** Compile-Zeit.
- **Null Verschmutzung von `empires/`:** Kein dauerhaftes Schreiben temporärer Varianten nach `empires/models/` oder `empires/materials/`. Sämtliche kompilierten `.mdl/.vvd/.vtx/.phy` und `.vtf/.vmt` laufen ausschließlich über das **isolierte Temp-Staging (`stage_isolated_compile_game_dir`)** und werden beim Compile direkt per `source/compiler/pakfile.py` in die `.bsp` eingebettet (anschließendes Temp-Cleanup).

---

## 3. Drei getrennte Ausbaustufen & Modul-Andockpunkte

> Alle neuen Module bleiben streng innerhalb der 4-Schichten-Grenzen (`tests/test_core_boundaries.py`), strikt `< 1.000` Zeilen pro neuem Modul, mit `0` Nettowachstum auf `ui/viewport_3d.py` (`<= 6.073` Z.) und `ui/main_window.py` (`<= 1.249` Z.) sowie `0` synchronem Disk-I/O auf dem Qt-Main-Thread.

### Stufe A — `.mprefab`-Raster-Skalierung, Hash-Cache & isolierter `studiomdl`-Bake
*Ziel:* Bestehende `.mprefab`-Prefabs (und ihre VMF-Brushes/Zonen/VIS-Blocker) im Prozedural- & VMF-Modus echt skalierbar machen (`0.05`-Raster, deterministischer Content-Hash-Cache, `studiomdl.exe` über gemeinsame Windows/Wine-Brücke).

- **Anknüpfungspunkte im Bestand:**
  - `core/mprefab.py` & `core/serialization.py`: optionales `scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0)` auf `MprefabInstance` (bei `(1, 1, 1)` im kanonischen JSON weggelassen -> 100 % Legacy-Digest-Parität) + Quantisierungshelfer (`quantize_scale`, Default `0.05`).
  - `core/mprefab_geometry.py` & `core/symmetry/mprefabs.py`: Skalierung vor World-Yaw in `mprefab_world_obb_tuple()`, `transform_mprefab_zone_to_world()`, `resolve_mprefab_world_vis_blockers()` (inkl. 16-HU-Innen-Snap) und `collect_mprefab_build_obstacles()` (`core/empires_build_rules.py`).
  - `source/compiler/launcher.py`: Wiederverwendung von `resolve_vbsp_launcher()` (bzw. generischem `resolve_source_tool_launcher()`) für `studiomdl.exe` im selben `bin/`-Ordner (Windows nativ, Linux via Wine/Proton, 0 `shell=True`).
  - `source/mprefab_bundle.py`, `source/mprefab_export.py` & `source/compiler/pakfile.py`: Erweiterung von `stage_isolated_compile_game_dir()` und `collect_mprefab_pak_entries()` um gehashte, gebackene Skalierungs-Varianten aus `user_cache_dir("mapire") / "baked_models"` sowie proportionales `lightmapscale`-Clamping für skalierte Brushes.
  - `ui/transform_gizmo_3d.py`, `ui/mprefab_service.py`, `ui/mprefab_inline_editor.py` & `ui/gl_scene_3d.py`: Live-Scale-Matrix im 3D-Viewport (`GLPropCache` ohne VBO-Rebuild pro Frame), `0.05`-Rastung im Scale-Gizmo und `AxisScrubField` (`ui/studio_controls.py`).
- **Neue fokussierte Module (`< 1.000` Z.):**
  - `core/model_scaling.py` (Qt-/Source-frei: Scale-Quantisierung, Bounds/Normalen-Mathematik, `lightmapscale`-Schutz, Content-Hash-Key-Vertrag).
  - `source/studiomdl_bake.py` (SMD-Vertex-/Inverse-Transpose-Normalen-Transform, `.qc`-Generator, Content-Hash-Cache, `studiomdl.exe`-Ausführung via `launcher.py`).
- **Abnahme:** Deterministische Hash-Treffer (0 ms bei 2. Export), 1 geteilte `.mdl` für N gleich skalierte Instanzen, `lightmapscale <= 124 Luxel`, 0 Schreibzugriffe auf `empires/`, Windows- & Linux-Tests inkl. Mock-`studiomdl`.

### Stufe B — Direct `.glb`-Drag-&-Drop-Import, PBR → DX9 & 3-Wege-Kollisions-Validator
*Ziel:* Jeder Mapper zieht eine aus Blender exportierte `.glb` direkt in den 3D-Viewport — 100 % native Vorschau/Platzierung/Skalierung ohne `studiomdl.exe`, vollautomatische `.vtf/.vmt`- + `.smd/.qc`-Erzeugung erst beim Export/Compile.

- **Anknüpfungspunkte im Bestand:**
  - `source/texture_synthesis.py` (`encode_vtf_dxt1_mipmapped`) & `source/procedural_textures.py` (`encode_vtf_bgra8888_mipmapped`): Wiederverwendung + Ausbau um DXT5-Encoder (Alpha-Kanal für `$phongexponenttexture` / Transparenz), PoT-Resize, Mipmaps und OpenGL→DirectX Normalmap-Grünkanal-Invert.
  - `source/mdl_read.py` (`ParsedModel`, `ModelSubmesh`, `ModelMaterial`): `.glb`-Loader speist exakt dieselbe `ParsedModel`-Struktur, sodass `ui/gl_scene_3d.py` (`GLPropCache`), `ui/inspector_model_preview_3d.py` und `ui/mprefab_viewport_bridge.py` `.glb`-Assets **ohne Sonderpfade** rendern (inkl. Soldat-72-HU-/Panzer-160-HU-Referenz).
  - `ui/mprefab_service.py`, `ui/mprefab_worker.py` & `ui/blender_prefabs_dialog.py`: Drag-&-Drop-/Import-Workflow off-main-thread (`QThread`), Kollisions-Modus-Auswahl (`COL_*` / VMF-Clip / Auto-Hull / Not Solid) + Konkavitäts-Warnung und zuschaltbare 3D-Kollisions-Overlay-Anzeige (`Preview = Export`).
  - `source/mprefab_bundle.py` & `source/compile_job_runner.py`: On-demand-Bake `.glb → .vtf/.vmt/.smd/.qc → studiomdl.exe` über den Content-Hash-Cache aus Stufe A direkt ins isolierte Staging + BSP-Pakfile. *(Optionaler Komfort-Adapter: lokaler `blender --background`-Aufruf, falls ein User eine `.blend` droppt und Blender installiert ist — strikt optional, kein Pflicht-Tool.)*
- **Neue fokussierte Module (`< 1.000` Z.):**
  - `source/glb_read.py` (reiner stdlib/NumPy/Pillow glTF-2.0-`.glb`-Parser: Y-Up Meter → Z-Up HU, Submeshes, eingebettete PBR-Texturen, `COL_*`/`UCX_*`-Extraktion).
  - `source/pbr_to_source_vmt.py` (Normalmap-Green-Invert, PoT+Mipmaps-VTF, PBR Metallic/Roughness → DX9 `VertexLitGeneric` + `$phong` VMT).
  - `core/collision_validation.py` (Qt-/Source-frei: Konvexitätsprüfung, Teile-Limit `<= 32`, Konkavitäts-/Öffnungs-Heuristik für Warnungen).
  - `ui/glb_import_dialog.py` (schlanker Studio-Import-Dialog mit Einheiten-Preset, 3-Wege-Kollisions-Wahl & Live-Diagnose).
- **Abnahme:** 100 % native `.glb`-Vorschau + Skalierung ohne installiertes `studiomdl.exe`/Blender, verifizierter Normalmap-G-Invert, konvexe `COL_*`-Prüfung, Warnung bei konkaven Meshes ohne `COL_*`, deterministisches Pakfile-Embedding.

### Stufe C — Stock-VPK-Prop-Rebake (Uniform, nach `.phy`-Roundtrip-Audit)
*Ziel:* Vorhandene Empires-/HL2-`prop_static`-Props (z. B. Felsen, Bäume, Barrikaden) im Editor uniform skalieren und beim Export als saubere, gebackene `prop_static`-Kopie in die `.bsp` packen — **streng ohne binäres `.phy`-Patchen**.

- **Anknüpfungspunkte im Bestand:**
  - `source/mdl_read.py` (`GameModelLibrary`, `_parse_vvd_lod0`, `_parse_vtx_lod0_indices`, `_parse_mdl_metadata`): liefert die visuellen LOD0-Meshes & Materialpfade aus VPK/Loose-Dateien; Original-Materialien aus offiziellen VPKs werden unverändert referenziert (keine unnötigen Textur-Kopien im Pakfile!).
  - `source/studiomdl_bake.py` (aus Stufe A): übernimmt Content-Hash-Caching (`models/mapire_scaled/<hash>/...`), `.qc` mit `$scale` + `$concave` und isolierten `studiomdl.exe`-Compile + `pakfile.py`-Embedding.
  - `source/vmf_scene/exporter.py` & `source/empires_starter.py`: schreiben bei skalierten Stock-Props (`scale != 1.0`) den Pfad der gebackenen Variante ins exportierte `prop_static` (`0` Änderungen an Original-VMF).
- **Neue fokussierte Module (`< 1.000` Z.):**
  - `source/phy_read.py` (reiner Read-Only-Parser für Source-`.phy`-VPhysics-Kollisions-Convex-Hulls → Dreieckslisten pro Konvex-Solid + strenger Struktur-/Validitäts-Check; schlägt bei nicht unterstützten/korrupten `.phy`-Chunks explizit fehl statt zu raten).
- **Verbindliches Freigabe-Gate vor Produktivschaltung von Stufe C:**
  - Vollständiger **`.phy`-Roundtrip-Audit** auf repräsentativen Empires-Stock-Props (Felsen, Bäume, Barrikaden, Fahrzeuge/Gebäude-Props): `VPK .phy → source/phy_read.py → Kollisions-.smd ($concave) → studiomdl.exe → realer Empires-Dedicated-Server-Test mit Infanterie- & Panzer-Kollision (0 Segfaults, 0 Durchfallen)`.
  - Initial strikt auf **uniforme Skalierung** beschränkt (`sx == sy == sz`); `solid = 0`-Props überspringen `.phy` sauber ohne Kollisionsmodell.

---

## 4. Priorität & Reihenfolge

1. **Etappe 0 (Windows-CI & Pytest-Härtung):** Vorrangig (mit Commits `f11a18d`, `ad6bbdc`, `f606605` abgeschlossen und auf `windows-latest` + `ubuntu-latest` grün verifiziert).
2. **Stufe A** → **Stufe B** → **Stufe C** jeweils als klar getrennte Implementierungs-Etappen mit eigenen Git-Checkpoints und vollständigen Unit-/AST-/Export-Tests.
