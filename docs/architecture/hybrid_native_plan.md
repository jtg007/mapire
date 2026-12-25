# Hybrid-Architektur-Blueprint: Laptop-Performance, Viewport-Diät (Etappe 2) & `mapire_native` (Etappe 3)

**Status:** Etappe 1 — Mess-Baseline, Viewport-Audit & Architektur-Blueprint (Produktionscode-Freeze eingehalten)  
**Bezug:** `AGENTS.md` (Windows & Linux, 4-Schichten-Grenzen, Determinismus, `Preview = Export`), [`docs/glb_import_and_true_scaling_spec.md`](../glb_import_and_true_scaling_spec.md)  
**Benchmark-Tool:** [`tools/bench_hotspots.py`](../../tools/bench_hotspots.py)

---

## 1. Zielsetzung & Messmethodik

Schwächere Laptops (15W-Ultrabooks mit Thermal Throttling, niedrigem Single-Core-Takt, integrierter iGPU und 8–16 GB geteiltem System-/Grafikspeicher) scheitern bei 3D-Map-Editoren typischerweise an **drei konkreten Grenzen**:

1. **RAM-Spitzen auf Shared Memory** (z. B. > 500 MB temporäre NumPy-Tensoren beim Textur-Encoding → Swapping + iGPU-Stutter).
2. **Dauerhafte oder unnötige GPU-/Readback-Last** (synchrones `glReadPixels`, ungecachte GL-State-Wechsel, volle VBO-Re-Allokationen bei lokalen Edits, 30-FPS-Idle-Polling).
3. **Single-Core-Python-Schleifen** bei Live-Hover-Picking, VMF-Tokenizing und Geometrie-Rekonstruktion.

### Reproduzierbare Messdisziplin (`tools/bench_hotspots.py`)

- **Kommando:** `.venv/bin/python -m tools.bench_hotspots --iters 5 --warmup 1 --json .cache/bench_hotspots_baseline.json`
- **Single-Thread-Pinning:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` vor dem NumPy-Import, um reinen Single-Core-Druck ohne versteckte BLAS-Multithreading-Streuung zu messen.
- **Unverfälschtes Timing vs. Peak-RAM:** Laufzeiten (`Median`, `P95` über `time.perf_counter()`) werden mit **deaktiviertem** `tracemalloc` gemessen; Peak-RAM-Deltas (MB) erfolgen in einem **separaten** `tracemalloc`-Pass inkl. NumPy-Heap-Tracking (`gc.collect()` + `tracemalloc.reset_peak()` vor jedem Messpunkt).
- **Schwerlast-Szenario (100 % offline, Seed `77`):**
  - **Map:** `22528 × 16384 HU` (`257 × 193` HeightField = 49.601 Zellen, Canyon mit 6 Routen, 2 Basen, 8 Ressourcen, 3 Junctions, 4 Build-Plots, 36 Brush-Strukturen, 32 `.mprefab`-Instanzen, 524 prozedurale + 450 manuelle Props = 974 Props).
  - **VMF:** `7,80 MB` Power-3-VMF (`102.264` Dreiecke, `768` Displacements, `348` Detail-Brushes, `2.435` aktive Entities + voll bestücktes `.mapire.json`-Overlay mit Moves/KVs/Deletes/Added/Structures/Mprefabs/Block-Volumes/Routen).
  - **Textur:** `2048 × 2048` hochfrequente RGB/RGBA-PBR-Testtexturen (+ `1024 × 1024`-Referenz).
- **Mess-Host & Laptop-Projektion:** Gemessen auf `AMD Ryzen 5 9600X` (Zen 5, Linux, Python 3.14.10, NumPy 2.5.5). Für ein thermisch gedrosseltes 15W-Laptop (z. B. i5-8250U / i5-1135G7 / Ryzen 3 3250U @ 1,6–2,4 GHz) ist ein konservativer **Single-Core-Faktor von `2,5×–4,0×`** anzusetzen; der **Peak-RAM (MB)** ist 1:1 identisch und trifft direkt den geteilten iGPU-Speicher.

---

## 2. Gemessene Etappe-1-Baseline (Unbestechliche Rohdaten)

| Gruppe / Benchmark | Median (ms) | P95 (ms) | Laptop-Projektion (~3×) | Peak-RAM (MB) | Per-Op | Befund / Bewertung |
|---|---:|---:|---:|---:|---:|---|
| **1a. `terrain_generate_22k16k`** | **86,98** | 88,03 | ~260 ms | 43,32 | — | NumPy bereits schnell; kein Rust-Prioritätsziel |
| **1b. `prop_placement_dense`** | **155,20** | 156,25 | ~465 ms | 40,63 | — | Größter Block in Gruppe 1 (Spatial-Checks in Python) |
| **1c. `analysis_reachability_corridors`** | **16,82** | 17,17 | ~50 ms | 4,14 | — | Trotz Python-BFS sehr kompakt; kein Rust-Bedarf |
| **1d. `analysis_slope_bands`** | **13,40** | 13,60 | ~40 ms | 5,42 | — | Bereits schnell; kein Rust-Bedarf |
| **1e. `analysis_sightlines`** | **57,55** | 58,31 | ~175 ms | 6,22 | — | Gut vektorisiert; nur bei 3D-BVH-Sightlines interessant |
| **1f. `analysis_rush_timing`** | **58,87** | 60,20 | ~175 ms | 0,21 | — | Unkritisch (Background-Worker) |
| **2a. `bvh_build_monolithic`** | **171,44** | 176,66 | ~515 ms | 45,48 | — | 102.264 Dreiecke; sauberer Rust-Kandidat |
| **2b. `bvh_build_composite`** | **171,60** | 177,94 | ~515 ms | 47,33 | — | Static+Disp-Split (~11 % des VMF-Imports) |
| **2c. `queries_2000_bvh_raycast`** | **97,11** | 97,68 | ~290 ms | 0,02 | 48,6 µs | Python-Stack-Loop + Leaf-NumPy-Allocs pro Strahl |
| **2d. `queries_2000_entity_pick_3d`** | **44,51** | 44,56 | ~135 ms | 0,24 | 22,3 µs | Bereits gut (`EntityPickIndex3D` NumPy-Sphere-Table) |
| **2e. `queries_2000_non_entity_obb`** | **659,06** | 660,53 | **~1.980 ms** | 0,02 | **329,5 µs** | **ÜBERRASCHUNGS-BREMSE #1:** 86 % Dict-Re-Parsing pro Hover! |
| **2f. `queries_2000_bvh_aabb_check`** | **79,61** | 79,76 | ~240 ms | 0,01 | 39,8 µs | Collision-Ghost / Placement-Check |
| **2g. `queries_2000_gizmo_hit_test`** | **66,90** | 76,09 | ~200 ms | 0,00 | 33,5 µs | Skalare NumPy-3-Vektor-Allocs je Handle |
| **2h. `queries_2000_bvh_sample_ground`** | **63,63** | 64,30 | ~190 ms | 0,02 | 31,8 µs | XY-Grid-Bucket + NumPy-Baryzentrik |
| **3a. `proc_sculpt_tick_mesh_reground`** | **7,07** | 7,28 | ~21 ms | 9,48 | — | CPU überschreitet auf Laptop 16,6-ms-Budget (+ GPU-VBO!) |
| **3b. `vmf_sculpt_live_dab_channels`** | **1,13** | 1,18 | ~3,4 ms | 1,19 | — | CPU exzellent; Engpass ist ausschließlich GPU-VBO-Upload |
| **3c. `vmf_sculpt_commit_and_reground`** | **27,20** | 27,53 | ~82 ms | 11,51 | — | BVH Z-Refit + HF-Patch + Auto-Reground (solide) |
| **4a. `vmf_import_load_scene`** | **1.797,89** | 1.831,35 | **~5,4 s** | **170,51** | — | 7,8 MB VMF (33 % `srctools`, ~52 % Python-Mesh, 11 % BVH) |
| **4b. `vmf_sidecar_save_load_merge`** | **2,17** | 2,43 | ~6,5 ms | 0,40 | — | `.mapire.json` bereits extrem schnell |
| **4c. `vmf_export_with_overlay`** | **1.788,17** | 1.801,32 | **~5,4 s** | **178,76** | — | **~50 % allein `ensure_world_solid_visgroups` Tokenizer!** |
| **4d. `vmf_raw_parser_scan`** | **3.048,57** | 3.451,56 | **~9,1 s** | **212,52** | — | Pure-Python Char-Tokenizer (2× langsamer als `srctools`) |
| **5a. `vtf_dxt1_mipmapped_2048`** | **346,01** | 348,34 | **~1,0 s** | **546,26** | — | **RAM-BOMBE #1:** 546 MB Peak für 2,67 MB VTF (204×!) |
| **5b. `vtf_bgra8888_mipmapped_2048`** | **159,09** | 161,35 | ~475 ms | **204,00** | — | 204 MB Peak für 21,3 MB VTF (Float32-Pyramide) |
| **5c. `vtf_dxt1_mipmapped_1024`** | **80,18** | 80,88 | ~240 ms | **136,57** | — | `.glb` 1024-px-Cap: 4 PBR-Maps ≈ 1 s Laptop + 137 MB Peak |
| **5d. `vtf_ssbump_from_albedo_2048`** | **149,97** | 150,86 | ~450 ms | **112,01** | — | 2048→1024 3-Basis `$ssbump` (Box-Blur-Copies) |

### Forensische `cProfile`-Aufschlüsselung der 4 größten CPU-/RAM-Bremsen

1. **VTF-DXT1-Peak-RAM (`546,26 MB` bei 2048², `> 2,1 GB` bei 4096² Terrain-VTFs):**  
   `source/skybox_2d.py:396` (`encode_dxt1`) materialisiert für alle `262.144` 4×4-Blöcke gleichzeitig den 4D-`float32`-Tensor `diff = blocks[:, :, None, :] - palette[:, None, :, :]` (`262.144 × 16 × 4 × 3 × 4 B = 201 MB`), dazu `dist` (`67 MB`), `blocks` (`50 MB`) und die Float32-Mip-Kette. Ein Streaming-Block-Encoder in Rust benötigt **< 20 MB Peak-RAM** (Faktor **27× weniger RAM**) und ~15–25 ms Single-Thread (~5–10 ms mit Rayon).
2. **`hit_test_vmf_non_entity_3d` (`659,06 ms` / `329,5 µs` pro Hover):**  
   **86 % der Laufzeit** stecken **nicht** in der OBB-Mathematik (nur ~7 %), sondern im **wiederholten Re-Parsen unveränderter Overlay-Dicts bei jedem einzelnen Maus-Move** (`core/mprefab.py:728` `extract_vmf_mprefabs` 56 %, `core/scene/vmf_structures.py:516` `extract_vmf_structures` 20 %, `core/scene/overlay.py:606` `block_volumes()` 10 %). Ein revision-gecachter `NonEntityPickIndex3D` (analog `EntityPickIndex3D`) halbiert bis zehntelt diese Last bereits in reinem Python (Etappe 2).
3. **`export_vmf_with_overlay` (`1.788 ms`, `178,8 MB`):**  
   **~47–54 %** der gesamten Exportzeit entfallen auf **eine einzige** reine Python-Nachbearbeitung: `source/vmf_scene/srctools_adapter.py:356` (`ensure_world_solid_visgroups`) → `_tokenize_vmf_spans` (`L251`), das den kompletten exportierten 7,8-MB-VMF-String zeichenweise neu tokenisiert! Weitere ~43 % entfallen auf `srctools.VMF.parse` (v. a. `_parse_displacement_data`), während `vmf.export()` selbst nur `98 ms` (~6 %) kostet.
4. **`load_vmf_scene` (`1.798 ms`, `170,5 MB`):**  
   ~33 % `srctools.VMF.parse` (`568 ms`), **~52 % Python-Geometrie-Aufbau** (v. a. `source/vmf_scene/loader.py:195` `_reconstruct_solid_faces` mit 20.534 Einzel-`np.cross`-Aufrufen auf 3-Element-Arrays, wovon allein `np.moveaxis` 0,27 s verbrennt!), ~11 % `CompositeBVH.from_mesh` (`173 ms`), ~2 % `derive_primary_heightfield` (`31 ms`).

---

## 3. Graphify-Abhängigkeits- & Blast-Radius-Befund

Per `graphify callers`, `graphify affected --depth 1` und `graphify importers` über `graphify-out/graph.json` verifiziert:

| Modul / Symbol | Direkte produktive Aufrufer / Importer | Blast-Radius-Bewertung |
|---|---|---|
| `source/texture_synthesis.py::encode_vtf_dxt1_mipmapped` | Nur 3 produktive Module: `source/terrain_materials.py` (`L918, L969`), `source/alpine_fortress_dressing.py` (`L434`), `source/texture_synthesis.py` (`L603`) | **Sehr eng & risikofrei.** Perfekter erster Rust-Einstiegspunkt. |
| `source/procedural_textures.py::encode_vtf_bgra8888_mipmapped` | Nur 4 produktive Module: `source/cloud_abyss_fog.py` (`L91`), `source/procedural_textures.py` (`L209`), `source/skybox_detailsprites.py` (`L190`), `source/skybox_fade.py` (`L78`) | **Sehr eng & risikofrei.** Reine `ndarray -> bytes`-Grenze. |
| `core/scene/bvh.py` & `bvh_composite.py` | Gekapselt hinter `MeshSurfaceQuery` (`core/scene/vmf_surface_store.py`), `VmfOverlaySceneBackend` (`vmf_backend.py`, `vmf_backend_ops.py`), `core/empires_build_rules.py`, `source/vmf_scene/loader.py` | **Sauber abstrahiert.** Alle UI-/Tool-Nutzer sprechen mit `SurfaceQuery` / `CompositeBVH`, nicht mit internen `_BVHNode`-Feldern. |
| `source/vmf_scene/loader.py` & `exporter.py` | Gekapselt hinter `VmfSceneIoService` (`source/vmf_scene_io_service.py`) und `ExportAndCompileService` (`source/export_and_compile_service.py`); UI-Widgets rufen diese nur über Async-Worker auf | **Klarer Service-Schnitt.** `srctools_adapter.py` lässt sich intern ohne API-Änderung beschleunigen. |
| `ui/gl_scene_3d.py` & `ui/viewport_3d.py` | `gl_scene_3d.py` (High-Water-Mark `<= 1.676` Z.): `viewport_3d.py`, `viewport_3d_gl_passes.py`, `viewport_3d_vmf_mesh.py`, `cloud_sea_3d.py`, `transform_gizmo_3d.py`, `vmf_topdown_renderer.py`. `viewport_3d.py` Ratchet `<= 6.073` Z. | **Ratchet-kritisch!** Jede Etappe-2-Optimierung in `ui/` muss über schlanke ausgelagerte Helper (`< 1.000` Z.) erfolgen — `0` Nettowachstum auf `viewport_3d.py` & `gl_scene_3d.py`. |
| `packaging/mapire_entry.py` & `mapire.spec` | Entry-Point für PyInstaller (`build_exe.py` Windows & `build_appimage.py` Linux AppImage), `0` Rückwärts-Imports aus `core/`/`source/`/`ui/` | **Sauber entkoppelt.** Neues Wheel `mapire_native` wird wie `srctools` per `collect_dynamic_libs` gebündelt. |

---

## 4. OpenGL-3.3-Viewport & GPU-Last-Audit (Read-Only-Inspektion)

Geprüft wurden `ui/viewport_3d.py`, `ui/gl_scene_3d.py`, `ui/viewport_3d_gl_passes.py`, `ui/viewport_3d_vmf_mesh.py`, `ui/viewport_3d_scene_sync.py`, `ui/gl_shadows_3d.py`, `ui/cloud_sea_3d.py`, `ui/transform_gizmo_3d.py`, `ui/sculpt_controller_3d.py` und `ui/vmf_viewport_3d_controller.py`.

### 4.1 Idle-Last (Akku & Laptop-Lüfter)

- **Gut gelöst im Editor-Ruhezustand:** `TerrainCanvas3D` besitzt **keinen** dauerhaft laufenden Render-Loop-Timer. `_frame_timer` (`ui/viewport_3d.py:395–397`) ist `setSingleShot(True)` (Refresh-Rate-Coalescer in `update()`, Z. 1624–1635). `_fly_timer` (`Z. 601–603, 2663–2666, 2744–2745`) läuft ausschließlich bei gedrückten Bewegungstasten. Bei ruhender Maus und stehender Kamera gilt im Editor: **0 % GPU-Last**.
- **Kritische Laptop-Fallen:**
  1. **Playtest-Idle-Polling (30 FPS im Stillstand):** `_on_playtest_tick()` (`ui/viewport_3d.py:5852–5866`) feuert alle `16 ms` und triggert bei `nxt == prev` (stehender Spieler) alle 2 Ticks (**30 FPS dauerhaft!**) `self.canvas.update()`, sobald Gras oder Wasser aktiv ist. Auf Laptop-iGPUs laufen damit alle Shader + FBO-Readback ununterbrochen weiter, wenn der Nutzer kurz nicht steuert.
  2. **Stille Hover-Redraws ohne visuelle Änderung:**
     - `set_tool_overlay_mesh(None)` (`ui/viewport_3d.py:654–657`) ruft auch dann `self.update()` auf, wenn `tool_overlay` bereits leer war (`vertex_count == 0`).
     - `handle_vmf_canvas_hover_move_3d` (`ui/vmf_viewport_3d_controller.py:376`) ruft im VMF-`SELECT`/`DELETE`-Modus **bei jedem einzelnen `mouseMoveEvent`** `canvas.set_tool_overlay_mesh(None)` auf → jeder einzelne Maus-Pixel über der VMF-Ansicht löst ein komplettes 3D-GPU-Frame + FBO-Readback aus, obwohl sich nichts geändert hat!
  3. **Synchroner Offscreen-FBO-Readback (`fbo.toImage()` pro Frame):**  
     `TerrainCanvas3D._render_to_image()` (`ui/viewport_3d.py:1511–1535`) rendert in ein `QOpenGLFramebufferObject` (bewusste Architekturentscheidung gegen Wayland/KWin-EGL-Transparenz-Bugs) und kopiert das fertige Frame über `img = fbo.toImage()` (`glReadPixels` GPU→CPU-Stall + `QImage`-Allokation) zurück auf die CPU, gefolgt von `QPainter.drawImage(...)`. Bei `dpr = min(2.0, ...)` auf 2×-HiDPI-Laptop-Panels (z. B. `2560 × 1440` FBO = **14,7 MB/Frame**) wird der gesamte Shared-Memory-Bus pro Frame mehrfach belastet.
  4. **Latenter Code-Hinweis (nur vermerkt, kein Fix in Etappe 1):** In `_prepare_gl_frame()` (`ui/viewport_3d.py:1686–1687`) verweist `self._vis_overlay.paint(gl, q_mvp, ...)` auf ein lokal nicht definiertes `q_mvp` (nur aktiv, wenn `show_vis_blockers` im Prozeduralmodus eingeschaltet ist); wird in Etappe 2 bereinigt.

### 4.2 Draw-Call-, State- & Fragment-Shader-Disziplin

- **Bereits gut:** Hardware-Instancing (`GLPropInstanceCache` + `glDrawElementsInstanced`) ist für Props mit `> 1` Instanz vorhanden (`ui/viewport_3d_gl_passes.py:367–421`, `ui/gl_scene_3d.py:1066–1144`). Terrain, Horizon, Grass, Water, Skybox und Skybox-Bounds nutzen jeweils genau 1 Draw-Call; VMF-Brushes sind pro Material gebatcht (`GLVmfMaterialBatch`).
- **Verbleibende Engpässe pro Frame:**
  1. **Ungecachte `uniformLocation()`/`attributeLocation()`-Lookups:** ~60+ String-Lookups pro Frame in `ui/viewport_3d.py`, und sogar **innerhalb der inneren Submesh-Schleife** (`ui/viewport_3d_gl_passes.py:375–376` für `uTranslucent` und `uUnlit`).
  2. **Ein einziger globaler VAO (`self._vao`):** Jedes Submesh, jeder VMF-Material-Batch und jeder Overlay-Layer bindet in Python sämtliche VBO/IBO/Vertex-Attribute und `glVertexAttribDivisor`-States neu (~25–35 Python→Qt→GL-Calls pro Draw-Call → **3.500–6.000 Python→GL-Calls pro Frame** bei 40 Prop-Modellen + 60 VMF-Batches + Shadow-Pass).
  3. **Bis zu 7 getrennte `draw_mdl_prop_groups_3d`-Aufrufe pro Frame** (`ui/viewport_3d.py:1990–2005`), die jeweils den kompletten `PROP`-Shader inkl. ~25 Uniforms, Lightmap, Shadowmap und Accent-Lights neu binden; dazu doppeltes `by_skin`-Dict-Grouping in Python in Main- und Shadow-Pass sowie ungeinstanced Einzel-Draws für Cloud-Props (`ui/cloud_sea_3d.py:310–351`) und Singleton-Props.
  4. **Fehlendes CPU-Frustum-Culling** für VMF-Batches und Prop-Gruppen sowie deaktiviertes `GL_CULL_FACE` in fast allen Pässen (bis zu 2× Overdraw auf geschlossenen Meshes/Brushes).
  5. **iGPU-Fillrate-Druck durch Multi-Sample-Fragment-Shader:**
     - `TERRAIN_FRAG` (`ui/gl_scene_3d.py:185–310`): `sampleWorldTex` zieht bei `seamless == 1` oder steilen Hängen (`|n.z| < 0,72`) **6 Textur-Samples pro Layer** (3 Triplanar Near + 3 Macro) → bei 2 Main- + 2 Path-Layern + Splat + Light + Track + Overlay + **9× Shadow-PCF (`3×3` in `GLSL_SHADOW_SAMPLER`, `ui/gl_shadows_3d.py:126–131`)** = **bis zu 37 Textur-Fetches/Fragment**!
     - `VMF_MAT_FRAG` (`ui/gl_scene_3d.py:1436–1501`): bis zu **21 Textur-Fetches/Fragment** (2× 6 Triplanar-AntiTile + 9× PCF).
     - `DEFAULT_SHADOW_MAP_SIZE = 2048` (`GL_R32F`, 16 MB + Depth) ohne Laptop-/Interaktions-Preset (z. B. `1024 px` + 4-Tap-PCF / reduzierter FBO-DPR).

### 4.3 VBO- & Textur-Churn bei lokalen Edits

| Lokaler Edit | Aktuelles GPU-Upload-Verhalten | Reales Problem / Laptop-Kosten |
|---|---|---|
| **VMF-Entity-Drag / Gizmo-Drag** (`ui/viewport_3d_scene_sync.py:312` + `ui/gl_scene_3d.py:1098`) | Erstellt neues `dict` für `canvas._prop_instances_by_model` → ändert `id(groups_ref)` im Cache-Key `(id(groups_ref), model_path, skin)` | **100 % `GLPropInstanceCache`-Miss auf ALLE Prop-Modelle der Map** bei jedem einzelnen Maus-Drag-Tick + voller 2048² Shadow-Map-Re-Render! |
| **Prozedurales Live-Sculpting** (`ui/viewport_3d.py:745`, `ui/viewport_3d_vmf_mesh.py:348–352`, `ui/sculpt_controller_3d.py:606`) | `build_terrain_mesh` baut komplettes `513×513`-Mesh neu; `flush_canvas_uploads_3d` macht `vbo.allocate()` **und** `ibo.allocate()` (~14,7 MB via `.tobytes()`). `SculptController3D` rechnet alle Stroke-Punkte ab Anfang neu. | Unnötiger Voll-Re-Alloc von VBO **und unverändertem IBO** bei ~60 Hz + doppelte `.tobytes()`-RAM-Kopie + O(P)-Stroke-Wiederholung. |
| **Texture-Alpha-Painting** (`ui/viewport_3d.py:782` → `upload_2d_texture`, `ui/gl_scene_3d.py:902–913`) | `old_tex.destroy()` + `QImage(arr.data, ...).copy()` + komplette `1024×1024` RGBA-Textur-Neuallokation (4 MB) pro Pinsel-Tick | Zerstört/re-alloziert komplette GPU-Textur statt `glTexSubImage2D` auf das geänderte Pinsel-Rechteck! |
| **VMF-Live-Sculpt** (`ui/viewport_3d_vmf_mesh.py:513–526`) | Gut: In-Place `batch.vbo.write(0, buf.tobytes(), buf.nbytes)` ohne VTF-Reload. Aber: packt **alle** Displacement-Batches komplett von Offset `0..N` via `.tobytes()` (und fällt bei Quick-Hide/Visgroup auf Voll-`allocate()` zurück). | Verschiebt unveränderte Displacement-Tiles erneut über den Bus; RAM-Peak durch `.tobytes()`. |
| **Alle VBO-Uploads** (`ui/viewport_3d_vmf_mesh.py`, `ui/gl_scene_3d.py`) | Übergeben `arr.tobytes()` statt `VoidPtr(arr.ctypes.data)` (Zero-Copy bereits in `upload_skybox_cubemap`, `gl_scene_3d.py:963`). | Verdoppelt CPU-RAM-Peak und verursacht vermeidbare `memcpy`-Last bei jedem Upload. |

---

## 5. Fahrplan Etappe 2 — Viewport-Diät & Python-Quick-Wins (Vor Rust!)

Etappe 2 liefert den **sofort spürbarsten Laptop-Gewinn ohne Toolchain-Risiko**, respektiert alle High-Water-Mark-Ratchets (`ui/viewport_3d.py <= 6.073`, `ui/gl_scene_3d.py <= 1.676`) durch gezielte Hilfsmodule (`< 1.000` Z.) und bleibt 100 % deterministisch (`Preview = Export`):

### Paket 2A — Idle-, Hover- & Cache-Bugfixes (höchster ROI pro Zeile)
1. **No-Op-Hover-Redraw-Guard:** In `set_tool_overlay_mesh(None)` (`ui/viewport_3d.py:655`) kein `self.update()`, wenn `tool_overlay` bereits leer ist; `handle_vmf_canvas_hover_move_3d` aktualisiert nur bei echter Zustands-/Cursor-/Overlay-Änderung.
2. **Playtest-Idle-Drossel:** In `_on_playtest_tick()` bei `nxt == prev` nach 1,0 s Stillstand auf max. 5–10 Hz drosseln (oder im „Laptop / Low-Power“-Profil 0 Hz bei Stillstand) → sofortige Lüfter-Ruhe im Playtest-Pause-Zustand.
3. **VMF-`GLPropInstanceCache`-Stabilität (`100 % Miss`-Fix):** `canvas._prop_instances_by_model` in-place pro geändertem `model_path` aktualisieren (oder Cache-Key auf stabile Slot-ID + Content-Revision umstellen statt `id(groups_ref)`). Bei Einzel-Prop-Drag wird exakt **1** Modell-Instance-VBO per `vbo.write()` aktualisiert; Shadow-Map-Refresh während aktivem Drag gedrosselt (z. B. 10 Hz oder erst auf Release).
4. **Revision-gecachter `NonEntityPickIndex3D` (Core, `< 300` Z.):** Analog `core/scene/vmf_entity_pick_index.py` werden Structures, Instances, `.mprefab`-OBBs und Block-Volumes einmal pro `overlay_revision` in flache NumPy-Arrays kompiliert. Erwarteter Gewinn in Benchmark `2e`: **`659 ms → < 45 ms`** (> 14× schneller auf reinem Python/NumPy!).
5. **Latent-Bug bereinigen:** Verwaisten `_vis_overlay.paint(gl, q_mvp, ...)`-Aufruf aus `_prepare_gl_frame()` entfernen.

### Paket 2B — Partielles GPU-Streaming & Zero-Copy-Uploads
1. **Zero-Copy-Buffer-Uploads (`VoidPtr(arr.ctypes.data)`):** Eliminiert `.tobytes()`-Vollkopien in `viewport_3d_vmf_mesh.py` und `gl_scene_3d.py`.
2. **Partielles Terrain-VBO-Update beim Prozedural-Sculpt:** IBO nur bei geänderter Grid-Dimension allozieren (`StaticDraw`); beim Sculpt nur die geänderten Zeilen im Terrain-VBO per `vbo.write(byte_offset, ...)` patchen. `SculptController3D` nutzt inkrementelle `working_values` für `RAISE`/`LOWER`/`SMOOTH`.
3. **Partielles `glTexSubImage2D` beim Texture-Alpha-Painting:** Dirty-Rect statt `old_tex.destroy()` + 4-MB-Vollreupload.
4. **Dirty-Batch-Filter beim VMF-Live-Sculpt:** Nur jene `GLVmfMaterialBatch`-Einträge per `vbo.write()` aktualisieren, deren `source_side_ids` von `disp_eng` tatsächlich verändert wurden.

### Paket 2C — GL-State-Cache, Per-Mesh-VAOs & Laptop-Qualitätsprofil
1. **Uniform-/Attribute-Location-Cache (`ui/gl_program_cache.py`, `< 300` Z.):** Einmalige Location-Auflösung nach Shader-Link statt ~60+ String-Lookups/Frame (inkl. Submesh-Inner-Loop).
2. **Per-Submesh-/Per-Batch-VAOs & Instancing-Bereinigung:** Eigener `QOpenGLVertexArrayObject` pro `GLPropSubmesh` / `GLVmfMaterialBatch` reduziert Python→GL-Calls von ~4.000/Frame auf ~300–500/Frame; Cloud-Props und `by_skin`-Buckets werden vorab gruppiert statt pro Frame neu gebaut.
3. **Laptop-/iGPU-Qualitätsprofil (Auto-Detect oder Toggle in Viewport-Settings):**
   - **DPR-Cap (`1.0` statt `2.0` auf HiDPI-iGPUs):** 4× weniger Fragment-Pixel und 4× weniger `fbo.toImage()`-Readback-Bandbreite (3,7 MB statt 14,7 MB pro Frame), optional kombiniert mit Double-Buffered-PBO-Readback für 0-Stall-Pipeline auf Wayland/Linux & Windows.
   - **Adaptive Shadow-Map (`1024 px` + 4-Tap-PCF statt `2048 px` + 9-Tap-PCF)** und optionaler **Fast-Triplanar-Modus** (Single-Sample-Macro aus auf Flachhängen) → halbiert die Textur-Fetches in `TERRAIN_FRAG` & `VMF_MAT_FRAG` auf Intel UHD / AMD Vega iGPUs.
   - **Backface-Culling (`GL_CULL_FACE`)** für geschlossene Solid-Batches & Terrain (mit expliziter Ausnahme für `no_cull`-Foliage & VMF-Displacements).

---

## 6. Fahrplan Etappe 3 — Natives Rust-Modul `mapire_native` (`PyO3` + `maturin`)

### 6.1 Architektur-Leitprinzip: Coarse-Grained Buffer Boundary

```mermaid
flowchart LR
    PY_CORE["core/ (Pure Python + NumPy)"] --> BRIDGE["core/_native_bridge.py / source/_native_bridge.py"]
    PY_SRC["source/ (VTF, VMF, GLB, Studiomdl)"] --> BRIDGE
    BRIDGE -->|"MAPIRE_BACKEND=auto/native (Zero-Copy Buffer + GIL-Release)"| RUST["mapire_native (Rust + PyO3 abi3-py311)"]
    BRIDGE -->|"Fallback / Parity-Check (MAPIRE_BACKEND=python)"| PY_REF["Pure Python / NumPy Referenz"]
    RUST --> T1["textures: DXT1/DXT5/BGRA/PoT/SSBump"]
    RUST --> T2["spatial: NativeTriangleBVH + Batch-Queries"]
    RUST --> T3["geometry: Non-Uniform Mesh + Convexity + Solid-Faces"]
    RUST --> T4["vmf_scan: Byte-Span-Tokenizer + Visgroup-Patch"]
```

**Harte Entwurfsregeln für `mapire_native`:**
- **Maximal 4 breite, flache Buffer-Module** (`textures`, `spatial`, `geometry`, `vmf_scan`) — **niemals** tausende feingranulare Python-Objekt-Übergänge (`SceneObject`, `Point2D`, `Side` bleiben rein in Python!).
- **Zero-Copy-NumPy-Views (`rust-numpy` `PyReadonlyArray` / `IntoPyArray`):** Kontiguitäts-Check an der Grenze; Datenübergabe als flache `f32`/`f64`/`i32`/`u8`-Arrays oder `bytes`.
- **GIL-Release (`py.allow_threads(|| ...)`)** bei jedem Batch-Job (`>= 1 ms`), sodass Qt-UI-Event-Loop, Progress-Updates und Cancellations (`AtomicBool`-Cancel-Flag) auf Laptops butterweich bleiben.
- **Strikter Determinismus:** Kein `HashMap`-Iteration-Nondeterminismus (`BTreeMap` / sortierte Indizes), reproduzierbare Gleitkomma-Reduktionsreihenfolge (bei optionaler `rayon`-Parallelisierung feste deterministische Block-/Chunk-Partitions ohne Cross-Thread-Float-Akkumulation).
- **4-Schichten-Konformität (`tests/test_core_boundaries.py`):** `mapire_native` hat **null** Qt-, OpenGL-, `srctools`- oder Dateisystem-Abhängigkeiten und darf ausschließlich von `core/` und `source/` über die dünnen Bridge-Module importiert werden (`ui/` ruft `mapire_native` niemals direkt auf).

### 6.2 Die 4 Schnittstellen im Detail (inkl. `.glb`/Echt-Skalierungs-Synergie)

#### Schnittstelle 1 — `mapire_native.textures` *(Priorität 1 — größter RAM- & Speed-Hebel + Fundament für `.glb` Stufe B)*
- **Ersetzt/beschleunigt:** `source/skybox_2d.py::encode_dxt1`, `source/texture_synthesis.py::encode_vtf_dxt1_mipmapped` & `compute_ssbump_from_albedo`, `source/procedural_textures.py::encode_vtf_bgra8888_mipmapped` sowie die künftige `source/pbr_to_source_vmt.py` aus [`docs/glb_import_and_true_scaling_spec.md`](../glb_import_and_true_scaling_spec.md) (Schutz 3).
- **Breite Buffer-Signaturen:**
  - `encode_vtf_dxt1_mipmapped(rgb: uint8[H,W,3], flags: u32, lowres_max: u32 = 16) -> bytes`
  - `encode_vtf_dxt5_mipmapped(rgba: uint8[H,W,4], flags: u32, premul_alpha: bool = True, lowres_max: u32 = 16) -> bytes` *(neu für `.glb`-PBR-Alpha / `$phongexponenttexture`!)*
  - `encode_vtf_bgra8888_mipmapped(rgba: uint8[H,W,4], flags: u32) -> bytes`
  - `prepare_pbr_to_source(rgba: uint8[H,W,4], max_dim: u32, invert_green: bool, metallic_lift: f32) -> uint8[H2,W2,4]` *(PoT-Lanczos/Box-Resize + OpenGL→DirectX Normalmap `G' = 255 - G` in einem Pass)*
  - `compute_ssbump_from_albedo(rgb: uint8[H,W,3], strength: f32, ao_strength: f32, out_size: u32) -> uint8[S,S,3]`
- **Erwarteter Zielwert (2048×2048 DXT1):** `346 ms / 546 MB` → **`~18–30 ms` (Single-Thread) bzw. `~6–12 ms` (Parallel) bei `< 20 MB` Peak-RAM** (**~27× weniger RAM**, eliminiert 8-GB-Laptop-Paging komplett — auch für 4096×4096 Terrain-VTFs!).

#### Schnittstelle 2 — `mapire_native.spatial` *(Priorität 2 — BVH, Batch-Rays, AABB & OBB-Picking)*
- **Ersetzt/beschleunigt:** Internes Backend von `core/scene/bvh.py::TriangleBVH` & `bvh_composite.py::refit_triangle_bvh_vertex_z` sowie Batch-OBB-Abfragen für `NonEntityPickIndex3D` und 3D-Sightlines.
- **Breite Buffer-Signaturen:**
  - `class NativeTriangleBVH`: Konstruktor nimmt einmalig `(vertices: f32[V,3], indices: i32[T,3], kinds: u8[T], source_ids: i32[T], leaf_size: u32)`. Speichert BVH-Knoten cache-linear (`32 B/Node`) + SoA-Dreiecke im Rust-Heap (0 Python-`_BVHNode`-Objekte!).
  - `refit_vertex_z(new_z: f32[V]) -> tuple[NativeTriangleBVH, tuple[f32,f32,f32,f32] | None]` (unveränderliche Copy-on-Write-Semantik wie bisher).
  - `raycast_batch(origins: f32[N,3], dirs: f32[N,3], max_dist: f32, min_dist: f32, ignore_water: bool, max_z: Optional[f32], skip_ids: Optional[i32[K]], allow_ids: Optional[i32[K]]) -> tuple[i32[N], f32[N]]` (plus Single-Ray-Fastpath für Live-Hover ohne Array-Overhead).
  - `query_aabb_obstructions_batch(boxes: f32[N,6], ground_planes: f32[N,5], ...) -> uint8[N]` (Bitmaske: Bit 0 = solid, Bit 1 = water).
  - `sample_ground_batch(xy: f32[N,2], ref_z: f32[N], include_water: bool) -> tuple[i32[N], f32[N]]`
  - `pick_obbs_ray(origin: f32[3], dir: f32[3], obbs: f32[M,9], max_z: Optional[f32]) -> tuple[i32, f32]` (`[cx, cy, cz, yaw_rad, hx, hy, z_lo, z_hi, flags]`).
- **Erwarteter Zielwert (102k Tris):** BVH-Build `172 ms / 47 MB` → **`~12–20 ms / ~12 MB`**; 2.000 Raycasts `97 ms` → **`~3–6 ms`** (1,5–3 µs/Ray); 2.000 AABB-Checks `80 ms` → **`~2–5 ms`**.

#### Schnittstelle 3 — `mapire_native.geometry` *(Priorität 3 — VMF-Solid-Rekonstruktion + direktes Fundament für `.glb` & Echt-Skalierung)*
- **Ersetzt/beschleunigt:**
  - `source/vmf_scene/loader.py::_reconstruct_solid_faces` (gemessene ~25–30 % des VMF-Imports!).
  - Künftige `core/model_scaling.py` & `source/studiomdl_bake.py` (Stufe A aus `glb_import_and_true_scaling_spec.md` Schutz 1).
  - Künftige `core/collision_validation.py` & `source/glb_read.py` (Stufe B aus `glb_import_and_true_scaling_spec.md` Schutz 3 & 4).
- **Breite Buffer-Signaturen:**
  - `reconstruct_solids_batch(planes_3pt: f64[F,3,3], solid_face_offsets: u32[S+1]) -> tuple[f32[V,3], u32[T,3], i32[T]]` *(Halbraum-Schnitt + Winding + Triangulierung aller Brushes einer VMF in einem einzigen FFI-Aufruf)*
  - `transform_mesh_scale_normals(verts: f32[V,3], normals: f32[V,3], scale_xyz: (f32,f32,f32), gltf_to_source_hu: f32 = 0.0) -> tuple[f32[V,3], f32[V,3]]` *(Non-Uniform-Vertex-Skalierung + Inverse-Transpose-Normalen `(1/sx, 1/sy, 1/sz)` + Renormalisierung + optionaler Y-Up-Meter → Z-Up-HU-Basiswechsel)*
  - `audit_convex_collision_hulls(verts: f32[V,3], indices: u32[T,3], hull_tri_offsets: u32[H+1], max_hulls: u32 = 32) -> dict` *(exakte Konvexitätsprüfung gegen alle Halbräume, Winding-Fix, Degeneracy-Filter, Teile-Limit-Check `<= 32` und Konkavitäts-/Öffnungs-Metrik für den Import-Dialog)*
- **Erwarteter Zielwert:** `_reconstruct_solid_faces` `~500–800 ms` → **`~15–25 ms`**; `.glb`-Import-Audit & Non-Uniform-SMD-Transform für 50k-Vertex-Meshes in **`< 5 ms`**.

#### Schnittstelle 4 — `mapire_native.vmf_scan` *(Priorität 4 — Chirurgischer Span-Scanner statt riskantem `srctools`-Ersatz)*
- **Ersetzt/beschleunigt:** `source/vmf_scene/srctools_adapter.py::_tokenize_vmf_spans` & `ensure_world_solid_visgroups` (gemessene **~50 % der gesamten `export_vmf_with_overlay`-Laufzeit!**) sowie den Tokenizer in `source/vmf/raw_parser.py` (`3.049 ms` auf 7,8 MB VMF!).
- **Bewusst NICHT ersetzt:** `srctools` bleibt für FGD-/Entity-/Output-Semantik erhalten, sodass alle bestehenden Lossless-Roundtrip-Garantien unangetastet bleiben.
- **Breite Buffer-Signaturen:**
  - `tokenize_vmf_spans(vmf_utf8: bytes) -> tuple[uint8[K], uint32[K], uint32[K]]` *(Byte-Slice-Scanner mit exakten 1-basierten Zeilen-/Spalten-Offsets bei Bedarf)*
  - `patch_world_solid_visgroups(vmf_utf8: bytes, solid_id_to_visgroups: dict[int, list[int]]) -> bytes` *(Null-Allokations-Streaming-Patch über den exportierten VMF-Bytestrom)*
- **Erwarteter Zielwert:** `ensure_world_solid_visgroups` `~1.000 ms` → **`< 15 ms`** (Export-Gesamtzeit sinkt direkt von `1.788 ms` auf `~760 ms` bzw. ~2,3× schneller!); `parse_vmf_text` `3.049 ms / 213 MB` → **`< 60 ms / ~25 MB`**.

### 6.3 Bewusst in Python/NumPy verbleibend (Anti-Overengineering)

Folgende Bereiche zeigen in der Baseline keinen Rust-ROI oder tragen komplexe Spiel-/UI-Logik:
- `core/terrain/generator.py` (`87 ms`), `core/analysis/slope_band.py` (`13 ms`), `core/analysis/terrain_analyzer.py` (`17 ms`), `core/analysis/rush_timing.py` (`59 ms`), `.mapire.json`-Sidecar (`2,2 ms`) und `VmfDisplacementEngine.apply_brush` (`1,1 ms`).
- `core/props.py` (`155 ms`) ist stark von Empires-Biom-/Clearance-Regeln durchzogen; hier lohnt bei Bedarf zuerst ein leichtes Python-Spatial-Grid statt FFI-Duplikation.

---

## 7. Dual-Backend Parity-Gate (100 % Determinismus & Legacy-Schutz)

Während der gesamten Etappe-3-Migration bleiben die bisherigen Python-/NumPy-Implementierungen als **verbindliche Referenz-Orakel** erhalten:

1. **Einheitliche Backend-Steuerung (`core/_native_bridge.py` & `source/_native_bridge.py`):**
   - Umgebungsvariable `MAPIRE_BACKEND`:
     - `auto` *(Default)*: lädt `mapire_native` wenn installiert, sonst lautloser sauberer Fallback auf Python-Referenz (mit sichtbarem Hinweis im `--doctor`/Diagnose-Output).
     - `native`: erzwingt `mapire_native` (wirft `ImportError`, falls nicht vorhanden — Pflicht in Release-Smoke & Native-CI!).
     - `python`: erzwingt reine Python-Referenz (Pflicht für Regression-Checks & Dev-Umgebungen ohne Rust).
2. **Automatisiertes `pytest`-Parity-Gate (`tests/test_native_parity.py`):**
   - Läuft automatisch in jedem CI-Run, sobald das `mapire_native`-Wheel installiert ist, und vergleicht **Rust vs. Python im selben Prozess**:
     - **VTF (`textures`):** Exakte VTF-v7.2-Header-Bytes (80 B), exakte Low-Res-Thumbnail-Dimensionen, bit-identischer Determinismus (`encode(x) == encode(x)` über wiederholte Aufrufe und Threads), sowie pixelgenauer DXT1/DXT5/BGRA-Abgleich (`max |RGB_diff| <= 1` gegen Python-Referenz wegen IEEE-FMA-Rundung; `max |Alpha_diff| == 0` bei BGRA8888; strukturelle Lesbarkeit durch `source/vtf_read.py`).
     - **BVH & Queries (`spatial`):** `NativeTriangleBVH` vs. `TriangleBVH` auf 500 deterministischen Strahlen, AABBs, Multi-Level-Ground-Samples und Z-Refit-Stufen (inkl. `test_engine_perf_invalidation_and_split_bvh.py`-Paritäts-Helper): identische `source_id`, `surface_kind`, `solid_blocked`/`water_blocked`, `|t_rust - t_py| <= 1e-4 HU`.
     - **Geometrie (`geometry`):** Exakte Normalen-Länge `1.0 ± 1e-6`, identische Flächen-Windings und Convex-Hull-Audit-Flags auf validen, invertierten, degenerierten und konkaven Test-Meshes.
     - **VMF-Scan (`vmf_scan`):** **100 % SHA-256-Byte-Identität** zwischen Rust- und Python-Output von `ensure_world_solid_visgroups` und identische Token-Spans zu `parse_vmf_text`.
3. **Schutz bestehender Kern-Invarianten:**
   - Alle bestehenden Tests (`tests/test_offline_invariants.py`, `tests/test_core_boundaries.py`, `tests/test_windows_ci_guard.py`, `tests/test_vmf_roundtrip.py`, `tests/test_terrain_materials.py`) laufen **einmal mit `MAPIRE_BACKEND=native`** und im Parity-Modul zusätzlich gegen `python` — Legacy-`.project.json`- und `.mapire.json`-Digests bleiben zu 100 % unverändert.

---

## 8. Grünes CI- & Packaging-Konzept (Windows + Linux AppImage)

Ziel: Die bestehende grüne GitHub-CI (`.github/workflows/build.yml`), `build_exe.py`, `mapire.spec`, `build_appimage.py`, `terrain.ps1` und `terrain.sh` nahtlos erweitern — **ohne Endnutzer-Abhängigkeiten** und **ohne Rust-Installation auf Test-Shards oder beim User**.

### 8.1 Crate- & ABI-Design (`native/mapire_native/`)

- **Verzeichnis:** `native/mapire_native/` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml` mit `build-backend = "maturin"`).
- **Python Limited API (`abi3-py311`):**
  - `pyo3 = { version = "0.24", features = ["extension-module", "abi3-py311"] }` (kompatibel mit `requires-python = ">=3.11"` in `pyproject.toml`).
  - Vorteil: **Genau 1 Wheel pro OS/Architektur** (`cp311-abi3-win_amd64.whl` und `cp311-abi3-manylinux_2_35_x86_64.whl`) funktioniert ohne Neukompilierung auf Python 3.11, 3.12 (CI), 3.13 und 3.14 (Dev)!
- **Kompaktes Release-Profil:** `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`, `opt-level = 3` → kompaktes Binary (~400–800 KB), kein UPX (erhält saubere Windows-Defender-Reputation aus `mapire.spec:180`).
- **Windows- & Linux-System-Libs:** Reine Rust-Standardbibliothek + `numpy` + `rayon` (optional) → verlinkt unter Linux **nur** gegen `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` (alle bereits in `build_appimage.py::EXCLUDED_HOST_LIB_PREFIXES` enthalten — **kein** `libstdc++`, **null** Mesa-DRI-Konflikte!).

### 8.2 GitHub-Actions-Integration (`.github/workflows/build.yml`)

```mermaid
flowchart TD
    NW["build-native-wheels (Windows MSVC + Linux Ubuntu 22.04 Container)"] --> SMOKE["smoke (ubuntu + windows, MAPIRE_BACKEND=native)"]
    NW --> TEST["test (4 Shards x 2 OS, inkl. test_native_parity.py)"]
    SMOKE --> BW["build-windows (PyInstaller onedir + Portable ZIP + Inno Setup)"]
    TEST --> BW
    NW --> BW
    SMOKE --> BL["build-linux-appimage (Ubuntu 22.04 Container -> glibc 2.35)"]
    TEST --> BL
    NW --> BL
    BW --> REL["release (GitHub Release + SHA256SUMS.txt)"]
    BL --> REL
```

1. **Neuer schlanker Vorlauf-Job `build-native-wheels` (~30–60 s mit `Swatinem/rust-cache@v2`):**
   - **Windows (`windows-latest`):** `dtolnay/rust-toolchain@stable` (MSVC-Target), `uv tool run maturin build --release -m native/mapire_native/Cargo.toml --out dist-wheels`.
   - **Linux (`ubuntu-latest` → `ubuntu:22.04`-Container, exakt wie `build-linux-appimage`!):** Baut das Linux-Wheel gegen **glibc 2.35** (prüft anschließend per `readelf -V`, dass kein Symbol `> GLIBC_2.35` existiert!).
   - Lädt beide `.whl`-Dateien als Workflow-Artifact `mapire-native-wheels` hoch.
2. **Downstream-Jobs (`smoke`, `test`, `build-windows`, `build-linux-appimage`) bleiben schnell & einfach:**
   - Laden `mapire-native-wheels` herunter und installieren das passende Wheel per `uv pip install dist-wheels/mapire_native-*.whl` direkt nach `config/requirements.txt` — **kein `rustc`/`cargo` in den 8 Test-Shards oder im AppImage-Build nötig!**
   - `smoke` prüft zusätzlich `MAPIRE_REQUIRE_NATIVE=1 python -m tools.release_smoke` und `MAPIRE_REQUIRE_NATIVE=1 python -m ui --smoke-check`.
3. **PyInstaller (`mapire.spec`) & AppImage (`build_appimage.py`):**
   - `mapire.spec` sammelt `mapire_native` analog `srctools` über `collect_dynamic_libs("mapire_native")` + `hiddenimports += ["mapire_native"]` (mit sicherem `try/except`, falls lokal ohne Native-Wheel gebaut wird — in CI erzwingt ein Assert-Check, dass `mapire_native*.pyd`/`.so` wirklich im Bundle liegt!).
   - `build_appimage.py` übernimmt die `.so` automatisch aus `dist/Mapire/_internal/` in `Mapire.AppDir`, verifiziert `APPIMAGE_EXTRACT_AND_RUN=1 MAPIRE_REQUIRE_NATIVE=1 ... --smoke-check` auf Ubuntu 24.04.
4. **Lokale Entwickler-Skripte (`terrain.ps1` & `terrain.sh`):**
   - Endnutzer-Install (`.\terrain.ps1 -Setup` / `./terrain.sh --setup`) bleibt **zu 100 % funktionsfähig ohne Rust** (Pure-Python-Fallback greift transparent).
   - Optionaler Entwickler-Switch (`.\terrain.ps1 -BuildNative` / `./terrain.sh --build-native`) führt `maturin develop --release` in `.venv` aus, wenn `cargo` vorhanden ist.
   - `tests/test_windows_ci_guard.py` bleibt vollständig grün (keine neuen `win32`-Skips, alle neuen Dateien UTF-8 + LF/CRLF via `.gitattributes`).

---

## 9. Empfohlene Gesamt-Reihenfolge & Abnahme-Gates

| Phase | Umfang | Konkretes Mess-/Abnahme-Gate |
|---|---|---|
| **Etappe 1 (abgeschlossen)** | `tools/bench_hotspots.py` + Viewport-Audit + dieser Blueprint | Vollständige Baseline-Zahlen (ms & Peak-RAM), 0 Produktivcode-Änderungen, volle Testsuite + `graphify update` grün. |
| **Etappe 2 (Viewport-Diät + Python-Quick-Wins)** | Paket 2A (Hover-No-Op, Playtest-Idle, `GLPropInstanceCache`-Fix, `NonEntityPickIndex3D`) → 2B (Zero-Copy-`VoidPtr`, partielles Terrain-/Splat-/VMF-VBO-Update) → 2C (Location-Cache, VAOs, Laptop-DPR/Shadow-Profil) | Benchmark `2e`: **`659 ms → < 50 ms`**; 0 % GPU-Redraw bei VMF-Hover ohne Änderung; 0 % `GLPropInstanceCache`-Voll-Invalidierung bei Einzel-Prop-Drag; visuelle Parität per `tools.render_visual_qa` bestätigt; alle Ratchets in `test_core_boundaries.py` grün. |
| **Etappe 3a (`mapire_native` Foundation + `textures`)** | `native/mapire_native/` + `maturin` CI-Wheel-Pipeline + `textures`-Modul (DXT1, DXT5, BGRA8888, PoT/Normal-G-Invert, SSBump) + `test_native_parity.py` | Benchmark `5a` (2048² DXT1): **`346 ms / 546 MB → < 35 ms / < 25 MB`**; Windows-CI (Portable + Setup) & Linux-AppImage (glibc 2.35) komplett grün mit `MAPIRE_REQUIRE_NATIVE=1`. |
| **Etappe 3b (`spatial` + `geometry` + `vmf_scan`)** | `NativeTriangleBVH` + Batch-Ray/AABB/OBB + `reconstruct_solids_batch` + `transform_mesh_scale_normals` + `audit_convex_collision_hulls` + `patch_world_solid_visgroups` | Benchmark `2a/2b` **`< 25 ms`**, `2c` **`< 10 ms`**, `4a` **`< 900 ms`**, `4c` **`< 800 ms`**, `4d` **`< 80 ms`**; 100 % Parity-Gate grün. |
| **Ausbaustufe `.glb` & Echt-Skalierung (Stufen A → B → C)** | Gemäß [`docs/glb_import_and_true_scaling_spec.md`](../glb_import_and_true_scaling_spec.md) direkt auf dem schnellen, RAM-sparsamen Fundament aus Etappe 2 + 3 | `.glb`-PBR-Import (DXT1/DXT5 + Normalmap-Invert + Konvexitäts-Audit + Non-Uniform-Skalierung) läuft auf 8-GB-Laptops ohne UI-Hänger und ohne RAM-Spitzen. |
