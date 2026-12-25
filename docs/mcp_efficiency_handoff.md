# Handoff — Mapire MCP Efficiency & Capability Roadmap (Pakete A, B & C — ABGESCHLOSSEN)

**Stand:** 2026-12-16 · **Branch:** `wip/mountain-fortress` · **HEAD nach Paket C:** `8d2d86c`

---

## 1. Abgeschlossen — Pakete A, B & C (Performance, Workflow-Booster, Protokoll-Reife & Live/Headless-Parität)

Vollständig umgesetzt, inkrementell committed und mit `.venv/bin/python -m tools.fast_check --full` verifiziert (**2.428 passed, 12 skipped**, `tools.release_smoke` PASS, `python -m ui --smoke-check` PASS, `graphify update .` aktuell):

### Paket A (Performance & Token-Diät)
| Commit | Inhalt |
| :--- | :--- |
| `312ad7e` | `StudioSessionManifest.game_dir` (Live-`game_dir` statt Headless-Fallback), `BridgeConnectionClient` (persistenter Loopback-TCP-Socket mit `TCP_NODELAY`, Pre-Send-Staleness-Check, sicherer Reconnect nur ohne Doppel-Writes) & `LiveSessionCache` (Dir-`mtime`/TTL-Cache + PID-Check) |
| `23a35ee` | Kompaktes `< 6 KB`-Receipt für `mapire_focus_or_select` (`build_compact_focus_receipt`, `include_geometry_lists=False`), Zero-SHA1-Inventar-Zähler (`summarize_vmf_inventory_counts` / `summarize_procedural_inventory_counts`) für Default-`compact_inline` ohne `_inventory_items` über TCP, Snapshot-Revision-Cache-Wiederverwendung (`_cached_scene_key`/`_cached_revisions`), `metadata_only=True` für Live-Katalog-Enrichment & 0-TCP-Kurzschluss für `mapire://catalog/zones` |
| `2282ffb` | Lazy-Initialisierung von `WarmMapireSession` im `MapireMcpRouter` (`has_headless_session` bleibt im Live-GUI-Betrieb `False`, kompatible `session`/`_session`-Properties), leichtgewichtiger Live-`MprefabLibraryService`, Cross-Platform-Temp-Capture-Ringpuffer (`prune_temp_capture_dirs`, max. 16 Auto-Ordner) & sofortiges Aufräumen der Zwischen-Panels in `live_render_visual_sheet` |
| `9fe007d` | Vollständige Regressionstests in [`tests/test_mcp_transport_efficiency.py`](../tests/test_mcp_transport_efficiency.py) |

### Paket B (Agent-Workflow-Booster & Roundtrip-Reduktion)
| Commit | Inhalt |
| :--- | :--- |
| `e42ff42` | `mapire_sample_surface`: Pure-Core-Modul [`core/agent_surface_query.py`](../core/agent_surface_query.py) für bis zu 128 XY-Punkte (inkl. Multi-Layer/`ref_z`, Normalen, Slope, Material, Sektor, `base_solid_id`/`brush_id`) & bis zu 64 3D-Raycasts (`target_hu`-LOS & `direction`+`max_dist_hu`) über VMF `CompositeBVH` & Prozedural `HeightField`/`ConvexBrush`; geroutet über neue `< 1.000`-Z.-Module [`ui/studio_live_query_ops.py`](../ui/studio_live_query_ops.py) & [`tools/mcp_query_ops.py`](../tools/mcp_query_ops.py) |
| `3f99dbe` | `mapire://scene/objects`: Pure-Core-Modul [`core/agent_scene_query.py`](../core/agent_scene_query.py) + erweiterte `ResourceUriParams` (`ids`, `classname`, `kind`, `q`, `detail=compact|full`, `limit`) mit exakten `ConvexBrush`-Faces/UVs/Materials, `BrushEntity`-KVs/I/O, Point-Entity-Connections, opt-in `base_solid`, Auto-Full (`<= 8` Treffer) & `< 6 KB`-Compact-Budget |
| `bf3db79` | `mapire_history`: 1..10-Step-`undo`/`redo`, `list_checkpoints` und nicht-destruktiver `restore_checkpoint` als 1 atomarer Undo-Schritt (VMF & Prozedural, Original-`.vmf` unberührt), Cross-Platform-Checkpoint-Discovery in [`core/scene/overlay_history.py`](../core/scene/overlay_history.py) & `WRITE_BRIDGE_METHODS`-`[Lock]`/Active-Drag-Guard |
| `0062d90` | Opt-in native MCP-Image-Blöcke (`return_inline_images`, `image_format: "jpeg"|"png"`, `jpeg_quality: 82`) in [`tools/mapire_mcp.py`](../tools/mapire_mcp.py) (`.pop("_inline_images")` vor JSON/`structuredContent`, 0 Bytes bei Hash-Gate-`unchanged: True`), `ref`/`sector`-Kamera-Targets in Live & Headless sowie `capture_views` (inkl. `focus_touched`) auf `mapire_apply_scene_batch` |
| `0c512b0` | Vollständige Headless-, Live-TCP-, Lock-Gate- & Protokoll-Testsuite in [`tests/test_mcp_workflow_boosters.py`](../tests/test_mcp_workflow_boosters.py) (+ Fix für `EntityOutputEntry.params`/`times` & nullable `Base.radius_hu`) |
| `f07da24` | Verhaltensneutraler Areaportal- & Sealing-Material-Fast-Path in [`core/voxel_seal_grid.py`](../core/voxel_seal_grid.py) (senkt `mapire_run_studio_guardians` von `~2,9 ms` auf `~1,0 ms`) |

### Paket C (MCP-Protokoll-Reife, Live/Headless-Parität & Non-Blocking Heavy Ops)
| Commit | Inhalt |
| :--- | :--- |
| `990152c` | Neues Modul [`tools/mcp_prompts.py`](../tools/mcp_prompts.py) (`SERVER_INSTRUCTIONS` für `initialize.instructions` + 4 Workflow-Prompts `blank_vmf_hammer_workflow`, `clean_canvas_alpine_stage`, `leak_and_vis_triage`, `io_and_clearance_audit`), `prompts`-Capability + `prompts/list`/`prompts/get`, MCP-Tool-Annotations (`readOnlyHint`/`destructiveHint`/`idempotentHint`/`openWorldHint`) auf allen 20 Tools, vollständige `RESOURCE_TEMPLATES` (`tag`/`detail`/`limit` + `mapire://scene/objects?...`), abwärtskompatibler `payload_mode` (`dual`/`text_only`/`compact_text`) & `mode`-Enum (`open|generate|promote|clean_canvas|blank_vmf`) auf `mapire_load_or_generate` |
| `bffb62b` | Neues Modul [`tools/mcp_parity_ops.py`](../tools/mcp_parity_ops.py): Off-GUI isolierter VBSP/VVIS/VRAD-Compile für Live-`mapire_audit_and_compile(run_compile=True)` aus Zero-Disk-I/O-In-RAM-Snapshot (VMF-Overlay & Procedural, 0 GUI-Freeze), Off-GUI-FGD-Schema-Guardian für Live-`mapire_apply_scene_batch(..., run_guardians=True)` (Commit, `dry_run` & Rollback) sowie Headless-`vmf_overlay`-Rendering (OpenGL 3.3 FBO + CPU-Fallback) für `mapire_capture_live_views` und `mapire_render_visual_sheet` |
| `eb7a934` | Off-GUI-`.glb`→`.mprefab`-Kompilierung & `audit_only`-Prüfung im MCP-Worker-Prozess ([`tools/mcp_glb_ops.py`](../tools/mcp_glb_ops.py) + `live_register_precompiled_glb_mprefab` in [`ui/studio_live_query_ops.py`](../ui/studio_live_query_ops.py)) für `mapire_import_glb`, `mapire_place_or_hot_reload_mprefab` und `mapire_apply_scene_batch` (0 StudioMDL auf dem Qt-Main-Thread, `[Lock]`-Gate erhalten) sowie thread-sichere periodische MCP-`notifications/progress`-Frames bei `_meta.progressToken` auf `HEAVY_BAKE_OR_COMPILE`-Calls in [`tools/mapire_mcp.py`](../tools/mapire_mcp.py) |
| `8d2d86c` | Vollständige Paket-C-Regressionssuite in [`tests/test_mcp_protocol_parity.py`](../tests/test_mcp_protocol_parity.py) + `compiled_off_gui`-Preservation in [`tools/mcp_delta_tracker.py`](../tools/mcp_delta_tracker.py) |

---

## 2. Zeilen- & Schicht-Ratschen (Verifizierter Stand nach Paket C)

Alle MCP- & Bridge-Module bleiben strikt unter den harten Ratschen aus [`tests/test_core_boundaries.py`](../tests/test_core_boundaries.py):

| Datei | Aktuell | Limit | Status |
| :--- | ---: | ---: | :--- |
| `tools/mcp_router.py` | **812** | `<= 820` | PASS (8 Z. frei) |
| `tools/mcp_warm_session.py` | **994** | `< 1000` | PASS (3 Z. reduziert) |
| `tools/mcp_router_headless.py` | **894** | `< 1000` | PASS |
| `tools/mcp_parity_ops.py` | **423** | `< 1000` | PASS (neu in C2/C3) |
| `tools/mcp_prompts.py` | **203** | `< 1000` | PASS (neu in C1) |
| `tools/mcp_glb_ops.py` | **422** | `< 1000` | PASS |
| `tools/mcp_visual_renderer.py` | **562** | `< 1000` | PASS |
| `tools/mapire_mcp.py` | **478** | `< 800` | PASS |
| `tools/mcp_schemas.py` | **748** | `< 1000` | PASS |
| `ui/studio_live_bridge.py` | **873** | `< 1000` | PASS |
| `ui/studio_live_bridge_handlers.py` | **987** | `< 1000` | PASS |
| `ui/studio_live_bridge_ops.py` | **995** | `< 1000` | PASS (unverändert) |
| `ui/studio_live_query_ops.py` | **579** | `< 1000` | PASS |

**Schichtgrenzen bleiben zwingend:**
- `core/`: kein `PySide6`, kein OpenGL, kein `srctools`, kein `source/`/`ui/`/`tools/`.
- `ui/`: kein direktes `source.*`, kein `tools.*`, kein `srctools`, kein synchrones VPK/VMF/Compile-Disk-I/O auf dem Qt-Main-Thread.
- Windows & Linux kompatibel (`pathlib.Path`, `encoding="utf-8"`, keine POSIX-only-Annahmen).

---

## 3. Fahrplan — Paket B (ERLEDIGT — siehe Abschnitt 1)

Alle Teilpunkte **B1–B4** (`mapire_sample_surface`, `mapire://scene/objects`, `mapire_history`, opt-in native MCP-Image-Blöcke + `ref`/`sector`-Kamera-Targets + Batch-`capture_views`) sind vollständig umgesetzt und verifiziert.

---

## 4. Fahrplan — Paket C (ERLEDIGT — siehe Abschnitt 1)

Alle Teilpunkte **C1–C3** (MCP-Protokoll-Härtung, Live/Headless-Parität und Non-Blocking Heavy Ops inkl. Off-GUI-GLB-Compile & `notifications/progress`) sind vollständig umgesetzt und verifiziert.
