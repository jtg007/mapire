---
name: mapire-live-architect
description: Fast-Lane MCP workflow for live Mapire map architecture and editing with zero source-code reads, zero ad-hoc VMF/JSON shell parsers, and zero temporary generator scripts.
---

# Mapire Live Architect — Fast-Lane Workflow

Use this skill for **every** live map building, layout rework, terrain grading, brush modeling, entity I/O, or visual verification task against a Mapire scene (`live_gui` or `headless_warm`).

## Golden Rule (Non-Negotiable)

- **0 source-code reads** inside `core/`, `ui/`, `source/`, or `tools/` to learn op schemas, UV math, or shader behavior.
- **0 ad-hoc shell parsers** (`python`, `jq`, `grep`, `awk`) against `.vmf`, `.mapire.json`, `.vtf`, or `.vmt` files — and **never** write ad-hoc Python one-liners guessing internal Mapire class/attribute names (`VmfOverlayDocument`, `VmfAuditReport`, `srctools.VMF`, etc.). Even when a running Studio GUI predates recent code commits, call the official MCP tools directly with `execution_mode="headless"` (and ask the user to restart Studio before GUI Compile & Play).
- **0 temporary generator scripts** (`gen_*.py`, `build_*.py`, etc.) in the repository root or scratch dirs.
- **Never** touch `saves/` directly or overwrite the original `.vmf`; all live edits go through MCP tools and atomic checkpoints.
- **Zero-Manual-Export Rule:** Never ask the user to click *Export VMF* or *Open* manually! If `bridge.scene_mode == "procedural"` (or `workflow == "procedural"`), switch the live Studio window yourself with `mapire_load_or_generate(promote_current=True, target_mode="vmf_overlay", strip_auto_dressing=True)` (camera pose is preserved automatically) — or let `mapire_apply_scene_batch(..., auto_promote_vmf=True)` auto-promote on the first VMF op.
- **Clean Hand-Built Outdoor Start (`clean_canvas=True`):** For scratch outdoor displacement maps, call `mapire_load_or_generate(clean_canvas=True, target_mode="vmf_overlay", map_name="<stem>", atmosphere="alpine_moon_env")` to open a sealed `24,576 × 24,576 HU` Power-3 displacement stage (`1,024` tiles, valid 3D skybox, `emp_info_params`, kill trigger, 2 test spawns) with **0 auto-trees, 0 auto-roads, and 0 random props**.
- **True Hammer-Void Start From 0 (`blank_vmf=True`):** For Urban/CQB/Indoor/Hybrid maps built from 0 in strict Hammer order, call `mapire_load_or_generate(blank_vmf=True, map_name="<stem>", structural_grid_hu=16)` (supports `16`, `32`, `64` HU; writes a persistent `.vmf` + `.mapire.json` sidecar; refuses silent overwrite unless `overwrite=True`). Build in strict Hammer order:
  1. **Structural Greybox (`worldspawn` on grid):** Floor, outer walls, and `tools/toolsskybox` ceiling (auto-snapped to `structural_grid_hu`, 90° angles enforced; dynamic `effective_bounds_hu` & Empires overview auto-grow). Note: Leak Radar reports `NO_ENTITIES` (`seal_verified=false`) until at least one interior entity is placed.
  2. **Seal Check + Gameplay & Lighting:** Place `emp_info_params`, team spawns, lighting (`set_atmosphere` with `farz >= 49152` + interior lights) -> verify `mapire_run_studio_guardians` returns `leak_radar.code == "SEALED_OK"` and `seal_verified == true`.
  3. **Detail Architecture & I/O:** `func_detail` brushes (freely rotatable), doors/triggers, `.mprefab`s, `simulate_io_scenario`, and clearance probes.
  4. **VIS Optimization & Polish:** `place_vis_helper` (`hint_plane`, `vis_blocker`, `func_viscluster`), `auto_place_atmosphere_nodes`, `optimize_brush_lightmap_scales`, and compile verification (`mapire_audit_and_compile`).

Everything you need is served directly in `< 5 ms` and `< 6 KB` over Mapire MCP resources and transactional batch dry-runs.

## Interactive Director Cadence (Staged Live Collaboration)

Never run a 15-minute monolithic blind build. Work in **crisp, visible ~15–30 s live build stages**, saving a named checkpoint (`save_checkpoint="<stage_label>"`) and showing a live screenshot (`mapire_capture_live_views(in_game=True, preset="fast_agent")`) for a quick user check between stages:
1. **Stage 1 — Geology & Valleys:** `clean_canvas` or auto-promote (`strip_auto_dressing=True`), sculpt plateaus/basins/graded corridors -> live screenshot + checkpoint (`stage1_geology`) -> user check.
2. **Stage 2 — Bridges, Tunnels & Primary Architecture:** Major structures, blast-gate portals, convex blockouts, and clearance probes -> live screenshot + checkpoint (`stage2_architecture`) -> user check.
3. **Stage 3 — Gameplay & Seeder I/O:** Command vehicles/spawns, resource nodes, capture flags, doors/relays, and `simulate_io_scenario` -> live screenshot + checkpoint (`stage3_gameplay_io`) -> user check.
4. **Stage 4 — Lighting, Atmosphere & Dressing:** Curated lighting, sky/fog polish, decals, and hand-placed props/foliage -> HD contact sheet + final checkpoint (`stage4_lighting_polish`).

## Mandatory 4-Phase Fast-Lane Loop

### 1. Orient & Auto-Promote in 1 Turn (Zero Disk Parsing, `< 6 KB` each)
Read live state, topology, and self-describing catalogs exclusively via MCP:
- `mapire_get_live_context` — active workflow (`vmf_overlay`/`procedural`), `scene_revision`, camera, selection, chalk annotations, dirty state. If `procedural`, immediately promote via `mapire_load_or_generate(promote_current=True, target_mode="vmf_overlay", strip_auto_dressing=True)` before VMF work.
- `mapire://scene/topology` (`?include=skybox,elevation,gates,prefabs,markers,spawns,resources,roads&q=...`) — exact `skybox_bounds_hu`, `max_safe_z_hu = z_max - 256`, active `kill_trigger_z_bands`, compact `16×16` terrain Z/slope grid, and filtered vertex-free shortlists (`H1..H8`, gates, prefabs, spawns, resource points, road corridors).
- `mapire://catalog/batch_ops` (`?q=<op_or_recipe>` for full schema) — authoritative list of every batch op, `build_recipes`, units (`HU`, `deg`, `px`), `uv_modes`, and 1-line examples.
- `mapire://catalog/entities?q=...`, `mapire://catalog/materials?q=...`, `mapire://catalog/props?q=...`, `mapire://catalog/mprefabs?q=...` — live FGD schemas, VPK/custom materials, audited safe props, and `.mprefab` library.

### 2. Draft & Verify Transactionally (`dry_run=True`)
Before mutating the scene, validate geometry, terrain slope, guardians, clearance, and I/O in **one** zero-residue call:
```json
{
  "tool": "mapire_apply_scene_batch",
  "arguments": {
    "dry_run": true,
    "run_guardians": true,
    "rollback_on_new_leaks_or_splitters": true,
    "clearance_probes": [
      {"label": "portal_mouth", "origin_hu": [0, 0, 256], "yaw_deg": 90, "vehicle": "nf_heavy"}
    ],
    "simulate_io_scenario": {
      "stimuli": [{"at_sec": 0.0, "event": "fire_input", "target": "gate_unlock_relay", "input": "Trigger"}],
      "assertions": [{"target": "gate_door_left", "field": "state", "equals": "open"}]
    },
    "operations": ["..."]
  }
}
```
- `dry_run=True` guarantees **100 % rollback** (`scene_revision` and `has_unsaved_changes` stay unchanged).
- Inspect `validation_errors`, `elevation_deltas`, `guardian_deltas`, `clearance_probes`, and `io_simulation`; iterate until `ok == true` and `total_issues == 0`.

### 3. Commit Atomically + Checkpoint (`dry_run=False`)
Apply the verified batch as **1 atomic `Ctrl+Z` Undo step** and persist a named snapshot:
- Call `mapire_apply_scene_batch` with `dry_run=False`, `run_guardians=True`, `rollback_on_new_leaks_or_splitters=True`, `save_checkpoint="<milestone_label>"`.
- If checking standalone later, call `mapire_run_studio_guardians(compact_inline=True)` (default `< 6 KB`; pass `full_report=True` only when investigating a specific finding).

### 4. Inspect Visually in Empires In-Game Mode
- Call `mapire_focus_or_select` + `mapire_capture_live_views(in_game=True, preset="fast_agent")` (or `"hd"` for final contact sheets) to verify silhouettes, UV alignment, and clearances without editor tool-volume clutter.

## Built-In Fast-Lane Primitives (Use Instead of Hand-Coding)

- **Declarative Brush UV Modes** (`create_convex_brush`, `update_convex_brush`, `wrap_brush_face_uv`):
  - `uv_mode="world_wrap"` — seamless 2D world/edge wrapping for formwork walls and slabs.
  - `uv_mode="fit_1d_bottom"` (`tex_height_px=1024`) — pins VTF bottom edge (`V=1.0`, frost plinth / blastdoor hazard stripe) to `face_z_min` and top (`V=0.0`) to `face_z_max` identically in OpenGL 3.3 and `vbsp.exe`.
  - `uv_mode="fit_1d_top"` / `"fit_1d_full"` — exact 1× band fit for cornices, lintels, and `trim_01`.
- **4-Way Symmetry & Intra-Batch BVH Sync:** Pass `symmetry_mode="none"|"point_180"|"mirror_x"|"mirror_y"` consistently across terrain, `ConvexBrush` (outward winding flipped automatically — 0 inside-out solids), `func_door` (`movedir` mirrored), `expand_recipe`, `place_entity`, `place_mprefab` (live GL+`.phy` autoload, never beige fallback boxes), and spline overlays. Terrain mutations refresh the BVH mid-batch so `drop_to_ground=True` snaps to post-sculpt Z while explicit non-zero `origin[2]` is preserved.
- **Mountain Terrain, Erosion & Stitching Ops** (Power-3 VMF displacements with `0.000 HU` seam stitching + road/structure protection):
  - `sculpt_plateau_region` (`polygon_hu`, `target_z_hu`, `falloff_hu`, `symmetry_mode`) & `carve_graded_corridor` (Catmull-Rom `<= 14°` road with supersampled alpha feathering)
  - `sculpt_alpine_ridge` (`ridge_polyline_hu`/`polygon_hu`, `ridge_sharpness`, asymmetric cliffs, talus & couloirs) & `erode_terrain_region` (`exclude_polygons`, `protect_structures_radius_hu`)
  - `recompute_displacement_alpha` (physical snow `0` / rock `255` from `slope_snow_full_deg`, `slope_rock_full_deg`, curvature & aspect), `paint_displacement_material` (seamless multi-biome `WorldVertexTransition` painting with automatic `alpha=0.0` seam-locking across heterogeneous tile edges + cliff slope protection), & `stitch_structure_to_terrain` (`mprefab_ids`/`brush_ids`, `collar_width_hu`, `collar_alpha_mode`)
- **Smooth Spline Road Ribbons & 0-Edict Soft Clouds / Horizon:**
  - `place_spline_overlay_ribbon` — gapless mitered 4-corner `info_overlay` segments along Catmull-Rom splines (`width_hu`, `segment_length_hu`, continuous `V`-UV tiling, `1..64` displacement `sides`).
  - `place_abyss_cloud_sea` — 0-edict BVH-cleared soft-alpha cloud decks (`TextureScroll`) + `$additive 1` canyon mist cards (never `func_dustcloud`); OpenGL 3.3 renders `$translucent 1` / `$additive 1` sorted with `GL_BLEND` + `glDepthMask(False)`.
  - `sync_3d_skybox_horizon` — aligns 1:16 border-profile massifs & cloud rings (`north_profile="cloud_abyss"`, `south_profile="mountain_massif"`) plus `sky_camera` (undivided world fog).
- **Mountain Tunnel Portal Recipe** (`expand_recipe`, `recipe="mountain_tunnel_blast_gate"`):
  - 1 call creates splayed wing walls (`plinth_01` `fit_1d_bottom` + `formwork_01` `world_wrap`), `trim_01` `fit_1d_full` lintel, arched `tunnel_liner_01` vault, embedded 16-HU `toolsnodraw` VIS-sealer collar, `recess_depth_hu=192` split `func_door` leaves (`blastdoor_steel_01` `fit_1d_bottom`, `spawnflags="2048"`, `wait="-1"`), `Unlock 0.00s -> Open 0.05s` `logic_relay`, and baked `light_spot` + `env_sprite` beacons.

## Hard Source Engine Guardrails

- Stay strictly below `skybox_bounds_hu.max_safe_z_hu` and outside `kill_trigger_z_bands`.
- Locked blast doors (`spawnflags="2048"`) must always receive `Unlock` (`0.00s`) before `Open` (`0.05s`).
- Never emit `env_fog_controller` with `farz <= 0` (must be `>= 49152`), never divide `sky_camera` fog distances by 16, never emit `func_dustcloud`, and never place banned props or `rockcliff_cluster*` skin `0`.
- Quality/HDR compiles pass `-StaticPropLighting -StaticPropPolys -TextureShadows`; non-foliage `.mprefab` `prop_static`s export `disablevertexlighting="0"` and `disableselfshadowing="0"`.
