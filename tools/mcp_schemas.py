"""JSON-RPC 2.0 MCP tool and resource schema definitions for Mapire 3.0 Studio Bridge.

Preserves 100% backward compatibility with the 5 existing Mapire MCP tools while adding
the 6 Etappe 1 Studio/Live/Tactics tools and 6 read-only ``mapire://`` catalog/report
resources (all supporting optional ``?q=<filter>`` URI query filtering).
"""

from __future__ import annotations

from typing import Any, Sequence

from core.build_recipes import BUILD_RECIPE_CATALOG, BUILD_RECIPE_NAMES

from tools.mcp_prompts import PROMPT_DEFINITIONS, PROMPT_NAMES, SERVER_INSTRUCTIONS, get_prompt

_EXEC_MODE_PROP: dict[str, Any] = {
    "type": "string",
    "enum": ["auto", "live", "headless"],
    "default": "auto",
    "description": "Routing target: 'auto' prefers an open authenticated Mapire Studio GUI and falls back to headless warm RAM; 'live' requires a running Studio; 'headless' forces warm RAM.",
}

_DOC_PATH_PROP: dict[str, Any] = {
    "type": ["string", "null"],
    "description": "Optional project (.json) or VMF (.vmf) path used to match a specific open Studio instance.",
}


def _tool(
    name: str,
    desc: str,
    props: dict[str, Any],
    required: Sequence[str] = (),
    *,
    include_routing: bool = True,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> dict[str, Any]:
    all_props = dict(props)
    if include_routing:
        all_props.setdefault("execution_mode", _EXEC_MODE_PROP)
        all_props.setdefault("document_path", _DOC_PATH_PROP)
    return {
        "name": name,
        "description": desc,
        "annotations": {
            "readOnlyHint": bool(read_only),
            "destructiveHint": bool(destructive),
            "idempotentHint": bool(idempotent),
            "openWorldHint": bool(open_world),
        },
        "inputSchema": {
            "type": "object",
            "properties": all_props,
            **({"required": list(required)} if required else {}),
        },
    }


TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    # ---- Original 5 Mapire MCP Tools (100% backward-compatible) ----
    _tool(
        "mapire_load_or_generate",
        "Load a Mapire project (.json) / Source VMF (.vmf) or generate an archetype (e.g. mountain_fortress) into the active Studio or warm RAM.",
        {
            "mode": {
                "type": ["string", "null"],
                "enum": ["open", "generate", "promote", "clean_canvas", "blank_vmf", None],
                "default": None,
                "description": "Optional explicit action selector ('open', 'generate', 'promote', 'clean_canvas', 'blank_vmf'); all legacy boolean aliases (promote_current, clean_canvas, blank_vmf) remain fully supported.",
            },
            "project_path": {"type": ["string", "null"]},
            "archetype": {"type": "string", "default": "mountain_fortress"},
            "seed": {"type": "integer", "default": 42},
            "symmetry_mode": {"type": "string", "default": "point_180"},
            "width_hu": {"type": "number", "default": 24576.0},
            "height_hu": {"type": "number", "default": 24576.0},
            "map_name": {"type": ["string", "null"]},
            "game_dir": {"type": ["string", "null"]},
            "geology_profile": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional Mountain Fortress geology profile: 'default' (5-chamber summit complex) or 'four_tier_alpine' (4-tier organic erosion geology with U-cirques, glacier canyons, mid-terraces, high-pass bands, central summit massif & 8 ridge saddles).",
            },
            "populate_structures": {
                "type": "boolean",
                "default": True,
                "description": "When true (default), populates buildings/props/fortress mprefabs. When false (or bare_terrain=true), emits only eroded terrain + sealed 3D skybox + lighting/fog + abyss kill trigger + emp_info_params + 2 test spawns (0 buildings/props).",
            },
            "bare_terrain": {
                "type": "boolean",
                "default": False,
                "description": "Convenience alias for populate_structures=false (eroded terrain shell only, 0 buildings/props).",
            },
            "clean_canvas": {
                "type": "boolean",
                "default": False,
                "description": "Create a clean, sealed hand-build vmf_overlay start stage directly (24,576 x 24,576 HU flat Power-3 displacement floor = 1,024 tiles at base_z_hu, chosen 3D skybox/atmosphere such as alpine_moon_env full-moon cloud sea, emp_info_params, kill trigger, 2 test spawns — 0 auto-trees, 0 auto-roads, 0 random props/prefabs).",
            },
            "blank_vmf": {
                "type": "boolean",
                "default": False,
                "description": "Create a persistent empty Hammer-void .vmf on disk (0 solids, 0 entities, clean worldspawn header) at export_vmf_path or saves/<map_stem>/<map_stem>.vmf and open it in vmf_overlay mode with structural worldspawn grid enforcement.",
            },
            "structural_grid_hu": {
                "type": ["integer", "null"],
                "enum": [16, 32, 64, None],
                "default": 16,
                "description": "Structural worldspawn brush grid snap in HU for blank_vmf=true (16 default, or 32/64; null disables).",
            },
            "overwrite": {
                "type": "boolean",
                "default": False,
                "description": "Allow replacing an existing target .vmf when blank_vmf=true (default false refuses silent overwrite).",
            },
            "strip_auto_dressing": {
                "type": "boolean",
                "default": False,
                "description": "When promoting an open procedural project (or generating), strip procedural auto-trees, rocks, random props, buildings & prefabs so only the bare terrain + skybox/lighting are baked into the .vmf.",
            },
            "base_z_hu": {
                "type": "number",
                "default": 0.0,
                "description": "Base heightfield elevation in HU for clean_canvas=true (default 0.0 HU core -> 1024.0 HU VMF with export_z_offset_hu).",
            },
            "atmosphere": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional atmosphere / 3D skybox preset for clean_canvas=true (e.g. 'alpine_moon_env' full-moon cloud sea or a skyname).",
            },
            "export_vmf_path": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional target .vmf path: exports the freshly generated or promoted map atomically to VMF (without polluting game_dir) and immediately opens it live in Mapire Studio.",
            },
            "promote_current": {
                "type": "boolean",
                "default": False,
                "description": "Promote the currently open procedural project directly to live vmf_overlay mode (exporting to saves/<map_stem>/<map_stem>.vmf or export_vmf_path) while preserving the active 3D camera pose — zero manual Export/Open clicks.",
            },
            "target_mode": {
                "type": ["string", "null"],
                "enum": ["vmf_overlay", "procedural", None],
                "default": "vmf_overlay",
                "description": "Target live workflow mode after load/generate: 'vmf_overlay' (default for live MCP mapping) exports & opens directly in live VMF overlay mode; 'procedural' stays in procedural heightfield mode.",
            },
            "saves_root": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional base directory overriding saves/ for deterministic <saves_root>/<map_stem>/<map_stem>.vmf promotion targets.",
            },
            "preserve_camera": {
                "type": "boolean",
                "default": True,
                "description": "Preserve the active 3D camera pose and viewing direction (with export_z_offset_hu alignment) when promoting procedural -> vmf_overlay.",
            },
        },
        destructive=True,
    ),
    _tool(
        "mapire_get_scene_and_pockets",
        "Return compact JSON blueprint for blender-mcp (U-cliff pockets, lighting, palette, placed mprefabs) with lossless scene_revision delta & 3D sector focus filtering.",
        {
            "since_revision": {"type": ["integer", "string", "null"], "default": None, "description": "Pass 'auto' or an integer scene_revision to receive only added/modified/removed deltas."},
            "full_snapshot": {"type": "boolean", "default": False, "description": "Force a full scene snapshot even when a prior revision is cached."},
            "focus_bounds_hu": {"type": ["array", "null"], "items": {"type": "number"}, "description": "Optional 6-element [min_x, min_y, min_z, max_x, max_y, max_z] focus AABB in HU."},
            "focus_radius_hu": {"type": ["number", "null"], "description": "Optional focus radius in HU around camera/crosshair."},
        },
        read_only=True,
        idempotent=True,
    ),
    _tool(
        "mapire_import_glb",
        "Direct glTF 2.0 .glb import: parse Y-up->Z-up HU, run 3-way collision validator (UCX_/COL_ strict convexity <= 32 hulls, auto-convex with concavity warning, or nonsolid), convert PBR->DX9 VTF/VMT, compile canonical .mprefab via isolated StudioMDL, and optionally place/hot-reload (supports Stage-A 0.05-grid scale).",
        {
            "glb_path": {"type": "string", "description": "Path to a binary glTF 2.0 (.glb) model file."},
            "asset_id": {"type": ["string", "null"], "description": "Optional lowercase asset_id (<= 18 chars; auto-derived within 63-byte $modelname budget if omitted)."},
            "output_path": {"type": ["string", "null"], "description": "Optional target .mprefab path (defaults to SHA-256 user cache dir)."},
            "cache_root": {"type": ["string", "null"]},
            "scale_preset": {"type": ["string", "number"], "default": "source_52", "description": "Unit conversion preset: source_52 (52.49 HU/m), grid48, grid40, metric (39.37), grid64, hu (1.0), or positive float."},
            "collision_mode": {"type": "string", "enum": ["auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"], "default": "auto"},
            "kind": {"type": "string", "enum": ["auto", "prop", "prefab"], "default": "auto"},
            "surfaceprop": {"type": "string", "default": "concrete"},
            "max_texture_px": {"type": "integer", "default": 1024},
            "force_rebuild": {"type": "boolean", "default": False},
            "audit_only": {"type": "boolean", "default": False, "description": "If true, parse and run 3-way collision validation without invoking StudioMDL."},
            "place": {"type": ["boolean", "null"], "default": None, "description": "If true (or when x & y are provided), immediately place or hot-reload the compiled .mprefab into the active scene."},
            "x": {"type": ["number", "null"]},
            "y": {"type": ["number", "null"]},
            "yaw": {"type": "number", "default": 0.0},
            "z_offset_hu": {"type": "number", "default": 0.0},
            "scale": {"type": "number", "default": 1.0, "minimum": 0.25, "maximum": 4.0, "description": "Uniform Stage-A 0.05-grid scale factor in [0.25, 4.00]."},
            "skin": {"type": "integer", "default": 0},
            "carve_pocket": {"type": "boolean", "default": True},
            "mirror": {"type": "boolean", "default": True},
            "instance_id": {"type": ["string", "null"]},
            "studiomdl_executable": {"type": ["string", "null"]},
        },
        required=("glb_path",),
    ),
    _tool(
        "mapire_place_or_hot_reload_mprefab",
        "Import/hot-reload a .mprefab OR direct .glb model, place/update it (optional cliff pocket carve, symmetry mirror & Stage-A 0.05-grid scale), and validate Build Check + inscribed_world_vis_aabb.",
        {
            "mprefab_path": {"type": "string", "description": "Path to a .mprefab archive/folder or a direct .glb model."},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "yaw": {"type": "number", "default": 0.0},
            "carve_pocket": {"type": "boolean", "default": True},
            "mirror": {"type": "boolean", "default": True},
            "z_offset_hu": {"type": "number", "default": 0.0},
            "scale": {
                "type": "number",
                "default": 1.0,
                "minimum": 0.25,
                "maximum": 4.0,
                "description": "Uniform discrete 0.05-grid scale factor in [0.25, 4.00] (1.0 = zero-overhead fast-path without rebake).",
            },
            "skin": {"type": "integer", "default": 0},
            "instance_id": {"type": ["string", "null"]},
            "asset_id": {"type": ["string", "null"]},
            "scale_preset": {"type": ["string", "number"], "default": "source_52"},
            "collision_mode": {"type": "string", "enum": ["auto", "explicit_hulls", "auto_convex", "nonsolid", "clip_brushes"], "default": "auto"},
            "surfaceprop": {"type": "string", "default": "concrete"},
            "studiomdl_executable": {"type": ["string", "null"]},
        },
        required=("mprefab_path", "x", "y"),
    ),
    _tool(
        "mapire_render_visual_sheet",
        "Render a 4-camera contact sheet (Panorama, Pass/Horizon, Cliff-Pocket Closeup, Commander Top-Down + Minimap) via persistent warm OpenGL 3.3 FBO in ~1s.",
        {
            "output_png": {"type": "string"},
            "cameras": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional camera specs supporting explicit target/eye/yaw_deg/pitch_deg/distance_hu or ref: {kind, item_id} or sector: 'C4'.",
            },
            "panel_width": {"type": "integer", "default": 800},
            "panel_height": {"type": "integer", "default": 450},
            "return_inline_images": {"type": "boolean", "default": False, "description": "Opt-in: attach the rendered sheet as a native MCP image content block alongside the JSON text block."},
            "image_format": {"type": "string", "enum": ["jpeg", "png"], "default": "jpeg", "description": "Encoding for opt-in inline MCP image blocks ('jpeg' compact ~40-80 KB default, or 'png')."},
            "jpeg_quality": {"type": "integer", "minimum": 30, "maximum": 95, "default": 82, "description": "JPEG quality for inline MCP image blocks (default 82)."},
        },
        required=("output_png",),
        idempotent=True,
    ),
    _tool(
        "mapire_audit_and_compile",
        "Run Budget, Symmetry, and VIS audits plus optional isolated compile (FAST_HDR | FINAL_HDR) and in-game screenshot capture.",
        {
            "profile": {"type": "string", "enum": ["FAST_HDR", "FINAL_HDR", "FAST_DRAFT"], "default": "FAST_HDR"},
            "capture_ingame": {"type": "boolean", "default": False},
            "run_compile": {"type": "boolean", "default": False},
            "output_dir": {"type": ["string", "null"]},
        },
        idempotent=True,
    ),
    # ---- Etappe 1.1: Live Bridge Diagnostics ----
    _tool(
        "mapire_bridge_status",
        "Report active execution mode ('live_gui' vs 'headless_warm'), loaded document path, workflow ('procedural' vs 'vmf_overlay'), dirty state, revision ID, and active GL_RENDERER.",
        {},
        read_only=True,
        idempotent=True,
    ),
    # ---- Etappe 1.2: Live Context, Camera/Selection Focus, Atomic 1-Undo Batches & GPU Capture ----
    _tool(
        "mapire_get_live_context",
        "Read live Studio camera pose, crosshair raycast hit, integrated bridge status header (execution_mode, pid, port, studio_locked_by_user, has_unsaved_changes, last_saved_revision, scene_revision, overlay_path), sector/class summaries, active selection, chalk annotations, cordon_bounds_hu, and last guardian summary. Defaults to compact_inline=True (< 6 KB inline overview); pass since_revision='auto', focus_bounds_hu/focus_radius_hu, or full_snapshot=True for targeted or full object dumps.",
        {
            "compact_inline": {"type": "boolean", "default": True, "description": "Return a guaranteed < 6 KB structured inline overview on first call instead of a full entity/brush dump."},
            "since_revision": {"type": ["integer", "string", "null"], "default": None, "description": "Pass 'auto' or an integer scene_revision to receive only added/modified/removed deltas."},
            "full_snapshot": {"type": "boolean", "default": False, "description": "Force a full context snapshot even when compact_inline is true or a prior revision is cached."},
            "focus_bounds_hu": {"type": ["array", "null"], "items": {"type": "number"}, "description": "Optional 6-element [min_x, min_y, min_z, max_x, max_y, max_z] focus AABB in HU."},
            "focus_radius_hu": {"type": ["number", "null"], "description": "Optional focus radius in HU around camera/crosshair."},
        },
        read_only=True,
        idempotent=True,
    ),
    _tool(
        "mapire_save_checkpoint",
        "Atomically save the active .mapire.json overlay (or procedural project) via Write-Temp + os.replace, clearing has_unsaved_changes, and optionally write a named <stem>.checkpoint_<label>.mapire.json snapshot in the same folder without re-pointing the main file.",
        {
            "checkpoint_label": {
                "type": ["string", "null"],
                "description": "Optional filename-safe checkpoint label (e.g. 'etappe1') creating <stem>.checkpoint_<label>.mapire.json alongside the main file.",
            },
            "overlay_path": {
                "type": ["string", "null"],
                "description": "Optional explicit target path when no overlay/project path is bound yet.",
            },
        },
        idempotent=True,
    ),
    _tool(
        "mapire_focus_or_select",
        "Set unified selected_refs, jump camera to world coordinate / minimap sector (e.g. 'C4') / VmfSelectionRef, and toggle Z-Cutaway or Collision Ghost for visual inspection.",
        {
            "selected_refs": {"type": ["array", "null"], "items": {"type": "object"}},
            "ref": {"type": ["object", "null"]},
            "origin_hu": {"type": ["array", "null"], "items": {"type": "number"}},
            "sector": {"type": ["string", "null"]},
            "yaw_deg": {"type": ["number", "null"]},
            "pitch_deg": {"type": ["number", "null"]},
            "distance_hu": {"type": ["number", "null"]},
            "fov_deg": {"type": ["number", "null"]},
            "switch_to_3d": {"type": "boolean", "default": False},
            "z_cutaway": {"type": ["object", "null"]},
            "collision_ghost": {"type": ["object", "null"]},
            "clear_chalk_annotations": {
                "type": ["boolean", "array", "null"],
                "description": "Optionally clear active volatile 3D chalk annotations (true = all, or list of IDs/labels/colors).",
            },
        },
        idempotent=True,
    ),
    _tool(
        "mapire_apply_scene_batch",
        "Validate and apply (or transactionally simulate with dry_run=true) a multi-step ACID scene transaction (read mapire://catalog/batch_ops for all ops, units & minimal examples: entities/props/mprefabs/routes/zones; ConvexBrush modeling with declarative uv_mode [world_wrap|fit_1d_bottom|fit_1d_top|fit_1d_full]; multi-solid FGD brush entities & base-VMF thaw; mountain terrain sculpt ops sculpt_plateau_region & carve_graded_corridor; Mapire 4a/4b/4c/3.1 exclusives & finish ops; atomic expand_recipe including mountain_tunnel_blast_gate) as exactly 1 atomic Ctrl+Z Undo step.",
        {
            "operations": {
                "type": "array",
                "items": {"type": "object"},
                "description": (
                    "Ordered list of typed scene operations validated all-or-nothing against all Hard Source Engine Rules. "
                    "Consult mapire://catalog/batch_ops (?q=<op>) for exact schemas. "
                    "Entity, prop, .mprefab placement and move ops support BVH physics snapping: drop_to_ground (bool), ground_clearance_hu (float), align_to_ground_normal (0..1), and verify_hull_free (false | 'strict' | 'nudge', max_nudge_hu=128). "
                    f"Supports atomic macro op 'expand_recipe' (recipe in {list(BUILD_RECIPE_NAMES)}, optional mirror_180=true; 1 call = 1 Ctrl+Z)."
                ),
            },
            "summary": {"type": "string", "default": "Agent scene batch"},
            "dry_run": {
                "type": "boolean",
                "default": False,
                "description": "Transactional dry-run: executes the full batch (+ optional run_guardians, clearance_probes, simulate_io_scenario), collects validation_errors, elevation_deltas, and guardian_deltas, and guarantees 100% rollback with scene_revision and has_unsaved_changes unchanged.",
            },
            "compact_receipt": {"type": "boolean", "default": True, "description": "Return a compact token-efficient receipt on success while keeping full diagnostics on error/rollback."},
            "consume_chalk_annotations": {
                "type": ["boolean", "array"],
                "default": False,
                "description": "On successful batch commit, archive matching volatile 3D chalk annotations (true = all, or list of IDs/labels/colors); Ctrl+Z restores them automatically.",
            },
            "run_guardians": {
                "type": ["boolean", "object"],
                "default": False,
                "description": "Stage 5D 1-call pipeline: run Studio Guardians (VIS splitters, areaportal seals, leak radar, clearance + SpatialProbeCache, FGD schema) right after the batch and attach a compact summary.",
            },
            "clearance_probes": {
                "type": ["array", "object", "null"],
                "default": None,
                "description": "Optional list of targeted Empires clearance probes ({origin_hu, yaw_deg, forward_xy, vehicle, brush_ids, build_check_building, build_origin_xy, label}) evaluated on the candidate (dry_run) or committed scene.",
            },
            "rollback_on_new_leaks_or_splitters": {
                "type": "boolean",
                "default": False,
                "description": "Stage 5D ACID guard: automatically roll back the batch with zero undo/dirty residue if new VIS splitters, areaportal leaks, or void leaks were introduced.",
            },
            "simulate_io_scenario": {
                "type": ["array", "object", "boolean", "null"],
                "default": None,
                "description": "Stage 5D 1-call pipeline: run deterministic io_logic_simulator on the committed scene (list of stimuli dicts or {stimuli, assertions, horizon_sec, max_events}) and return all_invariants_ok.",
            },
            "simulate_io_assertions": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional assertions checked by simulate_io_scenario when passed as a stimuli list.",
            },
            "save_checkpoint": {
                "type": ["boolean", "string"],
                "default": False,
                "description": "Stage 5D 1-call pipeline: after green checks, atomically save the main overlay (true) or also write <stem>.checkpoint_<label>.mapire.json (non-empty string), clearing has_unsaved_changes.",
            },
            "overlay_path": {
                "type": ["string", "null"],
                "description": "Optional explicit target overlay/project path for save_checkpoint when unbound.",
            },
            "auto_promote_vmf": {
                "type": "boolean",
                "default": True,
                "description": "When true (default) and Studio is in procedural mode while the batch contains vmf_overlay-only ops (place_entity, add_entity_io, set_keyvalues, thaw_base_vmf_solid), automatically promotes the current project to vmf_overlay before executing the batch.",
            },
            "strip_auto_dressing": {
                "type": "boolean",
                "default": False,
                "description": "When auto_promote_vmf triggers promotion from procedural -> vmf_overlay, strip procedural auto-trees/rocks/random props so only bare terrain + skybox/lighting are baked.",
            },
            "saves_root": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional base directory overriding saves/ when auto_promote_vmf exports the promoted VMF.",
            },
            "capture_views": {
                "type": ["boolean", "object", "null"],
                "default": None,
                "description": "1-call commit + verify + screenshot: after a committed batch (skipped on dry_run/rollback), run mapire_capture_live_views (true for current view, or object with cameras/ref/sector/preset/return_inline_images/focus_touched).",
            },
        },
        required=("operations",),
        destructive=True,
    ),
    _tool(
        "mapire_export_blockout_glb",
        "Export 1..N selected ConvexBrush solids to a true-scale glTF 2.0 .glb reference file for Blender (exact inverse of glb_read.py, Source Z-Up HU -> glTF Y-Up meters around bottom-center anchor_hu, embedded mapire_blockout_v1 metadata + optional .blockout.json sidecar and UCX_* collision hulls).",
        {
            "brush_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered list of ConvexBrush IDs to export together around one shared bottom-center anchor_hu.",
            },
            "output_path": {
                "type": "string",
                "description": "Destination .glb file path (written atomically).",
            },
            "scale_preset": {
                "type": ["string", "number"],
                "default": "source_52",
                "description": "Scale preset ('source_52', 'source_39_37', 'source_64') or custom HU/meter factor.",
            },
            "include_collision_hulls": {
                "type": "boolean",
                "default": True,
                "description": "Embed welded UCX_<brush_id> convex collision hulls alongside visual meshes.",
            },
            "write_sidecar": {
                "type": "boolean",
                "default": True,
                "description": "Also write a matching <name>.blockout.json manifest next to the .glb.",
            },
        },
        required=("brush_ids", "output_path"),
        idempotent=True,
    ),
    _tool(
        "mapire_scale_prop",
        "Uniformly scale one or more stock prop_static / manual prop instances on the discrete 0.05 grid ([0.25, 4.00], 1.00 = lossless zero-overhead return to canonical VPK model) as 1 atomic ACID Undo step with off-thread StudioMDL rebake prewarm.",
        {
            "item_id": {"type": ["string", "null"], "description": "Single prop_static object_id (VMF) or manual prop_id (procedural)."},
            "item_ids": {"type": ["array", "null"], "items": {"type": "string"}, "description": "Optional list of prop_static/prop IDs to batch-scale atomically."},
            "scale": {"type": "number", "minimum": 0.25, "maximum": 4.0, "description": "Uniform 0.05-grid scale factor in [0.25, 4.00]."},
            "summary": {"type": "string", "default": "Scale stock prop"},
        },
        required=("scale",),
        idempotent=True,
    ),
    _tool(
        "mapire_capture_live_views",
        "Capture real OpenGL 3.3 viewport shots (current Studio view + optional extra angles / Z-Cutaway / Collision Ghost) into temporary PNG files with compact brightness & scene metrics.",
        {
            "include_current_view": {"type": "boolean", "default": True},
            "cameras": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional extra camera specs accepting target/eye/yaw_deg/pitch_deg/distance_hu, or ref: {kind, item_id}, or sector: 'C4'.",
            },
            "preset": {"type": "string", "enum": ["fast_agent", "hd"], "default": "fast_agent", "description": "Resolution preset: 'fast_agent' (960x540, default) for fast geometry checks or 'hd' (1600x900) for final contact sheets."},
            "width": {"type": ["integer", "null"], "default": None},
            "height": {"type": ["integer", "null"], "default": None},
            "z_cutaway": {"type": ["object", "null"]},
            "collision_ghost": {"type": ["object", "null"]},
            "output_dir": {"type": ["string", "null"]},
            "include_chalk_overlay": {"type": "boolean", "default": True, "description": "Render active volatile 3D chalk annotations into captured viewport frames (default true)."},
            "in_game": {"type": ["boolean", "null"], "description": "Temporarily enable authentic Empires In-Game preview (hides trigger/clip/tool volumes & editor helpers) during capture, restoring user state afterwards."},
            "skip_unchanged": {"type": "boolean", "default": True, "description": "Skip re-sending image payloads when a camera slot's SHA-256 hash matches the previous capture in this session."},
            "return_inline_images": {"type": "boolean", "default": False, "description": "Opt-in: attach changed frames as native MCP image content blocks alongside the compact JSON receipt (hash-gated unchanged views are skipped)."},
            "image_format": {"type": "string", "enum": ["jpeg", "png"], "default": "jpeg", "description": "Encoding for opt-in inline MCP image blocks ('jpeg' compact ~40-80 KB default, or 'png')."},
            "jpeg_quality": {"type": "integer", "minimum": 30, "maximum": 95, "default": 82, "description": "JPEG quality for inline MCP image blocks (default 82)."},
        },
        read_only=True,
        idempotent=True,
    ),
    # ---- Etappe 1.3: Virtual Test-Driver & Tactical Rule Probe ----
    _tool(
        "mapire_probe_tactics_and_vehicle",
        "Run deterministic Empires vehicle (all 14 official profiles) or Infantry path simulation over active BVH/HeightField geometry plus EMPIRES_INGAME building placement checks and pre-compile/balance/rescue findings.",
        {
            "start_xy": {"type": ["array", "null"], "items": {"type": "number"}},
            "goal_xy": {"type": ["array", "null"], "items": {"type": "number"}},
            "waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            "unit": {"type": "string", "default": "nf_heavy"},
            "max_time_s": {"type": "number", "default": 90.0},
            "goal_tolerance_hu": {"type": "number", "default": 160.0},
            "build_probes": {"type": "array", "items": {"type": "object"}},
            "include_check_report": {"type": "boolean", "default": True},
            "force_recompute": {"type": "boolean", "default": False, "description": "Bypass the 3D Dirty-Box SpatialProbeCache and recompute from scratch."},
        },
        read_only=True,
        idempotent=True,
    ),
    # ---- Etappe 4b: Real-Time Compiler & Gameplay Guardians ----
    _tool(
        "mapire_run_studio_guardians",
        "Run real-time pre-compile & gameplay guardians in one call (no vbsp.exe): VIS-splitter detector (0 false positives on real sealers), func_areaportal bypass leak detector, instant Live Leak Radar (exact VBSP sealing truth + leak_exit_hu + .lin-compatible leak_path_hu), Tracktrain/Parenting/Edict guardian (prop_static parentname, broken/0-HU path_track links, missing origin, 40p edict budget), and Empires 2.39 Vehicle Clearance/Ramp/Build-Site gauge.",
        {
            "include_vis_splitters": {"type": "boolean", "default": True},
            "include_areaportals": {"type": "boolean", "default": True},
            "include_leak_radar": {"type": "boolean", "default": True},
            "include_clearance": {"type": "boolean", "default": True},
            "include_tracktrain": {"type": "boolean", "default": True},
            "include_fgd_schema": {"type": "boolean", "default": True, "description": "Validate @SolidClass/@PointClass solid counts, VPK model validity, and target FGD inputs against the warm catalog index."},
            "vehicle": {"type": "string", "default": "nf_heavy", "description": "Reference unit: nf_heavy, be_heavy, nf_comm, be_comm, nf_apc, be_apc, infantry, or any of the 14 Empires vehicles."},
            "brush_ids": {"type": ["array", "null"], "items": {"type": "string"}, "description": "Optional ConvexBrush IDs to filter ramp & gate clearance probes."},
            "corridor_origin_hu": {"type": ["array", "null"], "items": {"type": "number"}, "description": "Optional [x, y, z] world point to measure unobstructed passage width/height."},
            "corridor_yaw_deg": {"type": ["number", "null"], "description": "Optional corridor travel yaw in degrees (0=+Y, 90=+X)."},
            "corridor_forward_xy": {"type": ["array", "null"], "items": {"type": "number"}, "description": "Optional [fx, fy] passage travel direction."},
            "build_check_building": {"type": ["string", "null"], "description": "Optional EMPIRES_INGAME local build check: refinery, barracks, or vehicle_factory."},
            "build_origin_xy": {"type": ["array", "null"], "items": {"type": "number"}, "description": "Optional [x, y] for local EMPIRES_INGAME build check."},
            "apply_viewport_overlays": {"type": "boolean", "default": False, "description": "When routed to live_gui, also light up 3D leak/VIS/clearance overlays in the viewport."},
            "compact_inline": {"type": "boolean", "default": True, "description": "Return a guaranteed < 6 KB structured inline summary (status flags, counters, top findings with id + position_hu)."},
            "full_report": {"type": "boolean", "default": False, "description": "Return full unfiltered guardian finding lists (overrides compact_inline)."},
        },
        read_only=True,
        idempotent=True,
    ),
    # ---- Mapire 3.1 Schritt 4: Server-Blitz-Werkzeuge (<1s BSP Entity Patch & I/O Simulator) ----
    _tool(
        "mapire_patch_bsp_entities",
        "Hotpatch ONLY Lump 0 (LUMP_ENTITIES) of a compiled Source 2013 .bsp in < 1 s while leaving all other 63 lumps (HDR lightmaps, VVIS, physics, static props, and Lump 40 pakfile) 100% bit-identical. Rejects uncompiled brush entities or modified brush geometry with BSP_RECOMPILE_REQUIRED_BRUSH_GEOMETRY_CHANGED.",
        {
            "bsp_path": {"type": "string", "description": "Path to the compiled Source 2013 .bsp file to patch."},
            "entity_overrides": {
                "type": ["object", "null"],
                "description": "Mapping of targetname / 'classname#index' / 'hammerid:<id>' / 'worldspawn' -> keyvalue overrides (supports '_add_connections' and '_set_connections').",
            },
            "add_entities": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional list of new point entities ({classname, origin, angles, targetname, keyvalues, connections}) to append to Lump 0.",
            },
            "delete_targetnames": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Optional list of non-worldspawn targetnames to remove from Lump 0.",
            },
            "vmf_path": {"type": ["string", "null"], "description": "Optional VMF file to sync entity keyvalues/I/O from (enforces strict brush-geometry guardrail against baked *models)."},
            "overlay_path": {"type": ["string", "null"], "description": "Optional .mapire.json overlay merged onto vmf_path before syncing."},
            "create_backup": {"type": "boolean", "default": True, "description": "Write atomic <map>.bsp.bak backup before replacing the BSP (default true)."},
            "output_path": {"type": ["string", "null"], "description": "Optional separate output .bsp path instead of patching in-place."},
            "strict_targets": {"type": "boolean", "default": True, "description": "Fail with ENTITY_NOT_FOUND if an entity_overrides key matches 0 entities."},
            "dry_run": {"type": "boolean", "default": False, "description": "Validate guardrails and compute Lump-0 diff without modifying disk."},
        },
        required=("bsp_path",),
        include_routing=False,
        destructive=True,
    ),
    _tool(
        "mapire_simulate_io_logic",
        "Deterministically dry-run Source 2013 & Empires 2.39 entity I/O chains (logic_auto, logic_relay incl. Only-trigger-once, logic_compare, math_counter, logic_timer, game_zone_player, emp_logic_playercount_listener, func_door incl. wait=-1 & Starts Locked, func_brush, light/light_spot, ambient_generic, game_text) with delay_sec event queue, loop guard (max_events=2000), scenario stimuli, and invariant verification.",
        {
            "stimuli": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Ordered scenario events, e.g. [{'at_sec': 0.0, 'event': 'map_spawn'}, {'at_sec': 5.0, 'player_count': 6}, {'at_sec': 15.0, 'player_count': 12}, {'at_sec': 30.0, 'player_count': 24}, {'at_sec': 45.0, 'player_count': 8}] or {'at_sec': 10.0, 'event': 'fire_input', 'target': 'emp_mf_unlock_zone3', 'input': 'Trigger'}.",
            },
            "entities": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional explicit entity list instead of reading the active scene/overlay/BSP.",
            },
            "overlay_path": {"type": ["string", "null"], "description": "Optional read-only path to a *.mapire.json overlay sidecar to simulate directly."},
            "bsp_path": {"type": ["string", "null"], "description": "Optional read-only path to a compiled .bsp whose Lump-0 entities are simulated directly."},
            "max_events": {"type": "integer", "default": 2000, "description": "Infinite-loop event ceiling (default 2000)."},
            "auto_advance_timers": {"type": "boolean", "default": True, "description": "Automatically inject enabled logic_timer ticks at RefireTime intervals up to horizon_sec."},
            "horizon_sec": {"type": ["number", "null"], "description": "Optional simulation time horizon in seconds."},
            "assertions": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Optional state assertions: [{'target': 'emp_mf_z2_doors', 'field': 'state', 'equals': 'open'}].",
            },
        },
        read_only=True,
        idempotent=True,
    ),
    # ---- Package B: Exact Surface/Raycast Query ----
    _tool(
        "mapire_sample_surface",
        "Sample exact ground elevation, surface normal, slope, material, and minimap sector at up to 128 XY points and/or cast up to 64 exact 3D BVH/HeightField rays (with target_hu line-of-sight checks or direction+max_dist_hu) — read-only, 0 disk I/O, < 5 ms.",
        {
            "points_xy": {
                "type": ["array", "null"],
                "items": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "number"}},
                        {"type": "object"},
                    ]
                },
                "description": "Up to 128 XY points: [[x, y], ...], [[x, y, ref_z], ...], or [{x, y, ref_z?}]. Returns exact z, normal, slope_deg, material, surface_kind, sector, hit (plus base_solid_id/brush_id when applicable).",
            },
            "rays": {
                "type": ["array", "null"],
                "items": {"type": "object"},
                "description": "Up to 64 3D rays: [{origin_hu: [x,y,z], target_hu: [x,y,z] | direction: [dx,dy,dz], max_dist_hu?, ignore_water?, endpoint_margin_hu?}]. Returns exact 3D hit, has_line_of_sight, distance_hu, material, surface_kind, base_solid_id.",
            },
            "ref_z": {
                "type": ["number", "null"],
                "default": None,
                "description": "Optional default reference Z in HU for multi-level point sampling (e.g. under a bridge).",
            },
            "include_layers": {
                "type": "boolean",
                "default": False,
                "description": "Include all stacked upward-facing surface layers per point (for bridges/overpasses/tunnels).",
            },
            "include_water": {
                "type": "boolean",
                "default": False,
                "description": "Include water surfaces in vertical point sampling.",
            },
            "respect_visibility_filters": {
                "type": "boolean",
                "default": True,
                "description": "Respect active VMF quick-hide/visgroup filters (thawed base solids are always skipped).",
            },
        },
        read_only=True,
        idempotent=True,
    ),
    _tool(
        "mapire_history",
        "Undo or redo 1..10 steps, list named <stem>.checkpoint_<label>.mapire.json/.json checkpoints, or restore a saved checkpoint non-destructively as 1 atomic Ctrl+Z Undo step (never modifies original .vmf; respects Studio [Lock] and active-drag guards for mutating actions).",
        {
            "action": {
                "type": "string",
                "enum": ["undo", "redo", "list_checkpoints", "restore_checkpoint"],
                "description": "History operation: 'undo', 'redo', 'list_checkpoints', or 'restore_checkpoint'.",
            },
            "steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 1,
                "description": "Number of undo/redo steps to apply (1..10, default 1; used by 'undo' and 'redo').",
            },
            "checkpoint_label": {
                "type": ["string", "null"],
                "default": None,
                "description": "Named checkpoint label to restore (required for 'restore_checkpoint') or optional substring filter for 'list_checkpoints'.",
            },
            "overlay_path": {
                "type": ["string", "null"],
                "default": None,
                "description": "Optional explicit overlay/project file path when resolving checkpoints on an unbound document.",
            },
        },
        required=("action",),
    ),
)

RESOURCE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "uri": "mapire://catalog/batch_ops",
        "name": "Self-Describing Scene Batch Ops & Build Recipes Catalog",
        "description": "Single authoritative <1ms catalog of all mapire_apply_scene_batch operations & build_recipes with required/optional fields, units (HU, deg), uv_modes, and 1-line minimal examples (<6 KB compact default; ?q=<op_or_recipe> for full schema).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://catalog/entities",
        "name": "Empires & Source Entities Catalog",
        "description": "Flattened FGD entity classes (@PointClass/@SolidClass/@NPCClass/@FilterClass) with inherited @BaseClass keyvalues, named spawnflags, inputs/outputs, bbox sizes, and VPK model validity (supports ?q=a,b,c&tag=...&detail=compact|full).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://catalog/props",
        "name": "Verified Props, VPK MDL Bounds & Banned Models Catalog",
        "description": "VPK/loose .mdl props with header-parsed bbox/dimensions and has_phy_collision/valid_mdl, procedural prop kinds, verified placeables, and banned models (supports ?q=a,b&tag=...&detail=compact|full).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://catalog/mprefabs",
        "name": "Blender .mprefab Bundles Catalog",
        "description": "Loaded and discovered .mprefab bundles with dimensions, VIS blocker counts, and faction counterparts (supports ?q=<filter>).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://catalog/materials",
        "name": "VPK, Active & Preset Materials Catalog",
        "description": "VPK/loose brush & tool materials with shader, $surfaceprop, faction/theme tags (concrete, metal, rock, snow, imperial, nf, trim, tool), plus active VMF & preset materials (supports ?q=a,b&tag=...&detail=compact|full).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://catalog/zones",
        "name": "Empires Map Zones, Foliage Presets & Vehicle Profiles",
        "description": "All 13 verified Empires/Bot MapZoneKind specs, procedural foliage presets, and 14 official Empires vehicle specs (supports ?q=<filter>).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://scene/check_report",
        "name": "Active Scene Check, Balance & Rescue Report",
        "description": "Current pre-compile budget, symmetry, 32v32 spawn balance, and BSP-rescue diagnostics for the loaded scene (supports ?q=<filter>).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://scene/topology",
        "name": "Active Scene Topology, Skybox, Elevation & Landmarks",
        "description": "Fast (<5ms, <6KB) read-only topology directly from warm scene: skybox_bounds_hu (with max_safe_z_hu = z_max - 256), kill_trigger_z_bands, 16x16 elevation_summary (Z min/med/max & max slope deg), and filtered shortlists for gates, prefabs, markers (H1..H8), spawns_summary, resource_points, road_corridors (supports ?include=...&q=...).",
        "mimeType": "application/json",
    },
    {
        "uri": "mapire://scene/objects",
        "name": "Filtered Active Scene Objects Inspector",
        "description": "Targeted read-only object inspector returning exact ConvexBrush faces/UVs/materials, BrushEntity properties/I/O, Point-Entity keyvalues/connections, mprefabs, zones, routes, or base_solids without full snapshots (supports ?ids=...&classname=...&kind=...&q=...&detail=compact|full&limit=N; < 6 KB compact default, auto-full when <= 8 matches).",
        "mimeType": "application/json",
    },
)

RESOURCE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "uriTemplate": "mapire://catalog/{kind}?q={q}&tag={tag}&detail={detail}&limit={limit}",
        "name": "Filtered Mapire Catalog",
        "description": "Query any catalog (batch_ops, entities, props, mprefabs, materials, zones) with comma-separated filter q, theme/faction tag, detail (auto|compact|full), and optional result limit.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "mapire://scene/check_report?q={q}",
        "name": "Filtered Scene Check Report",
        "description": "Filter active scene check warnings and errors by substring q.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "mapire://scene/topology?include={include}&q={q}",
        "name": "Filtered Scene Topology",
        "description": "Query skybox_bounds_hu, kill_trigger_z_bands, 16x16 elevation_summary, gates, prefabs, markers, spawns_summary, resource_points, road_corridors directly from the warm scene (<5ms, <6KB).",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "mapire://scene/objects?ids={ids}&classname={classname}&kind={kind}&q={q}&detail={detail}&limit={limit}",
        "name": "Filtered Scene Objects Inspector",
        "description": "Inspect specific scene objects by ID, classname, kind (entity, convex_brush, brush_entity, mprefab, block_volume, map_zone, route, structure, prop, base_solid), or substring q with compact (<6 KB) or full (faces/UVs/KVs/I/O) detail.",
        "mimeType": "application/json",
    },
)

ALL_TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in TOOL_DEFINITIONS)

__all__ = [
    "ALL_TOOL_NAMES",
    "BUILD_RECIPE_CATALOG",
    "BUILD_RECIPE_NAMES",
    "PROMPT_DEFINITIONS",
    "PROMPT_NAMES",
    "RESOURCE_DEFINITIONS",
    "RESOURCE_TEMPLATES",
    "SERVER_INSTRUCTIONS",
    "TOOL_DEFINITIONS",
    "get_prompt",
]
