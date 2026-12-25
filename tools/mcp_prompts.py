"""MCP server instructions and workflow prompt definitions for Mapire 3.0 Studio.

Pure Python metadata & prompt builders (zero Qt, OpenGL, ``source/``, or ``ui/`` imports)
keeping ``tools/mapire_mcp.py`` (< 800 lines) and ``tools/mcp_schemas.py`` (< 1,000 lines)
comfortably below their boundary ratchets.
"""

from __future__ import annotations

from typing import Any, Mapping

SERVER_INSTRUCTIONS: str = "\n".join(
    (
        "Mapire 3.0 Studio MCP Fast-Lane Guidelines:",
        "1. Loop: read mapire_get_live_context (compact <6 KB default; use since_revision='auto' for deltas) + mapire://scene/topology or mapire://scene/objects, query exact terrain/LOS with mapire_sample_surface, then commit grouped edits via mapire_apply_scene_batch (1 atomic Ctrl+Z Undo step).",
        "2. Inspect catalogs via read-only resources (mapire://catalog/batch_ops, entities, props, mprefabs, materials, zones) with ?q=...&tag=...&detail=compact|full&limit=N before guessing classnames, paths, or materials.",
        "3. Units: Hammer Units (HU; 1 m ~= 52.49 HU), angles in degrees (Source angles='pitch yaw roll'; camera yaw 0=+Y, 90=+X), uniform prop/mprefab scale on the 0.05 grid in [0.25, 4.00].",
        "4. Dry-run first: test structural, terrain, or I/O batches with dry_run=true + run_guardians=true + rollback_on_new_leaks_or_splitters=true before committing; use capture_views + return_inline_images=true to verify visually in one roundtrip.",
        "5. Hard Source Engine Rules (mandatory, never violate):",
        "   - env_fog_controller MUST have fogenable='1', spawnflags='1' (Master), and explicit positive farz >= 49152 (NEVER farz='-1').",
        "   - sky_camera MUST carry exact undivided 1:1 world-unit fogstart/fogend (NEVER divide by 16).",
        "   - Never place banned models: lighttree04a/b/c, palms/palm01..04.mdl, or rockcliff_cluster* with skin 0.",
        "   - Foliage props require disableselfshadowing='1' and ignorenormals='1'.",
        "6. Non-destructive VMF editing: never edit the original .vmf directly; persist edits in *.mapire.json via mapire_save_checkpoint and use mapire_history for undo/redo/checkpoint restore.",
        "7. Fast verification: run mapire_run_studio_guardians (<5 ms) and mapire_simulate_io_logic before full mapire_audit_and_compile(run_compile=true); use mapire_patch_bsp_entities for <1 s entity-only BSP hotpatches.",
        "8. Never parse VMF/JSON files via shell or write ad-hoc generator scripts when a native MCP tool or resource covers the workflow.",
    )
)

PROMPT_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "blank_vmf_hammer_workflow",
        "description": "Start from a persistent empty Hammer-void .vmf on disk, build a grid-snapped sealed shell with valid Source 2013 lighting/fog, verify with guardians, and checkpoint.",
        "arguments": [
            {
                "name": "map_name",
                "description": "Target map stem (e.g. 'emp_alpine_outpost').",
                "required": False,
            },
            {
                "name": "structural_grid_hu",
                "description": "Worldspawn structural grid snap in HU (16, 32, or 64; default 16).",
                "required": False,
            },
            {
                "name": "atmosphere",
                "description": "Optional skyname/atmosphere preset (e.g. 'sky_day01_01' or 'alpine_moon_env').",
                "required": False,
            },
        ],
    },
    {
        "name": "clean_canvas_alpine_stage",
        "description": "Create a sealed 24,576 x 24,576 HU Power-3 displacement clean canvas (0 auto-dressing), sample elevations, sculpt graded terrain/corridors, place structures, and verify visually.",
        "arguments": [
            {
                "name": "map_name",
                "description": "Target map stem (e.g. 'emp_alpine_ridge').",
                "required": False,
            },
            {
                "name": "atmosphere",
                "description": "Atmosphere/3D skybox preset (default 'alpine_moon_env').",
                "required": False,
            },
            {
                "name": "seed",
                "description": "Deterministic integer seed (default 42).",
                "required": False,
            },
        ],
    },
    {
        "name": "leak_and_vis_triage",
        "description": "Diagnose and repair void leaks, func_areaportal bypasses, and worldspawn VIS splitters with zero-residue dry-run/rollback guards, then verify with an isolated compile.",
        "arguments": [
            {
                "name": "vehicle",
                "description": "Reference Empires vehicle for clearance checks (default 'nf_heavy').",
                "required": False,
            },
            {
                "name": "focus_sector",
                "description": "Optional minimap sector (e.g. 'C4') to focus first.",
                "required": False,
            },
        ],
    },
    {
        "name": "io_and_clearance_audit",
        "description": "Audit Source 2013 entity I/O chains, FGD schema validity, Empires vehicle pathing/ramps/chokepoints, and EMPIRES_INGAME build sites in a repeatable verification pass.",
        "arguments": [
            {
                "name": "vehicle",
                "description": "Reference Empires unit/vehicle (default 'nf_heavy').",
                "required": False,
            },
            {
                "name": "horizon_sec",
                "description": "I/O logic simulation horizon in seconds (default 60).",
                "required": False,
            },
            {
                "name": "build_check_building",
                "description": "Optional Empires building to verify ('refinery', 'barracks', 'vehicle_factory').",
                "required": False,
            },
        ],
    },
)

PROMPT_NAMES: frozenset[str] = frozenset(p["name"] for p in PROMPT_DEFINITIONS)


def _arg_str(arguments: Mapping[str, Any] | None, key: str, default: str) -> str:
    if not isinstance(arguments, Mapping):
        return default
    raw = arguments.get(key)
    text = str(raw).strip() if raw is not None else ""
    return text or default


def get_prompt(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve an MCP ``prompts/get`` request into structured prompt messages."""
    prompt_name = str(name or "").strip()
    if prompt_name not in PROMPT_NAMES:
        raise KeyError(f"Unknown prompt: {prompt_name!r}")

    if prompt_name == "blank_vmf_hammer_workflow":
        map_name = _arg_str(arguments, "map_name", "emp_blank_map")
        grid = _arg_str(arguments, "structural_grid_hu", "16")
        atm = _arg_str(arguments, "atmosphere", "default")
        text = (
            f"Execute a clean blank-VMF Hammer-void build for '{map_name}' (structural_grid_hu={grid}, atmosphere={atm}):\n"
            f"1. Call mapire_load_or_generate(mode='blank_vmf', map_name='{map_name}', structural_grid_hu={grid}, atmosphere='{atm}').\n"
            "2. Read mapire://catalog/batch_ops and mapire://catalog/materials?tag=concrete,tool&detail=compact before authoring brushes.\n"
            "3. Build the outer sealed structural worldspawn enclosure on the structural grid (16/32/64 HU) and put non-sealing detail geometry in func_detail, plus valid light_environment, env_fog_controller (fogenable='1', spawnflags='1', farz>=49152), and interior test spawns.\n"
            "4. Validate every batch with dry_run=true, run_guardians=true, rollback_on_new_leaks_or_splitters=true before committing; use capture_views with return_inline_images=true on commit.\n"
            "5. Persist with mapire_save_checkpoint(checkpoint_label='shell_sealed') and verify with mapire_audit_and_compile(profile='FAST_HDR', run_compile=true)."
        )
        return {
            "description": PROMPT_DEFINITIONS[0]["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if prompt_name == "clean_canvas_alpine_stage":
        map_name = _arg_str(arguments, "map_name", "emp_alpine_stage")
        atm = _arg_str(arguments, "atmosphere", "alpine_moon_env")
        seed = _arg_str(arguments, "seed", "42")
        text = (
            f"Build an alpine stage on a clean Power-3 displacement canvas for '{map_name}' (atmosphere='{atm}', seed={seed}):\n"
            f"1. Call mapire_load_or_generate(mode='clean_canvas', map_name='{map_name}', atmosphere='{atm}', seed={seed}).\n"
            "2. Read mapire://scene/topology to inspect skybox_bounds_hu (keep all geometry below max_safe_z_hu), kill_trigger_z_bands, and base/spawn coordinates.\n"
            "3. Use mapire_sample_surface to sample exact ground Z, slopes, and LOS along planned corridors before sculpting or placing props.\n"
            "4. Sculpt plateaus/corridors and place structures/recipes via mapire_apply_scene_batch(dry_run=true, run_guardians=true) first, then commit with capture_views={'include_current_view': true, 'focus_touched': true, 'return_inline_images': true}.\n"
            "5. Verify vehicle driveability via mapire_probe_tactics_and_vehicle and save a named checkpoint via mapire_save_checkpoint."
        )
        return {
            "description": PROMPT_DEFINITIONS[1]["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if prompt_name == "leak_and_vis_triage":
        vehicle = _arg_str(arguments, "vehicle", "nf_heavy")
        sector = _arg_str(arguments, "focus_sector", "")
        focus_line = f" (start by calling mapire_focus_or_select(sector='{sector}'))." if sector else "."
        text = (
            f"Run a full leak, areaportal, and VIS-splitter triage pass (reference vehicle='{vehicle}'){focus_line}\n"
            "1. Call mapire_get_live_context() to check workflow, revision, and dirty state.\n"
            f"2. Call mapire_run_studio_guardians(vehicle='{vehicle}', include_vis_splitters=true, include_areaportals=true, include_leak_radar=true, include_fgd_schema=true, full_report=true).\n"
            "3. Inspect flagged object/brush IDs via mapire://scene/objects?ids=<id1,id2>&detail=full (never dump the entire scene).\n"
            "4. Fix VIS splitters (convert non-sealing worldspawn detail brushes to func_detail), seal leak gaps/areaportal bypasses, and verify Hard Source Rules (farz>=49152, sky_camera 1:1 fog, no banned props) in a dry_run=true + rollback_on_new_leaks_or_splitters=true batch before committing.\n"
            "5. Confirm 0 leaks and 0 VIS splitters with mapire_audit_and_compile(profile='FAST_HDR', run_compile=true) and capture proof views."
        )
        return {
            "description": PROMPT_DEFINITIONS[2]["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    # io_and_clearance_audit
    vehicle = _arg_str(arguments, "vehicle", "nf_heavy")
    horizon = _arg_str(arguments, "horizon_sec", "60")
    building = _arg_str(arguments, "build_check_building", "refinery")
    text = (
        f"Execute a deterministic Empires I/O, FGD schema, and vehicle clearance audit (vehicle='{vehicle}', horizon_sec={horizon}, build_check_building='{building}'):\n"
        "1. Read mapire://scene/topology and mapire://scene/check_report to map spawns, capture points, gates, and active warnings.\n"
        f"2. Run mapire_simulate_io_logic(horizon_sec={horizon}, auto_advance_timers=true) to verify entity I/O chains, broken targets, and loop safety.\n"
        f"3. Run mapire_run_studio_guardians(vehicle='{vehicle}', include_fgd_schema=true, include_tracktrain=true, include_clearance=true, build_check_building='{building}', full_report=true).\n"
        f"4. Probe primary assault corridors with mapire_probe_tactics_and_vehicle(unit='{vehicle}', include_check_report=true) and check key ramp slopes / sightlines via mapire_sample_surface.\n"
        "5. Summarize blocking failures with exact object IDs and world coordinates (HU), proposing a minimal dry_run-verified remediation batch."
    )
    return {
        "description": PROMPT_DEFINITIONS[3]["description"],
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


__all__ = [
    "PROMPT_DEFINITIONS",
    "PROMPT_NAMES",
    "SERVER_INSTRUCTIONS",
    "get_prompt",
]
