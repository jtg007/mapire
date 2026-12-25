"""Single authoritative self-describing catalog for ``mapire_apply_scene_batch`` ops & ``build_recipes``.

Backs ``mapire://catalog/batch_ops`` (``?q=<op_or_recipe>&detail=compact|full&limit=N``) in
``< 1 ms`` and strictly ``< 6,144`` bytes in compact mode so coding agents never need to
read ``core/agent_*_batch.py`` source files to learn exact operation keys, units, or examples.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Mapping, Sequence

BATCH_OPS_CATALOG_BUDGET_BYTES: int = 5950
_AUTO_FULL_MAX_HITS: int = 4


@dataclass(frozen=True)
class BatchOpSpec:
    """Authoritative metadata for one ``mapire_apply_scene_batch`` operation."""

    op: str
    category: str
    summary: str
    required: tuple[str, ...]
    optional: Mapping[str, str]
    units: str
    example: Mapping[str, Any]
    aliases: tuple[str, ...] = ()
    workflows: tuple[str, ...] = ("vmf_overlay", "procedural")

    def to_compact_dict(self, *, include_ex: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op, "req": list(self.required)}
        if self.units:
            out["u"] = self.units
        if include_ex:
            out["ex"] = dict(self.example)
        return out

    def to_full_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": self.op,
            "category": self.category,
            "summary": self.summary,
            "workflows": list(self.workflows),
            "required": list(self.required),
            "optional": dict(self.optional),
            "units": self.units,
            "example": dict(self.example),
        }
        if self.aliases:
            out["aliases"] = list(self.aliases)
        return out


@dataclass(frozen=True)
class BuildRecipeSpec:
    """Authoritative metadata for one ``expand_recipe`` macro build recipe."""

    recipe: str
    summary: str
    required: tuple[str, ...]
    optional: Mapping[str, str]
    units: str
    example: Mapping[str, Any]

    def to_compact_dict(self, *, include_ex: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"recipe": self.recipe, "req": list(self.required)}
        if self.units:
            out["u"] = self.units
        if include_ex:
            out["ex"] = dict(self.example)
        return out

    def to_full_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "summary": self.summary,
            "required": list(self.required),
            "optional": dict(self.optional),
            "units": self.units,
            "example": dict(self.example),
        }


def _op(
    op: str, cat: str, summary: str, req: Sequence[str], opt: Mapping[str, str],
    units: str, ex: Mapping[str, Any], *, aliases: Sequence[str] = (),
    workflows: Sequence[str] = ("vmf_overlay", "procedural"),
) -> BatchOpSpec:
    return BatchOpSpec(op, cat, summary, tuple(req), dict(opt), units, dict(ex), tuple(aliases), tuple(workflows))


_SNAP: dict[str, str] = {
    "drop_to_ground": "bool", "ground_clearance_hu": "HU", "align_to_ground_normal": "0..1",
    "verify_hull_free": "false|'strict'|'nudge'", "max_nudge_hu": "HU (128)",
}

BATCH_OP_SPECS: tuple[BatchOpSpec, ...] = (
    # Entities / Props / Prefabs / Zones / Routes
    _op("place_entity", "entity", "Place point entity with BVH snap & 4-way symmetry.",
        ("classname", "origin"), {"angles": "[p,y,r] deg", "yaw_degrees": "deg", "model": "mdl", "skin": "int", "scale": "0.25..4", "keyvalues": "{k:v}", "ground_snap": "bool", "mirror": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y", **_SNAP},
        "HU,deg", {"op": "place_entity", "classname": "emp_info_player_imp", "origin": [0, 0, 64]}, aliases=("add_entity",), workflows=("vmf_overlay",)),
    _op("place_prop", "entity", "Place prop_static or manual prop on 0.05 scale grid.",
        ("origin",), {"model": "mdl", "kind_id": "str", "angles": "[p,y,r] deg", "yaw_degrees": "deg", "skin": "int", "scale": "0.25..4", "keyvalues": "{k:v}", "mirror": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y", **_SNAP},
        "HU,deg", {"op": "place_prop", "model": "models/props_c17/oildrum001.mdl", "origin": [128, 0, 0]}, aliases=("add_prop",)),
    _op("place_structure", "entity", "Place parametric brush structure (bunker, bridge, ramp, tower).",
        ("kind", "origin"), {"yaw_degrees": "deg", "length_hu": "HU", "width_hu": "HU", "height_hu": "HU", "faction": "BE|NF", "mirror": "bool"},
        "HU,deg", {"op": "place_structure", "kind": "bunker", "origin": [0, 512, 0]}, aliases=("add_structure",)),
    _op("place_mprefab", "entity", "Place compiled .mprefab/.glb with live GL/PHY autoload & 4-way symmetry.",
        ("origin",), {"mprefab_path": "path|.glb", "asset_id": "id", "yaw_degrees": "deg", "scale": "0.25..4", "skin": "int", "carve_pocket": "bool", "mirror": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y", **_SNAP},
        "HU,deg", {"op": "place_mprefab", "asset_id": "nf_wall_large_01", "origin": [0, 512, 0]}, aliases=("add_mprefab",)),
    _op("place_block_volume", "zone", "Create clip/hurt/no-build/bot MapZone or VMF block volume.",
        ("zone_kind",), {"points_xy": "[[x,y]] HU", "bounds_min": "[x,y,z] HU", "bounds_max": "[x,y,z] HU", "team": "ALL|BE|NF", "height_hu": "HU", "label": "str"},
        "HU", {"op": "place_block_volume", "zone_kind": "clip_all", "bounds_min": [-128, -64, 0], "bounds_max": [128, 64, 256]}, aliases=("add_zone", "place_zone")),
    _op("place_route", "zone", "Add vehicle/flank road corridor polyline.",
        ("points",), {"width_hu": "HU (512)", "route_type": "MAIN|FLANK|SIDE", "add_decal": "bool", "mirror": "bool"},
        "HU", {"op": "place_route", "points": [[0, 0], [1024, 0]], "width_hu": 512}, aliases=("add_route",)),
    _op("move", "mutation", "Move/rotate entity, prop, structure, or mprefab ($step_N & BVH snap).",
        ("item_id",), {"kind": "entity|prop|structure|mprefab|resource", "origin": "[x,y,z] HU", "angles": "[p,y,r] deg", "yaw_degrees": "deg", "scale": "0.25..4", **_SNAP},
        "HU,deg", {"op": "move", "item_id": "$step_0", "origin": [256, 0, 64]}, aliases=("rotate", "transform")),
    _op("scale_prop", "mutation", "Scale stock prop_static / manual props on 0.05 grid [0.25..4.00].",
        ("scale",), {"item_id": "id", "item_ids": "[id]"},
        "ratio", {"op": "scale_prop", "item_id": "prop_001", "scale": 1.25}),
    _op("scale_mprefab", "mutation", "Scale .mprefab instances on 0.05 grid [0.25..4.00].",
        ("scale",), {"item_id": "id", "item_ids": "[id]"},
        "ratio", {"op": "scale_mprefab", "item_id": "mprefab_001", "scale": 1.5}, aliases=("scale",)),
    _op("delete", "mutation", "Non-destructively delete entity, prop, structure, mprefab, zone, or route.",
        ("item_id",), {"kind": "entity|prop|structure|mprefab|block_volume|route|resource"},
        "", {"op": "delete", "kind": "entity", "item_id": "ent_0001"}),
    _op("set_keyvalues", "mutation", "Set FGD keyvalues on VMF entity (enforces Hard Source Engine Rules).",
        ("item_id", "keyvalues"), {"object_id": "alias"},
        "", {"op": "set_keyvalues", "item_id": "$step_0", "keyvalues": {"targetname": "gate_r"}}, aliases=("set_kv",), workflows=("vmf_overlay",)),
    _op("add_entity_io", "mutation", "Append/replace Entity I/O connections (rejects ',' and ESC).",
        ("item_id", "output", "target", "input_name"), {"params": "str", "delay": "s", "times": "int (-1)", "connections": "list"},
        "s", {"op": "add_entity_io", "item_id": "$step_0", "output": "OnTrigger", "target": "doors", "input_name": "Open", "delay": 0.05}, aliases=("set_entity_io",), workflows=("vmf_overlay",)),
    _op("set_atmosphere", "mutation", "Update skyname, sun pitch/yaw, lighting, fog & farz (>=49152 HU).",
        (), {"skyname": "str", "sun_pitch": "deg", "sun_yaw": "deg", "sun_light": "RGBA", "ambient_light": "RGBA", "fog_color": "RGB", "fog_start": "HU", "fog_end": "HU", "farz": "HU (>=49152)"},
        "HU,deg", {"op": "set_atmosphere", "skyname": "mapire_alpine_moon", "farz": 65536}, aliases=("set_lighting",)),
    # ConvexBrush & Safe-CSG
    _op("create_convex_brush", "brush", "Create watertight ConvexBrush (box, oriented box, wedge, planes, points) with declarative uv_mode.",
        (), {"brush_id": "id", "shape": "box|wedge|ramp", "bounds_min": "[x,y,z] HU", "bounds_max": "[x,y,z] HU",
             "origin": "[x,y,z] HU", "center": "[x,y,z] HU", "size_hu": "[l,w,h] HU", "yaw_degrees": "deg",
             "ramp_dir": "+u|-u|+v|-v", "faces": "[face]", "points": "[[x,y,z]]", "material": "vmt",
             "target_class": "func_detail|worldspawn", "auto_nodraw_hidden": "bool",
             "uv_mode": "world_wrap|fit_1d_bottom|fit_1d_top|fit_1d_full", "tex_height_px": "int (1024)",
             "band_height_hu": "HU", "u_scale": "float (0.25)", "fit_u": "bool",
             "grid_snap_hu": "16|32|64", "allow_off_grid_worldspawn": "bool", "mirror": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y", "label": "str"},
        "HU,deg,px", {"op": "create_convex_brush", "bounds_min": [0, 0, 0], "bounds_max": [256, 32, 128], "uv_mode": "fit_1d_bottom"}),
    _op("update_convex_brush", "brush", "Translate, rotate, re-material, re-class, or apply uv_mode on a ConvexBrush.",
        ("brush_id",), {"translate": "[dx,dy,dz] HU", "rotate": "[p,y,r] deg", "pivot": "[x,y,z] HU", "texture_lock": "bool",
                        "material": "vmt", "face_index": "int", "face_materials": "{idx:vmt}", "target_class": "func_detail|worldspawn",
                        "uv_mode": "world_wrap|fit_1d_bottom|fit_1d_top|fit_1d_full", "tex_height_px": "int (1024)", "label": "str"},
        "HU,deg,px", {"op": "update_convex_brush", "brush_id": "$step_0", "uv_mode": "fit_1d_bottom"}),
    _op("delete_convex_brush", "brush", "Delete 1..N ConvexBrush solids and prune orphaned brush entities.",
        ("brush_id",), {"brush_ids": "[id]"},
        "", {"op": "delete_convex_brush", "brush_id": "brush_0001"}),
    _op("push_pull_brush_face", "brush", "Offset one half-space face along its outward normal with Texture-Lock.",
        ("brush_id", "face_selector", "delta_hu"), {"face_index": "int", "texture_lock": "bool", "clamp": "bool"},
        "HU", {"op": "push_pull_brush_face", "brush_id": "$step_0", "face_selector": "+z", "delta_hu": 32}),
    _op("deform_brush_edge_or_vertices", "brush", "Move an edge or vertices and rebuild exact f64 convex hull.",
        ("brush_id",), {"edge": "idx|[fa,fb]|[v0,v1]", "delta_xyz": "[dx,dy,dz] HU", "moved_vertices": "{idx:[x,y,z]}", "texture_lock": "bool"},
        "HU", {"op": "deform_brush_edge_or_vertices", "brush_id": "$step_0", "edge": ["+z", "+x"], "delta_xyz": [0, 0, -32]}),
    _op("bevel_brush_edge", "brush", "Symmetric bisector chamfer on 1..N edges.",
        ("brush_id", "inset_hu"), {"edge": "spec", "edges": "[spec]", "material": "vmt", "texture_lock": "bool", "clamp": "bool"},
        "HU", {"op": "bevel_brush_edge", "brush_id": "$step_0", "edge": ["+z", "+x"], "inset_hu": 12}),
    _op("clip_convex_brush", "brush", "Slice ConvexBrush by 3D plane (keep='front'|'back'|'both').",
        ("brush_id", "plane_point", "plane_normal"), {"keep": "front|back|both", "cap_material": "vmt"},
        "HU", {"op": "clip_convex_brush", "brush_id": "$step_0", "plane_point": [0, 0, 64], "plane_normal": [0, 0, 1]}),
    _op("hollow_convex_brush", "brush", "Hollow box into 6 zero-overlap slabs with $step_N.<role> refs.",
        ("brush_id", "wall_thickness_hu"), {"interior_material": "vmt"},
        "HU", {"op": "hollow_convex_brush", "brush_id": "$step_0", "wall_thickness_hu": 24}),
    _op("punch_brush_opening", "brush", "Stamp opening (infantry_door|double_door|bunker_embrasure|hangar_gate).",
        ("brush_id",), {"face_selector": "+x|-x|+y|-y|idx", "preset": "str", "width_hu": "HU", "height_hu": "HU", "sill_offset_hu": "HU", "reveal_material": "vmt"},
        "HU", {"op": "punch_brush_opening", "brush_id": "$step_0", "face_selector": "+x", "preset": "hangar_gate"}),
    _op("wrap_brush_face_uv", "brush", "Edge/planar UV wrap or declarative 1D band fit (fit_1d_bottom|top|full).",
        ("brush_id",), {"source_brush_id": "id", "target_brush_id": "id", "source_face": "sel", "target_face": "sel",
                        "mode": "edge_wrap|planar|world_wrap|fit_1d_bottom|fit_1d_top|fit_1d_full", "uv_mode": "alias",
                        "tex_height_px": "int (1024)", "band_height_hu": "HU", "u_scale": "float", "fit_u": "bool"},
        "HU,px", {"op": "wrap_brush_face_uv", "brush_id": "$step_0", "target_face": "+x", "uv_mode": "fit_1d_bottom"}),
    # Brush Entities & Base VMF Thaw
    _op("tie_brushes_to_entity", "brush_entity", "Bind 1..N ConvexBrushes into one @SolidClass (func_door, trigger_hurt, func_areaportal) with 4-way movedir mirroring.",
        ("brush_ids", "classname"), {"properties": "{k:v}", "origin_hu": "[x,y,z] HU", "connections": "[[out,spec]]", "apply_tool_material": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "tie_brushes_to_entity", "brush_ids": ["$step_0"], "classname": "func_door", "properties": {"wait": "-1"}}),
    _op("update_brush_entity", "brush_entity", "Update properties, classname, origin, connections, or member brushes.",
        ("brush_entity_id",), {"classname": "str", "properties": "{k:v}", "replace_properties": "bool", "connections": "list", "add_brush_ids": "[id]", "remove_brush_ids": "[id]"},
        "HU", {"op": "update_brush_entity", "brush_entity_id": "$step_0", "properties": {"speed": "96"}}),
    _op("move_brushes_to_world", "brush_entity", "Detach ConvexBrushes from a BrushEntity back to worldspawn.",
        (), {"brush_ids": "[id]", "brush_entity_id": "id"},
        "", {"op": "move_brushes_to_world", "brush_entity_id": "$step_0"}),
    _op("thaw_base_vmf_solid", "brush_entity", "Non-destructively convert base VMF solid into editable ConvexBrush.",
        (), {"solid_id": "int", "point_hu": "[x,y,z] HU", "ray_origin": "[x,y,z]", "ray_direction": "[dx,dy,dz]", "tie_to_classname": "str", "allow_sealer_override": "bool"},
        "HU", {"op": "thaw_base_vmf_solid", "solid_id": 42, "tie_to_classname": "func_detail"}, workflows=("vmf_overlay",)),
    _op("reset_thawed_solid_to_base", "brush_entity", "Restore thawed base VMF solid to original read-only state.",
        (), {"solid_id": "int", "brush_id": "id"},
        "", {"op": "reset_thawed_solid_to_base", "solid_id": 42}, workflows=("vmf_overlay",)),
    # Terrain & Exclusives
    _op("snap_terrain_to_brushes", "terrain", "Auto-Foundation beneath brushes with ramp poke-through guard.",
        ("brush_ids",), {"skirt_width_hu": "HU", "embed_offset_hu": "HU", "max_slope_deg": "deg", "paint_seam_alpha": "bool", "mirror": "bool"},
        "HU,deg", {"op": "snap_terrain_to_brushes", "brush_ids": ["$step_0"]}),
    _op("sculpt_plateau_region", "terrain", "Flatten/grade polygon plateau on Power-3 displacements or heightfield (updates BVH mid-batch).",
        ("polygon_hu", "target_z_hu"), {"falloff_hu": "HU (384)", "blend_material": "str", "mirror_180": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "sculpt_plateau_region", "polygon_hu": [[-256, -256], [256, -256], [256, 256], [-256, 256]], "target_z_hu": 256}),
    _op("carve_graded_corridor", "terrain", "Carve Catmull-Rom slope-clamped road corridor (<=14 deg) with supersampled alpha feathering.",
        ("waypoints_hu",), {"road_width_hu": "HU (512)", "shoulder_falloff_hu": "HU (384)", "max_slope_deg": "deg (14.0)", "smooth_passes": "int (2)", "blend_material": "str", "mirror_180": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "carve_graded_corridor", "waypoints_hu": [[0, -1024, 0], [0, 1024, 256]], "road_width_hu": 512, "max_slope_deg": 14.0}),
    _op("sculpt_alpine_ridge", "terrain", "Sculpt ridged-multifractal alpine crest with asymmetric cliffs, talus & couloirs (0.000 HU seams).",
        (), {"ridge_polyline_hu": "[[x,y(,z)]] HU", "polygon_hu": "[[x,y]] HU", "amplitude_hu": "HU (960)", "peak_z_hu": "HU", "width_hu": "HU (2048)", "ridge_sharpness": "1..5 (2.4)", "asymmetry": "-0.6..0.6", "couloir_depth_hu": "HU", "talus_iterations": "int", "exclude_polygons": "[[[x,y]]]", "protect_structures_radius_hu": "HU (256)", "seed": "int", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "sculpt_alpine_ridge", "ridge_polyline_hu": [[-1024, 0], [1024, 0]], "amplitude_hu": 960, "ridge_sharpness": 2.6}, workflows=("vmf_overlay",)),
    _op("erode_terrain_region", "terrain", "Apply D8 hydraulic couloirs & thermal talus erosion to VMF displacements with structure protection.",
        (), {"polygon_hu": "[[x,y]] HU", "falloff_hu": "HU (256)", "couloir_depth_hu": "HU (140)", "couloir_steps": "int (14)", "talus_angle_deg": "25..42 (31)", "talus_iterations": "int (10)", "exclude_polygons": "[[[x,y]]]", "protect_structures_radius_hu": "HU (256)", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "erode_terrain_region", "couloir_depth_hu": 140, "talus_iterations": 10}, workflows=("vmf_overlay",)),
    _op("recompute_displacement_alpha", "terrain", "Compute physical snow(0)/rock(255) displacement alpha from slope, curvature, aspect & elevation.",
        (), {"region_polygon": "[[x,y]] HU", "slope_snow_full_deg": "deg (22)", "slope_rock_full_deg": "deg (34)", "curvature_weight": "0..0.6", "aspect_weight": "0..0.3", "noise_amplitude": "0..0.35", "protect_road_blends": "bool (True)", "exclude_polygons": "[[[x,y]]]", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "deg", {"op": "recompute_displacement_alpha", "slope_snow_full_deg": 22.0, "slope_rock_full_deg": 34.0}, workflows=("vmf_overlay",)),
    _op("paint_displacement_material", "terrain", "Paint seamless multi-biome WVT material onto displacement tiles (auto-locks seam alpha=0).",
        ("material",), {"polygon_hu": "[[x,y]] HU", "waypoints_hu": "[[x,y]] HU", "width_hu": "HU (512)", "falloff_hu": "HU (256)", "paint_alpha": "0..1 (0.85)", "max_slope_deg": "deg (24)", "noise_amplitude": "0..0.45", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "paint_displacement_material", "material": "mapire_alpine_moon/blend_alpine_snow_gravel_01", "polygon_hu": [[-512, -512], [512, -512], [512, 512], [-512, 512]]}, workflows=("vmf_overlay",)),
    _op("stitch_structure_to_terrain", "terrain", "Embed mprefabs/brushes/polygons into surrounding terrain collar with snowdrift/scree alpha.",
        (), {"mprefab_ids": "[id]", "brush_ids": "[id]", "footprint_polygons_hu": "[[[x,y]]]", "collar_width_hu": "HU (256)", "embed_offset_hu": "HU (-8)", "collar_alpha_mode": "auto|snowdrift|scree|none", "protect_roads": "bool (True)", "exclude_polygons": "[[[x,y]]]", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "stitch_structure_to_terrain", "brush_ids": ["$step_0"], "collar_width_hu": 256}, workflows=("vmf_overlay",)),
    _op("carve_cliff_pocket", "terrain", "Carve procedural cliff pocket behind a placed mprefab.",
        ("instance_id",), {"mirror": "bool"},
        "", {"op": "carve_cliff_pocket", "instance_id": "$step_0"}, workflows=("procedural",)),
    _op("generate_outdoor_weather", "exclusive", "Generate roof-aware 1-edict func_precipitation weather volume.",
        (), {"preciptype": "snow|rain|ash", "density": "0..100", "rendercolor": "R G B", "targetname": "str"},
        "", {"op": "generate_outdoor_weather", "preciptype": "snow", "density": 35}),
    _op("clear_outdoor_weather", "exclusive", "Remove auto-generated outdoor weather volumes.",
        (), {"targetname": "str"},
        "", {"op": "clear_outdoor_weather"}),
    _op("replace_blockout_with_model", "exclusive", "Swap blockout brushes for .mprefab/.glb + 16-HU Auto-VIS-Sealer.",
        ("brush_ids",), {"mprefab_path": "path|.glb", "asset_id": "id", "sealer_mode": "worldspawn_vis_nodraw|none", "inset_hu": "HU"},
        "HU", {"op": "replace_blockout_with_model", "brush_ids": ["$step_0"], "asset_id": "nf_wall_large_01"}),
    # Guardians / Details / Finish / Recipes
    _op("fix_vis_splitters_to_detail", "guardian", "Convert flagged worldspawn VIS splitters to func_detail (protects sealers).",
        (), {"target_ids": "'all_flagged'|[id]"},
        "", {"op": "fix_vis_splitters_to_detail", "target_ids": "all_flagged"}, aliases=("fix_vis_splitters_to_func_detail",)),
    _op("place_vis_helper", "guardian", "Place VIS-helper volume (vis_blocker|hint_plane|func_viscluster) into mapire_vis_helpers.",
        ("kind", "bounds_min", "bounds_max"), {"volume_id": "id", "label": "str", "mirror": "bool"},
        "HU", {"op": "place_vis_helper", "kind": "hint_plane", "bounds_min": [0, 0, 256], "bounds_max": [512, 512, 320]}, aliases=("add_vis_helper",), workflows=("vmf_overlay",)),
    _op("delete_vis_helper", "guardian", "Remove 1..N VIS-helper volumes from overlay.",
        ("volume_id",), {"volume_ids": "[id]"},
        "", {"op": "delete_vis_helper", "volume_id": "vh_1"}, workflows=("vmf_overlay",)),
    _op("create_tracktrain_route", "detail", "Build +X-law func_tracktrain + path_track + prop_dynamic_override.",
        ("waypoints_hu",), {"mode": "loop|ping_pong|one_way", "speed_hu_s": "HU/s (180)", "model_path": "mdl", "prefix": "str"},
        "HU,HU/s", {"op": "create_tracktrain_route", "waypoints_hu": [[0, 0, 128], [512, 0, 128]]}),
    _op("create_rope_span", "detail", "Create 2..N move_rope / keyframe_rope cable spans with sag.",
        ("anchors_hu",), {"sag_hu": "HU", "width_hu": "HU", "rope_material": "vmt", "prefix": "str"},
        "HU", {"op": "create_rope_span", "anchors_hu": [[0, 0, 256], [512, 0, 256]], "sag_hu": 32}),
    _op("place_or_update_surface_overlay", "detail", "Place 4-corner info_overlay decal with automatic side attachment & 4-way UV symmetry.",
        ("origin_hu", "material"), {"normal": "[nx,ny,nz]", "width_hu": "HU", "height_hu": "HU", "yaw_deg": "deg", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "place_or_update_surface_overlay", "origin_hu": [0, 0, 64], "material": "decals/decal_signroute001a"}),
    _op("place_spline_overlay_ribbon", "detail", "Chain mitered 4-corner info_overlay road/track ribbon along Catmull-Rom spline (<=64 sides/seg).",
        ("waypoints_hu",), {"width_hu": "HU (512)", "segment_length_hu": "HU (256)", "v_tile_hu": "HU", "material": "vmt", "render_order": "0..3", "projection_depth_hu": "HU (96)", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "place_spline_overlay_ribbon", "waypoints_hu": [[0, -512], [256, 0], [0, 512]], "width_hu": 384}, workflows=("vmf_overlay",)),
    _op("create_arch_or_cylinder_brushes", "detail", "Generate zero-overlap UV-continuous segmented arch/tunnel/pipe/silo.",
        ("center_hu",), {"axis": "X|Y|Z", "outer_radius_hu": "HU", "wall_thickness_hu": "HU", "length_hu": "HU", "arc_deg": "deg", "segments": "3..32", "material": "vmt"},
        "HU,deg", {"op": "create_arch_or_cylinder_brushes", "center_hu": [0, 0, 192], "axis": "Y", "outer_radius_hu": 288, "segments": 8}),
    _op("auto_place_atmosphere_nodes", "finish", "Place roof-aware +64 HU env_cubemap & paired env_soundscape nodes.",
        (), {"bounds_xy": "[x0,y0,x1,y1] HU", "min_cubemap_spacing_hu": "HU", "mirror_180": "bool"},
        "HU", {"op": "auto_place_atmosphere_nodes", "min_cubemap_spacing_hu": 512}),
    _op("optimize_brush_lightmap_scales", "finish", "Assign adaptive 8/16/32/64 lightmapscale to visible ConvexBrushes.",
        (), {"brush_ids": "[id]", "fine_scale": "8", "near_scale": "16", "large_scale": "32"},
        "HU/luxel", {"op": "optimize_brush_lightmap_scales"}),
    _op("optimize_props", "finish", "Assign bbox fade & foliage VRAD flags to prop_statics.",
        (), {"overwrite_existing_fade": "bool"},
        "", {"op": "optimize_props"}),
    _op("convert_dynamic_lights", "finish", "Replace light_dynamic with baked light_spot + env_sprite.",
        (), {"add_signal_sprite": "bool"},
        "", {"op": "convert_dynamic_lights"}),
    _op("place_abyss_cloud_sea", "finish", "Place 0-edict BVH-cleared soft-alpha cloud decks, $additive canyon mist cards & optional cloud banks.",
        (), {"bounds_xy": "[x0,y0,x1,y1] HU", "region_polygon_hu": "[[x,y]] HU", "layer_heights_hu": "[z] HU", "base_z_hu": "HU (-260)", "cliff_clearance_hu": "HU (192)", "fog_color": "R G B", "add_canyon_mist_cards": "bool (True)", "mist_card_count": "0..24 (6)", "cloud_bank_mprefab_path": "path", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "place_abyss_cloud_sea", "base_z_hu": -260, "cliff_clearance_hu": 192}, workflows=("vmf_overlay",)),
    _op("sync_3d_skybox_horizon", "finish", "Sync 1:16 3D-skybox distant massifs, cloud-sea rings & sky_camera (undivided world fog).",
        (), {"half_extent_hu": "HU (12288)", "sky_origin_hu": "[x,y,z] HU", "north_profile": "cloud_abyss|mountain_massif", "south_profile": "cloud_abyss|mountain_massif", "east_profile": "cloud_abyss|mountain_massif", "west_profile": "cloud_abyss|mountain_massif", "fog_color": "R G B", "fog_start_hu": "HU", "fog_end_hu": "HU", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU", {"op": "sync_3d_skybox_horizon", "north_profile": "cloud_abyss", "south_profile": "mountain_massif", "symmetry_mode": "mirror_x"}, workflows=("vmf_overlay",)),
    _op("expand_recipe", "recipe", "Expand parametric build recipe into brushes, entities & foundation in 1 Undo.",
        ("recipe",), {"params": "dict (or inline keys)", "mirror_180": "bool", "symmetry_mode": "none|point_180|mirror_x|mirror_y"},
        "HU,deg", {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 0]}),
)

BUILD_RECIPE_SPECS: tuple[BuildRecipeSpec, ...] = (
    BuildRecipeSpec("fortified_parapet_line", "3D-polyline parapet/wall with valley probe, Auto-Foundation & playerclip bevels.",
                    ("centerline_hu",), {"valley_side": "auto|left|right|flat", "style": "convex_concrete|parapet_mprefab|nf_wall", "auto_foundation": "bool", "add_playerclip_bevel": "bool", "mirror_180": "bool"},
                    "HU", {"op": "expand_recipe", "recipe": "fortified_parapet_line", "centerline_hu": [[0, 0], [512, 0]]}),
    BuildRecipeSpec("bunker_emplacement", "Hollowed ConvexBrush bunker with embrasure, beveled roof, 16-HU VIS sealer & playerclip corners.",
                    ("origin_hu",), {"facing_yaw_deg": "deg", "footprint_hu": "[L,W] HU", "slit_direction_deg": "deg", "theme": "be|nf|neutral", "auto_foundation": "bool", "mirror_180": "bool"},
                    "HU,deg", {"op": "expand_recipe", "recipe": "bunker_emplacement", "origin_hu": [0, 0, 0], "facing_yaw_deg": 90}),
    BuildRecipeSpec("cleared_build_yard", "Clear decorative props in polygon, flatten terrain & verify EMPIRES_INGAME Refinery+VF+Barracks.",
                    ("region_polygon_hu",), {"center_hu": "[x,y] HU", "size_hu": "[W,H] HU", "target_z_hu": "HU|'auto'", "skirt_width_hu": "HU (384)", "faction": "NF|BE", "verify_empires_yard": "bool", "mirror_180": "bool"},
                    "HU", {"op": "expand_recipe", "recipe": "cleared_build_yard", "center_hu": [0, 0], "size_hu": [1536, 1536]}),
    BuildRecipeSpec("armored_seeder_gate", "Concrete portal with split func_door (wait=-1, 1-HU seam), apron, flank clips, lights & Auto-Foundation.",
                    ("origin_hu",), {"yaw_deg": "deg", "clear_width_hu": "HU (480)", "clear_height_hu": "HU (282)", "gate_id_prefix": "str", "auto_foundation": "bool", "mirror_180": "bool"},
                    "HU,deg", {"op": "expand_recipe", "recipe": "armored_seeder_gate", "origin_hu": [0, 0, 0], "yaw_deg": 0}),
    BuildRecipeSpec("mountain_tunnel_blast_gate", "Recessed alpine tunnel portal: splayed wing walls (plinth fit_1d_bottom + formwork world_wrap), trim lintel (fit_1d_full), arched tunnel_liner vault, 16-HU VIS-sealer collar, 192-HU recessed split blast doors (spawnflags=2048, fit_1d_bottom), baked light_spot wash & switchable env_sprite beacons + Unlock->Open relay.",
                    ("origin_hu",), {"yaw_deg": "deg (0)", "clear_width_hu": "HU (480)", "clear_height_hu": "HU (288)", "recess_depth_hu": "HU (192)", "wing_length_hu": "HU (256)", "wing_flare_deg": "deg (28)", "gate_id_prefix": "str ('tunnel_gate')", "wire_unlock_relay": "bool (True)", "auto_foundation": "bool (True)", "mirror_180": "bool (False)"},
                    "HU,deg", {"op": "expand_recipe", "recipe": "mountain_tunnel_blast_gate", "origin_hu": [0, 0, 0], "yaw_deg": 0, "recess_depth_hu": 192}),
)

BATCH_OP_SPECS_BY_NAME: Mapping[str, BatchOpSpec] = {
    name: spec for spec in BATCH_OP_SPECS for name in (spec.op, *spec.aliases)
}
BUILD_RECIPE_SPECS_BY_NAME: Mapping[str, BuildRecipeSpec] = {r.recipe: r for r in BUILD_RECIPE_SPECS}


def all_documented_batch_op_names() -> frozenset[str]:
    """Return every canonical op name and alias documented in the single batch catalog."""
    return frozenset(BATCH_OP_SPECS_BY_NAME.keys())


def _split_terms(query: str) -> tuple[str, ...]:
    q = str(query or "").strip().lower()
    return tuple(dict.fromkeys(tok.strip() for tok in q.split(",") if tok.strip())) if q else ()


def _matches_terms(terms: tuple[str, ...], blob: str) -> bool:
    if not terms:
        return True
    low = blob.lower()
    return any(all(part in low for part in term.split()) for term in terms)


def _json_bytes(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def serialize_batch_ops_catalog(
    *,
    query: str = "",
    detail: str = "auto",
    limit: int | None = None,
    budget_bytes: int = BATCH_OPS_CATALOG_BUDGET_BYTES,
) -> dict[str, Any]:
    """Serialize ``mapire://catalog/batch_ops`` in ``< 1 ms`` and strictly ``< 6,144`` bytes (compact default)."""
    t0 = time.perf_counter()
    q = str(query or "").strip().lower()
    terms = _split_terms(q)

    matched_ops = [
        s for s in BATCH_OP_SPECS
        if _matches_terms(terms, f"{s.op} {' '.join(s.aliases)} {s.category} {s.summary} {' '.join(s.required)} {' '.join(s.optional)}")
    ]
    matched_recipes = [
        r for r in BUILD_RECIPE_SPECS
        if _matches_terms(terms, f"{r.recipe} expand_recipe recipe {r.summary} {' '.join(r.required)} {' '.join(r.optional)}")
    ]
    total_ops, total_recipes = len(matched_ops), len(matched_recipes)
    if limit is not None:
        lim = max(1, int(limit))
        matched_ops, matched_recipes = matched_ops[:lim], matched_recipes[:lim]

    eff_detail = detail if detail in ("compact", "full") else (
        "full" if (terms and (len(matched_ops) + len(matched_recipes)) <= _AUTO_FULL_MAX_HITS) else "compact"
    )
    if eff_detail == "full":
        op_rows = [s.to_full_dict() for s in matched_ops]
        rec_rows = [r.to_full_dict() for r in matched_recipes]
        return {
            "uri": "mapire://catalog/batch_ops",
            "query": q,
            "detail": "full",
            "batch_flags": {
                "dry_run": "bool (transactional simulate + rollback, 0 scene mutation)",
                "run_guardians": "bool|dict",
                "rollback_on_new_leaks_or_splitters": "bool",
                "clearance_probes": "[{origin_hu, yaw_deg, vehicle}]",
                "simulate_io_scenario": "stimuli list|dict",
                "save_checkpoint": "bool|label",
            },
            "uv_modes": ["world_wrap", "fit_1d_bottom", "fit_1d_top", "fit_1d_full"],
            "symmetry_modes": ["none", "point_180", "mirror_x", "mirror_y"],
            "total_ops": total_ops,
            "total_recipes": total_recipes,
            "count": len(op_rows) + len(rec_rows),
            "truncated": False,
            "ops": op_rows,
            "build_recipes": rec_rows,
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    out: dict[str, Any] = {
        "uri": "mapire://catalog/batch_ops",
        "query": q,
        "detail": "compact",
        "hint": "?q=<op_or_recipe> for full schema",
        "batch_flags": ["dry_run", "run_guardians", "rollback_on_new_leaks_or_splitters", "clearance_probes", "simulate_io_scenario", "save_checkpoint"],
        "uv_modes": ["world_wrap", "fit_1d_bottom", "fit_1d_top", "fit_1d_full"],
        "symmetry_modes": ["none", "point_180", "mirror_x", "mirror_y"],
        "total_ops": total_ops,
        "total_recipes": total_recipes,
        "truncated": False,
        "ops": [s.to_compact_dict(include_ex=True) for s in matched_ops],
        "build_recipes": [r.to_compact_dict(include_ex=True) for r in matched_recipes],
        "query_ms": 0.0,
    }
    if _json_bytes(out) > budget_bytes:
        # Preserve minimal 1-line example per op & recipe by omitting redundant 'op'/'recipe' keys inside ex
        def _slim_op(s: BatchOpSpec) -> dict[str, Any]:
            row = s.to_compact_dict(include_ex=False)
            ex = {k: v for k, v in s.example.items() if k != "op"}
            if ex:
                row["ex"] = ex
            return row

        def _slim_rec(r: BuildRecipeSpec) -> dict[str, Any]:
            row = r.to_compact_dict(include_ex=False)
            ex = {k: v for k, v in r.example.items() if k not in ("op", "recipe")}
            if ex:
                row["ex"] = ex
            return row

        out["ops"] = [_slim_op(s) for s in matched_ops]
        out["build_recipes"] = [_slim_rec(r) for r in matched_recipes]
    if _json_bytes(out) > budget_bytes:
        # Preserve minimal 1-line example for every op with required args; drop redundant ex on zero-required ops first.
        def _slim_op_req(s: BatchOpSpec) -> dict[str, Any]:
            row = s.to_compact_dict(include_ex=False)
            if s.required:
                ex = {k: v for k, v in s.example.items() if k != "op"}
                if ex:
                    row["ex"] = ex
            return row

        out["ops"] = [_slim_op_req(s) for s in matched_ops]
    if _json_bytes(out) > budget_bytes:
        # Keep required-key-only examples on every required op & build recipe before ever dropping ex.
        def _min_op_req(s: BatchOpSpec) -> dict[str, Any]:
            row = s.to_compact_dict(include_ex=False)
            if s.required:
                ex = {k: v for k, v in s.example.items() if k in s.required}
                if not ex:
                    ex = {k: v for k, v in s.example.items() if k != "op"}
                if ex:
                    row["ex"] = ex
            return row

        def _min_rec(r: BuildRecipeSpec) -> dict[str, Any]:
            row = r.to_compact_dict(include_ex=False)
            ex = {k: v for k, v in r.example.items() if k in r.required or k == "center_hu"}
            if not ex:
                ex = {k: v for k, v in r.example.items() if k not in ("op", "recipe")}
            if ex:
                row["ex"] = ex
            return row

        out["ops"] = [_min_op_req(s) for s in matched_ops]
        out["build_recipes"] = [_min_rec(r) for r in matched_recipes]
    if _json_bytes(out) > budget_bytes:
        out["ops"] = [s.to_compact_dict(include_ex=False) for s in matched_ops]
    if _json_bytes(out) > budget_bytes:
        out["build_recipes"] = [r.to_compact_dict(include_ex=False) for r in matched_recipes]
        while out["ops"] and _json_bytes(out) > budget_bytes:
            out["ops"].pop()
            out["truncated"] = True
    out["count"] = len(out["ops"]) + len(out["build_recipes"])
    out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


__all__ = [
    "BATCH_OPS_CATALOG_BUDGET_BYTES",
    "BATCH_OP_SPECS",
    "BATCH_OP_SPECS_BY_NAME",
    "BUILD_RECIPE_SPECS",
    "BUILD_RECIPE_SPECS_BY_NAME",
    "BatchOpSpec",
    "BuildRecipeSpec",
    "all_documented_batch_op_names",
    "serialize_batch_ops_catalog",
]
