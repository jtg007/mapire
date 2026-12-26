//! `describe(kind:"command", name:"optimize_map")` schema documentation and shape hint.

use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

pub(crate) fn expected_command_shape_opt(cmd: &str) -> Option<&'static str> {
    match cmd {
        "optimize_map" => Some(r#"{"cmd":"optimize_map","op":"full_recommended"}"#),
        _ => None,
    }
}

pub(crate) fn describe_command_opt(cmd: &str) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match cmd {
        "optimize_map" => Some((
            "Run atomic Source/Empires map optimization (1 undo): VIS cores/sky hint/sector visclusters/choke curtains (auto or manual), func_occluder, func_areaportalwindow, raycast prop fades, unseen face nodraw, rare material consolidation, water trim, adaptive Power-2 disp LOD, and prop solid=0 physics diet.",
            vec![
                field(
                    "op",
                    "string",
                    true,
                    "full_recommended | apply_vis_pass | manual_hill_core_polygon | snap_hill_cores_below_terrain | place_vertical_hint_curtain | clear_vis_helpers | embed_occluder | fix_occluder_edges | convert_to_areaportal_window | tighten_prop_fades_raycast | strip_unseen_faces_nodraw | consolidate_rare_materials | trim_buried_water | adaptive_displacement_lod | prop_physics_diet",
                ),
                field(
                    "config / vis",
                    "VisPassConfig",
                    false,
                    "mode (auto|manual_only|hybrid), plane_z_override, cover_hu, include_mountain_cores, include_sky_hint_plane, include_sector_visclusters, viscluster_sector_hu, include_auto_choke_hints",
                ),
                field(
                    "points_xy / start_xy / end_xy",
                    "[[f64;2]]",
                    false,
                    "Polygon vertices for manual_hill_core_polygon or endpoints for place_vertical_hint_curtain",
                ),
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Target block/entity IDs for snap_hill_cores_below_terrain, embed_occluder, or convert_to_areaportal_window",
                ),
                field(
                    "shore_margin_hu / flatness_tol_hu / max_uses",
                    "number",
                    false,
                    "Optional thresholds for trim_buried_water, adaptive_displacement_lod, or consolidate_rare_materials",
                ),
            ],
            json!({
                "cmd": "optimize_map",
                "op": "apply_vis_pass",
                "config": {
                    "mode": "hybrid",
                    "include_sector_visclusters": true,
                    "include_auto_choke_hints": true
                }
            }),
        )),
        _ => None,
    }
}
