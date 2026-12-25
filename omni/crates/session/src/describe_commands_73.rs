use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Phase 7 Paket 7.3 Smart Rebase & BSP-Rescue commands.
pub(crate) fn expected_command_shape_73(cmd: &str) -> Option<&'static str> {
    match cmd {
        "rebase_map" => Some(r#"{"cmd":"rebase_map","delta_hu":[1024,-512,0]}"#),
        "apply_bsp_rescue" => Some(
            r#"{"cmd":"apply_bsp_rescue","options":{"downsample_power4":true,"fix_banned_props":true,"fix_rockcliff_skin0":true,"prune_micro_brushes":true,"fix_fog_farz":true,"sync_sky_camera_fog":true,"unstick_spawns":true}}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Phase 7 Paket 7.3 Smart Rebase & BSP-Rescue commands.
pub(crate) fn describe_command_73(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "rebase_map" => Some((
            "Shift all solids, displacements, entities, overlays, cordons, VMF cameras, and session bookmarks by delta_hu in one atomic undo step.",
            vec![field(
                "delta_hu",
                "[f64;3]",
                true,
                "Finite non-zero shift [dx,dy,dz] in HU",
            )],
            json!({
                "cmd": "rebase_map",
                "delta_hu": [1024.0, -512.0, 0.0]
            }),
        )),
        "apply_bsp_rescue" => Some((
            "Repair Power-4 displacements, banned props, rockcliff skin 0, micro-brushes, fog farz, sky_camera fog, and stuck spawns in one undo step.",
            vec![
                field(
                    "options",
                    "BspRescueOptions",
                    false,
                    "Per-repair toggles (all default true)",
                ),
                field(
                    "phy_hulls",
                    "map<string,PhyModelHulls>",
                    false,
                    "Optional preloaded .phy hulls (defaults empty)",
                ),
            ],
            json!({
                "cmd": "apply_bsp_rescue",
                "options": {
                    "downsample_power4": true,
                    "fix_banned_props": true,
                    "fix_rockcliff_skin0": true,
                    "prune_micro_brushes": true,
                    "fix_fog_farz": true,
                    "sync_sky_camera_fog": true,
                    "unstick_spawns": true
                }
            }),
        )),
        _ => None,
    }
}
