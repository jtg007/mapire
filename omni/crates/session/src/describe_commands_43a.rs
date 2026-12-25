use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.3a commands (error recovery hints).
pub(crate) fn expected_command_shape_43a(cmd: &str) -> Option<&'static str> {
    match cmd {
        "paste_special" => Some(
            r#"{"cmd":"paste_special","targets":["b1"],"mode":"linear","count":3,"offset":[128,0,0],"auto_number_names":true}"#,
        ),
        "stamp_subtree" => Some(
            r#"{"cmd":"stamp_subtree","blocks":[],"entities":[],"origin":[0,0,0],"angles_deg":[0,90,0],"auto_number_names":true}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.3a commands.
pub(crate) fn describe_command_43a(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "paste_special" => Some((
            "Duplicate target blocks/entities along a linear, radial, grid, or Catmull-Rom spline array with automatic targetname/IO renumbering in one undo step.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "Block/entity IDs or names to clone",
                ),
                field(
                    "mode",
                    "string",
                    true,
                    "Array layout: linear, radial, grid, or spline",
                ),
                field("count", "u32", false, "Copy count (linear, radial, spline)"),
                field("offset", "[f64;3]", false, "Per-step translation (linear)"),
                field(
                    "rotation_step_deg",
                    "[f64;3]",
                    false,
                    "Optional per-step Euler rotation [pitch,yaw,roll] (linear)",
                ),
                field(
                    "pivot",
                    "[f64;3]",
                    false,
                    "Center pivot point [x,y,z] (radial)",
                ),
                field(
                    "total_angle_deg",
                    "f64",
                    false,
                    "Total sweep angle in degrees (radial)",
                ),
                field(
                    "rotate_items",
                    "bool",
                    false,
                    "Rotate copies around pivot (radial, default true)",
                ),
                field(
                    "height_step_hu",
                    "f64",
                    false,
                    "Per-copy Z step in HU (radial, default 0)",
                ),
                field("counts", "[u32;3]", false, "Grid counts [nx,ny,nz] (grid)"),
                field(
                    "spacing",
                    "[f64;3]",
                    false,
                    "Grid spacing [dx,dy,dz] (grid)",
                ),
                field(
                    "control_points",
                    "array<[f64;3]>",
                    false,
                    "2+ Catmull-Rom control points (spline)",
                ),
                field(
                    "align_tangent",
                    "bool",
                    false,
                    "Align copy yaw to spline tangent (spline, default true)",
                ),
                field(
                    "auto_number_names",
                    "bool",
                    false,
                    "Renumber targetnames and internal I/O uniquely (default true)",
                ),
            ],
            json!({
                "cmd": "paste_special",
                "targets": ["b1"],
                "mode": "radial",
                "count": 4,
                "pivot": [0, 0, 0],
                "total_angle_deg": 360.0,
                "rotate_items": true,
                "height_step_hu": 0.0,
                "auto_number_names": true
            }),
        )),
        "stamp_subtree" => Some((
            "Transform and stamp an external block/entity subtree with optional instance fixup or targetname auto-numbering in one undo step.",
            vec![
                field("blocks", "array<Block>", true, "World blocks to stamp"),
                field("entities", "array<Entity>", true, "Entities to stamp"),
                field("origin", "[f64;3]", true, "World origin [x,y,z]"),
                field(
                    "angles_deg",
                    "[f64;3]",
                    false,
                    "Source Euler angles [pitch,yaw,roll] (default [0,0,0])",
                ),
                field(
                    "auto_number_names",
                    "bool",
                    false,
                    "Avoid duplicate targetnames (default true)",
                ),
                field(
                    "fixup_prefix",
                    "string",
                    false,
                    "Optional func_instance fixup prefix/suffix",
                ),
                field(
                    "fixup_style",
                    "string",
                    false,
                    "One of prefix, suffix, none (default prefix)",
                ),
            ],
            json!({
                "cmd": "stamp_subtree",
                "blocks": [],
                "entities": [
                    {
                        "id": "e-1",
                        "classname": "logic_relay",
                        "properties": { "targetname": "r1" },
                        "blocks": []
                    }
                ],
                "origin": [128, 0, 0],
                "angles_deg": [0, 90, 0],
                "auto_number_names": true
            }),
        )),
        _ => None,
    }
}
