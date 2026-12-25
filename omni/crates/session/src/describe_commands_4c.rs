use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.1c commands (error recovery hints).
pub(crate) fn expected_command_shape_4c(cmd: &str) -> Option<&'static str> {
    match cmd {
        "face_edit" => Some(
            r#"{"cmd":"face_edit","targets":[{"target":"b1","face":"top"}],"align":"face","justify":"fit","lightmap_scale":16}"#,
        ),
        "wrap_face_uv" => Some(
            r#"{"cmd":"wrap_face_uv","source":{"target":"b1","face":"north"},"target":{"target":"b1","face":"east"},"planar":false}"#,
        ),
        "surface_op" => Some(r#"{"cmd":"surface_op","op":"optimize_lightmaps64p"}"#),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.1c commands.
pub(crate) fn describe_command_4c(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "face_edit" => Some((
            "Face-Edit-Sheet (Shift+A) edit across one or more face selections: material, UV align/rotate/scale/offset, justify, hotspot trim mapping, lightmap_scale, and smoothing_groups.",
            vec![
                field(
                    "targets",
                    "array<FaceRef>",
                    true,
                    "List of {\"target\":\"...\",\"face\":index|cardinal?} selections",
                ),
                field("material", "string", false, "Optional new material path"),
                field("u_scale", "f64", false, "Non-zero U scale"),
                field("v_scale", "f64", false, "Non-zero V scale"),
                field("u_offset", "f64", false, "U shift in texels"),
                field("v_offset", "f64", false, "V shift in texels"),
                field("rotation", "f64", false, "UV rotation in degrees"),
                field(
                    "align",
                    "world|face",
                    false,
                    "Re-align UV axes to world or face basis",
                ),
                field(
                    "justify",
                    "left|right|top|bottom|center|fit",
                    false,
                    "Justify UVs across selected face bounds",
                ),
                field(
                    "treat_as_one",
                    "bool",
                    false,
                    "Share combined bounds when justifying (default false)",
                ),
                field(
                    "lightmap_scale",
                    "u32",
                    false,
                    "Lightmap units per luxel (>= 1)",
                ),
                field(
                    "smoothing_groups",
                    "u32",
                    false,
                    "32-bit Hammer smoothing group bitmask",
                ),
                field(
                    "hotspot",
                    "bool",
                    false,
                    "Map faces onto default trim hotspot atlas regions (default false)",
                ),
                field(
                    "tex_size",
                    "[u32;2]",
                    false,
                    "Texture dimensions [w,h] for justify/hotspot (default [256,256])",
                ),
            ],
            json!({
                "cmd": "face_edit",
                "targets": [{"target": "b1", "face": "top"}],
                "align": "face",
                "justify": "fit",
                "u_scale": 0.25,
                "v_scale": 0.25,
                "lightmap_scale": 16,
                "smoothing_groups": 1,
                "tex_size": [256, 256]
            }),
        )),
        "wrap_face_uv" => Some((
            "Copy material and wrap UV coordinates seamlessly across a shared edge or corner (Alt+RMB) from source onto target face(s).",
            vec![
                field(
                    "source",
                    "FaceRef",
                    true,
                    "Reference face {\"target\":\"...\",\"face\":index|cardinal?}",
                ),
                field(
                    "target",
                    "FaceRef",
                    true,
                    "Destination face selection {\"target\":\"...\",\"face\":index|cardinal?}",
                ),
                field(
                    "planar",
                    "bool",
                    false,
                    "Project planarly instead of unfolding around the shared edge (default false)",
                ),
            ],
            json!({
                "cmd": "wrap_face_uv",
                "source": {"target": "b1", "face": "north"},
                "target": {"target": "b1", "face": "east"},
                "planar": false
            }),
        )),
        "surface_op" => Some((
            "Run a surface maintenance op: auto_smooth, optimize_lightmaps64p, optimize_lightmaps_preset (performance_64p|aaa_balanced|crisp_hero), nodraw_hidden_faces, or replace_material.",
            vec![
                field(
                    "op",
                    "auto_smooth|optimize_lightmaps64p|optimize_lightmaps_preset|nodraw_hidden_faces|replace_material",
                    true,
                    "Flattened surface operation variant",
                ),
                field(
                    "preset",
                    "keep_manual|performance_64p|aaa_balanced|crisp_hero",
                    false,
                    "Adaptive lightmap tier preset (optimize_lightmaps_preset; keeps brushes <= 126 & disps <= 124 luxels)",
                ),
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Optional target IDs/names (empty = all blocks; nodraw defaults to worldspawn)",
                ),
                field(
                    "max_angle_deg",
                    "f64",
                    false,
                    "Smooth crease angle threshold in degrees (auto_smooth, default 45)",
                ),
                field(
                    "find",
                    "string",
                    false,
                    "Material substring or exact path to match (replace_material)",
                ),
                field(
                    "replace",
                    "string",
                    false,
                    "Replacement material path (replace_material)",
                ),
                field(
                    "exact",
                    "bool",
                    false,
                    "Case-insensitive exact match instead of substring (replace_material, default false)",
                ),
            ],
            json!({"cmd":"surface_op","op":"optimize_lightmaps64p"}),
        )),
        _ => None,
    }
}
