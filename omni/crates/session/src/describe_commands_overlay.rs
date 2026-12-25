use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for overlays and decals.
pub(crate) fn expected_command_shape_overlay(cmd: &str) -> Option<&'static str> {
    match cmd {
        "place_overlay" => Some(
            r#"{"cmd":"place_overlay","kind":"overlay|decal","material":"decals/blood1","position":[0,0,0],"normal":[0,0,1],"size":[128,128],"rotation_deg":0}"#,
        ),
        "edit_overlay" => Some(
            r#"{"cmd":"edit_overlay","target":"e-xxxxx","material":null,"size":[256,128],"rotation_deg":90}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for overlays and decals.
pub(crate) fn describe_command_overlay(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "place_overlay" => Some((
            "Stick an image on a brush or terrain surface: info_overlay (free size, bound to the faces under it) or infodecal (texture size, wraps corners).",
            vec![
                field("kind", "string", false, "overlay (default) | decal"),
                field(
                    "material",
                    "string",
                    true,
                    "Decal/overlay material, e.g. decals/blood1",
                ),
                field("position", "PositionSpec", true, "Point on the surface"),
                field(
                    "normal",
                    "[f64;3]",
                    false,
                    "Outward surface normal (default floor [0,0,1])",
                ),
                field(
                    "size",
                    "[f64;2]",
                    false,
                    "Width and height in HU, overlay only",
                ),
                field(
                    "rotation_deg",
                    "f64",
                    false,
                    "Counter-clockwise turn on the surface",
                ),
            ],
            json!({"cmd":"place_overlay","kind":"overlay","material":"decals/blood1","position":[0,0,0],"normal":[0,0,1],"size":[128,128],"rotation_deg":0}),
        )),
        "edit_overlay" => Some((
            "Change image, size or rotation of an overlay (or the image of a decal). Setting the size also attaches it to the faces under it again.",
            vec![
                field("target", "string", true, "info_overlay or infodecal ID"),
                field("material", "string", false, "New material"),
                field("size", "[f64;2]", false, "New width and height in HU"),
                field("rotation_deg", "f64", false, "New rotation"),
            ],
            json!({"cmd":"edit_overlay","target":"e-xxxxx","size":[256,128],"rotation_deg":90}),
        )),
        _ => None,
    }
}
