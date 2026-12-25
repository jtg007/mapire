use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Phase 8 Paket 8.1 commands.
pub(crate) fn expected_command_shape_81(cmd: &str) -> Option<&'static str> {
    match cmd {
        "chalk" => Some(
            r#"{"cmd":"chalk","op":"add","author":"agent","kind":"pin|box|arrow","pos":[0,0,64],"end_pos":[128,128,128],"label":"Check gap"}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Phase 8 Paket 8.1 commands.
pub(crate) fn describe_command_81(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "chalk" => Some((
            "Add, remove, or clear local 3D-Chalk (M) annotations stored in .local/chalk.json (never affects map hash or VMF export).",
            vec![
                field("op", "string", true, "add | remove | clear"),
                field("author", "string", false, "human | agent (default agent)"),
                field(
                    "kind",
                    "string",
                    false,
                    "pin | box | arrow (default pin; box/arrow require end_pos)",
                ),
                field("pos", "[f64;3]", false, "Anchor position [x,y,z] for add"),
                field(
                    "end_pos",
                    "[f64;3]",
                    false,
                    "Target corner/tip [x,y,z] for box/arrow",
                ),
                field("label", "string", false, "Short annotation label"),
                field("color", "[f32;4]", false, "Optional RGBA in [0..1]"),
                field("id", "string", false, "Marker ID for op=remove"),
            ],
            json!({
                "cmd": "chalk",
                "op": "add",
                "author": "agent",
                "kind": "box",
                "pos": [0.0, 0.0, 0.0],
                "end_pos": [128.0, 128.0, 128.0],
                "label": "Wall gap"
            }),
        )),
        _ => None,
    }
}
