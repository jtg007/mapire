use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.2a commands (error recovery hints).
pub(crate) fn expected_command_shape_42a(cmd: &str) -> Option<&'static str> {
    match cmd {
        "batch_set" => Some(
            r#"{"cmd":"batch_set","targets":["lamp1","lamp2"],"properties":{"_light":"255 240 200 300"}}"#,
        ),
        "convert_dynamic_lights" => {
            Some(r#"{"cmd":"convert_dynamic_lights","targets":[],"with_glow_sprite":true}"#)
        }
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.2a commands.
pub(crate) fn describe_command_42a(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "batch_set" => Some((
            "Set and/or remove keyvalues across \"world\" and/or multiple entities in one atomic undo step.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "Entity IDs/names and/or \"world\" (worldspawn)",
                ),
                field(
                    "properties",
                    "map<string,string>",
                    false,
                    "Keyvalues to insert/update on every target",
                ),
                field(
                    "remove",
                    "array<string>",
                    false,
                    "Property keys to remove from every target",
                ),
            ],
            json!({
                "cmd": "batch_set",
                "targets": ["lamp1", "lamp2"],
                "properties": {"_light": "255 240 200 300"}
            }),
        )),
        "convert_dynamic_lights" => Some((
            "Convert light_dynamic entities to static light_spot + optional env_sprite glow and rewrite targeting I/O connections in one atomic undo step.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Specific light_dynamic IDs/names, or empty to convert all",
                ),
                field(
                    "with_glow_sprite",
                    "bool",
                    false,
                    "Spawn a companion env_sprite glow per converted light (default true)",
                ),
            ],
            json!({
                "cmd": "convert_dynamic_lights",
                "targets": [],
                "with_glow_sprite": true
            }),
        )),
        _ => None,
    }
}
