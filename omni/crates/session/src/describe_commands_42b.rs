use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.2b commands (error recovery hints).
pub(crate) fn expected_command_shape_42b(cmd: &str) -> Option<&'static str> {
    match cmd {
        "set_connections" => Some(
            r#"{"cmd":"set_connections","target":"relay1","connections":[{"output":"OnTrigger","target":"door1","input":"Open","parameter":"","delay":0,"refire_count":-1}]}"#,
        ),
        "visgroup_op" => {
            Some(r#"{"cmd":"visgroup_op","op":"create","name":"Gameplay","color":[64,192,128]}"#)
        }
        "set_cordon" => {
            Some(r#"{"cmd":"set_cordon","active":true,"min":[-512,-512,-64],"max":[512,512,512]}"#)
        }
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.2b commands.
pub(crate) fn describe_command_42b(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "set_connections" => Some((
            "Replace an entity's outgoing Source I/O connection list atomically in one undo step.",
            vec![
                field("target", "string", true, "Entity ID or name"),
                field(
                    "connections",
                    "array<IoConnection>",
                    true,
                    "Replacement list of {output, target, input, parameter?, delay?, refire_count?}",
                ),
            ],
            json!({
                "cmd": "set_connections",
                "target": "relay1",
                "connections": [
                    {
                        "output": "OnTrigger",
                        "target": "door1",
                        "input": "Open",
                        "parameter": "",
                        "delay": 0.0,
                        "refire_count": -1
                    }
                ]
            }),
        )),
        "visgroup_op" => Some((
            "Create, rename, delete, assign, or remove Hammer visgroups in one undo step.",
            vec![
                field(
                    "op",
                    "string",
                    true,
                    "One of create, rename, delete, assign, remove",
                ),
                field(
                    "id",
                    "u32",
                    false,
                    "Visgroup id (rename/delete/assign/remove)",
                ),
                field("name", "string", false, "Visgroup name (create/rename)"),
                field("color", "[u8;3]", false, "Optional RGB color (create)"),
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Target block/entity IDs or names (assign/remove)",
                ),
            ],
            json!({
                "cmd": "visgroup_op",
                "op": "create",
                "name": "Gameplay",
                "color": [64, 192, 128]
            }),
        )),
        "set_cordon" => Some((
            "Update the canonical Hammer cordon bounding box and active flag in one undo step.",
            vec![
                field("active", "bool", true, "Enable or disable the cordon box"),
                field("min", "[f64;3]", false, "Cordon min corner [x,y,z]"),
                field("max", "[f64;3]", false, "Cordon max corner [x,y,z]"),
            ],
            json!({
                "cmd": "set_cordon",
                "active": true,
                "min": [-512, -512, -64],
                "max": [512, 512, 512]
            }),
        )),
        _ => None,
    }
}
