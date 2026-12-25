use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.1a commands (error recovery hints).
pub(crate) fn expected_command_shape_4a(cmd: &str) -> Option<&'static str> {
    match cmd {
        "tie_to_entity" => {
            Some(r#"{"cmd":"tie_to_entity","targets":["b-xxxxx"],"classname":"func_detail"}"#)
        }
        "move_to_world" => Some(r#"{"cmd":"move_to_world","targets":["e-xxxxx"]}"#),
        "hollow" => Some(r#"{"cmd":"hollow","target":"b-xxxxx","wall_thickness":16}"#),
        "stamp_opening" => Some(
            r#"{"cmd":"stamp_opening","targets":["wall1"],"cutter_box":[[0,-16,0],[64,16,96]]}"#,
        ),
        "convex_merge" => {
            Some(r#"{"cmd":"convex_merge","targets":["b1","b2"],"new_name":"merged1"}"#)
        }
        "snap_vertices" => Some(r#"{"cmd":"snap_vertices","target":"b-xxxxx","grid_hu":16}"#),
        "align" => Some(r#"{"cmd":"align","targets":["b1","b2"],"axis":"x","mode":"min"}"#),
        "distribute" => {
            Some(r#"{"cmd":"distribute","targets":["b1","b2","b3"],"axis":"x","equal_gaps":true}"#)
        }
        "center_origins" => Some(r#"{"cmd":"center_origins","targets":["door1"]}"#),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.1a commands.
pub(crate) fn describe_command_4a(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "tie_to_entity" => Some((
            "Move world blocks, groups, or existing brush entities into a new or existing brush entity losslessly (rejects displacements).",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "World block IDs, names, groups, or brush entities",
                ),
                field(
                    "classname",
                    "string",
                    true,
                    "Brush entity class (e.g. func_detail, func_door, trigger_multiple)",
                ),
                field("name", "string", false, "Optional unique entity name"),
                field(
                    "properties",
                    "map<string,string>",
                    false,
                    "Optional keyvalues overriding preset defaults",
                ),
                field(
                    "target_entity",
                    "string",
                    false,
                    "Existing brush entity ID/name to merge into",
                ),
            ],
            json!({"cmd":"tie_to_entity","targets":["b1","b2"],"classname":"func_detail"}),
        )),
        "move_to_world" => Some((
            "Move brush-entity blocks (or specific child block IDs) back into worldspawn losslessly.",
            vec![field(
                "targets",
                "array<string>",
                true,
                "Brush entity IDs, names, or child block IDs",
            )],
            json!({"cmd":"move_to_world","targets":["detail1"]}),
        )),
        "hollow" => Some((
            "Replace a convex block (world or brush-entity child) with watertight >= 1 HU walls (+thickness inward, -thickness outward).",
            vec![
                field(
                    "target",
                    "string",
                    true,
                    "Block ID or name (world or child block)",
                ),
                field(
                    "wall_thickness",
                    "f64",
                    true,
                    "Wall thickness in HU (|thickness| >= 1; positive inward, negative outward)",
                ),
            ],
            json!({"cmd":"hollow","target":"shell1","wall_thickness":16}),
        )),
        "stamp_opening" => Some((
            "Punch a convex cutter opening through one or more blocks via Safe-CSG (skips non-overlapping targets; rejects < 1 HU slivers).",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "Target block IDs, names, groups, or brush entities",
                ),
                field(
                    "cutter_id",
                    "string",
                    false,
                    "Existing world block, single-block entity, or child block cutter",
                ),
                field(
                    "cutter_box",
                    "[[f64;3];2]",
                    false,
                    "Axis-aligned cutter bounds [min, max] in HU",
                ),
                field(
                    "delete_cutter",
                    "bool",
                    false,
                    "Delete cutter_id after stamping (default false)",
                ),
                field(
                    "cap_material",
                    "string",
                    false,
                    "Material assigned to newly cut opening faces",
                ),
            ],
            json!({"cmd":"stamp_opening","targets":["wall1"],"cutter_box":[[64,-32,0],[128,32,96]]}),
        )),
        "convex_merge" => Some((
            "Merge 2+ convex blocks (world blocks or same brush entity) into one solid only when their union is strictly convex.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "2+ block IDs or names with identical owner",
                ),
                field(
                    "new_name",
                    "string",
                    false,
                    "Optional unique name for the merged block",
                ),
            ],
            json!({"cmd":"convex_merge","targets":["b1","b2"],"new_name":"wall_merged"}),
        )),
        "snap_vertices" => Some((
            "Snap reconstructed block vertices to a grid step and/or weld vertices together safely.",
            vec![
                field(
                    "target",
                    "string",
                    true,
                    "Block ID, name, group, or brush entity",
                ),
                field(
                    "grid_hu",
                    "f64",
                    false,
                    "Grid step in HU to snap vertices onto (e.g. 16)",
                ),
                field(
                    "weld_tolerance",
                    "f64",
                    false,
                    "Optional max distance for welding nearby vertices",
                ),
                field(
                    "weld_to",
                    "PositionSpec",
                    false,
                    "Optional target point to weld selected vertices into",
                ),
                field(
                    "vertices",
                    "array<[f64;3]>",
                    false,
                    "Optional subset of vertex positions (empty = all)",
                ),
            ],
            json!({"cmd":"snap_vertices","target":"b1","grid_hu":16}),
        )),
        "align" => Some((
            "Align 2+ targets (or 1+ with reference) along X, Y, or Z to min, center, or max.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "Block, entity, or group identifiers",
                ),
                field("axis", "x|y|z", true, "Coordinate axis to align along"),
                field(
                    "mode",
                    "min|center|max",
                    true,
                    "Bounding-box edge or center to match",
                ),
                field(
                    "reference",
                    "string",
                    false,
                    "Optional stationary reference target ID or name",
                ),
            ],
            json!({"cmd":"align","targets":["b1","b2"],"axis":"x","mode":"min"}),
        )),
        "distribute" => Some((
            "Distribute 3+ targets evenly along X, Y, or Z while keeping both endpoints fixed.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "3+ block, entity, or group identifiers",
                ),
                field("axis", "x|y|z", true, "Coordinate axis to distribute along"),
                field(
                    "equal_gaps",
                    "bool",
                    false,
                    "true = equal clear gaps; false = equal center spacing",
                ),
            ],
            json!({"cmd":"distribute","targets":["b1","b2","b3"],"axis":"x","equal_gaps":true}),
        )),
        "center_origins" => Some((
            "Set \"origin\" on every targeted brush entity to its combined block AABB center.",
            vec![field(
                "targets",
                "array<string>",
                true,
                "Brush entity IDs or names",
            )],
            json!({"cmd":"center_origins","targets":["door1"]}),
        )),
        _ => None,
    }
}
