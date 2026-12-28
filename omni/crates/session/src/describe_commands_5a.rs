use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 5.1a displacement commands (error recovery hints).
pub(crate) fn expected_command_shape_5a(cmd: &str) -> Option<&'static str> {
    match cmd {
        "create_displacement" => {
            Some(r#"{"cmd":"create_displacement","targets":["b-xxxxx"],"power":3}"#)
        }
        "shape_terrain" => Some(
            r#"{"cmd":"shape_terrain","columns":3,"heights":[0,0,0, 0,300,0, 0,0,0],"min":[-2048,-2048],"max":[2048,2048],"add":true}"#,
        ),
        "sculpt_displacement" => Some(
            r#"{"cmd":"sculpt_displacement","stroke":{"brush":"Raise","samples":[[128,128,0]],"radius_hu":256,"strength_hu":32,"falloff":0.6,"target_z":null},"auto_stitch":true,"reground_entities":true}"#,
        ),
        "subdivide_displacement" => Some(
            r#"{"cmd":"subdivide_displacement","targets":[],"upgrade_power_2_to_3":true,"auto_stitch":true,"reground_entities":true}"#,
        ),
        "stitch_displacements" => Some(r#"{"cmd":"stitch_displacements","targets":[]}"#),
        "create_cave_shell" => Some(
            r#"{"cmd":"create_cave_shell","name":"cave1","origin":[0,0,160],"size":[512,512,320],"wall_thickness":32,"open_south":true}"#,
        ),
        "seal_displacement_backsides" => Some(
            r#"{"cmd":"seal_displacement_backsides","targets":[],"thickness_hu":32,"margin_hu":16}"#,
        ),
        "downgrade_displacement_power" => {
            Some(r#"{"cmd":"downgrade_displacement_power","targets":[]}"#)
        }
        "stitch_terrain_to_structures" => Some(
            r#"{"cmd":"stitch_terrain_to_structures","structure_ids":[],"collar_width_hu":128,"add_foundations":true,"blend_collar_alpha":true,"foundation_material":null}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 5.1a displacement commands.
pub(crate) fn describe_command_5a(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "create_displacement" => Some((
            "Convert worldspawn block face(s) into flat typed displacements (Power 2 or 3) and nodraw non-displacement faces.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    true,
                    "Worldspawn block IDs or names",
                ),
                field(
                    "face_indices",
                    "array<usize>",
                    false,
                    "0-based face indices (empty = top +Z face)",
                ),
                field(
                    "power",
                    "u8",
                    false,
                    "Displacement power 2 or 3 (default 3)",
                ),
            ],
            json!({
                "cmd": "create_displacement",
                "targets": ["ground"],
                "face_indices": [],
                "power": 3
            }),
        )),
        "shape_terrain" => Some((
            "Bring existing terrain to a grid of heights in one step, smooth between the points. For the whole ground from a picture use the file tool (export_heightmap, import_heightmap).",
            vec![
                field("columns", "int", true, "Values per row"),
                field(
                    "heights",
                    "[f64]",
                    false,
                    "Row by row like a map: north first, west to east; HU",
                ),
                field(
                    "paint",
                    "[f64]",
                    false,
                    "Same layout, 0..255: share of the second texture layer",
                ),
                field(
                    "min",
                    "[x,y]",
                    false,
                    "South-west corner (default whole terrain)",
                ),
                field("max", "[x,y]", false, "North-east corner"),
                field(
                    "add",
                    "bool",
                    false,
                    "true: heights are added to the ground (default false)",
                ),
                field(
                    "blend_hu",
                    "f64",
                    false,
                    "Transition inside the borders (default 1/8 of the area)",
                ),
            ],
            json!({
                "cmd": "shape_terrain",
                "columns": 3,
                "heights": [0, 0, 0, 0, 300, 0, 0, 0, 0],
                "min": [-2048, -2048],
                "max": [2048, 2048],
                "add": true
            }),
        )),
        "sculpt_displacement" => Some((
            "Replay a sculpt stroke (raise, lower, smooth, flatten, cliff, ramp, paint_alpha, multi_biome, cave_carve; PascalCase in JSON) with optional normal/alpha/biome_slope_deg, stitching, and regrounding.",
            vec![
                field(
                    "stroke",
                    "SculptStrokeSpec",
                    true,
                    "{brush,samples,radius_hu,strength_hu,falloff,target_z?,target_ids?,brush_normal?,target_alpha?,biome_slope_deg?}",
                ),
                field(
                    "auto_stitch",
                    "bool",
                    false,
                    "Stitch seams/alphas (default true)",
                ),
                field(
                    "reground_entities",
                    "bool",
                    false,
                    "Re-ground surface props (default true)",
                ),
            ],
            json!({
                "cmd": "sculpt_displacement",
                "stroke": {
                    "brush": "Raise",
                    "samples": [[128.0, 128.0, 0.0]],
                    "radius_hu": 256.0,
                    "strength_hu": 32.0,
                    "falloff": 0.6,
                    "target_z": null,
                    "target_ids": [],
                    "brush_normal": null,
                    "target_alpha": null,
                    "biome_slope_deg": null
                },
                "auto_stitch": true,
                "reground_entities": true
            }),
        )),
        "subdivide_displacement" => Some((
            "Subdivide displacements (optionally upgrading Power 2 to 3) with cross-tile smoothing, seam stitching, and prop regrounding.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Worldspawn IDs/names (empty = all displacements)",
                ),
                field(
                    "upgrade_power_2_to_3",
                    "bool",
                    false,
                    "Upgrade Power-2 tiles to Power-3 (default true)",
                ),
                field(
                    "auto_stitch",
                    "bool",
                    false,
                    "Stitch adjacent displacement seams (default true)",
                ),
                field(
                    "reground_entities",
                    "bool",
                    false,
                    "Re-ground surface props/entities (default true)",
                ),
            ],
            json!({
                "cmd": "subdivide_displacement",
                "targets": [],
                "upgrade_power_2_to_3": true,
                "auto_stitch": true,
                "reground_entities": true
            }),
        )),
        "stitch_displacements" => Some((
            "Stitch coincident displacement border seams and Power-2/Power-3 T-junctions across target tiles.",
            vec![field(
                "targets",
                "array<string>",
                false,
                "Worldspawn IDs/names (empty = all)",
            )],
            json!({"cmd": "stitch_displacements", "targets": []}),
        )),
        "create_cave_shell" => Some((
            "Build an inward-facing Power-3 3D cave chamber backed by watertight TOOLS/TOOLSNODRAW sealing brushes in one undo step.",
            vec![
                field(
                    "name",
                    "string",
                    false,
                    "Optional block prefix (e.g. cave1)",
                ),
                field(
                    "origin",
                    "PositionSpec",
                    true,
                    "Chamber center [x,y,z] or anchor",
                ),
                field(
                    "size",
                    "[f64;3]",
                    false,
                    "Interior [dx,dy,dz] (default [512,512,320])",
                ),
                field(
                    "wall_thickness",
                    "f64",
                    false,
                    "Shell thickness HU (default 32)",
                ),
                field(
                    "material",
                    "string",
                    false,
                    "Interior displacement material",
                ),
                field(
                    "open_south",
                    "bool",
                    false,
                    "Leave -Y portal open (default true)",
                ),
            ],
            json!({
                "cmd": "create_cave_shell",
                "name": "cave1",
                "origin": [0.0, 0.0, 160.0],
                "size": [512.0, 512.0, 320.0],
                "wall_thickness": 32.0,
                "open_south": true
            }),
        )),
        "seal_displacement_backsides" => Some((
            "Replace backside TOOLS/TOOLSNODRAW sealing brushes behind worldspawn displacements for leak-free caves.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    false,
                    "IDs/names (empty = all worldspawn)",
                ),
                field(
                    "thickness_hu",
                    "f64",
                    false,
                    "Seal thickness HU >= 16 (default 32)",
                ),
                field(
                    "margin_hu",
                    "f64",
                    false,
                    "Overlap margin HU >= 0 (default 16)",
                ),
            ],
            json!({
                "cmd": "seal_displacement_backsides",
                "targets": [],
                "thickness_hu": 32.0,
                "margin_hu": 16.0
            }),
        )),
        "downgrade_displacement_power" => Some((
            "Downgrade Power-4+ worldspawn displacements to Power 3 for qhull safety and stitch affected seams.",
            vec![field(
                "targets",
                "array<string>",
                false,
                "IDs/names (empty = all Power-4+)",
            )],
            json!({"cmd": "downgrade_displacement_power", "targets": []}),
        )),
        "stitch_terrain_to_structures" => Some((
            "Snug terrain displacement heights and collar blend alpha around embedded structures/bunkers and optionally generate 16-HU-snapped foundation plinths.",
            vec![
                field(
                    "structure_ids",
                    "array<string>",
                    false,
                    "Target block/entity IDs or names (empty = auto-detect solid structures)",
                ),
                field(
                    "collar_width_hu",
                    "f64",
                    false,
                    "Blend collar width in HU, 16..=1024 (default 128)",
                ),
                field(
                    "add_foundations",
                    "bool",
                    false,
                    "Generate 16-HU-snapped foundation_* plinths under floating corners (default true)",
                ),
                field(
                    "blend_collar_alpha",
                    "bool",
                    false,
                    "Paint transition blend alpha along the collar perimeter (default true)",
                ),
                field(
                    "foundation_material",
                    "string|null",
                    false,
                    "Optional material override for foundation plinths",
                ),
            ],
            json!({
                "cmd": "stitch_terrain_to_structures",
                "structure_ids": [],
                "collar_width_hu": 128.0,
                "add_foundations": true,
                "blend_collar_alpha": true,
                "foundation_material": null
            }),
        )),
        _ => None,
    }
}
