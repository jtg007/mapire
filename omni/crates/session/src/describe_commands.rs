use serde_json::{Value, json};

use crate::describe::{DescribeField, DescribeResult, field};
use crate::describe_commands_4a::{describe_command_4a, expected_command_shape_4a};
use crate::describe_commands_4b::{describe_command_4b, expected_command_shape_4b};
use crate::describe_commands_4c::{describe_command_4c, expected_command_shape_4c};
use crate::describe_commands_5a::{describe_command_5a, expected_command_shape_5a};
use crate::describe_commands_5b::{describe_command_5b, expected_command_shape_5b};
use crate::describe_commands_42a::{describe_command_42a, expected_command_shape_42a};
use crate::describe_commands_42b::{describe_command_42b, expected_command_shape_42b};
use crate::describe_commands_43a::{describe_command_43a, expected_command_shape_43a};
use crate::describe_commands_63b::{describe_command_63b, expected_command_shape_63b};
use crate::describe_commands_71a::{describe_command_71a, expected_command_shape_71a};
use crate::describe_commands_71b::{describe_command_71b, expected_command_shape_71b};
use crate::describe_commands_73::{describe_command_73, expected_command_shape_73};
use crate::describe_commands_81::{describe_command_81, expected_command_shape_81};
use crate::describe_commands_motion::{describe_command_motion, expected_command_shape_motion};
use crate::describe_commands_opt::{describe_command_opt, expected_command_shape_opt};
use crate::describe_commands_overlay::{describe_command_overlay, expected_command_shape_overlay};
use crate::describe_commands_secret::{describe_command_secret, expected_command_shape_secret};
use crate::error::SessionError;

const COMMAND_TOPICS: &[&str] = &[
    "room",
    "block",
    "object",
    "set",
    "texture",
    "move",
    "rename",
    "delete",
    "rotate",
    "duplicate",
    "extrude_face",
    "clip_block",
    "fit_texture",
    "deform_block",
    "flip",
    "tie_to_entity",
    "move_to_world",
    "hollow",
    "stamp_opening",
    "convex_merge",
    "snap_vertices",
    "align",
    "distribute",
    "center_origins",
    "arch_shape",
    "polygon_block",
    "build_recipe",
    "face_edit",
    "wrap_face_uv",
    "surface_op",
    "batch_set",
    "convert_dynamic_lights",
    "set_connections",
    "visgroup_op",
    "set_cordon",
    "paste_special",
    "stamp_subtree",
    "create_displacement",
    "sculpt_displacement",
    "subdivide_displacement",
    "stitch_displacements",
    "create_cave_shell",
    "seal_displacement_backsides",
    "downgrade_displacement_power",
    "stitch_terrain_to_structures",
    "grade_road_spline",
    "spray_props",
    "apply_batch_prop_fades",
    "dress_base_area",
    "create_water_volume",
    "bind_water_cubemaps",
    "place_empires_template",
    "restrict_buildable_roofs",
    "sync_biome_camo_skin",
    "place_zone",
    "apply_symmetry",
    "swap_selection_be_nf",
    "place_overlay",
    "edit_overlay",
    "build_3d_skybox_ring",
    "apply_atmosphere_finish",
    "place_vis_helpers",
    "resize_map",
    "place_world_fx",
    "place_mprefab",
    "replace_blockout_with_mprefab",
    "hot_reload_mprefab",
    "bake_brushes_to_prop",
    "unbake_prop_to_brushes",
    "apply_scaled_prop_bake",
    "rebase_map",
    "apply_bsp_rescue",
    "optimize_map",
    "setup_skybox_sync",
    "setup_portal_pair",
    "setup_lift",
    "setup_launch_pad",
    "setup_commander_switch",
    "chalk",
    "undo",
    "redo",
    "anchors",
];

/// Returns concise expected JSON shape for a command name (used in error recovery).
pub fn expected_command_shape(cmd: &str) -> Option<&'static str> {
    match cmd {
        "room" => Some(
            r#"{"cmd":"room","name":"room1","origin":[0,0,0],"size":[384,256,160],"wall_thickness":16}"#,
        ),
        "block" => Some(
            r#"{"cmd":"block","name":"b1","origin":[0,0,0],"size":[64,64,64],"material":"DEV/DEV_MEASUREWALL01A"}"#,
        ),
        "object" => Some(
            r#"{"cmd":"object","name":"lamp1","classname":"light","origin":"room1.center","properties":{"_light":"255 255 240 200"}}"#,
        ),
        "set" => {
            Some(r#"{"cmd":"set","target":"lamp1","properties":{"_light":"255 255 255 300"}}"#)
        }
        "texture" => Some(
            r#"{"cmd":"texture","target":"room1.floor","material":"DEV/DEV_MEASUREGENERIC01B","face":"top"}"#,
        ),
        "move" => Some(r#"{"cmd":"move","target":"room1","delta":[64,0,0]}"#),
        "rename" => Some(r#"{"cmd":"rename","target":"b-xxxxx","new_name":"wall_north"}"#),
        "delete" => Some(r#"{"cmd":"delete","target":"lamp1"}"#),
        "rotate" => Some(r#"{"cmd":"rotate","target":"room1","angle_deg":90}"#),
        "duplicate" => {
            Some(r#"{"cmd":"duplicate","target":"b1","offset":[128,0,0],"new_name":"b2"}"#)
        }
        "extrude_face" => Some(r#"{"cmd":"extrude_face","target":"b1","face":"top","delta":32}"#),
        "clip_block" => Some(
            r#"{"cmd":"clip_block","target":"roof","plane_points":[[0,0,160],[0,128,224],[384,0,160]]}"#,
        ),
        "fit_texture" => Some(
            r#"{"cmd":"fit_texture","target":"room1.floor","face":"top","tex_size":[512,512]}"#,
        ),
        "deform_block" => {
            Some(r#"{"cmd":"deform_block","target":"b1","moves":[[[64,64,64],[96,64,64]]]}"#)
        }
        "flip" => Some(r#"{"cmd":"flip","target":"b1","axis":[1,0,0]}"#),
        "undo" => Some(r#"{"cmd":"undo","steps":1}"#),
        "redo" => Some(r#"{"cmd":"redo","steps":1}"#),
        other => expected_command_shape_4a(other)
            .or_else(|| expected_command_shape_4b(other))
            .or_else(|| expected_command_shape_4c(other))
            .or_else(|| expected_command_shape_42a(other))
            .or_else(|| expected_command_shape_42b(other))
            .or_else(|| expected_command_shape_43a(other))
            .or_else(|| expected_command_shape_5a(other))
            .or_else(|| expected_command_shape_5b(other))
            .or_else(|| expected_command_shape_63b(other))
            .or_else(|| expected_command_shape_71a(other))
            .or_else(|| expected_command_shape_71b(other))
            .or_else(|| expected_command_shape_73(other))
            .or_else(|| expected_command_shape_81(other))
            .or_else(|| expected_command_shape_opt(other))
            .or_else(|| expected_command_shape_overlay(other))
            .or_else(|| expected_command_shape_secret(other))
            .or_else(|| expected_command_shape_motion(other)),
    }
}

pub(crate) fn describe_command(name: &str) -> Result<DescribeResult, SessionError> {
    let lower = name.to_ascii_lowercase();
    if lower == "all" {
        return Ok(DescribeResult {
            kind: "command".to_owned(),
            name: "all".to_owned(),
            summary: "Available commands and anchor reference.".to_owned(),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics: COMMAND_TOPICS.iter().map(|s| (*s).to_owned()).collect(),
        });
    }

    let (summary, fields, example): (&str, Vec<DescribeField>, Value) = match lower.as_str() {
        "room" => (
            "Build a sealed 6-block room (<name>.floor/ceiling/north/south/east/west).",
            vec![
                field("name", "string", false, "Prefix for the 6 room blocks"),
                field(
                    "origin",
                    "PositionSpec",
                    true,
                    "Interior min corner [x,y,z] or anchor",
                ),
                field(
                    "size",
                    "[f64;3]",
                    true,
                    "Interior [width_x, depth_y, height_z]",
                ),
                field("wall_thickness", "f64", false, "Default 16 HU"),
                field("wall_material", "string", false, "Material for walls"),
                field("floor_material", "string", false, "Material for floor"),
                field("ceiling_material", "string", false, "Material for ceiling"),
            ],
            json!({"cmd":"room","name":"room1","origin":[0,0,0],"size":[384,256,160]}),
        ),
        "block" => (
            "Create a convex world block from origin+size, min+max, or explicit faces.",
            vec![
                field("name", "string", false, "Optional unique block name"),
                field(
                    "origin",
                    "PositionSpec",
                    false,
                    "Box min corner (with size)",
                ),
                field("size", "[f64;3]", false, "Box extents [dx,dy,dz]"),
                field("min", "PositionSpec", false, "Bounds min corner (with max)"),
                field("max", "PositionSpec", false, "Bounds max corner"),
                field("material", "string", false, "Face material"),
            ],
            json!({"cmd":"block","name":"pillar","origin":"room1.center","size":[32,32,128]}),
        ),
        "object" => (
            "Create a point entity (origin) or brush entity (blocks/block_ids) with optional I/O.",
            vec![
                field(
                    "classname",
                    "string",
                    true,
                    "Source entity classname (e.g. light, func_door)",
                ),
                field("name", "string", false, "Optional unique object name"),
                field(
                    "origin",
                    "PositionSpec",
                    false,
                    "Point entity position [x,y,z] or anchor",
                ),
                field(
                    "properties",
                    "map<string,string>",
                    false,
                    "Keyvalue properties",
                ),
                field(
                    "blocks",
                    "array<BlockSpec>",
                    false,
                    "Inline brush blocks for brush entity",
                ),
                field(
                    "block_ids",
                    "array<string>",
                    false,
                    "Existing world blocks to convert",
                ),
                field(
                    "connections",
                    "array<IoConnection>",
                    false,
                    "Optional outgoing Source I/O connections",
                ),
            ],
            json!({"cmd":"object","name":"lamp1","classname":"light","origin":"room1.center","properties":{"_light":"255 255 240 200"}}),
        ),
        "set" => (
            "Set or remove keyvalues on an entity or \"world\" (worldspawn).",
            vec![
                field("target", "string", true, "Entity ID/name or \"world\""),
                field(
                    "properties",
                    "map<string,string>",
                    false,
                    "Keyvalues to insert/update",
                ),
                field("remove", "array<string>", false, "Property keys to remove"),
            ],
            json!({"cmd":"set","target":"lamp1","properties":{"_light":"255 240 200 300"}}),
        ),
        "texture" => (
            "Assign material and optional UV transform to a block/group or single face.",
            vec![
                field("target", "string", true, "Block ID, name, or room prefix"),
                field("material", "string", true, "Source material path"),
                field(
                    "face",
                    "usize|string",
                    false,
                    "Face index or north/south/east/west/top/bottom",
                ),
                field("u_offset", "f64", false, "Optional U shift"),
                field("v_offset", "f64", false, "Optional V shift"),
                field("u_scale", "f64", false, "Optional U scale"),
                field("v_scale", "f64", false, "Optional V scale"),
                field("rotation", "f64", false, "Optional UV rotation degrees"),
            ],
            json!({"cmd":"texture","target":"room1.floor","material":"DEV/DEV_MEASUREGENERIC01B","face":"top"}),
        ),
        "move" => (
            "Translate a block, entity, or named group by delta or to a PositionSpec.",
            vec![
                field(
                    "target",
                    "string",
                    true,
                    "Block/entity ID, name, or group prefix",
                ),
                field("delta", "[f64;3]", false, "Relative translation [dx,dy,dz]"),
                field("to", "PositionSpec", false, "Target position or anchor"),
                field(
                    "texture_lock",
                    "bool",
                    false,
                    "Preserve UV projection on moved brushes (default false)",
                ),
            ],
            json!({"cmd":"move","target":"lamp1","delta":[0,0,32]}),
        ),
        "rename" => (
            "Set or update the human-readable name of a block or entity.",
            vec![
                field("target", "string", true, "Existing block/entity ID or name"),
                field("new_name", "string", true, "Unique non-empty name"),
            ],
            json!({"cmd":"rename","target":"lamp1","new_name":"main_light"}),
        ),
        "delete" => (
            "Delete a block, entity, or named group. Imported maps may use one number twice: then write block:532 or object:532.",
            vec![field("target", "string", true, "ID, name, or group prefix")],
            json!({"cmd":"delete","target":"lamp1"}),
        ),
        "rotate" => (
            "Rotate a block, entity, or named group around a pivot and axis (default Z).",
            vec![
                field(
                    "target",
                    "string",
                    true,
                    "Block/entity ID, name, or group prefix",
                ),
                field("angle_deg", "f64", true, "Rotation angle in degrees"),
                field(
                    "pivot",
                    "PositionSpec",
                    false,
                    "Pivot point (default target center)",
                ),
                field("axis", "[f64;3]", false, "Rotation axis (default [0,0,1])"),
            ],
            json!({"cmd":"rotate","target":"pillar","angle_deg":90}),
        ),
        "duplicate" => (
            "Duplicate a block, entity, or named group with an optional offset and name.",
            vec![
                field(
                    "target",
                    "string",
                    true,
                    "Block/entity ID, name, or group prefix",
                ),
                field("offset", "[f64;3]", false, "Translation offset [dx,dy,dz]"),
                field(
                    "new_name",
                    "string",
                    false,
                    "Optional new name or group prefix",
                ),
            ],
            json!({"cmd":"duplicate","target":"pillar","offset":[128,0,0],"new_name":"pillar2"}),
        ),
        "extrude_face" => (
            "Push or pull one face of a convex block along its outward normal.",
            vec![
                field("target", "string", true, "Block ID or name"),
                field(
                    "face",
                    "usize|string",
                    true,
                    "Face index or cardinal direction",
                ),
                field("delta", "f64", true, "Distance in HU (+outward / -inward)"),
                field(
                    "texture_lock",
                    "bool",
                    false,
                    "Keep neighboring face UVs anchored (default false)",
                ),
                field(
                    "scale_lock",
                    "bool",
                    false,
                    "Scale neighboring UVs proportionally (default false)",
                ),
            ],
            json!({"cmd":"extrude_face","target":"pillar","face":"top","delta":32}),
        ),
        "clip_block" => (
            "Slice a convex block with an oblique plane defined by 3 points.",
            vec![
                field("target", "string", true, "Block ID or name"),
                field(
                    "plane_points",
                    "[[f64;3];3]",
                    true,
                    "3 non-collinear points on clip plane",
                ),
                field("flip", "bool", false, "Keep opposite side of clip plane"),
                field(
                    "keep_both",
                    "bool",
                    false,
                    "Keep both halves and inherit info_overlay sides (default false)",
                ),
                field(
                    "cap_material",
                    "string",
                    false,
                    "Material for the new cut face",
                ),
            ],
            json!({"cmd":"clip_block","target":"roof","plane_points":[[0,0,160],[0,128,224],[384,0,160]]}),
        ),
        "fit_texture" => (
            "Fit texture UV scale and offset cleanly across a block or single face.",
            vec![
                field("target", "string", true, "Block ID, name, or group prefix"),
                field(
                    "face",
                    "usize|string",
                    false,
                    "Optional single face selector",
                ),
                field(
                    "tex_size",
                    "[u32;2]",
                    false,
                    "Texture pixel size [w,h] (default [256,256])",
                ),
            ],
            json!({"cmd":"fit_texture","target":"room1.floor","face":"top","tex_size":[256,256]}),
        ),
        "deform_block" => (
            "Move one or more brush vertices (from -> to) and rebuild the convex hull safely.",
            vec![
                field("target", "string", true, "Block ID or name"),
                field(
                    "moves",
                    "array<[[f64;3];2]>",
                    true,
                    "Vertex [from, to] pairs in world HU",
                ),
            ],
            json!({"cmd":"deform_block","target":"pillar","moves":[[[32,32,128],[64,32,128]]]}),
        ),
        "flip" => (
            "Mirror a block, entity, or group across a plane through pivot with normal axis.",
            vec![
                field("target", "string", true, "ID, name, or group prefix"),
                field(
                    "axis",
                    "[f64;3]",
                    true,
                    "Mirror plane normal (e.g. [1,0,0])",
                ),
                field(
                    "pivot",
                    "PositionSpec",
                    false,
                    "Mirror plane point (default target center)",
                ),
            ],
            json!({"cmd":"flip","target":"pillar","axis":[1,0,0]}),
        ),
        "undo" => (
            "Undo N previous history steps.",
            vec![field("steps", "usize", false, "Default 1")],
            json!({"cmd":"undo","steps":1}),
        ),
        "redo" => (
            "Redo N undone history steps.",
            vec![field("steps", "usize", false, "Default 1")],
            json!({"cmd":"redo","steps":1}),
        ),
        "anchors" => (
            "PositionSpec accepts [x,y,z], \"<target>.<anchor>\", or {\"anchor\":\"<target>.<anchor>\",\"offset\":[dx,dy,dz]}. Valid anchors: east (+X), west (-X), north (+Y), south (-Y), top/roof (+Z), bottom/floor (-Z), center, min, max.",
            Vec::new(),
            json!({"anchor":"room1.east","offset":[0,0,16]}),
        ),
        _ => match describe_command_4a(&lower)
            .or_else(|| describe_command_4b(&lower))
            .or_else(|| describe_command_4c(&lower))
            .or_else(|| describe_command_42a(&lower))
            .or_else(|| describe_command_42b(&lower))
            .or_else(|| describe_command_43a(&lower))
            .or_else(|| describe_command_5a(&lower))
            .or_else(|| describe_command_5b(&lower))
            .or_else(|| describe_command_63b(&lower))
            .or_else(|| describe_command_71a(&lower))
            .or_else(|| describe_command_71b(&lower))
            .or_else(|| describe_command_73(&lower))
            .or_else(|| describe_command_81(&lower))
            .or_else(|| describe_command_opt(&lower))
            .or_else(|| describe_command_overlay(&lower))
            .or_else(|| describe_command_secret(&lower))
            .or_else(|| describe_command_motion(&lower))
        {
            Some(entry) => entry,
            None => {
                return Err(SessionError::UnknownTopic {
                    kind: "command".to_owned(),
                    name: name.to_owned(),
                });
            }
        },
    };

    Ok(DescribeResult {
        kind: "command".to_owned(),
        name: lower,
        summary: summary.to_owned(),
        fields,
        inputs: Vec::new(),
        outputs: Vec::new(),
        example: Some(example),
        topics: Vec::new(),
    })
}
