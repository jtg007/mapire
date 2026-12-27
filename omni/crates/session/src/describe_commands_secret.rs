//! `describe(kind:"command", ...)` schema documentation and shape hints for Secret-Weapon
//! commands (`setup_skybox_sync`, `setup_portal_pair`).

use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

pub(crate) fn expected_command_shape_secret(cmd: &str) -> Option<&'static str> {
    match cmd {
        "setup_skybox_sync" => Some(
            r#"{"cmd":"setup_skybox_sync","name":"sky_sync","measure_target":"world_rig","measure_reference":[0,0,0],"target":"sky_rig","target_reference":[0,0,8192],"scale":0.0625}"#,
        ),
        "setup_portal_pair" => Some(
            r#"{"cmd":"setup_portal_pair","name":"rift_north","side_a":[-2048,0,128],"side_b":[2048,0,128],"yaw_a":0,"yaw_b":180}"#,
        ),
        _ => None,
    }
}

pub(crate) fn describe_command_secret(
    cmd: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match cmd {
        "setup_skybox_sync" => Some((
            "Wire a 1:16 (or custom-scale) 3D-skybox logic_measure_movement rig with paired world/sky info_target landmarks and optional undivided 1:1 sky_camera + env_fog_controller sync (1 atomic undo).",
            vec![
                field(
                    "name",
                    "string",
                    true,
                    "Base targetname for logic_measure_movement and *_world_ref/*_sky_ref",
                ),
                field(
                    "measure_target",
                    "string",
                    true,
                    "World-space entity targetname whose movement is measured",
                ),
                field(
                    "measure_reference",
                    "[f64;3]",
                    true,
                    "World reference origin (spawns <name>_world_ref)",
                ),
                field(
                    "target",
                    "string",
                    true,
                    "3D-skybox entity targetname driven by logic_measure_movement",
                ),
                field(
                    "target_reference",
                    "[f64;3]",
                    true,
                    "3D-skybox reference origin (spawns <name>_sky_ref)",
                ),
                field(
                    "scale",
                    "f64",
                    false,
                    "TargetScale factor > 0 (default 0.0625 = 1/16)",
                ),
                field(
                    "measure_type",
                    "u8",
                    false,
                    "0 = Position (default), 1 = Eye position",
                ),
                field(
                    "ensure_sky_camera",
                    "bool",
                    false,
                    "Default true; ensures safe env_fog_controller (farz >= 49152) and exact undivided 1:1 sky_camera fog",
                ),
            ],
            json!({
                "cmd": "setup_skybox_sync",
                "name": "sky_sync",
                "measure_target": "world_rig",
                "measure_reference": [0.0, 0.0, 0.0],
                "target": "sky_rig",
                "target_reference": [0.0, 0.0, 8192.0],
                "scale": 0.0625,
                "ensure_sky_camera": true
            }),
        )),
        "setup_portal_pair" => Some((
            "Place a 64p-safe paired 1-way trigger_portal system (<name>_a_out -> <name>_b_in and <name>_b_out -> <name>_a_in) with separated lanes, validated Empires chassis allowlist, exit apron mine/comm restrictions, and optional Side-B aerial low-G landing cushion (1 atomic undo).",
            vec![
                field(
                    "name",
                    "string",
                    true,
                    "Base targetname prefix for portals, landmarks, filters, and aprons",
                ),
                field(
                    "side_a",
                    "[f64;3]",
                    true,
                    "Center origin [x,y,z] of portal Side A",
                ),
                field(
                    "side_b",
                    "[f64;3]",
                    true,
                    "Center origin [x,y,z] of portal Side B",
                ),
                field(
                    "yaw_a",
                    "f64",
                    true,
                    "Facing yaw in degrees at Side A (0 = +X, 90 = +Y)",
                ),
                field("yaw_b", "f64", true, "Facing yaw in degrees at Side B"),
                field(
                    "opening_size",
                    "[f64;3]",
                    false,
                    "Portal volume [depth,width,height] HU (default [64,384,256])",
                ),
                field(
                    "lane_offset_hu",
                    "f64",
                    false,
                    "Lateral separation between 1-way lanes HU (default 512)",
                ),
                field(
                    "chassis_filter",
                    "array<string>",
                    false,
                    "Optional exact empires.fgd filterchassisname allowlist (e.g. \"NF Aty Tank\", \"NF Med Tank\", \"Imperial Heavy Tank\", \"!Any\")",
                ),
                field(
                    "exit_apron_restrict",
                    "bool",
                    false,
                    "Default true; spawns emp_mine_restrict + emp_comm_restrict on both 512 HU exit aprons",
                ),
                field(
                    "low_g_cushion_b",
                    "bool",
                    false,
                    "Default false; spawns 768x768x640 trigger_vphysics_motion + trigger_gravity below Side B exit",
                ),
            ],
            json!({
                "cmd": "setup_portal_pair",
                "name": "rift_north",
                "side_a": [-2048.0, 0.0, 128.0],
                "side_b": [2048.0, 0.0, 128.0],
                "yaw_a": 0.0,
                "yaw_b": 180.0,
                "chassis_filter": ["NF Heavy Tank", "Imperial Heavy Tank"],
                "exit_apron_restrict": true,
                "low_g_cushion_b": false
            }),
        )),
        _ => None,
    }
}
