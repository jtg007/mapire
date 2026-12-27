//! `describe(kind:"command", ...)` for ready-made moving parts (`setup_lift`, `setup_launch_pad`).

use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

pub(crate) fn expected_command_shape_motion(cmd: &str) -> Option<&'static str> {
    match cmd {
        "setup_lift" => Some(
            r#"{"cmd":"setup_lift","name":"lift_north","min":[-192,-192,0],"max":[192,192,24],"rise":512}"#,
        ),
        "setup_launch_pad" => Some(
            r#"{"cmd":"setup_launch_pad","name":"geyser_1","origin":[0,0,0],"target":[600,0,256]}"#,
        ),
        "setup_commander_switch" => Some(
            r#"{"cmd":"setup_commander_switch","name":"gate_switch","origin":[0,0,0],"team":"be"}"#,
        ),
        _ => None,
    }
}

pub(crate) fn describe_command_motion(
    cmd: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match cmd {
        "setup_lift" => Some((
            "Place a lift that carries soldiers and vehicles between two floors. Goes up and down on its own, or only when <name>_up / <name>_down (logic_relay, input Trigger) are fired, e.g. by buttons. Keep the shaft above and below free.",
            vec![
                field("name", "string", true, "Targetname of the platform"),
                field(
                    "min",
                    "[f64;3]",
                    true,
                    "Platform corner at the lower stop; 384x384 fits one tank",
                ),
                field("max", "[f64;3]", true, "Opposite corner at the lower stop"),
                field("rise", "f64", true, "Travel height HU"),
                field(
                    "material",
                    "string",
                    false,
                    "Platform material (default metal/metalfloor001a)",
                ),
                field("speed_up", "f64", false, "HU/s upwards (default 140)"),
                field(
                    "speed_down",
                    "f64",
                    false,
                    "HU/s downwards (default 60, max 100: vehicles lose contact on faster platforms)",
                ),
                field(
                    "cycle_wait",
                    "f64",
                    false,
                    "Seconds at each stop (default 6); 0 = moves only through the relays",
                ),
                field(
                    "block_damage",
                    "f64",
                    false,
                    "Damage to whoever blocks the platform (default 20)",
                ),
            ],
            json!({
                "cmd": "setup_lift", "name": "lift_north",
                "min": [-192.0, -192.0, 0.0], "max": [192.0, 192.0, 24.0], "rise": 512.0
            }),
        )),
        "setup_launch_pad" => Some((
            "Throw soldiers in a calculated arc onto a target (geyser, catapult, vent). Vehicles are not affected. Rejects landings that hurt. A running start adds up to about 250 HU of drift per second of flight, so leave a landing area of 384 HU or more and keep the arc free of ceilings.",
            vec![
                field("name", "string", true, "Targetname of the pad"),
                field("origin", "[f64;3]", true, "Middle of the pad on the floor"),
                field("target", "[f64;3]", true, "Landing spot on the floor"),
                field(
                    "arc",
                    "f64",
                    false,
                    "Rise above the higher one of both spots HU (default 160)",
                ),
                field("size", "f64", false, "Edge length of the pad (default 96)"),
                field(
                    "sound",
                    "string",
                    false,
                    "Sound per throw, path below sound/ (adds <name>_sound)",
                ),
                field(
                    "allow_fall_damage",
                    "bool",
                    false,
                    "Default false; true accepts landings above 700 HU/s",
                ),
            ],
            json!({
                "cmd": "setup_launch_pad", "name": "geyser_1",
                "origin": [0.0, 0.0, 0.0], "target": [600.0, 0.0, 256.0], "arc": 160.0
            }),
        )),
        "setup_commander_switch" => Some((
            "Place a switch only one team's commander can press: he selects it from above and clicks Recycle. It does not get recycled, it does what `actions` says (through the logic_relay <name>_pressed, which other entities may trigger too). The other commander cannot even select it. Trigger <name>_own_be, <name>_own_nf or <name>_own_neutral (logic_relay) to hand it over, or give a `flag` and it follows the owner of that capture point. Use `prop` or `model` for your own look. The panel title is always the name of the building (e.g. Engineer Camera), so four plates around the switch, which only the commander sees, show `label`. The commander also reads \"Recycling Building\" in the chat, that text belongs to the game.",
            vec![
                field("name", "string", true, "Targetname of the switch"),
                field(
                    "origin",
                    "[f64;3]",
                    false,
                    "Spot on the floor; needed unless `prop` is given",
                ),
                field(
                    "team",
                    "string",
                    false,
                    "be, nf or neutral (nobody): who may press it at the start; needed unless `flag` is given",
                ),
                field(
                    "flag",
                    "string",
                    false,
                    "Name or pointNumber of an emp_cap_point: whoever owns the flag owns the switch",
                ),
                field(
                    "prop",
                    "string",
                    false,
                    "Name or id of a prop in the map that becomes the switch",
                ),
                field(
                    "model",
                    "string",
                    false,
                    "Own model instead of the building, e.g. models/props_lab/generator.mdl",
                ),
                field(
                    "label",
                    "string",
                    false,
                    "English text on the plates, at most 24 letters (default: the name, \"\" = no plates)",
                ),
                field(
                    "label_yaw",
                    "f64",
                    false,
                    "Turns the frame of plates (default: straight for the team's commander)",
                ),
                field("yaw", "f64", false, "Direction in degrees (default 0)"),
                field(
                    "building",
                    "string",
                    false,
                    "camera (default, small, also spots enemies around it), armory or repairstation (large, easy to click, keep their normal use), wall (32x256 HU, for models from about 200 HU). With prop or model the building is invisible but still solid and clickable",
                ),
                field(
                    "size",
                    "f64",
                    false,
                    "Model scale of the visible camera 1..6 (default be 2, nf 4). Only the middle stays clickable",
                ),
                field(
                    "cooldown",
                    "f64",
                    false,
                    "Seconds until the next press counts (default 1)",
                ),
                field(
                    "message",
                    "string",
                    false,
                    "Text the commander and his team read with every press",
                ),
                field(
                    "destructible",
                    "bool",
                    false,
                    "Default false: nobody can damage the switch",
                ),
                field(
                    "actions",
                    "array<{target,input,parameter?,delay?}>",
                    false,
                    "What every press does, e.g. [{\"target\":\"gate\",\"input\":\"Toggle\"}]",
                ),
            ],
            json!({
                "cmd": "setup_commander_switch", "name": "gate_switch",
                "origin": [0.0, 0.0, 0.0], "team": "be", "cooldown": 20.0,
                "message": "Gate is moving", "actions": [{ "target": "gate", "input": "Toggle" }]
            }),
        )),
        _ => None,
    }
}
