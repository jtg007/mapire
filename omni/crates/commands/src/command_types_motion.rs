//! Typed payloads for ready-made parts: `Command::SetupLift`, `Command::SetupLaunchPad` and
//! `Command::SetupCommanderSwitch`.
//!
//! All defaults were measured in Empires 2.39 with a soldier and a command vehicle.

use serde::{Deserialize, Serialize};

pub const DEFAULT_LIFT_MATERIAL: &str = "metal/metalfloor001a";
/// Speed upwards. Soldiers and vehicles stand firmly on the platform.
pub const DEFAULT_LIFT_SPEED_UP: f64 = 140.0;
/// Speed downwards. Above roughly 100 HU/s vehicles lose contact and hang in the air behind it.
pub const DEFAULT_LIFT_SPEED_DOWN: f64 = 60.0;
pub const MAX_LIFT_SPEED_DOWN_HU: f64 = 100.0;
pub const DEFAULT_LIFT_CYCLE_WAIT_S: f64 = 6.0;
/// Damage per moment to whoever is stuck under the platform, so nobody can block it for good.
pub const DEFAULT_LIFT_BLOCK_DAMAGE: f64 = 20.0;

/// Gravity in Empires (`sv_gravity`).
pub const EMPIRES_GRAVITY_HU: f64 = 800.0;
/// Soldiers land unhurt up to this speed.
pub const SAFE_LANDING_SPEED_HU: f64 = 700.0;
pub const DEFAULT_LAUNCH_ARC_HU: f64 = 160.0;
pub const DEFAULT_LAUNCH_PAD_SIZE_HU: f64 = 96.0;
/// Safely below the engine limit `sv_maxvelocity` (3500).
pub const MAX_LAUNCH_SPEED_HU: f64 = 3000.0;

/// Payload for [`crate::Command::SetupLift`] (`cmd: "setup_lift"`).
///
/// A platform (`func_movelinear`) that carries soldiers and vehicles. Two relays move it,
/// `<name>_up` and `<name>_down`. By default it goes up and down on its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiftSpec {
    /// Targetname of the platform.
    pub name: String,
    /// Corners of the platform at the lower stop.
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Height it travels in HU.
    pub rise: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_up: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_down: Option<f64>,
    /// Seconds it waits at each stop before moving on by itself. `0` = it only moves when
    /// something triggers `<name>_up` or `<name>_down`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_wait: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_damage: Option<f64>,
}

/// Payload for [`crate::Command::SetupLaunchPad`] (`cmd: "setup_launch_pad"`).
///
/// Throws soldiers in an arc from `origin` to `target` with one kick. Vehicles are not affected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaunchPadSpec {
    pub name: String,
    /// Middle of the pad on the floor.
    pub origin: [f64; 3],
    /// Landing spot on the floor.
    pub target: [f64; 3],
    /// How far the arc rises above the higher one of both spots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arc: Option<f64>,
    /// Edge length of the square pad.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    /// Sound played with every throw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound: Option<String>,
    /// Allows landings that hurt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_fall_damage: Option<bool>,
}

/// Twice its size the camera is easy to spot from above and still clickable nearly everywhere:
/// the area the commander can click never grows with the model.
pub const DEFAULT_COMMANDER_SWITCH_SIZE: f64 = 2.0;
/// The camera of the Northern Faction is only half as large.
pub const DEFAULT_COMMANDER_SWITCH_SIZE_NF: f64 = 4.0;
pub const DEFAULT_COMMANDER_SWITCH_COOLDOWN_S: f64 = 1.0;

/// Payload for [`crate::Command::SetupCommanderSwitch`] (`cmd: "setup_commander_switch"`).
///
/// A small building the commander selects from above. His Recycle button fires the relay
/// `<name>_pressed` instead of recycling it: the building cancels the recycling at once and stays.
/// The relays `<name>_own_be`, `<name>_own_nf` and `<name>_own_neutral` hand it to another team;
/// the commander of any other team cannot even select it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommanderSwitchSpec {
    pub name: String,
    /// Spot on the floor. May be left out together with `prop`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f64; 3]>,
    /// `"be"`, `"nf"` or `"neutral"` (nobody): who may press it at the start. May be left out
    /// together with `flag`, then the owner of the flag counts.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub team: String,
    /// `emp_cap_point` (name or point number) whose owner also owns the switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f64>,
    /// `"camera"` (default, small), `"armory"`, `"repairstation"` (large, easy to click) or
    /// `"wall"` (32 x 256 HU, for big models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub building: Option<String>,
    /// Own look: the building turns invisible and this model stands in its place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Own look: this prop, which is already in the map, becomes the switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prop: Option<String>,
    /// Name around the switch, on four plates that only the commander sees, so it stays readable from
    /// every side. Default: the name of the switch, `""` = no plates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Turns the frame of plates. Default: straight for the team's commander.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_yaw: Option<f64>,
    /// Model scale, only for the visible camera.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    /// Seconds until the next press counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown: Option<f64>,
    /// Shown to the commander and to his team with every press.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Default `false`: nobody can damage the switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructible: Option<bool>,
    /// What every press does. More can be wired to the relay `<name>_pressed` later.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<CommanderSwitchAction>,
}

/// One thing a press of the commander switch does, e.g. `{"target":"gate","input":"Toggle"}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommanderSwitchAction {
    pub target: String,
    pub input: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub parameter: String,
    /// Seconds after the press.
    #[serde(default)]
    pub delay: f64,
}
