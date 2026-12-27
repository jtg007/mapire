//! Typed payload definitions for deterministic secret-weapon commands:
//! `Command::SetupSkyboxSync` and `Command::SetupPortalPair`.

use serde::{Deserialize, Serialize};

/// Default `logic_measure_movement` `TargetScale` (1/16 matching standard 3D skybox `scale "16"`).
pub const DEFAULT_SKYBOX_SYNC_SCALE: f64 = 0.0625;
/// Default Heavy-Tank-safe portal opening dimensions `[depth, width, height]` in HU.
pub const DEFAULT_PORTAL_OPENING_SIZE_HU: [f64; 3] = [64.0, 384.0, 256.0];
/// Default lateral separation between paired 1-way Outbound & Return portal lanes in HU.
pub const DEFAULT_PORTAL_LANE_OFFSET_HU: f64 = 512.0;

/// Exact vehicle chassis strings accepted by Empires 2.39 `emp_filter_activator_chassisname`
/// (`empires.fgd` `filterchassisname` choices — note `"NF Aty Tank"` and `"NF Med Tank"`!).
pub const EMPIRES_VALID_CHASSIS_NAMES: &[&str] = &[
    "!Any",
    "NF Jeep",
    "NF APC",
    "NF Light Tank",
    "NF Med Tank",
    "NF Aty Tank",
    "NF Heavy Tank",
    "NF Fighter",
    "NF Falcon",
    "NF Commander",
    "Imperial Jeep",
    "Imperial APC",
    "Imperial AFV",
    "Imperial Med Tank",
    "Imperial Arty Tank",
    "Imperial Heavy Tank",
    "Imperial Fighter",
    "Imperial Commander",
];

/// Returns `true` iff `name` matches an exact Empires 2.39 `empires.fgd` chassis string.
pub fn is_valid_empires_chassis(name: &str) -> bool {
    EMPIRES_VALID_CHASSIS_NAMES.contains(&name)
}

/// Payload for [`crate::Command::SetupSkyboxSync`] (`cmd: "setup_skybox_sync"`).
///
/// Wires a 1:16 (or custom-scale) 3D-skybox `logic_measure_movement` rig with paired
/// world/skybox `info_target` reference landmarks and optional `sky_camera` undivided 1:1 fog sync.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkyboxSyncSpec {
    /// Base targetname for `logic_measure_movement` (`<name>`) and its `info_target` refs.
    pub name: String,
    /// Targetname of the world-space entity whose movement is measured.
    pub measure_target: String,
    /// World-space reference origin — spawns `info_target` named `<name>_world_ref`.
    pub measure_reference: [f64; 3],
    /// Targetname of the 3D-skybox entity driven by `logic_measure_movement`.
    pub target: String,
    /// 3D-skybox reference origin — spawns `info_target` named `<name>_sky_ref`.
    pub target_reference: [f64; 3],
    /// Movement scale factor (`TargetScale`); defaults to `0.0625` (1/16). Must be finite and `> 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// `MeasureType`: `0` = Position (default), `1` = Eye position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_type: Option<u8>,
    /// When `true` (default), ensures `sky_camera` exists and carries exact undivided 1:1 fog
    /// distances copied from `env_fog_controller` (and guarantees safe `env_fog_controller` flags).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensure_sky_camera: Option<bool>,
}

/// Payload for [`crate::Command::SetupPortalPair`] (`cmd: "setup_portal_pair"`).
///
/// Creates a 64p-safe paired 1-way `trigger_portal` transit system (`<name>_a_out` ->
/// `<name>_b_in` and `<name>_b_out` -> `<name>_a_in`) with separated lanes, optional Empires
/// chassis allowlist filters, exit apron mine/comm restrictions, and optional aerial low-G cushion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortalPairSpec {
    /// Base targetname prefix (e.g. `"rift_north"`).
    pub name: String,
    /// Center origin `[x, y, z]` of portal Side A.
    pub side_a: [f64; 3],
    /// Center origin `[x, y, z]` of portal Side B.
    pub side_b: [f64; 3],
    /// Facing yaw angle in degrees at Side A (`0` = `+X`, `90` = `+Y`).
    pub yaw_a: f64,
    /// Facing yaw angle in degrees at Side B (`0` = `+X`, `90` = `+Y`).
    pub yaw_b: f64,
    /// Portal trigger volume dimensions `[depth, width, height]` in HU; defaults to `[64, 384, 256]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening_size: Option<[f64; 3]>,
    /// Lateral lane center-to-center offset in HU; defaults to `512.0` to prevent head-on telefrags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_offset_hu: Option<f64>,
    /// Optional Empires chassis allowlist validated against exact `empires.fgd` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chassis_filter: Option<Vec<String>>,
    /// When `true` (default), places `emp_mine_restrict` + `emp_comm_restrict` over both 512 HU exit aprons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_apron_restrict: Option<bool>,
    /// When `true` (default `false`), places a `768x768x640` `trigger_vphysics_motion` +
    /// `trigger_gravity` aerial landing cushion underneath Side B's exit portal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_g_cushion_b: Option<bool>,
}
