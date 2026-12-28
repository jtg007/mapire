//! What the game itself knows, compared with its FGD files.
//!
//! Classes the FGD files of Empires list although the game cannot create them.
//!
//! They come from Half-Life 2 and its episodes. The game drops such an object when the map loads
//! and only says "Attempted to create unknown entity type" in the console.

use omni_map::CheckContext;

/// In alphabetical order; measured in the game.
const GHOSTS: &[&str] = &[
    "combine_mine",
    "emp_building_imp_airfactory",
    "emp_building_nf_airfactory",
    "emp_env_embers",
    "env_alyxemp",
    "env_ar2explosion",
    "env_citadel_energy_core",
    "env_flare",
    "env_headcrabcanister",
    "env_rotorwash",
    "env_rotorwash_emitter",
    "env_speaker",
    "env_starfield",
    "env_terrainmorph",
    "filter_combineball_type",
    "func_bulletshield",
    "func_combine_ball_spawner",
    "func_healthcharger",
    "func_lookdoor",
    "func_monitor",
    "func_recharge",
    "func_tank",
    "func_tank_combine_cannon",
    "func_tankairboatgun",
    "func_tankapcrocket",
    "func_tanklaser",
    "func_tankmortar",
    "func_tankphyscannister",
    "func_tankpulselaser",
    "func_tankrocket",
    "grenade_helicopter",
    "info_apc_missile_hint",
    "info_darknessmode_lightsource",
    "info_radar_target",
    "info_snipertarget",
    "info_target_gunshipcrash",
    "info_target_helicopter_crash",
    "info_target_vehicle_transition",
    "info_teleporter_countdown",
    "logic_achievement",
    "logic_playerproxy",
    "move_track",
    "point_antlion_repellant",
    "point_apc_controller",
    "point_bugbait",
    "point_combine_ball_launcher",
    "point_flesh_effect_target",
    "prop_combine_ball",
    "prop_coreball",
    "prop_scalable",
    "prop_thumper",
    "prop_vehicle_apc",
    "prop_vehicle_cannon",
    "prop_vehicle_choreo_generic",
    "prop_vehicle_crane",
    "prop_vehicle_prisoner_pod",
    "script_intro",
    "script_tauremoval",
    "trigger_physics_trap",
    "trigger_rpgfire",
    "trigger_waterydeath",
    "trigger_weapon_dissolve",
    "trigger_weapon_strip",
    "vehicle_viewcontroller",
];

fn is_ghost(class: &str) -> bool {
    GHOSTS.binary_search(&class).is_ok()
}

/// Classes that the game creates although its FGD does not list them.
const CLASSES_MISSING_IN_FGD: &[&str] = &["worldspawn", "func_detail", "func_viscluster"];
/// Buildings of both teams, without the team in front.
const BUILDINGS_MISSING_IN_FGD: &[&str] =
    &["wall", "eng_camera", "eng_radar", "mgturret", "mlturret"];

/// `class` in small letters.
pub fn game_knows_class(class: &str, ctx: &CheckContext) -> bool {
    let team = |name| class.strip_prefix(name);
    let building = team("emp_building_imp_").or_else(|| team("emp_building_nf_"));
    ctx.known_fgd_classes.contains(class) && !is_ghost(class)
        || CLASSES_MISSING_IN_FGD.contains(&class)
        || building.is_some_and(|b| BUILDINGS_MISSING_IN_FGD.contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghosts_are_sorted_and_common_classes_are_none() {
        assert!(GHOSTS.is_sorted());
        assert!(is_ghost("env_flare"));
        assert!(!is_ghost("env_spark") && !is_ghost("func_detail"));
    }
}
