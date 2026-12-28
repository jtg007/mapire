//! Pure-domain Empires Optimization, Vehicle-Budget, and Tactical Guardian (`omni-checks`).
//!
//! Strictly depends only on `omni-map` (+ `glam`, `serde`, `serde_json`) with zero `std::fs`.

pub mod atmo_vis_checks;
mod base_room;
pub mod battlefield_checks;
mod build_grid_checks;
pub mod common_mistakes;
mod edicts;
pub mod empires;
pub mod empires_fgd_traps;
pub mod fgd_ghosts;
pub mod fgd_schema;
mod game_rules;
pub mod model;
pub mod mprefab_checks;
mod opt_checks;
pub mod overlay_checks;
pub mod prop_bake_checks;
mod prop_solidity;
mod shadow_direction;
mod spawn_stuck;
pub mod symmetry_economy_checks;
mod terrain_light;
mod vehicle_passages;
pub mod vehicles_and_balance;
pub mod vis_and_leaks;
pub mod voxel_and_portals;
pub mod water_and_roads;

use omni_map::Map;

pub use atmo_vis_checks::check_atmo_vis_63b;
pub use edicts::{
    LIMIT_BRUSH_SIDES, LIMIT_BRUSHES, LIMIT_EDICTS, LIMIT_PROP_STATIC, SOURCE_MAX_COORD_HU,
    compute_vehicle_headroom, is_non_edict_class,
};
pub use empires::MIN_SAFE_FARZ_HU;
pub use game_rules::{GAME_RULES, GameRule, game_rules_for};
pub use model::{
    CheckCategory, CheckConfig, CheckFinding, CheckReport, DEFAULT_STRUCTURAL_GRID_HU,
    DEFAULT_TARGET_PLAYERS, MAX_TARGET_PLAYERS, MIN_TARGET_PLAYERS, STRUCTURAL_GRID_PRESETS,
    Severity, SuggestedFix, TARGET_PLAYER_PRESETS, VehicleHeadroom, normalize_structural_grid_hu,
};
pub use mprefab_checks::check_mprefab_rules;
pub use omni_map::{CheckContext, FgdClassSchema, ModelHullBounds};
pub use prop_bake_checks::check_prop_bake_rules;

/// Run all Source Engine & Empires guardians using the default 64-player target profile.
pub fn run_all_checks(map: &Map) -> CheckReport {
    run_all_checks_with_config(map, &CheckConfig::default())
}

/// Run all Source Engine & Empires guardians scaled to `config.target_players`.
pub fn run_all_checks_with_config(map: &Map, config: &CheckConfig) -> CheckReport {
    run_all_checks_with_context(map, config, &CheckContext::default())
}

/// Run all Source Engine & Empires guardians with an optional `CheckContext` snapshot
/// (FGD schemas and resolved StudioMDL/`.phy` hulls supplied by `omni-session`).
pub fn run_all_checks_with_context(
    map: &Map,
    config: &CheckConfig,
    ctx: &CheckContext,
) -> CheckReport {
    let mut findings = Vec::new();
    let budget = edicts::check_edicts_and_budgets(map, config, &mut findings);
    empires::check_empires_rules_with_context(map, config, ctx, &mut findings);
    empires_fgd_traps::check_empires_fgd_traps(map, &mut findings);
    build_grid_checks::check_build_grid_and_camo(map, ctx, &mut findings);
    base_room::check_base_room(map, ctx, &mut findings);
    fgd_schema::check_fgd_schema_and_dynamic_lights(map, ctx, &mut findings);
    vis_and_leaks::check_vis_and_leaks(map, config, &mut findings);
    voxel_and_portals::check_voxel_and_portals(map, &mut findings);
    spawn_stuck::check_spawn_stuck(map, ctx, &mut findings);
    symmetry_economy_checks::check_economy_and_tactics_62(map, ctx, &mut findings);
    vehicles_and_balance::check_vehicles_and_balance(map, &mut findings);
    water_and_roads::check_water_and_roads(map, &mut findings);
    terrain_light::check_terrain_too_steep_for_light(map, &mut findings);
    common_mistakes::check_common_mistakes(map, &mut findings);
    shadow_direction::check_shadow_direction(map, &mut findings);
    overlay_checks::check_overlay_surfaces(map, &mut findings);
    findings.extend(atmo_vis_checks::check_atmo_vis_63b(map));
    battlefield_checks::check_battlefield(map, &mut findings);
    opt_checks::check_map_optimization(map, ctx, &mut findings);
    findings.extend(mprefab_checks::check_mprefab_rules(map));
    findings.extend(prop_bake_checks::check_prop_bake_rules(map));
    prop_solidity::check_mixed_solidity(map, &mut findings);

    let overall = findings
        .iter()
        .fold(budget.headroom.status, |acc, f| acc.max(f.severity));

    CheckReport {
        overall,
        target_players: config.clamped_players(),
        structural_grid_hu: config.normalized_structural_grid_hu(),
        headroom: budget.headroom,
        brush_count: budget.brush_count,
        brush_side_count: budget.brush_side_count,
        static_prop_count: budget.static_prop_count,
        findings,
    }
}
