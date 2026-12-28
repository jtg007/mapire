// Consolidated integration test binary for `omni-checks` (avoids linking 12 separate executables).

mod common_mistakes_tests;
mod core_checks_suite;
mod fgd_schema_tests;
mod flag_teams_tests;
mod game_rules_tests;
mod infantry_maps_tests;
mod motion_field_overlap_tests;
mod overlay_surfaces;
mod paket_51b_checks;
mod paket_53_checks;
mod paket_61a_fgd_tests;
mod paket_61a_guardians;
mod paket_61b_checks;
mod paket_62_checks;
mod paket_63b_checks;
mod paket_71a_checks;
mod paket_71b_checks;
mod prop_solidity_tests;
mod secret_weapon_traps_tests;
mod shadow_direction_tests;
mod terrain_light_tests;
