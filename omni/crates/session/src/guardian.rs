use omni_checks::{
    CheckConfig, CheckReport, DEFAULT_STRUCTURAL_GRID_HU, run_all_checks_with_context,
};
use omni_map::Map;
use serde::{Deserialize, Serialize};

use crate::error::SessionError;
pub use crate::guardian_fixes::apply_suggested_fixes_with_grid;
use crate::session::Session;

/// Summary of safe 1-click guardian auto-fixes applied in a single undoable command batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoFixSummary {
    pub applied_codes: Vec<String>,
    pub skipped_codes: Vec<String>,
    pub commands_run: usize,
    pub undo_depth: usize,
}

#[allow(dead_code)]
pub fn run_checks_for_players(map: &Map, target_players: u32) -> CheckReport {
    run_checks_with_grid(map, target_players, DEFAULT_STRUCTURAL_GRID_HU)
}

pub fn run_checks_with_grid(
    map: &Map,
    target_players: u32,
    structural_grid_hu: u32,
) -> CheckReport {
    let ctx = crate::asset_global::global_asset_catalog().build_check_context_for_map(map);
    run_all_checks_with_context(
        map,
        &CheckConfig::with_players_and_grid(target_players, structural_grid_hu),
        &ctx,
    )
}

/// Zero-I/O check pass using only already-cached `.phy` hulls.
/// Returns `(report, uncached_model_paths)` so UI callers can stream misses off-thread.
pub(crate) fn run_checks_cached_with_grid(
    map: &Map,
    target_players: u32,
    structural_grid_hu: u32,
) -> (CheckReport, Vec<String>) {
    let (ctx, missing) =
        crate::asset_global::global_asset_catalog().build_cached_check_context_for_map(map);
    let report = run_all_checks_with_context(
        map,
        &CheckConfig::with_players_and_grid(target_players, structural_grid_hu),
        &ctx,
    );
    (report, missing)
}

pub fn apply_suggested_fixes(
    session: &mut Session,
    codes: Option<&[String]>,
) -> Result<AutoFixSummary, SessionError> {
    apply_suggested_fixes_with_grid(
        session,
        session.target_players(),
        session.structural_grid_hu(),
        codes,
    )
}

pub fn apply_suggested_fixes_for_players(
    session: &mut Session,
    target_players: u32,
    codes: Option<&[String]>,
) -> Result<AutoFixSummary, SessionError> {
    apply_suggested_fixes_with_grid(session, target_players, session.structural_grid_hu(), codes)
}
