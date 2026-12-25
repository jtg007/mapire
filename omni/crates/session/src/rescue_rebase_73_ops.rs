//! Phase 7 Paket 7.3 off-lock session workflows: BSP -> VMF decompilation, BSP-Rescue analysis,
//! Smart Rebase preview, `.nav` connectivity verification, and isolated dedicated-server
//! discovery, deploy staging, and bot-smoke checks.
//!
//! Lock discipline: NEVER hold a `Session` lock across disk I/O, decompilation, or `srcds`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use omni_map::{
    BspRescueOptions, BspRescueReport, Map, PhyModelHulls, RebasePlan, RebaseTargetMode,
    analyze_bsp_rescue, apply_bsp_rescue_to_map, preview_smart_rebase_readonly,
};
use omni_source::{
    BotSmokeReport, BotSmokeRequest, BspDecompileOptions, BspDecompileResult,
    DedicatedServerInstall, IsolatedDeployRequest, IsolatedDeployResult, NavVerificationReport,
    decompile_bsp_to_vmf, default_decompiled_vmf_path, discover_dedicated_server, read_nav_file,
    run_isolated_bot_smoke, run_isolated_bot_smoke_cancellable, stage_isolated_server_deploy,
    verify_nav_mesh_for_map,
};

use crate::asset_global::global_asset_catalog;

/// Decompiles a compiled `.bsp` to `.vmf` off the `Session` lock and live-registers extracted
/// pakfile assets (`<out_dir>/.omni_assets/game`) when present.
pub fn decompile_bsp_offlock(
    bsp_path: &Path,
    out_vmf_path: Option<&Path>,
    opts: &BspDecompileOptions,
) -> Result<BspDecompileResult, String> {
    let target_vmf = out_vmf_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_decompiled_vmf_path(bsp_path, None));
    let result = decompile_bsp_to_vmf(bsp_path, &target_vmf, opts)
        .map_err(|e| format!("BSP decompile `{}` failed: {e}", bsp_path.display()))?;
    if let Some(ref assets_dir) = result.extracted_assets_dir
        && assets_dir.is_dir()
    {
        global_asset_catalog().register_custom_asset_root(assets_dir.clone());
    }
    Ok(result)
}

/// Collects `.phy` convex hulls from the global catalog and runs all 7 BSP-Rescue checks.
pub fn analyze_bsp_rescue_offlock(map: &Map) -> (BspRescueReport, BTreeMap<String, PhyModelHulls>) {
    let phy_hulls = global_asset_catalog().collect_map_phy_hulls(map);
    let report = analyze_bsp_rescue(map, &phy_hulls);
    (report, phy_hulls)
}

/// Runs BSP-Rescue once on a cloned snapshot off-lock, returning changed spawn `origin` values
/// for lock-free commit via `Command::ApplyBspRescue` alongside the post-rescue analysis report.
pub fn prepare_bsp_rescue_offlock(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    options: &BspRescueOptions,
) -> (BTreeMap<String, String>, BspRescueReport) {
    let before_origins: BTreeMap<&str, Option<&str>> = map
        .entities
        .iter()
        .map(|e| (e.id.as_str(), origin_prop_ci(&e.properties)))
        .collect();
    let mut rescued = map.clone();
    let _ = apply_bsp_rescue_to_map(&mut rescued, phy_hulls, options);
    let mut precomputed_spawn_origins = BTreeMap::new();
    for ent in &rescued.entities {
        if let Some(after) = origin_prop_ci(&ent.properties)
            && before_origins.get(ent.id.as_str()).copied().flatten() != Some(after)
        {
            precomputed_spawn_origins.insert(ent.id.clone(), after.to_owned());
        }
    }
    let post_report = analyze_bsp_rescue(&rescued, phy_hulls);
    (precomputed_spawn_origins, post_report)
}

fn origin_prop_ci(props: &BTreeMap<String, String>) -> Option<&str> {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("origin"))
        .map(|(_, v)| v.trim())
}

/// Computes the exact rebase delta and dry-run entity/block/cordon/camera counts without cloning `map`.
pub fn preview_smart_rebase(map: &Map, mode: RebaseTargetMode) -> Result<RebasePlan, String> {
    preview_smart_rebase_readonly(map, mode)
}

/// Loads a Source `.nav` file (v16/sub0) and verifies spawn/objective connectivity against `map`.
pub fn verify_nav_file_offlock(
    nav_path: &Path,
    map: &Map,
) -> Result<NavVerificationReport, String> {
    let nav = read_nav_file(nav_path)
        .map_err(|e| format!("failed to read nav file `{}`: {e}", nav_path.display()))?;
    Ok(verify_nav_mesh_for_map(&nav, map))
}

/// Discovers a local Empires Dedicated Server installation without modifying any files.
pub fn discover_dedicated_server_summary(
    explicit_dir: Option<&Path>,
) -> Option<DedicatedServerInstall> {
    discover_dedicated_server(explicit_dir)
}

/// Atomically stages `.bsp` (plus optional `.nav`/`.cfg`/overview) into an isolated server overlay.
pub fn deploy_isolated_server_offlock(
    req: &IsolatedDeployRequest,
) -> Result<IsolatedDeployResult, String> {
    stage_isolated_server_deploy(req)
        .map_err(|e| format!("isolated server deploy `{}` failed: {e}", req.map_name))
}

/// Runs an isolated, shell-free `srcds` bot-smoke check with strict timeout and cleanup.
pub fn run_isolated_bot_smoke_offlock(req: &BotSmokeRequest) -> Result<BotSmokeReport, String> {
    run_isolated_bot_smoke(req)
        .map_err(|e| format!("isolated bot smoke `{}` failed: {e}", req.map_name))
}

/// Like [`run_isolated_bot_smoke_offlock`], aborting `srcds` promptly when `cancel` turns true.
pub fn run_isolated_bot_smoke_offlock_cancellable(
    req: &BotSmokeRequest,
    cancel: &AtomicBool,
) -> Result<BotSmokeReport, String> {
    run_isolated_bot_smoke_cancellable(req, cancel)
        .map_err(|e| format!("isolated bot smoke `{}` failed: {e}", req.map_name))
}
