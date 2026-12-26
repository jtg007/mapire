//! Pure-Rust spatial queries and compact domain query summaries for MCP `find`/`check` (`Paket 8.1`).
//!
//! Delegates geometry, tactics, economy, water, and rescue math to existing `omni-map` / catalog engines.

use glam::DVec2;
use omni_checks::CheckReport;
use omni_logic::{
    EmpiresSimScenario, IoAuditReport, IoSimResult, audit_io_logic, simulate_io_with_scenario,
};
use omni_map::{
    ArtilleryWeaponId, EmpBuildingKind, EmpFaction, Map, RushUnitClass, SpatialHit, SurfaceSample,
    SymmetryMode, analyze_artillery_range, analyze_map_economy, analyze_rush_timing,
    analyze_sightlines, analyze_walkability, analyze_water_ford_depths_in_map,
    block_has_displacement, compute_commander_build_heatmap, find_unrestricted_buildable_roofs,
    is_water_material, measure_map_symmetry, raycast_map, sample_map_surface,
};
use omni_source::compute_playable_bounds_excluding_skybox;
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::guardian::run_checks_with_grid;
use crate::rescue_rebase_73_ops::analyze_bsp_rescue_offlock;
use crate::session::Session;

const COS_45_DEG: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// Query mode selector for `find` (`search`, `raycast`, or `surface`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindMode {
    #[default]
    Search,
    Raycast,
    Surface,
}

/// Focus mode selector for `check`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckFocus {
    #[default]
    Rules,
    Terrain,
    Tactics,
    Economy,
    Io,
    Rescue,
    Optimization,
    All,
}

/// Compact displacement, elevation, slope, and water-ford summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainQuerySummary {
    pub displacements: usize,
    pub powers: [usize; 3],
    pub height_min: Option<f64>,
    pub height_max: Option<f64>,
    pub max_slope_deg: f64,
    pub avg_slope_deg: f64,
    pub walkable_pct: f64,
    pub water_volumes: usize,
    pub ford_shallow: usize,
    pub ford_caution: usize,
    pub ford_drown: usize,
    pub max_water_depth_hu: f64,
}

/// Compact Empires tactical buildability, rush, artillery, sightline, nav, and symmetry summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TacticsQuerySummary {
    pub buildable_cells: usize,
    pub total_build_cells: usize,
    pub roof_exploits: usize,
    pub rush_be_to_nf_s: Option<f64>,
    pub rush_nf_to_be_s: Option<f64>,
    pub arty_can_shell_base: bool,
    pub direct_sightlines: usize,
    pub bases_see_each_other: bool,
    pub vehicle_reachable_pct: f64,
    pub infantry_reachable_pct: f64,
    pub isolated_pockets: usize,
    pub symmetric: bool,
    pub unmatched_blocks: usize,
    pub unmatched_entities: usize,
}

/// Compact Empires resource-economy and tech-timing summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EconomyQuerySummary {
    pub be_res_s: f64,
    pub nf_res_s: f64,
    pub be_refineries: usize,
    pub nf_refineries: usize,
    pub total_nodes: usize,
    pub contested_nodes: usize,
    pub asymmetry_pct: f64,
    pub balanced: bool,
    pub be_vf_s: Option<f64>,
    pub nf_vf_s: Option<f64>,
    pub be_heavy_s: Option<f64>,
    pub nf_heavy_s: Option<f64>,
}

/// Compact BSP-Rescue defect count summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RescueQuerySummary {
    pub total_findings: usize,
    pub power4_count: usize,
    pub banned_props: usize,
    pub rockcliff_skin0: usize,
    pub micro_brushes: usize,
    pub degenerate_faces: usize,
    pub needs_farz_fix: bool,
    pub needs_sky_camera_sync: bool,
    pub stuck_spawns: usize,
}

impl Session {
    /// Casts a deterministic 3D ray against world solids, exact displacements, brush entities,
    /// and solid `prop_static` / `prop_dynamic` / `prop_dynamic_override` `.phy` hulls.
    pub fn raycast_map(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        max_dist_hu: f64,
        include_tools: bool,
    ) -> Result<Option<SpatialHit>, String> {
        raycast_map_offlock(self.map(), origin, dir, max_dist_hu, include_tools)
    }

    /// Samples floor height, normal, slope, water ford class, and ceiling clearance at `(x, y)`.
    pub fn sample_surface(
        &self,
        x: f64,
        y: f64,
        start_z: Option<f64>,
    ) -> Result<SurfaceSample, String> {
        sample_surface_offlock(self.map(), x, y, start_z)
    }

    /// Summarizes displacements (`[p2, p3, p4]`), height span, slopes, walkability, and water fords.
    pub fn terrain_query_summary(&self) -> TerrainQuerySummary {
        terrain_query_summary_offlock(self.map())
    }

    /// Summarizes buildability, roof exploits, BE<->NF rush time, artillery, sightlines,
    /// walkability reach, and Point-180 symmetry.
    pub fn tactics_query_summary(&self) -> TacticsQuerySummary {
        tactics_query_summary_offlock(self.map())
    }

    /// Summarizes BE vs NF resource economy, refineries, nodes, asymmetry, and tech timings.
    pub fn economy_query_summary(&self) -> EconomyQuerySummary {
        economy_query_summary_offlock(self.map())
    }

    /// Summarizes BSP-Rescue findings across all 7 defect classes.
    pub fn rescue_query_summary(&self) -> RescueQuerySummary {
        rescue_query_summary_offlock(self.map())
    }
}

/// Off-lock raycast against solids, displacements, brush entities, and all solid prop `.phy` hulls.
pub fn raycast_map_offlock(
    map: &Map,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist_hu: f64,
    include_tools: bool,
) -> Result<Option<SpatialHit>, String> {
    let phy_hulls = global_asset_catalog().collect_map_all_prop_phy_hulls(map);
    raycast_map(map, &phy_hulls, origin, dir, max_dist_hu, include_tools)
}

/// Off-lock vertical ground, water-ford, and ceiling-clearance sample.
pub fn sample_surface_offlock(
    map: &Map,
    x: f64,
    y: f64,
    start_z: Option<f64>,
) -> Result<SurfaceSample, String> {
    let phy_hulls = global_asset_catalog().collect_map_all_prop_phy_hulls(map);
    sample_map_surface(map, &phy_hulls, x, y, start_z)
}

/// Off-lock guardian rule checks (loads `.phy` hulls outside any `Session` lock).
pub fn run_checks_offlock(map: &Map, players: u32, structural_grid_hu: u32) -> CheckReport {
    run_checks_with_grid(map, players, structural_grid_hu)
}

/// Off-lock Source Entity I/O audit.
pub fn audit_io_logic_offlock(map: &Map) -> IoAuditReport {
    audit_io_logic(map)
}

/// Off-lock Empires discrete-event I/O simulation.
pub fn simulate_io_offlock(
    map: &Map,
    target: Option<&str>,
    output: Option<&str>,
    scenario: EmpiresSimScenario,
    max_time_s: f64,
) -> IoSimResult {
    simulate_io_with_scenario(map, target, output, scenario, max_time_s)
}

/// Off-lock displacement, elevation, slope, walkability, and water-ford summary.
pub fn terrain_query_summary_offlock(map: &Map) -> TerrainQuerySummary {
    let mut displacements = 0usize;
    let mut powers = [0usize; 3];
    let mut height_min: Option<f64> = None;
    let mut height_max: Option<f64> = None;
    let mut total_tris = 0usize;
    let mut walkable_tris = 0usize;
    let mut max_slope_deg = 0.0_f64;
    let mut slope_sum = 0.0_f64;

    for blk in &map.blocks {
        if !block_has_displacement(blk) || omni_map::is_skybox_ring_block(blk) {
            continue;
        }
        let Ok(rec) = blk.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            let Some(disp) = blk.faces[rf.face_index].displacement.as_deref() else {
                continue;
            };
            displacements += 1;
            if (2..=4).contains(&disp.power) {
                powers[(disp.power - 2) as usize] += 1;
            }
            let Some((pos, _)) = disp.eval_world_positions(&rf.vertices, rf.normal_out) else {
                continue;
            };
            for p in &pos {
                if p.z.is_finite() {
                    height_min = Some(height_min.map_or(p.z, |m| m.min(p.z)));
                    height_max = Some(height_max.map_or(p.z, |m| m.max(p.z)));
                }
            }
            let s = disp.side();
            let cells = s.saturating_sub(1);
            for r in 0..cells {
                for c in 0..cells {
                    let i0 = r * s + c;
                    let i1 = i0 + 1;
                    let i2 = i0 + s;
                    let i3 = i2 + 1;
                    for (a, b, d_idx) in [(i0, i2, i1), (i1, i2, i3)] {
                        let (p0, p1, p2) = (pos[a], pos[b], pos[d_idx]);
                        let mut n = (p1 - p0).cross(p2 - p0);
                        if n.length_squared() <= 1e-12 {
                            continue;
                        }
                        n = n.normalize();
                        if n.dot(rf.normal_out) < 0.0 {
                            n = -n;
                        }
                        let slope = DVec2::new(n.z.abs(), (n.x * n.x + n.y * n.y).sqrt())
                            .to_angle()
                            .to_degrees();
                        total_tris += 1;
                        if n.z >= COS_45_DEG {
                            walkable_tris += 1;
                        }
                        max_slope_deg = max_slope_deg.max(slope);
                        slope_sum += slope;
                    }
                }
            }
        }
    }

    let avg_slope_deg = if total_tris > 0 {
        slope_sum / total_tris as f64
    } else {
        0.0
    };
    let walkable_pct = if total_tris > 0 {
        (walkable_tris as f64 / total_tris as f64) * 100.0
    } else {
        0.0
    };
    let water_volumes = count_water_volumes(map);
    let water = (water_volumes > 0).then(|| analyze_water_ford_depths_in_map(map, 64.0));

    TerrainQuerySummary {
        displacements,
        powers,
        height_min,
        height_max,
        max_slope_deg,
        avg_slope_deg,
        walkable_pct,
        water_volumes,
        ford_shallow: water.as_ref().map_or(0, |w| w.shallow_count),
        ford_caution: water.as_ref().map_or(0, |w| w.caution_count),
        ford_drown: water.as_ref().map_or(0, |w| w.drown_count),
        max_water_depth_hu: water.as_ref().map_or(0.0, |w| w.max_depth_hu),
    }
}

/// Off-lock Empires tactical buildability, roof exploits, rush, artillery, sightlines, nav, and symmetry summary.
pub fn tactics_query_summary_offlock(map: &Map) -> TacticsQuerySummary {
    let ctx = global_asset_catalog().build_check_context_for_map(map);
    let heatmap =
        compute_commander_build_heatmap(map, &ctx, EmpFaction::Be, EmpBuildingKind::Barracks);
    let total_build_cells = heatmap.len();
    let buildable_cells = heatmap.iter().filter(|h| h.class == 0).count();
    let roof_exploits = find_unrestricted_buildable_roofs(map, &ctx).len();
    let rush = analyze_rush_timing(map, &ctx);
    let rush_be_to_nf_s = rush
        .timings
        .iter()
        .find(|t| t.unit == RushUnitClass::Jeep && t.target_label == "nf_base")
        .and_then(|t| t.be_seconds);
    let rush_nf_to_be_s = rush
        .timings
        .iter()
        .find(|t| t.unit == RushUnitClass::Jeep && t.target_label == "be_base")
        .and_then(|t| t.nf_seconds);
    let arty = analyze_artillery_range(map, &ctx, ArtilleryWeaponId::Medium, None);
    let sight = analyze_sightlines(map, &ctx);
    let walk = analyze_walkability(map, &ctx);
    let center_xy = compute_playable_bounds_excluding_skybox(map)
        .0
        .map(|b| {
            let c = b.center();
            [c.x, c.y]
        })
        .unwrap_or([0.0, 0.0]);
    let sym = measure_map_symmetry(map, SymmetryMode::Point180, center_xy);

    TacticsQuerySummary {
        buildable_cells,
        total_build_cells,
        roof_exploits,
        rush_be_to_nf_s,
        rush_nf_to_be_s,
        arty_can_shell_base: arty.can_shell_enemy_base,
        direct_sightlines: sight.longest_sightlines.iter().filter(|s| s.clear).count(),
        bases_see_each_other: sight.bases_see_each_other,
        vehicle_reachable_pct: walk.vehicle_reachable_pct,
        infantry_reachable_pct: walk.infantry_reachable_pct,
        isolated_pockets: walk.isolated_pockets,
        symmetric: sym.is_symmetric,
        unmatched_blocks: sym.unmatched_blocks,
        unmatched_entities: sym.unmatched_entities,
    }
}

/// Off-lock BE vs NF resource economy and tech-timing summary.
pub fn economy_query_summary_offlock(map: &Map) -> EconomyQuerySummary {
    let r = analyze_map_economy(map);
    EconomyQuerySummary {
        be_res_s: r.be.total_accessible_res_per_sec,
        nf_res_s: r.nf.total_accessible_res_per_sec,
        be_refineries: r.be.built_refineries,
        nf_refineries: r.nf.built_refineries,
        total_nodes: r.total_nodes,
        contested_nodes: r.contested_nodes,
        asymmetry_pct: r.res_asymmetry_pct,
        balanced: r.balanced,
        be_vf_s: r.be.vf_s,
        nf_vf_s: r.nf.vf_s,
        be_heavy_s: r.be.heavy_tank_s,
        nf_heavy_s: r.nf.heavy_tank_s,
    }
}

/// Off-lock BSP-Rescue defect count summary across all 7 classes.
pub fn rescue_query_summary_offlock(map: &Map) -> RescueQuerySummary {
    let (r, _) = analyze_bsp_rescue_offlock(map);
    RescueQuerySummary {
        total_findings: r.findings.len(),
        power4_count: r.power4_count,
        banned_props: r.banned_prop_ids.len(),
        rockcliff_skin0: r.rockcliff_skin0_ids.len(),
        micro_brushes: r.micro_brush_ids.len(),
        degenerate_faces: r.degenerate_face_count,
        needs_farz_fix: r.needs_farz_fix,
        needs_sky_camera_sync: r.needs_sky_camera_sync,
        stuck_spawns: r.stuck_spawn_ids.len(),
    }
}

fn count_water_volumes(map: &Map) -> usize {
    let world = map
        .blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| is_water_material(&f.material)))
        .count();
    let brush_ents = map
        .entities
        .iter()
        .filter(|e| e.is_brush_entity())
        .flat_map(|e| &e.blocks)
        .filter(|b| b.faces.iter().any(|f| is_water_material(&f.material)))
        .count();
    world + brush_ents
}
