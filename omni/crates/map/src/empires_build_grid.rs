//! Pure-Rust Empires 2.39 commander build-grid (`0x4600402B`), build-area & vehicle-slope
//! heatmaps, roof-exploit detector, and clearance gauge evaluator (`Paket 6.1b`).

use core::f64::consts::FRAC_PI_4;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_road_bench::slope_deg;
use crate::disp_water::EMPIRES_TANK_SAFE_FORD_DEPTH_HU;
use crate::empires_build_scene::BuildScene;
pub use crate::empires_build_specs::{
    EmpBuildingKind, EmpBuildingSpec, EmpFaction, PLACEMENT_LIFT_HU, PLACEMENT_MAX_DROP_HU,
    emp_building_spec,
};
use crate::empires_rules::CheckContext;
use crate::geometry::Aabb;
use crate::model::Map;
use crate::scale_gauges::GaugeClearanceStatus;

/// Empires `EmpBuildingPlacementRules::GetAllObstructions` trace mask:
/// `MASK_SHOT (0x46004003) | CONTENTS_GRATE (0x8) | CONTENTS_WATER (0x20) = 0x4600402B`.
/// Strictly excludes `CONTENTS_PLAYERCLIP (0x10000)`.
pub const EMPIRES_BUILD_TRACE_MASK: u32 = 0x4600_402B;

/// Ground steeper than this gets the reason "slope" instead of "step". The game itself only looks
/// at heights.
const SLOPE_REASON_NORMAL_Z: f64 = 0.94;
const WATER_SUBMERSION_TOLERANCE_HU: f64 = 0.5;
const REFINERY_RESOURCE_SNAP_RADIUS_HU: f64 = 280.0;
const REFINERY_OCCUPIED_RADIUS_HU: f64 = 240.0;
const ROOF_MIN_ELEVATION_HU: f64 = 96.0;
const ROOF_MIN_SPAN_HU: f64 = 144.0;
const ROOF_RESTRICT_HEADROOM_HU: f64 = 128.0;
const HEATMAP_MAX_SAMPLES: usize = 900;
const VEHICLE_FULL_SPEED_DEG: f64 = 20.0;
const VEHICLE_MAX_CLIMB_DEG: f64 = 28.0;
const EPS: f64 = 1e-6;

/// Reason a candidate commander building placement failed (or `None` when buildable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuildBlockReason {
    None,
    NoSurface,
    CommRestricted,
    ClipBlocked,
    WaterBlocked,
    SlopeTooSteep,
    RingDropExceeded,
    RingRiseExceeded,
    ObstacleBlocked,
    MissingResourceNode,
    ResourceNodeOccupied,
}

/// Result of evaluating one candidate building placement under trace mask `0x4600402B`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BuildSiteEval {
    pub fits: bool,
    pub ground_z: f64,
    pub min_normal_z: f64,
    pub max_ring_drop_hu: f64,
    pub max_ring_rise_hu: f64,
    pub reason: BuildBlockReason,
}

/// Single interactive heatmap tile (`0 = pass`, `1 = caution/slope`, `2 = blocked/steep`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeatmapSample {
    pub pos: [f64; 3],
    pub half_extent_hu: f32,
    pub class: u8,
}

/// Elevated flat roof surface lacking an `emp_comm_restrict` volume where buildings fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoofExploitHit {
    pub block_id: String,
    pub roof_min: [f64; 3],
    pub roof_max: [f64; 3],
    pub buildable_kinds: Vec<EmpBuildingKind>,
}

/// Vehicle / infantry clearance profile for [`evaluate_clearance_at`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClearanceVehicleProfile {
    Infantry,
    Apc,
    HeavyTank,
    Commander,
}

/// Result of probing corridor width, headroom, and ground slope with [`evaluate_clearance_at`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClearanceGaugeResult {
    pub status: GaugeClearanceStatus,
    pub clear_width_hu: f64,
    pub clear_height_hu: f64,
    pub slope_deg: f64,
}

/// Evaluates whether `(faction, kind)` can be placed at `(x, y)` under Empires trace mask `0x4600402B`.
pub fn evaluate_build_site_0x4600402b(
    map: &Map,
    ctx: &CheckContext,
    faction: EmpFaction,
    kind: EmpBuildingKind,
    x: f64,
    y: f64,
) -> BuildSiteEval {
    let scene = BuildScene::from_map(map, ctx);
    eval_site_in_scene(&scene, faction, kind, x, y)
}

/// Computes an adaptive commander buildability heatmap (`<= 900` samples) over playable XY bounds.
pub fn compute_commander_build_heatmap(
    map: &Map,
    ctx: &CheckContext,
    faction: EmpFaction,
    kind: EmpBuildingKind,
) -> Vec<HeatmapSample> {
    let scene = BuildScene::from_map(map, ctx);
    let Some((lo, hi)) = scene.playable_bounds_xy() else {
        return Vec::new();
    };
    let (xs, ys, half_extent_hu) = adaptive_grid_axes(lo, hi);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            let eval = eval_site_in_scene(&scene, faction, kind, x, y);
            if eval.reason == BuildBlockReason::NoSurface {
                continue;
            }
            let class = if eval.fits {
                0
            } else if matches!(
                eval.reason,
                BuildBlockReason::SlopeTooSteep
                    | BuildBlockReason::RingDropExceeded
                    | BuildBlockReason::RingRiseExceeded
            ) {
                1
            } else {
                2
            };
            out.push(HeatmapSample {
                pos: [x, y, eval.ground_z],
                half_extent_hu,
                class,
            });
        }
    }
    out
}

/// Computes an adaptive vehicle-slope heatmap (`0 <= 20°`, `1 = 20..=28°`, `2 > 28°` or water `> 48 HU`).
pub fn compute_vehicle_slope_heatmap(map: &Map) -> Vec<HeatmapSample> {
    let scene = BuildScene::from_map(map, &CheckContext::default());
    let Some((lo, hi)) = scene.playable_bounds_xy() else {
        return Vec::new();
    };
    let (xs, ys, half_extent_hu) = adaptive_grid_axes(lo, hi);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            let Some((z, normal, _)) = scene.sample_surface(x, y, None) else {
                continue;
            };
            let slope = slope_deg(normal);
            let water_depth = scene
                .water_surface_at(x, y)
                .map_or(0.0, |wz| (wz - z).max(0.0));
            let class =
                if slope > VEHICLE_MAX_CLIMB_DEG || water_depth > EMPIRES_TANK_SAFE_FORD_DEPTH_HU {
                    2
                } else if slope > VEHICLE_FULL_SPEED_DEG {
                    1
                } else {
                    0
                };
            out.push(HeatmapSample {
                pos: [x, y, z],
                half_extent_hu,
                class,
            });
        }
    }
    out
}

/// Detects elevated non-tool solid flat roofs lacking an `emp_comm_restrict` volume where
/// an MG Turret, Armory, or Barracks passes `0x4600402B` placement at the roof center.
pub fn find_unrestricted_buildable_roofs(map: &Map, ctx: &CheckContext) -> Vec<RoofExploitHit> {
    let scene = BuildScene::from_map(map, ctx);
    let base_floor_z = scene.base_floor_z();
    let world_area = scene
        .playable_bounds_xy()
        .map_or(0.0, |(lo, hi)| (hi.x - lo.x) * (hi.y - lo.y));
    let roof_kinds = [
        EmpBuildingKind::MgTurret,
        EmpBuildingKind::Armory,
        EmpBuildingKind::Barracks,
    ];
    let mut hits = Vec::new();
    for (bi, brush) in scene.solid_brushes.iter().enumerate() {
        let Some((top_z, top_aabb)) = brush.flat_top_non_tool else {
            continue;
        };
        let span_x = top_aabb.max.x - top_aabb.min.x;
        let span_y = top_aabb.max.y - top_aabb.min.y;
        if span_x < ROOF_MIN_SPAN_HU - EPS || span_y < ROOF_MIN_SPAN_HU - EPS {
            continue;
        }
        // (a) Skip base floor slabs and giant slabs covering >= 35% of playable XY area.
        if top_z <= base_floor_z + EPS || (world_area > EPS && span_x * span_y >= 0.35 * world_area)
        {
            continue;
        }
        let cx = (top_aabb.min.x + top_aabb.max.x) * 0.5;
        let cy = (top_aabb.min.y + top_aabb.max.y) * 0.5;
        let (hx, hy) = (span_x * 0.5, span_y * 0.5);
        // (b) Require either an interior space >= 64 HU beneath roof_min.z or a >= 96 HU drop
        // on at least 2 of 4 local perimeter samples outside this block.
        let has_interior_below = scene
            .sample_surface_excluding(cx, cy, Some(top_aabb.min.z), Some(bi))
            .is_some_and(|(under_z, _, _)| top_aabb.min.z - under_z >= 64.0 - EPS);
        let perimeter_drops = [
            (cx - (hx + 48.0), cy),
            (cx + (hx + 48.0), cy),
            (cx, cy - (hy + 48.0)),
            (cx, cy + (hy + 48.0)),
        ]
        .into_iter()
        .filter(|&(px, py)| {
            scene
                .sample_surface_excluding(px, py, None, Some(bi))
                .is_some_and(|(gz, _, _)| top_z - gz >= ROOF_MIN_ELEVATION_HU - EPS)
        })
        .count();
        if !has_interior_below && perimeter_drops < 2 {
            continue;
        }
        if scene.comm_restrict_covers_point(cx, cy, top_z - 1.0, top_z + ROOF_RESTRICT_HEADROOM_HU)
        {
            continue;
        }
        let mut buildable_kinds = Vec::new();
        for kind in roof_kinds {
            if eval_site_in_scene(&scene, EmpFaction::Be, kind, cx, cy).fits
                || eval_site_in_scene(&scene, EmpFaction::Nf, kind, cx, cy).fits
            {
                buildable_kinds.push(kind);
            }
        }
        if !buildable_kinds.is_empty() {
            hits.push(RoofExploitHit {
                block_id: brush.block_id.clone(),
                roof_min: [top_aabb.min.x, top_aabb.min.y, top_z],
                roof_max: [top_aabb.max.x, top_aabb.max.y, top_z],
                buildable_kinds,
            });
        }
    }
    hits.sort_by(|a, b| a.block_id.cmp(&b.block_id));
    hits
}

/// Probes lateral width clearance, vertical headroom, and ground slope at `origin` along `forward_xy`.
pub fn evaluate_clearance_at(
    map: &Map,
    ctx: &CheckContext,
    profile: ClearanceVehicleProfile,
    origin: [f64; 3],
    forward_xy: [f64; 2],
) -> ClearanceGaugeResult {
    let (body_w, body_h, req_w, req_h, max_slope): (f64, f64, f64, f64, f64) = match profile {
        ClearanceVehicleProfile::Infantry => (32.0, 72.0, 48.0, 80.0, 45.0),
        ClearanceVehicleProfile::Apc => (144.0, 104.0, 160.0, 120.0, 28.0),
        ClearanceVehicleProfile::HeavyTank => (216.0, 128.0, 232.0, 144.0, 28.0),
        ClearanceVehicleProfile::Commander => (240.0, 176.0, 256.0, 192.0, 24.0),
    };
    let orig = DVec3::from_array(origin);
    if !orig.is_finite() {
        return ClearanceGaugeResult {
            status: GaugeClearanceStatus::Blocked,
            clear_width_hu: 0.0,
            clear_height_hu: 0.0,
            slope_deg: 0.0,
        };
    }
    let scene = BuildScene::from_map(map, ctx);
    let raw_fwd = DVec2::from_array(forward_xy);
    let fwd = if raw_fwd.is_finite() && raw_fwd.length_squared() > 1e-12 {
        raw_fwd.normalize()
    } else {
        DVec2::X
    };
    let right = DVec3::new(-fwd.y, fwd.x, 0.0);
    let max_side = (req_w * 2.0).max(512.0);
    let max_up = (req_h * 4.0).max(512.0);

    let probe_zs = [orig.z + 16.0, orig.z + body_h * 0.75];
    let mut clear_left = max_side;
    let mut clear_right = max_side;
    for pz in probe_zs {
        let p = DVec3::new(orig.x, orig.y, pz);
        clear_right = clear_right.min(scene.ray_cast_distance(p, right, max_side));
        clear_left = clear_left.min(scene.ray_cast_distance(p, -right, max_side));
    }
    let clear_width_hu = clear_left + clear_right;
    let clear_height_hu =
        4.0 + scene.ray_cast_distance(orig + DVec3::new(0.0, 0.0, 4.0), DVec3::Z, max_up);
    let slope = scene
        .sample_surface(orig.x, orig.y, Some(orig.z + 32.0))
        .map_or(0.0, |(_, n, _)| slope_deg(n));

    let status = if clear_width_hu + EPS < body_w
        || clear_height_hu + EPS < body_h
        || slope > max_slope + EPS
    {
        GaugeClearanceStatus::Blocked
    } else if clear_width_hu + EPS < req_w || clear_height_hu + EPS < req_h {
        GaugeClearanceStatus::Tight
    } else {
        GaugeClearanceStatus::Pass
    };
    ClearanceGaugeResult {
        status,
        clear_width_hu,
        clear_height_hu,
        slope_deg: slope,
    }
}

pub(crate) fn eval_site_in_scene(
    scene: &BuildScene,
    faction: EmpFaction,
    kind: EmpBuildingKind,
    x: f64,
    y: f64,
) -> BuildSiteEval {
    let spec = emp_building_spec(faction, kind);
    let empty = BuildSiteEval {
        fits: false,
        ground_z: 0.0,
        min_normal_z: 0.0,
        max_ring_drop_hu: 0.0,
        max_ring_rise_hu: 0.0,
        reason: BuildBlockReason::NoSurface,
    };
    if !x.is_finite() || !y.is_finite() {
        return empty;
    }
    let Some((center_z, center_n, center_brush_idx)) = scene.sample_surface(x, y, None) else {
        return empty;
    };
    let center_xy = DVec2::new(x, y);
    // The game finds the spot with a small box, which rests on the highest ground below it.
    let ground_z = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .filter_map(|(sx, sy)| {
            scene.sample_surface(
                x + sx * PLACEMENT_LIFT_HU,
                y + sy * PLACEMENT_LIFT_HU,
                Some(center_z + 2.0 * PLACEMENT_LIFT_HU),
            )
        })
        .fold(center_z, |z, (corner_z, _, _)| z.max(corner_z));
    let r = spec.collision_radius_hu;
    let mut min_nz = center_n.z;
    let mut max_drop = 0.0f64;
    let mut max_rise = 0.0f64;
    let mut submerged = scene
        .water_surface_at(x, y)
        .is_some_and(|wz| wz > ground_z + WATER_SUBMERSION_TOLERANCE_HU);

    for i in 0..8 {
        let p = center_xy + DVec2::from_angle(f64::from(i) * FRAC_PI_4) * r;
        let Some((rz, rn, _)) = scene.sample_surface(p.x, p.y, None) else {
            return BuildSiteEval {
                fits: false,
                ground_z,
                min_normal_z: min_nz,
                max_ring_drop_hu: max_drop,
                max_ring_rise_hu: max_rise,
                reason: BuildBlockReason::NoSurface,
            };
        };
        let dz = rz - ground_z;
        if dz < 0.0 {
            max_drop = max_drop.max(-dz);
        } else {
            max_rise = max_rise.max(dz);
        }
        min_nz = min_nz.min(rn.z);
        if scene
            .water_surface_at(p.x, p.y)
            .is_some_and(|wz| wz > rz + WATER_SUBMERSION_TOLERANCE_HU)
        {
            submerged = true;
        }
    }

    let highest_z = scene.highest_disp_z(center_xy, r);
    max_rise = max_rise.max(highest_z - ground_z);

    let footprint_box = footprint(faction, kind, center_xy, ground_z);
    let restrict_box = Aabb {
        min: footprint_box.min.with_z(ground_z),
        max: footprint_box.max,
    };

    // A refinery stands on its resource point, the game does not look at the ground there.
    let max_drop_limit = PLACEMENT_MAX_DROP_HU - PLACEMENT_LIFT_HU;
    let uneven = !spec.requires_resource_node
        && (max_drop > max_drop_limit + EPS || max_rise > spec.ground_lift_hu + EPS);
    let reason = if BuildScene::any_brush_hits(&scene.comm_restricts, restrict_box, None) {
        BuildBlockReason::CommRestricted
    } else if BuildScene::any_brush_hits(&scene.clip_blockers, footprint_box, None) {
        BuildBlockReason::ClipBlocked
    } else if submerged {
        BuildBlockReason::WaterBlocked
    } else if uneven && min_nz + EPS < SLOPE_REASON_NORMAL_Z {
        BuildBlockReason::SlopeTooSteep
    } else if uneven && max_drop > max_drop_limit + EPS {
        BuildBlockReason::RingDropExceeded
    } else if uneven {
        BuildBlockReason::RingRiseExceeded
    } else if BuildScene::any_brush_hits(&scene.solid_brushes, footprint_box, center_brush_idx)
        || scene.any_prop_hits(footprint_box)
        // A refinery on a taken resource point gets its own, clearer reason below.
        || (!spec.requires_resource_node && scene.any_building_hits(footprint_box))
    {
        BuildBlockReason::ObstacleBlocked
    } else if spec.requires_resource_node {
        check_refinery_resource_node(scene, center_xy)
    } else {
        BuildBlockReason::None
    };

    BuildSiteEval {
        fits: reason == BuildBlockReason::None,
        ground_z,
        min_normal_z: min_nz,
        max_ring_drop_hu: max_drop,
        max_ring_rise_hu: max_rise,
        reason,
    }
}

/// The upright box the game sweeps to find obstacles. It does not turn with the building.
pub(crate) fn footprint(
    faction: EmpFaction,
    kind: EmpBuildingKind,
    at: DVec2,
    ground_z: f64,
) -> Aabb {
    let spec = emp_building_spec(faction, kind);
    let low = at.extend(ground_z + spec.ground_lift_hu);
    let r = spec.collision_radius_hu;
    Aabb {
        min: low - DVec3::new(r, r, 0.0),
        max: low + DVec3::new(r, r, spec.collision_height_hu),
    }
}

fn check_refinery_resource_node(scene: &BuildScene, site_xy: DVec2) -> BuildBlockReason {
    let mut found_node = false;
    for &node_xy in &scene.resource_nodes {
        if node_xy.distance(site_xy) <= REFINERY_RESOURCE_SNAP_RADIUS_HU + EPS {
            found_node = true;
            let occupied = scene.existing_refineries.iter().any(|&r| {
                r.distance(node_xy) <= REFINERY_OCCUPIED_RADIUS_HU + EPS
                    || r.distance(site_xy) <= REFINERY_OCCUPIED_RADIUS_HU + EPS
            });
            if !occupied {
                return BuildBlockReason::None;
            }
        }
    }
    if found_node {
        BuildBlockReason::ResourceNodeOccupied
    } else {
        BuildBlockReason::MissingResourceNode
    }
}

fn adaptive_grid_axes(lo: DVec2, hi: DVec2) -> (Vec<f64>, Vec<f64>, f32) {
    let width = (hi.x - lo.x).max(1.0);
    let height = (hi.y - lo.y).max(1.0);
    let span = width.max(height);
    let mut step = (span / 28.0).clamp(96.0, 384.0);
    let est = (width / step).ceil() * (height / step).ceil();
    if est > HEATMAP_MAX_SAMPLES as f64 {
        step = ((width * height) / 860.0).sqrt().max(step);
    }
    let xs = sample_axis(lo.x, hi.x, step);
    let ys = sample_axis(lo.y, hi.y, step);
    (xs, ys, (step * 0.5) as f32)
}

fn sample_axis(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    if hi - lo <= step {
        return vec![(lo + hi) * 0.5];
    }
    let mut out = Vec::new();
    let mut v = lo + step * 0.5;
    while v < hi - EPS {
        out.push(v);
        v += step;
    }
    if out.is_empty() {
        out.push((lo + hi) * 0.5);
    }
    out
}
