//! VIS-helper generators (`func_viscluster`, `TOOLS/TOOLSHINT` sky plane, buried mountain cores).

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_stitch::{collect_disp_snaps, sample_displacement_height_at};
use crate::geometry::Aabb;
use crate::hill_blockers::{
    HILL_CORE_PREFIX as CORE_PREFIX, HILL_HINT_NAME as HINT_PLANE_ID, plan_map_hills,
};
use crate::model::{Block, Entity, Map};
use crate::skybox_ring_geom::{finite_or, is_skybox_ring_block, snap_down_16, snap_up_16};

pub(crate) const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
pub(crate) const TOOL_HINT: &str = "TOOLS/TOOLSHINT";
pub(crate) const TOOL_SKIP: &str = "TOOLS/TOOLSSKIP";
pub(crate) const TOOL_TRIGGER: &str = "TOOLS/TOOLSTRIGGER";
const MIN_CORE_RISE_HU: f64 = 256.0;
const CORE_BURY_DEPTH_HU: f64 = 128.0;

/// Configuration for [`plan_vis_helpers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisHelperConfig {
    pub include_mountain_cores: bool,
    pub include_hint_plane: bool,
    pub include_visclusters: bool,
    pub viscluster_max_span_hu: f64,
    pub viscluster_max_entities: usize,
}

impl Default for VisHelperConfig {
    fn default() -> Self {
        Self {
            include_mountain_cores: true,
            include_hint_plane: true,
            include_visclusters: true,
            viscluster_max_span_hu: 8192.0,
            viscluster_max_entities: 16,
        }
    }
}

/// Generated non-mutating VIS helper geometry returned by [`plan_vis_helpers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisHelperPlan {
    pub mountain_cores: Vec<Block>,
    pub hint_plane: Option<Block>,
    pub visclusters: Vec<Entity>,
    pub hint_z: Option<f64>,
}

/// Plans buried `TOOLS/TOOLSNODRAW` mountain cores, a horizontal `TOOLS/TOOLSHINT` sky plane,
/// and upper-air `func_viscluster` brush entities strictly above the hint plane.
pub fn plan_vis_helpers(map: &Map, cfg: &VisHelperConfig) -> VisHelperPlan {
    if let Some(hills) = plan_map_hills(map) {
        return VisHelperPlan {
            mountain_cores: if cfg.include_mountain_cores {
                hills.cores
            } else {
                Vec::new()
            },
            hint_plane: cfg.include_hint_plane.then_some(hills.hint),
            visclusters: Vec::from_iter(cfg.include_visclusters.then_some(hills.sky)),
            hint_z: cfg.include_hint_plane.then_some(hills.plane_z),
        };
    }
    let playable: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| {
            !is_skybox_ring_block(b) && !b.id.starts_with(CORE_PREFIX) && b.id != HINT_PLANE_ID
        })
        .collect();
    let Some((w_min, w_max)) = collect_bounds(&playable) else {
        return VisHelperPlan {
            mountain_cores: Vec::new(),
            hint_plane: None,
            visclusters: Vec::new(),
            hint_z: None,
        };
    };
    let mountain_cores = if cfg.include_mountain_cores {
        build_mountain_cores(&playable)
    } else {
        Vec::new()
    };
    let max_content_z = compute_max_content_z(&playable, map);
    let sky_ceil_z = find_sky_ceiling_bottom_z(&playable, max_content_z);
    let (hint_plane, hint_z) = if cfg.include_hint_plane {
        build_hint_plane(w_min, w_max, max_content_z, sky_ceil_z)
    } else {
        (None, None)
    };
    let visclusters = if cfg.include_visclusters {
        let vis_bot_z = hint_z
            .map(|z| z + 16.0)
            .unwrap_or_else(|| snap_up_16(max_content_z + 128.0));
        build_visclusters(
            w_min,
            w_max,
            vis_bot_z,
            sky_ceil_z.unwrap_or(vis_bot_z + 512.0),
            cfg,
        )
    } else {
        Vec::new()
    };
    VisHelperPlan {
        mountain_cores,
        hint_plane,
        visclusters,
        hint_z,
    }
}

fn build_mountain_cores(playable: &[&Block]) -> Vec<Block> {
    let disp_blocks: Vec<Block> = playable
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        .map(|b| (*b).clone())
        .collect();
    if disp_blocks.is_empty() {
        return Vec::new();
    }
    let snaps = collect_disp_snaps(&disp_blocks, None, None);
    let mut all_zs = Vec::new();
    let (mut mn, mut mx) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for s in &snaps {
        for &p in &s.positions {
            all_zs.push(p.z);
            mn = mn.min(p.truncate());
            mx = mx.max(p.truncate());
        }
    }
    if all_zs.is_empty() || !mn.is_finite() || !mx.is_finite() {
        return Vec::new();
    }
    all_zs.sort_by(f64::total_cmp);
    let baseline_z = all_zs[all_zs.len() / 5];
    let core_bot = snap_down_16(baseline_z);
    let span = mx - mn;
    let step = snap_up_16(
        (span.x.max(span.y) / 16.0)
            .clamp(128.0, 512.0)
            .max(span.x.max(span.y) / 24.0),
    );
    let nx = ((span.x / step).ceil() as usize).clamp(1, 24);
    let ny = ((span.y / step).ceil() as usize).clamp(1, 24);

    let mut cores = Vec::new();
    for iy in 0..ny {
        let y0 = snap_up_16(mn.y + iy as f64 * step);
        let y1 = snap_down_16((mn.y + (iy + 1) as f64 * step).min(mx.y));
        if y1 - y0 < 16.0 {
            continue;
        }
        for ix in 0..nx {
            let x0 = snap_up_16(mn.x + ix as f64 * step);
            let x1 = snap_down_16((mn.x + (ix + 1) as f64 * step).min(mx.x));
            if x1 - x0 < 16.0 {
                continue;
            }
            let (mut cell_min, mut cell_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for sy in 0..=4 {
                let y = y0 + (y1 - y0) * (sy as f64 * 0.25);
                for sx in 0..=4 {
                    let x = x0 + (x1 - x0) * (sx as f64 * 0.25);
                    if let Some(z) = sample_displacement_height_at(&disp_blocks, x, y, None) {
                        cell_min = cell_min.min(z);
                        cell_max = cell_max.max(z);
                    }
                }
            }
            for s in &snaps {
                for &p in &s.positions {
                    if p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 {
                        cell_min = cell_min.min(p.z);
                        cell_max = cell_max.max(p.z);
                    }
                }
            }
            if !cell_min.is_finite() || cell_max - baseline_z < MIN_CORE_RISE_HU {
                continue;
            }
            let core_top = snap_down_16(cell_min - CORE_BURY_DEPTH_HU);
            if core_top < core_bot + 16.0 {
                continue;
            }
            let id = format!("{CORE_PREFIX}{}", cores.len());
            if let Ok(mut b) = Block::from_aabb(
                &id,
                DVec3::new(x0, y0, core_bot),
                DVec3::new(x1, y1, core_top),
                TOOL_NODRAW,
            ) {
                b.name = Some(id);
                cores.push(b);
            }
        }
    }
    cores
}

fn build_hint_plane(
    w_min: DVec3,
    w_max: DVec3,
    max_content_z: f64,
    sky_ceil_z: Option<f64>,
) -> (Option<Block>, Option<f64>) {
    let mut hz = snap_up_16(max_content_z + 128.0);
    if let Some(ceil_z) = sky_ceil_z {
        hz = hz.min(snap_down_16(ceil_z - 32.0));
        if hz <= w_min.z + 16.0 || hz <= max_content_z || hz + 16.0 > ceil_z {
            return (None, None);
        }
    }
    let (x0, x1) = (snap_up_16(w_min.x + 16.0), snap_down_16(w_max.x - 16.0));
    let (y0, y1) = (snap_up_16(w_min.y + 16.0), snap_down_16(w_max.y - 16.0));
    if x1 - x0 < 16.0 || y1 - y0 < 16.0 {
        return (None, None);
    }
    let Ok(mut blk) = Block::from_aabb(
        HINT_PLANE_ID,
        DVec3::new(x0, y0, hz),
        DVec3::new(x1, y1, hz + 16.0),
        TOOL_SKIP,
    ) else {
        return (None, None);
    };
    blk.name = Some(HINT_PLANE_ID.to_owned());
    // Exact Source VIS rule: bottom face (`-Z`) is TOOLSHINT, remaining 5 faces are TOOLSSKIP.
    for face in &mut blk.faces {
        face.material = if face.plane.normal.z < -0.5 {
            TOOL_HINT
        } else {
            TOOL_SKIP
        }
        .to_owned();
    }
    (Some(blk), Some(hz))
}

fn build_visclusters(
    w_min: DVec3,
    w_max: DVec3,
    bot_z: f64,
    top_z: f64,
    cfg: &VisHelperConfig,
) -> Vec<Entity> {
    let (z0, z1) = (snap_up_16(bot_z), snap_down_16(top_z));
    let (x0, x1) = (snap_up_16(w_min.x + 16.0), snap_down_16(w_max.x - 16.0));
    let (y0, y1) = (snap_up_16(w_min.y + 16.0), snap_down_16(w_max.y - 16.0));
    if z1 - z0 < 16.0 || x1 - x0 < 16.0 || y1 - y0 < 16.0 {
        return Vec::new();
    }
    let max_span = finite_or(cfg.viscluster_max_span_hu, 8192.0).clamp(512.0, 16_384.0);
    let max_ents = cfg.viscluster_max_entities.clamp(1, 64);
    let mut nx = ((x1 - x0) / max_span).ceil().max(1.0) as usize;
    let mut ny = ((y1 - y0) / max_span).ceil().max(1.0) as usize;
    while nx * ny > max_ents {
        if nx >= ny && nx > 1 {
            nx -= 1;
        } else if ny > 1 {
            ny -= 1;
        } else {
            break;
        }
    }
    let (dx, dy) = ((x1 - x0) / nx as f64, (y1 - y0) / ny as f64);
    let mut out = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let (cy0, cy1) = (
            y0 + iy as f64 * dy,
            if iy + 1 == ny {
                y1
            } else {
                y0 + (iy + 1) as f64 * dy
            },
        );
        for ix in 0..nx {
            let (cx0, cx1) = (
                x0 + ix as f64 * dx,
                if ix + 1 == nx {
                    x1
                } else {
                    x0 + (ix + 1) as f64 * dx
                },
            );
            let id = format!("vis_cluster_{ix}_{iy}");
            if let Ok(mut b) = Block::from_aabb(
                &id,
                DVec3::new(cx0, cy0, z0),
                DVec3::new(cx1, cy1, z1),
                TOOL_TRIGGER,
            ) {
                b.name = Some(id.clone());
                out.push(Entity::brush(&id, "func_viscluster", vec![b]).with_name(id));
            }
        }
    }
    out
}

/// Whether `zone` is a `func_viscluster` that holds a part of `water`.
///
/// `vvis` loses the distance to water that lies in such a zone, and the game then never draws it.
pub fn vis_zone_holds_water(zone: &Entity, water: &Aabb) -> bool {
    zone.classname.eq_ignore_ascii_case("func_viscluster")
        && zone.blocks.iter().any(|b| {
            b.bounds().is_ok_and(|a| {
                a.min.cmplt(water.max - 1.0).all() && a.max.cmpgt(water.min + 1.0).all()
            })
        })
}

/// Lifts every open-air zone above `water`, or drops it when no room is left below the sky.
///
/// Returns the IDs of the changed and the removed zones.
pub fn lift_vis_zones_above(map: &mut Map, water: &Aabb) -> (Vec<String>, Vec<String>) {
    let bottom = snap_up_16(water.max.z + 16.0);
    let (mut lifted, mut removed) = (Vec::new(), Vec::new());
    map.entities.retain_mut(|zone| {
        if !vis_zone_holds_water(zone, water) {
            return true;
        }
        zone.blocks.retain_mut(|block| {
            let Ok(a) = block.bounds() else { return true };
            if a.min.z >= bottom {
                return true;
            }
            let floor = DVec3::new(a.min.x, a.min.y, bottom);
            let Ok(raised) = Block::from_aabb(&block.id, floor, a.max, TOOL_TRIGGER) else {
                return false;
            };
            block.faces = raised.faces;
            a.max.z - bottom >= 16.0
        });
        let ids = if zone.blocks.is_empty() {
            &mut removed
        } else {
            &mut lifted
        };
        ids.push(zone.id.clone());
        !zone.blocks.is_empty()
    });
    (lifted, removed)
}

fn compute_max_content_z(playable: &[&Block], map: &Map) -> f64 {
    let mut max_z = f64::NEG_INFINITY;
    let disps: Vec<Block> = playable
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        .map(|b| (*b).clone())
        .collect();
    if !disps.is_empty() {
        for s in collect_disp_snaps(&disps, None, None) {
            for &p in &s.positions {
                max_z = max_z.max(p.z);
            }
        }
    }
    for b in playable {
        if !b.faces.iter().all(|f| is_tool_skybox(&f.material))
            && let Ok(a) = b.bounds()
        {
            max_z = max_z.max(a.max.z);
        }
    }
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        let is_sky3d_tag = ent
            .properties
            .get(crate::skybox_ring::SKYBOX_RING_TAG_KEY)
            .is_some_and(|v| v == crate::skybox_ring::SKYBOX_RING_TAG_VAL);
        if is_sky3d_tag
            || matches!(cls.as_str(), "func_viscluster" | "func_precipitation")
            || is_non_spatial_or_atmo_entity(&cls)
        {
            continue;
        }
        for b in &ent.blocks {
            if !is_skybox_ring_block(b)
                && let Ok(a) = b.bounds()
            {
                max_z = max_z.max(a.max.z);
            }
        }
        if !ent.is_brush_entity()
            && let Some(origin) = ent.origin()
        {
            let clearance = if cls.starts_with("emp_building_")
                || matches!(
                    cls.as_str(),
                    "emp_imp_commander"
                        | "emp_nf_commander"
                        | "prop_static"
                        | "prop_dynamic"
                        | "prop_physics"
                ) {
                320.0
            } else {
                128.0
            };
            max_z = max_z.max(origin.z + clearance);
        }
    }
    if max_z.is_finite() { max_z } else { 256.0 }
}

pub(crate) fn is_non_spatial_or_atmo_entity(cls: &str) -> bool {
    matches!(
        cls,
        "sky_camera"
            | "light_environment"
            | "env_fog_controller"
            | "env_tonemap_controller"
            | "logic_auto"
            | "shadow_control"
            | "env_sun"
            | "env_soundscape"
            | "emp_info_map_overview"
    )
}

pub(crate) fn find_sky_ceiling_bottom_z(playable: &[&Block], _min_height: f64) -> Option<f64> {
    let (w_min, w_max) = collect_bounds(playable)?;
    let (span_x, span_y) = (w_max.x - w_min.x, w_max.y - w_min.y);
    let non_sky: Vec<&Block> = playable
        .iter()
        .copied()
        .filter(|b| !b.faces.iter().all(|f| is_tool_skybox(&f.material)))
        .collect();
    let ref_center_z =
        collect_bounds(&non_sky).map_or((w_min.z + w_max.z) * 0.5, |(lo, hi)| (lo.z + hi.z) * 0.5);
    playable
        .iter()
        .filter(|b| b.faces.iter().all(|f| is_tool_skybox(&f.material)))
        .filter_map(|b| b.bounds().ok())
        .filter(|a| {
            let sz = a.size();
            sz.x >= span_x * 0.5 - 1e-3 && sz.y >= span_y * 0.5 - 1e-3 && a.min.z > ref_center_z
        })
        .map(|a| a.min.z)
        .reduce(f64::min)
}

fn collect_bounds(blocks: &[&Block]) -> Option<(DVec3, DVec3)> {
    let (mut mn, mut mx) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    let mut any = false;
    for b in blocks {
        if let Ok(a) = b.bounds() {
            mn = mn.min(a.min);
            mx = mx.max(a.max);
            any = true;
        }
    }
    (any && mn.is_finite() && mx.is_finite()).then_some((mn, mx))
}

pub(crate) fn is_tool_skybox(mat: &str) -> bool {
    mat.trim().to_ascii_lowercase().contains("toolsskybox")
}

pub(crate) fn is_tool_material(mat: &str) -> bool {
    mat.trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
        .starts_with("tools/")
}
