//! Auto & hybrid VIS hill core planner, horizontal sky hint plane, and 1024-HU sectorized sky
//! `func_viscluster`s. Choke-point & manual polygon/curtain/X-Ray logic live in sibling modules.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::battlefield_area::{POINTS_HU, surface_points, terrain_of_battlefield};
use crate::csg::block_has_displacement;
use crate::hill_blockers::{
    HILL_CORE_PREFIX, HILL_HINT_NAME, HILL_SKY_PREFIX, HillArea, VIS_HELPER_TAG, merge, play_height,
};
use crate::map_opt_vis_choke::{
    best_plane_z, bsp_aligned_edges, hidden_pair_share, mark_existing_cores, plan_auto_choke_hints,
    solid_mask,
};
use crate::model::{Block, Entity, Map};
use crate::skybox_ring::SKYBOX_RING_TAG_KEY;
use crate::skybox_ring_geom::{is_skybox_ring_block, snap_down_16, snap_up_16};
use crate::vis_helpers::{
    TOOL_HINT, TOOL_NODRAW, TOOL_SKIP, TOOL_TRIGGER, find_sky_ceiling_bottom_z,
};

pub const MANUAL_HILL_CORE_PREFIX: &str = "manual_vis_core_";
pub const MANUAL_VIS_CORE_TAG: &str = "manual_vis_core";
pub const CHOKE_HINT_PREFIX: &str = "vis_choke_hint_";
pub const MANUAL_CHOKE_HINT_PREFIX: &str = "manual_vis_choke_";
pub const MANUAL_CHOKE_TAG: &str = "manual_vis_choke";

pub(crate) const CELL_HU: f64 = 256.0;
pub(crate) const BSP_GRID_HU: f64 = 1024.0;
pub(crate) const DEFAULT_COVER_HU: f64 = 32.0;
pub(crate) const NO_GROUND: (f64, f64) = (f64::NEG_INFINITY, f64::NEG_INFINITY);

/// How automatic VIS passes interact with user-drawn manual hill cores and choke curtains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisBuildMode {
    Auto,
    ManualOnly,
    #[default]
    Hybrid,
}

/// Configuration for the unified VIS pass (hill cores, sky hint plane, sector visclusters, chokes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisPassConfig {
    #[serde(default)]
    pub mode: VisBuildMode,
    #[serde(default)]
    pub plane_z_override: Option<f64>,
    #[serde(default = "default_cover_hu")]
    pub cover_hu: f64,
    #[serde(default = "default_true")]
    pub include_mountain_cores: bool,
    #[serde(default = "default_true")]
    pub include_sky_hint_plane: bool,
    #[serde(default = "default_true")]
    pub include_sector_visclusters: bool,
    #[serde(default = "default_sector_hu")]
    pub viscluster_sector_hu: f64,
    #[serde(default = "default_true")]
    pub include_auto_choke_hints: bool,
    #[serde(default = "default_choke_span")]
    pub max_choke_span_hu: f64,
    #[serde(default = "default_max_chokes")]
    pub max_auto_choke_hints: usize,
}

fn default_cover_hu() -> f64 {
    DEFAULT_COVER_HU
}
fn default_true() -> bool {
    true
}
fn default_sector_hu() -> f64 {
    4096.0
}
fn default_choke_span() -> f64 {
    2048.0
}
fn default_max_chokes() -> usize {
    12
}

impl Default for VisPassConfig {
    fn default() -> Self {
        Self {
            mode: VisBuildMode::Hybrid,
            plane_z_override: None,
            cover_hu: DEFAULT_COVER_HU,
            include_mountain_cores: true,
            include_sky_hint_plane: true,
            include_sector_visclusters: true,
            viscluster_sector_hu: 4096.0,
            include_auto_choke_hints: true,
            max_choke_span_hu: 2048.0,
            max_auto_choke_hints: 12,
        }
    }
}

/// Complete planned VIS geometry returned by [`plan_vis_pass`].
#[derive(Debug, Clone, PartialEq)]
pub struct VisPassPlan {
    pub cores: Vec<Block>,
    pub hint_plane: Option<Block>,
    pub choke_hints: Vec<Block>,
    pub visclusters: Vec<Entity>,
    pub plane_z: Option<f64>,
    pub hidden_pairs_pct: f64,
}

pub(crate) struct OptCells {
    pub first: DVec2,
    pub cols: usize,
    pub rows: usize,
    pub range: Vec<(f64, f64)>,
}

impl OptCells {
    pub(crate) fn bounds(
        &self,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        area: &HillArea,
    ) -> (DVec2, DVec2) {
        let at = |x: usize, y: usize| (self.first + DVec2::new(x as f64, y as f64)) * CELL_HU;
        (at(x0, y0).max(area.min), at(x1, y1).min(area.max))
    }

    pub(crate) fn cell_center(&self, x: usize, y: usize, area: &HillArea) -> DVec2 {
        let (a, b) = self.bounds(x, x + 1, y, y + 1, area);
        (a + b) * 0.5
    }
}

/// Returns `true` for either automatic (`vis_core_*`) or manual (`manual_vis_core_*`) hill cores.
pub fn is_vis_core_block(block: &Block) -> bool {
    block
        .name
        .as_deref()
        .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX) || n.starts_with(MANUAL_HILL_CORE_PREFIX))
}

/// Returns `true` for automatic or manual vertical choke-point hint curtains.
pub fn is_choke_hint_block(block: &Block) -> bool {
    block.name.as_deref().is_some_and(|n| {
        n.starts_with(CHOKE_HINT_PREFIX) || n.starts_with(MANUAL_CHOKE_HINT_PREFIX)
    })
}

/// Extracts playable displacement terrain cells and bounds for ANY map (Empires battlefield or custom).
pub(crate) fn collect_playable_terrain_cells(map: &Map) -> Option<(OptCells, HillArea)> {
    let (area, disp_blocks): (HillArea, Vec<&Block>) =
        if let Some((a, blocks)) = terrain_of_battlefield(map) {
            (a, blocks)
        } else {
            let disps: Vec<&Block> = map
                .blocks
                .iter()
                .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
                .collect();
            if disps.is_empty() {
                return None;
            }
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for b in &disps {
                if let Ok(bb) = b.bounds() {
                    lo = lo.min(bb.min);
                    hi = hi.max(bb.max);
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                return None;
            }
            let playable_refs: Vec<&Block> = map
                .blocks
                .iter()
                .filter(|b| !is_skybox_ring_block(b))
                .collect();
            let sky_z = find_sky_ceiling_bottom_z(&playable_refs, hi.z)
                .unwrap_or_else(|| snap_up_16(hi.z + 1024.0));
            let spawns: Vec<DVec3> = map
                .entities
                .iter()
                .filter(|e| !e.is_brush_entity())
                .filter_map(|e| e.origin())
                .filter(|p| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y)
                .collect();
            let play_z = if spawns.is_empty() {
                lo.z
            } else {
                play_height(&spawns)
            };
            let area = HillArea {
                min: lo.truncate(),
                max: hi.truncate(),
                bottom_z: snap_down_16(lo.z - 64.0),
                sky_z,
                play_z,
            };
            (area, disps)
        };

    let first = (area.min / CELL_HU).floor();
    let count = (area.max / CELL_HU).ceil() - first;
    if count.min_element() < 2.0 || count.max_element() > 256.0 {
        return None;
    }
    let (cols, rows) = (count.x as usize, count.y as usize);
    let mut cells = OptCells {
        first,
        cols,
        rows,
        range: vec![NO_GROUND; cols * rows],
    };
    for block in disp_blocks {
        surface_points(block, POINTS_HU, |p| {
            let q = (p.truncate() / CELL_HU - cells.first).floor();
            for (dx, dy) in [(0.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-1.0, -1.0)] {
                let c = DVec2::new(q.x + dx, q.y + dy);
                let edge = (c + 1.0) * CELL_HU + cells.first * CELL_HU;
                if (dx < 0.0 && p.x > edge.x + 1.0) || (dy < 0.0 && p.y > edge.y + 1.0) {
                    continue;
                }
                if c.x >= 0.0 && c.y >= 0.0 && c.x < cols as f64 && c.y < rows as f64 {
                    let slot = &mut cells.range[c.y as usize * cols + c.x as usize];
                    *slot = if *slot == NO_GROUND {
                        (p.z, p.z)
                    } else {
                        (slot.0.min(p.z), slot.1.max(p.z))
                    };
                }
            }
        });
    }
    Some((cells, area))
}

/// Evaluates `(effective_plane_z, hidden_valley_pairs_pct)` for the live plane slider & audit.
pub fn evaluate_vis_plane_benefit(map: &Map, plane_z_override: Option<f64>) -> Option<(f64, f64)> {
    let (cells, area) = collect_playable_terrain_cells(map)?;
    let (lo, hi) = (area.bottom_z + 64.0, area.sky_z - 128.0);
    if lo > hi {
        return None;
    }
    let plane_z = match plane_z_override.filter(|z| z.is_finite()) {
        Some(z) => snap_down_16(z).clamp(lo, hi),
        None => best_plane_z(&cells, &area, DEFAULT_COVER_HU)?,
    };
    let solid = solid_mask(&cells, plane_z, DEFAULT_COVER_HU);
    let share = hidden_pair_share(&cells, &solid, plane_z);
    Some((plane_z, (share * 100.0).clamp(0.0, 100.0)))
}

/// Plans hill cores, sky hint plane, sectorized upper-air `func_viscluster`s, and auto choke hints.
pub fn plan_vis_pass(map: &Map, cfg: &VisPassConfig) -> VisPassPlan {
    let Some((cells, area)) = collect_playable_terrain_cells(map) else {
        return VisPassPlan {
            cores: Vec::new(),
            hint_plane: None,
            choke_hints: Vec::new(),
            visclusters: Vec::new(),
            plane_z: None,
            hidden_pairs_pct: 0.0,
        };
    };
    let cover = if cfg.cover_hu.is_finite() {
        cfg.cover_hu.clamp(16.0, 256.0)
    } else {
        DEFAULT_COVER_HU
    };
    let manual_cores: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with(MANUAL_HILL_CORE_PREFIX))
        })
        .collect();
    let (lo, hi) = (area.bottom_z + 64.0, area.sky_z - 128.0);
    let plane_z = if lo > hi {
        None
    } else {
        match cfg.plane_z_override.filter(|z| z.is_finite()) {
            Some(z) => Some(snap_down_16(z).clamp(lo, hi)),
            None => best_plane_z(&cells, &area, cover).or_else(|| {
                manual_cores
                    .iter()
                    .filter_map(|b| b.bounds().ok().map(|bb| bb.max.z))
                    .reduce(f64::min)
            }),
        }
    };
    let Some(pz) = plane_z else {
        return VisPassPlan {
            cores: Vec::new(),
            hint_plane: None,
            choke_hints: Vec::new(),
            visclusters: Vec::new(),
            plane_z: None,
            hidden_pairs_pct: 0.0,
        };
    };

    let mut solid = solid_mask(&cells, pz, cover);
    let mut manual_mask = vec![false; cells.cols * cells.rows];
    if matches!(cfg.mode, VisBuildMode::Hybrid | VisBuildMode::ManualOnly) {
        mark_existing_cores(&cells, &area, &manual_cores, &mut manual_mask);
    }

    let mut cores = Vec::new();
    if cfg.include_mountain_cores && cfg.mode != VisBuildMode::ManualOnly {
        let auto_solid: Vec<bool> = solid
            .iter()
            .zip(manual_mask.iter())
            .map(|(&s, &m)| s && !m)
            .collect();
        for (i, (xs, ys)) in merge(auto_solid, cells.cols).into_iter().enumerate() {
            let (a, b) = cells.bounds(xs.start, xs.end, ys.start, ys.end, &area);
            if let Ok(mut blk) = Block::from_aabb(
                format!("{HILL_CORE_PREFIX}{i}"),
                a.extend(area.bottom_z),
                b.extend(pz),
                TOOL_NODRAW,
            ) {
                blk.name = Some(format!("{HILL_CORE_PREFIX}{i}"));
                cores.push(blk);
            }
        }
    }

    if cfg.mode == VisBuildMode::ManualOnly {
        solid = manual_mask;
    } else {
        for (s, m) in solid.iter_mut().zip(manual_mask.iter()) {
            *s |= *m;
        }
    }
    let hidden_pairs_pct = (hidden_pair_share(&cells, &solid, pz) * 100.0).clamp(0.0, 100.0);

    let hint_plane = if cfg.include_sky_hint_plane {
        build_sky_hint_block(&area, pz)
    } else {
        None
    };
    let choke_hints = if cfg.include_auto_choke_hints {
        plan_auto_choke_hints(&cells, &area, &solid, pz, cfg)
    } else {
        Vec::new()
    };
    let visclusters = if cfg.include_sector_visclusters {
        build_sectorized_sky_visclusters(map, &cells, &area, pz, cfg.viscluster_sector_hu)
    } else {
        Vec::new()
    };
    VisPassPlan {
        cores,
        hint_plane,
        choke_hints,
        visclusters,
        plane_z: Some(pz),
        hidden_pairs_pct,
    }
}

/// Builds a horizontal `TOOLSSKIP` brush with `-Z` face set to `TOOLSHINT` at `plane_z`.
pub fn build_sky_hint_block(area: &HillArea, plane_z: f64) -> Option<Block> {
    let mut hint = Block::from_aabb(
        HILL_HINT_NAME.to_owned(),
        area.min.extend(plane_z),
        area.max.extend(plane_z + 16.0),
        TOOL_SKIP,
    )
    .ok()?;
    hint.name = Some(HILL_HINT_NAME.to_owned());
    for face in &mut hint.faces {
        if face.plane.normal.z < -0.5 {
            face.material = TOOL_HINT.to_owned();
        }
    }
    Some(hint)
}

/// Splits upper-air `func_viscluster` into `1024-HU`-aligned sectors sparing elevated terrain/structures.
pub(crate) fn build_sectorized_sky_visclusters(
    map: &Map,
    cells: &OptCells,
    area: &HillArea,
    plane_z: f64,
    requested_sector_hu: f64,
) -> Vec<Entity> {
    let raw = if requested_sector_hu.is_finite() {
        requested_sector_hu.clamp(2048.0, 8192.0)
    } else {
        4096.0
    };
    let step = ((raw / BSP_GRID_HU).round().max(2.0)) * BSP_GRID_HU;
    let x_edges = bsp_aligned_edges(area.min.x, area.max.x, step);
    let y_edges = bsp_aligned_edges(area.min.y, area.max.y, step);
    let top_z = snap_down_16(area.sky_z - 64.0);

    let struct_tops: Vec<(DVec2, DVec2, f64)> = map
        .blocks
        .iter()
        .filter(|b| {
            !block_has_displacement(b)
                && !is_skybox_ring_block(b)
                && !is_vis_core_block(b)
                && !crate::hill_blockers::is_hidden_helper(b)
                && !b
                    .faces
                    .iter()
                    .all(|f| crate::vis_helpers::is_tool_skybox(&f.material))
        })
        .filter_map(|b| {
            b.bounds()
                .ok()
                .map(|bb| (bb.min.truncate(), bb.max.truncate(), bb.max.z))
        })
        .collect();

    let mut out = Vec::new();
    for (iy, wy) in y_edges.windows(2).enumerate() {
        for (ix, wx) in x_edges.windows(2).enumerate() {
            let (x0, x1) = (snap_up_16(wx[0]), snap_down_16(wx[1]));
            let (y0, y1) = (snap_up_16(wy[0]), snap_down_16(wy[1]));
            if x1 - x0 < 256.0 || y1 - y0 < 256.0 {
                continue;
            }
            let mut local_max_z = plane_z;
            for r in 0..cells.rows {
                for c in 0..cells.cols {
                    let high = cells.range[r * cells.cols + c].1;
                    if !high.is_finite() {
                        continue;
                    }
                    let ctr = cells.cell_center(c, r, area);
                    if ctr.x >= x0 && ctr.x <= x1 && ctr.y >= y0 && ctr.y <= y1 {
                        local_max_z = local_max_z.max(high);
                    }
                }
            }
            for &(smin, smax, sz) in &struct_tops {
                if smax.x >= x0 && smin.x <= x1 && smax.y >= y0 && smin.y <= y1 {
                    local_max_z = local_max_z.max(sz);
                }
            }
            let bot_z = snap_up_16((plane_z + 16.0).max(local_max_z + 128.0));
            if top_z - bot_z < 256.0 {
                continue;
            }
            let name = format!("{HILL_SKY_PREFIX}{ix}_{iy}");
            if let Ok(mut b) = Block::from_aabb(
                name.clone(),
                DVec3::new(x0, y0, bot_z),
                DVec3::new(x1, y1, top_z),
                TOOL_TRIGGER,
            ) {
                b.name = Some(name.clone());
                out.push(
                    Entity::brush(name.clone(), "func_viscluster", vec![b])
                        .with_name(name)
                        .with_property(SKYBOX_RING_TAG_KEY, VIS_HELPER_TAG),
                );
            }
        }
    }
    out
}
