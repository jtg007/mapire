//! Hidden blocks inside hills, so that the game does not draw what lies behind them.
//!
//! Terrain itself never blocks the view for VVIS. Three parts work together:
//!
//! 1. Solid blocks below the surface of every hill, all ending at the same height.
//! 2. One horizontal hint plane exactly at that height. The areas in the valleys end there, and no
//!    straight line can leave a valley upwards through the plane and come down through it again.
//! 3. One `func_viscluster` for the open air above, where everything sees everything anyway.
//!
//! Equal heights keep the number of areas small; every other height would multiply the work.

use std::ops::Range;

use glam::{DVec2, DVec3};

use crate::battlefield_area::{POINTS_HU, surface_points, terrain_of_battlefield};
use crate::boundary_wall::is_tall_clip_wall;
use crate::hill_limits::HILL_LIMIT_PREFIX;
use crate::model::{Block, Entity, Map};
use crate::skybox_ring::SKYBOX_RING_TAG_KEY;
use crate::vis_helpers::{TOOL_HINT, TOOL_NODRAW, TOOL_SKIP, TOOL_TRIGGER};

/// Name prefix of the blocks inside the hills.
pub const HILL_CORE_PREFIX: &str = "vis_core_";
/// Name of the hint plane.
pub const HILL_HINT_NAME: &str = "vis_hint_plane";
/// Name prefix of the volumes above the hint plane.
pub const HILL_SKY_PREFIX: &str = "vis_cluster_";
/// Marks everything that a new plan replaces.
pub const VIS_HELPER_TAG: &str = "vis_helper";

const CELL_HU: f64 = 256.0;
/// Ground that must remain above the blocks.
const COVER_HU: f64 = 32.0;
/// Room for a vehicle with its crew below the plane.
const MIN_HEADROOM_HU: f64 = 256.0;
/// A tree of this height is completely hidden behind a hill.
const TREE_HU: f64 = 512.0;
const PLANE_STEP_HU: f64 = 64.0;
/// Share of hidden pairs from which the blocks are worth their compile time ...
const MIN_BENEFIT: f64 = 0.06;
/// ... and how much more it takes per open area, because VVIS compares all of them.
const BENEFIT_PER_OPEN_AREA: f64 = 1.0 / 6000.0;
/// VBSP cuts the open space into areas of this size.
const AREA_HU: f64 = 1024.0;
/// Narrower blocks hide little and cost as much as large ones.
const MIN_BLOCK_CELLS: usize = 2;
/// Share of the map that may turn into hills before the blocks count as outdated.
const MAX_UNFILLED: f64 = 0.02;

/// Whether the editor hides `block` like the sky, because it would stand in front of the whole
/// landscape: tall invisible walls, limits on hills, hint planes and visibility volumes as wide as the map.
pub fn is_hidden_helper(block: &Block) -> bool {
    let only = |names: &[&str]| {
        !block.faces.is_empty()
            && block.faces.iter().all(|f| {
                let m = f.material.to_ascii_lowercase();
                names.iter().any(|n| m.ends_with(n))
            })
    };
    if block.name.as_deref().is_some_and(|n| {
        n.starts_with(HILL_LIMIT_PREFIX)
            || n.starts_with(HILL_SKY_PREFIX)
            || n == HILL_HINT_NAME
            || n.starts_with(crate::map_opt_vis::CHOKE_HINT_PREFIX)
            || n.starts_with("opt_occluder_")
            || n.starts_with("apw_window_")
    }) {
        return true;
    }
    let hint = only(&["toolshint", "toolsskip"]);
    if hint || only(&["toolstrigger"]) {
        return block.bounds().is_ok_and(|b| {
            let size = b.size();
            size.x.min(size.y) >= 4096.0 && (hint || size.z >= 512.0)
        });
    }
    is_tall_clip_wall(block)
}

/// Space in which [`plan_hill_blockers`] works.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HillArea {
    pub min: DVec2,
    pub max: DVec2,
    /// Upper side of the ground that seals the map below the terrain.
    pub bottom_z: f64,
    /// Lower side of the sky.
    pub sky_z: f64,
    /// Ground height up to which most of the fighting takes place, see [`play_height`].
    pub play_z: f64,
}

/// Height below which four fifths of the given places lie: bases, resource points and routes.
pub fn play_height(places: &[DVec3]) -> f64 {
    let mut z: Vec<f64> = places.iter().map(|p| p.z).collect();
    z.sort_by(f64::total_cmp);
    z.get(z.len() * 4 / 5).copied().unwrap_or(f64::NEG_INFINITY)
}

/// Result of [`plan_hill_blockers`].
#[derive(Debug, Clone, PartialEq)]
pub struct HillBlockers {
    pub cores: Vec<Block>,
    pub hint: Block,
    pub sky: Entity,
    /// Height at which all cores end and where the hint plane lies.
    pub plane_z: f64,
}

/// Lowest and highest ground of every cell.
struct Cells {
    first: DVec2,
    cols: usize,
    rows: usize,
    range: Vec<(f64, f64)>,
}

const NO_GROUND: (f64, f64) = (f64::NEG_INFINITY, f64::NEG_INFINITY);

impl Cells {
    fn new(area: &HillArea) -> Option<Self> {
        let first = (area.min / CELL_HU).floor();
        let count = (area.max / CELL_HU).ceil() - first;
        (count.min_element() >= 4.0 && count.max_element() <= 256.0).then(|| {
            let (cols, rows) = (count.x as usize, count.y as usize);
            Self {
                first,
                cols,
                rows,
                range: vec![NO_GROUND; cols * rows],
            }
        })
    }

    fn bounds(&self, x: Range<usize>, y: Range<usize>, area: &HillArea) -> (DVec2, DVec2) {
        let at = |x: usize, y: usize| (self.first + DVec2::new(x as f64, y as f64)) * CELL_HU;
        (
            at(x.start, y.start).max(area.min),
            at(x.end, y.end).min(area.max),
        )
    }
}

/// Plans the blocks for the hills of a terrain. `ground` returns the lowest and highest ground
/// between two corners. `None` if the terrain is too open for hiding anything.
pub fn plan_hill_blockers(
    area: &HillArea,
    ground: impl Fn(DVec2, DVec2) -> Option<(f64, f64)>,
) -> Option<HillBlockers> {
    let mut cells = Cells::new(area)?;
    for i in 0..cells.range.len() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        let (a, b) = cells.bounds(x..x + 1, y..y + 1, area);
        cells.range[i] = ground(a, b).unwrap_or(NO_GROUND);
    }
    plan(&cells, area)
}

/// Plans the blocks for the hills of a finished battlefield. `None` if it is no battlefield with
/// terrain, or too open.
pub fn plan_map_hills(map: &Map) -> Option<HillBlockers> {
    let (cells, area) = cells_of(map)?;
    plan(&cells, &area)
}

/// How well the hills of a battlefield are filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillState {
    /// Filled, filled by hand, or there is nothing to hide.
    Fine,
    /// The game draws everything behind the hills.
    Empty,
    /// The terrain has new hills since the blocks were made.
    Outdated,
}

/// Compares the hidden blocks of `map` with its hills.
pub fn hill_state(map: &Map) -> HillState {
    let named = |b: &&Block, start: &str| b.name.as_deref().is_some_and(|n| n.starts_with(start));
    let cores: Vec<_> = map
        .blocks
        .iter()
        .filter(|b| {
            named(b, HILL_CORE_PREFIX) || named(b, crate::map_opt_vis::MANUAL_HILL_CORE_PREFIX)
        })
        .filter_map(|b| b.bounds().ok())
        .collect();
    let plane = map.blocks.iter().find(|b| named(b, HILL_HINT_NAME));
    let (true, Some(plane)) = (!cores.is_empty(), plane.and_then(|b| b.bounds().ok())) else {
        let by_hand = map
            .entities
            .iter()
            .any(|e| e.classname == "func_viscluster")
            || map.blocks.iter().any(|b| {
                b.faces
                    .iter()
                    .any(|f| f.material.eq_ignore_ascii_case(TOOL_HINT))
            });
        return if by_hand || !cores.is_empty() || plan_map_hills(map).is_none() {
            HillState::Fine
        } else {
            HillState::Empty
        };
    };
    let Some((cells, area)) = cells_of(map) else {
        return HillState::Fine;
    };
    let mut open = solid_cells(&cells, plane.min.z);
    for (i, open) in open.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        let (a, b) = cells.bounds(x..x + 1, y..y + 1, &area);
        let p = (a + b) * 0.5;
        *open &= !cores
            .iter()
            .any(|c| p.x > c.min.x && p.x < c.max.x && p.y > c.min.y && p.y < c.max.y);
    }
    let total = open.len() as f64;
    let unfilled: usize = merge(open, cells.cols)
        .into_iter()
        .map(|(x, y)| x.len() * y.len())
        .sum();
    if unfilled as f64 > total * MAX_UNFILLED {
        HillState::Outdated
    } else {
        HillState::Fine
    }
}

/// What is left of the hill block `core` since someone dug into its hill: blocks that are below
/// the ground again and still end at the height of the hint plane. Empty if nothing is left.
pub fn trim_hill_core(map: &Map, core: &Block) -> Vec<Block> {
    let (Ok(old), Some((cells, area))) = (core.bounds(), cells_of(map)) else {
        return Vec::new();
    };
    let mut solid = solid_cells(&cells, old.max.z);
    for (i, solid) in solid.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        let (a, b) = cells.bounds(x..x + 1, y..y + 1, &area);
        let p = (a + b) * 0.5;
        *solid &= p.cmpgt(old.min.truncate()).all() && p.cmplt(old.max.truncate()).all();
    }
    merge(solid, cells.cols)
        .into_iter()
        .filter_map(|(x, y)| {
            let (a, b) = cells.bounds(x, y, &area);
            let (a, b) = (a.max(old.min.truncate()), b.min(old.max.truncate()));
            let mut rest = Block::from_aabb(
                core.id.clone(),
                a.extend(old.min.z),
                b.extend(old.max.z),
                TOOL_NODRAW,
            )
            .ok()?;
            rest.name = core.name.clone();
            rest.visgroup_ids = core.visgroup_ids.clone();
            rest.editor_meta = core.editor_meta.clone();
            Some(rest)
        })
        .collect()
}

fn cells_of(map: &Map) -> Option<(Cells, HillArea)> {
    let (area, blocks) = terrain_of_battlefield(map)?;
    let mut cells = Cells::new(&area)?;
    for block in blocks {
        surface_points(block, POINTS_HU, |p| {
            let q = (p.truncate() / CELL_HU - cells.first).floor();
            // A point on the border between two cells belongs to both.
            for (dx, dy) in [(0.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-1.0, -1.0)] {
                let c = DVec2::new(q.x + dx, q.y + dy);
                let edge = (c + 1.0) * CELL_HU + cells.first * CELL_HU;
                if (dx < 0.0 && p.x > edge.x + 1.0) || (dy < 0.0 && p.y > edge.y + 1.0) {
                    continue;
                }
                if c.x >= 0.0 && c.y >= 0.0 && c.x < cells.cols as f64 && c.y < cells.rows as f64 {
                    let cell = &mut cells.range[c.y as usize * cells.cols + c.x as usize];
                    *cell = if *cell == NO_GROUND {
                        (p.z, p.z)
                    } else {
                        (cell.0.min(p.z), cell.1.max(p.z))
                    };
                }
            }
        });
    }
    Some((cells, area))
}

fn plan(cells: &Cells, area: &HillArea) -> Option<HillBlockers> {
    let plane_z = best_plane(cells, area)?;
    let solid = solid_cells(cells, plane_z);
    let cores = merge(solid, cells.cols)
        .into_iter()
        .enumerate()
        .filter_map(|(i, (x, y))| {
            let (a, b) = cells.bounds(x, y, area);
            named_box(
                format!("{HILL_CORE_PREFIX}{i}"),
                a.extend(area.bottom_z),
                b.extend(plane_z),
                TOOL_NODRAW,
            )
        })
        .collect::<Vec<_>>();
    if cores.is_empty() {
        return None;
    }
    let mut hint = named_box(
        HILL_HINT_NAME.to_owned(),
        area.min.extend(plane_z),
        area.max.extend(plane_z + 16.0),
        TOOL_SKIP,
    )?;
    for face in &mut hint.faces {
        if face.plane.normal.z < -0.5 {
            face.material = TOOL_HINT.to_owned();
        }
    }
    let name = format!("{HILL_SKY_PREFIX}0");
    let volume = named_box(
        name.clone(),
        area.min.extend(plane_z),
        area.max.extend(area.sky_z),
        TOOL_TRIGGER,
    )?;
    Some(HillBlockers {
        cores,
        hint,
        sky: Entity::brush(&name, "func_viscluster", vec![volume])
            .with_name(name.clone())
            .with_property(SKYBOX_RING_TAG_KEY, VIS_HELPER_TAG),
        plane_z,
    })
}

fn named_box(name: String, a: DVec3, b: DVec3, material: &str) -> Option<Block> {
    let mut block = Block::from_aabb(name.clone(), a, b, material).ok()?;
    block.name = Some(name);
    Some(block)
}

fn solid_cells(cells: &Cells, plane_z: f64) -> Vec<bool> {
    cells
        .range
        .iter()
        .map(|(low, _)| *low >= plane_z + COVER_HU)
        .collect()
}

/// The height that hides most: low enough that many hills reach it, and high enough that people,
/// vehicles and trees in the valleys stay below.
fn best_plane(cells: &Cells, area: &HillArea) -> Option<f64> {
    let mut lows: Vec<f64> = cells
        .range
        .iter()
        .map(|r| r.0)
        .filter(|z| z.is_finite())
        .collect();
    lows.sort_by(f64::total_cmp);
    let (lowest, highest) = (*lows.first()?, *lows.last()?);
    // Evenly spread places, compared in pairs.
    let step = cells.cols.max(cells.rows).div_ceil(16).max(1);
    let spots: Vec<(usize, usize)> = (step / 2..cells.rows)
        .step_by(step)
        .flat_map(|y| (step / 2..cells.cols).step_by(step).map(move |x| (x, y)))
        .collect();
    let mut best = (0.0, None);
    let mut z =
        ((lowest.max(area.play_z) + MIN_HEADROOM_HU) / PLANE_STEP_HU).ceil() * PLANE_STEP_HU;
    while z + COVER_HU <= highest && z + 256.0 < area.sky_z {
        let benefit = hidden_share(cells, &spots, z);
        if benefit > best.0 {
            best = (benefit, Some(z));
        }
        z += PLANE_STEP_HU;
    }
    let plane_z = best.1?;
    let open = solid_cells(cells, plane_z).iter().filter(|s| !**s).count() as f64;
    let areas = open * (CELL_HU / AREA_HU) * (CELL_HU / AREA_HU);
    (best.0 >= MIN_BENEFIT + areas * BENEFIT_PER_OPEN_AREA).then_some(plane_z)
}

/// Share of all pairs of places that do not see each other with the plane at `plane_z`.
fn hidden_share(cells: &Cells, spots: &[(usize, usize)], plane_z: f64) -> f64 {
    let solid = solid_cells(cells, plane_z);
    let open: Vec<_> = spots
        .iter()
        .filter(|(x, y)| !solid[y * cells.cols + x])
        .map(|&(x, y)| (x, y, plane_z - cells.range[y * cells.cols + x].1))
        .collect();
    let mut hidden = 0.0;
    for (i, &(ax, ay, room_a)) in open.iter().enumerate() {
        for &(bx, by, room_b) in &open[i + 1..] {
            // Someone standing above the plane sees all of the open air anyway.
            if room_a < MIN_HEADROOM_HU * 0.5 || room_b < MIN_HEADROOM_HU * 0.5 {
                continue;
            }
            let steps = ax.abs_diff(bx).max(ay.abs_diff(by)).max(1);
            let blocked = (1..steps).any(|s| {
                let at = |a: usize, b: usize| (a * (steps - s) + b * s + steps / 2) / steps;
                solid[at(ay, by) * cells.cols + at(ax, bx)]
            });
            if blocked {
                hidden += (room_a.min(room_b) / TREE_HU).min(1.0);
            }
        }
    }
    let pairs = open.len() * open.len().saturating_sub(1) / 2;
    if pairs == 0 {
        0.0
    } else {
        hidden / pairs as f64
    }
}

/// Joins solid cells to rectangles, largest first.
pub(crate) fn merge(mut solid: Vec<bool>, cols: usize) -> Vec<(Range<usize>, Range<usize>)> {
    let rows = solid.len() / cols;
    let mut out = Vec::new();
    loop {
        let mut best = (0, 0..0, 0..0);
        let mut run = vec![0usize; cols];
        for y in 0..rows {
            for x in 0..cols {
                run[x] = if solid[y * cols + x] { run[x] + 1 } else { 0 };
            }
            for x in 0..cols {
                let mut height = run[x];
                for (x1, h) in run.iter().enumerate().skip(x) {
                    height = height.min(*h);
                    if height < MIN_BLOCK_CELLS {
                        break;
                    }
                    let width = x1 + 1 - x;
                    if width >= MIN_BLOCK_CELLS && width * height > best.0 {
                        best = (width * height, x..x1 + 1, y + 1 - height..y + 1);
                    }
                }
            }
        }
        if best.0 == 0 {
            return out;
        }
        for y in best.2.clone() {
            solid[y * cols + best.1.start..y * cols + best.1.end].fill(false);
        }
        out.push((best.1, best.2));
    }
}
