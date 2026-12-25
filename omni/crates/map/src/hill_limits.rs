//! Keeps hills that nobody can walk or drive onto out of the game: players cannot climb them with
//! a bug or a building, and commanders cannot build where no enemy can go.
//!
//! Hills with a gentle way up stay free.

use std::collections::VecDeque;

use glam::DVec2;

use crate::battlefield_area::ground_of_battlefield;
use crate::boundary_wall::{BOUNDARY_WALL_MATERIAL, BoundaryWallSpec, Cells, survey};
use crate::hill_blockers::merge;
use crate::vis_helpers::TOOL_NODRAW;
use crate::{Block, Entity, Map};

/// Name prefix of the blocks and the entity of [`HillLimits`].
pub const HILL_LIMIT_PREFIX: &str = "hill_limit_";
const NO_BUILD_CLASS: &str = "emp_comm_restrict";
/// Ground that rises less than this per HU leads up a hill (35°). Up to 45° a soldier can creep up
/// somehow, but nobody expects a way there, and no vehicle can follow.
const CLIMBABLE_GRADE: f64 = 0.7;
/// Steps for walking per cell of 256 HU.
const FINE: usize = 4;
/// Share of the map from which the hills are worth a hint.
const MIN_SHARE: f64 = 0.03;

/// Whether `entity` is the limit for a whole landscape. The editor does not draw it over the hills.
pub fn is_hidden_limit(entity: &Entity) -> bool {
    entity
        .name
        .as_deref()
        .is_some_and(|n| n.starts_with(HILL_LIMIT_PREFIX))
}

/// Result of [`build_hill_limits`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HillLimits {
    /// Invisible blocks on the hills inside the map.
    pub clip: Vec<Block>,
    /// No buildings on these hills and on the mountains along the border.
    pub no_build: Option<Entity>,
}

/// Plans the limits for all hills around the playable `spec.ground`.
pub fn build_hill_limits(
    spec: &BoundaryWallSpec,
    ground: impl Fn(f64, f64) -> Option<f64>,
) -> HillLimits {
    let Some(cells) = survey(spec, &ground) else {
        return HillLimits::default();
    };
    let hills = unreachable_hills(spec, &cells, &ground);
    let mut border = VecDeque::new();
    let mut inside = hills.clone();
    for (i, inside) in inside.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        if (x == 0 || y == 0 || x + 1 == cells.cols || y + 1 == cells.rows) && *inside {
            *inside = false;
            border.push_back(i);
        }
    }
    while let Some(i) = border.pop_front() {
        for n in cells.neighbours(i) {
            if inside[n] {
                inside[n] = false;
                border.push_back(n);
            }
        }
    }
    let boxes = |marked: Vec<bool>, kind: &str, material: &str| -> Vec<Block> {
        merge(marked, cells.cols)
            .into_iter()
            .enumerate()
            .filter_map(|(i, (xs, ys))| {
                let low = ys
                    .clone()
                    .flat_map(|y| xs.clone().map(move |x| (x, y)))
                    .map(|(x, y)| cells.low[y * cells.cols + x])
                    .fold(f64::INFINITY, f64::min);
                let at =
                    |x: usize, y: usize| spec.min + cells.size * DVec2::new(x as f64, y as f64);
                let name = format!("{HILL_LIMIT_PREFIX}{kind}_{}", i + 1);
                let mut block = Block::from_aabb(
                    name.clone(),
                    at(xs.start, ys.start).extend(((low - 48.0) / 16.0).floor() * 16.0),
                    at(xs.end, ys.end).extend(spec.top_z),
                    material,
                )
                .ok()?;
                block.name = Some(name);
                Some(block)
            })
            .collect()
    };
    let no_build = boxes(hills, "no_build", TOOL_NODRAW);
    let name = format!("{HILL_LIMIT_PREFIX}no_build");
    HillLimits {
        clip: boxes(inside, "clip", BOUNDARY_WALL_MATERIAL),
        no_build: (!no_build.is_empty())
            .then(|| Entity::brush(&name, NO_BUILD_CLASS, no_build).with_name(name.clone())),
    }
}

/// Cells well above the nearest ground that players can get to on foot.
fn unreachable_hills(
    spec: &BoundaryWallSpec,
    cells: &Cells,
    ground: impl Fn(f64, f64) -> Option<f64>,
) -> Vec<bool> {
    // Walking happens on a finer grid than building.
    let (cols, rows) = (cells.cols * FINE, cells.rows * FINE);
    let size = cells.size / FINE as f64;
    let height: Vec<f64> = (0..cols * rows)
        .map(|i| {
            let p = DVec2::new((i % cols) as f64 + 0.5, (i / cols) as f64 + 0.5);
            let p = spec.min + size * p;
            ground(p.x, p.y).unwrap_or(f64::NAN)
        })
        .collect();
    let mut floor = vec![f64::NAN; cols * rows];
    let mut queue = VecDeque::new();
    for p in &spec.ground {
        let q = (p.truncate() - spec.min) / size;
        let x = (q.x.max(0.0) as usize).min(cols - 1);
        let y = (q.y.max(0.0) as usize).min(rows - 1);
        let i = y * cols + x;
        if floor[i].is_nan() && height[i].is_finite() {
            floor[i] = height[i];
            queue.push_back(i);
        }
    }
    let step = size.min_element() * CLIMBABLE_GRADE;
    let mut reached = Vec::new();
    while let Some(i) = queue.pop_front() {
        reached.push(i);
        for n in neighbours(i, cols, rows) {
            // Everybody can jump down, but only gentle ground leads up again.
            if floor[n].is_nan() && height[n] - height[i] <= step {
                floor[n] = height[n];
                queue.push_back(n);
            }
        }
    }
    let count = cells.cols * cells.rows;
    let mut hills = vec![!reached.is_empty(); count];
    for i in &reached {
        hills[i / cols / FINE * cells.cols + i % cols / FINE] = false;
    }
    // The height of the closest such ground.
    queue.extend(reached);
    while let Some(i) = queue.pop_front() {
        for n in neighbours(i, cols, rows) {
            if floor[n].is_nan() {
                floor[n] = floor[i];
                queue.push_back(n);
            }
        }
    }
    for (i, hill) in hills.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols * FINE, i / cells.cols * FINE);
        *hill &= cells.low[i] >= floor[y * cols + x] + spec.climb_hu;
    }
    hills
}

fn neighbours(i: usize, cols: usize, rows: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % cols, i / cols);
    [
        (x > 0).then(|| i.wrapping_sub(1)),
        (x + 1 < cols).then_some(i + 1),
        (y > 0).then(|| i.wrapping_sub(cols)),
        (y + 1 < rows).then_some(i + cols),
    ]
    .into_iter()
    .flatten()
}

/// Limits for the hills of a finished battlefield. Empty if its author limited them already, or if
/// it has hardly any such hills.
pub fn plan_hill_limits(map: &Map) -> HillLimits {
    let limited = map
        .entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case(NO_BUILD_CLASS));
    if limited {
        return HillLimits::default();
    }
    let Some((spec, limits)) = ground_of_battlefield(map).map(|(spec, ground)| {
        let limits = build_hill_limits(&spec, ground);
        (spec, limits)
    }) else {
        return HillLimits::default();
    };
    let area: f64 = limits
        .no_build
        .iter()
        .flat_map(|e| &e.blocks)
        .filter_map(|b| b.bounds().ok())
        .map(|b| b.size().x * b.size().y)
        .sum();
    let span = spec.max - spec.min;
    if area < span.x * span.y * MIN_SHARE {
        HillLimits::default()
    } else {
        limits
    }
}
