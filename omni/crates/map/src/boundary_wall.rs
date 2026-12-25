//! Invisible wall around the battlefield (`tools/toolsclip`), so nobody leaves the map by a bug
//! or by climbing.
//!
//! The wall never stands visibly in front of a cliff: it starts inside the rock face, a little
//! above the ground players stand on, and follows the border mountains. Where the terrain runs
//! flat to the border (sea, open ground), a thin wall closes the border itself.

use std::collections::VecDeque;

use glam::{DVec2, DVec3};

use crate::{Block, Map};

pub const BOUNDARY_WALL_MATERIAL: &str = "TOOLS/TOOLSCLIP";
/// Prefix of all wall blocks (`boundary_wall_1`, `boundary_wall_2`, ...).
pub const BOUNDARY_WALL_PREFIX: &str = "boundary_wall";

/// Edge length of one wall cell.
const CELL_HU: f64 = 256.0;
/// Players can get this far up the border cliffs before the wall stops them.
pub const BOUNDARY_CLIMB_HU: f64 = 208.0;
/// Ground that rises less than this per HU can be walked and driven on (about 27°).
const WALKABLE_GRADE: f64 = 0.51;
const BORDER_HU: f64 = 32.0;

/// Where the wall has to go.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryWallSpec {
    /// Inner edges of the sealed map.
    pub min: DVec2,
    pub max: DVec2,
    pub bottom_z: f64,
    pub top_z: f64,
    /// Ground players move on, for example samples along all routes and pads.
    pub ground: Vec<DVec3>,
    /// Also counts everything a vehicle can drive to from there. For maps without known routes.
    pub spread: bool,
    /// How far players may climb above that ground, usually [`BOUNDARY_CLIMB_HU`].
    pub climb_hu: f64,
}

/// Builds the wall for `ground`, which returns the terrain height at a spot.
pub fn build_boundary_wall(
    spec: &BoundaryWallSpec,
    ground: impl Fn(f64, f64) -> Option<f64>,
) -> Vec<Block> {
    let span = spec.max - spec.min;
    if span.min_element() < CELL_HU * 4.0 || spec.top_z - spec.bottom_z < 64.0 {
        return Vec::new();
    }
    let mut boxes = Vec::new();
    // Thin closed ring right at the border.
    let (lo, hi) = (spec.min, spec.max);
    for (a, b) in [
        (lo, DVec2::new(hi.x, lo.y + BORDER_HU)),
        (DVec2::new(lo.x, hi.y - BORDER_HU), hi),
        (
            DVec2::new(lo.x, lo.y + BORDER_HU),
            DVec2::new(lo.x + BORDER_HU, hi.y - BORDER_HU),
        ),
        (
            DVec2::new(hi.x - BORDER_HU, lo.y + BORDER_HU),
            DVec2::new(hi.x, hi.y - BORDER_HU),
        ),
    ] {
        boxes.push((a, b, spec.bottom_z));
    }
    boxes.extend(mountain_boxes(spec, ground));
    boxes
        .into_iter()
        .enumerate()
        .filter_map(|(i, (a, b, z))| {
            let name = format!("{BOUNDARY_WALL_PREFIX}_{}", i + 1);
            let mut block = Block::from_aabb(
                name.clone(),
                DVec3::new(a.x, a.y, z),
                DVec3::new(b.x, b.y, spec.top_z),
                BOUNDARY_WALL_MATERIAL,
            )
            .ok()?;
            block.name = Some(name);
            Some(block)
        })
        .collect()
}

pub(crate) struct Cells {
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) size: DVec2,
    /// Lowest and middle ground height of every cell.
    pub(crate) low: Vec<f64>,
    pub(crate) mid: Vec<f64>,
}

impl Cells {
    pub(crate) fn neighbours(&self, i: usize) -> impl Iterator<Item = usize> + use<> {
        let (x, y) = (i % self.cols, i / self.cols);
        let (cols, rows) = (self.cols, self.rows);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < cols).then(|| i + 1),
            (y > 0).then(|| i - cols),
            (y + 1 < rows).then(|| i + cols),
        ]
        .into_iter()
        .flatten()
    }
}

/// Boxes inside the border mountains: everything high above the nearest reachable ground that is
/// connected to the map border.
fn mountain_boxes(
    spec: &BoundaryWallSpec,
    ground: impl Fn(f64, f64) -> Option<f64>,
) -> Vec<(DVec2, DVec2, f64)> {
    let Some(cells) = survey(spec, ground) else {
        return Vec::new();
    };
    let count = cells.cols * cells.rows;
    let cell_of = |p: DVec2| {
        let q = (p - spec.min) / cells.size;
        let x = (q.x.max(0.0) as usize).min(cells.cols - 1);
        let y = (q.y.max(0.0) as usize).min(cells.rows - 1);
        y * cells.cols + x
    };

    // Ground that can be reached from the starts, then the closest such ground for every cell.
    let mut floor = vec![f64::NAN; count];
    let mut queue = VecDeque::new();
    for p in &spec.ground {
        let i = cell_of(p.truncate());
        if floor[i].is_nan() {
            floor[i] = p.z;
            queue.push_back(i);
        }
    }
    let step = cells.size.min_element() * WALKABLE_GRADE;
    let mut reached = Vec::new();
    while let Some(i) = queue.pop_front() {
        reached.push(i);
        if !spec.spread {
            continue;
        }
        for n in cells.neighbours(i) {
            if floor[n].is_nan() && (cells.mid[n] - cells.mid[i]).abs() <= step {
                floor[n] = cells.mid[n];
                queue.push_back(n);
            }
        }
    }
    if reached.is_empty() {
        return Vec::new();
    }
    queue.extend(reached);
    while let Some(i) = queue.pop_front() {
        for n in cells.neighbours(i) {
            if floor[n].is_nan() {
                floor[n] = floor[i];
                queue.push_back(n);
            }
        }
    }

    let high = |i: usize| cells.low[i] >= floor[i] + spec.climb_hu;
    let mut wall = vec![false; count];
    for (i, wall) in wall.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        let border = x == 0 || y == 0 || x + 1 == cells.cols || y + 1 == cells.rows;
        if border && high(i) {
            *wall = true;
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        for n in cells.neighbours(i) {
            if !wall[n] && high(n) {
                wall[n] = true;
                queue.push_back(n);
            }
        }
    }
    merge(&cells, wall)
        .into_iter()
        .map(|(x0, y0, x1, y1, low)| {
            (
                spec.min + cells.size * DVec2::new(x0 as f64, y0 as f64),
                spec.min + cells.size * DVec2::new(x1 as f64, y1 as f64),
                ((low - 48.0) / 16.0).floor() * 16.0,
            )
        })
        .collect()
}

/// Samples the ground; `None` if there is hardly any.
pub(crate) fn survey(
    spec: &BoundaryWallSpec,
    ground: impl Fn(f64, f64) -> Option<f64>,
) -> Option<Cells> {
    let span = spec.max - spec.min;
    let cols = (span.x / CELL_HU).round().clamp(4.0, 256.0) as usize;
    let rows = (span.y / CELL_HU).round().clamp(4.0, 256.0) as usize;
    let size = DVec2::new(span.x / cols as f64, span.y / rows as f64);
    let (mut low, mut mid) = (Vec::new(), Vec::new());
    let mut known = 0;
    for y in 0..rows {
        for x in 0..cols {
            let corner = spec.min + size * DVec2::new(x as f64, y as f64);
            let (mut lowest, mut sum, mut n) = (f64::INFINITY, 0.0, 0.0);
            for sy in 0..4 {
                for sx in 0..4 {
                    // Stay just inside so the outermost samples still hit the ground.
                    let share = DVec2::new(sx as f64, sy as f64) / 3.0 * 0.98 + DVec2::splat(0.01);
                    let p = corner + size * share;
                    if let Some(z) = ground(p.x, p.y) {
                        lowest = lowest.min(z);
                        sum += z;
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                known += 1;
                low.push(lowest);
                mid.push(sum / n);
            } else {
                low.push(spec.bottom_z);
                mid.push(spec.bottom_z);
            }
        }
    }
    (known * 2 > cols * rows).then_some(Cells {
        cols,
        rows,
        size,
        low,
        mid,
    })
}

/// Joins marked cells to few large boxes `(x0, y0, x1, y1, lowest ground)`.
fn merge(cells: &Cells, mut open: Vec<bool>) -> Vec<(usize, usize, usize, usize, f64)> {
    let mut boxes = Vec::new();
    for y0 in 0..cells.rows {
        for x0 in 0..cells.cols {
            if !open[y0 * cells.cols + x0] {
                continue;
            }
            let row_free =
                |open: &[bool], y: usize, x1: usize| (x0..x1).all(|x| open[y * cells.cols + x]);
            let mut x1 = x0 + 1;
            while x1 < cells.cols && open[y0 * cells.cols + x1] {
                x1 += 1;
            }
            let mut y1 = y0 + 1;
            while y1 < cells.rows && row_free(&open, y1, x1) {
                y1 += 1;
            }
            let mut low = f64::INFINITY;
            for y in y0..y1 {
                for x in x0..x1 {
                    open[y * cells.cols + x] = false;
                    low = low.min(cells.low[y * cells.cols + x]);
                }
            }
            boxes.push((x0, y0, x1, y1, low));
        }
    }
    boxes
}

/// Whether `block` is a tall invisible wall. The editor hides these like the sky, otherwise they
/// would stand in front of the whole landscape; low clip brushes stay visible.
pub fn is_tall_clip_wall(block: &Block) -> bool {
    !block.faces.is_empty()
        && block.faces.iter().all(|f| {
            let m = f.material.to_ascii_lowercase();
            m.contains("toolsclip") || m.contains("toolsplayerclip")
        })
        && block.bounds().is_ok_and(|b| b.size().z >= 1024.0)
}

/// Whether `map` already has an invisible wall along all four borders.
pub fn has_boundary_wall(map: &Map, min: DVec2, max: DVec2) -> bool {
    let near = 0.12 * (max - min).min_element();
    let mut covered = [0.0f64; 4];
    for block in &map.blocks {
        let clip = block
            .faces
            .iter()
            .any(|f| f.material.to_ascii_lowercase().contains("toolsclip"));
        let Some(b) = clip.then(|| block.reconstruct().ok()).flatten() else {
            continue;
        };
        let (a, b) = (b.bounds.min, b.bounds.max);
        for (side, dist, length) in [
            (0, a.x - min.x, b.y - a.y),
            (1, max.x - b.x, b.y - a.y),
            (2, a.y - min.y, b.x - a.x),
            (3, max.y - b.y, b.x - a.x),
        ] {
            if dist < near {
                covered[side] += length;
            }
        }
    }
    let span = max - min;
    covered[0].min(covered[1]) > span.y * 0.8 && covered[2].min(covered[3]) > span.x * 0.8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> BoundaryWallSpec {
        BoundaryWallSpec {
            min: DVec2::splat(-4096.0),
            max: DVec2::splat(4096.0),
            bottom_z: -64.0,
            top_z: 4096.0,
            ground: vec![DVec3::ZERO],
            spread: true,
            climb_hu: BOUNDARY_CLIMB_HU,
        }
    }

    #[test]
    fn wall_starts_inside_the_cliff_and_leaves_the_valley_open() {
        // Flat valley, 60° cliffs from 3000 HU on, a free standing rock in the middle.
        let ground = |x: f64, y: f64| {
            let out = (x.abs().max(y.abs()) - 3000.0).clamp(0.0, 600.0) * 1.73;
            let rock = if (x - 1200.0).abs().max(y.abs()) < 400.0 {
                700.0
            } else {
                0.0
            };
            Some(out + rock)
        };
        let blocks = build_boundary_wall(&spec(), ground);
        assert!(blocks.len() > 4 && blocks.len() < 40, "{}", blocks.len());
        for b in &blocks {
            let r = b.reconstruct().expect("valid box").bounds;
            // The closest edge to the middle lies in the rock, never in front of it.
            let inner = r.min.x.max(-r.max.x).max(r.min.y).max(-r.max.y);
            assert!(
                inner >= 3000.0,
                "wall stands in front of the cliff: {inner}"
            );
        }
        // Everything higher than the climbing limit is closed.
        let closed = |x: f64, y: f64| {
            blocks.iter().any(|b| {
                let r = b.reconstruct().expect("box").bounds;
                x >= r.min.x && x <= r.max.x && y >= r.min.y && y <= r.max.y
            })
        };
        assert!(closed(3500.0, 0.0) && closed(0.0, -3500.0) && closed(3500.0, 3500.0));
        assert!(!closed(1200.0, 0.0), "a rock inside the map stays free");
    }

    #[test]
    fn flat_maps_get_a_closed_thin_ring() {
        let blocks = build_boundary_wall(&spec(), |_, _| Some(0.0));
        assert_eq!(blocks.len(), 4);
        let mut map = Map::default();
        let (lo, hi) = (DVec2::splat(-4096.0), DVec2::splat(4096.0));
        assert!(!has_boundary_wall(&map, lo, hi));
        map.blocks = blocks;
        assert!(has_boundary_wall(&map, lo, hi));
        map.blocks.truncate(1);
        assert!(!has_boundary_wall(&map, lo, hi));
    }
}
