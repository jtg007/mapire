//! Lowest and highest visible ground per cell, for terrain that lies in several layers.
//!
//! Mountains are often separate displacements on top of ground that runs on below them. That lower
//! ground is out of sight and must not keep the mountain from being filled. Ground below a cave
//! ceiling, and places with rooms or objects between two layers, still count.

use glam::{DVec2, DVec3};

use crate::battlefield_area::{POINTS_HU, surface_points};
use crate::csg::block_has_displacement;
use crate::model::{Block, Map};
use crate::vis_helpers::{is_non_spatial_or_atmo_entity, is_tool_material};

/// Marks a cell without any terrain.
pub(crate) const NO_GROUND: (f64, f64) = (f64::NEG_INFINITY, f64::NEG_INFINITY);

/// Bins at least as wide as the point distance, so that terrain never skips one.
const BIN_HU: f64 = 128.0;
/// A layer hides another one only from this distance on.
const LAYER_GAP_HU: f64 = 16.0;
/// Room for a player between two layers.
const ROOM_HU: f64 = 128.0;

/// Terrain that can hide what lies below it.
struct Cover {
    block: usize,
    lowest_z: f64,
}

#[derive(Default)]
struct Bin {
    covers: Vec<Cover>,
    /// Lowest and highest point of visible brushes and objects.
    things: Vec<(f64, f64)>,
    cave: bool,
}

struct Layers {
    min: DVec2,
    cols: usize,
    bins: Vec<Bin>,
    /// Footprint of every block that is a flat rectangle seen from above.
    footprints: Vec<Option<(DVec2, DVec2)>>,
}

impl Layers {
    fn new(map: &Map, blocks: &[&Block], min: DVec2, max: DVec2) -> Self {
        let count = ((max - min) / BIN_HU).ceil().max(DVec2::ONE);
        let (cols, rows) = (count.x as usize, count.y as usize);
        let mut layers = Self {
            min,
            cols,
            bins: Vec::new(),
            footprints: blocks.iter().map(|b| footprint(b)).collect(),
        };
        // Nothing overlaps in most maps, and then every point is visible.
        if !layers.any_overlap() {
            return layers;
        }
        layers.bins.resize_with(cols * rows, Bin::default);
        for (block, b) in blocks.iter().enumerate() {
            let cave = layers.footprints[block].is_none();
            surface_points(b, POINTS_HU, |p| {
                let Some(bin) = layers.bin_at(p.truncate()) else {
                    return;
                };
                let bin = &mut layers.bins[bin];
                if cave {
                    bin.cave = true;
                } else if let Some(c) = bin.covers.iter_mut().find(|c| c.block == block) {
                    c.lowest_z = c.lowest_z.min(p.z);
                } else {
                    let lowest_z = p.z;
                    bin.covers.push(Cover { block, lowest_z });
                }
            });
        }
        layers.add_things(map);
        layers
    }

    fn any_overlap(&self) -> bool {
        let all: Vec<_> = self.footprints.iter().flatten().collect();
        all.iter().enumerate().any(|(i, (lo, hi))| {
            all[i + 1..]
                .iter()
                .any(|(a, b)| (lo.max(*a) + 2.0).cmplt(hi.min(*b)).all())
        })
    }

    fn add_things(&mut self, map: &Map) {
        let solid = |b: &&Block| {
            !block_has_displacement(b) && b.faces.iter().any(|f| !is_tool_material(&f.material))
        };
        let in_entities = map.entities.iter().flat_map(|e| &e.blocks);
        for b in map.blocks.iter().chain(in_entities).filter(solid) {
            let Ok(b) = b.bounds() else { continue };
            let first = ((b.min.truncate() - self.min) / BIN_HU)
                .floor()
                .max(DVec2::ZERO);
            let last = ((b.max.truncate() - self.min) / BIN_HU).floor();
            let rows = self.bins.len() / self.cols;
            for y in first.y as usize..rows.min((last.y + 1.0).max(0.0) as usize) {
                for x in first.x as usize..self.cols.min((last.x + 1.0).max(0.0) as usize) {
                    self.bins[y * self.cols + x].things.push((b.min.z, b.max.z));
                }
            }
        }
        for e in &map.entities {
            if e.is_brush_entity() || is_non_spatial_or_atmo_entity(&e.classname) {
                continue;
            }
            if let Some(p) = e.origin()
                && let Some(bin) = self.bin_at(p.truncate())
            {
                self.bins[bin].things.push((p.z, p.z + ROOM_HU));
            }
        }
    }

    fn bin_at(&self, p: DVec2) -> Option<usize> {
        let count = DVec2::new(self.cols as f64, (self.bins.len() / self.cols) as f64);
        let q = (p - self.min) / BIN_HU;
        // The outer border of the map belongs to the last bin.
        let inside = q.cmpge(DVec2::ZERO).all() && q.cmple(count + 1e-3).all();
        let q = q.floor().min(count - 1.0);
        inside.then(|| q.y as usize * self.cols + q.x as usize)
    }

    /// Whether the point `p` at height `z` of `block` lies out of sight below another layer.
    fn is_hidden(&self, block: usize, p: DVec2, z: f64) -> bool {
        let Some(bin) = self.bin_at(p).map(|i| &self.bins[i]) else {
            return false;
        };
        if bin.cave {
            return false;
        }
        bin.covers.iter().any(|c| {
            // A neighbouring tile shares the point on its border, so it never lies above it there.
            let above = c.block != block
                && c.lowest_z > z + LAYER_GAP_HU
                && self.footprints[c.block]
                    .is_some_and(|(lo, hi)| (p.cmpge(lo - 0.5) & p.cmple(hi + 0.5)).all());
            above
                && !bin
                    .things
                    .iter()
                    .any(|&(lo, hi)| lo < c.lowest_z - ROOM_HU && hi > z + LAYER_GAP_HU)
        })
    }
}

/// Corners of a terrain tile that lies like a rectangle on the map and faces up.
fn footprint(block: &Block) -> Option<(DVec2, DVec2)> {
    let shape = block.reconstruct().ok()?;
    let mut faces = shape.faces.iter().filter(|f| {
        let face = block.faces.get(f.face_index);
        face.is_some_and(|f| f.displacement.is_some())
    });
    let face = faces.next()?;
    if faces.next().is_some() || face.normal_out.z < 0.1 {
        return None;
    }
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for v in &face.vertices {
        lo = lo.min(v.truncate());
        hi = hi.max(v.truncate());
    }
    let at_corner = |v: DVec2| {
        let near = |a: f64, b: f64| (a - b).abs() < 0.5;
        (near(v.x, lo.x) || near(v.x, hi.x)) && (near(v.y, lo.y) || near(v.y, hi.y))
    };
    let square = face.vertices.iter().all(|v| at_corner(v.truncate()));
    square.then_some((lo, hi))
}

/// Visits points at most [`POINTS_HU`] apart on all terrain that is not hidden below other terrain.
pub(crate) fn visible_surface_points(map: &Map, blocks: &[&Block], mut visit: impl FnMut(DVec3)) {
    let (mut min, mut max) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for b in blocks.iter().filter_map(|b| b.bounds().ok()) {
        min = min.min(b.min.truncate());
        max = max.max(b.max.truncate());
    }
    if !min.is_finite() || !max.is_finite() {
        return;
    }
    let layers = Layers::new(map, blocks, min, max);
    for (i, block) in blocks.iter().enumerate() {
        surface_points(block, POINTS_HU, |p| {
            if layers.bins.is_empty() || !layers.is_hidden(i, p.truncate(), p.z) {
                visit(p);
            }
        });
    }
}

/// Lowest and highest visible ground of `cols` x `rows` cells that start at `first * cell_hu`.
pub(crate) fn visible_ground_cells(
    map: &Map,
    blocks: &[&Block],
    first: DVec2,
    (cols, rows): (usize, usize),
    cell_hu: f64,
) -> Vec<(f64, f64)> {
    let min = first * cell_hu;
    let mut range = vec![NO_GROUND; cols * rows];
    visible_surface_points(map, blocks, |p| {
        let q = (p.truncate() / cell_hu - first).floor();
        // A point on the border between two cells belongs to both.
        for (dx, dy) in [(0.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-1.0, -1.0)] {
            let c = DVec2::new(q.x + dx, q.y + dy);
            let edge = (c + 1.0) * cell_hu + min;
            if (dx < 0.0 && p.x > edge.x + 1.0) || (dy < 0.0 && p.y > edge.y + 1.0) {
                continue;
            }
            if c.x >= 0.0 && c.y >= 0.0 && c.x < cols as f64 && c.y < rows as f64 {
                let cell = &mut range[c.y as usize * cols + c.x as usize];
                *cell = if *cell == NO_GROUND {
                    (p.z, p.z)
                } else {
                    (cell.0.min(p.z), cell.1.max(p.z))
                };
            }
        }
    });
    range
}
