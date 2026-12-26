//! Repairs for finished battlefields: closes a map with a [`crate::build_boundary_wall`] and keeps
//! the hidden ground blocks of generated landscapes below the terrain.

use glam::{DVec2, DVec3};

use crate::boundary_wall::{
    BOUNDARY_CLIMB_HU, BoundaryWallSpec, build_boundary_wall, has_boundary_wall,
};
use crate::csg::block_has_displacement;
use crate::disp_grid::sanitize_face_normal;
use crate::ground_layers::visible_surface_points;
use crate::hill_blockers::{HILL_CORE_PREFIX, HillArea, play_height};
use crate::skybox_ring_geom::is_skybox_ring_block;
use crate::{Block, Map};

/// Name of the sealing slab below a generated landscape.
pub const TERRAIN_SEAL_NAME: &str = "terrain_seal";
/// Name prefix of the hidden fill below dry land next to a sea.
pub const TERRAIN_FILL_PREFIX: &str = "terrain_fill_";

const BIN_HU: f64 = 128.0;
/// Distance of surface points that fills bins of [`BIN_HU`].
pub(crate) const POINTS_HU: f64 = 96.0;
/// Fine enough to tell a cliff from a slope.
const FINE_BIN_HU: f64 = 64.0;
const MIN_SPAN_HU: f64 = 6144.0;

/// Terrain heights in a regular grid.
struct Ground {
    min: DVec2,
    cols: usize,
    rows: usize,
    z: Vec<f64>,
}

impl Ground {
    fn index(&self, p: DVec2) -> Option<usize> {
        let q = ((p - self.min) / BIN_HU).floor();
        (q.x >= 0.0 && q.y >= 0.0 && (q.x as usize) < self.cols && (q.y as usize) < self.rows)
            .then(|| q.y as usize * self.cols + q.x as usize)
    }

    fn at(&self, x: f64, y: f64) -> Option<f64> {
        self.index(DVec2::new(x, y))
            .map(|i| self.z[i])
            .filter(|z| z.is_finite())
    }
}

/// Surface points of all displacements of `block`, at most about `apart` HU from each other.
pub(crate) fn surface_points(block: &Block, apart: f64, mut visit: impl FnMut(DVec3)) {
    let Ok(shape) = block.reconstruct() else {
        return;
    };
    for face in &shape.faces {
        let Some(grid) = block
            .faces
            .get(face.face_index)
            .and_then(|f| f.displacement.as_ref())
        else {
            continue;
        };
        let normal = sanitize_face_normal(face.normal_out);
        let Some((points, _)) = grid.eval_world_positions(&face.vertices, normal) else {
            continue;
        };
        let side = (points.len() as f64).sqrt() as usize;
        for r in 0..side.saturating_sub(1) {
            for c in 0..side - 1 {
                let (a, b) = (points[r * side + c], points[r * side + c + 1]);
                let (d, e) = (points[(r + 1) * side + c], points[(r + 1) * side + c + 1]);
                let steps = (a.distance(e) / (apart * std::f64::consts::SQRT_2))
                    .ceil()
                    .clamp(1.0, 24.0) as usize;
                for v in 0..=steps {
                    for u in 0..=steps {
                        let (s, t) = (u as f64 / steps as f64, v as f64 / steps as f64);
                        visit(a.lerp(b, s).lerp(d.lerp(e, s), t));
                    }
                }
            }
        }
    }
}

/// Finds the area both teams play on. `None` if the map is no Empires battlefield.
fn survey(map: &Map) -> Option<(BoundaryWallSpec, Option<Ground>)> {
    let bases: Vec<DVec3> = ["emp_imp_commander", "emp_nf_commander"]
        .iter()
        .map(|c| {
            map.entities
                .iter()
                .find(|e| e.classname.eq_ignore_ascii_case(c))
                .and_then(|e| e.origin())
        })
        .collect::<Option<_>>()?;
    let base_z = (bases[0].z + bases[1].z) * 0.5;
    let sky_z = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin())
        .map(|o| o.z);
    // The 3D skybox is a small copy of the surroundings, usually high above the map.
    let in_play = |z: f64| sky_z.is_none_or(|s| (z - base_z).abs() <= (z - s).abs());

    let solid: Vec<_> = map
        .blocks
        .iter()
        .filter(|b| !block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
        .collect();
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    let terrain: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter(|b| {
            b.bounds().is_ok_and(|b| {
                let inside = in_play((b.min.z + b.max.z) * 0.5);
                if inside {
                    (lo, hi) = (lo.min(b.min), hi.max(b.max));
                }
                inside
            })
        })
        .collect();
    let on_terrain = terrain.len() >= 16
        && bases
            .iter()
            .all(|b| b.x > lo.x && b.y > lo.y && b.x < hi.x && b.y < hi.y);
    if !on_terrain {
        // Without terrain the walls of the sky box around both bases are the border.
        (lo, hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for b in &solid {
            (lo, hi) = (lo.min(b.min), hi.max(b.max));
        }
        let (all_lo, all_hi) = (lo, hi);
        let span = all_hi - all_lo;
        for b in &solid {
            let size = b.size();
            let (near, far) = (bases[0].min(bases[1]), bases[0].max(bases[1]));
            if size.y > span.y * 0.6 && size.z > 512.0 {
                if b.max.x < near.x {
                    lo.x = lo.x.max(b.max.x);
                } else if b.min.x > far.x {
                    hi.x = hi.x.min(b.min.x);
                }
            }
            if size.x > span.x * 0.6 && size.z > 512.0 {
                if b.max.y < near.y {
                    lo.y = lo.y.max(b.max.y);
                } else if b.min.y > far.y {
                    hi.y = hi.y.min(b.min.y);
                }
            }
        }
    }
    let (min, max) = (lo.truncate(), hi.truncate());
    let span = max - min;
    if !(span.min_element() >= MIN_SPAN_HU && span.max_element() < 70_000.0) {
        return None;
    }

    let ground = on_terrain.then(|| {
        let size = (span / BIN_HU).ceil();
        let (cols, rows) = (size.x as usize, size.y as usize);
        let mut ground = Ground {
            min,
            cols,
            rows,
            z: vec![f64::NEG_INFINITY; cols * rows],
        };
        for block in &terrain {
            surface_points(block, POINTS_HU, |p| {
                if let Some(i) = ground.index(p.truncate()) {
                    ground.z[i] = ground.z[i].max(p.z);
                }
            });
        }
        ground
    });
    let height = |p: DVec3| ground.as_ref().and_then(|g| g.at(p.x, p.y));
    let lowest = ground.as_ref().map_or(base_z, |g| {
        g.z.iter()
            .copied()
            .filter(|z| z.is_finite())
            .fold(base_z, f64::min)
    });
    // The wall ends at the sky.
    let top_z = solid
        .iter()
        .filter(|b| b.min.z > base_z + 512.0 && in_play(b.min.z))
        .filter(|b| b.size().x > span.x * 0.6 && b.size().y > span.y * 0.6)
        .map(|b| b.min.z)
        .fold(f64::INFINITY, f64::min);
    let top_z = if top_z.is_finite() {
        top_z
    } else {
        solid
            .iter()
            .map(|b| b.max.z)
            .filter(|z| in_play(*z))
            .fold(base_z + 4096.0, f64::max)
    };
    let points = map
        .entities
        .iter()
        .filter(|e| {
            let c = e.classname.to_ascii_lowercase();
            c.starts_with("emp_") || c.starts_with("info_player")
        })
        .filter_map(|e| e.origin())
        .filter(|p| p.x > min.x && p.y > min.y && p.x < max.x && p.y < max.y)
        .filter_map(|p| {
            let z = height(p).unwrap_or(p.z);
            ((p.z - z).abs() < 320.0).then_some(DVec3::new(p.x, p.y, z))
        })
        .collect();
    Some((
        BoundaryWallSpec {
            min,
            max,
            bottom_z: ((lowest - 64.0) / 16.0).floor() * 16.0,
            top_z,
            ground: points,
            spread: true,
            climb_hu: BOUNDARY_CLIMB_HU,
        },
        ground,
    ))
}

/// Where players move on an Empires battlefield, and its terrain height at a spot. `None` if it has
/// no terrain.
pub(crate) fn ground_of_battlefield(
    map: &Map,
) -> Option<(BoundaryWallSpec, impl Fn(f64, f64) -> Option<f64> + use<>)> {
    let (spec, ground) = survey(map)?;
    let coarse = ground?;
    let (area, blocks) = terrain_of_battlefield(map)?;
    let size = ((area.max - area.min) / FINE_BIN_HU).ceil();
    let (cols, rows) = (size.x as usize, size.y as usize);
    let mut sums = vec![(0.0, 0.0); cols * rows];
    for block in blocks {
        surface_points(block, FINE_BIN_HU * 0.7, |p| {
            let q = ((p.truncate() - area.min) / FINE_BIN_HU).floor();
            if q.x >= 0.0 && q.y >= 0.0 && (q.x as usize) < cols && (q.y as usize) < rows {
                let bin = &mut sums[q.y as usize * cols + q.x as usize];
                *bin = (bin.0 + p.z, bin.1 + 1.0);
            }
        });
    }
    Some((spec, move |x, y| {
        let q = ((DVec2::new(x, y) - area.min) / FINE_BIN_HU).floor();
        let inside = q.x >= 0.0 && q.y >= 0.0 && (q.x as usize) < cols && (q.y as usize) < rows;
        inside
            .then(|| sums[q.y as usize * cols + q.x as usize])
            .filter(|(_, count)| *count > 0.0)
            .map(|(sum, count)| sum / count)
            .or_else(|| coarse.at(x, y))
    }))
}

/// Space and terrain of an Empires battlefield. `None` if it has no terrain.
pub(crate) fn terrain_of_battlefield(map: &Map) -> Option<(HillArea, Vec<&Block>)> {
    let (spec, ground) = survey(map)?;
    let _ = ground?;
    let terrain = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter(|b| {
            b.bounds().is_ok_and(|b| {
                let c = b.center();
                c.z > spec.bottom_z - 512.0
                    && c.z < spec.top_z
                    && (c.truncate().cmpgt(spec.min) & c.truncate().cmplt(spec.max)).all()
            })
        })
        .collect();
    // The hidden blocks must stand on the floor of the map, or one could look below them.
    let span = spec.max - spec.min;
    let floor = map
        .blocks
        .iter()
        .filter(|b| !block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
        .filter(|b| b.size().x > span.x * 0.6 && b.size().y > span.y * 0.6)
        .map(|b| b.max.z)
        .filter(|z| *z <= spec.bottom_z + 64.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom_z = if floor.is_finite() {
        floor
    } else {
        spec.bottom_z
    };
    Some((
        HillArea {
            min: spec.min,
            max: spec.max,
            bottom_z,
            sky_z: spec.top_z,
            play_z: play_height(&spec.ground),
        },
        terrain,
    ))
}

/// Whether players could leave the area of this Empires map.
pub fn needs_boundary_wall(map: &Map) -> bool {
    survey(map).is_some_and(|(s, _)| !has_boundary_wall(map, s.min, s.max))
}

/// Wall blocks that close `map`; empty if it is closed already or no Empires battlefield.
pub fn plan_boundary_wall(map: &Map) -> Vec<Block> {
    match survey(map) {
        Some((spec, ground)) if !has_boundary_wall(map, spec.min, spec.max) => {
            build_boundary_wall(&spec, |x, y| ground.as_ref().and_then(|g| g.at(x, y)))
        }
        _ => Vec::new(),
    }
}

/// Hidden ground blocks of a generated landscape that stick out because someone dug deeper than
/// they lie. In the game they would be an invisible floor in the hole.
///
/// Returns each block with its replacement; `None` means the block is no longer needed.
pub fn hidden_ground_in_the_way(map: &Map) -> Vec<(String, Option<Block>)> {
    let hidden: Vec<(&Block, &str, crate::Aabb)> = map
        .blocks
        .iter()
        .filter_map(|b| {
            let name = b.name.as_deref()?;
            let ours = name == TERRAIN_SEAL_NAME
                || name.starts_with(TERRAIN_FILL_PREFIX)
                || name.starts_with(HILL_CORE_PREFIX);
            if ours {
                Some((b, name, b.bounds().ok()?))
            } else {
                None
            }
        })
        .collect();
    if hidden.is_empty() {
        return Vec::new();
    }
    let sky_z = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin())
        .map(|o| o.z);
    let seal_ref_z = hidden
        .iter()
        .map(|(_, _, b)| b.max.z)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut lowest = vec![f64::INFINITY; hidden.len()];
    let terrain = map.blocks.iter().filter(|b| {
        block_has_displacement(b)
            && !is_skybox_ring_block(b)
            && sky_z.is_none_or(|sz| {
                b.bounds().is_ok_and(|bb| {
                    let cz = (bb.min.z + bb.max.z) * 0.5;
                    !seal_ref_z.is_finite() || (cz - seal_ref_z).abs() <= (cz - sz).abs()
                })
            })
    });
    visible_surface_points(map, &terrain.collect::<Vec<_>>(), |p| {
        for (low, (_, _, b)) in lowest.iter_mut().zip(&hidden) {
            if p.x > b.min.x && p.x < b.max.x && p.y > b.min.y && p.y < b.max.y {
                *low = low.min(p.z);
            }
        }
    });
    hidden
        .iter()
        .zip(lowest)
        .filter(|((_, _, b), low)| *low < b.max.z)
        .map(|((block, name, b), low)| {
            let top = ((low - 16.0) / 16.0).floor() * 16.0;
            // Never delete `terrain_seal` (it seals the entire map against the void): always
            // lower both top and bottom when someone digs deeper than its original slab bottom.
            let lowered = (*name == TERRAIN_SEAL_NAME)
                .then(|| {
                    let bot = (top - 64.0).min(b.min.z);
                    Block::from_aabb(
                        block.id.clone(),
                        b.min.with_z(bot),
                        b.max.with_z(top),
                        "TOOLS/TOOLSNODRAW",
                    )
                    .ok()
                })
                .flatten()
                .map(|mut lowered| {
                    lowered.name = Some((*name).to_owned());
                    lowered
                });
            (block.id.clone(), lowered)
        })
        .collect()
}
