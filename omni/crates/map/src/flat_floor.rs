//! Flat floors made of blocks, which count as ground where a map has no terrain.

use glam::DVec2;

use crate::vis_helpers::is_tool_material;
use crate::{Block, block_has_displacement};

/// Blocks at least this wide are ground and not a building.
const FLOOR_SIZE_HU: f64 = 1024.0;
/// Plants and roads need this much free space above.
const CLEARANCE_HU: f64 = 256.0;

/// Name of the flat floor of a starting map; further parts of it end in `_2`, `_3` and so on.
pub const STARTER_FLOOR_NAME: &str = "starter_floor";

/// Whether `block` is part of the flat floor of a starting map.
pub fn is_starter_floor_block(block: &Block) -> bool {
    let matches = |s: &str| {
        let rest = s.strip_prefix(STARTER_FLOOR_NAME);
        rest.is_some_and(|r| r.is_empty() || r.starts_with('_'))
    };
    !block_has_displacement(block)
        && (matches(&block.id) || block.name.as_deref().is_some_and(matches))
}

struct Solid {
    min: DVec2,
    max: DVec2,
    bottom: f64,
    top: f64,
    /// Block and face index of a wide horizontal top side.
    floor: Option<(usize, usize)>,
}

/// All visible blocks of a map, prepared for many lookups.
pub(crate) struct FlatFloors(Vec<Solid>);

impl FlatFloors {
    pub(crate) fn of(blocks: &[Block]) -> Self {
        let visible = blocks.iter().enumerate().filter(|(_, b)| {
            let tool = b.faces.iter().all(|f| is_tool_material(&f.material));
            !tool && b.faces.iter().all(|f| f.displacement.is_none())
        });
        let solid = |(index, block): (usize, &Block)| {
            let shape = block.reconstruct().ok()?;
            let (min, max) = (shape.bounds.min, shape.bounds.max);
            let wide = (max - min).truncate().min_element() >= FLOOR_SIZE_HU;
            let level = shape.faces.iter().find(|f| {
                let flat = f.vertices.iter().all(|v| (v.z - max.z).abs() < 0.1);
                flat && !is_tool_material(&block.faces[f.face_index].material)
            });
            Some(Solid {
                min: min.truncate(),
                max: max.truncate(),
                bottom: min.z,
                top: max.z,
                floor: level.filter(|_| wide).map(|f| (index, f.face_index)),
            })
        };
        Self(visible.filter_map(solid).collect())
    }

    /// Whether something visible stands within `reach_hu` of `at` on ground at `height`.
    pub(crate) fn occupied(&self, at: DVec2, height: f64, reach_hu: f64) -> bool {
        self.0.iter().any(|s| {
            let near = (at - at.clamp(s.min, s.max)).length() < reach_hu;
            near && s.top > height + 8.0 && s.bottom < height + CLEARANCE_HU
        })
    }

    /// Height of the floor at `at` with its block and face index. Floors with something on them at
    /// that spot do not count.
    pub(crate) fn at(&self, at: DVec2) -> Option<(f64, usize, usize)> {
        let over = |s: &&Solid| at.cmpge(s.min).all() && at.cmple(s.max).all();
        let here: Vec<&Solid> = self.0.iter().filter(over).collect();
        let free = here.iter().filter(|s| {
            let blocked = |o: &&&Solid| o.top > s.top + 0.1 && o.bottom < s.top + CLEARANCE_HU;
            s.floor.is_some() && !here.iter().any(|o| blocked(&o))
        });
        // A roof or ceiling of the same size lies higher.
        let lowest = free.min_by(|a, b| a.top.total_cmp(&b.top))?;
        lowest.floor.map(|(b, f)| (lowest.top, b, f))
    }
}
