//! The ground of a map as one grid of heights and paint, read from its displacement tiles.

use glam::{DVec2, DVec3};

use crate::is_skybox_ring_block;
use crate::model::{Block, Map};

/// Slopes of the tile face up to which it counts as ground, not as wall or ceiling.
const GROUND_NORMAL_Z: f64 = 0.7;
const MAX_SIDE: usize = 1025;

/// Heights and paint of all ground tiles, row by row from the south-west corner.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundGrid {
    pub min: DVec2,
    pub max: DVec2,
    pub width: usize,
    pub height: usize,
    pub heights: Vec<f64>,
    /// 0..=255
    pub paint: Vec<f64>,
    /// Material of the tile at each point, as index into `materials`.
    pub material: Vec<usize>,
    pub materials: Vec<String>,
}

/// Index of the face that carries the ground of a terrain tile.
pub fn ground_face(block: &Block) -> Option<usize> {
    let face = block
        .faces
        .iter()
        .position(|f| f.displacement.is_some() && f.plane.normal.z > GROUND_NORMAL_Z);
    face.filter(|_| !is_skybox_ring_block(block))
}

/// Area covered by the ground tiles of `map`.
pub fn ground_extent(map: &Map) -> Option<(DVec2, DVec2)> {
    let mut out: Option<(DVec2, DVec2)> = None;
    for block in map.blocks.iter().filter(|b| ground_face(b).is_some()) {
        if let Ok(b) = block.bounds() {
            let (lo, hi) = (b.min.truncate(), b.max.truncate());
            out = Some(out.map_or((lo, hi), |(a, z)| (a.min(lo), z.max(hi))));
        }
    }
    out
}

/// World positions of the points of one ground tile with its number of points per side.
fn tile_points(block: &Block, face: usize) -> Option<(usize, Vec<DVec3>)> {
    let rec = block.reconstruct().ok()?;
    let rf = rec.faces.iter().find(|f| f.face_index == face)?;
    let disp = block.faces[face].displacement.as_ref()?;
    let (points, _) = disp.eval_world_positions(&rf.vertices, rf.normal_out)?;
    Some((disp.side(), points))
}

/// Reads the ground with one grid point per terrain point of the finest tile.
pub fn read_ground(map: &Map) -> Option<GroundGrid> {
    let (min, max) = ground_extent(map)?;
    let mut tiles = Vec::new();
    let mut step = f64::INFINITY;
    for block in &map.blocks {
        let Some(face) = ground_face(block) else {
            continue;
        };
        let Some((side, points)) = tile_points(block, face) else {
            continue;
        };
        let Ok(bounds) = block.bounds() else { continue };
        let size = bounds.size().truncate();
        step = step.min(size.min_element() / (side - 1) as f64);
        tiles.push((block, face, side, points));
    }
    let size = max - min;
    let count = |span: f64| ((span / step).round() as usize + 1).clamp(2, MAX_SIDE);
    let (width, height) = (count(size.x), count(size.y));
    let cell = size / DVec2::new((width - 1) as f64, (height - 1) as f64);
    let mut grid = GroundGrid {
        min,
        max,
        width,
        height,
        heights: vec![f64::NAN; width * height],
        paint: vec![0.0; width * height],
        material: vec![0; width * height],
        materials: Vec::new(),
    };
    for (block, face, side, points) in tiles {
        let name = &block.faces[face].material;
        let known = grid.materials.iter().position(|m| m == name);
        let material = known.unwrap_or_else(|| {
            grid.materials.push(name.clone());
            grid.materials.len() - 1
        });
        let alphas = block.faces[face].displacement.as_ref().map(|d| &d.alphas);
        let paint = |i: usize| f64::from(alphas.and_then(|a| a.get(i)).copied().unwrap_or(0.0));
        // Coarser tiles have fewer points than the grid, so every cell of a tile fills its area.
        for r in 0..side - 1 {
            for c in 0..side - 1 {
                let corner = [
                    r * side + c,
                    r * side + c + 1,
                    (r + 1) * side + c,
                    (r + 1) * side + c + 1,
                ];
                let at = corner.map(|i| (points[i].truncate() - min) / cell);
                let lo = at.iter().fold(DVec2::INFINITY, |a, p| a.min(*p));
                let hi = at.iter().fold(DVec2::NEG_INFINITY, |a, p| a.max(*p));
                let span = (hi - lo).max(DVec2::splat(1e-9));
                let first = (lo - 0.25).ceil().max(DVec2::ZERO);
                let last = (hi + 0.25)
                    .floor()
                    .min(DVec2::new((width - 1) as f64, (height - 1) as f64));
                for y in first.y as usize..=last.y.max(0.0) as usize {
                    for x in first.x as usize..=last.x.max(0.0) as usize {
                        // The corners of the cell in the order of the world axes.
                        let t = ((DVec2::new(x as f64, y as f64) - lo) / span)
                            .clamp(DVec2::ZERO, DVec2::ONE);
                        let mut z = 0.0;
                        let mut a = 0.0;
                        for (k, i) in corner.iter().enumerate() {
                            let q = ((at[k] - lo) / span).round();
                            let w = (1.0 - (t.x - q.x).abs()) * (1.0 - (t.y - q.y).abs());
                            z += points[*i].z * w;
                            a += paint(*i) * w;
                        }
                        let slot = y * width + x;
                        grid.heights[slot] = z;
                        grid.paint[slot] = a;
                        grid.material[slot] = material;
                    }
                }
            }
        }
    }
    let lowest = grid.heights.iter().copied().fold(f64::INFINITY, f64::min);
    if !lowest.is_finite() {
        return None;
    }
    for z in &mut grid.heights {
        if z.is_nan() {
            *z = lowest;
        }
    }
    Some(grid)
}
