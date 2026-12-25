//! Paints shaped ground the way the generated landscapes look: rock where it is steep, the plain
//! ground of the landscape where it is flat, and no grass below water.
//!
//! A tile shows only one layer besides its ground. Where a track tile becomes a rock face it gets
//! the rock material of the same landscape, and tiles with different materials meet in the ground
//! that they share, so the tile grid stays invisible.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::blend_layers::{BlendLayers, blend_layers};
use crate::disp_paint::{
    compute_vertex_normals, read_snap_alphas, slope_degrees, write_back_alphas,
};
use crate::disp_sculpt::{SculptStrokeSpec, brush_falloff, dist_to_segment_xy};
use crate::disp_stitch::collect_disp_snaps;
use crate::model::Block;
use crate::terrain_palette::{TERRAIN_MATERIALS, TerrainLayer, TerrainMaterial, terrain_material};

/// Rock begins to show at the first slope and hides all ground at the second.
const ROCK_SLOPE_DEG: (f64, f64) = (29.0, 42.0);
/// Height range around the water level in which the bed turns into the shore.
const SHORE_BAND_HU: f64 = 12.0;
/// A track tile with more rock than this many points turns into rock.
const ROCK_TILE_POINTS: f64 = 2.0;
/// Reach beyond the stroke in which neighbouring tiles are matched to repainted ones.
pub const GROUND_COVER_PAD_HU: f64 = 1024.0;

/// What the paint does on one material.
enum Cover {
    /// Alpha shows rock (or the opposite if `inverted`).
    Rock {
        inverted: bool,
    },
    /// Alpha shows a track; steep tiles change to the given material.
    Track(Option<&'static TerrainMaterial>),
    /// Alpha shows sand, which fits the bed of a river, too.
    Sand,
    Keep,
}

fn cover_of(material: &str) -> Cover {
    match terrain_material(material).map(|m| (m, m.layer)) {
        Some((_, TerrainLayer::Rock | TerrainLayer::Snow)) => Cover::Rock { inverted: false },
        Some((m, TerrainLayer::Path)) => Cover::Track(rock_of(m)),
        Some((_, TerrainLayer::Sand)) => Cover::Sand,
        None => match blend_layers(material) {
            BlendLayers::GroundThenRock => Cover::Rock { inverted: false },
            BlendLayers::RockThenGround => Cover::Rock { inverted: true },
            BlendLayers::SandThenGrass => Cover::Keep,
        },
    }
}

/// Rock material of the landscape that `track` belongs to.
fn rock_of(track: &TerrainMaterial) -> Option<&'static TerrainMaterial> {
    let (landscape, _) = track.name.split_once("_path_")?;
    TERRAIN_MATERIALS.iter().find(|m| {
        let rest = m.name.strip_prefix(landscape);
        m.layer == TerrainLayer::Rock && rest.is_some_and(|r| r.starts_with("_rock_"))
    })
}

fn smooth(from: f64, to: f64, x: f64) -> f64 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Repaints the ground along `stroke`. Its `target_z` is the water level, if there is water.
pub(crate) fn paint_ground_cover(
    blocks: &mut [Block],
    stroke: &SculptStrokeSpec,
) -> Vec<(String, usize)> {
    let line: Vec<DVec3> = stroke.samples.iter().map(|s| DVec3::from(*s)).collect();
    let Some(&first) = line.first() else {
        return Vec::new();
    };
    let (lo, hi) = line
        .iter()
        .fold((first, first), |(a, b), &p| (a.min(p), b.max(p)));
    let filter: Option<BTreeSet<&str>> = (!stroke.target_ids.is_empty())
        .then(|| stroke.target_ids.iter().map(String::as_str).collect());
    let reach = stroke.radius_hu + GROUND_COVER_PAD_HU;
    let area = Some((lo.truncate(), hi.truncate(), reach));
    let snaps = collect_disp_snaps(blocks, filter.as_ref(), area);
    let falloff = stroke.falloff.clamp(0.0, 1.0);
    let distance = |p: DVec3| {
        let p = p.truncate();
        if line.len() == 1 {
            return p.distance(first.truncate());
        }
        line.windows(2)
            .map(|s| dist_to_segment_xy(p, s[0].truncate(), s[1].truncate()))
            .fold(f64::INFINITY, f64::min)
    };

    let mut alphas: Vec<Vec<f32>> = snaps.iter().map(|s| read_snap_alphas(blocks, s)).collect();
    let mut changed = BTreeSet::new();
    for (index, snap) in snaps.iter().enumerate() {
        // Caves and cliffs that were tiles on their side keep their look.
        if !snap.is_target || snap.face_normal.z < 0.5 {
            continue;
        }
        let weights: Vec<f64> = snap
            .positions
            .iter()
            .map(|&p| match distance(p) {
                d if d > stroke.radius_hu => 0.0,
                d => brush_falloff(d, stroke.radius_hu, falloff),
            })
            .collect();
        if weights.iter().all(|w| *w <= 0.0) {
            continue;
        }
        let normals = compute_vertex_normals(&snap.positions, snap.side, snap.face_normal);
        let bed = |p: DVec3| match stroke.target_z {
            Some(water) => smooth(water + SHORE_BAND_HU, water - SHORE_BAND_HU, p.z),
            None => 0.0,
        };
        let rock: Vec<f64> = snap
            .positions
            .iter()
            .zip(&normals)
            .map(|(&p, &n)| {
                smooth(ROCK_SLOPE_DEG.0, ROCK_SLOPE_DEG.1, slope_degrees(n)).max(bed(p))
            })
            .collect();
        let face = &mut blocks[snap.block_idx].faces[snap.face_idx];
        let own = &mut alphas[index];
        let mut blend = |own: &mut Vec<f32>, goal: &dyn Fn(usize, f64) -> f64| {
            for (i, alpha) in own.iter_mut().enumerate() {
                let now = f64::from(*alpha);
                *alpha = (now + (goal(i, now) - now) * weights[i]).clamp(0.0, 255.0) as f32;
            }
            changed.insert(index);
        };
        match cover_of(&face.material) {
            Cover::Rock { inverted: false } => blend(own, &|i, _| rock[i] * 255.0),
            Cover::Rock { inverted: true } => blend(own, &|i, _| (1.0 - rock[i]) * 255.0),
            Cover::Track(Some(material)) => {
                let points: f64 = rock.iter().zip(&weights).map(|(r, w)| r * w).sum();
                if points > ROCK_TILE_POINTS {
                    face.material = material.name.to_owned();
                    own.fill(0.0);
                    blend(own, &|i, _| rock[i] * 255.0);
                }
            }
            Cover::Sand => blend(own, &|i, now| now.max(bed(snap.positions[i]) * 255.0)),
            Cover::Track(None) | Cover::Keep => {}
        }
    }
    if changed.is_empty() {
        return Vec::new();
    }

    // Points that tiles with different materials share show the layer that both have.
    type Corner = (usize, usize, &'static TerrainMaterial);
    let mut shared: BTreeMap<(i64, i64), Vec<Corner>> = BTreeMap::new();
    for (index, snap) in snaps.iter().enumerate() {
        let face = &blocks[snap.block_idx].faces[snap.face_idx];
        let Some(material) = terrain_material(&face.material).filter(|_| snap.is_target) else {
            continue;
        };
        for (i, p) in snap.base_positions.iter().enumerate() {
            let (r, c) = (i / snap.side, i % snap.side);
            if r == 0 || c == 0 || r == snap.side - 1 || c == snap.side - 1 {
                let key = (p.x.round() as i64, p.y.round() as i64);
                shared.entry(key).or_default().push((index, i, material));
            }
        }
    }
    for points in shared.values() {
        let mixed = points.iter().any(|p| p.2.name != points[0].2.name);
        if !mixed || !points.iter().any(|p| changed.contains(&p.0)) {
            continue;
        }
        // Snow has rock in common with the other ground, everything else the plain ground.
        let snow = points.iter().any(|p| p.2.layer == TerrainLayer::Snow);
        for &(index, i, _) in points {
            alphas[index][i] = if snow { 255.0 } else { 0.0 };
            changed.insert(index);
        }
    }

    let mut touched = Vec::new();
    for index in changed {
        let snap = &snaps[index];
        write_back_alphas(blocks, snap, &alphas[index]);
        touched.push((blocks[snap.block_idx].id.clone(), snap.face_idx));
    }
    touched.sort();
    touched
}
