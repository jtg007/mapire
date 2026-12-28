//! `shape_terrain`: brings the ground to a grid of heights, of any size and for any part of the
//! terrain, with the borders blended into what is around.

use std::sync::Arc;

use glam::{DVec2, DVec3};
use omni_map::{HeightImage, ground_extent, ground_face};
use serde::{Deserialize, Serialize};

use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_disp_reground::{SEAM_NEIGHBOR_PAD_HU, capture_reground, finish_disp_edit};

const EXPECTED: &str = r#"{"cmd":"shape_terrain","columns":3,"heights":[0,0,0, 0,300,0, 0,0,0],"min":[-2048,-2048],"max":[2048,2048],"add":true}"#;
const MAX_POINTS: usize = 1025 * 1025;

/// Heights (and paint) for the ground, given like a map picture: row by row, north first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeTerrainSpec {
    pub columns: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paint: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<[f64; 2]>,
    #[serde(default)]
    pub add: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_hu: Option<f64>,
}

fn image(values: &[f64], columns: usize, what: &str) -> Result<Option<HeightImage>, CommandError> {
    if values.is_empty() {
        return Ok(None);
    }
    let bad = |why: String| invalid("shape_terrain", format!("{what}: {why}"), EXPECTED);
    // A single value lifts or paints the whole area alike.
    if columns == 1 && values.len() == 1 {
        return HeightImage::new(2, 2, vec![values[0]; 4])
            .map(Some)
            .map_err(bad);
    }
    if columns < 2 || !values.len().is_multiple_of(columns) {
        return Err(bad(format!(
            "{} values do not fill rows of {columns} columns",
            values.len()
        )));
    }
    if values.len() > MAX_POINTS {
        return Err(bad(format!("more than {MAX_POINTS} values")));
    }
    let rows = values.len() / columns;
    // North comes first in the command, south first in the grid.
    let flipped = values.chunks_exact(columns).rev().flatten().copied();
    HeightImage::new(columns, rows, flipped.collect())
        .map(Some)
        .map_err(bad)
}

pub(crate) fn exec_shape_terrain(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &ShapeTerrainSpec,
) -> Result<(), CommandError> {
    let err = |why: &str| invalid("shape_terrain", why, EXPECTED);
    let heights = image(&spec.heights, spec.columns, "heights")?;
    let paint = image(&spec.paint, spec.columns, "paint")?;
    if heights.is_none() && paint.is_none() {
        return Err(err("needs `heights` or `paint`"));
    }
    let Some((ground_lo, ground_hi)) = ground_extent(ctx.map) else {
        return Err(err(
            "the map has no terrain yet; create it with file import_heightmap or create_displacement",
        ));
    };
    let lo = spec.min.map_or(ground_lo, DVec2::from_array);
    let hi = spec.max.map_or(ground_hi, DVec2::from_array);
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).min_element() < 1.0 {
        return Err(err("`min` must lie south-west of `max`"));
    }
    let size = hi - lo;
    let blend = spec.blend_hu.unwrap_or(size.min_element() * 0.125);
    if !blend.is_finite() || blend < 0.0 {
        return Err(err("`blend_hu` must be 0 or more"));
    }
    // Only borders inside the terrain need a transition.
    let inner = |edge: f64, ground: f64| (edge - ground).abs() > SEAM_NEIGHBOR_PAD_HU;
    let sides = [
        inner(lo.x, ground_lo.x) && lo.x > ground_lo.x,
        inner(hi.x, ground_hi.x) && hi.x < ground_hi.x,
        inner(lo.y, ground_lo.y) && lo.y > ground_lo.y,
        inner(hi.y, ground_hi.y) && hi.y < ground_hi.y,
    ];
    let share = |p: DVec2| {
        let gaps = [p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y];
        if gaps.iter().any(|g| *g < -0.01) {
            return 0.0;
        }
        if blend <= 0.0 {
            return 1.0;
        }
        gaps.iter()
            .zip(sides)
            .filter(|(_, blended)| *blended)
            .map(|(gap, _)| {
                let t = (gap / blend).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            })
            .product()
    };

    let captured = if heights.is_some() {
        let pad = DVec2::splat(SEAM_NEIGHBOR_PAD_HU);
        capture_reground(ctx.map, (lo - pad, hi + pad), &[])
    } else {
        Vec::new()
    };
    let mut touched = Vec::new();
    for block in &mut ctx.map.blocks {
        let Some(face_index) = ground_face(block) else {
            continue;
        };
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let (b_lo, b_hi) = (rec.bounds.min.truncate(), rec.bounds.max.truncate());
        if b_hi.cmplt(lo).any() || b_lo.cmpgt(hi).any() {
            continue;
        }
        let Some(rf) = rec.faces.iter().find(|f| f.face_index == face_index) else {
            continue;
        };
        let Some(disp) = &mut block.faces[face_index].displacement else {
            continue;
        };
        let Some((positions, base)) = disp.eval_world_positions(&rf.vertices, rf.normal_out) else {
            continue;
        };
        let grid = Arc::make_mut(disp);
        let side = grid.side();
        let mut changed = false;
        for (i, (p, base)) in positions.iter().zip(&base).enumerate() {
            let xy = p.truncate();
            let part = share(xy);
            if part <= 0.0 {
                continue;
            }
            let at = (xy - lo) / size;
            if let Some(img) = &heights {
                let wanted = img.sample(at.x, at.y);
                let wanted = if spec.add { p.z + wanted } else { wanted };
                let z = p.z + (wanted - p.z) * part;
                if (z - p.z).abs() > 1e-3 {
                    let to = DVec3::new(p.x, p.y, z);
                    grid.set_vertex_world_pos(i / side, i % side, *base, rf.normal_out, to);
                    changed = true;
                }
            }
            if let Some(img) = &paint
                && let Some(alpha) = grid.alphas.get_mut(i)
            {
                let old = f64::from(*alpha);
                let wanted = img.sample(at.x, at.y).clamp(0.0, 255.0);
                let next = (old + (wanted - old) * part).round() as f32;
                changed |= next != *alpha;
                *alpha = next;
            }
        }
        if changed {
            touched.push(block.id.clone());
        }
    }
    if !touched.is_empty() {
        finish_disp_edit(ctx, cmd_bytes, &touched, true, &captured);
    }
    Ok(())
}
