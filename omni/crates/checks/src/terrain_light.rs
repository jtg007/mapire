//! Terrain that is so steep that the light compiler leaves black patches on it.
//!
//! VRAD lifts every light sample along the normal of the flat tile, not of the sculpted slope. On
//! very steep parts the sample stays below the surface, gets neither sun nor sky and turns black.

use glam::DVec2;
use omni_map::{Block, Map};

use crate::{CheckCategory, CheckFinding, Severity};

/// Measured on a built canyon: clean at 69°, thin lines at 72°, every tenth sample black from 76°.
const DARK_SLOPE_DEG: f64 = 75.0;

pub(crate) fn check_terrain_too_steep_for_light(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut ids = Vec::new();
    let mut steepest = 0.0_f64;
    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        if let Some(slope) = steepest_visible_slope(blk).filter(|s| *s > DARK_SLOPE_DEG) {
            ids.push(blk.id.clone());
            steepest = steepest.max(slope);
        }
    }
    if ids.is_empty() {
        return;
    }
    let count = ids.len();
    findings.push(CheckFinding {
        code: "terrain_too_steep_for_light".to_owned(),
        category: CheckCategory::AtmosphereFog,
        severity: Severity::Info,
        message_en: format!(
            "{count} terrain tile(s) are steeper than {DARK_SLOPE_DEG:.0}° (up to {steepest:.0}°). The light compiler can leave black patches there; flatten the walls to about 69° or use rock models."
        ),
        message_de: format!(
            "{count} Geländekachel(n) sind steiler als {DARK_SLOPE_DEG:.0}° (bis {steepest:.0}°). Dort können beim Berechnen des Lichts schwarze Flecken entstehen. Die Wände auf etwa 69° abflachen oder Felsmodelle nehmen."
        ),
        target_ids: ids,
        fix: None,
    });
}

/// Steepest edge of the sculpted faces of a block in degrees, measured against the flat tile.
fn steepest_visible_slope(blk: &Block) -> Option<f64> {
    if blk.faces.iter().all(|f| f.displacement.is_none()) {
        return None;
    }
    let rec = blk.reconstruct().ok()?;
    let mut steepest: Option<f64> = None;
    for rf in &rec.faces {
        let face = &blk.faces[rf.face_index];
        let Some(grid) = face.displacement.as_ref() else {
            continue;
        };
        if face
            .material
            .trim()
            .to_ascii_lowercase()
            .starts_with("tools/")
        {
            continue;
        }
        let up = face.plane.normal;
        let Some((points, _)) = grid.eval_world_positions(&rf.vertices, up) else {
            continue;
        };
        let side = grid.side();
        let edges = (0..side * side).flat_map(|i| {
            let right = (i % side + 1 < side).then_some((i, i + 1));
            let above = (i + side < side * side).then_some((i, i + side));
            right.into_iter().chain(above)
        });
        for (a, b) in edges {
            let edge = points[b] - points[a];
            let rise = edge.dot(up).abs();
            let run = (edge - up * edge.dot(up)).length();
            let slope = DVec2::new(run, rise).to_angle().to_degrees();
            steepest = Some(steepest.map_or(slope, |s| s.max(slope)));
        }
    }
    steepest
}
