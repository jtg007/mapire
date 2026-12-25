//! Paket 6.2 tactical, sightline, symmetry-axis, and live zone-preview line overlays.
//!
//! All helpers are strictly `f64`-guarded against non-finite inputs, emit pure algebraic
//! geometry (zero CPU float trig), and lift lines `+8..12 HU` above terrain for crisp contrast.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::overlays::push_line;
use crate::vertex::LineVertex;

/// Crisp cyan color used for the live map symmetry axis / `Point180` crosshair.
pub(crate) const SYMMETRY_AXIS_COLOR: [f32; 4] = [0.16, 0.88, 0.98, 0.94];

const ARTILLERY_RING_LIFT_Z: f64 = 10.0;
const ARTILLERY_TICK_HALF_HU: f64 = 18.0;
const ARTILLERY_TICK_STRIDE: usize = 6;
const SIGHTLINE_LIFT_Z: f64 = 10.0;
const SIGHTLINE_DIAMOND_RADIUS_HU: f64 = 16.0;
const SYMMETRY_AXIS_LIFT_Z: f64 = 12.0;
const ZONE_PREVIEW_LIFT_Z: f64 = 8.0;

/// Closed artillery range polyline overlay with crosshair ticks every 6th vertex.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtilleryRingOverlay {
    pub points: Vec<[f64; 3]>,
    pub color: [f32; 4],
}

/// 3D sightline ray overlay with small horizontal end-cap diamond markers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SightlineOverlay {
    pub start: [f64; 3],
    pub end: [f64; 3],
    pub color: [f32; 4],
}

/// Symmetry guide overlay (`0 = Point180`, `1 = MirrorX`, `2 = MirrorY`, `3 = QuadXY`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SymmetryAxisOverlay {
    pub center_xy: [f64; 2],
    pub mode: u8,
    pub z_hu: f64,
    pub span_hu: f64,
}

/// Live 3D extruded wireframe prism overlay for `Z` tool Box and Polygon zone drawing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZonePreviewOverlay {
    pub points_xy: Vec<[f64; 2]>,
    pub z_min: f64,
    pub z_max: f64,
    pub color: [f32; 4],
}

#[inline]
fn color_is_finite(c: [f32; 4]) -> bool {
    c.iter().all(|v| v.is_finite())
}

fn emit_horizontal_diamond(
    center: DVec3,
    radius: f64,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let cx = center.x;
    let cy = center.y;
    let z = center.z;
    let d0 = DVec3::new(cx + radius, cy, z).as_vec3().to_array();
    let d1 = DVec3::new(cx, cy + radius, z).as_vec3().to_array();
    let d2 = DVec3::new(cx - radius, cy, z).as_vec3().to_array();
    let d3 = DVec3::new(cx, cy - radius, z).as_vec3().to_array();
    push_line(lines, d0, d1, color);
    push_line(lines, d1, d2, color);
    push_line(lines, d2, d3, color);
    push_line(lines, d3, d0, color);
}

fn emit_horizontal_crosshair(
    center: DVec3,
    half_len: f64,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let cx = center.x;
    let cy = center.y;
    let z = center.z;
    push_line(
        lines,
        DVec3::new(cx - half_len, cy, z).as_vec3().to_array(),
        DVec3::new(cx + half_len, cy, z).as_vec3().to_array(),
        color,
    );
    push_line(
        lines,
        DVec3::new(cx, cy - half_len, z).as_vec3().to_array(),
        DVec3::new(cx, cy + half_len, z).as_vec3().to_array(),
        color,
    );
}

/// Emits closed artillery range loops lifted `+10 HU` with crosshair ticks every 6th point.
pub(crate) fn append_artillery_rings(rings: &[ArtilleryRingOverlay], lines: &mut Vec<LineVertex>) {
    for ring in rings {
        if !color_is_finite(ring.color) {
            continue;
        }
        let valid: Vec<DVec3> = ring
            .points
            .iter()
            .copied()
            .map(DVec3::from_array)
            .filter(|p| p.is_finite())
            .map(|p| DVec3::new(p.x, p.y, p.z + ARTILLERY_RING_LIFT_Z))
            .collect();
        if valid.len() < 2 {
            continue;
        }
        let seg_count = if valid.len() == 2 { 1 } else { valid.len() };
        let tick_count = valid.len().div_ceil(ARTILLERY_TICK_STRIDE);
        lines.reserve(seg_count * 2 + tick_count * 4);
        for i in 0..seg_count {
            let a = valid[i];
            let b = valid[(i + 1) % valid.len()];
            push_line(
                lines,
                a.as_vec3().to_array(),
                b.as_vec3().to_array(),
                ring.color,
            );
        }
        for (i, &pt) in valid.iter().enumerate() {
            if i % ARTILLERY_TICK_STRIDE == 0 {
                emit_horizontal_crosshair(pt, ARTILLERY_TICK_HALF_HU, ring.color, lines);
            }
        }
    }
}

/// Emits 3D sightline rays lifted `+10 HU` with small horizontal end-cap diamond markers.
pub(crate) fn append_sightlines(items: &[SightlineOverlay], lines: &mut Vec<LineVertex>) {
    lines.reserve(items.len().saturating_mul(18));
    for item in items {
        if !color_is_finite(item.color) {
            continue;
        }
        let s_raw = DVec3::from_array(item.start);
        let e_raw = DVec3::from_array(item.end);
        if !s_raw.is_finite() || !e_raw.is_finite() || (e_raw - s_raw).length_squared() <= 1e-8 {
            continue;
        }
        let s = DVec3::new(s_raw.x, s_raw.y, s_raw.z + SIGHTLINE_LIFT_Z);
        let e = DVec3::new(e_raw.x, e_raw.y, e_raw.z + SIGHTLINE_LIFT_Z);
        push_line(
            lines,
            s.as_vec3().to_array(),
            e.as_vec3().to_array(),
            item.color,
        );
        emit_horizontal_diamond(s, SIGHTLINE_DIAMOND_RADIUS_HU, item.color, lines);
        emit_horizontal_diamond(e, SIGHTLINE_DIAMOND_RADIUS_HU, item.color, lines);
    }
}

/// Emits the active cyan symmetry axis guide lifted `+12 HU` above `axis.z_hu`:
/// `0 = Point180` crosshair + center diamond, `1 = MirrorX` vertical X-axis line,
/// `2 = MirrorY` horizontal Y-axis line, `3 = QuadXY` both X and Y axes.
pub(crate) fn append_symmetry_axis(axis: &SymmetryAxisOverlay, lines: &mut Vec<LineVertex>) {
    let c = DVec2::from_array(axis.center_xy);
    if !c.is_finite() || !axis.z_hu.is_finite() || !axis.span_hu.is_finite() || axis.span_hu <= 0.0
    {
        return;
    }
    let z = axis.z_hu + SYMMETRY_AXIS_LIFT_Z;
    let half = axis.span_hu * 0.5;
    let center = DVec3::new(c.x, c.y, z);
    let col = SYMMETRY_AXIS_COLOR;
    match axis.mode {
        0 => {
            let cross_half = (half * 0.35).clamp(64.0, 512.0).min(half);
            let diamond_r = (half * 0.12).clamp(24.0, 160.0).min(cross_half * 0.5);
            lines.reserve(12);
            emit_horizontal_crosshair(center, cross_half, col, lines);
            emit_horizontal_diamond(center, diamond_r, col, lines);
        }
        1 => {
            lines.reserve(2);
            push_line(
                lines,
                DVec3::new(c.x, c.y - half, z).as_vec3().to_array(),
                DVec3::new(c.x, c.y + half, z).as_vec3().to_array(),
                col,
            );
        }
        2 => {
            lines.reserve(2);
            push_line(
                lines,
                DVec3::new(c.x - half, c.y, z).as_vec3().to_array(),
                DVec3::new(c.x + half, c.y, z).as_vec3().to_array(),
                col,
            );
        }
        3 => {
            lines.reserve(4);
            push_line(
                lines,
                DVec3::new(c.x, c.y - half, z).as_vec3().to_array(),
                DVec3::new(c.x, c.y + half, z).as_vec3().to_array(),
                col,
            );
            push_line(
                lines,
                DVec3::new(c.x - half, c.y, z).as_vec3().to_array(),
                DVec3::new(c.x + half, c.y, z).as_vec3().to_array(),
                col,
            );
        }
        _ => {}
    }
}

/// Emits a 3D extruded wireframe prism (bottom loop, top loop, vertical corner pillars) lifted
/// `+8 HU` for live `Z` tool Box and Polygon zone drawing.
pub(crate) fn append_zone_preview(zone: &ZonePreviewOverlay, lines: &mut Vec<LineVertex>) {
    if !zone.z_min.is_finite() || !zone.z_max.is_finite() || !color_is_finite(zone.color) {
        return;
    }
    let valid: Vec<DVec2> = zone
        .points_xy
        .iter()
        .copied()
        .map(DVec2::from_array)
        .filter(|p| p.is_finite())
        .collect();
    if valid.len() < 2 {
        return;
    }
    let z_lo = zone.z_min.min(zone.z_max) + ZONE_PREVIEW_LIFT_Z;
    let z_hi = zone.z_min.max(zone.z_max) + ZONE_PREVIEW_LIFT_Z;
    let has_height = z_hi - z_lo > 1e-4;
    let seg_count = if valid.len() == 2 { 1 } else { valid.len() };
    let extra = if has_height {
        seg_count * 2 + valid.len() * 2
    } else {
        0
    };
    lines.reserve(seg_count * 2 + extra);

    for i in 0..seg_count {
        let a = valid[i];
        let b = valid[(i + 1) % valid.len()];
        push_line(
            lines,
            DVec3::new(a.x, a.y, z_lo).as_vec3().to_array(),
            DVec3::new(b.x, b.y, z_lo).as_vec3().to_array(),
            zone.color,
        );
        if has_height {
            push_line(
                lines,
                DVec3::new(a.x, a.y, z_hi).as_vec3().to_array(),
                DVec3::new(b.x, b.y, z_hi).as_vec3().to_array(),
                zone.color,
            );
        }
    }
    if has_height {
        for p in &valid {
            push_line(
                lines,
                DVec3::new(p.x, p.y, z_lo).as_vec3().to_array(),
                DVec3::new(p.x, p.y, z_hi).as_vec3().to_array(),
                zone.color,
            );
        }
    }
}
