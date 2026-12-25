//! World-space minimap annotations: roads, flank/tunnel routes, hatched tactical zones, and labels.

use omni_map::Map;

use crate::map_config::{
    MinimapAnnotation, MinimapAnnotationColor, MinimapEditorConfig, MinimapStrokeKind,
    MinimapZoneOverlayKind,
};
use crate::minimap_draw::blend_pixel;
use crate::minimap_font::{draw_hud_text, draw_rounded_badge, measure_hud_text_width};
use crate::release::MinimapOverview;
use crate::release_skybox::PlayableGeometryFilter;

#[inline]
fn world_to_px(overview: &MinimapOverview, sz: usize, wx: f64, wy: f64) -> (f32, f32) {
    let span_x = (overview.max_bounds_x - overview.min_bounds_x).max(1.0);
    let span_y = (overview.min_bounds_y - overview.max_bounds_y).max(1.0);
    let u = (wx - overview.min_bounds_x) / span_x;
    let v = (overview.min_bounds_y - wy) / span_y;
    let max_i = sz.saturating_sub(1) as f64;
    ((u * max_i) as f32, (v * max_i) as f32)
}

/// Draw `ZoneRect` overlays followed by `Polyline` roads/routes underneath sector grid & markers.
pub(crate) fn draw_zone_and_route_annotations(
    rgb: &mut [u8],
    sz: usize,
    overview: &MinimapOverview,
    editor: &MinimapEditorConfig,
) {
    if sz == 0 || editor.annotations.is_empty() {
        return;
    }
    for ann in &editor.annotations {
        if let MinimapAnnotation::ZoneRect {
            kind,
            min_xy,
            max_xy,
        } = ann
        {
            draw_zone_rect(rgb, sz, overview, *kind, *min_xy, *max_xy);
        }
    }
    for ann in &editor.annotations {
        if let MinimapAnnotation::Polyline {
            kind,
            width_hu,
            points_xy,
        } = ann
        {
            draw_polyline(rgb, sz, overview, *kind, *width_hu, points_xy);
        }
    }
}

/// Draw callout `Label` annotations on top of terrain, grid, compass, and tactical markers.
pub(crate) fn draw_label_annotations(
    rgb: &mut [u8],
    sz: usize,
    overview: &MinimapOverview,
    editor: &MinimapEditorConfig,
) {
    if sz == 0 || editor.annotations.is_empty() {
        return;
    }
    let s = sz as f32 / 1024.0;
    for ann in &editor.annotations {
        if let MinimapAnnotation::Label {
            pos_xy,
            text,
            color,
            scale,
        } = ann
        {
            let trimmed = text.trim();
            if trimmed.is_empty() || !pos_xy[0].is_finite() || !pos_xy[1].is_finite() {
                continue;
            }
            let sc = if scale.is_finite() {
                scale.clamp(0.4, 3.0)
            } else {
                1.0
            };
            let (cx, cy) = world_to_px(overview, sz, pos_xy[0], pos_xy[1]);
            let fg = annotation_color_rgb(*color);
            let h = (18.0 * s * sc).max(7.0);
            let tw = measure_hud_text_width(trimmed, h);
            let pad_x = (h * 0.44).max(3.0);
            let pad_top = (h * 0.42).max(3.5);
            let pad_bot = (h * 0.28).max(2.0);
            let bw = tw + pad_x * 2.0;
            let bh = h + pad_top + pad_bot;
            let bx0 = cx - bw * 0.5;
            let by0 = cy - bh * 0.5;
            if bx0 + bw < 0.0 || by0 + bh < 0.0 || bx0 >= sz as f32 || by0 >= sz as f32 {
                continue;
            }
            draw_rounded_badge(
                rgb,
                sz,
                bx0,
                by0,
                bw,
                bh,
                (bh * 0.24).clamp(2.0, 8.0),
                [10, 14, 20],
                0.74,
                fg,
                0.48,
            );
            draw_hud_text(
                rgb,
                sz,
                bx0 + pad_x,
                by0 + pad_top,
                trimmed,
                h,
                fg,
                0.96,
                [8, 10, 14],
                0.76,
                true,
            );
        }
    }
}

fn draw_zone_rect(
    rgb: &mut [u8],
    sz: usize,
    overview: &MinimapOverview,
    kind: MinimapZoneOverlayKind,
    a: [f64; 2],
    b: [f64; 2],
) {
    if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
        return;
    }
    let min_x = a[0].min(b[0]);
    let max_x = a[0].max(b[0]);
    let min_y = a[1].min(b[1]);
    let max_y = a[1].max(b[1]);
    let (x0_f, y0_f) = world_to_px(overview, sz, min_x, max_y);
    let (x1_f, y1_f) = world_to_px(overview, sz, max_x, min_y);
    let x0 = x0_f.floor().max(0.0) as usize;
    let y0 = y0_f.floor().max(0.0) as usize;
    let x1 = x1_f.ceil().min((sz - 1) as f32).max(0.0) as usize;
    let y1 = y1_f.ceil().min((sz - 1) as f32).max(0.0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let (fill, fill_a, hatch, hatch_a, border, border_a, reverse_hatch) = match kind {
        MinimapZoneOverlayKind::Tunnel => (
            [32.0, 198.0, 214.0],
            0.24,
            [96.0, 240.0, 250.0],
            0.40,
            [116.0, 248.0, 255.0],
            0.88,
            false,
        ),
        MinimapZoneOverlayKind::Danger => (
            [214.0, 52.0, 46.0],
            0.22,
            [244.0, 96.0, 82.0],
            0.42,
            [252.0, 120.0, 96.0],
            0.90,
            false,
        ),
        MinimapZoneOverlayKind::NoGo => (
            [20.0, 22.0, 26.0],
            0.48,
            [228.0, 174.0, 54.0],
            0.52,
            [238.0, 184.0, 62.0],
            0.92,
            false,
        ),
        MinimapZoneOverlayKind::Objective => (
            [234.0, 188.0, 56.0],
            0.20,
            [252.0, 224.0, 112.0],
            0.36,
            [252.0, 218.0, 86.0],
            0.90,
            true,
        ),
    };
    let s = (sz as f32 / 1024.0).max(0.25);
    let border_px = (2.0 * s).max(1.25);
    let period = (14.0 * s).round().max(5.0) as usize;
    let stripe = (3.5 * s).round().max(2.0) as usize;
    for py in y0..=y1 {
        let pfy = py as f32 + 0.5;
        let dy_edge = (pfy - y0_f).min(y1_f - pfy);
        for px in x0..=x1 {
            let pfx = px as f32 + 0.5;
            let dx_edge = (pfx - x0_f).min(x1_f - pfx);
            let edge = dx_edge.min(dy_edge);
            let i = (py * sz + px) * 3;
            if edge <= border_px {
                blend_pixel(&mut rgb[i..i + 3], border, border_a);
            } else {
                let diag = if reverse_hatch {
                    px + (sz - py)
                } else {
                    px + py
                };
                if diag % period < stripe {
                    blend_pixel(&mut rgb[i..i + 3], hatch, hatch_a);
                } else {
                    blend_pixel(&mut rgb[i..i + 3], fill, fill_a);
                }
            }
        }
    }
}

fn draw_polyline(
    rgb: &mut [u8],
    sz: usize,
    overview: &MinimapOverview,
    kind: MinimapStrokeKind,
    width_hu: f64,
    points_xy: &[[f64; 2]],
) {
    if points_xy.len() < 2 {
        return;
    }
    let span_x = (overview.max_bounds_x - overview.min_bounds_x).max(1.0);
    let px_per_hu = sz.saturating_sub(1) as f32 / span_x as f32;
    let s = (sz as f32 / 1024.0).max(0.25);
    let clean_w = if width_hu.is_finite() {
        width_hu.max(0.0)
    } else {
        0.0
    };
    let half_w = (clean_w as f32 * px_per_hu * 0.5)
        .max(1.5 * s)
        .min(sz as f32 * 0.08);
    let casing = (1.6 * s).max(0.9);
    let mut pts: Vec<(f32, f32, f32)> = Vec::with_capacity(points_xy.len());
    let mut arc = 0.0f32;
    for p in points_xy {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let (px, py) = world_to_px(overview, sz, p[0], p[1]);
        if let Some(prev) = pts.last() {
            let dx = px - prev.0;
            let dy = py - prev.1;
            arc += (dx * dx + dy * dy).sqrt();
        }
        pts.push((px, py, arc));
    }
    if pts.len() < 2 {
        return;
    }

    let (outer_col, outer_a, inner_col, inner_a, dashed) = match kind {
        MinimapStrokeKind::MainRoad => {
            ([26.0, 22.0, 18.0], 0.84, [188.0, 170.0, 134.0], 0.94, None)
        }
        MinimapStrokeKind::FlankRoute => (
            [24.0, 22.0, 14.0],
            0.84,
            [226.0, 206.0, 132.0],
            0.96,
            Some((14.0 * s, 9.0 * s)),
        ),
        MinimapStrokeKind::TunnelPath => (
            [10.0, 24.0, 28.0],
            0.86,
            [76.0, 230.0, 242.0],
            0.96,
            Some((11.0 * s, 8.0 * s)),
        ),
    };

    let total_arc = pts.last().map(|p| p.2).unwrap_or(0.0);
    // Pass 1: dark casing; Pass 2: bright interior stroke (+ optional subtle road centerline).
    for pass in 0..2 {
        let (r_draw, col, alpha) = if pass == 0 {
            (half_w + casing, outer_col, outer_a)
        } else {
            (half_w, inner_col, inner_a)
        };
        let pad = r_draw + 1.5;
        for seg in pts.windows(2) {
            let (ax, ay, a_arc) = seg[0];
            let (bx, by, b_arc) = seg[1];
            let seg_len = b_arc - a_arc;
            if seg_len < 1e-3 {
                continue;
            }
            let x0 = (ax.min(bx) - pad).floor().max(0.0) as usize;
            let y0 = (ay.min(by) - pad).floor().max(0.0) as usize;
            let x1 = (ax.max(bx) + pad).ceil().min((sz - 1) as f32).max(0.0) as usize;
            let y1 = (ay.max(by) + pad).ceil().min((sz - 1) as f32).max(0.0) as usize;
            let (abx, aby) = (bx - ax, by - ay);
            let inv_len2 = 1.0 / (abx * abx + aby * aby);
            for py in y0..=y1 {
                let pfy = py as f32 + 0.5;
                for px in x0..=x1 {
                    let pfx = px as f32 + 0.5;
                    let t_raw = ((pfx - ax) * abx + (pfy - ay) * aby) * inv_len2;
                    let t = t_raw.clamp(0.0, 1.0);
                    let dx = pfx - (ax + t * abx);
                    let dy = pfy - (ay + t * aby);
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist > r_draw + 0.85 {
                        continue;
                    }
                    let mut cov = ((r_draw + 0.55 - dist) / 1.1).clamp(0.0, 1.0);
                    if let Some((dash_len, gap_len)) = dashed {
                        let s_pos = a_arc + t_raw * seg_len;
                        if s_pos < -0.5 || s_pos > total_arc + 0.5 {
                            continue;
                        }
                        let period = dash_len + gap_len;
                        let pos = s_pos.rem_euclid(period);
                        let d_edge = pos.min(dash_len - pos);
                        if d_edge <= -0.5 {
                            continue;
                        }
                        cov *= (d_edge + 0.5).clamp(0.0, 1.0);
                    }
                    if cov > 0.004 {
                        let i = (py * sz + px) * 3;
                        blend_pixel(&mut rgb[i..i + 3], col, cov * alpha);
                        if pass == 1 && kind == MinimapStrokeKind::MainRoad && half_w >= 2.8 {
                            let c_cov = ((half_w * 0.30 + 0.45 - dist) / 1.0).clamp(0.0, 1.0);
                            if c_cov > 0.01 {
                                blend_pixel(
                                    &mut rgb[i..i + 3],
                                    [214.0, 200.0, 168.0],
                                    c_cov * 0.45,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn annotation_color_rgb(color: MinimapAnnotationColor) -> [u8; 3] {
    match color {
        MinimapAnnotationColor::Neutral => [242, 246, 252],
        MinimapAnnotationColor::BeBlue => [108, 184, 255],
        MinimapAnnotationColor::NfRed => [255, 132, 92],
        MinimapAnnotationColor::Gold => [252, 214, 82],
        MinimapAnnotationColor::Cyan => [86, 238, 248],
    }
}

/// Draw refined Empires tactical markers (BE/NF commanders & barracks, resources, cap flags).
pub(crate) fn draw_tactical_markers(
    rgb: &mut [u8],
    sz: usize,
    map: &Map,
    overview: &MinimapOverview,
    filter: &PlayableGeometryFilter,
) {
    let span_x = (overview.max_bounds_x - overview.min_bounds_x).max(1.0);
    let span_y = (overview.min_bounds_y - overview.max_bounds_y).max(1.0);
    let s = (sz as f32 / 1024.0).max(0.25);
    let r = (12.0 * s).max(3.5);

    for ent in &map.entities {
        let Some(origin) = ent.origin() else {
            continue;
        };
        if filter.is_inside_excluded_skybox(origin) {
            continue;
        }
        let u = (origin.x - overview.min_bounds_x) / span_x;
        let v = (overview.min_bounds_y - origin.y) / span_y;
        if !(-0.02..=1.02).contains(&u) || !(-0.02..=1.02).contains(&v) {
            continue;
        }
        let cx = (u * (sz - 1) as f64) as f32;
        let cy = (v * (sz - 1) as f64) as f32;
        let cls = ent.classname.to_ascii_lowercase();
        if cls == "emp_imp_commander" || cls == "emp_building_imp_barracks" {
            draw_aura_ring(rgb, sz, cx, cy, r * 1.9, r, [76.0, 162.0, 252.0], 0.34);
            draw_aa_disc(
                rgb,
                sz,
                cx,
                cy,
                r + (2.0 * s).max(1.0),
                [12.0, 20.0, 30.0],
                0.94,
            );
            draw_aa_disc(rgb, sz, cx, cy, r, [76.0, 158.0, 246.0], 0.98);
        } else if cls == "emp_nf_commander" || cls == "emp_building_nf_barracks" {
            draw_aura_ring(rgb, sz, cx, cy, r * 1.9, r, [246.0, 112.0, 62.0], 0.34);
            draw_aa_disc(
                rgb,
                sz,
                cx,
                cy,
                r + (2.0 * s).max(1.0),
                [28.0, 14.0, 10.0],
                0.94,
            );
            draw_aa_disc(rgb, sz, cx, cy, r, [242.0, 108.0, 56.0], 0.98);
        } else if cls == "emp_resource_point" {
            draw_aa_ring(
                rgb,
                sz,
                cx,
                cy,
                r * 1.15,
                r * 0.42,
                [18.0, 16.0, 10.0],
                0.88,
            );
            draw_aa_ring(
                rgb,
                sz,
                cx,
                cy,
                r * 0.98,
                r * 0.56,
                [250.0, 210.0, 62.0],
                0.98,
            );
        } else if cls.contains("cap_point")
            || cls.contains("capture_point")
            || cls == "emp_info_flag"
        {
            draw_aa_diamond(
                rgb,
                sz,
                cx,
                cy,
                r + (2.4 * s).max(1.2),
                [16.0, 26.0, 34.0],
                0.94,
            );
            draw_aa_diamond(rgb, sz, cx, cy, r * 0.95, [212.0, 248.0, 255.0], 0.98);
        }
    }
}

fn marker_bbox(cx: f32, cy: f32, pad: f32, sz: usize) -> (usize, usize, usize, usize) {
    let hi = (sz - 1) as f32;
    (
        (cx - pad).floor().max(0.0) as usize,
        (cy - pad).floor().max(0.0) as usize,
        (cx + pad).ceil().min(hi).max(0.0) as usize,
        (cy + pad).ceil().min(hi).max(0.0) as usize,
    )
}

fn draw_aa_disc(rgb: &mut [u8], sz: usize, cx: f32, cy: f32, r: f32, col: [f32; 3], alpha: f32) {
    let (x0, y0, x1, y1) = marker_bbox(cx, cy, r + 1.5, sz);
    for py in y0..=y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let cov = (r + 0.5 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0) * alpha;
            if cov > 0.004 {
                let i = (py * sz + px) * 3;
                blend_pixel(&mut rgb[i..i + 3], col, cov);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_aa_ring(
    rgb: &mut [u8],
    sz: usize,
    cx: f32,
    cy: f32,
    r_out: f32,
    r_in: f32,
    col: [f32; 3],
    alpha: f32,
) {
    let (x0, y0, x1, y1) = marker_bbox(cx, cy, r_out + 1.5, sz);
    for py in y0..=y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            let cov = (r_out + 0.5 - d).min(d - r_in + 0.5).clamp(0.0, 1.0) * alpha;
            if cov > 0.004 {
                let i = (py * sz + px) * 3;
                blend_pixel(&mut rgb[i..i + 3], col, cov);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_aura_ring(
    rgb: &mut [u8],
    sz: usize,
    cx: f32,
    cy: f32,
    r_out: f32,
    r_in: f32,
    col: [f32; 3],
    alpha: f32,
) {
    let span = (r_out - r_in).max(1.0);
    let (x0, y0, x1, y1) = marker_bbox(cx, cy, r_out + 1.0, sz);
    for py in y0..=y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            if d >= r_in && d <= r_out {
                let fade = 1.0 - (d - r_in) / span;
                let cov = fade * fade * alpha;
                if cov > 0.004 {
                    let i = (py * sz + px) * 3;
                    blend_pixel(&mut rgb[i..i + 3], col, cov);
                }
            }
        }
    }
}

fn draw_aa_diamond(rgb: &mut [u8], sz: usize, cx: f32, cy: f32, r: f32, col: [f32; 3], alpha: f32) {
    let (x0, y0, x1, y1) = marker_bbox(cx, cy, r + 1.5, sz);
    for py in y0..=y1 {
        let dy = (py as f32 + 0.5 - cy).abs();
        for px in x0..=x1 {
            let dx = (px as f32 + 0.5 - cx).abs();
            let cov = (r + 0.65 - (dx + dy)).clamp(0.0, 1.0) * alpha;
            if cov > 0.004 {
                let i = (py * sz + px) * 3;
                blend_pixel(&mut rgb[i..i + 3], col, cov);
            }
        }
    }
}
