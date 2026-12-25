//! Cartographic terrain hillshading, contours, Empires sector grid/coordinates, and tactical markers.

use glam::DVec3;

use crate::map_config::{MinimapCoordMode, MinimapEditorConfig, MinimapTheme};
use crate::minimap_font::{
    draw_hud_text, draw_north_compass, draw_rounded_badge, measure_hud_text_width,
};
use crate::minimap_grid::{AnalysisGrid, compute_local_mean_z, compute_smooth_disp_z};
use crate::minimap_render::{BORDER_RGB, GRID_RES};
use crate::release::{MinimapOverview, OVERVIEW_SIZE_PX, sector_column_label, sector_grid_dims};

const COS_28_DEG: f32 = 0.8829;
const COS_45_DEG: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Shade the `GRID_RES × GRID_RES` terrain & water analysis grid with dual-light relief,
/// cliff emphasis, elevation contours, water bathymetry/shoreline, theme grading, and HUD rolloff.
pub(crate) fn shade_grid_rgb(
    grid: &AnalysisGrid,
    overview: &MinimapOverview,
    editor: &MinimapEditorConfig,
) -> Vec<u8> {
    let mut out = vec![0u8; GRID_RES * GRID_RES * 3];
    let cell_hu =
        ((overview.max_bounds_x - overview.min_bounds_x).abs() / GRID_RES as f64).max(1.0) as f32;
    let z_span = (grid.max_z - grid.min_z).max(64.0);
    let smooth_z = compute_smooth_disp_z(grid);
    let local_mean_z = compute_local_mean_z(grid, &smooth_z);
    let local_scale = (z_span * 0.14).clamp(64.0, 320.0);
    let contour_step = pick_contour_interval(z_span);
    let sun = DVec3::new(-0.60, 0.60, 0.55).normalize();
    let fill = DVec3::new(0.30, 0.35, 0.89).normalize();
    let bright = editor.clamped_brightness();
    let contrast = editor.clamped_contrast();

    for y in 0..GRID_RES {
        let y_n = y.saturating_sub(1);
        let y_s = (y + 1).min(GRID_RES - 1);
        for x in 0..GRID_RES {
            let x_w = x.saturating_sub(1);
            let x_e = (x + 1).min(GRID_RES - 1);
            let idx = y * GRID_RES + x;
            let dst = idx * 3;
            if !grid.has_solid[idx] && !grid.has_water[idx] {
                out[dst..dst + 3].copy_from_slice(&BORDER_RGB);
                continue;
            }
            if is_water_cell(grid, idx) {
                let depth = if grid.has_solid[idx] {
                    (grid.water_z[idx] - grid.top_z[idx]).max(0.0)
                } else {
                    148.0
                };
                let t = (depth / 220.0).clamp(0.0, 1.0);
                let mut col = [
                    54.0 * (1.0 - t) + 16.0 * t,
                    146.0 * (1.0 - t) + 52.0 * t,
                    174.0 * (1.0 - t) + 96.0 * t,
                ];
                if grid.has_solid[idx] && (depth - 48.0).abs() < 9.0 {
                    let k = 0.24 * (1.0 - (depth - 48.0).abs() / 9.0);
                    for ch in &mut col {
                        *ch *= 1.0 - k;
                    }
                }
                let shore = is_land_cell(grid, y_n * GRID_RES + x)
                    || is_land_cell(grid, y_s * GRID_RES + x)
                    || is_land_cell(grid, y * GRID_RES + x_w)
                    || is_land_cell(grid, y * GRID_RES + x_e);
                if shore {
                    let rim = match editor.theme {
                        MinimapTheme::EmpiresClassic => ([176.0, 224.0, 238.0], 0.50),
                        MinimapTheme::TacticalDark => ([116.0, 170.0, 198.0], 0.44),
                        MinimapTheme::HighContrast => ([210.0, 240.0, 250.0], 0.58),
                    };
                    for (ch, rc) in col.iter_mut().zip(rim.0) {
                        *ch = *ch * (1.0 - rim.1) + rc * rim.1;
                    }
                }
                let graded = grade_color(col, editor.theme, bright, contrast);
                out[dst..dst + 3].copy_from_slice(&graded);
                continue;
            }

            let is_d = grid.is_disp[idx];
            let z_c = if is_d { smooth_z[idx] } else { grid.top_z[idx] };
            let sample = |i: usize| {
                if grid.has_solid[i] && (!is_d || grid.is_disp[i]) {
                    if is_d { smooth_z[i] } else { grid.top_z[i] }
                } else {
                    z_c
                }
            };
            let dz_dx = (sample(y * GRID_RES + x_e) - sample(y * GRID_RES + x_w)) / (2.0 * cell_hu);
            let dz_dy = (sample(y_n * GRID_RES + x) - sample(y_s * GRID_RES + x)) / (2.0 * cell_hu);
            let n = DVec3::new(-f64::from(dz_dx), -f64::from(dz_dy), 1.0).normalize();
            let nz = n.z as f32;
            let ndotl = n.dot(sun).clamp(0.0, 1.0) as f32;
            let nfill = n.dot(fill).clamp(0.0, 1.0) as f32;
            let elev = ((z_c - grid.min_z) / z_span).clamp(0.0, 1.0);

            let (relief_bias, sun_w, fill_w, elev_w) = match editor.theme {
                MinimapTheme::HighContrast => (0.40, 0.58, 0.22, 0.20),
                _ => (0.46, 0.48, 0.20, 0.16),
            };
            let dz_local = z_c - local_mean_z[idx];
            let concavity = ((-dz_local) / local_scale).clamp(0.0, 1.0);
            let convexity = (dz_local / local_scale).clamp(0.0, 1.0);
            let cliff_foot_ao = 1.0 - concavity * 0.26;
            let ridge_lift = 1.0 + convexity * 0.07;
            let shade = (relief_bias + ndotl * sun_w + nfill * fill_w + (elev - 0.35) * elev_w)
                * cliff_foot_ao
                * ridge_lift;
            let base = grid.top_rgb[idx];
            let mut col = [
                base[0] as f32 * shade,
                base[1] as f32 * shade,
                base[2] as f32 * shade,
            ];

            // Steep-slope cliff emphasis (28..45 deg via pure normal.z comparison).
            let cliff_t = ((COS_28_DEG - nz) / (COS_28_DEG - COS_45_DEG)).clamp(0.0, 1.0);
            if cliff_t > 0.001 {
                let slate = [76.0, 84.0, 96.0];
                let mix = 0.52 * cliff_t;
                let dark = 1.0 - 0.24 * cliff_t;
                for (ch, sc) in col.iter_mut().zip(slate) {
                    *ch = (*ch * (1.0 - mix) + sc * mix) * dark;
                }
            }

            // Subtle topographic contours on walkable terrain only.
            if editor.show_contours && z_span >= 128.0 && nz > 0.64 {
                let grad_px = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt() * cell_hu;
                if grad_px > 0.4 {
                    let walkable_fade = ((nz - 0.64) / 0.12).clamp(0.0, 1.0);
                    let minor_dist = step_dist(z_c, contour_step) / grad_px;
                    let major_dist = step_dist(z_c, contour_step * 4.0) / grad_px;
                    let (minor_a, major_a, c_rgb) = match editor.theme {
                        MinimapTheme::EmpiresClassic => (0.10, 0.18, [38.0, 32.0, 26.0]),
                        MinimapTheme::TacticalDark => (0.09, 0.16, [18.0, 22.0, 28.0]),
                        MinimapTheme::HighContrast => (0.15, 0.25, [28.0, 24.0, 20.0]),
                    };
                    let mut a = 0.0f32;
                    if minor_dist < 0.9 {
                        a = minor_a * (1.0 - minor_dist / 0.9);
                    }
                    if major_dist < 1.15 {
                        a = a.max(major_a * (1.0 - major_dist / 1.15));
                    }
                    let eff = a * walkable_fade;
                    if eff > 0.004 {
                        for (ch, cr) in col.iter_mut().zip(c_rgb) {
                            *ch = *ch * (1.0 - eff) + cr * eff;
                        }
                    }
                }
            }

            let graded = grade_color(col, editor.theme, bright, contrast);
            out[dst..dst + 3].copy_from_slice(&graded);
        }
    }
    out
}

/// Apply a tight outer dark border vignette so the minimap sits cleanly inside the radar frame.
pub(crate) fn apply_outer_vignette(rgb: &mut [u8], sz: usize) {
    if sz < 16 {
        return;
    }
    let band = (sz as f32 * 0.045).max(4.0);
    let max_i = (sz - 1) as f32;
    for py in 0..sz {
        let dy = (py as f32).min(max_i - py as f32);
        if dy >= band {
            continue;
        }
        for px in 0..sz {
            let dx = (px as f32).min(max_i - px as f32);
            let d = dx.min(dy);
            if d < band {
                let t = 1.0 - d / band;
                let a = t * t * 0.48;
                let i = (py * sz + px) * 3;
                blend_pixel(&mut rgb[i..i + 3], [8.0, 10.0, 14.0], a);
            }
        }
    }
    // Same tight edge pass for left & right strips outside top/bottom bands.
    let b_int = band.ceil() as usize;
    for py in b_int..sz.saturating_sub(b_int) {
        for px in 0..b_int.min(sz) {
            let t = 1.0 - px as f32 / band;
            let a = t * t * 0.48;
            blend_pixel(
                &mut rgb[(py * sz + px) * 3..(py * sz + px) * 3 + 3],
                [8.0, 10.0, 14.0],
                a,
            );
            let rx = sz - 1 - px;
            blend_pixel(
                &mut rgb[(py * sz + rx) * 3..(py * sz + rx) * 3 + 3],
                [8.0, 10.0, 14.0],
                a,
            );
        }
    }
}

/// Draw Empires dual-tone sector grid, `+` intersection ticks, ruler/cell coordinates, and compass.
pub(crate) fn draw_sectors_and_coords(
    rgb: &mut [u8],
    sz: usize,
    overview: &MinimapOverview,
    draw_sector_grid: bool,
    editor: &MinimapEditorConfig,
) {
    if sz == 0 {
        return;
    }
    let s = sz as f32 / 1024.0;
    let compass_w = (42.0 * s).max(18.0);
    let compass_right = (10.0 * s).max(4.0);
    let compass_top = (8.0 * s).max(3.0);
    let compass_x0 = sz as f32 - compass_right - compass_w;

    let (cols, rows) = sector_grid_dims(overview);
    let sw = overview.sector_width.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let sh = overview.sector_height.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let step_x = sw as f64 * sz as f64 / f64::from(OVERVIEW_SIZE_PX);
    let step_y = sh as f64 * sz as f64 / f64::from(OVERVIEW_SIZE_PX);

    if draw_sector_grid {
        let op = editor.clamped_grid_opacity();

        if op > 0.005 {
            for c in 1..cols {
                let px = (c as f64 * step_x).round() as usize;
                if px >= sz {
                    continue;
                }
                for py in 0..sz {
                    if px > 0 {
                        let sh_i = (py * sz + px - 1) * 3;
                        blend_pixel(&mut rgb[sh_i..sh_i + 3], [10.0, 14.0, 18.0], 0.36 * op);
                    }
                    let i = (py * sz + px) * 3;
                    blend_pixel(&mut rgb[i..i + 3], [226.0, 234.0, 242.0], 0.34 * op);
                }
            }
            for r in 1..rows {
                let py = (r as f64 * step_y).round() as usize;
                if py >= sz {
                    continue;
                }
                for px in 0..sz {
                    if py > 0 {
                        let sh_i = ((py - 1) * sz + px) * 3;
                        blend_pixel(&mut rgb[sh_i..sh_i + 3], [10.0, 14.0, 18.0], 0.36 * op);
                    }
                    let i = (py * sz + px) * 3;
                    blend_pixel(&mut rgb[i..i + 3], [226.0, 234.0, 242.0], 0.34 * op);
                }
            }
            let arm = (sz / 128).max(3) as isize;
            for r in 1..rows {
                let cy = (r as f64 * step_y).round() as isize;
                for c in 1..cols {
                    let cx = (c as f64 * step_x).round() as isize;
                    draw_crosshair(rgb, sz, cx, cy, arm, op);
                }
            }
        }
    }

    if editor.coord_mode != MinimapCoordMode::Hidden {
        draw_sector_labels(
            rgb,
            sz,
            cols,
            rows,
            step_x,
            step_y,
            editor.coord_mode,
            editor.show_compass,
            compass_x0,
            s,
        );
    }

    if editor.show_compass {
        draw_north_compass(rgb, sz, compass_right, compass_top, compass_w);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_sector_labels(
    rgb: &mut [u8],
    sz: usize,
    cols: usize,
    rows: usize,
    step_x: f64,
    step_y: f64,
    mode: MinimapCoordMode,
    has_compass: bool,
    compass_x0: f32,
    s: f32,
) {
    let ruler_h = (16.0 * s).max(7.0);
    let badge_pad_x = (8.0 * s).max(3.5);
    let badge_pad_y = (5.0 * s).max(2.5);
    let badge_h = ruler_h + badge_pad_y * 2.0;
    let margin = (8.0 * s).max(3.0);
    let radius = (5.0 * s).max(2.0);
    let gap = (6.0 * s).max(3.0);

    // Top horizontal ruler badges: A, B, C, ... (West -> East).
    for c in 0..cols {
        let x0 = c as f64 * step_x;
        let x1 = ((c + 1) as f64 * step_x).min(sz as f64);
        let lbl = sector_column_label(c);
        let tw = measure_hud_text_width(&lbl, ruler_h);
        let bw = (tw + badge_pad_x * 2.0).max(badge_h);
        if x1 - x0 < f64::from(bw) * 0.85 {
            continue;
        }
        let mut bx = ((x0 + x1) * 0.5) as f32 - bw * 0.5;
        if has_compass && bx + bw > compass_x0 - gap {
            bx = (compass_x0 - gap - bw).max(x0 as f32 + 2.0);
        }
        draw_rounded_badge(
            rgb,
            sz,
            bx,
            margin,
            bw,
            badge_h,
            radius,
            [12, 16, 22],
            0.74,
            [190, 208, 228],
            0.46,
        );
        draw_hud_text(
            rgb,
            sz,
            bx + (bw - tw) * 0.5,
            margin + badge_pad_y,
            &lbl,
            ruler_h,
            [239, 245, 252],
            0.96,
            [8, 12, 16],
            0.65,
            true,
        );
    }

    // Left vertical ruler badges: rows, rows-1, ..., 1 (North -> South).
    for r in 0..rows {
        let y0 = r as f64 * step_y;
        let y1 = ((r + 1) as f64 * step_y).min(sz as f64);
        let lbl = (rows - r).to_string();
        let tw = measure_hud_text_width(&lbl, ruler_h);
        let bw = (tw + badge_pad_x * 2.0).max(badge_h);
        if y1 - y0 < f64::from(badge_h) * 0.85 {
            continue;
        }
        let by = ((y0 + y1) * 0.5) as f32 - badge_h * 0.5;
        draw_rounded_badge(
            rgb,
            sz,
            margin,
            by,
            bw,
            badge_h,
            radius,
            [12, 16, 22],
            0.74,
            [190, 208, 228],
            0.46,
        );
        draw_hud_text(
            rgb,
            sz,
            margin + (bw - tw) * 0.5,
            by + badge_pad_y,
            &lbl,
            ruler_h,
            [239, 245, 252],
            0.96,
            [8, 12, 16],
            0.65,
            true,
        );
    }

    if mode == MinimapCoordMode::RulersOnly {
        return;
    }

    // Refined in-cell sector stamps shifted clear of outer ruler bars so nothing overlaps.
    let stamp_h = (15.0 * s).max(6.5);
    let inset = (10.0 * s).max(4.0);
    let ruler_clear = margin + badge_h + (6.0 * s).max(3.0);
    for r in 0..rows {
        let y0 = (r as f64 * step_y) as f32;
        let y1 = ((r + 1) as f64 * step_y).min(sz as f64) as f32;
        let sy = if r == 0 {
            y0.max(ruler_clear)
        } else {
            y0 + inset
        };
        if sy + stamp_h + 2.0 > y1 {
            continue;
        }
        for c in 0..cols {
            let is_perimeter = c == 0 || c + 1 == cols || r == 0 || r + 1 == rows;
            if mode == MinimapCoordMode::PerimeterOnly && !is_perimeter {
                continue;
            }
            let x0 = (c as f64 * step_x) as f32;
            let x1 = ((c + 1) as f64 * step_x).min(sz as f64) as f32;
            let lbl = format!("{}{}", sector_column_label(c), rows - r);
            let tw = measure_hud_text_width(&lbl, stamp_h);
            let sx = if c == 0 {
                x0.max(ruler_clear)
            } else {
                x0 + inset
            };
            if sx + tw + 4.0 > x1 {
                continue;
            }
            let (fill_a, halo_a) = if is_perimeter {
                (0.90, 0.85)
            } else {
                (0.72, 0.80)
            };
            draw_hud_text(
                rgb,
                sz,
                sx,
                sy,
                &lbl,
                stamp_h,
                [238, 244, 250],
                fill_a,
                [10, 14, 18],
                halo_a,
                false,
            );
        }
    }
}

#[inline]
pub(crate) fn blend_pixel(dst: &mut [u8], tint: [f32; 3], alpha: f32) {
    let inv = 1.0 - alpha;
    for c in 0..3 {
        dst[c] = (dst[c] as f32 * inv + tint[c] * alpha)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
}

#[inline]
fn is_water_cell(grid: &AnalysisGrid, idx: usize) -> bool {
    grid.has_water[idx] && (!grid.has_solid[idx] || grid.water_z[idx] >= grid.top_z[idx])
}

#[inline]
fn is_land_cell(grid: &AnalysisGrid, idx: usize) -> bool {
    grid.has_solid[idx] && (!grid.has_water[idx] || grid.top_z[idx] > grid.water_z[idx])
}

#[inline]
fn step_dist(z: f32, step: f32) -> f32 {
    let phase = (z / step).rem_euclid(1.0);
    phase.min(1.0 - phase) * step
}

fn pick_contour_interval(z_span: f32) -> f32 {
    if z_span <= 1024.0 {
        128.0
    } else if z_span <= 2560.0 {
        256.0
    } else if z_span <= 5120.0 {
        512.0
    } else {
        1024.0
    }
}

fn grade_color(raw: [f32; 3], theme: MinimapTheme, bright: f32, contrast: f32) -> [u8; 3] {
    let mut c = [raw[0] / 255.0, raw[1] / 255.0, raw[2] / 255.0];
    let l0 = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    match theme {
        MinimapTheme::EmpiresClassic => {
            for v in &mut c {
                *v = l0 + (*v - l0) * 1.08;
            }
            c[0] *= 1.02;
            c[2] *= 0.98;
        }
        MinimapTheme::TacticalDark => {
            for v in &mut c {
                *v = (l0 + (*v - l0) * 0.28) * 0.56;
            }
            c[0] *= 0.90;
            c[1] *= 0.96;
            c[2] *= 1.10;
        }
        MinimapTheme::HighContrast => {
            for v in &mut c {
                *v = l0 + (*v - l0) * 1.14;
            }
        }
    }
    for v in &mut c {
        *v = ((*v * bright - 0.5) * contrast + 0.5).max(0.0);
    }
    // HUD-friendly highlight rolloff above 0.76 so snow never hides white live radar arrows.
    let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    if lum > 0.76 {
        let excess = lum - 0.76;
        let target = 0.76 + excess * 0.34 / (1.0 + excess * 2.2);
        let k = target / lum.max(1e-4);
        for v in &mut c {
            *v *= k;
        }
    }
    [
        (c[0] * 255.0).round().clamp(0.0, 255.0) as u8,
        (c[1] * 255.0).round().clamp(0.0, 255.0) as u8,
        (c[2] * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

fn draw_crosshair(rgb: &mut [u8], sz: usize, cx: isize, cy: isize, arm: isize, op: f32) {
    let max_i = sz as isize;
    for d in -arm..=arm {
        let (hx, hy) = (cx + d, cy);
        if hx >= 0 && hx < max_i && hy >= 0 && hy < max_i {
            let i = (hy as usize * sz + hx as usize) * 3;
            blend_pixel(&mut rgb[i..i + 3], [240.0, 246.0, 252.0], 0.56 * op);
        }
        if d != 0 {
            let (vx, vy) = (cx, cy + d);
            if vx >= 0 && vx < max_i && vy >= 0 && vy < max_i {
                let i = (vy as usize * sz + vx as usize) * 3;
                blend_pixel(&mut rgb[i..i + 3], [240.0, 246.0, 252.0], 0.56 * op);
            }
        }
    }
}
