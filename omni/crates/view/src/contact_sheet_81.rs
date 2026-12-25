//! Paket 8.1 2x2 4-Panel Visual-QA Contact Sheet renderer (`OVERVIEW 3D`, `DETAIL / EYE`,
//! `OPPOSITE 3D`, `TOP-DOWN`) with deterministic dividers, 5x7 bitmap label pills, and crosshair.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use glam::{DVec2, DVec3};
use omni_map::{Aabb, Map};
use serde::{Deserialize, Serialize};

use crate::camera::Camera;
use crate::error::ViewError;
use crate::offscreen::{OffscreenRenderer, RenderOptions};
use crate::png_encode::encode_rgba_png;
use crate::viewport::{ViewKind, ViewportLayout, ViewportRect};

const DEG_TO_RAD: f64 = PI / 180.0;
const DIVIDER_RGB: [u8; 3] = [14, 17, 23];
const PILL_BG_RGB: [u8; 3] = [12, 16, 22];
const PILL_BORDER_RGB: [u8; 3] = [74, 114, 168];
const PILL_TEXT_RGB: [u8; 3] = [232, 238, 246];
const CROSSHAIR_RGB: [u8; 3] = [255, 214, 68];
const CROSSHAIR_HALO_RGB: [u8; 3] = [12, 16, 22];

const PANEL_LABELS: [&str; 4] = [
    "1: OVERVIEW 3D",
    "2: DETAIL / EYE",
    "3: OPPOSITE 3D",
    "4: TOP-DOWN",
];

/// Configuration for [`OffscreenRenderer::render_contact_sheet_png`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetOptions {
    pub width: u32,
    pub height: u32,
    pub focus_at: Option<[f64; 3]>,
    pub eye_from: Option<[f64; 3]>,
    pub bounds: Aabb,
}

/// Renders a 2x2 4-panel Visual-QA contact sheet into raw RGBA8 pixels.
pub(crate) fn render_contact_sheet_rgba(
    offscreen: &mut OffscreenRenderer,
    map: &Map,
    sheet: &ContactSheetOptions,
    opts: &RenderOptions,
) -> Result<Vec<u8>, ViewError> {
    if sheet.width == 0 || sheet.height == 0 {
        return Err(ViewError::InvalidDimensions {
            width: sheet.width,
            height: sheet.height,
        });
    }
    let rects = ViewportLayout::Quad.sub_viewports(sheet.width, sheet.height);
    let (cams, top_cam, focus_opt) = build_contact_cameras(sheet, rects[3].1);
    let viewports: Vec<(Camera, ViewportRect)> = rects
        .iter()
        .zip(cams.iter())
        .map(|((_, rect), cam)| (*cam, *rect))
        .collect();

    let mut opts_r = opts.clone();
    opts_r.width = sheet.width;
    opts_r.height = sheet.height;
    let mut rgba = offscreen.render_viewports_rgba(map, &viewports, &opts_r)?;
    let (w, h) = (sheet.width, sheet.height);

    draw_dividers(&mut rgba, w, h);
    if let Some(focus) = focus_opt {
        draw_top_down_crosshair(&mut rgba, w, h, rects[3].1, &top_cam, focus);
    }
    for (idx, (_, rect)) in rects.iter().enumerate() {
        draw_label_pill(&mut rgba, w, h, *rect, PANEL_LABELS[idx]);
    }
    Ok(rgba)
}

/// Renders a 2x2 4-panel Visual-QA contact sheet into PNG bytes.
pub(crate) fn render_contact_sheet_png(
    offscreen: &mut OffscreenRenderer,
    map: &Map,
    sheet: &ContactSheetOptions,
    opts: &RenderOptions,
) -> Result<Vec<u8>, ViewError> {
    let rgba = render_contact_sheet_rgba(offscreen, map, sheet, opts)?;
    encode_rgba_png(sheet.width, sheet.height, &rgba)
}

fn build_contact_cameras(
    sheet: &ContactSheetOptions,
    top_rect: ViewportRect,
) -> ([Camera; 4], Camera, Option<DVec3>) {
    let bounds = sanitize_bounds(sheet.bounds);
    let center = bounds.center();
    let size = bounds.size();
    let radius = (size.length() * 0.5).max(128.0);
    let focus_opt = sheet
        .focus_at
        .map(DVec3::from_array)
        .filter(|p| p.is_finite());
    let focus = focus_opt.unwrap_or(center);
    let far = (radius * 6.0).max(131_072.0);

    // Panel 1: elevated 3/4 isometric overview of full `bounds`.
    let mut overview = Camera::new_perspective(center, 45.0, -32.0);
    overview.fov_y_deg = 55.0;
    overview.far = far;
    let sin_half_55 = DVec2::from_angle(27.5 * DEG_TO_RAD).y.max(0.1);
    let iso_dist = (radius / sin_half_55) * 1.18;
    let iso_dir = DVec3::new(-0.68, -0.68, 0.56).normalize();
    overview.look_at(center + iso_dir * iso_dist, center);

    // Panel 2: close-up eye/detail view framing `focus`.
    let eye = resolve_detail_eye(sheet.eye_from, focus, bounds, size);
    let mut detail = Camera::new_perspective(eye, 0.0, 0.0);
    detail.fov_y_deg = 65.0;
    detail.far = far;
    detail.look_at(eye, focus);

    // Panel 3: opposite-side 3D perspective rotated ~150 deg around `focus`.
    let base_xy = DVec2::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
    let opp_xy = DVec2::from_angle(150.0 * DEG_TO_RAD).rotate(base_xy);
    let opp_dir = DVec3::new(opp_xy.x, opp_xy.y, 0.42).normalize();
    let opp_dist = if focus_opt.is_some() {
        (iso_dist * 0.88).max(256.0)
    } else {
        iso_dist * 1.05
    };
    let mut opposite = Camera::new_perspective(focus + opp_dir * opp_dist, 0.0, 0.0);
    opposite.fov_y_deg = 58.0;
    opposite.far = far;
    opposite.look_at(focus + opp_dir * opp_dist, focus);

    // Panel 4: orthographic TopXY overview fitting `bounds`.
    let aspect = top_rect.aspect();
    let half_h = (size.y * 0.56).max(size.x * 0.56 / aspect).max(64.0);
    let top = Camera::new_ortho(ViewKind::TopXY, center, half_h);

    ([overview, detail, opposite, top], top, focus_opt)
}

fn sanitize_bounds(bounds: Aabb) -> Aabb {
    if bounds.min.is_finite() && bounds.max.is_finite() {
        let mn = bounds.min.min(bounds.max);
        let mx = bounds.min.max(bounds.max);
        if (mx - mn).max_element() > 1.0
            && let Ok(valid) = Aabb::new(mn, mx)
        {
            return valid;
        }
    }
    Aabb::new(DVec3::splat(-512.0), DVec3::splat(512.0)).expect("default bounds")
}

fn resolve_detail_eye(eye_from: Option<[f64; 3]>, focus: DVec3, b: Aabb, size: DVec3) -> DVec3 {
    if let Some(eye) = eye_from.map(DVec3::from_array)
        && eye.is_finite()
        && (focus - eye).length() > 8.0
    {
        return eye;
    }
    let off = (size.x.max(size.y) * 0.22).clamp(160.0, 512.0);
    let raw = focus + DVec3::new(-off * 0.85, -off * 0.55, 64.0);
    let c = DVec3::new(
        raw.x.clamp(b.min.x - 128.0, b.max.x + 128.0),
        raw.y.clamp(b.min.y - 128.0, b.max.y + 128.0),
        raw.z.max(b.min.z + 48.0),
    );
    if (c - focus).length() < 96.0 {
        focus + DVec3::new(-140.0, -96.0, 64.0)
    } else {
        c
    }
}

fn draw_dividers(rgba: &mut [u8], w: u32, h: u32) {
    for dx in 0..2u32 {
        let x = ((w / 2).saturating_sub(1) + dx).min(w - 1) as i32;
        for y in 0..h as i32 {
            set_rgb(rgba, w, h, x, y, DIVIDER_RGB);
        }
    }
    for dy in 0..2u32 {
        let y = ((h / 2).saturating_sub(1) + dy).min(h - 1) as i32;
        for x in 0..w as i32 {
            set_rgb(rgba, w, h, x, y, DIVIDER_RGB);
        }
    }
}

fn draw_top_down_crosshair(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    rect: ViewportRect,
    top_cam: &Camera,
    focus: DVec3,
) {
    let aspect = rect.aspect();
    let half_h = top_cam.ortho_half_height.max(1.0);
    let half_w = half_h * aspect;
    let nx = (focus.x - top_cam.position.x) / half_w;
    let ny = (focus.y - top_cam.position.y) / half_h;
    if !nx.is_finite() || !ny.is_finite() || nx.abs() > 1.05 || ny.abs() > 1.05 {
        return;
    }
    let cx = (rect.x as f64 + (nx * 0.5 + 0.5) * (rect.width as f64)).round() as i32;
    let cy = (rect.y as f64 + (0.5 - ny * 0.5) * (rect.height as f64)).round() as i32;

    let min_x = rect.x as i32;
    let max_x = (rect.x + rect.width) as i32 - 1;
    let min_y = rect.y as i32;
    let max_y = (rect.y + rect.height) as i32 - 1;

    let plot = |buf: &mut [u8], x: i32, y: i32, col: [u8; 3]| {
        if x >= min_x && x <= max_x && y >= min_y && y <= max_y {
            set_rgb(buf, width, height, x, y, col);
        }
    };

    for d in 4..=14i32 {
        for off in -1..=1i32 {
            let col = if off == 0 {
                CROSSHAIR_RGB
            } else {
                CROSSHAIR_HALO_RGB
            };
            plot(rgba, cx + d, cy + off, col);
            plot(rgba, cx - d, cy + off, col);
            plot(rgba, cx + off, cy + d, col);
            plot(rgba, cx + off, cy - d, col);
        }
    }
    for i in -3..=3i32 {
        plot(rgba, cx + i, cy - 3, CROSSHAIR_RGB);
        plot(rgba, cx + i, cy + 3, CROSSHAIR_RGB);
        plot(rgba, cx - 3, cy + i, CROSSHAIR_RGB);
        plot(rgba, cx + 3, cy + i, CROSSHAIR_RGB);
    }
}

fn draw_label_pill(rgba: &mut [u8], w: u32, h: u32, rect: ViewportRect, label: &str) {
    let s = if rect.width >= 480 { 2u32 } else { 1u32 };
    let (step, pad_x, pad_y) = (6 * s, 5 * s, 3 * s);
    let text_w = (label.len() as u32).saturating_mul(step).saturating_sub(s);
    let (x0, y0) = (rect.x + 8, rect.y + 8);
    let rx1 = (rect.x + rect.width).min(w);
    let ry1 = (rect.y + rect.height).min(h);
    let x1 = (x0 + text_w + pad_x * 2).min(rx1);
    let y1 = (y0 + 7 * s + pad_y * 2).min(ry1);

    for y in y0..y1 {
        for x in x0..x1 {
            let border = x == x0 || x + 1 == x1 || y == y0 || y + 1 == y1;
            let (col, a) = if border {
                (PILL_BORDER_RGB, 0.65)
            } else {
                (PILL_BG_RGB, 0.78)
            };
            blend_rgb(rgba, w, h, x, y, col, a);
        }
    }
    let (mut cx, cy) = (x0 + pad_x, y0 + pad_y);
    for ch in label.bytes() {
        for (ry, &bits) in glyph_5x7(ch).iter().enumerate() {
            for rx in 0..5u32 {
                if ((bits >> (4 - rx)) & 1) == 0 {
                    continue;
                }
                for sy in 0..s {
                    for sx in 0..s {
                        let (px, py) = (cx + rx * s + sx, cy + (ry as u32) * s + sy);
                        if px < x1 && py < y1 {
                            set_rgb(rgba, w, h, px as i32, py as i32, PILL_TEXT_RGB);
                        }
                    }
                }
            }
        }
        cx += step;
    }
}

#[inline]
fn set_rgb(rgba: &mut [u8], width: u32, height: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let idx = ((y as u32) * width + (x as u32)) as usize * 4;
    if idx + 3 < rgba.len() {
        rgba[idx] = rgb[0];
        rgba[idx + 1] = rgb[1];
        rgba[idx + 2] = rgb[2];
        rgba[idx + 3] = 255;
    }
}

#[inline]
fn blend_rgb(rgba: &mut [u8], width: u32, height: u32, x: u32, y: u32, rgb: [u8; 3], alpha: f32) {
    if x >= width || y >= height {
        return;
    }
    let idx = (y * width + x) as usize * 4;
    if idx + 3 < rgba.len() {
        let inv = 1.0 - alpha;
        rgba[idx] = (rgba[idx] as f32 * inv + rgb[0] as f32 * alpha).round() as u8;
        rgba[idx + 1] = (rgba[idx + 1] as f32 * inv + rgb[1] as f32 * alpha).round() as u8;
        rgba[idx + 2] = (rgba[idx + 2] as f32 * inv + rgb[2] as f32 * alpha).round() as u8;
        rgba[idx + 3] = 255;
    }
}

/// Self-contained 5x7 ASCII bitmap font covering all characters used by panel labels.
const fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}
