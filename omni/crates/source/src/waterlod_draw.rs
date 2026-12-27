//! Procedural RGBA8 overlay drawing helpers for [`crate::waterlod_minimap`].
//!
//! Renders circles, rings, progress bars, directional arrows, and radial sectors onto `size x size`
//! RGBA8 buffers using `glam::DVec2` angle math (zero stdlib float trig).

use glam::DVec2;

/// Allocate a transparent `size x size` RGBA8 overlay canvas (`size * size * 4` zero bytes).
pub fn blank_overlay_rgba8(size: u32) -> Vec<u8> {
    vec![
        0u8;
        (size as usize)
            .saturating_mul(size as usize)
            .saturating_mul(4)
    ]
}

/// Alpha-composite an RGBA8 overlay over an opaque RGB8 base image, producing opaque RGBA8.
pub fn composite_rgba8_over_rgb8(
    base_rgb8: &[u8],
    overlay_rgba8: &[u8],
) -> Result<Vec<u8>, String> {
    if !base_rgb8.len().is_multiple_of(3) {
        return Err("base_rgb8 byte length is not a multiple of 3".to_owned());
    }
    let px_count = base_rgb8.len() / 3;
    if overlay_rgba8.len() != px_count * 4 {
        return Err(format!(
            "overlay RGBA8 length mismatch: expected {}, got {}",
            px_count * 4,
            overlay_rgba8.len()
        ));
    }
    let mut out = vec![0u8; px_count * 4];
    for ((base, ov), dst) in base_rgb8
        .chunks_exact(3)
        .zip(overlay_rgba8.chunks_exact(4))
        .zip(out.chunks_exact_mut(4))
    {
        let a = u16::from(ov[3]);
        let inv_a = 255 - a;
        dst[0] = ((u16::from(ov[0]) * a + u16::from(base[0]) * inv_a + 127) / 255) as u8;
        dst[1] = ((u16::from(ov[1]) * a + u16::from(base[1]) * inv_a + 127) / 255) as u8;
        dst[2] = ((u16::from(ov[2]) * a + u16::from(base[2]) * inv_a + 127) / 255) as u8;
        dst[3] = 255;
    }
    Ok(out)
}

/// Draw a filled anti-aliased circle onto a `size x size` RGBA8 overlay buffer.
pub fn draw_overlay_circle(
    rgba8: &mut [u8],
    size: u32,
    cx: f64,
    cy: f64,
    radius: f64,
    color: [u8; 4],
) {
    if radius <= 0.0 || color[3] == 0 {
        return;
    }
    let sz = size as i32;
    let x_min = (cx - radius - 1.5).floor().max(0.0) as i32;
    let x_max = (cx + radius + 1.5).ceil().min((sz - 1) as f64) as i32;
    let y_min = (cy - radius - 1.5).floor().max(0.0) as i32;
    let y_max = (cy + radius + 1.5).ceil().min((sz - 1) as f64) as i32;
    for y in y_min..=y_max {
        let dy = y as f64 + 0.5 - cy;
        for x in x_min..=x_max {
            let dx = x as f64 + 0.5 - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_rgba8(rgba8, size, x, y, color, cov);
            }
        }
    }
}

/// Draw an anti-aliased ring (circle outline) onto a `size x size` RGBA8 overlay buffer.
pub fn draw_overlay_ring(
    rgba8: &mut [u8],
    size: u32,
    cx: f64,
    cy: f64,
    radius: f64,
    thickness: f64,
    color: [u8; 4],
) {
    let half_t = (thickness * 0.5).max(0.5);
    if radius <= 0.0 || color[3] == 0 {
        return;
    }
    let outer = radius + half_t;
    let sz = size as i32;
    let x_min = (cx - outer - 1.5).floor().max(0.0) as i32;
    let x_max = (cx + outer + 1.5).ceil().min((sz - 1) as f64) as i32;
    let y_min = (cy - outer - 1.5).floor().max(0.0) as i32;
    let y_max = (cy + outer + 1.5).ceil().min((sz - 1) as f64) as i32;
    for y in y_min..=y_max {
        let dy = y as f64 + 0.5 - cy;
        for x in x_min..=x_max {
            let dx = x as f64 + 0.5 - cx;
            let dist = ((dx * dx + dy * dy).sqrt() - radius).abs();
            let cov = (half_t + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_rgba8(rgba8, size, x, y, color, cov);
            }
        }
    }
}

/// Draw a HUD progress/gauge bar with background track and horizontal fill fraction `[0.0..=1.0]`.
#[allow(clippy::too_many_arguments)]
pub fn draw_overlay_bar(
    rgba8: &mut [u8],
    size: u32,
    x0: i32,
    y0: i32,
    width: i32,
    height: i32,
    fill_frac: f64,
    bg_color: [u8; 4],
    fill_color: [u8; 4],
) {
    if width <= 0 || height <= 0 {
        return;
    }
    let sz = size as i32;
    let fill_w = (width as f64 * fill_frac.clamp(0.0, 1.0)).round() as i32;
    let y_start = y0.max(0);
    let y_end = (y0 + height).min(sz);
    let x_start = x0.max(0);
    let x_end = (x0 + width).min(sz);
    for y in y_start..y_end {
        for x in x_start..x_end {
            let col = if x - x0 < fill_w {
                fill_color
            } else {
                bg_color
            };
            blend_rgba8(rgba8, size, x, y, col, 1.0);
        }
    }
}

/// Draw a directional arrow from `(x0, y0)` to `(x1, y1)` with shaft + triangular arrowhead.
#[allow(clippy::too_many_arguments)]
pub fn draw_overlay_arrow(
    rgba8: &mut [u8],
    size: u32,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    thickness: f64,
    color: [u8; 4],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1.0 || color[3] == 0 {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let half_w = (thickness * 0.5).max(1.0);
    let head_len = (thickness * 2.6).min(len * 0.45).max(4.0);
    let head_half_w = (thickness * 1.5).max(3.0);
    let shaft_len = (len - head_len).max(0.0);

    let pad = head_half_w + 2.0;
    let sz = size as i32;
    let x_min = (x0.min(x1) - pad).floor().max(0.0) as i32;
    let x_max = (x0.max(x1) + pad).ceil().min((sz - 1) as f64) as i32;
    let y_min = (y0.min(y1) - pad).floor().max(0.0) as i32;
    let y_max = (y0.max(y1) + pad).ceil().min((sz - 1) as f64) as i32;

    for y in y_min..=y_max {
        let py = y as f64 + 0.5 - y0;
        for x in x_min..=x_max {
            let px = x as f64 + 0.5 - x0;
            let along = px * ux + py * uy;
            let perp = (px * -uy + py * ux).abs();
            let cov = if (0.0..=shaft_len).contains(&along) {
                (half_w + 0.5 - perp).clamp(0.0, 1.0)
            } else if along > shaft_len && along <= len {
                let frac = 1.0 - (along - shaft_len) / head_len.max(1e-6);
                let allowed = head_half_w * frac;
                (allowed + 0.5 - perp).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if cov > 0.0 {
                blend_rgba8(rgba8, size, x, y, color, cov);
            }
        }
    }
}

/// Draw a radial sector/wedge between `inner_radius..=outer_radius` and `start_deg..=end_deg`
/// (degrees clockwise from +X; uses `glam::DVec2::to_angle` with zero stdlib float trig).
#[allow(clippy::too_many_arguments)]
pub fn draw_overlay_sector(
    rgba8: &mut [u8],
    size: u32,
    cx: f64,
    cy: f64,
    inner_radius: f64,
    outer_radius: f64,
    start_deg: f64,
    end_deg: f64,
    color: [u8; 4],
) {
    if outer_radius <= inner_radius || outer_radius <= 0.0 || color[3] == 0 {
        return;
    }
    let start_norm = start_deg.rem_euclid(360.0);
    let span = (end_deg - start_deg).clamp(0.0, 360.0);
    if span <= 0.0 {
        return;
    }
    let sz = size as i32;
    let x_min = (cx - outer_radius - 1.5).floor().max(0.0) as i32;
    let x_max = (cx + outer_radius + 1.5).ceil().min((sz - 1) as f64) as i32;
    let y_min = (cy - outer_radius - 1.5).floor().max(0.0) as i32;
    let y_max = (cy + outer_radius + 1.5).ceil().min((sz - 1) as f64) as i32;

    for y in y_min..=y_max {
        let dy = y as f64 + 0.5 - cy;
        for x in x_min..=x_max {
            let dx = x as f64 + 0.5 - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let radial_cov = (outer_radius + 0.5 - dist)
                .min(dist - inner_radius + 0.5)
                .clamp(0.0, 1.0);
            if radial_cov <= 0.0 {
                continue;
            }
            let ang_deg = DVec2::new(dx, dy).to_angle().to_degrees().rem_euclid(360.0);
            let rel = (ang_deg - start_norm).rem_euclid(360.0);
            if rel <= span {
                blend_rgba8(rgba8, size, x, y, color, radial_cov);
            }
        }
    }
}

fn blend_rgba8(rgba8: &mut [u8], size: u32, x: i32, y: i32, color: [u8; 4], coverage: f64) {
    if x < 0 || y < 0 || x >= size as i32 || y >= size as i32 {
        return;
    }
    let idx = ((y as usize) * (size as usize) + (x as usize)) * 4;
    if idx + 4 > rgba8.len() {
        return;
    }
    let sa = (f64::from(color[3]) / 255.0) * coverage.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let da = f64::from(rgba8[idx + 3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return;
    }
    for c in 0..3 {
        let sc = f64::from(color[c]) * sa;
        let dc = f64::from(rgba8[idx + c]) * da * (1.0 - sa);
        rgba8[idx + c] = ((sc + dc) / out_a).round().clamp(0.0, 255.0) as u8;
    }
    rgba8[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}
