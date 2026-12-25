//! Pure-Rust anti-aliased SDF capsule-stroke tactical HUD font and compass/badge primitives.
//!
//! Zero trig and zero external dependencies: all distances use pure algebraic dot products and `f32::sqrt`.

use crate::minimap_draw::blend_pixel;

const GLYPH_UNITS_H: f32 = 10.0;
const TRACKING_UNITS: f32 = 2.2;

// Each token is 4 chars `x0 y0 x1 y1` on a 0..=10 grid (`a` = 10, `d` = -3 for umlaut dots).
fn glyph_spec(ch: char) -> (&'static str, f32) {
    let up = match ch {
        'ä' => 'Ä',
        'ö' => 'Ö',
        'ü' => 'Ü',
        other => other.to_ascii_uppercase(),
    };
    match up {
        'A' => ("0a03 0320 2040 4063 636a 0666", 6.0),
        'B' => ("000a 0040 4062 6263 6345 0545 4567 6768 684a 0a4a", 6.0),
        'C' => ("6240 4020 2002 0208 082a 2a4a 4a68", 6.0),
        'D' => ("000a 0030 3063 6367 673a 0a3a", 6.0),
        'E' => ("6000 000a 0a6a 0555", 6.0),
        'F' => ("6000 000a 0555", 6.0),
        'G' => ("6240 4020 2002 0208 082a 2a4a 4a68 6865 6535", 6.0),
        'H' => ("000a 606a 0565", 6.0),
        'I' => ("0040 202a 0a4a", 4.0),
        'J' => ("2060 5058 583a 3a1a 1a08", 6.0),
        'K' => ("000a 6006 246a", 6.0),
        'L' => ("000a 0a6a", 6.0),
        'M' => ("0a00 0046 4680 808a", 8.0),
        'N' => ("0a00 006a 6a60", 6.0),
        'O' => ("2040 4062 6268 684a 4a2a 2a08 0802 0220", 6.0),
        'P' => ("0a00 0040 4062 6264 6446 0646", 6.0),
        'Q' => ("2040 4062 6268 684a 4a2a 2a08 0802 0220 376a", 6.0),
        'R' => ("0a00 0040 4062 6264 6446 0646 366a", 6.0),
        'S' => (
            "6240 4020 2002 0203 0325 2545 4567 6768 684a 4a2a 2a08",
            6.0,
        ),
        'T' => ("0060 303a", 6.0),
        'U' => ("0008 082a 2a4a 4a68 6860", 6.0),
        'V' => ("003a 3a60", 6.0),
        'W' => ("002a 2a45 456a 6a80", 8.0),
        'X' => ("006a 600a", 6.0),
        'Y' => ("0035 6035 353a", 6.0),
        'Z' => ("0060 600a 0a6a", 6.0),
        '0' => ("2040 4062 6268 684a 4a2a 2a08 0802 0220 1852", 6.0),
        '1' => ("0320 202a 0a4a", 4.0),
        '2' => ("0220 2040 4062 6264 640a 0a6a", 6.0),
        '3' => (
            "0120 2040 4062 6263 6345 2545 4567 6768 684a 4a2a 2a09",
            6.0,
        ),
        '4' => ("5a50 5007 0767", 6.0),
        '5' => ("6000 0004 0444 4466 6668 684a 4a1a 1a08", 6.0),
        '6' => ("5020 2002 0208 082a 2a4a 4a68 6866 6644 4404", 6.0),
        '7' => ("0060 602a", 6.0),
        '8' => (
            "2040 4062 6263 6345 4525 2503 0302 0220 2507 0708 082a 2a4a 4a68 6867 6745",
            6.0,
        ),
        '9' => ("1a4a 4a68 6862 6240 4020 2002 0204 0426 2666", 6.0),
        'Ä' => ("0a03 0320 2040 4063 636a 0666 1d1d 5d5d", 6.0),
        'Ö' => ("2040 4062 6268 684a 4a2a 2a08 0802 0220 1d1d 5d5d", 6.0),
        'Ü' => ("0008 082a 2a4a 4a68 6860 1d1d 5d5d", 6.0),
        '-' => ("1545", 5.0),
        '/' => ("500a", 5.0),
        '+' => ("0565 3238", 6.0),
        '.' => ("1919", 2.0),
        ':' => ("1313 1818", 2.0),
        '(' => ("2002 0208 082a", 2.0),
        ')' => ("0022 2228 280a", 2.0),
        '!' => ("1016 1919", 2.0),
        '_' => ("0a6a", 6.0),
        _ => ("", 4.0),
    }
}

#[inline]
fn decode_coord(b: u8) -> f32 {
    match b {
        b'0'..=b'9' => f32::from(b - b'0'),
        b'a' => 10.0,
        b'd' => -3.0,
        _ => 0.0,
    }
}

fn expand_hud_text(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains('ß') {
        std::borrow::Cow::Owned(text.replace('ß', "SS"))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

/// Measure pixel width of `text` rendered at `height_px` via [`draw_hud_text`].
pub(crate) fn measure_hud_text_width(text: &str, height_px: f32) -> f32 {
    if text.is_empty() || height_px <= 0.0 {
        return 0.0;
    }
    let expanded = expand_hud_text(text);
    let mut total = 0.0f32;
    let mut count = 0usize;
    for ch in expanded.chars() {
        total += glyph_spec(ch).1;
        count += 1;
    }
    if count > 1 {
        total += TRACKING_UNITS * (count - 1) as f32;
    }
    total * (height_px / GLYPH_UNITS_H)
}

/// Render crisp anti-aliased military HUD capsule-stroke text with dark halo and drop shadow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_hud_text(
    rgb: &mut [u8],
    sz: usize,
    x: f32,
    y: f32,
    text: &str,
    height_px: f32,
    fill_rgb: [u8; 3],
    fill_alpha: f32,
    halo_rgb: [u8; 3],
    halo_alpha: f32,
    bold: bool,
) {
    if text.is_empty() || sz == 0 || height_px <= 0.5 {
        return;
    }
    let unit = height_px / GLYPH_UNITS_H;
    let stroke_r = (height_px * if bold { 0.088 } else { 0.068 }).max(0.55);
    let halo_r = if halo_alpha > 0.01 {
        stroke_r + (height_px * 0.11).clamp(1.0, 2.8)
    } else {
        stroke_r
    };
    let shadow_off = (height_px * 0.07).clamp(0.7, 1.5);
    let mut has_umlaut = false;
    let mut cursor_x = x;
    let mut segs: Vec<[f32; 4]> = Vec::new();
    let expanded = expand_hud_text(text);
    for ch in expanded.chars() {
        if matches!(ch, 'Ä' | 'Ö' | 'Ü' | 'ä' | 'ö' | 'ü') {
            has_umlaut = true;
        }
        let (encoded, adv) = glyph_spec(ch);
        for tok in encoded.split_ascii_whitespace() {
            let b = tok.as_bytes();
            if b.len() == 4 {
                segs.push([
                    cursor_x + decode_coord(b[0]) * unit,
                    y + decode_coord(b[1]) * unit,
                    cursor_x + decode_coord(b[2]) * unit,
                    y + decode_coord(b[3]) * unit,
                ]);
            }
        }
        cursor_x += (adv + TRACKING_UNITS) * unit;
    }
    if segs.is_empty() {
        return;
    }
    let (pad, top_extra) = (
        halo_r + shadow_off + 1.5,
        if has_umlaut { 3.2 * unit } else { 0.0 },
    );
    let (bx0, by0) = (
        (x - pad).floor().max(0.0) as usize,
        (y - top_extra - pad).floor().max(0.0) as usize,
    );
    let bx1 = (cursor_x + pad).ceil().min((sz - 1) as f32).max(0.0) as usize;
    let by1 = (y + height_px + pad).ceil().min((sz - 1) as f32).max(0.0) as usize;
    if bx0 > bx1 || by0 > by1 {
        return;
    }
    let (fill_f, halo_f) = (fill_rgb.map(|c| c as f32), halo_rgb.map(|c| c as f32));
    for py in by0..=by1 {
        let pfy = py as f32 + 0.5;
        for px in bx0..=bx1 {
            let pfx = px as f32 + 0.5;
            let (mut d_main, mut d_shad) = (f32::INFINITY, f32::INFINITY);
            for s in &segs {
                d_main = d_main.min(dist_to_segment(pfx, pfy, s[0], s[1], s[2], s[3]));
                if halo_alpha > 0.01 {
                    let ds =
                        dist_to_segment(pfx - shadow_off, pfy - shadow_off, s[0], s[1], s[2], s[3]);
                    d_shad = d_shad.min(ds);
                }
            }
            if d_main > halo_r + 1.0 && d_shad > stroke_r + 1.2 {
                continue;
            }
            let dst = &mut rgb[(py * sz + px) * 3..(py * sz + px) * 3 + 3];
            if halo_alpha > 0.01 {
                let h = ((halo_r + 0.65 - d_main) / 1.3).clamp(0.0, 1.0) * halo_alpha;
                let s = ((stroke_r + 1.0 - d_shad) / 1.4).clamp(0.0, 1.0) * (halo_alpha * 0.55);
                if h.max(s) > 0.004 {
                    blend_pixel(dst, halo_f, h.max(s));
                }
            }
            let f_cov = ((stroke_r + 0.55 - d_main) / 1.05).clamp(0.0, 1.0) * fill_alpha;
            if f_cov > 0.004 {
                blend_pixel(dst, fill_f, f_cov);
            }
        }
    }
}

/// Draw an anti-aliased rounded translucent badge rectangle with a 1 px crisp border.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_rounded_badge(
    rgb: &mut [u8],
    sz: usize,
    x0: f32,
    y0: f32,
    w: f32,
    h: f32,
    radius: f32,
    fill_rgb: [u8; 3],
    fill_alpha: f32,
    border_rgb: [u8; 3],
    border_alpha: f32,
) {
    if sz == 0 || w <= 0.0 || h <= 0.0 {
        return;
    }
    let (hw, hh, r) = (w * 0.5, h * 0.5, radius.clamp(0.0, (w * 0.5).min(h * 0.5)));
    let (cx, cy) = (x0 + hw, y0 + hh);
    let (bx0, by0) = (
        (x0 - 1.5).floor().max(0.0) as usize,
        (y0 - 1.5).floor().max(0.0) as usize,
    );
    let bx1 = (x0 + w + 1.5).ceil().min((sz - 1) as f32).max(0.0) as usize;
    let by1 = (y0 + h + 1.5).ceil().min((sz - 1) as f32).max(0.0) as usize;
    let fill_f = fill_rgb.map(|c| c as f32);
    let border_f = border_rgb.map(|c| c as f32);
    for py in by0..=by1 {
        let dy = (py as f32 + 0.5 - cy).abs() - (hh - r);
        for px in bx0..=bx1 {
            let dx = (px as f32 + 0.5 - cx).abs() - (hw - r);
            let out = (dx.max(0.0) * dx.max(0.0) + dy.max(0.0) * dy.max(0.0)).sqrt();
            let dist = out + dx.max(dy).min(0.0) - r;
            if dist <= 1.0 {
                let dst = &mut rgb[(py * sz + px) * 3..(py * sz + px) * 3 + 3];
                blend_pixel(dst, fill_f, (0.5 - dist).clamp(0.0, 1.0) * fill_alpha);
                if border_alpha > 0.004 && dist > -2.0 {
                    let ring = (1.0 - (dist + 0.55).abs() / 0.85).clamp(0.0, 1.0);
                    if ring > 0.004 {
                        blend_pixel(dst, border_f, ring * border_alpha);
                    }
                }
            }
        }
    }
}

/// Draw a compact top-right North chevron compass badge anchored to `(right_margin, top_margin)`.
pub(crate) fn draw_north_compass(
    rgb: &mut [u8],
    sz: usize,
    right_margin: f32,
    top_margin: f32,
    w: f32,
) {
    let (h, x0, y0) = (w * 1.24, sz as f32 - right_margin - w, top_margin);
    draw_rounded_badge(
        rgb,
        sz,
        x0,
        y0,
        w,
        h,
        w * 0.2,
        [12, 16, 22],
        0.78,
        [186, 204, 224],
        0.52,
    );
    let (cx, tip_y, base_y, notch_y, hs) = (
        x0 + w * 0.5,
        y0 + h * 0.14,
        y0 + h * 0.52,
        y0 + h * 0.43,
        w * 0.29,
    );
    let (bx0, bx1) = (
        (cx - hs - 1.0).floor().max(0.0) as usize,
        (cx + hs + 1.0).ceil().min((sz - 1) as f32).max(0.0) as usize,
    );
    let (by0, by1) = (
        (tip_y - 1.0).floor().max(0.0) as usize,
        (base_y + 1.0).ceil().min((sz - 1) as f32).max(0.0) as usize,
    );
    for py in by0..=by1 {
        let pfy = py as f32 + 0.5;
        for px in bx0..=bx1 {
            let pfx = px as f32 + 0.5;
            let l = in_tri(pfx, pfy, [cx, tip_y], [cx - hs, base_y], [cx, notch_y]);
            if l || in_tri(pfx, pfy, [cx, tip_y], [cx, notch_y], [cx + hs, base_y]) {
                let col = if l {
                    [242.0, 96.0, 66.0]
                } else {
                    [242.0, 246.0, 252.0]
                };
                blend_pixel(
                    &mut rgb[(py * sz + px) * 3..(py * sz + px) * 3 + 3],
                    col,
                    0.96,
                );
            }
        }
    }
    let nh = (w * 0.34).max(7.0);
    let nw = measure_hud_text_width("N", nh);
    draw_hud_text(
        rgb,
        sz,
        cx - nw * 0.5,
        y0 + h * 0.58,
        "N",
        nh,
        [240, 246, 252],
        0.96,
        [8, 12, 16],
        0.72,
        true,
    );
}

#[inline]
pub(crate) fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (abx, aby) = (bx - ax, by - ay);
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-6 {
        let (dx, dy) = (px - ax, py - ay);
        return (dx * dx + dy * dy).sqrt();
    }
    let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
    let (dx, dy) = (px - (ax + t * abx), py - (ay + t * aby));
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn in_tri(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
    let d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
    let d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
    !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0))
}
