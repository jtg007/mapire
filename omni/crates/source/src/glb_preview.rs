//! Pure-Rust isometric transparent software preview PNG renderer for `.glb` -> `.mprefab`
//! (zero external crates, zero stdlib float trig — uses `glam::DVec2::from_angle`).

use glam::{DVec2, DVec3};

use crate::glb_parse::GlbMaterialData;
use crate::image_decode::encode_png_rgba8;

pub(crate) struct PreviewSubmesh<'a> {
    pub vertices: &'a [[f32; 3]],
    pub indices: &'a [[u32; 3]],
    pub material: &'a GlbMaterialData,
}

/// Render a deterministic transparent isometric `size_px x size_px` PNG preview of a mesh scene.
pub(crate) fn render_isometric_preview_png(
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    submeshes: &[PreviewSubmesh<'_>],
    size_px: u32,
) -> Result<Vec<u8>, String> {
    let px = size_px.clamp(64, 512) as usize;
    let mut color = vec![0u8; px * px * 4];
    let mut zbuf = vec![f64::INFINITY; px * px];

    let bmin = DVec3::from_array(bounds_min);
    let bmax = DVec3::from_array(bounds_max);
    let center = (bmin + bmax) * 0.5;
    let radius = ((bmax - bmin).length() * 0.5).max(1.0);

    // Isometric 3/4 view basis via `glam::DVec2::from_angle` (no raw stdlib trig).
    let yaw = DVec2::from_angle(38.0f64.to_radians()); // (cos, sin)
    let pitch = DVec2::from_angle(26.0f64.to_radians());
    let cam_fwd = DVec3::new(-yaw.y * pitch.x, -yaw.x * pitch.x, -pitch.y).normalize();
    let cam_right = cam_fwd.cross(DVec3::Z).normalize_or(DVec3::X);
    let cam_up = cam_right.cross(cam_fwd).normalize_or(DVec3::Z);
    let light_dir = DVec3::new(0.45, -0.55, 0.70).normalize();

    let scale = (px as f64 * 0.42) / radius;
    let cx = px as f64 * 0.5;
    let cy = px as f64 * 0.52;

    let total_tris: usize = submeshes.iter().map(|s| s.indices.len()).sum();
    let stride = (total_tris / 4000).max(1);

    for sub in submeshes {
        let base_rgb = material_mean_rgb(sub.material);
        for tri in sub.indices.iter().step_by(stride) {
            let p0 = DVec3::from_array(sub.vertices[tri[0] as usize].map(f64::from)) - center;
            let p1 = DVec3::from_array(sub.vertices[tri[1] as usize].map(f64::from)) - center;
            let p2 = DVec3::from_array(sub.vertices[tri[2] as usize].map(f64::from)) - center;
            let fn_v = (p1 - p0).cross(p2 - p0);
            let fn_len = fn_v.length();
            if fn_len <= 1e-9 {
                continue;
            }
            let n = fn_v / fn_len;
            if !sub.material.double_sided && n.dot(cam_fwd) > 0.12 {
                continue;
            }
            let ndotl = n.dot(light_dir).max(0.0);
            let shade = 0.34 + 0.66 * ndotl;
            let rgba = [
                (base_rgb[0] * shade).round().clamp(0.0, 255.0) as u8,
                (base_rgb[1] * shade).round().clamp(0.0, 255.0) as u8,
                (base_rgb[2] * shade).round().clamp(0.0, 255.0) as u8,
                255u8,
            ];
            let s0 = project(p0, cam_right, cam_up, cam_fwd, scale, cx, cy);
            let s1 = project(p1, cam_right, cam_up, cam_fwd, scale, cx, cy);
            let s2 = project(p2, cam_right, cam_up, cam_fwd, scale, cx, cy);
            rasterize_triangle(&mut color, &mut zbuf, px, s0, s1, s2, rgba);
        }
    }

    encode_png_rgba8(px as u32, px as u32, &color)
}

#[inline]
fn project(
    p: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
    scale: f64,
    cx: f64,
    cy: f64,
) -> (f64, f64, f64) {
    (
        p.dot(right) * scale + cx,
        -p.dot(up) * scale + cy,
        p.dot(fwd),
    )
}

fn rasterize_triangle(
    color: &mut [u8],
    zbuf: &mut [f64],
    px: usize,
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    c: (f64, f64, f64),
    rgba: [u8; 4],
) {
    let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
    if area.abs() < 1e-6 {
        return;
    }
    let min_x = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
    let max_x = (a.0.max(b.0).max(c.0).ceil() as usize).min(px.saturating_sub(1));
    let min_y = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
    let max_y = (a.1.max(b.1).max(c.1).ceil() as usize).min(px.saturating_sub(1));
    let inv_area = 1.0 / area;

    for y in min_y..=max_y {
        let py = y as f64 + 0.5;
        for x in min_x..=max_x {
            let pxx = x as f64 + 0.5;
            let w0 = ((b.0 - pxx) * (c.1 - py) - (c.0 - pxx) * (b.1 - py)) * inv_area;
            let w1 = ((c.0 - pxx) * (a.1 - py) - (a.0 - pxx) * (c.1 - py)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                let idx = y * px + x;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                    let off = idx * 4;
                    color[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
    }
}

fn material_mean_rgb(mat: &GlbMaterialData) -> [f64; 3] {
    if let Some((_, _, ref rgba)) = mat.base_color_rgba
        && rgba.len() >= 4
    {
        let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
        let n = (rgba.len() / 4) as f64;
        for px in rgba.chunks_exact(4) {
            sr += u64::from(px[0]);
            sg += u64::from(px[1]);
            sb += u64::from(px[2]);
        }
        return [
            (sr as f64 / n) * f64::from(mat.base_color_factor[0]),
            (sg as f64 / n) * f64::from(mat.base_color_factor[1]),
            (sb as f64 / n) * f64::from(mat.base_color_factor[2]),
        ];
    }
    [
        f64::from(mat.base_color_factor[0]) * 255.0,
        f64::from(mat.base_color_factor[1]) * 255.0,
        f64::from(mat.base_color_factor[2]) * 255.0,
    ]
}
