//! Fast pure-Rust z-buffered software 3D StudioMDL preview rasterizer (zero GPU contention).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use glam::{DVec2, DVec3, Vec3};

use crate::model_mesh::{ViewModelAsset, ViewModelSubmesh, source_angle_matrix};
use crate::textures::{TextureUpload, canonical_material_key};

const DEG_TO_RAD: f64 = PI / 180.0;

struct PV {
    sx: f32,
    sy: f32,
    inv_z: f32,
    normal: Vec3,
    uv: [f32; 2],
}

/// Renders a rotated 3D studio thumbnail of `asset` into tightly packed RGBA8 pixels (`w * h * 4`).
pub fn render_model_preview_software(
    asset: &ViewModelAsset,
    textures: &[TextureUpload],
    yaw_deg: f64,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut rgba = build_studio_backdrop(w, h);
    let mut zbuf = vec![f32::INFINITY; w * h];
    let tex_map: BTreeMap<String, &TextureUpload> = textures
        .iter()
        .filter(|t| {
            t.width > 0 && t.height > 0 && t.rgba8.len() == (t.width * t.height * 4) as usize
        })
        .map(|t| (canonical_material_key(&t.material), t))
        .collect();

    let bmin = DVec3::from_array(asset.bounds_min.map(f64::from));
    let bmax = DVec3::from_array(asset.bounds_max.map(f64::from));
    let center = (bmin + bmax) * 0.5;
    let radius = ((bmax - bmin) * 0.5)
        .max(DVec3::splat(4.0))
        .length()
        .max(8.0);
    let rot = source_angle_matrix(0.0, if yaw_deg.is_finite() { yaw_deg } else { 0.0 }, 0.0);
    let elev = DVec2::from_angle(22.0 * DEG_TO_RAD);
    let cam_dir = DVec3::new(0.0, -elev.x, elev.y).normalize();
    let hfov = DVec2::from_angle(22.0 * DEG_TO_RAD);
    let eye = cam_dir * (radius / hfov.y * 1.24);
    let fwd = (-cam_dir).normalize();
    let right = fwd.cross(DVec3::Z).normalize();
    let up = right.cross(fwd).normalize();
    let tan_h = hfov.y / hfov.x;
    let (px_s, py_s) = (1.0 / (tan_h * (w as f64) / (h as f64)), 1.0 / tan_h);
    let cam_view = cam_dir.as_vec3();

    for trans_pass in [false, true] {
        for sub in &asset.submeshes {
            let is_trans = sub.translucent && !sub.alpha_test;
            if is_trans != trans_pass || sub.vertices.is_empty() || sub.indices.len() < 3 {
                continue;
            }
            let proj: Vec<Option<PV>> = sub
                .vertices
                .iter()
                .map(|v| {
                    let wp = rot * (DVec3::from_array(v.position.map(f64::from)) - center);
                    let rel = wp - eye;
                    let cz = rel.dot(fwd);
                    if cz <= 0.1 {
                        return None;
                    }
                    let sx = (((rel.dot(right) / cz) * px_s * 0.5 + 0.5) * w as f64) as f32;
                    let sy = ((0.5 - (rel.dot(up) / cz) * py_s * 0.5) * h as f64) as f32;
                    let wn = (rot * DVec3::from_array(v.normal.map(f64::from)))
                        .normalize_or_zero()
                        .as_vec3();
                    Some(PV {
                        sx,
                        sy,
                        inv_z: (1.0 / cz) as f32,
                        normal: wn,
                        uv: v.uv,
                    })
                })
                .collect();
            let tex = tex_map.get(&canonical_material_key(&sub.material)).copied();
            raster_submesh(
                sub, &proj, tex, is_trans, cam_view, w, h, &mut rgba, &mut zbuf,
            );
        }
    }
    rgba
}

#[allow(clippy::too_many_arguments)]
fn raster_submesh(
    sub: &ViewModelSubmesh,
    proj: &[Option<PV>],
    tex: Option<&TextureUpload>,
    is_trans: bool,
    cam_view: Vec3,
    w: usize,
    h: usize,
    rgba: &mut [u8],
    zbuf: &mut [f32],
) {
    let double_sided = sub.no_cull || sub.alpha_test || is_trans;
    let sun_dir = Vec3::new(0.62, -0.46, 0.64).normalize();
    let fill_dir = Vec3::new(-0.68, 0.25, 0.55).normalize();
    for tri in sub.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (Some(Some(v0)), Some(Some(v1)), Some(Some(v2))) =
            (proj.get(i0), proj.get(i1), proj.get(i2))
        else {
            continue;
        };
        let area = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
        if area.abs() < 1e-4 || (area < 0.0 && !double_sided) {
            continue;
        }
        let (p0, p1, p2, flip) = if area > 0.0 {
            (v0, v1, v2, 1.0f32)
        } else {
            (v0, v2, v1, -1.0f32)
        };
        let inv_a = 1.0 / area.abs();
        let x0 = p0.sx.min(p1.sx).min(p2.sx).floor().max(0.0) as usize;
        let x1 = p0.sx.max(p1.sx).max(p2.sx).ceil().min((w - 1) as f32) as usize;
        let y0 = p0.sy.min(p1.sy).min(p2.sy).floor().max(0.0) as usize;
        let y1 = p0.sy.max(p1.sy).max(p2.sy).ceil().min((h - 1) as f32) as usize;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let w0 = edge_fn(p1.sx, p1.sy, p2.sx, p2.sy, px, py) * inv_a;
                let w1 = edge_fn(p2.sx, p2.sy, p0.sx, p0.sy, px, py) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let inv_z = w0 * p0.inv_z + w1 * p1.inv_z + w2 * p2.inv_z;
                let idx = y * w + x;
                if inv_z <= 0.0 || (1.0 / inv_z) >= zbuf[idx] {
                    continue;
                }
                let d = 1.0 / inv_z;
                let u = (w0 * p0.uv[0] * p0.inv_z
                    + w1 * p1.uv[0] * p1.inv_z
                    + w2 * p2.uv[0] * p2.inv_z)
                    * d;
                let v = (w0 * p0.uv[1] * p0.inv_z
                    + w1 * p1.uv[1] * p1.inv_z
                    + w2 * p2.uv[1] * p2.inv_z)
                    * d;
                let s = sample_tex(tex, u, v, sub.tint_rgb);
                if (sub.alpha_test && s[3] < 90) || (is_trans && s[3] < 6) {
                    continue;
                }
                let n =
                    (p0.normal * w0 + p1.normal * w1 + p2.normal * w2).normalize_or_zero() * flip;
                let rgb = if sub.unlit {
                    [s[0], s[1], s[2]]
                } else {
                    shade(s, n, sun_dir, fill_dir, cam_view)
                };
                let o = idx * 4;
                if is_trans {
                    let a = f32::from(s[3]) / 255.0;
                    for c in 0..3 {
                        rgba[o + c] = (f32::from(rgb[c]) * a + f32::from(rgba[o + c]) * (1.0 - a))
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                } else {
                    zbuf[idx] = d;
                    rgba[o..o + 3].copy_from_slice(&rgb);
                }
                rgba[o + 3] = 255;
            }
        }
    }
}

fn build_studio_backdrop(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let (hw, hh, inv_h) = (w as f32 * 0.5, h as f32 * 0.5, 1.0 / h.max(1) as f32);
    for y in 0..h {
        let vt = 1.0 - y as f32 * inv_h;
        for x in 0..w {
            let (dx, dy) = (
                (x as f32 - hw) / hw.max(1.0),
                (y as f32 - hh * 0.85) / hh.max(1.0),
            );
            let glow = (1.0 - (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0)) * 18.0;
            let i = (y * w + x) * 4;
            out[i] = (30.0 + vt * 18.0 + glow).clamp(0.0, 255.0) as u8;
            out[i + 1] = (34.0 + vt * 20.0 + glow).clamp(0.0, 255.0) as u8;
            out[i + 2] = (42.0 + vt * 26.0 + glow * 1.15).clamp(0.0, 255.0) as u8;
            out[i + 3] = 255;
        }
    }
    out
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
}

fn sample_tex(tex: Option<&TextureUpload>, u: f32, v: f32, tint: [f32; 3]) -> [u8; 4] {
    let b = tex.map_or([184, 190, 198, 255], |t| {
        let uu = (u.rem_euclid(1.0) * t.width as f32) as usize % t.width as usize;
        let vv = (v.rem_euclid(1.0) * t.height as f32) as usize % t.height as usize;
        let i = (vv * t.width as usize + uu) * 4;
        [t.rgba8[i], t.rgba8[i + 1], t.rgba8[i + 2], t.rgba8[i + 3]]
    });
    [
        (f32::from(b[0]) * tint[0]).clamp(0.0, 255.0) as u8,
        (f32::from(b[1]) * tint[1]).clamp(0.0, 255.0) as u8,
        (f32::from(b[2]) * tint[2]).clamp(0.0, 255.0) as u8,
        b[3],
    ]
}

fn shade(s: [u8; 4], n: Vec3, sun: Vec3, fill: Vec3, view: Vec3) -> [u8; 3] {
    let (ns, nf, hemi) = (n.dot(sun).max(0.0), n.dot(fill).max(0.0), n.z * 0.5 + 0.5);
    let rim = (1.0 - n.dot(view).clamp(0.0, 1.0)).powf(2.6) * 0.28;
    [
        (f32::from(s[0]) * (0.24 + 0.20 * hemi + ns * 0.78 + nf * 0.14 + rim * 0.75))
            .clamp(0.0, 255.0) as u8,
        (f32::from(s[1]) * (0.25 + 0.22 * hemi + ns * 0.74 + nf * 0.19 + rim * 0.90))
            .clamp(0.0, 255.0) as u8,
        (f32::from(s[2]) * (0.28 + 0.26 * hemi + ns * 0.68 + nf * 0.26 + rim * 1.15))
            .clamp(0.0, 255.0) as u8,
    ]
}
