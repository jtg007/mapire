//! Software 3D billboard & trail preview rasterizer for `.pcf` particle effects.
//!
//! Renders true additive (`dst + src * a`) and alpha (`lerp`) blending, back-to-front depth
//! sorting, a 64 HU horizon reference ring, and stable auto-framing with zero GPU contention.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use glam::{DVec2, DVec3};

use crate::particle_sprites::{det_exp, source_drag_rate, synthesize_particle_sprite_rgba};
use crate::particles::{ParticleBillboard, ViewParticleEffect, evaluate_particle_effect};
use crate::textures::{TextureUpload, canonical_material_key};

const DEG_TO_RAD: f64 = PI / 180.0;
const PREVIEW_SEED: u64 = 0x43B0_5EED_CAFE_BABE;
const REF_RING_RADIUS_HU: f64 = 64.0;
const REF_RING_SEGMENTS: usize = 48;

#[derive(Clone, Copy)]
struct SpriteBuf<'a> {
    width: u32,
    height: u32,
    rgba: &'a [u8],
}
struct CamBasis {
    eye: DVec3,
    fwd: DVec3,
    right: DVec3,
    up: DVec3,
    px_s: f64,
    py_s: f64,
    w: usize,
    h: usize,
}

impl CamBasis {
    fn project(&self, p: DVec3) -> Option<(f64, f64)> {
        let rel = p - self.eye;
        let cz = rel.dot(self.fwd);
        if cz <= 1.0 {
            return None;
        }
        let sx = ((rel.dot(self.right) / cz) * self.px_s * 0.5 + 0.5) * (self.w as f64);
        let sy = (0.5 - (rel.dot(self.up) / cz) * self.py_s * 0.5) * (self.h as f64);
        Some((sx, sy))
    }
}

/// Renders a yaw-orbited 3D preview of `effect` at `time_sec` into tightly packed RGBA8 pixels.
pub fn render_particle_preview_software(
    effect: &ViewParticleEffect,
    textures: &[TextureUpload],
    yaw_deg: f64,
    time_sec: f64,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut rgba = build_particle_backdrop(w, h);
    let mut billboards = Vec::new();
    evaluate_particle_effect(
        effect,
        DVec3::ZERO,
        [0.0; 3],
        time_sec,
        PREVIEW_SEED,
        &mut billboards,
    );

    let (center, radius) = stable_framing(effect);
    let yaw_sc = DVec2::from_angle(if yaw_deg.is_finite() { yaw_deg } else { 0.0 } * DEG_TO_RAD);
    let elev = DVec2::from_angle(18.0 * DEG_TO_RAD);
    let cam_dir = DVec3::new(yaw_sc.x * elev.x, -yaw_sc.y * elev.x, elev.y).normalize();
    let hfov = DVec2::from_angle(22.0 * DEG_TO_RAD);
    let eye = center + cam_dir * (radius / hfov.y * 1.28).max(72.0);
    let fwd = (center - eye).normalize();
    let right = fwd.cross(DVec3::Z).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let tan_h = hfov.y / hfov.x;
    let cam = CamBasis {
        eye,
        fwd,
        right,
        up,
        px_s: 1.0 / (tan_h * w as f64 / h as f64),
        py_s: 1.0 / tan_h,
        w,
        h,
    };

    draw_reference_ring(&cam, &mut rgba);

    let tex_map: BTreeMap<String, &TextureUpload> = textures
        .iter()
        .filter(|t| {
            t.width > 0 && t.height > 0 && t.rgba8.len() == (t.width * t.height * 4) as usize
        })
        .map(|t| (canonical_material_key(&t.material), t))
        .collect();
    let mut proc_cache: BTreeMap<(String, bool), Vec<u8>> = BTreeMap::new();
    for bb in &billboards {
        let key = canonical_material_key(&bb.material);
        if !tex_map.contains_key(&key) {
            proc_cache
                .entry((key, bb.additive))
                .or_insert_with(|| synthesize_particle_sprite_rgba(&bb.material, bb.additive, 64));
        }
    }

    let mut sorted: Vec<(f64, &ParticleBillboard)> = billboards
        .iter()
        .filter_map(|bb| {
            let cz = (DVec3::from_array(bb.pos) - eye).dot(fwd);
            (cz > 1.0).then_some((cz, bb))
        })
        .collect();
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (cz, bb) in sorted {
        let key = canonical_material_key(&bb.material);
        let sprite = if let Some(t) = tex_map.get(&key) {
            SpriteBuf {
                width: t.width,
                height: t.height,
                rgba: &t.rgba8,
            }
        } else {
            SpriteBuf {
                width: 64,
                height: 64,
                rgba: &proc_cache[&(key, bb.additive)],
            }
        };
        let pos = DVec3::from_array(bb.pos);
        let Some((sx, sy)) = cam.project(pos) else {
            continue;
        };
        let half_px = (f64::from(bb.radius) / cz) * cam.py_s * 0.5 * (h as f64);
        if bb.is_trail {
            let vel = DVec3::from_array(bb.vel);
            let dir = vel.normalize_or_zero();
            let axis = if dir.length_squared() > 0.25 { dir } else { up };
            let tail = pos - axis * f64::from(bb.trail_len.max(bb.radius * 2.0));
            if let Some((tx, ty)) = cam.project(tail) {
                raster_trail(
                    sx,
                    sy,
                    tx,
                    ty,
                    half_px.max(1.0),
                    bb,
                    sprite,
                    w,
                    h,
                    &mut rgba,
                );
                continue;
            }
        }
        raster_billboard(sx, sy, half_px, bb, sprite, w, h, &mut rgba);
    }
    rgba
}

fn stable_framing(effect: &ViewParticleEffect) -> (DVec3, f64) {
    let fin = |v: f32, def: f64| {
        if v.is_finite() { f64::from(v) } else { def }
    };
    let (mut z_min, mut z_max, mut r_xy) = (-16.0f64, 72.0f64, REF_RING_RADIUS_HU);
    for l in &effect.layers {
        let life = fin(l.lifetime_max, 1.0)
            .max(fin(l.lifetime_min, 0.5))
            .clamp(0.1, 2.5);
        let sr = fin(l.spawn_radius_max, 0.0).clamp(0.0, 256.0);
        let pr = (fin(l.radius_max, 8.0)
            .max(fin(l.base_radius, 8.0))
            .clamp(2.0, 128.0))
            * fin(l.radius_start_scale, 1.0)
                .max(fin(l.radius_end_scale, 1.0))
                .clamp(0.5, 6.0);
        let drag = source_drag_rate(l.drag);
        let ts = if drag < 1e-3 {
            life
        } else {
            (1.0 - det_exp(-drag * life)) / drag
        };
        let speed = fin(l.speed_max, 0.0).abs().min(360.0);
        let lv = DVec3::new(
            fin(l.local_vel_max[0], 0.0).abs().min(360.0),
            fin(l.local_vel_max[1], 0.0).abs().min(360.0),
            fin(l.local_vel_max[2], 0.0).abs().min(360.0),
        );
        let gz = fin(l.gravity[2], 0.0).clamp(-1200.0, 1200.0);
        let g_disp_z = if drag < 1e-3 {
            0.5 * gz * life * life
        } else {
            (gz / drag) * (life - ts)
        }
        .clamp(-240.0, 320.0);
        let lv_z = (lv.z * ts * 0.65).clamp(0.0, 240.0);
        r_xy = r_xy.max(sr + (speed + lv.x.max(lv.y)) * ts * 0.55 + pr);
        z_max = z_max.max(sr + lv_z + g_disp_z.max(0.0) * 0.72 + pr);
        z_min = z_min.min(-sr + g_disp_z.min(0.0) * 0.5 - pr);
    }
    (
        DVec3::new(0.0, 0.0, ((z_min + z_max) * 0.5).clamp(0.0, 180.0)),
        ((z_max - z_min) * 0.52).max(r_xy).clamp(56.0, 420.0),
    )
}

#[allow(clippy::too_many_arguments)]
fn raster_billboard(
    cx: f64,
    cy: f64,
    half_px: f64,
    bb: &ParticleBillboard,
    sprite: SpriteBuf<'_>,
    w: usize,
    h: usize,
    rgba: &mut [u8],
) {
    if !half_px.is_finite() || half_px < 0.4 {
        return;
    }
    let span = (half_px * 1.42).min((w.max(h) as f64) * 1.5);
    let (x0, x1) = (
        (cx - span).floor().max(0.0) as usize,
        (cx + span).ceil().min((w - 1) as f64) as usize,
    );
    let (y0, y1) = (
        (cy - span).floor().max(0.0) as usize,
        (cy + span).ceil().min((h - 1) as f64) as usize,
    );
    let sc = DVec2::from_angle(f64::from(bb.rotation_rad));
    let inv_size = 0.5 / half_px;
    let [u0, v0, u1, v1] = bb.uv_rect;
    for y in y0..=y1 {
        let dy = (y as f64 + 0.5) - cy;
        for x in x0..=x1 {
            let dx = (x as f64 + 0.5) - cx;
            let lx = (dx * sc.x + dy * sc.y) * inv_size;
            let ly = (-dx * sc.y + dy * sc.x) * inv_size;
            if lx.abs() <= 0.5 && ly.abs() <= 0.5 {
                blend_sample(
                    x,
                    y,
                    w,
                    u0 + (lx as f32 + 0.5) * (u1 - u0),
                    v0 + (ly as f32 + 0.5) * (v1 - v0),
                    bb,
                    sprite,
                    rgba,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn raster_trail(
    hx: f64,
    hy: f64,
    tx: f64,
    ty: f64,
    half_w: f64,
    bb: &ParticleBillboard,
    sprite: SpriteBuf<'_>,
    w: usize,
    h: usize,
    rgba: &mut [u8],
) {
    let dir = DVec2::new(hx - tx, hy - ty);
    let len = dir.length();
    if len < 1.0 {
        return raster_billboard(hx, hy, half_w, bb, sprite, w, h, rgba);
    }
    let ax = dir / len;
    let perp = DVec2::new(-ax.y, ax.x);
    let (ix0, ix1) = (
        (hx.min(tx) - half_w).floor().max(0.0) as usize,
        (hx.max(tx) + half_w).ceil().min((w - 1) as f64) as usize,
    );
    let (iy0, iy1) = (
        (hy.min(ty) - half_w).floor().max(0.0) as usize,
        (hy.max(ty) + half_w).ceil().min((h - 1) as f64) as usize,
    );
    let [u0, v0, u1, v1] = bb.uv_rect;
    for y in iy0..=iy1 {
        for x in ix0..=ix1 {
            let p = DVec2::new((x as f64 + 0.5) - tx, (y as f64 + 0.5) - ty);
            let along = p.dot(ax) / len;
            let across = p.dot(perp) / (half_w * 2.0);
            if (0.0..=1.0).contains(&along) && across.abs() <= 0.5 {
                blend_sample(
                    x,
                    y,
                    w,
                    u0 + (across as f32 + 0.5) * (u1 - u0),
                    v0 + (1.0 - along as f32) * (v1 - v0),
                    bb,
                    sprite,
                    rgba,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn blend_sample(
    x: usize,
    y: usize,
    w: usize,
    u: f32,
    v: f32,
    bb: &ParticleBillboard,
    sprite: SpriteBuf<'_>,
    rgba: &mut [u8],
) {
    let sx = (u.clamp(0.0, 0.9999) * sprite.width as f32) as usize;
    let sy = (v.clamp(0.0, 0.9999) * sprite.height as f32) as usize;
    let si = (sy * sprite.width as usize + sx) * 4;
    let a = ((f32::from(sprite.rgba[si + 3]) / 255.0) * bb.color_rgba[3]).clamp(0.0, 1.0);
    if a < 0.004 {
        return;
    }
    let o = (y * w + x) * 4;
    for c in 0..3 {
        let src = (f32::from(sprite.rgba[si + c]) / 255.0) * bb.color_rgba[c] * 255.0;
        let dst = f32::from(rgba[o + c]);
        rgba[o + c] = if bb.additive {
            (dst + src * a).clamp(0.0, 255.0) as u8
        } else {
            (dst * (1.0 - a) + src * a).clamp(0.0, 255.0) as u8
        };
    }
    rgba[o + 3] = 255;
}

fn draw_reference_ring(cam: &CamBasis, rgba: &mut [u8]) {
    for i in 0..REF_RING_SEGMENTS {
        let a0 =
            DVec2::from_angle(TAU * (i as f64) / (REF_RING_SEGMENTS as f64)) * REF_RING_RADIUS_HU;
        let a1 = DVec2::from_angle(TAU * ((i + 1) as f64) / (REF_RING_SEGMENTS as f64))
            * REF_RING_RADIUS_HU;
        if let (Some(s0), Some(s1)) = (
            cam.project(DVec3::new(a0.x, a0.y, 0.0)),
            cam.project(DVec3::new(a1.x, a1.y, 0.0)),
        ) {
            draw_line(s0, s1, [92.0, 118.0, 152.0], 0.36, cam.w, cam.h, rgba);
        }
    }
    for (p0, p1) in [
        (DVec3::new(-16.0, 0.0, 0.0), DVec3::new(16.0, 0.0, 0.0)),
        (DVec3::new(0.0, -16.0, 0.0), DVec3::new(0.0, 16.0, 0.0)),
    ] {
        if let (Some(s0), Some(s1)) = (cam.project(p0), cam.project(p1)) {
            draw_line(s0, s1, [120.0, 150.0, 190.0], 0.42, cam.w, cam.h, rgba);
        }
    }
}

fn draw_line(
    p0: (f64, f64),
    p1: (f64, f64),
    col: [f32; 3],
    alpha: f32,
    w: usize,
    h: usize,
    rgba: &mut [u8],
) {
    let steps = (p1.0 - p0.0).abs().max((p1.1 - p0.1).abs()).ceil() as usize;
    if steps == 0 {
        return;
    }
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        let (x, y) = (
            (p0.0 + (p1.0 - p0.0) * t).round() as isize,
            (p0.1 + (p1.1 - p0.1) * t).round() as isize,
        );
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            let o = ((y as usize) * w + (x as usize)) * 4;
            for c in 0..3 {
                rgba[o + c] = (f32::from(rgba[o + c]) * (1.0 - alpha) + col[c] * alpha)
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn build_particle_backdrop(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let (hw, hh, inv_h) = (w as f32 * 0.5, h as f32 * 0.5, 1.0 / h.max(1) as f32);
    for y in 0..h {
        let vt = 1.0 - y as f32 * inv_h;
        for x in 0..w {
            let (dx, dy) = (
                (x as f32 - hw) / hw.max(1.0),
                (y as f32 - hh * 0.78) / hh.max(1.0),
            );
            let glow = (1.0 - (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0)) * 14.0;
            let i = (y * w + x) * 4;
            out[i] = (17.0 + vt * 12.0 + glow).clamp(0.0, 255.0) as u8;
            out[i + 1] = (19.0 + vt * 14.0 + glow).clamp(0.0, 255.0) as u8;
            out[i + 2] = (24.0 + vt * 18.0 + glow * 1.15).clamp(0.0, 255.0) as u8;
            out[i + 3] = 255;
        }
    }
    out
}
