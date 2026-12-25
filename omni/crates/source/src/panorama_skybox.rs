//! Equirectangular 360° panorama -> 6-face Source skybox (`RGBA16F` HDR / `BGR888` LDR)
//! & automatic sun/ambient/horizon-fog extraction (zero raw CPU trig, Paket 6.3b).

use std::fs;
use std::path::{Path, PathBuf};

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::panorama_decode::DecodedPanorama;
use crate::skybox::SKYBOX_CUBE_SUFFIXES;
use crate::vpk::AssetError;
use crate::vtf_hdr_write::{
    VTF_SKYBOX_FLAGS, aces_tonemap, encode_vtf_72_bgr888_skybox, encode_vtf_72_rgba16f,
    linear_to_srgb_f32,
};

const MIN_FACE_SIZE: u32 = 64;
const MAX_FACE_SIZE: u32 = 1024;
const DITHER_SEED_BASE: u64 = 2026_1130;

/// Output VTF encoding for converted skybox faces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanoramaVtfFormat {
    #[default]
    HdrRgba16f,
    LdrBgr888,
}

/// Options controlling [`convert_panorama_to_skybox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoramaConvertOptions {
    pub skyname: String,
    #[serde(default = "default_face_size")]
    pub face_size: u32,
    #[serde(default)]
    pub format: PanoramaVtfFormat,
    #[serde(default)]
    pub exposure_ev: f32,
    #[serde(default)]
    pub rotation_deg: f32,
    #[serde(default = "default_true")]
    pub write_ldr_fallback: bool,
}

fn default_face_size() -> u32 {
    512
}

fn default_true() -> bool {
    true
}

impl Default for PanoramaConvertOptions {
    fn default() -> Self {
        Self {
            skyname: "custom_sky".to_owned(),
            face_size: default_face_size(),
            format: PanoramaVtfFormat::HdrRgba16f,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            write_ldr_fallback: true,
        }
    }
}

/// Sun, sky ambient, and horizon-fog parameters automatically extracted from a panorama.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoramaAtmosphere {
    pub sun_pitch_deg: f64,
    pub sun_yaw_deg: f64,
    pub sun_light: String,
    pub ambient_light: String,
    pub env_sun_color: String,
    pub fog_color: String,
}

/// Files and atmosphere metadata produced by [`convert_panorama_to_skybox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoramaConvertResult {
    pub skyname: String,
    pub output_dir: PathBuf,
    pub vtf_paths: Vec<PathBuf>,
    pub vmt_paths: Vec<PathBuf>,
    pub atmosphere: PanoramaAtmosphere,
    pub is_hdr: bool,
    pub face_size: u32,
}

/// Extract Source `light_environment` / `env_sun` / horizon fog parameters matching the cubemap axes.
pub fn extract_panorama_atmosphere(pano: &DecodedPanorama, exposure_ev: f32) -> PanoramaAtmosphere {
    let w = pano.width as usize;
    let h = pano.height as usize;
    let auto_exp = compute_auto_exposure(pano, exposure_ev);
    let min_elev = 2.0f64.to_radians();
    let fog_lo = (-4.0f64).to_radians();
    let fog_hi = 10.0f64.to_radians();

    let mut upper_lumas = Vec::new();
    let mut upper_rows = Vec::new();
    let mut fog_r = Vec::new();
    let mut fog_g = Vec::new();
    let mut fog_b = Vec::new();

    for y in 0..h {
        let theta = (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
        if theta > min_elev {
            upper_rows.push((y, theta));
            let row_off = y * w * 3;
            for x in 0..w {
                let px = &pano.linear_rgb[row_off + x * 3..row_off + x * 3 + 3];
                upper_lumas.push(luma(px[0], px[1], px[2]));
            }
        }
        if theta >= fog_lo && theta <= fog_hi {
            let row_off = y * w * 3;
            for x in 0..w {
                let px = &pano.linear_rgb[row_off + x * 3..row_off + x * 3 + 3];
                let sr = tonemap_channel(px[0], pano.is_hdr, auto_exp);
                let sg = tonemap_channel(px[1], pano.is_hdr, auto_exp);
                let sb = tonemap_channel(px[2], pano.is_hdr, auto_exp);
                fog_r.push(sr);
                fog_g.push(sg);
                fog_b.push(sb);
            }
        }
    }

    if upper_rows.is_empty() {
        let half = (h / 2).max(1);
        for y in 0..half {
            let theta = (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
            upper_rows.push((y, theta));
            let row_off = y * w * 3;
            for x in 0..w {
                let px = &pano.linear_rgb[row_off + x * 3..row_off + x * 3 + 3];
                upper_lumas.push(luma(px[0], px[1], px[2]));
            }
        }
    }

    upper_lumas.sort_by(f32::total_cmp);
    let p9995_idx = ((upper_lumas.len().saturating_sub(1)) as f64 * 0.9995).floor() as usize;
    let thresh = upper_lumas.get(p9995_idx).copied().unwrap_or(0.0).max(1e-6);

    let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sun_r, mut sun_g, mut sun_b, mut sun_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut amb_r, mut amb_g, mut amb_b, mut amb_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    let phi_table: Vec<DVec2> = (0..w)
        .map(|x| {
            let phi = (0.5 - (x as f64 + 0.5) / w as f64) * 2.0 * std::f64::consts::PI;
            DVec2::from_angle(phi)
        })
        .collect();

    for &(y, theta) in &upper_rows {
        let ct_st = DVec2::from_angle(theta);
        let solid = ct_st.x.max(1e-4);
        let row_off = y * w * 3;
        for (x, cp_sp) in phi_table.iter().enumerate() {
            let px = &pano.linear_rgb[row_off + x * 3..row_off + x * 3 + 3];
            let lum = luma(px[0], px[1], px[2]);
            let sr = f64::from(tonemap_channel(px[0], pano.is_hdr, auto_exp));
            let sg = f64::from(tonemap_channel(px[1], pano.is_hdr, auto_exp));
            let sb = f64::from(tonemap_channel(px[2], pano.is_hdr, auto_exp));
            if lum >= thresh {
                let lw = f64::from(lum);
                let w3 = lw * solid;
                sx += w3 * ct_st.x * cp_sp.x;
                sy += w3 * ct_st.x * cp_sp.y;
                sz += w3 * ct_st.y;
                sun_r += sr * lw;
                sun_g += sg * lw;
                sun_b += sb * lw;
                sun_w += lw;
            } else {
                amb_r += sr * solid;
                amb_g += sg * solid;
                amb_b += sb * solid;
                amb_w += solid;
            }
        }
    }

    let norm = (sx * sx + sy * sy + sz * sz).sqrt();
    let (sun_elev_deg, sun_az_deg) = if norm <= 1e-12 {
        (45.0, 330.0)
    } else {
        let horiz = (sx * sx + sy * sy).sqrt();
        let elev = DVec2::new(horiz, sz).to_angle().to_degrees();
        let az = DVec2::new(sx, sy).to_angle().to_degrees().rem_euclid(360.0);
        (elev, az)
    };
    let sun_pitch_deg = -sun_elev_deg.clamp(10.0, 85.0);
    let sun_yaw_deg = (sun_az_deg + 180.0).rem_euclid(360.0);

    let sun_rgb = if sun_w > 1e-9 {
        [sun_r / sun_w, sun_g / sun_w, sun_b / sun_w]
    } else {
        [1.0, 0.96, 0.88]
    };
    let sun_peak = sun_rgb[0].max(sun_rgb[1]).max(sun_rgb[2]).max(1e-4);
    let sun_norm = [
        (sun_rgb[0] / sun_peak).clamp(0.0, 1.0),
        (sun_rgb[1] / sun_peak).clamp(0.0, 1.0),
        (sun_rgb[2] / sun_peak).clamp(0.0, 1.0),
    ];
    let raw_sun = format!("{} 450", fmt_rgb_floor(sun_norm, 120));
    let env_sun_color = fmt_rgb_floor(sun_norm, 140);

    let amb_rgb = if amb_w > 1e-9 {
        [amb_r / amb_w, amb_g / amb_w, amb_b / amb_w]
    } else {
        [0.62, 0.72, 0.86]
    };
    let amb_peak = amb_rgb[0].max(amb_rgb[1]).max(amb_rgb[2]).max(1e-4);
    let amb_norm = [
        (amb_rgb[0] / amb_peak * 0.85).clamp(0.0, 1.0),
        (amb_rgb[1] / amb_peak * 0.85).clamp(0.0, 1.0),
        (amb_rgb[2] / amb_peak * 0.85).clamp(0.0, 1.0),
    ];
    let raw_amb = format!("{} 170", fmt_rgb_floor(amb_norm, 80));
    let (sun_light, ambient_light) = balance_sun_and_ambient(&raw_sun, &raw_amb);

    let fog_color = if fog_r.is_empty() {
        "190 198 210".to_owned()
    } else {
        fog_r.sort_by(f32::total_cmp);
        fog_g.sort_by(f32::total_cmp);
        fog_b.sort_by(f32::total_cmp);
        let mid = fog_r.len() / 2;
        fmt_rgb_floor(
            [
                f64::from(fog_r[mid]),
                f64::from(fog_g[mid]),
                f64::from(fog_b[mid]),
            ],
            0,
        )
    };

    PanoramaAtmosphere {
        sun_pitch_deg,
        sun_yaw_deg,
        sun_light,
        ambient_light,
        env_sun_color,
        fog_color,
    }
}

/// Convert an equirectangular [`DecodedPanorama`] into 6 Source cubemap VTFs + VMTs under
/// `<output_root>/materials/skybox/` and extract matching atmosphere lighting parameters.
pub fn convert_panorama_to_skybox(
    pano: &DecodedPanorama,
    output_root: &Path,
    opts: &PanoramaConvertOptions,
) -> Result<PanoramaConvertResult, AssetError> {
    let skyname = validate_skyname(&opts.skyname)?;
    let face_size = clamp_pow2_face_size(opts.face_size);
    let expected = (pano.width as usize)
        .checked_mul(pano.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| AssetError::InvalidFormat("panorama size overflow".to_owned()))?;
    if pano.width == 0 || pano.height == 0 || pano.linear_rgb.len() != expected {
        return Err(AssetError::InvalidFormat(
            "invalid panorama dimensions or linear_rgb buffer length".to_owned(),
        ));
    }

    let rotated = rotate_panorama_yaw(pano, opts.rotation_deg);
    let atmosphere = extract_panorama_atmosphere(&rotated, opts.exposure_ev);
    let auto_exp = compute_auto_exposure(&rotated, opts.exposure_ev);

    let sky_dir = output_root.join("materials").join("skybox");
    fs::create_dir_all(&sky_dir)?;

    let mut vtf_paths = Vec::with_capacity(
        if opts.format == PanoramaVtfFormat::HdrRgba16f && opts.write_ldr_fallback {
            12
        } else {
            6
        },
    );
    let mut vmt_paths = Vec::with_capacity(6);

    for (face_idx, &suf) in SKYBOX_CUBE_SUFFIXES.iter().enumerate() {
        let sampled_lin = sample_cubemap_face(&rotated, suf, face_size);
        let vmt_path = sky_dir.join(format!("{skyname}{suf}.vmt"));
        let vtf_path = sky_dir.join(format!("{skyname}{suf}.vtf"));

        match opts.format {
            PanoramaVtfFormat::HdrRgba16f => {
                let mut rgba_f32 = Vec::with_capacity(sampled_lin.len() / 3 * 4);
                let gain = 2.0f32.powf(if opts.exposure_ev.is_finite() {
                    opts.exposure_ev.clamp(-6.0, 6.0)
                } else {
                    0.0
                });
                let hdr_scale = if rotated.is_hdr { gain } else { auto_exp };
                for px in sampled_lin.chunks_exact(3) {
                    rgba_f32.push((px[0] * hdr_scale).max(0.0));
                    rgba_f32.push((px[1] * hdr_scale).max(0.0));
                    rgba_f32.push((px[2] * hdr_scale).max(0.0));
                    rgba_f32.push(1.0);
                }
                let hdr_vtf =
                    encode_vtf_72_rgba16f(face_size, face_size, &rgba_f32, VTF_SKYBOX_FLAGS)
                        .map_err(AssetError::InvalidFormat)?;
                atomic_write_bytes(&vtf_path, &hdr_vtf)?;
                vtf_paths.push(vtf_path);

                let base_ref = if opts.write_ldr_fallback {
                    let ldr_rgb8 = tonemap_and_dither_face(
                        &sampled_lin,
                        rotated.is_hdr,
                        auto_exp,
                        DITHER_SEED_BASE + face_idx as u64,
                    );
                    let ldr_vtf = encode_vtf_72_bgr888_skybox(face_size, face_size, &ldr_rgb8)
                        .map_err(AssetError::InvalidFormat)?;
                    let ldr_path = sky_dir.join(format!("{skyname}{suf}_ldr.vtf"));
                    atomic_write_bytes(&ldr_path, &ldr_vtf)?;
                    vtf_paths.push(ldr_path);
                    format!("skybox/{skyname}{suf}_ldr")
                } else {
                    format!("skybox/{skyname}{suf}")
                };
                let vmt = format!(
                    "\"Sky\"\n{{\n\t\"$hdrbasetexture\" \"skybox/{skyname}{suf}\"\n\t\"$basetexture\" \"{base_ref}\"\n\t\"$nofog\" \"1\"\n\t\"$ignorez\" \"1\"\n}}\n"
                );
                atomic_write_bytes(&vmt_path, vmt.as_bytes())?;
                vmt_paths.push(vmt_path);
            }
            PanoramaVtfFormat::LdrBgr888 => {
                let ldr_rgb8 = tonemap_and_dither_face(
                    &sampled_lin,
                    rotated.is_hdr,
                    auto_exp,
                    DITHER_SEED_BASE + face_idx as u64,
                );
                let ldr_vtf = encode_vtf_72_bgr888_skybox(face_size, face_size, &ldr_rgb8)
                    .map_err(AssetError::InvalidFormat)?;
                atomic_write_bytes(&vtf_path, &ldr_vtf)?;
                vtf_paths.push(vtf_path);

                let vmt = format!(
                    "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"skybox/{skyname}{suf}\"\n\t\"$nofog\" \"1\"\n\t\"$ignorez\" \"1\"\n}}\n"
                );
                atomic_write_bytes(&vmt_path, vmt.as_bytes())?;
                vmt_paths.push(vmt_path);
            }
        }
    }

    Ok(PanoramaConvertResult {
        skyname,
        output_dir: sky_dir,
        vtf_paths,
        vmt_paths,
        atmosphere,
        is_hdr: rotated.is_hdr,
        face_size,
    })
}

fn validate_skyname(raw: &str) -> Result<String, AssetError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(AssetError::InvalidFormat(format!(
            "invalid skyname `{raw}` (expected [a-zA-Z0-9_]+)"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn clamp_pow2_face_size(raw: u32) -> u32 {
    let clamped = raw.clamp(MIN_FACE_SIZE, MAX_FACE_SIZE);
    let mut pow = MIN_FACE_SIZE;
    while pow * 2 <= MAX_FACE_SIZE && pow * 2 <= clamped {
        pow *= 2;
    }
    pow
}

fn rotate_panorama_yaw(pano: &DecodedPanorama, rotation_deg: f32) -> DecodedPanorama {
    let w = pano.width as usize;
    let h = pano.height as usize;
    if !rotation_deg.is_finite() || w == 0 {
        return pano.clone();
    }
    let shift =
        ((f64::from(rotation_deg).rem_euclid(360.0) / 360.0) * w as f64).round() as usize % w;
    if shift == 0 {
        return pano.clone();
    }
    let mut out = vec![0.0f32; pano.linear_rgb.len()];
    let row_len = w * 3;
    for y in 0..h {
        let base = y * row_len;
        let split = shift * 3;
        out[base..base + row_len - split]
            .copy_from_slice(&pano.linear_rgb[base + split..base + row_len]);
        out[base + row_len - split..base + row_len]
            .copy_from_slice(&pano.linear_rgb[base..base + split]);
    }
    DecodedPanorama {
        width: pano.width,
        height: pano.height,
        linear_rgb: out,
        is_hdr: pano.is_hdr,
    }
}

fn sample_cubemap_face(pano: &DecodedPanorama, suffix: &str, size: u32) -> Vec<f32> {
    let w = pano.width as usize;
    let h = pano.height as usize;
    let ds = size as usize;
    let mut out = Vec::with_capacity(ds * ds * 3);
    let inv_2pi = 1.0 / (2.0 * std::f64::consts::PI);
    let inv_pi = 1.0 / std::f64::consts::PI;

    for dy in 0..ds {
        let v = (dy as f64 + 0.5) / ds as f64 * 2.0 - 1.0;
        for dx in 0..ds {
            let u = (dx as f64 + 0.5) / ds as f64 * 2.0 - 1.0;
            let (rx, ry, rz) = match suffix {
                "rt" => (1.0, -u, -v),
                "ft" => (-u, -1.0, -v),
                "lf" => (-1.0, u, -v),
                "bk" => (u, 1.0, -v),
                "up" => (v, -u, 1.0),
                "dn" => (-v, -u, -1.0),
                _ => (1.0, 0.0, 0.0),
            };
            let inv_len = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
            let (wx, wy, wz) = (rx * inv_len, ry * inv_len, rz * inv_len);
            let phi = DVec2::new(wx, wy).to_angle();
            let horiz = (wx * wx + wy * wy).sqrt();
            let theta = DVec2::new(horiz, wz).to_angle();

            let fx = (0.5 - phi * inv_2pi).rem_euclid(1.0) * w as f64 - 0.5;
            let fy = (0.5 - theta * inv_pi) * h as f64 - 0.5;

            let x0 = fx.floor() as isize;
            let y0 = fy.floor() as isize;
            let tx = (fx - x0 as f64) as f32;
            let ty = (fy - y0 as f64) as f32;

            let x0m = x0.rem_euclid(w as isize) as usize;
            let x1m = (x0 + 1).rem_euclid(w as isize) as usize;
            let y0c = y0.clamp(0, (h - 1) as isize) as usize;
            let y1c = (y0 + 1).clamp(0, (h - 1) as isize) as usize;

            let i00 = (y0c * w + x0m) * 3;
            let i10 = (y0c * w + x1m) * 3;
            let i01 = (y1c * w + x0m) * 3;
            let i11 = (y1c * w + x1m) * 3;

            for c in 0..3 {
                let c00 = pano.linear_rgb[i00 + c];
                let c10 = pano.linear_rgb[i10 + c];
                let c01 = pano.linear_rgb[i01 + c];
                let c11 = pano.linear_rgb[i11 + c];
                let top = c00 + (c10 - c00) * tx;
                let bot = c01 + (c11 - c01) * tx;
                out.push(top + (bot - top) * ty);
            }
        }
    }
    out
}

fn tonemap_and_dither_face(lin_rgb: &[f32], is_hdr: bool, auto_exp: f32, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(lin_rgb.len());
    for (idx, px) in lin_rgb.chunks_exact(3).enumerate() {
        for (c, &v) in px.iter().enumerate() {
            let srgb = tonemap_channel(v, is_hdr, auto_exp);
            let h = hash_u64(seed ^ ((idx as u64) << 2) ^ c as u64);
            let u1 = ((h & 0xFFFF) as f32) / 65_535.0;
            let u2 = (((h >> 16) & 0xFFFF) as f32) / 65_535.0;
            let dither = (u1 - u2) * (1.5 / 255.0);
            out.push(((srgb + dither) * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

fn compute_auto_exposure(pano: &DecodedPanorama, exposure_ev: f32) -> f32 {
    let ev = if exposure_ev.is_finite() {
        exposure_ev.clamp(-6.0, 6.0)
    } else {
        0.0
    };
    let gain = 2.0f32.powf(ev);
    if !pano.is_hdr {
        return gain;
    }
    let w = pano.width as usize;
    let upper_rows = (pano.height as usize / 2).max(1);
    let mut lumas = Vec::new();
    for y in 0..upper_rows {
        let base = y * w * 3;
        for x in (0..w).step_by((w / 128).max(1)) {
            let px = &pano.linear_rgb[base + x * 3..base + x * 3 + 3];
            let l = luma(px[0], px[1], px[2]);
            if l > 1e-5 {
                lumas.push(l);
            }
        }
    }
    let med = if lumas.is_empty() {
        0.5
    } else {
        lumas.sort_by(f32::total_cmp);
        lumas[lumas.len() / 2]
    };
    (0.36 / med.max(1e-4)) * gain
}

#[inline]
fn tonemap_channel(v: f32, is_hdr: bool, auto_exp: f32) -> f32 {
    let scaled = (v.max(0.0)) * auto_exp;
    let mapped = if is_hdr {
        aces_tonemap(scaled)
    } else {
        scaled.clamp(0.0, 1.0)
    };
    linear_to_srgb_f32(mapped)
}

#[inline]
fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r.max(0.0) + 0.7152 * g.max(0.0) + 0.0722 * b.max(0.0)
}

fn fmt_rgb_floor(rgb_0_1: [f64; 3], min_ch: i32) -> String {
    let ch = |v: f64| (v * 255.0).round().clamp(f64::from(min_ch), 255.0) as i32;
    format!("{} {} {}", ch(rgb_0_1[0]), ch(rgb_0_1[1]), ch(rgb_0_1[2]))
}

fn balance_sun_and_ambient(sun_light: &str, ambient_light: &str) -> (String, String) {
    let parse4 = |s: &str, fb_b: f64| -> (f64, f64, f64, f64) {
        let p: Vec<f64> = s
            .split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect();
        (
            p.first().copied().unwrap_or(255.0),
            p.get(1).copied().unwrap_or(240.0),
            p.get(2).copied().unwrap_or(212.0),
            p.get(3).copied().unwrap_or(fb_b),
        )
    };
    let (sr, sg, sb, s_bright) = parse4(sun_light, 450.0);
    let (ar, ag, ab, a_bright) = parse4(ambient_light, 170.0);
    let (wr, wg, wb) = if sr <= sb + 4.0 {
        (
            sr * 0.84 + 255.0 * 0.16,
            sg * 0.84 + 242.0 * 0.16,
            sb * 0.84 + 212.0 * 0.16,
        )
    } else {
        (sr, sg, sb)
    };
    let (cr, cg, cb) = if ab <= ar + 8.0 {
        (
            ar * 0.82 + 150.0 * 0.18,
            ag * 0.82 + 178.0 * 0.18,
            ab * 0.82 + 218.0 * 0.18,
        )
    } else {
        (ar, ag, ab)
    };
    let fmt = |r: f64, g: f64, b: f64, br: f64| {
        format!(
            "{} {} {} {}",
            r.round().clamp(0.0, 255.0) as i32,
            g.round().clamp(0.0, 255.0) as i32,
            b.round().clamp(0.0, 255.0) as i32,
            br.round().clamp(1.0, 5000.0) as i32
        )
    };
    (fmt(wr, wg, wb, s_bright), fmt(cr, cg, cb, a_bright))
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
