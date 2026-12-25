//! Standalone PBR & Valve 3-Basis `$ssbump` Brush Texture Importer (`LightmappedGeneric`).
//!
//! Empirically verified against real Empires `materials/silk/silk_snow_03_ssbump.vtf`:
//! - Valve orthonormal radiosity basis:
//!   `B0 = (sqrt(2/3), 0, sqrt(1/3))`
//!   `B1 = (-sqrt(1/6), sqrt(1/2), sqrt(1/3))`
//!   `B2 = (-sqrt(1/6), -sqrt(1/2), sqrt(1/3))`
//! - Channel `i = clamp(max(0, dot(N, B_i))^2 * vis_i, 0, 1)`.
//! - Flat unoccluded surface `N = (0, 0, 1)` -> `1/3` -> `RGB(85, 85, 85)`.
//! - Encodes `_ssbump.vtf` as VTF 7.2 DXT1 with `VTF_FLAG_SSBUMP` (`0x0800_0000`, never `NORMAL`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::dxt5_write::{
    VTF_DXT1_FLAGS, VTF_DXT5_FLAGS, VTF_FLAG_NORMAL, VTF_FLAG_SSBUMP, encode_vtf_72_dxt1_mipmapped,
    encode_vtf_72_dxt1_mipmapped_with_flags, encode_vtf_72_dxt5_mipmapped, nearest_pot_capped,
    prepare_normal_rgba8, resize_rgba8,
};
use crate::image_decode::decode_image_rgba8;
use crate::vpk::AssetError;

/// Source `LightmappedGeneric` bump mapping mode for imported PBR brush textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushBumpMode {
    /// Valve 3-basis self-shadowed radiosity normal map (`_ssbump.vtf` + `"$ssbump" "1"`).
    #[default]
    ValveSsbump,
    /// Standard DX9 tangent-space normal map (`_normal.vtf`, OpenGL `+Y` -> DirectX `-Y`).
    TangentNormalMap,
}

/// Raw image payload plus format hint (`png`, `tga`, or `ppm`).
#[derive(Debug, Clone)]
pub struct BrushImageInput {
    pub bytes: Vec<u8>,
    pub ext_hint: String,
}

/// Parameters for importing a PBR brush material into `<asset_root>/materials/omni_pbr/<slug>.*`.
#[derive(Debug, Clone)]
pub struct PbrBrushImportRequest {
    pub slug: String,
    pub albedo: BrushImageInput,
    pub height: Option<BrushImageInput>,
    pub normal: Option<BrushImageInput>,
    pub roughness: Option<BrushImageInput>,
    pub ao: Option<BrushImageInput>,
    pub bump_mode: BrushBumpMode,
    pub bump_scale: f32,
    pub horizon_steps: u32,
    pub horizon_radius_px: f32,
    pub invert_normal_green: bool,
    pub max_dim: u32,
    pub surfaceprop: String,
    pub envmap_tint: Option<[f32; 3]>,
}

impl PbrBrushImportRequest {
    pub fn new(slug: impl Into<String>, albedo: BrushImageInput) -> Self {
        Self {
            slug: slug.into(),
            albedo,
            height: None,
            normal: None,
            roughness: None,
            ao: None,
            bump_mode: BrushBumpMode::ValveSsbump,
            bump_scale: 2.5,
            horizon_steps: 8,
            horizon_radius_px: 8.0,
            invert_normal_green: true,
            max_dim: 1024,
            surfaceprop: "concrete".to_owned(),
            envmap_tint: None,
        }
    }
}

/// Synthesized `LightmappedGeneric` `.vmt` and `.vtf` payloads (plus written disk paths if saved).
#[derive(Debug, Clone)]
pub struct PbrBrushImportResult {
    pub slug: String,
    pub vmt_relpath: String,
    pub vmt_text: String,
    pub width: u32,
    pub height: u32,
    pub bump_mode: BrushBumpMode,
    pub files: BTreeMap<String, Vec<u8>>,
    pub written_paths: Vec<PathBuf>,
}

/// Valve orthonormal 3-vector radiosity normal basis (pure algebraic `sqrt`, zero trig).
pub fn valve_ssbump_basis() -> [[f64; 3]; 3] {
    let z = (1.0f64 / 3.0).sqrt();
    let x0 = (2.0f64 / 3.0).sqrt();
    let x12 = -(1.0f64 / 6.0).sqrt();
    let y12 = 0.5f64.sqrt();
    [[x0, 0.0, z], [x12, y12, z], [x12, -y12, z]]
}

/// Synthesize a Valve 3-basis `$ssbump` `RGB8` image from tangent normals and optional tileable
/// height/AO maps (`[0.0..=1.0]`).
#[allow(clippy::too_many_arguments)]
pub fn bake_valve_ssbump_rgb8(
    width: u32,
    height: u32,
    normals_xyz: &[[f32; 3]],
    height_norm: Option<&[f32]>,
    ao_norm: Option<&[f32]>,
    bump_scale: f32,
    horizon_steps: u32,
    horizon_radius_px: f32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let basis = valve_ssbump_basis();
    let azimuths: [[f64; 2]; 3] = basis.map(|b| {
        let len = (b[0] * b[0] + b[1] * b[1]).sqrt().max(1e-12);
        [b[0] / len, b[1] / len]
    });
    let scale = bump_scale.max(0.0) as f64;
    let rad = horizon_radius_px.max(0.0) as f64;
    let steps = horizon_steps as usize;

    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let n = normals_xyz[idx];
            let (nx, ny, nz) = (f64::from(n[0]), f64::from(n[1]), f64::from(n[2]));
            let ao = ao_norm
                .map(|a| f64::from(a[idx]).clamp(0.0, 1.0))
                .unwrap_or(1.0);
            let h0 = height_norm.map(|hm| f64::from(hm[idx])).unwrap_or(0.0);

            for ch in 0..3 {
                let b = basis[ch];
                let ndb = (nx * b[0] + ny * b[1] + nz * b[2]).max(0.0);
                let mut vis = ao;
                if let Some(hm) = height_norm
                    && steps > 0
                    && rad > 0.0
                    && scale > 0.0
                {
                    let mut max_slope = 0.0f64;
                    for s in 1..=steps {
                        let dist = rad * (s as f64 / steps as f64);
                        let sx = x as f64 + azimuths[ch][0] * dist;
                        let sy = y as f64 + azimuths[ch][1] * dist;
                        let hs = sample_height_tiled_bilinear(hm, w, h, sx, sy);
                        let slope = ((hs - h0) * scale * 4.0) / dist.max(1.0);
                        if slope > max_slope {
                            max_slope = slope;
                        }
                    }
                    let horizon_vis = 1.0 / (1.0 + max_slope.min(4.0));
                    vis *= horizon_vis;
                }
                let val = (ndb * ndb * vis).clamp(0.0, 1.0);
                out[idx * 3 + ch] = (val * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Build the `LightmappedGeneric` `.vmt` and `.vtf` payloads in memory (without touching disk).
pub fn build_pbr_brush_material(
    req: &PbrBrushImportRequest,
) -> Result<PbrBrushImportResult, AssetError> {
    let slug = sanitize_brush_slug(&req.slug)?;
    let albedo_dec = decode_image_rgba8(&req.albedo.bytes, &req.albedo.ext_hint)
        .map_err(AssetError::InvalidFormat)?;
    let max_dim = req.max_dim.clamp(16, 2048);
    let out_w = nearest_pot_capped(albedo_dec.width, max_dim).max(16);
    let out_h = nearest_pot_capped(albedo_dec.height, max_dim).max(16);
    let mut albedo_rgba = resize_rgba8(
        albedo_dec.width,
        albedo_dec.height,
        &albedo_dec.rgba8,
        out_w,
        out_h,
    )
    .map_err(AssetError::InvalidFormat)?;

    let height_gray = if let Some(ref inp) = req.height {
        Some(decode_gray_resized(inp, out_w, out_h)?)
    } else {
        None
    };
    let ao_gray = if let Some(ref inp) = req.ao {
        Some(decode_gray_resized(inp, out_w, out_h)?)
    } else {
        None
    };
    let rough_gray = if let Some(ref inp) = req.roughness {
        Some(decode_gray_resized(inp, out_w, out_h)?)
    } else {
        None
    };
    let input_normal_rgba = if let Some(ref inp) = req.normal {
        let dec =
            decode_image_rgba8(&inp.bytes, &inp.ext_hint).map_err(AssetError::InvalidFormat)?;
        let mut r = resize_rgba8(dec.width, dec.height, &dec.rgba8, out_w, out_h)
            .map_err(AssetError::InvalidFormat)?;
        prepare_normal_rgba8(&mut r, req.invert_normal_green, true);
        Some(r)
    } else {
        None
    };

    // Apply optional AO softly into albedo RGB so LightmappedGeneric crevices stay grounded.
    if let Some(ref ao) = ao_gray {
        for (px, &a) in albedo_rgba.chunks_exact_mut(4).zip(ao.iter()) {
            let f = 0.5 + 0.5 * a.clamp(0.0, 1.0);
            for c in &mut px[..3] {
                *c = (f32::from(*c) * f).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let normals = if let Some(ref n_rgba) = input_normal_rgba {
        normal_rgba_to_vectors(n_rgba)
    } else if let Some(ref hm) = height_gray {
        normals_from_height_sobel(hm, out_w as usize, out_h as usize, req.bump_scale)
    } else {
        vec![[0.0, 0.0, 1.0]; out_w as usize * out_h as usize]
    };

    let base_vmt_ref = format!("omni_pbr/{slug}");
    let vmt_relpath = format!("materials/{base_vmt_ref}.vmt");
    let base_vtf_rel = format!("materials/{base_vmt_ref}.vtf");
    let mut files = BTreeMap::new();

    let has_rough = rough_gray.is_some();
    let mut envmap_mask_ref: Option<String> = None;
    let (bump_vmt_ref, normal_alpha_mask) = match req.bump_mode {
        BrushBumpMode::ValveSsbump => {
            let rgb: Vec<u8> = albedo_rgba
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let base_vtf = encode_vtf_72_dxt1_mipmapped(out_w, out_h, &rgb)
                .map_err(AssetError::InvalidFormat)?;
            files.insert(base_vtf_rel, base_vtf);
            if let Some(ref rough) = rough_gray {
                // Dedicated DXT1 grayscale gloss mask avoids DX9 `$basealphaenvmapmask` + `$ssbump` conflict.
                let mask_rgb: Vec<u8> = rough
                    .iter()
                    .flat_map(|&r| {
                        let g = ((1.0 - r.clamp(0.0, 1.0)) * 255.0).round() as u8;
                        [g, g, g]
                    })
                    .collect();
                let mask_ref = format!("{base_vmt_ref}_envmask");
                let mask_vtf = encode_vtf_72_dxt1_mipmapped(out_w, out_h, &mask_rgb)
                    .map_err(AssetError::InvalidFormat)?;
                files.insert(format!("materials/{mask_ref}.vtf"), mask_vtf);
                envmap_mask_ref = Some(mask_ref);
            }
            let ssbump_rgb = bake_valve_ssbump_rgb8(
                out_w,
                out_h,
                &normals,
                height_gray.as_deref(),
                ao_gray.as_deref(),
                req.bump_scale,
                req.horizon_steps,
                req.horizon_radius_px,
            );
            let bump_ref = format!("{base_vmt_ref}_ssbump");
            let bump_vtf = encode_vtf_72_dxt1_mipmapped_with_flags(
                out_w,
                out_h,
                &ssbump_rgb,
                VTF_DXT1_FLAGS | VTF_FLAG_SSBUMP,
                16,
            )
            .map_err(AssetError::InvalidFormat)?;
            files.insert(format!("materials/{bump_ref}.vtf"), bump_vtf);
            (bump_ref, false)
        }
        BrushBumpMode::TangentNormalMap => {
            let rgb: Vec<u8> = albedo_rgba
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let base_vtf = encode_vtf_72_dxt1_mipmapped(out_w, out_h, &rgb)
                .map_err(AssetError::InvalidFormat)?;
            files.insert(base_vtf_rel, base_vtf);

            let mut norm_rgba = vectors_to_normal_rgba(&normals);
            if let Some(ref rough) = rough_gray {
                for (px, &r) in norm_rgba.chunks_exact_mut(4).zip(rough.iter()) {
                    px[3] = ((1.0 - r.clamp(0.0, 1.0)) * 255.0).round() as u8;
                }
            }
            let bump_ref = format!("{base_vmt_ref}_normal");
            let bump_vtf = encode_vtf_72_dxt5_mipmapped(
                out_w,
                out_h,
                &norm_rgba,
                VTF_DXT5_FLAGS | VTF_FLAG_NORMAL,
                false,
                16,
                true,
            )
            .map_err(AssetError::InvalidFormat)?;
            files.insert(format!("materials/{bump_ref}.vtf"), bump_vtf);
            (bump_ref, has_rough)
        }
    };

    let vmt_text = build_lightmapped_generic_vmt(
        &base_vmt_ref,
        &bump_vmt_ref,
        req.bump_mode,
        &req.surfaceprop,
        req.envmap_tint,
        envmap_mask_ref.as_deref(),
        normal_alpha_mask,
    );
    files.insert(vmt_relpath.clone(), vmt_text.as_bytes().to_vec());

    Ok(PbrBrushImportResult {
        slug,
        vmt_relpath,
        vmt_text,
        width: out_w,
        height: out_h,
        bump_mode: req.bump_mode,
        files,
        written_paths: Vec::new(),
    })
}

/// Build and atomically write a PBR brush material into `<asset_root>/materials/omni_pbr/<slug>.*`.
pub fn import_pbr_brush_material(
    asset_root: &Path,
    req: &PbrBrushImportRequest,
) -> Result<PbrBrushImportResult, AssetError> {
    let mut res = build_pbr_brush_material(req)?;
    let mut written = Vec::with_capacity(res.files.len());
    for (rel, data) in &res.files {
        let full = asset_root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_bytes(&full, data)?;
        written.push(full);
    }
    res.written_paths = written;
    Ok(res)
}

fn build_lightmapped_generic_vmt(
    base_ref: &str,
    bump_ref: &str,
    mode: BrushBumpMode,
    surfaceprop: &str,
    envmap_tint: Option<[f32; 3]>,
    envmap_mask_ref: Option<&str>,
    normal_alpha_mask: bool,
) -> String {
    let sp = surfaceprop.trim().to_ascii_lowercase();
    let sp = if sp.is_empty() { "concrete" } else { &sp };
    let mut lines = vec![
        "\"LightmappedGeneric\"".to_owned(),
        "{".to_owned(),
        format!("\t\"$basetexture\" \"{base_ref}\""),
        format!("\t\"$bumpmap\" \"{bump_ref}\""),
    ];
    if mode == BrushBumpMode::ValveSsbump {
        lines.push("\t\"$ssbump\" \"1\"".to_owned());
    }
    if envmap_mask_ref.is_some() || normal_alpha_mask || envmap_tint.is_some() {
        lines.push("\t\"$envmap\" \"env_cubemap\"".to_owned());
        if let Some([r, g, b]) = envmap_tint {
            lines.push(format!(
                "\t\"$envmaptint\" \"[{:.3} {:.3} {:.3}]\"",
                r.clamp(0.0, 2.0),
                g.clamp(0.0, 2.0),
                b.clamp(0.0, 2.0)
            ));
        }
        if let Some(mask_ref) = envmap_mask_ref {
            lines.push(format!("\t\"$envmapmask\" \"{mask_ref}\""));
        } else if normal_alpha_mask {
            lines.push("\t\"$normalmapalphaenvmapmask\" \"1\"".to_owned());
        }
    }
    lines.push(format!("\t\"$surfaceprop\" \"{sp}\""));
    lines.push("}".to_owned());
    lines.push(String::new());
    lines.join("\n")
}

fn decode_gray_resized(inp: &BrushImageInput, w: u32, h: u32) -> Result<Vec<f32>, AssetError> {
    let dec = decode_image_rgba8(&inp.bytes, &inp.ext_hint).map_err(AssetError::InvalidFormat)?;
    let rgba =
        resize_rgba8(dec.width, dec.height, &dec.rgba8, w, h).map_err(AssetError::InvalidFormat)?;
    Ok(rgba
        .chunks_exact(4)
        .map(|px| {
            (0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2])) / 255.0
        })
        .collect())
}

fn normals_from_height_sobel(hm: &[f32], w: usize, h: usize, bump_scale: f32) -> Vec<[f32; 3]> {
    let scale = bump_scale.max(0.0);
    let mut out = Vec::with_capacity(w * h);
    let at = |x: usize, y: usize| hm[(y % h) * w + (x % w)];
    for y in 0..h {
        let ym = (y + h - 1) % h;
        let yp = (y + 1) % h;
        for x in 0..w {
            let xm = (x + w - 1) % w;
            let xp = (x + 1) % w;
            let dx = ((at(xp, ym) + 2.0 * at(xp, y) + at(xp, yp))
                - (at(xm, ym) + 2.0 * at(xm, y) + at(xm, yp)))
                * 0.25;
            let dy = ((at(xm, yp) + 2.0 * at(x, yp) + at(xp, yp))
                - (at(xm, ym) + 2.0 * at(x, ym) + at(xp, ym)))
                * 0.25;
            let (nx, ny, nz) = (-dx * scale, -dy * scale, 1.0f32);
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            out.push([nx * inv, ny * inv, nz * inv]);
        }
    }
    out
}

fn normal_rgba_to_vectors(rgba: &[u8]) -> Vec<[f32; 3]> {
    rgba.chunks_exact(4)
        .map(|px| {
            let x = f32::from(px[0]) * (2.0 / 255.0) - 1.0;
            let y = f32::from(px[1]) * (2.0 / 255.0) - 1.0;
            let z = f32::from(px[2]) * (2.0 / 255.0) - 1.0;
            let l2 = x * x + y * y + z * z;
            if l2 >= 1e-10 {
                let inv = 1.0 / l2.sqrt();
                [x * inv, y * inv, z * inv]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn vectors_to_normal_rgba(vecs: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vecs.len() * 4);
    for &[x, y, z] in vecs {
        out.push(((x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(((y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(((z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(255);
    }
    out
}

fn sample_height_tiled_bilinear(hm: &[f32], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let wx = x.rem_euclid(w as f64);
    let wy = y.rem_euclid(h as f64);
    let x0 = wx.floor() as usize % w;
    let y0 = wy.floor() as usize % h;
    let x1 = (x0 + 1) % w;
    let y1 = (y0 + 1) % h;
    let fx = wx - wx.floor();
    let fy = wy - wy.floor();
    let h00 = f64::from(hm[y0 * w + x0]);
    let h10 = f64::from(hm[y0 * w + x1]);
    let h01 = f64::from(hm[y1 * w + x0]);
    let h11 = f64::from(hm[y1 * w + x1]);
    (h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) + (h01 * (1.0 - fx) + h11 * fx) * fy
}

fn sanitize_brush_slug(raw: &str) -> Result<String, AssetError> {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let slug = out.trim_matches('_').to_owned();
    if slug.is_empty() || slug.len() > 64 {
        return Err(AssetError::InvalidFormat(format!(
            "invalid PBR brush material slug `{raw}`"
        )));
    }
    Ok(slug)
}
