//! glTF PBR -> Source DX9 `VertexLitGeneric` `.vmt`/`.vtf` material compiler for `glb_compile`.

use std::collections::BTreeMap;

use omni_map::MPREFAB_MODEL_NAMESPACE;

use crate::dxt5_write::{
    VTF_DXT5_FLAGS, VTF_FLAG_NORMAL, apply_metallic_lift_rgba8, encode_vtf_72_dxt1_mipmapped,
    encode_vtf_72_dxt5_mipmapped, nearest_pot_capped, prepare_normal_rgba8, resize_rgba8,
};
use crate::glb_parse::GlbMaterialData;
use crate::vpk::AssetError;

pub(crate) struct CompiledGlbMaterial {
    pub vmt_relpath: String,
    pub is_opaque: bool,
    pub files: BTreeMap<String, Vec<u8>>,
}

pub(crate) fn compile_glb_material_to_source(
    mat: &GlbMaterialData,
    asset_id: &str,
    surfaceprop: &str,
    max_texture_px: u32,
) -> Result<CompiledGlbMaterial, AssetError> {
    let cap = max_texture_px.clamp(16, 2048);
    let mat_dir_vmt = format!("models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}");
    let mat_dir_pak = format!("materials/{mat_dir_vmt}");
    let slug = &mat.slug;
    let mut files = BTreeMap::new();

    let (mean_metal, mean_rough, scaled_mr) = effective_metallic_roughness(mat);
    let (aw, ah, mut albedo) = build_albedo_rgba(mat, cap)?;
    if mean_metal > 0.15 {
        apply_metallic_lift_rgba8(&mut albedo, (0.22 * mean_metal).min(0.24));
    }
    let is_opaque = mat.alpha_mode == "OPAQUE";
    let base_vtf = if is_opaque {
        let rgb: Vec<u8> = albedo
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        encode_vtf_72_dxt1_mipmapped(aw, ah, &rgb)
    } else {
        let premul = mat.alpha_mode == "BLEND";
        encode_vtf_72_dxt5_mipmapped(aw, ah, &albedo, VTF_DXT5_FLAGS, premul, 16, false)
    }
    .map_err(AssetError::InvalidFormat)?;
    files.insert(format!("{mat_dir_pak}/{slug}.vtf"), base_vtf);

    let mut bumpmap_vmt: Option<String> = None;
    if let Some((nw_src, nh_src, ref n_src)) = mat.normal_rgba {
        let (nw, nh) = (
            nearest_pot_capped(nw_src, cap).max(16),
            nearest_pot_capped(nh_src, cap).max(16),
        );
        let mut n_rgba =
            resize_rgba8(nw_src, nh_src, n_src, nw, nh).map_err(AssetError::InvalidFormat)?;
        apply_normal_scale(&mut n_rgba, mat.normal_scale);
        prepare_normal_rgba8(&mut n_rgba, true, true);
        if let Some((mr_w, mr_h, ref mr)) = scaled_mr {
            let mr_r = resize_rgba8(mr_w, mr_h, mr, nw, nh).map_err(AssetError::InvalidFormat)?;
            for (np, mp) in n_rgba.chunks_exact_mut(4).zip(mr_r.chunks_exact(4)) {
                np[3] = 255 - mp[1]; // roughness -> gloss alpha
            }
        } else {
            let gloss = ((1.0 - mean_rough) * 255.0).round().clamp(0.0, 255.0) as u8;
            for np in n_rgba.chunks_exact_mut(4) {
                np[3] = gloss;
            }
        }
        let n_vtf = encode_vtf_72_dxt5_mipmapped(
            nw,
            nh,
            &n_rgba,
            VTF_DXT5_FLAGS | VTF_FLAG_NORMAL,
            false,
            16,
            true,
        )
        .map_err(AssetError::InvalidFormat)?;
        files.insert(format!("{mat_dir_pak}/{slug}_normal.vtf"), n_vtf);
        bumpmap_vmt = Some(format!("{mat_dir_vmt}/{slug}_normal"));
    }

    let mut phong_vmt: Option<String> = None;
    if let Some((mr_w, mr_h, ref mr)) = scaled_mr {
        let (pw, ph) = (
            nearest_pot_capped(mr_w, cap).max(16),
            nearest_pot_capped(mr_h, cap).max(16),
        );
        let mr_r = resize_rgba8(mr_w, mr_h, mr, pw, ph).map_err(AssetError::InvalidFormat)?;
        let mut phong_rgb = Vec::with_capacity(pw as usize * ph as usize * 3);
        for px in mr_r.chunks_exact(4) {
            phong_rgb.extend_from_slice(&[255 - px[1], px[2], 0]);
        }
        let p_vtf =
            encode_vtf_72_dxt1_mipmapped(pw, ph, &phong_rgb).map_err(AssetError::InvalidFormat)?;
        files.insert(format!("{mat_dir_pak}/{slug}_phong.vtf"), p_vtf);
        phong_vmt = Some(format!("{mat_dir_vmt}/{slug}_phong"));
    }

    let vmt_text = build_vertex_lit_vmt(
        &format!("{mat_dir_vmt}/{slug}"),
        bumpmap_vmt.as_deref(),
        phong_vmt.as_deref(),
        surfaceprop,
        mat,
        mean_metal,
        mean_rough,
    );
    let vmt_relpath = format!("{mat_dir_pak}/{slug}.vmt");
    files.insert(vmt_relpath.clone(), vmt_text.into_bytes());
    Ok(CompiledGlbMaterial {
        vmt_relpath,
        is_opaque,
        files,
    })
}

fn build_albedo_rgba(mat: &GlbMaterialData, cap: u32) -> Result<(u32, u32, Vec<u8>), AssetError> {
    let f = mat.base_color_factor;
    let (src_w, src_h, mut rgba) = if let Some((w, h, ref px)) = mat.base_color_rgba {
        let mut buf = px.clone();
        for p in buf.chunks_exact_mut(4) {
            for c in 0..4 {
                p[c] = (f32::from(p[c]) * f[c]).round().clamp(0.0, 255.0) as u8;
            }
        }
        (w, h, buf)
    } else {
        let pix = [
            (f[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (f[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (f[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (f[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ];
        (16, 16, pix.repeat(256))
    };
    let (tw, th) = (
        nearest_pot_capped(src_w, cap).max(16),
        nearest_pot_capped(src_h, cap).max(16),
    );
    rgba = resize_rgba8(src_w, src_h, &rgba, tw, th).map_err(AssetError::InvalidFormat)?;
    if let Some((ow, oh, ref occ)) = mat.occlusion_rgba
        && mat.occlusion_strength > 1e-4
    {
        let occ_r = resize_rgba8(ow, oh, occ, tw, th).map_err(AssetError::InvalidFormat)?;
        let s = mat.occlusion_strength;
        for (px, op) in rgba.chunks_exact_mut(4).zip(occ_r.chunks_exact(4)) {
            let ao = 1.0 - s * (1.0 - f32::from(op[0]) / 255.0);
            for c in &mut px[..3] {
                *c = (f32::from(*c) * ao).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok((tw, th, rgba))
}

type RgbaImage = (u32, u32, Vec<u8>);

fn effective_metallic_roughness(mat: &GlbMaterialData) -> (f32, f32, Option<RgbaImage>) {
    let (mf, rf) = (
        mat.metallic_factor.clamp(0.0, 1.0),
        mat.roughness_factor.clamp(0.0, 1.0),
    );
    let Some((w, h, ref px)) = mat.metallic_roughness_rgba else {
        return (mf, rf, None);
    };
    let (mut sr, mut sm, mut out) = (0.0f64, 0.0f64, vec![0u8; px.len()]);
    for (dst, src) in out.chunks_exact_mut(4).zip(px.chunks_exact(4)) {
        let r = (f32::from(src[1]) * rf).round().clamp(0.0, 255.0);
        let m = (f32::from(src[2]) * mf).round().clamp(0.0, 255.0);
        dst[1] = r as u8;
        dst[2] = m as u8;
        dst[3] = 255;
        sr += f64::from(r) / 255.0;
        sm += f64::from(m) / 255.0;
    }
    let n = (px.len() / 4).max(1) as f64;
    ((sm / n) as f32, (sr / n) as f32, Some((w, h, out)))
}

fn apply_normal_scale(rgba: &mut [u8], scale: f32) {
    if (scale - 1.0).abs() <= 1e-4 {
        return;
    }
    for px in rgba.chunks_exact_mut(4) {
        let nx = (f32::from(px[0]) * (2.0 / 255.0) - 1.0) * scale;
        let ny = (f32::from(px[1]) * (2.0 / 255.0) - 1.0) * scale;
        px[0] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

fn build_vertex_lit_vmt(
    base: &str,
    bump: Option<&str>,
    phong_exp_tex: Option<&str>,
    surfaceprop: &str,
    mat: &GlbMaterialData,
    mean_metal: f32,
    mean_rough: f32,
) -> String {
    let gloss = (1.0 - mean_rough).clamp(0.05, 0.98);
    let phong_exp = 4.0 + gloss.powf(2.2) * 124.0;
    let phong_boost = 0.15 + 0.65 * gloss + 1.85 * mean_metal;
    let fresnel = if mean_metal >= 0.5 {
        "[0.5 0.75 1.0]"
    } else {
        "[0.05 0.35 1.0]"
    };
    let sp = if surfaceprop.trim().is_empty() {
        "concrete"
    } else {
        surfaceprop.trim()
    };

    let mut lines = vec![
        "\"VertexLitGeneric\"".to_owned(),
        "{".to_owned(),
        format!("\t\"$basetexture\" \"{base}\""),
    ];
    if let Some(b) = bump {
        lines.push(format!("\t\"$bumpmap\" \"{b}\""));
    }
    lines.push("\t\"$phong\" \"1\"".to_owned());
    if let Some(pe) = phong_exp_tex {
        lines.push(format!("\t\"$phongexponenttexture\" \"{pe}\""));
        lines.push("\t\"$phongalbedotint\" \"1\"".to_owned());
    } else {
        lines.push(format!("\t\"$phongexponent\" \"{phong_exp:.2}\""));
        if mean_metal >= 0.35 {
            lines.push("\t\"$phongalbedotint\" \"1\"".to_owned());
        }
    }
    lines.push(format!("\t\"$phongboost\" \"{phong_boost:.3}\""));
    lines.push(format!("\t\"$phongfresnelranges\" \"{fresnel}\""));
    if mat.alpha_mode == "MASK" {
        lines.push("\t\"$alphatest\" \"1\"".to_owned());
        lines.push(format!(
            "\t\"$alphatestreference\" \"{:.2}\"",
            mat.alpha_cutoff.clamp(0.01, 0.99)
        ));
    } else if mat.alpha_mode == "BLEND" {
        lines.push("\t\"$translucent\" \"1\"".to_owned());
    }
    if mat.double_sided {
        lines.push("\t\"$nocull\" \"1\"".to_owned());
    }
    lines.push(format!(
        "\t\"$surfaceprop\" \"{}\"",
        sp.to_ascii_lowercase()
    ));
    lines.push("\t\"$model\" \"1\"".to_owned());
    lines.push("}".to_owned());
    lines.push(String::new());
    lines.join("\n")
}

pub(crate) fn build_visual_smd(scene: &crate::glb_io::ParsedGlbScene) -> String {
    let mut out = String::from(
        "version 1\nnodes\n0 \"root\" -1\nend\nskeleton\ntime 0\n0 0 0 0 0 0 0\nend\ntriangles\n",
    );
    for sub in &scene.visual_submeshes {
        let mat = if sub.material_slug.is_empty() {
            "default"
        } else {
            &sub.material_slug
        };
        for tri in &sub.indices {
            out.push_str(mat);
            out.push('\n');
            for &vi in tri {
                let (v, n, uv) = (
                    sub.vertices[vi as usize],
                    sub.normals[vi as usize],
                    sub.uvs[vi as usize],
                );
                // V-flip UV for StudioMDL SMD (`1.0 - v`).
                out.push_str(&format!(
                    "0 {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
                    v[0],
                    v[1],
                    v[2],
                    n[0],
                    n[1],
                    n[2],
                    uv[0],
                    1.0 - uv[1]
                ));
            }
        }
    }
    out.push_str("end\n");
    out
}

pub(crate) fn build_collision_smd(
    collision: &omni_map::GlbCollisionValidationResult,
    mat_slug: &str,
) -> String {
    let mut out = String::from(
        "version 1\nnodes\n0 \"root\" -1\nend\nskeleton\ntime 0\n0 0 0 0 0 0 0\nend\ntriangles\n",
    );
    for hull in &collision.hulls {
        let mut smooth = vec![glam::DVec3::ZERO; hull.vertices_hu.len()];
        for &[a, b, c] in &hull.triangles {
            let (v0, v1, v2) = (
                glam::DVec3::from_array(hull.vertices_hu[a as usize]),
                glam::DVec3::from_array(hull.vertices_hu[b as usize]),
                glam::DVec3::from_array(hull.vertices_hu[c as usize]),
            );
            let fn_v = (v1 - v0).cross(v2 - v0);
            smooth[a as usize] += fn_v;
            smooth[b as usize] += fn_v;
            smooth[c as usize] += fn_v;
        }
        for tri in &hull.triangles {
            out.push_str(mat_slug);
            out.push('\n');
            for &vi in tri {
                let v = hull.vertices_hu[vi as usize];
                let n = smooth[vi as usize].normalize_or(glam::DVec3::Z);
                out.push_str(&format!(
                    "0 {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} 0.000000 0.000000\n",
                    v[0], v[1], v[2], n.x, n.y, n.z
                ));
            }
        }
    }
    out.push_str("end\n");
    out
}

pub(crate) fn build_qc(
    asset_id: &str,
    ref_smd: &str,
    phys_smd: Option<&str>,
    surfaceprop: &str,
    all_opaque: bool,
    collision: &omni_map::GlbCollisionValidationResult,
) -> String {
    let mut lines = vec![
        format!("$modelname \"{MPREFAB_MODEL_NAMESPACE}/{asset_id}/{asset_id}.mdl\""),
        "$origin 0 0 0 -90".to_owned(),
        "$staticprop".to_owned(),
        format!("$surfaceprop \"{surfaceprop}\""),
    ];
    if all_opaque {
        lines.push("$opaque".to_owned());
    }
    lines.push(format!(
        "$cdmaterials \"models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}/\""
    ));
    lines.push(format!("$body \"Body\" \"{ref_smd}\""));
    lines.push(format!("$sequence \"idle\" \"{ref_smd}\" fps 1"));
    if let Some(pn) = phys_smd {
        lines.push(format!("$collisionmodel \"{pn}\""));
        lines.push("{".to_owned());
        lines.push("    $automass".to_owned());
        if collision.concave || collision.solid_count > 1 {
            lines.push("    $concave".to_owned());
            lines.push(format!(
                "    $maxconvexpieces {}",
                collision.solid_count.max(32)
            ));
        }
        lines.push("}".to_owned());
    }
    lines.push(String::new());
    lines.join("\n")
}
