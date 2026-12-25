//! Read-only StudioMDL + IVP `.phy` extraction, uniform `f64` scaling, convexity validation,
//! and ASCII `.smd`/`.qc` writers for True-Scale Rebake (zero `.phy` patching, Paket 7.1b).

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{
    ExplicitHullMesh, GlbCollisionMode, GlbCollisionValidationResult, validate_glb_collision,
};

use crate::hash_util::sha256_hex;
use crate::mdl::{MDL_MAGIC, ModelLibrary, is_foliage_model};
use crate::mdl_mesh::{MdlMesh, parse_mdl_mesh};
use crate::phy::{RawPhyHull, RawPhyModel, parse_phy_bytes};
pub use crate::prop_scale_smd::{
    write_scaled_collision_smd, write_scaled_qc, write_scaled_visual_smd,
};
use crate::vmt::MaterialLibrary;
use crate::vpk::{AssetError, normalize_vpk_path};

pub const MDL_FLAG_FORCE_OPAQUE: u32 = 0x0000_0004;
pub const MDL_FLAG_TRANSLUCENT_TWOPASS: u32 = 0x0000_0008;

/// Extra metadata read directly from a v44–v49 StudioMDL header (read-only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedModelExtras {
    pub flags: u32,
    pub surfaceprop: String,
    pub cdmaterials: Vec<String>,
    pub skin_families: Vec<Vec<String>>,
}

/// Complete read-only source binaries + parsed LOD0 geometry & optional `.phy` for scaling.
#[derive(Debug, Clone)]
pub struct ExtractedScaleSource {
    pub canonical_model_path: String,
    pub source_sha256: String,
    pub extras: ExtractedModelExtras,
    pub visual_mesh: MdlMesh,
    pub collision: Option<RawPhyModel>,
    pub has_alpha_material: bool,
    pub is_foliage: bool,
    pub source_bounds_min_hu: [f64; 3],
    pub source_bounds_max_hu: [f64; 3],
}

/// Scaled visual submesh in local Source Z-up HU (normals preserved under uniform scale).
#[derive(Debug, Clone)]
pub struct ScaledVisualSubmesh {
    pub material_name: String,
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// Scaled visual + convexity-validated collision geometry ready for `.smd`/`.qc` emission.
#[derive(Debug, Clone)]
pub struct ScaledPropGeometry {
    pub scale: f64,
    pub visual_submeshes: Vec<ScaledVisualSubmesh>,
    pub cdmaterials: Vec<String>,
    pub skin_families: Vec<Vec<String>>,
    pub surfaceprop: String,
    pub is_opaque: bool,
    pub is_mostly_opaque: bool,
    pub collision: Option<GlbCollisionValidationResult>,
}

/// Parse MDL flags (`0x04`, `0x08`), `surfaceprop` (offset 308), `cdmaterials`, and all
/// `$texturegroup "skinfamilies"` rows from raw v44–v49 `.mdl` bytes.
pub fn parse_mdl_header_extras(mdl: &[u8]) -> Result<ExtractedModelExtras, AssetError> {
    if mdl.len() < 240 || &mdl[0..4] != MDL_MAGIC {
        return Err(AssetError::InvalidFormat(
            "invalid MDL header (expected IDST, >= 240 bytes)".to_owned(),
        ));
    }
    let version = read_i32(mdl, 4);
    if !(44..=49).contains(&version) {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported MDL version {version} (expected 44..=49)"
        )));
    }
    let flags = read_u32(mdl, 152);
    let mut surfaceprop = "default".to_owned();
    if mdl.len() >= 312
        && let Ok(sp_off) = usize::try_from(read_i32(mdl, 308))
        && sp_off > 0
        && sp_off < mdl.len()
    {
        let txt = read_cstr_at(mdl, sp_off);
        if !txt.trim().is_empty() {
            surfaceprop = txt.trim().to_owned();
        }
    }
    let (num_tex, tex_idx) = (
        usize::try_from(read_i32(mdl, 204)).unwrap_or(0),
        usize::try_from(read_i32(mdl, 208)).ok(),
    );
    let (num_cd, cd_idx) = (
        usize::try_from(read_i32(mdl, 212)).unwrap_or(0),
        usize::try_from(read_i32(mdl, 216)).ok(),
    );
    let (n_ref, n_fam, skin_idx) = (
        usize::try_from(read_i32(mdl, 220)).unwrap_or(0),
        usize::try_from(read_i32(mdl, 224)).unwrap_or(0),
        usize::try_from(read_i32(mdl, 228)).ok(),
    );

    let mut tex_names = Vec::with_capacity(num_tex.min(256));
    if let Some(ti) = tex_idx {
        for i in 0..num_tex.min(256) {
            let Some(off) = i.checked_mul(64).and_then(|d| ti.checked_add(d)) else {
                break;
            };
            if off.checked_add(4).is_none_or(|e| e > mdl.len()) {
                break;
            }
            let name = off
                .checked_add_signed(read_i32(mdl, off) as isize)
                .map(|a| read_cstr_at(mdl, a))
                .unwrap_or_default()
                .replace('\\', "/")
                .trim_matches('/')
                .to_owned();
            tex_names.push(if name.is_empty() {
                "default".to_owned()
            } else {
                name
            });
        }
    }
    let (mut cdmaterials, mut seen_cd) = (Vec::with_capacity(num_cd.min(64)), BTreeSet::new());
    if let Some(ci) = cd_idx {
        for i in 0..num_cd.min(64) {
            let Some(pos) = i.checked_mul(4).and_then(|d| ci.checked_add(d)) else {
                break;
            };
            if pos.checked_add(4).is_none_or(|e| e > mdl.len()) {
                break;
            }
            if let Ok(so) = usize::try_from(read_i32(mdl, pos)) {
                let dir = read_cstr_at(mdl, so)
                    .replace('\\', "/")
                    .trim_matches('/')
                    .to_owned();
                if !dir.is_empty() && seen_cd.insert(dir.to_ascii_lowercase()) {
                    cdmaterials.push(dir);
                }
            }
        }
    }
    let mut skin_families = Vec::new();
    if n_ref > 0
        && n_fam > 0
        && let Some(si) = skin_idx
        && let Some(row_bytes) = n_ref.checked_mul(2)
    {
        for fam_i in 0..n_fam.min(64) {
            let Some(row_off) = fam_i.checked_mul(row_bytes).and_then(|d| si.checked_add(d)) else {
                break;
            };
            if row_off.checked_add(row_bytes).is_none_or(|e| e > mdl.len()) {
                break;
            }
            skin_families.push(
                (0..n_ref)
                    .map(|c| {
                        let ti = read_i16(mdl, row_off + c * 2);
                        if ti >= 0 && (ti as usize) < tex_names.len() {
                            tex_names[ti as usize].clone()
                        } else {
                            tex_names
                                .first()
                                .cloned()
                                .unwrap_or_else(|| "default".to_owned())
                        }
                    })
                    .collect(),
            );
        }
    }
    Ok(ExtractedModelExtras {
        flags,
        surfaceprop,
        cdmaterials,
        skin_families,
    })
}

/// Extract a model read-only from `ModelLibrary` (custom roots + stock Empires/HL2 VPKs).
pub fn extract_model_for_scale_bake(
    models: &ModelLibrary,
    materials: Option<&MaterialLibrary>,
    canonical_model_path: &str,
) -> Result<ExtractedScaleSource, AssetError> {
    let norm = normalize_vpk_path(canonical_model_path);
    if !norm.ends_with(".mdl") {
        return Err(AssetError::InvalidFormat(format!(
            "invalid model path `{canonical_model_path}` (expected .mdl)"
        )));
    }
    let stem = &norm[..norm.len() - 4];
    let mdl_bytes = models.read_asset_bytes(&norm)?;
    let vvd_bytes = models.read_asset_bytes(&format!("{stem}.vvd"))?;
    let vtx_bytes = models
        .read_asset_bytes(&format!("{stem}.dx90.vtx"))
        .or_else(|_| models.read_asset_bytes(&format!("{stem}.dx80.vtx")))
        .or_else(|_| models.read_asset_bytes(&format!("{stem}.sw.vtx")))?;
    let phy_bytes = models.read_asset_bytes(&format!("{stem}.phy")).ok();

    let source_sha256 = compute_source_binaries_sha256(
        &norm,
        &mdl_bytes,
        &vvd_bytes,
        &vtx_bytes,
        phy_bytes.as_deref(),
    );
    let mut extras = parse_mdl_header_extras(&mdl_bytes)?;
    let visual_mesh = parse_mdl_mesh(&norm, &mdl_bytes, &vvd_bytes, &vtx_bytes, 0)?;
    let collision = match phy_bytes.as_deref() {
        Some(raw) => parse_phy_bytes(raw)
            .map_err(|e| AssetError::InvalidFormat(format!("failed to parse `{stem}.phy`: {e}")))?,
        None => None,
    };
    let is_foliage = is_foliage_model(&norm);
    let has_alpha_material = is_foliage || detect_alpha_materials(materials, &visual_mesh);
    if has_alpha_material {
        extras.flags &= !MDL_FLAG_FORCE_OPAQUE;
    }

    Ok(ExtractedScaleSource {
        source_bounds_min_hu: visual_mesh.bounds_min.map(f64::from),
        source_bounds_max_hu: visual_mesh.bounds_max.map(f64::from),
        canonical_model_path: norm,
        source_sha256,
        extras,
        visual_mesh,
        collision,
        has_alpha_material,
        is_foliage,
    })
}

/// Uniformly scale visual geometry & optional IVP collision hulls in `f64` and validate convexity.
pub fn scale_and_prepare_prop_geometry(
    source: &ExtractedScaleSource,
    quantized_scale: f64,
) -> Result<ScaledPropGeometry, AssetError> {
    if !quantized_scale.is_finite() || quantized_scale <= 0.0 {
        return Err(AssetError::InvalidFormat(format!(
            "invalid scale factor {quantized_scale}"
        )));
    }
    let (mut cdmaterials, mut seen_cd) = (Vec::new(), BTreeSet::new());
    let mut push_cd = |dir: &str| {
        let clean = dir.trim().replace('\\', "/").trim_matches('/').to_owned();
        if !clean.is_empty() && seen_cd.insert(clean.to_ascii_lowercase()) {
            cdmaterials.push(clean);
        }
    };
    for cd in &source.extras.cdmaterials {
        push_cd(cd);
    }

    let mut visual_submeshes = Vec::with_capacity(source.visual_mesh.submeshes.len());
    for sub in &source.visual_mesh.submeshes {
        let (dir, leaf) = split_mat_dir_and_leaf(&sub.texture_name);
        if !dir.is_empty() {
            push_cd(&dir);
        }
        let positions = sub
            .vertices
            .iter()
            .map(|v| {
                [
                    f64::from(v.position[0]) * quantized_scale,
                    f64::from(v.position[1]) * quantized_scale,
                    f64::from(v.position[2]) * quantized_scale,
                ]
            })
            .collect();
        visual_submeshes.push(ScaledVisualSubmesh {
            material_name: leaf,
            positions,
            normals: sub.vertices.iter().map(|v| v.normal).collect(),
            uvs: sub.vertices.iter().map(|v| v.uv).collect(),
            indices: sub.indices.clone(),
        });
    }
    let mut skin_families = Vec::with_capacity(source.extras.skin_families.len());
    for fam in &source.extras.skin_families {
        let mut row = Vec::with_capacity(fam.len());
        for raw_m in fam {
            let (dir, leaf) = split_mat_dir_and_leaf(raw_m);
            if !dir.is_empty() {
                push_cd(&dir);
            }
            row.push(leaf);
        }
        skin_families.push(row);
    }

    let mut surfaceprop = source.extras.surfaceprop.clone();
    let collision = if let Some(ref phy) = source.collision
        && !phy.hulls.is_empty()
    {
        if !phy.surfaceprop.trim().is_empty() && phy.surfaceprop != "default" {
            surfaceprop = phy.surfaceprop.clone();
        }
        let explicit: Vec<ExplicitHullMesh> = phy
            .hulls
            .iter()
            .enumerate()
            .map(|(i, h)| build_scaled_explicit_hull(h, i, quantized_scale))
            .collect();
        Some(
            validate_glb_collision(&[], &[], &explicit, GlbCollisionMode::ExplicitHulls).map_err(
                |e| {
                    AssetError::InvalidFormat(format!(
                        "scaled collision validation failed for `{}`: {e}",
                        source.canonical_model_path
                    ))
                },
            )?,
        )
    } else {
        None
    };
    let is_mostly_opaque = (source.extras.flags & MDL_FLAG_TRANSLUCENT_TWOPASS) != 0;
    let is_opaque = !source.has_alpha_material
        && !is_mostly_opaque
        && (source.extras.flags & MDL_FLAG_FORCE_OPAQUE) != 0;
    Ok(ScaledPropGeometry {
        scale: quantized_scale,
        visual_submeshes,
        cdmaterials,
        skin_families,
        surfaceprop: if surfaceprop.trim().is_empty() {
            "default".to_owned()
        } else {
            surfaceprop
        },
        is_opaque,
        is_mostly_opaque,
        collision,
    })
}

fn build_scaled_explicit_hull(hull: &RawPhyHull, idx: usize, scale: f64) -> ExplicitHullMesh {
    let vertices_hu: Vec<[f64; 3]> = hull
        .vertices
        .iter()
        .map(|v| {
            [
                f64::from(v[0]) * scale,
                f64::from(v[1]) * scale,
                f64::from(v[2]) * scale,
            ]
        })
        .collect();
    let mut triangles = hull.triangles.clone();
    // Flip uniformly inward IVP hulls to outward CCW; mixed winding still fails validate_glb_collision.
    if signed_volume_hu(&vertices_hu, &triangles) < 0.0 {
        for tri in &mut triangles {
            tri.swap(1, 2);
        }
    }
    ExplicitHullMesh {
        node_name: format!("phy_hull_{idx}"),
        vertices_hu,
        triangles,
    }
}

fn signed_volume_hu(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    if verts.is_empty() || tris.is_empty() {
        return 0.0;
    }
    let centroid = verts
        .iter()
        .fold(DVec3::ZERO, |acc, &p| acc + DVec3::from_array(p))
        / (verts.len() as f64);
    let mut vol6 = 0.0;
    for &[a, b, c] in tris {
        let (Some(&pa), Some(&pb), Some(&pc)) = (
            verts.get(a as usize),
            verts.get(b as usize),
            verts.get(c as usize),
        ) else {
            continue;
        };
        vol6 += (DVec3::from_array(pa) - centroid)
            .dot((DVec3::from_array(pb) - centroid).cross(DVec3::from_array(pc) - centroid));
    }
    vol6 / 6.0
}

fn detect_alpha_materials(materials: Option<&MaterialLibrary>, mesh: &MdlMesh) -> bool {
    let Some(lib) = materials else { return false };
    mesh.submeshes.iter().any(|sub| {
        lib.resolve_first_material(&sub.material_candidates)
            .and_then(|mat| lib.read_vmt_hints(&mat).ok())
            .is_some_and(|h| h.alpha_test || h.translucent)
    })
}

fn compute_source_binaries_sha256(
    canon: &str,
    mdl: &[u8],
    vvd: &[u8],
    vtx: &[u8],
    phy: Option<&[u8]>,
) -> String {
    let mut buf = Vec::with_capacity(
        64 + canon.len() + mdl.len() + vvd.len() + vtx.len() + phy.map_or(0, <[u8]>::len),
    );
    buf.extend_from_slice(b"omni_scale_src:v1\0");
    buf.extend_from_slice(canon.as_bytes());
    for (tag, data) in [
        (b"mdl".as_slice(), mdl),
        (b"vvd".as_slice(), vvd),
        (b"vtx".as_slice(), vtx),
        (b"phy".as_slice(), phy.unwrap_or(&[])),
    ] {
        buf.push(0);
        buf.extend_from_slice(tag);
        buf.push(b':');
        buf.extend_from_slice(data.len().to_string().as_bytes());
        buf.push(0);
        buf.extend_from_slice(data);
    }
    sha256_hex(&buf)
}

fn split_mat_dir_and_leaf(raw: &str) -> (String, String) {
    let clean = raw.trim().replace('\\', "/").trim_matches('/').to_owned();
    if clean.is_empty() {
        return (String::new(), "default".to_owned());
    }
    match clean.rsplit_once('/') {
        Some((d, l)) => (
            d.trim_matches('/').to_owned(),
            if l.trim().is_empty() {
                "default"
            } else {
                l.trim()
            }
            .to_owned(),
        ),
        None => (String::new(), clean),
    }
}

fn read_cstr_at(d: &[u8], off: usize) -> String {
    if off >= d.len() {
        return String::new();
    }
    let s = &d[off..];
    String::from_utf8_lossy(&s[..s.iter().position(|&b| b == 0).unwrap_or(s.len())]).into_owned()
}
#[inline]
fn read_i16(d: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
fn read_i32(d: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn read_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
