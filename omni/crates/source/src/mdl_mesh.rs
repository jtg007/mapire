//! Pure-Rust Source StudioMDL LOD0 mesh parser (`.mdl` v44–49 + `.vvd` v4 + `.dx90.vtx` v7).
//!
//! Direct port of the battle-tested `source/mdl_read.py` binary layout so every Empires building,
//! commander vehicle, turret, resource node, and `prop_static`/`prop_dynamic` renders as its exact
//! 3D in-game geometry in `omni-view` without any external dependency.

use std::collections::BTreeMap;

use glam::Vec3;

use crate::mdl::{MDL_MAGIC, ModelLibrary};
use crate::mdl_vtx::parse_vtx_lod0_indices;
use crate::vpk::AssetError;

const VVD_MAGIC: &[u8; 4] = b"IDSV";
const VVD_VERSION: i32 = 4;
const VVD_VERTEX_STRIDE: usize = 48;
/// Hard cap on vertices decoded from one `.vvd` file (guards against adversarial fixup bombs).
const MAX_VVD_LOD0_VERTICES: usize = 500_000;

/// One StudioMDL LOD0 vertex in local Source Z-up Hammer Units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MdlVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Compact indexed triangle submesh for one resolved material slot on a StudioMDL model.
#[derive(Debug, Clone, PartialEq)]
pub struct MdlSubmesh {
    pub vertices: Vec<MdlVertex>,
    pub indices: Vec<u32>,
    pub texture_name: String,
    /// Ordered candidate material paths (without `materials/` or `.vmt`) derived from `cdmaterials`.
    pub material_candidates: Vec<String>,
}

/// Parsed LOD0 static geometry and tight vertex bounds of a Source StudioMDL asset.
#[derive(Debug, Clone, PartialEq)]
pub struct MdlMesh {
    pub model_path: String,
    pub skin: i32,
    pub submeshes: Vec<MdlSubmesh>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl MdlMesh {
    pub fn total_triangles(&self) -> usize {
        self.submeshes.iter().map(|s| s.indices.len() / 3).sum()
    }
}

/// Load and parse a StudioMDL LOD0 mesh (`.mdl` + `.vvd` + `.dx90.vtx`/`.dx80.vtx`/`.sw.vtx`)
/// from `ModelLibrary` (loose files + mounted Empires/HL2 VPKs).
pub fn load_mdl_mesh_from_library(
    lib: &ModelLibrary,
    rel_path: &str,
    skin: i32,
) -> Result<MdlMesh, AssetError> {
    let norm = rel_path
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let stem = norm.strip_suffix(".mdl").unwrap_or(&norm);
    let mdl_bytes = lib.read_asset_bytes(&format!("{stem}.mdl"))?;
    let vvd_bytes = lib.read_asset_bytes(&format!("{stem}.vvd"))?;
    let vtx_bytes = lib
        .read_asset_bytes(&format!("{stem}.dx90.vtx"))
        .or_else(|_| lib.read_asset_bytes(&format!("{stem}.dx80.vtx")))
        .or_else(|_| lib.read_asset_bytes(&format!("{stem}.sw.vtx")))?;
    parse_mdl_mesh(&norm, &mdl_bytes, &vvd_bytes, &vtx_bytes, skin)
}

/// Parse LOD0 static geometry directly from raw `.mdl`, `.vvd`, and `.dx90.vtx` bytes.
pub fn parse_mdl_mesh(
    model_path: &str,
    mdl: &[u8],
    vvd: &[u8],
    vtx: &[u8],
    skin: i32,
) -> Result<MdlMesh, AssetError> {
    let skin_mats = crate::mdl_skinning::compute_idle_skin_matrices(mdl);
    let verts_all = parse_vvd_lod0(vvd, skin_mats.as_deref())?;
    let meta = parse_mdl_mesh_meta(mdl, skin)?;
    let mesh_indices = parse_vtx_lod0_indices(vtx, meta.version, &meta.bodyparts, verts_all.len())?;
    if mesh_indices.is_empty() {
        return Err(AssetError::InvalidFormat(format!(
            "model `{model_path}` produced zero LOD0 triangles"
        )));
    }

    // Group triangles sharing the same skin-remapped texture index in deterministic order.
    let mut grouped: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (mat_idx, idx_list) in mesh_indices {
        let resolved_tex = match meta.skin_map.get(mat_idx).copied() {
            Some(mapped) if mapped >= 0 => mapped as usize,
            _ => mat_idx,
        };
        grouped.entry(resolved_tex).or_default().extend(idx_list);
    }

    let mut submeshes = Vec::with_capacity(grouped.len());
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    for (tex_idx, raw_indices) in grouped {
        // Vote winding ONCE per submesh (Source D3D9 VTX is consistently CW -> flip to CCW),
        // preventing smooth-shaded bevel/curved triangles from flipping individually into holes.
        let mut cw_votes = 0usize;
        let mut ccw_votes = 0usize;
        for tri in raw_indices.chunks_exact(3) {
            let (Some(&v0), Some(&v1), Some(&v2)) = (
                verts_all.get(tri[0] as usize),
                verts_all.get(tri[1] as usize),
                verts_all.get(tri[2] as usize),
            ) else {
                continue;
            };
            let geo_n = (Vec3::from_array(v1.position) - Vec3::from_array(v0.position))
                .cross(Vec3::from_array(v2.position) - Vec3::from_array(v0.position));
            let avg_n = Vec3::from_array(v0.normal)
                + Vec3::from_array(v1.normal)
                + Vec3::from_array(v2.normal);
            if avg_n.length_squared() > 1e-6 {
                let d = geo_n.dot(avg_n);
                if d < -1e-6 {
                    cw_votes += 1;
                } else if d > 1e-6 {
                    ccw_votes += 1;
                }
            }
        }
        let flip_submesh = cw_votes >= ccw_votes;

        let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
        let mut sub_verts = Vec::new();
        let mut sub_indices = Vec::with_capacity(raw_indices.len());

        for tri in raw_indices.chunks_exact(3) {
            let [g0, g1, g2] = [tri[0], tri[1], tri[2]];
            let (Some(&v0), Some(&v1), Some(&v2)) = (
                verts_all.get(g0 as usize),
                verts_all.get(g1 as usize),
                verts_all.get(g2 as usize),
            ) else {
                continue;
            };
            if !is_finite_vec3(v0.position)
                || !is_finite_vec3(v1.position)
                || !is_finite_vec3(v2.position)
            {
                continue;
            }
            let ordered = if flip_submesh {
                [g0, g2, g1]
            } else {
                [g0, g1, g2]
            };

            for gid in ordered {
                let lid = *remap.entry(gid).or_insert_with(|| {
                    let next = sub_verts.len() as u32;
                    let v = verts_all[gid as usize];
                    for axis in 0..3 {
                        bmin[axis] = bmin[axis].min(v.position[axis]);
                        bmax[axis] = bmax[axis].max(v.position[axis]);
                    }
                    sub_verts.push(v);
                    next
                });
                sub_indices.push(lid);
            }
        }

        if sub_verts.is_empty() || sub_indices.len() < 3 {
            continue;
        }
        let tex_name = meta.tex_names.get(tex_idx).cloned().unwrap_or_default();
        let material_candidates = build_material_candidates(&tex_name, &meta.cd_dirs);
        submeshes.push(MdlSubmesh {
            vertices: sub_verts,
            indices: sub_indices,
            texture_name: tex_name,
            material_candidates,
        });
    }

    if submeshes.is_empty() || !is_finite_vec3(bmin) || !is_finite_vec3(bmax) {
        return Err(AssetError::InvalidFormat(format!(
            "model `{model_path}` has no valid renderable submeshes"
        )));
    }

    Ok(MdlMesh {
        model_path: model_path.to_owned(),
        skin: skin.max(0),
        submeshes,
        bounds_min: bmin,
        bounds_max: bmax,
    })
}

fn build_material_candidates(tex_name: &str, cd_dirs: &[String]) -> Vec<String> {
    let clean_tex = tex_name
        .replace('\\', "/")
        .trim_matches('/')
        .to_ascii_lowercase();
    let mut out = Vec::with_capacity(cd_dirs.len() + 1);
    if clean_tex.is_empty() {
        return out;
    }
    for cd in cd_dirs {
        let clean_cd = cd.replace('\\', "/").trim_matches('/').to_ascii_lowercase();
        let cand = if clean_cd.is_empty() {
            clean_tex.clone()
        } else {
            format!("{clean_cd}/{clean_tex}")
        };
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    if !out.contains(&clean_tex) {
        out.push(clean_tex);
    }
    out
}

fn parse_vvd_lod0(
    vvd: &[u8],
    skin_mats: Option<&[crate::mdl_skinning::Mat34]>,
) -> Result<Vec<MdlVertex>, AssetError> {
    if vvd.len() < 64 || &vvd[0..4] != VVD_MAGIC {
        return Err(AssetError::InvalidFormat("invalid VVD header".to_owned()));
    }
    let version = read_i32(vvd, 4);
    if version != VVD_VERSION {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported VVD version {version}"
        )));
    }
    let num_lods = read_i32(vvd, 12);
    let total_lod0_raw = if num_lods > 0 { read_i32(vvd, 16) } else { 0 };
    let Ok(total_lod0) = usize::try_from(total_lod0_raw) else {
        return Err(AssetError::InvalidFormat(
            "VVD has zero or negative LOD0 vertices".to_owned(),
        ));
    };
    if total_lod0 == 0 || total_lod0 > MAX_VVD_LOD0_VERTICES {
        return Err(AssetError::InvalidFormat(format!(
            "VVD LOD0 vertex count {total_lod0} out of bounds (1..={MAX_VVD_LOD0_VERTICES})"
        )));
    }
    let num_fixups = read_i32(vvd, 48);
    let Ok(fixup_start) = usize::try_from(read_i32(vvd, 52)) else {
        return Err(AssetError::InvalidFormat(
            "negative VVD fixup offset".to_owned(),
        ));
    };
    let Ok(vert_base) = usize::try_from(read_i32(vvd, 56)) else {
        return Err(AssetError::InvalidFormat(
            "negative VVD vertex offset".to_owned(),
        ));
    };

    let mut out = Vec::with_capacity(total_lod0.min(65_536));
    if num_fixups > 0 {
        let max_verts = total_lod0;
        for i in 0..(num_fixups as usize) {
            let Some(off) = i.checked_mul(12).and_then(|d| fixup_start.checked_add(d)) else {
                break;
            };
            let Some(off_end) = off.checked_add(12) else {
                break;
            };
            if off_end > vvd.len() {
                break;
            }
            let f_lod = read_i32(vvd, off);
            let Ok(src_id) = usize::try_from(read_i32(vvd, off + 4)) else {
                continue;
            };
            let Ok(count) = usize::try_from(read_i32(vvd, off + 8)) else {
                continue;
            };
            if f_lod >= 0 && count > 0 {
                if out.len().saturating_add(count) > max_verts {
                    return Err(AssetError::InvalidFormat(format!(
                        "VVD fixup vertex count exceeds LOD0 cap ({max_verts})"
                    )));
                }
                let Some(start) = src_id
                    .checked_mul(VVD_VERTEX_STRIDE)
                    .and_then(|d| vert_base.checked_add(d))
                else {
                    return Err(AssetError::InvalidFormat(
                        "VVD fixup offset overflow".to_owned(),
                    ));
                };
                let Some(end) = count
                    .checked_mul(VVD_VERTEX_STRIDE)
                    .and_then(|d| start.checked_add(d))
                else {
                    return Err(AssetError::InvalidFormat(
                        "VVD fixup length overflow".to_owned(),
                    ));
                };
                if end > vvd.len() {
                    return Err(AssetError::InvalidFormat(
                        "truncated VVD fixup slice".to_owned(),
                    ));
                }
                for k in 0..count {
                    out.push(read_vvd_vertex(
                        vvd,
                        start + k * VVD_VERTEX_STRIDE,
                        skin_mats,
                    ));
                }
            }
        }
        if out.is_empty() {
            return Err(AssetError::InvalidFormat(
                "VVD fixup table produced zero vertices".to_owned(),
            ));
        }
    } else {
        let Some(end) = total_lod0
            .checked_mul(VVD_VERTEX_STRIDE)
            .and_then(|d| vert_base.checked_add(d))
        else {
            return Err(AssetError::InvalidFormat(
                "VVD vertex length overflow".to_owned(),
            ));
        };
        if end > vvd.len() {
            return Err(AssetError::InvalidFormat(
                "truncated VVD vertex buffer".to_owned(),
            ));
        }
        for k in 0..total_lod0 {
            out.push(read_vvd_vertex(
                vvd,
                vert_base + k * VVD_VERTEX_STRIDE,
                skin_mats,
            ));
        }
    }
    Ok(out)
}

#[inline]
fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn read_vvd_vertex(
    vvd: &[u8],
    base: usize,
    skin_mats: Option<&[crate::mdl_skinning::Mat34]>,
) -> MdlVertex {
    // mstudiovertex_t: 16 bytes bone weights/indices, then 8 f32 (pos3, nrm3, uv2).
    let o = base + 16;
    let position = [read_f32(vvd, o), read_f32(vvd, o + 4), read_f32(vvd, o + 8)];
    let raw_n = [
        read_f32(vvd, o + 12),
        read_f32(vvd, o + 16),
        read_f32(vvd, o + 20),
    ];
    let normal = if is_finite_vec3(raw_n) {
        raw_n
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = read_f32(vvd, o + 24);
    let v = read_f32(vvd, o + 28);
    let uv = [
        if u.is_finite() { u } else { 0.0 },
        if v.is_finite() { v } else { 0.0 },
    ];
    let mut vert = MdlVertex {
        position,
        normal,
        uv,
    };
    if let Some(mats) = skin_mats {
        crate::mdl_skinning::skin_vvd_vertex(vvd, base, &mut vert, mats);
    }
    vert
}

struct MdlMeshMeta {
    version: i32,
    tex_names: Vec<String>,
    cd_dirs: Vec<String>,
    skin_map: Vec<i16>,
    /// Per bodypart -> `(model_vert_base, mat_idx, mesh_vert_off)` for each mesh of model 0.
    bodyparts: Vec<Vec<(i64, usize, i64)>>,
}

fn parse_mdl_mesh_meta(mdl: &[u8], skin: i32) -> Result<MdlMeshMeta, AssetError> {
    if mdl.len() < 240 || &mdl[0..4] != MDL_MAGIC {
        return Err(AssetError::InvalidFormat("invalid MDL header".to_owned()));
    }
    let version = read_i32(mdl, 4);
    if !(44..=49).contains(&version) {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported MDL version {version}"
        )));
    }
    let num_textures = usize::try_from(read_i32(mdl, 204)).unwrap_or(0);
    let tex_index = usize::try_from(read_i32(mdl, 208)).ok();
    let num_cdtextures = usize::try_from(read_i32(mdl, 212)).unwrap_or(0);
    let cdtex_index = usize::try_from(read_i32(mdl, 216)).ok();
    let num_skinref = usize::try_from(read_i32(mdl, 220)).unwrap_or(0);
    let num_skinfamilies = usize::try_from(read_i32(mdl, 224)).unwrap_or(0);
    let skin_index = usize::try_from(read_i32(mdl, 228)).ok();
    let num_bodyparts = usize::try_from(read_i32(mdl, 232)).unwrap_or(0);
    let bodypart_index = usize::try_from(read_i32(mdl, 236)).ok();

    let mut tex_names = Vec::with_capacity(num_textures.min(256));
    if let Some(ti) = tex_index {
        for i in 0..num_textures.min(256) {
            let Some(entry_off) = i.checked_mul(64).and_then(|d| ti.checked_add(d)) else {
                break;
            };
            if entry_off.checked_add(4).is_none_or(|e| e > mdl.len()) {
                break;
            }
            let name_rel = read_i32(mdl, entry_off);
            let name = entry_off
                .checked_add_signed(name_rel as isize)
                .map(|a| read_cstr_at(mdl, a))
                .unwrap_or_default()
                .replace('\\', "/")
                .trim_matches('/')
                .to_owned();
            tex_names.push(name);
        }
    }

    let mut cd_dirs = Vec::with_capacity(num_cdtextures.min(64));
    if let Some(ci) = cdtex_index {
        for i in 0..num_cdtextures.min(64) {
            let Some(off_pos) = i.checked_mul(4).and_then(|d| ci.checked_add(d)) else {
                break;
            };
            if off_pos.checked_add(4).is_none_or(|e| e > mdl.len()) {
                break;
            }
            if let Ok(str_off) = usize::try_from(read_i32(mdl, off_pos)) {
                let dir = read_cstr_at(mdl, str_off)
                    .replace('\\', "/")
                    .trim_matches('/')
                    .to_owned();
                cd_dirs.push(dir);
            }
        }
    }

    let mut skin_map: Vec<i16> = (0..tex_names.len()).map(|i| i as i16).collect();
    if num_skinref > 0
        && num_skinfamilies > 0
        && let Some(si) = skin_index
    {
        let fam_idx = (skin.max(0) as usize).min(num_skinfamilies - 1);
        if let Some(row_bytes) = num_skinref.checked_mul(2)
            && let Some(row_off) = fam_idx
                .checked_mul(row_bytes)
                .and_then(|d| si.checked_add(d))
            && row_off
                .checked_add(row_bytes)
                .is_some_and(|e| e <= mdl.len())
        {
            skin_map = (0..num_skinref)
                .map(|i| read_i16(mdl, row_off + i * 2))
                .collect();
        }
    }

    let mut bodyparts = Vec::with_capacity(num_bodyparts.min(64));
    if let Some(bpi) = bodypart_index {
        for bp_i in 0..num_bodyparts.min(64) {
            let Some(bp_off) = bp_i.checked_mul(16).and_then(|d| bpi.checked_add(d)) else {
                break;
            };
            if bp_off.checked_add(16).is_none_or(|e| e > mdl.len()) {
                break;
            }
            let num_models = read_i32(mdl, bp_off + 4);
            let model_rel = read_i32(mdl, bp_off + 12);
            let mut meshes_meta = Vec::new();
            if num_models > 0
                && let Some(m_off) = bp_off.checked_add_signed(model_rel as isize)
                && m_off.checked_add(148).is_some_and(|e| e <= mdl.len())
            {
                let num_meshes = usize::try_from(read_i32(mdl, m_off + 72)).unwrap_or(0);
                let mesh_rel = read_i32(mdl, m_off + 76);
                let vert_byte_off = read_i32(mdl, m_off + 84);
                let model_vert_base = i64::from(vert_byte_off) / (VVD_VERTEX_STRIDE as i64);
                if let Some(mesh_base) = m_off.checked_add_signed(mesh_rel as isize) {
                    for mesh_i in 0..num_meshes.min(256) {
                        let Some(mesh_off) = mesh_i
                            .checked_mul(116)
                            .and_then(|d| mesh_base.checked_add(d))
                        else {
                            break;
                        };
                        if mesh_off.checked_add(16).is_none_or(|e| e > mdl.len()) {
                            break;
                        }
                        if let Ok(mat_idx) = usize::try_from(read_i32(mdl, mesh_off)) {
                            let mesh_vert_off = i64::from(read_i32(mdl, mesh_off + 12));
                            meshes_meta.push((model_vert_base, mat_idx, mesh_vert_off));
                        }
                    }
                }
            }
            bodyparts.push(meshes_meta);
        }
    }

    Ok(MdlMeshMeta {
        version,
        tex_names,
        cd_dirs,
        skin_map,
        bodyparts,
    })
}

fn read_cstr_at(data: &[u8], offset: usize) -> String {
    if offset >= data.len() {
        return String::new();
    }
    let slice = &data[offset..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

#[inline]
fn read_i16(d: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
fn read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn read_f32(d: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
