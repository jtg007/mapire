//! Blockout `omni_map::Block` -> glTF 2.0 binary (`.glb`) exporter with watertight `UCX_*` hulls,
//! `mapire_blockout_v1` extras, and optional `*.blockout.json` sidecar (re-exported by `glb_io`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use glam::DVec3;
use omni_map::{Block, GlbScalePreset, ReconstructedBlock, compute_blockout_bounds_and_anchor_hu};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::glb_parse::{CHUNK_BIN, CHUNK_JSON, GLB_MAGIC, GLB_VERSION};
use crate::hash_util::sha256_hex;
use crate::vpk::AssetError;

pub const BLOCKOUT_METADATA_SCHEMA: &str = "mapire_blockout_v1";
const UV_TEXEL_TILE: f64 = 512.0;

/// Metadata summary returned by [`export_blockout_glb`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockoutGlbExportResult {
    pub output_path: PathBuf,
    pub sidecar_path: Option<PathBuf>,
    pub sha256: String,
    pub byte_size: usize,
    pub anchor_hu: [f64; 3],
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub source_block_ids: Vec<String>,
    pub scale_mode: String,
    pub hu_per_meter: f64,
    pub visual_node_count: usize,
    pub collision_hull_count: usize,
    pub triangle_count: usize,
    pub vertex_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Export selected `omni_map::Block`s to a glTF 2.0 `.glb` with exact inverse transforms,
/// watertight welded `UCX_<block_id>` convex hulls, `mapire_blockout_v1` extras, and optional sidecar.
pub fn export_blockout_glb(
    blocks: &[&Block],
    output_path: &Path,
    scale_preset: GlbScalePreset,
    include_collision_hulls: bool,
    write_sidecar: bool,
) -> Result<BlockoutGlbExportResult, AssetError> {
    if blocks.is_empty() {
        return Err(AssetError::InvalidFormat(
            "at least one Block is required for blockout .glb export".to_owned(),
        ));
    }
    let (bmin, bmax, anchor) = compute_blockout_bounds_and_anchor_hu(blocks).ok_or_else(|| {
        AssetError::InvalidFormat("blockout blocks produced degenerate bounds".to_owned())
    })?;
    let hu_per_meter = scale_preset.hu_per_meter();
    let inv_s = 1.0 / hu_per_meter;

    let mut bin = BinBuilder::default();
    let mut mat_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut root_children: Vec<usize> = Vec::new();
    let mut warnings = Vec::new();
    let mut omitted_hulls = 0usize;
    let (mut vis_nodes, mut col_hulls, mut total_tris, mut total_verts) = (0, 0, 0, 0);

    for blk in blocks {
        let rec = blk
            .reconstruct()
            .map_err(|e| AssetError::InvalidFormat(format!("block `{}` invalid: {e}", blk.id)))?;
        let non_nodraw: Vec<_> = rec
            .faces
            .iter()
            .filter(|f| {
                !blk.faces[f.face_index]
                    .material
                    .to_ascii_lowercase()
                    .contains("nodraw")
            })
            .collect();
        let chosen = if non_nodraw.is_empty() {
            rec.faces.iter().collect()
        } else {
            non_nodraw
        };
        let mut by_mat: BTreeMap<String, Vec<_>> = BTreeMap::new();
        for rf in chosen {
            by_mat
                .entry(blk.faces[rf.face_index].material.clone())
                .or_default()
                .push(rf);
        }
        let multi_mat = by_mat.len() > 1;
        for (mat_name, faces) in by_mat {
            let (mut pos, mut norm, mut uv, mut idx) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for rf in faces {
                if rf.vertices.len() < 3 {
                    continue;
                }
                let base = pos.len() as u32;
                let n = rf.normal_out;
                let gn = [n.x as f32, n.z as f32, (-n.y) as f32];
                for (pt, p_uv) in rf.vertices.iter().zip(rf.uvs.iter()) {
                    pos.push(src_to_gltf(*pt, anchor, inv_s));
                    norm.push(gn);
                    uv.push([
                        (p_uv[0] / UV_TEXEL_TILE) as f32,
                        (p_uv[1] / UV_TEXEL_TILE) as f32,
                    ]);
                }
                for k in 1..rf.vertices.len() as u32 - 1 {
                    idx.extend_from_slice(&[base, base + k, base + k + 1]);
                }
            }
            if idx.is_empty() {
                continue;
            }
            let mat_key = mat_name.trim().to_ascii_lowercase();
            let mat_idx = *mat_map.entry(mat_key.clone()).or_insert_with(|| {
                let id = materials.len();
                materials.push(json!({
                    "name": slugify(mat_basename(&mat_key)),
                    "pbrMetallicRoughness": {
                        "baseColorFactor": material_tint(&mat_key),
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.78
                    },
                    "extras": { "source_material": mat_key }
                }));
                id
            });
            let (p_acc, n_acc, u_acc, i_acc) = (
                bin.push_vec3(&pos, true),
                bin.push_vec3(&norm, false),
                bin.push_vec2(&uv),
                bin.push_u32(&idx),
            );
            let name = if multi_mat {
                format!(
                    "blockout_{}_{}",
                    slugify(&blk.id),
                    slugify(mat_basename(&mat_name))
                )
            } else {
                format!("blockout_{}", slugify(&blk.id))
            };
            let m_idx = meshes.len();
            meshes.push(json!({
                "name": name,
                "primitives": [{
                    "attributes": { "POSITION": p_acc, "NORMAL": n_acc, "TEXCOORD_0": u_acc },
                    "indices": i_acc,
                    "material": mat_idx,
                    "mode": 4
                }]
            }));
            root_children.push(nodes.len());
            nodes.push(json!({
                "name": name,
                "mesh": m_idx,
                "extras": { "block_id": blk.id, "source_material": mat_name }
            }));
            vis_nodes += 1;
            total_verts += pos.len();
            total_tris += idx.len() / 3;
        }

        if include_collision_hulls {
            if col_hulls < 32 {
                let (c_pos, c_norm, c_idx) = build_welded_ucx(&rec, anchor, inv_s);
                if c_pos.len() >= 4 && c_idx.len() >= 12 {
                    let ucx_name = format!("UCX_{}", slugify(&blk.id));
                    let (p_acc, n_acc, i_acc) = (
                        bin.push_vec3(&c_pos, true),
                        bin.push_vec3(&c_norm, false),
                        bin.push_u32(&c_idx),
                    );
                    let m_idx = meshes.len();
                    meshes.push(json!({
                        "name": ucx_name,
                        "primitives": [{
                            "attributes": { "POSITION": p_acc, "NORMAL": n_acc },
                            "indices": i_acc,
                            "mode": 4
                        }]
                    }));
                    root_children.push(nodes.len());
                    nodes.push(json!({
                        "name": ucx_name,
                        "mesh": m_idx,
                        "extras": { "block_id": blk.id, "role": "collision" }
                    }));
                    col_hulls += 1;
                }
            } else {
                omitted_hulls += 1;
            }
        }
    }

    if omitted_hulls > 0 {
        warnings.push(format!(
            "Exported {col_hulls} UCX_* collision hulls; {omitted_hulls} block(s) exceeded Source VPhysics' 32-hull limit and were exported visually only."
        ));
    }

    if vis_nodes == 0 {
        return Err(AssetError::InvalidFormat(
            "blockout export produced zero triangles".to_owned(),
        ));
    }

    let source_ids: Vec<String> = blocks.iter().map(|b| b.id.clone()).collect();
    let meta = json!({
        "schema": BLOCKOUT_METADATA_SCHEMA,
        "anchor_hu": anchor,
        "source_block_ids": source_ids,
        "bounds_min_hu": bmin,
        "bounds_max_hu": bmax,
        "scale_mode": scale_preset.preset_key(),
        "hu_per_meter": hu_per_meter,
        "coordinate_system": "gltf_yup_meters_from_source_zup_hu",
        "include_collision_hulls": include_collision_hulls,
    });
    bin.align4();
    let doc = json!({
        "asset": {
            "version": "2.0",
            "generator": "Mapire Blockout Exporter",
            "extras": { BLOCKOUT_METADATA_SCHEMA: meta }
        },
        "scene": 0,
        "scenes": [{ "name": "OmniBlockout", "nodes": root_children }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": bin.accessors,
        "bufferViews": bin.buffer_views,
        "buffers": [{ "byteLength": bin.bytes.len() }],
    });

    let mut json_raw =
        serde_json::to_vec(&doc).map_err(|e| AssetError::InvalidFormat(e.to_string()))?;
    while !json_raw.len().is_multiple_of(4) {
        json_raw.push(b' ');
    }
    let total_len = 12 + 8 + json_raw.len() + 8 + bin.bytes.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_raw.len() as u32).to_le_bytes());
    glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    glb.extend_from_slice(&json_raw);
    glb.extend_from_slice(&(bin.bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    glb.extend_from_slice(&bin.bytes);

    let out_p = if output_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
    {
        output_path.to_path_buf()
    } else {
        output_path.with_extension("glb")
    };
    if let Some(parent) = out_p.parent() {
        fs::create_dir_all(parent)?;
    }
    atomic_write_bytes(&out_p, &glb)?;
    let sha256 = sha256_hex(&glb);

    let sidecar_path = if write_sidecar {
        let mut sc = meta;
        if let Some(obj) = sc.as_object_mut() {
            obj.insert(
                "glb_file".to_owned(),
                json!(out_p.file_name().and_then(|s| s.to_str()).unwrap_or("")),
            );
            obj.insert("glb_sha256".to_owned(), json!(sha256));
        }
        let sp = out_p.with_extension("blockout.json");
        let sc_bytes =
            serde_json::to_vec_pretty(&sc).map_err(|e| AssetError::InvalidFormat(e.to_string()))?;
        atomic_write_bytes(&sp, &[sc_bytes, b"\n".to_vec()].concat())?;
        Some(sp)
    } else {
        None
    };

    Ok(BlockoutGlbExportResult {
        output_path: out_p,
        sidecar_path,
        sha256,
        byte_size: glb.len(),
        anchor_hu: anchor,
        bounds_min_hu: bmin,
        bounds_max_hu: bmax,
        source_block_ids: source_ids,
        scale_mode: scale_preset.preset_key().to_owned(),
        hu_per_meter,
        visual_node_count: vis_nodes,
        collision_hull_count: col_hulls,
        triangle_count: total_tris,
        vertex_count: total_verts,
        warnings,
    })
}

fn build_welded_ucx(
    rec: &ReconstructedBlock,
    anchor: [f64; 3],
    inv_s: f64,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let (mut verts_src, mut idx) = (Vec::<DVec3>::new(), Vec::<u32>::new());
    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let ring: Vec<u32> = rf
            .vertices
            .iter()
            .map(|pt| {
                let key = [
                    (pt.x * 1e3).round() as i64,
                    (pt.y * 1e3).round() as i64,
                    (pt.z * 1e3).round() as i64,
                ];
                *map.entry(key).or_insert_with(|| {
                    let i = verts_src.len() as u32;
                    verts_src.push(*pt);
                    i
                })
            })
            .collect();
        for k in 1..ring.len() - 1 {
            let (a, b, c) = (ring[0], ring[k], ring[k + 1]);
            if a != b && b != c && c != a {
                idx.extend_from_slice(&[a, b, c]);
            }
        }
    }
    let mut acc = vec![DVec3::ZERO; verts_src.len()];
    for tri in idx.chunks_exact(3) {
        let (v0, v1, v2) = (
            verts_src[tri[0] as usize],
            verts_src[tri[1] as usize],
            verts_src[tri[2] as usize],
        );
        let fn_v = (v1 - v0).cross(v2 - v0);
        for &vi in tri {
            acc[vi as usize] += fn_v;
        }
    }
    let pos = verts_src
        .iter()
        .map(|p| src_to_gltf(*p, anchor, inv_s))
        .collect();
    let norm = acc
        .into_iter()
        .map(|n| {
            let g = DVec3::new(n.x, n.z, -n.y).normalize_or(DVec3::Y);
            [g.x as f32, g.y as f32, g.z as f32]
        })
        .collect();
    (pos, norm, idx)
}

#[derive(Default)]
struct BinBuilder {
    bytes: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn align4(&mut self) {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
    }
    fn push_vec3(&mut self, arr: &[[f32; 3]], minmax: bool) -> usize {
        self.align4();
        let off = self.bytes.len();
        for v in arr {
            for &c in v {
                self.bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bv = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0, "byteOffset": off, "byteLength": self.bytes.len() - off, "target": 34962
        }));
        let mut acc = json!({
            "bufferView": bv, "componentType": 5126, "count": arr.len(), "type": "VEC3"
        });
        if minmax && !arr.is_empty() {
            let (mut mn, mut mx) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for v in arr {
                for c in 0..3 {
                    mn[c] = mn[c].min(v[c]);
                    mx[c] = mx[c].max(v[c]);
                }
            }
            acc["min"] = json!(mn);
            acc["max"] = json!(mx);
        }
        let id = self.accessors.len();
        self.accessors.push(acc);
        id
    }
    fn push_vec2(&mut self, arr: &[[f32; 2]]) -> usize {
        self.align4();
        let off = self.bytes.len();
        for v in arr {
            for &c in v {
                self.bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bv = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0, "byteOffset": off, "byteLength": self.bytes.len() - off, "target": 34962
        }));
        let id = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv, "componentType": 5126, "count": arr.len(), "type": "VEC2"
        }));
        id
    }
    fn push_u32(&mut self, arr: &[u32]) -> usize {
        self.align4();
        let off = self.bytes.len();
        for &v in arr {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0, "byteOffset": off, "byteLength": self.bytes.len() - off, "target": 34963
        }));
        let id = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv, "componentType": 5125, "count": arr.len(), "type": "SCALAR"
        }));
        id
    }
}

#[inline]
fn src_to_gltf(p: DVec3, a: [f64; 3], inv_s: f64) -> [f32; 3] {
    [
        ((p.x - a[0]) * inv_s) as f32,
        ((p.z - a[2]) * inv_s) as f32,
        (-(p.y - a[1]) * inv_s) as f32,
    ]
}
fn mat_basename(raw: &str) -> &str {
    raw.rsplit(['/', '\\']).next().unwrap_or(raw)
}
fn slugify(raw: &str) -> String {
    let (mut s, mut prev) = (String::new(), false);
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch);
            prev = false;
        } else if !prev && !s.is_empty() {
            s.push('_');
            prev = true;
        }
    }
    let out = s.trim_matches('_').to_owned();
    if out.is_empty() {
        "part".to_owned()
    } else {
        out
    }
}
fn material_tint(key: &str) -> [f32; 4] {
    if key.contains("nodraw") {
        [0.85, 0.72, 0.22, 1.0]
    } else if key.contains("metal") || key.contains("steel") {
        [0.50, 0.56, 0.62, 1.0]
    } else if key.contains("brick") {
        [0.68, 0.38, 0.30, 1.0]
    } else {
        [0.62, 0.63, 0.61, 1.0]
    }
}
