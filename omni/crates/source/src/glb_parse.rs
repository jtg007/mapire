//! Low-level pure-Rust glTF 2.0 binary (`.glb`) container parser and `glam::DMat4` scene graph
//! resolver (accessors and materials live in `glb_accessors`).

use std::collections::BTreeSet;

use glam::{DMat4, DQuat, DVec3};
use serde_json::Value;

use crate::glb_accessors::{
    decode_data_uri, read_index_accessor, read_vec2_accessor, read_vec3_accessor,
};
use crate::vpk::AssetError;

pub(crate) const GLB_MAGIC: u32 = 0x4654_6C67; // b"glTF"
pub(crate) const GLB_VERSION: u32 = 2;
pub(crate) const CHUNK_JSON: u32 = 0x4E4F_534A; // b"JSON"
pub(crate) const CHUNK_BIN: u32 = 0x004E_4942; // b"BIN\0"

/// Decoded glTF 2.0 PBR metallic-roughness material with embedded `u8` texture planes.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbMaterialData {
    pub index: usize,
    pub name: String,
    pub slug: String,
    pub base_color_factor: [f32; 4],
    pub base_color_rgba: Option<(u32, u32, Vec<u8>)>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metallic_roughness_rgba: Option<(u32, u32, Vec<u8>)>,
    pub normal_rgba: Option<(u32, u32, Vec<u8>)>,
    pub normal_scale: f32,
    pub occlusion_rgba: Option<(u32, u32, Vec<u8>)>,
    pub occlusion_strength: f32,
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl GlbMaterialData {
    pub fn default_material() -> Self {
        Self {
            index: 0,
            name: "default".to_owned(),
            slug: "default".to_owned(),
            base_color_factor: [0.72, 0.72, 0.72, 1.0],
            base_color_rgba: None,
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            metallic_roughness_rgba: None,
            normal_rgba: None,
            normal_scale: 1.0,
            occlusion_rgba: None,
            occlusion_strength: 1.0,
            alpha_mode: "OPAQUE".to_owned(),
            alpha_cutoff: 0.5,
            double_sided: false,
        }
    }
}

pub(crate) struct RawGlbNodePrim {
    pub node_name: String,
    pub mesh_name: String,
    pub material_index: usize,
    pub positions_src: Vec<[f64; 3]>,
    pub normals_src: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<[u32; 3]>,
}

/// Validate a glTF 2.0 `.glb` container and return `(gltf_json, bin_chunk)`.
pub fn parse_glb_container(bytes: &[u8]) -> Result<(Value, Vec<u8>), AssetError> {
    if bytes.len() < 20 {
        return Err(AssetError::InvalidFormat(
            ".glb file is too small (< 20 bytes)".to_owned(),
        ));
    }
    let (magic, version, total_len) = (
        read_u32(bytes, 0),
        read_u32(bytes, 4),
        read_u32(bytes, 8) as usize,
    );
    if magic != GLB_MAGIC {
        return Err(AssetError::InvalidFormat(
            "invalid .glb magic header (expected `glTF`)".to_owned(),
        ));
    }
    if version != GLB_VERSION {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported .glb version {version} (expected 2)"
        )));
    }
    if total_len < 20 || total_len > bytes.len() {
        return Err(AssetError::InvalidFormat(format!(
            "invalid .glb declared length {total_len} (actual {})",
            bytes.len()
        )));
    }
    let (mut off, mut json_val, mut bin_chunk, mut idx) = (12usize, None, Vec::new(), 0usize);
    while off < total_len {
        if off + 8 > total_len {
            return Err(AssetError::InvalidFormat(
                "truncated .glb chunk header".to_owned(),
            ));
        }
        let (clen, ctype) = (read_u32(bytes, off) as usize, read_u32(bytes, off + 4));
        off += 8;
        if clen > total_len - off {
            return Err(AssetError::InvalidFormat(format!(
                ".glb chunk {idx} exceeds container length"
            )));
        }
        let slice = &bytes[off..off + clen];
        off += clen;
        if idx == 0 {
            if ctype != CHUNK_JSON {
                return Err(AssetError::InvalidFormat(
                    "first .glb chunk must be JSON".to_owned(),
                ));
            }
            let text = std::str::from_utf8(slice).map_err(|_| {
                AssetError::InvalidFormat("invalid UTF-8 in .glb JSON chunk".to_owned())
            })?;
            let val: Value = serde_json::from_str(text).map_err(|e| {
                AssetError::InvalidFormat(format!("malformed .glb JSON chunk: {e}"))
            })?;
            if !val.is_object() {
                return Err(AssetError::InvalidFormat(
                    ".glb JSON root must be an object".to_owned(),
                ));
            }
            json_val = Some(val);
        } else if ctype == CHUNK_BIN && bin_chunk.is_empty() {
            bin_chunk = slice.to_vec();
        }
        idx += 1;
    }
    let gltf = json_val
        .ok_or_else(|| AssetError::InvalidFormat("missing JSON chunk in .glb".to_owned()))?;
    if let Some(ver) = gltf
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(Value::as_str)
        && !ver.trim().starts_with("2.")
    {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported glTF asset version `{ver}` (expected 2.x)"
        )));
    }
    Ok((gltf, bin_chunk))
}

pub(crate) fn resolve_glb_buffers(
    gltf: &Value,
    bin_chunk: &[u8],
) -> Result<Vec<Vec<u8>>, AssetError> {
    reject_external_uris(gltf, "buffers")?;
    reject_external_uris(gltf, "images")?;
    let Some(arr) = gltf.get("buffers").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, buf) in arr.iter().enumerate() {
        let declared = buf.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
        let uri = buf.get("uri").and_then(Value::as_str).unwrap_or("").trim();
        let data = if uri.is_empty() {
            if i != 0 {
                return Err(AssetError::InvalidFormat(format!(
                    "glTF buffer[{i}] missing URI and is not BIN chunk"
                )));
            }
            bin_chunk.to_vec()
        } else {
            decode_data_uri(uri)?
        };
        if declared > data.len() {
            return Err(AssetError::InvalidFormat(format!(
                "glTF buffer[{i}] byteLength {declared} > payload {}",
                data.len()
            )));
        }
        out.push(data);
    }
    Ok(out)
}

fn reject_external_uris(gltf: &Value, section: &str) -> Result<(), AssetError> {
    let Some(items) = gltf.get(section).and_then(Value::as_array) else {
        return Ok(());
    };
    for (i, item) in items.iter().enumerate() {
        let uri = item.get("uri").and_then(Value::as_str).unwrap_or("").trim();
        if !uri.is_empty() && !uri.starts_with("data:") {
            return Err(AssetError::InvalidFormat(format!(
                "external URI forbidden in {section}[{i}]: `{uri}`"
            )));
        }
    }
    Ok(())
}

pub(crate) fn traverse_glb_primitives(
    gltf: &Value,
    buffers: &[Vec<u8>],
    hu_per_meter: f64,
    mat_count: usize,
) -> Result<Vec<RawGlbNodePrim>, AssetError> {
    let nodes = gltf
        .get("nodes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meshes = gltf
        .get("meshes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut out = Vec::new();
    let mut stack = BTreeSet::new();
    for root in collect_roots(gltf, nodes) {
        visit_node(
            gltf,
            buffers,
            nodes,
            meshes,
            root,
            DMat4::IDENTITY,
            hu_per_meter,
            mat_count,
            &mut stack,
            &mut out,
        )?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn visit_node(
    gltf: &Value,
    buffers: &[Vec<u8>],
    nodes: &[Value],
    meshes: &[Value],
    node_idx: usize,
    parent: DMat4,
    hu_per_meter: f64,
    mat_count: usize,
    stack: &mut BTreeSet<usize>,
    out: &mut Vec<RawGlbNodePrim>,
) -> Result<(), AssetError> {
    let node = nodes.get(node_idx).ok_or_else(|| {
        AssetError::InvalidFormat(format!("out-of-bounds glTF node index {node_idx}"))
    })?;
    if !stack.insert(node_idx) {
        return Err(AssetError::InvalidFormat(format!(
            "cycle in glTF scene graph at node {node_idx}"
        )));
    }
    let world = parent * node_local_matrix(node)?;
    if let Some(m_idx) = node.get("mesh").and_then(Value::as_u64).map(|v| v as usize) {
        let mesh = meshes.get(m_idx).ok_or_else(|| {
            AssetError::InvalidFormat(format!("node {node_idx} references invalid mesh {m_idx}"))
        })?;
        let node_name = node
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let mesh_name = mesh
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
            for prim in prims {
                if let Some(p) = decode_primitive(
                    gltf,
                    buffers,
                    prim,
                    node_name,
                    mesh_name,
                    world,
                    hu_per_meter,
                    mat_count,
                )? {
                    out.push(p);
                }
            }
        }
    }
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for c in children {
            if let Some(ci) = c.as_u64() {
                visit_node(
                    gltf,
                    buffers,
                    nodes,
                    meshes,
                    ci as usize,
                    world,
                    hu_per_meter,
                    mat_count,
                    stack,
                    out,
                )?;
            }
        }
    }
    stack.remove(&node_idx);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_primitive(
    gltf: &Value,
    buffers: &[Vec<u8>],
    prim: &Value,
    node_name: &str,
    mesh_name: &str,
    world: DMat4,
    hu_per_meter: f64,
    mat_count: usize,
) -> Result<Option<RawGlbNodePrim>, AssetError> {
    let Some(attrs) = prim.get("attributes").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(pos_acc) = attrs
        .get("POSITION")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let pos_raw = read_vec3_accessor(gltf, buffers, pos_acc)?;
    if pos_raw.is_empty() {
        return Ok(None);
    }
    let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
    let raw_idx = prim
        .get("indices")
        .and_then(Value::as_u64)
        .map(|i| read_index_accessor(gltf, buffers, i as usize))
        .transpose()?;
    let mut indices = triangulate(raw_idx.as_deref(), pos_raw.len(), mode);
    if indices.is_empty() {
        return Ok(None);
    }
    if indices
        .iter()
        .any(|t| t.iter().any(|&vi| vi as usize >= pos_raw.len()))
    {
        return Err(AssetError::InvalidFormat(format!(
            "mesh `{node_name}` has out-of-bounds vertex index"
        )));
    }
    if world.determinant() < 0.0 {
        for tri in &mut indices {
            tri.swap(1, 2);
        }
    }
    let mut positions_src = Vec::with_capacity(pos_raw.len());
    for p in &pos_raw {
        let g = world.transform_point3(DVec3::new(p[0], p[1], p[2]));
        if !g.is_finite() {
            return Err(AssetError::InvalidFormat(
                "non-finite vertex position in .glb".to_owned(),
            ));
        }
        positions_src.push([g.x * hu_per_meter, -g.z * hu_per_meter, g.y * hu_per_meter]);
    }
    let normals_src = if let Some(n_acc) = attrs.get("NORMAL").and_then(Value::as_u64) {
        let inv_t = world.inverse().transpose();
        read_vec3_accessor(gltf, buffers, n_acc as usize)?
            .into_iter()
            .map(|n| {
                let ng = inv_t.transform_vector3(DVec3::new(n[0], n[1], n[2]));
                let ns = DVec3::new(ng.x, -ng.z, ng.y).normalize_or(DVec3::Z);
                [ns.x as f32, ns.y as f32, ns.z as f32]
            })
            .collect()
    } else {
        compute_outward_normals(&positions_src, &indices)
    };
    let uvs = if let Some(uv_acc) = attrs.get("TEXCOORD_0").and_then(Value::as_u64) {
        read_vec2_accessor(gltf, buffers, uv_acc as usize)?
    } else {
        vec![[0.0, 0.0]; positions_src.len()]
    };
    let raw_mat = prim.get("material").and_then(Value::as_u64).unwrap_or(0) as usize;
    Ok(Some(RawGlbNodePrim {
        node_name: node_name.to_owned(),
        mesh_name: mesh_name.to_owned(),
        material_index: if raw_mat < mat_count { raw_mat } else { 0 },
        positions_src,
        normals_src,
        uvs,
        indices,
    }))
}

fn compute_outward_normals(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![DVec3::ZERO; verts.len()];
    for &[i0, i1, i2] in tris {
        let (v0, v1, v2) = (
            DVec3::from_array(verts[i0 as usize]),
            DVec3::from_array(verts[i1 as usize]),
            DVec3::from_array(verts[i2 as usize]),
        );
        let fn_v = (v1 - v0).cross(v2 - v0);
        acc[i0 as usize] += fn_v;
        acc[i1 as usize] += fn_v;
        acc[i2 as usize] += fn_v;
    }
    acc.into_iter()
        .map(|n| {
            let u = n.normalize_or(DVec3::Z);
            [u.x as f32, u.y as f32, u.z as f32]
        })
        .collect()
}

fn node_local_matrix(node: &Value) -> Result<DMat4, AssetError> {
    if let Some(m) = node.get("matrix").and_then(Value::as_array) {
        if m.len() != 16 {
            return Err(AssetError::InvalidFormat(
                "glTF node matrix must have 16 floats".to_owned(),
            ));
        }
        let mut cols = [0.0f64; 16];
        for (i, v) in m.iter().enumerate() {
            cols[i] = v.as_f64().unwrap_or(0.0);
        }
        return Ok(DMat4::from_cols_array(&cols));
    }
    let vec3 = |key: &str, d: DVec3| {
        node.get(key)
            .and_then(Value::as_array)
            .map(|a| {
                DVec3::new(
                    a.first().and_then(Value::as_f64).unwrap_or(d.x),
                    a.get(1).and_then(Value::as_f64).unwrap_or(d.y),
                    a.get(2).and_then(Value::as_f64).unwrap_or(d.z),
                )
            })
            .unwrap_or(d)
    };
    let r = node
        .get("rotation")
        .and_then(Value::as_array)
        .map(|a| {
            let q = DQuat::from_xyzw(
                a.first().and_then(Value::as_f64).unwrap_or(0.0),
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                a.get(2).and_then(Value::as_f64).unwrap_or(0.0),
                a.get(3).and_then(Value::as_f64).unwrap_or(1.0),
            );
            let len_sq = q.length_squared();
            if len_sq.is_finite() && len_sq > 1e-12 {
                q.normalize()
            } else {
                DQuat::IDENTITY
            }
        })
        .unwrap_or(DQuat::IDENTITY);
    Ok(DMat4::from_scale_rotation_translation(
        vec3("scale", DVec3::ONE),
        r,
        vec3("translation", DVec3::ZERO),
    ))
}

fn collect_roots(gltf: &Value, nodes: &[Value]) -> Vec<usize> {
    if let Some(scenes) = gltf.get("scenes").and_then(Value::as_array)
        && !scenes.is_empty()
    {
        let si = gltf.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        if let Some(ns) = scenes
            .get(si)
            .and_then(|s| s.get("nodes"))
            .and_then(Value::as_array)
        {
            return ns
                .iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect();
        }
    }
    let mut children = BTreeSet::new();
    for n in nodes {
        if let Some(cs) = n.get("children").and_then(Value::as_array) {
            children.extend(cs.iter().filter_map(Value::as_u64).map(|v| v as usize));
        }
    }
    (0..nodes.len()).filter(|i| !children.contains(i)).collect()
}

fn triangulate(raw: Option<&[u32]>, vert_count: usize, mode: u64) -> Vec<[u32; 3]> {
    let seq: Vec<u32> = raw
        .map(<[u32]>::to_vec)
        .unwrap_or_else(|| (0..vert_count as u32).collect());
    match mode {
        4 => seq.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        5 => (0..seq.len().saturating_sub(2))
            .filter_map(|i| {
                let (a, b, c) = (seq[i], seq[i + 1], seq[i + 2]);
                (a != b && b != c && c != a).then_some(if i % 2 == 0 {
                    [a, b, c]
                } else {
                    [a, c, b]
                })
            })
            .collect(),
        6 if seq.len() >= 3 => (1..seq.len() - 1)
            .map(|i| [seq[0], seq[i], seq[i + 1]])
            .collect(),
        _ => Vec::new(),
    }
}

#[inline]
fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
