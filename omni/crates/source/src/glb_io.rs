//! Pure-Rust glTF 2.0 `.glb` scene loader (`load_glb_scene`) with node-role classification and
//! re-exported Blockout-`.glb` writer (`export_blockout_glb`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{
    ExplicitHullMesh, GlbNodeRole, GlbScalePreset, MprefabVisBlocker, MprefabZone,
    classify_glb_node_name,
};
use serde_json::Value;

use crate::glb_accessors::parse_glb_materials;
pub use crate::glb_blockout::{
    BLOCKOUT_METADATA_SCHEMA, BlockoutGlbExportResult, export_blockout_glb,
};
use crate::glb_parse::{
    GlbMaterialData, parse_glb_container, resolve_glb_buffers, traverse_glb_primitives,
};
use crate::hash_util::sha256_hex;
use crate::vpk::AssetError;

/// Visual mesh primitive bucket merged by material in Source Z-up Hammer Units.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbVisualSubmesh {
    pub material_slug: String,
    pub material_index: usize,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<[u32; 3]>,
}

/// Complete parsed `.glb` scene in Source Z-up HU ready for inspection, preview, or compile.
#[derive(Debug, Clone)]
pub struct ParsedGlbScene {
    pub source_path: Option<PathBuf>,
    pub source_sha256: String,
    pub scale_mode: String,
    pub hu_per_meter: f64,
    pub visual_submeshes: Vec<GlbVisualSubmesh>,
    pub materials: Vec<GlbMaterialData>,
    pub collision_hulls: Vec<ExplicitHullMesh>,
    pub vis_blockers: Vec<MprefabVisBlocker>,
    pub zones: Vec<MprefabZone>,
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub blockout_meta: Option<Value>,
}

impl ParsedGlbScene {
    /// Merge all visual submeshes into `(vertices_hu_f64, triangles)` for collision validation.
    pub fn merged_visual_mesh(&self) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity(self.vertex_count);
        let mut tris = Vec::with_capacity(self.triangle_count);
        for sub in &self.visual_submeshes {
            let base = verts.len() as u32;
            verts.extend(sub.vertices.iter().map(|v| v.map(f64::from)));
            tris.extend(
                sub.indices
                    .iter()
                    .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
            );
        }
        (verts, tris)
    }
}

/// Load a `.glb` file from disk into Source Z-up HU coordinates.
pub fn load_glb_scene(
    path: &Path,
    scale_preset: GlbScalePreset,
) -> Result<ParsedGlbScene, AssetError> {
    let bytes = fs::read(path)?;
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    load_glb_scene_bytes(&bytes, Some(canon), scale_preset)
}

/// Parse a `.glb` byte buffer into Source Z-up HU coordinates and classify nodes.
pub fn load_glb_scene_bytes(
    bytes: &[u8],
    source_path: Option<PathBuf>,
    scale_preset: GlbScalePreset,
) -> Result<ParsedGlbScene, AssetError> {
    let source_sha256 = sha256_hex(bytes);
    let hu_per_meter = scale_preset.hu_per_meter();
    let (gltf, bin_chunk) = parse_glb_container(bytes)?;
    let buffers = resolve_glb_buffers(&gltf, &bin_chunk)?;
    let materials = parse_glb_materials(&gltf, &buffers)?;
    let prims = traverse_glb_primitives(&gltf, &buffers, hu_per_meter, materials.len())?;

    let blockout_meta = gltf
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get(BLOCKOUT_METADATA_SCHEMA))
        .cloned();

    #[derive(Default)]
    struct VisBucket {
        verts: Vec<[f32; 3]>,
        norms: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        tris: Vec<[u32; 3]>,
    }
    type ColGroup = (Vec<[f64; 3]>, Vec<[u32; 3]>);
    let mut vis_buckets: BTreeMap<usize, VisBucket> = BTreeMap::new();
    let mut col_groups: BTreeMap<String, ColGroup> = BTreeMap::new();
    let mut vis_blockers = Vec::new();
    let mut zones = Vec::new();

    for prim in prims {
        let node_role = classify_glb_node_name(&prim.node_name);
        let (role, eff_name) = if node_role != GlbNodeRole::Visual {
            (node_role, prim.node_name.clone())
        } else if !prim.mesh_name.is_empty() {
            let mr = classify_glb_node_name(&prim.mesh_name);
            if mr != GlbNodeRole::Visual {
                (mr, prim.mesh_name.clone())
            } else {
                (GlbNodeRole::Visual, prim.node_name.clone())
            }
        } else {
            (GlbNodeRole::Visual, prim.node_name.clone())
        };

        match role {
            GlbNodeRole::Collision => {
                let entry = col_groups.entry(eff_name).or_default();
                let base = entry.0.len() as u32;
                entry.0.extend(prim.positions_src);
                entry.1.extend(
                    prim.indices
                        .into_iter()
                        .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
                );
            }
            GlbNodeRole::VisBlocker => {
                let (mn, mx) = bounds_of(&prim.positions_src);
                vis_blockers.push(MprefabVisBlocker {
                    name: eff_name,
                    material: "tools/toolsnodraw".to_owned(),
                    min_hu: mn,
                    max_hu: mx,
                });
            }
            GlbNodeRole::Zone(zt) => {
                let (mn, mx) = bounds_of(&prim.positions_src);
                let verts = zone_footprint_hull_xy(&prim.positions_src, mn[2], mx[2]);
                zones.push(MprefabZone {
                    name: eff_name,
                    zone_type: zt,
                    min_hu: mn,
                    max_hu: mx,
                    vertices_hu: verts,
                });
            }
            GlbNodeRole::Visual => {
                let b = vis_buckets.entry(prim.material_index).or_default();
                let base = b.verts.len() as u32;
                b.verts.extend(
                    prim.positions_src
                        .into_iter()
                        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]),
                );
                b.norms.extend(prim.normals_src);
                b.uvs.extend(prim.uvs);
                b.tris.extend(
                    prim.indices
                        .into_iter()
                        .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
                );
            }
        }
    }

    if vis_buckets.is_empty() {
        return Err(AssetError::InvalidFormat(
            "no visible geometry found in .glb scene".to_owned(),
        ));
    }

    let mut visual_submeshes = Vec::with_capacity(vis_buckets.len());
    let mut used_materials = Vec::with_capacity(vis_buckets.len());
    let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut tri_count, mut vert_count) = (0usize, 0usize);
    for (new_idx, (orig_idx, b)) in vis_buckets.into_iter().enumerate() {
        for v in &b.verts {
            for c in 0..3 {
                bmin[c] = bmin[c].min(f64::from(v[c]));
                bmax[c] = bmax[c].max(f64::from(v[c]));
            }
        }
        tri_count += b.tris.len();
        vert_count += b.verts.len();
        let mat = materials[orig_idx].clone();
        visual_submeshes.push(GlbVisualSubmesh {
            material_slug: mat.slug.clone(),
            material_index: new_idx,
            vertices: b.verts,
            normals: b.norms,
            uvs: b.uvs,
            indices: b.tris,
        });
        used_materials.push(mat);
    }

    let collision_hulls = col_groups
        .into_iter()
        .map(|(node_name, (vertices_hu, triangles))| ExplicitHullMesh {
            node_name,
            vertices_hu,
            triangles,
        })
        .collect();

    Ok(ParsedGlbScene {
        source_path,
        source_sha256,
        scale_mode: scale_preset.preset_key().to_owned(),
        hu_per_meter,
        visual_submeshes,
        materials: used_materials,
        collision_hulls,
        vis_blockers,
        zones,
        bounds_min_hu: bmin,
        bounds_max_hu: bmax,
        triangle_count: tri_count,
        vertex_count: vert_count,
        blockout_meta,
    })
}

fn bounds_of(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in pts {
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
    }
    (mn, mx)
}

/// Compute a deterministic 2D XY convex hull (Andrew's monotone chain) emitted at **both** `min_z`
/// and `max_z` (when `max_z > min_z + 1e-4`), falling back to AABB corners when degenerate, so
/// `project_zone_hull` preserves the full vertical Z span and never collapses a `ZONE_*` volume.
fn zone_footprint_hull_xy(pts: &[[f64; 3]], min_z: f64, max_z: f64) -> Vec<[f64; 3]> {
    let emit_ring = |ring: &[[f64; 2]]| -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(ring.len() * 2);
        out.extend(ring.iter().map(|p| [p[0], p[1], min_z]));
        if (max_z - min_z).abs() > 1e-4 {
            out.extend(ring.iter().map(|p| [p[0], p[1], max_z]));
        }
        out
    };
    let mut xy: Vec<[f64; 2]> = pts.iter().map(|p| [p[0], p[1]]).collect();
    xy.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    xy.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
    let aabb_ring = || {
        let (mn, mx) = bounds_of(pts);
        vec![
            [mn[0], mn[1]],
            [mx[0], mn[1]],
            [mx[0], mx[1]],
            [mn[0], mx[1]],
        ]
    };
    if xy.len() < 3 {
        return emit_ring(&aabb_ring());
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &xy {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in xy.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        return emit_ring(&aabb_ring());
    }
    emit_ring(&lower)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_parse::{CHUNK_BIN, CHUNK_JSON, GLB_MAGIC, GLB_VERSION};
    use omni_map::{
        MprefabBoundsHu, MprefabCollisionMeta, MprefabManifest, MprefabPlacementConfig,
        MprefabScaleMeta, build_mprefab_placement,
    };
    use serde_json::json;

    #[test]
    fn glb_imported_zone_preserves_z_span_in_build_mprefab_placement() {
        // Minimal GLB containing a visual cube + a ZONE_COMM_RESTRICT_roof box (Y: 0..2m -> Z: 0..2 HU).
        let pos: [[f32; 3]; 8] = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-1.0, 2.0, -1.0],
            [1.0, 2.0, -1.0],
            [1.0, 2.0, 1.0],
            [-1.0, 2.0, 1.0],
        ];
        let idx: [u32; 36] = [
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7,
            6, 3, 0, 4, 3, 4, 7,
        ];
        let mut bin = Vec::new();
        for v in pos {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let idx_off = bin.len();
        for i in idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "body", "mesh": 0 },
                { "name": "ZONE_COMM_RESTRICT_roof", "mesh": 0 }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "mode": 4 }] }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5125, "count": 36, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": idx_off, "target": 34962 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": bin.len() - idx_off, "target": 34963 }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let mut json_raw = serde_json::to_vec(&doc).unwrap();
        while !json_raw.len().is_multiple_of(4) {
            json_raw.push(b' ');
        }
        let total = 12 + 8 + json_raw.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_raw.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_raw);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);

        let scene = load_glb_scene_bytes(&glb, None, GlbScalePreset::Metric).expect("load glb");
        assert_eq!(scene.zones.len(), 1);
        let manifest = MprefabManifest {
            schema_version: 1,
            asset_id: "zone_test".to_owned(),
            kind: "prefab".to_owned(),
            scale: MprefabScaleMeta::default(),
            bounds_hu: MprefabBoundsHu {
                min: [-40., -40., 0.],
                max: [40., 40., 80.],
                size: [80., 80., 80.],
            },
            ground_origin_hu: [0.; 3],
            model_path: "models/mapire_custom/zone_test/zone_test.mdl".to_owned(),
            surfaceprop: "concrete".to_owned(),
            geometry: Default::default(),
            collision: MprefabCollisionMeta::default(),
            materials: Vec::new(),
            pak_files: Vec::new(),
            vis_blockers: Vec::new(),
            zones: scene.zones,
            preview: None,
            source_sha256: None,
        };
        let placed = build_mprefab_placement(
            &manifest,
            "inst_z",
            &MprefabPlacementConfig {
                origin_hu: [0., 0., 0.],
                yaw_deg: 0.0,
                scale: 1.0,
                emit_vis_blockers: false,
                emit_zones: true,
                bundle_path_hint: String::new(),
            },
            None,
        )
        .expect("place");
        assert_eq!(
            placed.zone_entities.len(),
            1,
            "ZONE_* volume must survive placement"
        );
        let bb = placed.zone_entities[0].blocks[0]
            .bounds()
            .expect("zone bounds");
        let expected_h = 2.0 * GlbScalePreset::Metric.hu_per_meter();
        assert!(
            (bb.max.z - bb.min.z - expected_h).abs() < 0.1,
            "got z span {}",
            bb.max.z - bb.min.z
        );
    }
}
