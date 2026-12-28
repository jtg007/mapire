//! Building blocks of [`crate::pick::ScenePicker`]: triangle owners, entity boxes and ray tests.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{DMat3, DVec3};
use omni_map::{Block, Entity, is_hidden_helper};

use crate::bvh::{BvhTriInput, TriBvh};
use crate::camera::Ray;
use crate::displacement::{block_has_displacement, triangulate_displacement_grid};
use crate::entity_bounds::entity_local_bounds;
use crate::model_mesh::{
    entity_model_lookup_key, is_non_solid_tool_material, parse_source_angles, rotated_bounds_aabb,
    source_angle_matrix,
};
use crate::pick::MAX_RAY_T;

#[derive(Debug, Clone, Copy)]
pub(crate) enum TriOwner {
    BlockFace {
        id_idx: u32,
        face_index: usize,
        normal: DVec3,
    },
    BrushEntity {
        entity_id_idx: u32,
        block_id_idx: u32,
        face_index: usize,
        normal: DVec3,
    },
}

/// Full 3D rotated asymmetric bounding box for point-entity ray picking (pure `f64`),
/// with optional cached local-space [`TriBvh`] for exact mesh picking of StudioMDL props.
#[derive(Debug, Clone)]
pub(crate) struct EntityObb {
    pub entity_id: String,
    pub world_min: DVec3,
    pub world_max: DVec3,
    pub origin: DVec3,
    pub inv_rot: DMat3,
    pub local_min: DVec3,
    pub local_max: DVec3,
    pub mesh_bvh: Option<Arc<TriBvh>>,
}

pub(crate) fn append_block_pick_tris(
    block: &Block,
    owner_id_idx: u32,
    brush_block_id_idx: Option<u32>,
    pick_tool_brushes: bool,
    tri_owners: &mut Vec<TriOwner>,
    tris: &mut Vec<BvhTriInput>,
) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    if !pick_tool_brushes && is_hidden_helper(block) {
        return;
    }
    let has_disp = block_has_displacement(block);
    for face in &rec.faces {
        if face.vertices.len() < 3 {
            continue;
        }
        let src_face = block.faces.get(face.face_index);
        if has_disp && src_face.and_then(|f| f.displacement.as_deref()).is_none() {
            continue;
        }
        if !pick_tool_brushes && src_face.is_some_and(|f| is_non_solid_tool_material(&f.material)) {
            continue;
        }
        if let Some(disp) = src_face.and_then(|f| f.displacement.as_deref())
            && let Some(grid) = triangulate_displacement_grid(disp, &face.vertices, face.normal_out)
        {
            for tri in grid.indices.chunks_exact(3) {
                let v0 = grid.positions[tri[0] as usize];
                let v1 = grid.positions[tri[1] as usize];
                let v2 = grid.positions[tri[2] as usize];
                let tn = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                let normal = if tn.length_squared() > 0.25 {
                    tn
                } else {
                    face.normal_out
                };
                let owner_idx = tri_owners.len() as u32;
                tri_owners.push(if let Some(block_id_idx) = brush_block_id_idx {
                    TriOwner::BrushEntity {
                        entity_id_idx: owner_id_idx,
                        block_id_idx,
                        face_index: face.face_index,
                        normal,
                    }
                } else {
                    TriOwner::BlockFace {
                        id_idx: owner_id_idx,
                        face_index: face.face_index,
                        normal,
                    }
                });
                tris.push(BvhTriInput {
                    v0,
                    v1,
                    v2,
                    payload: owner_idx,
                });
            }
            continue;
        }
        let owner_idx = tri_owners.len() as u32;
        tri_owners.push(if let Some(block_id_idx) = brush_block_id_idx {
            TriOwner::BrushEntity {
                entity_id_idx: owner_id_idx,
                block_id_idx,
                face_index: face.face_index,
                normal: face.normal_out,
            }
        } else {
            TriOwner::BlockFace {
                id_idx: owner_id_idx,
                face_index: face.face_index,
                normal: face.normal_out,
            }
        });
        let v0 = face.vertices[0];
        for k in 1..(face.vertices.len() - 1) {
            tris.push(BvhTriInput {
                v0,
                v1: face.vertices[k],
                v2: face.vertices[k + 1],
                payload: owner_idx,
            });
        }
    }
}

impl EntityObb {
    /// Axis-aligned cube around `origin` with the given half extent.
    pub(crate) fn cube(entity_id: String, origin: DVec3, half: f64) -> Self {
        let half = DVec3::splat(half);
        Self {
            entity_id,
            world_min: origin - half,
            world_max: origin + half,
            origin,
            inv_rot: DMat3::IDENTITY,
            local_min: -half,
            local_max: half,
            mesh_bvh: None,
        }
    }
}

pub(crate) fn build_point_entity_obb(
    entity: &Entity,
    model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
    model_bvhs: &BTreeMap<String, Arc<TriBvh>>,
) -> Option<EntityObb> {
    let origin = entity.origin()?;
    let key = entity_model_lookup_key(entity);
    let (local_min, local_max) = model_bounds
        .get(&key)
        .map(|&(a, b)| {
            (
                DVec3::from_array(a.map(f64::from)),
                DVec3::from_array(b.map(f64::from)),
            )
        })
        .unwrap_or_else(|| entity_local_bounds(&entity.classname));
    let angles = parse_source_angles(&entity.properties);
    let rot = source_angle_matrix(angles[0], angles[1], angles[2]);
    let wbb = rotated_bounds_aabb(origin, local_min, local_max, angles);
    let mesh_bvh = model_bvhs.get(&key).cloned();
    let pad = if mesh_bvh.is_some() {
        DVec3::splat(0.5)
    } else {
        DVec3::ZERO
    };

    Some(EntityObb {
        entity_id: entity.id.clone(),
        world_min: wbb.min - pad,
        world_max: wbb.max + pad,
        origin,
        inv_rot: rot.transpose(),
        local_min,
        local_max,
        mesh_bvh,
    })
}

pub(crate) fn pick_obbs_ray(
    ray: Ray,
    obbs: &[EntityObb],
    max_t: f64,
    cut_z: Option<f64>,
) -> Option<(usize, f64)> {
    let mut best_t = max_t.min(MAX_RAY_T);
    let mut best_idx: Option<usize> = None;

    for (i, obb) in obbs.iter().enumerate() {
        if let Some(cz) = cut_z
            && obb.world_min.z > cz + 1e-3
        {
            continue;
        }
        if ray_aabb_interval(ray.origin, ray.dir, obb.world_min, obb.world_max, best_t).is_none() {
            continue;
        }
        let l_origin = obb.inv_rot * (ray.origin - obb.origin);
        let l_dir = obb.inv_rot * ray.dir;
        let (test_min, test_max) = if obb.mesh_bvh.is_some() {
            let pad = DVec3::splat(0.25);
            (obb.local_min - pad, obb.local_max + pad)
        } else {
            (obb.local_min, obb.local_max)
        };
        let Some((mut t0, mut t1)) = ray_aabb_interval(l_origin, l_dir, test_min, test_max, best_t)
        else {
            continue;
        };

        // Intersect ray slab with world-space `z <= cut_z` halfspace (exact for rotated & negative-Z hulls).
        if let Some(cz) = cut_z {
            let z_cap = cz + 1e-3;
            if ray.dir.z.abs() < 1e-9 {
                if ray.origin.z > z_cap {
                    continue;
                }
            } else {
                let t_plane = (z_cap - ray.origin.z) / ray.dir.z;
                if ray.dir.z > 0.0 {
                    t1 = t1.min(t_plane);
                } else {
                    t0 = t0.max(t_plane);
                }
                if t0 > t1 {
                    continue;
                }
            }
        }

        if let Some(ref bvh) = obb.mesh_bvh {
            // Refine against actual 3D model triangles so clicks through empty OBB air (e.g.
            // beside a pine trunk or upper spire) pass straight through to rocks/props behind.
            let local_ray = Ray {
                origin: l_origin,
                dir: l_dir,
            };
            let min_t = (t0 - 0.25).max(1e-4);
            let max_local_t = (t1 + 0.25).min(best_t);
            if let Some(hit) = bvh.raycast(local_ray, min_t, max_local_t, None)
                && hit.distance < best_t
            {
                best_t = hit.distance;
                best_idx = Some(i);
            }
            continue;
        }

        // Ignore enclosing OBBs when the camera is strictly inside the hull (`t0 <= 1e-6`).
        if t0 > 1e-6 && t0 < best_t {
            best_t = t0;
            best_idx = Some(i);
        }
    }

    best_idx.map(|idx| (idx, best_t))
}

#[inline]
fn ray_aabb_interval(
    origin: DVec3,
    dir: DVec3,
    bmin: DVec3,
    bmax: DVec3,
    t_hi: f64,
) -> Option<(f64, f64)> {
    let mut t_min = 0.0f64;
    let mut t_max = t_hi;

    let o = origin.to_array();
    let d = dir.to_array();
    let mn = bmin.to_array();
    let mx = bmax.to_array();

    for axis in 0..3 {
        if d[axis].abs() < 1e-9 {
            if o[axis] < mn[axis] || o[axis] > mx[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let t1 = (mn[axis] - o[axis]) * inv;
            let t2 = (mx[axis] - o[axis]) * inv;
            t_min = t_min.max(t1.min(t2));
            t_max = t_max.min(t1.max(t2));
            if t_min > t_max {
                return None;
            }
        }
    }

    Some((t_min, t_max))
}
