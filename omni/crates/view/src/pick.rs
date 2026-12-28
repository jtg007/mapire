//! Watertight 3D scene picking combining triangle BVH (blocks, displacements & brush entities)
//! and full 3D rotated asymmetric OBB picking (point entities), using deduplicated owner ID tables.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Map, is_hidden_limit, is_overlay_or_decal};

use crate::bvh::{BvhTriInput, TriBvh};
use crate::camera::Ray;
use crate::decals::{image_origin, project_visible};
use crate::pick_build::{
    EntityObb, TriOwner, append_block_pick_tris, build_point_entity_obb, pick_obbs_ray,
};

/// How far a ray may pass behind an image and still select it (images lie flush on surfaces).
const IMAGE_PICK_SLACK_HU: f64 = 1.0;

pub(crate) const MAX_RAY_T: f64 = 240_000.0;

/// Result of ray-picking against the active `omni_map::Map`.
#[derive(Debug, Clone, PartialEq)]
pub enum PickHit {
    BlockFace {
        block_id: String,
        face_index: usize,
        distance: f64,
        point: DVec3,
        normal: DVec3,
    },
    Entity {
        entity_id: String,
        distance: f64,
        point: DVec3,
    },
}

impl PickHit {
    #[inline]
    pub const fn distance(&self) -> f64 {
        match self {
            Self::BlockFace { distance, .. } | Self::Entity { distance, .. } => *distance,
        }
    }

    #[inline]
    pub const fn point(&self) -> DVec3 {
        match self {
            Self::BlockFace { point, .. } | Self::Entity { point, .. } => *point,
        }
    }

    #[inline]
    pub const fn normal(&self) -> Option<DVec3> {
        match self {
            Self::BlockFace { normal, .. } => Some(*normal),
            Self::Entity { .. } => None,
        }
    }

    #[inline]
    pub fn id(&self) -> &str {
        match self {
            Self::BlockFace { block_id, .. } => block_id,
            Self::Entity { entity_id, .. } => entity_id,
        }
    }
}

/// Detailed pick result carrying brush-entity sub-block and face metadata alongside [`PickHit`].
#[derive(Debug, Clone, PartialEq)]
pub struct DetailedPickHit {
    pub hit: PickHit,
    pub brush_block_id: Option<String>,
    pub brush_face_index: Option<usize>,
    pub surface_normal: Option<DVec3>,
}

/// Spatial picking index for a `Map` honoring `hidden_ids`, skipping invisible tool faces
/// (`TOOLS/TOOLSSKYBOX`, `TOOLS/TOOLSNODRAW`, `TOOLS/TOOLSINVISIBLE`, `TOOLS/TOOLSBLOCKLIGHT`).
#[derive(Debug, Clone, Default)]
pub struct ScenePicker {
    bvh: TriBvh,
    owner_ids: Vec<String>,
    tri_owners: Vec<TriOwner>,
    entity_obbs: Vec<EntityObb>,
    image_bvh: TriBvh,
    image_ids: Vec<String>,
}

impl ScenePicker {
    /// Builds a deterministic BVH + OBB picking index for all visible blocks and entities in `map`.
    pub fn build(map: &Map, hidden_ids: &BTreeSet<String>) -> Self {
        Self::build_with_model_bounds(map, hidden_ids, &BTreeMap::new())
    }

    /// Like [`ScenePicker::build`], using tight local StudioMDL bounds (`model_bounds` keyed by
    /// [`entity_model_lookup_key`]) for `prop_static`/`prop_dynamic` OBB picking.
    pub fn build_with_model_bounds(
        map: &Map,
        hidden_ids: &BTreeSet<String>,
        model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
    ) -> Self {
        Self::build_with_options(map, hidden_ids, model_bounds, false)
    }

    /// Like [`ScenePicker::build_with_model_bounds`], optionally making `TOOLS/TOOLSSKYBOX` and
    /// `TOOLS/TOOLSNODRAW` brushes directly pickable in 3D when `pick_tool_brushes` is `true`.
    pub fn build_with_options(
        map: &Map,
        hidden_ids: &BTreeSet<String>,
        model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
        pick_tool_brushes: bool,
    ) -> Self {
        Self::build_with_model_meshes(
            map,
            hidden_ids,
            model_bounds,
            &BTreeMap::new(),
            pick_tool_brushes,
        )
    }

    /// Like [`ScenePicker::build_with_options`], refining `prop_static` / studio point-entity hits
    /// against cached local-space model [`TriBvh`]s (`model_bvhs`, keyed like `model_bounds`) so
    /// clicks through empty bounding-box air (e.g. beside a tree trunk) pass cleanly to objects behind.
    pub fn build_with_model_meshes(
        map: &Map,
        hidden_ids: &BTreeSet<String>,
        model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
        model_bvhs: &BTreeMap<String, Arc<TriBvh>>,
        pick_tool_brushes: bool,
    ) -> Self {
        let mut tris = Vec::new();
        let mut owner_ids = Vec::new();
        let mut tri_owners = Vec::new();
        let mut entity_obbs = Vec::new();

        for block in &map.blocks {
            if hidden_ids.contains(&block.id) {
                continue;
            }
            let id_idx = owner_ids.len() as u32;
            owner_ids.push(block.id.clone());
            append_block_pick_tris(
                block,
                id_idx,
                None,
                pick_tool_brushes,
                &mut tri_owners,
                &mut tris,
            );
        }

        for entity in &map.entities {
            if hidden_ids.contains(&entity.id)
                || is_hidden_limit(entity)
                || (!pick_tool_brushes && entity.classname.eq_ignore_ascii_case("func_viscluster"))
            {
                continue;
            }
            if entity.is_brush_entity() {
                let entity_id_idx = owner_ids.len() as u32;
                owner_ids.push(entity.id.clone());
                for block in &entity.blocks {
                    if hidden_ids.contains(&block.id) {
                        continue;
                    }
                    let block_id_idx = owner_ids.len() as u32;
                    owner_ids.push(block.id.clone());
                    append_block_pick_tris(
                        block,
                        entity_id_idx,
                        Some(block_id_idx),
                        pick_tool_brushes,
                        &mut tri_owners,
                        &mut tris,
                    );
                }
            } else if is_overlay_or_decal(entity) {
                // Flat images never block a click; see `with_surface_images`.
            } else if let Some(obb) = build_point_entity_obb(entity, model_bounds, model_bvhs) {
                entity_obbs.push(obb);
            }
        }

        let bvh = TriBvh::build(&tris);
        Self {
            bvh,
            owner_ids,
            tri_owners,
            entity_obbs,
            image_bvh: TriBvh::default(),
            image_ids: Vec::new(),
        }
    }

    /// Makes `info_overlay` and `infodecal` images clickable on the surface they cover.
    ///
    /// Only object selection uses this: painting, texturing and measuring keep hitting the
    /// surface below. `decal_sizes` is keyed like [`crate::TextureCache::decal_sizes`].
    pub fn with_surface_images(
        mut self,
        map: &Map,
        hidden_ids: &BTreeSet<String>,
        decal_sizes: &BTreeMap<String, [f64; 2]>,
    ) -> Self {
        let mut tris = Vec::new();
        for image in project_visible(map, hidden_ids, decal_sizes, &BTreeMap::new()) {
            let payload = self.image_ids.len() as u32;
            self.image_ids
                .push(map.entities[image.entity_index].id.clone());
            for polygon in &image.polygons {
                for k in 1..polygon.len() - 1 {
                    tris.push(BvhTriInput {
                        v0: polygon[0].position,
                        v1: polygon[k].position,
                        v2: polygon[k + 1].position,
                        payload,
                    });
                }
            }
        }
        // Images without a surface are drawn as a small marker that must stay clickable.
        for entity in &map.entities {
            if is_overlay_or_decal(entity)
                && !hidden_ids.contains(&entity.id)
                && !self.image_ids.contains(&entity.id)
                && let Some(origin) = image_origin(entity)
            {
                self.entity_obbs.push(EntityObb::cube(
                    entity.id.clone(),
                    origin,
                    crate::decals::LOST_MARKER_HU,
                ));
            }
        }
        self.image_bvh = TriBvh::build(&tris);
        self
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.bvh.triangle_count()
    }

    #[inline]
    pub fn entity_obb_count(&self) -> usize {
        self.entity_obbs.len()
    }

    pub fn pick(&self, ray: Ray) -> Option<PickHit> {
        self.pick_with_cut_z(ray, None)
    }

    /// Picks the closest visible solid block face or entity below optional horizontal slice `cut_z`.
    pub fn pick_with_cut_z(&self, ray: Ray, cut_z: Option<f64>) -> Option<PickHit> {
        self.pick_detailed_with_cut_z(ray, cut_z).map(|d| d.hit)
    }

    /// Picks the closest visible solid block face or entity respecting optional GPU Z-cutaway.
    pub fn pick_with_cutaway(&self, ray: Ray, z_cutaway_max: Option<f64>) -> Option<PickHit> {
        self.pick_with_cut_z(ray, z_cutaway_max.filter(|z| z.is_finite()))
    }

    /// Picks the closest visible solid block face or entity with sub-block & surface details.
    pub fn pick_detailed(&self, ray: Ray) -> Option<DetailedPickHit> {
        self.pick_detailed_with_cut_z(ray, None)
    }

    /// Detailed pick respecting optional GPU Z-cutaway plane.
    pub fn pick_detailed_with_cutaway(
        &self,
        ray: Ray,
        z_cutaway_max: Option<f64>,
    ) -> Option<DetailedPickHit> {
        self.pick_detailed_with_cut_z(ray, z_cutaway_max.filter(|z| z.is_finite()))
    }

    /// Raycasts ONLY against point entities / StudioMDL models strictly closer than `max_dist`,
    /// used by the editor's screen-space thin-prop pick halo (lampposts, flagpoles, floodlights).
    pub fn pick_point_entity_with_cutaway(
        &self,
        ray: Ray,
        max_dist: f64,
        z_cutaway_max: Option<f64>,
    ) -> Option<PickHit> {
        let dlen = ray.dir.length();
        if !dlen.is_finite() || dlen <= 1e-9 || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let unit_ray = Ray {
            origin: ray.origin,
            dir: ray.dir / dlen,
        };
        let cut_z = z_cutaway_max.filter(|z| z.is_finite());
        let (obb_idx, obb_t) = pick_obbs_ray(unit_ray, &self.entity_obbs, max_dist, cut_z)?;
        let obb = &self.entity_obbs[obb_idx];
        Some(PickHit::Entity {
            entity_id: obb.entity_id.clone(),
            distance: obb_t,
            point: unit_ray.at(obb_t),
        })
    }

    /// Picks the closest visible solid block face or entity below optional horizontal slice
    /// `cut_z`, preserving brush-entity child block ID, face index, and outward surface normal.
    pub fn pick_detailed_with_cut_z(
        &self,
        ray: Ray,
        cut_z: Option<f64>,
    ) -> Option<DetailedPickHit> {
        let dlen = ray.dir.length();
        if !dlen.is_finite() || dlen <= 1e-9 {
            return None;
        }
        let unit_ray = Ray {
            origin: ray.origin,
            dir: ray.dir / dlen,
        };

        let mut best: Option<DetailedPickHit> = None;
        if let Some(hit) = self.bvh.raycast(unit_ray, 0.0, MAX_RAY_T, cut_z)
            && let Some(&owner) = self.tri_owners.get(hit.payload as usize)
        {
            best = Some(match owner {
                TriOwner::BlockFace {
                    id_idx,
                    face_index,
                    normal,
                } => DetailedPickHit {
                    hit: PickHit::BlockFace {
                        block_id: self.owner_ids[id_idx as usize].clone(),
                        face_index,
                        distance: hit.distance,
                        point: hit.point,
                        normal,
                    },
                    brush_block_id: None,
                    brush_face_index: Some(face_index),
                    surface_normal: Some(normal),
                },
                TriOwner::BrushEntity {
                    entity_id_idx,
                    block_id_idx,
                    face_index,
                    normal,
                } => DetailedPickHit {
                    hit: PickHit::Entity {
                        entity_id: self.owner_ids[entity_id_idx as usize].clone(),
                        distance: hit.distance,
                        point: hit.point,
                    },
                    brush_block_id: Some(self.owner_ids[block_id_idx as usize].clone()),
                    brush_face_index: Some(face_index),
                    surface_normal: Some(normal),
                },
            });
        }

        let max_t = best.as_ref().map_or(MAX_RAY_T, |d| d.hit.distance());
        if let Some((obb_idx, obb_t)) = pick_obbs_ray(unit_ray, &self.entity_obbs, max_t, cut_z) {
            let obb = &self.entity_obbs[obb_idx];
            best = Some(DetailedPickHit {
                hit: PickHit::Entity {
                    entity_id: obb.entity_id.clone(),
                    distance: obb_t,
                    point: unit_ray.at(obb_t),
                },
                brush_block_id: None,
                brush_face_index: None,
                surface_normal: None,
            });
        }

        let reach = best
            .as_ref()
            .map_or(MAX_RAY_T, |d| d.hit.distance() + IMAGE_PICK_SLACK_HU);
        if !self.image_ids.is_empty()
            && let Some(hit) = self.image_bvh.raycast(unit_ray, 0.0, reach, cut_z)
        {
            best = Some(DetailedPickHit {
                hit: PickHit::Entity {
                    entity_id: self.image_ids[hit.payload as usize].clone(),
                    distance: hit.distance,
                    point: hit.point,
                },
                brush_block_id: None,
                brush_face_index: None,
                surface_normal: None,
            });
        }
        best
    }

    /// Raycasts against solid visible brush & displacement surfaces, returning `(point, normal)`.
    pub fn pick_solid_surface(&self, ray: Ray) -> Option<(DVec3, DVec3)> {
        self.pick_solid_surface_with_cutaway(ray, None)
    }

    /// Raycasts against solid visible brush & displacement surfaces below optional Z-cutaway
    /// `z_cutaway_max`, returning `(point, normal)`. Non-finite values disable slicing.
    pub fn pick_solid_surface_with_cutaway(
        &self,
        ray: Ray,
        z_cutaway_max: Option<f64>,
    ) -> Option<(DVec3, DVec3)> {
        let dlen = ray.dir.length();
        if !dlen.is_finite() || dlen <= 1e-9 {
            return None;
        }
        let unit_ray = Ray {
            origin: ray.origin,
            dir: ray.dir / dlen,
        };
        let cut_z = z_cutaway_max.filter(|z| z.is_finite());
        let hit = self.bvh.raycast(unit_ray, 0.0, MAX_RAY_T, cut_z)?;
        match self.tri_owners.get(hit.payload as usize)? {
            TriOwner::BlockFace { normal, .. } | TriOwner::BrushEntity { normal, .. } => {
                Some((hit.point, *normal))
            }
        }
    }

    /// Samples the highest upward-facing visible solid surface below `(x, y, from_z)`.
    pub fn sample_ground_below_point(&self, x: f64, y: f64, from_z: f64) -> Option<(f64, DVec3)> {
        let unit_ray = Ray {
            origin: DVec3::new(x, y, from_z),
            dir: -DVec3::Z,
        };
        let mut min_t = 0.0;
        for _ in 0..32 {
            let hit = self.bvh.raycast(unit_ray, min_t, MAX_RAY_T, None)?;
            match self.tri_owners.get(hit.payload as usize)? {
                TriOwner::BlockFace { normal, .. } | TriOwner::BrushEntity { normal, .. }
                    if normal.z > 0.25 =>
                {
                    return Some((hit.point.z, *normal));
                }
                _ => {
                    min_t = hit.distance + 1e-4;
                }
            }
        }
        None
    }
}

/// Samples the highest visible solid ground surface below `(x, y, from_z)`, ignoring any IDs in
/// `hidden_ids` or `exclude_ids`. Returns `(surface_z, outward_normal)`.
pub fn sample_ground_below(
    map: &Map,
    hidden_ids: &BTreeSet<String>,
    exclude_ids: &BTreeSet<String>,
    x: f64,
    y: f64,
    from_z: f64,
) -> Option<(f64, DVec3)> {
    let mut skip = hidden_ids.clone();
    skip.extend(exclude_ids.iter().cloned());
    let picker = ScenePicker::build(map, &skip);
    picker.sample_ground_below_point(x, y, from_z + 2.0)
}
