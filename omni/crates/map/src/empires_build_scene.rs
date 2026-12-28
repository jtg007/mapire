//! Internal pre-indexed scene representation for fast Empires 2.39 build-grid (`0x4600402B`),
//! heatmap, roof-exploit, and clearance-gauge queries.

use glam::{DVec2, DVec3};

use crate::csg::block_has_displacement;
use crate::disp_stitch::collect_disp_snaps;
use crate::disp_water::is_water_material;
use crate::empires_build_geom::{
    SAT_EPS, aabb_overlaps, brush_hits_aabb, convex_planes_hit_aabb, get_prop_ci, index_building,
    index_static_prop, obb_hits_aabb, point_in_convex_xy, ray_vs_convex_brush, ray_vs_disp,
    ray_vs_prop, sample_patch_barycentric,
};
use crate::empires_rules::CheckContext;
use crate::geometry::{Aabb, ReconstructedBlock};
use crate::model::{Block, Map};
use crate::playtest_bvh_build::NON_SOLID_ALONE;
use crate::walk_through::is_walk_through_brush_entity;

const IGNORED_BRUSH_ENTITIES: &[&str] = &[
    "emp_mine_restrict",
    "emp_eng_restrict",
    "emp_infantry_restrict",
    "emp_cap_point",
    "emp_vehicle_repair_brush",
    "emp_vehicle_spawn_brush",
    "emp_env_embers",
    "func_occluder",
    "func_viscluster",
    "func_illusionary",
];
const SOLID_BRUSH_ENTITIES: &[&str] = &[
    "func_detail",
    "func_brush",
    "func_wall",
    "func_door",
    "func_movelinear",
    "func_tracktrain",
];
const NON_SOLID_TOOLS: &[&str] = &[
    "toolsplayerclip",
    "toolstrigger",
    "toolshint",
    "toolsskip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsinvisible",
    "toolsfog",
    "toolsblocklight",
    "toolsblocklos",
    "toolsskybox",
    "toolsskybox2d",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum BrushRole {
    Solid,
    ClipBlocker,
    Water,
    Ignored,
}

pub(crate) struct IndexedBrush {
    pub block_id: String,
    pub bounds: Aabb,
    pub planes: Vec<(DVec3, f64)>,
    pub is_aabb: bool,
    pub top_faces: Vec<TopPolyFace>,
    pub flat_top_non_tool: Option<(f64, Aabb)>,
}

pub(crate) struct TopPolyFace {
    pub normal: DVec3,
    pub dist: f64,
    pub min_xy: DVec2,
    pub max_xy: DVec2,
    pub verts_xy: Vec<DVec2>,
}

pub(crate) struct IndexedDisp {
    pub min_xy: DVec2,
    pub max_xy: DVec2,
    pub min_z: f64,
    pub side: usize,
    pub positions: Vec<DVec3>,
    pub face_normal: DVec3,
}

pub(crate) struct IndexedProp {
    pub entity_id: String,
    pub bounds: Aabb,
    pub center: DVec3,
    pub axes: [DVec3; 3],
    pub half_extents: DVec3,
    pub phy_hulls: Vec<IndexedPhyHull>,
}

impl IndexedProp {
    pub(crate) fn hits(&self, query: Aabb) -> bool {
        if !aabb_overlaps(self.bounds, query) {
            return false;
        }
        let (bc, bh) = (query.center(), query.size() * 0.5);
        if self.phy_hulls.is_empty() {
            obb_hits_aabb(self.center, self.axes, self.half_extents, bc, bh)
        } else {
            self.phy_hulls.iter().any(|h| {
                aabb_overlaps(h.bounds, query) && convex_planes_hit_aabb(&h.outward_planes, bc, bh)
            })
        }
    }
}

pub(crate) struct IndexedPhyHull {
    pub bounds: Aabb,
    pub outward_planes: Vec<(DVec3, f64)>,
}

pub(crate) struct BuildScene {
    pub solid_brushes: Vec<IndexedBrush>,
    pub clip_blockers: Vec<IndexedBrush>,
    pub comm_restricts: Vec<IndexedBrush>,
    pub disp_patches: Vec<IndexedDisp>,
    pub water_aabbs: Vec<Aabb>,
    pub solid_props: Vec<IndexedProp>,
    pub buildings: Vec<IndexedProp>,
    pub resource_nodes: Vec<DVec2>,
    pub existing_refineries: Vec<DVec2>,
}

impl BuildScene {
    pub(crate) fn from_map(map: &Map, ctx: &CheckContext) -> Self {
        let mut scene = Self {
            solid_brushes: Vec::new(),
            clip_blockers: Vec::new(),
            comm_restricts: Vec::new(),
            disp_patches: Vec::new(),
            water_aabbs: Vec::new(),
            solid_props: Vec::new(),
            buildings: Vec::new(),
            resource_nodes: Vec::new(),
            existing_refineries: Vec::new(),
        };
        for blk in &map.blocks {
            scene.push_block(blk);
        }
        for snap in collect_disp_snaps(&map.blocks, None, None) {
            let (mut min_xy, mut max_xy, mut min_z) = (
                DVec2::splat(f64::INFINITY),
                DVec2::splat(f64::NEG_INFINITY),
                f64::INFINITY,
            );
            for &p in &snap.positions {
                min_xy = min_xy.min(p.truncate());
                max_xy = max_xy.max(p.truncate());
                min_z = min_z.min(p.z);
            }
            if min_xy.is_finite() && max_xy.is_finite() {
                scene.disp_patches.push(IndexedDisp {
                    min_xy,
                    max_xy,
                    min_z,
                    side: snap.side,
                    positions: snap.positions,
                    face_normal: snap.face_normal,
                });
            }
        }
        for ent in &map.entities {
            let cls = ent.classname.trim().to_ascii_lowercase();
            if ent.is_brush_entity() {
                if cls == "emp_comm_restrict" {
                    for blk in &ent.blocks {
                        if let Some(ib) = index_brush(blk, true) {
                            scene.comm_restricts.push(ib);
                        }
                    }
                } else if !is_ignored_brush_entity(&cls)
                    && SOLID_BRUSH_ENTITIES.contains(&cls.as_str())
                    && !is_walk_through_brush_entity(ent)
                {
                    for blk in &ent.blocks {
                        scene.push_block(blk);
                    }
                }
            } else if cls == "prop_static" {
                if let Some(prop) = index_static_prop(ent, ctx) {
                    scene.solid_props.push(prop);
                }
            } else if cls == "emp_resource_point" {
                if get_prop_ci(&ent.properties, "Enabled").is_none_or(|v| v.trim() != "0")
                    && let Some(o) = ent.origin()
                {
                    scene.resource_nodes.push(o.truncate());
                }
            } else if let Some(building) = index_building(ent, &cls) {
                if cls.ends_with("_refinery")
                    && let Some(o) = ent.origin()
                {
                    scene.existing_refineries.push(o.truncate());
                }
                scene.buildings.push(building);
            }
        }
        scene
    }

    fn push_block(&mut self, blk: &Block) {
        if block_has_displacement(blk) {
            return;
        }
        match classify_brush_faces(blk) {
            BrushRole::Solid => {
                if let Some(ib) = index_brush(blk, false) {
                    self.solid_brushes.push(ib);
                }
            }
            BrushRole::ClipBlocker => {
                if let Some(ib) = index_brush(blk, true) {
                    self.clip_blockers.push(ib);
                }
            }
            BrushRole::Water => {
                if let Some(aabb) = water_top_aabb(blk) {
                    self.water_aabbs.push(aabb);
                }
            }
            BrushRole::Ignored => {}
        }
    }

    pub(crate) fn sample_surface(
        &self,
        x: f64,
        y: f64,
        max_z: Option<f64>,
    ) -> Option<(f64, DVec3, Option<usize>)> {
        self.sample_surface_excluding(x, y, max_z, None)
    }

    pub(crate) fn sample_surface_excluding(
        &self,
        x: f64,
        y: f64,
        max_z: Option<f64>,
        skip_brush_idx: Option<usize>,
    ) -> Option<(f64, DVec3, Option<usize>)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let (pt, z_cap) = (DVec2::new(x, y), max_z.unwrap_or(f64::INFINITY));
        let mut best: Option<(f64, DVec3, Option<usize>)> = None;
        for (bi, brush) in self.solid_brushes.iter().enumerate() {
            if skip_brush_idx == Some(bi)
                || x < brush.bounds.min.x - SAT_EPS
                || x > brush.bounds.max.x + SAT_EPS
                || y < brush.bounds.min.y - SAT_EPS
                || y > brush.bounds.max.y + SAT_EPS
            {
                continue;
            }
            for tf in &brush.top_faces {
                if x < tf.min_xy.x - SAT_EPS
                    || x > tf.max_xy.x + SAT_EPS
                    || y < tf.min_xy.y - SAT_EPS
                    || y > tf.max_xy.y + SAT_EPS
                    || !point_in_convex_xy(pt, &tf.verts_xy)
                {
                    continue;
                }
                let z = (tf.dist - tf.normal.x * x - tf.normal.y * y) / tf.normal.z;
                if z.is_finite() && z <= z_cap && best.is_none_or(|(bz, _, _)| z > bz) {
                    best = Some((z, tf.normal, Some(bi)));
                }
            }
        }
        for patch in &self.disp_patches {
            if x < patch.min_xy.x - 1e-4
                || x > patch.max_xy.x + 1e-4
                || y < patch.min_xy.y - 1e-4
                || y > patch.max_xy.y + 1e-4
            {
                continue;
            }
            if let Some((z, n)) = sample_patch_barycentric(patch, pt, z_cap)
                && best.is_none_or(|(bz, _, _)| z > bz)
            {
                best = Some((z, n, None));
            }
        }
        best
    }

    /// The highest displacement ground inside an upright square around `at`.
    pub(crate) fn highest_disp_z(&self, at: DVec2, radius: f64) -> f64 {
        const EDGE_STEPS: usize = 24;
        let (lo, hi) = (at - DVec2::splat(radius), at + DVec2::splat(radius));
        let mut top = f64::NEG_INFINITY;
        for patch in &self.disp_patches {
            if patch.max_xy.x < lo.x
                || patch.min_xy.x > hi.x
                || patch.max_xy.y < lo.y
                || patch.min_xy.y > hi.y
            {
                continue;
            }
            for p in &patch.positions {
                if p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y {
                    top = top.max(p.z);
                }
            }
            // Between two points the ground is straight, so only the outline is left to look at.
            for i in 0..=EDGE_STEPS {
                let t = -radius + 2.0 * radius * i as f64 / EDGE_STEPS as f64;
                for off in [
                    DVec2::new(t, -radius),
                    DVec2::new(t, radius),
                    DVec2::new(-radius, t),
                    DVec2::new(radius, t),
                ] {
                    let p = at + off;
                    if p.x >= patch.min_xy.x
                        && p.x <= patch.max_xy.x
                        && p.y >= patch.min_xy.y
                        && p.y <= patch.max_xy.y
                        && let Some((z, _)) = sample_patch_barycentric(patch, p, f64::INFINITY)
                    {
                        top = top.max(z);
                    }
                }
            }
        }
        top
    }

    pub(crate) fn water_surface_at(&self, x: f64, y: f64) -> Option<f64> {
        self.water_aabbs
            .iter()
            .filter(|a| x >= a.min.x && x <= a.max.x && y >= a.min.y && y <= a.max.y)
            .map(|a| a.max.z)
            .reduce(f64::max)
    }

    pub(crate) fn playable_bounds_xy(&self) -> Option<(DVec2, DVec2)> {
        let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
        for b in self
            .solid_brushes
            .iter()
            .filter(|b| !b.top_faces.is_empty())
        {
            lo = lo.min(b.bounds.min.truncate());
            hi = hi.max(b.bounds.max.truncate());
        }
        for p in &self.disp_patches {
            lo = lo.min(p.min_xy);
            hi = hi.max(p.max_xy);
        }
        (lo.is_finite() && hi.is_finite() && hi.x > lo.x && hi.y > lo.y).then_some((lo, hi))
    }

    pub(crate) fn base_floor_z(&self) -> f64 {
        let mut min_z = f64::INFINITY;
        for b in &self.solid_brushes {
            if let Some((top_z, _)) = b.flat_top_non_tool {
                min_z = min_z.min(top_z);
            }
        }
        for p in &self.disp_patches {
            min_z = min_z.min(p.min_z);
        }
        if min_z.is_finite() { min_z } else { 0.0 }
    }

    pub(crate) fn comm_restrict_covers_point(&self, x: f64, y: f64, z_lo: f64, z_hi: f64) -> bool {
        let q = Aabb {
            min: DVec3::new(x - 1.0, y - 1.0, z_lo),
            max: DVec3::new(x + 1.0, y + 1.0, z_hi),
        };
        self.comm_restricts.iter().any(|b| brush_hits_aabb(b, q))
    }

    pub(crate) fn any_brush_hits(
        brushes: &[IndexedBrush],
        query: Aabb,
        skip_idx: Option<usize>,
    ) -> bool {
        brushes
            .iter()
            .enumerate()
            .any(|(idx, b)| skip_idx != Some(idx) && brush_hits_aabb(b, query))
    }

    pub(crate) fn any_prop_hits(&self, query: Aabb) -> bool {
        self.solid_props.iter().any(|prop| prop.hits(query))
    }

    pub(crate) fn any_building_hits(&self, query: Aabb) -> bool {
        self.buildings.iter().any(|building| building.hits(query))
    }

    pub(crate) fn building_at(&self, p: DVec2) -> bool {
        self.buildings.iter().any(|b| {
            p.x >= b.bounds.min.x
                && p.x <= b.bounds.max.x
                && p.y >= b.bounds.min.y
                && p.y <= b.bounds.max.y
        })
    }

    /// The props that alone keep a building out, or `None` if walls or buildings do so too.
    pub(crate) fn movable_blockers(&self, query: Aabb) -> Option<Vec<String>> {
        if self.any_building_hits(query) || Self::any_brush_hits(&self.solid_brushes, query, None) {
            return None;
        }
        let ids: Vec<String> = self
            .solid_props
            .iter()
            .filter(|prop| prop.hits(query))
            .map(|prop| prop.entity_id.clone())
            .collect();
        (!ids.is_empty()).then_some(ids)
    }

    pub(crate) fn ray_cast_distance(&self, origin: DVec3, dir: DVec3, max_dist: f64) -> f64 {
        let mut best = max_dist;
        for b in self.solid_brushes.iter().chain(self.clip_blockers.iter()) {
            if let Some(t) = ray_vs_convex_brush(origin, dir, b, best) {
                best = best.min(t);
            }
        }
        for p in &self.disp_patches {
            if let Some(t) = ray_vs_disp(origin, dir, p, best) {
                best = best.min(t);
            }
        }
        for prop in &self.solid_props {
            if let Some(t) = ray_vs_prop(origin, dir, prop, best) {
                best = best.min(t);
            }
        }
        best
    }
}

fn is_ignored_brush_entity(cls: &str) -> bool {
    cls.starts_with("trigger_")
        || cls.starts_with("func_areaportal")
        || cls.starts_with("func_nav_")
        || IGNORED_BRUSH_ENTITIES.contains(&cls)
}

fn mat_base(material: &str) -> String {
    let norm = material.trim().replace('\\', "/").to_ascii_lowercase();
    let trimmed = norm.trim_start_matches('/');
    trimmed.rsplit('/').next().unwrap_or(trimmed).to_owned()
}

fn is_tool_material(material: &str) -> bool {
    material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
        .starts_with("tools/")
}

fn classify_brush_faces(blk: &Block) -> BrushRole {
    if blk.faces.is_empty() {
        return BrushRole::Ignored;
    }
    let (mut has_clip, mut has_water, mut has_non_solid_tool) = (false, false, false);
    let mut is_shown = false;
    for f in &blk.faces {
        has_water |= is_water_material(&f.material);
        let base = mat_base(&f.material);
        if base == "toolsclip" || base == "toolsblockbullets" {
            has_clip = true;
        } else if NON_SOLID_ALONE.contains(&base.as_str()) {
            continue;
        } else if NON_SOLID_TOOLS.contains(&base.as_str()) {
            has_non_solid_tool = true;
        } else {
            is_shown = true;
        }
    }
    has_non_solid_tool |= !is_shown;
    if has_clip {
        BrushRole::ClipBlocker
    } else if has_water {
        BrushRole::Water
    } else if has_non_solid_tool {
        BrushRole::Ignored
    } else {
        BrushRole::Solid
    }
}

fn water_top_aabb(blk: &Block) -> Option<Aabb> {
    blk.faces
        .iter()
        .any(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9)
        .then(|| blk.bounds().ok())
        .flatten()
}

fn index_brush(blk: &Block, volume_only: bool) -> Option<IndexedBrush> {
    let rec: ReconstructedBlock = blk.reconstruct().ok()?;
    let is_aabb = rec.faces.len() == 6
        && rec
            .faces
            .iter()
            .all(|f| f.normal_out.abs().max_element() > 1.0 - 1e-5);
    let planes: Vec<(DVec3, f64)> = rec
        .faces
        .iter()
        .filter_map(|f| Some((f.normal_out, f.normal_out.dot(*f.vertices.first()?))))
        .collect();
    let (mut top_faces, mut flat_top_non_tool) = (Vec::new(), None);
    if !volume_only {
        for rf in &rec.faces {
            let mat = &blk.faces[rf.face_index].material;
            if rf.normal_out.z <= 0.1
                || rf.vertices.len() < 3
                || is_tool_material(mat)
                || is_water_material(mat)
            {
                continue;
            }
            let (mut min_xy, mut max_xy) =
                (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
            let verts_xy: Vec<DVec2> = rf
                .vertices
                .iter()
                .map(|v| {
                    let xy = v.truncate();
                    min_xy = min_xy.min(xy);
                    max_xy = max_xy.max(xy);
                    xy
                })
                .collect();
            let dist = rf.normal_out.dot(rf.vertices[0]);
            if rf.normal_out.z >= 0.99 {
                let top_z = rf.vertices[0].z;
                let aabb = Aabb {
                    min: DVec3::new(min_xy.x, min_xy.y, rec.bounds.min.z),
                    max: DVec3::new(max_xy.x, max_xy.y, top_z),
                };
                if flat_top_non_tool.is_none_or(|(cz, _)| top_z > cz) {
                    flat_top_non_tool = Some((top_z, aabb));
                }
            }
            top_faces.push(TopPolyFace {
                normal: rf.normal_out,
                dist,
                min_xy,
                max_xy,
                verts_xy,
            });
        }
    }
    Some(IndexedBrush {
        block_id: blk.id.clone(),
        bounds: rec.bounds,
        planes,
        is_aabb,
        top_faces,
        flat_top_non_tool,
    })
}
