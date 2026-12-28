//! Scene extraction helpers populating [`PlaytestBvh`], solid hulls, and water volumes.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::collision_sat::{points_aabb, source_qangle_mat3};
use crate::csg::block_has_displacement;
use crate::disp_qhull::cell_tris;
use crate::disp_water::is_water_material;
use crate::empires_rules::{PhyModelHulls, normalize_model_path};
use crate::model::{Block, Entity, Map};
use crate::playtest_bvh_geom::{BvhTri, SolidHull, WaterVolume};
use crate::walk_through::is_walk_through_brush_entity;

pub(crate) const MASK_INFANTRY: u8 = 1;
pub(crate) const MASK_VEHICLE: u8 = 2;
pub(crate) const MASK_BUILD_CURSOR: u8 = 4;
pub(crate) const MASK_ALL: u8 = MASK_INFANTRY | MASK_VEHICLE | MASK_BUILD_CURSOR;
const MASK_CLIP_ALL: u8 = MASK_INFANTRY | MASK_VEHICLE;

pub(crate) const SOLID_BRUSH_ENTITIES: &[&str] = &[
    "func_detail",
    "func_brush",
    "func_wall",
    "func_door",
    "func_door_rotating",
    "func_movelinear",
    "func_tracktrain",
    "func_breakable",
    "func_physbox",
    "func_plat",
    "func_platrot",
    "func_rotating",
    "func_wall_toggle",
    "emp_eng_map_brush",
];

/// Lets people through, but a block with only some sides like that is as solid as its other sides.
pub(crate) const NON_SOLID_ALONE: &[&str] = &["toolsblocklight", "toolsblocklos"];

pub(crate) const NON_SOLID_TOOLS: &[&str] = &[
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

pub(crate) struct BvhSource {
    pub id: String,
    pub is_door_or_prop: bool,
}

#[derive(Default)]
pub(crate) struct WorldBuilder {
    pub sources: Vec<BvhSource>,
    pub tris: Vec<BvhTri>,
    pub hulls: Vec<SolidHull>,
    pub water: Vec<WaterVolume>,
}

impl WorldBuilder {
    pub(crate) fn from_map(
        map: &Map,
        phy_hulls: &BTreeMap<String, PhyModelHulls>,
        open_door_ids: &BTreeSet<String>,
    ) -> Self {
        let mut b = Self::default();
        for blk in &map.blocks {
            if block_has_displacement(blk) {
                b.push_displacement(blk, &blk.id, false);
            } else {
                b.push_brush(blk, &blk.id, false);
            }
        }
        for ent in &map.entities {
            if open_door_ids.contains(&ent.id) {
                continue;
            }
            let cls = ent.classname.trim().to_ascii_lowercase();
            if ent.is_brush_entity() {
                if cls == "func_water_analog" {
                    for blk in &ent.blocks {
                        b.push_water_volume(blk);
                    }
                    continue;
                }
                if !SOLID_BRUSH_ENTITIES.contains(&cls.as_str())
                    || is_walk_through_brush_entity(ent)
                {
                    continue;
                }
                let is_door = cls == "func_door" || cls == "func_door_rotating";
                for blk in &ent.blocks {
                    if block_has_displacement(blk) {
                        b.push_displacement(blk, &ent.id, is_door);
                    } else {
                        b.push_brush(blk, &ent.id, is_door);
                    }
                }
            } else if cls == "prop_static" {
                b.push_static_prop(ent, phy_hulls);
            }
        }
        b
    }

    fn source(&mut self, id: &str, is_door_or_prop: bool) -> u32 {
        let idx = self.sources.len() as u32;
        self.sources.push(BvhSource {
            id: id.to_owned(),
            is_door_or_prop,
        });
        idx
    }

    fn push_water_volume(&mut self, blk: &Block) {
        let has_top = blk
            .faces
            .iter()
            .any(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9);
        if has_top && let Ok(bounds) = blk.bounds() {
            self.water.push(WaterVolume {
                top_z: bounds.max.z,
                bounds,
            });
        }
    }

    fn push_brush(&mut self, blk: &Block, id: &str, is_door: bool) {
        let Some(mask) = classify_brush_mask(blk) else {
            self.push_water_volume(blk);
            return;
        };
        let Ok(rec) = blk.reconstruct() else { return };
        let src = self.source(id, is_door);
        let mut planes = Vec::with_capacity(rec.faces.len());
        for rf in &rec.faces {
            if rf.vertices.len() < 3 {
                continue;
            }
            planes.push((rf.normal_out, rf.normal_out.dot(rf.vertices[0])));
            for i in 1..(rf.vertices.len() - 1) {
                let (v0, v1, v2) = (rf.vertices[0], rf.vertices[i], rf.vertices[i + 1]);
                self.tris.push(BvhTri {
                    bounds: points_aabb(&[v0, v1, v2]),
                    v0,
                    v1,
                    v2,
                    normal: rf.normal_out,
                    mask,
                    source_idx: src,
                });
            }
        }
        if !planes.is_empty() {
            self.hulls.push(SolidHull {
                bounds: rec.bounds,
                planes,
                mask,
                source_idx: src,
            });
        }
    }

    fn push_displacement(&mut self, blk: &Block, id: &str, is_door: bool) {
        let Ok(rec) = blk.reconstruct() else { return };
        let src = self.source(id, is_door);
        for rf in &rec.faces {
            let Some(disp) = blk.faces[rf.face_index].displacement.as_deref() else {
                continue;
            };
            let Some((pos, _)) = disp.eval_world_positions(&rf.vertices, rf.normal_out) else {
                continue;
            };
            let side = disp.side();
            for r in 0..side.saturating_sub(1) {
                for c in 0..side.saturating_sub(1) {
                    for (i0, i1, i2) in cell_tris(r, c, side) {
                        let (a, b, d) = (pos[i0], pos[i1], pos[i2]);
                        let raw_n = (b - a).cross(d - a);
                        let len = raw_n.length();
                        if !len.is_finite() || len < 1e-6 {
                            continue;
                        }
                        let (v1, v2, n) = if raw_n.dot(rf.normal_out) < 0.0 {
                            (d, b, -(raw_n / len))
                        } else {
                            (b, d, raw_n / len)
                        };
                        self.tris.push(BvhTri {
                            bounds: points_aabb(&[a, v1, v2]),
                            v0: a,
                            v1,
                            v2,
                            normal: n,
                            mask: MASK_ALL,
                            source_idx: src,
                        });
                    }
                }
            }
        }
    }

    fn push_static_prop(&mut self, ent: &Entity, phy_hulls: &BTreeMap<String, PhyModelHulls>) {
        if prop_ci(&ent.properties, "solid").is_some_and(|v| v.trim() == "0") {
            return;
        }
        let (Some(origin), Some(raw_model)) = (ent.origin(), prop_ci(&ent.properties, "model"))
        else {
            return;
        };
        let norm = normalize_model_path(raw_model);
        let Some(phy) = phy_hulls.get(&norm).or_else(|| phy_hulls.get(raw_model)) else {
            return;
        };
        let scale = prop_ci(&ent.properties, "modelscale")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.01)
            .unwrap_or(1.0);
        let angles = prop_ci(&ent.properties, "angles")
            .map(parse_angles_deg)
            .unwrap_or(DVec3::ZERO);
        let rot = source_qangle_mat3(angles);
        let src = self.source(&ent.id, true);
        for hull in &phy.hulls {
            let verts: Vec<DVec3> = hull
                .vertices
                .iter()
                .map(|&v| {
                    let lv = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])) * scale;
                    origin + rot * lv
                })
                .collect();
            if verts.len() < 3 || !verts.iter().all(|v| v.is_finite()) {
                continue;
            }
            let centroid =
                verts.iter().copied().fold(DVec3::ZERO, |a, b| a + b) / (verts.len() as f64);
            let mut planes = Vec::with_capacity(hull.triangles.len());
            for &[a, b, c] in &hull.triangles {
                let (Some(&pa), Some(&pb), Some(&pc)) = (
                    verts.get(a as usize),
                    verts.get(b as usize),
                    verts.get(c as usize),
                ) else {
                    continue;
                };
                let raw_n = (pb - pa).cross(pc - pa);
                let len = raw_n.length();
                if !len.is_finite() || len < 1e-6 {
                    continue;
                }
                let (v1, v2, n) = if raw_n.dot(pa - centroid) < -1e-9 {
                    (pc, pb, -(raw_n / len))
                } else {
                    (pb, pc, raw_n / len)
                };
                planes.push((n, n.dot(pa)));
                self.tris.push(BvhTri {
                    bounds: points_aabb(&[pa, v1, v2]),
                    v0: pa,
                    v1,
                    v2,
                    normal: n,
                    mask: MASK_ALL,
                    source_idx: src,
                });
            }
            if !planes.is_empty() {
                self.hulls.push(SolidHull {
                    bounds: points_aabb(&verts),
                    planes,
                    mask: MASK_ALL,
                    source_idx: src,
                });
            }
        }
    }
}

fn classify_brush_mask(blk: &Block) -> Option<u8> {
    if blk.faces.is_empty() {
        return None;
    }
    let (mut playerclip, mut clip, mut water, mut non_solid) = (false, false, false, false);
    let mut is_shown = false;
    for f in &blk.faces {
        water |= is_water_material(&f.material);
        let norm = f.material.trim().replace('\\', "/").to_ascii_lowercase();
        let base = norm
            .trim_start_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or(norm.as_str());
        if base == "toolsplayerclip" {
            playerclip = true;
        } else if base == "toolsclip" || base == "toolsblockbullets" || base == "toolsinvisible" {
            clip = true;
        } else if NON_SOLID_ALONE.contains(&base) {
            continue;
        } else if NON_SOLID_TOOLS.contains(&base) {
            non_solid = true;
        } else {
            is_shown = true;
        }
    }
    non_solid |= !is_shown;
    if clip {
        Some(MASK_CLIP_ALL)
    } else if playerclip {
        Some(MASK_INFANTRY)
    } else if water || non_solid {
        None
    } else {
        Some(MASK_ALL)
    }
}

pub(crate) fn prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .get(key)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

pub(crate) fn parse_angles_deg(raw: &str) -> DVec3 {
    let mut it = raw.split_whitespace();
    let mut next = || {
        it.next()
            .and_then(|s| s.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .unwrap_or(0.0)
    };
    DVec3::new(next(), next(), next())
}
