//! Auto-foundation plinths and terrain-to-structure collar/alpha stitching (`Paket 5.2`).

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};

use crate::battlefield_area::{TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME};
use crate::csg::block_has_displacement;
use crate::disp_alpha_stitch::stitch_displacement_alphas;
use crate::disp_grid::clean_alpha;
use crate::disp_paint::{read_snap_alphas, write_back_alphas};
use crate::disp_stitch::{
    bounds_of, collect_disp_snaps, overlaps_3d, sample_displacement_height_at,
    stitch_displacement_seams, uf_find, uf_union,
};
use crate::flat_floor::is_starter_floor_block;
use crate::hill_blockers::{HILL_CORE_PREFIX, HILL_HINT_NAME};
use crate::model::{Block, Entity};

const FOUNDATION_PREFIX: &str = "foundation_";
const DEFAULT_MAT: &str = "CONCRETE/CONCRETEWALL001A";
const GRID_HU: f64 = 16.0;
/// Ground up to this height on a floor or step is clutter, more of it is a slope.
const THIN_GROUND_HU: f64 = 32.0;
const SKIP_PREFIXES: &[&str] = &[
    "cave_seal_",
    "disp_sealer_",
    TERRAIN_SEAL_NAME,
    TERRAIN_FILL_PREFIX,
    FOUNDATION_PREFIX,
    HILL_CORE_PREFIX,
    HILL_HINT_NAME,
];
const TOOL_MATS: &str = " TOOLSNODRAW TOOLSSKYBOX TOOLSSKYBOX2D TOOLSTRIGGER TOOLSCLIP \
    TOOLSPLAYERCLIP TOOLSNPCCLIP TOOLSINVISIBLE TOOLSHINT TOOLSSKIP TOOLSAREAPORTAL \
    TOOLSOCCLUDER TOOLSFOG TOOLSBLACK ";
const NON_SOLID_ENTS: &str = "func_occluder func_viscluster func_illusionary func_ladder";
const NON_SOLID_PREFIXES: &[&str] = &[
    "trigger_",
    "func_areaportal",
    "func_dust",
    "func_smoke",
    "func_water",
    "env_",
];

/// Merged world-space AABB footprint for a structural building/bunker cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct StructureFootprint {
    pub id: String,
    pub min: DVec3,
    pub max: DVec3,
    pub floor_z: f64,
}

/// Summary of displacement tiles and vertices updated by [`stitch_terrain_to_structures`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StructureStitchReport {
    pub touched_disp_ids: Vec<String>,
    pub moved_vertices: usize,
    pub alpha_updated_vertices: usize,
}

/// Returns `true` when `block` is an auto-generated foundation plinth (`foundation_*`).
pub fn is_foundation_block(block: &Block) -> bool {
    block
        .name
        .as_deref()
        .is_some_and(|n| n.starts_with(FOUNDATION_PREFIX))
}

/// Collects structural footprints from worldspawn `blocks` and solid brush `entities`, merging
/// touching/adjacent parts (`<= 1 HU`) into deterministic AABB clusters.
pub fn collect_structure_footprints(
    blocks: &[Block],
    entities: &[Entity],
    structure_ids: &[String],
) -> Vec<StructureFootprint> {
    let req: Option<BTreeSet<&str>> =
        (!structure_ids.is_empty()).then(|| structure_ids.iter().map(String::as_str).collect());
    let mut pieces: Vec<(String, DVec3, DVec3)> = Vec::new();
    for b in blocks {
        if req.as_ref().is_none_or(|ids| matches_block_id(b, ids)) {
            push_if_eligible(&mut pieces, b);
        }
    }
    for e in entities.iter().filter(|e| !e.blocks.is_empty()) {
        let ent_ok = req.as_ref().is_none_or(|ids| {
            ids.contains(e.id.as_str()) || e.name.as_deref().is_some_and(|n| ids.contains(n))
        });
        let solid = req.is_some() || is_solid_brush_entity_class(&e.classname);
        for b in &e.blocks {
            if (ent_ok && solid) || req.as_ref().is_some_and(|ids| matches_block_id(b, ids)) {
                push_if_eligible(&mut pieces, b);
            }
        }
    }
    if pieces.is_empty() {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..pieces.len()).collect();
    for i in 0..pieces.len() {
        for j in (i + 1)..pieces.len() {
            if overlaps_3d(pieces[i].1, pieces[i].2, pieces[j].1, pieces[j].2, 1.0) {
                uf_union(&mut parent, i, j);
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..pieces.len() {
        groups.entry(uf_find(&mut parent, i)).or_default().push(i);
    }
    let mut out: Vec<StructureFootprint> = groups
        .into_values()
        .filter_map(|ms| {
            let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
            let mut best_id = pieces[ms[0]].0.as_str();
            for m in ms {
                best_id = best_id.min(pieces[m].0.as_str());
                lo = lo.min(pieces[m].1);
                hi = hi.max(pieces[m].2);
            }
            (lo.is_finite() && hi.is_finite()).then(|| StructureFootprint {
                id: best_id.to_owned(),
                min: lo,
                max: hi,
                floor_z: lo.z,
            })
        })
        .collect();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// Generates 16-HU-snapped foundation plinths (`foundation_<id>`) wherever sampled terrain sits
/// more than `2 HU` below `fp.floor_z`.
pub fn build_structure_foundations(
    blocks: &[Block],
    footprints: &[StructureFootprint],
    material: &str,
    embed_depth_hu: f64,
) -> Vec<Block> {
    let mat = match material.trim() {
        "" => DEFAULT_MAT,
        m => m,
    };
    let embed = finite_or(embed_depth_hu, 32.0).max(32.0);
    let mut out = Vec::new();
    for fp in footprints
        .iter()
        .filter(|f| valid_fp(f) && f.max.x > f.min.x && f.max.y > f.min.y)
    {
        let (x0, y0, x1, y1) = (fp.min.x, fp.min.y, fp.max.x, fp.max.y);
        let Some(low_z) = [0.0, 0.5, 1.0]
            .into_iter()
            .flat_map(|u| [0.0, 0.5, 1.0].into_iter().map(move |v| (u, v)))
            .filter_map(|(u, v)| {
                let (x, y) = (x0 + (x1 - x0) * u, y0 + (y1 - y0) * v);
                sample_displacement_height_at(blocks, x, y, None)
            })
            .filter(|z| z.is_finite())
            .reduce(f64::min)
        else {
            continue;
        };
        if low_z >= fp.floor_z - 2.0 {
            continue;
        }
        let gen_id = format!("{FOUNDATION_PREFIX}{}", fp.id);
        let pmin_xy = DVec2::new(snap_step(x0, GRID_HU, false), snap_step(y0, GRID_HU, false));
        let pmax_xy = DVec2::new(snap_step(x1, GRID_HU, true), snap_step(y1, GRID_HU, true));
        // Never overlap an existing solid slab sitting directly under `fp.floor_z` (for example a
        // hand-built concrete plinth named `foundation_*`): drop the auto-foundation below its
        // underside so two brushes never share a coplanar top face and Z-fight, while ignoring a
        // previous idempotent `gen_id` plinth about to be replaced.
        let mut top = fp.floor_z;
        for other in blocks.iter().filter(|b| {
            !block_has_displacement(b)
                && b.id != gen_id
                && b.name.as_deref() != Some(gen_id.as_str())
        }) {
            let Ok(ob) = other.bounds() else {
                continue;
            };
            let xy_hit = ob.min.x < pmax_xy.x - 1.0
                && ob.max.x > pmin_xy.x + 1.0
                && ob.min.y < pmax_xy.y - 1.0
                && ob.max.y > pmin_xy.y + 1.0;
            if xy_hit && ob.max.z >= top - 1.0 && ob.min.z < top - 1.0 {
                top = top.min(ob.min.z);
            }
        }
        if low_z >= top - 2.0 {
            continue;
        }
        let bot = snap_step(low_z - embed, GRID_HU, false);
        if top - bot < GRID_HU {
            continue;
        }
        let pmin = DVec3::new(pmin_xy.x, pmin_xy.y, bot);
        let pmax = DVec3::new(pmax_xy.x, pmax_xy.y, top);
        if let Ok(mut b) = Block::from_aabb(&gen_id, pmin, pmax, mat) {
            b.name = Some(gen_id);
            out.push(b);
        }
    }
    out
}

/// Stitches upward-facing displacement terrain into structure footprints with a quintic height
/// collar (`collar_width_hu` in `16..=1024`), optional apron alpha blending, CoW safety on
/// untouched tiles, and post-pass inter-tile height + alpha seam stitching.
pub fn stitch_terrain_to_structures(
    blocks: &mut [Block],
    footprints: &[StructureFootprint],
    collar_width_hu: f64,
    blend_alpha_to: Option<f32>,
) -> StructureStitchReport {
    let fps: Vec<&StructureFootprint> = footprints.iter().filter(|fp| valid_fp(fp)).collect();
    if fps.is_empty() {
        return StructureStitchReport::default();
    }
    let collar = finite_or(collar_width_hu, 128.0).clamp(16.0, 1024.0);
    let goal_a = blend_alpha_to.filter(|a| a.is_finite()).map(clean_alpha);
    let (mut qmin, mut qmax) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    fps.iter().for_each(|fp| {
        qmin = qmin.min(fp.min.truncate());
        qmax = qmax.max(fp.max.truncate());
    });
    let pad = collar + 4.0;
    let snaps = collect_disp_snaps(blocks, None, Some((qmin, qmax, pad)));
    let (mut touched, mut moved_v, mut alpha_v) = (BTreeSet::new(), 0usize, 0usize);
    for snap in &snaps {
        if snap.face_normal.z < 0.5 {
            continue;
        }
        let Some((pmin, pmax)) = bounds_of(&snap.positions) else {
            continue;
        };
        let (omin, omax) = (snap.base_min.min(pmin), snap.base_max.max(pmax));
        let local: Vec<&StructureFootprint> = fps
            .iter()
            .copied()
            .filter(|fp| {
                omax.x + pad >= fp.min.x
                    && omin.x - pad <= fp.max.x
                    && omax.y + pad >= fp.min.y
                    && omin.y - pad <= fp.max.y
            })
            .collect();
        if local.is_empty() {
            continue;
        }
        let mut next_pos = snap.positions.clone();
        let cur_a = goal_a.map(|_| read_snap_alphas(blocks, snap));
        let mut next_a = cur_a.clone();
        for (i, &p) in snap.positions.iter().enumerate() {
            let p2 = p.truncate();
            let Some((d, fp)) = local
                .iter()
                .copied()
                .map(|fp| {
                    (
                        signed_box_dist_2d(p2, fp.min.truncate(), fp.max.truncate()),
                        fp,
                    )
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
            else {
                continue;
            };
            if d > collar {
                continue;
            }
            let t = if d <= 0.0 {
                0.0
            } else {
                quintic((d / collar).clamp(0.0, 1.0))
            };
            let z = if d <= 0.0 {
                p.z.min(fp.floor_z)
            } else {
                let contact = if p.z >= fp.floor_z {
                    p.z.clamp(fp.min.z, (fp.max.z - GRID_HU).max(fp.floor_z))
                } else {
                    fp.floor_z
                };
                contact + (p.z - contact) * t
            };
            next_pos[i] = DVec3::new(p.x, p.y, z);
            if let (Some(ga), Some(ca), Some(na)) = (goal_a, cur_a.as_deref(), next_a.as_mut()) {
                na[i] = clean_alpha(ca[i] + (ga - ca[i]) * (1.0 - t) as f32);
            }
        }
        let m = snap.write_back_changed(blocks, &next_pos);
        let a = next_a
            .as_deref()
            .map_or(0, |vals| write_back_alphas(blocks, snap, vals));
        if m > 0 || a > 0 {
            moved_v += m;
            alpha_v += a;
            touched.insert(blocks[snap.block_idx].id.clone());
        }
    }
    let touched_disp_ids: Vec<String> = touched.into_iter().collect();
    if !touched_disp_ids.is_empty() {
        moved_v += stitch_displacement_seams(blocks, &touched_disp_ids);
        alpha_v += stitch_displacement_alphas(blocks, &touched_disp_ids);
    }
    StructureStitchReport {
        touched_disp_ids,
        moved_vertices: moved_v,
        alpha_updated_vertices: alpha_v,
    }
}

/// Prevents terrain-shaping ops (such as road-bench shoulders) from pushing displacement vertices
/// above `fp.floor_z` across an existing structure footprint or its immediate entry/stair apron
/// (`apron_hu`), smoothly tapering over `blend_hu` and re-stitching tile seams.
///
/// `before` holds the same blocks as they were before that op. A slope or hill that was there
/// already keeps its former height, only a thin layer of ground on floors and steps goes away.
/// Whatever lies completely below the ground is left alone.
pub fn clear_terrain_around_structures(
    blocks: &mut [Block],
    before: &[Block],
    footprints: &[StructureFootprint],
    apron_hu: f64,
    blend_hu: f64,
) -> Vec<String> {
    let fps: Vec<&StructureFootprint> = footprints
        .iter()
        .filter(|fp| valid_fp(fp) && !is_buried(before, fp))
        .collect();
    if fps.is_empty() {
        return Vec::new();
    }
    let apron = finite_or(apron_hu, 128.0).clamp(0.0, 512.0);
    let blend = finite_or(blend_hu, 160.0).clamp(16.0, 1024.0);
    let reach = apron + blend;
    let (mut qmin, mut qmax) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for fp in &fps {
        qmin = qmin.min(fp.min.truncate());
        qmax = qmax.max(fp.max.truncate());
    }
    let query = Some((qmin, qmax, reach + 4.0));
    let snaps = collect_disp_snaps(blocks, None, query);
    let former: BTreeMap<(usize, usize), Vec<DVec3>> = collect_disp_snaps(before, None, query)
        .into_iter()
        .map(|snap| ((snap.block_idx, snap.face_idx), snap.positions))
        .collect();
    let mut touched = BTreeSet::new();
    for snap in &snaps {
        if snap.face_normal.z < 0.5 {
            continue;
        }
        let Some(former) = former.get(&(snap.block_idx, snap.face_idx)) else {
            continue;
        };
        let mut next_pos = snap.positions.clone();
        for (i, (&p, former)) in snap.positions.iter().zip(former).enumerate() {
            let p2 = p.truncate();
            let Some((d, fp)) = fps
                .iter()
                .copied()
                .map(|fp| {
                    (
                        signed_box_dist_2d(p2, fp.min.truncate(), fp.max.truncate()),
                        fp,
                    )
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
            else {
                continue;
            };
            if d > reach || p.z <= fp.floor_z {
                continue;
            }
            let z = if d <= apron {
                fp.floor_z
            } else {
                let t = quintic(((d - apron) / blend).clamp(0.0, 1.0));
                fp.floor_z + (p.z - fp.floor_z) * t
            };
            let slope = quintic(((former.z - fp.floor_z - THIN_GROUND_HU) / 64.0).clamp(0.0, 1.0));
            next_pos[i].z = z + (former.z.min(p.z) - z).max(0.0) * slope;
        }
        if snap.write_back_changed(blocks, &next_pos) > 0 {
            touched.insert(blocks[snap.block_idx].id.clone());
        }
    }
    let touched_ids: Vec<String> = touched.into_iter().collect();
    if !touched_ids.is_empty() {
        let _ = stitch_displacement_seams(blocks, &touched_ids);
    }
    touched_ids
}

/// Whether more than a thin layer of ground lies above the whole roof of `fp`.
fn is_buried(blocks: &[Block], fp: &StructureFootprint) -> bool {
    [0.0, 0.5, 1.0]
        .into_iter()
        .flat_map(|u| [0.0, 0.5, 1.0].map(|v| DVec2::new(u, v)))
        .all(|at| {
            let p = fp.min.truncate() + (fp.max - fp.min).truncate() * at;
            sample_displacement_height_at(blocks, p.x, p.y, None)
                .is_some_and(|z| z > fp.max.z + 2.0 * THIN_GROUND_HU)
        })
}

fn push_if_eligible(out: &mut Vec<(String, DVec3, DVec3)>, block: &Block) {
    let skip_p = |s: &str| SKIP_PREFIXES.iter().any(|p| s.starts_with(p));
    if block_has_displacement(block)
        || is_starter_floor_block(block)
        || skip_p(&block.id)
        || block.name.as_deref().is_some_and(skip_p)
        || block.faces.is_empty()
        || block
            .faces
            .iter()
            .any(|f| f.material.to_ascii_uppercase().contains("TOOLSSKYBOX"))
        || block.faces.iter().all(|f| is_tool_mat(&f.material))
    {
        return;
    }
    if let Ok(b) = block.bounds()
        && b.min.is_finite()
        && b.max.is_finite()
    {
        out.push((block.id.clone(), b.min, b.max));
    }
}

fn matches_block_id(b: &Block, ids: &BTreeSet<&str>) -> bool {
    ids.contains(b.id.as_str()) || b.name.as_deref().is_some_and(|n| ids.contains(n))
}

fn is_tool_mat(mat: &str) -> bool {
    let u = mat.trim().to_ascii_uppercase();
    u.strip_prefix("TOOLS/")
        .or_else(|| u.strip_prefix("TOOLS\\"))
        .is_some_and(|t| TOOL_MATS.split_whitespace().any(|k| k == t))
}

fn is_solid_brush_entity_class(classname: &str) -> bool {
    let c = classname.trim().to_ascii_lowercase();
    !c.is_empty()
        && !NON_SOLID_PREFIXES.iter().any(|p| c.starts_with(p))
        && !NON_SOLID_ENTS.split_whitespace().any(|k| k == c)
}

#[inline]
fn valid_fp(fp: &StructureFootprint) -> bool {
    fp.min.is_finite() && fp.max.is_finite() && fp.floor_z.is_finite() && fp.min.cmple(fp.max).all()
}

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn signed_box_dist_2d(p: DVec2, min: DVec2, max: DVec2) -> f64 {
    let q = (p - (min + max) * 0.5).abs() - (max - min) * 0.5;
    q.max(DVec2::ZERO).length() + q.x.max(q.y).min(0.0)
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn snap_step(v: f64, step: f64, ceil: bool) -> f64 {
    if ceil {
        (v / step).ceil() * step
    } else {
        (v / step).floor() * step
    }
}
