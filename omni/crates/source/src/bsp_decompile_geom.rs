//! Brush solid reconstruction, face spatial index, tool-material recovery & `func_detail` grouping.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Face, Plane};

use crate::bsp_decompile_disp::texinfo_to_uv_axes;
use crate::bsp_decompile_lumps::{CONTENTS_LADDER, ParsedBspLumps};
use crate::bsp_decompile_pak::BspMaterialResolver;
pub(crate) use crate::bsp_decompile_tools::is_worldspawn_detail_brush;
use crate::bsp_decompile_tools::{
    canonical_tool_name, infer_tool_from_contents, is_nodraw_material, surf_flag_tool_fallback,
};

const PLANE_CLIP_RADIUS: f64 = 65_536.0;
const INVISIBLE: &str = "TOOLS/TOOLSINVISIBLE";
const PLANE_EPS: f64 = 1e-3;

pub(crate) struct ReconstructedFaceInfo {
    pub normal_out: DVec3,
    pub dist_world: f64,
    pub texinfo: i16,
    pub bmin: DVec3,
    pub bmax: DVec3,
}

pub(crate) struct ReconstructedBrush {
    pub contents: u32,
    pub faces: Vec<ReconstructedFaceInfo>,
    pub bmin: DVec3,
    pub bmax: DVec3,
}

struct IndexedFace {
    bsp_face_idx: usize,
    normal_out: DVec3,
    dist: f64,
    centroid: DVec3,
    texinfo: i16,
    smoothing_groups: u32,
}

pub(crate) struct FaceSpatialIndex {
    buckets: BTreeMap<(i32, i32, i32, i32), Vec<IndexedFace>>,
}

impl FaceSpatialIndex {
    pub(crate) fn build(lumps: &ParsedBspLumps) -> Self {
        let mut buckets: BTreeMap<(i32, i32, i32, i32), Vec<IndexedFace>> = BTreeMap::new();
        for (idx, face) in lumps.faces.iter().enumerate() {
            if face.dispinfo >= 0 {
                continue;
            }
            let Some(pts) = lumps.face_loop_vertices(face) else {
                continue;
            };
            let Some(plane) = lumps.planes.get(usize::from(face.planenum)) else {
                continue;
            };
            let n = plane.normal.normalize_or_zero();
            if n.length_squared() < 0.5 || pts.iter().any(|p| !p.is_finite()) {
                continue;
            }
            let dist = n.dot(pts[0]);
            let centroid = pts.iter().copied().fold(DVec3::ZERO, |a, b| a + b) / (pts.len() as f64);
            buckets
                .entry(bucket_key(n, dist))
                .or_default()
                .push(IndexedFace {
                    bsp_face_idx: idx,
                    normal_out: n,
                    dist,
                    centroid,
                    texinfo: face.texinfo,
                    smoothing_groups: face.smoothing_groups,
                });
        }
        Self { buckets }
    }

    fn match_face(&self, rec: &ReconstructedFaceInfo, offset: DVec3) -> Vec<&IndexedFace> {
        let local_dist = rec.dist_world - rec.normal_out.dot(offset);
        let lmin = rec.bmin - offset - DVec3::splat(2.0);
        let lmax = rec.bmax - offset + DVec3::splat(2.0);
        let (kx, ky, kz, kd) = bucket_key(rec.normal_out, local_dist);
        let mut hits = Vec::new();
        for dd in -1..=1 {
            if let Some(list) = self.buckets.get(&(kx, ky, kz, kd + dd)) {
                for cand in list {
                    if cand.normal_out.dot(rec.normal_out) >= 0.999
                        && (cand.dist - local_dist).abs() <= 0.75
                        && cand.centroid.x >= lmin.x
                        && cand.centroid.x <= lmax.x
                        && cand.centroid.y >= lmin.y
                        && cand.centroid.y <= lmax.y
                        && cand.centroid.z >= lmin.z
                        && cand.centroid.z <= lmax.z
                    {
                        hits.push(cand);
                    }
                }
            }
        }
        hits
    }
}

pub(crate) fn reconstruct_brush(
    lumps: &ParsedBspLumps,
    brush_idx: usize,
    origin_offset: DVec3,
) -> Option<ReconstructedBrush> {
    let brush = lumps.brushes.get(brush_idx)?;
    if brush.num_sides < 4 || brush.first_side < 0 {
        return None;
    }
    let start = brush.first_side as usize;
    let sides = lumps
        .brushsides
        .get(start..start.checked_add(brush.num_sides as usize)?)?;
    let mut planes: Vec<(DVec3, f64, i16)> = Vec::with_capacity(sides.len());
    for side in sides {
        if side.bevel != 0 {
            continue;
        }
        let Some(p) = lumps.planes.get(usize::from(side.planenum)) else {
            continue;
        };
        let n_out = p.normal.normalize_or_zero();
        if !p.normal.is_finite() || !p.dist.is_finite() || n_out.length_squared() < 0.5 {
            continue;
        }
        let d_world = p.dist + n_out.dot(origin_offset);
        if planes
            .iter()
            .any(|&(pn, pd, _)| pn.dot(n_out) > 0.999_995 && (pd - d_world).abs() < 0.01)
        {
            continue;
        }
        planes.push((n_out, d_world, side.texinfo));
    }
    if planes.len() < 4 {
        return None;
    }
    let mut faces = Vec::with_capacity(planes.len());
    let (mut bmin_all, mut bmax_all) =
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for (i, &(n_out, d_world, texinfo)) in planes.iter().enumerate() {
        let (u, v) = tangent_basis(n_out);
        let p0 = n_out * d_world;
        let mut poly = vec![
            p0 - u * PLANE_CLIP_RADIUS - v * PLANE_CLIP_RADIUS,
            p0 - u * PLANE_CLIP_RADIUS + v * PLANE_CLIP_RADIUS,
            p0 + u * PLANE_CLIP_RADIUS + v * PLANE_CLIP_RADIUS,
            p0 + u * PLANE_CLIP_RADIUS - v * PLANE_CLIP_RADIUS,
        ];
        for (j, &(on, od, _)) in planes.iter().enumerate() {
            if i != j {
                poly = clip_halfspace(&poly, on, od);
                if poly.is_empty() {
                    break;
                }
            }
        }
        if poly.len() < 3 || newell_normal(&poly).length() < 1e-3 {
            continue;
        }
        let (mut fmin, mut fmax) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for &pt in &poly {
            fmin = fmin.min(pt);
            fmax = fmax.max(pt);
        }
        bmin_all = bmin_all.min(fmin);
        bmax_all = bmax_all.max(fmax);
        faces.push(ReconstructedFaceInfo {
            normal_out: n_out,
            dist_world: d_world,
            texinfo,
            bmin: fmin,
            bmax: fmax,
        });
    }
    (faces.len() >= 4 && bmin_all.is_finite() && bmax_all.is_finite()).then_some(
        ReconstructedBrush {
            contents: brush.contents,
            faces,
            bmin: bmin_all,
            bmax: bmax_all,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_block_from_brush(
    block_id: String,
    rec: &ReconstructedBrush,
    owner_classname: &str,
    origin_offset: DVec3,
    lumps: &ParsedBspLumps,
    mat_resolver: &mut BspMaterialResolver,
    face_index: &FaceSpatialIndex,
    next_side_id: &mut u64,
    face_to_side_id: &mut BTreeMap<usize, u64>,
    restore_tools: bool,
) -> (Block, bool) {
    let inferred = infer_tool_from_contents(rec.contents, owner_classname);
    let mut raw_mats = Vec::with_capacity(rec.faces.len());
    let mut eff_ti = Vec::with_capacity(rec.faces.len());
    let mut smooths = Vec::with_capacity(rec.faces.len());
    let mut matched = Vec::with_capacity(rec.faces.len());
    for rf in &rec.faces {
        let hits = if inferred.is_some() {
            Vec::new()
        } else {
            face_index.match_face(rf, origin_offset)
        };
        smooths.push(
            hits.iter()
                .find_map(|h| (h.smoothing_groups != 0).then_some(h.smoothing_groups))
                .unwrap_or(0),
        );
        let mut ti_idx = rf.texinfo;
        let mut mat = mat_resolver.resolve(lumps.texinfo_material(ti_idx));
        if ti_idx < 0 {
            for h in &hits {
                let cand = mat_resolver.resolve(lumps.texinfo_material(h.texinfo));
                if !is_nodraw_material(&cand) {
                    ti_idx = h.texinfo;
                    mat = cand;
                    break;
                }
            }
        } else if is_nodraw_material(&mat)
            && let Some(ti) = lumps.texinfo.get(ti_idx as usize)
            && let Some(fb) = surf_flag_tool_fallback(ti.flags, owner_classname)
        {
            mat = fb.to_owned();
        }
        if let Some(canon) = canonical_tool_name(&mat) {
            mat = canon.to_owned();
        }
        if (rec.contents & CONTENTS_LADDER) != 0 && mat.eq_ignore_ascii_case(INVISIBLE) {
            mat = format!("{INVISIBLE}LADDER");
        }
        raw_mats.push(mat);
        eff_ti.push(ti_idx);
        matched.push(hits);
    }
    let restored =
        restore_tools && inferred.is_some() && raw_mats.iter().all(|m| is_nodraw_material(m));
    let final_mats = if restored {
        vec![inferred.unwrap_or("TOOLS/TOOLSNODRAW").to_owned(); raw_mats.len()]
    } else {
        raw_mats
    };
    let mut faces = Vec::with_capacity(rec.faces.len());
    for (i, rf) in rec.faces.iter().enumerate() {
        let ti = usize::try_from(eff_ti[i])
            .ok()
            .and_then(|idx| lumps.texinfo.get(idx));
        let (u_axis, v_axis, lm_scale) = texinfo_to_uv_axes(ti, rf.normal_out, origin_offset);
        let side_id = *next_side_id;
        *next_side_id += 1;
        for h in &matched[i] {
            face_to_side_id.entry(h.bsp_face_idx).or_insert(side_id);
        }
        let plane = Plane::from_normal_distance(rf.normal_out, rf.dist_world).unwrap_or(Plane {
            normal: rf.normal_out,
            distance: rf.dist_world,
        });
        faces.push(Face {
            plane,
            material: final_mats[i].clone(),
            u_axis,
            v_axis,
            rotation: 0.0,
            lightmap_scale: lm_scale,
            smoothing_groups: smooths[i],
            displacement: None,
            vmf_side_id: Some(side_id),
        });
    }
    (
        Block {
            id: block_id,
            name: None,
            faces,
            visgroup_ids: Vec::new(),
            vmf_solid_id: None,
            editor_meta: None,
        },
        restored,
    )
}

pub(crate) fn group_touching_brushes(recs: &[ReconstructedBrush], tol: f64) -> Vec<Vec<usize>> {
    let n = recs.len();
    if n <= 1 {
        return (0..n).map(|i| vec![i]).collect();
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |p: &mut [usize], mut x: usize| {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for i in 0..n {
        for j in (i + 1)..n {
            if aabb_overlap(recs[i].bmin, recs[i].bmax, recs[j].bmin, recs[j].bmax, tol) {
                let (ra, rb) = (find(&mut parent, i), find(&mut parent, j));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        groups.entry(find(&mut parent, i)).or_default().push(i);
    }
    groups.into_values().collect()
}

fn clip_halfspace(poly: &[DVec3], n_out: DVec3, dist: f64) -> Vec<DVec3> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let ds: Vec<f64> = poly.iter().map(|&p| n_out.dot(p) - dist).collect();
    for i in 0..poly.len() {
        let j = (i + 1) % poly.len();
        let (ci, ni) = (ds[i] <= PLANE_EPS, ds[j] <= PLANE_EPS);
        if ci {
            out.push(poly[i]);
        }
        if ci != ni && (ds[i] - ds[j]).abs() > 1e-12 {
            out.push(poly[i] + (ds[i] / (ds[i] - ds[j])) * (poly[j] - poly[i]));
        }
    }
    let mut clean: Vec<DVec3> = Vec::with_capacity(out.len());
    for pt in out {
        if clean.last().is_none_or(|&prev| (pt - prev).length() > 1e-4) {
            clean.push(pt);
        }
    }
    if clean.len() >= 2 && (clean[0] - *clean.last().unwrap()).length() <= 1e-4 {
        clean.pop();
    }
    if clean.len() >= 3 { clean } else { Vec::new() }
}

fn tangent_basis(n: DVec3) -> (DVec3, DVec3) {
    let ref_v = if n.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
    let u = ref_v.cross(n).normalize_or_zero();
    (u, n.cross(u).normalize_or_zero())
}

pub(crate) fn newell_normal(pts: &[DVec3]) -> DVec3 {
    (0..pts.len()).fold(DVec3::ZERO, |acc, i| {
        acc + pts[i].cross(pts[(i + 1) % pts.len()])
    })
}

fn bucket_key(n: DVec3, dist: f64) -> (i32, i32, i32, i32) {
    (
        (n.x * 50.0).round() as i32,
        (n.y * 50.0).round() as i32,
        (n.z * 50.0).round() as i32,
        (dist * 0.5).round() as i32,
    )
}

fn aabb_overlap(amin: DVec3, amax: DVec3, bmin: DVec3, bmax: DVec3, pad: f64) -> bool {
    amin.x <= bmax.x + pad
        && amax.x >= bmin.x - pad
        && amin.y <= bmax.y + pad
        && amax.y >= bmin.y - pad
        && amin.z <= bmax.z + pad
        && amax.z >= bmin.z - pad
}
