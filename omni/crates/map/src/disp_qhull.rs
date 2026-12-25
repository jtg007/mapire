//! Displacement triangle topology, foldback guard, and Power-4 `qhull` safety/downgrade.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{DVec2, DVec3};

use crate::disp_grid::{DisplacementGrid, clean_alpha, sanitize_face_normal};
use crate::model::Block;

const MAX_SAFE_SPIKE_HU: f64 = 2048.0;
const MIN_TRI_NORMAL_SQ: f64 = 1e-8;

/// Diagnostic report entry for a displacement face unsafe for VBSP/VPhysics `qhull`.
#[derive(Debug, Clone, PartialEq)]
pub struct DispQhullIssue {
    pub block_id: String,
    pub face_index: usize,
    pub is_power4: bool,
    pub max_spike_hu: f64,
    pub inverted_tris: usize,
}

#[inline]
pub(crate) fn cell_tris(r: usize, c: usize, side: usize) -> [(usize, usize, usize); 2] {
    let (i00, i10, i01, i11) = (
        r * side + c,
        r * side + c + 1,
        (r + 1) * side + c,
        (r + 1) * side + c + 1,
    );
    if ((r + c) & 1) == 0 {
        [(i00, i10, i11), (i00, i11, i01)]
    } else {
        [(i00, i10, i01), (i10, i11, i01)]
    }
}

pub(crate) fn would_foldback(
    orig: &[DVec3],
    curr: &[DVec3],
    side: usize,
    vr: usize,
    vc: usize,
    cand: DVec3,
) -> bool {
    let target = vr * side + vc;
    let pos_at = |idx: usize| if idx == target { cand } else { curr[idx] };
    let mut normals = Vec::with_capacity(8);
    for r in vr.saturating_sub(1)..(vr + 1).min(side - 1) {
        for c in vc.saturating_sub(1)..(vc + 1).min(side - 1) {
            for (a, b, d) in cell_tris(r, c, side) {
                let nn = (pos_at(b) - pos_at(a)).cross(pos_at(d) - pos_at(a));
                let l2 = nn.length_squared();
                if a == target || b == target || d == target {
                    if l2 <= MIN_TRI_NORMAL_SQ {
                        return true;
                    }
                    let on = (orig[b] - orig[a]).cross(orig[d] - orig[a]);
                    let ol2 = on.length_squared();
                    if ol2 > MIN_TRI_NORMAL_SQ && (on / ol2.sqrt()).dot(nn / l2.sqrt()) <= 0.05 {
                        return true;
                    }
                }
                if l2 > MIN_TRI_NORMAL_SQ {
                    normals.push(([a, b, d], nn / l2.sqrt()));
                }
            }
        }
    }
    normals.iter().enumerate().any(|(i, (t0, n0))| {
        normals[(i + 1)..].iter().any(|(t1, n1)| {
            t0.iter().filter(|v| t1.contains(v)).count() == 2 && n0.dot(*n1) <= -0.95
        })
    })
}

/// Scans all displacement faces for Power-4 (`power >= 4`), spikes (`> 2048 HU`), non-finite data,
/// degenerate triangles, or foldback edges opposing `> 165°`.
pub fn validate_disp_qhull_safety(blocks: &[Block]) -> Vec<DispQhullIssue> {
    let mut issues = Vec::new();
    for block in blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    {
        let rec = block.reconstruct().ok();
        for (fi, face) in block.faces.iter().enumerate() {
            let Some(grid) = face.displacement.as_ref() else {
                continue;
            };
            let is_power4 = grid.power >= 4;
            let (mut max_spike_hu, mut inverted_tris) = (f64::INFINITY, 0usize);
            if grid.validate().is_ok()
                && let Some(rf) = rec
                    .as_ref()
                    .and_then(|r| r.faces.iter().find(|f| f.face_index == fi))
                && let Some((pos, base)) =
                    grid.eval_world_positions(&rf.vertices, sanitize_face_normal(rf.normal_out))
            {
                max_spike_hu = pos
                    .iter()
                    .zip(&base)
                    .map(|(&p, &b)| p.distance(b))
                    .fold(0.0_f64, f64::max);
                inverted_tris = count_inverted_or_degen_tris(&pos, &base, grid.side());
            }
            if is_power4
                || !max_spike_hu.is_finite()
                || max_spike_hu > MAX_SAFE_SPIKE_HU
                || inverted_tris > 0
            {
                issues.push(DispQhullIssue {
                    block_id: block.id.clone(),
                    face_index: fi,
                    is_power4,
                    max_spike_hu,
                    inverted_tris,
                });
            }
        }
    }
    issues
}

/// Exact even-sample `(2r, 2c)` downgrade from Power-4 (`17×17`) to Power-3 (`9×9`).
pub fn downgrade_power4_to_3(
    old: &DisplacementGrid,
    quad_ccw: &[DVec3],
    face_n: DVec3,
) -> Option<DisplacementGrid> {
    if old.power != 4 || old.validate().is_err() {
        return None;
    }
    old.eval_world_positions(quad_ccw, sanitize_face_normal(face_n))?;
    let mut g = DisplacementGrid::flat(3, old.start_pos).ok()?;
    g.elevation = old.elevation;
    g.subdiv = old.subdiv;
    g.flags = old.flags;
    g.allowed_verts = old.allowed_verts;
    g.extra_vmf_blocks = old.extra_vmf_blocks.clone();
    for r in 0..9 {
        for c in 0..9 {
            let (src, dst) = ((r * 2) * 17 + c * 2, r * 9 + c);
            g.normals[dst] = old.normals[src];
            g.distances[dst] = old.distances[src];
            g.offsets[dst] = old.offsets[src];
            g.offset_normals[dst] = old.offset_normals[src];
            g.alphas[dst] = clean_alpha(old.alphas[src]);
        }
    }
    if old.triangle_tags.len() == 512 {
        let mut tags = vec![0u16; 128];
        for r in 0..8 {
            for c in 0..8 {
                let (src, dst) = (((r * 2) * 16 + c * 2) * 2, (r * 8 + c) * 2);
                tags[dst] = old.triangle_tags[src];
                tags[dst + 1] = old.triangle_tags[src + 1];
            }
        }
        g.triangle_tags = tags;
    }
    Some(g)
}

/// Downgrades targeted (or all when `target_ids` is empty) Power-4 displacement faces to Power-3.
pub fn downgrade_power4_blocks_to_3(
    blocks: &mut [Block],
    target_ids: &[String],
) -> Vec<(String, usize)> {
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let mut jobs = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        if filter
            .as_ref()
            .is_some_and(|set| !set.contains(block.id.as_str()))
            || !block
                .faces
                .iter()
                .any(|f| f.displacement.as_ref().is_some_and(|d| d.power == 4))
        {
            continue;
        }
        if let Ok(rec) = block.reconstruct() {
            for rf in &rec.faces {
                if block
                    .faces
                    .get(rf.face_index)
                    .and_then(|f| f.displacement.as_ref())
                    .is_some_and(|d| d.power == 4)
                {
                    jobs.push((bi, rf.face_index, rf.vertices.clone(), rf.normal_out));
                }
            }
        }
    }
    let mut affected = BTreeSet::new();
    for (bi, fi, verts, fn_out) in jobs {
        if let Some(new_grid) = blocks[bi].faces[fi]
            .displacement
            .as_deref()
            .and_then(|old| downgrade_power4_to_3(old, &verts, fn_out))
        {
            blocks[bi].faces[fi].displacement = Some(Arc::new(new_grid));
            affected.insert((blocks[bi].id.clone(), fi));
        }
    }
    affected.into_iter().collect()
}

fn count_inverted_or_degen_tris(pos: &[DVec3], base: &[DVec3], side: usize) -> usize {
    let mut normals = Vec::with_capacity(2 * (side - 1) * (side - 1));
    let mut edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut flagged = BTreeSet::new();
    for r in 0..(side - 1) {
        for c in 0..(side - 1) {
            for (a, b, d) in cell_tris(r, c, side) {
                let ti = normals.len();
                let n = (pos[b] - pos[a]).cross(pos[d] - pos[a]);
                let bn = (base[b] - base[a]).cross(base[d] - base[a]);
                let l2 = n.length_squared();
                if l2 <= MIN_TRI_NORMAL_SQ && bn.length_squared() > MIN_TRI_NORMAL_SQ {
                    flagged.insert(ti);
                    normals.push(None);
                } else {
                    normals.push((l2 > MIN_TRI_NORMAL_SQ).then(|| n / l2.sqrt()));
                }
                for (u, v) in [(a, b), (b, d), (d, a)] {
                    edge_map.entry((u.min(v), u.max(v))).or_default().push(ti);
                }
            }
        }
    }
    for tris in edge_map.values() {
        for i in 0..tris.len() {
            let Some(n0) = normals[tris[i]] else {
                continue;
            };
            for &tj in &tris[(i + 1)..] {
                let Some(n1) = normals[tj] else {
                    continue;
                };
                // DVec2::to_angle uses glam's libm-backed atan2 (zero stdlib float trig).
                if DVec2::new(n0.dot(n1), n0.cross(n1).length())
                    .to_angle()
                    .to_degrees()
                    > 165.0
                {
                    flagged.insert(tris[i]);
                    flagged.insert(tj);
                }
            }
        }
    }
    flagged.len()
}
