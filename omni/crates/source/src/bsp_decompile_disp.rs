//! Exact 6-sided Hammer displacement block reconstruction and BSP TexInfo -> UV inversion.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Face, Plane, UvAxis};

use crate::bsp_decompile_geom::newell_normal;
use crate::bsp_decompile_lumps::{
    BspDispInfo, BspFace, BspTexInfo, DISPTRI_TAG_BUILDABLE, DISPTRI_TAG_WALKABLE, ParsedBspLumps,
};
use crate::bsp_decompile_pak::BspMaterialResolver;

const DEFAULT_DISP_BACK_DEPTH_HU: f64 = 16.0;

/// Reconstruct a valid 6-sided Hammer prism carrying the exact `DisplacementGrid` from BSP.
pub(crate) fn build_displacement_block(
    block_id: String,
    disp: BspDispInfo,
    face: &BspFace,
    lumps: &ParsedBspLumps,
    mat_resolver: &mut BspMaterialResolver,
    next_side_id: &mut u64,
) -> Option<(Block, u64)> {
    let base_face = usize::try_from(face.orig_face)
        .ok()
        .and_then(|i| lumps.original_faces.get(i))
        .filter(|f| f.num_edges == 4)
        .unwrap_or(face);
    let mut pts = lumps.face_loop_vertices(base_face)?;
    if pts.len() != 4 || pts.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let plane_raw = lumps.planes.get(usize::from(base_face.planenum))?;
    let n_out = plane_raw.normal.normalize_or_zero();
    if n_out.length_squared() < 0.5 {
        return None;
    }
    // Orient quad loop CCW when viewed from +n_out to match `DisplacementGrid::eval_world_positions`.
    if newell_normal(&pts).dot(n_out) < 0.0 {
        pts.reverse();
    }

    let side = disp.side();
    let v_count = side * side;
    let dv_start = usize::try_from(disp.disp_vert_start).ok()?;
    let dv_slice = lumps
        .disp_verts
        .get(dv_start..dv_start.checked_add(v_count)?)?;

    let best_corner = (0..4)
        .min_by(|&a, &b| {
            (pts[a] - disp.start_pos)
                .length_squared()
                .total_cmp(&(pts[b] - disp.start_pos).length_squared())
        })
        .unwrap_or(0);
    let start_pos = if (pts[best_corner] - disp.start_pos).length() <= 0.1 {
        pts[best_corner]
    } else {
        disp.start_pos
    };

    let mut grid = DisplacementGrid::flat(disp.power, start_pos.to_array()).ok()?;
    grid.elevation = 0.0;
    grid.flags = disp.vmf_collision_flags();
    grid.allowed_verts = Some(disp.allowed_verts);
    for (i, dv) in dv_slice.iter().enumerate() {
        grid.normals[i] = dv.normal;
        grid.distances[i] = dv.dist;
        grid.offsets[i] = [0.0, 0.0, 0.0];
        grid.offset_normals[i] = [0.0, 0.0, 1.0];
        grid.alphas[i] = if dv.alpha.is_finite() {
            dv.alpha.clamp(0.0, 255.0)
        } else {
            0.0
        };
    }

    let cells = side - 1;
    let tri_count = cells * cells * 2;
    if let Ok(dt_start) = usize::try_from(disp.disp_tri_start)
        && let Some(dt_slice) = lumps
            .disp_tris
            .get(dt_start..dt_start.saturating_add(tri_count))
    {
        grid.triangle_tags = dt_slice
            .iter()
            .map(|&t| {
                if (t & DISPTRI_TAG_BUILDABLE) != 0 {
                    9
                } else if (t & DISPTRI_TAG_WALKABLE) != 0 {
                    1
                } else {
                    0
                }
            })
            .collect();
    }

    let ti = usize::try_from(face.texinfo)
        .ok()
        .and_then(|idx| lumps.texinfo.get(idx));
    let (u_axis, v_axis, lm_scale) = texinfo_to_uv_axes(ti, n_out, DVec3::ZERO);
    let mat = mat_resolver.resolve(lumps.texinfo_material(face.texinfo));
    let top_id = *next_side_id;
    *next_side_id += 1;
    let top_plane = Plane::from_normal_distance(n_out, n_out.dot(pts[0])).ok()?;
    let mut faces = Vec::with_capacity(6);
    faces.push(Face {
        plane: top_plane,
        material: mat,
        u_axis,
        v_axis,
        rotation: 0.0,
        lightmap_scale: lm_scale,
        smoothing_groups: face.smoothing_groups,
        displacement: Some(Arc::new(grid)),
        vmf_side_id: Some(top_id),
    });

    for i in 0..4 {
        let edge = pts[(i + 1) % 4] - pts[i];
        let wall_n = edge.cross(n_out).normalize_or_zero();
        if wall_n.length_squared() < 0.5 {
            return None;
        }
        let sid = *next_side_id;
        *next_side_id += 1;
        let wp = Plane::from_normal_distance(wall_n, wall_n.dot(pts[i])).ok()?;
        let mut wf = Face::new(wp, "TOOLS/TOOLSNODRAW");
        wf.vmf_side_id = Some(sid);
        faces.push(wf);
    }
    let back_pt = pts[0] - n_out * DEFAULT_DISP_BACK_DEPTH_HU;
    let bot_id = *next_side_id;
    *next_side_id += 1;
    let bp = Plane::from_normal_distance(-n_out, (-n_out).dot(back_pt)).ok()?;
    let mut bf = Face::new(bp, "TOOLS/TOOLSNODRAW");
    bf.vmf_side_id = Some(bot_id);
    faces.push(bf);

    Some((
        Block {
            id: block_id,
            name: None,
            faces,
            visgroup_ids: Vec::new(),
            vmf_solid_id: None,
            editor_meta: None,
        },
        top_id,
    ))
}

pub(crate) fn texinfo_to_uv_axes(
    ti: Option<&BspTexInfo>,
    n_out: DVec3,
    offset: DVec3,
) -> (UvAxis, UvAxis, u32) {
    let (u_def, v_def) = UvAxis::world_aligned(n_out);
    let Some(ti) = ti else {
        return (u_def, v_def, 16);
    };
    let axis = |vec: DVec3, shift: f64, fb: UvAxis| {
        let len = vec.length();
        if !len.is_finite() || len <= 1e-8 {
            return fb;
        }
        let off = shift - offset.dot(vec);
        UvAxis::new(
            vec / len,
            if off.is_finite() { off } else { 0.0 },
            1.0 / len,
        )
    };
    let ls = ti.lightmap_s_vec.length();
    let lt = ti.lightmap_t_vec.length();
    let avg = if ls > 1e-6 && lt > 1e-6 {
        0.5 * (ls + lt)
    } else {
        ls.max(lt)
    };
    let lm_scale = if avg.is_finite() && avg > 1e-6 {
        (1.0 / avg).round().clamp(1.0, 1024.0) as u32
    } else {
        16
    };
    (
        axis(ti.s_vec, ti.s_shift, u_def),
        axis(ti.t_vec, ti.t_shift, v_def),
        lm_scale,
    )
}
