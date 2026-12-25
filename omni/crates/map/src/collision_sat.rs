//! SAT narrow-phase intersection tests and Source QAngle rotation matrix helper
//! supporting [`crate::collision_bvh`].

use glam::{DMat3, DVec2, DVec3};

use crate::geometry::Aabb;

pub(crate) const DISP_THICKNESS_HU: f64 = 4.0;
pub(crate) const SAT_EPS: f64 = 1e-6;

const NON_SOLID_PLAYER_TOOLS: &[&str] = &[
    "toolstrigger",
    "toolshint",
    "toolsskip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsinvisible",
    "toolsfog",
    "toolsblocklight",
    "toolsblocklos",
];

pub(crate) enum PrimShape {
    Brush {
        planes: Vec<(DVec3, f64)>,
        verts: Vec<DVec3>,
        is_aabb: bool,
    },
    TrianglePrism {
        verts: [DVec3; 6],
        top: [DVec3; 3],
        normal: DVec3,
    },
    PhyHull {
        verts: Vec<DVec3>,
        tris: Vec<[usize; 3]>,
        outward_planes: Vec<(DVec3, f64)>,
        closed_convex: bool,
    },
    Obb {
        center: DVec3,
        axes: [DVec3; 3],
        half_extents: DVec3,
    },
}

pub(crate) fn prim_hits_aabb(shape: &PrimShape, box_aabb: Aabb) -> bool {
    let center = box_aabb.center();
    let half = box_aabb.size() * 0.5;
    match shape {
        PrimShape::Brush {
            planes,
            verts,
            is_aabb,
        } => {
            if *is_aabb {
                return true;
            }
            for &(n, d) in planes {
                let r = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
                if n.dot(center) - r > d + SAT_EPS {
                    return false;
                }
            }
            sat_points_vs_aabb(verts, center, half)
        }
        PrimShape::TrianglePrism { verts, top, normal } => {
            let n = *normal;
            let r = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
            let d_top = n.dot(top[0]);
            let d_bot = d_top - DISP_THICKNESS_HU;
            let cproj = n.dot(center);
            if cproj - r > d_top + SAT_EPS || cproj + r < d_bot - SAT_EPS {
                return false;
            }
            let e_normals = [
                (top[1] - top[0]).cross(n),
                (top[2] - top[1]).cross(n),
                (top[0] - top[2]).cross(n),
            ];
            for en in e_normals {
                let len = en.length();
                if len >= 1e-8 && !axis_overlaps_aabb(en / len, verts, center, half) {
                    return false;
                }
            }
            sat_points_vs_aabb(verts, center, half)
        }
        PrimShape::PhyHull {
            verts,
            tris,
            outward_planes,
            closed_convex,
        } => {
            if *closed_convex {
                if outward_planes
                    .iter()
                    .all(|&(n, d)| n.dot(center) <= d + SAT_EPS)
                {
                    return true;
                }
                for &(n, d) in outward_planes {
                    let r = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
                    if n.dot(center) - r > d + SAT_EPS {
                        return false;
                    }
                }
                return sat_points_vs_aabb(verts, center, half);
            }
            tris.iter().any(|&[a, b, c]| {
                tri_hits_aabb(
                    verts[a] - center,
                    verts[b] - center,
                    verts[c] - center,
                    half,
                )
            })
        }
        PrimShape::Obb {
            center: oc,
            axes,
            half_extents,
        } => obb_hits_aabb(*oc, *axes, *half_extents, center, half),
    }
}

fn sat_points_vs_aabb(verts: &[DVec3], center: DVec3, half: DVec3) -> bool {
    [DVec3::X, DVec3::Y, DVec3::Z]
        .into_iter()
        .all(|ax| axis_overlaps_aabb(ax, verts, center, half))
}

fn axis_overlaps_aabb(axis: DVec3, verts: &[DVec3], center: DVec3, half: DVec3) -> bool {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in verts {
        let p = v.dot(axis);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let c = center.dot(axis);
    let r = axis.x.abs() * half.x + axis.y.abs() * half.y + axis.z.abs() * half.z;
    !(hi < c - r - SAT_EPS || lo > c + r + SAT_EPS)
}

fn tri_hits_aabb(v0: DVec3, v1: DVec3, v2: DVec3, half: DVec3) -> bool {
    let edges = [v1 - v0, v2 - v1, v0 - v2];
    for e in edges {
        for ba in [DVec3::X, DVec3::Y, DVec3::Z] {
            let ax = e.cross(ba);
            if ax.length_squared() < 1e-12 {
                continue;
            }
            let (p0, p1, p2) = (v0.dot(ax), v1.dot(ax), v2.dot(ax));
            let r = ax.x.abs() * half.x + ax.y.abs() * half.y + ax.z.abs() * half.z;
            if p0.min(p1).min(p2) > r + SAT_EPS || p0.max(p1).max(p2) < -r - SAT_EPS {
                return false;
            }
        }
    }
    for i in 0..3 {
        let (lo, hi) = (v0[i].min(v1[i]).min(v2[i]), v0[i].max(v1[i]).max(v2[i]));
        if lo > half[i] + SAT_EPS || hi < -half[i] - SAT_EPS {
            return false;
        }
    }
    let n = edges[0].cross(edges[1]);
    let r = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
    n.dot(v0).abs() <= r + SAT_EPS
}

fn obb_hits_aabb(oc: DVec3, axes: [DVec3; 3], oh: DVec3, bc: DVec3, bh: DVec3) -> bool {
    let d = oc - bc;
    let test = |ax: DVec3| -> bool {
        let len = ax.length();
        if len < 1e-8 {
            return true;
        }
        let u = ax / len;
        let rb = u.x.abs() * bh.x + u.y.abs() * bh.y + u.z.abs() * bh.z;
        let ro =
            u.dot(axes[0]).abs() * oh.x + u.dot(axes[1]).abs() * oh.y + u.dot(axes[2]).abs() * oh.z;
        d.dot(u).abs() <= rb + ro + SAT_EPS
    };
    for ax in [DVec3::X, DVec3::Y, DVec3::Z] {
        if !test(ax) {
            return false;
        }
    }
    for ax in axes {
        if !test(ax) {
            return false;
        }
    }
    for ba in [DVec3::X, DVec3::Y, DVec3::Z] {
        for oa in axes {
            if !test(ba.cross(oa)) {
                return false;
            }
        }
    }
    true
}

/// Source Engine `QAngle(pitch, yaw, roll)` -> rotation matrix using `glam` libm `DVec2::from_angle`.
pub(crate) fn source_qangle_mat3(angles_deg: DVec3) -> DMat3 {
    let pitch = DVec2::from_angle(angles_deg.x.to_radians());
    let yaw = DVec2::from_angle(angles_deg.y.to_radians());
    let roll = DVec2::from_angle(angles_deg.z.to_radians());
    let (cp, sp) = (pitch.x, pitch.y);
    let (cy, sy) = (yaw.x, yaw.y);
    let (cr, sr) = (roll.x, roll.y);
    DMat3::from_cols(
        DVec3::new(cp * cy, cp * sy, -sp),
        DVec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp),
        DVec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp),
    )
}

pub(crate) fn is_non_solid_player_tool(material: &str) -> bool {
    let norm = material.trim().replace('\\', "/").to_ascii_lowercase();
    let trimmed = norm.trim_start_matches('/');
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    NON_SOLID_PLAYER_TOOLS
        .iter()
        .any(|&tool| base == tool || base.starts_with(tool))
}

#[inline]
pub(crate) fn aabb_overlaps(a: Aabb, b: Aabb) -> bool {
    a.min.x <= b.max.x + SAT_EPS
        && a.max.x >= b.min.x - SAT_EPS
        && a.min.y <= b.max.y + SAT_EPS
        && a.max.y >= b.min.y - SAT_EPS
        && a.min.z <= b.max.z + SAT_EPS
        && a.max.z >= b.min.z - SAT_EPS
}

pub(crate) fn points_aabb(pts: &[DVec3]) -> Aabb {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for &p in pts {
        min = min.min(p);
        max = max.max(p);
    }
    Aabb { min, max }
}
