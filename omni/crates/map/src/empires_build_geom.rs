//! Pure geometry, ray-cast, and static-prop hull indexing helpers for `empires_build_scene`.

use std::collections::BTreeMap;

use glam::{DMat3, DVec2, DVec3};

use crate::collision_sat::source_qangle_mat3;
use crate::empires_build_scene::{IndexedBrush, IndexedDisp, IndexedPhyHull, IndexedProp};
use crate::empires_build_specs::building_box;
use crate::empires_rules::{CheckContext, normalize_model_path};
use crate::geometry::Aabb;
use crate::model::Entity;

pub(crate) const SAT_EPS: f64 = 1e-6;

pub(crate) fn index_static_prop(ent: &Entity, ctx: &CheckContext) -> Option<IndexedProp> {
    if get_prop_ci(&ent.properties, "solid").is_some_and(|v| v.trim() == "0") {
        return None;
    }
    let origin = ent.origin()?;
    let raw_model = get_prop_ci(&ent.properties, "model")?;
    let norm = normalize_model_path(raw_model);
    let rot = source_qangle_mat3(
        get_prop_ci(&ent.properties, "angles")
            .map(parse_angles_deg)
            .unwrap_or(DVec3::ZERO),
    );
    if let Some(phy) = ctx
        .model_phy_hulls
        .get(&norm)
        .or_else(|| ctx.model_phy_hulls.get(raw_model))
    {
        let mut hulls = Vec::new();
        let (mut min, mut max) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for hull in &phy.hulls {
            let verts: Vec<DVec3> = hull
                .vertices
                .iter()
                .map(|&v| {
                    origin + rot * DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
                })
                .collect();
            if verts.len() < 3 || !verts.iter().all(|v| v.is_finite()) {
                continue;
            }
            let centroid =
                verts.iter().copied().fold(DVec3::ZERO, |a, b| a + b) / (verts.len() as f64);
            let (hmin, hmax) = verts.iter().fold(
                (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
                |(a, b), &v| (a.min(v), b.max(v)),
            );
            let outward_planes: Vec<(DVec3, f64)> = hull
                .triangles
                .iter()
                .filter_map(|&[a, b, c]| {
                    let (pa, pb, pc) = (
                        *verts.get(a as usize)?,
                        *verts.get(b as usize)?,
                        *verts.get(c as usize)?,
                    );
                    let raw_n = (pb - pa).cross(pc - pa);
                    let len = raw_n.length();
                    if len <= 1e-6 {
                        return None;
                    }
                    let n = if raw_n.dot(pa - centroid) < 0.0 {
                        -(raw_n / len)
                    } else {
                        raw_n / len
                    };
                    Some((n, n.dot(pa)))
                })
                .collect();
            if !outward_planes.is_empty() {
                min = min.min(hmin);
                max = max.max(hmax);
                hulls.push(IndexedPhyHull {
                    bounds: Aabb {
                        min: hmin,
                        max: hmax,
                    },
                    outward_planes,
                });
            }
        }
        if !hulls.is_empty() {
            return Some(IndexedProp {
                entity_id: ent.id.clone(),
                bounds: Aabb { min, max },
                center: (min + max) * 0.5,
                axes: [DVec3::X, DVec3::Y, DVec3::Z],
                half_extents: (max - min) * 0.5,
                phy_hulls: hulls,
            });
        }
    }
    let mb = ctx
        .model_bounds
        .get(&norm)
        .or_else(|| ctx.model_bounds.get(raw_model))?;
    Some(index_box(ent, origin, rot, mb.min, mb.max))
}

/// An already standing building as an obstacle for the next one.
pub(crate) fn index_building(ent: &Entity, class: &str) -> Option<IndexedProp> {
    let origin = ent.origin()?;
    let (min, max) = building_box(class)?;
    let rot = source_qangle_mat3(
        get_prop_ci(&ent.properties, "angles")
            .map(parse_angles_deg)
            .unwrap_or(DVec3::ZERO),
    );
    Some(index_box(ent, origin, rot, min, max))
}

fn index_box(ent: &Entity, origin: DVec3, rot: DMat3, min: DVec3, max: DVec3) -> IndexedProp {
    let center = origin + rot * ((min + max) * 0.5);
    let half_extents = (max - min) * 0.5;
    let axes = [rot.x_axis, rot.y_axis, rot.z_axis];
    let ext = axes[0].abs() * half_extents.x
        + axes[1].abs() * half_extents.y
        + axes[2].abs() * half_extents.z;
    IndexedProp {
        entity_id: ent.id.clone(),
        bounds: Aabb {
            min: center - ext,
            max: center + ext,
        },
        center,
        axes,
        half_extents,
        phy_hulls: Vec::new(),
    }
}

pub(crate) fn sample_patch_barycentric(
    patch: &IndexedDisp,
    pt: DVec2,
    z_cap: f64,
) -> Option<(f64, DVec3)> {
    let s = patch.side;
    let mut best: Option<(f64, DVec3)> = None;
    for r in 0..s.saturating_sub(1) {
        for c in 0..s.saturating_sub(1) {
            let (i00, i10, i01, i11) = (
                r * s + c,
                r * s + c + 1,
                (r + 1) * s + c,
                (r + 1) * s + c + 1,
            );
            let tris = if ((r + c) & 1) == 0 {
                [(i00, i10, i11), (i00, i11, i01)]
            } else {
                [(i00, i10, i01), (i10, i11, i01)]
            };
            for (ia, ib, ic) in tris {
                let (a, b, d) = (
                    patch.positions[ia],
                    patch.positions[ib],
                    patch.positions[ic],
                );
                let (v0, v1, v2) = (
                    b.truncate() - a.truncate(),
                    d.truncate() - a.truncate(),
                    pt - a.truncate(),
                );
                let denom = v0.x * v1.y - v1.x * v0.y;
                if denom.abs() < 1e-9 {
                    continue;
                }
                let inv = 1.0 / denom;
                let u = (v2.x * v1.y - v1.x * v2.y) * inv;
                let v = (v0.x * v2.y - v2.x * v0.y) * inv;
                let w = 1.0 - u - v;
                if u < -1e-6 || v < -1e-6 || w < -1e-6 {
                    continue;
                }
                let z = w * a.z + u * b.z + v * d.z;
                if !z.is_finite() || z > z_cap {
                    continue;
                }
                let raw_n = (b - a).cross(d - a);
                let len = raw_n.length();
                let n = if len > 1e-9 {
                    let unit = raw_n / len;
                    if unit.dot(patch.face_normal) < 0.0 {
                        -unit
                    } else {
                        unit
                    }
                } else {
                    patch.face_normal
                };
                if best.is_none_or(|(bz, _)| z > bz) {
                    best = Some((z, n));
                }
            }
        }
    }
    best
}

pub(crate) fn point_in_convex_xy(pt: DVec2, verts: &[DVec2]) -> bool {
    let mut sign = 0.0f64;
    for i in 0..verts.len() {
        let (a, b) = (verts[i], verts[(i + 1) % verts.len()]);
        let cross = (b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x);
        if cross.abs() <= 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = cross;
        } else if sign * cross < 0.0 {
            return false;
        }
    }
    true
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

pub(crate) fn brush_hits_aabb(b: &IndexedBrush, q: Aabb) -> bool {
    if !aabb_overlaps(b.bounds, q) {
        return false;
    }
    b.is_aabb || convex_planes_hit_aabb(&b.planes, q.center(), q.size() * 0.5)
}

pub(crate) fn convex_planes_hit_aabb(planes: &[(DVec3, f64)], center: DVec3, half: DVec3) -> bool {
    planes.iter().all(|&(n, d)| {
        let r = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
        n.dot(center) - r <= d + SAT_EPS
    })
}

pub(crate) fn obb_hits_aabb(oc: DVec3, axes: [DVec3; 3], oh: DVec3, bc: DVec3, bh: DVec3) -> bool {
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
    if ![DVec3::X, DVec3::Y, DVec3::Z].into_iter().all(test) || !axes.into_iter().all(test) {
        return false;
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

pub(crate) fn ray_vs_convex_brush(
    orig: DVec3,
    dir: DVec3,
    b: &IndexedBrush,
    max_t: f64,
) -> Option<f64> {
    ray_vs_planes(orig, dir, &b.planes, max_t)
}

pub(crate) fn ray_vs_prop(orig: DVec3, dir: DVec3, prop: &IndexedProp, max_t: f64) -> Option<f64> {
    ray_vs_aabb(orig, dir, prop.bounds, max_t)?;
    if prop.phy_hulls.is_empty() {
        let rel = orig - prop.center;
        let lo = DVec3::new(
            rel.dot(prop.axes[0]),
            rel.dot(prop.axes[1]),
            rel.dot(prop.axes[2]),
        );
        let ld = DVec3::new(
            dir.dot(prop.axes[0]),
            dir.dot(prop.axes[1]),
            dir.dot(prop.axes[2]),
        );
        ray_vs_aabb(
            lo,
            ld,
            Aabb {
                min: -prop.half_extents,
                max: prop.half_extents,
            },
            max_t,
        )
    } else {
        let mut best: Option<f64> = None;
        let mut cap = max_t;
        for h in &prop.phy_hulls {
            if ray_vs_aabb(orig, dir, h.bounds, cap).is_some()
                && let Some(t) = ray_vs_planes(orig, dir, &h.outward_planes, cap)
            {
                cap = t;
                best = Some(t);
            }
        }
        best
    }
}

fn ray_vs_aabb(orig: DVec3, dir: DVec3, aabb: Aabb, max_t: f64) -> Option<f64> {
    let (mut t0, mut t1) = (0.0f64, max_t);
    for i in 0..3 {
        let (o, d, lo, hi) = (orig[i], dir[i], aabb.min[i], aabb.max[i]);
        if d.abs() < 1e-9 {
            if o < lo - SAT_EPS || o > hi + SAT_EPS {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let (mut a, mut b) = ((lo - o) * inv, (hi - o) * inv);
            if a > b {
                core::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 + SAT_EPS {
                return None;
            }
        }
    }
    (t0 >= 0.0 && t0 <= max_t).then_some(t0)
}

fn ray_vs_planes(orig: DVec3, dir: DVec3, planes: &[(DVec3, f64)], max_t: f64) -> Option<f64> {
    let (mut t0, mut t1) = (0.0f64, max_t);
    for &(n, d) in planes {
        let (denom, numer) = (n.dot(dir), d - n.dot(orig));
        if denom.abs() < 1e-9 {
            if numer < -SAT_EPS {
                return None;
            }
        } else {
            let t = numer / denom;
            if denom < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 + SAT_EPS {
                return None;
            }
        }
    }
    (t0 >= 0.0 && t0 <= max_t).then_some(t0)
}

pub(crate) fn ray_vs_disp(orig: DVec3, dir: DVec3, patch: &IndexedDisp, max_t: f64) -> Option<f64> {
    let s = patch.side;
    let (mut best, mut cap) = (None, max_t);
    for r in 0..s.saturating_sub(1) {
        for c in 0..s.saturating_sub(1) {
            let (i00, i10, i01, i11) = (
                r * s + c,
                r * s + c + 1,
                (r + 1) * s + c,
                (r + 1) * s + c + 1,
            );
            let tris = if ((r + c) & 1) == 0 {
                [(i00, i10, i11), (i00, i11, i01)]
            } else {
                [(i00, i10, i01), (i10, i11, i01)]
            };
            for (ia, ib, ic) in tris {
                let (v0, v1, v2) = (
                    patch.positions[ia],
                    patch.positions[ib],
                    patch.positions[ic],
                );
                let (e1, e2) = (v1 - v0, v2 - v0);
                let pvec = dir.cross(e2);
                let det = e1.dot(pvec);
                if det.abs() < 1e-9 {
                    continue;
                }
                let inv = 1.0 / det;
                let tvec = orig - v0;
                let u = tvec.dot(pvec) * inv;
                if !(-1e-6..=1.0 + 1e-6).contains(&u) {
                    continue;
                }
                let qvec = tvec.cross(e1);
                let v = dir.dot(qvec) * inv;
                if v < -1e-6 || u + v > 1.0 + 1e-6 {
                    continue;
                }
                let t = e2.dot(qvec) * inv;
                if t >= 0.0 && t <= cap {
                    cap = t;
                    best = Some(t);
                }
            }
        }
    }
    best
}

pub(crate) fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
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

fn parse_angles_deg(raw: &str) -> DVec3 {
    let mut it = raw.split_whitespace();
    let next = |it: &mut std::str::SplitWhitespace<'_>| {
        it.next()
            .and_then(|s| s.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .unwrap_or(0.0)
    };
    DVec3::new(next(&mut it), next(&mut it), next(&mut it))
}
