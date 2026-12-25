//! Pure-`f64` 3D gizmo handle picking, axis/plane drag projection, and marquee selection.
//!
//! Uses exact shared sizing with `gizmo.rs` / `mesh.rs` ("Eine Karte") and `glam`/`libm` trig
//! (zero `std::f64` trig) for deterministic Linux/Windows behavior.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use omni_map::{Aabb, Map};
use serde::{Deserialize, Serialize};

use crate::camera::{Camera, Ray};
use crate::displacement::{block_has_displacement, displacement_world_bounds};
use crate::entity_bounds::entity_local_bounds;
use crate::model_mesh::is_invisible_shell_block;

const DEG_TO_RAD: f64 = PI / 180.0;
const PLANE_START_FRAC: f64 = 0.25;
const PLANE_END_FRAC: f64 = 0.45;
const AXIS_HIT_RADIUS_FRAC: f64 = 0.14;
const FACE_PULL_HIT_RADIUS_FRAC: f64 = 0.18;
const PARALLEL_DENOM_EPS: f64 = 1e-6;
/// Reject axes within ~10° of the view ray (e.g. out-of-plane Ortho axes & collinear blowups).
pub(crate) const COLLINEAR_AXIS_COS: f64 = 0.985;
/// Reject corner plane squares seen nearly edge-on (e.g. XZ/YZ planes in TopXY).
pub(crate) const GRAZING_PLANE_SIN: f64 = 0.15;

/// Interactive 3D manipulation handle on the Hybrid Studio Gizmo, Smart Block-Cage, Rotate Rings,
/// Vertex/Edge handles, or Face-Mode (`3`) Pull Arrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GizmoHandle {
    AxisX,
    AxisY,
    AxisZ,
    PlaneXY,
    PlaneXZ,
    PlaneYZ,
    CenterFree,
    RotateX,
    RotateY,
    RotateZ,
    FaceResize(usize),
    Vertex(usize),
    Edge(usize),
    SubAxisX,
    SubAxisY,
    SubAxisZ,
    FacePull,
}

impl GizmoHandle {
    /// Unit world direction for 1D axis handles (`X`, `Y`, `Z`).
    pub const fn axis_dir(self) -> Option<DVec3> {
        match self {
            Self::AxisX => Some(DVec3::X),
            Self::AxisY => Some(DVec3::Y),
            Self::AxisZ => Some(DVec3::Z),
            _ => None,
        }
    }

    /// Unit plane normal for 2D corner plane-drag squares (`XY`, `XZ`, `YZ`).
    pub const fn plane_normal(self) -> Option<DVec3> {
        match self {
            Self::PlaneXY => Some(DVec3::Z),
            Self::PlaneXZ => Some(DVec3::Y),
            Self::PlaneYZ => Some(DVec3::X),
            _ => None,
        }
    }

    /// Unit world rotation axis for 3D Rotate Ring handles (`RotateX`, `RotateY`, `RotateZ`).
    pub const fn rotate_axis_dir(self) -> Option<DVec3> {
        match self {
            Self::RotateX => Some(DVec3::X),
            Self::RotateY => Some(DVec3::Y),
            Self::RotateZ => Some(DVec3::Z),
            _ => None,
        }
    }

    /// Unit world direction for compact 3D sub-element mini-axis handles (`SubAxisX/Y/Z`).
    pub const fn sub_axis_dir(self) -> Option<DVec3> {
        match self {
            Self::SubAxisX => Some(DVec3::X),
            Self::SubAxisY => Some(DVec3::Y),
            Self::SubAxisZ => Some(DVec3::Z),
            _ => None,
        }
    }
}

/// Canonical Move Gizmo radius shared by drawing (`mesh.rs`) and hit-testing (`gizmo_pick.rs`).
#[inline]
pub fn move_gizmo_radius(bounds: &Aabb) -> f64 {
    (bounds.size().length() * 0.36).clamp(44.0, 88.0)
}

/// Canonical Face-Mode (`3`) pull arrow radius shared by drawing and hit-testing.
pub fn face_pull_gizmo_radius(vertices: &[DVec3], center: DVec3) -> f64 {
    let max_r = vertices
        .iter()
        .map(|p| (*p - center).length())
        .fold(0.0_f64, f64::max);
    (max_r * 0.65).clamp(38.0, 74.0)
}

/// Hit-tests `ray` against the 3-axis Move Gizmo + center free ring + 3 corner plane squares.
pub fn pick_move_gizmo(ray: Ray, origin: DVec3, radius: f64) -> Option<GizmoHandle> {
    let r = radius.clamp(14.0, 2400.0);
    let dlen = ray.dir.length();
    if !dlen.is_finite() || dlen <= 1e-9 {
        return None;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };

    // 0. Test the clean white center hub ring first (`CenterFree` work-plane drag).
    let hub_r = (r * 0.13).max(4.0);
    if ray_point_closest(unit_ray, origin).is_some_and(|(_, dist)| dist <= hub_r) {
        return Some(GizmoHandle::CenterFree);
    }

    let mut best: Option<(GizmoHandle, f64)> = None;

    // 1. Test the 3 translucent corner plane-drag squares (small interior hit targets).
    let p0 = r * PLANE_START_FRAC;
    let p1 = r * PLANE_END_FRAC;
    for (handle, u, v, normal) in [
        (GizmoHandle::PlaneXY, DVec3::X, DVec3::Y, DVec3::Z),
        (GizmoHandle::PlaneXZ, DVec3::X, DVec3::Z, DVec3::Y),
        (GizmoHandle::PlaneYZ, DVec3::Y, DVec3::Z, DVec3::X),
    ] {
        if let Some(t) = ray_plane_square_t(unit_ray, origin, u, v, normal, p0, p1)
            && best.is_none_or(|(_, bt)| t < bt)
        {
            best = Some((handle, t));
        }
    }
    if best.is_some() {
        return best.map(|(h, _)| h);
    }

    // 2. Test the 3 axis arrows via closest ray-to-segment distance.
    let hit_tol = (r * AXIS_HIT_RADIUS_FRAC).max(5.5);
    let start_off = (r * 0.22).max(hit_tol + 2.5);
    let mut best_axis: Option<(GizmoHandle, f64, f64)> = None;
    for (handle, dir) in [
        (GizmoHandle::AxisX, DVec3::X),
        (GizmoHandle::AxisY, DVec3::Y),
        (GizmoHandle::AxisZ, DVec3::Z),
    ] {
        if unit_ray.dir.dot(dir).abs() > COLLINEAR_AXIS_COS {
            continue;
        }
        let a = origin + dir * start_off;
        let b = origin + dir * (r * 1.04);
        if let Some((ray_t, dist)) = ray_segment_closest(unit_ray, a, b)
            && dist <= hit_tol
            && best_axis.is_none_or(|(_, bt, bd)| {
                dist + 1e-3 < bd || (dist - bd).abs() <= 1e-3 && ray_t < bt
            })
        {
            best_axis = Some((handle, ray_t, dist));
        }
    }

    best_axis.map(|(h, _, _)| h)
}

/// Hit-tests `ray` against the perpendicular Face-Mode (`3`) push/pull arrow handle.
pub fn pick_face_pull_gizmo(ray: Ray, origin: DVec3, normal: DVec3, radius: f64) -> bool {
    let n = normal.normalize_or_zero();
    let dlen = ray.dir.length();
    if n.length_squared() < 0.5 || !dlen.is_finite() || dlen <= 1e-9 {
        return false;
    }
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir / dlen,
    };
    if unit_ray.dir.dot(n).abs() > COLLINEAR_AXIS_COS {
        return false;
    }
    let r = radius.clamp(16.0, 1800.0);
    let hit_tol = (r * FACE_PULL_HIT_RADIUS_FRAC).max(6.5);
    let a = origin;
    let b = origin + n * (r * 1.06);
    ray_segment_closest(unit_ray, a, b).is_some_and(|(_, dist)| dist <= hit_tol)
}

/// Computes the signed scalar coordinate `s` along the line `axis_origin + s * axis_dir`
/// closest to `ray`. Returns `None` when the ray is nearly parallel to the axis or intersects
/// strictly behind the ray origin.
pub fn project_ray_to_axis(ray: Ray, axis_origin: DVec3, axis_dir: DVec3) -> Option<f64> {
    let d1 = ray.dir.normalize_or_zero();
    let d2 = axis_dir.normalize_or_zero();
    if d1.length_squared() < 0.5 || d2.length_squared() < 0.5 {
        return None;
    }
    let r = ray.origin - axis_origin;
    let b = d1.dot(d2);
    let denom = 1.0 - b * b;
    if denom < PARALLEL_DENOM_EPS {
        return None;
    }
    let c = d1.dot(r);
    let f = d2.dot(r);
    let t = (b * f - c) / denom;
    let s = (f - b * c) / denom;
    if !t.is_finite() || !s.is_finite() || t < 0.0 {
        return None;
    }
    Some(s)
}

/// Projects a world-space `f64` coordinate into normalized viewport coordinates
/// (`[0..1, 0..1]`, top-left origin) matching `Camera::screen_ray` exactly.
pub fn project_world_to_norm(camera: &Camera, world: DVec3, aspect: f64) -> Option<[f64; 2]> {
    if !world.is_finite() {
        return None;
    }
    let safe_aspect = aspect.max(0.01);
    let (forward, right, up) = camera.basis();
    let d = world - camera.position;

    let (ndc_x, ndc_y) = if camera.kind.is_ortho() {
        let half_h = camera.ortho_half_height.max(1e-6);
        let half_w = half_h * safe_aspect;
        (d.dot(right) / half_w, d.dot(up) / half_h)
    } else {
        let depth = d.dot(forward);
        if !depth.is_finite() || depth <= camera.near {
            return None;
        }
        let half_fov = (camera.fov_y_deg * 0.5 * DEG_TO_RAD).clamp(0.05, 1.5);
        let sc = DVec2::from_angle(half_fov);
        let tan_half_fov = (sc.y / sc.x).max(1e-6);
        (
            d.dot(right) / (depth * safe_aspect * tan_half_fov),
            d.dot(up) / (depth * tan_half_fov),
        )
    };

    if !ndc_x.is_finite() || !ndc_y.is_finite() {
        return None;
    }
    Some([(ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5])
}

/// Selects all visible solid world blocks and entities whose projected center lies inside the
/// normalized marquee rectangle defined by `p0` and `p1` (excluding invisible tool/skybox brushes).
pub fn pick_marquee_ids(
    map: &Map,
    hidden_ids: &BTreeSet<String>,
    camera: &Camera,
    aspect: f64,
    p0: [f64; 2],
    p1: [f64; 2],
) -> Vec<String> {
    pick_marquee_ids_with_options(map, hidden_ids, false, camera, aspect, p0, p1)
}

/// Like [`pick_marquee_ids`], optionally including `TOOLS/TOOLSSKYBOX` & `TOOLS/TOOLSNODRAW`
/// shell brushes when `show_tool_brushes` is `true`.
pub fn pick_marquee_ids_with_options(
    map: &Map,
    hidden_ids: &BTreeSet<String>,
    show_tool_brushes: bool,
    camera: &Camera,
    aspect: f64,
    p0: [f64; 2],
    p1: [f64; 2],
) -> Vec<String> {
    let min_x = p0[0].min(p1[0]);
    let max_x = p0[0].max(p1[0]);
    let min_y = p0[1].min(p1[1]);
    let max_y = p0[1].max(p1[1]);
    let mut hits = Vec::new();

    for block in &map.blocks {
        if hidden_ids.contains(&block.id) {
            continue;
        }
        if !show_tool_brushes && !block_has_displacement(block) && is_invisible_shell_block(block) {
            continue;
        }
        let Some(bounds) = displacement_world_bounds(block).or_else(|| block.bounds().ok()) else {
            continue;
        };
        if let Some(norm) = project_world_to_norm(camera, bounds.center(), aspect)
            && point_in_rect(norm, min_x, max_x, min_y, max_y)
        {
            hits.push(block.id.clone());
        }
    }

    for entity in &map.entities {
        if hidden_ids.contains(&entity.id) {
            continue;
        }
        let Some(center) = entity_center(entity) else {
            continue;
        };
        if let Some(norm) = project_world_to_norm(camera, center, aspect)
            && point_in_rect(norm, min_x, max_x, min_y, max_y)
        {
            hits.push(entity.id.clone());
        }
    }

    hits
}

fn entity_center(entity: &omni_map::Entity) -> Option<DVec3> {
    if entity.is_brush_entity() {
        let mut mn = DVec3::splat(f64::INFINITY);
        let mut mx = DVec3::splat(f64::NEG_INFINITY);
        let mut any = false;
        for b in &entity.blocks {
            if let Ok(bb) = b.bounds() {
                mn = mn.min(bb.min);
                mx = mx.max(bb.max);
                any = true;
            }
        }
        if any {
            return Some((mn + mx) * 0.5);
        }
    }
    let origin = entity.origin()?;
    let (lmin, lmax) = entity_local_bounds(&entity.classname);
    Some(origin + (lmin + lmax) * 0.5)
}

/// Closest `(ray_t, distance)` from a unit `ray` (`t >= 0`) to a 3D point `pt`.
pub(crate) fn ray_point_closest(unit_ray: Ray, pt: DVec3) -> Option<(f64, f64)> {
    let rel = pt - unit_ray.origin;
    let t = rel.dot(unit_ray.dir);
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    let closest = unit_ray.origin + unit_ray.dir * t;
    Some((t, closest.distance(pt)))
}

#[inline]
fn point_in_rect(p: [f64; 2], min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> bool {
    p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y
}

fn ray_plane_square_t(
    ray: Ray,
    origin: DVec3,
    u: DVec3,
    v: DVec3,
    normal: DVec3,
    p0: f64,
    p1: f64,
) -> Option<f64> {
    let denom = ray.dir.dot(normal);
    if denom.abs() < GRAZING_PLANE_SIN {
        return None;
    }
    let t = (origin - ray.origin).dot(normal) / denom;
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    let rel = ray.at(t) - origin;
    let cu = rel.dot(u);
    let cv = rel.dot(v);
    if cu >= p0 && cu <= p1 && cv >= p0 && cv <= p1 {
        Some(t)
    } else {
        None
    }
}

/// Returns `(ray_t, distance)` for the closest approach between unit `ray` (`t >= 0`) and
/// finite segment `[seg_a, seg_b]`.
fn ray_segment_closest(ray: Ray, seg_a: DVec3, seg_b: DVec3) -> Option<(f64, f64)> {
    let d1 = ray.dir;
    let d2 = seg_b - seg_a;
    let r = ray.origin - seg_a;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    if a <= 1e-12 || e <= 1e-12 {
        return None;
    }
    let f = d2.dot(r);
    let c = d1.dot(r);
    let b = d1.dot(d2);
    let denom = a * e - b * b;

    let s = if denom > 1e-12 {
        ((a * f - b * c) / denom).clamp(0.0, 1.0)
    } else {
        return None;
    };
    let t = (b * s - c) / a;
    if !t.is_finite() || t < 0.0 {
        return None;
    }

    let p_ray = ray.origin + d1 * t;
    let p_seg = seg_a + d2 * s;
    Some((t, p_ray.distance(p_seg)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viewport::ViewKind;
    use omni_map::{Block, Entity};

    #[test]
    fn picks_move_gizmo_axes_and_plane_squares_precisely() {
        let origin = DVec3::new(64.0, 64.0, 32.0);
        let r = 64.0;
        let cam = Camera::new_ortho(ViewKind::TopXY, origin, 200.0);

        // Hit +X stem
        let ray_x = Ray {
            origin: origin + DVec3::new(r * 0.65, 0.0, 200.0),
            dir: -DVec3::Z,
        };
        assert_eq!(pick_move_gizmo(ray_x, origin, r), Some(GizmoHandle::AxisX));

        // Hit +Y stem
        let ray_y = Ray {
            origin: origin + DVec3::new(0.0, r * 0.65, 200.0),
            dir: -DVec3::Z,
        };
        assert_eq!(pick_move_gizmo(ray_y, origin, r), Some(GizmoHandle::AxisY));

        // Hit XY corner square
        let ray_xy = Ray {
            origin: origin + DVec3::new(r * 0.34, r * 0.34, 200.0),
            dir: -DVec3::Z,
        };
        assert_eq!(
            pick_move_gizmo(ray_xy, origin, r),
            Some(GizmoHandle::PlaneXY)
        );

        // Hit +Z stem from FrontXZ
        let ray_z = Ray {
            origin: origin + DVec3::new(0.0, -200.0, r * 0.65),
            dir: DVec3::Y,
        };
        assert_eq!(pick_move_gizmo(ray_z, origin, r), Some(GizmoHandle::AxisZ));

        // Miss far away
        let ray_miss = cam.screen_ray(0.02, 0.02, 1.0);
        assert_eq!(pick_move_gizmo(ray_miss, origin, r), None);

        // TopXY looking directly at gizmo origin picks CenterFree hub (never out-of-plane AxisZ!)
        let ray_center = cam.screen_ray(0.5, 0.5, 1.0);
        assert_eq!(
            pick_move_gizmo(ray_center, origin, r),
            Some(GizmoHandle::CenterFree)
        );
        assert!(!pick_face_pull_gizmo(ray_center, origin, DVec3::Z, r));

        // Gizmo behind a Perspective3D camera must NEVER register a hit
        let mut persp = Camera::default_for(ViewKind::Perspective3D);
        persp.look_at(DVec3::new(0.0, 0.0, 64.0), DVec3::new(256.0, 0.0, 64.0));
        let behind_origin = DVec3::new(-4.0, 0.0, 64.0);
        let forward_ray = persp.screen_ray(0.5, 0.5, 1.0);
        assert_eq!(pick_move_gizmo(forward_ray, behind_origin, r), None);
        assert!(!pick_face_pull_gizmo(
            forward_ray,
            behind_origin,
            DVec3::Z,
            r
        ));
    }

    #[test]
    fn projects_world_to_norm_inverse_of_screen_ray_and_marquee_picks() {
        let mut cam = Camera::default_for(ViewKind::Perspective3D);
        cam.look_at(
            DVec3::new(-300.0, -300.0, 220.0),
            DVec3::new(64.0, 64.0, 32.0),
        );
        let pt = DVec3::new(64.0, 64.0, 32.0);
        let norm = project_world_to_norm(&cam, pt, 16.0 / 9.0).expect("projected");
        assert!((norm[0] - 0.5).abs() < 1e-6);
        assert!((norm[1] - 0.5).abs() < 1e-6);

        let mut map = Map::new();
        map.blocks.push(
            Block::from_aabb(
                "b1",
                DVec3::ZERO,
                DVec3::splat(64.0),
                "DEV/DEV_MEASUREWALL01A",
            )
            .unwrap(),
        );
        map.blocks.push(
            Block::from_aabb(
                "b2",
                DVec3::new(128.0, 0.0, 0.0),
                DVec3::new(192.0, 64.0, 64.0),
                "DEV/DEV_MEASUREWALL01A",
            )
            .unwrap(),
        );
        map.entities
            .push(Entity::point("e1", "light").with_property("origin", "64 64 64"));

        let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(64.0, 32.0, 0.0), 256.0);
        let all = pick_marquee_ids(&map, &BTreeSet::new(), &top, 1.0, [0.1, 0.1], [0.9, 0.9]);
        assert_eq!(all, vec!["b1", "b2", "e1"]);

        // Narrow marquee covering only b1 (center x=32 is left of camera x=64 -> norm_x < 0.5)
        let left_only =
            pick_marquee_ids(&map, &BTreeSet::new(), &top, 1.0, [0.35, 0.4], [0.49, 0.6]);
        assert_eq!(left_only, vec!["b1"]);
    }
}
