//! Face-Edit-Sheet UV alignment, rotation, justification, seamless edge-wrapping (`Alt+RMB`),
//! planar projection (`Shift+Alt+RMB`), and Texture/Scale Lock (`TL`/`SL`) helpers (`Paket 4.1c`).

use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::error::GeometryError;
use crate::geometry::{DEFAULT_UV_SCALE, UvAxis};
use crate::model::{Block, Face};

const MIN_SCALE_EPS: f64 = 1e-6;
const MIN_SPAN_EPS: f64 = 1e-6;
const MIN_LOCK_SPAN_EPS: f64 = 1e-3;
const PLANAR_NON_COLLINEAR_EPS: f64 = 0.05;
const PARALLEL_CROSS_EPS: f64 = 1e-6;
const HORIZONTAL_NORMAL_Z_EPS: f64 = 0.999;

/// Texture projection alignment basis for a face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvAlignMode {
    /// Hammer world-aligned axes selected from the dominant normal component.
    World,
    /// Orthonormal tangent axes lying strictly in the face plane.
    Face,
}

/// Hammer Face-Edit-Sheet UV justification mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JustifyMode {
    Left,
    Right,
    Top,
    Bottom,
    Center,
    Fit,
}

/// Aligns a face's UV projection axes to either [`UvAlignMode::World`] or [`UvAlignMode::Face`],
/// preserving scale and offset and resetting `rotation` to `0.0`.
pub fn align_face_uv(face: &mut Face, mode: UvAlignMode) {
    let Ok(unit_n) = face.plane.normalized_normal() else {
        return;
    };
    let (u_dir, v_dir) = match mode {
        UvAlignMode::World => {
            let (u, v) = UvAxis::world_aligned(unit_n);
            (u.axis, v.axis)
        }
        UvAlignMode::Face => {
            let Some(pair) = face_tangent_pair(unit_n) else {
                return;
            };
            pair
        }
    };
    face.u_axis.axis = u_dir;
    face.v_axis.axis = v_dir;
    face.rotation = 0.0;
}

/// Sets `face.rotation` to `angle_deg` and rotates the base (`World` or `Face`-aligned) axes
/// around their projection normal via `glam::DQuat::from_axis_angle` (`libm`).
pub fn rotate_face_uv(face: &mut Face, angle_deg: f64, face_align: bool) {
    if !angle_deg.is_finite() {
        return;
    }
    let Ok(unit_n) = face.plane.normalized_normal() else {
        return;
    };
    let (base_u, base_v) = if face_align {
        let Some(pair) = face_tangent_pair(unit_n) else {
            return;
        };
        pair
    } else {
        let (u, v) = UvAxis::world_aligned(unit_n);
        (u.axis, v.axis)
    };
    let proj_normal = base_u.cross(base_v).normalize_or_zero();
    if proj_normal.length_squared() < 0.5 {
        return;
    }
    let quat = DQuat::from_axis_angle(proj_normal, angle_deg.to_radians());
    let rot_u = (quat * base_u).normalize_or_zero();
    let rot_v = (quat * base_v).normalize_or_zero();
    if rot_u.length_squared() > 0.5 && rot_v.length_squared() > 0.5 {
        face.u_axis.axis = rot_u;
        face.v_axis.axis = rot_v;
        face.rotation = angle_deg;
    }
}

/// Rotates the face's existing `(u_axis, v_axis)` tangent basis by `angle_deg - face.rotation`
/// around `u_axis × v_axis`, preserving Face-aligned or `Alt+RMB` wrapped orientations.
/// Falls back to [`rotate_face_uv`] with world alignment only if the existing axes are degenerate.
pub fn rotate_face_uv_preserve(face: &mut Face, angle_deg: f64) {
    if !angle_deg.is_finite() {
        return;
    }
    let (u, v) = (face.u_axis.axis, face.v_axis.axis);
    let proj_n = if u.is_finite() && v.is_finite() {
        u.cross(v).normalize_or_zero()
    } else {
        DVec3::ZERO
    };
    let delta_deg = angle_deg - face.rotation;
    if proj_n.length_squared() < 0.5 || !delta_deg.is_finite() {
        rotate_face_uv(face, angle_deg, false);
        return;
    }
    let quat = DQuat::from_axis_angle(proj_n, delta_deg.to_radians());
    let rot_u = (quat * u).normalize_or_zero();
    let rot_v = (quat * v).normalize_or_zero();
    if rot_u.length_squared() > 0.5 && rot_v.length_squared() > 0.5 {
        face.u_axis.axis = rot_u;
        face.v_axis.axis = rot_v;
        face.rotation = angle_deg;
    } else {
        rotate_face_uv(face, angle_deg, false);
    }
}

/// Evaluates normalized Valve-220 texture coordinates `[u, v]` for 3D point `pt`.
pub fn evaluate_face_uv(face: &Face, pt: DVec3, tex_size: [f64; 2]) -> [f64; 2] {
    let tex_w = sanitize_tex_dim(tex_size[0]);
    let tex_h = sanitize_tex_dim(tex_size[1]);
    [
        face.u_axis.project(pt) / tex_w,
        face.v_axis.project(pt) / tex_h,
    ]
}

/// Applies Hammer-style UV justification across one or more `(face, vertices)` pairs.
///
/// When `treat_as_one` is `true`, the combined bounds across all vertices are computed using the
/// first face's projection axes and scale, and applied consistently to every face.
pub fn justify_faces(
    faces_and_verts: &mut [(&mut Face, &[DVec3])],
    mode: JustifyMode,
    treat_as_one: bool,
    tex_size: [f64; 2],
) {
    if faces_and_verts.is_empty() {
        return;
    }
    let tex_w = sanitize_tex_dim(tex_size[0]);
    let tex_h = sanitize_tex_dim(tex_size[1]);

    if treat_as_one {
        let first = &faces_and_verts[0].0;
        let (u_dir, v_dir) = justify_axes(first, mode);
        let (s_u, s_v) = (
            sanitize_scale(first.u_axis.scale),
            sanitize_scale(first.v_axis.scale),
        );
        let all_verts = faces_and_verts.iter().flat_map(|(_, v)| v.iter().copied());
        let Some(bounds) = project_bounds(all_verts, u_dir, v_dir) else {
            return;
        };
        let (nu, nv) = compute_justified(mode, u_dir, v_dir, s_u, s_v, bounds, tex_w, tex_h);
        for (face, _) in faces_and_verts.iter_mut() {
            apply_optional_axes(face, nu, nv);
        }
        return;
    }

    for (face, verts) in faces_and_verts.iter_mut() {
        let (u_dir, v_dir) = justify_axes(face, mode);
        let (s_u, s_v) = (
            sanitize_scale(face.u_axis.scale),
            sanitize_scale(face.v_axis.scale),
        );
        let Some(bounds) = project_bounds(verts.iter().copied(), u_dir, v_dir) else {
            continue;
        };
        let (nu, nv) = compute_justified(mode, u_dir, v_dir, s_u, s_v, bounds, tex_w, tex_h);
        apply_optional_axes(face, nu, nv);
    }
}

/// Copies material, UV scales, and lightmap scale from `src` to `dst`, wrapping UVs seamlessly
/// across their shared edge (`planar == false`, Hammer `Alt+RMB`) or via planar projection
/// (`planar == true`, `Shift+Alt+RMB`, falling back to edge-wrap when collinear with `dst`).
pub fn wrap_face_uv_edge(
    src: &Face,
    dst: &mut Face,
    shared_anchor: Option<DVec3>,
    planar: bool,
) -> Result<(), GeometryError> {
    let n1 = src.plane.normalized_normal()?;
    let n2 = dst.plane.normalized_normal()?;
    let s_u = sanitize_scale(src.u_axis.scale);
    let s_v = sanitize_scale(src.v_axis.scale);

    dst.material = src.material.clone();
    dst.u_axis.scale = s_u;
    dst.v_axis.scale = s_v;
    dst.lightmap_scale = src.lightmap_scale;

    if planar {
        let valid_axes = src.u_axis.axis.is_finite()
            && src.v_axis.axis.is_finite()
            && src.u_axis.axis.length_squared() > 1e-12
            && src.v_axis.axis.length_squared() > 1e-12;
        if valid_axes
            && src.u_axis.axis.cross(src.v_axis.axis).dot(n2).abs() > PLANAR_NON_COLLINEAR_EPS
        {
            dst.u_axis = src.u_axis;
            dst.v_axis = src.v_axis;
            dst.u_axis.scale = s_u;
            dst.v_axis.scale = s_v;
            dst.rotation = src.rotation;
            return Ok(());
        }
    }

    let cross = n1.cross(n2);
    let cross_len = cross.length();
    let dot = n1.dot(n2);

    let quat = if cross_len > PARALLEL_CROSS_EPS {
        let axis = cross / cross_len;
        // DVec2::to_angle uses glam's libm-backed atan2 (no std::f64::atan2).
        let angle = DVec2::new(dot, cross_len).to_angle();
        DQuat::from_axis_angle(axis, angle)
    } else if dot < -HORIZONTAL_NORMAL_Z_EPS {
        let rot_axis = if src.v_axis.axis.is_finite()
            && src.v_axis.axis.cross(n1).length() > PARALLEL_CROSS_EPS
        {
            src.v_axis.axis.normalize()
        } else {
            src.plane.tangent_basis()?.1
        };
        DQuat::from_axis_angle(rot_axis, PI)
    } else {
        DQuat::IDENTITY
    };

    let dst_u_axis = quat * src.u_axis.axis;
    let dst_v_axis = quat * src.v_axis.axis;

    let anchor = match shared_anchor {
        Some(pt) if pt.is_finite() => pt,
        _ if cross_len > PARALLEL_CROSS_EPS => {
            let d1 = src.plane.distance;
            let d2 = dst.plane.distance;
            ((d1 * n2 - d2 * n1).cross(cross)) / (cross_len * cross_len)
        }
        _ => 0.5 * (n1 * src.plane.distance + n2 * dst.plane.distance),
    };

    let u_offset = src.u_axis.offset + (anchor.dot(src.u_axis.axis) - anchor.dot(dst_u_axis)) / s_u;
    let v_offset = src.v_axis.offset + (anchor.dot(src.v_axis.axis) - anchor.dot(dst_v_axis)) / s_v;

    dst.u_axis = UvAxis::new(dst_u_axis, u_offset, s_u);
    dst.v_axis = UvAxis::new(dst_v_axis, v_offset, s_v);
    dst.rotation = src.rotation;
    Ok(())
}

/// Translates `block` by `delta`, optionally locking every face's UV offset so the texture
/// moves rigidly with the block geometry (`TL`).
pub fn translate_block_with_texture_lock(
    block: &mut Block,
    delta: DVec3,
    texture_lock: bool,
) -> Result<(), GeometryError> {
    if !delta.is_finite() {
        return Err(GeometryError::DegenerateBounds);
    }
    block.translate(delta);
    if texture_lock {
        for face in &mut block.faces {
            let s_u = sanitize_scale(face.u_axis.scale);
            let s_v = sanitize_scale(face.v_axis.scale);
            face.u_axis.offset -= delta.dot(face.u_axis.axis) / s_u;
            face.v_axis.offset -= delta.dot(face.v_axis.axis) / s_v;
        }
    }
    Ok(())
}

/// Extrudes `face_idx` by `delta`, applying optional Texture Lock (`TL`) on the moved face and
/// Scale Lock (`SL`) on adjacent side faces whose span changes along the extrusion axis.
pub fn extrude_face_with_locks(
    block: &mut Block,
    face_idx: usize,
    delta: f64,
    texture_lock: bool,
    scale_lock: bool,
) -> Result<(), GeometryError> {
    if face_idx >= block.faces.len() {
        return Err(GeometryError::InvalidFaceIndex {
            index: face_idx,
            face_count: block.faces.len(),
        });
    }
    if !delta.is_finite() {
        return Err(GeometryError::DegeneratePlane);
    }
    let extrude_n = block.faces[face_idx].plane.normalized_normal()?;
    let pre_rec = if scale_lock {
        Some(block.reconstruct()?)
    } else {
        None
    };

    block.extrude_face(face_idx, delta)?;

    if texture_lock {
        let shift = extrude_n * delta;
        let face = &mut block.faces[face_idx];
        let s_u = sanitize_scale(face.u_axis.scale);
        let s_v = sanitize_scale(face.v_axis.scale);
        face.u_axis.offset -= shift.dot(face.u_axis.axis) / s_u;
        face.v_axis.offset -= shift.dot(face.v_axis.axis) / s_v;
    }

    if let Some(pre) = pre_rec {
        let post = block.reconstruct()?;
        for old_rf in &pre.faces {
            if old_rf.face_index == face_idx
                || old_rf.normal_out.dot(extrude_n).abs() > HORIZONTAL_NORMAL_Z_EPS
            {
                continue;
            }
            let Some(new_rf) = post
                .faces
                .iter()
                .find(|f| f.face_index == old_rf.face_index)
            else {
                continue;
            };
            let Some((old_lo, old_hi)) = axis_range(&old_rf.vertices, extrude_n) else {
                continue;
            };
            let Some((new_lo, new_hi)) = axis_range(&new_rf.vertices, extrude_n) else {
                continue;
            };
            let old_span = old_hi - old_lo;
            let new_span = new_hi - new_lo;
            if old_span <= MIN_LOCK_SPAN_EPS
                || new_span <= MIN_LOCK_SPAN_EPS
                || (new_span - old_span).abs() <= MIN_SPAN_EPS
            {
                continue;
            }
            let face = &mut block.faces[old_rf.face_index];
            rescale_axis_to_match_span(&mut face.u_axis, &old_rf.vertices, &new_rf.vertices);
            rescale_axis_to_match_span(&mut face.v_axis, &old_rf.vertices, &new_rf.vertices);
        }
    }

    Ok(())
}

/// Orthonormal tangent pair strictly lying in the face plane with `v_dir` pointing downward
/// (`v_dir.z < 0` on sloped/vertical faces, `-Y` on `+Z` floors) matching Valve220.
pub(crate) fn face_tangent_pair(unit_n: DVec3) -> Option<(DVec3, DVec3)> {
    let raw_u = if unit_n.z.abs() < HORIZONTAL_NORMAL_Z_EPS {
        DVec3::Z.cross(unit_n)
    } else {
        DVec3::X - unit_n * unit_n.x
    };
    let u_len = raw_u.length();
    if !u_len.is_finite() || u_len < 1e-9 {
        return None;
    }
    let u_dir = raw_u / u_len;
    let v_dir = u_dir.cross(unit_n).normalize_or_zero();
    if v_dir.length_squared() < 0.5 {
        return None;
    }
    Some((u_dir, v_dir))
}

fn apply_optional_axes(face: &mut Face, u_axis: Option<UvAxis>, v_axis: Option<UvAxis>) {
    if let Some(u) = u_axis {
        face.u_axis = u;
    }
    if let Some(v) = v_axis {
        face.v_axis = v;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_justified(
    mode: JustifyMode,
    u_dir: DVec3,
    v_dir: DVec3,
    s_u: f64,
    s_v: f64,
    bounds: (f64, f64, f64, f64),
    tex_w: f64,
    tex_h: f64,
) -> (Option<UvAxis>, Option<UvAxis>) {
    let (u_min, u_max, v_min, v_max) = bounds;
    let (tu_min, tu_max) = ordered_scaled(u_min, u_max, s_u);
    let (tv_min, tv_max) = ordered_scaled(v_min, v_max, s_v);
    match mode {
        JustifyMode::Left => (Some(UvAxis::new(u_dir, -tu_min, s_u)), None),
        JustifyMode::Right => (Some(UvAxis::new(u_dir, tex_w - tu_max, s_u)), None),
        JustifyMode::Top => (None, Some(UvAxis::new(v_dir, -tv_min, s_v))),
        JustifyMode::Bottom => (None, Some(UvAxis::new(v_dir, tex_h - tv_max, s_v))),
        JustifyMode::Center => (
            Some(UvAxis::new(u_dir, 0.5 * (tex_w - tu_min - tu_max), s_u)),
            Some(UvAxis::new(v_dir, 0.5 * (tex_h - tv_min - tv_max), s_v)),
        ),
        JustifyMode::Fit => (
            fit_axis(u_dir, u_min, u_max, tex_w),
            fit_axis(v_dir, v_min, v_max, tex_h),
        ),
    }
}

fn fit_axis(dir: DVec3, min_p: f64, max_p: f64, tex_dim: f64) -> Option<UvAxis> {
    let span = max_p - min_p;
    if span <= MIN_SPAN_EPS {
        return None;
    }
    let scale = span / tex_dim;
    Some(UvAxis::new(dir, -min_p / scale, scale))
}

/// "Fit" shows a picture once, so it must not come out mirrored. The other modes only shift.
fn justify_axes(face: &Face, mode: JustifyMode) -> (DVec3, DVec3) {
    let (u_dir, v_dir) = normalized_face_axes(face);
    if matches!(mode, JustifyMode::Fit) {
        (
            crate::ops::readable_u_dir(face.plane.normal, u_dir, v_dir),
            v_dir,
        )
    } else {
        (u_dir, v_dir)
    }
}

pub(crate) fn normalized_face_axes(face: &Face) -> (DVec3, DVec3) {
    let (fu, fv) = UvAxis::world_aligned(face.plane.normal);
    let pick = |axis: DVec3, fb: DVec3| {
        if axis.is_finite() && axis.length_squared() > 1e-12 {
            axis.normalize()
        } else {
            fb
        }
    };
    (
        pick(face.u_axis.axis, fu.axis),
        pick(face.v_axis.axis, fv.axis),
    )
}

pub(crate) fn project_bounds(
    verts: impl Iterator<Item = DVec3>,
    u_dir: DVec3,
    v_dir: DVec3,
) -> Option<(f64, f64, f64, f64)> {
    let (mut u0, mut u1, mut v0, mut v1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for pt in verts.filter(|p| p.is_finite()) {
        let (up, vp) = (pt.dot(u_dir), pt.dot(v_dir));
        u0 = u0.min(up);
        u1 = u1.max(up);
        v0 = v0.min(vp);
        v1 = v1.max(vp);
    }
    u0.is_finite().then_some((u0, u1, v0, v1))
}

fn axis_range(verts: &[DVec3], axis: DVec3) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for pt in verts.iter().copied().filter(|p| p.is_finite()) {
        let d = pt.dot(axis);
        lo = lo.min(d);
        hi = hi.max(d);
    }
    lo.is_finite().then_some((lo, hi))
}

fn rescale_axis_to_match_span(axis: &mut UvAxis, old_verts: &[DVec3], new_verts: &[DVec3]) {
    if !axis.axis.is_finite() || axis.axis.length_squared() <= 1e-12 {
        return;
    }
    let Some((old_lo, old_hi)) = axis_range(old_verts, axis.axis) else {
        return;
    };
    let Some((new_lo, new_hi)) = axis_range(new_verts, axis.axis) else {
        return;
    };
    let old_span = old_hi - old_lo;
    let new_span = new_hi - new_lo;
    if old_span <= MIN_LOCK_SPAN_EPS
        || new_span <= MIN_LOCK_SPAN_EPS
        || (new_span - old_span).abs() <= MIN_SPAN_EPS
    {
        return;
    }
    let old_s = sanitize_scale(axis.scale);
    let old_tex_lo = old_lo / old_s + axis.offset;
    let new_s = old_s * (new_span / old_span);
    if new_s.is_finite() && new_s.abs() > MIN_SCALE_EPS {
        axis.scale = new_s;
        axis.offset = old_tex_lo - new_lo / new_s;
    }
}

fn ordered_scaled(lo: f64, hi: f64, scale: f64) -> (f64, f64) {
    let a = lo / scale;
    let b = hi / scale;
    (a.min(b), a.max(b))
}

pub(crate) fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale.abs() > MIN_SCALE_EPS {
        scale
    } else {
        DEFAULT_UV_SCALE
    }
}

pub(crate) fn sanitize_tex_dim(dim: f64) -> f64 {
    if dim.is_finite() && dim > MIN_SCALE_EPS {
        dim
    } else {
        1.0
    }
}
