use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{DQuat, DVec2, DVec3};

use crate::error::GeometryError;
use crate::geometry::{PLANE_NORMAL_EPS, Plane, UvAxis};
use crate::model::{Block, Entity, Face, Map, format_origin};
use crate::overlay_frame::transform_overlay_basis;

const MIN_FIT_SPAN: f64 = 1e-6;

/// Untouched world-aligned axes show pictures and lettering mirrored on west, north and bottom
/// faces. A fitted picture has to read correctly, so turn `u` around there. Axes the mapper
/// changed on purpose stay as they are.
pub(crate) fn readable_u_dir(normal: DVec3, u_dir: DVec3, v_dir: DVec3) -> DVec3 {
    let (base_u, base_v) = UvAxis::world_aligned(normal);
    let untouched = u_dir.dot(base_u.axis) > 0.999_999 && v_dir.dot(base_v.axis) > 0.999_999;
    if untouched && u_dir.cross(v_dir).dot(normal) > 0.0 {
        -u_dir
    } else {
        u_dir
    }
}

impl Face {
    /// Fits the texture cleanly once (`[0..1]` UV range) across the projected face vertices.
    pub fn fit_texture(&mut self, vertices: &[DVec3], tex_w: f64, tex_h: f64) {
        if vertices.is_empty() || !tex_w.is_finite() || !tex_h.is_finite() {
            return;
        }
        if self.u_axis.axis.length_squared() <= 1e-12 || self.v_axis.axis.length_squared() <= 1e-12
        {
            let (u, v) = UvAxis::world_aligned(self.plane.normal);
            self.u_axis.axis = u.axis;
            self.v_axis.axis = v.axis;
        }

        let v_dir = self.v_axis.axis.normalize();
        let u_dir = readable_u_dir(self.plane.normal, self.u_axis.axis.normalize(), v_dir);
        self.u_axis.axis = u_dir;
        self.v_axis.axis = v_dir;

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &pt in vertices {
            if !pt.is_finite() {
                continue;
            }
            let up = pt.dot(u_dir);
            let vp = pt.dot(v_dir);
            u_min = u_min.min(up);
            u_max = u_max.max(up);
            v_min = v_min.min(vp);
            v_max = v_max.max(vp);
        }

        let u_span = u_max - u_min;
        if u_span > MIN_FIT_SPAN && tex_w > MIN_FIT_SPAN {
            let scale = u_span / tex_w;
            self.u_axis.scale = scale;
            self.u_axis.offset = -u_min / scale;
        }
        let v_span = v_max - v_min;
        if v_span > MIN_FIT_SPAN && tex_h > MIN_FIT_SPAN {
            let scale = v_span / tex_h;
            self.v_axis.scale = scale;
            self.v_axis.offset = -v_min / scale;
        }
    }

    /// Sets the Hammer World-Aligned face texture rotation angle in degrees, rotating `(u_axis, v_axis)`
    /// around the world projection-plane normal `base_u × base_v` using `glam` (`libm`).
    pub fn set_texture_rotation(&mut self, angle_deg: f64) {
        if !angle_deg.is_finite() {
            return;
        }
        self.rotation = angle_deg;
        let Ok(unit_n) = self.plane.normalized_normal() else {
            return;
        };
        let (base_u, base_v) = UvAxis::world_aligned(unit_n);
        let proj_normal = base_u.axis.cross(base_v.axis).normalize_or_zero();
        if proj_normal.length_squared() < 0.5 {
            return;
        }
        let quat = DQuat::from_axis_angle(proj_normal, angle_deg.to_radians());
        let rot_u = (quat * base_u.axis).normalize_or_zero();
        let rot_v = (quat * base_v.axis).normalize_or_zero();
        if rot_u.length_squared() > 0.5 && rot_v.length_squared() > 0.5 {
            self.u_axis.axis = rot_u;
            self.v_axis.axis = rot_v;
        }
    }
}

impl Block {
    /// Rotates the block around `pivot` about `axis` by `angle_deg` degrees using `glam` (`libm`).
    pub fn rotate_around(
        &mut self,
        pivot: DVec3,
        axis: DVec3,
        angle_deg: f64,
    ) -> Result<(), GeometryError> {
        if !pivot.is_finite() || !axis.is_finite() || !angle_deg.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let axis_len = axis.length();
        if !axis_len.is_finite() || axis_len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let quat = DQuat::from_axis_angle(axis / axis_len, angle_deg.to_radians());
        let is_cardinal_90 = (angle_deg / 90.0 - (angle_deg / 90.0).round()).abs() < 1e-9
            && (axis / axis_len).abs().max_element() > 1.0 - 1e-9;
        let mut candidate = self.clone();
        for face in &mut candidate.faces {
            face.plane.rotate_around(pivot, quat);
            if is_cardinal_90 {
                let clean = |v: f64| {
                    if v.abs() < 1e-12 {
                        0.0
                    } else if (v.abs() - 1.0).abs() < 1e-12 {
                        v.signum()
                    } else {
                        v
                    }
                };
                face.plane.normal = DVec3::new(
                    clean(face.plane.normal.x),
                    clean(face.plane.normal.y),
                    clean(face.plane.normal.z),
                )
                .normalize_or_zero();
                let rounded_d = face.plane.distance.round();
                if (face.plane.distance - rounded_d).abs() < 1e-9 {
                    face.plane.distance = if rounded_d == 0.0 { 0.0 } else { rounded_d };
                }
            }
            let old_u = face.u_axis.axis;
            let old_v = face.v_axis.axis;
            face.u_axis.rotate_by(quat);
            face.v_axis.rotate_by(quat);
            if face.u_axis.scale.abs() > 1e-6 {
                face.u_axis.offset +=
                    (pivot.dot(old_u) - pivot.dot(face.u_axis.axis)) / face.u_axis.scale;
            }
            if face.v_axis.scale.abs() > 1e-6 {
                face.v_axis.offset +=
                    (pivot.dot(old_v) - pivot.dot(face.v_axis.axis)) / face.v_axis.scale;
            }
            if let Some(disp) = &mut face.displacement {
                Arc::make_mut(disp).rotate(pivot, quat);
            }
        }
        let metrics = candidate.validate()?;
        if metrics.is_micro {
            return Err(GeometryError::MicroSolid);
        }
        *self = candidate;
        Ok(())
    }

    /// Moves face `face_idx` outward (`delta > 0`) or inward (`delta < 0`) along its outward normal,
    /// rejecting inversions or `< 1 HU` micro-slivers without mutating `self` on failure.
    pub fn extrude_face(&mut self, face_idx: usize, delta: f64) -> Result<(), GeometryError> {
        if face_idx >= self.faces.len() {
            return Err(GeometryError::InvalidFaceIndex {
                index: face_idx,
                face_count: self.faces.len(),
            });
        }
        if !delta.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let mut candidate = self.clone();
        candidate.faces[face_idx].plane.distance += delta;
        let metrics = candidate.validate()?;
        if metrics.is_micro {
            return Err(GeometryError::MicroSolid);
        }
        *self = candidate;
        Ok(())
    }

    /// Clips this convex block against an oblique half-space `plane` (keeping the interior side
    /// `plane.normal.dot(x) <= plane.distance`), pruning faces eliminated by the cut and rejecting
    /// empty, open, or `< 1 HU` micro-sliver results.
    pub fn clip_by_plane(
        &mut self,
        plane: Plane,
        cap_material: impl Into<String>,
    ) -> Result<(), GeometryError> {
        let unit = plane.normalized_normal()?;
        let normalized_plane = Plane {
            normal: unit,
            distance: plane.distance,
        };
        let mut candidate = self.clone();
        candidate
            .faces
            .push(Face::new(normalized_plane, cap_material));

        let rec = candidate.reconstruct()?;
        let surviving: BTreeSet<usize> = rec.faces.iter().map(|f| f.face_index).collect();
        let mut pruned = Vec::with_capacity(surviving.len());
        for (idx, face) in candidate.faces.into_iter().enumerate() {
            if surviving.contains(&idx) {
                pruned.push(face);
            }
        }
        candidate.faces = pruned;

        let metrics = candidate.validate()?;
        if metrics.is_micro {
            return Err(GeometryError::MicroSolid);
        }
        *self = candidate;
        Ok(())
    }
}

impl Entity {
    /// Rotates this entity around `pivot` about the Z axis by `yaw_deg` degrees (`libm`-backed).
    ///
    /// Point entities rotate their `"origin"` and update `"angles"` yaw; brush entities rotate all
    /// owned blocks (and `"origin"` if set).
    pub fn rotate_around(&mut self, pivot: DVec3, yaw_deg: f64) -> Result<(), GeometryError> {
        if !pivot.is_finite() || !yaw_deg.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let quat = DQuat::from_axis_angle(DVec3::Z, yaw_deg.to_radians());
        let mut candidate = self.clone();

        if let Some(origin) = candidate.origin() {
            let rotated = pivot + quat * (origin - pivot);
            set_prop_ci(&mut candidate.properties, "origin", format_origin(rotated));
        }
        let is_overlay = candidate.classname.eq_ignore_ascii_case("info_overlay");
        if is_overlay {
            transform_overlay_basis(
                &mut candidate.properties,
                |p| pivot + quat * (p - pivot),
                |v| quat * v,
            );
        }

        if (candidate.blocks.is_empty() && !is_overlay)
            || get_prop_ci(&candidate.properties, "angles").is_some()
        {
            let (pitch, yaw, roll) = parse_angles(get_prop_ci(&candidate.properties, "angles"));
            let next_yaw = (yaw + yaw_deg).rem_euclid(360.0);
            set_prop_ci(
                &mut candidate.properties,
                "angles",
                format_origin(DVec3::new(pitch, next_yaw, roll)),
            );
        }
        if let Some(raw_md) = get_prop_ci(&candidate.properties, "movedir") {
            let (p, y, r) = parse_angles(Some(raw_md));
            let cur_q = source_angles_to_quat(p, y, r);
            let (np, ny, nr) = quat_to_source_angles((quat * cur_q).normalize());
            set_prop_ci(
                &mut candidate.properties,
                "movedir",
                format_origin(DVec3::new(np, ny, nr)),
            );
        }

        for block in &mut candidate.blocks {
            block.rotate_around(pivot, DVec3::Z, yaw_deg)?;
        }

        *self = candidate;
        Ok(())
    }

    /// Rotates this entity around `pivot` about an arbitrary 3D `axis` by `angle_deg` degrees,
    /// updating `"origin"`, Source `"angles"` `(pitch, yaw, roll)`, and any owned brush blocks.
    pub fn rotate_around_axis(
        &mut self,
        pivot: DVec3,
        axis: DVec3,
        angle_deg: f64,
    ) -> Result<(), GeometryError> {
        if !pivot.is_finite() || !axis.is_finite() || !angle_deg.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let axis_len = axis.length();
        if !axis_len.is_finite() || axis_len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let unit = axis / axis_len;
        if unit.x.abs() < 1e-6 && unit.y.abs() < 1e-6 {
            return self.rotate_around(pivot, angle_deg * unit.z.signum());
        }

        let quat = DQuat::from_axis_angle(unit, angle_deg.to_radians());
        let mut candidate = self.clone();

        if let Some(origin) = candidate.origin() {
            let rotated = pivot + quat * (origin - pivot);
            set_prop_ci(&mut candidate.properties, "origin", format_origin(rotated));
        }
        let is_overlay = candidate.classname.eq_ignore_ascii_case("info_overlay");
        if is_overlay {
            transform_overlay_basis(
                &mut candidate.properties,
                |p| pivot + quat * (p - pivot),
                |v| quat * v,
            );
        }

        if (candidate.blocks.is_empty() && !is_overlay)
            || get_prop_ci(&candidate.properties, "angles").is_some()
        {
            let (p, y, r) = parse_angles(get_prop_ci(&candidate.properties, "angles"));
            let cur_q = source_angles_to_quat(p, y, r);
            let next_q = (quat * cur_q).normalize();
            let (np, ny, nr) = quat_to_source_angles(next_q);
            set_prop_ci(
                &mut candidate.properties,
                "angles",
                format_origin(DVec3::new(np, ny, nr)),
            );
        }
        if let Some(raw_md) = get_prop_ci(&candidate.properties, "movedir") {
            let (p, y, r) = parse_angles(Some(raw_md));
            let cur_q = source_angles_to_quat(p, y, r);
            let (np, ny, nr) = quat_to_source_angles((quat * cur_q).normalize());
            set_prop_ci(
                &mut candidate.properties,
                "movedir",
                format_origin(DVec3::new(np, ny, nr)),
            );
        }

        for block in &mut candidate.blocks {
            block.rotate_around(pivot, unit, angle_deg)?;
        }

        *self = candidate;
        Ok(())
    }

    /// Mirrors this entity across the plane through `pivot` with normal `axis`, reflecting
    /// `"origin"`, Source `"angles"` / `"movedir"`, and any owned brush blocks.
    pub fn flip_around(&mut self, pivot: DVec3, axis: DVec3) -> Result<(), GeometryError> {
        if !pivot.is_finite() || !axis.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let len = axis.length();
        if !len.is_finite() || len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let unit = axis / len;
        let reflect_dir = |v: DVec3| v - unit * (2.0 * v.dot(unit));

        let mut candidate = self.clone();
        if let Some(origin) = candidate.origin() {
            let reflected = pivot + reflect_dir(origin - pivot);
            set_prop_ci(
                &mut candidate.properties,
                "origin",
                format_origin(reflected),
            );
        }
        let is_overlay = candidate.classname.eq_ignore_ascii_case("info_overlay");
        if is_overlay {
            transform_overlay_basis(
                &mut candidate.properties,
                |p| pivot + reflect_dir(p - pivot),
                reflect_dir,
            );
        }
        if (candidate.blocks.is_empty() && !is_overlay)
            || get_prop_ci(&candidate.properties, "angles").is_some()
        {
            let (p, y, r) = parse_angles(get_prop_ci(&candidate.properties, "angles"));
            let (np, ny, nr) = reflect_source_angles(p, y, r, unit);
            set_prop_ci(
                &mut candidate.properties,
                "angles",
                format_origin(DVec3::new(np, ny, nr)),
            );
        }
        if let Some(raw_md) = get_prop_ci(&candidate.properties, "movedir") {
            let (p, y, r) = parse_angles(Some(raw_md));
            let (np, ny, nr) = reflect_source_angles(p, y, r, unit);
            set_prop_ci(
                &mut candidate.properties,
                "movedir",
                format_origin(DVec3::new(np, ny, nr)),
            );
        }
        for block in &mut candidate.blocks {
            block.flip_around(pivot, unit)?;
        }
        *self = candidate;
        Ok(())
    }
}

fn source_angles_to_quat(pitch_deg: f64, yaw_deg: f64, roll_deg: f64) -> DQuat {
    DQuat::from_axis_angle(DVec3::Z, yaw_deg.to_radians())
        * DQuat::from_axis_angle(DVec3::Y, pitch_deg.to_radians())
        * DQuat::from_axis_angle(DVec3::X, roll_deg.to_radians())
}

fn quat_to_source_angles(q: DQuat) -> (f64, f64, f64) {
    let fwd = (q * DVec3::X).normalize_or_zero();
    let left = (q * DVec3::Y).normalize_or_zero();
    basis_to_source_angles(fwd, left)
}

fn reflect_source_angles(
    pitch_deg: f64,
    yaw_deg: f64,
    roll_deg: f64,
    unit: DVec3,
) -> (f64, f64, f64) {
    let q = source_angles_to_quat(pitch_deg, yaw_deg, roll_deg);
    let reflect = |v: DVec3| v - unit * (2.0 * v.dot(unit));
    let fwd = reflect(q * DVec3::X).normalize_or_zero();
    // Negate reflected `left` to preserve right-handed orientation basis while mirroring heading.
    let left = (-reflect(q * DVec3::Y)).normalize_or_zero();
    basis_to_source_angles(fwd, left)
}

fn basis_to_source_angles(fwd: DVec3, left: DVec3) -> (f64, f64, f64) {
    let rad_to_deg = 180.0 / std::f64::consts::PI;
    let horiz = (fwd.x * fwd.x + fwd.y * fwd.y).sqrt();
    let pitch = DVec2::X.angle_to(DVec2::new(horiz, -fwd.z)) * rad_to_deg;
    let (yaw, roll) = if horiz > 1e-6 {
        let y = (DVec2::X.angle_to(DVec2::new(fwd.x, fwd.y)) * rad_to_deg).rem_euclid(360.0);
        let ref_left = DVec3::new(-fwd.y / horiz, fwd.x / horiz, 0.0);
        let ref_up = fwd.cross(ref_left);
        let r = DVec2::X.angle_to(DVec2::new(left.dot(ref_left), left.dot(ref_up))) * rad_to_deg;
        (y, r)
    } else {
        let y = (DVec2::X.angle_to(DVec2::new(left.y, -left.x)) * rad_to_deg).rem_euclid(360.0);
        (y, 0.0)
    };
    (pitch, yaw, roll)
}

fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, want: &str) -> Option<&'a String> {
    props.get(want).or_else(|| {
        props
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(want))
            .map(|(_, v)| v)
    })
}

fn set_prop_ci(props: &mut BTreeMap<String, String>, want: &str, val: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(want)).cloned() {
        props.insert(existing, val);
    } else {
        props.insert(want.to_owned(), val);
    }
}

fn parse_angles(raw: Option<&String>) -> (f64, f64, f64) {
    let Some(text) = raw else {
        return (0.0, 0.0, 0.0);
    };
    let mut parts = text.split_whitespace();
    let p = parts
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let y = parts
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let r = parts
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    (p, y, r)
}

impl Map {
    /// Returns `true` when any two world blocks, brush-entity child blocks, or entities share an
    /// editor `id`.
    pub fn has_duplicate_ids(&self) -> bool {
        let mut seen =
            std::collections::HashSet::with_capacity(self.blocks.len() + self.entities.len() * 2);
        for block in &self.blocks {
            if !seen.insert(block.id.as_str()) {
                return true;
            }
        }
        for entity in &self.entities {
            for block in &entity.blocks {
                if !seen.insert(block.id.as_str()) {
                    return true;
                }
            }
            if !seen.insert(entity.id.as_str()) {
                return true;
            }
        }
        false
    }

    /// Gives every world block, brush-entity child block, and entity a globally unique editor
    /// `id`. World blocks keep their existing IDs; colliding child blocks become `b-<id>` and
    /// colliding entities become `e-<id>` (with `-2`, `-3`, … if needed), while preserved VMF
    /// numeric IDs (`vmf_solid_id`, `vmf_entity_id`) stay untouched for lossless VMF export.
    /// Returns the number of renamed IDs (`0` when already unique).
    pub fn separate_duplicate_ids(&mut self) -> usize {
        let mut taken =
            std::collections::HashSet::with_capacity(self.blocks.len() + self.entities.len() * 2);
        let mut renamed = 0usize;
        let mut claim = |id: &mut String, kind: char| {
            if taken.insert(id.clone()) {
                return;
            }
            let mut n = 1usize;
            loop {
                let free = match n {
                    1 => format!("{kind}-{id}"),
                    _ => format!("{kind}-{id}-{n}"),
                };
                if taken.insert(free.clone()) {
                    *id = free;
                    renamed += 1;
                    return;
                }
                n += 1;
            }
        };
        for block in &mut self.blocks {
            claim(&mut block.id, 'b');
        }
        for entity in &mut self.entities {
            for block in &mut entity.blocks {
                claim(&mut block.id, 'b');
            }
            claim(&mut entity.id, 'e');
        }
        renamed
    }
}
