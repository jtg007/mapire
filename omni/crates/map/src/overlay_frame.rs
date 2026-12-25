//! Oriented rectangle of an `info_overlay` (`BasisOrigin`, `BasisNormal`, `BasisU`, `BasisV`,
//! `uv0..uv3`, `StartU..EndV`): parsing, editing, transforming and writing back to key-values.
//!
//! Corner order and texture mapping match Hammer and VBSP: `uv0 = (StartU, StartV)`,
//! `uv1 = (StartU, EndV)`, `uv2 = (EndU, EndV)`, `uv3 = (EndU, StartV)`.

use std::collections::BTreeMap;

use glam::{DQuat, DVec2, DVec3};

use crate::model::{Entity, format_origin};
use crate::symmetry_props::{find_key_ci, parse_vec3_lenient};

/// Smallest overlay edge length in Hammer Units accepted when resizing or placing.
pub const MIN_OVERLAY_SIZE_HU: f64 = 1.0;
/// Largest overlay edge length in Hammer Units accepted when resizing or placing.
pub const MAX_OVERLAY_SIZE_HU: f64 = 16_384.0;

/// Editable rectangle (or free quad) of one `info_overlay`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayFrame {
    pub origin: DVec3,
    pub normal: DVec3,
    pub u: DVec3,
    pub v: DVec3,
    /// `uv0..uv3` in Hammer Units inside the `(u, v)` plane.
    pub corners: [DVec2; 4],
    pub start_uv: [f64; 2],
    pub end_uv: [f64; 2],
}

/// Returns upright `(u, v)` axes for a surface: on walls the texture top points up, on floors
/// and ceilings the texture's right side points to `+X`.
pub fn upright_overlay_axes(normal: DVec3) -> (DVec3, DVec3) {
    let n = normal.normalize_or(DVec3::Z);
    let raw_u = if n.z.abs() > std::f64::consts::FRAC_1_SQRT_2 {
        DVec3::X - n * n.x
    } else {
        DVec3::Z.cross(n)
    };
    let u = raw_u.normalize_or(DVec3::X);
    (u, n.cross(u).normalize_or(DVec3::Y))
}

impl OverlayFrame {
    /// Builds an upright, centered rectangle of `size` Hammer Units on a surface.
    pub fn on_surface(origin: DVec3, normal: DVec3, size: [f64; 2], rotation_deg: f64) -> Self {
        let normal = normal.normalize_or(DVec3::Z);
        let (u, v) = upright_overlay_axes(normal);
        let mut frame = Self {
            origin,
            normal,
            u,
            v,
            corners: rect_corners([1.0, 1.0]),
            start_uv: [0.0, 1.0],
            end_uv: [1.0, 0.0],
        };
        frame.set_size(size);
        frame.set_rotation_deg(rotation_deg);
        frame
    }

    /// Parses an `info_overlay` entity, or returns `None` if it has no usable rectangle.
    pub fn from_entity(entity: &Entity) -> Option<Self> {
        if !entity.classname.eq_ignore_ascii_case("info_overlay") {
            return None;
        }
        let props = &entity.properties;
        let vec = |key: &str| {
            find_key_ci(props, key)
                .and_then(|k| props.get(&k))
                .and_then(|raw| parse_vec3_lenient(raw))
        };
        let num = |key: &str, default: f64| {
            find_key_ci(props, key)
                .and_then(|k| props.get(&k))
                .and_then(|raw| raw.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(default)
        };
        let normal = vec("BasisNormal")?.normalize_or_zero();
        let u = vec("BasisU")?.normalize_or_zero();
        let v = vec("BasisV")?.normalize_or_zero();
        if normal == DVec3::ZERO || u == DVec3::ZERO || v == DVec3::ZERO {
            return None;
        }
        let corner = |key: &str| vec(key).map(|c| DVec2::new(c.x, c.y));
        Some(Self {
            origin: vec("BasisOrigin").or_else(|| entity.origin())?,
            normal,
            u,
            v,
            corners: [
                corner("uv0")?,
                corner("uv1")?,
                corner("uv2")?,
                corner("uv3")?,
            ],
            start_uv: [num("StartU", 0.0), num("StartV", 0.0)],
            end_uv: [num("EndU", 1.0), num("EndV", 1.0)],
        })
    }

    /// Texture coordinates of the four corners in `uv0..uv3` order.
    pub fn corner_texcoords(&self) -> [[f64; 2]; 4] {
        let ([su, sv], [eu, ev]) = (self.start_uv, self.end_uv);
        [[su, sv], [su, ev], [eu, ev], [eu, sv]]
    }

    /// World position of a point in the `(u, v)` plane.
    pub fn to_world(&self, local: DVec2) -> DVec3 {
        self.origin + self.u * local.x + self.v * local.y
    }

    /// `(u, v)` plane coordinates of a world position (projected along the normal).
    ///
    /// Solves the 2x2 Gram system so slightly skewed axes from old maps stay exact.
    pub fn to_local(&self, world: DVec3) -> DVec2 {
        let d = world - self.origin;
        let (a, b) = (d.dot(self.u), d.dot(self.v));
        let c = self.u.dot(self.v);
        let det = 1.0 - c * c;
        if det < 1e-6 {
            return DVec2::new(a, b);
        }
        DVec2::new((a - c * b) / det, (b - c * a) / det)
    }

    /// World positions of the four corners in `uv0..uv3` order.
    pub fn world_corners(&self) -> [DVec3; 4] {
        self.corners.map(|c| self.to_world(c))
    }

    /// Longest corner distance from the origin.
    pub fn radius(&self) -> f64 {
        self.corners.iter().fold(0.0, |r, c| r.max(c.length()))
    }

    /// Width and height in Hammer Units (mean of opposite edges for free quads).
    pub fn size(&self) -> [f64; 2] {
        let [a, b, c, d] = self.corners;
        [
            ((d - a).length() + (c - b).length()) * 0.5,
            ((b - a).length() + (c - d).length()) * 0.5,
        ]
    }

    /// Scales the quad to `size`; rectangles become exact, free quads keep their shape.
    pub fn set_size(&mut self, size: [f64; 2]) {
        let clamp = |v: f64| {
            if v.is_finite() {
                v.clamp(MIN_OVERLAY_SIZE_HU, MAX_OVERLAY_SIZE_HU)
            } else {
                MIN_OVERLAY_SIZE_HU
            }
        };
        let (want, have) = (size.map(clamp), self.size());
        if have[0] < 1e-6 || have[1] < 1e-6 {
            self.corners = rect_corners(want);
            return;
        }
        let scale = DVec2::new(want[0] / have[0], want[1] / have[1]);
        for corner in &mut self.corners {
            *corner *= scale;
        }
    }

    /// Counter-clockwise rotation in degrees (`0..360`) seen from the front of the surface.
    pub fn rotation_deg(&self) -> f64 {
        let (u0, _) = upright_overlay_axes(self.normal);
        let sin = self.normal.dot(u0.cross(self.u));
        let deg = DVec2::new(u0.dot(self.u), sin).to_angle().to_degrees();
        let wrapped = deg.rem_euclid(360.0);
        if wrapped > 359.999_95 { 0.0 } else { wrapped }
    }

    /// Turns the overlay around its normal to an absolute angle.
    pub fn set_rotation_deg(&mut self, deg: f64) {
        if !deg.is_finite() {
            return;
        }
        let delta = deg - self.rotation_deg();
        if delta.abs() > 1e-9 {
            let quat = DQuat::from_axis_angle(self.normal, delta.to_radians());
            self.u = (quat * self.u).normalize_or(self.u);
            self.v = (quat * self.v).normalize_or(self.v);
        }
    }

    /// Writes every frame key-value back, keeping the spelling of keys that already exist.
    pub fn write_to(&self, props: &mut BTreeMap<String, String>) {
        let mut set = |key: &str, value: String| {
            let key = find_key_ci(props, key).unwrap_or_else(|| key.to_owned());
            props.insert(key, value);
        };
        set("BasisOrigin", format_origin(self.origin));
        set("BasisNormal", format_origin(self.normal));
        set("BasisU", format_origin(self.u));
        set("BasisV", format_origin(self.v));
        for (key, c) in ["uv0", "uv1", "uv2", "uv3"].iter().zip(self.corners) {
            set(key, format_origin(DVec3::new(c.x, c.y, 0.0)));
        }
        for (key, value) in [
            ("StartU", self.start_uv[0]),
            ("EndU", self.end_uv[0]),
            ("StartV", self.start_uv[1]),
            ("EndV", self.end_uv[1]),
        ] {
            set(key, format!("{value}"));
        }
        set("origin", format_origin(self.origin));
    }
}

fn rect_corners(size: [f64; 2]) -> [DVec2; 4] {
    let (hu, hv) = (size[0] * 0.5, size[1] * 0.5);
    [
        DVec2::new(-hu, -hv),
        DVec2::new(-hu, hv),
        DVec2::new(hu, hv),
        DVec2::new(hu, -hv),
    ]
}

/// Applies a rigid transform to the overlay basis of `props` (no-op without basis keys).
///
/// `BasisV` and `uv*.y` are negated together when the result would be left-handed, so the frame
/// is always right-handed while every corner lands on its transformed world position.
pub(crate) fn transform_overlay_basis(
    props: &mut BTreeMap<String, String>,
    point: impl Fn(DVec3) -> DVec3,
    dir: impl Fn(DVec3) -> DVec3,
) {
    let read = |props: &BTreeMap<String, String>, key: &str| {
        let key = find_key_ci(props, key)?;
        let value = parse_vec3_lenient(&props[&key])?;
        Some((key, value))
    };
    if let Some((key, origin)) = read(props, "BasisOrigin") {
        props.insert(key, format_origin(point(origin)));
    }
    let normal = read(props, "BasisNormal").map(|(k, n)| (k, dir(n).normalize_or_zero()));
    let u = read(props, "BasisU").map(|(k, u)| (k, dir(u).normalize_or_zero()));
    let mut v = read(props, "BasisV").map(|(k, v)| (k, dir(v).normalize_or_zero()));

    let flip = matches!(
        (&normal, &u, &v),
        (Some((_, n)), Some((_, u)), Some((_, v))) if u.cross(*v).dot(*n) < 0.0
    );
    if flip {
        if let Some((_, axis)) = &mut v {
            *axis = -*axis;
        }
        for key in ["uv0", "uv1", "uv2", "uv3"] {
            if let Some((key, c)) = read(props, key) {
                props.insert(key, format_origin(DVec3::new(c.x, -c.y, c.z)));
            }
        }
    }
    if let Some((key, n)) = normal {
        props.insert(key, format_origin(n));
    }
    if let Some((key, axis)) = u {
        props.insert(key, format_origin(axis));
    }
    if let Some((key, axis)) = v {
        props.insert(key, format_origin(axis));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overlay(frame: &OverlayFrame) -> Entity {
        let mut entity = Entity::point("o1", "info_overlay");
        frame.write_to(&mut entity.properties);
        entity
    }

    #[test]
    fn walls_and_floors_get_upright_axes() {
        let (u, v) = upright_overlay_axes(DVec3::X);
        assert!(
            (u - DVec3::Y).length() < 1e-12,
            "right side seen from +X is +Y"
        );
        assert!((v - DVec3::Z).length() < 1e-12, "texture top points up");
        let (u, v) = upright_overlay_axes(DVec3::Z);
        assert!((u - DVec3::X).length() < 1e-12 && (v - DVec3::Y).length() < 1e-12);
    }

    #[test]
    fn frame_roundtrips_through_key_values_and_edits() {
        let mut frame =
            OverlayFrame::on_surface(DVec3::new(8.0, 16.0, 32.0), -DVec3::Y, [128.0, 64.0], 30.0);
        assert!((frame.rotation_deg() - 30.0).abs() < 1e-9);
        let parsed = OverlayFrame::from_entity(&overlay(&frame)).expect("parse");
        assert!((parsed.origin - frame.origin).length() < 1e-4);
        assert!((parsed.rotation_deg() - 30.0).abs() < 1e-3);
        frame.set_size([256.0, 32.0]);
        frame.set_rotation_deg(-90.0);
        assert_eq!(frame.size(), [256.0, 32.0]);
        assert!((frame.rotation_deg() - 270.0).abs() < 1e-9);
    }

    #[test]
    fn mirroring_keeps_corner_positions_and_handedness() {
        let frame = OverlayFrame::on_surface(DVec3::new(64.0, 0.0, 0.0), DVec3::X, [64.0; 2], 20.0);
        let mut entity = overlay(&frame);
        let mirror = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
        transform_overlay_basis(&mut entity.properties, mirror, mirror);
        let out = OverlayFrame::from_entity(&entity).expect("parse");
        assert!(out.u.cross(out.v).dot(out.normal) > 0.99);
        for (a, b) in frame.world_corners().iter().zip(out.world_corners()) {
            assert!((mirror(*a) - b).length() < 1e-3, "{a} -> {b}");
        }
    }
}
