use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::error::GeometryError;

pub(crate) const PLANE_NORMAL_EPS: f64 = 1e-7;
pub(crate) const BASIS_EPS: f64 = 1e-9;
pub(crate) const DEFAULT_UV_SCALE: f64 = 0.25;
const MIN_UV_SCALE_EPS: f64 = 1e-6;
const DEFAULT_VMF_SPAN: f64 = 128.0;

/// Axis-aligned bounding box in Source Hammer Units (`f64`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    /// Creates an AABB from minimum and maximum corners.
    pub fn new(min: DVec3, max: DVec3) -> Result<Self, GeometryError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(GeometryError::DegenerateBounds);
        }
        if max.x < min.x || max.y < min.y || max.z < min.z {
            return Err(GeometryError::DegenerateBounds);
        }
        Ok(Self { min, max })
    }

    /// Returns the size along each axis (`max - min`).
    pub fn size(&self) -> DVec3 {
        self.max - self.min
    }

    /// Returns the center point of the box.
    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }
}

/// Half-space plane in `f64` with an outward unit normal.
///
/// Points on the plane satisfy `self.normal.dot(p) == self.distance`.
/// Points inside the convex block satisfy `self.normal.dot(p) <= self.distance`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    pub normal: DVec3,
    pub distance: f64,
}

impl Plane {
    /// Constructs a plane from an outward normal direction and signed distance in Hammer Units
    /// along the normalized outward normal.
    pub fn from_normal_distance(normal: DVec3, distance: f64) -> Result<Self, GeometryError> {
        if !normal.is_finite() || !distance.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let len = normal.length();
        if !len.is_finite() || len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        Ok(Self {
            normal: normal / len,
            distance,
        })
    }

    /// Constructs a plane from three Source VMF plane points ordered clockwise when viewed from
    /// outside the solid (`(p1 - p0).cross(p2 - p1)` points inward).
    pub fn from_vmf_points(points: [DVec3; 3]) -> Result<Self, GeometryError> {
        let [p0, p1, p2] = points;
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let e1 = p1 - p0;
        let e2 = p2 - p1;
        let raw_n_in = e1.cross(e2);
        let n_len = raw_n_in.length();
        if !n_len.is_finite() || n_len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let n_out = -(raw_n_in / n_len);
        let distance = n_out.dot(p0);
        if !distance.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        Ok(Self {
            normal: n_out,
            distance,
        })
    }

    /// Signed distance from a point to the plane along the outward normal.
    /// Negative values lie inside the half-space.
    #[inline]
    pub fn signed_distance(&self, point: DVec3) -> f64 {
        self.normal.dot(point) - self.distance
    }

    /// Translates the plane by `delta` in Hammer Units.
    #[inline]
    pub fn translate(&mut self, delta: DVec3) {
        if delta.is_finite() {
            self.distance += self.normal.dot(delta);
        }
    }

    /// Rotates the plane around `pivot` using unit quaternion `quat`.
    #[inline]
    pub fn rotate_around(&mut self, pivot: DVec3, quat: DQuat) {
        if !pivot.is_finite() || !quat.is_finite() {
            return;
        }
        let p0 = self.normal * self.distance;
        let p0_rot = pivot + quat * (p0 - pivot);
        let n_rot = (quat * self.normal).normalize_or_zero();
        if n_rot.length_squared() > 0.5 && p0_rot.is_finite() {
            self.normal = n_rot;
            self.distance = n_rot.dot(p0_rot);
        }
    }

    /// Deterministic right-handed orthonormal tangent basis `(u, v)` such that `u.cross(v) == n_out`.
    pub(crate) fn tangent_basis(&self) -> Result<(DVec3, DVec3), GeometryError> {
        let unit = self.normalized_normal()?;
        let ref_axis = if unit.z.abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::X
        };
        let u_raw = ref_axis.cross(unit);
        let u_len = u_raw.length();
        if !u_len.is_finite() || u_len < BASIS_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let u = u_raw / u_len;
        let v = unit.cross(u);
        Ok((u, v))
    }

    /// Returns a unit outward normal or `DegeneratePlane` if mutated to an invalid state.
    pub(crate) fn normalized_normal(&self) -> Result<DVec3, GeometryError> {
        if !self.normal.is_finite() || !self.distance.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let len = self.normal.length();
        if !len.is_finite() || len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        Ok(self.normal / len)
    }

    /// Emits three non-collinear points on this plane in Source VMF clockwise-from-outside order.
    ///
    /// When `anchor` is provided (e.g. the reconstructed face centroid), it is projected onto the
    /// plane so points stay well-conditioned even far from the world origin.
    pub fn to_vmf_points(&self, anchor: Option<DVec3>, span: f64) -> [DVec3; 3] {
        let effective_span = if span.is_finite() && span > 1e-3 {
            span
        } else {
            DEFAULT_VMF_SPAN
        };
        let unit = self.normalized_normal().unwrap_or(DVec3::Z);
        let (u, v) = self.tangent_basis().unwrap_or((DVec3::X, DVec3::Y));
        let p0 = match anchor {
            Some(a) if a.is_finite() => a - unit * (unit.dot(a) - self.distance),
            _ => unit * self.distance,
        };
        let p1 = p0 + v * effective_span;
        let p2 = p1 + u * effective_span;
        [p0, p1, p2]
    }
}

/// Source texture projection axis (`[axis.x axis.y axis.z offset] scale`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UvAxis {
    pub axis: DVec3,
    pub offset: f64,
    pub scale: f64,
}

impl UvAxis {
    /// Creates a new UV projection axis.
    pub fn new(axis: DVec3, offset: f64, scale: f64) -> Self {
        Self {
            axis,
            offset,
            scale,
        }
    }

    /// Computes Valve Hammer standard world-aligned `(u_axis, v_axis)` for an outward face normal.
    pub fn world_aligned(normal_out: DVec3) -> (Self, Self) {
        let ax = normal_out.x.abs();
        let ay = normal_out.y.abs();
        let az = normal_out.z.abs();
        let (u_dir, v_dir) = if ax >= ay && ax >= az {
            (DVec3::Y, -DVec3::Z)
        } else if ay >= ax && ay >= az {
            (DVec3::X, -DVec3::Z)
        } else {
            (DVec3::X, -DVec3::Y)
        };
        (
            Self::new(u_dir, 0.0, DEFAULT_UV_SCALE),
            Self::new(v_dir, 0.0, DEFAULT_UV_SCALE),
        )
    }

    /// Projects a 3D Hammer Unit coordinate onto this texture axis.
    #[inline]
    pub fn project(&self, point: DVec3) -> f64 {
        let scale = if self.scale.is_finite() && self.scale.abs() > MIN_UV_SCALE_EPS {
            self.scale
        } else {
            DEFAULT_UV_SCALE
        };
        point.dot(self.axis) / scale + self.offset
    }

    /// Rotates the UV projection axis direction by `quat`.
    #[inline]
    pub fn rotate_by(&mut self, quat: DQuat) {
        if !quat.is_finite() {
            return;
        }
        let rotated = quat * self.axis;
        if rotated.is_finite() && rotated.length_squared() > 1e-12 {
            self.axis = rotated;
        }
    }
}

/// Reconstructed convex polygon for a single surviving face of a `Block`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconstructedFace {
    pub face_index: usize,
    pub normal_out: DVec3,
    pub vertices: Vec<DVec3>,
    pub uvs: Vec<[f64; 2]>,
}

impl ReconstructedFace {
    /// Returns the arithmetic centroid of the face polygon vertices.
    pub fn centroid(&self) -> DVec3 {
        if self.vertices.is_empty() {
            return DVec3::ZERO;
        }
        let sum = self
            .vertices
            .iter()
            .copied()
            .fold(DVec3::ZERO, |acc, v| acc + v);
        sum / (self.vertices.len() as f64)
    }
}

/// Complete reconstructed geometry of a convex `Block`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconstructedBlock {
    pub faces: Vec<ReconstructedFace>,
    pub bounds: Aabb,
    pub volume: f64,
    pub is_micro: bool,
}

/// Validated geometric metrics for a convex `Block`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlockMetrics {
    pub volume: f64,
    pub bounds: Aabb,
    pub face_count: usize,
    pub vertex_count: usize,
    pub is_micro: bool,
}
