use std::f64::consts::PI;

use glam::{DVec2, DVec3, Mat4, Vec4};
use omni_map::Aabb;
use serde::{Deserialize, Serialize};

use crate::viewport::ViewKind;

const DEG_TO_RAD: f64 = PI / 180.0;
const MAX_PITCH_RAD: f64 = 89.0 * DEG_TO_RAD;
const MIN_ORTHO_HALF_HEIGHT: f64 = 16.0;
const MAX_ORTHO_HALF_HEIGHT: f64 = 48_000.0;
const ORTHO_DEPTH_HALF: f64 = 48_000.0;
const DEFAULT_FOV_Y_DEG: f64 = 70.0;
const DEFAULT_NEAR_HU: f64 = 4.0;
const DEFAULT_FAR_HU: f64 = 131_072.0;
const PLANE_DENOM_EPS: f64 = 1e-9;

/// Infinite 3D ray in Source Hammer Units (`f64`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray {
    pub origin: DVec3,
    pub dir: DVec3,
}

impl Ray {
    /// Evaluates the point at distance `t` along the ray.
    #[inline]
    pub fn at(self, t: f64) -> DVec3 {
        self.origin + self.dir * t
    }
}

/// Camera state stored in `f64` Hammer Units and projected to `f32` matrices for GPU rendering.
///
/// All trigonometry uses `glam` backed by `libm` (`DVec2::from_angle` / `DVec2::to_angle`) for
/// identical deterministic behavior across Linux and Windows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub kind: ViewKind,
    /// Eye position in `Perspective3D`, or focal center in orthographic views.
    pub position: DVec3,
    /// Horizontal yaw in radians (`0` looks along `+X`, `+pi/2` looks along `+Y`).
    pub yaw_rad: f64,
    /// Vertical pitch in radians, clamped to `[-89 deg, +89 deg]`.
    pub pitch_rad: f64,
    /// Vertical field of view in degrees (perspective only).
    pub fov_y_deg: f64,
    /// Near clip plane in Hammer Units (perspective only).
    pub near: f64,
    /// Far clip plane in Hammer Units (perspective only).
    pub far: f64,
    /// Half vertical visible span in Hammer Units (orthographic views).
    pub ortho_half_height: f64,
}

impl Camera {
    /// Constructs a `Perspective3D` camera from position and yaw/pitch in degrees.
    pub fn new_perspective(position: DVec3, yaw_deg: f64, pitch_deg: f64) -> Self {
        Self {
            kind: ViewKind::Perspective3D,
            position,
            yaw_rad: yaw_deg * DEG_TO_RAD,
            pitch_rad: (pitch_deg * DEG_TO_RAD).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD),
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            near: DEFAULT_NEAR_HU,
            far: DEFAULT_FAR_HU,
            ortho_half_height: 512.0,
        }
    }

    /// Constructs an orthographic camera centered on `center` with `half_height` HU vertical span.
    pub fn new_ortho(kind: ViewKind, center: DVec3, half_height: f64) -> Self {
        let eff_kind = if kind.is_ortho() {
            kind
        } else {
            ViewKind::TopXY
        };
        Self {
            kind: eff_kind,
            position: center,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            near: DEFAULT_NEAR_HU,
            far: DEFAULT_FAR_HU,
            ortho_half_height: half_height.clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT),
        }
    }

    /// Default camera preset for a given `ViewKind`.
    pub fn default_for(kind: ViewKind) -> Self {
        match kind {
            ViewKind::Perspective3D => {
                let mut cam = Self::new_perspective(DVec3::new(-320.0, -280.0, 220.0), 40.0, -22.0);
                cam.look_at(
                    DVec3::new(-320.0, -280.0, 220.0),
                    DVec3::new(192.0, 128.0, 64.0),
                );
                cam
            }
            ViewKind::TopXY | ViewKind::FrontXZ | ViewKind::SideYZ => {
                Self::new_ortho(kind, DVec3::new(192.0, 128.0, 80.0), 320.0)
            }
        }
    }

    /// Returns the right-handed camera basis `(forward, right, up)` in Source Z-up coordinates.
    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        match self.kind {
            ViewKind::Perspective3D => {
                let yaw_sc = DVec2::from_angle(self.yaw_rad);
                let pitch_sc = DVec2::from_angle(self.pitch_rad);
                let forward = DVec3::new(yaw_sc.x * pitch_sc.x, yaw_sc.y * pitch_sc.x, pitch_sc.y)
                    .normalize();
                let right = forward.cross(DVec3::Z).normalize();
                let up = right.cross(forward).normalize();
                (forward, right, up)
            }
            ViewKind::TopXY => (-DVec3::Z, DVec3::X, DVec3::Y),
            ViewKind::FrontXZ => (DVec3::Y, DVec3::X, DVec3::Z),
            ViewKind::SideYZ => (-DVec3::X, DVec3::Y, DVec3::Z),
        }
    }

    /// Flies the camera using WASD (`forward_input`, `right_input`) and QE (`up_input`).
    ///
    /// In orthographic views, `forward/up` pan along screen up and `right` pans along screen right.
    pub fn fly(&mut self, forward_input: f64, right_input: f64, up_input: f64, speed_hu: f64) {
        if !speed_hu.is_finite() || speed_hu <= 0.0 {
            return;
        }
        let (forward, right, up) = self.basis();
        let delta = if self.kind.is_ortho() {
            right * (right_input * speed_hu) + up * ((forward_input + up_input) * speed_hu)
        } else {
            forward * (forward_input * speed_hu)
                + right * (right_input * speed_hu)
                + DVec3::Z * (up_input * speed_hu)
        };
        if delta.is_finite() {
            self.position += delta;
        }
    }

    /// Rotates perspective look direction (RMB drag) by yaw and pitch deltas in radians.
    pub fn rotate_look(&mut self, delta_yaw_rad: f64, delta_pitch_rad: f64) {
        if self.kind.is_ortho() {
            return;
        }
        if delta_yaw_rad.is_finite() {
            self.yaw_rad += delta_yaw_rad;
        }
        if delta_pitch_rad.is_finite() {
            self.pitch_rad =
                (self.pitch_rad + delta_pitch_rad).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    /// Pans the camera (MMB drag) given normalized viewport deltas (`dx`, `dy` where `+dy` is down).
    pub fn pan(&mut self, delta_norm_x: f64, delta_norm_y: f64, aspect: f64) {
        self.pan_with_span(delta_norm_x, delta_norm_y, aspect, 512.0);
    }

    /// Pans the camera using an explicit vertical world span (`persp_span_y_hu`) in `Perspective3D`.
    pub fn pan_with_span(
        &mut self,
        delta_norm_x: f64,
        delta_norm_y: f64,
        aspect: f64,
        persp_span_y_hu: f64,
    ) {
        if !delta_norm_x.is_finite() || !delta_norm_y.is_finite() {
            return;
        }
        let safe_aspect = aspect.max(0.01);
        let (_, right, up) = self.basis();
        let span_y = if self.kind.is_ortho() {
            self.ortho_half_height * 2.0
        } else if persp_span_y_hu.is_finite() && persp_span_y_hu > 0.0 {
            persp_span_y_hu
        } else {
            512.0
        };
        let span_x = span_y * safe_aspect;
        self.position += -right * (delta_norm_x * span_x) + up * (delta_norm_y * span_y);
    }

    /// Zooms via scroll wheel (`scroll_steps > 0` zooms in).
    pub fn zoom(&mut self, scroll_steps: f64) {
        self.zoom_with_step(scroll_steps, 64.0);
    }

    /// Zooms via scroll wheel using an explicit Hammer-Unit dolly step in `Perspective3D`.
    pub fn zoom_with_step(&mut self, scroll_steps: f64, persp_step_hu: f64) {
        if !scroll_steps.is_finite() || scroll_steps == 0.0 {
            return;
        }
        if self.kind.is_ortho() {
            let factor = if scroll_steps > 0.0 {
                1.0 / (1.0 + 0.15 * scroll_steps.min(8.0))
            } else {
                1.0 + 0.15 * (-scroll_steps).min(8.0)
            };
            self.ortho_half_height = (self.ortho_half_height * factor)
                .clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT);
        } else {
            let step = if persp_step_hu.is_finite() && persp_step_hu > 0.0 {
                persp_step_hu
            } else {
                64.0
            };
            let (forward, _, _) = self.basis();
            self.position += forward * (scroll_steps * step);
        }
    }

    /// Aims a perspective camera from `eye` toward `target`, or centers an ortho camera on `target`.
    pub fn look_at(&mut self, eye: DVec3, target: DVec3) {
        if !eye.is_finite() || !target.is_finite() {
            return;
        }
        if self.kind.is_ortho() {
            self.position = target;
            return;
        }
        self.position = eye;
        let dir = target - eye;
        let len = dir.length();
        if len > 1e-6 {
            let unit = dir / len;
            self.yaw_rad = DVec2::new(unit.x, unit.y).to_angle();
            let horiz = (unit.x * unit.x + unit.y * unit.y).sqrt();
            self.pitch_rad = DVec2::new(horiz, unit.z)
                .to_angle()
                .clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    /// Frames an axis-aligned bounding box cleanly (`F` shortcut).
    pub fn frame_bounds(&mut self, bounds: &Aabb) {
        let center = bounds.center();
        let size = bounds.size();
        let radius = (size.length() * 0.5).max(32.0);
        match self.kind {
            ViewKind::Perspective3D => {
                if !self.yaw_rad.is_finite()
                    || !self.pitch_rad.is_finite()
                    || self.pitch_rad > -0.08
                {
                    self.yaw_rad = 40.0 * DEG_TO_RAD;
                    self.pitch_rad = -24.0 * DEG_TO_RAD;
                }
                let half_fov = (self.fov_y_deg * 0.5 * DEG_TO_RAD).clamp(0.1, 1.4);
                let sc = DVec2::from_angle(half_fov);
                let sin_half = sc.y.max(0.1);
                let dist = (radius / sin_half) * 1.15;
                let (forward, _, _) = self.basis();
                let dir = if forward.length_squared() > 0.5 && forward.is_finite() {
                    forward
                } else {
                    DVec3::new(0.65, 0.65, -0.38).normalize()
                };
                self.position = center - dir * dist;
                self.far = (dist + radius * 3.0).max(DEFAULT_FAR_HU);
            }
            ViewKind::TopXY => {
                self.position = center;
                self.ortho_half_height =
                    (size.x.max(size.y) * 0.65).clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT);
            }
            ViewKind::FrontXZ => {
                self.position = center;
                self.ortho_half_height =
                    (size.x.max(size.z) * 0.65).clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT);
            }
            ViewKind::SideYZ => {
                self.position = center;
                self.ortho_half_height =
                    (size.y.max(size.z) * 0.65).clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT);
            }
        }
    }

    /// Computes the right-handed `f32` view matrix for GPU rendering.
    pub fn view_matrix(&self) -> Mat4 {
        let (forward, right, up) = self.basis();
        let eye = if self.kind.is_ortho() {
            self.position - forward * ORTHO_DEPTH_HALF
        } else {
            self.position
        };
        Mat4::from_cols(
            Vec4::new(right.x as f32, up.x as f32, -forward.x as f32, 0.0),
            Vec4::new(right.y as f32, up.y as f32, -forward.y as f32, 0.0),
            Vec4::new(right.z as f32, up.z as f32, -forward.z as f32, 0.0),
            Vec4::new(
                -right.dot(eye) as f32,
                -up.dot(eye) as f32,
                forward.dot(eye) as f32,
                1.0,
            ),
        )
    }

    /// Computes the `wgpu` (`[0, 1]` depth) `f32` projection matrix for `aspect = width / height`.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = f64::from(aspect).max(0.01);
        if self.kind.is_ortho() {
            let half_h = self.ortho_half_height;
            let half_w = half_h * safe_aspect;
            let far = ORTHO_DEPTH_HALF * 2.0;
            Mat4::from_cols(
                Vec4::new((1.0 / half_w) as f32, 0.0, 0.0, 0.0),
                Vec4::new(0.0, (1.0 / half_h) as f32, 0.0, 0.0),
                Vec4::new(0.0, 0.0, (-1.0 / far) as f32, 0.0),
                Vec4::new(0.0, 0.0, 0.0, 1.0),
            )
        } else {
            let half_fov = (self.fov_y_deg * 0.5 * DEG_TO_RAD).clamp(0.05, 1.45);
            let sc = DVec2::from_angle(half_fov);
            let f = sc.x / sc.y;
            let r = self.far / (self.near - self.far);
            Mat4::from_cols(
                Vec4::new((f / safe_aspect) as f32, 0.0, 0.0, 0.0),
                Vec4::new(0.0, f as f32, 0.0, 0.0),
                Vec4::new(0.0, 0.0, r as f32, -1.0),
                Vec4::new(0.0, 0.0, (r * self.near) as f32, 0.0),
            )
        }
    }

    /// Combined `projection * view` matrix in `f32`.
    #[inline]
    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }

    /// Unprojects normalized viewport coordinates (`norm_x` in `[0, 1]` left->right,
    /// `norm_y` in `[0, 1]` top->bottom) into a world-space `f64` ray.
    pub fn screen_ray(&self, norm_x: f64, norm_y: f64, aspect: f64) -> Ray {
        let safe_aspect = aspect.max(0.01);
        let ndc_x = norm_x * 2.0 - 1.0;
        let ndc_y = 1.0 - norm_y * 2.0;
        let (forward, right, up) = self.basis();
        if self.kind.is_ortho() {
            let half_h = self.ortho_half_height;
            let half_w = half_h * safe_aspect;
            let origin = self.position - forward * ORTHO_DEPTH_HALF
                + right * (ndc_x * half_w)
                + up * (ndc_y * half_h);
            Ray {
                origin,
                dir: forward,
            }
        } else {
            let half_fov = (self.fov_y_deg * 0.5 * DEG_TO_RAD).clamp(0.05, 1.5);
            let sc = DVec2::from_angle(half_fov);
            let tan_half_fov = sc.y / sc.x;
            let dir = (forward
                + right * (ndc_x * safe_aspect * tan_half_fov)
                + up * (ndc_y * tan_half_fov))
                .normalize();
            Ray {
                origin: self.position,
                dir,
            }
        }
    }

    /// Returns `(u_axis, v_axis, plane_normal)` for the active editing work plane of this view.
    ///
    /// In `Perspective3D`, editing defaults to the horizontal XY plane (`+Z` normal).
    pub const fn work_plane_axes(&self) -> (DVec3, DVec3, DVec3) {
        match self.kind {
            ViewKind::Perspective3D | ViewKind::TopXY => (DVec3::X, DVec3::Y, DVec3::Z),
            ViewKind::FrontXZ => (DVec3::X, DVec3::Z, DVec3::Y),
            ViewKind::SideYZ => (DVec3::Y, DVec3::Z, DVec3::X),
        }
    }

    /// Intersects a ray with an infinite plane defined by `plane_origin` and `plane_normal`.
    pub fn project_ray_to_plane(
        ray: Ray,
        plane_origin: DVec3,
        plane_normal: DVec3,
    ) -> Option<DVec3> {
        let denom = ray.dir.dot(plane_normal);
        if denom.abs() < PLANE_DENOM_EPS {
            return None;
        }
        let t = (plane_origin - ray.origin).dot(plane_normal) / denom;
        if !t.is_finite() || t < 0.0 {
            return None;
        }
        Some(ray.at(t))
    }

    /// Projects normalized screen coordinates onto this view's editing work plane passing through
    /// `reference_point`, so drag operations behave identically across 3D, Top, Front, and Side.
    pub fn project_screen_to_work_plane(
        &self,
        norm_x: f64,
        norm_y: f64,
        aspect: f64,
        reference_point: DVec3,
    ) -> Option<DVec3> {
        let ray = self.screen_ray(norm_x, norm_y, aspect);
        let (_, _, normal) = self.work_plane_axes();
        Self::project_ray_to_plane(ray, reference_point, normal)
    }

    /// Computes a world-space drag displacement between two normalized screen points on the
    /// view's work plane passing through `reference_point`.
    pub fn drag_delta(
        &self,
        start_norm: [f64; 2],
        end_norm: [f64; 2],
        aspect: f64,
        reference_point: DVec3,
    ) -> Option<DVec3> {
        let a = self.project_screen_to_work_plane(
            start_norm[0],
            start_norm[1],
            aspect,
            reference_point,
        )?;
        let b =
            self.project_screen_to_work_plane(end_norm[0], end_norm[1], aspect, reference_point)?;
        Some(b - a)
    }
}
