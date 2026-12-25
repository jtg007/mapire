use std::fmt;

use glam::DVec3;
use omni_map::Aabb;
use serde::{Deserialize, Serialize};

use crate::camera::Camera;

/// Supported camera projection modes for the 1-view or 4-view quad editor layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ViewKind {
    Perspective3D,
    TopXY,
    FrontXZ,
    SideYZ,
}

impl ViewKind {
    /// Returns `true` for the three orthographic blueprint views.
    #[inline]
    pub const fn is_ortho(self) -> bool {
        !matches!(self, Self::Perspective3D)
    }

    /// Shader uniform code (`0.0 = Persp`, `1.0 = TopXY`, `2.0 = FrontXZ`, `3.0 = SideYZ`).
    #[inline]
    pub const fn shader_code(self) -> f32 {
        match self {
            Self::Perspective3D => 0.0,
            Self::TopXY => 1.0,
            Self::FrontXZ => 2.0,
            Self::SideYZ => 3.0,
        }
    }

    /// Human-readable short English label for view headers and diagnostics.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Perspective3D => "3D",
            Self::TopXY => "Top (XY)",
            Self::FrontXZ => "Front (XZ)",
            Self::SideYZ => "Side (YZ)",
        }
    }
}

impl fmt::Display for ViewKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Active viewport arrangement: single full-size view or 2x2 Hammer-style quad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViewportLayout {
    Single(ViewKind),
    Quad,
}

impl ViewportLayout {
    /// Returns the views currently displayed in deterministic order.
    pub fn active_views(self) -> Vec<ViewKind> {
        match self {
            Self::Single(kind) => vec![kind],
            Self::Quad => vec![
                ViewKind::Perspective3D,
                ViewKind::TopXY,
                ViewKind::FrontXZ,
                ViewKind::SideYZ,
            ],
        }
    }

    /// Computes pixel sub-rectangles for a render target of `(width, height)`.
    ///
    /// In `Quad` mode: top-left = `Perspective3D`, top-right = `TopXY`,
    /// bottom-left = `FrontXZ`, bottom-right = `SideYZ`.
    pub fn sub_viewports(self, width: u32, height: u32) -> Vec<(ViewKind, ViewportRect)> {
        let w = width.max(1);
        let h = height.max(1);
        match self {
            Self::Single(kind) => vec![(
                kind,
                ViewportRect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                },
            )],
            Self::Quad => {
                let half_w = (w / 2).max(1);
                let half_h = (h / 2).max(1);
                let rem_w = w.saturating_sub(half_w).max(1);
                let rem_h = h.saturating_sub(half_h).max(1);
                vec![
                    (
                        ViewKind::Perspective3D,
                        ViewportRect {
                            x: 0,
                            y: 0,
                            width: half_w,
                            height: half_h,
                        },
                    ),
                    (
                        ViewKind::TopXY,
                        ViewportRect {
                            x: half_w.min(w - 1),
                            y: 0,
                            width: rem_w,
                            height: half_h,
                        },
                    ),
                    (
                        ViewKind::FrontXZ,
                        ViewportRect {
                            x: 0,
                            y: half_h.min(h - 1),
                            width: half_w,
                            height: rem_h,
                        },
                    ),
                    (
                        ViewKind::SideYZ,
                        ViewportRect {
                            x: half_w.min(w - 1),
                            y: half_h.min(h - 1),
                            width: rem_w,
                            height: rem_h,
                        },
                    ),
                ]
            }
        }
    }
}

/// Pixel-space viewport rectangle inside a render target (origin at top-left).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ViewportRect {
    /// Returns the safe positive aspect ratio `width / height`.
    #[inline]
    pub fn aspect(self) -> f64 {
        (self.width.max(1) as f64) / (self.height.max(1) as f64)
    }
}

/// Complete set of 4 independent cameras for the 1-view / 4-view quad editor layout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuadCameras {
    pub perspective: Camera,
    pub top: Camera,
    pub front: Camera,
    pub side: Camera,
}

impl Default for QuadCameras {
    fn default() -> Self {
        Self {
            perspective: Camera::default_for(ViewKind::Perspective3D),
            top: Camera::default_for(ViewKind::TopXY),
            front: Camera::default_for(ViewKind::FrontXZ),
            side: Camera::default_for(ViewKind::SideYZ),
        }
    }
}

impl QuadCameras {
    /// Returns a reference to the camera matching `kind`.
    pub const fn get(&self, kind: ViewKind) -> &Camera {
        match kind {
            ViewKind::Perspective3D => &self.perspective,
            ViewKind::TopXY => &self.top,
            ViewKind::FrontXZ => &self.front,
            ViewKind::SideYZ => &self.side,
        }
    }

    /// Returns a mutable reference to the camera matching `kind`.
    pub const fn get_mut(&mut self, kind: ViewKind) -> &mut Camera {
        match kind {
            ViewKind::Perspective3D => &mut self.perspective,
            ViewKind::TopXY => &mut self.top,
            ViewKind::FrontXZ => &mut self.front,
            ViewKind::SideYZ => &mut self.side,
        }
    }

    /// Frames `bounds` across all four views simultaneously.
    pub fn frame_all(&mut self, bounds: &Aabb) {
        self.perspective.frame_bounds(bounds);
        self.top.frame_bounds(bounds);
        self.front.frame_bounds(bounds);
        self.side.frame_bounds(bounds);
    }
}

/// Snaps a scalar coordinate to the nearest multiple of `grid_size` (no-op if `grid_size <= 0`).
#[inline]
pub fn snap_scalar(value: f64, grid_size: f64) -> f64 {
    if !value.is_finite() || !grid_size.is_finite() || grid_size <= 0.0 {
        return value;
    }
    let snapped = (value / grid_size).round() * grid_size;
    if snapped == 0.0 { 0.0 } else { snapped }
}

/// Snaps all three Hammer Unit components of `point` to the nearest multiple of `grid_size`.
#[inline]
pub fn snap_to_grid(point: DVec3, grid_size: f64) -> DVec3 {
    DVec3::new(
        snap_scalar(point.x, grid_size),
        snap_scalar(point.y, grid_size),
        snap_scalar(point.z, grid_size),
    )
}
