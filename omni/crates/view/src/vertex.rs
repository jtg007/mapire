use glam::Mat4;
use serde::{Deserialize, Serialize};

/// Viewport shading mode for solid geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DisplayMode {
    #[default]
    Textured,
    Shaded,
    Wireframe,
}

impl DisplayMode {
    #[inline]
    pub const fn shader_code(self) -> f32 {
        match self {
            Self::Textured => 0.0,
            Self::Shaded => 1.0,
            Self::Wireframe => 2.0,
        }
    }
}

/// Vertex for solid shaded/textured brush and entity geometry (52 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub tex_index: u32,
}

impl SolidVertex {
    pub const STRIDE: u64 = 52;

    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x2,
        },
        wgpu::VertexAttribute {
            offset: 32,
            shader_location: 3,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 48,
            shader_location: 4,
            format: wgpu::VertexFormat::Uint32,
        },
    ];

    /// Returns the `wgpu` vertex buffer layout for `SolidVertex`.
    pub const fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }

    /// Serializes this vertex into little-endian bytes for GPU upload.
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self.position {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.normal {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.uv {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.color {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.tex_index.to_le_bytes());
    }
}

/// Vertex for grid lines, wireframes, entity cubes, selection outlines, and leak polylines (28 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

impl LineVertex {
    pub const STRIDE: u64 = 28;

    const ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x4,
        },
    ];

    /// Returns the `wgpu` vertex buffer layout for `LineVertex`.
    pub const fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }

    /// Serializes this vertex into little-endian bytes for GPU upload.
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self.position {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.color {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Camera, studio backdrop, analytical grid, and Z-cutaway uniform block (208 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub sun_dir_mode: [f32; 4],
    pub camera_pos_view: [f32; 4],
    pub grid_params: [f32; 4],
    pub cam_forward_aspect: [f32; 4],
    /// `[z_max, active (1.0 when enabled else 0.0), 0.0, 0.0]` for GPU per-pixel Z-cutaway.
    pub cutaway_params: [f32; 4],
}

impl CameraUniform {
    pub const BYTE_SIZE: usize = 208;

    /// Builds a `CameraUniform` from camera matrices, eye position, and display mode.
    pub fn new(view_proj: Mat4, camera_pos: [f32; 3], mode: DisplayMode) -> Self {
        // Invert in `f64` so large-map orthographic projections (`ortho_half_height` up to 32768 HU,
        // where `|det| ~ 1e-15`) invert accurately instead of collapsing to `Mat4::IDENTITY`.
        let vp64 = glam::DMat4::from_cols_array(&view_proj.to_cols_array().map(f64::from));
        let inv = if vp64.determinant().abs() > 1e-30 {
            let inv_f32 = vp64.inverse().as_mat4();
            if inv_f32.is_finite() {
                inv_f32
            } else {
                Mat4::IDENTITY
            }
        } else {
            Mat4::IDENTITY
        };
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv.to_cols_array_2d(),
            // Architectural raking 3/4 sun so adjacent walls separate crisply into sunlit vs. cool-fill faces.
            sun_dir_mode: [0.720_082, -0.220_025, 0.658_075, mode.shader_code()],
            camera_pos_view: [camera_pos[0], camera_pos[1], camera_pos[2], 0.0],
            grid_params: [64.0, 0.0, 1.0, 0.0],
            cam_forward_aspect: [0.0, 1.0, 0.0, 16.0 / 9.0],
            cutaway_params: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Flags whether the active camera is orthographic (`1.0`) or perspective (`0.0`).
    #[inline]
    pub const fn with_ortho(mut self, is_ortho: bool) -> Self {
        self.camera_pos_view[3] = if is_ortho { 1.0 } else { 0.0 };
        self
    }

    /// Overrides the directional sun vector (pointing toward the sun) from `light_environment`.
    #[inline]
    pub const fn with_sun_dir(mut self, sun_dir: [f32; 3]) -> Self {
        self.sun_dir_mode[0] = sun_dir[0];
        self.sun_dir_mode[1] = sun_dir[1];
        self.sun_dir_mode[2] = sun_dir[2];
        self
    }

    /// Sets view-kind code (`0=Persp, 1=Top, 2=Front, 3=Side`), `grid_params`, forward, and aspect.
    #[inline]
    pub const fn with_viewport_meta(
        mut self,
        view_code: f32,
        grid_params: [f32; 4],
        cam_forward: [f32; 3],
        aspect: f32,
    ) -> Self {
        self.camera_pos_view[3] = view_code;
        self.grid_params = grid_params;
        self.cam_forward_aspect = [cam_forward[0], cam_forward[1], cam_forward[2], aspect];
        self
    }

    /// Sets optional GPU per-pixel Z-cutaway (`[z_max, active, 0.0, 0.0]`); non-finite disables.
    #[inline]
    pub fn with_z_cutaway(mut self, z_cutaway_max: Option<f64>) -> Self {
        self.cutaway_params = match z_cutaway_max.filter(|z| z.is_finite()) {
            Some(z) => [z as f32, 1.0, 0.0, 0.0],
            None => [0.0, 0.0, 0.0, 0.0],
        };
        self
    }

    /// Serializes the uniform block into 208 little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0u8; Self::BYTE_SIZE];
        let mut offset = 0usize;
        for mat in [self.view_proj, self.inv_view_proj] {
            for col in mat {
                for val in col {
                    out[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
                    offset += 4;
                }
            }
        }
        for vec in [
            self.sun_dir_mode,
            self.camera_pos_view,
            self.grid_params,
            self.cam_forward_aspect,
            self.cutaway_params,
        ] {
            for val in vec {
                out[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
                offset += 4;
            }
        }
        out
    }
}

/// Packs a slice of `SolidVertex` values into tightly packed little-endian bytes.
pub fn pack_solid_vertices(vertices: &[SolidVertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len() * (SolidVertex::STRIDE as usize));
    for v in vertices {
        v.write_le_bytes(&mut out);
    }
    out
}

/// Packs a slice of `LineVertex` values into tightly packed little-endian bytes.
pub fn pack_line_vertices(vertices: &[LineVertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len() * (LineVertex::STRIDE as usize));
    for v in vertices {
        v.write_le_bytes(&mut out);
    }
    out
}

/// Packs a slice of `u32` GPU indices into little-endian bytes.
pub fn pack_u32_indices(indices: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(indices.len() * 4);
    for &idx in indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out
}
