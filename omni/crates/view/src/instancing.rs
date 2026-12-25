//! Pure `wgpu` hardware instancing types, layouts, and back-to-front translucency sorting.

use glam::{DMat4, DVec3, DVec4};

/// Bitflags packed into `InstanceRaw::tint_flags[3]`.
pub const INSTANCE_FLAG_SELECTED: u32 = 1 << 0;
pub const INSTANCE_FLAG_ALPHA_TEST: u32 = 1 << 1;
pub const INSTANCE_FLAG_UNLIT: u32 = 1 << 2;
pub const INSTANCE_FLAG_TRANSLUCENT: u32 = 1 << 3;

/// Per-instance GPU transform & tint block (80 bytes, `VertexStepMode::Instance`, locations 3..=7).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceRaw {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    /// `xyz = linear-tinted RGB multiplier`, `w = bitflags` (`INSTANCE_FLAG_*` as integer float).
    pub tint_flags: [f32; 4],
}

impl InstanceRaw {
    pub const STRIDE: u64 = 80;

    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 3,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 16,
            shader_location: 4,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 32,
            shader_location: 5,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 48,
            shader_location: 6,
            format: wgpu::VertexFormat::Float32x4,
        },
        wgpu::VertexAttribute {
            offset: 64,
            shader_location: 7,
            format: wgpu::VertexFormat::Float32x4,
        },
    ];

    pub const fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBUTES,
        }
    }

    pub fn from_transform_and_tint(transform: [f32; 16], tint_rgb: [f32; 3], flags: u32) -> Self {
        Self {
            model_col0: [transform[0], transform[1], transform[2], transform[3]],
            model_col1: [transform[4], transform[5], transform[6], transform[7]],
            model_col2: [transform[8], transform[9], transform[10], transform[11]],
            model_col3: [transform[12], transform[13], transform[14], transform[15]],
            tint_flags: [tint_rgb[0], tint_rgb[1], tint_rgb[2], flags as f32],
        }
    }

    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self
            .model_col0
            .into_iter()
            .chain(self.model_col1)
            .chain(self.model_col2)
            .chain(self.model_col3)
            .chain(self.tint_flags)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Compact per-vertex StudioMDL buffer layout (32 bytes, `VertexStepMode::Vertex`, locations 0..=2).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstancedModelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl InstancedModelVertex {
    pub const STRIDE: u64 = 32;

    const ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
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
    ];

    pub const fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }

    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self.position.into_iter().chain(self.normal).chain(self.uv) {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// One placed StudioMDL entity emitted by `SceneMeshBuilder` for GPU hardware instancing.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInstancePlacement {
    pub model_key: String,
    /// Column-major 4×4 local-to-world transform.
    pub transform: [f32; 16],
    pub world_center: [f32; 3],
    pub selected: bool,
}

/// Contiguous opaque hardware-instanced draw slice sharing one `(model_key, submesh_idx)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueInstanceBatch {
    pub model_key: String,
    pub submesh_idx: usize,
    pub start_instance: u32,
    pub instance_count: u32,
}

/// Draw item sorted strictly back-to-front per viewport pass after all opaque geometry.
#[derive(Debug, Clone, PartialEq)]
pub enum TranslucentDrawKind {
    BrushBatch {
        tex_index: u32,
        first_index: u32,
        index_count: u32,
    },
    InstancedModel {
        model_key: String,
        submesh_idx: usize,
        instance_index: u32,
    },
}

/// Translucent brush batch or model instance annotated with its world center for depth sorting.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslucentDrawItem {
    pub world_center: [f32; 3],
    pub kind: TranslucentDrawKind,
}

/// Sorts translucent items strictly back-to-front by squared distance from `camera_pos` (descending).
pub fn sort_translucent_back_to_front(items: &mut [TranslucentDrawItem], camera_pos: [f32; 3]) {
    let cam = DVec3::from_array(camera_pos.map(f64::from));
    items.sort_by(|a, b| {
        let da = (DVec3::from_array(a.world_center.map(f64::from)) - cam).length_squared();
        let db = (DVec3::from_array(b.world_center.map(f64::from)) - cam).length_squared();
        db.total_cmp(&da)
    });
}

/// Builds a column-major 4×4 transform and world center from Source `origin` + `angles_deg`.
pub(crate) fn build_model_placement(
    model_key: &str,
    origin: DVec3,
    angles_deg: [f64; 3],
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    selected: bool,
) -> ModelInstancePlacement {
    let rot = crate::model_mesh::source_angle_matrix(angles_deg[0], angles_deg[1], angles_deg[2]);
    let mat = DMat4::from_cols(
        DVec4::from((rot.x_axis, 0.0)),
        DVec4::from((rot.y_axis, 0.0)),
        DVec4::from((rot.z_axis, 0.0)),
        DVec4::from((origin, 1.0)),
    );
    let local_center = (DVec3::from_array(bounds_min.map(f64::from))
        + DVec3::from_array(bounds_max.map(f64::from)))
        * 0.5;
    let world_center = (origin + rot * local_center).as_vec3().to_array();
    ModelInstancePlacement {
        model_key: model_key.to_owned(),
        transform: mat.as_mat4().to_cols_array(),
        world_center,
        selected,
    }
}
