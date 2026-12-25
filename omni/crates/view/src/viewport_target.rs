//! Reusable offscreen viewport color target and 4× MSAA render attachment helpers.

use crate::pipelines::MSAA_SAMPLE_COUNT;
use crate::renderer::DEPTH_FORMAT;

/// Reusable offscreen color texture + view suitable for `egui-wgpu` native texture registration
/// and headless PNG capture (resolved target for 4× MSAA).
pub struct ViewportTarget {
    format: wgpu::TextureFormat,
    texture: Option<wgpu::Texture>,
    view: Option<wgpu::TextureView>,
    size: (u32, u32),
}

impl ViewportTarget {
    /// Creates an unallocated viewport target for `format`.
    pub const fn new(format: wgpu::TextureFormat) -> Self {
        Self {
            format,
            texture: None,
            view: None,
            size: (0, 0),
        }
    }

    /// Ensures the backing texture matches `(width, height)`. Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        if self.size == (w, h) && self.view.is_some() {
            return false;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("omni_view_viewport_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.texture = Some(tex);
        self.view = Some(view);
        self.size = (w, h);
        true
    }

    #[inline]
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }

    #[inline]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    #[inline]
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.texture.as_ref()
    }

    #[inline]
    pub fn view(&self) -> Option<&wgpu::TextureView> {
        self.view.as_ref()
    }
}

/// 4× MSAA color + depth attachment pair managed lazily by `ViewRenderer`.
pub(crate) struct MsaaAttachments {
    color_format: wgpu::TextureFormat,
    msaa_tex: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,
    depth_tex: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    size: (u32, u32),
}

impl MsaaAttachments {
    pub(crate) const fn new(color_format: wgpu::TextureFormat) -> Self {
        Self {
            color_format,
            msaa_tex: None,
            msaa_view: None,
            depth_tex: None,
            depth_view: None,
            size: (0, 0),
        }
    }

    pub(crate) const fn needs_resize(&self, width: u32, height: u32) -> bool {
        self.size.0 != width || self.size.1 != height || self.depth_view.is_none()
    }

    pub(crate) fn ensure(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if !self.needs_resize(width, height) {
            return;
        }
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("omni_view_msaa_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLE_COUNT,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("omni_view_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLE_COUNT,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.msaa_view = Some(msaa_tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.depth_view = Some(depth_tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.msaa_tex = Some(msaa_tex);
        self.depth_tex = Some(depth_tex);
        self.size = (width, height);
    }

    pub(crate) fn msaa_view(&self) -> &wgpu::TextureView {
        self.msaa_view.as_ref().expect("msaa color initialized")
    }

    pub(crate) fn depth_view(&self) -> &wgpu::TextureView {
        self.depth_view.as_ref().expect("depth initialized")
    }

    pub(crate) fn begin_scene_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
        target_view: &'a wgpu::TextureView,
        clear_color: [f32; 4],
        defer_resolve_for_gizmo: bool,
        load_color: bool,
    ) -> wgpu::RenderPass<'a> {
        let color_load = if load_color {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(clear_color[0]),
                g: f64::from(clear_color[1]),
                b: f64::from(clear_color[2]),
                a: f64::from(clear_color[3]),
            })
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("omni_view_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self.msaa_view(),
                depth_slice: None,
                resolve_target: (!defer_resolve_for_gizmo).then_some(target_view),
                ops: wgpu::Operations {
                    load: color_load,
                    store: if defer_resolve_for_gizmo {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }
}
