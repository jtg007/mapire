//! Per-frame pass orchestration (shadow depth pass, 3D skybox pre-pass, main scene pass, gizmos)
//! extracted from `renderer.rs` to keep every module compact.

use crate::camera::Camera;
use crate::disp_blend::DispBlendStore;
use crate::gpu_buffers::CameraUniformSlots;
use crate::particle_gpu::{ParticleGpuCache, ParticlePipelineSet};
use crate::pipelines::{MsaaAttachments, RendererPipelines};
use crate::realtime_lighting::{CachedMapLights, RealtimeOpticsConfig};
use crate::renderer_draw::SceneDrawState;
use crate::shadow_map::ShadowMapResources;
use crate::skybox::SkyboxGpuState;
use crate::skybox_3d_preview::Skybox3dPreview;
use crate::textures::TextureCache;
use crate::vertex::DisplayMode;
use crate::viewport::ViewportRect;

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_frame_passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target_view: &wgpu::TextureView,
    width: u32,
    height: u32,
    active_vps: &[(Camera, ViewportRect)],
    clear_color: [f32; 4],
    display_mode: DisplayMode,
    sun_dir: [f32; 3],
    grid_size: f32,
    grid_plane_z: f32,
    show_grid: bool,
    z_cutaway_max: Option<f64>,
    realtime_optics: RealtimeOpticsConfig,
    cached_lights: &CachedMapLights,
    shadow_map: &ShadowMapResources,
    skybox_3d: &Skybox3dPreview,
    attachments: &MsaaAttachments,
    pipelines: &RendererPipelines,
    particle_pipelines: &ParticlePipelineSet,
    particles: &mut ParticleGpuCache,
    camera_slots: &CameraUniformSlots,
    textures: &mut TextureCache,
    disp_blend: &DispBlendStore,
    skybox: &SkyboxGpuState,
    draw_state: &SceneDrawState,
) -> (usize, usize) {
    let persp_cam = active_vps
        .iter()
        .map(|(c, _)| c)
        .find(|c| !c.kind.is_ortho());
    let has_persp = persp_cam.is_some();
    let (cam_pos, focus_pos) = if let Some(c) = persp_cam {
        let focus_dist = cached_lights
            .map_bounds
            .map(|bb| (bb.center() - c.position).length().clamp(256.0, 2048.0))
            .unwrap_or(1024.0);
        (c.position, c.position + c.basis().0 * focus_dist)
    } else {
        (active_vps[0].0.position, active_vps[0].0.position)
    };

    let run_shadows =
        realtime_optics.enable_sun_shadows && has_persp && display_mode != DisplayMode::Wireframe;
    let mut eff_cfg = realtime_optics;
    eff_cfg.enable_sun_shadows = run_shadows;
    let extracted = cached_lights.evaluate(cam_pos, focus_pos, &eff_cfg);
    shadow_map.write_lighting(queue, &extracted.uniform);

    particles.prepare_viewports(device, queue, textures, active_vps);
    camera_slots.write_viewports(
        queue,
        active_vps,
        display_mode,
        sun_dir,
        grid_size,
        grid_plane_z,
        show_grid,
        skybox.has_skybox(),
        z_cutaway_max,
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("omni_view_render_encoder"),
    });

    if run_shadows {
        shadow_map.render_shadow_pass(&mut encoder, draw_state);
    }

    let run_sky3d = realtime_optics.enable_3d_skybox_preview
        && skybox_3d.has_geometry()
        && has_persp
        && display_mode != DisplayMode::Wireframe;
    let mut draw_calls = 0usize;
    let mut instanced_draws = 0usize;
    if run_sky3d {
        skybox_3d.write_viewports(
            queue,
            active_vps,
            display_mode,
            sun_dir,
            grid_size,
            grid_plane_z,
            show_grid,
            skybox.has_skybox(),
        );
        draw_calls += skybox_3d.record_pre_pass(
            &mut encoder,
            attachments.msaa_view(),
            attachments.depth_view(),
            pipelines,
            skybox,
            textures,
            shadow_map.lighting_bg(),
            active_vps,
            clear_color,
            width,
            height,
        );
    }

    let has_gizmo = !draw_state.gizmo.is_empty();
    {
        let mut pass = attachments.begin_scene_pass(
            &mut encoder,
            target_view,
            clear_color,
            has_gizmo,
            run_sky3d,
        );
        for (slot, (cam, rect)) in active_vps.iter().enumerate() {
            let (dc, ic) = draw_state.record_viewport(
                &mut pass,
                pipelines,
                particle_pipelines,
                particles,
                camera_slots,
                textures,
                disp_blend,
                skybox,
                shadow_map.lighting_bg(),
                display_mode,
                show_grid,
                run_sky3d,
                slot,
                cam.position.as_vec3().to_array(),
                *rect,
                width,
                height,
            );
            draw_calls += dc;
            instanced_draws += ic;
        }
    }

    if has_gizmo {
        draw_calls += draw_state.gizmo.record_overlay_pass(
            &mut encoder,
            attachments.msaa_view(),
            attachments.depth_view(),
            target_view,
            &pipelines.solid,
            &pipelines.overlay_blend,
            &pipelines.line,
            camera_slots,
            textures.bind_group_for(0),
            shadow_map.lighting_bg(),
            active_vps,
            width,
            height,
        );
    }

    queue.submit(std::iter::once(encoder.finish()));
    (draw_calls, instanced_draws)
}
