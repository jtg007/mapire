//! Paket 5.1b GPU verification: true 2-texture `WorldVertexTransition` + `$blendmodulatetexture`
//! shader blending, exact vertex alpha preservation, live `disp_overrides` alpha sculpting, and
//! fallback-to-real texture/blend invalidation without rebuilding `SceneMesh`.

use std::collections::BTreeMap;
use std::sync::{Arc, mpsc};

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Map, UvAxis};
use omni_view::{
    BlendMaterialUpload, Camera, OverlayState, SceneMeshBuilder, SelectionState, TextureUpload,
    ViewError, ViewKind, ViewportTarget, project_world_to_norm,
};

fn solid_rgba(material: &str, size: u32, rgb: [u8; 3]) -> TextureUpload {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    for _ in 0..(size * size) {
        rgba8.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    TextureUpload {
        material: material.to_owned(),
        width: size,
        height: size,
        rgba8,
    }
}

fn split_modulate_mask(size: u32, left_g: u8, right_g: u8, span_r: u8) -> TextureUpload {
    let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
    for _y in 0..size {
        for x in 0..size {
            let g = if x < size / 2 { left_g } else { right_g };
            rgba8.extend_from_slice(&[span_r, g, 0, 255]);
        }
    }
    TextureUpload {
        material: "__modulate__".to_owned(),
        width: size,
        height: size,
        rgba8,
    }
}

fn make_uv_mapped_disp_map(mat: &str, tex_size: f64, alpha: f32) -> (Map, String, usize) {
    let size = 512.0;
    let mut blk = Block::from_aabb(
        "wvt_disp",
        DVec3::new(0.0, 0.0, -32.0),
        DVec3::new(size, size, 0.0),
        mat,
    )
    .expect("valid disp block");
    let top_idx = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("top +Z face");
    let scale = size / tex_size;
    blk.faces[top_idx].u_axis = UvAxis {
        axis: DVec3::X,
        offset: 0.0,
        scale,
    };
    blk.faces[top_idx].v_axis = UvAxis {
        axis: DVec3::Y,
        offset: 0.0,
        scale,
    };
    let mut grid = DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).expect("flat power3");
    grid.alphas.fill(alpha);
    blk.faces[top_idx].displacement = Some(Arc::new(grid));
    let id = blk.id.clone();
    let mut map = Map::new();
    map.blocks.push(blk);
    (map, id, top_idx)
}

fn read_target_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &ViewportTarget,
) -> Vec<u8> {
    let (width, height) = target.size();
    let tex = target.texture().expect("allocated target texture");
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wvt_test_readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wvt_test_readback_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map recv").expect("map ok");

    let mapped = slice.get_mapped_range().expect("mapped range");
    let mut out = Vec::with_capacity((unpadded_bpr * height) as usize);
    for row in 0..(height as usize) {
        let start = row * (padded_bpr as usize);
        out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
    }
    drop(mapped);
    readback.unmap();
    out
}

fn sample_avg_rgb(rgba: &[u8], width: u32, height: u32, cam: &Camera, world: DVec3) -> [f32; 3] {
    let aspect = f64::from(width) / f64::from(height);
    let [nx, ny] = project_world_to_norm(cam, world, aspect).expect("projected point");
    let cx = (nx * f64::from(width)).round() as i32;
    let cy = (ny * f64::from(height)).round() as i32;
    let mut sum = [0.0f32; 3];
    let mut count = 0.0f32;
    for dy in -2..=2 {
        for dx in -2..=2 {
            let x = (cx + dx).clamp(0, width as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, height as i32 - 1) as u32;
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f32::from(rgba[idx]);
            sum[1] += f32::from(rgba[idx + 1]);
            sum[2] += f32::from(rgba[idx + 2]);
            count += 1.0;
        }
    }
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

fn top_down_camera() -> Camera {
    let mut cam = Camera::new_ortho(ViewKind::TopXY, DVec3::new(256.0, 256.0, 0.0), 320.0);
    cam.position = DVec3::new(256.0, 256.0, 640.0);
    cam
}

#[test]
fn displacement_vertices_preserve_exact_alpha_without_darkening_tint() {
    let (map, _, _) = make_uv_mapped_disp_map("nature/blend_alpha_check", 64.0, 128.0);
    let mesh = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert_eq!(mesh.solid_vertices.len(), 81);
    let expected_a = 128.0 / 255.0;
    for v in &mesh.solid_vertices {
        assert_eq!(v.color[0], 1.0, "R tint must remain un-darkened");
        assert_eq!(v.color[1], 1.0, "G tint must remain un-darkened");
        assert_eq!(v.color[2], 1.0, "B tint must remain un-darkened");
        assert!(
            (v.color[3] - expected_a).abs() < 1e-5,
            "color.a must store exact blend alpha: got {} vs {expected_a}",
            v.color[3]
        );
    }
}

#[test]
fn wvt_shader_blends_two_textures_with_modulate_mask_and_live_alpha_override() {
    let mut offscreen = match omni_view::OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => {
            eprintln!("SKIPPING WVT GPU test: NoGpuAdapter");
            return;
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    };
    let (device, queue) = (offscreen.device().clone(), offscreen.queue().clone());
    let mut target = ViewportTarget::new(offscreen.renderer().color_format());
    let (w, h) = (256u32, 256u32);
    target.ensure_size(&device, w, h);
    let target_view = target.view().expect("target view");
    let cam = top_down_camera();
    let mat = "nature/blend_mod_test";
    let (map, bid, top_idx) = make_uv_mapped_disp_map(mat, 64.0, 128.0);
    let overlays = OverlayState {
        show_grid: false,
        ..OverlayState::default()
    };

    // Upload red base1, blue base2, and split modulate mask (left g=0.25 -> blue, right g=0.75 -> red).
    offscreen.upload_blend_material(&BlendMaterialUpload {
        material: mat.to_owned(),
        base: solid_rgba(mat, 64, [220, 40, 40]),
        base2: Some(solid_rgba("__base2__", 64, [40, 80, 220])),
        blend_modulate: Some(split_modulate_mask(64, 64, 191, 26)),
        base_transform: [1.0, 1.0, 0.0, 0.0],
        base2_transform: [1.0, 1.0, 0.0, 0.0],
        blend_mask_transform: [1.0, 1.0, 0.0, 0.0],
        seamless_scale: None,
    });

    offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        1,
        &map,
        &SelectionState::default(),
        &overlays,
    );
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        1,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );
    let rgba = read_target_rgba(&device, &queue, &target);
    let left_rgb = sample_avg_rgb(&rgba, w, h, &cam, DVec3::new(128.0, 256.0, 0.0));
    let right_rgb = sample_avg_rgb(&rgba, w, h, &cam, DVec3::new(384.0, 256.0, 0.0));
    assert!(
        left_rgb[2] > left_rgb[0] + 40.0,
        "left half (g=0.25, alpha=128) must be blue-dominant: {left_rgb:?}"
    );
    assert!(
        right_rgb[0] > right_rgb[2] + 40.0,
        "right half (g=0.75, alpha=128) must be red-dominant: {right_rgb:?}"
    );

    // Live alpha override at SAME scene_version=1 must flip right half to blue without full rebuild.
    let mut ov_grid = map.blocks[0].faces[top_idx]
        .displacement
        .as_deref()
        .unwrap()
        .clone();
    ov_grid.alphas.fill(255.0);
    let mut ov_overlays = overlays.clone();
    ov_overlays
        .disp_overrides
        .insert((bid.clone(), top_idx), Arc::new(ov_grid));
    let uploads_before = offscreen.renderer().upload_count();
    let changed = offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        1,
        &map,
        &SelectionState::default(),
        &ov_overlays,
    );
    assert!(changed, "live alpha override must mark GPU buffer dirty");
    assert_eq!(offscreen.renderer().upload_count(), uploads_before + 1);
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        2,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );
    let rgba_after = read_target_rgba(&device, &queue, &target);
    let right_after = sample_avg_rgb(&rgba_after, w, h, &cam, DVec3::new(384.0, 256.0, 0.0));
    assert!(
        right_after[2] > right_after[0] + 40.0,
        "right half after alpha=255 live override must flip blue-dominant: {right_after:?}"
    );

    // Flipping alpha=0 via live override must turn left half red-dominant too.
    let mut ov_zero = map.blocks[0].faces[top_idx]
        .displacement
        .as_deref()
        .unwrap()
        .clone();
    ov_zero.alphas.fill(0.0);
    ov_overlays
        .disp_overrides
        .insert((bid, top_idx), Arc::new(ov_zero));
    offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        1,
        &map,
        &SelectionState::default(),
        &ov_overlays,
    );
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        3,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );
    let rgba_zero = read_target_rgba(&device, &queue, &target);
    let left_zero = sample_avg_rgb(&rgba_zero, w, h, &cam, DVec3::new(128.0, 256.0, 0.0));
    assert!(
        left_zero[0] > left_zero[2] + 40.0,
        "left half after alpha=0 live override must flip red-dominant: {left_zero:?}"
    );
}

#[test]
fn fallback_blend_entry_is_invalidated_by_single_texture_and_blend_uploads() {
    let mut offscreen = match omni_view::OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => {
            eprintln!("SKIPPING WVT invalidation GPU test: NoGpuAdapter");
            return;
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    };
    let (device, queue) = (offscreen.device().clone(), offscreen.queue().clone());
    let mut target = ViewportTarget::new(offscreen.renderer().color_format());
    let (w, h) = (128u32, 128u32);
    target.ensure_size(&device, w, h);
    let target_view = target.view().expect("target view");
    let cam = top_down_camera();
    let mat = "nature/blend_lazy_refresh";
    let (map, _, _) = make_uv_mapped_disp_map(mat, 128.0, 255.0);
    let overlays = OverlayState {
        show_grid: false,
        ..OverlayState::default()
    };

    // First draw builds fallback entry before any real texture is uploaded.
    offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        1,
        &map,
        &SelectionState::default(),
        &overlays,
    );
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        1,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );

    // Upload real green single texture (128x128) at SAME scene_version -> must immediately replace fallback.
    offscreen.upload_texture(&solid_rgba(mat, 128, [30, 220, 40]));
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        2,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );
    let rgba_green = read_target_rgba(&device, &queue, &target);
    let green_rgb = sample_avg_rgb(&rgba_green, w, h, &cam, DVec3::new(256.0, 256.0, 0.0));
    assert!(
        green_rgb[1] > green_rgb[0] + 40.0 && green_rgb[1] > green_rgb[2] + 40.0,
        "single texture upload must replace fallback disp blend entry: {green_rgb:?}"
    );

    // Upload real 2-texture blend (red base1, blue base2) at alpha=255 -> must immediately render blue.
    offscreen.upload_blend_material(&BlendMaterialUpload {
        material: mat.to_owned(),
        base: solid_rgba(mat, 128, [220, 40, 40]),
        base2: Some(solid_rgba("__base2__", 128, [40, 80, 220])),
        blend_modulate: None,
        base_transform: [1.0, 1.0, 0.0, 0.0],
        base2_transform: [1.0, 1.0, 0.0, 0.0],
        blend_mask_transform: [1.0, 1.0, 0.0, 0.0],
        seamless_scale: None,
    });
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        target_view,
        w,
        h,
        3,
        &cam,
        [0.05, 0.05, 0.06, 1.0],
    );
    let rgba_blue = read_target_rgba(&device, &queue, &target);
    let blue_rgb = sample_avg_rgb(&rgba_blue, w, h, &cam, DVec3::new(256.0, 256.0, 0.0));
    assert!(
        blue_rgb[2] > blue_rgb[0] + 40.0 && blue_rgb[2] > blue_rgb[1] + 40.0,
        "blend material upload must replace single texture disp entry: {blue_rgb:?}"
    );
}
