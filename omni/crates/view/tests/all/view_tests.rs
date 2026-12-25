use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{Aabb, Block, Entity, Map, Plane};
use omni_view::{
    Camera, ClipPlanePreview, DEFAULT_CLEAR_COLOR, DisplayMode, OffscreenRenderer, OverlayState,
    PickHit, QuadCameras, RenderOptions, SceneMeshBuilder, ScenePicker, SelectionState,
    TextureUpload, ViewError, ViewKind, ViewportRect, ViewportTarget,
};

fn init_offscreen_or_skip_on_wine() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(renderer) => Some(renderer),
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => {
            eprintln!("skipping GPU assertion under Wine/Windows without adapter");
            None
        }
        Err(err) => panic!("OffscreenRenderer::new() must succeed on Linux GPU: {err}"),
    }
}

fn build_5000_block_benchmark_map() -> Map {
    let mut map = Map::new();
    let materials = [
        "dev/dev_measuregeneric01b",
        "dev/dev_measurewall01a",
        "metal/roof_sheet01",
        "wood/door_panel01",
    ];
    let cols = 100usize;
    let rows = 50usize;
    map.blocks.reserve(cols * rows);
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let x0 = (c as f64) * 96.0;
            let y0 = (r as f64) * 96.0;
            let h = 48.0 + ((idx % 5) as f64) * 24.0;
            let block = Block::from_aabb(
                format!("bench_b_{idx:04}"),
                DVec3::new(x0, y0, 0.0),
                DVec3::new(x0 + 64.0, y0 + 64.0, h),
                materials[idx % materials.len()],
            )
            .expect("valid benchmark block");
            map.blocks.push(block);
        }
    }
    assert_eq!(map.blocks.len(), 5_000);
    map
}

#[test]
fn benchmark_5000_blocks_real_gpu_fps() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let map = build_5000_block_benchmark_map();
    let mut camera = Camera::new_perspective(DVec3::new(-400.0, -400.0, 900.0), 35.0, -28.0);
    camera.look_at(
        DVec3::new(-400.0, -400.0, 900.0),
        DVec3::new(4800.0, 2400.0, 64.0),
    );
    let opts = RenderOptions {
        width: 1280,
        height: 720,
        display_mode: DisplayMode::Textured,
        ..RenderOptions::default()
    };

    let stats = offscreen
        .benchmark_frames(&map, &camera, &opts, 100)
        .expect("5000-block benchmark must succeed");

    eprintln!(
        "5000-block GPU benchmark: adapter='{}' tris={} draw_calls={} frames={} elapsed={:.4}s fps={:.1}",
        stats.adapter_name,
        stats.triangle_count,
        stats.draw_calls,
        stats.frames,
        stats.elapsed_secs,
        stats.fps,
    );

    assert_eq!(stats.frames, 100);
    assert_eq!(stats.triangle_count, 5_000 * 12);
    assert!(
        stats.draw_calls <= 16,
        "expected batched draw calls <= 16, got {}",
        stats.draw_calls
    );
    assert!(
        cfg!(ci) || stats.fps >= 60.0,
        "5,000-block GPU FPS must be >= 60.0 (target >= 144), measured {:.1} FPS on {}",
        stats.fps,
        stats.adapter_name
    );
}

#[test]
fn idle_dirty_gate_performs_zero_gpu_redraws() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let map = Map::sealed_test_room().expect("valid test room");
    let selection = SelectionState::default();
    let overlays = OverlayState::default();
    let mut camera = Camera::default_for(ViewKind::Perspective3D);
    camera.look_at(DVec3::new(48.0, 48.0, 72.0), DVec3::new(260.0, 180.0, 96.0));

    let device = offscreen.device().clone();
    let queue = offscreen.queue().clone();
    let uploaded = offscreen
        .renderer_mut()
        .sync_scene(&device, &queue, 1, &map, &selection, &overlays);
    assert!(uploaded);
    let uploads_after_first = offscreen.renderer().upload_count();

    // Same scene version must skip rebuild & upload.
    assert!(
        !offscreen
            .renderer_mut()
            .sync_scene(&device, &queue, 1, &map, &selection, &overlays)
    );
    assert_eq!(offscreen.renderer().upload_count(), uploads_after_first);

    let mut target = ViewportTarget::new(offscreen.renderer().color_format());
    assert!(target.ensure_size(&device, 640, 360));
    assert!(!target.ensure_size(&device, 640, 360));
    let rect = ViewportRect {
        x: 0,
        y: 0,
        width: 640,
        height: 360,
    };
    let view = target.view().expect("viewport target allocated");

    assert!(offscreen.renderer_mut().render_if_dirty(
        &device,
        &queue,
        view,
        640,
        360,
        1,
        &[(camera, rect)],
        DEFAULT_CLEAR_COLOR,
    ));
    assert_eq!(offscreen.renderer().render_count(), 1);
    assert!(!offscreen.renderer().is_dirty());

    // 10 consecutive idle ticks must perform ZERO redraws.
    for _ in 0..10 {
        assert!(!offscreen.renderer_mut().render_if_dirty(
            &device,
            &queue,
            view,
            640,
            360,
            1,
            &[(camera, rect)],
            DEFAULT_CLEAR_COLOR,
        ));
    }
    assert_eq!(offscreen.renderer().render_count(), 1);

    // Camera bump triggers exactly one redraw.
    assert!(offscreen.renderer_mut().render_if_dirty(
        &device,
        &queue,
        view,
        640,
        360,
        2,
        &[(camera, rect)],
        DEFAULT_CLEAR_COLOR,
    ));
    assert_eq!(offscreen.renderer().render_count(), 2);

    // Display mode change marks dirty and triggers one redraw, then stays idle.
    offscreen
        .renderer_mut()
        .set_display_mode(DisplayMode::Wireframe);
    assert!(
        offscreen
            .renderer_mut()
            .sync_scene(&device, &queue, 1, &map, &selection, &overlays)
    );
    assert!(offscreen.renderer_mut().render_if_dirty(
        &device,
        &queue,
        view,
        640,
        360,
        2,
        &[(camera, rect)],
        DEFAULT_CLEAR_COLOR,
    ));
    assert_eq!(offscreen.renderer().render_count(), 3);
    assert!(!offscreen.renderer_mut().render_if_dirty(
        &device,
        &queue,
        view,
        640,
        360,
        2,
        &[(camera, rect)],
        DEFAULT_CLEAR_COLOR,
    ));
}

#[test]
fn picking_accuracy_across_all_four_views_and_hidden_ids() {
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "pillar_front",
            DVec3::new(0.0, -32.0, 0.0),
            DVec3::new(64.0, 32.0, 128.0),
            "dev/wall",
        )
        .expect("pillar_front"),
    );
    map.blocks.push(
        Block::from_aabb(
            "pillar_back",
            DVec3::new(160.0, -32.0, 0.0),
            DVec3::new(224.0, 32.0, 128.0),
            "dev/wall",
        )
        .expect("pillar_back"),
    );
    map.entities.push(
        Entity::point("light_a", "light")
            .with_property("origin", "112 0 64")
            .with_property("angles", "0 45 0"),
    );
    let door_block = Block::from_aabb(
        "door_leaf",
        DVec3::new(280.0, -24.0, 0.0),
        DVec3::new(296.0, 24.0, 112.0),
        "wood/door",
    )
    .expect("door_leaf");
    map.entities
        .push(Entity::brush("door_main", "func_door", vec![door_block]));

    let hidden = BTreeSet::new();
    let picker = ScenePicker::build(&map, &hidden);
    assert_eq!(picker.triangle_count(), 3 * 12);
    assert_eq!(picker.entity_obb_count(), 1);

    // 1) Perspective3D looking along +X hits pillar_front west face (-X, face_index 0).
    let mut cam3d = Camera::new_perspective(DVec3::new(-160.0, 0.0, 64.0), 0.0, 0.0);
    cam3d.look_at(DVec3::new(-160.0, 0.0, 64.0), DVec3::new(32.0, 0.0, 64.0));
    match picker.pick(cam3d.screen_ray(0.5, 0.5, 16.0 / 9.0)) {
        Some(PickHit::BlockFace {
            block_id,
            face_index,
            distance,
            point,
            ..
        }) => {
            assert_eq!(block_id, "pillar_front");
            assert_eq!(face_index, 0);
            assert!((distance - 160.0).abs() < 1e-6);
            assert!(point.x.abs() < 1e-6);
        }
        other => panic!("expected pillar_front face 0, got {other:?}"),
    }

    // 2) TopXY centered on light_a picks the point entity.
    let cam_top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(112.0, 0.0, 64.0), 256.0);
    assert!(matches!(
        picker.pick(cam_top.screen_ray(0.5, 0.5, 1.0)),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "light_a"
    ));

    // 3) FrontXZ centered on door_main picks the brush entity.
    let cam_front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(288.0, 0.0, 56.0), 256.0);
    assert!(matches!(
        picker.pick(cam_front.screen_ray(0.5, 0.5, 1.0)),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "door_main"
    ));

    // 4) SideYZ looking along -X hits door_main first (highest X = 296).
    let cam_side = Camera::new_ortho(ViewKind::SideYZ, DVec3::new(0.0, 0.0, 56.0), 256.0);
    assert!(matches!(
        picker.pick(cam_side.screen_ray(0.5, 0.5, 1.0)),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "door_main"
    ));

    // 5) Hiding pillar_front lets the same Perspective3D ray hit light_a, then pillar_back.
    let mut hidden_set = BTreeSet::from(["pillar_front".to_owned()]);
    let picker_hidden = ScenePicker::build(&map, &hidden_set);
    assert!(matches!(
        picker_hidden.pick(cam3d.screen_ray(0.5, 0.5, 16.0 / 9.0)),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "light_a"
    ));

    hidden_set.insert("light_a".to_owned());
    let picker_hidden2 = ScenePicker::build(&map, &hidden_set);
    assert!(matches!(
        picker_hidden2.pick(cam3d.screen_ray(0.5, 0.5, 16.0 / 9.0)),
        Some(PickHit::BlockFace { block_id, face_index: 0, .. }) if block_id == "pillar_back"
    ));
}

#[test]
fn offscreen_png_single_quad_and_display_modes_with_leak_polyline() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let mut map = Map::sealed_test_room().expect("valid test room");
    map.entities.push(
        Entity::point("spawn_imp", "emp_info_player_imp").with_property("origin", "240 160 40"),
    );
    map.entities
        .push(Entity::point("spawn_nf", "emp_info_player_nf").with_property("origin", "280 96 40"));

    let mut custom_rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let idx = (y * 64 + x) * 4;
            let hi = ((x / 8) + (y / 8)) % 2 == 0;
            custom_rgba[idx] = if hi { 190 } else { 115 };
            custom_rgba[idx + 1] = if hi { 170 } else { 100 };
            custom_rgba[idx + 2] = if hi { 145 } else { 88 };
            custom_rgba[idx + 3] = 255;
        }
    }

    let mut selection = SelectionState::default();
    selection.selected_blocks.insert("wall_east".to_owned());
    selection.selected_faces.insert(("floor".to_owned(), 5));

    let overlays = OverlayState {
        show_grid: true,
        grid_size: 64.0,
        grid_extent: 512.0,
        grid_plane_z: 0.5,
        leak_polyline: vec![
            [192.0, 128.0, 128.0],
            [280.0, 128.0, 88.0],
            [380.0, 128.0, 64.0],
        ],
        box_preview: Some(
            Aabb::new(DVec3::new(120.0, 32.0, 0.0), DVec3::new(168.0, 80.0, 48.0)).unwrap(),
        ),
        clip_plane_preview: Some(ClipPlanePreview {
            points: vec![
                DVec3::new(120.0, 180.0, 0.0),
                DVec3::new(220.0, 220.0, 120.0),
            ],
            plane: Plane::from_normal_distance(DVec3::new(0.0, -1.0, 1.0), 0.0).ok(),
            half_extent: 64.0,
        }),
        ..OverlayState::default()
    };

    let opts = RenderOptions {
        width: 320,
        height: 180,
        display_mode: DisplayMode::Textured,
        selection,
        overlays,
        textures: vec![TextureUpload {
            material: "DEV/DEV_MEASUREWALL01A".to_owned(),
            width: 64,
            height: 64,
            rgba8: custom_rgba,
        }],
        ..RenderOptions::default()
    };

    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(DVec3::new(36.0, 36.0, 72.0), DVec3::new(270.0, 130.0, 76.0));

    let png = offscreen
        .render_map_png(&map, &cam, &opts)
        .expect("render_map_png must succeed");
    assert_valid_png_chunks(&png, 320, 180);
    let rgba = offscreen
        .render_rgba(&map, &cam, &opts)
        .expect("render_rgba must succeed");

    let mut distinct = BTreeSet::new();
    let mut vivid_red_pixels = 0usize;
    for px in rgba.chunks_exact(4) {
        distinct.insert([px[0] / 8, px[1] / 8, px[2] / 8]);
        if px[0] >= 200 && px[1] <= 80 && px[2] <= 80 {
            vivid_red_pixels += 1;
        }
    }
    assert!(distinct.len() >= 15);
    assert!(vivid_red_pixels >= 10);

    // Verify Shaded and Wireframe display modes render cleanly too.
    for mode in [DisplayMode::Shaded, DisplayMode::Wireframe] {
        let mut mode_opts = opts.clone();
        mode_opts.display_mode = mode;
        mode_opts.textures.clear();
        let mode_png = offscreen
            .render_map_png(&map, &cam, &mode_opts)
            .expect("mode render_map_png must succeed");
        assert_eq!(&mode_png[..8], b"\x89PNG\r\n\x1a\n");
    }

    // Verify 4-view Quad PNG rendering and empty-map rendering.
    let mut quad_opts = opts.clone();
    quad_opts.width = 400;
    quad_opts.height = 300;
    quad_opts.textures.clear();
    quad_opts.selection.hidden_ids.insert("ceiling".to_owned());
    let mut quad_cams = QuadCameras {
        perspective: cam,
        ..QuadCameras::default()
    };
    let room_bounds = Aabb::new(
        DVec3::new(-16.0, -16.0, -16.0),
        DVec3::new(400.0, 272.0, 176.0),
    )
    .expect("bounds");
    quad_cams.top.frame_bounds(&room_bounds);
    quad_cams.front.frame_bounds(&room_bounds);
    quad_cams.side.frame_bounds(&room_bounds);

    let quad_png = offscreen
        .render_quad_png(&map, &quad_cams, &quad_opts)
        .expect("render_quad_png must succeed");
    assert_valid_png_chunks(&quad_png, 400, 300);

    let empty_png = offscreen
        .render_map_png(
            &Map::new(),
            &cam,
            &RenderOptions {
                width: 128,
                height: 128,
                ..Default::default()
            },
        )
        .expect("empty map render must succeed");
    assert_valid_png_chunks(&empty_png, 128, 128);
}

fn assert_valid_png_chunks(bytes: &[u8], expected_w: u32, expected_h: u32) {
    assert!(bytes.len() > 33, "PNG too small");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let (mut saw_ihdr, mut saw_idat, mut saw_iend) = (false, false, false);
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data = &bytes[pos + 8..pos + 8 + len];
        let crc = u32::from_be_bytes(bytes[pos + 8 + len..pos + 12 + len].try_into().unwrap());
        let mut calc = 0xFFFF_FFFFu32;
        for &b in ctype.iter().chain(data.iter()) {
            calc ^= u32::from(b);
            for _ in 0..8 {
                calc = (calc >> 1) ^ (0xEDB8_8320 & (calc & 1).wrapping_neg());
            }
        }
        assert_eq!(crc, !calc, "PNG CRC mismatch");
        match &ctype {
            b"IHDR" => {
                assert_eq!(data.len(), 13);
                assert_eq!(
                    u32::from_be_bytes(data[0..4].try_into().unwrap()),
                    expected_w
                );
                assert_eq!(
                    u32::from_be_bytes(data[4..8].try_into().unwrap()),
                    expected_h
                );
                saw_ihdr = true;
            }
            b"IDAT" => saw_idat = !data.is_empty(),
            b"IEND" => saw_iend = true,
            _ => {}
        }
        pos += 12 + len;
    }
    assert!(saw_ihdr && saw_idat && saw_iend && pos == bytes.len());
}

/// Clips and triggers are invisible in the game, so they are drawn see-through.
#[test]
fn helper_blocks_do_not_hide_what_they_cover() {
    let mut map = Map::new();
    for (i, material) in [
        "TOOLS/TOOLSPLAYERCLIP",
        "TOOLS/TOOLSTRIGGER",
        "BRICK/BRICKWALL001A",
    ]
    .into_iter()
    .enumerate()
    {
        let x = i as f64 * 256.0;
        let (min, max) = (DVec3::new(x, 0.0, 0.0), DVec3::new(x + 128.0, 128.0, 128.0));
        let block = Block::from_aabb(format!("b-{i}"), min, max, material).expect("block");
        map.blocks.push(block);
    }
    let scene = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    let seen: BTreeSet<_> = scene
        .translucent_brush_batches
        .iter()
        .map(|b| b.material.as_str())
        .collect();
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["tools/toolsplayerclip", "tools/toolstrigger"]
    );
    assert_eq!(scene.solid_batches.len(), 1, "the wall stays solid");
}
