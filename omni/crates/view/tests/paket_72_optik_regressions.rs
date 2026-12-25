//! Regression GPU tests for Paket 7.2 audit fixes: non-rendering tool brushes cast zero sun
//! shadow, dynamic `playtest_overlay` syncs without full `SceneMesh` rebuild, and 3D skybox
//! shell filtering stays strictly disjoint from nearby playable geometry.

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, OffscreenRenderer, OverlayState, PlaytestOverlay, RealtimeOpticsConfig, RenderOptions,
    SelectionState, TextureUpload, ViewError, ViewKind, project_world_to_norm,
};

fn solid_tex(material: &str, rgb: [u8; 3]) -> TextureUpload {
    let mut rgba8 = Vec::with_capacity(64 * 64 * 4);
    for _ in 0..(64 * 64) {
        rgba8.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    TextureUpload {
        material: material.to_owned(),
        width: 64,
        height: 64,
        rgba8,
    }
}

fn sample_luma(rgba: &[u8], w: u32, h: u32, cam: &Camera, world: DVec3, r: i32) -> f32 {
    let [nx, ny] = project_world_to_norm(cam, world, f64::from(w) / f64::from(h)).expect("in view");
    let cx = (nx * f64::from(w)).round() as i32;
    let cy = (ny * f64::from(h)).round() as i32;
    let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
    for dy in -r..=r {
        for dx in -r..=r {
            let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[i]);
            sum[1] += f32::from(rgba[i + 1]);
            sum[2] += f32::from(rgba[i + 2]);
            count += 1.0;
        }
    }
    0.2126 * (sum[0] / count) + 0.7152 * (sum[1] / count) + 0.0722 * (sum[2] / count)
}

fn create_offscreen() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) => {
            eprintln!("SKIPPING Paket 7.2 regression GPU test: NoGpuAdapter");
            None
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    }
}

#[test]
fn tool_brushes_cast_no_shadow_and_playtest_overlay_updates_dynamically() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let mat = "TEST/BRIGHT_FLOOR";
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-1024.0, -1024.0, -32.0),
            DVec3::new(1024.0, 1024.0, 0.0),
            mat,
        )
        .expect("floor"),
    );
    map.blocks.push(
        Block::from_aabb(
            "trig",
            DVec3::new(-48.0, -48.0, 64.0),
            DVec3::new(48.0, 48.0, 320.0),
            "TOOLS/TOOLSTRIGGER",
        )
        .expect("trig"),
    );
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("angles", "0 0 0")
            .with_property("pitch", "-45")
            .with_property("_light", "255 245 225 260")
            .with_property("_ambient", "140 165 210 80"),
    );
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(260.0, -420.0, 340.0),
        DVec3::new(200.0, 40.0, 0.0),
    );
    let (w, h) = (384, 256);
    let opts = RenderOptions {
        width: w,
        height: h,
        textures: vec![solid_tex(mat, [225, 225, 225])],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        realtime_optics: RealtimeOpticsConfig {
            enable_sun_shadows: true,
            ..Default::default()
        },
        ..RenderOptions::default()
    };
    let px = offscreen
        .render_rgba(&map, &cam, &opts)
        .expect("tool shadow check");
    let under = sample_luma(&px, w, h, &cam, DVec3::new(200.0, 0.0, 0.0), 5);
    let lit = sample_luma(&px, w, h, &cam, DVec3::new(200.0, 240.0, 0.0), 5);
    assert!(
        (under - lit).abs() < 12.0,
        "TOOLS/TOOLSTRIGGER must cast zero sun shadow: under={under:.2}, lit={lit:.2}"
    );

    let (dev, queue) = (offscreen.device(), offscreen.queue());
    let mut vr = omni_view::ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
    let sel = SelectionState::default();
    let mut ov = OverlayState {
        show_grid: false,
        playtest_overlay: Some(PlaytestOverlay {
            active: true,
            vehicle_hull_center: [0.0, 0.0, 32.0],
            vehicle_half_extents: [48.0, 28.0, 20.0],
            ..Default::default()
        }),
        ..OverlayState::default()
    };
    assert!(vr.sync_scene(dev, queue, 1, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 1, &map, &sel, &ov));
    ov.playtest_overlay.as_mut().unwrap().vehicle_yaw_deg = 45.0;
    assert!(
        vr.sync_scene(dev, queue, 1, &map, &sel, &ov),
        "updating playtest_overlay must upload dynamic buffer and mark dirty"
    );
    assert!(
        !vr.sync_scene(dev, queue, 1, &map, &sel, &ov),
        "unchanged playtest_overlay must be a no-op"
    );
    assert!(vr.is_dirty());
}

#[test]
fn skybox_3d_excludes_nearby_playable_shell_and_refreshes_on_sky_cam_move() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let floor_mat = "TEST/MAIN_FLOOR";
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-256.0, -256.0, -32.0),
            DVec3::new(256.0, 256.0, 0.0),
            floor_mat,
        )
        .expect("floor"),
    );
    map.blocks.push(
        Block::from_aabb(
            "main_sky_wall",
            DVec3::new(-256.0, 256.0, 0.0),
            DVec3::new(256.0, 272.0, 512.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .expect("main_sky_wall"),
    );
    map.entities.push(
        Entity::point("sky_cam", "sky_camera")
            .with_property("origin", "0 0 -1800")
            .with_property("scale", "16"),
    );
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(0.0, -220.0, 140.0),
        DVec3::new(0.0, 3200.0, 480.0),
    );
    let opts_on = RenderOptions {
        width: 256,
        height: 160,
        textures: vec![solid_tex(floor_mat, [120, 128, 136])],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        realtime_optics: RealtimeOpticsConfig {
            enable_3d_skybox_preview: true,
            ..Default::default()
        },
        ..RenderOptions::default()
    };
    let opts_off = RenderOptions {
        realtime_optics: RealtimeOpticsConfig {
            enable_3d_skybox_preview: false,
            ..Default::default()
        },
        ..opts_on.clone()
    };
    assert_eq!(
        offscreen.render_rgba(&map, &cam, &opts_on).expect("on"),
        offscreen.render_rgba(&map, &cam, &opts_off).expect("off"),
        "playable room shell 1800 HU from sky_camera must not project into 3D skybox"
    );

    let ridge_mat = "TEST/RIDGE";
    map.blocks.push(
        Block::from_aabb(
            "sky3d_r",
            DVec3::new(-80.0, 180.0, -1800.0),
            DVec3::new(80.0, 260.0, -1680.0),
            ridge_mat,
        )
        .expect("sky3d_r"),
    );
    let opts_r = RenderOptions {
        textures: vec![
            solid_tex(floor_mat, [120, 128, 136]),
            solid_tex(ridge_mat, [230, 110, 40]),
        ],
        ..opts_on
    };
    let before = offscreen
        .render_rgba(&map, &cam, &opts_r)
        .expect("before move");
    let sc = map.entities.iter_mut().find(|e| e.id == "sky_cam").unwrap();
    sc.properties
        .insert("origin".to_owned(), "0 0 -1950".to_owned());
    let after = offscreen
        .render_rgba(&map, &cam, &opts_r)
        .expect("after move");
    assert_ne!(
        before, after,
        "moving sky_camera must refresh projected 3D skybox"
    );
}
