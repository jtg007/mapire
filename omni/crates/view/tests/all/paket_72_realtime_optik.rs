//! Paket 7.2 GPU verification: directional sun shadow map, live `light` / `light_spot` shading,
//! animated water clock, projected `1:16 -> 1:1` 3D skybox preview, and Playtest 3D overlays.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, CommanderCursorOverlay, OffscreenRenderer, OverlayState, PlaytestOverlay,
    RealtimeOpticsConfig, RenderOptions, SceneMeshBuilder, SelectionState, TextureUpload,
    ViewError, ViewKind, project_world_to_norm,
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

fn sample_patch(rgba: &[u8], w: u32, h: u32, cam: &Camera, world: DVec3, r: i32) -> [f32; 3] {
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
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn create_offscreen() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) => {
            eprintln!("SKIPPING Paket 7.2 GPU test: NoGpuAdapter");
            None
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    }
}

#[test]
fn sun_shadow_map_darkens_pillar_shadow_and_toggles_cleanly() {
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
            "pillar",
            DVec3::new(-48.0, -48.0, 0.0),
            DVec3::new(48.0, 48.0, 384.0),
            mat,
        )
        .expect("pillar"),
    );
    // Sun from -X/+Z at 45 deg -> casts pillar shadow across x in [48, 432], y in [-48, 48], z = 0.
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
    let (w, h) = (512, 320);
    let base = RenderOptions {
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
    let no_shadow = RenderOptions {
        realtime_optics: RealtimeOpticsConfig {
            enable_sun_shadows: false,
            ..Default::default()
        },
        ..base.clone()
    };
    let px_on = offscreen
        .render_rgba(&map, &cam, &base)
        .expect("shadows on");
    let px_off = offscreen
        .render_rgba(&map, &cam, &no_shadow)
        .expect("shadows off");
    let shadow_pt = DVec3::new(200.0, 0.0, 0.0);
    let lit_pt = DVec3::new(200.0, 240.0, 0.0);
    let l_shadow_on = luma(sample_patch(&px_on, w, h, &cam, shadow_pt, 5));
    let l_lit_on = luma(sample_patch(&px_on, w, h, &cam, lit_pt, 5));
    let l_shadow_off = luma(sample_patch(&px_off, w, h, &cam, shadow_pt, 5));
    assert!(
        l_shadow_on < l_lit_on * 0.78,
        "shadowed floor must be darker than lit floor: shadow={l_shadow_on:.2}, lit={l_lit_on:.2}"
    );
    assert!(
        l_shadow_off > l_shadow_on * 1.25,
        "toggling sun shadows off must brighten shadow: off={l_shadow_off:.2}, on={l_shadow_on:.2}"
    );
}

#[test]
fn live_point_and_spot_lights_illuminate_enclosed_dark_room() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let mat = "TEST/ROOM_WALL";
    let t = 32.0;
    let slabs = [
        (
            "floor",
            DVec3::new(-256., -256., -t),
            DVec3::new(256., 256., 0.),
        ),
        (
            "ceil",
            DVec3::new(-256., -256., 256.),
            DVec3::new(256., 256., 256. + t),
        ),
        (
            "wall_n",
            DVec3::new(-256., 256., 0.),
            DVec3::new(256., 256. + t, 256.),
        ),
        (
            "wall_s",
            DVec3::new(-256., -256. - t, 0.),
            DVec3::new(256., -256., 256.),
        ),
        (
            "wall_e",
            DVec3::new(256., -256., 0.),
            DVec3::new(256. + t, 256., 256.),
        ),
        (
            "wall_w",
            DVec3::new(-256. - t, -256., 0.),
            DVec3::new(-256., 256., 256.),
        ),
    ];
    for (id, lo, hi) in slabs {
        map.blocks
            .push(Block::from_aabb(id, lo, hi, mat).expect(id));
    }
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("angles", "0 45 0")
            .with_property("pitch", "-60")
            .with_property("_light", "255 255 255 180")
            .with_property("_ambient", "60 70 90 40"),
    );
    map.entities.push(
        Entity::point("lamp", "light")
            .with_property("origin", "0 120 128")
            .with_property("_light", "255 200 120 400"),
    );
    map.entities.push(
        Entity::point("spot", "light_spot")
            .with_property("origin", "-64 96 200")
            .with_property("angles", "0 75 0")
            .with_property("pitch", "-20")
            .with_property("_light", "255 180 90 500")
            .with_property("_inner_cone", "25")
            .with_property("_cone", "45"),
    );
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(0.0, -160.0, 118.0),
        DVec3::new(0.0, 256.0, 120.0),
    );
    let (w, h) = (384, 256);
    let opts_on = RenderOptions {
        width: w,
        height: h,
        textures: vec![solid_tex(mat, [196, 196, 196])],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        realtime_optics: RealtimeOpticsConfig {
            enable_sun_shadows: true,
            enable_live_lights: true,
            ..Default::default()
        },
        ..RenderOptions::default()
    };
    let opts_off = RenderOptions {
        realtime_optics: RealtimeOpticsConfig {
            enable_sun_shadows: true,
            enable_live_lights: false,
            ..Default::default()
        },
        ..opts_on.clone()
    };
    let px_on = offscreen
        .render_rgba(&map, &cam, &opts_on)
        .expect("lights on");
    let px_off = offscreen
        .render_rgba(&map, &cam, &opts_off)
        .expect("lights off");
    let wall_on = sample_patch(&px_on, w, h, &cam, DVec3::new(0.0, 256.0, 120.0), 8);
    let wall_off = sample_patch(&px_off, w, h, &cam, DVec3::new(0.0, 256.0, 120.0), 8);
    assert!(
        luma(wall_on) > luma(wall_off) + 25.0,
        "live lights must brighten interior wall: on={wall_on:?}, off={wall_off:?}"
    );
    assert!(
        (wall_on[0] - wall_on[2]) > (wall_off[0] - wall_off[2]) + 20.0,
        "warm live lights must warm-tint interior wall: on={wall_on:?}, off={wall_off:?}"
    );
}

#[test]
fn skybox_3d_preview_water_clock_and_playtest_overlays_render_cleanly() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let ridge_mat = "TEST/SKY_RIDGE";
    let floor_mat = "TEST/MAIN_FLOOR";
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-512.0, -512.0, -32.0),
            DVec3::new(512.0, 512.0, 0.0),
            floor_mat,
        )
        .expect("floor"),
    );
    map.entities.push(
        Entity::point("sky_cam", "sky_camera")
            .with_property("origin", "0 0 -4096")
            .with_property("scale", "16"),
    );
    // 1:16 ridge projects to x in [-1600, 1600], y in [3200, 5120], z in [0, 2400].
    map.blocks.push(
        Block::from_aabb(
            "sky3d_ridge",
            DVec3::new(-100.0, 200.0, -4096.0),
            DVec3::new(100.0, 320.0, -3946.0),
            ridge_mat,
        )
        .expect("ridge"),
    );
    // Active playtest overlay DTO check (vehicle OBB + wheel rays + Commander footprint + door + I/O).
    let playtest = PlaytestOverlay {
        active: true,
        vehicle_hull_center: [0.0, 0.0, 36.0],
        vehicle_yaw_deg: 25.0,
        vehicle_pitch_deg: 0.0,
        vehicle_roll_deg: 0.0,
        vehicle_half_extents: [64.0, 36.0, 24.0],
        vehicle_blocked: false,
        wheel_rays: vec![
            ([-40.0, 28.0, 20.0], [-40.0, 28.0, 0.0], 0),
            ([40.0, 28.0, 20.0], [40.0, 28.0, -4.0], 1),
            ([40.0, -28.0, 20.0], [40.0, -28.0, 4.0], 2),
        ],
        commander_cursor: Some(CommanderCursorOverlay {
            pos: [180.0, 120.0, 4.0],
            half_extents: [48.0, 48.0, 32.0],
            yaw_deg: 15.0,
            ring_points: std::array::from_fn(|i| {
                let sc = glam::DVec2::from_angle((i as f64) * std::f64::consts::FRAC_PI_4);
                [180.0 + sc.x * 96.0, 120.0 + sc.y * 96.0, 4.0]
            }),
            valid: true,
        }),
        open_door_bounds: vec![([-128.0, 128.0, 0.0], [-64.0, 160.0, 112.0])],
        io_pulse_points: vec![[-96.0, 144.0, 96.0]],
        dynamic_models: Vec::new(),
    };
    let overlays = OverlayState {
        show_grid: false,
        playtest_overlay: Some(playtest),
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &overlays,
        &BTreeMap::new(),
        false,
    );
    assert!(
        mesh.line_vertices.len() > 80,
        "expected rich Playtest overlay geometry"
    );

    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(0.0, -320.0, 180.0),
        DVec3::new(0.0, 3600.0, 720.0),
    );
    let (w, h) = (384, 256);
    let opts_on = RenderOptions {
        width: w,
        height: h,
        textures: vec![
            solid_tex(ridge_mat, [230, 120, 45]),
            solid_tex(floor_mat, [110, 118, 128]),
        ],
        overlays,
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
    let px_on = offscreen
        .render_rgba(&map, &cam, &opts_on)
        .expect("sky3d on");
    let px_off = offscreen
        .render_rgba(&map, &cam, &opts_off)
        .expect("sky3d off");
    let changed = px_on
        .chunks_exact(4)
        .zip(px_off.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 1500,
        "projected 3D skybox ridge must visibly draw: changed={changed}"
    );

    // Verify water clock animation advances water ripple shading cleanly.
    let mut water_map = Map::new();
    let mut wb = Block::from_aabb(
        "pool",
        DVec3::new(-256., -256., -64.),
        DVec3::new(256., 256., 0.),
        "TOOLS/TOOLSNODRAW",
    )
    .expect("pool");
    let top = wb
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("+Z");
    wb.faces[top].material = "NATURE/WATER_CANALS03".to_owned();
    water_map.blocks.push(wb);
    let mut wcam = Camera::default_for(ViewKind::Perspective3D);
    wcam.look_at(DVec3::new(0.0, -240.0, 160.0), DVec3::new(0.0, 0.0, 0.0));
    let w0 = RenderOptions {
        width: 160,
        height: 120,
        realtime_optics: RealtimeOpticsConfig {
            water_time_sec: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let w1 = RenderOptions {
        realtime_optics: RealtimeOpticsConfig {
            water_time_sec: 2.5,
            ..Default::default()
        },
        ..w0.clone()
    };
    let p0 = offscreen
        .render_rgba(&water_map, &wcam, &w0)
        .expect("water t=0");
    let p1 = offscreen
        .render_rgba(&water_map, &wcam, &w1)
        .expect("water t=2.5");
    assert_ne!(p0, p1, "water_time_sec must animate water ripples");
}
