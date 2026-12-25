//! Real-time directional shadow quality regression tests:
//! - Zero grazing-angle shadow-acne stripes under low-angle Dusk sun (`-22°`)
//! - Tight wall-to-plinth contact shadows without peter-panning
//! - Watertight `16 HU` interior roof-to-wall corner occlusion (zero sawtooth sunlight leak)

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, OffscreenRenderer, OverlayState, RealtimeOpticsConfig, RenderOptions, TextureUpload,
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
            eprintln!("SKIPPING shadow_contact_quality GPU test: NoGpuAdapter");
            None
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    }
}

#[test]
fn low_angle_dusk_sun_does_not_cause_wall_shadow_acne_stripes() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let mat = "TEST/UNIFORM_WALL";
    map.blocks.push(
        Block::from_aabb(
            "arena_floor",
            DVec3::new(-4096.0, -4096.0, -32.0),
            DVec3::new(4096.0, 4096.0, 0.0),
            mat,
        )
        .expect("floor"),
    );
    map.blocks.push(
        Block::from_aabb(
            "bunker_block",
            DVec3::new(-1200.0, -1168.0, 0.0),
            DVec3::new(-880.0, -880.0, 160.0),
            mat,
        )
        .expect("bunker"),
    );
    map.entities.push(
        Entity::point("dusk_sun", "light_environment")
            .with_property("angles", "0 117 0")
            .with_property("pitch", "-22")
            .with_property("_light", "255 176 118 420")
            .with_property("_ambient", "102 114 152 175"),
    );

    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(-490.0, -1480.0, 180.0),
        DVec3::new(-1040.0, -1168.0, 88.0),
    );
    let (w, h) = (512, 320);
    let opts = RenderOptions {
        width: w,
        height: h,
        textures: vec![solid_tex(mat, [210, 210, 210])],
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
    let rgba = offscreen
        .render_rgba(&map, &cam, &opts)
        .expect("dusk render");
    let mut min_l = f32::INFINITY;
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..8 {
        let x = -1140.0 + f64::from(i) * 32.0;
        let l = luma(sample_patch(
            &rgba,
            w,
            h,
            &cam,
            DVec3::new(x, -1168.0, 96.0),
            1,
        ));
        min_l = min_l.min(l);
        max_l = max_l.max(l);
    }
    assert!(
        (max_l - min_l) < 6.0,
        "sunlit -Y wall under low-angle Dusk sun must stay smooth without shadow-acne stripes (min={min_l:.1}, max={max_l:.1})"
    );
}

#[test]
fn thin_wall_and_roof_cast_tight_contact_shadows_without_ceiling_leak() {
    let Some(mut offscreen) = create_offscreen() else {
        return;
    };
    let mut map = Map::new();
    let mat = "TEST/UNIFORM_CONCRETE";
    map.blocks.push(
        Block::from_aabb(
            "plinth",
            DVec3::new(-4096.0, -4096.0, -32.0),
            DVec3::new(4096.0, 4096.0, 0.0),
            mat,
        )
        .expect("plinth"),
    );
    for (id, lo, hi) in [
        ("floor", [-176., -144., 0.], [144., 144., 16.]),
        ("ceil", [-176., -144., 144.], [144., 144., 160.]),
        ("wall_s", [-176., -144., 16.], [144., -128., 144.]),
        ("wall_n", [-176., 128., 16.], [144., 144., 144.]),
        ("wall_w", [-176., -128., 16.], [-160., 128., 144.]),
        ("wall_e", [128., -128., 16.], [144., 128., 144.]),
    ] {
        map.blocks
            .push(Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap());
    }
    map.entities.push(
        Entity::point("alpine_sun", "light_environment")
            .with_property("angles", "0 131 0")
            .with_property("pitch", "-42")
            .with_property("_light", "255 232 192 470")
            .with_property("_ambient", "142 174 210 220"),
    );

    // 1. Exterior wall-to-plinth shadow must anchor cleanly right against wall_n (`y = +144`).
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(-40.0, 380.0, 210.0),
        DVec3::new(-20.0, 160.0, 0.0),
    );
    let (w, h) = (512, 320);
    let opts = RenderOptions {
        width: w,
        height: h,
        textures: vec![solid_tex(mat, [215, 215, 215])],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        realtime_optics: RealtimeOpticsConfig {
            enable_sun_shadows: true,
            enable_live_lights: false,
            ..Default::default()
        },
        ..RenderOptions::default()
    };
    let rgba = offscreen.render_rgba(&map, &cam, &opts).expect("render");
    let contact = luma(sample_patch(
        &rgba,
        w,
        h,
        &cam,
        DVec3::new(-20.0, 150.0, 0.0),
        2,
    ));
    let mid_shadow = luma(sample_patch(
        &rgba,
        w,
        h,
        &cam,
        DVec3::new(-20.0, 180.0, 0.0),
        2,
    ));
    let sunlit = luma(sample_patch(
        &rgba,
        w,
        h,
        &cam,
        DVec3::new(-20.0, 320.0, 0.0),
        2,
    ));
    assert!(
        sunlit > mid_shadow + 25.0,
        "wall must cast clear shadow onto plinth (sunlit={sunlit:.1}, shadow={mid_shadow:.1})"
    );
    assert!(
        (contact - mid_shadow).abs() < 12.0,
        "shadow must stay anchored to wall base without peter-panning gap (contact={contact:.1}, shadow={mid_shadow:.1}, sunlit={sunlit:.1})"
    );

    // 2. Interior wall-to-ceiling corner (`z = 144`) must stay completely sealed against direct
    //    sunlight (zero bright sawtooth seam along the back or side walls).
    cam.look_at(DVec3::new(40.0, 0.0, 96.0), DVec3::new(-160.0, 20.0, 128.0));
    let in_rgba = offscreen.render_rgba(&map, &cam, &opts).expect("interior");
    let seam = luma(sample_patch(
        &in_rgba,
        w,
        h,
        &cam,
        DVec3::new(-160.0, 0.0, 141.0),
        1,
    ));
    let mid_wall = luma(sample_patch(
        &in_rgba,
        w,
        h,
        &cam,
        DVec3::new(-160.0, 0.0, 96.0),
        2,
    ));
    assert!(
        seam <= mid_wall + 8.0,
        "16-HU roof must seal interior wall-ceiling corner with zero sunlight leak (seam={seam:.1}, wall={mid_wall:.1})"
    );
}
