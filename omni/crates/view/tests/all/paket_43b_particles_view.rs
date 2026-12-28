//! Integration tests for Wave 1B `omni-view` `.pcf` particle simulation, software preview,
//! and GPU billboard rendering (alpha smoke + additive fire + ortho views).

use glam::DVec3;
use omni_map::{Block, Map};
use omni_view::{
    Camera, MAX_BILLBOARDS_PER_EFFECT, OffscreenRenderer, OverlayState, ParticleBillboard,
    RenderOptions, ViewError, ViewKind, ViewParticleEffect, ViewParticleLayerDef,
    evaluate_particle_effect, render_particle_preview_software, synthesize_particle_sprite_rgba,
};

fn init_offscreen_or_skip_on_wine() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => None,
        Err(err) => panic!("OffscreenRenderer::new() must succeed on Linux GPU: {err}"),
    }
}

fn flame_effect() -> ViewParticleEffect {
    ViewParticleEffect {
        name: "building_flame".to_owned(),
        layers: vec![ViewParticleLayerDef {
            name: "core".to_owned(),
            material: "particles/fire_burning_character_depthblend".to_owned(),
            additive: true,
            overbright: 1.8,
            base_color: [255, 190, 80, 255],
            color1: [255, 220, 120, 255],
            color2: [255, 90, 20, 255],
            base_radius: 18.0,
            radius_min: 14.0,
            radius_max: 24.0,
            radius_start_scale: 0.6,
            radius_end_scale: 1.4,
            emit_rate: 24.0,
            max_particles: 64,
            lifetime_min: 0.5,
            lifetime_max: 0.9,
            spawn_radius_max: 14.0,
            spawn_bias: [1.0, 1.0, 0.2],
            local_vel_min: [40.0, 0.0, 40.0],
            local_vel_max: [70.0, 10.0, 90.0],
            gravity: [0.0, 0.0, 140.0],
            drag: 0.8,
            spin_deg_per_sec: 90.0,
            ..Default::default()
        }],
    }
}

fn burst_and_trail_effect() -> ViewParticleEffect {
    ViewParticleEffect {
        name: "explosion_nuke".to_owned(),
        layers: vec![
            ViewParticleLayerDef {
                name: "flash".to_owned(),
                material: "particles/flash_glow".to_owned(),
                additive: true,
                overbright: 2.0,
                burst_count: 20,
                emit_rate: 0.0,
                max_particles: 32,
                lifetime_min: 0.7,
                lifetime_max: 1.0,
                speed_min: 40.0,
                speed_max: 140.0,
                drag: 1.2,
                ..Default::default()
            },
            ViewParticleLayerDef {
                name: "sparks".to_owned(),
                material: "particles/spark_trail".to_owned(),
                additive: true,
                burst_count: 48,
                emit_rate: 0.0,
                max_particles: 64,
                lifetime_min: 0.5,
                lifetime_max: 0.9,
                speed_min: 140.0,
                speed_max: 260.0,
                gravity: [0.0, 0.0, -300.0],
                drag: 0.4,
                is_trail: true,
                trail_length_scale: 0.10,
                base_radius: 4.0,
                ..Default::default()
            },
        ],
    }
}

#[test]
fn deterministic_eval_burst_loop_trail_and_cap() {
    let flame = flame_effect();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    evaluate_particle_effect(&flame, DVec3::ZERO, [0.0, 30.0, 0.0], 0.8, 42, &mut a);
    evaluate_particle_effect(&flame, DVec3::ZERO, [0.0, 30.0, 0.0], 0.8, 42, &mut b);
    assert!(!a.is_empty());
    assert_eq!(a, b);
    for bb in &a {
        assert!(bb.pos.iter().all(|v| v.is_finite()));
        assert!(bb.vel.iter().all(|v| v.is_finite()));
        assert!(bb.radius.is_finite() && bb.radius > 0.0 && bb.rotation_rad.is_finite());
        assert!(bb.color_rgba.iter().all(|v| v.is_finite()));
    }

    let burst = burst_and_trail_effect();
    let (mut t0, mut t_loop) = (Vec::new(), Vec::new());
    // max_delay (0.0) + max_life (1.0) + 0.8 = 1.8s cycle period.
    evaluate_particle_effect(&burst, DVec3::ZERO, [0.0; 3], 0.25, 7, &mut t0);
    evaluate_particle_effect(&burst, DVec3::ZERO, [0.0; 3], 2.05, 7, &mut t_loop);
    assert!(!t0.is_empty() && t0.len() == t_loop.len());
    assert!(t0.iter().any(|p| p.is_trail && p.trail_len > 0.0));
    for (p0, p1) in t0.iter().zip(&t_loop) {
        assert!((p0.pos[0] - p1.pos[0]).abs() < 1e-4 && (p0.pos[2] - p1.pos[2]).abs() < 1e-4);
    }

    let huge = ViewParticleEffect {
        name: "cap_test".to_owned(),
        layers: (0..4)
            .map(|i| ViewParticleLayerDef {
                name: format!("l{i}"),
                burst_count: 250,
                emit_rate: 0.0,
                max_particles: 300,
                lifetime_min: 1.0,
                lifetime_max: 1.0,
                ..Default::default()
            })
            .collect(),
    };
    let mut capped = Vec::new();
    evaluate_particle_effect(&huge, DVec3::ZERO, [0.0; 3], 0.2, 99, &mut capped);
    assert_eq!(capped.len(), MAX_BILLBOARDS_PER_EFFECT);
}

#[test]
fn procedural_sprites_and_software_preview_glow_and_orbit() {
    for (mat, add) in [
        ("particles/fire_core", true),
        ("particles/smoke_plume", false),
        ("particles/canyon_rain", true),
        ("particles/glycen_snow", false),
    ] {
        let rgba = synthesize_particle_sprite_rgba(mat, add, 64);
        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert_eq!(rgba[3], 0, "top-left corner alpha must be 0 for {mat}");
        assert!(
            rgba[((32 * 64) + 32) * 4 + 3] > 120,
            "center alpha too dim for {mat}"
        );
    }

    let effect = flame_effect();
    let img_empty =
        render_particle_preview_software(&ViewParticleEffect::default(), &[], 0.0, 0.4, 160, 120);
    let img_yaw0 = render_particle_preview_software(&effect, &[], 0.0, 0.4, 160, 120);
    let img_yaw90 = render_particle_preview_software(&effect, &[], 90.0, 0.4, 160, 120);
    assert_eq!(img_yaw0.len(), 160 * 120 * 4);

    let sum_luma = |buf: &[u8]| {
        buf.chunks_exact(4)
            .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
            .sum::<f64>()
    };
    let delta_vs_empty = sum_luma(&img_yaw0) - sum_luma(&img_empty);
    assert!(
        delta_vs_empty > 4_000.0,
        "preview must glow above backdrop (delta={delta_vs_empty})"
    );
    let yaw_diff = img_yaw0
        .chunks_exact(4)
        .zip(img_yaw90.chunks_exact(4))
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 4 || a[1].abs_diff(b[1]) > 4 || a[2].abs_diff(b[2]) > 4
        })
        .count();
    assert!(
        yaw_diff > 60,
        "yaw 0->90 deg should move particle cloud ({yaw_diff} px)"
    );
}

#[test]
fn gpu_offscreen_renders_alpha_smoke_and_additive_fire_in_3d_and_ortho() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-512.0, -512.0, -16.0),
            DVec3::new(512.0, 512.0, 0.0),
            "dev/ground",
        )
        .expect("floor block"),
    );
    let mut cam_3d = Camera::new_perspective(DVec3::new(-220.0, -220.0, 140.0), 45.0, -18.0);
    cam_3d.look_at(
        DVec3::new(-220.0, -220.0, 140.0),
        DVec3::new(0.0, 0.0, 48.0),
    );
    let cam_top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 48.0), 192.0);
    let base_opts = RenderOptions {
        width: 320,
        height: 240,
        ..RenderOptions::default()
    };
    let fx_opts = RenderOptions {
        width: 320,
        height: 240,
        overlays: OverlayState {
            particle_billboards: vec![
                ParticleBillboard {
                    pos: [0.0, 0.0, 56.0],
                    vel: [0.0, 0.0, 40.0],
                    radius: 64.0,
                    rotation_rad: 0.2,
                    color_rgba: [0.55, 0.55, 0.58, 0.72],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    material: "particles/smoke_puff".to_owned(),
                    additive: false,
                    is_trail: false,
                    trail_len: 0.0,
                },
                ParticleBillboard {
                    pos: [0.0, 0.0, 42.0],
                    vel: [0.0, 0.0, 90.0],
                    radius: 56.0,
                    rotation_rad: 0.0,
                    color_rgba: [2.0, 1.15, 0.35, 0.95],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    material: "particles/fire_glow".to_owned(),
                    additive: true,
                    is_trail: false,
                    trail_len: 0.0,
                },
            ],
            ..OverlayState::default()
        },
        ..RenderOptions::default()
    };
    let center_mean_r = |rgba: &[u8]| -> f64 {
        let mut sum = 0.0;
        for y in 80..160 {
            for x in 120..200 {
                sum += f64::from(rgba[(y * 320 + x) * 4]);
            }
        }
        sum / (80.0 * 80.0)
    };
    let base_3d = offscreen
        .render_rgba(&map, &cam_3d, &base_opts)
        .expect("base 3d");
    let fx_3d = offscreen
        .render_rgba(&map, &cam_3d, &fx_opts)
        .expect("fx 3d");
    assert!(
        center_mean_r(&fx_3d) > center_mean_r(&base_3d) + 18.0,
        "3D render must brighten center"
    );
    let base_top = offscreen
        .render_rgba(&map, &cam_top, &base_opts)
        .expect("base top");
    let fx_top = offscreen
        .render_rgba(&map, &cam_top, &fx_opts)
        .expect("fx top");
    assert!(
        center_mean_r(&fx_top) > center_mean_r(&base_top) + 18.0,
        "TopXY render must brighten center"
    );
}

#[test]
fn large_radius_trail_particles_never_panic_on_clamp() {
    let make_layer = |radius: f32, trail_length_scale: f32| ViewParticleLayerDef {
        name: "huge_trail".to_owned(),
        material: "particles/spark_streak".to_owned(),
        emit_rate: 16.0,
        max_particles: 16,
        lifetime_min: 1.0,
        lifetime_max: 1.5,
        base_radius: radius,
        radius_min: radius,
        radius_max: radius,
        speed_min: 120.0,
        speed_max: 240.0,
        additive: true,
        is_trail: true,
        trail_length_scale,
        ..ViewParticleLayerDef::default()
    };
    let sys = ViewParticleEffect {
        name: "huge_cannon_trail".to_owned(),
        layers: vec![
            make_layer(128.5086, 400.0), // exact radius*2 > 256.0 with param > 1.0
            make_layer(320.0, 0.12),     // radius*2 = 640.0 > 256.0 with param <= 1.0
        ],
    };
    let mut out = Vec::new();
    evaluate_particle_effect(&sys, DVec3::ZERO, [0.0, 0.0, 0.0], 0.5, 42, &mut out);
    assert!(
        !out.is_empty(),
        "large-radius trail layers must evaluate cleanly without panicking"
    );
    assert!(
        out.iter()
            .all(|p| p.trail_len.is_finite() && p.trail_len >= p.radius * 2.0 - 1e-3),
        "every trail length must stay finite and >= 2 * radius"
    );
}
