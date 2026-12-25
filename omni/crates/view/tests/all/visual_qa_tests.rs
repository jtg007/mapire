use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Map};
use omni_view::{
    Camera, DisplayMode, OffscreenRenderer, OverlayState, RenderOptions, SceneMeshBuilder,
    SelectionState, ViewError, ViewKind,
};

fn create_offscreen_or_skip_on_wine() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => {
            eprintln!("Skipping GPU visual QA test under Wine: no adapter available");
            None
        }
        Err(err) => panic!("OffscreenRenderer::new must succeed on Linux GPU: {err}"),
    }
}

#[test]
fn test_skybox_minimalist_move_gizmo_elevation_drop_and_face_pull() {
    let Some(mut offscreen) = create_offscreen_or_skip_on_wine() else {
        return;
    };
    let mut map = Map::new();
    // Large architectural floor + skybox enclosure + grounded hut block + elevated floating block.
    map.blocks.push(
        Block::from_aabb(
            "ground",
            DVec3::new(-768.0, -768.0, -16.0),
            DVec3::new(768.0, 768.0, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "sky_back",
            DVec3::new(-768.0, 768.0, -16.0),
            DVec3::new(768.0, 784.0, 768.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "sky_right",
            DVec3::new(768.0, -768.0, -16.0),
            DVec3::new(784.0, 768.0, 768.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "sky_top",
            DVec3::new(-768.0, -768.0, 768.0),
            DVec3::new(768.0, 768.0, 784.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "hut_main",
            DVec3::new(-160.0, -96.0, 0.0),
            DVec3::new(96.0, 160.0, 144.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "floating_beam",
            DVec3::new(144.0, -176.0, 96.0),
            DVec3::new(256.0, -64.0, 160.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );

    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(-240.0, -340.0, 200.0),
        DVec3::new(80.0, -40.0, 88.0),
    );

    // 1. Block selection on elevated floating block -> minimalist cage + slender Move Gizmo + drop-line.
    let mut move_sel = SelectionState::default();
    move_sel.selected_blocks.insert("floating_beam".to_owned());
    let move_mesh = SceneMeshBuilder::build(
        &map,
        &move_sel,
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert!(!move_mesh.gizmo_solid_indices.is_empty());
    assert_eq!(
        move_mesh.gizmo_blend_indices.len(),
        18,
        "3 corner plane-drag squares = 18 indices"
    );

    let move_opts = RenderOptions {
        width: 640,
        height: 360,
        display_mode: DisplayMode::Textured,
        selection: move_sel,
        ..RenderOptions::default()
    };
    let rgba = offscreen.render_rgba(&map, &cam, &move_opts).unwrap();
    let (mut coral, mut sage, mut steel) = (0usize, 0usize, 0usize);
    for px in rgba.chunks_exact(4) {
        let (r, g, b) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
        if r >= 180 && g <= 145 && b <= 155 && r > g + 45 {
            coral += 1;
        }
        if g >= 155 && r <= 145 && g > r + 30 && g > b + 15 {
            sage += 1;
        }
        if b >= 185 && r <= 150 && b > r + 45 {
            steel += 1;
        }
    }
    assert!(
        coral >= 12 && sage >= 12 && steel >= 12,
        "move gizmo axes must render ({coral},{sage},{steel})"
    );

    // Verify smooth vertical skybox gradient at top row (darker zenith) vs horizon band.
    let top_luma: u32 = rgba[..640 * 4]
        .chunks_exact(4)
        .map(|p| u32::from(p[2]))
        .sum();
    let mid_row = 95 * 640 * 4;
    let mid_luma: u32 = rgba[mid_row..mid_row + 640 * 4]
        .chunks_exact(4)
        .map(|p| u32::from(p[2]))
        .sum();
    assert!(mid_luma > top_luma, "skybox must brighten toward horizon");

    // 2. Single-face Face-Mode (3) selection -> translucent blue face glow + single pull arrow.
    let mut face_sel = SelectionState::default();
    face_sel.selected_faces.insert(("hut_main".to_owned(), 2));
    let face_mesh = SceneMeshBuilder::build(
        &map,
        &face_sel,
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert!(
        !face_mesh.overlay_solid_indices.is_empty(),
        "selected face must emit translucent glow"
    );
    assert!(
        face_mesh.gizmo_blend_indices.is_empty(),
        "face pull mode omits 3-axis plane squares"
    );
    assert!(
        !face_mesh.gizmo_solid_indices.is_empty(),
        "face pull mode emits single pull arrow"
    );

    if let Ok(dir) = std::env::var("OMNI_VIEW_PREVIEW_DIR") {
        let out = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&out);
        let mut hi = move_opts;
        hi.width = 1280;
        hi.height = 720;
        let png_move = offscreen.render_map_png(&map, &cam, &hi).unwrap();
        std::fs::write(out.join("view_preview_move.png"), png_move).unwrap();
        hi.selection = face_sel;
        let png_face = offscreen.render_map_png(&map, &cam, &hi).unwrap();
        std::fs::write(out.join("view_preview_face.png"), png_face).unwrap();

        // Empty map shot matching `omni edit` startup camera (`media_1797521973243_b60cf04e.jpg` before/after!).
        let empty_cam = Camera::default_for(ViewKind::Perspective3D);
        let empty_opts = RenderOptions {
            width: 1280,
            height: 720,
            overlays: OverlayState {
                grid_size: 16.0,
                ..OverlayState::default()
            },
            ..RenderOptions::default()
        };
        let png_empty = offscreen
            .render_map_png(&Map::new(), &empty_cam, &empty_opts)
            .unwrap();
        std::fs::write(out.join("view_preview_empty.png"), png_empty).unwrap();

        // Architectural open-stage shot with sculpted entities (commander, spawns, light) + clay & quad views.
        let mut stage = Map::new();
        stage.blocks.push(
            Block::from_aabb(
                "pad",
                DVec3::new(-192.0, -192.0, 0.0),
                DVec3::new(192.0, 192.0, 16.0),
                "DEV/DEV_MEASUREGENERIC01B",
            )
            .unwrap(),
        );
        stage.blocks.push(
            Block::from_aabb(
                "wall_a",
                DVec3::new(-192.0, 160.0, 16.0),
                DVec3::new(192.0, 192.0, 160.0),
                "DEV/DEV_MEASUREWALL01A",
            )
            .unwrap(),
        );
        stage.blocks.push(
            Block::from_aabb(
                "pillar",
                DVec3::new(96.0, -128.0, 16.0),
                DVec3::new(160.0, -64.0, 128.0),
                "DEV/DEV_MEASUREWALL01A",
            )
            .unwrap(),
        );
        stage.entities.push(
            omni_map::Entity::point("be_cv", "emp_imp_commander")
                .with_property("origin", "-64 -48 32")
                .with_property("angles", "0 35 0"),
        );
        stage.entities.push(
            omni_map::Entity::point("nf_spawn", "emp_info_player_nf")
                .with_property("origin", "64 48 24")
                .with_property("angles", "0 180 0"),
        );
        stage
            .entities
            .push(omni_map::Entity::point("sun_pt", "light").with_property("origin", "0 0 144"));
        let stage_opts = RenderOptions {
            width: 1280,
            height: 720,
            display_mode: DisplayMode::Textured,
            overlays: OverlayState {
                grid_size: 16.0,
                ..OverlayState::default()
            },
            ..RenderOptions::default()
        };
        let mut stage_cam = Camera::default_for(ViewKind::Perspective3D);
        stage_cam.look_at(
            DVec3::new(-380.0, -340.0, 230.0),
            DVec3::new(0.0, 10.0, 64.0),
        );
        let png_stage = offscreen
            .render_map_png(&stage, &stage_cam, &stage_opts)
            .unwrap();
        std::fs::write(out.join("view_preview_stage.png"), png_stage).unwrap();

        let mut quad_cams = omni_view::QuadCameras {
            perspective: stage_cam,
            ..omni_view::QuadCameras::default()
        };
        let bounds = omni_map::Aabb::new(
            DVec3::new(-220.0, -220.0, 0.0),
            DVec3::new(220.0, 220.0, 180.0),
        )
        .unwrap();
        quad_cams.top.frame_bounds(&bounds);
        quad_cams.front.frame_bounds(&bounds);
        quad_cams.side.frame_bounds(&bounds);
        let png_quad = offscreen
            .render_quad_png(&stage, &quad_cams, &stage_opts)
            .unwrap();
        std::fs::write(out.join("view_preview_quad.png"), png_quad).unwrap();
    }
}

#[test]
fn large_ortho_inv_view_proj_extreme_angles_and_studio_backdrop_grid_regressions() {
    // 1. Large Empires map orthographic projections (`ortho_half_height` 8192..32768 HU) MUST
    // invert accurately in `CameraUniform` (never collapse to `Mat4::IDENTITY`!).
    for half_h in [4096.0, 8192.0, 16_384.0, 32_768.0] {
        let cam = Camera::new_ortho(ViewKind::TopXY, DVec3::new(1024.0, -512.0, 0.0), half_h);
        let vp = cam.view_proj_matrix(16.0 / 9.0);
        let u = omni_view::CameraUniform::new(
            vp,
            cam.position.as_vec3().to_array(),
            DisplayMode::Textured,
        );
        let inv = glam::Mat4::from_cols_array_2d(&u.inv_view_proj);
        assert_ne!(
            inv,
            glam::Mat4::IDENTITY,
            "ortho half_h={half_h} must not collapse to identity"
        );
        let corner_world = inv * glam::Vec4::new(1.0, 1.0, 0.5, 1.0);
        assert!(
            (corner_world.y - (-512.0 + half_h as f32)).abs() < 2.0,
            "unprojected ortho top edge mismatch at half_h={half_h}: got {}",
            corner_world.y
        );
    }

    let Some(mut offscreen) = create_offscreen_or_skip_on_wine() else {
        return;
    };

    // 2. Empty map renders studio backdrop gradient + infinite GPU grid (not dead monochrome black!).
    let empty_cam = Camera::default_for(ViewKind::Perspective3D);
    let empty_opts = RenderOptions {
        width: 320,
        height: 180,
        overlays: OverlayState {
            grid_size: 1.0,
            ..OverlayState::default()
        },
        ..RenderOptions::default()
    };
    let rgba = offscreen
        .render_rgba(&Map::new(), &empty_cam, &empty_opts)
        .expect("empty map studio backdrop + grid render");
    let mut distinct = std::collections::BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        distinct.insert([px[0] / 4, px[1] / 4, px[2] / 4]);
    }
    assert!(
        distinct.len() >= 12,
        "empty viewport must show rich sky gradient + anti-aliased grid, got only {} colors",
        distinct.len()
    );

    // 3. Extreme camera edge cases (`pitch = ±89°`, `cam.z == grid_z`, large 16384 HU ortho quad)
    // must render cleanly with zero NaN/GPU errors.
    let extreme_cams = [
        Camera::new_perspective(DVec3::new(0.0, 0.0, 0.0), 45.0, 0.0),
        Camera::new_perspective(DVec3::new(0.0, 0.0, 256.0), 0.0, -89.0),
        Camera::new_perspective(DVec3::new(0.0, 0.0, 64.0), 180.0, 89.0),
        Camera::new_ortho(ViewKind::TopXY, DVec3::ZERO, 16_384.0),
        Camera::new_ortho(ViewKind::FrontXZ, DVec3::ZERO, 16_384.0),
        Camera::new_ortho(ViewKind::SideYZ, DVec3::ZERO, 16_384.0),
    ];
    for c in extreme_cams {
        let out = offscreen
            .render_rgba(&Map::new(), &c, &empty_opts)
            .expect("extreme angle render must succeed");
        assert_eq!(out.len(), 320 * 180 * 4);
    }

    // 4. Paket 3.2c: A solid floor whose top face lies directly at `z = 0.0` MUST cleanly occlude
    // the `z = 0.0` 3D grid with zero depth-bias shimmering across close, mid, and grazing angles.
    let mut floor_map = Map::new();
    floor_map.blocks.push(
        Block::from_aabb(
            "b-floor0".to_owned(),
            DVec3::new(-4096.0, -4096.0, -32.0),
            DVec3::new(4096.0, 4096.0, 0.0),
            "CONCRETE/CONCRETEFLOOR001A",
        )
        .unwrap(),
    );
    // Keep world origin `(0,0,0..88)` `+Z` axis stem behind the camera so only the `z=0` floor
    // occupies the sampled viewport region.
    let floor_cams = [
        (
            DVec3::new(256.0, 256.0, 220.0),
            DVec3::new(768.0, 256.0, 0.0),
        ),
        (
            DVec3::new(256.0, 512.0, 260.0),
            DVec3::new(1800.0, 512.0, 0.0),
        ),
        (
            DVec3::new(256.0, 256.0, 72.0),
            DVec3::new(1256.0, 256.0, 0.0),
        ),
    ];
    for (eye, target) in floor_cams {
        let mut cam = Camera::default_for(ViewKind::Perspective3D);
        cam.look_at(eye, target);
        let opts_on = RenderOptions {
            width: 320,
            height: 180,
            overlays: OverlayState {
                show_grid: true,
                grid_size: 16.0,
                grid_plane_z: 0.0,
                ..OverlayState::default()
            },
            ..RenderOptions::default()
        };
        let opts_off = RenderOptions {
            overlays: OverlayState {
                show_grid: false,
                ..opts_on.overlays.clone()
            },
            ..opts_on.clone()
        };
        let with_grid = offscreen
            .render_rgba(&floor_map, &cam, &opts_on)
            .expect("render z=0 floor with grid");
        let without_grid = offscreen
            .render_rgba(&floor_map, &cam, &opts_off)
            .expect("render z=0 floor without grid");

        // Sample the center 40% x 30% band lying strictly on the z=0 concrete floor.
        let mut diff_px = 0usize;
        for y in 95..155 {
            for x in 96..224 {
                let idx = (y * 320 + x) * 4;
                if with_grid[idx..idx + 3] != without_grid[idx..idx + 3] {
                    diff_px += 1;
                }
            }
        }
        assert_eq!(
            diff_px, 0,
            "z=0 grid bled through coplanar floor at eye={eye:?} ({diff_px} shimmering pixels)"
        );
    }

    // 5. Paket 3.2c: Calmer 3D grid smoothly fades toward the studio backdrop near the horizon
    // (lower contrast in far horizon band than in the near foreground band).
    let mut fade_cam = Camera::default_for(ViewKind::Perspective3D);
    fade_cam.look_at(
        DVec3::new(256.0, 256.0, 140.0),
        DVec3::new(1800.0, 256.0, 0.0),
    );
    let fade_on = RenderOptions {
        width: 320,
        height: 180,
        overlays: OverlayState {
            show_grid: true,
            grid_size: 16.0,
            grid_plane_z: 0.0,
            ..OverlayState::default()
        },
        ..RenderOptions::default()
    };
    let fade_off = RenderOptions {
        overlays: OverlayState {
            show_grid: false,
            ..fade_on.overlays.clone()
        },
        ..fade_on.clone()
    };
    let empty_with = offscreen
        .render_rgba(&Map::new(), &fade_cam, &fade_on)
        .expect("empty fade grid on");
    let empty_without = offscreen
        .render_rgba(&Map::new(), &fade_cam, &fade_off)
        .expect("empty fade grid off");
    let band_delta = |y_range: std::ops::Range<usize>| -> f64 {
        let mut sum = 0u64;
        let mut cnt = 0u64;
        for y in y_range {
            for x in 32..288 {
                let idx = (y * 320 + x) * 4;
                sum += u64::from(empty_with[idx].abs_diff(empty_without[idx]))
                    + u64::from(empty_with[idx + 1].abs_diff(empty_without[idx + 1]))
                    + u64::from(empty_with[idx + 2].abs_diff(empty_without[idx + 2]));
                cnt += 1;
            }
        }
        sum as f64 / cnt.max(1) as f64
    };
    let horizon_delta = band_delta(90..108);
    let near_delta = band_delta(145..175);
    assert!(
        near_delta > 0.2 && horizon_delta < near_delta,
        "3D grid must fade softly toward horizon (horizon_delta={horizon_delta:.3}, near_delta={near_delta:.3})"
    );
}
