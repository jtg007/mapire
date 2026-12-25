//! Integration tests for Paket 4.3a `omni-view`:
//! GPU Z-cutaway uniform/shader/dirty-flag/rim, cutaway picking, and `instance_preview_edges`.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Mat4};
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, CameraUniform, DisplayMode, OffscreenRenderer, OverlayState, PickHit, Ray,
    RenderOptions, SceneMeshBuilder, ScenePicker, SelectionState, TextureUpload, ViewError,
};

const INSTANCE_PREVIEW_COLOR: [f32; 4] = [0.64, 0.48, 0.98, 1.0];

fn init_offscreen_or_skip_on_wine() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => None,
        Err(err) => panic!("OffscreenRenderer::new() must succeed on Linux GPU: {err}"),
    }
}

fn solid_tex(material: &str, rgba: [u8; 4]) -> TextureUpload {
    TextureUpload {
        material: material.to_owned(),
        width: 4,
        height: 4,
        rgba8: rgba.into_iter().cycle().take(4 * 4 * 4).collect(),
    }
}

fn box_block(id: &str, mn: [f64; 3], mx: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(mn), DVec3::from_array(mx), mat).expect("valid block")
}

#[test]
fn camera_uniform_cutaway_layout_and_bytes() {
    assert_eq!(CameraUniform::BYTE_SIZE, 208);
    assert_eq!(CameraUniform::BYTE_SIZE % 16, 0);

    let default_u = CameraUniform::new(Mat4::IDENTITY, [0.0; 3], DisplayMode::Textured);
    assert_eq!(default_u.cutaway_params, [0.0; 4]);

    let active_u = default_u.with_z_cutaway(Some(128.0));
    assert_eq!(active_u.cutaway_params, [128.0, 1.0, 0.0, 0.0]);
    let bytes = active_u.to_le_bytes();
    assert_eq!(&bytes[192..196], &128.0f32.to_le_bytes());
    assert_eq!(&bytes[196..200], &1.0f32.to_le_bytes());
    assert_eq!(&bytes[200..208], &[0u8; 8]);
    assert_eq!(
        active_u.with_z_cutaway(Some(f64::NAN)).cutaway_params,
        [0.0; 4]
    );
    assert_eq!(
        active_u.with_z_cutaway(Some(f64::INFINITY)).cutaway_params,
        [0.0; 4]
    );
}

#[test]
fn picker_z_cutaway_slices_roof_and_tall_walls_to_pick_interior() {
    let mut map = Map::new();
    map.blocks.push(box_block(
        "floor",
        [-128.0, -128.0, -16.0],
        [128.0, 128.0, 0.0],
        "dev/floor",
    ));
    map.blocks.push(box_block(
        "roof",
        [-128.0, -128.0, 160.0],
        [128.0, 128.0, 192.0],
        "dev/roof",
    ));
    map.blocks.push(box_block(
        "tall_wall",
        [64.0, -128.0, 0.0],
        [96.0, 128.0, 224.0],
        "dev/wall",
    ));
    map.blocks.push(box_block(
        "west_wall",
        [-128.0, -128.0, 0.0],
        [-96.0, 128.0, 160.0],
        "dev/wall",
    ));
    map.entities
        .push(Entity::point("interior_light", "light").with_property("origin", "0 0 32"));

    let picker = ScenePicker::build(&map, &BTreeSet::new());
    let ray_down = Ray {
        origin: DVec3::new(0.0, 0.0, 320.0),
        dir: -DVec3::Z,
    };

    assert!(matches!(
        picker.pick(ray_down),
        Some(PickHit::BlockFace { block_id, .. }) if block_id == "roof"
    ));
    assert!(matches!(
        picker.pick_with_cutaway(ray_down, None),
        Some(PickHit::BlockFace { block_id, .. }) if block_id == "roof"
    ));
    assert!(matches!(
        picker.pick_with_cutaway(ray_down, Some(f64::NAN)),
        Some(PickHit::BlockFace { block_id, .. }) if block_id == "roof"
    ));
    assert!(matches!(
        picker.pick_with_cutaway(ray_down, Some(128.0)),
        Some(PickHit::Entity { entity_id, point, .. })
            if entity_id == "interior_light" && point.z <= 128.0
    ));
    assert!(matches!(
        picker.pick_detailed_with_cutaway(ray_down, Some(128.0)),
        Some(det) if det.hit.id() == "interior_light"
    ));

    // Passes under roof (z=150 at x=128), hits tall_wall above z=128 (z=140 at x=96, z=130 at x=64),
    // and when cut at z=128 slices cleanly through to west_wall (z=80 at x=-96).
    let ray_over_wall = Ray {
        origin: DVec3::new(192.0, 0.0, 170.0),
        dir: (DVec3::new(0.0, 0.0, 110.0) - DVec3::new(192.0, 0.0, 170.0)).normalize(),
    };
    assert!(matches!(
        picker.pick_with_cutaway(ray_over_wall, None),
        Some(PickHit::BlockFace { block_id, .. }) if block_id == "tall_wall"
    ));
    let sliced = picker
        .pick_with_cutaway(ray_over_wall, Some(128.0))
        .expect("should hit west_wall past sliced upper tall_wall");
    assert_eq!(sliced.id(), "west_wall");
    assert!((sliced.point().z - 80.0).abs() < 1e-3);

    // Solid surface raycast skips roof & upper wall, cleanly snapping onto floor beneath.
    let (surf_uncut, _) = picker
        .pick_solid_surface(ray_down)
        .expect("uncut surface hits roof");
    assert!((surf_uncut.z - 192.0).abs() < 1e-3);
    let (surf_nan, _) = picker
        .pick_solid_surface_with_cutaway(ray_down, Some(f64::NAN))
        .expect("non-finite cutaway hits roof");
    assert!((surf_nan.z - 192.0).abs() < 1e-3);
    let (surf_cut, surf_n) = picker
        .pick_solid_surface_with_cutaway(ray_down, Some(128.0))
        .expect("cutaway surface hits floor beneath roof");
    assert!(surf_cut.z.abs() < 1e-3);
    assert!((surf_n - DVec3::Z).length() < 1e-6);
    let (wall_cut, _) = picker
        .pick_solid_surface_with_cutaway(ray_over_wall, Some(128.0))
        .expect("cutaway angled surface hits west_wall");
    assert!((wall_cut.z - 80.0).abs() < 1e-3);
}

#[test]
fn instance_preview_edges_emit_two_vertices_and_skip_non_finite() {
    let base = OverlayState::default();
    assert!(base.instance_preview_edges.is_empty());
    assert_eq!(base.z_cutaway_max, None);

    let map = Map::new();
    let sel = SelectionState::default();
    let dims = BTreeMap::new();
    let baseline = SceneMeshBuilder::build(&map, &sel, &base, &dims, false).line_vertices;
    let finite = [
        ([0.0, 0.0, 0.0], [128.0, 0.0, 0.0]),
        ([128.0, 0.0, 0.0], [128.0, 64.0, 96.0]),
    ];
    let overlays = OverlayState {
        instance_preview_edges: vec![
            finite[0],
            ([f64::NAN, 0.0, 0.0], [16.0, 0.0, 0.0]),
            finite[1],
            ([0.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]),
        ],
        ..OverlayState::default()
    };
    let lines = SceneMeshBuilder::build(&map, &sel, &overlays, &dims, false).line_vertices;
    assert_eq!(lines.len(), baseline.len() + finite.len() * 2);
    for (idx, (a, b)) in finite.iter().enumerate() {
        let v0 = &lines[baseline.len() + idx * 2];
        let v1 = &lines[baseline.len() + idx * 2 + 1];
        assert_eq!(v0.position, a.map(|v| v as f32));
        assert_eq!(v1.position, b.map(|v| v as f32));
        assert_eq!(v0.color, INSTANCE_PREVIEW_COLOR);
        assert_eq!(v1.color, INSTANCE_PREVIEW_COLOR);
    }
}

#[test]
fn offscreen_gpu_shader_compiles_and_renders_z_cutaway() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let mut map = Map::new();
    map.blocks.push(box_block(
        "floor",
        [-192.0, -192.0, -16.0],
        [192.0, 192.0, 0.0],
        "dev/blue",
    ));
    map.blocks.push(box_block(
        "wall",
        [-192.0, 128.0, 0.0],
        [192.0, 160.0, 160.0],
        "dev/gray",
    ));
    map.blocks.push(box_block(
        "roof",
        [-192.0, -192.0, 160.0],
        [192.0, 192.0, 192.0],
        "dev/red",
    ));

    let mut cam = Camera::new_perspective(DVec3::new(0.0, -280.0, 320.0), 0.0, -45.0);
    cam.look_at(DVec3::new(0.0, -280.0, 320.0), DVec3::new(0.0, 64.0, 48.0));

    let mut opts = RenderOptions {
        width: 256,
        height: 192,
        textures: vec![
            solid_tex("dev/blue", [40, 110, 220, 255]),
            solid_tex("dev/gray", [160, 165, 175, 255]),
            solid_tex("dev/red", [210, 60, 60, 255]),
        ],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        ..RenderOptions::default()
    };

    let uncut = offscreen
        .render_rgba(&map, &cam, &opts)
        .expect("uncut render");
    assert_eq!(uncut.len(), 256 * 192 * 4);

    // Changing only `z_cutaway_max` marks renderer dirty without rebuilding CPU scene mesh.
    opts.overlays.z_cutaway_max = Some(64.0);
    let same_ver = offscreen.renderer().scene_version();
    let (device, queue) = (offscreen.device().clone(), offscreen.queue().clone());
    let rebuilt = offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        same_ver,
        &map,
        &opts.selection,
        &opts.overlays,
    );
    assert!(!rebuilt, "cutaway change must not rebuild CPU scene mesh");
    assert!(
        offscreen.renderer().is_dirty(),
        "cutaway change must mark renderer dirty"
    );

    let cut = offscreen
        .render_rgba(&map, &cam, &opts)
        .expect("cutaway render");
    let changed = uncut
        .chunks_exact(4)
        .zip(cut.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 500,
        "expected cutaway pixel diff > 500, got {changed}"
    );

    let amber = cut
        .chunks_exact(4)
        .filter(|px| px[0] > 160 && px[1] > 90 && px[2] < 130 && px[0] > px[1] && px[1] > px[2])
        .count();
    assert!(
        amber > 20,
        "expected warm-amber slice rim pixels near z=64, got {amber}"
    );
}
