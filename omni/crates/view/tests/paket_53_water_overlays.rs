//! Paket 5.3 `omni-view` tests: translucent water over a submerged riverbed, ford-vs-drown
//! water depth markers, and 3D road spline preview overlays.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Map};
use omni_view::{
    Camera, OffscreenRenderer, OverlayState, RenderOptions, SceneMeshBuilder, SelectionState,
    ViewError, ViewRenderer, WaterDepthMarker,
};

const WATER_TINT: [f32; 4] = [0.42, 0.72, 0.86, 0.72];
const SHALLOW_COLOR: [f32; 4] = [0.18, 0.88, 0.56, 0.76];
const CAUTION_COLOR: [f32; 4] = [0.98, 0.76, 0.22, 0.90];
const DROWN_COLOR: [f32; 4] = [0.96, 0.28, 0.28, 0.94];
const ROAD_CENTER_COLOR: [f32; 4] = [1.0, 0.80, 0.22, 0.96];
const ROAD_TICK_COLOR: [f32; 4] = [0.96, 0.74, 0.20, 0.82];

fn water_brush(id: &str, mn: DVec3, mx: DVec3, top_mat: &str) -> Block {
    let mut blk = Block::from_aabb(id, mn, mx, "TOOLS/TOOLSNODRAW").expect("water block");
    let top = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("+Z");
    blk.faces[top].material = top_mat.to_owned();
    blk
}

fn riverbed_block(id: &str, size: f64, mat: &str) -> Block {
    let mn = DVec3::new(0.0, 0.0, -160.0);
    let mut blk = Block::from_aabb(id, mn, DVec3::new(size, size, -128.0), mat).expect("bed");
    let top = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("+Z");
    let side = 9usize;
    let heights: Vec<f64> = (0..side)
        .flat_map(|r| {
            let v = (r as f64) / ((side - 1) as f64);
            (0..side).map(move |c| {
                let u = (c as f64) / ((side - 1) as f64);
                ((u - 0.5).abs() * 2.0).powi(2) * 144.0 + (v - 0.5).abs() * 12.0
            })
        })
        .collect();
    let grid = DisplacementGrid::from_height_grid(
        3,
        [0.0, 0.0, -128.0],
        0.0,
        &heights,
        &vec![0.0f32; side * side],
    )
    .expect("riverbed grid");
    blk.faces[top].displacement = Some(Arc::new(grid));
    blk
}

fn build_lines(overlays: &OverlayState) -> Vec<omni_view::LineVertex> {
    SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        overlays,
        &BTreeMap::new(),
        false,
    )
    .line_vertices
}

#[test]
fn water_brush_emits_only_translucent_top_face_and_renders_on_gpu() {
    let mut map = Map::new();
    let lo = DVec3::new(0.0, 0.0, -128.0);
    let hi = DVec3::new(512.0, 512.0, -32.0);
    map.blocks
        .push(water_brush("water_canal", lo, hi, "NATURE/WATER_CANALS03"));
    let mesh = SceneMeshBuilder::build_with_options(
        &map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
        false,
    );
    assert!(mesh.solid_batches.is_empty());
    assert_eq!(mesh.translucent_brush_batches.len(), 1);
    assert_eq!(
        mesh.translucent_brush_batches[0].material,
        "nature/water_canals03"
    );
    assert_eq!(mesh.translucent_brush_batches[0].index_count, 6);
    assert_eq!(mesh.solid_vertices.len(), 4);
    for v in &mesh.solid_vertices {
        assert_eq!(v.tex_index, 5);
        assert!(v.color[3] < 0.95);
        assert_eq!(v.color, WATER_TINT);
    }

    // `water_lod` helper brushes must NOT be classified as translucent water surfaces.
    let mut lod_map = Map::new();
    lod_map.blocks.push(water_brush(
        "water_lod_helper",
        DVec3::ZERO,
        DVec3::new(128.0, 128.0, 32.0),
        "TOOLS/WATER_LOD_CONTROL",
    ));
    let lod_mesh = SceneMeshBuilder::build(
        &lod_map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    // It is see-through like every helper block, but neither tinted nor animated like water.
    assert!(lod_mesh.solid_batches.is_empty());
    assert_eq!(lod_mesh.translucent_brush_batches.len(), 1);
    for v in &lod_mesh.solid_vertices {
        assert_ne!(v.tex_index, 5);
        assert_ne!(v.color, WATER_TINT);
    }

    // Architectural textures containing "water" (e.g. `props/watertank01`) stay opaque.
    let mut tank_map = Map::new();
    tank_map.blocks.push(water_brush(
        "watertank",
        DVec3::ZERO,
        DVec3::new(128.0, 128.0, 32.0),
        "props/watertank01",
    ));
    let tank_mesh = SceneMeshBuilder::build(
        &tank_map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert!(tank_mesh.translucent_brush_batches.is_empty());
    assert_eq!(tank_mesh.solid_batches.len(), 1);

    let mut renderer = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let cam = Camera::new_perspective(DVec3::new(256.0, -280.0, 220.0), 90.0, -28.0);
    let mut dry_scene = Map::new();
    dry_scene
        .blocks
        .push(riverbed_block("riverbed", 512.0, "DEV/DEV_MEASUREWALL01A"));
    let mut water_scene = dry_scene.clone();
    water_scene
        .blocks
        .push(water_brush("canal", lo, hi, "NATURE/WATER_CANALS03"));
    let opts = RenderOptions {
        width: 320,
        height: 240,
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        ..RenderOptions::default()
    };
    let water_rgba = renderer
        .render_rgba(&water_scene, &cam, &opts)
        .expect("water");
    let dry_rgba = renderer.render_rgba(&dry_scene, &cam, &opts).expect("dry");
    assert_eq!(water_rgba.len(), 320 * 240 * 4);
    assert_ne!(water_rgba, dry_rgba);
    let ci = ((240 / 2) * 320 + (320 / 2)) * 4;
    assert!(
        water_rgba[ci + 2] > water_rgba[ci],
        "expected cool azure, got {:?}",
        &water_rgba[ci..ci + 4]
    );
}

#[test]
fn water_depth_markers_emit_emerald_amber_and_crimson_x_vertices() {
    let base_len = build_lines(&OverlayState::default()).len();
    let overlays = OverlayState {
        water_depth_markers: vec![
            WaterDepthMarker {
                pos: [0.0, 0.0, 10.0],
                depth_hu: 32.0,
                class: 0,
            },
            WaterDepthMarker {
                pos: [100.0, 0.0, 10.0],
                depth_hu: 56.0,
                class: 1,
            },
            WaterDepthMarker {
                pos: [200.0, 0.0, 10.0],
                depth_hu: 96.0,
                class: 2,
            },
            WaterDepthMarker {
                pos: [f64::NAN, 0.0, 0.0],
                depth_hu: 12.0,
                class: 0,
            },
        ],
        ..OverlayState::default()
    };
    let lines = build_lines(&overlays);
    let added = &lines[base_len..];
    assert_eq!(added.len(), 8 + 10 + 12);
    assert!(added[..8].iter().all(|v| v.color == SHALLOW_COLOR));
    assert!(added[8..18].iter().all(|v| v.color == CAUTION_COLOR));
    assert!(added[18..30].iter().all(|v| v.color == DROWN_COLOR));
    assert!(added.iter().all(|v| (v.position[2] - 12.5).abs() < 1e-4));
}

#[test]
fn road_spline_preview_emits_lifted_centerline_and_384hu_bench_ticks() {
    let base_len = build_lines(&OverlayState::default()).len();
    let overlays = OverlayState {
        road_spline_preview: vec![[0.0, 0.0, 20.0], [256.0, 0.0, 20.0], [512.0, 0.0, 36.0]],
        ..OverlayState::default()
    };
    let lines = build_lines(&overlays);
    let added = &lines[base_len..];
    assert_eq!(added.len(), 10);
    assert!(added[..4].iter().all(|v| v.color == ROAD_CENTER_COLOR));
    assert!(added[4..].iter().all(|v| v.color == ROAD_TICK_COLOR));
    assert!((added[0].position[2] - 26.0).abs() < 1e-4);
    assert!((added[3].position[2] - 42.0).abs() < 1e-4);
    for seg in added[4..].chunks_exact(2) {
        assert!(((seg[1].position[1] - seg[0].position[1]).abs() - 384.0).abs() < 1e-3);
    }
}

#[test]
fn same_scene_version_overlay_changes_trigger_renderer_rebuild() {
    let offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let (dev, queue) = (offscreen.device(), offscreen.queue());
    let mut vr = ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
    let mut map = Map::new();
    map.blocks
        .push(riverbed_block("riverbed", 512.0, "DEV/DEV_MEASUREWALL01A"));
    let sel = SelectionState::default();
    let mut ov = OverlayState::default();
    assert!(vr.sync_scene(dev, queue, 7, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 7, &map, &sel, &ov));

    ov.road_spline_preview = vec![[0.0, 0.0, 0.0], [256.0, 0.0, 16.0]];
    assert!(vr.sync_scene(dev, queue, 7, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 7, &map, &sel, &ov));

    ov.water_depth_markers = vec![WaterDepthMarker {
        pos: [64.0, 64.0, -32.0],
        depth_hu: 56.0,
        class: 1,
    }];
    assert!(vr.sync_scene(dev, queue, 7, &map, &sel, &ov));

    ov.road_spline_preview.clear();
    ov.water_depth_markers.clear();
    assert!(vr.sync_scene(dev, queue, 7, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 7, &map, &sel, &ov));
}
