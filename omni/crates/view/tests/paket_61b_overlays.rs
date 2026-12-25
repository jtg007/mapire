//! Paket 6.1b `omni-view` tests: 3D Commander Build/Slope Heatmap cells, color-coded `emp_*`
//! tactical rings + VF exit lanes, same-`scene_version` `sync_scene` rebuilds, and real GPU draws.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Map};
use omni_view::{
    Camera, EmpTacticalOverlay, HeatmapCellOverlay, LineVertex, OffscreenRenderer, OverlayState,
    RenderOptions, SceneMeshBuilder, SelectionState, ViewError, ViewRenderer,
};

const HEAT_OK: [f32; 4] = [0.16, 0.88, 0.46, 0.82];
const HEAT_CAUTION: [f32; 4] = [0.98, 0.74, 0.18, 0.88];
const HEAT_BLOCKED: [f32; 4] = [0.96, 0.26, 0.26, 0.90];
const TACTICAL_CYAN: [f32; 4] = [0.12, 0.78, 0.98, 0.95];
const TACTICAL_VIOLET: [f32; 4] = [0.72, 0.44, 0.98, 0.95];

fn cell(pos: [f64; 3], half_extent_hu: f32, class: u8) -> HeatmapCellOverlay {
    HeatmapCellOverlay {
        pos,
        half_extent_hu,
        class,
    }
}

fn color_verts(lines: &[LineVertex], color: [f32; 4]) -> Vec<&LineVertex> {
    lines.iter().filter(|v| v.color == color).collect()
}

fn has_diag(vs: &[&LineVertex], sgn: f32) -> bool {
    vs.chunks_exact(2).any(|e| {
        let dx = e[1].position[0] - e[0].position[0];
        let dy = e[1].position[1] - e[0].position[1];
        dx.abs() > 10.0 && dy.abs() > 10.0 && dx * dy * sgn > 0.0
    })
}

fn floor_map() -> Map {
    let mut map = Map::new();
    let lo = DVec3::new(-640.0, -640.0, -32.0);
    let hi = DVec3::new(640.0, 640.0, 0.0);
    map.blocks
        .push(Block::from_aabb("floor", lo, hi, "DEV/DEV_MEASUREWALL01A").expect("floor"));
    map
}

#[test]
fn heatmap_cells_emit_distinct_shape_coded_lifted_squares() {
    let ov = OverlayState {
        show_grid: false,
        heatmap_cells: vec![
            cell([-160.0, 0.0, 10.0], 48.0, 0),
            cell([0.0, 0.0, 10.0], 48.0, 1),
            cell([160.0, 0.0, 10.0], 48.0, 2),
            cell([320.0, 0.0, 10.0], 48.0, 7),
            cell([f64::NAN, 0.0, 0.0], 48.0, 0),
            cell([0.0, 200.0, 0.0], 0.0, 1),
        ],
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &ov,
        &BTreeMap::new(),
        false,
    );
    let ok = color_verts(&mesh.line_vertices, HEAT_OK);
    let caution = color_verts(&mesh.line_vertices, HEAT_CAUTION);
    let blocked = color_verts(&mesh.line_vertices, HEAT_BLOCKED);

    assert_eq!(ok.len(), 8, "class 0 hollow square = 4 edges");
    assert_eq!(caution.len(), 10, "class 1 square + diagonal = 5 edges");
    assert_eq!(
        blocked.len(),
        24,
        "class 2 and 7 squares + X-cross = 6 edges each"
    );
    for v in ok.iter().chain(&caution).chain(&blocked) {
        assert!((v.position[2] - 13.5).abs() < 1e-3, "lifted +3.5 HU");
    }
    assert!(!has_diag(&ok, 1.0) && !has_diag(&ok, -1.0));
    assert!(has_diag(&caution, 1.0) && !has_diag(&caution, -1.0));
    assert!(has_diag(&blocked, 1.0) && has_diag(&blocked, -1.0));
}

#[test]
fn emp_tactical_overlays_emit_32_segment_rings_and_384hu_vf_exit_lane() {
    let ov = OverlayState {
        show_grid: false,
        emp_tactical_overlays: vec![
            EmpTacticalOverlay {
                center: [-200.0, 100.0, 4.0],
                radius_hu: 1200.0,
                color: TACTICAL_VIOLET,
                forward_xy: None,
                exit_lane_length_hu: 0.0,
            },
            EmpTacticalOverlay {
                center: [0.0, 0.0, 4.0],
                radius_hu: 600.0,
                color: TACTICAL_CYAN,
                forward_xy: Some([1.0, 0.0]),
                exit_lane_length_hu: 512.0,
            },
            EmpTacticalOverlay {
                center: [f64::INFINITY, 0.0, 0.0],
                radius_hu: 400.0,
                color: TACTICAL_CYAN,
                forward_xy: Some([1.0, 0.0]),
                exit_lane_length_hu: 200.0,
            },
        ],
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &ov,
        &BTreeMap::new(),
        false,
    );
    let violet = color_verts(&mesh.line_vertices, TACTICAL_VIOLET);
    assert_eq!(violet.len(), 64);
    for v in &violet {
        let dx = f64::from(v.position[0]) + 200.0;
        let dy = f64::from(v.position[1]) - 100.0;
        assert!(((dx * dx + dy * dy).sqrt() - 1200.0).abs() < 0.05);
        assert!((v.position[2] - 10.0).abs() < 1e-3, "lifted +6.0 HU");
    }

    let cyan = color_verts(&mesh.line_vertices, TACTICAL_CYAN);
    assert_eq!(cyan.len(), 64 + 14, "ring + box + shaft + chevron");
    let lane = &cyan[64..];
    let xs = |f: fn(f32, f32) -> f32, init: f32| lane.iter().map(|v| v.position[0]).fold(init, f);
    let ys = |f: fn(f32, f32) -> f32, init: f32| lane.iter().map(|v| v.position[1]).fold(init, f);
    assert!((xs(f32::min, f32::INFINITY) - 0.0).abs() < 1e-3);
    assert!((xs(f32::max, f32::NEG_INFINITY) - 512.0).abs() < 1e-3);
    let width = ys(f32::max, f32::NEG_INFINITY) - ys(f32::min, f32::INFINITY);
    assert!((width - 384.0).abs() < 1e-3, "384 HU VF exit lane width");
    assert!(lane.iter().all(|v| (v.position[2] - 10.0).abs() < 1e-3));
    let tip_hits = lane
        .iter()
        .filter(|v| (v.position[0] - 512.0).abs() < 1e-3 && v.position[1].abs() < 1e-3)
        .count();
    assert_eq!(tip_hits, 3, "shaft + 2 chevron wings converge at tip");
}

#[test]
fn tactical_and_heatmap_overlays_sync_same_version_and_draw_on_gpu() {
    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let (map, sel) = (floor_map(), SelectionState::default());
    let cells = vec![
        cell([-150.0, -40.0, 0.0], 48.0, 0),
        cell([0.0, -40.0, 0.0], 48.0, 1),
        cell([150.0, -40.0, 0.0], 48.0, 2),
    ];
    let tactical = vec![EmpTacticalOverlay {
        center: [0.0, 80.0, 0.0],
        radius_hu: 260.0,
        color: TACTICAL_CYAN,
        forward_xy: Some([1.0, 0.0]),
        exit_lane_length_hu: 320.0,
    }];
    {
        let (dev, queue) = (offscreen.device(), offscreen.queue());
        let mut vr = ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
        let mut ov = OverlayState::default();
        assert!(vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
        ov.heatmap_cells = cells.clone();
        assert!(vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
        ov.emp_tactical_overlays = tactical.clone();
        assert!(vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 77, &map, &sel, &ov));
    }

    let cam = Camera::new_perspective(DVec3::new(0.0, -260.0, 520.0), 90.0, -58.0);
    let base = RenderOptions {
        width: 512,
        height: 384,
        selection: sel,
        overlays: OverlayState {
            show_grid: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut with_ov = base.clone();
    with_ov.overlays.heatmap_cells = cells;
    with_ov.overlays.emp_tactical_overlays = tactical;
    let img_off = offscreen.render_rgba(&map, &cam, &base).expect("off");
    let img_on = offscreen.render_rgba(&map, &cam, &with_ov).expect("on");
    assert_ne!(img_off, img_on);
    let px = |f: fn(&[u8]) -> bool| img_on.chunks_exact(4).filter(|p| f(p)).count();
    let green = px(|p| p[1] > p[0].saturating_add(40) && p[1] > p[2].saturating_add(30));
    let amber = px(|p| p[0] > 140 && p[1] > 100 && p[2] < 110);
    let red = px(|p| p[0] > p[1].saturating_add(40) && p[0] > p[2].saturating_add(40));
    let cyan = px(|p| p[2] > p[0].saturating_add(40) && p[1] > p[0].saturating_add(30));
    assert!(
        green > 20 && amber > 20 && red > 20 && cyan > 40,
        "expected green/amber/red/cyan pixels, got {green}/{amber}/{red}/{cyan}"
    );
}
