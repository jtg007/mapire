//! Paket 6.2 `omni-view` tests: artillery rings, sightlines, symmetry axis guides, live zone
//! preview prisms, finite guards, `static_overlays_eq` invalidation, and real GPU draws.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Map};
use omni_view::{
    ArtilleryRingOverlay, Camera, LineVertex, OffscreenRenderer, OverlayState, RenderOptions,
    SceneMeshBuilder, SelectionState, SightlineOverlay, SymmetryAxisOverlay, ViewError,
    ViewRenderer, ZonePreviewOverlay,
};

const ART_ORANGE: [f32; 4] = [0.98, 0.44, 0.14, 0.94];
const SIGHT_LIME: [f32; 4] = [0.46, 0.96, 0.24, 0.95];
const SYM_CYAN: [f32; 4] = [0.16, 0.88, 0.98, 0.94];
const ZONE_MAGENTA: [f32; 4] = [0.94, 0.30, 0.86, 0.95];
const RECT_XY: [[f64; 2]; 4] = [[-120., -90.], [120., -90.], [120., 90.], [-120., 90.]];

fn by_color(ov: &OverlayState, color: [f32; 4]) -> Vec<LineVertex> {
    let (m, s, d) = (Map::new(), SelectionState::default(), BTreeMap::new());
    let mesh = SceneMeshBuilder::build(&m, &s, ov, &d, false);
    mesh.line_vertices
        .into_iter()
        .filter(|v| v.color == color)
        .collect()
}

fn blank_ov() -> OverlayState {
    OverlayState {
        show_grid: false,
        ..Default::default()
    }
}

#[test]
fn artillery_rings_and_sightlines_emit_lifted_geometry_and_guard_non_finite() {
    let mut pts: Vec<[f64; 3]> = (0..12)
        .map(|i| [i as f64 * 40.0, (i % 2) as f64 * 80.0, 4.0])
        .collect();
    pts.push([f64::NAN, 0.0, 0.0]);
    let mk_r = |points, color| ArtilleryRingOverlay { points, color };
    let mk_s = |start, end| SightlineOverlay {
        start,
        end,
        color: SIGHT_LIME,
    };
    let mut ov = blank_ov();
    ov.artillery_rings = vec![
        mk_r(pts, ART_ORANGE),
        mk_r(vec![[0.0; 3]], ART_ORANGE),
        mk_r(vec![[0.0; 3], [10.0, 0.0, 0.0]], [f32::NAN, 0.0, 0.0, 1.0]),
    ];
    ov.sightline_overlays = vec![
        mk_s([-120., -40., 6.], [180., 90., 46.]),
        mk_s([f64::INFINITY, 0., 0.], [100., 0., 0.]),
        mk_s([10.; 3], [10.; 3]),
    ];
    let art = by_color(&ov, ART_ORANGE);
    assert_eq!(art.len(), 32, "closed 12-seg loop (24) + 2 ticks (8)");
    assert!(art.iter().all(|v| (v.position[2] - 14.0).abs() < 1e-3));
    let sl = by_color(&ov, SIGHT_LIME);
    assert_eq!(sl.len(), 18, "ray (2) + 2 end-cap diamonds (16)");
    assert!((sl[0].position[2] - 16.0).abs() < 1e-3 && (sl[1].position[2] - 56.0).abs() < 1e-3);
}

#[test]
fn symmetry_axis_modes_and_zone_preview_prism_are_guarded() {
    let mk = |mode, span_hu| SymmetryAxisOverlay {
        center_xy: [100.0, -50.0],
        mode,
        z_hu: 8.0,
        span_hu,
    };
    let mut ov = blank_ov();
    for (mode, expected) in [(0u8, 12usize), (1, 2), (2, 2), (3, 4), (9, 0)] {
        ov.symmetry_axis = Some(mk(mode, 800.0));
        let cyan = by_color(&ov, SYM_CYAN);
        assert_eq!(cyan.len(), expected, "mode {mode} vertex count");
        assert!(cyan.iter().all(|v| (v.position[2] - 20.0).abs() < 1e-3));
    }
    ov.symmetry_axis = Some(mk(3, -10.0));
    assert!(by_color(&ov, SYM_CYAN).is_empty());
    let mut pts = RECT_XY.to_vec();
    pts.push([f64::NAN, 0.0]);
    ov.zone_preview = Some(ZonePreviewOverlay {
        points_xy: pts,
        z_min: 120.0,
        z_max: 0.0,
        color: ZONE_MAGENTA,
    });
    let z = by_color(&ov, ZONE_MAGENTA);
    assert_eq!(z.len(), 24, "4 bottom + 4 top + 4 vertical pillars");
    assert!(z.iter().all(|v| (7.99..=128.01).contains(&v.position[2])));
}

#[test]
fn paket_62_overlays_invalidate_sync_scene_and_draw_on_gpu() {
    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let mut map = Map::new();
    let lo = DVec3::new(-640.0, -640.0, -32.0);
    let hi = DVec3::new(640.0, 640.0, 0.0);
    let floor = Block::from_aabb("floor", lo, hi, "DEV/DEV_MEASUREWALL01A").expect("floor");
    map.blocks.push(floor);
    let (dev, queue) = (offscreen.device(), offscreen.queue());
    let mut vr = ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
    let (sel, mut ov) = (SelectionState::default(), blank_ov());
    let art_pts = RECT_XY
        .iter()
        .map(|&[x, y]| [x * 1.6, y * 1.6, 0.0])
        .collect();
    assert!(vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    ov.artillery_rings = vec![ArtilleryRingOverlay {
        points: art_pts,
        color: ART_ORANGE,
    }];
    assert!(vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    ov.sightline_overlays = vec![SightlineOverlay {
        start: [-220.0, -100.0, 4.0],
        end: [220.0, 120.0, 48.0],
        color: SIGHT_LIME,
    }];
    assert!(vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    ov.symmetry_axis = Some(SymmetryAxisOverlay {
        center_xy: [0.0; 2],
        mode: 0,
        z_hu: 0.0,
        span_hu: 520.0,
    });
    assert!(vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    ov.zone_preview = Some(ZonePreviewOverlay {
        points_xy: RECT_XY.to_vec(),
        z_min: 0.0,
        z_max: 110.0,
        color: ZONE_MAGENTA,
    });
    assert!(vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 62, &map, &sel, &ov));
    let cam = Camera::new_perspective(DVec3::new(0.0, -340.0, 480.0), 90.0, -52.0);
    let base = RenderOptions {
        width: 512,
        height: 384,
        selection: sel,
        overlays: blank_ov(),
        ..Default::default()
    };
    let with_ov = RenderOptions {
        overlays: ov,
        ..base.clone()
    };
    let off_px = offscreen.render_rgba(&map, &cam, &base).expect("off");
    let on_px = offscreen.render_rgba(&map, &cam, &with_ov).expect("on");
    let changed = off_px
        .chunks_exact(4)
        .zip(on_px.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 300,
        "expected > 300 changed pixels, got {changed}"
    );
}
