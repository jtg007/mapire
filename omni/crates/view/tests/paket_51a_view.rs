//! Paket 5.1a `omni-view` verification: cross-tile seam smoothing, relief face glow,
//! 3D sculpt brush preview, and real GPU 900-displacement × 100-stroke live sculpt benchmark.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Map};
use omni_view::{
    Camera, OffscreenRenderer, OverlayState, SceneMeshBuilder, SculptBrushPreview, SelectionState,
    ViewError, ViewKind,
};

const RAMP_GOLD: [f32; 4] = [1.0, 0.80, 0.20, 1.0];

fn make_disp_block(
    id: &str,
    x0: f64,
    y0: f64,
    size: f64,
    grid: DisplacementGrid,
) -> (Block, usize) {
    let mut blk = Block::from_aabb(
        id,
        DVec3::new(x0, y0, -32.0),
        DVec3::new(x0 + size, y0 + size, 0.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .expect("valid disp block");
    let top_idx = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("top +Z face");
    blk.faces[top_idx].displacement = Some(Arc::new(grid));
    (blk, top_idx)
}

fn bent_grid(x0: f64, y0: f64, size: f64, height_fn: impl Fn(f64, f64) -> f64) -> DisplacementGrid {
    let side = 9usize;
    let mut heights = Vec::with_capacity(side * side);
    for r in 0..side {
        let wy = y0 + size * (r as f64) / ((side - 1) as f64);
        for c in 0..side {
            let wx = x0 + size * (c as f64) / ((side - 1) as f64);
            heights.push(height_fn(wx, wy));
        }
    }
    let alphas = vec![0.0f32; side * side];
    DisplacementGrid::from_height_grid(3, [x0, y0, 0.0], 0.0, &heights, &alphas).expect("grid")
}

fn quantize_q4(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (f64::from(p[0]) * 4.0).round() as i64,
        (f64::from(p[1]) * 4.0).round() as i64,
        (f64::from(p[2]) * 4.0).round() as i64,
    )
}

#[test]
fn cross_tile_seam_normals_are_continuous_on_bent_2x2_terrain() {
    // Asymmetric ridge across x = 512 and y = 512 so raw per-tile slopes differ sharply across seams.
    let ridge = |wx: f64, wy: f64| {
        let dx = if wx <= 512.0 {
            (wx / 512.0) * 160.0
        } else {
            160.0 - ((wx - 512.0) / 512.0) * 40.0
        };
        let dy = if wy <= 512.0 {
            (wy / 512.0) * 96.0
        } else {
            96.0 - ((wy - 512.0) / 512.0) * 18.0
        };
        dx + dy
    };

    let mut map = Map::new();
    for ty in 0..2 {
        for tx in 0..2 {
            let x0 = (tx as f64) * 512.0;
            let y0 = (ty as f64) * 512.0;
            let (blk, _) = make_disp_block(
                &format!("tile_{tx}_{ty}"),
                x0,
                y0,
                512.0,
                bent_grid(x0, y0, 512.0, ridge),
            );
            map.blocks.push(blk);
        }
    }

    let mesh = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );

    let mut by_pos: BTreeMap<(i64, i64, i64), Vec<DVec3>> = BTreeMap::new();
    for v in &mesh.solid_vertices {
        let n = DVec3::from_array(v.normal.map(f64::from)).normalize_or_zero();
        by_pos.entry(quantize_q4(v.position)).or_default().push(n);
    }

    let mut shared_count = 0usize;
    for (pos, normals) in by_pos {
        if normals.len() >= 2 {
            shared_count += 1;
            let ref_n = normals[0];
            for &n in &normals[1..] {
                let d = ref_n.dot(n);
                assert!(
                    d > 0.9999,
                    "seam discontinuity at {pos:?}: dot({ref_n:?}, {n:?}) = {d}"
                );
            }
        }
    }
    assert!(
        shared_count >= 33,
        "expected full 2x2 cross seam (>= 33 shared vertices), got {shared_count}"
    );
}

#[test]
fn relief_face_glow_follows_displaced_surface_along_smoothed_normals() {
    let mut map = Map::new();
    let (blk, top_idx) = make_disp_block(
        "sculpted_0",
        0.0,
        0.0,
        512.0,
        bent_grid(0.0, 0.0, 512.0, |x, y| {
            let cx = (x - 256.0) / 256.0;
            let cy = (y - 256.0) / 256.0;
            (1.0 - cx * cx) * (1.0 - cy * cy) * 140.0 + 32.0
        }),
    );
    map.blocks.push(blk);

    let mut sel = SelectionState::default();
    sel.selected_faces
        .insert(("sculpted_0".to_owned(), top_idx));

    let mesh = SceneMeshBuilder::build(
        &map,
        &sel,
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert_eq!(mesh.solid_vertices.len(), 81);
    assert_eq!(mesh.overlay_solid_vertices.len(), 81);
    assert_eq!(mesh.overlay_solid_indices.len(), 8 * 8 * 2 * 3);

    for (sv, gv) in mesh
        .solid_vertices
        .iter()
        .zip(mesh.overlay_solid_vertices.iter())
    {
        let p = DVec3::from_array(sv.position.map(f64::from));
        let n = DVec3::from_array(sv.normal.map(f64::from)).normalize();
        let expected = p + n * 0.5;
        let actual = DVec3::from_array(gv.position.map(f64::from));
        assert!(
            (actual - expected).length() < 1e-3,
            "glow vertex must sit at pos + smoothed_normal * 0.5: got {actual:?} vs {expected:?}"
        );
        assert!(actual.z > 30.0, "glow must follow relief, never z=0 plane");
    }

    // Displaced boundary outline edges sit at pos + n * 0.6 HU (`4 * 8 = 32` segments = 64 verts).
    let edge_col = [0.48f32, 0.76, 1.0, 0.96];
    let boundary_verts: Vec<_> = mesh
        .line_vertices
        .iter()
        .filter(|v| v.color == edge_col)
        .collect();
    assert_eq!(boundary_verts.len(), 4 * 8 * 2);
}

#[test]
fn sculpt_brush_preview_emits_tangent_rings_normal_tick_and_ramp_line() {
    let base_lines = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    )
    .line_vertices
    .len();

    let center = [256.0, 128.0, 64.0];
    let normal = DVec3::new(0.0, 0.6, 0.8).normalize();
    let radius = 120.0;
    let inner = 48.0;
    let ramp_start = [0.0, 0.0, 0.0];
    let color = [0.25f32, 0.85, 0.95, 1.0];

    let overlays = OverlayState {
        sculpt_brush_preview: Some(SculptBrushPreview {
            center,
            normal: normal.to_array(),
            radius_hu: radius,
            inner_radius_hu: inner,
            ramp_start: Some(ramp_start),
            color,
        }),
        ..OverlayState::default()
    };
    let lines = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &overlays,
        &BTreeMap::new(),
        false,
    )
    .line_vertices;

    let added = &lines[base_lines..];
    // 48 outer + 48 inner + 1 normal tick + 1 ramp segment = 98 segments = 196 vertices.
    assert_eq!(added.len(), 196);

    let lifted = DVec3::from_array(center) + normal * 1.5;
    for v in &added[0..96] {
        let p = DVec3::from_array(v.position.map(f64::from));
        let delta = p - lifted;
        assert!(delta.dot(normal).abs() < 1e-2, "outer ring must be tangent");
        assert!(
            (delta.length() - radius).abs() < 0.05,
            "outer ring radius mismatch: {}",
            delta.length()
        );
    }
    for v in &added[96..192] {
        let p = DVec3::from_array(v.position.map(f64::from));
        let delta = p - lifted;
        assert!(delta.dot(normal).abs() < 1e-2, "inner ring must be tangent");
        assert!(
            (delta.length() - inner).abs() < 0.05,
            "inner ring radius mismatch: {}",
            delta.length()
        );
    }
    assert_eq!(added[194].color, RAMP_GOLD);
    assert_eq!(added[195].color, RAMP_GOLD);
}

#[test]
fn benchmark_900_power3_displacements_100_sculpt_strokes_at_60fps() {
    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => {
            eprintln!("SKIPPING 900-disp GPU benchmark: NoGpuAdapter");
            return;
        }
        Err(err) => panic!("OffscreenRenderer init failed: {err}"),
    };

    const GRID: usize = 30;
    const TILE_HU: f64 = 256.0;
    let mut map = Map::new();
    let mut top_faces = Vec::with_capacity(GRID * GRID);
    for ty in 0..GRID {
        for tx in 0..GRID {
            let x0 = (tx as f64) * TILE_HU;
            let y0 = (ty as f64) * TILE_HU;
            let base = DisplacementGrid::flat(3, [x0, y0, 0.0]).expect("flat power3");
            let (blk, top_idx) = make_disp_block(&format!("d_{tx}_{ty}"), x0, y0, TILE_HU, base);
            top_faces.push((blk.id.clone(), top_idx));
            map.blocks.push(blk);
        }
    }

    let width = 1280u32;
    let height = 720u32;
    let mut camera = Camera::default_for(ViewKind::Perspective3D);
    camera.look_at(
        DVec3::new(3840.0, -2400.0, 2600.0),
        DVec3::new(3840.0, 3840.0, 0.0),
    );
    let selection = SelectionState::default();
    let mut overlays = OverlayState::default();
    let mut scene_version = 1u64;
    let mut cam_ver = 1u64;

    // Initial full upload + warmup frame.
    let (device, queue) = (offscreen.device().clone(), offscreen.queue().clone());
    let target_view = offscreen
        .ensure_color_target(width, height)
        .expect("target")
        .clone();
    offscreen.renderer_mut().sync_scene(
        &device,
        &queue,
        scene_version,
        &map,
        &selection,
        &overlays,
    );
    offscreen.renderer_mut().render_single_if_dirty(
        &device,
        &queue,
        &target_view,
        width,
        height,
        cam_ver,
        &camera,
        [0.08, 0.09, 0.11, 1.0],
    );
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let expected_tris = GRID * GRID * 8 * 8 * 2;
    assert_eq!(offscreen.renderer().last_triangle_count(), expected_tris);

    let t0 = Instant::now();
    for stroke in 0..100usize {
        let cx = 2 + (stroke % (GRID - 4));
        let cy = 2 + ((stroke * 3) % (GRID - 4));
        let bump = 16.0 + ((stroke % 17) as f64) * 6.0;
        let brush_pos = [
            (cx as f64 + 0.5) * TILE_HU,
            (cy as f64 + 0.5) * TILE_HU,
            bump,
        ];
        overlays.sculpt_brush_preview = Some(SculptBrushPreview {
            center: brush_pos,
            normal: [0.0, 0.0, 1.0],
            radius_hu: 220.0,
            inner_radius_hu: 90.0,
            ramp_start: None,
            color: [0.3, 0.9, 1.0, 1.0],
        });

        if stroke < 50 {
            // Live drag via transient `disp_overrides` (zero `scene_version` bump).
            overlays.disp_overrides.clear();
            for dy in 0..3usize {
                for dx in 0..3usize {
                    let ti = (cy + dy - 1) * GRID + (cx + dx - 1);
                    let (ref bid, fi) = top_faces[ti];
                    let mut grid = map.blocks[ti].faces[fi]
                        .displacement
                        .as_deref()
                        .unwrap()
                        .clone();
                    grid.distances[4 * 9 + 4] += bump;
                    overlays
                        .disp_overrides
                        .insert((bid.clone(), fi), Arc::new(grid));
                }
            }
        } else {
            // Committed sculpt strokes via `Arc::make_mut` + `scene_version` bump.
            overlays.disp_overrides.clear();
            for dy in 0..2usize {
                for dx in 0..2usize {
                    let ti = (cy + dy) * GRID + (cx + dx);
                    let fi = top_faces[ti].1;
                    let arc = map.blocks[ti].faces[fi].displacement.as_mut().unwrap();
                    Arc::make_mut(arc).distances[4 * 9 + 4] += bump * 0.25;
                }
            }
            scene_version += 1;
        }

        offscreen.renderer_mut().sync_scene(
            &device,
            &queue,
            scene_version,
            &map,
            &selection,
            &overlays,
        );
        cam_ver += 1;
        offscreen.renderer_mut().render_single_if_dirty(
            &device,
            &queue,
            &target_view,
            width,
            height,
            cam_ver,
            &camera,
            [0.08, 0.09, 0.11, 1.0],
        );
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed = t0.elapsed().as_secs_f64();
    let fps = 100.0 / elapsed;
    let ms_per_frame = (elapsed * 1000.0) / 100.0;
    println!(
        "900-disp Power-3 ({expected_tris} tris) x 100 sculpt strokes on {}: \
         {:.2} ms/frame ({:.1} FPS, draws={})",
        offscreen.adapter_name(),
        ms_per_frame,
        fps,
        offscreen.renderer().last_draw_calls(),
    );
    // Idle repeat frame must do zero GPU work.
    assert!(
        !offscreen.renderer_mut().sync_scene(
            &device,
            &queue,
            scene_version,
            &map,
            &selection,
            &overlays
        ),
        "idle sync_scene must return false"
    );
    assert!(
        cfg!(ci) || fps >= 60.0,
        "expected >= 60 FPS live sculpting on 900 displacements, got {fps:.1} FPS ({ms_per_frame:.2} ms/frame)"
    );
}
