//! Paket 8.1 `omni-view` tests: 3D-Chalk GPU overlays, translucent Agent Ghost Preview,
//! `sync_scene` invalidation, and 2x2 4-panel Visual-QA contact sheet rendering.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Aabb, Block, DisplacementGrid, Entity, Map};
use omni_view::{
    ChalkOverlay, ChalkOverlayKind, ContactSheetOptions, GhostPreviewOverlay, OffscreenRenderer,
    OverlayState, RenderOptions, SceneMeshBuilder, SelectionState, UNLIT_MATERIAL_KEY, ViewError,
    ViewRenderer,
};

const GHOST_ADD_WIRE: [f32; 4] = [0.22, 0.92, 1.0, 0.95];
const GHOST_DEL_WIRE: [f32; 4] = [0.96, 0.28, 0.34, 0.90];
const GHOST_ADD_RGB: [f32; 3] = [0.16, 0.88, 0.92];
const GHOST_DEL_RGB: [f32; 3] = [0.96, 0.22, 0.28];

fn blank_ov() -> OverlayState {
    OverlayState {
        show_grid: false,
        ..Default::default()
    }
}

fn box_blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).expect(id)
}

fn make_disp_block(id: &str, lo: [f64; 3], hi: [f64; 3]) -> Block {
    let mut blk = box_blk(id, lo, hi, "NATURE/BLENDGROUND");
    let mut disp = DisplacementGrid::flat(2, [lo[0], lo[1], hi[2]]).expect("power2 disp");
    disp.elevation = 16.0;
    disp.distances[2 * 5 + 2] = 64.0;
    let top_idx = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("top +Z face");
    blk.faces[top_idx].displacement = Some(Arc::new(disp));
    blk
}

fn build_sample_map() -> Map {
    let mut map = Map::new();
    map.blocks.push(box_blk(
        "ground",
        [-1024., -1024., -32.],
        [1024., 1024., 0.],
        "DEV/DEV_MEASUREWALL01A",
    ));
    map.blocks.push(box_blk(
        "bunker",
        [-192., -128., 0.],
        [192., 128., 160.],
        "CONCRETE/CONCRETEWALL001A",
    ));
    map.blocks.push(box_blk(
        "tower",
        [280., 180., 0.],
        [420., 320., 320.],
        "BRICK/BRICKWALL001A",
    ));
    map.entities.push(
        Entity::point("spawn_imp", "emp_info_player_imp").with_property("origin", "-320 -200 8"),
    );
    map
}

/// Decodes uncompressed stored-deflate RGBA PNG emitted by `omni_view::encode_rgba_png`.
fn decode_stored_png_rgba(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let (mut pos, mut w, mut h, mut idat) = (8usize, 0u32, 0u32, Vec::new());
    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let (kind, payload) = (&bytes[pos + 4..pos + 8], &bytes[pos + 8..pos + 8 + len]);
        if kind == b"IHDR" {
            w = u32::from_be_bytes(payload[0..4].try_into().unwrap());
            h = u32::from_be_bytes(payload[4..8].try_into().unwrap());
            assert_eq!((payload[8], payload[9]), (8, 6));
        } else if kind == b"IDAT" {
            idat.extend_from_slice(payload);
        } else if kind == b"IEND" {
            break;
        }
        pos += 12 + len;
    }
    let (mut z, mut raw) = (2usize, Vec::new());
    while z + 5 <= idat.len() {
        let bfinal = idat[z] & 1;
        let blen = u16::from_le_bytes([idat[z + 1], idat[z + 2]]) as usize;
        raw.extend_from_slice(&idat[z + 5..z + 5 + blen]);
        z += 5 + blen;
        if bfinal == 1 {
            break;
        }
    }
    let stride = (w as usize) * 4;
    let mut rgba = Vec::with_capacity(stride * (h as usize));
    for y in 0..(h as usize) {
        let row = y * (stride + 1);
        assert_eq!(raw[row], 0);
        rgba.extend_from_slice(&raw[row + 1..row + 1 + stride]);
    }
    (w, h, rgba)
}

fn quad_stats(rgba: &[u8], w: u32, x0: u32, y0: u32, qw: u32, qh: u32) -> ([f64; 3], f64) {
    let (mut sum, mut sum_sq, mut n) = ([0.0; 3], 0.0, 0.0);
    for y in (y0 + 36)..(y0 + qh - 8) {
        for x in (x0 + 8)..(x0 + qw - 8) {
            let i = (y * w + x) as usize * 4;
            let (r, g, b) = (rgba[i] as f64, rgba[i + 1] as f64, rgba[i + 2] as f64);
            sum = [sum[0] + r, sum[1] + g, sum[2] + b];
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            sum_sq += luma * luma;
            n += 1.0;
        }
    }
    let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
    let ml = 0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2];
    (mean, (sum_sq / n - ml * ml).max(0.0))
}

#[test]
fn chalk_overlays_emit_lines_and_translucent_accents_for_all_kinds() {
    let mut ov = blank_ov();
    ov.chalk_overlays = vec![
        ChalkOverlay {
            id: "pin_1".into(),
            kind: ChalkOverlayKind::Pin,
            pos: [0.0, 0.0, 0.0],
            end_pos: None,
            label: "Flag".into(),
            color: [1.0, 0.85, 0.2, 1.0],
            is_agent: true,
        },
        ChalkOverlay {
            id: "box_1".into(),
            kind: ChalkOverlayKind::Box,
            pos: [100.0, 100.0, 0.0],
            end_pos: Some([260.0, 220.0, 96.0]),
            label: "Zone".into(),
            color: [0.2, 0.9, 0.5, 1.0],
            is_agent: false,
        },
        ChalkOverlay {
            id: "arrow_1".into(),
            kind: ChalkOverlayKind::Arrow,
            pos: [-120.0, 0.0, 16.0],
            end_pos: Some([120.0, 80.0, 48.0]),
            label: "Push".into(),
            color: [0.95, 0.35, 0.25, 1.0],
            is_agent: true,
        },
        ChalkOverlay {
            id: "bad_nan".into(),
            kind: ChalkOverlayKind::Pin,
            pos: [f64::NAN, 0.0, 0.0],
            end_pos: None,
            label: "Skip".into(),
            color: [1.0; 4],
            is_agent: false,
        },
    ];
    let mesh = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &ov,
        &BTreeMap::new(),
        false,
    );
    assert!(mesh.solid_batches.is_empty());
    assert_eq!(mesh.translucent_brush_batches.len(), 3);
    assert!(
        mesh.translucent_brush_batches
            .iter()
            .all(|b| b.material == UNLIT_MATERIAL_KEY && b.index_count > 0)
    );
    assert!(mesh.line_vertices.len() > 120);
    assert!(
        mesh.solid_vertices
            .iter()
            .any(|v| v.tex_index == 2 && (v.color[3] - 0.14).abs() < 1e-4)
    );
}

#[test]
fn ghost_preview_emits_translucent_solids_and_wires_without_altering_base_map() {
    let (map, sel, dims) = (
        build_sample_map(),
        SelectionState::default(),
        BTreeMap::new(),
    );
    let base = SceneMeshBuilder::build(&map, &sel, &blank_ov(), &dims, false);
    let mut ov = blank_ov();
    ov.ghost_preview = Some(GhostPreviewOverlay {
        added_blocks: vec![
            box_blk(
                "g_wall",
                [0., -320., 0.],
                [128., -288., 128.],
                "DEV/DEV_MEASUREWALL01A",
            ),
            make_disp_block("g_disp", [-512., 256., 0.], [-256., 512., 16.]),
        ],
        added_entities: vec![
            Entity::point("g_cmd", "emp_info_player_nf").with_property("origin", "160 -256 8"),
        ],
        deleted_aabbs: vec![([280.0, 180.0, 0.0], [420.0, 320.0, 320.0])],
        added_entity_bounds: BTreeMap::new(),
    });
    let g = SceneMeshBuilder::build(&map, &sel, &ov, &dims, false);
    assert_eq!(g.solid_batches.len(), base.solid_batches.len());
    for (a, b) in base.solid_batches.iter().zip(g.solid_batches.iter()) {
        assert_eq!((&a.material, a.index_count), (&b.material, b.index_count));
    }
    assert_eq!(g.bounds, base.bounds);
    assert_eq!(g.translucent_brush_batches.len(), 4);
    assert!(
        g.translucent_brush_batches
            .iter()
            .all(|b| b.material == UNLIT_MATERIAL_KEY && b.index_count >= 24)
    );
    assert_eq!(
        g.translucent_brush_batches[1].index_count,
        4 * 4 * 2 * 3 * 2
    );
    let cyan = g
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_ADD_WIRE)
        .count();
    let red = g
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_DEL_WIRE)
        .count();
    assert!(cyan >= 24 + 80 + 24 && red == 24);
    let has_tint = |rgb: [f32; 3]| {
        g.solid_vertices.iter().any(|v| {
            v.tex_index == 2
                && (0..3).all(|k| (v.color[k] - rgb[k]).abs() < 1e-4)
                && (0.05..0.9).contains(&v.color[3])
        })
    };
    assert!(has_tint(GHOST_ADD_RGB) && has_tint(GHOST_DEL_RGB));

    // Verify `added_entity_bounds` override and `modelscale` fallback sizing.
    let mut b_ov = blank_ov();
    let mut eb = BTreeMap::new();
    eb.insert("g_ovr".into(), ([-100., -60., 0.], [100., 60., 200.]));
    b_ov.ghost_preview = Some(GhostPreviewOverlay {
        added_entities: vec![
            Entity::point("g_ovr", "prop_static").with_property("origin", "0 0 0"),
            Entity::point("g_scl", "prop_static")
                .with_property("origin", "500 0 0")
                .with_property("modelscale", "2.0"),
        ],
        added_entity_bounds: eb,
        ..Default::default()
    });
    let bm = SceneMeshBuilder::build(&Map::new(), &sel, &b_ov, &dims, false);
    let max_x_of = |near_x: f32| -> f32 {
        bm.line_vertices
            .iter()
            .filter(|v| v.color == GHOST_ADD_WIRE && (v.position[0] - near_x).abs() < 250.0)
            .map(|v| v.position[0])
            .fold(f32::NEG_INFINITY, f32::max)
    };
    assert!(
        (max_x_of(0.0) - 100.0).abs() < 1e-3,
        "custom bounds override"
    );
    assert!(
        (max_x_of(500.0) - 548.0).abs() < 1e-3,
        "prop_static 24 * 2.0"
    );
}

#[test]
fn contact_sheet_renders_four_distinct_panels_dividers_pills_and_sync_invalidation() {
    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let (map, sel, mut ov) = (build_sample_map(), SelectionState::default(), blank_ov());
    let (dev, queue) = (offscreen.device(), offscreen.queue());
    let mut vr = ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
    assert!(vr.sync_scene(dev, queue, 81, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 81, &map, &sel, &ov));
    ov.chalk_overlays.push(ChalkOverlay {
        id: "c1".into(),
        kind: ChalkOverlayKind::Box,
        pos: [-240.0, -240.0, 0.0],
        end_pos: Some([120.0, 120.0, 180.0]),
        label: "Target".into(),
        color: [1.0, 0.85, 0.18, 1.0],
        is_agent: true,
    });
    assert!(vr.sync_scene(dev, queue, 81, &map, &sel, &ov));
    ov.ghost_preview = Some(GhostPreviewOverlay {
        added_blocks: vec![box_blk(
            "g1",
            [-400., -80., 0.],
            [-240., 80., 192.],
            "DEV/DEV_MEASUREWALL01A",
        )],
        added_entities: Vec::new(),
        deleted_aabbs: vec![([280.0, 180.0, 0.0], [420.0, 320.0, 320.0])],
        added_entity_bounds: BTreeMap::new(),
    });
    assert!(vr.sync_scene(dev, queue, 81, &map, &sel, &ov));
    assert!(!vr.sync_scene(dev, queue, 81, &map, &sel, &ov));

    let bounds = Aabb::new(DVec3::new(-640., -640., -32.), DVec3::new(640., 640., 360.)).unwrap();
    let sheet = ContactSheetOptions {
        width: 1280,
        height: 720,
        focus_at: Some([0.0, 0.0, 96.0]),
        eye_from: None,
        bounds,
    };
    let opts = RenderOptions {
        width: 1280,
        height: 720,
        selection: sel,
        overlays: ov,
        ..Default::default()
    };
    let png = offscreen
        .render_contact_sheet_png(&map, &sheet, &opts)
        .expect("png");
    assert!(
        png.len() > 25_000,
        "expected PNG > 25 KB, got {}",
        png.len()
    );
    let (w, h, rgba) = decode_stored_png_rgba(&png);
    assert_eq!((w, h), (1280, 720));

    let quads = [
        quad_stats(&rgba, w, 0, 0, 640, 360),
        quad_stats(&rgba, w, 640, 0, 640, 360),
        quad_stats(&rgba, w, 0, 360, 640, 360),
        quad_stats(&rgba, w, 640, 360, 640, 360),
    ];
    for (i, (_, var)) in quads.iter().enumerate() {
        assert!(*var > 20.0, "panel {i} looks flat (variance={var:.1})");
    }
    let mut distinct = 0usize;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d: f64 = (0..3).map(|k| (quads[i].0[k] - quads[j].0[k]).abs()).sum();
            if d > 2.0 {
                distinct += 1;
            }
        }
    }
    assert!(distinct >= 4, "expected distinct panels, got {distinct}/6");
    for x in [639u32, 640] {
        let i = (180 * w + x) as usize * 4;
        assert_eq!(&rgba[i..i + 3], &[14, 17, 23]);
    }
    for y in [359u32, 360] {
        let i = (y * w + 320) as usize * 4;
        assert_eq!(&rgba[i..i + 3], &[14, 17, 23]);
    }
    for (qx, qy) in [(0u32, 0u32), (640, 0), (0, 360), (640, 360)] {
        let px = ((qy + 8)..(qy + 34))
            .flat_map(|y| ((qx + 8)..(qx + 220)).map(move |x| (y * w + x) as usize * 4))
            .filter(|&i| rgba[i] >= 225 && rgba[i + 1] >= 230 && rgba[i + 2] >= 240)
            .count();
        assert!(px > 120, "missing label pill text at ({qx},{qy}): {px}");
    }
    let ch = (520..560u32)
        .flat_map(|y| (940..980u32).map(move |x| (y * w + x) as usize * 4))
        .filter(|&i| rgba[i] == 255 && rgba[i + 1] == 214 && rgba[i + 2] == 68)
        .count();
    assert!(ch >= 20, "missing focus_at crosshair in Panel 4: {ch}");
}
