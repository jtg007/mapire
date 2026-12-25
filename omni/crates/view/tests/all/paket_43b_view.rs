//! Integration tests for Paket 4.3b `omni-view`:
//! hardware instancing (1,000 props), sorted translucency, FGD 3D helpers, and prop previews.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, InstanceRaw, InstancedModelVertex, OffscreenRenderer, OverlayState, RenderOptions,
    SceneMeshBuilder, SelectionState, TextureUpload, TranslucentDrawItem, TranslucentDrawKind,
    ViewError, ViewKind, ViewModelAsset, ViewModelSubmesh, ViewModelVertex,
    append_cubemap_sidelist_edges, append_light_spot_cone_edges, append_origin_axis_edges,
    append_sphere_helper_edges, render_model_preview_software, sort_translucent_back_to_front,
};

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

fn make_prism(
    key: &str,
    mat: &str,
    sides: usize,
    r: f32,
    h: f32,
    tint: [f32; 3],
) -> ViewModelAsset {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for ring in 0..2 {
        let (z, rr) = if ring == 0 { (0.0, r) } else { (h, r * 0.25) };
        for i in 0..sides {
            let sc = DVec2::from_angle(TAU * (i as f64) / (sides as f64));
            let (nx, ny) = (sc.x as f32, sc.y as f32);
            vertices.push(ViewModelVertex {
                position: [nx * rr, ny * rr, z],
                normal: [nx, ny, 0.35],
                uv: [(i as f32) / (sides as f32), ring as f32],
            });
        }
    }
    let apex = vertices.len() as u32;
    vertices.push(ViewModelVertex {
        position: [0.0, 0.0, h * 1.15],
        normal: [0.0, 0.0, 1.0],
        uv: [0.5, 0.5],
    });
    for i in 0..sides {
        let next = (i + 1) % sides;
        let [b0, b1, t0, t1] = [i, next, sides + i, sides + next].map(|v| v as u32);
        indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0, t0, t1, apex]);
    }
    ViewModelAsset {
        key: key.to_owned(),
        submeshes: vec![ViewModelSubmesh {
            vertices,
            indices,
            material: mat.to_owned(),
            alpha_test: false,
            translucent: false,
            no_cull: false,
            unlit: false,
            tint_rgb: tint,
        }],
        bounds_min: [-r, -r, 0.0],
        bounds_max: [r, r, h * 1.15],
    }
}

fn make_translucent_quad(key: &str, mat: &str, half: f32) -> ViewModelAsset {
    let corners = [
        [-half, 0.0, -half, 0.0, 0.0],
        [half, 0.0, -half, 1.0, 0.0],
        [half, 0.0, half, 1.0, 1.0],
        [-half, 0.0, half, 0.0, 1.0],
    ];
    let vertices = corners
        .into_iter()
        .map(|[x, y, z, u, v]| ViewModelVertex {
            position: [x, y, z],
            normal: [0.0, -1.0, 0.0],
            uv: [u, v],
        })
        .collect();
    ViewModelAsset {
        key: key.to_owned(),
        submeshes: vec![ViewModelSubmesh {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            material: mat.to_owned(),
            alpha_test: false,
            translucent: true,
            no_cull: true,
            unlit: false,
            tint_rgb: [1.0, 1.0, 1.0],
        }],
        bounds_min: [-half, -2.0, -half],
        bounds_max: [half, 2.0, half],
    }
}

#[test]
fn instance_layouts_and_zero_cpu_vertex_expansion() {
    assert_eq!(std::mem::size_of::<InstanceRaw>(), 80);
    assert_eq!(InstanceRaw::STRIDE, 80);
    assert_eq!(std::mem::size_of::<InstancedModelVertex>(), 32);
    assert_eq!(InstancedModelVertex::STRIDE, 32);
    let mut bytes = Vec::new();
    let xf = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
    ];
    InstanceRaw::from_transform_and_tint(xf, [0.5, 0.75, 1.0], 3).write_le_bytes(&mut bytes);
    assert_eq!(bytes.len(), 80);
    assert_eq!(&bytes[48..52], &10.0f32.to_le_bytes());
    assert_eq!(&bytes[76..80], &3.0f32.to_le_bytes());

    let tree = make_prism(
        "mdl:models/test/tree.mdl#0",
        "props/tree",
        8,
        24.0,
        128.0,
        [0.3, 0.65, 0.25],
    );
    let models = BTreeMap::from([(tree.key.clone(), tree)]);
    let mut map = Map::new();
    map.entities.push(
        Entity::point("t0", "prop_static")
            .with_property("model", "models/test/tree.mdl")
            .with_property("origin", "128 64 0")
            .with_property("angles", "0 45 0"),
    );
    let sel = SelectionState {
        selected_entities: ["t0".to_owned()].into_iter().collect(),
        ..SelectionState::default()
    };
    let ov = OverlayState::default();
    let dims = BTreeMap::new();
    let base = SceneMeshBuilder::build_with_options(
        &map,
        &SelectionState::default(),
        &ov,
        &dims,
        &models,
        false,
        false,
    );
    let picked = SceneMeshBuilder::build_with_options(&map, &sel, &ov, &dims, &models, true, false);
    assert_eq!(base.solid_vertices.len(), 0);
    assert_eq!(base.model_instances.len(), 1);
    assert_eq!(picked.solid_vertices.len(), 0);
    assert!(picked.model_instances[0].selected);
    assert!(picked.line_vertices.len() > base.line_vertices.len());
    assert!(!picked.wireframe_vertices.is_empty());
}

#[test]
fn benchmark_1000_instanced_props_ge_144_fps() {
    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let tree = make_prism(
        "mdl:models/test/tree.mdl#0",
        "props/tree",
        10,
        24.0,
        140.0,
        [0.28, 0.58, 0.24],
    );
    let rock = make_prism(
        "mdl:models/test/rock.mdl#0",
        "props/rock",
        8,
        30.0,
        42.0,
        [0.54, 0.52, 0.50],
    );
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "ground",
            DVec3::new(-2048.0, -2048.0, -16.0),
            DVec3::new(2048.0, 2048.0, 0.0),
            "dev/ground",
        )
        .expect("ground block"),
    );
    for i in 0..1000usize {
        let (x, y) = (
            -1560.0 + (i % 40) as f64 * 80.0,
            -1000.0 + (i / 40) as f64 * 80.0,
        );
        let mdl = if i < 500 {
            "models/test/tree.mdl"
        } else {
            "models/test/rock.mdl"
        };
        map.entities.push(
            Entity::point(format!("p{i}"), "prop_static")
                .with_property("model", mdl)
                .with_property("origin", format!("{x:.1} {y:.1} 0"))
                .with_property("angles", format!("0 {:.1} 0", ((i * 37) % 360) as f64)),
        );
    }
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(-1200.0, -1400.0, 520.0),
        DVec3::new(0.0, 0.0, 40.0),
    );
    let opts = RenderOptions {
        width: 1280,
        height: 720,
        models: vec![tree, rock],
        textures: vec![
            solid_tex("dev/ground", [64, 72, 68, 255]),
            solid_tex("props/tree", [76, 152, 68, 255]),
            solid_tex("props/rock", [148, 144, 138, 255]),
        ],
        ..RenderOptions::default()
    };
    let stats = offscreen
        .benchmark_frames(&map, &cam, &opts, 90)
        .expect("1000-prop benchmark");
    eprintln!(
        "1000-prop benchmark: {:.1} FPS on '{}' ({} tris, {} draws, {} instanced draws, {} props)",
        stats.fps,
        stats.adapter_name,
        stats.triangle_count,
        stats.draw_calls,
        stats.instanced_draw_calls,
        stats.instanced_prop_count
    );
    assert_eq!(stats.instanced_prop_count, 1000);
    assert!(
        stats.instanced_draw_calls <= 6,
        "got {} instanced draw calls",
        stats.instanced_draw_calls
    );
    let low = stats.adapter_name.to_ascii_lowercase();
    let is_sw = ["llvmpipe", "swiftshader", "lavapipe", "software"]
        .iter()
        .any(|s| low.contains(s));
    if !is_sw && !cfg!(ci) {
        assert!(
            stats.fps >= 144.0,
            "expected >=144 FPS on '{}', got {:.1}",
            stats.adapter_name,
            stats.fps
        );
    }
}

#[test]
fn sorted_translucency_orders_back_to_front_and_blends_on_gpu() {
    let mut items = vec![
        TranslucentDrawItem {
            world_center: [0.0, 10.0, 0.0],
            kind: TranslucentDrawKind::BrushBatch {
                tex_index: 1,
                first_index: 0,
                index_count: 6,
            },
        },
        TranslucentDrawItem {
            world_center: [0.0, 200.0, 0.0],
            kind: TranslucentDrawKind::InstancedModel {
                model_key: "far".to_owned(),
                submesh_idx: 0,
                instance_index: 0,
            },
        },
        TranslucentDrawItem {
            world_center: [0.0, 80.0, 0.0],
            kind: TranslucentDrawKind::InstancedModel {
                model_key: "mid".to_owned(),
                submesh_idx: 0,
                instance_index: 1,
            },
        },
    ];
    sort_translucent_back_to_front(&mut items, [0.0, 0.0, 0.0]);
    assert_eq!(
        items.iter().map(|i| i.world_center[1]).collect::<Vec<_>>(),
        vec![200.0, 80.0, 10.0]
    );
    sort_translucent_back_to_front(&mut items, [0.0, 300.0, 0.0]);
    assert_eq!(
        items.iter().map(|i| i.world_center[1]).collect::<Vec<_>>(),
        vec![10.0, 80.0, 200.0]
    );

    let mut glass_map = Map::new();
    glass_map.blocks.push(
        Block::from_aabb(
            "glass_pane",
            DVec3::new(-32.0, -4.0, 0.0),
            DVec3::new(32.0, 4.0, 64.0),
            "dev/glass_window",
        )
        .expect("glass block"),
    );
    let glass_mesh = SceneMeshBuilder::build(
        &glass_map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        false,
    );
    assert!(glass_mesh.solid_batches.is_empty());
    assert_eq!(glass_mesh.translucent_brush_batches.len(), 6);

    let Some(mut offscreen) = init_offscreen_or_skip_on_wine() else {
        return;
    };
    let mut map = Map::new();
    map.entities.push(
        Entity::point("q_red", "prop_static")
            .with_property("model", "models/test/red.mdl")
            .with_property("origin", "0 -40 48"),
    );
    map.entities.push(
        Entity::point("q_blue", "prop_static")
            .with_property("model", "models/test/blue.mdl")
            .with_property("origin", "0 40 48"),
    );
    let opts = RenderOptions {
        width: 128,
        height: 128,
        models: vec![
            make_translucent_quad("mdl:models/test/red.mdl#0", "fx/red", 48.0),
            make_translucent_quad("mdl:models/test/blue.mdl#0", "fx/blue", 48.0),
        ],
        textures: vec![
            solid_tex("fx/red", [240, 20, 20, 140]),
            solid_tex("fx/blue", [20, 40, 240, 140]),
        ],
        overlays: OverlayState {
            show_grid: false,
            ..OverlayState::default()
        },
        clear_color: [0.0, 0.0, 0.0, 1.0],
        ..RenderOptions::default()
    };
    let mut cam_front = Camera::new_perspective(DVec3::new(0.0, -180.0, 48.0), 90.0, 0.0);
    cam_front.look_at(DVec3::new(0.0, -180.0, 48.0), DVec3::new(0.0, 0.0, 48.0));
    let front_px = offscreen
        .render_rgba(&map, &cam_front, &opts)
        .expect("front render");
    let c_front = &front_px[(64 * 128 + 64) * 4..(64 * 128 + 64) * 4 + 4];

    let mut cam_back = Camera::new_perspective(DVec3::new(0.0, 180.0, 48.0), -90.0, 0.0);
    cam_back.look_at(DVec3::new(0.0, 180.0, 48.0), DVec3::new(0.0, 0.0, 48.0));
    let back_px = offscreen
        .render_rgba(&map, &cam_back, &opts)
        .expect("back render");
    let c_back = &back_px[(64 * 128 + 64) * 4..(64 * 128 + 64) * 4 + 4];
    assert!(
        c_front[0] > c_front[2],
        "front (red nearer) must be red-dominant, got {c_front:?}"
    );
    assert!(
        c_back[2] > c_back[0],
        "back (blue nearer) must be blue-dominant, got {c_back:?}"
    );
}

#[test]
fn fgd_helpers_and_software_prop_preview_work() {
    let mut edges = Vec::new();
    append_sphere_helper_edges(DVec3::ZERO, 64.0, [1.0, 0.8, 0.2, 1.0], &mut edges);
    assert_eq!(edges.len(), 96);
    assert!(
        edges
            .iter()
            .all(|e| (DVec3::from_array(e.a).length() - 64.0).abs() < 1e-6)
    );

    let mut cone = Vec::new();
    append_light_spot_cone_edges(
        DVec3::new(0.0, 0.0, 128.0),
        [0.0; 3],
        Some(-90.0),
        20.0,
        45.0,
        96.0,
        &mut cone,
    );
    assert_eq!(cone.len(), 56);
    assert!(cone.iter().all(|e| e.b[2] < 128.0 + 1e-6));

    let mut side = Vec::new();
    let quad = vec![
        DVec3::new(64.0, -8.0, 0.0),
        DVec3::new(64.0, 8.0, 0.0),
        DVec3::new(64.0, 8.0, 16.0),
        DVec3::new(64.0, -8.0, 16.0),
    ];
    append_cubemap_sidelist_edges(
        DVec3::ZERO,
        &[(DVec3::new(64.0, 0.0, 0.0), quad)],
        &mut side,
    );
    assert_eq!(side.len(), 5);

    let mut axes = Vec::new();
    append_origin_axis_edges(DVec3::ZERO, Some(DVec3::new(0.0, 0.0, 64.0)), &mut axes);
    assert_eq!(axes.len(), 4);

    let overlays = OverlayState {
        show_grid: false,
        fgd_helper_edges: edges.clone(),
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build(
        &Map::new(),
        &SelectionState::default(),
        &overlays,
        &BTreeMap::new(),
        false,
    );
    assert_eq!(mesh.line_vertices.len(), edges.len() * 2);

    let asset = make_prism(
        "mdl:models/test/prop.mdl#0",
        "props/crate",
        6,
        32.0,
        72.0,
        [0.9, 0.6, 0.3],
    );
    let tex = [solid_tex("props/crate", [220, 140, 70, 255])];
    let img0 = render_model_preview_software(&asset, &tex, 0.0, 160, 120);
    let img90 = render_model_preview_software(&asset, &tex, 90.0, 160, 120);
    assert_eq!(img0.len(), 160 * 120 * 4);
    let diff = img0
        .chunks_exact(4)
        .zip(img90.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(diff > 100, "rotation 0->90 must change pixels (got {diff})");
    if let Some(mut offscreen) = init_offscreen_or_skip_on_wine() {
        assert_eq!(
            offscreen
                .render_model_preview_rgba(&asset, &tex, 0.0, 160, 120)
                .expect("preview"),
            img0
        );
        assert!(
            offscreen
                .render_model_preview_rgba(&asset, &tex, 0.0, 0, 120)
                .is_err()
        );
    }
}
