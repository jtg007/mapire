//! Paket 6.1a `omni-view` tests: unfiltered emerald/crimson 3D Collision Ghost ignoring
//! Quick-Hide (`selection.hidden_ids`) and GPU Z-Cutaway (`overlays.z_cutaway_max`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map};
use omni_view::{
    Camera, CollisionGhostHull, OffscreenRenderer, OverlayState, RenderOptions, SceneMeshBuilder,
    SelectionState, ViewError, ViewRenderer,
};

const GHOST_OK: [f32; 4] = [0.16, 0.90, 0.46, 0.88];
const GHOST_BLOCKED: [f32; 4] = [0.98, 0.24, 0.24, 0.96];
const WALL: &str = "DEV/DEV_MEASUREWALL01A";

fn box_edges(lo: [f64; 3], hi: [f64; 3]) -> Vec<([f64; 3], [f64; 3])> {
    let pt = |m: usize| {
        [
            if m & 1 == 0 { lo[0] } else { hi[0] },
            if m & 2 == 0 { lo[1] } else { hi[1] },
            if m & 4 == 0 { lo[2] } else { hi[2] },
        ]
    };
    let mut out = Vec::with_capacity(12);
    for a in 0..8 {
        for bit in [1, 2, 4] {
            if a & bit == 0 {
                out.push((pt(a), pt(a | bit)));
            }
        }
    }
    out
}

fn blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).expect(id)
}

fn ghost_hulls(with_nan: bool) -> Vec<CollisionGhostHull> {
    let mut ok_edges = box_edges([-160.0, -24.0, 24.0], [-112.0, 24.0, 96.0]);
    if with_nan {
        ok_edges.push(([f64::NAN, 0.0, 0.0], [1.0, 2.0, 3.0]));
    }
    let bad_edges = box_edges([112.0, -16.0, 24.0], [144.0, 16.0, 96.0]);
    vec![
        CollisionGhostHull {
            edges: ok_edges,
            blocked: false,
        },
        CollisionGhostHull {
            edges: bad_edges,
            blocked: true,
        },
    ]
}

fn ghost_scene() -> (Map, SelectionState) {
    let mut map = Map::new();
    let specs = [
        ("floor", [-256., -256., -32.], [256., 256., 0.], WALL),
        ("hidden_wall", [-96., -16., 0.], [-32., 16., 160.], WALL),
        (
            "trig",
            [300., 0., 0.],
            [364., 64., 64.],
            "TOOLS/TOOLSTRIGGER",
        ),
        ("hint", [300., 0., 0.], [364., 64., 64.], "TOOLS/TOOLSHINT"),
        ("skip", [300., 0., 0.], [364., 64., 64.], "TOOLS/TOOLSSKIP"),
        (
            "portal",
            [300., 0., 0.],
            [364., 64., 64.],
            "TOOLS/TOOLSAREAPORTAL",
        ),
    ];
    for (id, lo, hi, mat) in specs {
        map.blocks.push(blk(id, lo, hi, mat));
    }
    let mut water = blk(
        "water",
        [300., 100., -32.],
        [428., 228., 16.],
        "TOOLS/TOOLSNODRAW",
    );
    let top = water
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    water.faces[top].material = "NATURE/WATER_CANALS03".to_owned();
    map.blocks.push(water);
    let det = blk("hidden_detail_blk", [32., -24., 0.], [96., 24., 128.], WALL);
    map.entities
        .push(Entity::brush("ent_detail", "func_detail", vec![det]));
    let tr = blk("trig_ent_blk", [300., 240., 0.], [364., 304., 96.], WALL);
    map.entities
        .push(Entity::brush("ent_trig", "trigger_multiple", vec![tr]));
    let hidden = ["hidden_wall", "ent_detail", "hidden_detail_blk"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    (
        map,
        SelectionState {
            hidden_ids: hidden,
            ..Default::default()
        },
    )
}

#[test]
fn hidden_brush_and_cutaway_emit_unfiltered_emerald_and_crimson_ghost_lines() {
    let (map, sel) = ghost_scene();
    let dims = BTreeMap::new();
    let off = OverlayState {
        show_grid: false,
        z_cutaway_max: Some(16.0),
        collision_ghost_hulls: ghost_hulls(false),
        ..OverlayState::default()
    };
    let mesh_off = SceneMeshBuilder::build(&map, &sel, &off, &dims, false);
    assert_eq!(mesh_off.solid_triangle_count, 74);
    assert!(
        mesh_off
            .line_vertices
            .iter()
            .all(|v| v.color != GHOST_OK && v.color != GHOST_BLOCKED)
    );

    let on = OverlayState {
        show_collision_ghost: true,
        collision_ghost_hulls: ghost_hulls(true),
        ..off
    };
    let mesh_on = SceneMeshBuilder::build(&map, &sel, &on, &dims, false);
    assert_eq!(mesh_on.solid_triangle_count, 74);
    let ok: Vec<_> = mesh_on
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_OK)
        .collect();
    let bad: Vec<_> = mesh_on
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_BLOCKED)
        .collect();
    assert_eq!(ok.len(), 4 * 12 * 2);
    assert_eq!(bad.len(), 12 * 2);
    assert!(ok.iter().any(|v| (v.position[2] - 160.0).abs() < 1e-3));
    assert!(ok.iter().any(|v| (v.position[2] - 128.0).abs() < 1e-3));
    assert!(ok.iter().all(|v| v.position[0] < 260.0));
    assert!(bad.iter().all(|v| v.position[2] >= 24.0));
}

#[test]
fn collision_ghost_matches_bvh_blockers_solidity_movelinear_and_displacements() {
    let mut map = Map::new();
    map.blocks
        .push(blk("blocker_wall", [0., 0., 0.], [64., 64., 96.], WALL));
    let mv_blk = blk("mv_blk", [128., 0., 0.], [192., 64., 64.], WALL);
    map.entities
        .push(Entity::brush("ent_mv", "func_movelinear", vec![mv_blk]));
    let ns_blk = blk("ns_blk", [400., 0., 0.], [464., 64., 64.], WALL);
    let non_solid =
        Entity::brush("ent_ns", "func_brush", vec![ns_blk]).with_property("solidity", "1");
    map.entities.push(non_solid);

    let mut disp_blk = blk("disp_blk", [-256., 0., -32.], [-128., 128., 0.], WALL);
    let top = disp_blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let mut heights = vec![0.0; 25];
    heights[12] = 64.0;
    let grid = DisplacementGrid::from_height_grid(2, [-256., 0., 0.], 0.0, &heights, &[0.0; 25])
        .expect("disp");
    disp_blk.faces[top].displacement = Some(Arc::new(grid));
    map.blocks.push(disp_blk);

    let mut blocked = BTreeSet::new();
    blocked.insert("blocker_wall".to_owned());
    let ov = OverlayState {
        show_grid: false,
        show_collision_ghost: true,
        collision_ghost_blocked_ids: blocked,
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &ov,
        &BTreeMap::new(),
        false,
    );
    let ok: Vec<_> = mesh
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_OK)
        .collect();
    let bad: Vec<_> = mesh
        .line_vertices
        .iter()
        .filter(|v| v.color == GHOST_BLOCKED)
        .collect();
    assert_eq!(bad.len(), 12 * 2);
    assert!(bad.iter().all(|v| v.position[0] <= 64.0));
    // func_movelinear (12 edges) + power-2 displacement (4*5*2 = 40 edges); func_brush Solidity=1 skipped.
    assert_eq!(ok.len(), (12 + 40) * 2);
    assert!(
        ok.iter()
            .any(|v| (v.position[2] - 64.0).abs() < 1e-3 && v.position[0] < 0.0)
    );
    assert!(
        ok.iter()
            .all(|v| v.position[0] < 300.0 && v.position[2] >= 0.0)
    );
}

#[test]
fn collision_ghost_renders_under_cutaway_and_syncs_at_constant_scene_version() {
    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) => return,
        Err(e) => panic!("unexpected renderer init error: {e}"),
    };
    let (map, sel) = ghost_scene();
    {
        let (dev, queue) = (offscreen.device(), offscreen.queue());
        let mut vr = ViewRenderer::new(dev, queue, wgpu::TextureFormat::Rgba8Unorm);
        let mut ov = OverlayState {
            z_cutaway_max: Some(16.0),
            ..Default::default()
        };
        assert!(vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        ov.show_collision_ghost = true;
        assert!(vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        ov.collision_ghost_blocked_ids
            .insert("hidden_wall".to_owned());
        assert!(vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        assert!(!vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        ov.collision_ghost_hulls = ghost_hulls(false);
        assert!(vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
        ov.show_collision_ghost = false;
        assert!(vr.sync_scene(dev, queue, 42, &map, &sel, &ov));
    }

    let cam = Camera::new_perspective(DVec3::new(0.0, -280.0, 88.0), 90.0, -4.0);
    let base = RenderOptions {
        width: 320,
        height: 240,
        selection: sel,
        overlays: OverlayState {
            show_grid: false,
            z_cutaway_max: Some(16.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut ghost = base.clone();
    ghost.overlays.show_collision_ghost = true;
    ghost.overlays.collision_ghost_hulls = ghost_hulls(false);
    let img_off = offscreen.render_rgba(&map, &cam, &base).expect("off");
    let img_on = offscreen.render_rgba(&map, &cam, &ghost).expect("on");
    assert_ne!(img_off, img_on);
    let green = img_on
        .chunks_exact(4)
        .filter(|p| p[1] > p[0].saturating_add(40) && p[1] > p[2].saturating_add(20))
        .count();
    let red = img_on
        .chunks_exact(4)
        .filter(|p| p[0] > p[1].saturating_add(40) && p[0] > p[2].saturating_add(40))
        .count();
    assert!(
        green > 40 && red > 20,
        "expected emerald/crimson pixels, got {green}/{red}"
    );
}
