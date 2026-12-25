//! Tests for the pure `f64` 3D luxel-grid overlay generator (`Paket 4.1c`).

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{Block, Entity, Face, Map, Plane};
use omni_view::{
    LuxelHeatLevel, classify_luxel_heat, compute_block_luxel_overlays, compute_scene_luxel_overlays,
};

fn box_block(id: &str, min: DVec3, max: DVec3, material: &str, scale: u32) -> Block {
    let mut block = Block::from_aabb(id, min, max, material).expect("valid box");
    block
        .faces
        .iter_mut()
        .for_each(|f| f.lightmap_scale = scale);
    block
}

#[test]
fn classify_heat_bands_match_source_thresholds() {
    assert_eq!(classify_luxel_heat(8, 17.0, 17.0), LuxelHeatLevel::Fine8);
    assert_eq!(
        classify_luxel_heat(16, 9.0, 9.0),
        LuxelHeatLevel::Standard16
    );
    assert_eq!(
        classify_luxel_heat(32, 33.0, 33.0),
        LuxelHeatLevel::Coarse32
    );
    assert_eq!(classify_luxel_heat(64, 65.0, 65.0), LuxelHeatLevel::Ultra64);
    assert_eq!(
        classify_luxel_heat(64, 126.0, 126.0),
        LuxelHeatLevel::Ultra64
    );
    assert_eq!(
        classify_luxel_heat(16, 127.0, 9.0),
        LuxelHeatLevel::OverLimit126
    );
    assert_eq!(
        classify_luxel_heat(8, 126.1, 4.0),
        LuxelHeatLevel::OverLimit126
    );
}

#[test]
fn box_128_at_scale_16_has_9_luxels_and_clipped_offset_lines() {
    let (min, max) = (DVec3::ZERO, DVec3::splat(128.0));
    let block = box_block("b1", min, max, "concrete/wall01", 16);
    let overlays = compute_block_luxel_overlays(&block, None, 256);
    assert_eq!(overlays.len(), 6);
    for ov in &overlays {
        assert_eq!(ov.block_id, "b1");
        assert_eq!(ov.lightmap_scale, 16);
        assert_eq!(ov.heat, LuxelHeatLevel::Standard16);
        assert!((ov.luxels_u - 9.0).abs() < 1e-6 && (ov.luxels_v - 9.0).abs() < 1e-6);
        assert_eq!(ov.lines.len(), 14);
        let plane = block.faces[ov.face_index].plane;
        for &(a, b) in &ov.lines {
            assert!((plane.signed_distance(a) - 0.5).abs() < 1e-6);
            assert!((plane.signed_distance(b) - 0.5).abs() < 1e-6);
            for pt in [a - plane.normal * 0.5, b - plane.normal * 0.5] {
                assert!(pt.cmpge(min - DVec3::splat(1e-6)).all());
                assert!(pt.cmple(max + DVec3::splat(1e-6)).all());
            }
        }
    }
    let only_top = compute_block_luxel_overlays(&block, Some(5), 256);
    assert_eq!(only_top.len(), 1);
    assert_eq!(only_top[0].face_index, 5);
}

#[test]
fn floor_4096_flags_overlimit_at_16_and_clears_at_64() {
    let mut floor = box_block(
        "big_floor",
        DVec3::ZERO,
        DVec3::new(4096.0, 4096.0, 64.0),
        "concrete/floor01",
        16,
    );
    let ov_16 = compute_block_luxel_overlays(&floor, Some(5), 64);
    assert_eq!(ov_16.len(), 1);
    assert_eq!(ov_16[0].heat, LuxelHeatLevel::OverLimit126);
    assert!(ov_16[0].luxels_u > 126.0 && ov_16[0].luxels_v > 126.0);
    assert!(ov_16[0].lines.len() <= 64 && !ov_16[0].lines.is_empty());

    floor.faces[5].lightmap_scale = 64;
    let ov_64 = compute_block_luxel_overlays(&floor, Some(5), 64);
    assert_eq!(ov_64[0].heat, LuxelHeatLevel::Ultra64);
    assert!((ov_64[0].luxels_u - 65.0).abs() < 1e-6 && (ov_64[0].luxels_v - 65.0).abs() < 1e-6);
    assert!(ov_64[0].luxels_u <= 65.0 && ov_64[0].luxels_v <= 65.0);
}

#[test]
fn sloped_wedge_face_lines_lie_on_offset_plane_inside_polygon() {
    let mut block = box_block(
        "wedge",
        DVec3::ZERO,
        DVec3::splat(128.0),
        "brick/brick01",
        16,
    );
    let n = DVec3::new(1.0, 0.0, 1.0).normalize();
    let plane = Plane::from_normal_distance(n, n.dot(DVec3::new(0.0, 0.0, 128.0))).expect("plane");
    block.faces.push(Face::new(plane, "brick/brick01"));
    let slope_idx = block.faces.len() - 1;
    let ovs = compute_block_luxel_overlays(&block, Some(slope_idx), 256);
    assert_eq!(ovs.len(), 1);
    assert!(!ovs[0].lines.is_empty());

    let rec = block.reconstruct().expect("reconstruct wedge");
    let verts = &rec
        .faces
        .iter()
        .find(|f| f.face_index == slope_idx)
        .expect("slope")
        .vertices;
    let (min_v, max_v) = verts
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
    for &(a, b) in &ovs[0].lines {
        assert!((plane.signed_distance(a) - 0.5).abs() < 1e-5);
        assert!((plane.signed_distance(b) - 0.5).abs() < 1e-5);
        for pt in [a - plane.normal * 0.5, b - plane.normal * 0.5] {
            assert!(pt.cmpge(min_v - DVec3::splat(1e-5)).all());
            assert!(pt.cmple(max_v + DVec3::splat(1e-5)).all());
        }
    }
}

#[test]
fn scene_overlays_respect_selection_hidden_tool_skip_and_budget() {
    let solid = box_block(
        "solid_a",
        DVec3::ZERO,
        DVec3::splat(128.0),
        "concrete/a",
        16,
    );
    let hidden = box_block(
        "hidden_b",
        DVec3::new(256.0, 0.0, 0.0),
        DVec3::new(384.0, 128.0, 128.0),
        "concrete/b",
        16,
    );
    let tool = box_block(
        "tool_sky",
        DVec3::new(512.0, 0.0, 0.0),
        DVec3::new(640.0, 128.0, 128.0),
        "TOOLS/TOOLSSKYBOX",
        16,
    );
    let c1 = box_block(
        "ent_child_1",
        DVec3::new(0.0, 256.0, 0.0),
        DVec3::new(128.0, 384.0, 128.0),
        "metal/d1",
        16,
    );
    let c2 = box_block(
        "ent_child_2",
        DVec3::new(0.0, 512.0, 0.0),
        DVec3::new(128.0, 640.0, 128.0),
        "metal/d2",
        16,
    );
    let map = Map {
        blocks: vec![solid, hidden, tool],
        entities: vec![Entity::brush("ent_1", "func_door", vec![c1, c2])],
        ..Map::default()
    };

    let empty = BTreeSet::new();
    let hidden_set = BTreeSet::from(["hidden_b".to_string()]);
    let scene_all = compute_scene_luxel_overlays(&map, &empty, &hidden_set, 500);
    assert_eq!(scene_all.len(), 6);
    assert!(scene_all.iter().all(|o| o.block_id == "solid_a"));

    let sel_ent = BTreeSet::from(["ent_1".to_string()]);
    let hidden_child = BTreeSet::from(["ent_child_2".to_string()]);
    let scene_ent = compute_scene_luxel_overlays(&map, &sel_ent, &hidden_child, 500);
    assert!(!scene_ent.is_empty() && scene_ent.iter().all(|o| o.block_id == "ent_child_1"));

    let sel_child = BTreeSet::from(["ent_child_2".to_string()]);
    let scene_child = compute_scene_luxel_overlays(&map, &sel_child, &empty, 500);
    assert!(!scene_child.is_empty() && scene_child.iter().all(|o| o.block_id == "ent_child_2"));

    let capped = compute_scene_luxel_overlays(&map, &empty, &empty, 25);
    let total_lines: usize = capped.iter().map(|o| o.lines.len()).sum();
    assert!(total_lines <= 25 && total_lines > 0);
}
