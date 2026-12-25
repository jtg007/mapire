//! Pieces of a drawn road join without gaps where the ground would show.

use glam::{DVec2, DVec3};
use omni_map::{
    Block, Entity, OverlayFrame, RoadBenchSpec, SculptBrushKind, SculptStrokeSpec,
    apply_sculpt_stroke, create_displacement_on_block, grade_road_bench_on_displacements,
};

/// 8 x 4 tiles of 512 HU with a wide hill in the middle.
fn hilly_ground() -> Vec<Block> {
    let mut blocks: Vec<Block> = (0..32)
        .map(|i| {
            let min = DVec3::new(f64::from(i % 8) * 512.0, f64::from(i / 8) * 512.0, -16.0);
            let max = min + DVec3::new(512.0, 512.0, 16.0);
            let mut block =
                Block::from_aabb(format!("t{i}"), min, max, "nature/blendgrassgravel001a").unwrap();
            let top = block.faces.iter().position(|f| f.plane.normal.z > 0.9);
            create_displacement_on_block(&mut block, &[top.unwrap()], 3).unwrap();
            block
        })
        .collect();
    let hill = SculptStrokeSpec {
        brush: SculptBrushKind::Raise,
        samples: vec![[2048.0, 1024.0, 0.0]],
        radius_hu: 1400.0,
        strength_hu: 420.0,
        falloff: 1.0,
        target_z: None,
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: None,
        biome_slope_deg: None,
    };
    assert!(!apply_sculpt_stroke(&mut blocks, &hill).is_empty());
    blocks
}

/// Largest distance on the map between the end of one piece and the start of the next one.
fn check_joints(pieces: &[Entity], label: &str) {
    assert!(pieces.len() >= 8, "{label}: {}", pieces.len());
    let quads: Vec<[DVec2; 4]> = pieces
        .iter()
        .map(|e| {
            let frame = OverlayFrame::from_entity(e).expect("frame");
            frame.world_corners().map(|c| c.truncate())
        })
        .collect();
    for (i, pair) in quads.windows(2).enumerate() {
        let ([_, left, right, _], [next_left, _, _, next_right]) = (pair[0], pair[1]);
        let along = (left - next_left).normalize();
        for (end, start) in [(left, next_left), (right, next_right)] {
            let shared = (end - start).dot(along);
            assert!(
                (1.0..8.0).contains(&shared) && end.distance(start) < 8.0,
                "{label}: piece {i} ends at {end}, the next one starts at {start}"
            );
        }
    }
}

#[test]
fn road_pieces_join_on_slopes_and_in_bends() {
    for (label, control_points) in [
        ("straight", vec![[300.0, 700.0], [3777.0, 700.0]]),
        (
            "bend",
            vec![
                [300.0, 500.0],
                [1500.0, 700.0],
                [2600.0, 1500.0],
                [3800.0, 1500.0],
            ],
        ),
    ] {
        let mut blocks = hilly_ground();
        let spec = RoadBenchSpec {
            control_points,
            ..RoadBenchSpec::default()
        };
        let (_, pieces) = grade_road_bench_on_displacements(&mut blocks, &spec).expect("road");
        check_joints(&pieces, label);
    }
}

#[test]
fn road_pieces_join_on_a_flat_floor() {
    let mut floor = Block::from_aabb(
        "starter_floor".to_owned(),
        DVec3::new(-4096.0, -4096.0, -64.0),
        DVec3::new(4096.0, 4096.0, 0.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .unwrap();
    floor.name = Some("starter_floor".to_owned());
    let spec = RoadBenchSpec {
        control_points: vec![[-2500.0, -900.0], [2500.0, -900.0]],
        ..RoadBenchSpec::default()
    };
    let (_, pieces) = grade_road_bench_on_displacements(&mut [floor], &spec).expect("road");
    check_joints(&pieces, "floor");
}
