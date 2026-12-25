//! Even valley sides: hills are cut back, everything else stays as it is. The paint follows.

use std::sync::Arc;

use glam::{DVec2, DVec3};
use omni_map::{
    Block, DisplacementGrid, SculptBrushKind, SculptStrokeSpec, ValleyBank, apply_sculpt_stroke,
    create_displacement_on_block, sample_displacement_height_at, valley_bank_strokes,
};

const BANK: ValleyBank = ValleyBank {
    half_width_hu: 200.0,
    foot_z: 100.0,
    slope_deg: 45.0,
};

/// 6 x 4 tiles of ground, 600 high in the east and 40 in the west.
fn ground() -> Vec<Block> {
    let mut blocks = Vec::new();
    for ix in -3..3 {
        for iy in -2..2 {
            let lo = DVec3::new(f64::from(ix) * 512.0, f64::from(iy) * 512.0, -16.0);
            let hi = lo + DVec3::new(512.0, 512.0, 16.0);
            let id = format!("g{}_{}", ix + 3, iy + 2);
            let mut block = Block::from_aabb(id, lo, hi, "NATURE/BLENDGRASSDIRT").unwrap();
            let top = block
                .reconstruct()
                .unwrap()
                .faces
                .iter()
                .find(|f| f.normal_out.z > 0.9)
                .unwrap()
                .face_index;
            create_displacement_on_block(&mut block, &[top], 3).unwrap();
            let rec = block.reconstruct().unwrap();
            let face = rec.faces.iter().find(|f| f.face_index == top).unwrap();
            let mut grid: DisplacementGrid =
                (**block.faces[top].displacement.as_ref().unwrap()).clone();
            let (pos, base) = grid
                .eval_world_positions(&face.vertices, face.normal_out)
                .unwrap();
            for (i, p) in pos.iter().enumerate() {
                let z = if p.x > 0.0 { 600.0 } else { 40.0 };
                let to = DVec3::new(p.x, p.y, z);
                grid.set_vertex_world_pos(i / 9, i % 9, base[i], face.normal_out, to);
            }
            block.faces[top].displacement = Some(Arc::new(grid));
            blocks.push(block);
        }
    }
    blocks
}

fn height(blocks: &[Block], x: f64, y: f64) -> f64 {
    sample_displacement_height_at(blocks, x, y, None).unwrap()
}

#[test]
fn hills_become_a_straight_slope_and_low_ground_is_not_raised() {
    let before = ground();
    let line = [DVec2::new(0.0, -900.0), DVec2::new(0.0, 900.0)];
    let strokes = valley_bank_strokes(&before, &line, BANK, &[]);
    assert_eq!(strokes.len(), 1);
    let mut after = before.clone();
    assert!(!apply_sculpt_stroke(&mut after, &strokes[0]).is_empty());
    for x in [256.0, 320.0, 448.0, 576.0, 640.0] {
        let z = height(&after, x, 0.0);
        assert!((z - (x - 100.0)).abs() < 1.0, "x {x}: {z}");
    }
    assert!((height(&after, 128.0, 0.0) - 100.0).abs() < 1.0);
    for x in [-1400.0, -640.0, -64.0, 768.0, 1400.0] {
        let (old, new) = (height(&before, x, 0.0), height(&after, x, 0.0));
        assert!((old - new).abs() < 1.0, "x {x}: {old} -> {new}");
    }
}

#[test]
fn flat_ground_needs_no_slope_and_kept_areas_stay() {
    let before = ground();
    let west = [DVec2::new(-1400.0, -900.0), DVec2::new(-1400.0, 900.0)];
    let flat = ValleyBank {
        slope_deg: 60.0,
        ..BANK
    };
    assert!(valley_bank_strokes(&before[..4], &west, flat, &[]).is_empty());

    let line: Vec<DVec2> = (-7..=7)
        .map(|i| DVec2::new(0.0, f64::from(i) * 128.0))
        .collect();
    let keep = [(DVec2::new(300.0, -64.0), DVec2::new(500.0, 64.0))];
    let strokes = valley_bank_strokes(&before, &line, BANK, &keep);
    assert_eq!(strokes.len(), 2, "one part on each side of the kept area");
    let mut after = before.clone();
    for stroke in &strokes {
        apply_sculpt_stroke(&mut after, stroke);
    }
    for (x, y) in [(320.0, 0.0), (448.0, 64.0), (320.0, -64.0)] {
        assert!((height(&after, x, y) - 600.0).abs() < 1.0, "{x} {y}");
    }
    assert!(height(&after, 320.0, 896.0) < 230.0);
}

/// Paint at the point of the terrain closest to `x`, `y`, for every tile that has it.
fn paint(blocks: &[Block], x: f64, y: f64) -> Vec<(String, f32)> {
    let at = DVec2::new(x, y);
    let mut found = Vec::new();
    for block in blocks {
        let rec = block.reconstruct().unwrap();
        for face in &rec.faces {
            let src = &block.faces[face.face_index];
            let Some(grid) = &src.displacement else {
                continue;
            };
            let (pos, _) = grid
                .eval_world_positions(&face.vertices, face.normal_out)
                .unwrap();
            let near = pos.iter().position(|p| p.truncate().distance(at) < 1.0);
            found.extend(near.map(|i| (src.material.clone(), grid.alphas[i])));
        }
    }
    assert!(!found.is_empty(), "no point at {at}");
    found
}

#[test]
fn a_cut_valley_gets_rock_on_its_sides_and_ground_on_flat_parts() {
    // Tracks in the west and north, rock in the south-east, and wrong paint everywhere.
    let mut blocks = ground();
    for (i, block) in blocks.iter_mut().enumerate() {
        let rock = i / 4 >= 3 && i % 4 < 2;
        for face in &mut block.faces {
            face.material = if rock {
                "omni/terrain/mesa_rock_v1".to_owned()
            } else {
                "omni/terrain/mesa_path_v1".to_owned()
            };
            if let Some(grid) = &mut face.displacement {
                Arc::make_mut(grid).alphas.fill(200.0);
            }
        }
    }
    let line = [DVec2::new(0.0, -900.0), DVec2::new(0.0, 900.0)];
    for stroke in valley_bank_strokes(&blocks, &line, BANK, &[]) {
        apply_sculpt_stroke(&mut blocks, &stroke);
    }
    let cover = SculptStrokeSpec {
        brush: SculptBrushKind::GroundCover,
        samples: line.iter().map(|p| [p.x, p.y, 0.0]).collect(),
        radius_hu: 900.0,
        strength_hu: 64.0,
        falloff: 0.1,
        target_z: Some(20.0),
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: None,
        biome_slope_deg: None,
    };
    assert!(!apply_sculpt_stroke(&mut blocks, &cover).is_empty());

    let rock = |x, y| paint(&blocks, x, y);
    for y in [-448.0, 448.0] {
        assert_eq!(
            rock(448.0, y),
            [("omni/terrain/mesa_rock_v1".to_owned(), 255.0)],
            "the slope shows rock at {y}"
        );
        assert!(rock(128.0, y)[0].1 < 1.0, "flat ground shows no rock");
    }
    // A tile without a slope keeps its track.
    let track = ("omni/terrain/mesa_path_v1".to_owned(), 200.0);
    assert_eq!(rock(-832.0, 448.0), [track]);
    // Tiles with different materials show the ground that both have where they meet.
    for y in [-448.0, 64.0, 448.0] {
        let seam = rock(0.0, y);
        assert_eq!(seam.len(), 2);
        assert_ne!(seam[0].0, seam[1].0);
        assert!(seam.iter().all(|(_, a)| *a == 0.0), "{seam:?}");
    }
}
