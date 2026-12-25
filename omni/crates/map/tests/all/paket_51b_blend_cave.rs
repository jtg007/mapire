//! Paket 5.1b tests: `PaintAlpha` (paint, erase, cross-tile smooth, 3D alpha stitching),
//! `MultiBiome` (slope-aware blending), `CaveCarve` (3D wall/ceiling/overhang sculpting + CoW +
//! foldback/offset guards), `build_cave_shell_blocks`, `seal_displacement_backsides`,
//! `is_cave_seal_block`, `has_backside_nodraw_seal`, and Power-4 `qhull` validation/downgrade.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, DisplacementGrid, SculptBrushKind, SculptStrokeSpec, apply_cave_carve_sample,
    apply_sculpt_sample, apply_sculpt_sample_ext, apply_sculpt_stroke, build_cave_shell_blocks,
    create_displacement_on_block, downgrade_power4_blocks_to_3, downgrade_power4_to_3,
    has_backside_nodraw_seal, is_block_on_structural_grid, is_cave_seal_block,
    seal_displacement_backsides, stitch_displacement_alphas, validate_csg_solid,
    validate_disp_qhull_safety,
};

fn tile(id: &str, x0: f64, y0: f64, size: f64, z_top: f64, power: u8) -> Block {
    let mut b = Block::from_aabb(
        id,
        DVec3::new(x0, y0, z_top - 32.0),
        DVec3::new(x0 + size, y0 + size, z_top),
        "NATURE/BLEND_GRASS_ROCK",
    )
    .unwrap();
    create_displacement_on_block(&mut b, &[], power).unwrap();
    b
}

fn disp_face_idx(b: &Block) -> usize {
    b.faces
        .iter()
        .position(|f| f.displacement.is_some())
        .unwrap()
}

fn eval_disp(b: &Block) -> (usize, Vec<DVec3>, Vec<DVec3>, Vec<f32>) {
    let fi = disp_face_idx(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = b.faces[fi].displacement.as_ref().unwrap();
    let (pos, base) = g.eval_world_positions(&rf.vertices, rf.normal_out).unwrap();
    (fi, pos, base, g.alphas.clone())
}

#[test]
fn sculpt_stroke_spec_backward_compat_and_new_fields() {
    let legacy = r#"{
        "brush": "Raise",
        "samples": [[0.0, 0.0, 0.0]],
        "radius_hu": 64.0,
        "strength_hu": 16.0,
        "falloff": 0.5,
        "target_z": null
    }"#;
    let decoded: SculptStrokeSpec = serde_json::from_str(legacy).unwrap();
    assert_eq!(decoded.brush, SculptBrushKind::Raise);
    assert!(decoded.brush_normal.is_none());
    assert!(decoded.target_alpha.is_none());
    assert!(decoded.biome_slope_deg.is_none());
    assert!(decoded.target_ids.is_empty());

    let modern = SculptStrokeSpec {
        brush: SculptBrushKind::CaveCarve,
        samples: vec![[128.0, 0.0, 96.0]],
        radius_hu: 96.0,
        strength_hu: 32.0,
        falloff: 0.6,
        target_z: None,
        target_ids: vec!["wall".to_owned()],
        brush_normal: Some([1.0, 0.0, 0.0]),
        target_alpha: Some(180.0),
        biome_slope_deg: Some(35.0),
    };
    let rt: SculptStrokeSpec =
        serde_json::from_str(&serde_json::to_string(&modern).unwrap()).unwrap();
    assert_eq!(rt, modern);
}

#[test]
fn paint_alpha_erase_smooth_and_3d_stitch_power2_power3() {
    let mut blocks = vec![
        tile("a", 0.0, 0.0, 256.0, 64.0, 2),
        tile("b", 256.0, 0.0, 256.0, 64.0, 3),
        tile("far", 2048.0, 2048.0, 256.0, 64.0, 3),
    ];
    let far_arc = Arc::clone(
        blocks[2].faces[disp_face_idx(&blocks[2])]
            .displacement
            .as_ref()
            .unwrap(),
    );

    // Paint toward 255 on tile a center-east edge (leaves far untouched via CoW).
    let paint = SculptStrokeSpec {
        brush: SculptBrushKind::PaintAlpha,
        samples: vec![[192.0, 128.0, 64.0]],
        radius_hu: 128.0,
        strength_hu: 64.0,
        falloff: 0.25,
        target_z: None,
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: None,
        biome_slope_deg: None,
    };
    let hit = apply_sculpt_stroke(&mut blocks, &paint);
    assert!(hit.iter().any(|(id, _)| id == "a"));
    assert!(Arc::ptr_eq(
        &far_arc,
        blocks[2].faces[disp_face_idx(&blocks[2])]
            .displacement
            .as_ref()
            .unwrap()
    ));

    // Set explicit hard seam on tile a east border (Power-2, varying 0..255) and stitch to tile b (Power-3).
    {
        let fi = disp_face_idx(&blocks[0]);
        let (_, _, base, _) = eval_disp(&blocks[0]);
        let g = Arc::make_mut(blocks[0].faces[fi].displacement.as_mut().unwrap());
        for (i, bp) in base.iter().enumerate() {
            if (bp.x - 256.0).abs() < 0.1 {
                g.alphas[i] = bp.y as f32;
            }
        }
        let fi_b = disp_face_idx(&blocks[1]);
        let g_b = Arc::make_mut(blocks[1].faces[fi_b].displacement.as_mut().unwrap());
        g_b.alphas.fill(0.0);
    }
    let stitched = stitch_displacement_alphas(&mut blocks, &["a".to_owned()]);
    assert!(stitched > 0);
    let (_, _, base_a, alpha_a) = eval_disp(&blocks[0]);
    let (_, _, base_b, alpha_b) = eval_disp(&blocks[1]);
    for (i, &bp) in base_b.iter().enumerate() {
        if (bp.x - 256.0).abs() < 0.1 {
            // Every border vertex on Power-3 tile b (including T-junction midpoints!) matches linear seam y.
            let matching_a = base_a
                .iter()
                .zip(&alpha_a)
                .find(|&(&ap, _)| ap.distance(bp) < 0.25);
            if let Some((_, &aa)) = matching_a {
                assert!((alpha_b[i] - aa).abs() < 1e-2, "seam mismatch at {bp:?}");
            } else {
                // Midpoint between two Power-2 vertices: compare against linear blend of endpoints.
                let mut lo: Option<(f64, f32)> = None;
                let mut hi: Option<(f64, f32)> = None;
                for (&ap, &aa) in base_a.iter().zip(&alpha_a) {
                    if (ap.x - 256.0).abs() < 0.1 {
                        if ap.y < bp.y && lo.is_none_or(|(y, _)| ap.y > y) {
                            lo = Some((ap.y, aa));
                        }
                        if ap.y > bp.y && hi.is_none_or(|(y, _)| ap.y < y) {
                            hi = Some((ap.y, aa));
                        }
                    }
                }
                let ((y0, a0), (y1, a1)) = (lo.unwrap(), hi.unwrap());
                let expected = a0 + (a1 - a0) * ((bp.y - y0) / (y1 - y0)) as f32;
                assert!(
                    (alpha_b[i] - expected).abs() < 0.5,
                    "T-junction alpha mismatch at {bp:?}: {} vs {expected}",
                    alpha_b[i]
                );
            }
        }
    }

    // Smooth via sentinel -1.0 pulls peak down, erase via Some(0.0) pulls back to 0.
    let before = eval_disp(&blocks[0]).3;
    let max_before = before.iter().copied().fold(0.0_f32, f32::max);
    let smooth_spec = SculptStrokeSpec {
        brush: SculptBrushKind::PaintAlpha,
        samples: vec![[256.0, 256.0, 64.0]],
        radius_hu: 256.0,
        strength_hu: 64.0,
        falloff: 0.0,
        target_z: None,
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: Some(-1.0),
        biome_slope_deg: None,
    };
    apply_sculpt_stroke(&mut blocks, &smooth_spec);
    let max_after_smooth = eval_disp(&blocks[0]).3.into_iter().fold(0.0_f32, f32::max);
    assert!(
        max_after_smooth < max_before,
        "{max_after_smooth} should be < {max_before}"
    );

    apply_sculpt_sample_ext(
        &mut blocks,
        SculptBrushKind::PaintAlpha,
        DVec3::new(128.0, 128.0, 64.0),
        None,
        DVec3::new(128.0, 128.0, 64.0),
        512.0,
        64.0,
        0.0,
        None,
        &[],
        None,
        Some(0.0),
        None,
    );
    let max_after_erase = eval_disp(&blocks[0]).3.into_iter().fold(0.0_f32, f32::max);
    assert!(
        max_after_erase < 1e-3,
        "expected erased alpha ~0, got {max_after_erase}"
    );
}

#[test]
fn multi_biome_assigns_flat_zero_and_steep_255() {
    let mut flat = tile("flat", 0.0, 0.0, 256.0, 64.0, 3);
    // Start flat at 128 to prove MultiBiome blends flats toward 0.0 (Layer 1).
    let fi_flat = disp_face_idx(&flat);
    Arc::make_mut(flat.faces[fi_flat].displacement.as_mut().unwrap())
        .alphas
        .fill(128.0);

    let mut steep = Block::from_aabb(
        "wall",
        DVec3::new(512.0, 0.0, 0.0),
        DVec3::new(544.0, 256.0, 256.0),
        "NATURE/BLEND_GRASS_ROCK",
    )
    .unwrap();
    let wx = steep
        .faces
        .iter()
        .position(|f| f.plane.normal.x > 0.5)
        .unwrap();
    create_displacement_on_block(&mut steep, &[wx], 3).unwrap();

    let mut blocks = vec![flat, steep];
    // Default apply_sculpt_sample dispatches MultiBiome cleanly on both flat and wall.
    apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::MultiBiome,
        DVec3::new(128.0, 128.0, 64.0),
        None,
        DVec3::new(128.0, 128.0, 64.0),
        256.0,
        64.0,
        0.0,
        None,
        &[],
    );
    apply_sculpt_sample_ext(
        &mut blocks,
        SculptBrushKind::MultiBiome,
        DVec3::new(544.0, 128.0, 128.0),
        None,
        DVec3::new(544.0, 128.0, 128.0),
        256.0,
        64.0,
        0.0,
        None,
        &[],
        None,
        None,
        Some(32.0),
    );
    let (_, _, _, flat_alphas) = eval_disp(&blocks[0]);
    let (_, _, _, wall_alphas) = eval_disp(&blocks[1]);
    assert!(
        flat_alphas.iter().all(|&a| a < 1e-2),
        "flat should blend to 0"
    );
    assert!(
        wall_alphas.iter().all(|&a| a > 254.9),
        "vertical wall should blend to 255"
    );
}

#[test]
fn cave_carve_sculpts_walls_ceilings_overhangs_and_clamps_safely() {
    let mut blocks = build_cave_shell_blocks(
        DVec3::new(0.0, 0.0, 160.0),
        [512.0, 512.0, 320.0],
        32.0,
        "NATURE/ROCKWALL001A",
        true,
    )
    .unwrap();
    let floor_idx = blocks
        .iter()
        .position(|b| b.id == "cave_disp_floor")
        .unwrap();
    let floor_arc = Arc::clone(
        blocks[floor_idx].faces[disp_face_idx(&blocks[floor_idx])]
            .displacement
            .as_ref()
            .unwrap(),
    );
    let west_idx = blocks
        .iter()
        .position(|b| b.id == "cave_disp_west")
        .unwrap();
    let ceil_idx = blocks
        .iter()
        .position(|b| b.id == "cave_disp_ceiling")
        .unwrap();
    let min_x_before = eval_disp(&blocks[west_idx])
        .1
        .iter()
        .map(|p| p.x)
        .fold(f64::INFINITY, f64::min);
    let max_z_before = eval_disp(&blocks[ceil_idx])
        .1
        .iter()
        .map(|p| p.z)
        .fold(f64::NEG_INFINITY, f64::max);

    // Carve horizontally inward (-X) into west wall (+X face normal).
    apply_cave_carve_sample(
        &mut blocks,
        DVec3::new(-256.0, 0.0, 160.0),
        None,
        140.0,
        64.0,
        0.7,
        None,
        &["cave_disp_west".to_owned()],
    );
    let min_x_after = eval_disp(&blocks[west_idx])
        .1
        .iter()
        .map(|p| p.x)
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_x_after < min_x_before - 32.0,
        "expected inward alcove on west wall: {min_x_before} -> {min_x_after}"
    );

    // Push outward overhang (+X) on west wall by passing negated brush_normal (-X).
    let max_x_before = eval_disp(&blocks[west_idx])
        .1
        .iter()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max);
    apply_cave_carve_sample(
        &mut blocks,
        DVec3::new(-256.0, 128.0, 220.0),
        None,
        96.0,
        48.0,
        0.6,
        Some(-DVec3::X),
        &["cave_disp_west".to_owned()],
    );
    let max_x_after = eval_disp(&blocks[west_idx])
        .1
        .iter()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_x_after > max_x_before + 16.0,
        "expected outward overhang on west wall"
    );

    // Carve upward (+Z) into ceiling (-Z face normal).
    apply_cave_carve_sample(
        &mut blocks,
        DVec3::new(0.0, 0.0, 320.0),
        None,
        140.0,
        64.0,
        0.7,
        Some(-DVec3::Z),
        &["cave_disp_ceiling".to_owned()],
    );
    let max_z_after = eval_disp(&blocks[ceil_idx])
        .1
        .iter()
        .map(|p| p.z)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_z_after > max_z_before + 32.0,
        "expected recessed dome in ceiling"
    );

    // Floor stayed untouched (CoW Arc preserved).
    assert!(Arc::ptr_eq(
        &floor_arc,
        blocks[floor_idx].faces[disp_face_idx(&blocks[floor_idx])]
            .displacement
            .as_ref()
            .unwrap()
    ));

    // Extreme carve clamps offset <= 1024 HU and avoids qhull foldback.
    apply_cave_carve_sample(
        &mut blocks,
        DVec3::new(-256.0, 0.0, 160.0),
        None,
        200.0,
        4000.0,
        0.5,
        Some(DVec3::X),
        &["cave_disp_west".to_owned()],
    );
    let (_, pos, base, _) = eval_disp(&blocks[west_idx]);
    let max_off = pos
        .iter()
        .zip(&base)
        .map(|(&p, &b)| p.distance(b))
        .fold(0.0_f64, f64::max);
    assert!(
        max_off <= 1024.0 + 1e-6,
        "offset exceeded safety clamp: {max_off}"
    );
    assert!(validate_disp_qhull_safety(&blocks).is_empty());
}

#[test]
fn cave_shell_and_backside_sealer_stay_watertight_and_grid_snapped() {
    let mut blocks = build_cave_shell_blocks(
        DVec3::new(0.0, 0.0, 160.0),
        [512.0, 512.0, 320.0],
        32.0,
        "NATURE/ROCKWALL001A",
        true,
    )
    .unwrap();
    let disp_count = blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        .count();
    let seal_count = blocks.iter().filter(|b| is_cave_seal_block(b)).count();
    assert_eq!((disp_count, seal_count), (5, 5));
    for b in &blocks {
        assert!(validate_csg_solid(b).is_ok());
        assert!(is_block_on_structural_grid(b, 16));
    }
    for d in blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    {
        assert!(has_backside_nodraw_seal(&blocks, d), "unsealed {}", d.id);
    }

    // Carve west wall past original 32-HU seal -> checker detects broken seal, re-seal repairs it!
    apply_cave_carve_sample(
        &mut blocks,
        DVec3::new(-256.0, 0.0, 160.0),
        None,
        140.0,
        120.0,
        0.5,
        Some(DVec3::X),
        &["cave_disp_west".to_owned()],
    );
    let west = blocks
        .iter()
        .find(|b| b.id == "cave_disp_west")
        .unwrap()
        .clone();
    assert!(!has_backside_nodraw_seal(&blocks, &west));
    blocks.retain(|b| !b.id.starts_with("cave_seal_cave_disp_west"));
    let new_seals =
        seal_displacement_backsides(&blocks, &["cave_disp_west".to_owned()], 32.0, 16.0);
    assert!(!new_seals.is_empty());
    for s in &new_seals {
        assert!(is_cave_seal_block(s));
        assert!(is_block_on_structural_grid(s, 16));
        assert!(validate_csg_solid(s).is_ok());
    }
    blocks.extend(new_seals);
    assert!(has_backside_nodraw_seal(&blocks, &west));

    // Lateral overhang protrusion triggers side skirt seal slab.
    let mut floor = tile("bulge", 0.0, 0.0, 256.0, 64.0, 2);
    let (fi, _, base_f, _) = eval_disp(&floor);
    let min_x_vi = base_f
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.x.total_cmp(&b.x))
        .unwrap()
        .0;
    Arc::make_mut(floor.faces[fi].displacement.as_mut().unwrap()).offsets[min_x_vi] =
        [-64.0, 0.0, -48.0];
    let skirts = seal_displacement_backsides(&[floor.clone()], &["bulge".to_owned()], 32.0, 0.0);
    assert!(skirts.iter().any(|s| s.id.contains("_skirt_")));
    assert!(has_backside_nodraw_seal(&skirts, &floor));

    // Re-sealing a closed 6-wall cave after deep outward carve overlaps every corner >= 32 HU.
    let mut closed = build_cave_shell_blocks(
        DVec3::new(0.0, 0.0, 160.0),
        [512.0, 512.0, 320.0],
        32.0,
        "NATURE/ROCKWALL001A",
        false,
    )
    .unwrap();
    apply_cave_carve_sample(
        &mut closed,
        DVec3::new(-256.0, 0.0, 160.0),
        None,
        140.0,
        120.0,
        0.5,
        Some(DVec3::X),
        &["cave_disp_west".to_owned()],
    );
    closed.retain(|b| !is_cave_seal_block(b));
    let resealed = seal_displacement_backsides(&closed, &[], 32.0, 16.0);
    let bnd = |id: &str| {
        resealed
            .iter()
            .find(|s| s.id == id)
            .unwrap()
            .reconstruct()
            .unwrap()
            .bounds
    };
    for (a, b) in [
        ("cave_seal_cave_disp_west", "cave_seal_cave_disp_floor"),
        ("cave_seal_cave_disp_west", "cave_seal_cave_disp_ceiling"),
        ("cave_seal_cave_disp_west", "cave_seal_cave_disp_north"),
        ("cave_seal_cave_disp_west", "cave_seal_cave_disp_south"),
        ("cave_seal_cave_disp_east", "cave_seal_cave_disp_floor"),
    ] {
        let (ba, bb) = (bnd(a), bnd(b));
        let ov = ba.max.min(bb.max) - ba.min.max(bb.min);
        assert!(
            ov.x >= 32.0 && ov.y >= 32.0 && ov.z >= 32.0,
            "corner gap {a}/{b}: {ov:?}"
        );
    }
    closed.extend(resealed);
    for d in closed
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    {
        assert!(has_backside_nodraw_seal(&closed, d), "unsealed {}", d.id);
    }
}

#[test]
fn qhull_validator_detects_power4_spike_foldback_and_downgrades_exactly() {
    let mut p4 = tile("p4", 0.0, 0.0, 256.0, 64.0, 4);
    let fi = disp_face_idx(&p4);
    {
        let g = Arc::make_mut(p4.faces[fi].displacement.as_mut().unwrap());
        for r in 0..17 {
            for c in 0..17 {
                let i = g.idx(r, c);
                g.distances[i] = (r * 3 + c * 5) as f64;
                g.offsets[i] = [r as f64 * 0.25, -(c as f64) * 0.25, 2.0];
                g.alphas[i] = ((r * 15 + c) % 256) as f32;
            }
        }
        g.triangle_tags = (0..512).map(|k| (k % 11) as u16).collect();
    }
    let issues = validate_disp_qhull_safety(std::slice::from_ref(&p4));
    assert_eq!(issues.len(), 1);
    assert!(issues[0].is_power4);

    // Direct downgrade preserves exact even-sample corners, heights, offsets, and alphas.
    let rec = p4.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let old = p4.faces[fi].displacement.as_ref().unwrap().clone();
    let downgraded = downgrade_power4_to_3(&old, &rf.vertices, rf.normal_out).unwrap();
    assert_eq!((downgraded.power, downgraded.side()), (3, 9));
    for r in 0..9 {
        for c in 0..9 {
            let (s4, d3) = ((r * 2) * 17 + c * 2, r * 9 + c);
            assert_eq!(downgraded.distances[d3], old.distances[s4]);
            assert_eq!(downgraded.offsets[d3], old.offsets[s4]);
            assert_eq!(downgraded.alphas[d3], old.alphas[s4]);
        }
    }
    assert_eq!(downgraded.triangle_tags.len(), 128);

    let mut blocks = vec![p4];
    let converted = downgrade_power4_blocks_to_3(&mut blocks, &[]);
    assert_eq!(converted, vec![("p4".to_owned(), fi)]);
    assert!(validate_disp_qhull_safety(&blocks).is_empty());

    // Extreme spike and foldback detection on Power-3.
    let mut bad = tile("spike", 0.0, 0.0, 256.0, 64.0, 2);
    let bfi = disp_face_idx(&bad);
    Arc::make_mut(bad.faces[bfi].displacement.as_mut().unwrap()).distances[12] = 3000.0;
    let spike_issues = validate_disp_qhull_safety(&[bad]);
    assert_eq!(spike_issues.len(), 1);
    assert!(!spike_issues[0].is_power4 && spike_issues[0].max_spike_hu > 2048.0);

    // Adjacent-triangle foldback (> 165 deg) detection on Power-2.
    let mut fold = tile("fold", 0.0, 0.0, 256.0, 64.0, 2);
    let ffi = disp_face_idx(&fold);
    Arc::make_mut(fold.faces[ffi].displacement.as_mut().unwrap()).offsets[6] = [-96.0, -96.0, 4.0];
    let fold_issues = validate_disp_qhull_safety(&[fold]);
    assert_eq!(fold_issues.len(), 1);
    assert!(fold_issues[0].inverted_tris > 0);
    assert!(DisplacementGrid::flat(4, [0.0; 3]).is_ok());
}
