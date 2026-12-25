//! Paket 5.1a tests: typed `DisplacementGrid`, VMF round-trips, legacy JSON migration,
//! transforms, 6 sculpt brushes, seam stitching, subdivision, and `Arc` Copy-on-Write.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use omni_map::{
    Block, DisplacementGrid, Face, Map, Plane, SculptBrushKind, SculptStrokeSpec,
    apply_sculpt_sample, apply_sculpt_stroke, create_displacement_on_block, face_luxel_dimensions,
    format_dispinfo_vmf, geometry_compile_hash, parse_dispinfo_vmf, sample_displacement_height_at,
    stitch_displacement_seams, subdivide_displacements,
};

fn tile(id: &str, x0: f64, y0: f64, size: f64, z_top: f64) -> Block {
    Block::from_aabb(
        id,
        DVec3::new(x0, y0, z_top - 32.0),
        DVec3::new(x0 + size, y0 + size, z_top),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .unwrap()
}

fn top_idx(b: &Block) -> usize {
    b.faces
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.plane.normal.z.total_cmp(&b.plane.normal.z))
        .unwrap()
        .0
}

fn eval_top(b: &Block) -> (Vec<DVec3>, Vec<DVec3>) {
    let idx = top_idx(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == idx).unwrap();
    b.faces[idx]
        .displacement
        .as_ref()
        .unwrap()
        .eval_world_positions(&rf.vertices, rf.normal_out)
        .unwrap()
}

fn near(a: DVec3, b: DVec3, tol: f64) {
    assert!(a.distance(b) <= tol, "{a:?} vs {b:?} (d={})", a.distance(b));
}

#[test]
fn vmf_roundtrip_power2_and_power3_with_all_subblocks() {
    for power in [2u8, 3u8] {
        let mut g = DisplacementGrid::flat(power, [128.0, -256.0, 64.0]).unwrap();
        let (s, cells) = (g.side(), g.side() - 1);
        g.elevation = 12.5;
        g.subdiv = true;
        g.flags = 5;
        for r in 0..s {
            for c in 0..s {
                let i = g.idx(r, c);
                g.normals[i] = DVec3::new(r as f64 * 0.05, -(c as f64) * 0.03, 1.0)
                    .normalize()
                    .to_array();
                g.distances[i] = i as f64 * 1.25;
                g.offsets[i] = [r as f64 * 0.5, -(c as f64) * 0.25, 0.75];
                g.offset_normals[i] = DVec3::new(0.1, 0.2, 0.97).normalize().to_array();
                g.alphas[i] = ((i * 17) % 256) as f32;
            }
        }
        g.triangle_tags = (0..(2 * cells * cells)).map(|k| (k % 15) as u16).collect();
        g.allowed_verts = Some([1, -1, 2, -1, 3, -1, 4, -1, 5, -1]);
        g.extra_vmf_blocks
            .push("custom_meta\n{\n\t\"tag\" \"keep_me\"\n}".to_owned());

        let p = parse_dispinfo_vmf(&format_dispinfo_vmf(&g)).unwrap();
        assert_eq!((p.power, p.subdiv, p.flags), (g.power, g.subdiv, g.flags));
        assert_eq!(
            (p.triangle_tags.as_slice(), p.allowed_verts),
            (g.triangle_tags.as_slice(), g.allowed_verts)
        );
        assert!(p.extra_vmf_blocks.len() == 1 && p.extra_vmf_blocks[0].contains("keep_me"));
        assert!((p.elevation - g.elevation).abs() < 1e-5);
        near(
            DVec3::from_array(p.start_pos),
            DVec3::from_array(g.start_pos),
            1e-5,
        );
        for i in 0..g.vertex_count() {
            near(
                DVec3::from_array(p.normals[i]),
                DVec3::from_array(g.normals[i]),
                1e-5,
            );
            near(
                DVec3::from_array(p.offsets[i]),
                DVec3::from_array(g.offsets[i]),
                1e-5,
            );
            near(
                DVec3::from_array(p.offset_normals[i]),
                DVec3::from_array(g.offset_normals[i]),
                1e-5,
            );
            assert!((p.distances[i] - g.distances[i]).abs() < 1e-5);
            assert!((p.alphas[i] - g.alphas[i]).abs() < 1e-4);
        }
    }

    let partial = parse_dispinfo_vmf("dispinfo { power \"2\" }").unwrap();
    assert_eq!((partial.power, partial.vertex_count()), (2, 25));
    let inner = parse_dispinfo_vmf("\"power\" \"3\"\n\"elevation\" \"4\"\n").unwrap();
    assert!((inner.elevation - 4.0).abs() < 1e-9 && inner.power == 3);

    let heights: Vec<f64> = (0..25).map(|i| 64.0 + i as f64 - 12.0).collect();
    let alphas: Vec<f32> = (0..25).map(|i| i as f32 * 10.0).collect();
    let hg =
        DisplacementGrid::from_height_grid(2, [0.0, 0.0, 64.0], 64.0, &heights, &alphas).unwrap();
    assert_eq!(hg.normals[0], [0.0, 0.0, -1.0]);
    assert_eq!(hg.normals[24], [0.0, 0.0, 1.0]);
    assert!((hg.distances[0] - 12.0).abs() < 1e-9 && (hg.distances[24] - 12.0).abs() < 1e-9);
    assert!(DisplacementGrid::flat(1, [0.0; 3]).is_err());
    assert!(DisplacementGrid::flat(5, [0.0; 3]).is_err());
}

#[test]
fn legacy_dispinfo_raw_json_migrates_to_typed_displacement() {
    let base = Face::new(
        Plane::from_normal_distance(DVec3::Z, 64.0).unwrap(),
        "GRASS",
    );
    let mut val = serde_json::to_value(&base).unwrap();
    val.as_object_mut().unwrap().insert(
        "dispinfo_raw".to_owned(),
        "dispinfo\n{\n\t\"power\" \"2\"\n\t\"startposition\" \"[0 0 64]\"\n\t\"elevation\" \"8\"\n}"
            .into(),
    );
    let decoded: Face = serde_json::from_value(val).unwrap();
    let g = decoded.displacement.as_ref().unwrap();
    assert_eq!((g.power, g.start_pos), (2, [0.0, 0.0, 64.0]));
    assert!((g.elevation - 8.0).abs() < 1e-9);
    let json = serde_json::to_string(&decoded).unwrap();
    assert!(json.contains("\"displacement\"") && !json.contains("dispinfo_raw"));
}

#[test]
fn translate_rotate_flip_preserve_displaced_vertices_exactly() {
    let mut blk = tile("d", 0.0, 0.0, 256.0, 64.0);
    create_displacement_on_block(&mut blk, &[], 2).unwrap();
    let ti = top_idx(&blk);
    let g = Arc::make_mut(blk.faces[ti].displacement.as_mut().unwrap());
    g.triangle_tags = (1..=32).collect();
    for r in 0..5 {
        for c in 0..5 {
            let i = g.idx(r, c);
            g.distances[i] = (r * 7 + c * 13) as f64;
            g.offsets[i] = [r as f64 * 0.5, c as f64 * 0.25, 1.0];
        }
    }
    let (orig, _) = eval_top(&blk);
    let delta = DVec3::new(128.0, -64.0, 32.0);
    blk.translate(delta);
    let (tr, _) = eval_top(&blk);
    tr.iter()
        .zip(&orig)
        .for_each(|(&a, &b)| near(a, b + delta, 1e-6));

    let pivot = DVec3::new(256.0, 64.0, 96.0);
    let q = DQuat::from_axis_angle(DVec3::Z, 90.0_f64.to_radians());
    blk.rotate_around(pivot, DVec3::Z, 90.0).unwrap();
    let (rot, _) = eval_top(&blk);
    rot.iter()
        .zip(&tr)
        .for_each(|(&a, &b)| near(a, pivot + q * (b - pivot), 1e-5));

    let tags_before = blk.faces[ti]
        .displacement
        .as_ref()
        .unwrap()
        .triangle_tags
        .clone();
    blk.flip_around(pivot, DVec3::X).unwrap();
    let (flipped, _) = eval_top(&blk);
    for &p in &rot {
        let d = p - pivot;
        let target = pivot + d - DVec3::X * (2.0 * d.x);
        assert!(
            flipped
                .iter()
                .map(|&f| f.distance(target))
                .fold(f64::INFINITY, f64::min)
                < 1e-5
        );
    }
    let tags_after = &blk.faces[ti].displacement.as_ref().unwrap().triangle_tags;
    assert_eq!(
        (tags_after[0], tags_after[1]),
        (tags_before[1], tags_before[0])
    );
}

#[test]
fn all_six_sculpt_brushes_and_height_sampling() {
    let mut blocks = vec![tile("t0", 0.0, 0.0, 256.0, 64.0)];
    assert_eq!(
        create_displacement_on_block(&mut blocks[0], &[], 3).unwrap(),
        1
    );
    let ti = top_idx(&blocks[0]);
    for (i, fc) in blocks[0].faces.iter().enumerate() {
        if i != ti {
            assert_eq!(fc.material, "TOOLS/TOOLSNODRAW");
        }
    }
    let rf = blocks[0]
        .reconstruct()
        .unwrap()
        .faces
        .into_iter()
        .find(|f| f.face_index == ti)
        .unwrap();
    let (ul, vl) = face_luxel_dimensions(&blocks[0].faces[ti], &rf.vertices);
    assert!(ul <= 126.0 && vl <= 126.0);

    // Sharp center peak (`radius = 48, falloff = 1.0`) so `Smooth` genuinely pulls it down.
    let c = DVec3::new(128.0, 128.0, 64.0);
    let hit = apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::Raise,
        c,
        None,
        c,
        48.0,
        48.0,
        1.0,
        None,
        &[],
    );
    assert_eq!(hit, vec![("t0".to_owned(), ti)]);
    let h_peak = sample_displacement_height_at(&blocks, 128.0, 128.0, None).unwrap();
    assert!(h_peak > 110.0 && sample_displacement_height_at(&blocks, -10.0, 128.0, None).is_none());

    apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::Lower,
        c,
        None,
        c,
        48.0,
        16.0,
        1.0,
        None,
        &[],
    );
    let h_low = sample_displacement_height_at(&blocks, 128.0, 128.0, None).unwrap();
    assert!(h_low < h_peak - 10.0);

    apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::Smooth,
        c,
        None,
        c,
        128.0,
        48.0,
        0.0,
        None,
        &[],
    );
    let h_smooth = sample_displacement_height_at(&blocks, 128.0, 128.0, None).unwrap();
    assert!(h_smooth < h_low);

    apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::Flatten,
        c,
        None,
        c,
        200.0,
        48.0,
        0.0,
        Some(80.0),
        &[],
    );
    assert!(
        (sample_displacement_height_at(&blocks, 128.0, 128.0, None).unwrap() - 80.0).abs() < 5.0
    );

    let stroke = SculptStrokeSpec {
        brush: SculptBrushKind::Ramp,
        samples: vec![[32.0, 128.0, 64.0], [224.0, 128.0, 160.0]],
        radius_hu: 128.0,
        strength_hu: 48.0,
        falloff: 0.0,
        target_z: None,
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: None,
        biome_slope_deg: None,
    };
    let mut ra = vec![tile("t0", 0.0, 0.0, 256.0, 64.0)];
    create_displacement_on_block(&mut ra[0], &[], 3).unwrap();
    let mut rb = ra.clone();
    apply_sculpt_stroke(&mut ra, &stroke);
    apply_sculpt_stroke(&mut rb, &stroke);
    assert_eq!(ra, rb);
    let z_lo = sample_displacement_height_at(&ra, 32.0, 128.0, None).unwrap();
    let z_hi = sample_displacement_height_at(&ra, 224.0, 128.0, None).unwrap();
    assert!(z_hi > z_lo + 60.0);

    let z_pre = sample_displacement_height_at(&ra, 160.0, 128.0, None).unwrap();
    let mid = (z_lo + z_hi) * 0.5;
    apply_sculpt_sample(
        &mut ra,
        SculptBrushKind::Cliff,
        c,
        None,
        c,
        200.0,
        48.0,
        0.0,
        Some(mid),
        &[],
    );
    assert!(sample_displacement_height_at(&ra, 160.0, 128.0, None).unwrap() > z_pre);
}

#[test]
fn cross_tile_seam_stitching_power2_power3_and_subdivision() {
    let mut grid = vec![
        tile("t00", 0.0, 0.0, 256.0, 64.0),
        tile("t10", 256.0, 0.0, 256.0, 64.0),
        tile("t01", 0.0, 256.0, 256.0, 64.0),
        tile("t11", 256.0, 256.0, 256.0, 64.0),
    ];
    grid.iter_mut().for_each(|b| {
        create_displacement_on_block(b, &[], 3).unwrap();
    });
    let p = DVec3::new(224.0, 224.0, 64.0);
    apply_sculpt_sample(
        &mut grid,
        SculptBrushKind::Raise,
        p,
        None,
        p,
        160.0,
        48.0,
        0.5,
        None,
        &["t00".into()],
    );
    assert!(stitch_displacement_seams(&mut grid, &["t00".into()]) > 0);
    let evals: Vec<_> = grid.iter().map(eval_top).collect();
    for i in 0..4 {
        for j in (i + 1)..4 {
            for (vi, &bi) in evals[i].1.iter().enumerate() {
                for (vj, &bj) in evals[j].1.iter().enumerate() {
                    if bi.distance(bj) < 0.1 {
                        near(evals[i].0[vi], evals[j].0[vj], 1e-6);
                    }
                }
            }
        }
    }

    let mut mixed = vec![
        tile("p2", 0.0, 0.0, 256.0, 64.0),
        tile("p3", 256.0, 0.0, 256.0, 64.0),
    ];
    create_displacement_on_block(&mut mixed[0], &[], 2).unwrap();
    create_displacement_on_block(&mut mixed[1], &[], 3).unwrap();
    let s = DVec3::new(256.0, 128.0, 64.0);
    apply_sculpt_sample(
        &mut mixed,
        SculptBrushKind::Raise,
        s,
        None,
        s,
        140.0,
        64.0,
        0.5,
        None,
        &["p2".into()],
    );
    assert!(stitch_displacement_seams(&mut mixed, &[]) > 0);
    let ((p2p, p2b), (p3p, p3b)) = (eval_top(&mixed[0]), eval_top(&mixed[1]));
    let mut edge: Vec<_> = p2b
        .iter()
        .zip(&p2p)
        .filter(|(b, _)| (b.x - 256.0).abs() < 1e-4)
        .map(|(b, p)| (b.y, p.z))
        .collect();
    edge.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (vi, &bp) in p3b.iter().enumerate() {
        if (bp.x - 256.0).abs() < 1e-4 {
            let w = edge
                .windows(2)
                .find(|w| bp.y >= w[0].0 - 1e-4 && bp.y <= w[1].0 + 1e-4)
                .unwrap();
            let ez = w[0].1 + (w[1].1 - w[0].1) * ((bp.y - w[0].0) / (w[1].0 - w[0].0));
            assert!((p3p[vi].z - ez).abs() < 1e-5);
        }
    }
    assert!(!subdivide_displacements(&mut mixed, &["p2".into()], true).is_empty());
    assert_eq!(
        mixed[0].faces[top_idx(&mixed[0])]
            .displacement
            .as_ref()
            .unwrap()
            .power,
        3
    );
    assert_eq!(
        mixed[1].faces[top_idx(&mixed[1])]
            .displacement
            .as_ref()
            .unwrap()
            .power,
        3
    );
}

#[test]
fn arc_cow_untouched_15_of_16_tiles_and_compile_hash_tracks_sculpt() {
    let shared = Arc::new(DisplacementGrid::flat(2, [0.0, 0.0, 64.0]).unwrap());
    let mut blocks = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let mut b = tile(
                &format!("tile_{r}_{c}"),
                c as f64 * 256.0,
                r as f64 * 256.0,
                256.0,
                64.0,
            );
            let ti = top_idx(&b);
            b.faces[ti].displacement = Some(Arc::clone(&shared));
            blocks.push(b);
        }
    }
    let mut m0 = Map::new();
    m0.blocks = blocks.clone();
    let h0 = geometry_compile_hash(&m0);
    let c = DVec3::new(128.0, 128.0, 64.0);
    apply_sculpt_sample(
        &mut blocks,
        SculptBrushKind::Raise,
        c,
        None,
        c,
        48.0,
        24.0,
        0.5,
        None,
        &[],
    );
    assert!(!Arc::ptr_eq(
        blocks[0].faces[top_idx(&blocks[0])]
            .displacement
            .as_ref()
            .unwrap(),
        &shared
    ));
    assert_eq!(
        blocks[1..]
            .iter()
            .filter(|b| Arc::ptr_eq(b.faces[top_idx(b)].displacement.as_ref().unwrap(), &shared))
            .count(),
        15
    );
    let mut m1 = Map::new();
    m1.blocks = blocks;
    assert_ne!(h0, geometry_compile_hash(&m1));
}
