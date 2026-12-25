use glam::DVec3;
use omni_map::{
    ArchShapeSpec, Block, GaugeClearanceStatus, SCALE_GAUGES, ScaleGaugeKind,
    block_min_thickness_hu, decompose_polygon_2d, evaluate_measure_clearance, extrude_polygon_2d,
    generate_arch_shape, validate_csg_solid,
};

fn aabbs_overlap_strictly(a: &Block, b: &Block) -> bool {
    let ba = a.bounds().expect("valid bounds a");
    let bb = b.bounds().expect("valid bounds b");
    let eps = 1e-2;
    ba.max.x > bb.min.x + eps
        && bb.max.x > ba.min.x + eps
        && ba.max.y > bb.min.y + eps
        && bb.max.y > ba.min.y + eps
        && ba.max.z > bb.min.z + eps
        && bb.max.z > ba.min.z + eps
}

fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let [x0, y0] = poly[i];
        let [x1, y1] = poly[(i + 1) % poly.len()];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum
}

fn combined_bounds(parts: &[(String, Block)]) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for (_, blk) in parts {
        let bb = blk.bounds().expect("valid block bounds");
        lo = lo.min(bb.min);
        hi = hi.max(bb.max);
    }
    (lo, hi)
}

#[test]
fn arch_generates_watertight_vertical_spandrels_and_clamps_segments() {
    let spec = ArchShapeSpec::Arch {
        origin: DVec3::new(100.0, -50.0, 16.0),
        width_hu: 256.0,
        depth_hu: 64.0,
        wall_height_hu: 128.0,
        arch_rise_hu: 96.0,
        thickness_hu: 24.0,
        segments: 99, // clamped to 16
        yaw_deg: 0.0,
        material: "BRICK/BRICKWALL01A".to_owned(),
    };
    let parts = generate_arch_shape(&spec, "gate").expect("valid arch");
    assert_eq!(parts.len(), 18); // 2 piers + 16 spandrels
    assert_eq!(parts[0].0, "gate_pier_left");
    assert_eq!(parts[1].0, "gate_pier_right");

    for (_, blk) in &parts {
        let m = validate_csg_solid(blk).expect("strictly convex arch block");
        assert!(!m.is_micro);
        assert!(block_min_thickness_hu(blk).unwrap() >= 1.0);
        assert!(blk.faces.iter().all(|f| f.material == "BRICK/BRICKWALL01A"));
    }

    let (lo, hi) = combined_bounds(&parts);
    let size = hi - lo;
    assert!((size.x - 304.0).abs() < 1e-2);
    assert!((size.y - 64.0).abs() < 1e-2);
    assert!((size.z - 248.0).abs() < 1e-2);
    assert!((lo.z - 16.0).abs() < 1e-2);

    // Arch rejects thin jamb piers < 8 HU.
    let too_thin = ArchShapeSpec::Arch {
        origin: DVec3::ZERO,
        width_hu: 128.0,
        depth_hu: 32.0,
        wall_height_hu: 64.0,
        arch_rise_hu: 48.0,
        thickness_hu: 4.0,
        segments: 6,
        yaw_deg: 0.0,
        material: "DEV/DEV_MEASUREWALL01A".to_owned(),
    };
    assert!(generate_arch_shape(&too_thin, "thin").is_err());

    // Low segment count clamps up to 4 and supports yaw rotation.
    let low_seg = ArchShapeSpec::Arch {
        origin: DVec3::new(512.0, 256.0, 0.0),
        width_hu: 128.0,
        depth_hu: 32.0,
        wall_height_hu: 96.0,
        arch_rise_hu: 48.0,
        thickness_hu: 16.0,
        segments: 1, // clamped to 4
        yaw_deg: 90.0,
        material: "DEV/DEV_MEASUREWALL01A".to_owned(),
    };
    let rotated = generate_arch_shape(&low_seg, "rot_arch").expect("rotated arch");
    assert_eq!(rotated.len(), 6);
    let (rlo, rhi) = combined_bounds(&rotated);
    let rsize = rhi - rlo;
    assert!((rsize.x - 32.0).abs() < 1e-2);
    assert!((rsize.y - 160.0).abs() < 1e-2);
}

#[test]
fn tunnel_liner_materials_and_non_overlapping_vis_collar() {
    let spec = ArchShapeSpec::Tunnel {
        origin: DVec3::ZERO,
        clear_width_hu: 256.0,
        length_hu: 384.0,
        wall_height_hu: 128.0,
        arch_rise_hu: 96.0,
        thickness_hu: 32.0,
        segments: 20, // clamped to 12
        yaw_deg: 0.0,
        wall_material: "CONCRETE/WALL01".to_owned(),
        liner_material: "METAL/LINER01".to_owned(),
        seal_collar: true,
    };
    let parts = generate_arch_shape(&spec, "tun").expect("valid tunnel");
    assert_eq!(parts.len(), 3 + 12 + 4);

    let mut liner_faces = 0usize;
    let mut nodraw_blocks = 0usize;
    for (name, blk) in &parts {
        validate_csg_solid(blk).expect("valid tunnel block");
        if name.contains("_seal_") {
            nodraw_blocks += 1;
            assert!(blk.faces.iter().all(|f| f.material == "TOOLS/TOOLSNODRAW"));
        } else if name.contains("_arch_") {
            liner_faces += blk
                .faces
                .iter()
                .filter(|f| f.material == "METAL/LINER01" && f.plane.normal.z < -0.1)
                .count();
        }
    }
    assert_eq!(nodraw_blocks, 4);
    assert_eq!(liner_faces, 12);

    // Pairwise check: collar slabs have zero overlaps with tunnel shell or each other.
    for i in 0..parts.len() {
        for j in (i + 1)..parts.len() {
            let involves_collar = parts[i].0.contains("_seal_") || parts[j].0.contains("_seal_");
            if involves_collar {
                assert!(
                    !aabbs_overlap_strictly(&parts[i].1, &parts[j].1),
                    "overlap between {} and {}",
                    parts[i].0,
                    parts[j].0
                );
            }
        }
    }

    let (lo, hi) = combined_bounds(&parts);
    let size = hi - lo;
    // Outer shell X = 256 + 64 = 320, plus 2 * 16 collar = 352.
    assert!((size.x - 352.0).abs() < 1e-2);
    assert!((size.y - 384.0).abs() < 1e-2);
    // Outer shell Z = 32 + 128 + 96 + 32 = 288, plus 2 * 16 collar = 320.
    assert!((size.z - 320.0).abs() < 1e-2);
}

#[test]
fn cylinder_solid_and_hollow_ring() {
    let solid_spec = ArchShapeSpec::Cylinder {
        origin: DVec3::new(0.0, 0.0, 0.0),
        radius_hu: 64.0,
        height_hu: 128.0,
        sides: 12,
        hollow_thickness_hu: None,
        yaw_deg: 15.0,
        material: "CONCRETE/PILLAR01".to_owned(),
    };
    let solid = generate_arch_shape(&solid_spec, "col").expect("solid cylinder");
    assert_eq!(solid.len(), 1);
    let sm = validate_csg_solid(&solid[0].1).expect("valid cylinder");
    assert_eq!(sm.face_count, 14); // 12 sides + top + bottom

    let hollow_spec = ArchShapeSpec::Cylinder {
        origin: DVec3::new(256.0, 0.0, 0.0),
        radius_hu: 96.0,
        height_hu: 160.0,
        sides: 8,
        hollow_thickness_hu: Some(16.0),
        yaw_deg: 0.0,
        material: "CONCRETE/RING01".to_owned(),
    };
    let hollow = generate_arch_shape(&hollow_spec, "silo").expect("hollow cylinder");
    assert_eq!(hollow.len(), 8);
    let mut total_vol = 0.0;
    for (_, blk) in &hollow {
        let m = validate_csg_solid(blk).expect("valid ring segment");
        assert_eq!(m.face_count, 6);
        total_vol += m.volume;
    }
    let expected_area = 8.0 * 0.5 * (96.0 * 96.0 - 80.0 * 80.0) * std::f64::consts::FRAC_1_SQRT_2;
    assert!((total_vol - expected_area * 160.0).abs() < 2.0);

    // Reject invalid hollow wall thickness.
    let bad_hollow = ArchShapeSpec::Cylinder {
        origin: DVec3::ZERO,
        radius_hu: 16.0,
        height_hu: 64.0,
        sides: 8,
        hollow_thickness_hu: Some(15.5),
        yaw_deg: 0.0,
        material: "DEV/DEV_MEASUREWALL01A".to_owned(),
    };
    assert!(generate_arch_shape(&bad_hollow, "bad").is_err());
}

#[test]
fn wedge_and_stairs_with_playerclip_ramp() {
    let wedge_spec = ArchShapeSpec::Wedge {
        origin: DVec3::new(64.0, 64.0, 8.0),
        size: [128.0, 256.0, 64.0],
        yaw_deg: 90.0,
        material: "METAL/RAMP01".to_owned(),
    };
    let wedge = generate_arch_shape(&wedge_spec, "ramp").expect("valid wedge");
    assert_eq!(wedge.len(), 1);
    let wm = validate_csg_solid(&wedge[0].1).expect("valid wedge solid");
    assert_eq!(wm.face_count, 5);
    assert!((wm.volume - 128.0 * 256.0 * 64.0 * 0.5).abs() < 2.0);
    let wsize = wm.bounds.size();
    assert!((wsize.x - 256.0).abs() < 1e-2);
    assert!((wsize.y - 128.0).abs() < 1e-2);
    assert!((wsize.z - 64.0).abs() < 1e-2);

    let stairs_spec = ArchShapeSpec::Stairs {
        origin: DVec3::ZERO,
        width_hu: 96.0,
        length_hu: 192.0,
        height_hu: 128.0,
        step_count: 8,
        yaw_deg: 0.0,
        material: "DEV/DEV_MEASUREGENERIC01B".to_owned(),
        auto_player_clip: true,
    };
    let stairs = generate_arch_shape(&stairs_spec, "st").expect("valid stairs");
    assert_eq!(stairs.len(), 9);
    for (i, (name, blk)) in stairs.iter().take(8).enumerate() {
        assert_eq!(name, &format!("st_step_{:02}", i + 1));
        let m = validate_csg_solid(blk).expect("valid stair step");
        assert!((m.bounds.min.z - 0.0).abs() < 1e-3);
        let expected_top = 16.0 * ((i + 1) as f64);
        assert!((m.bounds.max.z - expected_top).abs() < 1e-3);
    }

    let (clip_name, clip_blk) = &stairs[8];
    assert_eq!(clip_name, "st_playerclip");
    let cm = validate_csg_solid(clip_blk).expect("valid playerclip ramp");
    assert_eq!(cm.face_count, 5);
    assert!(
        clip_blk
            .faces
            .iter()
            .all(|f| f.material == "TOOLS/TOOLSPLAYERCLIP")
    );
    // Verify sloped clip face lies flush across every outer stair nosing!
    let slope_face = clip_blk
        .faces
        .iter()
        .find(|f| f.plane.normal.z > 0.1 && f.plane.normal.y < -0.1)
        .expect("sloped playerclip face");
    for k in 0..8 {
        let nosing = DVec3::new(0.0, -96.0 + 24.0 * (k as f64), 16.0 * ((k + 1) as f64));
        assert!(slope_face.plane.signed_distance(nosing).abs() < 1e-3);
    }
}

#[test]
fn polygon_decomposition_minimal_convex_and_rejects_invalid() {
    // Already convex quad -> 1 piece.
    let quad = [[0.0, 0.0], [128.0, 0.0], [128.0, 64.0], [0.0, 64.0]];
    let q_decomp = decompose_polygon_2d(&quad).expect("convex quad");
    assert_eq!(q_decomp.len(), 1);

    // L-shape (clockwise input with duplicate + collinear vertex) -> exactly 2 convex pieces!
    let l_shape = [
        [0.0, 0.0],
        [0.0, 128.0],
        [0.0, 128.0], // dup
        [64.0, 128.0],
        [64.0, 64.0],
        [128.0, 64.0],
        [128.0, 0.0],
        [64.0, 0.0], // collinear
    ];
    let l_decomp = decompose_polygon_2d(&l_shape).expect("L-shape");
    assert_eq!(l_decomp.len(), 2);
    let total_l_area: f64 = l_decomp.iter().map(|p| polygon_area_2d(p)).sum();
    assert!((total_l_area - (128.0 * 64.0 + 64.0 * 64.0)).abs() < 1e-3);

    // U-shape -> exactly 3 convex pieces!
    let u_shape = [
        [0.0, 0.0],
        [192.0, 0.0],
        [192.0, 128.0],
        [128.0, 128.0],
        [128.0, 64.0],
        [64.0, 64.0],
        [64.0, 128.0],
        [0.0, 128.0],
    ];
    let u_decomp = decompose_polygon_2d(&u_shape).expect("U-shape");
    assert_eq!(u_decomp.len(), 3);
    let blocks = extrude_polygon_2d(&u_shape, 0.0, 96.0, "CONCRETE/FLOOR01").expect("extrude U");
    assert_eq!(blocks.len(), 3);
    let mut vol = 0.0;
    for blk in &blocks {
        let m = validate_csg_solid(blk).expect("valid extruded convex block");
        assert!(block_min_thickness_hu(blk).unwrap() >= 1.0);
        vol += m.volume;
    }
    let expected_u_vol = (192.0 * 128.0 - 64.0 * 64.0) * 96.0;
    assert!((vol - expected_u_vol).abs() < 2.0);

    // Diagonal chevron / notched polygon extrudes cleanly with zero micro-slivers.
    let chevron = [
        [0.0, 0.0],
        [128.0, 0.0],
        [192.0, 64.0],
        [128.0, 128.0],
        [0.0, 128.0],
        [64.0, 64.0],
    ];
    let chev_blocks = extrude_polygon_2d(&chevron, 16.0, 80.0, "DEV/DEV_MEASUREWALL01A")
        .expect("extrude chevron");
    assert_eq!(chev_blocks.len(), 2);
    for blk in &chev_blocks {
        validate_csg_solid(blk).expect("valid chevron block");
    }

    // Invalid polygons rejected cleanly.
    assert!(decompose_polygon_2d(&[[0.0, 0.0], [32.0, 0.0]]).is_err());
    assert!(decompose_polygon_2d(&[[0.0, 0.0], [f64::NAN, 0.0], [0.0, 32.0]]).is_err());
    assert!(decompose_polygon_2d(&[[0.0, 0.0], [64.0, 0.0], [128.0, 0.0]]).is_err());
    // Self-intersecting bowtie.
    let bowtie = [[0.0, 0.0], [64.0, 64.0], [64.0, 0.0], [0.0, 64.0]];
    assert!(decompose_polygon_2d(&bowtie).is_err());
    // Thin extrusion rejected.
    assert!(extrude_polygon_2d(&quad, 0.0, 0.5, "DEV/DEV_MEASUREWALL01A").is_err());
    // Micro-sliver polygon rejected.
    let sliver = [[0.0, 0.0], [128.0, 0.0], [128.0, 0.5], [0.0, 0.5]];
    assert!(decompose_polygon_2d(&sliver).is_err());
}

#[test]
fn scale_gauges_catalog_and_heavy_tank_clearance() {
    assert_eq!(SCALE_GAUGES.len(), ScaleGaugeKind::ALL.len());
    for (spec, &kind) in SCALE_GAUGES.iter().zip(ScaleGaugeKind::ALL.iter()) {
        assert_eq!(spec.kind, kind);
        assert_eq!(kind.spec(), spec);
        assert!(spec.width_hu > 0.0 && spec.length_hu > 0.0 && spec.height_hu > 0.0);
        assert!(spec.comfortable_width_hu >= spec.min_clear_width_hu);
    }

    // Heavy Tank exact thresholds: < 216 Blocked, 216..240 Tight, >= 240 Pass, height < 144 Blocked.
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 215.9, None),
        GaugeClearanceStatus::Blocked
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 216.0, None),
        GaugeClearanceStatus::Tight
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 224.0, None),
        GaugeClearanceStatus::Tight
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 240.0, None),
        GaugeClearanceStatus::Pass
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 300.0, Some(143.9)),
        GaugeClearanceStatus::Blocked
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, 300.0, Some(144.0)),
        GaugeClearanceStatus::Pass
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::HeavyTank, f64::NAN, None),
        GaugeClearanceStatus::Blocked
    );

    // Infantry thresholds.
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::Infantry, 35.0, None),
        GaugeClearanceStatus::Blocked
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::Infantry, 40.0, Some(72.0)),
        GaugeClearanceStatus::Tight
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::Infantry, 48.0, Some(72.0)),
        GaugeClearanceStatus::Pass
    );
    assert_eq!(
        evaluate_measure_clearance(ScaleGaugeKind::Infantry, 64.0, Some(64.0)),
        GaugeClearanceStatus::Blocked
    );
}

#[test]
fn arch_shape_spec_serde_roundtrip() {
    let spec = ArchShapeSpec::Tunnel {
        origin: DVec3::new(10.0, 20.0, 30.0),
        clear_width_hu: 256.0,
        length_hu: 512.0,
        wall_height_hu: 128.0,
        arch_rise_hu: 96.0,
        thickness_hu: 24.0,
        segments: 8,
        yaw_deg: 45.0,
        wall_material: "CONCRETE/WALL01".to_owned(),
        liner_material: "METAL/LINER01".to_owned(),
        seal_collar: true,
    };
    let json = serde_json::to_string(&spec).expect("serialize");
    assert!(json.contains("\"shape\":\"tunnel\""));
    let back: ArchShapeSpec = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, spec);
}
