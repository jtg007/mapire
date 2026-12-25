//! Pure-Rust VMF export/import round-trip tests and 1,000-block proptest suite.

use std::fs;
use std::path::PathBuf;

use glam::{DQuat, DVec3, EulerRot};
use omni_map::{Block, Entity, Face, Map, Plane, UvAxis};
use omni_source::{export_vmf, import_vmf, read_vmf, write_vmf};
use proptest::prelude::*;

const MAX_ROUNDTRIP_VERTEX_ERROR_HU: f64 = 0.01;

fn hausdorff_distance(a: &[DVec3], b: &[DVec3]) -> f64 {
    let directed = |src: &[DVec3], dst: &[DVec3]| -> f64 {
        src.iter()
            .map(|p| {
                dst.iter()
                    .map(|q| p.distance(*q))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0f64, f64::max)
    };
    directed(a, b).max(directed(b, a))
}

fn transform_planes(local_planes: &[(DVec3, f64)], rot: DQuat, offset: DVec3) -> Block {
    let faces = local_planes
        .iter()
        .map(|&(n_local, d_local)| {
            let n_world = (rot * n_local).normalize();
            let d_world = d_local + n_world.dot(offset);
            let plane = Plane::from_normal_distance(n_world, d_world).expect("valid plane");
            Face::new(plane, "DEV/DEV_MEASUREGENERIC01B")
        })
        .collect();
    Block {
        id: "rand_block".to_owned(),
        name: None,
        faces,
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    }
}

fn make_tetrahedron(scale: DVec3, rot: DQuat, offset: DVec3) -> Block {
    let dirs = [
        DVec3::new(1.0, 1.0, 1.0),
        DVec3::new(-1.0, -1.0, 1.0),
        DVec3::new(-1.0, 1.0, -1.0),
        DVec3::new(1.0, -1.0, -1.0),
    ];
    let planes: Vec<(DVec3, f64)> = dirs
        .iter()
        .map(|&d| {
            let n = DVec3::new(d.x / scale.x, d.y / scale.y, d.z / scale.z).normalize();
            let dist = n.dot(DVec3::new(d.x * scale.x, d.y * scale.y, d.z * scale.z)) / 3.0;
            (n, dist.abs().max(12.0))
        })
        .collect();
    transform_planes(&planes, rot, offset)
}

fn make_triangular_prism(radius: f64, half_h: f64, rot: DQuat, offset: DVec3) -> Block {
    let sqrt3_2 = 0.866_025_403_784_438_6;
    let planes = [
        (DVec3::Z, half_h),
        (-DVec3::Z, half_h),
        (DVec3::X, radius),
        (DVec3::new(-0.5, sqrt3_2, 0.0), radius),
        (DVec3::new(-0.5, -sqrt3_2, 0.0), radius),
    ];
    transform_planes(&planes, rot, offset)
}

fn make_beveled_box(
    half: DVec3,
    bevel_count: usize,
    bevel_factors: &[f64],
    rot: DQuat,
    offset: DVec3,
) -> Block {
    let mut planes = vec![
        (-DVec3::X, half.x),
        (DVec3::X, half.x),
        (-DVec3::Y, half.y),
        (DVec3::Y, half.y),
        (-DVec3::Z, half.z),
        (DVec3::Z, half.z),
    ];

    // Six distinct corner/edge bevel directions so every added plane cleanly slices the box
    // while keeping a solid inner core (>= 0.65 * half) guaranteed non-degenerate.
    const BEVEL_DIRS: [DVec3; 6] = [
        DVec3::new(1.0, 1.0, 1.0),
        DVec3::new(-1.0, 1.0, 1.0),
        DVec3::new(1.0, -1.0, 1.0),
        DVec3::new(-1.0, -1.0, -1.0),
        DVec3::new(1.0, 0.0, -1.0),
        DVec3::new(0.0, -1.0, 1.0),
    ];

    for idx in 0..bevel_count.min(BEVEL_DIRS.len()) {
        let dir = BEVEL_DIRS[idx].normalize();
        let support = half.x * dir.x.abs() + half.y * dir.y.abs() + half.z * dir.z.abs();
        let factor = bevel_factors[idx];
        planes.push((dir, support * factor));
    }

    transform_planes(&planes, rot, offset)
}

fn arb_convex_block() -> impl Strategy<Value = Block> {
    let shape_kind = 0u8..=8u8; // 0 = tetra, 1 = prism, 2 = box, 3..=8 = 7..12 face beveled
    let sizes = (24.0f64..=192.0, 24.0f64..=192.0, 24.0f64..=192.0);
    let angles = (
        -std::f64::consts::PI..=std::f64::consts::PI,
        -std::f64::consts::PI..=std::f64::consts::PI,
        -std::f64::consts::PI..=std::f64::consts::PI,
    );
    let offsets = (
        -8192.0f64..=8192.0,
        -8192.0f64..=8192.0,
        -8192.0f64..=8192.0,
    );
    let bevels = prop::array::uniform6(0.68f64..=0.86);

    (shape_kind, sizes, angles, offsets, bevels).prop_map(
        |(kind, (sx, sy, sz), (rx, ry, rz), (ox, oy, oz), factors)| {
            let rot = DQuat::from_euler(EulerRot::XYZ, rx, ry, rz);
            let offset = DVec3::new(ox, oy, oz);
            match kind {
                0 => make_tetrahedron(DVec3::new(sx, sy, sz), rot, offset),
                1 => make_triangular_prism(sx.min(sy), sz, rot, offset),
                2 => make_beveled_box(DVec3::new(sx, sy, sz), 0, &factors, rot, offset),
                k => make_beveled_box(
                    DVec3::new(sx, sy, sz),
                    (k - 2) as usize,
                    &factors,
                    rot,
                    offset,
                ),
            }
        },
    )
}

#[test]
fn sealed_room_and_func_door_roundtrip_preserves_geometry_and_entities() {
    let mut map = Map::sealed_test_room().expect("sealed room");
    let door_block = Block::from_aabb(
        "door_leaf",
        DVec3::new(288.0, 96.0, 0.0),
        DVec3::new(304.0, 160.0, 112.0),
        "DEV/DEV_MEASUREWALL01D",
    )
    .expect("door block");
    map.entities.push(
        Entity::brush("door_1", "func_door", vec![door_block])
            .with_property("targetname", "test_door")
            .with_property("movedir", "0 90 0")
            .with_property("speed", "100"),
    );

    let vmf = export_vmf(&map).expect("export VMF");
    assert!(!vmf.contains('\r'), "exported VMF must use LF line endings");
    assert!(vmf.contains("versioninfo"));
    assert!(vmf.contains("visgroups"));
    assert!(vmf.contains("viewsettings"));
    assert!(vmf.contains("\"classname\" \"worldspawn\""));
    assert!(vmf.contains("\"classname\" \"light\""));
    assert!(vmf.contains("\"classname\" \"func_door\""));
    assert!(vmf.contains("cameras"));
    assert!(vmf.contains("cordon"));

    let imported = import_vmf(&vmf).expect("import VMF");
    assert_eq!(imported.blocks.len(), map.blocks.len());
    assert_eq!(imported.entities.len(), map.entities.len());
    assert_eq!(imported.entities[0].classname, "light");
    assert!(!imported.entities[0].is_brush_entity());
    assert_eq!(imported.entities[1].classname, "func_door");
    assert!(imported.entities[1].is_brush_entity());
    assert_eq!(
        imported.entities[1]
            .properties
            .get("targetname")
            .map(String::as_str),
        Some("test_door")
    );

    for (orig, rt) in map.blocks.iter().zip(&imported.blocks) {
        let v_orig = orig.vertices().expect("orig verts");
        let v_rt = rt.vertices().expect("rt verts");
        assert_eq!(v_orig.len(), v_rt.len());
        assert!(hausdorff_distance(&v_orig, &v_rt) <= 1e-6);
    }

    let door_orig = map.entities[1].blocks[0].vertices().expect("door orig");
    let door_rt = imported.entities[1].blocks[0].vertices().expect("door rt");
    assert_eq!(door_orig.len(), door_rt.len());
    assert!(hausdorff_distance(&door_orig, &door_rt) <= 1e-6);
}

#[test]
fn write_and_read_vmf_file_roundtrip_and_no_scientific_notation() {
    let mut map = Map::new();
    let mut block = Block::from_aabb(
        "tiny_offset",
        DVec3::new(0.00001, -0.00001, 0.0),
        DVec3::new(64.00001, 64.0, 64.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .expect("block");
    block.faces[0].u_axis = UvAxis::new(DVec3::Y, -0.0, 0.25);
    block.faces[0].rotation = -0.0;
    map.blocks.push(block);
    map.entities.push(
        Entity::point("e1", "info_target")
            .with_property("origin", "32 32 32")
            .with_property("note", "quoted \"hi\" and \\slash"),
    );

    let tmp_path: PathBuf =
        std::env::temp_dir().join(format!("omni_vmf_rt_{}.vmf", std::process::id()));
    write_vmf(&map, &tmp_path).expect("write VMF");
    let raw = fs::read_to_string(&tmp_path).expect("read raw");
    let loaded = read_vmf(&tmp_path).expect("read VMF");
    let _ = fs::remove_file(&tmp_path);

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("\"plane\"")
            || trimmed.starts_with("\"uaxis\"")
            || trimmed.starts_with("\"vaxis\"")
            || trimmed.starts_with("\"rotation\"")
        {
            assert!(
                !trimmed.contains("e-")
                    && !trimmed.contains("e+")
                    && !trimmed.contains("E-")
                    && !trimmed.contains("E+"),
                "scientific notation forbidden in VMF line: {trimmed}"
            );
            assert!(
                !trimmed.contains("-0 ") && !trimmed.contains("-0)") && !trimmed.contains("-0]"),
                "negative zero forbidden in VMF line: {trimmed}"
            );
        }
    }

    assert_eq!(
        loaded.entities[0]
            .properties
            .get("note")
            .map(String::as_str),
        Some("quoted \"hi\" and \\slash")
    );
    let v_orig = map.blocks[0].vertices().expect("orig");
    let v_rt = loaded.blocks[0].vertices().expect("rt");
    assert_eq!(v_orig.len(), v_rt.len());
    assert!(hausdorff_distance(&v_orig, &v_rt) <= 1e-4);
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 1000,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn random_convex_blocks_1000_roundtrip_within_0_01_hu(block in arb_convex_block()) {
        let orig_metrics = block.validate().expect("generated block must be valid convex");
        let orig_verts = block.vertices().expect("orig vertices");
        prop_assert!(orig_verts.len() >= 4);
        prop_assert!(orig_metrics.face_count >= 4);

        let mut map = Map::new();
        map.blocks.push(block);

        let vmf_text = export_vmf(&map).expect("export VMF");
        let imported = import_vmf(&vmf_text).expect("import VMF");
        prop_assert_eq!(imported.blocks.len(), 1);

        let rt_verts = imported.blocks[0].vertices().expect("roundtrip vertices");
        prop_assert_eq!(orig_verts.len(), rt_verts.len());

        let dist = hausdorff_distance(&orig_verts, &rt_verts);
        prop_assert!(
            dist <= MAX_ROUNDTRIP_VERTEX_ERROR_HU,
            "roundtrip Hausdorff error {dist} HU exceeded {MAX_ROUNDTRIP_VERTEX_ERROR_HU} HU (faces={}, verts={})",
            orig_metrics.face_count,
            orig_verts.len()
        );
    }
}
