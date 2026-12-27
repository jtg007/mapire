use glam::DVec3;

use crate::{Block, Entity, Face, GeometryError, Map, Plane, UvAxis};

const EPS: f64 = 1e-6;

fn approx_vec3(a: DVec3, b: DVec3, tol: f64) -> bool {
    (a - b).length() <= tol
}

#[test]
fn aabb_block_reconstructs_exact_corners_and_volume() {
    let min = DVec3::new(-128.0, 64.0, 0.0);
    let max = DVec3::new(256.0, 320.0, 160.0);
    let block = Block::from_aabb("box1", min, max, "DEV/DEV_MEASUREWALL01A").unwrap();

    let rec = block.reconstruct().unwrap();
    assert_eq!(rec.faces.len(), 6);
    assert!(!rec.is_micro);
    assert!((rec.volume - 384.0 * 256.0 * 160.0).abs() < 1e-3);
    assert!(approx_vec3(rec.bounds.min, min, EPS));
    assert!(approx_vec3(rec.bounds.max, max, EPS));

    let metrics = block.validate().unwrap();
    assert_eq!(metrics.face_count, 6);
    assert_eq!(metrics.vertex_count, 8);
    assert!((metrics.volume - rec.volume).abs() < EPS);

    let verts = block.vertices().unwrap();
    assert_eq!(verts.len(), 8);
    assert!(approx_vec3(verts[0], min, EPS));
    assert!(approx_vec3(verts[7], max, EPS));
}

#[test]
fn plane_vmf_points_roundtrip_even_at_large_coordinates() {
    let cases = [
        (
            DVec3::X,
            16384.0,
            Some(DVec3::new(16384.0, -12000.0, 4096.0)),
        ),
        (-DVec3::Z, -8192.0, None),
        (
            DVec3::new(0.37, -0.81, 0.455).normalize(),
            12345.678,
            Some(DVec3::new(5000.0, -9000.0, 7000.0)),
        ),
        (
            DVec3::new(-0.12, 0.05, 0.991).normalize(),
            -15432.125,
            Some(DVec3::new(-14000.0, 11000.0, -15000.0)),
        ),
    ];

    for (normal, dist, anchor) in cases {
        let plane = Plane::from_normal_distance(normal, dist).unwrap();
        let pts = plane.to_vmf_points(anchor, 128.0);
        for p in pts {
            assert!(
                plane.signed_distance(p).abs() < 1e-9,
                "emitted VMF point must lie on plane"
            );
        }
        let recovered = Plane::from_vmf_points(pts).unwrap();
        assert!(
            approx_vec3(plane.normal, recovered.normal, 1e-12),
            "normal mismatch: {:?} vs {:?}",
            plane.normal,
            recovered.normal
        );
        assert!(
            (plane.distance - recovered.distance).abs() < 1e-8,
            "distance mismatch: {} vs {}",
            plane.distance,
            recovered.distance
        );
    }
}

#[test]
fn plane_from_vmf_points_matches_hammer_cw_winding() {
    // Hammer top face (+Z at z = 64): (0 64 64) (64 64 64) (64 0 64)
    let p = Plane::from_vmf_points([
        DVec3::new(0.0, 64.0, 64.0),
        DVec3::new(64.0, 64.0, 64.0),
        DVec3::new(64.0, 0.0, 64.0),
    ])
    .unwrap();
    assert!(approx_vec3(p.normal, DVec3::Z, 1e-12));
    assert!((p.distance - 64.0).abs() < 1e-12);
}

#[test]
fn tetrahedron_and_beveled_polyhedron_reconstruct_and_validate() {
    // Regular-corner tetrahedron: x >= 0, y >= 0, z >= 0, x + y + z <= 128.
    let tet = Block {
        id: "tet".to_string(),
        name: Some("Corner Tetrahedron".to_string()),
        faces: vec![
            Face::new(
                Plane::from_normal_distance(-DVec3::X, 0.0).unwrap(),
                "DEV/W",
            ),
            Face::new(
                Plane::from_normal_distance(-DVec3::Y, 0.0).unwrap(),
                "DEV/W",
            ),
            Face::new(
                Plane::from_normal_distance(-DVec3::Z, 0.0).unwrap(),
                "DEV/W",
            ),
            Face::new(
                Plane::from_normal_distance(DVec3::new(1.0, 1.0, 1.0), 128.0 / 3.0_f64.sqrt())
                    .unwrap(),
                "DEV/R",
            ),
        ],
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    let tet_metrics = tet.validate().unwrap();
    assert_eq!(tet_metrics.face_count, 4);
    assert_eq!(tet_metrics.vertex_count, 4);
    let expected_tet_vol = 128.0_f64.powi(3) / 6.0;
    assert!((tet_metrics.volume - expected_tet_vol).abs() < 1e-3);

    // 10-face beveled block: start from [-64, 64]^3 and slice 4 vertical corners.
    let mut beveled = Block::from_aabb(
        "bevel10",
        DVec3::splat(-64.0),
        DVec3::splat(64.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    let bevel_dist = 96.0 / 2.0_f64.sqrt(); // cuts x + y <= 96 (each corner removes a 32x32x128 prism)
    for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let plane = Plane::from_normal_distance(DVec3::new(sx, sy, 0.0), bevel_dist).unwrap();
        beveled
            .faces
            .push(Face::new(plane, "DEV/DEV_MEASUREGENERIC01B"));
    }
    let m = beveled.validate().unwrap();
    assert_eq!(m.face_count, 10);
    assert_eq!(m.vertex_count, 16);
    let box_vol = 128.0_f64.powi(3);
    let removed = 4.0 * (0.5 * 32.0 * 32.0 * 128.0);
    assert!((m.volume - (box_vol - removed)).abs() < 1e-2);
}

#[test]
fn sloped_gable_roof_wedge_reconstructs_cleanly() {
    // 5-face triangular prism (gable roof segment): x in [0, 384], y in [0, 256], z >= 160,
    // left slope rising from y=0,z=160 to y=128,z=224, right slope down to y=256,z=160.
    let slope_left = Plane::from_vmf_points([
        DVec3::new(0.0, 0.0, 160.0),
        DVec3::new(0.0, 128.0, 224.0),
        DVec3::new(384.0, 128.0, 224.0),
    ])
    .unwrap();
    let slope_right = Plane::from_vmf_points([
        DVec3::new(0.0, 128.0, 224.0),
        DVec3::new(0.0, 256.0, 160.0),
        DVec3::new(384.0, 256.0, 160.0),
    ])
    .unwrap();
    let roof = Block {
        id: "roof".to_string(),
        name: None,
        faces: vec![
            Face::new(Plane::from_normal_distance(-DVec3::X, 0.0).unwrap(), "ROOF"),
            Face::new(
                Plane::from_normal_distance(DVec3::X, 384.0).unwrap(),
                "ROOF",
            ),
            Face::new(
                Plane::from_normal_distance(-DVec3::Z, -160.0).unwrap(),
                "ROOF",
            ),
            Face::new(slope_left, "ROOF"),
            Face::new(slope_right, "ROOF"),
        ],
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    let m = roof.validate().unwrap();
    assert_eq!(m.face_count, 5);
    assert_eq!(m.vertex_count, 6);
    let expected_vol = 0.5 * 256.0 * 64.0 * 384.0;
    assert!((m.volume - expected_vol).abs() < 1e-2);
}

#[test]
fn rejects_open_inverted_and_degenerate_blocks() {
    // Too few faces
    let three_faces = Block {
        id: "bad3".to_string(),
        name: None,
        faces: vec![
            Face::new(Plane::from_normal_distance(DVec3::X, 64.0).unwrap(), "M"),
            Face::new(Plane::from_normal_distance(DVec3::Y, 64.0).unwrap(), "M"),
            Face::new(Plane::from_normal_distance(DVec3::Z, 64.0).unwrap(), "M"),
        ],
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    assert_eq!(
        three_faces.reconstruct().unwrap_err(),
        GeometryError::TooFewFaces(3)
    );

    // Open 4-wall tube without top/bottom caps (unbounded in Z)
    let tube = Block {
        id: "tube".to_string(),
        name: None,
        faces: vec![
            Face::new(Plane::from_normal_distance(-DVec3::X, 64.0).unwrap(), "M"),
            Face::new(Plane::from_normal_distance(DVec3::X, 64.0).unwrap(), "M"),
            Face::new(Plane::from_normal_distance(-DVec3::Y, 64.0).unwrap(), "M"),
            Face::new(Plane::from_normal_distance(DVec3::Y, 64.0).unwrap(), "M"),
        ],
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    assert_eq!(
        tube.reconstruct().unwrap_err(),
        GeometryError::UnboundedOrEmpty
    );

    // Inverted box (all normals flipped -> empty intersection)
    let mut inverted = Block::from_aabb("inv", DVec3::ZERO, DVec3::splat(64.0), "M").unwrap();
    for face in &mut inverted.faces {
        face.plane.normal = -face.plane.normal;
        face.plane.distance = -face.plane.distance;
    }
    assert_eq!(
        inverted.reconstruct().unwrap_err(),
        GeometryError::UnboundedOrEmpty
    );

    // Collinear VMF plane points
    assert_eq!(
        Plane::from_vmf_points([DVec3::ZERO, DVec3::X, DVec3::X * 2.0]).unwrap_err(),
        GeometryError::DegeneratePlane
    );

    // Inverted AABB bounds
    assert_eq!(
        Block::from_aabb("bad_aabb", DVec3::splat(10.0), DVec3::splat(5.0), "M").unwrap_err(),
        GeometryError::DegenerateBounds
    );
}

#[test]
fn vertices_order_is_deterministic_regardless_of_face_order() {
    let a = Block::from_aabb(
        "a",
        DVec3::new(10.0, 20.0, 30.0),
        DVec3::new(90.0, 120.0, 150.0),
        "M",
    )
    .unwrap();
    let mut b = a.clone();
    b.faces.reverse();
    assert_eq!(a.vertices().unwrap(), b.vertices().unwrap());
}

#[test]
fn test_room_and_brush_entity_model_roundtrip_serde() {
    let mut map = Map::sealed_test_room().unwrap();
    assert_eq!(map.blocks.len(), 6);
    assert_eq!(map.entities.len(), 1);
    assert!(!map.entities[0].is_brush_entity());

    let door_block = Block::from_aabb(
        "door_solid",
        DVec3::new(160.0, 0.0, 0.0),
        DVec3::new(224.0, 16.0, 112.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    let door = Entity::brush("door_1", "func_door", vec![door_block])
        .with_property("movedir", "0 0 0")
        .with_property("speed", "100");
    assert!(door.is_brush_entity());
    map.entities.push(door);

    for block in &map.blocks {
        block.validate().unwrap();
    }
    for ent in &map.entities {
        for block in &ent.blocks {
            block.validate().unwrap();
        }
    }

    let (u, v) = UvAxis::world_aligned(DVec3::Z);
    assert_eq!(u.axis, DVec3::X);
    assert_eq!(v.axis, -DVec3::Y);
}

#[test]
fn block_and_entity_translate_preserve_geometry_and_origin() {
    let mut block = Block::from_aabb("b1", DVec3::ZERO, DVec3::new(64.0, 32.0, 16.0), "M").unwrap();
    let delta = DVec3::new(128.0, -64.0, 32.0);
    block.translate(delta);
    let bounds = block.bounds().unwrap();
    assert!(approx_vec3(bounds.min, delta, EPS));
    assert!(approx_vec3(
        bounds.max,
        delta + DVec3::new(64.0, 32.0, 16.0),
        EPS
    ));

    let mut light = Entity::point("e1", "light")
        .with_name("lamp_1")
        .with_property("origin", "10 20 30");
    assert_eq!(light.name.as_deref(), Some("lamp_1"));
    light.translate(DVec3::new(-10.0, 5.5, -30.0));
    assert_eq!(
        light.properties.get("origin").map(String::as_str),
        Some("0 25.5 0")
    );
    assert_eq!(light.origin(), Some(DVec3::new(0.0, 25.5, 0.0)));
}

#[test]
fn block_and_entity_rotate_around_preserves_volume_and_updates_angles() {
    let mut block = Block::from_aabb(
        "b1",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(64.0, 32.0, 16.0),
        "M",
    )
    .unwrap();
    let orig_vol = block.validate().unwrap().volume;
    block
        .rotate_around(DVec3::ZERO, DVec3::Z, 90.0)
        .expect("90-deg Z rotation");
    let bounds = block.bounds().unwrap();
    // [0..64] x [0..32] rotated +90 deg CCW around origin -> [-32..0] x [0..64]
    assert!(approx_vec3(bounds.min, DVec3::new(-32.0, 0.0, 0.0), EPS));
    assert!(approx_vec3(bounds.max, DVec3::new(0.0, 64.0, 16.0), EPS));
    assert!((block.validate().unwrap().volume - orig_vol).abs() < 1e-3);

    let mut ent = Entity::point("e1", "info_player_start")
        .with_property("origin", "64 0 0")
        .with_property("angles", "0 45 0");
    ent.rotate_around(DVec3::ZERO, 90.0).unwrap();
    assert!(approx_vec3(
        ent.origin().unwrap(),
        DVec3::new(0.0, 64.0, 0.0),
        EPS
    ));
    assert_eq!(
        ent.properties.get("angles").map(String::as_str),
        Some("0 135 0")
    );
}

#[test]
fn extrude_face_and_clip_by_plane_build_gabled_roof_and_reject_invalid() {
    let mut roof = Block::from_aabb(
        "roof_raw",
        DVec3::new(0.0, 0.0, 160.0),
        DVec3::new(384.0, 256.0, 192.0),
        "ROOF",
    )
    .unwrap();
    // Face index 5 is +Z top face: extrude upward by +32 HU to z = 224.
    roof.extrude_face(5, 32.0).unwrap();
    assert!((roof.bounds().unwrap().max.z - 224.0).abs() < EPS);

    // Clip two oblique slopes to form a closed 5-face gabled roof (Satteldach).
    let left_slope = Plane::from_vmf_points([
        DVec3::new(0.0, 0.0, 160.0),
        DVec3::new(0.0, 128.0, 224.0),
        DVec3::new(384.0, 128.0, 224.0),
    ])
    .unwrap();
    let right_slope = Plane::from_vmf_points([
        DVec3::new(0.0, 128.0, 224.0),
        DVec3::new(0.0, 256.0, 160.0),
        DVec3::new(384.0, 256.0, 160.0),
    ])
    .unwrap();
    roof.clip_by_plane(left_slope, "ROOF_SLOPE").unwrap();
    roof.clip_by_plane(right_slope, "ROOF_SLOPE").unwrap();

    let metrics = roof.validate().unwrap();
    assert_eq!(metrics.face_count, 5);
    assert_eq!(metrics.vertex_count, 6);
    assert!((metrics.volume - 0.5 * 256.0 * 64.0 * 384.0).abs() < 1e-2);

    // Invalid face index & excessive inward extrude must fail atomically.
    assert!(matches!(
        roof.extrude_face(99, 10.0),
        Err(GeometryError::InvalidFaceIndex { .. })
    ));
    let mut small = Block::from_aabb("s", DVec3::ZERO, DVec3::splat(16.0), "M").unwrap();
    assert!(small.extrude_face(5, -20.0).is_err());
    assert!((small.bounds().unwrap().max.z - 16.0).abs() < EPS);
}

#[test]
fn face_fit_texture_maps_vertices_to_unit_uv_range() {
    let mut block = Block::from_aabb(
        "wall",
        DVec3::new(100.0, 0.0, 0.0),
        DVec3::new(228.0, 16.0, 112.0),
        "WALL",
    )
    .unwrap();
    let rec = block.reconstruct().unwrap();
    // South (-Y) face: spans X in [100..228] (128 HU) and Z in [0..112] (112 HU).
    let south_rec = rec
        .faces
        .iter()
        .find(|f| f.normal_out.y < -0.9)
        .expect("south face");
    let face_idx = south_rec.face_index;
    block.faces[face_idx].fit_texture(&south_rec.vertices, 256.0, 256.0);

    let rec_after = block.reconstruct().unwrap();
    let fitted = rec_after
        .faces
        .iter()
        .find(|f| f.face_index == face_idx)
        .unwrap();
    let u_min = fitted
        .uvs
        .iter()
        .map(|uv| uv[0] / 256.0)
        .fold(f64::INFINITY, f64::min);
    let u_max = fitted
        .uvs
        .iter()
        .map(|uv| uv[0] / 256.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let v_min = fitted
        .uvs
        .iter()
        .map(|uv| uv[1] / 256.0)
        .fold(f64::INFINITY, f64::min);
    let v_max = fitted
        .uvs
        .iter()
        .map(|uv| uv[1] / 256.0)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(u_min.abs() < 1e-6 && (u_max - 1.0).abs() < 1e-6);
    assert!(v_min.abs() < 1e-6 && (v_max - 1.0).abs() < 1e-6);
}

#[test]
fn io_connection_parses_comma_and_esc_and_roundtrips() {
    let comma = crate::IoConnection::parse_vmf_value("OnPressed", "door_1,Open,,0.5,-1").unwrap();
    assert_eq!(comma.output, "OnPressed");
    assert_eq!(comma.target, "door_1");
    assert_eq!(comma.input, "Open");
    assert_eq!(comma.parameter, "");
    assert!((comma.delay - 0.5).abs() < 1e-9);
    assert_eq!(comma.refire_count, -1);
    assert_eq!(comma.to_vmf_value(), "door_1,Open,,0.5,-1");

    let esc =
        crate::IoConnection::parse_vmf_value("OnTrigger", "counter_1\x1bAdd\x1b1,2\x1b0\x1b1")
            .unwrap();
    assert_eq!(esc.parameter, "1,2");
    assert_eq!(esc.refire_count, 1);
    assert_eq!(esc.to_vmf_value(), "counter_1\x1bAdd\x1b1,2\x1b0\x1b1");
    assert!(crate::IoConnection::parse_vmf_value("OnTrigger", "broken").is_none());
}

#[test]
fn map_new_optional_fields_skip_when_empty_and_roundtrip_when_set() {
    let mut map = Map::sealed_test_room().unwrap();
    let plain_json = serde_json::to_string(&map).unwrap();
    assert!(!plain_json.contains("visgroups"));
    assert!(!plain_json.contains("visgroup_ids"));
    assert!(!plain_json.contains("connections"));
    assert!(!plain_json.contains("displacement"));
    assert!(!plain_json.contains("dispinfo_raw"));

    map.visgroups.push(crate::VisgroupDef {
        id: 7,
        name: "Doors".to_string(),
        color: [120, 180, 240],
    });
    map.blocks[0].visgroup_ids.push(7);
    map.blocks[0].faces[0].displacement = Some(std::sync::Arc::new(
        crate::DisplacementGrid::flat(2, [0.0, 0.0, 0.0]).unwrap(),
    ));
    map.entities[0].visgroup_ids.push(7);
    map.entities[0]
        .connections
        .push(crate::IoConnection::parse_vmf_value("OnTrigger", "door,Open,,0,-1").unwrap());

    let rich_json = serde_json::to_string(&map).unwrap();
    let decoded: Map = serde_json::from_str(&rich_json).unwrap();
    assert_eq!(decoded, map);
}

#[test]
fn fitted_picture_reads_correctly_on_every_side() {
    let mut block =
        Block::from_aabb("sign", DVec3::ZERO, DVec3::new(80.0, 80.0, 80.0), "SIGN").unwrap();
    let rec = block.reconstruct().unwrap();
    for rf in &rec.faces {
        let face = &mut block.faces[rf.face_index];
        face.fit_texture(&rf.vertices, 512.0, 512.0);
        let seen = face.u_axis.axis.cross(face.v_axis.axis).dot(rf.normal_out);
        assert!(seen < -0.99, "mirrored on side {:?}", rf.normal_out);
        // Turned around on purpose stays turned around.
        face.u_axis.axis = -face.u_axis.axis;
        let wanted = face.u_axis.axis;
        let default_u = UvAxis::world_aligned(face.plane.normal).0.axis;
        face.fit_texture(&rf.vertices, 512.0, 512.0);
        assert!(face.u_axis.axis == wanted || wanted == default_u);
    }
}
