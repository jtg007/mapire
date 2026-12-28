use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, BspRescueOptions, DisplacementGrid, Entity, Face, Map, PhyConvexHull, PhyModelHulls,
    Plane, RebaseTargetMode, analyze_bsp_rescue, apply_bsp_rescue_to_map,
    apply_smart_rebase_to_map, compute_rebase_delta, evaluate_face_uv, geometry_compile_hash,
    map_full_bounds,
};

fn box_blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn pt(id: &str, cls: &str, kvs: &[(&str, &str)]) -> Entity {
    let mut e = Entity::point(id, cls);
    for &(k, v) in kvs {
        e.properties.insert(k.to_owned(), v.to_owned());
    }
    e
}

fn ent<'a>(map: &'a Map, id: &str) -> &'a Entity {
    map.entities.iter().find(|e| e.id == id).unwrap()
}

fn disp_blk(id: &str, lo: [f64; 3], hi: [f64; 3], p: u8, h: &[f64], a: &[f32]) -> Block {
    let mut blk = box_blk(id, lo, hi, "nature/blendgrassdirt");
    let top = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let grid = DisplacementGrid::from_height_grid(p, [lo[0], lo[1], hi[2]], hi[2], h, a).unwrap();
    blk.faces[top].displacement = Some(Arc::new(grid));
    blk
}

fn box_phy_hull(h: f32, z: f32) -> PhyModelHulls {
    let vertices = vec![
        [-h, -h, 0.0],
        [h, -h, 0.0],
        [h, h, 0.0],
        [-h, h, 0.0],
        [-h, -h, z],
        [h, -h, z],
        [h, h, z],
        [-h, h, z],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    PhyModelHulls {
        hulls: vec![PhyConvexHull {
            vertices,
            triangles,
        }],
        surfaceprop: "wood".to_owned(),
        concave: false,
    }
}

fn assert_vec3_close(a: DVec3, b: DVec3, eps: f64, label: &str) {
    assert!((a - b).length() <= eps, "{label}: {a:?} != {b:?}");
}

#[test]
fn smart_rebase_shifts_all_geometry_overlays_cordons_cameras_and_reverses_exact() {
    let mut map = Map::sealed_test_room().expect("room");
    let heights: Vec<f64> = (0..81).map(|i| ((i % 9) as f64) * 4.0).collect();
    let alphas: Vec<f32> = (0..81).map(|i| (i as f32) * 3.0).collect();
    let p3 = disp_blk(
        "terrain_p3",
        [0.0, 0.0, -32.0],
        [512.0, 512.0, 0.0],
        3,
        &heights,
        &alphas,
    );
    map.blocks.push(p3);
    let detail = box_blk(
        "detail_p",
        [64.0, 64.0, 0.0],
        [128.0, 128.0, 96.0],
        "BRICK/BRICKWALL001A",
    );
    map.entities
        .push(Entity::brush("ent_detail", "func_detail", vec![detail]));
    map.entities.push(pt(
        "ov_1",
        "info_overlay",
        &[
            ("origin", "128 64 32"),
            ("BasisOrigin", "128 64 32"),
            ("sides", "10 11"),
        ],
    ));
    map.entities.push(pt(
        "spawn_imp",
        "emp_info_player_imp",
        &[("origin", "256 128 8")],
    ));
    map.vmf_extra.cordon_raw = Some(
        "cordon\n{\n\t\"mins\" \"(-512 -256 -128)\"\n\t\"maxs\" \"(1024 768 512)\"\n\t\"active\" \"1\"\n}\n"
            .to_owned(),
    );
    map.vmf_extra.cordons_raw = Some(
        "cordons\n{\n\t\"active\" \"1\"\n\tcordon\n\t{\n\t\t\"active\" \"1\"\n\t\tbox\n\t\t{\n\t\t\t\"min\" \"(0 0 -64)\"\n\t\t\t\"max\" \"(512 512 256)\"\n\t\t}\n\t}\n}\n"
            .to_owned(),
    );
    map.vmf_extra.cameras_raw = Some(
        "cameras\n{\n\t\"activecamera\" \"0\"\n\tcamera\n\t{\n\t\t\"position\" \"[512 256 320]\"\n\t\t\"look\" \"[0 0 64]\"\n\t}\n\tcamera\n\t{\n\t\t\"position\" \"[-128 64 200]\"\n\t\t\"look\" \"[64 64 32]\"\n\t}\n}\n"
            .to_owned(),
    );

    assert!(compute_rebase_delta(&map, RebaseTargetMode::Delta([f64::NAN, 0.0, 0.0])).is_err());
    let over = RebaseTargetMode::NormalizeToLimit {
        max_abs_hu: 128.0,
        snap_grid_hu: 16.0,
    };
    let ok_lim = RebaseTargetMode::NormalizeToLimit {
        max_abs_hu: 4096.0,
        snap_grid_hu: 16.0,
    };
    let center = RebaseTargetMode::CenterToOrigin {
        snap_grid_hu: 16.0,
        keep_z: true,
    };
    assert!(compute_rebase_delta(&map, over).is_err());
    assert_eq!(compute_rebase_delta(&map, ok_lim).unwrap(), [0.0; 3]);
    assert_eq!(compute_rebase_delta(&map, center).unwrap()[2], 0.0);

    let orig = map.clone();
    let orig_hash = geometry_compile_hash(&orig);
    let orig_bounds = map_full_bounds(&orig).unwrap();
    let orig_blk = orig.blocks.iter().find(|b| b.id == "terrain_p3").unwrap();
    let orig_top = orig_blk
        .reconstruct()
        .unwrap()
        .faces
        .into_iter()
        .find(|f| f.normal_out.z > 0.9)
        .unwrap();
    let orig_face = &orig_blk.faces[orig_top.face_index];
    let orig_disp = orig_face.displacement.as_ref().unwrap();
    let (orig_pos, _) = orig_disp
        .eval_world_positions(&orig_top.vertices, orig_top.normal_out)
        .unwrap();
    let orig_uv0 = evaluate_face_uv(orig_face, orig_top.vertices[0], [512.0, 512.0]);

    let delta = [1024.0, -512.0, 256.0];
    let dv = DVec3::from_array(delta);
    let plan = apply_smart_rebase_to_map(&mut map, delta).unwrap();
    assert_eq!(plan.delta_hu, delta);
    assert_eq!(plan.blocks_shifted, orig.blocks.len() + 1);
    assert_eq!(
        (
            plan.displacements_shifted,
            plan.overlays_shifted,
            plan.cordons_shifted,
            plan.vmf_cameras_shifted
        ),
        (1, 1, 2, 2)
    );
    let (bmin, bmax) = plan.after_bounds.unwrap();
    assert_vec3_close(
        DVec3::from_array(bmin),
        DVec3::from_array(orig_bounds.0) + dv,
        1e-6,
        "min",
    );
    assert_vec3_close(
        DVec3::from_array(bmax),
        DVec3::from_array(orig_bounds.1) + dv,
        1e-6,
        "max",
    );

    let sh_blk = map.blocks.iter().find(|b| b.id == "terrain_p3").unwrap();
    let sh_top = sh_blk
        .reconstruct()
        .unwrap()
        .faces
        .into_iter()
        .find(|f| f.normal_out.z > 0.9)
        .unwrap();
    let sh_face = &sh_blk.faces[sh_top.face_index];
    let sh_disp = sh_face.displacement.as_ref().unwrap();
    assert_vec3_close(
        DVec3::from_array(sh_disp.start_pos),
        DVec3::from_array(orig_disp.start_pos) + dv,
        1e-6,
        "start_pos",
    );
    let (sh_pos, _) = sh_disp
        .eval_world_positions(&sh_top.vertices, sh_top.normal_out)
        .unwrap();
    assert_vec3_close(sh_pos[40], orig_pos[40] + dv, 1e-6, "disp center");
    let sh_uv0 = evaluate_face_uv(sh_face, sh_top.vertices[0], [512.0, 512.0]);
    assert!((sh_uv0[0] - orig_uv0[0]).abs() < 1e-9 && (sh_uv0[1] - orig_uv0[1]).abs() < 1e-9);

    assert_eq!(ent(&map, "ov_1").properties["BasisOrigin"], "1152 -448 288");
    assert_eq!(ent(&map, "spawn_imp").properties["origin"], "1280 -384 264");
    let cordon = map.vmf_extra.cordon_raw.as_deref().unwrap();
    assert!(
        cordon.contains("\"mins\" \"(512 -768 128)\"")
            && cordon.contains("\"maxs\" \"(2048 256 768)\"")
    );
    let cordons = map.vmf_extra.cordons_raw.as_deref().unwrap();
    assert!(
        cordons.contains("\"min\" \"(1024 -512 192)\"")
            && cordons.contains("\"max\" \"(1536 0 512)\"")
    );
    let cams = map.vmf_extra.cameras_raw.as_deref().unwrap();
    assert!(
        cams.contains("\"position\" \"[1536 -256 576]\"")
            && cams.contains("\"look\" \"[1024 -512 320]\"")
    );
    assert!(
        cams.contains("\"position\" \"[896 -448 456]\"")
            && cams.contains("\"look\" \"[1088 -448 288]\"")
    );

    apply_smart_rebase_to_map(&mut map, [-delta[0], -delta[1], -delta[2]]).unwrap();
    assert_eq!(map, orig);
    assert_eq!(geometry_compile_hash(&map), orig_hash);
}

#[test]
fn bsp_rescue_detects_and_repairs_all_seven_defect_classes_to_zero_findings() {
    let mut map = Map::new();
    let wall = "DEV/DEV_MEASUREWALL01A";
    map.blocks.push(box_blk(
        "floor",
        [0.0, 0.0, -32.0],
        [1024.0, 1024.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    let p4_h: Vec<f64> = (0..289).map(|i| ((i % 17) as f64) * 2.0).collect();
    let p4_a: Vec<f32> = (0..289).map(|i| (i % 256) as f32).collect();
    map.blocks.push(disp_blk(
        "terrain_p4",
        [0.0, 1024.0, -0.5],
        [512.0, 1536.0, 0.0],
        4,
        &p4_h,
        &p4_a,
    ));
    map.blocks.push(box_blk(
        "micro_thin",
        [100.0, 200.0, 0.0],
        [100.5, 200.5, 0.5],
        wall,
    ));
    map.blocks.push(box_blk(
        "micro_vol",
        [150.0, 200.0, 0.0],
        [151.5, 201.5, 1.5],
        wall,
    ));
    let mut degen_blk = box_blk(
        "extra_face",
        [300.0, 300.0, 0.0],
        [364.0, 364.0, 64.0],
        wall,
    );
    degen_blk.faces.push(Face::new(
        Plane::from_normal_distance(DVec3::Z, 5000.0).unwrap(),
        wall,
    ));
    map.blocks.push(degen_blk);

    let ent_micro = box_blk("ent_micro", [200.0, 200.0, 0.0], [200.25, 204.0, 4.0], wall);
    map.entities
        .push(Entity::brush("empty_ent", "func_detail", vec![ent_micro]));
    map.entities.push(pt(
        "bad_tree",
        "prop_static",
        &[
            ("model", "models/props_foliage/lighttree04a.mdl"),
            ("origin", "100 100 0"),
        ],
    ));
    map.entities.push(pt(
        "bad_palm",
        "prop_static",
        &[
            ("model", "models/palms/palm01.mdl"),
            ("origin", "200 100 0"),
        ],
    ));
    map.entities.push(pt(
        "cliff_0",
        "prop_static",
        &[
            ("model", "models/nature/rockcliff_cluster01a.mdl"),
            ("skin", "0"),
            ("origin", "800 800 0"),
        ],
    ));
    map.entities.push(pt(
        "fog_ctrl",
        "env_fog_controller",
        &[
            ("fogenable", "0"),
            ("spawnflags", "0"),
            ("farz", "-1"),
            ("fogstart", "4096"),
            ("fogend", "24576"),
            ("fogcolor", "185 204 226"),
        ],
    ));
    map.entities.push(pt(
        "sky_cam",
        "sky_camera",
        &[
            ("scale", "16"),
            ("fogenable", "0"),
            ("fogstart", "256"),
            ("fogend", "1536"),
            ("fogcolor", "0 0 0"),
        ],
    ));

    let mut phy_hulls = BTreeMap::new();
    phy_hulls.insert(
        "models/props_crates/supply_box.mdl".to_owned(),
        box_phy_hull(32.0, 32.0),
    );
    map.entities.push(pt(
        "crate",
        "prop_static",
        &[
            ("model", "models/props_crates/supply_box.mdl"),
            ("origin", "600 600 0"),
        ],
    ));
    map.entities.push(pt(
        "spawn_imp",
        "emp_info_player_imp",
        &[("origin", "500 500 -8")],
    ));
    map.entities.push(pt(
        "spawn_nf",
        "emp_info_player_nf",
        &[("origin", "600 600 4")],
    ));

    let report = analyze_bsp_rescue(&map, &phy_hulls);
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    for expected in [
        "power4_displacements",
        "banned_props",
        "rockcliff_skin0",
        "micro_brushes",
        "degenerate_faces",
        "unsafe_farz",
        "sky_camera_fog_mismatch",
        "stuck_spawns",
    ] {
        assert!(codes.contains(&expected), "missing {expected}: {codes:?}");
    }
    assert_eq!(
        (
            report.power4_count,
            report.banned_prop_ids.len(),
            report.micro_brush_ids.len(),
            report.degenerate_face_count
        ),
        (1, 2, 3, 1)
    );
    assert!(!report.micro_brush_ids.contains(&"terrain_p4".to_owned()));
    assert_eq!(report.rockcliff_skin0_ids, vec!["cliff_0"]);
    assert_eq!(report.stuck_spawn_ids, vec!["spawn_imp", "spawn_nf"]);
    assert!(
        report.needs_farz_fix
            && report.recommended_farz_hu >= 49_152
            && report.needs_sky_camera_sync
    );
    assert!(
        report
            .findings
            .iter()
            .find(|f| f.code == "sky_camera_fog_mismatch")
            .unwrap()
            .detail_en
            .contains("16")
    );

    let res = apply_bsp_rescue_to_map(&mut map, &phy_hulls, &BspRescueOptions::default());
    assert!(
        res.applied && res.sky_camera_fog_synced && res.farz_set_hu.is_some_and(|v| v >= 49_152)
    );
    assert_eq!(
        (
            res.power4_downsampled,
            res.banned_props_replaced,
            res.banned_props_removed,
            res.rockcliff_skin0_fixed,
            res.micro_brushes_pruned,
            res.degenerate_faces_cleaned,
            res.spawns_unstuck
        ),
        (1, 1, 1, 1, 3, 1, 2)
    );

    let disp = map
        .blocks
        .iter()
        .find(|b| b.id == "terrain_p4")
        .unwrap()
        .faces
        .iter()
        .find_map(|f| f.displacement.as_deref())
        .unwrap();
    assert_eq!(
        (
            disp.power,
            disp.distances.len(),
            disp.distances[10],
            disp.alphas[10]
        ),
        (3, 81, p4_h[36], p4_a[36])
    );
    assert!(
        map.entities
            .iter()
            .all(|e| !["bad_palm", "empty_ent"].contains(&e.id.as_str()))
    );
    assert!(ent(&map, "bad_tree").properties["model"].ends_with("lighttree04d.mdl"));
    assert_eq!(ent(&map, "cliff_0").properties["skin"], "1");
    let fog = ent(&map, "fog_ctrl");
    assert_eq!(
        (
            fog.properties["fogenable"].as_str(),
            fog.properties["spawnflags"].as_str()
        ),
        ("1", "1")
    );
    assert!(fog.properties["farz"].parse::<i32>().unwrap() >= 49_152);
    let cam = ent(&map, "sky_cam");
    assert_eq!(
        (
            cam.properties["fogenable"].as_str(),
            cam.properties["fogstart"].as_str(),
            cam.properties["fogend"].as_str(),
            cam.properties["fogcolor"].as_str()
        ),
        ("1", "4096", "24576", "185 204 226")
    );
    assert_eq!(
        (
            ent(&map, "spawn_imp").origin().unwrap().z,
            ent(&map, "spawn_nf").origin().unwrap().z
        ),
        (8.0, 40.0)
    );
    let clean = analyze_bsp_rescue(&map, &phy_hulls);
    assert!(
        clean.findings.is_empty(),
        "expected 0 findings: {:?}",
        clean.findings
    );
}

#[test]
fn bsp_rescue_creates_missing_fog_controller_and_respects_toggles() {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.push(pt(
        "bad_prop",
        "prop_static",
        &[
            ("model", "models/props_foliage/lighttree04b.mdl"),
            ("origin", "64 64 0"),
        ],
    ));
    let opts = BspRescueOptions {
        fix_banned_props: false,
        ..BspRescueOptions::default()
    };
    let phy = BTreeMap::new();
    let res = apply_bsp_rescue_to_map(&mut map, &phy, &opts);
    assert!(
        res.applied
            && res.banned_props_removed == 0
            && res.farz_set_hu.is_some_and(|v| v >= 49_152)
    );
    let fog = map
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .unwrap();
    assert_eq!(
        (
            fog.properties["fogenable"].as_str(),
            fog.properties["spawnflags"].as_str()
        ),
        ("1", "1")
    );
    let after = analyze_bsp_rescue(&map, &phy);
    assert_eq!(
        (after.findings.len(), after.findings[0].code.as_str()),
        (1, "banned_props")
    );
}
