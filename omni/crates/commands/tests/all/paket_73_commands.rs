//! Phase 7, Paket 7.3 command tests (`RebaseMap` and `ApplyBspRescue`).

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_commands::{
    BspRescueCmd, BspRescueOptions, Command, History, RebaseMapCmd, analyze_bsp_rescue,
    canonical_map_hash,
};
use omni_map::{
    Block, DisplacementGrid, Entity, Face, Map, PhyConvexHull, PhyModelHulls, Plane,
    evaluate_face_uv,
};

fn bx(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn pt(id: &str, cls: &str, kvs: &[(&str, &str)]) -> Entity {
    let mut e = Entity::point(id, cls);
    for &(k, v) in kvs {
        e.properties.insert(k.to_owned(), v.to_owned());
    }
    e
}

fn disp_blk(id: &str, lo: [f64; 3], hi: [f64; 3], p: u8, h: &[f64], a: &[f32]) -> Block {
    let mut blk = bx(id, lo, hi, "nature/blendgrassdirt");
    let top = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let g = DisplacementGrid::from_height_grid(p, [lo[0], lo[1], hi[2]], hi[2], h, a).unwrap();
    blk.faces[top].displacement = Some(Arc::new(g));
    blk
}

/// Imported maps number blocks and objects separately. Deleting snow must not remove terrain.
#[test]
fn one_id_for_a_block_and_an_object_is_never_guessed() {
    let mut map = Map::default();
    map.blocks
        .push(bx("532", [0.0; 3], [64.0; 3], "nature/blendgrassdirt"));
    map.entities.push(pt("532", "func_precipitation", &[]));
    let start = History::new(map);
    let delete = |target: &str| {
        [Command::Delete {
            target: target.to_owned(),
        }]
    };

    let error = start.apply(&delete("532")).unwrap_err().to_string();
    assert!(error.contains("block:532, object:532"), "{error}");

    let (no_snow, _) = start.apply(&delete("object:532")).unwrap();
    assert!(no_snow.map().entities.is_empty());
    assert_eq!(no_snow.map().blocks.len(), 1);
    let (no_ground, _) = start.apply(&delete("block:532")).unwrap();
    assert!(no_ground.map().blocks.is_empty());
    assert_eq!(no_ground.map().entities.len(), 1);
    assert!(no_snow.apply(&delete("532")).is_ok());
}

fn box_phy_hull(h: f32, z: f32) -> PhyModelHulls {
    let v = vec![
        [-h, -h, 0.0],
        [h, -h, 0.0],
        [h, h, 0.0],
        [-h, h, 0.0],
        [-h, -h, z],
        [h, -h, z],
        [h, h, z],
        [-h, h, z],
    ];
    let t = vec![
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
            vertices: v,
            triangles: t,
        }],
        surfaceprop: "wood".into(),
        concave: false,
    }
}

fn build_rebase_map() -> Map {
    let mut map = Map::sealed_test_room().expect("room");
    let h: Vec<f64> = (0..81).map(|i| ((i % 9) as f64) * 3.0).collect();
    let a: Vec<f32> = (0..81).map(|i| (i as f32) * 2.5).collect();
    map.blocks.push(disp_blk(
        "terrain_p3",
        [0.0, 0.0, -32.0],
        [512.0, 512.0, 0.0],
        3,
        &h,
        &a,
    ));
    let d = bx(
        "detail_1",
        [64.0, 64.0, 0.0],
        [128.0, 128.0, 96.0],
        "BRICK/BRICKWALL001A",
    );
    map.entities
        .push(Entity::brush("ent_detail", "func_detail", vec![d]));
    map.entities.push(pt(
        "ov_1",
        "info_overlay",
        &[
            ("origin", "128 64 32"),
            ("BasisOrigin", "128 64 32"),
            ("sides", "10"),
        ],
    ));
    map.vmf_extra.cordon_raw = Some("cordon\n{\n\t\"mins\" \"(-256 -256 -128)\"\n\t\"maxs\" \"(768 768 384)\"\n\t\"active\" \"1\"\n}\n".into());
    map.vmf_extra.cordons_raw = Some("cordons\n{\n\t\"active\" \"1\"\n\tcordon\n\t{\n\t\t\"active\" \"1\"\n\t\tbox\n\t\t{\n\t\t\t\"min\" \"(0 0 -64)\"\n\t\t\t\"max\" \"(512 512 256)\"\n\t\t}\n\t}\n}\n".into());
    map.vmf_extra.cameras_raw = Some("cameras\n{\n\t\"activecamera\" \"0\"\n\tcamera\n\t{\n\t\t\"position\" \"[256 128 192]\"\n\t\t\"look\" \"[0 0 64]\"\n\t}\n}\n".into());
    map
}

fn build_seven_defect_map() -> (Map, BTreeMap<String, PhyModelHulls>) {
    let mut map = Map::new();
    let wall = "DEV/DEV_MEASUREWALL01A";
    map.blocks.push(bx(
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
    map.blocks.push(bx(
        "micro_thin",
        [100.0, 200.0, 0.0],
        [100.5, 200.5, 0.5],
        wall,
    ));
    map.blocks.push(bx(
        "micro_vol",
        [150.0, 200.0, 0.0],
        [151.5, 201.5, 1.5],
        wall,
    ));
    let mut degen = bx(
        "extra_face",
        [300.0, 300.0, 0.0],
        [364.0, 364.0, 64.0],
        wall,
    );
    degen.faces.push(Face::new(
        Plane::from_normal_distance(DVec3::Z, 5000.0).unwrap(),
        wall,
    ));
    map.blocks.push(degen);
    map.entities.push(Entity::brush(
        "empty_ent",
        "func_detail",
        vec![bx(
            "ent_micro",
            [200.0, 200.0, 0.0],
            [200.25, 204.0, 4.0],
            wall,
        )],
    ));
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
    let mut phy = BTreeMap::new();
    phy.insert(
        "models/props_crates/supply_box.mdl".into(),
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
        &[("origin", "600 600 8")],
    ));
    (map, phy)
}

#[test]
fn rebase_map_command_atomic_serde_and_undo_redo_exact_hash() {
    let orig = build_rebase_map();
    let orig_blk = orig.blocks.iter().find(|b| b.id == "terrain_p3").unwrap();
    let orig_top = orig_blk
        .reconstruct()
        .unwrap()
        .faces
        .into_iter()
        .find(|f| f.normal_out.z > 0.9)
        .unwrap();
    let orig_face = &orig_blk.faces[orig_top.face_index];
    let orig_start = orig_face.displacement.as_ref().unwrap().start_pos;
    let orig_uv = evaluate_face_uv(orig_face, orig_top.vertices[0], [512.0, 512.0]);

    let h0 = History::new(orig);
    let orig_hash = canonical_map_hash(h0.map());
    for bad in [
        [0.0, 0.0, 0.0],
        [f64::NAN, 0.0, 0.0],
        [0.0, f64::INFINITY, 0.0],
    ] {
        assert!(
            h0.apply(&[Command::RebaseMap(Box::new(RebaseMapCmd { delta_hu: bad }))])
                .is_err()
        );
    }

    let delta = [1024.0, -512.0, 256.0];
    let cmd = Command::RebaseMap(Box::new(RebaseMapCmd { delta_hu: delta }));
    let roundtrip: Command = serde_json::from_str(&serde_json::to_string(&cmd).unwrap()).unwrap();
    assert_eq!(roundtrip, cmd);

    let (h1, out) = h0.apply(&[roundtrip]).expect("apply rebase");
    let rebased_hash = canonical_map_hash(h1.map());
    assert_ne!(rebased_hash, orig_hash);
    assert!(
        out.modified_ids.iter().any(|id| id == "terrain_p3")
            && out.modified_ids.iter().any(|id| id == "ov_1")
    );

    let sh_blk = h1
        .map()
        .blocks
        .iter()
        .find(|b| b.id == "terrain_p3")
        .unwrap();
    let sh_top = sh_blk
        .reconstruct()
        .unwrap()
        .faces
        .into_iter()
        .find(|f| f.normal_out.z > 0.9)
        .unwrap();
    let sh_face = &sh_blk.faces[sh_top.face_index];
    let sh_start = sh_face.displacement.as_ref().unwrap().start_pos;
    for i in 0..3 {
        assert!((sh_start[i] - (orig_start[i] + delta[i])).abs() < 1e-6);
    }
    let sh_uv = evaluate_face_uv(sh_face, sh_top.vertices[0], [512.0, 512.0]);
    assert!((sh_uv[0] - orig_uv[0]).abs() < 1e-9 && (sh_uv[1] - orig_uv[1]).abs() < 1e-9);

    let ov = h1.map().entities.iter().find(|e| e.id == "ov_1").unwrap();
    assert_eq!(ov.properties["BasisOrigin"], "1152 -448 288");
    let cordon = h1.map().vmf_extra.cordon_raw.as_deref().unwrap();
    assert!(
        cordon.contains("\"mins\" \"(768 -768 128)\"")
            && cordon.contains("\"maxs\" \"(1792 256 640)\"")
    );
    let cams = h1.map().vmf_extra.cameras_raw.as_deref().unwrap();
    assert!(
        cams.contains("\"position\" \"[1280 -384 448]\"")
            && cams.contains("\"look\" \"[1024 -512 320]\"")
    );

    let h_undo = h1.undo().expect("undo rebase");
    assert_eq!(canonical_map_hash(h_undo.map()), orig_hash);
    assert_eq!(h_undo.map(), h0.map());
    let h_redo = h_undo.redo().expect("redo rebase");
    assert_eq!(canonical_map_hash(h_redo.map()), rebased_hash);
}

#[test]
fn apply_bsp_rescue_command_fixes_all_seven_issues_and_undoes_exact() {
    let minimal: Command = serde_json::from_str(r#"{"cmd":"apply_bsp_rescue"}"#).unwrap();
    assert_eq!(
        minimal,
        Command::ApplyBspRescue(Box::new(BspRescueCmd {
            options: BspRescueOptions::default(),
            phy_hulls: BTreeMap::new(),
            precomputed_spawn_origins: None,
        }))
    );

    let (map, phy_hulls) = build_seven_defect_map();
    let before = analyze_bsp_rescue(&map, &phy_hulls);
    let codes: Vec<&str> = before.findings.iter().map(|f| f.code.as_str()).collect();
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
    assert_eq!(before.findings.len(), 8);

    let h0 = History::new(map);
    let orig_hash = canonical_map_hash(h0.map());
    let cmd = Command::ApplyBspRescue(Box::new(BspRescueCmd {
        options: BspRescueOptions::default(),
        phy_hulls: phy_hulls.clone(),
        precomputed_spawn_origins: None,
    }));
    let (h1, out) = h0.apply(&[cmd]).expect("apply bsp rescue");
    let rescued_hash = canonical_map_hash(h1.map());
    assert_ne!(rescued_hash, orig_hash);
    assert!(out.modified_ids.iter().any(|id| id == "bad_tree"));
    assert!(out.deleted_ids.iter().any(|id| id == "bad_palm"));
    assert!(out.modified_ids.iter().any(|id| id == "cliff_0"));
    assert!(out.modified_ids.iter().any(|id| id == "terrain_p4"));
    assert!(analyze_bsp_rescue(h1.map(), &phy_hulls).findings.is_empty());

    let h_undo = h1.undo().expect("undo rescue");
    assert_eq!(canonical_map_hash(h_undo.map()), orig_hash);
    assert_eq!(
        analyze_bsp_rescue(h_undo.map(), &phy_hulls).findings.len(),
        8
    );

    let h_redo = h_undo.redo().expect("redo rescue");
    assert_eq!(canonical_map_hash(h_redo.map()), rescued_hash);
    assert!(
        analyze_bsp_rescue(h_redo.map(), &phy_hulls)
            .findings
            .is_empty()
    );

    let mut precomputed = BTreeMap::new();
    for ent in &h1.map().entities {
        if matches!(
            ent.classname.as_str(),
            "emp_info_player_imp" | "emp_info_player_nf"
        ) && let Some(o) = ent.properties.get("origin")
        {
            precomputed.insert(ent.id.clone(), o.clone());
        }
    }
    let (h_pre, _) = h0
        .apply(&[Command::ApplyBspRescue(Box::new(BspRescueCmd {
            options: BspRescueOptions::default(),
            phy_hulls,
            precomputed_spawn_origins: Some(precomputed),
        }))])
        .expect("apply bsp rescue with precomputed spawns");
    assert_eq!(canonical_map_hash(h_pre.map()), rescued_hash);
}
