//! Integration tests for Phase 7, Paket 7.1a (`omni-map`):
//! Schema v1 `.mprefab` manifests, path-budget rules, opening-preserving 16-HU blockout
//! VIS sealers, and 3-way `.glb` VPhysics collision validation.

use glam::DVec3;
use omni_map::{
    Block, BlockoutSealerMode, ERR_CONCAVE_HULL, ERR_HULL_LIMIT, ERR_OPEN_HULL, ExplicitHullMesh,
    GlbCollisionMode, GlbNodeRole, GlbScalePreset, MAX_GLB_ASSET_ID_LEN,
    MAX_STUDIOHDR_MODELNAME_LEN, MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_PATH_KEY,
    MPREFAB_ROLE_KEY, MPREFAB_ROLE_VIS_SEALER, MPREFAB_SCHEMA_VERSION, MPREFAB_SHA256_KEY, Map,
    MprefabManifest, MprefabPlacementConfig, WARN_AUTO_CONVEX_CONCAVE, build_mprefab_placement,
    classify_glb_node_name, compute_blockout_bounds_and_anchor_hu, convert_block_to_sealer,
    derive_glb_asset_id, is_block_on_structural_grid, normalize_mprefab_posix_path,
    plan_blockout_replace, validate_glb_collision, validate_glb_model_path_budget,
    validate_mprefab_asset_id,
};

fn sample_real_manifest_json() -> &'static str {
    r#"{
  "schema_version": 1,
  "asset_id": "alpine_aircraft_factory_gate_01",
  "kind": "prefab",
  "scale": { "mode": "metric", "hu_per_blender_unit": 39.3700787 },
  "bounds_hu": { "min": [-320.0, -640.0, -48.0], "max": [240.0, 640.0, 784.0], "size": [560.0, 1280.0, 832.0] },
  "size_comparison": { "soldier_height_hu": 72.0 },
  "ground_origin_hu": [0.0, 0.0, 0.0],
  "model_path": "models/mapire_custom/alpine_aircraft_factory_gate_01/alpine_aircraft_factory_gate_01.mdl",
  "surfaceprop": "concrete",
  "geometry": { "triangle_count": 6674, "lod0_vertices": 10159, "material_count": 2, "mdl_version": 48, "mdl_checksum": 1800246306 },
  "collision": { "mode": "concave", "solid_count": 12, "auto_generated": false, "phy_concave_flag": true, "surfaceprop": "concrete" },
  "materials": ["materials/models/mapire_custom/alpine_aircraft_factory_gate_01/struct.vmt"],
  "pak_files": ["models/mapire_custom/alpine_aircraft_factory_gate_01/alpine_aircraft_factory_gate_01.mdl"],
  "vis_blockers": [
    { "name": "vis_bastion_north", "material": "tools/toolsnodraw", "min_hu": [-144.0, 432.0, 16.0], "max_hu": [112.0, 608.0, 528.0], "size_hu": [256.0, 176.0, 512.0] }
  ],
  "zones": [
    { "name": "comm_restrict_roof", "zone_type": "comm_restrict", "min_hu": [-320.0, -640.0, 420.0], "max_hu": [168.0, 640.0, 816.0] },
    { "name": "clip_gate_lip", "zone_type": "player_clip", "min_hu": [-32.0, -64.0, 0.0], "max_hu": [32.0, 64.0, 64.0] },
    { "name": "avoid_corner", "zone_type": "nav_avoid", "min_hu": [0.0, 0.0, 0.0], "max_hu": [64.0, 64.0, 128.0] }
  ],
  "preview": "preview.png"
}"#
}

fn compact_manifest() -> MprefabManifest {
    serde_json::from_str(
        r#"{
  "schema_version": 1,
  "asset_id": "nf_bunker_01",
  "kind": "prefab",
  "scale": { "mode": "source_52", "hu_per_blender_unit": 52.4934383 },
  "bounds_hu": { "min": [-192.0, -64.0, 0.0], "max": [192.0, 64.0, 256.0], "size": [384.0, 128.0, 256.0] },
  "ground_origin_hu": [0.0, 0.0, 0.0],
  "model_path": "models/mapire_custom/nf_bunker_01/nf_bunker_01.mdl",
  "surfaceprop": "concrete",
  "collision": { "mode": "concave", "solid_count": 3, "auto_generated": false, "phy_concave_flag": true, "surfaceprop": "concrete" },
  "vis_blockers": [
    { "name": "vis_core", "min_hu": [-160.0, -48.0, 0.0], "max_hu": [160.0, 48.0, 224.0] }
  ],
  "zones": [
    { "name": "roof_nobuild", "zone_type": "comm_restrict", "min_hu": [-192.0, -64.0, 224.0], "max_hu": [192.0, 64.0, 288.0] }
  ],
  "source_sha256": "deadbeef"
}"#,
    )
    .expect("valid compact manifest")
}

fn box_mesh(name: &str, lo: [f64; 3], hi: [f64; 3]) -> ExplicitHullMesh {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    ExplicitHullMesh {
        node_name: name.to_owned(),
        vertices_hu: vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        triangles: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    }
}

fn append_box(verts: &mut Vec<[f64; 3]>, tris: &mut Vec<[u32; 3]>, lo: [f64; 3], hi: [f64; 3]) {
    let base = verts.len() as u32;
    let m = box_mesh("tmp", lo, hi);
    verts.extend(m.vertices_hu);
    tris.extend(
        m.triangles
            .into_iter()
            .map(|[a, b, c]| [a + base, b + base, c + base]),
    );
}

#[test]
fn real_schema_v1_manifest_roundtrips_and_emits_placement() {
    let manifest: MprefabManifest =
        serde_json::from_str(sample_real_manifest_json()).expect("parse real manifest");
    assert_eq!(manifest.schema_version, MPREFAB_SCHEMA_VERSION);
    assert_eq!(manifest.asset_id, "alpine_aircraft_factory_gate_01");
    assert_eq!(manifest.collision.solid_count, 12);
    assert!(manifest.collision.phy_concave_flag);
    assert_eq!(manifest.vis_blockers.len(), 1);
    assert_eq!(manifest.zones.len(), 3);

    let reserialized = serde_json::to_string(&manifest).expect("canonical JSON serialize");
    let reparsed: MprefabManifest =
        serde_json::from_str(&reserialized).expect("reparse canonical JSON");
    assert_eq!(reparsed, manifest);

    let cfg = MprefabPlacementConfig {
        origin_hu: [1024.0, 2048.0, 64.0],
        yaw_deg: 0.0,
        scale: 1.0,
        emit_vis_blockers: true,
        emit_zones: true,
        bundle_path_hint: "dist/alpine.mprefab".to_owned(),
    };
    let placed = build_mprefab_placement(&manifest, "mp_001", &cfg, Some("abc123"))
        .expect("build placement");
    assert_eq!(placed.prop_entity.classname, "prop_static");
    assert_eq!(
        placed.prop_entity.properties[MPREFAB_ID_KEY],
        manifest.asset_id
    );
    assert_eq!(placed.prop_entity.properties[MPREFAB_INST_KEY], "mp_001");
    assert_eq!(placed.prop_entity.properties[MPREFAB_SHA256_KEY], "abc123");
    assert_eq!(
        placed.prop_entity.properties[MPREFAB_PATH_KEY],
        "dist/alpine.mprefab"
    );
    assert_eq!(placed.prop_entity.properties["solid"], "6");
    assert_eq!(placed.vis_blocks.len(), 1);
    assert!(is_block_on_structural_grid(&placed.vis_blocks[0], 16));
    assert_eq!(placed.zone_entities.len(), 3);
    assert_eq!(placed.zone_entities[0].classname, "emp_comm_restrict");
    assert_eq!(
        placed.zone_entities[0].properties[MPREFAB_INST_KEY],
        "mp_001"
    );
    assert_eq!(placed.zone_entities[2].classname, "func_nav_avoid");
}

#[test]
fn path_budget_scale_presets_and_node_roles() {
    assert!((GlbScalePreset::Source52.hu_per_meter() - 52.4934383).abs() < 1e-6);
    assert!((GlbScalePreset::Metric.hu_per_meter() - 39.3700787).abs() < 1e-6);
    assert_eq!(GlbScalePreset::Grid48.preset_key(), "grid48");
    assert_eq!(GlbScalePreset::Custom(32.0).hu_per_meter(), 32.0);
    assert_eq!(MAX_GLB_ASSET_ID_LEN, 18);

    let short = derive_glb_asset_id("assets/My-Bunker 01.glb").expect("derive short");
    assert_eq!(short, "my_bunker_01");
    assert!(validate_glb_model_path_budget(&short).unwrap().len() <= MAX_STUDIOHDR_MODELNAME_LEN);

    let long = derive_glb_asset_id("extremely_long_industrial_hangar_gate_prefab_v2.glb")
        .expect("derive long");
    assert!(long.len() <= MAX_GLB_ASSET_ID_LEN);
    assert_eq!(
        long,
        derive_glb_asset_id("extremely_long_industrial_hangar_gate_prefab_v2.glb").unwrap()
    );
    assert!(validate_glb_model_path_budget("alpine_aircraft_factory_gate_01").is_err());
    assert!(validate_mprefab_asset_id("Bad-ID").is_err());
    assert!(normalize_mprefab_posix_path("models\\foo.mdl").is_err());
    assert!(normalize_mprefab_posix_path("models/Foo.mdl").is_err());

    assert_eq!(
        classify_glb_node_name("UCX_wall_01"),
        GlbNodeRole::Collision
    );
    assert_eq!(
        classify_glb_node_name("VIS_main_wall"),
        GlbNodeRole::VisBlocker
    );
    assert_eq!(
        classify_glb_node_name("PLAYERCLIP_ramp"),
        GlbNodeRole::Zone("player_clip".to_owned())
    );
    assert_eq!(
        classify_glb_node_name("ZONE_NAV_AVOID_corner"),
        GlbNodeRole::Zone("nav_avoid".to_owned())
    );
    assert_eq!(classify_glb_node_name("bunker_mesh"), GlbNodeRole::Visual);
}

#[test]
fn opening_preserving_doorway_bunker_converts_to_16hu_vis_sealers() {
    let mut map = Map::new();
    let wall_l = Block::from_aabb(
        "wall_l",
        DVec3::new(-192.0, -48.0, 0.0),
        DVec3::new(-64.0, 48.0, 256.0),
        "BRICK/WALL",
    )
    .unwrap();
    let wall_r = Block::from_aabb(
        "wall_r",
        DVec3::new(64.0, -48.0, 0.0),
        DVec3::new(192.0, 48.0, 256.0),
        "BRICK/WALL",
    )
    .unwrap();
    let lintel = Block::from_aabb(
        "lintel",
        DVec3::new(-192.0, -48.0, 160.0),
        DVec3::new(192.0, 48.0, 256.0),
        "BRICK/WALL",
    )
    .unwrap();
    let trim = Block::from_aabb(
        "trim_thin",
        DVec3::new(-192.0, -56.0, 0.0),
        DVec3::new(192.0, -48.0, 24.0),
        "METAL/TRIM",
    )
    .unwrap();
    let (bmin, bmax, anchor) =
        compute_blockout_bounds_and_anchor_hu(&[&wall_l, &wall_r, &lintel, &trim]).unwrap();
    assert_eq!(bmin, [-192.0, -56.0, 0.0]);
    assert_eq!(bmax, [192.0, 48.0, 256.0]);
    assert_eq!(anchor, [0.0, -4.0, 0.0]);

    map.blocks
        .extend([wall_l.clone(), wall_r.clone(), lintel.clone(), trim.clone()]);
    let ids = vec![
        "wall_l".to_owned(),
        "wall_r".to_owned(),
        "lintel".to_owned(),
        "trim_thin".to_owned(),
    ];
    let mut next_id = 0usize;
    let plan = plan_blockout_replace(
        &map,
        &ids,
        &compact_manifest(),
        Some("sha256abc"),
        BlockoutSealerMode::WorldspawnVisNodraw,
        16.0,
        0.0,
        1.0,
        "dist/nf_bunker_01.mprefab",
        "mp_010",
        || {
            next_id += 1;
            format!("sealer_{next_id}")
        },
    )
    .expect("plan replace");

    assert!(
        plan.placement.vis_blocks.is_empty(),
        "duplicate manifest VIS blockers suppressed"
    );
    assert_eq!(plan.pruned_thin_block_ids, vec!["trim_thin"]);
    assert_eq!(plan.sealer_blocks.len(), 3);

    let origs = [&wall_l, &wall_r, &lintel];
    for (sealer, orig) in plan.sealer_blocks.iter().zip(origs) {
        let sb = sealer.bounds().unwrap();
        let ob = orig.bounds().unwrap();
        assert!(is_block_on_structural_grid(sealer, 16));
        assert!(sb.min.x >= ob.min.x && sb.max.x <= ob.max.x);
        assert!(sb.min.y >= ob.min.y && sb.max.y <= ob.max.y);
        assert!(sb.min.z >= ob.min.z && sb.max.z <= ob.max.z);
        assert!(
            sealer
                .faces
                .iter()
                .all(|f| f.material == "TOOLS/TOOLSNODRAW")
        );
        let role = sealer
            .editor_meta
            .as_ref()
            .unwrap()
            .extra_properties
            .get(MPREFAB_ROLE_KEY)
            .unwrap();
        assert_eq!(role, MPREFAB_ROLE_VIS_SEALER);
        // Verify central doorway x in (-64, 64), z < 160 stays completely open.
        if sealer.id != "sealer_3" {
            assert!(sb.max.x <= -64.0 || sb.min.x >= 64.0);
        } else {
            assert!(sb.min.z >= 160.0);
        }
    }

    let pc =
        convert_block_to_sealer(&wall_l, BlockoutSealerMode::PlayerclipCore, 16.0, "pc_1").unwrap();
    assert!(is_block_on_structural_grid(&pc, 8));
    assert!(
        pc.faces
            .iter()
            .all(|f| f.material == "TOOLS/TOOLSPLAYERCLIP")
    );
    assert!(
        convert_block_to_sealer(&wall_l, BlockoutSealerMode::RemoveBlockout, 16.0, "rm").is_none()
    );

    let rem_plan = plan_blockout_replace(
        &map,
        &ids,
        &compact_manifest(),
        None,
        BlockoutSealerMode::RemoveBlockout,
        16.0,
        0.0,
        1.0,
        "",
        "mp_011",
        || "unused".to_owned(),
    )
    .expect("remove plan");
    assert!(rem_plan.sealer_blocks.is_empty());
    assert_eq!(rem_plan.removed_block_ids.len(), 4);
    assert_eq!(rem_plan.placement.vis_blocks.len(), 1);
}

#[test]
fn three_way_collision_validator_handles_valid_concave_open_limit_and_arch() {
    let h1 = box_mesh("UCX_left", [-128.0, -32.0, 0.0], [-64.0, 32.0, 192.0]);
    let h2 = box_mesh("UCX_right", [64.0, -32.0, 0.0], [128.0, 32.0, 192.0]);
    let ok = validate_glb_collision(&[], &[], &[h1.clone(), h2], GlbCollisionMode::ExplicitHulls)
        .expect("two valid convex boxes pass");
    assert_eq!(ok.solid_count, 2);
    assert_eq!(ok.resolved_mode, "concave");
    assert!(!ok.auto_generated);

    // Concave L-shape extruded along Z in [0, 64] (reflex corner at (32, 32)).
    let l_pts = [
        [0.0, 0.0],
        [64.0, 0.0],
        [64.0, 32.0],
        [32.0, 32.0],
        [32.0, 64.0],
        [0.0, 64.0],
    ];
    let mut lv = Vec::new();
    for z in [0.0, 64.0] {
        for [x, y] in l_pts {
            lv.push([x, y, z]);
        }
    }
    let mut lt = vec![
        [0, 2, 1],
        [0, 3, 2],
        [0, 5, 3],
        [5, 4, 3], // bottom (CCW viewed from -Z => outward -Z)
        [6, 7, 8],
        [6, 8, 9],
        [6, 9, 11],
        [11, 9, 10], // top
    ];
    for i in 0..6u32 {
        let j = (i + 1) % 6;
        lt.push([i, j, j + 6]);
        lt.push([i, j + 6, i + 6]);
    }
    let l_hull = ExplicitHullMesh {
        node_name: "UCX_concave_L".to_owned(),
        vertices_hu: lv,
        triangles: lt,
    };
    let err = validate_glb_collision(&[], &[], &[l_hull], GlbCollisionMode::ExplicitHulls)
        .expect_err("concave L must fail");
    assert_eq!(err.code, ERR_CONCAVE_HULL);
    assert_eq!(err.issues[0].node_name, "UCX_concave_L");

    // Open mesh (missing one face).
    let mut open_box = box_mesh("UCX_open", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]);
    open_box.triangles.pop();
    let err = validate_glb_collision(&[], &[], &[open_box], GlbCollisionMode::ExplicitHulls)
        .expect_err("open box must fail");
    assert_eq!(err.code, ERR_OPEN_HULL);
    assert_eq!(err.issues[0].node_name, "UCX_open");

    // > 32 explicit hulls rejected.
    let too_many: Vec<ExplicitHullMesh> = (0..33)
        .map(|i| {
            let x = (i as f64) * 80.0;
            box_mesh(
                &format!("UCX_part_{i:02}"),
                [x, 0.0, 0.0],
                [x + 32.0, 32.0, 32.0],
            )
        })
        .collect();
    let err = validate_glb_collision(&[], &[], &too_many, GlbCollisionMode::ExplicitHulls)
        .expect_err("33 hulls exceed limit");
    assert_eq!(err.code, ERR_HULL_LIMIT);
    assert_eq!(err.issues[0].node_name, "UCX_part_32");

    // AutoConvex on hollow arch produces closed convex hull + emits warning.
    let (mut av, mut at) = (Vec::new(), Vec::new());
    append_box(&mut av, &mut at, [-128.0, -32.0, 0.0], [-64.0, 32.0, 192.0]);
    append_box(&mut av, &mut at, [64.0, -32.0, 0.0], [128.0, 32.0, 192.0]);
    append_box(&mut av, &mut at, [-64.0, -32.0, 128.0], [64.0, 32.0, 192.0]);
    let auto_res = validate_glb_collision(&av, &at, &[], GlbCollisionMode::Auto)
        .expect("auto convex succeeds with warning");
    assert!(auto_res.auto_generated);
    assert_eq!(auto_res.solid_count, 1);
    assert!(!auto_res.warnings.is_empty());
    assert_eq!(auto_res.warnings[0].code, WARN_AUTO_CONVEX_CONCAVE);
    assert!(auto_res.concavity.as_ref().unwrap().has_hollow_opening);

    // Nonsolid & ClipBrushes emit 0 hulls.
    let ns = validate_glb_collision(&av, &at, &[h1], GlbCollisionMode::Nonsolid).unwrap();
    assert_eq!(ns.solid_count, 0);
    assert!(ns.hulls.is_empty());
}
