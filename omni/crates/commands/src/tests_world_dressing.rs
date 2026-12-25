use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, Entity, Map};

use crate::tests_disp::build_tile_grid;
use crate::{
    ApplyOutcome, BiomeDressingKind, Command, CommandError, DEFAULT_WATER_MATERIAL, History,
    MAX_TANK_ROAD_GRADE_DEG, MIN_TANK_TRACK_BENCH_WIDTH_HU, PropSpraySpec, RoadBenchSpec,
    WaterVolumeSpec, canonical_map_hash, is_water_material,
};

fn check_roundtrip_undo_redo(h0: &History, cmd: &Command) -> (History, ApplyOutcome) {
    let hash0 = canonical_map_hash(h0.map());
    let decoded: Command = serde_json::from_str(&serde_json::to_string(cmd).unwrap()).unwrap();
    assert_eq!(&decoded, cmd);
    let (h1, out) = h0.apply(&[decoded]).unwrap();
    let hash1 = canonical_map_hash(h1.map());
    let undone = h1.undo().unwrap();
    assert_eq!(canonical_map_hash(undone.map()), hash0);
    assert_eq!(canonical_map_hash(undone.redo().unwrap().map()), hash1);
    (h1, out)
}

fn sloped_grid(cols: usize, rows: usize, tile: f64, slope: f64) -> Map {
    let mut map = build_tile_grid(cols, rows, tile, 3);
    for b in &mut map.blocks {
        let disp = Arc::make_mut(b.faces[5].displacement.as_mut().unwrap());
        let (x0, y0) = (disp.start_pos[0], disp.start_pos[1]);
        for r in 0..9 {
            for c in 0..9 {
                let (wx, wy) = (x0 + c as f64 / 8.0 * tile, y0 + r as f64 / 8.0 * tile);
                disp.distances[r * 9 + c] = wx * slope + (wy - tile) * 0.05;
            }
        }
    }
    map
}

fn raw_water_block(id: &str) -> Block {
    let (lo, hi) = (DVec3::new(0.0, 0.0, -64.0), DVec3::new(256.0, 256.0, 0.0));
    let mut b = Block::from_aabb(id, lo, hi, "TOOLS/TOOLSNODRAW").unwrap();
    let top = b.faces.iter_mut().find(|f| f.plane.normal.z > 0.9).unwrap();
    top.material = DEFAULT_WATER_MATERIAL.to_string();
    b
}

fn water_sid(b: &Block) -> u64 {
    b.faces
        .iter()
        .find(|f| f.plane.normal.z > 0.9 && is_water_material(&f.material))
        .unwrap()
        .vmf_side_id
        .unwrap()
}

fn ent<'a>(map: &'a Map, id: &str) -> &'a Entity {
    map.entities.iter().find(|e| e.id == id).unwrap()
}

fn prop_kv<'a>(e: &'a Entity, key: &str) -> Option<&'a str> {
    e.properties.get(key).map(String::as_str)
}

#[test]
fn grade_road_spline_grades_paints_emits_overlays_and_validates() {
    let h0 = History::new(sloped_grid(4, 2, 256.0, 0.25));
    let cmd = Command::GradeRoadSpline {
        spec: RoadBenchSpec {
            control_points: vec![[64.0, 256.0], [512.0, 256.0], [960.0, 256.0]],
            width_hu: MIN_TANK_TRACK_BENCH_WIDTH_HU,
            shoulder_hu: 128.0,
            max_grade_deg: MAX_TANK_ROAD_GRADE_DEG,
            ..RoadBenchSpec::default()
        },
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &cmd);
    assert!(!out.modified_ids.is_empty());
    let overlays: Vec<_> = h1
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "info_overlay")
        .collect();
    assert!(!overlays.is_empty());
    for ov in overlays {
        assert!(out.created_ids.contains(&ov.id));
        assert!(prop_kv(ov, "sides").is_some_and(|s| !s.is_empty()));
    }
    let blocks = &h1.map().blocks;
    assert!(blocks.iter().all(|b| b.faces[5].vmf_side_id.is_some()));
    let max_a = blocks
        .iter()
        .flat_map(|b| b.faces[5].displacement.as_ref().unwrap().alphas.iter())
        .copied()
        .fold(0.0_f32, f32::max);
    assert!(max_a > 150.0);

    let d = RoadBenchSpec::default();
    let pts = vec![[0.0, 0.0], [256.0, 0.0]];
    let bad = [
        RoadBenchSpec {
            control_points: vec![[0.0, 0.0]],
            ..d.clone()
        },
        RoadBenchSpec {
            control_points: vec![[f64::NAN, 0.0], [256.0, 0.0]],
            ..d.clone()
        },
        RoadBenchSpec {
            control_points: pts.clone(),
            width_hu: 0.0,
            ..d.clone()
        },
        RoadBenchSpec {
            control_points: pts.clone(),
            shoulder_hu: -1.0,
            ..d.clone()
        },
        RoadBenchSpec {
            control_points: pts,
            max_grade_deg: 0.0,
            ..d
        },
    ];
    for spec in bad {
        assert!(h0.apply(&[Command::GradeRoadSpline { spec }]).is_err());
    }
}

#[test]
fn spray_props_rejects_banned_models_and_roundtrips_with_undo() {
    let h0 = History::new(sloped_grid(3, 3, 256.0, 0.12));
    let cmd = Command::SprayProps {
        spec: PropSpraySpec {
            center: [384.0, 384.0],
            radius_hu: 300.0,
            spacing_hu: 128.0,
            seed: 99,
            biome: BiomeDressingKind::Alpine,
            max_props: 12,
            ..PropSpraySpec::default()
        },
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &cmd);
    assert!(!out.created_ids.is_empty());
    assert_eq!(h1.map().entities.len(), out.created_ids.len());
    for prop in &h1.map().entities {
        assert_eq!(prop.classname, "prop_static");
        assert!(prop_kv(prop, "fademindist").is_some());
        assert!(prop_kv(prop, "fademaxdist").is_some());
        assert!(out.created_ids.contains(&prop.id));
    }
    for (model, skin) in [
        ("models/lighttree04a.mdl", 0),
        ("models/canyonrocks/rockcliff_cluster02a.mdl", 0),
    ] {
        let spec = PropSpraySpec {
            center: [384.0, 384.0],
            radius_hu: 256.0,
            spacing_hu: 128.0,
            custom_model: Some(model.to_string()),
            custom_skin: skin,
            ..PropSpraySpec::default()
        };
        let err = h0.apply(&[Command::SprayProps { spec }]).unwrap_err();
        assert!(matches!(err, CommandError::InvalidArgument { .. }));
    }
    let def = PropSpraySpec::default();
    for spec in [
        PropSpraySpec {
            radius_hu: -10.0,
            ..def.clone()
        },
        PropSpraySpec {
            min_z: Some(100.0),
            max_z: Some(50.0),
            ..def
        },
    ] {
        assert!(h0.apply(&[Command::SprayProps { spec }]).is_err());
    }
}

#[test]
fn apply_batch_prop_fades_supports_defaults_targeting_and_undo() {
    let default_cmd: Command = serde_json::from_str(r#"{"cmd":"apply_batch_prop_fades"}"#).unwrap();
    let expected = Command::ApplyBatchPropFades {
        targets: Vec::new(),
        snap_to_terrain: true,
        align_to_normal: false,
        apply_four_tier_fades: true,
    };
    assert_eq!(default_cmd, expected);

    let mut map = sloped_grid(2, 2, 256.0, 0.15);
    let pine = "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl";
    map.entities.push(
        Entity::point("p_tree", "prop_static")
            .with_name("pine_one")
            .with_property("model", pine)
            .with_property("origin", "256 256 400"),
    );
    map.entities.push(
        Entity::point("p_rock", "prop_static")
            .with_property("model", "models/common/props_foliage/lake/rocklarge_a.mdl")
            .with_property("origin", "320 320 400"),
    );
    let h0 = History::new(map);
    let targeted = Command::ApplyBatchPropFades {
        targets: vec!["pine_one".to_string()],
        snap_to_terrain: true,
        align_to_normal: false,
        apply_four_tier_fades: true,
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &targeted);
    assert_eq!(out.modified_ids, vec!["p_tree".to_string()]);
    let p_tree = ent(h1.map(), "p_tree");
    assert!(p_tree.origin().unwrap().z < 100.0);
    assert_eq!(prop_kv(p_tree, "disableselfshadowing"), Some("1"));
    assert_eq!(prop_kv(p_tree, "ignorenormals"), Some("1"));
    assert!(prop_kv(p_tree, "fademindist").is_some());
    assert_eq!(ent(h1.map(), "p_rock").origin().unwrap().z, 400.0);

    let (h2, out_all) = check_roundtrip_undo_redo(&h1, &default_cmd);
    assert_eq!(out_all.modified_ids, vec!["p_rock".to_string()]);
    assert!(ent(h2.map(), "p_rock").origin().unwrap().z < 120.0);
    let block_target = Command::ApplyBatchPropFades {
        targets: vec!["t_00_00".to_string()],
        snap_to_terrain: true,
        align_to_normal: false,
        apply_four_tier_fades: true,
    };
    assert!(h0.apply(&[block_target]).is_err());
}

#[test]
fn dress_base_area_supports_defaults_and_undo() {
    let default_cmd: Command = serde_json::from_str(r#"{"cmd":"dress_base_area"}"#).unwrap();
    assert_eq!(
        default_cmd,
        Command::DressBaseArea {
            center_xy: None,
            seed: 42
        }
    );
    let mut map = Map::new();
    map.entities
        .push(Entity::point("cmd_be", "emp_imp_commander").with_property("origin", "512 512 0"));
    let h0 = History::new(map);
    let (h1, out) = check_roundtrip_undo_redo(&h0, &default_cmd);
    let props = h1
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "prop_static")
        .count();
    assert_eq!((out.created_ids.len(), props), (8, 8));
    let bad = Command::DressBaseArea {
        center_xy: Some([f64::NAN, 0.0]),
        seed: 42,
    };
    assert!(h0.apply(&[bad]).is_err());
}

#[test]
fn create_water_volume_and_bind_water_cubemaps_bind_sides_idempotently_and_undo() {
    let bind_cmd: Command = serde_json::from_str(r#"{"cmd":"bind_water_cubemaps"}"#).unwrap();
    assert_eq!(bind_cmd, Command::BindWaterCubemaps);
    let mut map = build_tile_grid(2, 2, 256.0, 3);
    for b in &mut map.blocks {
        Arc::make_mut(b.faces[5].displacement.as_mut().unwrap())
            .distances
            .fill(-48.0);
    }
    let h0 = History::new(map);
    let water_cmd = Command::CreateWaterVolume {
        spec: WaterVolumeSpec {
            name: Some("oasis".to_string()),
            min_xy: [64.0, 64.0],
            max_xy: [448.0, 448.0],
            water_z: -16.0,
            bottom_z: -96.0,
            water_material: DEFAULT_WATER_MATERIAL.to_string(),
            blend_shoreline_alpha: true,
            emit_shoreline_overlays: true,
            bind_cubemaps: true,
        },
    };
    let (h1, out1) = check_roundtrip_undo_redo(&h0, &water_cmd);
    let wb = h1
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("oasis"))
        .unwrap();
    let sid = water_sid(wb).to_string();
    assert!(out1.created_ids.contains(&wb.id));
    assert!(
        h1.map()
            .entities
            .iter()
            .any(|e| e.classname == "water_lod_control")
    );
    let cm = h1
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_cubemap")
        .unwrap();
    assert_eq!(prop_kv(cm, "sides"), Some(sid.as_str()));
    let bad_water = Command::CreateWaterVolume {
        spec: WaterVolumeSpec {
            name: None,
            min_xy: [100.0, 0.0],
            max_xy: [50.0, 100.0],
            water_z: 0.0,
            bottom_z: -32.0,
            water_material: DEFAULT_WATER_MATERIAL.to_string(),
            blend_shoreline_alpha: false,
            emit_shoreline_overlays: false,
            bind_cubemaps: false,
        },
    };
    assert!(h0.apply(&[bad_water]).is_err());

    let mut raw_map = Map::new();
    raw_map.blocks.push(raw_water_block("raw_water"));
    let (h_bound, out_b1) =
        check_roundtrip_undo_redo(&History::new(raw_map), &Command::BindWaterCubemaps);
    let sid2 = water_sid(&h_bound.map().blocks[0]).to_string();
    assert_eq!(out_b1.created_ids.len(), 1);
    assert!(out_b1.modified_ids.contains(&"raw_water".to_string()));
    assert_eq!(
        prop_kv(&h_bound.map().entities[0], "sides"),
        Some(sid2.as_str())
    );
    let (_, out_b2) = h_bound.apply(&[Command::BindWaterCubemaps]).unwrap();
    assert!(out_b2.created_ids.is_empty() && out_b2.modified_ids.is_empty());

    let mut reuse_map = Map::new();
    reuse_map.blocks.push(raw_water_block("reuse_water"));
    reuse_map
        .entities
        .push(Entity::point("near_cm", "env_cubemap").with_property("origin", "128 128 64"));
    let (h_reused, out_r) =
        check_roundtrip_undo_redo(&History::new(reuse_map), &Command::BindWaterCubemaps);
    let sid3 = water_sid(&h_reused.map().blocks[0]).to_string();
    assert!(out_r.created_ids.is_empty());
    assert!(
        out_r.modified_ids.contains(&"near_cm".to_string())
            && out_r.modified_ids.contains(&"reuse_water".to_string())
    );
    assert_eq!(
        prop_kv(&h_reused.map().entities[0], "sides"),
        Some(sid3.as_str())
    );

    let mut brush_water_map = Map::new();
    brush_water_map.entities.push(Entity::brush(
        "water_ent",
        "func_water_analog",
        vec![raw_water_block("water_ent_b")],
    ));
    let (h_bw, out_bw) =
        check_roundtrip_undo_redo(&History::new(brush_water_map), &Command::BindWaterCubemaps);
    assert_eq!(out_bw.created_ids.len(), 1);
    assert!(out_bw.modified_ids.contains(&"water_ent".to_string()));
    let sid4 = water_sid(&ent(h_bw.map(), "water_ent").blocks[0]).to_string();
    assert_eq!(
        prop_kv(ent(h_bw.map(), &out_bw.created_ids[0]), "sides"),
        Some(sid4.as_str())
    );
}

#[test]
fn grade_road_spline_clears_roadbed_foliage_regrounds_shoulders_and_undoes() {
    let mut map = sloped_grid(4, 3, 256.0, 0.25);
    let pine = "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl";
    map.entities.push(
        Entity::point("road_tree", "prop_static")
            .with_property("model", pine)
            .with_property("origin", "512 256 128"),
    );
    map.entities.push(
        Entity::point("shoulder_tree", "prop_static")
            .with_property("model", pine)
            .with_property("origin", "512 528 600"),
    );
    map.entities.push(
        Entity::point("manmade_barrier", "prop_static")
            .with_property("model", "models/props_c17/concrete_barrier001a.mdl")
            .with_property("origin", "512 256 128"),
    );
    let h0 = History::new(map);
    let cmd = Command::GradeRoadSpline {
        spec: RoadBenchSpec {
            control_points: vec![[64.0, 256.0], [512.0, 256.0], [960.0, 256.0]],
            width_hu: MIN_TANK_TRACK_BENCH_WIDTH_HU,
            shoulder_hu: 128.0,
            max_grade_deg: MAX_TANK_ROAD_GRADE_DEG,
            ..RoadBenchSpec::default()
        },
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &cmd);
    assert!(out.deleted_ids.contains(&"road_tree".to_string()));
    assert!(!h1.map().entities.iter().any(|e| e.id == "road_tree"));
    assert!(h1.map().entities.iter().any(|e| e.id == "manmade_barrier"));
    let shoulder = ent(h1.map(), "shoulder_tree");
    assert!(
        shoulder.origin().unwrap().z < 300.0,
        "shoulder tree should be re-grounded onto the graded shoulder"
    );
}

#[test]
fn create_water_volume_clears_submerged_trees_preserves_rocks_and_undoes() {
    let mut map = build_tile_grid(2, 2, 256.0, 3);
    for b in &mut map.blocks {
        Arc::make_mut(b.faces[5].displacement.as_mut().unwrap())
            .distances
            .fill(-48.0);
    }
    map.entities.push(
        Entity::point("drowned_pine", "prop_static")
            .with_property(
                "model",
                "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl",
            )
            .with_property("origin", "256 256 -48"),
    );
    map.entities.push(
        Entity::point("bank_pine", "prop_static")
            .with_property(
                "model",
                "models/custom/rappe/props_foliage/trees/rappe_pine01.mdl",
            )
            .with_property("origin", "256 256 16"),
    );
    map.entities.push(
        Entity::point("riverbed_rock", "prop_static")
            .with_property("model", "models/common/props_foliage/lake/rocklarge_a.mdl")
            .with_property("origin", "300 300 -48"),
    );
    let h0 = History::new(map);
    let cmd = Command::CreateWaterVolume {
        spec: WaterVolumeSpec {
            name: Some("river_pool".to_string()),
            min_xy: [64.0, 64.0],
            max_xy: [448.0, 448.0],
            water_z: -16.0,
            bottom_z: -96.0,
            water_material: DEFAULT_WATER_MATERIAL.to_string(),
            blend_shoreline_alpha: true,
            emit_shoreline_overlays: false,
            bind_cubemaps: true,
        },
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &cmd);
    assert!(out.deleted_ids.contains(&"drowned_pine".to_string()));
    assert!(!h1.map().entities.iter().any(|e| e.id == "drowned_pine"));
    assert!(h1.map().entities.iter().any(|e| e.id == "bank_pine"));
    assert!(h1.map().entities.iter().any(|e| e.id == "riverbed_rock"));
}

#[test]
fn grade_road_spline_keeps_adjacent_structure_stairs_clear_of_terrain() {
    use omni_map::sample_displacement_height_at;

    let mut map = build_tile_grid(4, 4, 256.0, 3);
    // Place an outpost stair step sitting at z = 0..8 right beside the road corridor.
    map.blocks.push(
        Block::from_aabb(
            "outpost_stair_step1",
            DVec3::new(128.0, 224.0, 0.0),
            DVec3::new(256.0, 288.0, 8.0),
            "CONCRETE/CONCRETEFLOOR001A",
        )
        .unwrap(),
    );
    // Elevate terrain outside the stairs so grading the road tries to pull the shoulder up to z=32.
    for blk in map
        .blocks
        .iter_mut()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    {
        for f in &mut blk.faces {
            if let Some(d) = f.displacement.as_mut() {
                let g = std::sync::Arc::make_mut(d);
                for dist in &mut g.distances {
                    *dist = 32.0;
                }
            }
        }
    }
    let h0 = History::new(map);
    let cmd = Command::GradeRoadSpline {
        spec: RoadBenchSpec {
            control_points: vec![[384.0, 64.0], [384.0, 448.0]],
            width_hu: 384.0,
            shoulder_hu: 256.0,
            max_grade_deg: 24.0,
            paint_road_alpha: false,
            emit_road_overlays: false,
            overlay_material: None,
            emit_cliff_overlays: false,
            cliff_overlay_material: None,
        },
    };
    let (h1, _) = check_roundtrip_undo_redo(&h0, &cmd);
    let z_at_step = sample_displacement_height_at(&h1.map().blocks, 256.0, 256.0, None)
        .expect("displacement height at stair edge");
    assert!(
        z_at_step <= 0.5,
        "road shoulder must not push terrain into stair step z=0..8 (got z={z_at_step:.2})"
    );
}
