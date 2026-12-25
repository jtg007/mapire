use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, DisplacementGrid, Entity, IoConnection, Map, MapZoneKind, MapZoneTeam, SymmetryMode,
    SymmetrySourceSide, build_zone_entity_keyvalues, classify_block_zone_kind,
    classify_entity_zone_kind, map_zone_spec, measure_map_symmetry,
};

use crate::{ApplyOutcome, Command, CommandError, History, canonical_map_hash};

fn check_undo_redo(h0: &History, cmd: &Command) -> (History, ApplyOutcome) {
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

fn on16(v: f64) -> bool {
    (v - (v / 16.0).round() * 16.0).abs() < 1e-6
}

fn bx(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn prop<'a>(ent: &'a Entity, k: &str) -> Option<&'a str> {
    ent.properties.get(k).map(String::as_str)
}

fn build_be_base_map() -> Map {
    let mut map = Map::new();
    map.blocks.push(bx(
        "starter_floor",
        [-4096.0, -4096.0, -64.0],
        [4096.0, 4096.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    let sky = "TOOLS/TOOLSSKYBOX";
    map.blocks.push(bx(
        "sw",
        [-4160.0, -4160.0, -64.0],
        [-4096.0, 4160.0, 1024.0],
        sky,
    ));
    map.blocks.push(bx(
        "se",
        [4096.0, -4160.0, -64.0],
        [4160.0, 4160.0, 1024.0],
        sky,
    ));
    map.blocks.push(bx(
        "bunk",
        [-1600.0, -128.0, 0.0],
        [-1344.0, 128.0, 128.0],
        "CONCRETE/W",
    ));

    let mut disp = bx(
        "mound",
        [-2048.0, 256.0, -64.0],
        [-1536.0, 768.0, 0.0],
        "NATURE/G",
    );
    let mut grid = DisplacementGrid::flat(2, [-2048.0, 256.0, 0.0]).unwrap();
    let center_i = grid.idx(2, 2);
    grid.distances[center_i] = 48.0;
    disp.faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .displacement = Some(Arc::new(grid));
    map.blocks.push(disp);

    let singletons = [
        "emp_info_params",
        "light_environment",
        "env_fog_controller",
        "emp_info_map_overview",
        "sky_camera",
        "shadow_control",
        "env_tonemap_controller",
        "water_lod_control",
    ];
    for (i, cls) in singletons.into_iter().enumerate() {
        let org = format!("0 0 {}", 512 + i * 16);
        map.entities
            .push(Entity::point(format!("s{i}"), cls).with_property("origin", org));
    }
    for (id, cls, org) in [
        ("cmd", "emp_imp_commander", "-2000 0 16"),
        ("rax", "emp_building_imp_barracks", "-1800 -320 0"),
        ("ref", "emp_building_imp_refinery", "-1800 320 0"),
        ("spn", "emp_info_player_imp", "-1900 128 32"),
    ] {
        map.entities.push(
            Entity::point(id, cls)
                .with_property("origin", org)
                .with_property("angles", "0 0 0"),
        );
    }
    map.entities.push(
        Entity::point("prp", "prop_static")
            .with_property("origin", "-1700 -192 0")
            .with_property("model", "models/imperial/buildings/imp_wall1.mdl")
            .with_property("angles", "0 30 0"),
    );
    let door = bx(
        "db",
        [-1408.0, -64.0, 0.0],
        [-1392.0, 64.0, 112.0],
        "METAL/D",
    );
    map.entities.push(
        Entity::brush("de", "func_door", vec![door])
            .with_name("be_gate")
            .with_property("targetname", "be_gate")
            .with_property("movedir", "0 90 0"),
    );
    let mut btn = Entity::point("be", "func_button")
        .with_name("be_btn")
        .with_property("origin", "-1440 -96 48")
        .with_property("targetname", "be_btn")
        .with_property("target", "be_gate");
    btn.connections.push(IoConnection {
        output: "OnPressed".into(),
        target: "be_gate".into(),
        input: "Open".into(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    });
    map.entities.push(btn);
    map.entities.push(
        Entity::point("ov", "info_overlay")
            .with_property("origin", "-1600 0 64")
            .with_property("BasisOrigin", "-1600 0 64")
            .with_property("BasisNormal", "0 0 1")
            .with_property("BasisU", "1 0 0")
            .with_property("BasisV", "0 1 0")
            .with_property("uv0", "-32 -32 0")
            .with_property("sides", "12 13"),
    );
    let cap_b = bx(
        "cb",
        [-1280.0, -256.0, 0.0],
        [-1152.0, -128.0, 128.0],
        "TOOLS/TOOLSTRIGGER",
    );
    map.entities.push(
        Entity::brush("cp", "emp_cap_point", vec![cap_b])
            .with_property("teamOwner", "1")
            .with_property("canNFCap", "1")
            .with_property("canImpCap", "0"),
    );
    for (id, kind, y) in [
        ("eng", MapZoneKind::EngRestrict, 128.0),
        ("nav", MapZoneKind::NavAvoid, -448.0),
        ("hrt", MapZoneKind::TriggerHurt, 320.0),
    ] {
        let sp = map_zone_spec(kind);
        let b = bx(
            &format!("{id}b"),
            [-1280.0, y, 0.0],
            [-1152.0, y + 128.0, 128.0],
            sp.brush_material,
        );
        let mut e = Entity::brush(id, sp.classname.unwrap(), vec![b]);
        e.properties = build_zone_entity_keyvalues(kind, MapZoneTeam::Be, 50, "tank");
        map.entities.push(e);
    }
    map
}

#[test]
fn place_all_13_zones_box_and_concave_polygon_with_undo_redo() {
    let l_poly = vec![
        [0.0, 0.0],
        [256.0, 0.0],
        [256.0, 128.0],
        [128.0, 128.0],
        [128.0, 256.0],
        [0.0, 256.0],
    ];
    let mut h = History::new(Map::new());
    for (i, kind) in MapZoneKind::ALL.into_iter().enumerate() {
        let spec = map_zone_spec(kind);
        let team = [MapZoneTeam::Be, MapZoneTeam::Nf, MapZoneTeam::All][i % 3];
        let bcmd = Command::PlaceZone {
            kind,
            points_xy: vec![[3.0, 5.0], [100.0, 100.0]],
            z_min: 128.0,
            z_max: 2.0,
            team,
            damage: 45,
            nav_tags: "tank".into(),
        };
        let (hb, ob) = check_undo_redo(&h, &bcmd);
        let kv = build_zone_entity_keyvalues(kind, team, 45, "tank");
        assert_eq!(ob.created_ids.len(), 1);
        if let Some(cls) = spec.classname {
            let e = hb
                .map()
                .entities
                .iter()
                .find(|e| e.id == ob.created_ids[0])
                .unwrap();
            assert_eq!(e.classname, cls);
            assert_eq!(e.properties, kv);
            assert_eq!(classify_entity_zone_kind(e), Some(kind));
            let b = e.blocks[0].bounds().unwrap();
            assert!(on16(b.min.x) && on16(b.max.x) && on16(b.min.y) && on16(b.max.y));
            assert!(on16(b.min.z) && on16(b.max.z) && b.max.z - b.min.z >= 16.0);
        } else {
            let b = hb
                .map()
                .blocks
                .iter()
                .find(|b| b.id == ob.created_ids[0])
                .unwrap();
            b.validate().unwrap();
            assert_eq!(classify_block_zone_kind(b), Some(kind));
        }

        let pcmd = Command::PlaceZone {
            kind,
            points_xy: l_poly.clone(),
            z_min: 0.0,
            z_max: 96.0,
            team,
            damage: 30,
            nav_tags: "inf".into(),
        };
        let (hp, op) = check_undo_redo(&hb, &pcmd);
        if let Some(cls) = spec.classname {
            let e = hp
                .map()
                .entities
                .iter()
                .find(|e| e.id == op.created_ids[0])
                .unwrap();
            assert_eq!(e.classname, cls);
            assert!(e.blocks.len() >= 2);
            e.blocks.iter().for_each(|b| {
                b.validate().unwrap();
            });
        } else {
            assert!(op.created_ids.len() >= 2);
            for id in &op.created_ids {
                let b = hp.map().blocks.iter().find(|b| &b.id == id).unwrap();
                b.validate().unwrap();
                assert_eq!(classify_block_zone_kind(b), Some(kind));
            }
        }
        h = hp;
    }
    let bad = Command::PlaceZone {
        kind: MapZoneKind::ClipAll,
        points_xy: vec![[0.0, 0.0]],
        z_min: 0.0,
        z_max: 64.0,
        team: MapZoneTeam::All,
        damage: 20,
        nav_tags: String::new(),
    };
    assert!(matches!(
        h.apply(&[bad]),
        Err(CommandError::InvalidArgument {
            command: "place_zone",
            ..
        })
    ));
}

#[test]
fn point180_symmetry_mirrors_be_base_to_nf_with_local_io_and_disp() {
    let cmd = Command::ApplySymmetry {
        mode: SymmetryMode::Point180,
        source_side: SymmetrySourceSide::Auto,
        center_xy: [0.0, 0.0],
        swap_faction: true,
        repair_existing: true,
    };
    let (h1, _) = check_undo_redo(&History::new(build_be_base_map()), &cmd);
    let m = h1.map();
    assert_eq!(
        m.blocks.iter().filter(|b| b.id == "starter_floor").count(),
        1
    );
    assert_eq!(
        m.entities
            .iter()
            .filter(|e| e.classname == "emp_info_params")
            .count(),
        1
    );
    let rep = measure_map_symmetry(m, SymmetryMode::Point180, [0.0, 0.0]);
    assert!(rep.is_symmetric, "{rep:?}");

    for cls in [
        "emp_nf_commander",
        "emp_building_nf_barracks",
        "emp_building_nf_refinery",
        "emp_info_player_nf",
    ] {
        assert!(
            m.entities.iter().any(|e| e.classname == cls),
            "missing {cls}"
        );
    }
    assert!(
        m.entities
            .iter()
            .any(|e| prop(e, "model") == Some("models/nf/buildings/nf_wall1.mdl"))
    );
    let nf_gate = m
        .entities
        .iter()
        .find(|e| prop(e, "targetname") == Some("nf_gate"))
        .unwrap();
    assert_eq!(prop(nf_gate, "movedir"), Some("0 -90 0"));
    let nf_btn = m
        .entities
        .iter()
        .find(|e| prop(e, "targetname") == Some("nf_btn"))
        .unwrap();
    assert_eq!(prop(nf_btn, "target"), Some("nf_gate"));
    assert_eq!(nf_btn.connections[0].target, "nf_gate");
    let be_btn = m
        .entities
        .iter()
        .find(|e| prop(e, "targetname") == Some("be_btn"))
        .unwrap();
    assert_eq!(be_btn.connections[0].target, "be_gate");
    let nf_ov = m
        .entities
        .iter()
        .find(|e| e.classname == "info_overlay" && e.id != "ov")
        .unwrap();
    assert_eq!(prop(nf_ov, "BasisOrigin"), Some("1600 0 64"));
    assert_eq!(prop(nf_ov, "sides"), Some(""));
    assert!(
        m.entities
            .iter()
            .any(|e| e.classname == "emp_cap_point" && prop(e, "teamOwner") == Some("2"))
    );
    assert!(m.entities.iter().any(|e| e.classname == "emp_eng_restrict"
        && prop(e, "restrictImp") == Some("0")
        && prop(e, "restrictNF") == Some("2")));
    assert!(
        m.entities
            .iter()
            .any(|e| e.classname == "func_nav_avoid" && prop(e, "team") == Some("2"))
    );
    assert!(
        m.entities
            .iter()
            .any(|e| e.classname == "trigger_hurt" && prop(e, "spawnflags") == Some("8193"))
    );
    let disp = m
        .blocks
        .iter()
        .find(|b| b.id != "mound" && b.faces.iter().any(|f| f.displacement.is_some()))
        .unwrap();
    disp.validate().unwrap();
}

#[test]
fn mirror_x_y_quad_repair_existing_swap_and_minimal_serde() {
    let mut base = Map::new();
    base.entities
        .push(Entity::point("be_cmd", "emp_imp_commander").with_property("origin", "-512 -512 16"));
    base.blocks.push(bx(
        "be_blk",
        [-640.0, -640.0, 0.0],
        [-384.0, -384.0, 128.0],
        "BRICK/B",
    ));
    for mode in [
        SymmetryMode::MirrorX,
        SymmetryMode::MirrorY,
        SymmetryMode::QuadXY,
    ] {
        let cmd = Command::ApplySymmetry {
            mode,
            source_side: SymmetrySourceSide::Auto,
            center_xy: [0.0, 0.0],
            swap_faction: true,
            repair_existing: true,
        };
        let (h1, _) = check_undo_redo(&History::new(base.clone()), &cmd);
        let rep = measure_map_symmetry(h1.map(), mode, [0.0, 0.0]);
        assert!(rep.is_symmetric, "{mode:?}: {rep:?}");
    }

    let mut broken = base;
    broken
        .entities
        .push(Entity::point("off_p", "emp_info_params").with_property("origin", "-256 0 128"));
    broken
        .entities
        .push(Entity::point("bad_nf", "emp_imp_commander").with_property("origin", "700 700 16"));
    let fix = Command::ApplySymmetry {
        mode: SymmetryMode::Point180,
        source_side: SymmetrySourceSide::NegX,
        center_xy: [0.0, 0.0],
        swap_faction: true,
        repair_existing: true,
    };
    let (hf, outf) = check_undo_redo(&History::new(broken), &fix);
    assert!(outf.deleted_ids.contains(&"bad_nf".to_owned()));
    assert_eq!(
        hf.map()
            .entities
            .iter()
            .filter(|e| e.classname == "emp_info_params")
            .count(),
        1
    );
    assert_eq!(
        hf.map()
            .entities
            .iter()
            .filter(|e| e.classname == "emp_imp_commander")
            .count(),
        1
    );
    assert_eq!(
        hf.map()
            .entities
            .iter()
            .filter(|e| e.classname == "emp_nf_commander")
            .count(),
        1
    );

    let mut sm = Map::new();
    sm.blocks
        .push(bx("w1", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0], "DEV/W"));
    let mut e_be = Entity::point("e_be", "emp_building_imp_barracks")
        .with_property("targetname", "be_bar")
        .with_property("model", "models/imperial/buildings/imp_barracks.mdl")
        .with_property("target", "nf_bar");
    e_be.connections.push(IoConnection {
        output: "OnTrigger".into(),
        target: "be_bar".into(),
        input: "Kill".into(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    });
    let e_nf = Entity::point("e_nf", "emp_building_nf_barracks")
        .with_property("targetname", "nf_bar")
        .with_property("model", "models/nf/buildings/nf_barracks.mdl");
    sm.entities.extend([e_be, e_nf]);
    let sw = Command::SwapSelectionBeNf {
        target_ids: vec!["w1".into(), "e_be".into(), "e_nf".into()],
    };
    let (hs, _) = check_undo_redo(&History::new(sm), &sw);
    assert_eq!(hs.map().entities[0].classname, "emp_building_nf_barracks");
    assert_eq!(prop(&hs.map().entities[0], "targetname"), Some("nf_bar"));
    assert_eq!(prop(&hs.map().entities[0], "target"), Some("be_bar"));
    assert_eq!(hs.map().entities[0].connections[0].target, "nf_bar");
    assert_eq!(hs.map().entities[1].classname, "emp_building_imp_barracks");
    assert_eq!(prop(&hs.map().entities[1], "targetname"), Some("be_bar"));

    let z: Command = serde_json::from_str(r#"{"cmd":"place_zone","kind":"trigger_hurt","points_xy":[[0,0],[64,64]],"z_min":0,"z_max":64}"#).unwrap();
    assert!(matches!(
        z,
        Command::PlaceZone {
            team: MapZoneTeam::All,
            damage: 20,
            ..
        }
    ));
    let s: Command = serde_json::from_str(r#"{"cmd":"apply_symmetry","mode":"mirror_x"}"#).unwrap();
    assert!(matches!(
        s,
        Command::ApplySymmetry {
            source_side: SymmetrySourceSide::Auto,
            swap_faction: true,
            repair_existing: true,
            ..
        }
    ));
    let jsw: Command =
        serde_json::from_str(r#"{"cmd":"swap_selection_be_nf","target_ids":["e_be"]}"#).unwrap();
    assert!(matches!(jsw, Command::SwapSelectionBeNf { .. }));
}
