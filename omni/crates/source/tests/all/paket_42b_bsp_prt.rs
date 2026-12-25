//! Integration tests for Paket 4.2b Wave 1 (`omni-map` compile hash + cordon formatting,
//! `omni-source` Lump-0 BSP entity hotpatcher, `.prt` portal parser, and FGD logic classes).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use glam::DVec3;
use omni_map::{
    Block, Entity, IoConnection, Map, format_cordon_vmf_block, geometry_compile_hash,
    is_baked_compile_entity,
};
use omni_source::{
    BSP_LUMP_COUNT, BSP_MAGIC, FgdCatalog, LUMP_ENTITIES, NativeCompileProfile, analyze_bsp_budget,
    discover_compiler_toolchain, discover_empires_game_dir, load_prt_file, parse_bsp_entity_lump,
    parse_bsp_header, parse_map_cordon_bounds, parse_prt_str, patch_bsp_entity_lump_bytes,
    patch_bsp_entity_lump_file, run_native_compile, write_vmf,
};

const BSP_HEADER_SIZE: usize = 8 + BSP_LUMP_COUNT * 16 + 4;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_42b_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn synthetic_bsp(entity_lump: &str, lump0_at_eof: bool) -> Vec<u8> {
    let mut bsp = vec![0u8; BSP_HEADER_SIZE];
    bsp[0..4].copy_from_slice(BSP_MAGIC);
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
    let mut ent = entity_lump.as_bytes().to_vec();
    ent.push(0);
    let put_lump = |b: &mut Vec<u8>, idx: usize, off: u32, len: u32, fc: u32| {
        let p = 8 + idx * 16;
        b[p..p + 4].copy_from_slice(&off.to_le_bytes());
        b[p + 4..p + 8].copy_from_slice(&len.to_le_bytes());
        b[p + 12..p + 16].copy_from_slice(&fc.to_le_bytes());
    };
    if lump0_at_eof {
        let br = bsp.len() as u32;
        bsp.resize(bsp.len() + 72, 0);
        put_lump(&mut bsp, 18, br, 72, 0);
        let off = bsp.len() as u32;
        bsp.extend_from_slice(&ent);
        put_lump(&mut bsp, LUMP_ENTITIES, off, ent.len() as u32, 0);
    } else {
        let off = bsp.len() as u32;
        bsp.extend_from_slice(&ent);
        while !bsp.len().is_multiple_of(4) {
            bsp.push(0);
        }
        put_lump(&mut bsp, LUMP_ENTITIES, off, ent.len() as u32, 0);
        let br = bsp.len() as u32;
        bsp.resize(bsp.len() + 72, 0);
        put_lump(&mut bsp, 18, br, 72, 0);
    }
    bsp
}

fn kv_all<'a>(ent: &'a [(String, String)], key: &str) -> Vec<&'a str> {
    ent.iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
        .collect()
}

fn kv_one<'a>(ent: &'a [(String, String)], key: &str) -> Option<&'a str> {
    kv_all(ent, key).into_iter().next()
}

#[test]
fn geometry_compile_hash_separates_hotpatch_from_recompile_edits() {
    let mut map = Map::sealed_test_room().expect("room");
    let door_b = Block::from_aabb(
        "door_b",
        DVec3::new(32.0, 32.0, 0.0),
        DVec3::new(64.0, 48.0, 96.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .unwrap();
    map.entities.push(
        Entity::brush("door_1", "func_door", vec![door_b])
            .with_property("targetname", "main_door")
            .with_property("speed", "100"),
    );
    map.entities.push(
        Entity::point("prop_1", "prop_static")
            .with_property("origin", "128 128 0")
            .with_property("model", "models/props_c17/oildrum001.mdl"),
    );

    let h0 = geometry_compile_hash(&map);
    assert_eq!(h0.len(), 64);
    assert!(
        h0.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    );
    assert_eq!(h0, geometry_compile_hash(&map));

    let mut hot = map.clone();
    hot.world_properties
        .insert("message".into(), "Updated".into());
    hot.blocks[0].name = Some("Renamed".into());
    hot.blocks[0].visgroup_ids.push(3);
    hot.entities[1]
        .properties
        .insert("speed".into(), "250".into());
    hot.entities[1].connections.push(IoConnection {
        output: "OnOpen".into(),
        target: "relay_1".into(),
        input: "Trigger".into(),
        parameter: String::new(),
        delay: 0.5,
        refire_count: -1,
    });
    hot.entities
        .push(Entity::point("relay_1", "logic_relay").with_property("origin", "64 64 64"));
    assert_eq!(geometry_compile_hash(&hot), h0);

    let mut moved = map.clone();
    moved.blocks[0].translate(DVec3::new(0.0, 0.0, 8.0));
    assert_ne!(geometry_compile_hash(&moved), h0);
    let mut prop_edit = map.clone();
    prop_edit.entities[2]
        .properties
        .insert("skin".into(), "2".into());
    assert_ne!(geometry_compile_hash(&prop_edit), h0);
    let mut light_edit = map.clone();
    light_edit.entities[0]
        .properties
        .insert("_light".into(), "255 128 0 500".into());
    assert_ne!(geometry_compile_hash(&light_edit), h0);
    let mut sky_edit = map.clone();
    sky_edit
        .world_properties
        .insert("skyname".into(), "sky_dust".into());
    assert_ne!(geometry_compile_hash(&sky_edit), h0);

    for baked in [
        "prop_static",
        "light",
        "LIGHT_SPOT",
        "light_environment",
        "env_sun",
        "env_cubemap",
        "sky_camera",
        "info_overlay",
        "func_detail",
        "func_viscluster",
        "func_areaportal",
    ] {
        assert!(is_baked_compile_entity(baked));
    }
    let mut minlight_edit = map.clone();
    minlight_edit
        .world_properties
        .insert("_minlight".into(), "0.1".into());
    assert_ne!(geometry_compile_hash(&minlight_edit), h0);
    let mut ambient_edit = map.clone();
    ambient_edit
        .world_properties
        .insert("_ambient".into(), "10 10 10 50".into());
    assert_ne!(geometry_compile_hash(&ambient_edit), h0);
    for dyn_cls in ["logic_relay", "func_door", "emp_cap_point", "prop_dynamic"] {
        assert!(!is_baked_compile_entity(dyn_cls));
    }

    let mut cm = Map::new();
    cm.vmf_extra.cordon_raw = Some(format_cordon_vmf_block(
        true,
        [256.0, -128.0, 64.0],
        [-256.0, 512.0, -64.0],
    ));
    let bb = parse_map_cordon_bounds(&cm).expect("cordon");
    assert_eq!(
        (bb.min, bb.max),
        (
            DVec3::new(-256.0, -128.0, -64.0),
            DVec3::new(256.0, 512.0, 64.0)
        )
    );
}

#[test]
fn patches_synthetic_bsp_lump0_preserving_models_duplicate_io_and_speed() {
    let init = "\
{\n\"classname\" \"worldspawn\"\n\"mapversion\" \"42\"\n\"skyname\" \"sky_day01_01\"\n\"world_mins\" \"-512 -512 -64\"\n\"obsolete_title\" \"Old Title\"\n}\n\
{\n\"model\" \"*1\"\n\"classname\" \"func_door\"\n\"hammerid\" \"101\"\n\"speed\" \"100\"\n}\n\
{\n\"model\" \"*2\"\n\"portalnumber\" \"7\"\n\"classname\" \"func_areaportal\"\n\"hammerid\" \"102\"\n\"StartOpen\" \"1\"\n}\n\
{\n\"classname\" \"light\"\n\"targetname\" \"lamp_a\"\n\"_light\" \"255 200 150 200\"\n\"origin\" \"0 0 64\"\n}\n\
{\n\"classname\" \"logic_relay\"\n\"targetname\" \"old_relay\"\n}\n";

    let mut map = Map::new();
    map.world_properties
        .insert("skyname".into(), "sky_day01_01".into());
    map.world_properties
        .insert("message".into(), "Hotpatched Arena".into());
    let mut door = Entity::brush(
        "door",
        "func_door",
        vec![
            Block::from_aabb(
                "bd",
                DVec3::ZERO,
                DVec3::new(32.0, 16.0, 64.0),
                "DEV/DEV_MEASUREGENERIC01B",
            )
            .unwrap(),
        ],
    )
    .with_property("targetname", "gate_a")
    .with_property("speed", "320");
    door.vmf_entity_id = Some(101);
    map.entities.push(door);
    let mut portal = Entity::brush(
        "portal",
        "func_areaportal",
        vec![
            Block::from_aabb(
                "bp",
                DVec3::new(64.0, 0.0, 0.0),
                DVec3::new(72.0, 64.0, 96.0),
                "TOOLS/TOOLSAREAPORTAL",
            )
            .unwrap(),
        ],
    )
    .with_property("StartOpen", "0");
    portal.vmf_entity_id = Some(102);
    map.entities.push(portal);
    let mut relay = Entity::point("new_relay", "logic_relay")
        .with_property("targetname", "new_relay")
        .with_property("origin", "16 16 32");
    relay.connections.push(IoConnection {
        output: "OnTrigger".into(),
        target: "gate_a".into(),
        input: "Open".into(),
        parameter: "p1,comma".into(),
        delay: 0.0,
        refire_count: -1,
    });
    relay.connections.push(IoConnection {
        output: "OnTrigger".into(),
        target: "gate_a".into(),
        input: "Close".into(),
        parameter: String::new(),
        delay: 2.5,
        refire_count: 1,
    });
    map.entities.push(relay);
    map.entities
        .push(Entity::point("ps", "prop_static").with_property("model", "models/x.mdl"));
    map.entities.push(Entity::point("cm", "env_cubemap"));

    for at_eof in [false, true] {
        let bsp = synthetic_bsp(init, at_eof);
        let t0 = Instant::now();
        let (patched, sum) = patch_bsp_entity_lump_bytes(&bsp, &map).expect("patch");
        assert!(cfg!(ci) || t0.elapsed().as_millis() < 100);
        assert_eq!((sum.preserved_brush_models, sum.entities_written), (2, 5));
        assert_eq!(analyze_bsp_budget(&patched).unwrap().version, 20);
        assert_eq!(
            parse_bsp_header(&patched).unwrap().1[LUMP_ENTITIES].fourcc,
            0
        );

        let ents = parse_bsp_entity_lump(&patched).unwrap();
        let world = ents
            .iter()
            .find(|e| kv_one(e, "classname") == Some("worldspawn"))
            .unwrap();
        assert_eq!(kv_one(world, "mapversion"), Some("42"));
        assert_eq!(kv_one(world, "message"), Some("Hotpatched Arena"));
        assert_eq!(kv_one(world, "obsolete_title"), None);
        let p_door = ents
            .iter()
            .find(|e| kv_one(e, "classname") == Some("func_door"))
            .unwrap();
        assert_eq!(
            (kv_one(p_door, "model"), kv_one(p_door, "speed")),
            (Some("*1"), Some("320"))
        );
        let p_portal = ents
            .iter()
            .find(|e| kv_one(e, "classname") == Some("func_areaportal"))
            .unwrap();
        assert_eq!(
            (kv_one(p_portal, "model"), kv_one(p_portal, "portalnumber")),
            (Some("*2"), Some("7"))
        );
        let p_relay = ents
            .iter()
            .find(|e| kv_one(e, "targetname") == Some("new_relay"))
            .unwrap();
        assert_eq!(
            kv_all(p_relay, "OnTrigger"),
            vec![
                "gate_a\x1bOpen\x1bp1,comma\x1b0\x1b-1",
                "gate_a\x1bClose\x1b\x1b2.5\x1b1"
            ]
        );
        assert!(
            ents.iter()
                .all(|e| kv_one(e, "targetname") != Some("old_relay"))
        );
        assert!(
            ents.iter()
                .all(|e| kv_one(e, "classname") != Some("prop_static"))
        );
        assert!(
            ents.iter()
                .all(|e| kv_one(e, "classname") != Some("env_cubemap"))
        );
        assert!(
            ents.iter()
                .any(|e| kv_one(e, "targetname") == Some("lamp_a"))
        );
    }

    let mut lzma = synthetic_bsp(init, true);
    let l0 = parse_bsp_header(&lzma).unwrap().1[LUMP_ENTITIES];
    lzma[l0.offset as usize..l0.offset as usize + 4].copy_from_slice(b"LZMA");
    lzma[8 + 12..8 + 16].copy_from_slice(&512u32.to_le_bytes());
    assert!(
        patch_bsp_entity_lump_bytes(&lzma, &map)
            .unwrap_err()
            .to_string()
            .contains("LZMA")
    );

    let mut bad = map.clone();
    bad.entities.push(Entity::brush(
        "extra_door",
        "func_door",
        vec![
            Block::from_aabb(
                "be",
                DVec3::new(96.0, 0.0, 0.0),
                DVec3::new(128.0, 32.0, 64.0),
                "DEV/DEV_MEASUREGENERIC01B",
            )
            .unwrap(),
        ],
    ));
    assert!(patch_bsp_entity_lump_bytes(&synthetic_bsp(init, false), &bad).is_err());

    // Two-pass matching: an earlier un-ID'd `func_door` must NOT steal `*1` from a later ID'd door.
    let two_doors_lump = "\
{\n\"classname\" \"worldspawn\"\n}\n\
{\n\"model\" \"*1\"\n\"classname\" \"func_door\"\n\"hammerid\" \"201\"\n}\n\
{\n\"model\" \"*2\"\n\"classname\" \"func_door\"\n\"hammerid\" \"202\"\n}\n";
    let mut mixed = Map::new();
    let mk_door = |id: &str, name: &str, hid: Option<u64>| {
        let blk = Block::from_aabb(
            id,
            DVec3::ZERO,
            DVec3::new(16.0, 16.0, 32.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap();
        let mut e = Entity::brush(id, "func_door", vec![blk]).with_property("targetname", name);
        e.vmf_entity_id = hid;
        e
    };
    mixed.entities.push(mk_door("d_unid", "unid_door", None));
    mixed.entities.push(mk_door("d_201", "door_201", Some(201)));
    let (mixed_bsp, _) =
        patch_bsp_entity_lump_bytes(&synthetic_bsp(two_doors_lump, false), &mixed).unwrap();
    let mixed_ents = parse_bsp_entity_lump(&mixed_bsp).unwrap();
    let d_unid = mixed_ents
        .iter()
        .find(|e| kv_one(e, "targetname") == Some("unid_door"))
        .unwrap();
    let d_201 = mixed_ents
        .iter()
        .find(|e| kv_one(e, "targetname") == Some("door_201"))
        .unwrap();
    assert_eq!(kv_one(d_unid, "model"), Some("*2"));
    assert_eq!(kv_one(d_201, "model"), Some("*1"));
}

#[test]
fn parses_prt1_and_prt2_and_deduplicates_wireframe_edges() {
    let p1 = parse_prt_str("PRT1\n2\n2\n4 0 1 (0 0 0) (64 0 0) (64 64 0) (0 64 0)\n4 1 0 (64 0 0) (128 0 0) (128 64 0) (64 64 0)\n").unwrap();
    assert_eq!(
        (p1.format.as_str(), p1.num_leafs, p1.num_portals),
        ("PRT1", 2, 2)
    );
    assert_eq!(
        (p1.wireframe_edges(100).len(), p1.wireframe_edges(3).len()),
        (7, 3)
    );

    let p2 =
        parse_prt_str("PRT2\n4\n2\n1\n3 0 1 (0 0 0) (16 0 0) (0 16 0)\n0 1 -1\n2 3 -1\n").unwrap();
    assert_eq!(
        (p2.format.as_str(), p2.num_leafs, p2.num_portals),
        ("PRT2", 4, 1)
    );
    assert_eq!(p2.wireframe_edges(10).len(), 3);
    assert!(parse_prt_str("PRT9\n1\n0\n").is_err());
    assert!(parse_prt_str("PRT1\n2\n2\n3 0 1 (0 0 0) (1 0 0) (0 1 0)\n").is_err());
}

#[test]
fn builtin_fgd_includes_logic_case_compare_and_all_emp_logic_classes() {
    let cat = FgdCatalog::builtin_fallback();
    let lc = cat.get("logic_case").unwrap();
    assert!(
        lc.property("Case01").is_some()
            && lc.property("Case16").is_some()
            && lc.input("PickRandom").is_some()
            && lc.output("OnDefault").is_some()
    );
    let cmp = cat.get("logic_compare").unwrap();
    assert!(
        cmp.property("CompareValue").is_some()
            && cmp.input("SetValueCompare").is_some()
            && cmp.output("OnNotEqualTo").is_some()
    );
    for cls in [
        "emp_logic_playercount_listener",
        "emp_logic_research_listener",
        "emp_logic_resource_listener",
        "emp_logic_ticket_listener",
        "emp_logic_resource_drain",
    ] {
        assert!(cat.get(cls).is_some(), "missing `{cls}`");
    }
    assert!(
        cat.get("emp_logic_playercount_listener")
            .unwrap()
            .property("AliveOnly")
            .is_some()
    );
    let rl = cat.get("emp_logic_research_listener").unwrap();
    assert!(rl.output("OnResearchEvent").is_some());
    assert!(rl.input("GetValue").is_none());
    assert!(rl.output("OutValue").is_none());
    assert!(rl.output("OnGetValue").is_none());
    assert!(
        cat.get("emp_logic_resource_drain")
            .unwrap()
            .output("OnReachLimit")
            .is_some()
    );
}

#[test]
fn real_vbsp_compile_parses_prt_and_hotpatches_bsp_under_1s() {
    let Some(game_dir) = discover_empires_game_dir() else {
        return;
    };
    let Some(toolchain) = discover_compiler_toolchain(&game_dir) else {
        return;
    };
    let tmp = TempDirGuard::new("real_vbsp");
    let (vmf, bsp, prt_path) = (
        tmp.0.join("room_42b.vmf"),
        tmp.0.join("room_42b.bsp"),
        tmp.0.join("room_42b.prt"),
    );

    let mut map = Map::sealed_test_room().unwrap();
    let mut door = Entity::brush(
        "door_1",
        "func_door",
        vec![
            Block::from_aabb(
                "db",
                DVec3::new(64.0, 64.0, 0.0),
                DVec3::new(128.0, 80.0, 96.0),
                "DEV/DEV_MEASUREGENERIC01B",
            )
            .unwrap(),
        ],
    )
    .with_property("targetname", "test_door")
    .with_property("speed", "100");
    door.vmf_entity_id = Some(500);
    map.entities.push(door);
    let mut relay = Entity::point("relay_1", "logic_relay")
        .with_property("targetname", "test_relay")
        .with_property("origin", "192 128 64");
    relay.vmf_entity_id = Some(501);
    map.entities.push(relay);

    write_vmf(&map, &vmf).unwrap();
    let out = run_native_compile(
        &toolchain,
        &vmf,
        &game_dir,
        NativeCompileProfile::VbspOnly,
        true,
    )
    .unwrap();
    assert!(out.success, "vbsp failed:\n{}", out.log);
    let prt = load_prt_file(&prt_path).expect("parse real .prt");
    assert!(prt.format == "PRT1" || prt.format == "PRT2");
    assert_eq!(prt.portals.len(), prt.num_portals);

    map.entities[1]
        .properties
        .insert("speed".into(), "275".into());
    map.entities[2]
        .properties
        .insert("StartDisabled".into(), "1".into());
    map.entities[2].connections.push(IoConnection {
        output: "OnTrigger".into(),
        target: "test_door".into(),
        input: "Open".into(),
        parameter: "fast".into(),
        delay: 0.25,
        refire_count: -1,
    });
    let t0 = Instant::now();
    let sum = patch_bsp_entity_lump_file(&bsp, &map).expect("hotpatch real BSP");
    assert!(cfg!(ci) || t0.elapsed().as_secs_f64() < 1.0);
    assert_eq!(sum.preserved_brush_models, 1);
    let bytes = fs::read(&bsp).unwrap();
    analyze_bsp_budget(&bytes).unwrap();
    let ents = parse_bsp_entity_lump(&bytes).unwrap();
    let p_door = ents
        .iter()
        .find(|e| kv_one(e, "targetname") == Some("test_door"))
        .unwrap();
    assert_eq!(
        (kv_one(p_door, "model"), kv_one(p_door, "speed")),
        (Some("*1"), Some("275"))
    );
    let p_relay = ents
        .iter()
        .find(|e| kv_one(e, "targetname") == Some("test_relay"))
        .unwrap();
    assert_eq!(
        kv_one(p_relay, "OnTrigger"),
        Some("test_door\x1bOpen\x1bfast\x1b0.25\x1b-1")
    );
}
