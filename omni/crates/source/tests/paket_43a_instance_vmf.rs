//! Paket 4.3a tests: `func_instance` offline FGD definition and lossless VMF roundtrips
//! for both host maps containing `func_instance` and standalone editable instance sub-VMFs.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{Block, Entity, Face, IoConnection, Map, Plane};
use omni_source::{FgdCatalog, MAX_ESSENTIAL_FIELDS, read_vmf, write_vmf};

const MAX_VERTEX_ERROR_HU: f64 = 0.01;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("omni_43a_{label}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn conn(out: &str, dst: &str, inp: &str, param: &str, delay: f64, refire: i32) -> IoConnection {
    IoConnection {
        output: out.to_owned(),
        target: dst.to_owned(),
        input: inp.to_owned(),
        parameter: param.to_owned(),
        delay,
        refire_count: refire,
    }
}

fn assert_block_eq(exp: &Block, act: &Block, label: &str) {
    let ev = exp.vertices().expect("expected vertices");
    let av = act.vertices().expect("actual vertices");
    let dir = |s: &[DVec3], d: &[DVec3]| {
        s.iter()
            .map(|p| {
                d.iter()
                    .map(|q| p.distance(*q))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0f64, f64::max)
    };
    let err = dir(&ev, &av).max(dir(&av, &ev));
    assert!(err <= MAX_VERTEX_ERROR_HU, "{label}: err {err:.6} HU");
    assert_eq!(exp.faces.len(), act.faces.len(), "{label}: face count");
    for ef in &exp.faces {
        let af = act
            .faces
            .iter()
            .find(|f| {
                f.plane.normal.dot(ef.plane.normal) > 0.999
                    && (f.plane.distance - ef.plane.distance).abs() <= MAX_VERTEX_ERROR_HU
            })
            .unwrap_or_else(|| panic!("{label}: missing face {:?}", ef.plane.normal));
        assert_eq!(af.material, ef.material, "{label}: material");
    }
}

fn assert_sub_map_eq(exp: &Map, act: &Map, phase: &str) {
    assert_eq!(
        (exp.blocks.len(), exp.entities.len()),
        (act.blocks.len(), act.entities.len()),
        "{phase}: counts"
    );
    for (i, (eb, ab)) in exp.blocks.iter().zip(&act.blocks).enumerate() {
        assert_block_eq(eb, ab, &format!("{phase} block {i}"));
    }
    for (i, (ee, ae)) in exp.entities.iter().zip(&act.entities).enumerate() {
        assert_eq!(ee.classname, ae.classname, "{phase} ent {i} class");
        assert_eq!(ee.connections, ae.connections, "{phase} ent {i} io");
        assert_eq!(ee.blocks.len(), ae.blocks.len(), "{phase} ent {i} blocks");
        for (j, (eb, ab)) in ee.blocks.iter().zip(&ae.blocks).enumerate() {
            assert_block_eq(eb, ab, &format!("{phase} ent {i} block {j}"));
        }
    }
}

fn write_and_reload(map: &Map, path: &Path) -> Map {
    write_vmf(map, path).expect("write_vmf");
    read_vmf(path).expect("read_vmf")
}

#[test]
fn builtin_fgd_exposes_func_instance_schema_with_fixup_and_replaces() {
    let cat = FgdCatalog::builtin_fallback();
    let cls = cat.get("func_instance").expect("func_instance in FGD");
    assert!(!cls.is_solid, "func_instance must be @PointClass");
    for k in ["targetname", "angles"] {
        assert!(cls.property(k).is_some(), "missing inherited `{k}`");
    }
    assert_eq!(cls.property("file").expect("file").value_type, "string");
    let fixup = cls.property("fixup_style").expect("fixup_style");
    assert_eq!(fixup.value_type, "choices");
    let got: Vec<(&str, &str)> = fixup
        .choices
        .iter()
        .map(|c| (c.value.as_str(), c.label.as_str()))
        .collect();
    assert_eq!(got, vec![("0", "Prefix"), ("1", "Suffix"), ("2", "None")]);
    for i in 1..=16 {
        let k = format!("replace{i:02}");
        assert_eq!(cls.property(&k).expect(&k).value_type, "string", "{k}");
    }
    assert!(cat.essential_fields("func_instance").len() <= MAX_ESSENTIAL_FIELDS);
}

#[test]
fn main_map_func_instance_roundtrips_all_keys_and_connections_losslessly() {
    let tmp = TempDir::new("main_instance");
    let vmf = tmp.file("host_map.vmf");
    let mut inst = Entity::point("e_inst_1", "func_instance")
        .with_property("targetname", "bunker_north")
        .with_property("file", "instances/bunker_tower.vmf")
        .with_property("origin", "256 -512 128")
        .with_property("angles", "0 90 0")
        .with_property("fixup_style", "0")
        .with_property("replace01", "$team 2");
    for i in 2..=16 {
        let (k, v) = (format!("replace{i:02}"), format!("$param_{i:02} val_{i}"));
        inst.properties.insert(k, v);
    }
    inst.connections = vec![
        conn("OnUser1", "alarm_global", "Trigger", "", 0.5, -1),
        conn(
            "OnUser2",
            "bunker_door",
            "AddOutput",
            "targetname door_a,locked",
            1.25,
            1,
        ),
    ];
    let floor = Block::from_aabb(
        "b_floor",
        DVec3::new(-512.0, -512.0, -64.0),
        DVec3::new(512.0, 512.0, 0.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .expect("floor");
    let map = Map {
        blocks: vec![floor],
        entities: vec![inst.clone()],
        ..Map::default()
    };
    let out = &write_and_reload(&map, &vmf).entities[0];
    assert_eq!(out.classname, "func_instance");
    assert_eq!(out.properties, inst.properties);
    assert_eq!(out.connections, inst.connections);
    let cat = FgdCatalog::builtin_fallback();
    let cls = cat.get("func_instance").expect("schema");
    for k in out.properties.keys() {
        assert!(
            k.eq_ignore_ascii_case("origin") || cls.property(k).is_some(),
            "unknown key `{k}` in builtin FGD"
        );
    }
}

#[test]
fn standalone_instance_sub_vmf_roundtrips_and_rewrites_with_exact_geometry() {
    let tmp = TempDir::new("sub_vmf");
    let sub_path = tmp.file("bunker_tower.vmf");
    let mut base = Block::from_aabb(
        "b_base",
        DVec3::new(-128.0, -128.0, 0.0),
        DVec3::new(128.0, 128.0, 64.0),
        "CONCRETE/CONCRETEFLOOR001A",
    )
    .expect("base");
    base.faces[5].material = "CONCRETE/CONCRETEWALL001A".to_owned();
    let mut wedge = Block::from_aabb(
        "b_wedge",
        DVec3::new(-64.0, -64.0, 64.0),
        DVec3::new(64.0, 64.0, 192.0),
        "METAL/METALWALL001A",
    )
    .expect("wedge");
    let bevel = Plane::from_normal_distance(DVec3::new(1.0, 0.0, 1.0).normalize(), 110.0)
        .expect("bevel plane");
    wedge.faces.push(Face::new(bevel, "BRICK/BRICKWALL001A"));
    let door_blk = Block::from_aabb(
        "b_door",
        DVec3::new(-16.0, 128.0, 0.0),
        DVec3::new(16.0, 160.0, 112.0),
        "METAL/METALDOOR001A",
    )
    .expect("door block");
    let mut door = Entity::brush("e_door", "func_door", vec![door_blk])
        .with_property("targetname", "tower_door")
        .with_property("speed", "120");
    door.connections
        .push(conn("OnOpen", "tower_relay", "Trigger", "", 0.25, -1));
    let mut relay = Entity::point("e_relay", "logic_relay")
        .with_property("targetname", "tower_relay")
        .with_property("origin", "0 0 144");
    relay
        .connections
        .push(conn("OnTrigger", "tower_door", "Close", "", 2.0, -1));
    let sub_map = Map {
        blocks: vec![base, wedge],
        entities: vec![door, relay],
        ..Map::default()
    };
    let mut loaded = write_and_reload(&sub_map, &sub_path);
    assert_sub_map_eq(&sub_map, &loaded, "initial");
    loaded.blocks[0].translate(DVec3::new(32.0, -16.0, 0.0));
    loaded.blocks[1].faces[0].material = "DEV/DEV_MEASUREORANGE01".to_owned();
    loaded.entities[1]
        .connections
        .push(conn("OnSpawn", "tower_door", "Unlock", "", 0.0, 1));
    let rewritten = write_and_reload(&loaded, &sub_path);
    assert_sub_map_eq(&loaded, &rewritten, "edited");
}
