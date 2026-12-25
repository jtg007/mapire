//! Paket `3.2d` regression tests for Blocks 1 & 3 (`canonical_map_hash`, deep `History` iterative
//! drop & 64-step wire cap, autosave `ever_issued_ids` crash recovery, `map.toml` single source of
//! truth, `Command::Texture.rotation`, displacement transforms, `movedir`, `BasisOrigin`, and
//! detached `prepare_play_job`).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use glam::DVec3;
use omni_session::{
    AutosaveConfig, Block, BlockSpec, Command, Entity, FaceSelector, History, IoConnection, Map,
    PlayRequest, PositionSpec, Session, VisgroupDef, canonical_map_hash, parse_dispinfo_vmf,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_32d_data_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn sample_power2_dispinfo(start: [f64; 3], peak_z: f64) -> String {
    let mut normals = String::new();
    let mut distances = String::new();
    let mut offsets = String::new();
    for r in 0..5 {
        let mut nr = Vec::new();
        let mut dr = Vec::new();
        let mut orow = Vec::new();
        for c in 0..5 {
            nr.push("0 0 1");
            let d = if r == 1 && c == 3 { peak_z } else { 0.0 };
            dr.push(format!("{d}"));
            orow.push("0 0 0");
        }
        normals.push_str(&format!("\t\t\"row{r}\" \"{}\"\n", nr.join(" ")));
        distances.push_str(&format!("\t\t\"row{r}\" \"{}\"\n", dr.join(" ")));
        offsets.push_str(&format!("\t\t\"row{r}\" \"{}\"\n", orow.join(" ")));
    }
    format!(
        "dispinfo\n{{\n\t\"power\" \"2\"\n\t\"startposition\" \"[{} {} {}]\"\n\t\"elevation\" \"0\"\n\tnormals\n\t{{\n{normals}\t}}\n\tdistances\n\t{{\n{distances}\t}}\n\toffsets\n\t{{\n{offsets}\t}}\n}}",
        start[0], start[1], start[2]
    )
}

#[test]
fn canonical_hash_covers_dispinfo_connections_visgroups_and_deep_history_drops_safely() {
    let mut base = Map::new();
    base.blocks
        .push(Block::from_aabb("b1", DVec3::ZERO, DVec3::splat(64.0), "CONCRETE/FLOOR").unwrap());
    base.entities
        .push(Entity::point("e1", "logic_relay").with_property("origin", "0 0 32"));
    let h0 = canonical_map_hash(&base);

    let mut with_disp = base.clone();
    with_disp.blocks[0].faces[0].displacement = Some(Arc::new(
        parse_dispinfo_vmf(&sample_power2_dispinfo([0.0, 0.0, 64.0], 24.0)).unwrap(),
    ));
    let h_disp = canonical_map_hash(&with_disp);
    assert_ne!(h0, h_disp, "canonical_map_hash must hash displacement");

    let mut with_conn = base.clone();
    with_conn.entities[0].connections.push(IoConnection {
        output: "OnTrigger".to_owned(),
        target: "door1".to_owned(),
        input: "Open".to_owned(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    });
    let h_conn = canonical_map_hash(&with_conn);
    assert_ne!(h0, h_conn, "canonical_map_hash must hash connections");

    let mut with_vg = base.clone();
    with_vg.visgroups.push(VisgroupDef {
        name: "Detail".to_owned(),
        id: 7,
        color: [120, 180, 220],
    });
    with_vg.blocks[0].visgroup_ids.push(7);
    let h_vg = canonical_map_hash(&with_vg);
    assert_ne!(h0, h_vg, "canonical_map_hash must hash visgroups");

    // Deep undo stack (> 2,500 steps) must drop iteratively without stack overflow and serialize
    // capped to <= 64 persisted steps.
    let (mut deep, first) = History::new(Map::new())
        .apply(&[Command::Block {
            name: Some("mover".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [32.0, 32.0, 32.0],
                material: None,
            },
        }])
        .unwrap();
    let bid = first.created_ids[0].clone();
    for _ in 0..2_600 {
        (deep, _) = deep
            .apply(&[Command::Move {
                target: bid.clone(),
                delta: Some([1.0, 0.0, 0.0]),
                to: None,
                texture_lock: false,
            }])
            .unwrap();
    }
    assert_eq!(deep.undo_len(), 2_601);
    let wire = serde_json::to_string(&deep).expect("serialize capped history");
    let reloaded: History = serde_json::from_str(&wire).expect("deserialize capped history");
    assert!(reloaded.undo_len() <= 64);
    drop(deep);
}

#[test]
fn autosave_crash_recovery_preserves_issued_ids_and_metadata_syncs_from_map_with_undo() {
    let tmp = TempDir::new("autosave_ids");
    let proj_dir = tmp.path().join("crash_ids.mapire");
    let cfg = AutosaveConfig {
        debounce: Duration::from_millis(10),
        max_delay: Duration::from_millis(25),
    };
    let mut sess = Session::new_in_with_config(&proj_dir, cfg).expect("create project");
    sess.save().expect("save clean baseline");

    let created = sess
        .apply(&[
            Command::Block {
                name: Some("keep_a".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: None,
                },
            },
            Command::Block {
                name: Some("undone_b".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(128.0, 0.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: None,
                },
            },
        ])
        .unwrap();
    let undone_id = created.created_ids[1].clone();
    sess.undo().unwrap();
    let c2 = sess
        .apply(&[Command::Block {
            name: Some("after_undo".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: None,
            },
        }])
        .unwrap();
    assert_ne!(c2.created_ids[0], undone_id);
    sess.flush_autosave().expect("flush autosave");
    drop(sess);

    // Recover from autosave and verify newly created identical block STILL never reuses `undone_id`!
    let mut recovered = Session::open(&proj_dir).expect("recover project");
    assert!(recovered.recovered_from_autosave());
    let c3 = recovered
        .apply(&[Command::Block {
            name: Some("undone_b".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(128.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: None,
            },
        }])
        .unwrap();
    assert_ne!(
        c3.created_ids[0], undone_id,
        "recovered session must never reuse previously issued IDs"
    );

    // Verify `worldspawn` skyname and `env_fog_controller` are the single source of truth for
    // `metadata.sky` / `metadata.fog`, undo resets `fog` deterministically, and `overview` still
    // warns when raw `env_fog_controller.farz` is `< 49152`!
    let orig_sky = recovered.metadata().sky.clone();
    let orig_fog = recovered.metadata().fog.clone();
    recovered
        .apply(&[
            Command::Set {
                target: "world".to_owned(),
                properties: BTreeMap::from([("skyname".to_owned(), "empsky_canyon".to_owned())]),
                remove: Vec::new(),
            },
            Command::Object {
                name: Some("legacy_fog".to_owned()),
                classname: "env_fog_controller".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 64.0)),
                properties: BTreeMap::from([
                    ("fogenable".to_owned(), "1".to_owned()),
                    ("fogend".to_owned(), "9000".to_owned()),
                    ("farz".to_owned(), "-1".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    assert_eq!(recovered.metadata().sky, "empsky_canyon");
    assert!((recovered.metadata().fog.end - 9000.0).abs() < 1e-6);
    assert!(
        recovered
            .overview()
            .warnings
            .iter()
            .any(|w| w.contains("farz")),
        "overview must still warn when raw env_fog_controller farz is -1"
    );
    recovered.undo().unwrap();
    assert_eq!(recovered.metadata().sky, orig_sky);
    assert_eq!(recovered.metadata().fog, orig_fog);

    // Detached `prepare_play_job` exports a staged snapshot without holding any borrow on `Session`.
    let rev_before = recovered.revision();
    let job = recovered
        .prepare_play_job(&PlayRequest {
            vbsp_only: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect("prepare_play_job");
    recovered.set_target_players(32);
    assert!(recovered.revision() > rev_before);
    drop(job);
}

#[test]
fn texture_rotation_displacement_transforms_and_entity_movedir_basis_origin_work() {
    let mut sess = Session::new_in_memory();
    let out = sess
        .apply(&[
            Command::Block {
                name: Some("patch".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [128.0, 128.0, 64.0],
                    material: Some("CONCRETE/WALL_A".to_owned()),
                },
            },
            Command::Object {
                name: Some("slide_door".to_owned()),
                classname: "func_door".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 64.0, 32.0)),
                properties: BTreeMap::from([("movedir".to_owned(), "0 0 0".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("decal_1".to_owned()),
                classname: "info_overlay".to_owned(),
                origin: Some(PositionSpec::absolute(10.0, 20.0, 64.0)),
                properties: BTreeMap::from([("BasisOrigin".to_owned(), "10 20 64".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let bid = out.created_ids[0].clone();
    let door_id = out.created_ids[1].clone();
    let ov_id = out.created_ids[2].clone();

    // Give face 1 a distinct material, then apply UV rotation=90 + empty material -> face 1 keeps its material!
    sess.apply(&[
        Command::Texture {
            target: bid.clone(),
            material: "BRICK/WALL_B".to_owned(),
            face: Some(FaceSelector::Index(1)),
            u_offset: None,
            v_offset: None,
            u_scale: None,
            v_scale: None,
            rotation: None,
        },
        Command::Texture {
            target: bid.clone(),
            material: String::new(),
            face: None,
            u_offset: None,
            v_offset: None,
            u_scale: Some(0.5),
            v_scale: Some(0.5),
            rotation: Some(90.0),
        },
    ])
    .unwrap();
    let blk = &sess.map().blocks[0];
    assert_eq!(blk.faces[0].material, "CONCRETE/WALL_A");
    assert_eq!(blk.faces[1].material, "BRICK/WALL_B");
    let top_face = blk
        .faces
        .iter()
        .find(|f| f.plane.normal.z > 0.9)
        .expect("top face");
    assert!((top_face.u_axis.axis.dot(top_face.v_axis.axis)).abs() < 1e-6);
    assert!((top_face.u_axis.axis.y.abs() - 1.0).abs() < 1e-5);

    // Attach asymmetric Power-2 displacement to top face, rotate 90° and flip X, and verify
    // `startposition` transforms cleanly.
    let mut disp_block = blk.clone();
    let top_idx = disp_block
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    disp_block.faces[top_idx].displacement = Some(Arc::new(
        parse_dispinfo_vmf(&sample_power2_dispinfo([0.0, 0.0, 64.0], 48.0)).unwrap(),
    ));
    disp_block
        .rotate_around(DVec3::new(64.0, 64.0, 32.0), DVec3::Z, 90.0)
        .unwrap();
    let rot_start = disp_block.faces[top_idx]
        .displacement
        .as_deref()
        .unwrap()
        .start_pos;
    assert!(
        (DVec3::from_array(rot_start) - DVec3::new(128.0, 0.0, 64.0)).length() < 1e-6,
        "expected rotated start_pos [128, 0, 64], got {rot_start:?}"
    );
    disp_block
        .flip_around(DVec3::new(64.0, 64.0, 32.0), DVec3::X)
        .unwrap();
    let flip_start = disp_block.faces[top_idx]
        .displacement
        .as_deref()
        .unwrap()
        .start_pos;
    assert!(
        (DVec3::from_array(flip_start) - DVec3::new(0.0, 0.0, 64.0)).length() < 1e-6,
        "expected mirrored start_pos [0, 0, 64], got {flip_start:?}"
    );

    sess.apply(&[
        Command::Rotate {
            target: door_id.clone(),
            pivot: None,
            axis: Some([0.0, 0.0, 1.0]),
            angle_deg: 90.0,
        },
        Command::Move {
            target: ov_id.clone(),
            delta: Some([100.0, -5.0, 0.0]),
            to: None,
            texture_lock: false,
        },
    ])
    .unwrap();
    let door = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == door_id)
        .unwrap();
    assert_eq!(
        door.properties.get("movedir").map(String::as_str),
        Some("0 90 0")
    );
    let ov = sess.map().entities.iter().find(|e| e.id == ov_id).unwrap();
    assert_eq!(
        ov.properties.get("BasisOrigin").map(String::as_str),
        Some("110 15 64")
    );
}
