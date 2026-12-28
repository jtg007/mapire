use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use glam::DVec3;
use omni_session::{
    Command, DescribeKind, Face, MAX_SOURCE_LUXELS_PER_FACE, Session, canonical_map_hash,
    evaluate_face_uv, face_luxel_dimensions, parse_commands_json,
};
use serde_json::{Value, json};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("omni_4c_{label}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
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

fn cmd(v: Value) -> Command {
    serde_json::from_value(v).unwrap_or_else(|e| panic!("invalid command JSON: {e}"))
}

fn box_cmd(name: &str, origin: [f64; 3], size: [f64; 3], material: &str) -> Command {
    cmd(json!({"cmd":"block","name":name,"origin":origin,"size":size,"material":material}))
}

fn find_face_by_dir(faces: &[Face], dir: DVec3) -> &Face {
    faces
        .iter()
        .max_by(|a, b| a.plane.normal.dot(dir).total_cmp(&b.plane.normal.dot(dir)))
        .expect("block must have faces")
}

fn parse_overlay_sides(session: &Session) -> Vec<u64> {
    session
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("info_overlay"))
        .expect("info_overlay must exist")
        .properties
        .get("sides")
        .expect("sides")
        .split_whitespace()
        .map(|s| s.parse::<u64>().expect("side id"))
        .collect()
}

fn assert_all_faces_within_126_luxels(session: &Session) {
    let blocks = session
        .map()
        .blocks
        .iter()
        .chain(session.map().entities.iter().flat_map(|e| &e.blocks));
    for block in blocks {
        let rec = block.reconstruct().expect("reconstruct block");
        for rf in &rec.faces {
            let face = &block.faces[rf.face_index];
            let (lu, lv) = face_luxel_dimensions(face, &rf.vertices);
            assert!(
                lu <= MAX_SOURCE_LUXELS_PER_FACE && lv <= MAX_SOURCE_LUXELS_PER_FACE,
                "block `{:?}` face {} exceeded 126 luxels: ({lu:.2}, {lv:.2}) scale={}",
                block.name,
                rf.face_index,
                face.lightmap_scale
            );
        }
    }
}

fn overlay_cmd(name: &str, origin: [f64; 3], side_id: u64) -> Command {
    cmd(json!({
        "cmd": "object",
        "name": name,
        "classname": "info_overlay",
        "origin": origin,
        "properties": { "material": "DEV/DEV_MEASUREWALL01A", "sides": side_id.to_string() }
    }))
}

#[test]
fn describe_covers_all_paket_4c_commands_and_examples_execute() {
    let all = Session::describe(DescribeKind::Command, "all").expect("list commands");
    for name in ["face_edit", "wrap_face_uv", "surface_op"] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let doc = Session::describe(DescribeKind::Command, name).expect("describe command");
        let ex = doc.example.expect("command example");
        let parsed: Command = serde_json::from_value(ex.clone())
            .unwrap_or_else(|e| panic!("example for `{name}` failed to parse: {e} ({ex})"));
        let mut session = Session::new_in_memory();
        session
            .apply(&[box_cmd(
                "b1",
                [0.0, 0.0, 0.0],
                [128.0, 128.0, 128.0],
                "DEV/DEV_MEASUREWALL01A",
            )])
            .expect("seed b1");
        session
            .apply(&[parsed])
            .unwrap_or_else(|e| panic!("example for `{name}` failed: {e}"));
    }

    for name in ["face_edit", "wrap_face_uv", "surface_op"] {
        // A slightly wrong name leads to the real command.
        let typo = &name[..name.len() - 1];
        let msg = parse_commands_json(&json!([{"cmd": typo}]))
            .expect_err("misspelled command must fail")
            .to_string();
        assert!(msg.contains(name), "no hint to `{name}`: {msg}");
        let err = parse_commands_json(&json!([{"cmd": name}]))
            .expect_err("incomplete command")
            .to_string();
        assert!(err.contains(name), "shape hint missing `{name}`: {err}");
    }
}

#[test]
fn clip_block_keep_both_inherits_overlay_sides_across_mapire_and_vmf_roundtrip() {
    let tmp = TempDir::new("overlay_clip_4c");
    let seed_vmf = tmp.path().join("seed.vmf");
    let proj_dir = tmp.path().join("overlay_clip.mapire");
    let split_vmf = tmp.path().join("split.vmf");

    let mut seed = Session::new_in_memory();
    seed.apply(&[box_cmd(
        "wall",
        [0.0, 0.0, 0.0],
        [256.0, 32.0, 128.0],
        "BRICK/BRICKWALL001A",
    )])
    .expect("create seed wall");
    seed.export_vmf(&seed_vmf).expect("export seed vmf");

    let mut session = Session::import_vmf_into(&seed_vmf, &proj_dir).expect("import seed vmf");
    let wall_id = session.map().blocks[0].id.clone();
    let orig_north_side = find_face_by_dir(&session.map().blocks[0].faces, DVec3::Y)
        .vmf_side_id
        .expect("imported face vmf_side_id");

    session
        .apply(&[overlay_cmd(
            "wall_decal",
            [128.0, 32.0, 64.0],
            orig_north_side,
        )])
        .expect("add info_overlay");
    let before_clip_hash = canonical_map_hash(session.map());

    session
        .apply(&[cmd(json!({
            "cmd": "clip_block",
            "target": wall_id,
            "plane_points": [[128.0, 0.0, 0.0], [128.0, 0.0, 128.0], [128.0, 32.0, 0.0]],
            "flip": false,
            "cap_material": "DEV/DEV_MEASUREGENERIC01B",
            "keep_both": true
        }))])
        .expect("clip_block keep_both");

    assert_eq!(session.map().blocks.len(), 2);
    let side_ids = parse_overlay_sides(&session);
    assert_eq!(side_ids.len(), 2, "expected 2 sides: {side_ids:?}");
    assert!(side_ids.contains(&orig_north_side));
    for block in &session.map().blocks {
        let sid = find_face_by_dir(&block.faces, DVec3::Y)
            .vmf_side_id
            .expect("sid");
        assert!(side_ids.contains(&sid), "missing split side {sid}");
    }

    let after_clip_hash = canonical_map_hash(session.map());
    assert_eq!(session.history().undo_len(), 2);
    session.save().expect("save .mapire");
    session.export_vmf(&split_vmf).expect("export split .vmf");
    drop(session);

    let mut reopened = Session::open(&proj_dir).expect("reopen .mapire");
    assert_eq!(canonical_map_hash(reopened.map()), after_clip_hash);
    assert_eq!(reopened.history().undo_len(), 2);
    reopened.undo().expect("undo clip");
    assert_eq!(canonical_map_hash(reopened.map()), before_clip_hash);
    assert_eq!(parse_overlay_sides(&reopened), vec![orig_north_side]);
    reopened.redo().expect("redo clip");
    assert_eq!(canonical_map_hash(reopened.map()), after_clip_hash);
    assert_eq!(parse_overlay_sides(&reopened), side_ids);

    let vmf_imported = Session::import_vmf(&split_vmf).expect("reimport split .vmf");
    let vmf_sides = parse_overlay_sides(&vmf_imported);
    assert_eq!(vmf_sides.len(), 2, "VMF overlay sides: {vmf_sides:?}");
    let live_north: Vec<u64> = vmf_imported
        .map()
        .blocks
        .iter()
        .filter_map(|b| find_face_by_dir(&b.faces, DVec3::Y).vmf_side_id)
        .collect();
    for sid in &side_ids {
        assert!(vmf_sides.contains(sid) && live_north.contains(sid));
    }
}

#[test]
fn wrap_hotspot_autosmooth_lightmaps_nodraw_and_replace_material() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[
            box_cmd(
                "mega_floor",
                [0.0, 0.0, -32.0],
                [4096.0, 4096.0, 32.0],
                "CONCRETE/FLOOR01",
            ),
            box_cmd(
                "roof_slab",
                [0.0, 0.0, 512.0],
                [2048.0, 2048.0, 32.0],
                "METAL/ROOF01",
            ),
            box_cmd(
                "wall_a",
                [0.0, 0.0, 0.0],
                [128.0, 64.0, 128.0],
                "DEV/OLD_WALL",
            ),
            box_cmd(
                "wall_b",
                [128.0, 0.0, 0.0],
                [128.0, 64.0, 128.0],
                "DEV/OLD_WALL",
            ),
            cmd(json!({
                "cmd": "arch_shape",
                "name": "col_cyl",
                "origin": [512.0, 256.0, 0.0],
                "shape": "cylinder",
                "radius_hu": 64.0,
                "height_hu": 160.0,
                "sides": 12,
                "material": "DEV/OLD_WALL"
            })),
        ])
        .expect("seed blocks");
    let before_hotspot = find_face_by_dir(
        &session
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some("wall_b"))
            .unwrap()
            .faces,
        DVec3::Y,
    )
    .clone();

    session
        .apply(&[
            cmd(json!({
                "cmd": "face_edit",
                "targets": [{"target": "mega_floor", "face": "top"}],
                "u_scale": 0.25, "v_scale": 0.25, "u_offset": 12.0, "v_offset": -8.0,
                "rotation": 15.0, "align": "face", "lightmap_scale": 4,
                "smoothing_groups": 0, "tex_size": [256, 256]
            })),
            cmd(json!({
                "cmd": "face_edit",
                "targets": [{"target": "wall_b", "face": "north"}],
                "justify": "fit", "hotspot": true, "tex_size": [512, 512]
            })),
            cmd(json!({
                "cmd": "wrap_face_uv",
                "source": {"target": "wall_a", "face": "north"},
                "target": {"target": "wall_a", "face": "east"},
                "planar": false
            })),
            cmd(json!({"cmd":"surface_op","op":"auto_smooth","targets":["col_cyl"],"max_angle_deg":45.0})),
            cmd(json!({"cmd":"surface_op","op":"optimize_lightmaps64p"})),
            cmd(json!({"cmd":"surface_op","op":"nodraw_hidden_faces","targets":["wall_a","wall_b"]})),
            cmd(json!({"cmd":"surface_op","op":"replace_material","find":"DEV/OLD_WALL","replace":"BRICK/NEW_WALL","exact":true})),
        ])
        .expect("run Paket 4.1c surface ops");

    let wall_a = session
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("wall_a"))
        .unwrap();
    let north = find_face_by_dir(&wall_a.faces, DVec3::Y);
    let east = find_face_by_dir(&wall_a.faces, DVec3::X);
    for z in [0.0, 64.0, 128.0] {
        let pt = DVec3::new(128.0, 64.0, z);
        let [su, sv] = evaluate_face_uv(north, pt, [256.0, 256.0]);
        let [du, dv] = evaluate_face_uv(east, pt, [256.0, 256.0]);
        assert!(
            (su - du).abs() < 1e-6 && (sv - dv).abs() < 1e-6,
            "z={z}: ({su},{sv}) vs ({du},{dv})"
        );
    }

    let wall_b = session
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("wall_b"))
        .unwrap();
    let after_hotspot = find_face_by_dir(&wall_b.faces, DVec3::Y);
    assert_ne!(
        (after_hotspot.u_axis, after_hotspot.v_axis),
        (before_hotspot.u_axis, before_hotspot.v_axis)
    );
    assert!(
        find_face_by_dir(&wall_b.faces, -DVec3::X)
            .material
            .eq_ignore_ascii_case("TOOLS/TOOLSNODRAW")
    );
    assert!(
        after_hotspot
            .material
            .eq_ignore_ascii_case("BRICK/NEW_WALL")
    );

    let cyl = session
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref().is_some_and(|n| n.starts_with("col_cyl")))
        .unwrap();
    assert!(
        cyl.faces
            .iter()
            .filter(|f| f.plane.normal.z.abs() < 0.5 && f.smoothing_groups != 0)
            .count()
            >= 12
    );
    assert_all_faces_within_126_luxels(&session);
}

#[cfg(not(windows))]
#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vbsp_seal_passes_paket_4c_ops_and_split_overlay() {
    let tmp = TempDir::new("vbsp_4c");
    let seed_vmf = tmp.path().join("seed.vmf");
    let vmf_path = tmp.path().join("paket_4c_seal.vmf");

    let mut seed = Session::new_in_memory();
    seed.apply(&[
        box_cmd(
            "sky_hull",
            [-2560.0, -2560.0, -256.0],
            [5120.0, 5120.0, 1536.0],
            "TOOLS/TOOLSSKYBOX",
        ),
        cmd(json!({"cmd":"hollow","target":"sky_hull","wall_thickness":64.0})),
        box_cmd(
            "ov_wall",
            [-256.0, 256.0, 0.0],
            [512.0, 64.0, 192.0],
            "DEV/DEV_MEASUREWALL01A",
        ),
    ])
    .expect("build seed hull");
    seed.export_vmf(&seed_vmf).expect("export seed vmf");

    let mut session = Session::import_vmf(&seed_vmf).expect("import seed hull");
    let wall_block = session
        .map()
        .blocks
        .iter()
        .find(|b| {
            b.bounds()
                .is_ok_and(|a| (a.max.x - a.min.x - 512.0).abs() < 1.0)
        })
        .expect("find ov_wall")
        .clone();
    let north_side = find_face_by_dir(&wall_block.faces, DVec3::Y)
        .vmf_side_id
        .expect("side id");

    session
        .apply(&[
            overlay_cmd("seal_overlay", [0.0, 320.0, 96.0], north_side),
            cmd(json!({"cmd":"object","name":"key_light","classname":"light","origin":[0.0,0.0,256.0]})),
            box_cmd("floor_4096", [-2048.0, -2048.0, -32.0], [4096.0, 4096.0, 32.0], "CONCRETE/CONCRETEFLOOR001A"),
            box_cmd("touch_a", [600.0, 0.0, 0.0], [128.0, 64.0, 128.0], "DEV/DEV_MEASUREWALL01A"),
            box_cmd("touch_b", [728.0, 0.0, 0.0], [128.0, 64.0, 128.0], "DEV/DEV_MEASUREWALL01A"),
            cmd(json!({
                "cmd": "arch_shape", "name": "pillar_cyl", "origin": [-600.0, 0.0, 0.0],
                "shape": "cylinder", "radius_hu": 64.0, "height_hu": 192.0, "sides": 12,
                "material": "CONCRETE/CONCRETEFLOOR001A"
            })),
            cmd(json!({
                "cmd": "face_edit", "targets": [{"target": "floor_4096", "face": "top"}],
                "u_scale": 0.25, "v_scale": 0.25, "align": "face", "justify": "fit",
                "lightmap_scale": 8, "smoothing_groups": 1, "hotspot": true, "tex_size": [512, 512]
            })),
            cmd(json!({
                "cmd": "wrap_face_uv",
                "source": {"target": "touch_a", "face": "north"},
                "target": {"target": "touch_a", "face": "west"},
                "planar": false
            })),
            cmd(json!({
                "cmd": "clip_block", "target": wall_block.id,
                "plane_points": [[0.0, 256.0, 0.0], [0.0, 256.0, 192.0], [0.0, 320.0, 0.0]],
                "flip": false, "keep_both": true
            })),
            cmd(json!({"cmd":"surface_op","op":"auto_smooth","targets":["pillar_cyl"],"max_angle_deg":45.0})),
            cmd(json!({"cmd":"surface_op","op":"optimize_lightmaps64p"})),
            cmd(json!({"cmd":"surface_op","op":"nodraw_hidden_faces","targets":["touch_a","touch_b"]})),
            cmd(json!({"cmd":"surface_op","op":"replace_material","find":"DEV/DEV_MEASUREWALL01A","replace":"CONCRETE/CONCRETEFLOOR001A","targets":["touch_b"],"exact":true})),
        ])
        .expect("build Paket 4.1c VBSP scene");

    assert_eq!(parse_overlay_sides(&session).len(), 2);
    assert_all_faces_within_126_luxels(&session);
    session.export_vmf(&vmf_path).expect("export vmf");
    let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("run real VBSP seal check");
    assert!(vbsp.success && !vbsp.leaked, "VBSP failed: {vbsp:?}");
}

#[test]
fn nodraw_hidden_faces_preserves_worldspawn_behind_func_door_and_func_detail() {
    let mut session = Session::new_empires_starter().expect("create starter");
    let wall_mat = "CONCRETE/CONCRETEWALL001A";
    session
        .apply(&[
            box_cmd("world_jamb", [0.0, 0.0, 0.0], [16.0, 64.0, 128.0], wall_mat),
            cmd(json!({
                "cmd": "object", "name": "sliding_door", "classname": "func_door",
                "blocks": [{"min": [16.0, 0.0, 0.0], "max": [32.0, 64.0, 128.0], "material": wall_mat}]
            })),
            cmd(json!({
                "cmd": "object", "name": "detail_trim", "classname": "func_detail",
                "blocks": [{"min": [-16.0, 0.0, 0.0], "max": [0.0, 64.0, 128.0], "material": wall_mat}]
            })),
        ])
        .expect("setup world wall + func_door + func_detail");

    session
        .apply(&[cmd(json!({
            "cmd": "surface_op", "op": "nodraw_hidden_faces",
            "targets": ["world_jamb", "sliding_door", "detail_trim"]
        }))])
        .expect("run role-aware nodraw_hidden_faces");

    let map = session.map();
    let world = map
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("world_jamb"))
        .expect("world_jamb");
    assert!(
        world
            .faces
            .iter()
            .all(|f| !f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW")),
        "worldspawn wall must never be nodrawed behind func_door or func_detail (in-game void/VRAD leak)"
    );
    let door = map
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("sliding_door"))
        .expect("sliding_door");
    assert!(
        door.blocks[0]
            .faces
            .iter()
            .all(|f| !f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW")),
        "moving func_door must keep all faces textured"
    );
    let detail = map
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("detail_trim"))
        .expect("detail_trim");
    assert!(
        detail.blocks[0]
            .faces
            .iter()
            .any(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW")),
        "static func_detail face hidden against worldspawn should still be nodrawed"
    );
}
