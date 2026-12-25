//! Paket 5.1a Wave 3B integration tests: per-tile `terrain/*.disp.json` persistence, orphan
//! cleanup, path-traversal guards, legacy `dispinfo_raw` migration, autosave recovery,
//! VMF round-trip, and `describe` docs for the 4 displacement commands.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use std::{env, fs};

use omni_session::{
    AutosaveConfig, BlockSpec, Command, DescribeKind, DisplacementGrid, PositionSpec,
    SavedFilesChecksum, SculptBrushKind, SculptStrokeSpec, Session, SessionError,
    canonical_map_hash, parse_commands_json, sample_displacement_height_at,
};
use serde_json::json;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_51a_sess_{tag}_{}_{id}", std::process::id()));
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

fn create_2x2_disp_session(dir: &Path) -> (Session, Vec<String>) {
    let cfg = AutosaveConfig {
        debounce: Duration::from_millis(10),
        max_delay: Duration::from_millis(25),
    };
    let mut sess = Session::new_in_with_config(dir, cfg).expect("create project");
    let cmds: Vec<Command> = (0..2)
        .flat_map(|r| (0..2).map(move |c| (r, c)))
        .map(|(r, c)| Command::Block {
            name: Some(format!("tile_{r}_{c}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(c as f64 * 256.0, r as f64 * 256.0, -64.0),
                size: [256.0, 256.0, 64.0],
                material: Some("NATURE/DIRTFLOOR001A".to_owned()),
            },
        })
        .collect();
    let ids = sess.apply(&cmds).expect("create 2x2").created_ids;
    sess.apply(&[Command::CreateDisplacement {
        targets: ids.clone(),
        face_indices: Vec::new(),
        power: 3,
    }])
    .expect("create displacements");
    sess.save().expect("save baseline");
    (sess, ids)
}

fn list_disp_files(terrain_dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(terrain_dir)
        .expect("read terrain dir")
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.ends_with(".disp.json"))
        .collect();
    names.sort();
    names
}

fn sample_power2_dispinfo_raw(start: [f64; 3], peak_z: f64) -> String {
    let (mut n, mut d, mut o) = (String::new(), String::new(), String::new());
    for r in 0..5 {
        let dr: Vec<_> = (0..5)
            .map(|c| format!("{}", if r == 2 && c == 2 { peak_z } else { 0.0 }))
            .collect();
        n.push_str(&format!(
            "\t\t\"row{r}\" \"0 0 1 0 0 1 0 0 1 0 0 1 0 0 1\"\n"
        ));
        d.push_str(&format!("\t\t\"row{r}\" \"{}\"\n", dr.join(" ")));
        o.push_str(&format!(
            "\t\t\"row{r}\" \"0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\"\n"
        ));
    }
    format!(
        "dispinfo\n{{\n\t\"power\" \"2\"\n\t\"startposition\" \"[{} {} {}]\"\n\t\"elevation\" \"0\"\n\tnormals\n\t{{\n{n}\t}}\n\tdistances\n\t{{\n{d}\t}}\n\toffsets\n\t{{\n{o}\t}}\n}}",
        start[0], start[1], start[2]
    )
}

fn sorted_grids(s: &Session) -> Vec<&DisplacementGrid> {
    let mut g: Vec<_> = s
        .map()
        .blocks
        .iter()
        .flat_map(|b| b.faces.iter().filter_map(|f| f.displacement.as_deref()))
        .collect();
    g.sort_by(|a, b| a.start_pos.partial_cmp(&b.start_pos).unwrap());
    g
}

fn raise_cmd(target_id: &str, xy: [f64; 2], strength_hu: f64) -> Command {
    Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush: SculptBrushKind::Raise,
            samples: vec![[xy[0], xy[1], 0.0]],
            radius_hu: 96.0,
            strength_hu,
            falloff: 0.6,
            target_z: None,
            target_ids: vec![target_id.to_owned()],
            brush_normal: None,
            target_alpha: None,
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    }
}

#[test]
fn per_tile_terrain_save_reload_skip_unchanged_undo_and_vmf_roundtrip() {
    let tmp = TempDir::new("roundtrip");
    let proj_dir = tmp.path().join("tiles.mapire");
    let (mut sess, ids) = create_2x2_disp_session(&proj_dir);
    let terrain_dir = proj_dir.join("terrain");
    let tile_files = list_disp_files(&terrain_dir);
    assert_eq!(tile_files.len(), 4);
    let blocks_text = fs::read_to_string(proj_dir.join("blocks.jsonl")).expect("read blocks.jsonl");
    assert!(blocks_text.contains("\"disp_tile\""));
    for forbidden in ["\"displacement\"", "\"distances\"", "\"normals\""] {
        assert!(!blocks_text.contains(forbidden), "unexpected {forbidden}");
    }

    let base_hash = canonical_map_hash(sess.map());
    let base_inodes: BTreeMap<String, u64> = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            tile_files
                .iter()
                .map(|n| (n.clone(), fs::metadata(terrain_dir.join(n)).unwrap().ino()))
                .collect()
        }
        #[cfg(not(unix))]
        BTreeMap::new()
    };

    // Sculpt only inside tile_0_0 corner so the other 3 tiles stay byte-identical.
    sess.apply(&[raise_cmd(&ids[0], [32.0, 32.0], 40.0)])
        .expect("sculpt tile_0_0");
    let sculpted_hash = canonical_map_hash(sess.map());
    assert_ne!(base_hash, sculpted_hash);
    sess.undo().expect("undo sculpt");
    assert_eq!(canonical_map_hash(sess.map()), base_hash);
    sess.redo().expect("redo sculpt");
    assert_eq!(canonical_map_hash(sess.map()), sculpted_hash);
    sess.save().expect("save sculpted map");

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let changed = tile_files
            .iter()
            .filter(|n| fs::metadata(terrain_dir.join(n)).unwrap().ino() != base_inodes[*n])
            .count();
        assert_eq!(changed, 1, "save must rewrite only the 1 changed tile");
    }
    let _ = base_inodes;
    drop(sess);

    let reopened = Session::open(&proj_dir).expect("reopen project");
    assert!(!reopened.dirty() && !reopened.recovered_from_autosave());
    assert_eq!(canonical_map_hash(reopened.map()), sculpted_hash);
    let h_peak = sample_displacement_height_at(&reopened.map().blocks, 32.0, 32.0, None)
        .expect("sample peak");
    assert!(h_peak > 10.0, "expected peak > 10 HU, got {h_peak}");

    let vmf_path = tmp.path().join("tiles_export.vmf");
    reopened.export_vmf(&vmf_path).expect("export VMF");
    let imported = Session::import_vmf(&vmf_path).expect("re-import VMF");
    let h_vmf = sample_displacement_height_at(&imported.map().blocks, 32.0, 32.0, None)
        .expect("sample VMF peak");
    assert!(
        (h_vmf - h_peak).abs() < 1e-3,
        "VMF drift {h_vmf} vs {h_peak}"
    );
    let (orig, imp) = (sorted_grids(&reopened), sorted_grids(&imported));
    assert_eq!(orig.len(), imp.len());
    for (a, b) in orig.iter().zip(&imp) {
        assert_eq!(
            (
                a.power,
                a.subdiv,
                a.flags,
                a.allowed_verts,
                &a.triangle_tags,
                &a.extra_vmf_blocks
            ),
            (
                b.power,
                b.subdiv,
                b.flags,
                b.allowed_verts,
                &b.triangle_tags,
                &b.extra_vmf_blocks
            )
        );
        assert!(
            (0..3).all(|i| (a.start_pos[i] - b.start_pos[i]).abs() < 1e-5)
                && (a.elevation - b.elevation).abs() < 1e-5
        );
        assert!(
            a.distances
                .iter()
                .zip(&b.distances)
                .all(|(x, y)| (x - y).abs() < 1e-5)
        );
        assert!(
            a.normals
                .iter()
                .zip(&b.normals)
                .chain(a.offsets.iter().zip(&b.offsets))
                .chain(a.offset_normals.iter().zip(&b.offset_normals))
                .all(|(x, y)| (0..3).all(|i| (x[i] - y[i]).abs() < 1e-5))
        );
        assert!(
            a.alphas
                .iter()
                .zip(&b.alphas)
                .all(|(x, y)| (x - y).abs() < 1e-4)
        );
    }
    assert_eq!(canonical_map_hash(reopened.map()), sculpted_hash);
}

#[test]
fn orphan_cleanup_and_path_traversal_rejection() {
    let tmp = TempDir::new("orphan");
    let proj_dir = tmp.path().join("orphan.mapire");
    let (mut sess, ids) = create_2x2_disp_session(&proj_dir);
    let terrain_dir = proj_dir.join("terrain");
    assert_eq!(list_disp_files(&terrain_dir).len(), 4);

    sess.apply(&[
        Command::Delete {
            target: ids[0].clone(),
        },
        Command::Delete {
            target: ids[1].clone(),
        },
    ])
    .expect("delete 2");
    sess.save().expect("save after delete");
    let remaining = list_disp_files(&terrain_dir);
    assert_eq!(remaining.len(), 2);
    assert!(
        !remaining
            .iter()
            .any(|n| n.starts_with(&ids[0]) || n.starts_with(&ids[1]))
    );
    drop(sess);

    let blocks_path = proj_dir.join("blocks.jsonl");
    let orig_blocks = fs::read_to_string(&blocks_path).expect("read blocks.jsonl");
    for bad in [
        "../secret.disp.json",
        "sub/evil.disp.json",
        "..\\evil.disp.json",
        "evil.json",
    ] {
        fs::write(&blocks_path, orig_blocks.replace(&remaining[0], bad)).expect("write tampered");
        let err = Session::open(&proj_dir).err().expect("traversal must fail");
        assert!(
            matches!(err, SessionError::InvalidFormat { .. }),
            "{bad}: {err:?}"
        );
    }
}

#[test]
fn legacy_dispinfo_raw_migration_and_sculpted_autosave_recovery() {
    let tmp = TempDir::new("legacy");
    let proj_dir = tmp.path().join("legacy.mapire");
    let (sess, ids) = create_2x2_disp_session(&proj_dir);
    drop(sess);

    let blocks_path = proj_dir.join("blocks.jsonl");
    let terrain_dir = proj_dir.join("terrain");
    for name in list_disp_files(&terrain_dir) {
        fs::remove_file(terrain_dir.join(name)).expect("remove tile");
    }
    let lines: Vec<String> = fs::read_to_string(&blocks_path)
        .expect("read blocks.jsonl")
        .lines()
        .map(|line| {
            let mut val: serde_json::Value = serde_json::from_str(line).expect("parse block");
            for face in val["faces"].as_array_mut().expect("faces") {
                let obj = face.as_object_mut().expect("face obj");
                if obj.remove("disp_tile").is_some() {
                    obj.insert(
                        "dispinfo_raw".to_owned(),
                        json!(sample_power2_dispinfo_raw([0.0, 0.0, 0.0], 32.0)),
                    );
                }
            }
            serde_json::to_string(&val).expect("serialize legacy block")
        })
        .collect();
    fs::write(&blocks_path, format!("{}\n", lines.join("\n"))).expect("write legacy");

    let mut migrated = Session::open(&proj_dir).expect("open legacy dispinfo_raw");
    let legacy_hash = canonical_map_hash(migrated.map());
    assert!(
        migrated
            .map()
            .blocks
            .iter()
            .all(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    );
    migrated.save().expect("upgrade legacy project");
    let upgraded = fs::read_to_string(&blocks_path).expect("read upgraded blocks.jsonl");
    assert!(upgraded.contains("\"disp_tile\""));
    assert!(!upgraded.contains("dispinfo_raw") && !upgraded.contains("\"displacement\""));
    assert_eq!(list_disp_files(&terrain_dir).len(), 4);

    let old_ck: SavedFilesChecksum =
        serde_json::from_value(json!({"map_toml":"aa","blocks_jsonl":"bb","objects_jsonl":"cc"}))
            .expect("legacy checksum");
    assert_eq!(old_ck.terrain_tiles, "");

    let committed_tile = terrain_dir.join(format!("{}_f5.disp.json", ids[0]));
    let committed_bytes = fs::read(&committed_tile).expect("read committed tile");
    migrated
        .apply(&[raise_cmd(&ids[0], [64.0, 64.0], 48.0)])
        .expect("sculpt before simulated crash");
    let autosaved_hash = canonical_map_hash(migrated.map());
    assert_ne!(autosaved_hash, legacy_hash);
    migrated.flush_autosave().expect("flush autosave");
    drop(migrated);

    assert_eq!(
        fs::read(&committed_tile).expect("committed untouched"),
        committed_bytes
    );
    let recovered = Session::open(&proj_dir).expect("recover sculpted autosave");
    assert!(recovered.recovered_from_autosave());
    assert_eq!(canonical_map_hash(recovered.map()), autosaved_hash);
}

#[test]
fn describe_documents_all_four_displacement_commands() {
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    for name in [
        "create_displacement",
        "sculpt_displacement",
        "subdivide_displacement",
        "stitch_displacements",
    ] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let doc = Session::describe(DescribeKind::Command, name).expect("describe command");
        assert!(!doc.summary.is_empty());
        let ex = doc.example.expect("example present");
        assert_eq!(
            parse_commands_json(&json!([ex]))
                .expect("valid example")
                .len(),
            1
        );
    }
}
