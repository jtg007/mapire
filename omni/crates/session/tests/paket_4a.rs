use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    BlockSpec, Command, DEFAULT_STRUCTURAL_GRID_HU, DescribeKind, PositionSpec,
    STRUCTURAL_GRID_PRESETS, Session, canonical_map_hash, normalize_structural_grid_hu,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("omni_session_4a_{label}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn box_cmd(name: &str, origin: [f64; 3], size: [f64; 3], material: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(origin[0], origin[1], origin[2]),
            size,
            material: Some(material.to_owned()),
        },
    }
}

#[test]
fn tie_to_entity_and_move_to_world_lossless_across_save_and_vmf_roundtrip() {
    let tmp = TempDir::new("tie_roundtrip");
    let proj_dir = tmp.path().join("tie.mapire");
    let vmf_before = tmp.path().join("before.vmf");
    let vmf_tied = tmp.path().join("tied.vmf");
    let vmf_after = tmp.path().join("after.vmf");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    session
        .apply(&[
            box_cmd(
                "w1",
                [0.0, 0.0, 0.0],
                [128.0, 64.0, 64.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
            box_cmd(
                "w2",
                [128.0, 0.0, 0.0],
                [64.0, 64.0, 64.0],
                "DEV/DEV_MEASUREGENERIC01B",
            ),
        ])
        .expect("create blocks");
    let baseline_hash = canonical_map_hash(session.map());
    session.export_vmf(&vmf_before).expect("export before vmf");

    // Tie both world blocks to `func_detail`, save, reopen, resave -> byte-identical & hash-stable.
    session
        .apply(&[Command::TieToEntity {
            targets: vec!["w1".to_owned(), "w2".to_owned()],
            classname: "func_detail".to_owned(),
            name: Some("detail_grp".to_owned()),
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .expect("tie to func_detail");
    assert_eq!(session.map().blocks.len(), 0);
    assert_eq!(session.map().entities.len(), 1);
    let tied_hash = canonical_map_hash(session.map());
    session.save().expect("save tied");
    let objects_1 = fs::read(proj_dir.join("objects.jsonl")).expect("read objects #1");
    session.export_vmf(&vmf_tied).expect("export tied vmf");
    drop(session);

    let mut reopened = Session::open(&proj_dir).expect("reopen tied");
    assert_eq!(canonical_map_hash(reopened.map()), tied_hash);
    reopened.save().expect("resave tied");
    assert_eq!(
        fs::read(proj_dir.join("objects.jsonl")).expect("read objects #2"),
        objects_1
    );

    // Move back to worldspawn -> exact original canonical_map_hash restored!
    reopened
        .apply(&[Command::MoveToWorld {
            targets: vec!["detail_grp".to_owned()],
        }])
        .expect("move back to world");
    assert_eq!(reopened.map().entities.len(), 0);
    assert_eq!(reopened.map().blocks.len(), 2);
    assert_eq!(canonical_map_hash(reopened.map()), baseline_hash);
    reopened.save().expect("save restored");
    reopened.export_vmf(&vmf_after).expect("export after vmf");
    drop(reopened);

    // VMF roundtrip check on tied and restored maps.
    let imported_tied = Session::import_vmf(&vmf_tied).expect("import tied vmf");
    assert_eq!(imported_tied.map().blocks.len(), 0);
    assert_eq!(imported_tied.map().entities.len(), 1);
    assert_eq!(imported_tied.map().entities[0].classname, "func_detail");
    assert_eq!(imported_tied.map().entities[0].blocks.len(), 2);

    let imported_after = Session::import_vmf(&vmf_after).expect("import after vmf");
    let imported_before = Session::import_vmf(&vmf_before).expect("import before vmf");
    assert_eq!(
        canonical_map_hash(imported_after.map()),
        canonical_map_hash(imported_before.map()),
        "VMF roundtrip hash must match after TieToEntity <-> MoveToWorld"
    );
}

#[test]
fn structural_grid_guard_persistence_autofix_and_one_step_undo() {
    let tmp = TempDir::new("grid_guard");
    let proj_dir = tmp.path().join("grid_guard.mapire");

    let mut session = Session::new_empires_starter().expect("create starter");
    assert_eq!(session.structural_grid_hu(), DEFAULT_STRUCTURAL_GRID_HU);
    assert_eq!(STRUCTURAL_GRID_PRESETS, [0, 16, 32, 64]);
    assert_eq!(normalize_structural_grid_hu(24), 32);

    // Add one block aligned to 16 HU (off 32/64) and one off-grid angled block (both off-grid & VIS splitter).
    session
        .apply(&[
            box_cmd(
                "g16",
                [16.0, 0.0, 0.0],
                [64.0, 64.0, 64.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
            box_cmd(
                "off_wedge",
                [12.0, 128.0, 0.0],
                [64.0, 64.0, 64.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
            Command::ClipBlock {
                target: "off_wedge".to_owned(),
                plane_points: [[12.0, 128.0, 0.0], [76.0, 192.0, 0.0], [12.0, 128.0, 64.0]],
                flip: Some(false),
                cap_material: None,
                keep_both: false,
            },
        ])
        .expect("add test blocks");

    // 16 HU flags only `off_wedge`.
    let r16 = session.run_checks();
    assert_eq!(r16.structural_grid_hu, 16);
    let f16 = r16
        .findings
        .iter()
        .find(|f| f.code == "structural_off_grid")
        .expect("expected structural_off_grid at 16 HU");
    assert_eq!(f16.target_ids.len(), 1);

    // 32 & 64 HU flag both blocks; 0 HU disables guard.
    assert!(
        !session
            .run_checks_with_grid(64, 0)
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid")
    );
    let r32 = session.run_checks_with_grid(64, 32);
    assert_eq!(
        r32.findings
            .iter()
            .find(|f| f.code == "structural_off_grid")
            .expect("structural_off_grid at 32 HU")
            .target_ids
            .len(),
        2
    );

    // Persist `structural_grid_hu = 64` in `map.toml` across reopen.
    session.set_structural_grid_hu(48); // normalizes to 64
    assert_eq!(session.structural_grid_hu(), 64);
    session.save_as(&proj_dir).expect("save project");
    drop(session);

    let mut reopened = Session::open(&proj_dir).expect("reopen project");
    assert_eq!(reopened.structural_grid_hu(), 64);
    assert_eq!(reopened.run_checks().structural_grid_hu, 64);

    // Set back to 16 HU and run 1-click Auto-Fix: SnapBlocksToGrid + ConvertBrushToFuncDetail
    // must BOTH succeed cleanly in the same single undoable batch.
    reopened.set_structural_grid_hu(16);
    let undo_before = reopened.history().undo_len();
    let fx = reopened
        .apply_suggested_fixes(None)
        .expect("apply guardian auto-fixes");
    assert!(
        fx.applied_codes.iter().any(|c| c == "structural_off_grid"),
        "expected structural_off_grid in {:?}",
        fx.applied_codes
    );
    assert!(
        fx.applied_codes.iter().any(|c| c == "vis_splitter_brushes"),
        "expected vis_splitter_brushes in {:?}",
        fx.applied_codes
    );
    assert_eq!(fx.undo_depth, undo_before + 1);

    let after = reopened.run_checks();
    assert!(
        !after
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid"),
        "unexpected findings after auto-fix: {:?}",
        after.findings
    );

    // 1-step Undo restores the pre-fix state.
    reopened.undo().expect("undo auto-fix");
    let undone = reopened.run_checks();
    assert!(
        undone
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid")
    );
}

#[test]
fn structural_grid_autofix_skips_thin_walls_without_rollback() {
    let mut session = Session::new_empires_starter().expect("create starter");
    let bunker_id = session
        .apply(&[box_cmd(
            "thin_bunker",
            [-192.0, -128.0, 0.0],
            [384.0, 256.0, 160.0],
            "CONCRETE/CONCRETEWALL001A",
        )])
        .expect("create bunker")
        .created_ids[0]
        .clone();
    session
        .apply(&[
            Command::Hollow {
                target: bunker_id,
                wall_thickness: 16.0,
            },
            box_cmd(
                "off_32_pillar",
                [324.0, 4.0, 0.0],
                [64.0, 64.0, 128.0],
                "CONCRETE/CONCRETEWALL001A",
            ),
            box_cmd(
                "sloppy_pillar",
                [323.0, 3.0, 0.0],
                [64.0, 64.0, 128.0],
                "CONCRETE/CONCRETEWALL001A",
            ),
        ])
        .expect("hollow bunker and add pillars");

    // Switching Structural Grid to 32 HU flags 16-HU walls + both pillars.
    // 1-click Auto-Fix must skip unsnappable 16-HU walls instead of failing with MicroSolid,
    // snapping `off_32_pillar` in worldspawn to (320, 0, 0) and handling `sloppy_pillar` cleanly.
    session.set_structural_grid_hu(32);
    let fx = session
        .apply_suggested_fixes(None)
        .expect("auto-fix must not roll back on thin 16-HU walls");
    assert!(
        fx.applied_codes.iter().any(|c| c == "structural_off_grid"),
        "expected structural_off_grid applied, got: {fx:?}"
    );
    let world_pillar = session
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("off_32_pillar"))
        .expect("off_32_pillar remains in worldspawn");
    let bb = world_pillar.bounds().expect("pillar bounds");
    assert!((bb.min.x - 320.0).abs() < 1e-3 && (bb.min.y - 0.0).abs() < 1e-3);
    let detail_pillar = session
        .map()
        .entities
        .iter()
        .flat_map(|e| &e.blocks)
        .find(|b| b.name.as_deref() == Some("sloppy_pillar"))
        .expect("sloppy_pillar snapped and converted to func_detail");
    let dbb = detail_pillar.bounds().expect("detail pillar bounds");
    assert!((dbb.min.x - 320.0).abs() < 1e-3 && (dbb.min.y - 0.0).abs() < 1e-3);
}

#[test]
fn clipped_angled_brush_roundtrips_mapire_bit_exact_preserving_undo_history() {
    let tmp = TempDir::new("f64_roundtrip");
    let proj_dir = tmp.path().join("sloped_roof.mapire");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    // Exact gabled roof clip that produces irrational plane distance `-224.31127262122166`,
    // which previously drifted by 1 ULP without `serde_json/float_roundtrip` and dropped History!
    session
        .apply(&[
            box_cmd(
                "hut_roof_n",
                [-224.0, 0.0, 160.0],
                [448.0, 160.0, 112.0],
                "CONCRETE/CONCRETEFLOOR001A",
            ),
            Command::ClipBlock {
                target: "hut_roof_n".to_owned(),
                plane_points: [[0.0, 0.0, 272.0], [0.0, 160.0, 184.0], [64.0, 160.0, 184.0]],
                flip: Some(false),
                cap_material: None,
                keep_both: false,
            },
            Command::ClipBlock {
                target: "hut_roof_n".to_owned(),
                plane_points: [[0.0, 0.0, 256.0], [0.0, 160.0, 168.0], [64.0, 160.0, 168.0]],
                flip: Some(true),
                cap_material: None,
                keep_both: false,
            },
        ])
        .expect("build clipped roof");

    let hash_before = canonical_map_hash(session.map());
    assert_eq!(session.history().undo_len(), 1);
    session.save().expect("save sloped roof");
    drop(session);

    let reopened = Session::open(&proj_dir).expect("reopen sloped roof");
    assert_eq!(
        canonical_map_hash(reopened.map()),
        hash_before,
        "angled brush planes must roundtrip 0-ULP bit-exact through blocks.jsonl"
    );
    assert_eq!(
        reopened.history().undo_len(),
        1,
        "exact hash match must preserve saved Undo/Redo history across reopen"
    );
}

#[test]
fn describe_covers_all_paket_4a_commands_with_valid_examples() {
    let all = Session::describe(DescribeKind::Command, "all").expect("list commands");
    for cmd in [
        "tie_to_entity",
        "move_to_world",
        "hollow",
        "stamp_opening",
        "convex_merge",
        "snap_vertices",
        "align",
        "distribute",
        "center_origins",
    ] {
        assert!(
            all.topics.iter().any(|t| t == cmd),
            "missing `{cmd}` in COMMAND_TOPICS"
        );
        let doc = Session::describe(DescribeKind::Command, cmd).expect("describe command");
        let ex = doc.example.expect("command example");
        let parsed: Command = serde_json::from_value(ex.clone())
            .unwrap_or_else(|e| panic!("example for `{cmd}` failed to parse: {e} ({ex})"));
        let _ = parsed;
    }
}

#[cfg(not(windows))]
#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vbsp_seal_passes_hollow_stamp_opening_convex_merge_and_tie_roundtrip() {
    let tmp = TempDir::new("vbsp_4a");
    let vmf_path = tmp.path().join("paket_4a_seal.vmf");

    let mut session = Session::new_in_memory();
    session
        .apply(&[
            // Outer sealed skybox hull via Hollow.
            box_cmd(
                "outer_hull",
                [-512.0, -512.0, -64.0],
                [1024.0, 1024.0, 512.0],
                "TOOLS/TOOLSSKYBOX",
            ),
            Command::Hollow {
                target: "outer_hull".to_owned(),
                wall_thickness: 32.0,
            },
            // Interior building via Hollow, then doorway & window via StampOpening.
            box_cmd(
                "bunker",
                [-192.0, -192.0, 0.0],
                [384.0, 384.0, 192.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
        ])
        .expect("build outer hull and bunker box");
    let hollow_summary = session
        .apply(&[Command::Hollow {
            target: "bunker".to_owned(),
            wall_thickness: 16.0,
        }])
        .expect("hollow bunker");
    let bunker_wall_ids: Vec<String> = hollow_summary.created_ids;
    assert_eq!(bunker_wall_ids.len(), 6);

    let after_door = session
        .apply(&[
            // Stamp doorway on +X side of the hollow bunker (above the z=0..16 floor slab).
            Command::StampOpening {
                targets: bunker_wall_ids.clone(),
                cutter_id: None,
                cutter_box: Some([[144.0, -32.0, 16.0], [224.0, 32.0, 112.0]]),
                delete_cutter: false,
                cap_material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
            },
        ])
        .expect("stamp doorway");
    let remaining_bunker_ids: Vec<String> = bunker_wall_ids
        .into_iter()
        .filter(|id| !after_door.deleted_ids.contains(id))
        .chain(after_door.created_ids)
        .collect();

    session
        .apply(&[
            Command::StampOpening {
                targets: remaining_bunker_ids,
                cutter_id: None,
                cutter_box: Some([[-224.0, -48.0, 64.0], [-144.0, 48.0, 128.0]]),
                delete_cutter: false,
                cap_material: None,
            },
            // Two adjacent pillar halves merged via ConvexMerge.
            box_cmd(
                "pillar_a",
                [-32.0, -32.0, 16.0],
                [32.0, 32.0, 96.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
            box_cmd(
                "pillar_b",
                [0.0, -32.0, 16.0],
                [32.0, 32.0, 96.0],
                "DEV/DEV_MEASUREWALL01A",
            ),
            Command::ConvexMerge {
                targets: vec!["pillar_a".to_owned(), "pillar_b".to_owned()],
                new_name: Some("pillar_merged".to_owned()),
            },
            // Tie merged pillar to func_detail and move back to worldspawn.
            Command::TieToEntity {
                targets: vec!["pillar_merged".to_owned()],
                classname: "func_detail".to_owned(),
                name: Some("pillar_ent".to_owned()),
                properties: BTreeMap::new(),
                target_entity: None,
            },
            Command::MoveToWorld {
                targets: vec!["pillar_ent".to_owned()],
            },
            // Interior entity so VBSP verifies real leak-free containment.
            Command::Object {
                name: Some("lamp1".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 144.0)),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("stamp openings, merge pillar, tie/untie, add light");

    session.export_vmf(&vmf_path).expect("export vmf");
    let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("run real VBSP seal check");
    assert!(
        vbsp.success && !vbsp.leaked,
        "Paket 4.1a geometry failed real VBSP seal check: {vbsp:?}"
    );
}

#[test]
fn autofix_preserves_fine_detail_trim_without_coplanar_z_fighting() {
    let mut session = Session::new_empires_starter().expect("create starter");
    let out = session
        .apply(&[
            box_cmd(
                "console_base",
                [-104.0, -48.0, 48.0],
                [64.0, 96.0, 40.0],
                "METAL/METALWALL001A",
            ),
            box_cmd(
                "console_top",
                [-112.0, -56.0, 88.0],
                [80.0, 112.0, 8.0],
                "CONCRETE/CONCRETEFLOOR001A",
            ),
        ])
        .expect("place fine-detail console trim");
    let base_id = out.created_ids[0].clone();
    let top_id = out.created_ids[1].clone();

    // Even running `structural_off_grid` alone must refuse to snap `console_base` z_max `88 -> 96`
    // into `console_top` (`88..96`), which would create coplanar in-game Z-fighting.
    let _ = session
        .apply_suggested_fixes(Some(&["structural_off_grid".to_owned()]))
        .expect("overlap-safe snap");
    let base_solo = session
        .map()
        .blocks
        .iter()
        .find(|b| b.id == base_id)
        .expect("base still in worldspawn")
        .bounds()
        .expect("base bounds");
    assert!(
        (base_solo.max.z - 88.0).abs() < 1e-6,
        "overlap guard must block snapping console_base into console_top: {base_solo:?}"
    );

    let fx = session
        .apply_suggested_fixes(None)
        .expect("apply guardian auto-fixes");
    assert!(fx.applied_codes.iter().any(|c| c == "vis_splitter_brushes"));

    let find_bounds = |id: &str| {
        session
            .map()
            .blocks
            .iter()
            .chain(session.map().entities.iter().flat_map(|e| e.blocks.iter()))
            .find(|b| b.id == id)
            .expect("trim block must still exist")
            .bounds()
            .expect("valid bounds")
    };
    let top_in_detail = session
        .map()
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_detail"))
        .flat_map(|e| e.blocks.iter())
        .any(|b| b.id == top_id);
    assert!(top_in_detail, "8-HU console_top must move to func_detail");

    let base_bb = find_bounds(&base_id);
    let top_bb = find_bounds(&top_id);

    assert!(
        (base_bb.max.z - 88.0).abs() < 1e-6 && (top_bb.min.z - 88.0).abs() < 1e-6,
        "base={base_bb:?} top={top_bb:?} must abut cleanly at z=88 without overlapping"
    );
    assert!(
        (base_bb.min.x - -104.0).abs() < 1e-6 && (base_bb.max.x - -40.0).abs() < 1e-6,
        "overlap guard must keep console_base exact instead of pushing into console_top: {base_bb:?}"
    );
}
