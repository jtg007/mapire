//! Paket 3.2 integration tests: `.mapire` roundtrip of VMF fidelity metadata (including `\x1b`
//! I/O separators in hidden entities), path normalization/sanitization, Drag-&-Drop hover overlay
//! & file loading, Save/SaveAs/ExportVmf flows, and zero rest-chrome regression.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::file_dialogs::{
    FileDialogController, OpenTarget, has_project_ancestor, is_supported_drop_path,
    normalize_export_vmf_path, normalize_save_project_path, resolve_open_target,
    suggest_export_vmf_name, suggest_project_filename,
};
use omni_app::gui::{
    EditorUiState, Lang, StudioHost, UiAction, UiFrameMetrics, render_studio_frame,
    validate_shortcut_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session};

const EXPECTED_REST_CONTROLS: usize = 25;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("omni_p32_{tag}_{}_{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sample_rich_vmf_with_esc_hidden() -> String {
    format!(
        r#"versioninfo
{{
	"editorversion" "400"
	"editorbuild" "8864"
	"mapversion" "7"
	"formatversion" "100"
	"prefab" "0"
}}
visgroups
{{
	visgroup
	{{
		"name" "Core"
		"visgroupid" "5"
		"color" "100 180 240"
	}}
}}
viewsettings
{{
	"bSnapToGrid" "1"
	"bShowGrid" "1"
	"nGridSpacing" "32"
}}
world
{{
	"id" "1"
	"mapversion" "7"
	"classname" "worldspawn"
	"skyname" "sky_day01_01"
	solid
	{{
		"id" "200"
		side
		{{
			"id" "7771"
			"plane" "(0 0 0) (128 0 0) (128 128 0)"
			"material" "CONCRETE/CONCRETEFLOOR001A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		side
		{{
			"id" "7772"
			"plane" "(0 128 64) (128 128 64) (128 0 64)"
			"material" "CONCRETE/CONCRETEFLOOR001A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 -1 0 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		side
		{{
			"id" "7773"
			"plane" "(0 128 64) (0 0 64) (0 0 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		side
		{{
			"id" "7774"
			"plane" "(128 0 64) (128 128 64) (128 128 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[0 1 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		side
		{{
			"id" "7775"
			"plane" "(128 128 64) (0 128 64) (0 128 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		side
		{{
			"id" "7776"
			"plane" "(0 0 64) (128 0 64) (128 0 0)"
			"material" "DEV/DEV_MEASUREWALL01A"
			"uaxis" "[1 0 0 0] 0.25"
			"vaxis" "[0 0 -1 0] 0.25"
			"rotation" "0"
			"lightmapscale" "16"
			"smoothing_groups" "0"
		}}
		editor
		{{
			"color" "0 120 140"
			"groupid" "201"
			"visgroupid" "5"
			"visgroupshown" "1"
			"visgroupautoshown" "1"
		}}
	}}
	group
	{{
		"id" "201"
		editor
		{{
			"color" "100 200 0"
			"visgroupshown" "1"
			"visgroupautoshown" "1"
		}}
	}}
}}
entity
{{
	"id" "210"
	"classname" "info_overlay"
	"sides" "7772 7776"
	"origin" "64 64 64"
	editor
	{{
		"color" "220 30 220"
		"logicalpos" "[0 1500]"
	}}
}}
hidden
{{
	entity
	{{
		"id" "220"
		"classname" "logic_relay"
		"origin" "32 32 32"
		connections
		{{
			"OnTrigger" "door_a{esc}Open{esc}p1,p2{esc}0.5{esc}-1"
		}}
	}}
}}
cameras
{{
	"activecamera" "0"
	camera
	{{
		"position" "[-128 -128 192]"
		"look" "[64 64 32]"
	}}
}}
cordon
{{
	"mins" "(-256 -256 -64)"
	"maxs" "(256 256 256)"
	"active" "1"
}}
"#,
        esc = '\x1b'
    )
}

#[test]
fn session_mapire_roundtrip_preserves_vmf_side_ids_groups_cameras_cordon_and_esc_hidden() {
    let tmp = TempDirGuard::new("session_rt");
    let src_vmf = tmp.path().join("emp_arena_test.vmf");
    fs::write(&src_vmf, sample_rich_vmf_with_esc_hidden()).expect("write src vmf");

    let proj_dir = tmp.path().join("emp_arena_test.mapire");
    let mut sess = Session::import_vmf(&src_vmf).expect("import vmf");
    assert_eq!(suggest_export_vmf_name(&sess), "emp_arena_test_omni.vmf");

    // Duplicate the imported block + add a new block -> undo -> redo -> save `.mapire`.
    let orig_block_id = sess.map().blocks[0].id.clone();
    sess.apply(&[
        Command::Duplicate {
            target: orig_block_id,
            offset: [256.0, 0.0, 0.0],
            new_name: None,
        },
        Command::Block {
            name: Some("extra_cover".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(-128.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: None,
            },
        },
    ])
    .expect("apply edits");
    sess.save_as(&proj_dir).expect("save .mapire");
    drop(sess);

    // Reopen `.mapire` from disk, verify byte-identical re-save AND lossless VMF export.
    let mut reopened = Session::open(&proj_dir).expect("reopen .mapire");
    let before_toml = fs::read(proj_dir.join("map.toml")).expect("read map.toml 1");
    reopened.save().expect("resave");
    let after_toml = fs::read(proj_dir.join("map.toml")).expect("read map.toml 2");
    assert_eq!(before_toml, after_toml, "map.toml must be byte-identical");

    // Non-destructive guard must still protect the original imported `.vmf`.
    assert!(reopened.export_vmf(&src_vmf).is_err());

    let out_vmf = tmp.path().join("emp_arena_test_omni.vmf");
    reopened.export_vmf(&out_vmf).expect("export vmf");
    let exported = fs::read_to_string(&out_vmf).expect("read exported vmf");
    assert!(exported.contains("\"id\" \"7772\""));
    assert!(exported.contains("\"id\" \"7776\""));
    assert!(exported.contains("\"sides\" \"7772 7776\""));
    assert!(exported.contains("\"groupid\" \"201\""));
    assert!(exported.contains("\"logicalpos\" \"[0 1500]\""));
    assert!(exported.contains("\"activecamera\" \"0\""));
    assert!(exported.contains("\"mins\" \"(-256 -256 -64)\""));
    assert!(exported.contains("door_a\x1bOpen\x1bp1,p2\x1b0.5\x1b-1"));
}

#[test]
fn path_normalization_suggestions_and_open_target_resolution() {
    let tmp = TempDirGuard::new("paths");
    let vmf = tmp.path().join("emp_canyon.vmf");
    fs::write(&vmf, "world\n{\n}\n").unwrap();
    let proj = tmp.path().join("emp_canyon.mapire");
    fs::create_dir_all(&proj).unwrap();
    let map_toml = proj.join("map.toml");
    fs::write(&map_toml, "format_version = 1\n").unwrap();
    let empty_dir = tmp.path().join("not_a_project");
    fs::create_dir_all(&empty_dir).unwrap();
    let txt = tmp.path().join("readme.txt");
    fs::write(&txt, "hi").unwrap();

    assert_eq!(
        resolve_open_target(&vmf),
        Ok(OpenTarget::VmfFile(vmf.clone()))
    );
    assert_eq!(
        resolve_open_target(&proj),
        Ok(OpenTarget::ProjectDir(proj.clone()))
    );
    assert_eq!(
        resolve_open_target(&map_toml),
        Ok(OpenTarget::ProjectDir(proj.clone()))
    );
    assert!(resolve_open_target(&empty_dir).is_err());
    assert!(resolve_open_target(&txt).is_err());
    assert!(resolve_open_target(&tmp.path().join("missing.vmf")).is_err());

    assert!(is_supported_drop_path(&vmf));
    assert!(is_supported_drop_path(&proj));
    assert!(is_supported_drop_path(&map_toml));
    assert!(!is_supported_drop_path(&txt));

    // Preserves dots in versioned map names instead of stripping after the last dot!
    assert_eq!(
        normalize_save_project_path(PathBuf::from("/maps/emp_canyon_v1.2")),
        PathBuf::from("/maps/emp_canyon_v1.2.mapire")
    );
    assert_eq!(normalize_save_project_path(proj.join("map.toml")), proj);
    assert_eq!(
        normalize_export_vmf_path(PathBuf::from("/maps/emp_canyon_v1.2")),
        PathBuf::from("/maps/emp_canyon_v1.2.vmf")
    );

    let sess = Session::new_in_memory();
    assert_eq!(suggest_project_filename(&sess), "untitled.mapire");
    assert_eq!(suggest_export_vmf_name(&sess), "untitled.vmf");

    // Audit regression: `remember_path` on `map.toml` must climb out of `.mapire/`, and
    // `has_project_ancestor` must block nesting `.mapire` inside `.mapire`.
    let mut ctrl = FileDialogController::default();
    ctrl.remember_path(&map_toml);
    assert_eq!(ctrl.last_dir(), Some(tmp.path()));
    assert!(has_project_ancestor(&proj.join("nested.mapire")));
    assert!(!has_project_ancestor(&proj));

    // Audit regression: relative `map.toml` normalizes to `.` instead of failing.
    assert_eq!(
        normalize_save_project_path(PathBuf::from("map.toml")),
        PathBuf::from(".")
    );
    // Audit regression: empty `.mapire` dir without `map.toml` is not falsely marked supported.
    let fake_mapire = tmp.path().join("empty.mapire");
    fs::create_dir_all(&fake_mapire).unwrap();
    assert!(!is_supported_drop_path(&fake_mapire));
}

#[test]
fn studio_host_drag_and_drop_save_export_and_popover_keep_23_rest_controls() {
    validate_shortcut_table().expect("shortcuts valid");
    let tmp = TempDirGuard::new("dnd_host");
    let src_vmf = tmp.path().join("drop_map.vmf");
    fs::write(&src_vmf, sample_rich_vmf_with_esc_hidden()).unwrap();
    let bad_file = tmp.path().join("notes.txt");
    fs::write(&bad_file, "not a map").unwrap();

    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    let mut host = StudioHost::new(backend, Lang::En);

    // Hover -> Drop `.vmf` -> Save `.mapire` -> Re-drop same `.mapire` (no AlreadyLocked!) -> Export.
    host.on_file_hovered(src_vmf.clone());
    assert_eq!(
        host.ui_state.hovered_drop_path.as_deref(),
        Some(src_vmf.as_path())
    );
    host.on_file_hover_cancelled();
    assert!(host.ui_state.hovered_drop_path.is_none());

    host.on_file_dropped(src_vmf.clone());
    assert!(host.ui_state.hovered_drop_path.is_none());
    {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        assert_eq!(sess.map().blocks.len(), 1);
        assert_eq!(sess.map().blocks[0].faces[1].vmf_side_id, Some(7772));
        assert!(sess.map().vmf_extra.cameras_raw.is_some());
    }

    let proj_target = tmp.path().join("drop_saved_v1.2");
    host.save_project_to_path(proj_target);
    let expected_proj_dir = tmp.path().join("drop_saved_v1.2.mapire");
    assert!(expected_proj_dir.join("map.toml").is_file());

    // Audit regression: saving via relative vs canonical path to the SAME project must succeed
    // without self-`AlreadyOwned` lock error, and nesting inside `.mapire` must be blocked.
    host.save_project_to_path(expected_proj_dir.join("."));
    assert!(
        host.ui_state
            .compile_log
            .last()
            .is_some_and(|l| l.starts_with("Saved "))
    );
    host.save_project_to_path(expected_proj_dir.join("nested.mapire"));
    assert!(
        host.ui_state
            .compile_log
            .last()
            .is_some_and(|l| l.contains("cannot nest"))
    );

    // Audit regression: stale Inspector drafts clear on map reload.
    host.ui_state.inspector_last_target = Some("200".to_owned());
    host.ui_state
        .inspector_entity_drafts
        .insert("origin".to_owned(), "1 2 3".to_owned());
    host.on_file_dropped(src_vmf.clone());
    assert!(host.ui_state.inspector_last_target.is_none());
    assert!(host.ui_state.inspector_entity_drafts.is_empty());

    // Dropping the ALREADY-open `.mapire` folder after re-saving must not fail with AlreadyLocked!
    host.save_project_to_path(expected_proj_dir.clone());
    host.on_file_dropped(expected_proj_dir.clone());
    assert!(
        host.ui_state
            .compile_log
            .last()
            .is_some_and(|l| l.contains("Already open"))
    );

    // Exporting VMF to an explicit path preserves `7772` and `cordon`.
    let vmf_out = tmp.path().join("exported_v1.2");
    host.export_vmf_to_path(vmf_out);
    let out_file = tmp.path().join("exported_v1.2.vmf");
    assert!(out_file.is_file());
    let out_text = fs::read_to_string(&out_file).unwrap();
    assert!(out_text.contains("\"id\" \"7772\""));
    assert!(out_text.contains("\"mins\" \"(-256 -256 -64)\""));

    // Dropping an unsupported file keeps the current map intact and logs cleanly.
    host.on_file_dropped(bad_file);
    assert!(host.ui_state.show_shelf);
    assert!(
        host.ui_state
            .compile_log
            .last()
            .is_some_and(|l| l.contains("Unsupported file"))
    );

    // Verify Project Popover exposes all file actions + drop overlay renders cleanly with 23 rest controls.
    struct PopState {
        ui_state: EditorUiState,
        session: Session,
        actions: Rc<RefCell<Vec<UiAction>>>,
        metrics: Rc<RefCell<UiFrameMetrics>>,
    }
    let state = PopState {
        ui_state: EditorUiState {
            show_project_popover: true,
            hovered_drop_path: Some(src_vmf),
            ..EditorUiState::default()
        },
        session: Session::new_in_memory(),
        actions: Rc::new(RefCell::new(Vec::new())),
        metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let mut harness = Harness::new_ui_state(
        |ui, st: &mut PopState| {
            let (acts, m) = render_studio_frame(ui, &mut st.ui_state, &st.session);
            *st.actions.borrow_mut() = acts;
            *st.metrics.borrow_mut() = m;
        },
        state,
    );
    harness.run_steps(2);
    assert_eq!(
        harness.state().metrics.borrow().fixed_rest_controls,
        EXPECTED_REST_CONTROLS
    );
    assert!(harness.query_by_label("Open VMF / Map...").is_some());
    assert!(harness.query_by_label("Open .mapire Folder...").is_some());
    assert!(harness.query_by_label("Save As...").is_some());
    assert!(harness.query_by_label("Export Source VMF...").is_some());

    harness.get_by_label("Save As...").click();
    harness.run_steps(1);
    assert!(harness.state().actions.borrow().contains(&UiAction::SaveAs));
}
