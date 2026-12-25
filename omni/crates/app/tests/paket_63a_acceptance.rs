//! Paket 6.3a Acceptance Suite (`omni-app`):
//! DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit labels,
//! fits `1280x720`), all 3 tabs (`Minimap`, `Config & Briefing`, `Release & FastDL`), mutual
//! exclusion + Escape + `Ctrl+K`, live `384x384` minimap preview + interactive editor annotations,
//! `SyncOverviewFrom3dCamera` + 1-step Undo, `ApplyConfigPreset` + `SaveReleaseConfig`,
//! `AtomicReleaseBump`, background `ExportReleaseBundle`, and `2D-Minimap` live sector header.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    DockTab, Lang, MINIMAP_PREVIEW_SIZE_PX, MinimapEditTool, Release63aState, ReleaseBundleStatus,
    ReleaseSheetTab, StudioHost, UiAction, UiAction52, UiAction53, UiAction61b, UiAction62,
    UiAction63a, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, MapBriefingConfig, MapConfigPresetId, MinimapAnnotation,
    MinimapAnnotationColor, MinimapCoordMode, MinimapStrokeKind, MinimapTheme,
    MinimapZoneOverlayKind, PositionSpec, ReleaseStage, Session,
    compute_minimap_overview_for_config, encode_vtf_72_bgr888_overview, render_minimap_for_config,
    sector_code_at_world,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn rel<'a>(h: &'a Harness<'_, HostState>) -> &'a Release63aState {
    &h.state().0.ui_state.studio_42b.release_63a
}

fn rel_mut<'a>(h: &'a mut Harness<'_, HostState>) -> &'a mut Release63aState {
    &mut h.state_mut().0.ui_state.studio_42b.release_63a
}

fn wait_bundle(h: &mut Harness<'_, HostState>) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while h.state().0.has_pending_background_work() && Instant::now() < deadline {
        h.state_mut().0.poll_external_updates();
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(!h.state().0.has_pending_background_work(), "worker timeout");
}

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_63a",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str, check_bounds: bool) {
    assert_eq!(
        h.state().2.fixed_rest_controls,
        EXPECTED_REST_CONTROLS,
        "{ctx}: fixed_rest_controls drift"
    );
    assert!(h.state().2.fixed_rest_controls <= 25);
    for role in [
        egui::accesskit::Role::Button,
        egui::accesskit::Role::Label,
        egui::accesskit::Role::CheckBox,
        egui::accesskit::Role::Slider,
    ] {
        for node in h.query_all_by_role(role) {
            let lbl = node.accesskit_node().label().unwrap_or_default();
            if role != egui::accesskit::Role::Label {
                assert!(!lbl.is_empty(), "{ctx}: unlabeled {role:?}");
            }
            for &ch in BANNED_GLYPHS {
                assert!(!lbl.contains(ch), "{ctx}: banned '{ch}' in `{lbl}`");
            }
            if check_bounds && role == egui::accesskit::Role::Button {
                let r = node.rect();
                assert!(
                    r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
                    "{ctx}: button `{lbl}` clips outside 1280x720: {r:?}"
                );
            }
        }
    }
}

fn assert_search_hit(h: &mut Harness<'_, HostState>, query: &str, label: &str) {
    h.state_mut().0.ui_state.show_search = true;
    h.state_mut().0.ui_state.search_query = query.to_owned();
    h.run_steps(2);
    assert!(
        h.query_all_by_role(egui::accesskit::Role::Button).any(|n| n
            .accesskit_node()
            .label()
            .is_some_and(|l| l.contains(label))),
        "Ctrl+K missing `{label}` for `{query}`"
    );
}

fn act63a(h: &mut Harness<'_, HostState>, a: UiAction63a) {
    h.state_mut().0.execute_ui_action(UiAction::Action63a(a));
}

fn blk(name: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(lo[0], lo[1], lo[2]),
            max: PositionSpec::absolute(hi[0], hi[1], hi[2]),
            material: Some(mat.to_owned()),
        },
    }
}

fn pt(name: &str, cls: &str, pos: [f64; 3], kvs: &[(&str, &str)]) -> Command {
    Command::Object {
        name: Some(name.to_owned()),
        classname: cls.to_owned(),
        origin: Some(PositionSpec::absolute(pos[0], pos[1], pos[2])),
        properties: kvs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_63a_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn populate_tunnel_and_skybox_map(sess: &mut Session) {
    sess.apply(&[
        blk(
            "floor",
            [-2048.0, -2048.0, -64.0],
            [2048.0, 2048.0, 0.0],
            "CONCRETE/CONCRETEFLOOR001A",
        ),
        blk(
            "tunnel_roof",
            [-512.0, -512.0, 160.0],
            [512.0, 512.0, 224.0],
            "CONCRETE/CONCRETEWALL001A",
        ),
        blk(
            "skybox_shell",
            [16000.0, 16000.0, 0.0],
            [16512.0, 16512.0, 512.0],
            "TOOLS/TOOLSSKYBOX",
        ),
        pt("sky_cam", "sky_camera", [16256.0, 16256.0, 256.0], &[]),
        pt("sp_be", "emp_info_player_imp", [-1024.0, 0.0, 16.0], &[]),
    ])
    .expect("populate tunnel + 3d skybox map");
}

#[test]
fn rest_chrome_de_en_all_tabs_world_card_and_ctrl_k() {
    for (lang, s1, s2, s3) in [
        (
            Lang::De,
            "Minimap, Config & Release (1024px / FastDL)",
            "3D-Kamera -> emp_info_map_overview",
            "Server-Release-Paket (.vtf/.cfg/.bsp.bz2)",
        ),
        (
            Lang::En,
            "Minimap, Config & Release (1024px / FastDL)",
            "3D Camera -> emp_info_map_overview",
            "Build Server Release Bundle (.vtf/.cfg/.bsp.bz2)",
        ),
    ] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_invariants(&h, "rest", true);

        h.state_mut().0.ui_state.dock_tab = DockTab::World;
        h.run_steps(2);
        assert!(
            h.query_by_label("Minimap, Config & Release").is_some(),
            "missing World tab Release card"
        );
        // World tab contains a scrollable skybox picker whose off-fold items extend past 720px.
        assert_invariants(&h, "world_tab", false);

        h.state_mut().0.ui_state.dock_tab = DockTab::Build;
        act63a(&mut h, UiAction63a::ToggleReleaseSheet);
        h.run_steps(2);
        assert_invariants(&h, "minimap_tab", true);

        h.state_mut().0.ui_state.studio_42b.release_63a.tab = ReleaseSheetTab::ConfigBriefing;
        h.run_steps(2);
        assert_invariants(&h, "config_tab", true);

        h.state_mut().0.ui_state.studio_42b.release_63a.tab = ReleaseSheetTab::ReleaseBump;
        h.run_steps(2);
        assert_invariants(&h, "release_tab", true);

        h.state_mut().0.ui_state.studio_42b.release_63a.open = false;
        assert_search_hit(&mut h, "fastdl", s1);
        assert_search_hit(&mut h, "emp_info_map_overview", s2);
        assert_search_hit(&mut h, "release", s3);
    }
}

#[test]
fn mutual_exclusion_escape_preview_camera_sync_config_bump_and_bundle_export() {
    let proj_dir = unique_temp_dir("proj");
    let out_dir = unique_temp_dir("out");
    let mut sess = Session::new_in(&proj_dir).expect("create temp project");
    populate_tunnel_and_skybox_map(&mut sess);
    let mut cfg = sess.resolved_release_config();
    cfg.map_name = "emp_canyon_a1".to_owned();
    sess.set_release_config(cfg);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
    act63a(&mut h, UiAction63a::ToggleReleaseSheet);
    assert!(rel(&h).open && !h.state().0.ui_state.terrain_sculpt.landscape.open);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action53(UiAction53::ToggleDressingSheet));
    assert!(!rel(&h).open);
    act63a(&mut h, UiAction63a::ToggleReleaseSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
    assert!(!rel(&h).open);
    act63a(&mut h, UiAction63a::ToggleReleaseSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action62(UiAction62::ToggleTacticsSheet));
    assert!(!rel(&h).open);
    act63a(&mut h, UiAction63a::ToggleReleaseSheet);
    h.run_steps(2);

    // Live 384x384 minimap preview with tunnel layer and 3D skybox exclusion.
    let st = rel(&h);
    let (sz, rgb) = st.preview_rgb.as_ref().expect("preview rgb generated");
    assert_eq!(*sz, MINIMAP_PREVIEW_SIZE_PX);
    assert_eq!(rgb.len(), (MINIMAP_PREVIEW_SIZE_PX as usize).pow(2) * 3);
    assert!(st.preview_overview.is_some());
    assert!(st.preview_tunnel_cells > 0, "expected tunnel cells");
    assert!(st.preview_excluded_skybox > 0, "expected excluded skybox");

    // 3D camera -> emp_info_map_overview + 1-step Undo.
    h.state_mut().0.cameras.perspective.position = glam::DVec3::new(320.0, -240.0, 960.0);
    h.state_mut().0.cameras.perspective.pitch_rad = (-45.0_f64).to_radians();
    h.state_mut().0.cameras.perspective.yaw_rad = 30.0_f64.to_radians();
    let undo_0 = h
        .state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .history()
        .undo_len();
    act63a(&mut h, UiAction63a::SyncOverviewFrom3dCamera);
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        assert_eq!(s.history().undo_len(), undo_0 + 1);
        let ent = s
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_info_map_overview")
            .expect("overview entity created");
        assert_eq!(
            ent.properties.get("origin").map(String::as_str),
            Some("320 -240 960")
        );
        // Negative `omni-view` pitch (-45 deg down) maps to positive Source pitch (+45 deg down).
        assert_eq!(
            ent.properties.get("angles").map(String::as_str),
            Some("45.0 30.0 0")
        );
        assert!(!ent.properties.contains_key("scale"));
        s.undo().unwrap();
        assert!(
            !s.map()
                .entities
                .iter()
                .any(|e| e.classname == "emp_info_map_overview")
        );
    }
    act63a(&mut h, UiAction63a::SyncOverviewFrom3dCamera);

    // Preset + custom briefing save.
    act63a(
        &mut h,
        UiAction63a::ApplyConfigPreset(MapConfigPresetId::FastEconomy),
    );
    assert_eq!(rel(&h).draft.refinery_multiplier, 2.0);
    rel_mut(&mut h).draft.briefing.imp_description = "Test BE Briefing".to_owned();
    rel_mut(&mut h).draft.briefing.nf_objective = "Test NF Goal".to_owned();
    act63a(&mut h, UiAction63a::SaveReleaseConfig);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        assert_eq!(
            s.resolved_release_config().briefing.imp_description,
            "Test BE Briefing"
        );
    }

    // Atomic bump: emp_canyon_a1 -> emp_canyon_a2 -> emp_canyon_rc1, then Undo/Redo syncs draft.
    act63a(&mut h, UiAction63a::AtomicReleaseBump(None));
    assert_eq!(rel(&h).draft.map_name, "emp_canyon_a2");
    act63a(
        &mut h,
        UiAction63a::AtomicReleaseBump(Some(ReleaseStage::Rc)),
    );
    assert_eq!(rel(&h).draft.map_name, "emp_canyon_rc1");
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        s.undo().unwrap();
        assert_eq!(s.resolved_release_config().map_name, "emp_canyon_a2");
    }
    h.run_steps(2);
    assert_eq!(rel(&h).draft.map_name, "emp_canyon_a2");
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        s.redo().unwrap();
        assert_eq!(s.resolved_release_config().map_name, "emp_canyon_rc1");
    }
    h.run_steps(2);
    assert_eq!(rel(&h).draft.map_name, "emp_canyon_rc1");

    // Unsaved draft.map_name is flushed before AtomicReleaseBump (never silently overwritten).
    rel_mut(&mut h).draft.map_name = "emp_renamed_a1".to_owned();
    act63a(&mut h, UiAction63a::AtomicReleaseBump(None));
    assert_eq!(rel(&h).draft.map_name, "emp_renamed_a2");
    act63a(
        &mut h,
        UiAction63a::AtomicReleaseBump(Some(ReleaseStage::Rc)),
    );
    assert_eq!(rel(&h).draft.map_name, "emp_renamed_rc1");

    // Missing compiled .bsp shows warning in Release checklist.
    rel_mut(&mut h).tab = ReleaseSheetTab::ReleaseBump;
    rel_mut(&mut h).write_fastdl_bz2 = true;
    h.run_steps(2);
    assert!(!rel(&h).compiled_bsp_found);
    assert!(
        h.query_by_label_contains("erst mit F9 kompilieren")
            .is_some()
    );

    // Seed fake compiled BSP so FastDL .bsp.bz2 runs in background worker.
    let build_dir = proj_dir.join("build");
    fs::create_dir_all(&build_dir).unwrap();
    fs::write(build_dir.join("emp_renamed_rc1.bsp"), b"VBSPFAKE_63A_DATA").unwrap();
    rel_mut(&mut h).custom_output_dir = Some(out_dir.clone());
    act63a(&mut h, UiAction63a::ExportReleaseBundle);
    assert!(matches!(
        rel(&h).bundle_status,
        ReleaseBundleStatus::Running { .. }
    ));
    wait_bundle(&mut h);
    match &rel(&h).bundle_status {
        ReleaseBundleStatus::Done {
            summary_de,
            summary_en,
            ..
        } => {
            assert!(summary_de.contains("9 Dateien") && summary_en.contains("9 files"));
        }
        other => panic!("unexpected bundle status: {other:?}"),
    }

    let name = "emp_renamed_rc1";
    for rel_p in [
        format!("materials/maps/{name}.vtf"),
        format!("materials/maps/{name}.vmt"),
        format!("materials/vgui/maps/{name}.vtf"),
        format!("materials/vgui/maps/{name}.vmt"),
        format!("resource/maps/{name}.txt"),
        format!("cfg/maps/{name}.cfg"),
        format!("maps/{name}.res"),
        format!("maps/{name}.bsp"),
        format!("maps/{name}.bsp.bz2"),
    ] {
        assert!(out_dir.join(&rel_p).is_file(), "missing `{rel_p}`");
    }
    assert_eq!(
        fs::metadata(out_dir.join(format!("materials/maps/{name}.vtf")))
            .unwrap()
            .len(),
        80 + 1024 * 1024 * 3
    );
    let txt = fs::read_to_string(out_dir.join(format!("resource/maps/{name}.txt"))).unwrap();
    assert!(txt.contains("Test BE Briefing") && txt.contains("Test NF Goal"));
    let cfg_txt = fs::read_to_string(out_dir.join(format!("cfg/maps/{name}.cfg"))).unwrap();
    assert!(cfg_txt.contains("emp_sv_refinery_multiplier 2"));

    // Escape closes the sheet cleanly.
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!rel(&h).open);
    let _ = fs::remove_dir_all(&proj_dir);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn interactive_minimap_editor_annotations_styles_and_2d_dock_sector() {
    let out_dir = unique_temp_dir("editor_out");
    let mut sess = Session::new_in_memory();
    populate_tunnel_and_skybox_map(&mut sess);
    let mut cfg = sess.resolved_release_config();
    cfg.map_name = "emp_editor_a1".to_owned();
    sess.set_release_config(cfg);

    let mut h = make_harness(sess, Lang::De);
    act63a(&mut h, UiAction63a::ToggleReleaseSheet);
    h.run_steps(2);
    for tool in [
        MinimapEditTool::View,
        MinimapEditTool::MainRoad,
        MinimapEditTool::Zone,
        MinimapEditTool::Label,
        MinimapEditTool::Erase,
    ] {
        rel_mut(&mut h).edit_tool = tool;
        h.run_steps(1);
        assert_invariants(&h, &format!("editor_{tool:?}_de"), true);
    }
    for lbl in [
        "Alle",
        "Rand",
        "Leiste",
        "Aus",
        "Classic",
        "Dark",
        "Höhenlinien",
        "Nord-Kompass (N)",
        "Taktik-Marker",
    ] {
        let node = h
            .query_by_label(lbl)
            .unwrap_or_else(|| panic!("missing `{lbl}`"));
        assert!(
            node.rect().max.x <= 920.0,
            "right-column `{lbl}` spilled outside 628px sheet: {:?}",
            node.rect()
        );
    }
    h.state_mut().0.ui_state.lang = Lang::En;
    rel_mut(&mut h).edit_tool = MinimapEditTool::Label;
    h.run_steps(2);
    assert_invariants(&h, "editor_label_en", true);

    let plain_rgb = rel(&h).preview_rgb.as_ref().unwrap().1.clone();
    let br = &mut rel_mut(&mut h).draft.briefing;
    br.editor.coord_mode = MinimapCoordMode::PerimeterOnly;
    br.editor.theme = MinimapTheme::TacticalDark;
    br.editor.annotations = vec![
        MinimapAnnotation::ZoneRect {
            kind: MinimapZoneOverlayKind::Danger,
            min_xy: [-300.0, -300.0],
            max_xy: [300.0, 300.0],
        },
        MinimapAnnotation::Polyline {
            kind: MinimapStrokeKind::MainRoad,
            width_hu: 192.0,
            points_xy: vec![[-1024.0, -512.0], [1024.0, 512.0]],
        },
        MinimapAnnotation::Label {
            pos_xy: [0.0, 0.0],
            text: "BRIDGE".to_owned(),
            color: MinimapAnnotationColor::Gold,
            scale: 1.1,
        },
    ];
    act63a(&mut h, UiAction63a::CommitMinimapEdits);
    let edited_rgb = rel(&h).preview_rgb.as_ref().unwrap().1.clone();
    assert_ne!(plain_rgb, edited_rgb, "edits must update 384px preview");

    // Eraser z-order: Label over ZoneRect erases Label first; Undo/Redo restores Clear.
    {
        let ov = rel(&h).preview_overview.clone().unwrap();
        let canvas = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(288.0, 288.0));
        let hit = omni_app::gui::pick_minimap_erase_target(
            &rel(&h).draft.briefing.editor.annotations,
            &ov,
            canvas,
            canvas.center(),
            0.0,
            0.0,
        );
        assert_eq!(hit, Some(2), "Label on top must erase before ZoneRect");
    }
    act63a(&mut h, UiAction63a::ClearAnnotations);
    assert!(rel(&h).draft.briefing.editor.annotations.is_empty());
    act63a(&mut h, UiAction63a::UndoLastAnnotation);
    assert_eq!(rel(&h).draft.briefing.editor.annotations.len(), 3);
    act63a(&mut h, UiAction63a::RedoLastAnnotation);
    assert!(rel(&h).draft.briefing.editor.annotations.is_empty());
    act63a(&mut h, UiAction63a::UndoLastAnnotation);
    assert_eq!(rel(&h).draft.briefing.editor.annotations.len(), 3);

    let (plain_vtf, expected_sec) = {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let c = s.resolved_release_config();
        assert_eq!(
            c.briefing.editor.coord_mode,
            MinimapCoordMode::PerimeterOnly
        );
        assert_eq!(c.briefing.editor.theme, MinimapTheme::TacticalDark);
        assert_eq!(c.briefing.editor.annotations.len(), 3);
        let ov = compute_minimap_overview_for_config(s.map(), &c);
        let plain = render_minimap_for_config(s.map(), &ov, 1024, &MapBriefingConfig::default());
        (
            encode_vtf_72_bgr888_overview(1024, 1024, &plain.rgb8).unwrap(),
            sector_code_at_world(&ov, 0.0, 0.0),
        )
    };
    rel_mut(&mut h).custom_output_dir = Some(out_dir.clone());
    act63a(&mut h, UiAction63a::ExportReleaseBundle);
    wait_bundle(&mut h);
    let vtf_bytes = fs::read(out_dir.join("materials/maps/emp_editor_a1.vtf")).unwrap();
    assert_eq!(vtf_bytes.len(), 80 + 1024 * 1024 * 3);
    assert_ne!(&vtf_bytes[80..], &plain_vtf[80..], "edits must bake VTF");

    rel_mut(&mut h).open = false;
    h.state_mut().0.cameras.perspective.position = glam::DVec3::new(0.0, 0.0, 512.0);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action62(UiAction62::ToggleMinimapDock));
    assert!(
        h.state()
            .0
            .ui_state
            .studio_42b
            .tactics_62
            .cached_minimap
            .is_some(),
        "2D-Minimap dock must populate cache immediately on open"
    );
    h.run_steps(2);
    assert_invariants(&h, "minimap_dock_sector", true);
    assert!(
        h.query_by_label_contains(&format!("[{expected_sec}]"))
            .is_some(),
        "missing [{expected_sec}] in dock header"
    );
    let _ = fs::remove_dir_all(&out_dir);
}
