//! Paket 6.3b Acceptance Suite (`omni-app`):
//! DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit labels,
//! fits `1280x720`), all 3 tabs of `"Himmel, Wetter & Stimmung"`, mutual exclusion + Escape +
//! `Ctrl+K`, end-to-end `Build3dSkyboxRing` + `ApplyAtmosphereFinish` + off-lock
//! `StageDetailAndRadAssets` + live detail budget pill + `PlaceVisHelpers` +
//! `PlaceRoofAwareWeather` + `PlaceRopeChain` + `PlaceTracktrain` + off-lock `ImportPanoramaPath`
//! (synthetic `.hdr`) -> `CUSTOM` badge visible in `skybox_picker` + full Undo!

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    DockTab, Lang, StudioHost, UiAction, UiAction52, UiAction53, UiAction61b, UiAction62,
    UiAction63a, UiAction63b, UiFrameMetrics, World63bState, World63bTab, World63bWorkerStatus,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, DETAIL_SPRITE_HARD_CAP, DETAIL_VBSP_FILENAME, FOLIAGE_RAD_FILENAME,
    PositionSpec, Session, global_asset_catalog,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn w63b<'a>(h: &'a Harness<'_, HostState>) -> &'a World63bState {
    &h.state().0.ui_state.studio_42b.world_63b
}

fn w63b_mut<'a>(h: &'a mut Harness<'_, HostState>) -> &'a mut World63bState {
    &mut h.state_mut().0.ui_state.studio_42b.world_63b
}

fn wait_workers(h: &mut Harness<'_, HostState>) {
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
                        "vp_63b",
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

fn act63b(h: &mut Harness<'_, HostState>, a: UiAction63b) {
    h.state_mut().0.execute_ui_action(UiAction::Action63b(a));
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_63b_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_synthetic_hdr_panorama(path: &PathBuf) {
    let (w, h) = (16usize, 8usize);
    let mut bytes = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let (r, g, b, e) = if y == 1 && x == 4 {
                // Bright warm sun spot in upper hemisphere.
                (250u8, 220u8, 170u8, 134u8)
            } else if y < 4 {
                // Clear alpine blue sky.
                (90u8, 145u8, 225u8, 129u8)
            } else {
                // Horizon/ground cool haze.
                (140u8, 160u8, 185u8, 128u8)
            };
            bytes.extend_from_slice(&[r, g, b, e]);
        }
    }
    fs::write(path, bytes).expect("write synthetic hdr panorama");
}

fn populate_world_map(sess: &mut Session) {
    sess.apply(&[
        Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-1024.0, -1024.0, -64.0),
                max: PositionSpec::absolute(1024.0, 1024.0, 0.0),
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        },
        Command::Block {
            name: Some("bunker_roof".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-256.0, -256.0, 160.0),
                max: PositionSpec::absolute(256.0, 256.0, 224.0),
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        },
        Command::Object {
            name: Some("fog".to_owned()),
            classname: "env_fog_controller".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
            properties: [
                ("fogenable", "1"),
                ("spawnflags", "1"),
                ("fogstart", "2048"),
                ("fogend", "16384"),
                ("fogcolor", "170 195 220"),
                ("farz", "49152"),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Set {
            target: "world".to_owned(),
            properties: [("skyname".to_owned(), "sky_day01_01".to_owned())]
                .into_iter()
                .collect(),
            remove: Vec::new(),
        },
    ])
    .expect("populate 6.3b world map");
}

#[test]
fn rest_chrome_de_en_all_tabs_world_card_ctrl_k_and_mutual_exclusion() {
    for (lang, card_lbl, s1, s2, s3) in [
        (
            Lang::De,
            "Himmel, Wetter & Stimmung",
            "Himmel, Wetter & Stimmung",
            "3D-Skybox-Ring erzeugen",
            "VIS-Helper erzeugen",
        ),
        (
            Lang::En,
            "Sky, Weather & Mood",
            "Sky, Weather & Mood",
            "Build 3D Skybox Ring",
            "Place VIS Helpers",
        ),
    ] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_invariants(&h, "rest", true);

        h.state_mut().0.ui_state.dock_tab = DockTab::World;
        h.run_steps(2);
        assert!(
            h.query_by_label(card_lbl).is_some(),
            "missing World tab 6.3b card `{card_lbl}`"
        );
        // World tab includes scrollable skybox picker whose off-fold items extend past 720px.
        assert_invariants(&h, "world_tab", false);

        h.state_mut().0.ui_state.dock_tab = DockTab::Build;
        act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
        h.run_steps(2);
        assert_invariants(&h, "tab_skybox", true);

        w63b_mut(&mut h).tab = World63bTab::AtmosphereDetail;
        h.run_steps(2);
        assert_invariants(&h, "tab_atmo", true);

        w63b_mut(&mut h).tab = World63bTab::VisAndFx;
        h.run_steps(2);
        assert_invariants(&h, "tab_vis", true);

        w63b_mut(&mut h).open = false;
        assert_search_hit(&mut h, "detail.vbsp", s1);
        assert_search_hit(&mut h, "skyboxfade", s2);
        assert_search_hit(&mut h, "viscluster", s3);
    }

    // Mutual exclusion across all studio sheets + Escape dismissal.
    let mut h = make_harness(Session::new_in_memory(), Lang::De);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
    assert!(w63b(&h).open && !h.state().0.ui_state.terrain_sculpt.landscape.open);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action53(UiAction53::ToggleDressingSheet));
    assert!(!w63b(&h).open);
    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
    assert!(!w63b(&h).open);
    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action62(UiAction62::ToggleTacticsSheet));
    assert!(!w63b(&h).open);
    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action63a(UiAction63a::ToggleReleaseSheet));
    assert!(!w63b(&h).open);

    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);
    h.run_steps(2);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!w63b(&h).open);
}

#[test]
fn end_to_end_ring_atmo_stage_vis_fx_panorama_custom_badge_and_undo() {
    let proj_dir = unique_temp_dir("proj");
    let hdr_path = proj_dir.join("alpine_test.hdr");
    write_synthetic_hdr_panorama(&hdr_path);
    let custom_sky = format!("omni_test_63b_{}", std::process::id());

    let mut sess = Session::new_in(&proj_dir).expect("create temp project");
    populate_world_map(&mut sess);

    let mut h = make_harness(sess, Lang::De);
    act63b(&mut h, UiAction63b::ToggleWorld63bSheet);

    // 1. 3D Skybox Ring (exact undivided sky_camera fogstart/fogend!).
    w63b_mut(&mut h).ring_cfg.include_abyss_cloud_sea = true;
    w63b_mut(&mut h).ring_cfg.include_skybox_fade = true;
    act63b(&mut h, UiAction63b::Build3dSkyboxRing);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let sky_cam = s
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "sky_camera")
            .expect("sky_camera created");
        assert_eq!(
            sky_cam.properties.get("fogstart").map(String::as_str),
            Some("2048")
        );
        assert_eq!(
            sky_cam.properties.get("fogend").map(String::as_str),
            Some("16384")
        );
    }

    // 2. Atmosphere finish + farz >= 49152 + detail.vbsp world property.
    act63b(&mut h, UiAction63b::ApplyAtmosphereFinish);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let m = s.map();
        assert!(
            m.entities
                .iter()
                .any(|e| e.classname == "env_tonemap_controller")
        );
        assert!(m.entities.iter().any(|e| e.classname == "env_sun"));
        assert!(m.entities.iter().any(|e| e.classname == "shadow_control"));
        assert_eq!(
            m.world_properties.get("detailvbsp").map(String::as_str),
            Some(DETAIL_VBSP_FILENAME)
        );
        let fog = m
            .entities
            .iter()
            .find(|e| e.classname == "env_fog_controller")
            .expect("fog exists");
        let farz: u32 = fog.properties["farz"].parse().unwrap();
        assert!(farz >= 49_152, "expected safe farz >= 49152, got {farz}");
    }

    // 3. Stage detail.vbsp + Foliage .rad off-lock + live budget pill on Tab 2.
    w63b_mut(&mut h).tab = World63bTab::AtmosphereDetail;
    act63b(&mut h, UiAction63b::StageDetailAndRadAssets);
    assert!(h.state().0.has_pending_background_work());
    wait_workers(&mut h);
    assert!(matches!(w63b(&h).status, World63bWorkerStatus::Done { .. }));
    assert!(proj_dir.join(DETAIL_VBSP_FILENAME).is_file());
    assert!(
        proj_dir
            .join("materials/omni_detail/detailsprites_v2.vtf")
            .is_file()
    );
    assert!(
        proj_dir
            .join("materials/omni_sky/skybox_forest_v1.vmt")
            .is_file()
    );
    assert!(proj_dir.join(FOLIAGE_RAD_FILENAME).is_file());
    h.run_steps(2);
    assert!(
        h.query_by_label_contains(&format!("/ {DETAIL_SPRITE_HARD_CAP}"))
            .is_some(),
        "missing live Detail-Sprites budget pill"
    );

    // 4. Plan cubemaps gracefully without crashing.
    act63b(&mut h, UiAction63b::PlanOrBakeCubemaps { run_bake: false });
    wait_workers(&mut h);
    assert!(!w63b(&h).cubemap_plan_summary.is_empty());

    // 5. VIS helpers + Weather + Rope Chain + Tracktrain.
    act63b(&mut h, UiAction63b::PlaceVisHelpers);
    act63b(&mut h, UiAction63b::PlaceRoofAwareWeather);
    act63b(&mut h, UiAction63b::PlaceRopeChain);
    act63b(&mut h, UiAction63b::PlaceTracktrain);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let m = s.map();
        assert!(
            m.entities
                .iter()
                .any(|e| e.classname == "func_precipitation")
        );
        assert!(m.entities.iter().any(|e| e.classname == "move_rope"));
        assert!(m.entities.iter().any(|e| e.classname == "keyframe_rope"));
        assert!(m.entities.iter().any(|e| e.classname == "func_tracktrain"));
        assert!(m.entities.iter().any(|e| e.classname == "path_track"));
    }

    // 6. Off-lock Panorama import (.hdr) -> registered as custom skybox + CUSTOM badge in picker!
    w63b_mut(&mut h).skyname = custom_sky.clone();
    w63b_mut(&mut h).face_size = 256;
    w63b_mut(&mut h).auto_sync_atmo = true;
    let undo_before_pano = h
        .state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .history()
        .undo_len();
    act63b(&mut h, UiAction63b::ImportPanoramaPath(hdr_path));
    assert!(h.state().0.has_pending_background_work());
    wait_workers(&mut h);
    assert!(
        matches!(w63b(&h).status, World63bWorkerStatus::Done { .. }),
        "expected Done status, got {:?}",
        w63b(&h).status
    );
    assert!(
        global_asset_catalog().is_custom_skybox(&custom_sky),
        "imported panorama must report is_custom_skybox == true"
    );
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        assert_eq!(s.history().undo_len(), undo_before_pano + 1);
        assert_eq!(
            s.map().world_properties.get("skyname").map(String::as_str),
            Some(custom_sky.as_str())
        );
    }

    // Switch to World tab and verify `CUSTOM` badge row is visible in skybox_picker!
    w63b_mut(&mut h).open = false;
    h.state_mut().0.ui_state.dock_tab = DockTab::World;
    h.state_mut().0.ui_state.skybox_list_open = true;
    h.state_mut().0.ui_state.skybox_query = custom_sky.clone();
    h.run_steps(2);
    assert!(
        h.query_by_label_contains(&format!("{custom_sky} CUSTOM"))
            .is_some(),
        "skybox_picker must render CUSTOM badge for `{custom_sky}`"
    );

    // Full Undo unwinds every mutation cleanly back to original `sky_day01_01`.
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        s.undo().unwrap();
        assert_eq!(
            s.map().world_properties.get("skyname").map(String::as_str),
            Some("sky_day01_01")
        );
        while s.history().undo_len() > 1 {
            s.undo().unwrap();
        }
        assert!(
            !s.map()
                .entities
                .iter()
                .any(|e| e.classname == "func_tracktrain")
        );
        assert!(
            !s.map()
                .entities
                .iter()
                .any(|e| e.classname == "func_precipitation")
        );
        assert!(
            !s.map()
                .entities
                .iter()
                .any(|e| e.classname == "env_tonemap_controller")
        );
    }

    let _ = fs::remove_dir_all(&proj_dir);
}
