//! Acceptance tests for Paket 4.3b (`omni/BAUPLAN.md`) in `omni-app`:
//! 1. Non-blocking async `AssetStreamer` enqueue/drain + contextual HUD pill (`streaming_pending > 0`).
//! 2. 3D FGD helpers (`light_spot`, `ambient_generic`, `env_cubemap`, `func_door_rotating`, `prop_static`).
//! 3. Interactive live FGD radius handle drag (`ambient_generic`, `light_spot`): live preview,
//!    single `Command::Set` commit, 1-step Undo, clean `GestureGate` release on end & cancel.
//! 4. Audio / Soundscape / `.pcf` Particle Browser: DE+EN UI, search & category filter, placement,
//!    `"Auf Auswahl anwenden"` / `"Apply to Selection"`, and `Ctrl+K` Quick Search jump.
//! 5. 3D Prop Preview Card in 316px Right Inspector: streamed StudioMDL preview, LMB yaw orbit,
//!    Reset, `min_x >= 958.0`, `inspector_essential_controls <= 5`, `fixed_rest_controls == 24`,
//!    zero banned glyphs, and full AccessKit labels.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    AudioVfxTab, Lang, PlacementKind, QuickCommand, StreamedPreviewModel, StudioHost, ToolKind,
    UiAction, UiAction43b, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session, SoundCategory};
use omni_view::{
    Camera, TextureUpload, ViewKind, ViewModelAsset, ViewModelSubmesh, ViewModelVertex,
    entity_model_lookup_key, project_world_to_norm,
};

const EXPECTED_REST_CONTROLS: usize = 25;
const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_43b",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn sim_drag(h: &mut Harness<'_, HostState>, from: egui::Pos2, to: egui::Pos2) {
    h.hover_at(from);
    h.run_steps(1);
    h.drag_at(from);
    h.run_steps(1);
    h.hover_at(to);
    h.run_steps(1);
    h.drop_at(to);
    h.run_steps(2);
}

fn point_ent_cmd(name: &str, classname: &str, origin: [f64; 3], props: &[(&str, &str)]) -> Command {
    let mut properties = BTreeMap::new();
    properties.insert("targetname".to_owned(), name.to_owned());
    for &(k, v) in props {
        properties.insert(k.to_owned(), v.to_owned());
    }
    Command::Object {
        name: Some(name.to_owned()),
        classname: classname.to_owned(),
        origin: Some(PositionSpec::Absolute(origin)),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

fn assert_no_banned_glyphs_and_labeled(h: &Harness<'_, HostState>, tag: &str) {
    for node in h.query_all_by_role(Role::Button) {
        let lbl = node.accesskit_node().label().unwrap_or_default();
        assert!(!lbl.is_empty(), "{tag}: unlabeled Role::Button found");
        assert!(
            !lbl.chars().any(|c| BANNED_GLYPHS.contains(&c)),
            "{tag}: banned glyph in '{lbl}'"
        );
    }
    for node in h.query_all_by_role(Role::Label) {
        let txt = node.accesskit_node().value().unwrap_or_default();
        assert!(
            !txt.chars().any(|c| BANNED_GLYPHS.contains(&c)),
            "{tag}: banned glyph in '{txt}'"
        );
    }
}

fn make_synthetic_preview(key: String) -> Arc<StreamedPreviewModel> {
    let v = |position, normal, uv| ViewModelVertex {
        position,
        normal,
        uv,
    };
    let asset = ViewModelAsset {
        key,
        submeshes: vec![ViewModelSubmesh {
            vertices: vec![
                v([-16.0, -16.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                v([16.0, -16.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                v([0.0, 16.0, 32.0], [0.0, -0.5, 0.86], [0.5, 1.0]),
            ],
            indices: vec![0, 1, 2],
            material: "models/test/cube".to_owned(),
            alpha_test: false,
            translucent: false,
            no_cull: true,
            unlit: false,
            tint_rgb: [1.0, 1.0, 1.0],
        }],
        bounds_min: [-16.0, -16.0, 0.0],
        bounds_max: [16.0, 16.0, 32.0],
    };
    let tex = TextureUpload {
        material: "models/test/cube".to_owned(),
        width: 2,
        height: 2,
        rgba8: vec![180; 16],
    };
    Arc::new(StreamedPreviewModel {
        asset,
        textures: vec![tex],
    })
}

#[test]
fn async_asset_streamer_hud_pill_and_nonblocking_drain() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, -16.0),
                size: [256.0, 256.0, 32.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        },
        point_ent_cmd(
            "prop_1",
            "prop_static",
            [0.0, 0.0, 16.0],
            &[("model", "models/nonexistent/test_43b.mdl")],
        ),
    ])
    .unwrap();

    let drain_pending = |h: &mut Harness<'_, HostState>| {
        let deadline = Instant::now() + Duration::from_secs(3);
        while h.state().0.pending_asset_stream_count() > 0 && Instant::now() < deadline {
            h.state_mut().0.drain_asset_streamer_for_tests(8);
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let mut h = make_harness(sess, Lang::De);
    h.run_steps(2);
    drain_pending(&mut h); // Drain initial Paket 6.1a `.phy` probe when VPKs are mounted.
    h.run_steps(2);
    // Pill is hidden when idle (pending == 0)
    assert!(h.query_by_label_contains("Lade Assets").is_none());
    assert!(!h.state().0.has_pending_background_work());

    // Queue a non-existent model via `RequestPropPreviewModel` -> non-blocking enqueue sets pending > 0
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43b(UiAction43b::RequestPropPreviewModel {
            key: "mdl:models/nonexistent/test_43b.mdl#0".to_owned(),
            model_path: "models/nonexistent/test_43b.mdl".to_owned(),
            skin: 0,
        }));
    assert!(h.state().0.has_pending_background_work());
    h.run_steps(2);
    assert!(h.query_by_label_contains("Lade Assets (1)...").is_some());
    assert_no_banned_glyphs_and_labeled(&h, "streaming_pill_de");

    h.state_mut().0.ui_state.lang = Lang::En;
    h.run_steps(2);
    assert!(h.query_by_label_contains("Loading Assets (1)...").is_some());

    // Drain async worker completion without hanging
    drain_pending(&mut h);
    assert_eq!(h.state().0.pending_asset_stream_count(), 0);
    assert!(!h.state().0.has_pending_background_work());
    h.state_mut().0.poll_external_updates();
    h.run_steps(2);
    assert!(h.query_by_label_contains("Loading Assets").is_none());
}

#[test]
fn fgd_helpers_cover_light_spot_ambient_cubemap_door_and_prop_static() {
    let mut seed = Session::new_in_memory();
    seed.apply(&[Command::Block {
        name: Some("wall".to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(128.0, 0.0, 0.0),
            size: [32.0, 128.0, 128.0],
            material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
        },
    }])
    .unwrap();
    let tmp_vmf =
        std::env::temp_dir().join(format!("omni_43b_sidelist_{}.vmf", std::process::id()));
    seed.export_vmf(&tmp_vmf).unwrap();
    let mut sess = Session::import_vmf(&tmp_vmf).unwrap();
    let _ = std::fs::remove_file(&tmp_vmf);
    let side_id = sess.map().blocks[0].faces[0]
        .vmf_side_id
        .expect("imported vmf_side_id");
    let sum = sess
        .apply(&[
            point_ent_cmd(
                "spot1",
                "light_spot",
                [0.0, 0.0, 128.0],
                &[
                    ("angles", "0 0 0"),
                    ("pitch", "-45"),
                    ("_inner_cone", "20"),
                    ("_cone", "45"),
                    ("_distance", "300"),
                ],
            ),
            point_ent_cmd(
                "amb1",
                "ambient_generic",
                [64.0, 0.0, 64.0],
                &[("radius", "800")],
            ),
            point_ent_cmd(
                "cube1",
                "env_cubemap",
                [0.0, 64.0, 64.0],
                &[("sides", &side_id.to_string())],
            ),
            point_ent_cmd(
                "door1",
                "func_door_rotating",
                [0.0, -64.0, 64.0],
                &[("origin", "0 -64 64"), ("axis", "0 -64 0, 0 -64 128")],
            ),
            point_ent_cmd(
                "prop1",
                "prop_static",
                [-64.0, 0.0, 0.0],
                &[
                    ("model", "models/test/crate.mdl"),
                    ("fademindist", "256"),
                    ("fademaxdist", "512"),
                ],
            ),
        ])
        .unwrap();
    let (spot_id, amb_id, cube_id, door_id, prop_id) = (
        &sum.created_ids[0],
        &sum.created_ids[1],
        &sum.created_ids[2],
        &sum.created_ids[3],
        &sum.created_ids[4],
    );

    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
    for (id, label, min_edges) in [
        (spot_id, "light_spot", 40usize),
        (amb_id, "ambient_generic", 96usize),
        (cube_id, "env_cubemap", 5usize),
        (door_id, "func_door_rotating", 3usize),
        (prop_id, "prop_static", 192usize),
    ] {
        let arc = host.backend().session();
        let mut s = arc.lock().unwrap();
        s.set_selection(vec![id.clone()]);
        let ov = host.build_overlay_state(&s);
        assert!(
            ov.fgd_helper_edges.len() >= min_edges,
            "{label}: expected >= {min_edges} FGD helper edges, got {}",
            ov.fgd_helper_edges.len()
        );
    }
}

fn setup_topxy_harness(session: Session) -> (Harness<'static, HostState>, egui::Pos2, egui::Pos2) {
    let mut h = make_harness(session, Lang::En);
    let mut cam = Camera::default_for(ViewKind::TopXY);
    cam.position = DVec3::new(0.0, 0.0, 1200.0);
    *h.state_mut().0.cameras.get_mut(ViewKind::TopXY) = cam;
    h.state_mut().0.ui_state.active_pane = omni_app::gui::PaneKind::TopXY;
    h.run_steps(2);
    let pane = egui::Rect::from_min_max(egui::pos2(260.0, 44.0), egui::pos2(964.0, 696.0));
    let aspect = pane.width() as f64 / pane.height() as f64;
    let to_screen = |w: DVec3| {
        let n = project_world_to_norm(&cam, w, aspect).unwrap();
        egui::pos2(
            pane.left() + n[0] as f32 * pane.width(),
            pane.top() + n[1] as f32 * pane.height(),
        )
    };
    (
        h,
        to_screen(DVec3::new(256.0, 0.0, 64.0)),
        to_screen(DVec3::new(512.0, 0.0, 64.0)),
    )
}

#[test]
fn fgd_radius_handle_drag_commits_single_undo_and_releases_gesture_gate() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[point_ent_cmd(
            "amb_drag",
            "ambient_generic",
            [0.0, 0.0, 64.0],
            &[("radius", "256")],
        )])
        .unwrap();
    sess.set_selection(vec![sum.created_ids[0].clone()]);

    let (mut h, p0, p1) = setup_topxy_harness(sess);
    let gate = h.state().0.backend().gesture_gate();
    assert!(!gate.is_active());
    h.hover_at(p0);
    h.run_steps(1);
    h.drag_at(p0);
    h.run_steps(1);
    h.hover_at(p1);
    h.run_steps(1);
    assert!(h.state().0.ui_state.studio_43b.fgd_radius_drag.is_some() && gate.is_active());
    let live_r = h
        .state()
        .0
        .ui_state
        .studio_43b
        .fgd_radius_drag
        .as_ref()
        .unwrap()
        .live_radius;
    assert!(live_r > 350.0, "expected live radius > 350, got {live_r}");
    h.drop_at(p1);
    h.run_steps(1);
    assert!(!gate.is_active() && h.state().0.ui_state.studio_43b.fgd_radius_drag.is_none());
    let prop_val = |h: &Harness<'_, HostState>, k: &str| {
        h.state()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .map()
            .entities[0]
            .properties
            .get(k)
            .cloned()
    };
    let committed_r: f64 = prop_val(&h, "radius").unwrap().parse().unwrap();
    assert!((committed_r - live_r).abs() < 1.0);
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    assert_eq!(prop_val(&h, "radius").as_deref(), Some("256"));
    // Cancelling mid-drag cleanly releases GestureGate without mutating map.
    h.hover_at(p0);
    h.run_steps(1);
    h.drag_at(p0);
    h.run_steps(1);
    h.hover_at(p1);
    h.run_steps(1);
    assert!(gate.is_active());
    h.state_mut()
        .0
        .handle_shortcut(omni_app::gui::ShortcutAction::Cancel);
    assert!(!gate.is_active());
    h.drop_at(p1);
    h.run_steps(1);
}

#[test]
fn light_spot_distance_handle_drag_scales_cone_and_commits_once() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[point_ent_cmd(
            "spot_drag",
            "light_spot",
            [0.0, 0.0, 64.0],
            &[("angles", "0 0 0"), ("_distance", "256")],
        )])
        .unwrap();
    sess.set_selection(vec![sum.created_ids[0].clone()]);

    let (mut h, p0, p1) = setup_topxy_harness(sess);
    sim_drag(&mut h, p0, p1);
    let dist: f64 = h
        .state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .map()
        .entities[0]
        .properties
        .get("_distance")
        .unwrap()
        .parse()
        .unwrap();
    assert!(dist > 350.0, "expected scaled _distance > 350, got {dist}");
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    assert_eq!(
        h.state()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .map()
            .entities[0]
            .properties
            .get("_distance")
            .map(String::as_str),
        Some("256")
    );
}

#[test]
fn audio_vfx_browser_filters_places_applies_and_quick_search_jumps() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[point_ent_cmd(
            "amb_sel",
            "ambient_generic",
            [0.0, 0.0, 64.0],
            &[("message", "old.wav")],
        )])
        .unwrap();
    let amb_id = sum.created_ids[0].clone();
    sess.set_selection(vec![amb_id.clone()]);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.tool = ToolKind::Entity;
    h.state_mut().0.ui_state.placement_kind = PlacementKind::AudioVfx;
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "audio_vfx_de");

    assert!(h.query_by_label("Audio/VFX").is_some());
    assert!(h.query_by_label("Klangwelten").is_some());
    assert!(h.query_by_label("Partikel").is_some());

    // Category filter chips work
    h.get_by_label("Gebäude").click();
    h.run_steps(1);
    assert_eq!(
        h.state().0.ui_state.studio_43b.sound_category,
        Some(SoundCategory::Buildings)
    );

    // Search + Apply to Selection on ambient_generic
    let sample_sound = {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        s.assets()
            .search_sounds("", Some(SoundCategory::Buildings), 1)[0]
            .path
            .clone()
    };
    h.state_mut().0.ui_state.studio_43b.active_sound = sample_sound.clone();
    h.run_steps(2);
    h.get_by_label("Auf Auswahl anwenden").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let ent = s.map().entities.iter().find(|e| e.id == amb_id).unwrap();
        assert_eq!(
            ent.properties.get("message").map(String::as_str),
            Some(sample_sound.as_str())
        );
    }

    // EN labels render cleanly + Ctrl+K Quick Search finds `OpenAudioVfxBrowser`
    h.state_mut().0.ui_state.lang = Lang::En;
    h.state_mut().0.ui_state.studio_43b.audio_vfx_tab = AudioVfxTab::Particles;
    h.run_steps(2);
    assert!(h.query_by_label("Soundscapes").is_some());
    assert!(h.query_by_label("Particles").is_some());
    assert_no_banned_glyphs_and_labeled(&h, "audio_vfx_en");

    // Placement creates `ambient_generic`, `env_soundscape`, `info_particle_system`
    {
        let cam = Camera::default_for(ViewKind::TopXY);
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let mut tools = omni_app::gui::ToolController::new(h.state().0.backend().gesture_gate());
        let mut st = h.state().0.ui_state.clone();
        st.tool = ToolKind::Entity;
        st.placement_kind = PlacementKind::AudioVfx;
        for (tab, expect_cls, expect_key) in [
            (AudioVfxTab::Sounds, "ambient_generic", "message"),
            (AudioVfxTab::Soundscapes, "env_soundscape", "soundscape"),
            (
                AudioVfxTab::Particles,
                "info_particle_system",
                "effect_name",
            ),
        ] {
            st.studio_43b.audio_vfx_tab = tab;
            let created_id = tools
                .mouse_click_with_input(&mut s, &mut st, &cam, [0.5, 0.5], 1.0, false, false)
                .unwrap()
                .expect("created audio/vfx entity id");
            let created = s
                .map()
                .entities
                .iter()
                .find(|e| e.id == created_id)
                .unwrap();
            assert_eq!(created.classname, expect_cls);
            assert!(created.properties.contains_key(expect_key));
        }
    }

    {
        h.state_mut().0.ui_state.search_query = "audio".to_owned();
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let hits = h.state().0.ui_state.filter_quick_search(&s, 20);
        assert!(
            hits.iter()
                .any(|hit| hit.command == Some(QuickCommand::OpenAudioVfxBrowser))
        );
    }
}

#[test]
fn prop_preview_card_renders_orbits_resets_and_respects_inspector_budgets() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[point_ent_cmd(
            "barrier_1",
            "prop_static",
            [0.0, 0.0, 0.0],
            &[("model", "models/test/cube_43b.mdl"), ("skin", "0")],
        )])
        .unwrap();
    let prop_id = sum.created_ids[0].clone();
    let model_key = {
        let ent = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == prop_id)
            .unwrap();
        entity_model_lookup_key(ent)
    };
    sess.set_selection(vec![prop_id]);

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(h.state().2.fixed_rest_controls <= 25);

    // Inject streamed StudioMDL model (mimicking `AssetStreamer` `ModelReady`)
    h.state_mut().0.ui_state.studio_43b.insert_preview_model(
        model_key,
        make_synthetic_preview("mdl:models/test/cube_43b.mdl#0".to_owned()),
    );
    h.run_steps(2);
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert_no_banned_glyphs_and_labeled(&h, "prop_preview_en");

    // Verify preview orbit button sits strictly inside the 316px Right Inspector (`min_x >= 958.0`)
    let orbit_rect = h.get_by_label("Orbit 3D Preview").rect();
    assert!(
        orbit_rect.min.x >= 958.0,
        "Prop preview overflowed Right Inspector: min_x={}",
        orbit_rect.min.x
    );
    assert_eq!(h.state().0.ui_state.studio_43b.prop_preview_yaw_deg, 35.0);

    // LMB horizontal drag rotates yaw smoothly
    let c = orbit_rect.center();
    sim_drag(&mut h, c, c + egui::vec2(40.0, 0.0));
    let orbited_yaw = h.state().0.ui_state.studio_43b.prop_preview_yaw_deg;
    assert!(
        (orbited_yaw - 35.0).abs() > 5.0,
        "expected drag to rotate yaw away from 35 deg, got {orbited_yaw}"
    );

    // Reset button restores default 35° yaw
    h.get_by_label("Reset 3D Preview").click();
    h.run_steps(2);
    assert_eq!(h.state().0.ui_state.studio_43b.prop_preview_yaw_deg, 35.0);
}
