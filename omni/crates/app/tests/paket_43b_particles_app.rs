//! Integration tests for live 3D `.pcf` particle preview in `omni-app` (Wave 3).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    AudioVfxTab, Lang, PlacementKind, StreamedParticleEffect, StudioHost, ToolKind, UiAction,
    UiAction43b, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{Command, PositionSpec, Session};
use omni_view::{ViewParticleEffect, ViewParticleLayerDef};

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
                        "vp_pcf",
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

fn particle_cmd(name: &str, effect: &str, origin: [f64; 3], start_active: &str) -> Command {
    let properties = BTreeMap::from([
        ("targetname".to_owned(), name.to_owned()),
        ("effect_name".to_owned(), effect.to_owned()),
        ("start_active".to_owned(), start_active.to_owned()),
    ]);
    Command::Object {
        name: Some(name.to_owned()),
        classname: "info_particle_system".to_owned(),
        origin: Some(PositionSpec::Absolute(origin)),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

fn drain_until_idle(host: &mut StudioHost) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while host.pending_asset_stream_count() > 0 && Instant::now() < deadline {
        host.drain_asset_streamer_for_tests(16);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(host.pending_asset_stream_count(), 0);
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

#[test]
fn async_particle_streaming_and_lru_eviction_re_request() {
    let mut host = StudioHost::new(
        Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
        Lang::De,
    );
    host.execute_ui_action(UiAction::Action43b(UiAction43b::RequestParticleEffect(
        "building_damage".to_owned(),
    )));
    host.execute_ui_action(UiAction::Action43b(UiAction43b::RequestParticleEffect(
        "explosion_nuke".to_owned(),
    )));
    assert!(host.pending_asset_stream_count() >= 1);
    drain_until_idle(&mut host);

    let dmg = host
        .ui_state
        .studio_43b
        .preview_particle("BUILDING_DAMAGE")
        .expect("streamed building_damage");
    assert!(dmg.effect.layers.len() >= 2, "expected child layers");
    let nuke = host
        .ui_state
        .studio_43b
        .preview_particle("explosion_nuke")
        .expect("streamed explosion_nuke");
    assert!(nuke.effect.layers.len() >= 3, "expected nuke child layers");

    let evicted_fn = |host: &mut StudioHost, key: String| {
        let fx = ViewParticleEffect {
            name: key.clone(),
            layers: vec![ViewParticleLayerDef::default()],
        };
        let evicted = host.ui_state.studio_43b.insert_particle_effect(
            key,
            Arc::new(StreamedParticleEffect {
                effect: fx,
                textures: Vec::new(),
            }),
        );
        for old in evicted {
            host.forget_particle_effect_for_tests(&old);
        }
    };
    host.ui_state.studio_43b.particle_preview_target_name = Some("building_damage".to_owned());
    for i in 0..=24 {
        evicted_fn(&mut host, format!("synthetic_fx_{i:02}"));
    }
    let st = &host.ui_state.studio_43b;
    assert!(st.preview_particle("building_damage").is_none());
    assert!(st.particle_preview_target_name.is_none());
    let before = host.pending_asset_stream_count();
    let req = UiAction::Action43b(UiAction43b::RequestParticleEffect(
        "building_damage".to_owned(),
    ));
    host.execute_ui_action(req);
    assert_eq!(host.pending_asset_stream_count(), before + 1);
    drain_until_idle(&mut host);
    assert!(
        host.ui_state
            .studio_43b
            .preview_particle("building_damage")
            .is_some()
    );
}

fn billboard_count(h: &mut Harness<'_, HostState>) -> usize {
    let arc = h.state().0.backend().session();
    let s = arc.lock().unwrap();
    h.state_mut()
        .0
        .build_overlay_state(&s)
        .particle_billboards
        .len()
}

#[test]
fn overlay_billboards_and_zero_idle_scene_bumps() {
    let mut empty_h = make_harness(Session::new_in_memory(), Lang::En);
    empty_h.run_steps(3);
    let v0 = empty_h.state().0.render_versions().0;
    std::thread::sleep(Duration::from_millis(45));
    empty_h.run_steps(3);
    assert_eq!(empty_h.state().0.render_versions().0, v0);
    assert_eq!(billboard_count(&mut empty_h), 0);

    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            particle_cmd("dmg_1", "building_damage", [0.0, 0.0, 64.0], "1"),
            particle_cmd("nuke_1", "explosion_nuke", [256.0, 0.0, 128.0], "0"),
        ])
        .unwrap();
    let nuke_id = sum.created_ids[1].clone();

    let mut h = make_harness(sess, Lang::En);
    h.state_mut().0.enqueue_map_assets_for_tests();
    drain_until_idle(&mut h.state_mut().0);
    h.state_mut()
        .0
        .ui_state
        .studio_43b
        .set_particle_paused_at(0.45);
    let active_count = billboard_count(&mut h);
    assert!(
        active_count > 0,
        "expected active building_damage billboards"
    );

    // Selecting inactive explosion_nuke previews it live in the viewport.
    {
        let arc = h.state().0.backend().session();
        arc.lock().unwrap().set_selection(vec![nuke_id]);
    }
    let with_nuke = billboard_count(&mut h);
    assert!(
        with_nuke > active_count,
        "expected nuke billboards ({with_nuke} vs {active_count})"
    );

    // Cutaway below origin hides both particle systems.
    h.state_mut().0.ui_state.studio_43a.z_cutaway_max = Some(0.0);
    assert_eq!(billboard_count(&mut h), 0);
    h.state_mut().0.ui_state.studio_43a.z_cutaway_max = None;

    // Paused particle systems cause ZERO scene_version bumps across idle frames.
    h.run_steps(2);
    let vp0 = h.state().0.render_versions().0;
    std::thread::sleep(Duration::from_millis(45));
    h.run_steps(2);
    assert_eq!(h.state().0.render_versions().0, vp0);

    // Resuming playback advances 30 Hz `particle_last_tick` WITHOUT bumping `scene_version`
    // (preserving ViewRenderer's zero-SceneMesh-rebuild particle-only dirty path!).
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43b(UiAction43b::ToggleParticlePlay));
    h.run_steps(1);
    let vt0 = h.state().0.render_versions().0;
    let tick0 = h.state().0.ui_state.studio_43b.particle_last_tick;
    std::thread::sleep(Duration::from_millis(50));
    h.run_steps(1);
    assert_eq!(
        h.state().0.render_versions().0,
        vt0,
        "30 Hz particle animation must NOT trigger full SceneMesh rebuild via scene_version"
    );
    assert!(
        h.state().0.ui_state.studio_43b.particle_last_tick > tick0,
        "expected playing particle map to advance 30 Hz particle_last_tick"
    );
}

#[test]
fn inspector_particle_card_controls_orbit_and_budgets() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[particle_cmd(
            "dmg_sel",
            "building_damage",
            [0.0, 0.0, 32.0],
            "1",
        )])
        .unwrap();
    sess.set_selection(vec![sum.created_ids[0].clone()]);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut()
        .0
        .ui_state
        .studio_43b
        .set_particle_paused_at(0.45);
    h.run_steps(2);
    assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(h.state().2.fixed_rest_controls <= 25);
    assert!(h.query_by_label_contains("3D-PARTIKEL").is_some());
    assert!(h.query_by_label("3D-Vorschau drehen").is_none());
    assert!(h.query_by_label_contains("cone_helper").is_none());
    drain_until_idle(&mut h.state_mut().0);

    h.state_mut().0.ui_state.lang = Lang::En;
    h.run_steps(2);
    assert!(h.query_by_label_contains("3D PARTICLE").is_some());
    assert!(h.query_by_label("Orbit 3D Preview").is_none());
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert_no_banned_glyphs_and_labeled(&h, "particle_inspector_en");

    let orbit_rect = h.get_by_label("Orbit 3D particle preview").rect();
    assert!(
        orbit_rect.min.x >= 958.0,
        "Particle card overflowed Right Inspector: min_x={}",
        orbit_rect.min.x
    );
    let c = orbit_rect.center();
    sim_drag(&mut h, c, c + egui::vec2(45.0, 0.0));
    let yaw = h.state().0.ui_state.studio_43b.particle_preview_yaw_deg;
    assert!((yaw - 35.0).abs() > 5.0, "expected drag orbit, got {yaw}");

    // Play / Pause / Replay / Reset controls
    h.get_by_label("Play particle preview").click();
    h.run_steps(2);
    assert!(h.state().0.ui_state.studio_43b.particle_playing);
    h.get_by_label("Pause particle preview").click();
    h.run_steps(2);
    assert!(!h.state().0.ui_state.studio_43b.particle_playing);
    h.get_by_label("Replay particles").click();
    h.run_steps(1);
    assert!(h.state().0.ui_state.studio_43b.particle_playing);
    assert!(h.state().0.ui_state.studio_43b.particle_sim_time_sec() < 0.25);
    h.get_by_label("Reset particle preview").click();
    h.run_steps(2);
    assert_eq!(
        h.state().0.ui_state.studio_43b.particle_preview_yaw_deg,
        35.0
    );
}

#[test]
fn audio_vfx_particle_browser_shows_live_preview_de_and_en() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[particle_cmd(
            "dmg_b",
            "building_damage",
            [0.0, 0.0, 0.0],
            "1",
        )])
        .unwrap();
    sess.set_selection(vec![sum.created_ids[0].clone()]);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.tool = ToolKind::Entity;
    h.state_mut().0.ui_state.placement_kind = PlacementKind::AudioVfx;
    h.state_mut().0.ui_state.studio_43b.audio_vfx_tab = AudioVfxTab::Particles;
    h.state_mut().0.ui_state.studio_43b.active_particle = "building_damage".to_owned();
    h.state_mut()
        .0
        .ui_state
        .studio_43b
        .set_particle_paused_at(0.45);
    h.run_steps(2);
    drain_until_idle(&mut h.state_mut().0);
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "particle_browser_de");

    let de_preview = h.get_by_label("Browser-Partikel drehen").rect();
    assert!(
        de_preview.max.x <= 258.0,
        "Browser preview overflowed Left Dock: max_x={}",
        de_preview.max.x
    );
    let search_rect = h.get_by_label("Partikel suchen...").rect();
    assert!(
        de_preview.min.y - search_rect.max.y >= 120.0,
        "Expected list height >= 120px above preview, got {}",
        de_preview.min.y - search_rect.max.y
    );

    h.state_mut().0.ui_state.lang = Lang::En;
    h.run_steps(2);
    assert!(h.query_by_label("Orbit browser particle preview").is_some());
    assert!(h.query_by_label("Apply to Selection").is_some());
    assert_no_banned_glyphs_and_labeled(&h, "particle_browser_en");
}
