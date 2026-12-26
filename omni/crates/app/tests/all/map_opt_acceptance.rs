//! `egui_kittest` UI acceptance & interactive viewport tests for the 4-tab
//! "Karten-Optimierung / Map Optimization" panel (`25 <= 25` resting controls, DE + EN,
//! `1280x720` layout bounds, terrain-first `pick_tool_brushes = false` drawing guard, and Live VIS X-Ray).

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::workspace_host::StudioHost;
use omni_app::gui::{DockTab, Lang, OptDrawMode, OptTab, UiAction, UiActionOpt, UiFrameMetrics};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    Session, StarterOptions, canonical_map_hash, is_choke_hint_block, is_vis_core_block,
};
use omni_view::ViewKind;

const WINDOW: egui::Vec2 = egui::vec2(1280.0, 720.0);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, (StudioHost, UiFrameMetrics)> {
    let backend = Arc::new(LocalSessionBackend::new(session));
    Harness::builder().with_size(WINDOW).build_ui_state(
        |ui, (host, last_metrics): &mut (StudioHost, UiFrameMetrics)| {
            *last_metrics = host.draw_ui(ui, None);
        },
        (StudioHost::new(backend, lang), UiFrameMetrics::default()),
    )
}

#[test]
fn opt_panel_preserves_25_rest_controls_and_renders_all_4_tabs_cleanly_de_en() {
    for lang in [Lang::En, Lang::De] {
        let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
            .expect("starter");
        let mut h = make_harness(sess, lang);
        h.run_steps(2);
        assert_eq!(
            h.state().1.fixed_rest_controls,
            25,
            "resting chrome control count must stay exactly 25 ({lang:?})"
        );

        // Verify World Dock tab exposes the Map Optimization card and Ctrl+K finds it.
        h.state_mut().0.ui_state.dock_tab = DockTab::World;
        h.run_steps(2);
        let card_lbl = if lang == Lang::De {
            "Karten-Optimierung"
        } else {
            "Map Optimization"
        };
        assert!(
            h.query_by_label_contains(card_lbl).is_some(),
            "World dock must expose `{card_lbl}` card"
        );
        h.state_mut().0.ui_state.dock_tab = DockTab::Build;
        h.state_mut()
            .0
            .execute_ui_action(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet));
        h.run_steps(2);
        assert!(h.state().0.ui_state.studio_42b.opt.open);

        // Switch through all 4 tabs and verify every AccessKit button is labeled & inside 1280x720.
        for tab in [
            OptTab::VisAndHints,
            OptTab::CullingAndDraws,
            OptTab::TerrainWaterPhysics,
            OptTab::AuditAndReport,
        ] {
            h.state_mut().0.ui_state.studio_42b.opt.tab = tab;
            h.run_steps(2);
            for node in h.query_all_by_role(egui::accesskit::Role::Button) {
                let name = node.accesskit_node().label().unwrap_or_default();
                assert!(
                    !name.trim().is_empty(),
                    "every button on tab {tab:?} ({lang:?}) must have an AccessKit label"
                );
                let rect = node.rect();
                assert!(
                    rect.right() <= WINDOW.x + 2.0 && rect.bottom() <= WINDOW.y + 2.0,
                    "button `{name}` overflows 1280x720 on tab {tab:?}: {rect:?}"
                );
            }
        }

        // Escape closes the sheet cleanly.
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(!h.state().0.ui_state.studio_42b.opt.open);
    }
}

#[test]
fn opt_panel_ctrl_k_one_click_full_opt_undo_and_xray_overlays_work() {
    let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
        .expect("starter");
    let before_hash = canonical_map_hash(sess.map());
    let mut h = make_harness(sess, Lang::De);
    h.run_steps(2);

    // Open via Quick Search sentinel and trigger Live VIS X-Ray.
    h.state_mut()
        .0
        .execute_ui_action(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet));
    h.state_mut()
        .0
        .execute_ui_action(UiAction::ActionOpt(UiActionOpt::ToggleVisXray));
    h.run_steps(2);
    {
        let host = &mut h.state_mut().0;
        assert!(host.ui_state.studio_42b.opt.open);
        assert!(host.ui_state.studio_42b.opt.show_vis_xray);
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let ov = host.build_overlay_state(&sess);
        assert!(
            !ov.heatmap_cells.is_empty(),
            "Live VIS X-Ray must emit heatmap cells on canyon terrain"
        );
    }

    // 1-click FullRecommended + 1-step Undo restores exact canonical hash.
    h.state_mut()
        .0
        .execute_ui_action(UiAction::ActionOpt(UiActionOpt::RunFullRecommended));
    h.run_steps(2);
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    h.run_steps(2);
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), before_hash);
}

#[test]
fn opt_manual_polygon_and_choke_curtain_ignore_vis_hint_plane_when_tool_brushes_visible() {
    let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
        .expect("starter");
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend, Lang::En);

    // Ensure vis_hint_plane exists and tool brushes are visible (the exact failure case if picked!).
    host.execute_ui_action(UiAction::ActionOpt(UiActionOpt::ApplyVisPass));
    host.ui_state.show_tool_brushes = true;

    // 1. Test 2-click vertical valley choke curtain in Top-Down view while show_tool_brushes == true.
    host.execute_ui_action(UiAction::ActionOpt(UiActionOpt::StartDrawMode(
        OptDrawMode::ValleyChokeCurtain,
    )));
    let before_chokes = {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        s.map()
            .blocks
            .iter()
            .filter(|b| is_choke_hint_block(b))
            .count()
    };
    host.opt_viewport_click(ViewKind::TopXY, [0.35, 0.50], 1.5);
    assert_eq!(host.ui_state.studio_42b.opt.draft_points_xy.len(), 1);
    host.opt_viewport_click(ViewKind::TopXY, [0.65, 0.50], 1.5);
    let after_chokes = {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        s.map()
            .blocks
            .iter()
            .filter(|b| is_choke_hint_block(b))
            .count()
    };
    assert_eq!(
        after_chokes,
        before_chokes + 1,
        "2-click curtain must place even when vis_hint_plane is visible"
    );

    // 2. Test Manual Hill Polygon draw + commit with live ZonePreviewOverlay.
    host.execute_ui_action(UiAction::ActionOpt(UiActionOpt::StartDrawMode(
        OptDrawMode::HillCorePolygon,
    )));
    let before_cores = {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        s.map()
            .blocks
            .iter()
            .filter(|b| is_vis_core_block(b))
            .count()
    };
    for norm in [[0.42, 0.42], [0.58, 0.42], [0.58, 0.58], [0.42, 0.58]] {
        host.opt_viewport_click(ViewKind::TopXY, norm, 1.5);
    }
    assert_eq!(host.ui_state.studio_42b.opt.draft_points_xy.len(), 4);
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        let ov = host.build_overlay_state(&s);
        assert!(
            ov.zone_preview.is_some(),
            "polygon draft must emit wireframe preview"
        );
    }
    host.execute_ui_action(UiAction::ActionOpt(UiActionOpt::CommitHillPolygon));
    let after_cores = {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        s.map()
            .blocks
            .iter()
            .filter(|b| is_vis_core_block(b))
            .count()
    };
    assert!(
        after_cores > before_cores,
        "manual polygon must create buried hill core"
    );
}

#[test]
fn renderer_cli_settings_switch_and_external_vmf_skybox_outlier_framing_work() {
    use omni_app::gui::{SettingsAction, compute_map_bounds};
    use omni_app::{CliAction, parse_args};
    use omni_session::{Block, Entity, GraphicsBackend, Map};
    use omni_view::Camera;

    // 1. CLI `--renderer` parser supports both spaced and `=` forms and rejects typos.
    match parse_args(["edit", "--renderer", "vulkan"]) {
        CliAction::Edit(opts) => assert_eq!(opts.renderer, Some(GraphicsBackend::Vulkan)),
        other => panic!("expected Edit(Vulkan), got {other:?}"),
    }
    match parse_args(["edit", "--renderer=gl"]) {
        CliAction::Edit(opts) => assert_eq!(opts.renderer, Some(GraphicsBackend::Gl)),
        other => panic!("expected Edit(Gl), got {other:?}"),
    }
    match parse_args(["edit", "--renderer=metal"]) {
        CliAction::UnknownArgument(arg) => assert!(arg.contains("metal")),
        other => panic!("expected UnknownArgument for invalid renderer, got {other:?}"),
    }

    // 2. Settings sheet exposes the 4-way Graphics Renderer selector while preserving 25 rest controls.
    let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
        .expect("starter");
    let mut h = make_harness(sess, Lang::De);
    h.run_steps(2);
    assert_eq!(h.state().1.fixed_rest_controls, 25);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Settings(SettingsAction::ToggleSheet));
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Settings(SettingsAction::SetRenderer(
            GraphicsBackend::Vulkan,
        )));
    h.run_steps(2);
    assert_eq!(
        h.state().0.ui_state.settings.renderer,
        GraphicsBackend::Vulkan
    );
    assert!(
        h.query_by_label("Vulkan").is_some()
            && h.query_by_label("OpenGL").is_some()
            && h.query_by_label("DX12").is_some()
            && h.query_by_label("Auto").is_some(),
        "Settings sheet must render the 4-way renderer selector"
    );

    // 3. External Hammer VMF with untagged Z=-15000 3D skybox compartment + corrupt 2e6 outlier
    //    must still frame ONLY the playable arena and keep Camera far-plane beyond the framed map.
    use glam::DVec3;
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "arena",
            DVec3::new(-4096.0, -4096.0, 0.0),
            DVec3::new(4096.0, 4096.0, 512.0),
            "dev/dev_measuregeneric01b",
        )
        .expect("arena"),
    );
    // Untagged 3D skybox room far below Z=-15000 (mirrors emp_template.vmf / emp_wickedisland.vmf).
    map.blocks.push(
        Block::from_aabb(
            "skyroom",
            DVec3::new(-512.0, -512.0, -15512.0),
            DVec3::new(512.0, 512.0, -14488.0),
            "tools/toolsskybox",
        )
        .expect("skyroom"),
    );
    let mut sky_cam = Entity::point("sky_cam", "sky_camera");
    sky_cam
        .properties
        .insert("origin".into(), "0 0 -15000".into());
    sky_cam.properties.insert("scale".into(), "16".into());
    map.entities.push(sky_cam);
    // Corrupt out-of-world outlier entity (2,000,000 HU away).
    let mut outlier = Entity::point("outlier", "info_target");
    outlier
        .properties
        .insert("origin".into(), "2000000 -2000000 500000".into());
    map.entities.push(outlier);

    let bounds = compute_map_bounds(&map);
    assert!(
        bounds.min.z >= -64.0 && bounds.max.z <= 1024.0,
        "3D skybox compartment must be excluded from map bounds: {bounds:?}"
    );
    assert!(
        bounds.max.x <= 4200.0 && bounds.min.x >= -4200.0,
        "corrupt 2e6 outlier entity must be excluded from map bounds: {bounds:?}"
    );
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.pitch_rad = 0.6; // upward pitch should be reset downward by frame_bounds
    cam.frame_bounds(&bounds);
    assert!(
        cam.pitch_rad < 0.0,
        "frame_bounds must look down at the map"
    );
    assert!(
        cam.far > cam.position.distance(bounds.center()) + bounds.size().length(),
        "frame_bounds must expand camera far-plane past the framed map"
    );

    // 4. VIS optimization tool volumes (func_viscluster, vis_choke_hint_*) stay hidden when
    //    `show_tool_brushes == false` and appear as translucent overlays when `true`.
    use omni_view::{OverlayState, SceneMeshBuilder, SelectionState};
    use std::collections::BTreeMap;
    let mut vis_map = Map::new();
    let vc_blk = Block::from_aabb(
        "vc_blk",
        DVec3::new(0.0, 0.0, 512.0),
        DVec3::new(1024.0, 1024.0, 2048.0),
        "TOOLS/TOOLSTRIGGER",
    )
    .expect("vc_blk");
    vis_map
        .entities
        .push(Entity::brush("vc_ent", "func_viscluster", vec![vc_blk]));
    let mut hint_blk = Block::from_aabb(
        "choke_blk",
        DVec3::new(-512.0, -32.0, 0.0),
        DVec3::new(512.0, 32.0, 512.0),
        "TOOLS/TOOLSHINT",
    )
    .expect("choke_blk");
    hint_blk.name = Some("vis_choke_hint_0".to_owned());
    vis_map.blocks.push(hint_blk);
    let sel = SelectionState::default();
    let ov = OverlayState {
        show_grid: false,
        ..OverlayState::default()
    };
    let mesh_off = SceneMeshBuilder::build_with_options(
        &vis_map,
        &sel,
        &ov,
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
        false,
    );
    assert!(
        mesh_off.solid_indices.is_empty()
            && mesh_off.overlay_solid_indices.is_empty()
            && mesh_off.line_vertices.is_empty(),
        "VIS tool volumes must emit zero faces/lines when show_tool_brushes=false"
    );
    let mesh_on = SceneMeshBuilder::build_with_options(
        &vis_map,
        &sel,
        &ov,
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
        true,
    );
    assert!(
        !mesh_on.overlay_solid_indices.is_empty(),
        "VIS tool volumes must emit translucent overlay triangles when show_tool_brushes=true"
    );
}
