//! Paket 6.2 Acceptance Suite (`omni-app`):
//! DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, AccessKit, `1280x720`),
//! `Z` Zones tool + 13 zones + Box/Polygon `PlaceZone`, 3-tab sheet mutual exclusion & Escape &
//! `Ctrl+K`, 180 deg Symmetry + Fix Sym + BE<->NF swap, Economy balance/asymmetry, Tactics
//! overlays (`artillery_rings`, `sightline_overlays`, `symmetry_axis`, `zone_preview`), Seed Sweep
//! + Apply Seed, and 2D Minimap toggle + click-to-teleport.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    Lang, ShortcutAction, Studio62Tab, StudioHost, ToolKind, UiAction, UiAction52, UiAction53,
    UiAction61b, UiAction62, UiFrameMetrics, ZoneDrawShape,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, MapZoneKind, MapZoneTeam, PositionSpec, Session, SymmetryMode,
    measure_map_symmetry,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_62",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str) {
    assert_eq!(
        h.state().2.fixed_rest_controls,
        EXPECTED_REST_CONTROLS,
        "{ctx}: drift"
    );
    assert!(h.state().2.fixed_rest_controls <= 25);
    for role in [
        egui::accesskit::Role::Button,
        egui::accesskit::Role::Label,
        egui::accesskit::Role::CheckBox,
        egui::accesskit::Role::Slider,
    ] {
        for node in h.query_all_by_role(role) {
            if let Some(lbl) = node.accesskit_node().label() {
                for &ch in BANNED_GLYPHS {
                    assert!(!lbl.contains(ch), "{ctx}: banned '{ch}' in `{lbl}`");
                }
                if role == egui::accesskit::Role::Button {
                    let r = node.rect();
                    assert!(
                        r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
                        "{ctx}: button `{lbl}` clips outside 1280x720: {r:?}"
                    );
                }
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

fn ov_for(host: &mut StudioHost) -> omni_view::OverlayState {
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    host.build_overlay_state(&sess)
}

fn act62(h: &mut Harness<'_, HostState>, a: UiAction62) {
    h.state_mut().0.execute_ui_action(UiAction::Action62(a));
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

fn make_be_half_session() -> Session {
    let f = blk(
        "floor",
        [-4096.0, -4096.0, -64.0],
        [4096.0, 4096.0, 0.0],
        "CONCRETE/CONCRETEFLOOR001A",
    );
    let b = blk(
        "be_bunker",
        [-2048.0, -768.0, 0.0],
        [-1792.0, -512.0, 128.0],
        "CONCRETE/CONCRETEWALL001A",
    );
    Session::new_from_commands(&[
        f,
        b,
        pt("map_params", "emp_info_params", [0.0, 0.0, 128.0], &[]),
        pt("be_cmd", "emp_imp_commander", [-2048.0, -1024.0, 16.0], &[]),
        pt(
            "be_sp",
            "emp_info_player_imp",
            [-1920.0, -1024.0, 16.0],
            &[],
        ),
        pt(
            "be_rf",
            "emp_building_imp_refinery",
            [-1600.0, -1200.0, 16.0],
            &[("startBuilt", "1")],
        ),
        pt(
            "be_rs",
            "emp_resource_point",
            [-1568.0, -1200.0, 16.0],
            &[("ResourcesSecond", "1")],
        ),
    ])
    .expect("build BE half session")
}

#[test]
fn rest_chrome_de_en_zones_tool_and_ctrl_k_invariants() {
    for (lang, z_tile, s1, s2, s3, s4) in [
        (
            Lang::De,
            "Zonen (13 Empires-/Bot-Zonen)",
            "Zonen-Werkzeug (Z)",
            "Symmetrie, Ökonomie & Taktik",
            "Symmetrie anwenden (Fix Sym)",
            "2D-Topografie-Minimap",
        ),
        (
            Lang::En,
            "Zones (13 Empires/Bot Zones)",
            "Zones Tool (Z)",
            "Symmetry, Economy & Tactics",
            "Apply Symmetry (Fix Sym)",
            "2D Topography Minimap",
        ),
    ] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_invariants(&h, "rest");
        assert!(h.query_by_label(z_tile).is_some(), "missing `{z_tile}`");
        h.state_mut().0.handle_shortcut(ShortcutAction::ToolZones);
        h.run_steps(2);
        assert_eq!(h.state().0.ui_state.tool, ToolKind::Zones);
        assert_invariants(&h, "zones_dock");
        for &kind in &MapZoneKind::ALL {
            let spec = omni_session::map_zone_spec(kind);
            let lbl = if lang == Lang::De {
                spec.label_de
            } else {
                spec.label_en
            };
            assert!(h.query_by_label(lbl).is_some(), "missing zone `{lbl}`");
        }
        assert_search_hit(&mut h, "zon", s1);
        assert_search_hit(&mut h, "sym", s2);
        assert_search_hit(&mut h, "fix", s3);
        assert_search_hit(&mut h, "minimap", s4);
    }
}

#[test]
fn zone_box_focus_polygon_preview_commit_and_escape() {
    let mut h = make_harness(make_be_half_session(), Lang::De);
    h.state_mut().0.handle_shortcut(ShortcutAction::ToolZones);
    h.run_steps(2);
    let undo_0 = h
        .state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .history()
        .undo_len();
    {
        let z = &mut h.state_mut().0.ui_state.studio_42b.tactics_62.zone;
        z.selected_kind = MapZoneKind::TriggerHurt;
        z.team = MapZoneTeam::Be;
    }
    act62(&mut h, UiAction62::PlaceZoneActive);
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.history().undo_len(), undo_0 + 1);
        assert!(
            sess.map()
                .entities
                .iter()
                .any(|e| e.classname == "trigger_hurt")
        );
    }
    {
        let z = &mut h.state_mut().0.ui_state.studio_42b.tactics_62.zone;
        z.selected_kind = MapZoneKind::NavPrefer;
        z.shape = ZoneDrawShape::Polygon;
        z.polygon_pts_xy = vec![[0.0, 0.0], [256.0, 0.0], [256.0, 256.0]];
    }
    assert!(ov_for(&mut h.state_mut().0).zone_preview.is_some());
    h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    assert!(
        h.state()
            .0
            .ui_state
            .studio_42b
            .tactics_62
            .zone
            .polygon_pts_xy
            .is_empty()
    );
    h.state_mut()
        .0
        .ui_state
        .studio_42b
        .tactics_62
        .zone
        .polygon_pts_xy = vec![[64.0, 64.0], [320.0, 64.0], [192.0, 320.0]];
    act62(&mut h, UiAction62::FinishZonePolygon);
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    assert_eq!(sess.history().undo_len(), undo_0 + 2);
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "func_nav_prefer")
    );
}

#[test]
fn sheet_mutual_exclusion_escape_symmetry_swap_economy_tactics_sweep_and_minimap() {
    let mut h = make_harness(make_be_half_session(), Lang::De);
    h.run_steps(2);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
    act62(&mut h, UiAction62::ToggleTacticsSheet);
    assert!(
        h.state().0.ui_state.studio_42b.tactics_62.open
            && !h.state().0.ui_state.terrain_sculpt.landscape.open
    );
    h.run_steps(2);
    assert_invariants(&h, "sym_tab");
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action53(UiAction53::ToggleDressingSheet));
    assert!(!h.state().0.ui_state.studio_42b.tactics_62.open);
    act62(&mut h, UiAction62::ToggleTacticsSheet);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
    assert!(!h.state().0.ui_state.studio_42b.tactics_62.open);
    act62(&mut h, UiAction62::ToggleTacticsSheet);

    let st = &mut h.state_mut().0.ui_state.studio_42b.tactics_62;
    st.sym_mode = SymmetryMode::Point180;
    st.show_sym_axis = true;
    act62(&mut h, UiAction62::ApplySymmetry);
    assert!(ov_for(&mut h.state_mut().0).symmetry_axis.is_some());
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(measure_map_symmetry(sess.map(), SymmetryMode::Point180, [0.0, 0.0]).is_symmetric);
    }

    let be_cmd_id = {
        let arc = h.state().0.backend().session();
        let mut sess = arc.lock().unwrap();
        let id = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_imp_commander")
            .unwrap()
            .id
            .clone();
        sess.set_selection(vec![id.clone()]);
        id
    };
    act62(&mut h, UiAction62::SwapSelectionBeNf);
    {
        let arc = h.state().0.backend().session();
        let mut sess = arc.lock().unwrap();
        assert_eq!(
            sess.map()
                .entities
                .iter()
                .find(|e| e.id == be_cmd_id)
                .unwrap()
                .classname,
            "emp_nf_commander"
        );
        sess.undo().unwrap();
        sess.set_selection(Vec::new());
    }

    h.state_mut().0.ui_state.studio_42b.tactics_62.tab = Studio62Tab::Economy;
    let _ = ov_for(&mut h.state_mut().0);
    h.run_steps(2);
    assert!(h.query_by_label("Ausgeglichen").is_some());
    assert_invariants(&h, "economy_tab");
    {
        let arc = h.state().0.backend().session();
        let mut sess = arc.lock().unwrap();
        let rp = [("ResourcesSecond", "3")];
        sess.apply(&[
            pt("ex1", "emp_resource_point", [-2200.0, -900.0, 16.0], &rp),
            pt("ex2", "emp_resource_point", [-2100.0, -1100.0, 16.0], &rp),
        ])
        .unwrap();
    }
    let _ = ov_for(&mut h.state_mut().0);
    assert!(
        h.state()
            .0
            .ui_state
            .studio_42b
            .tactics_62
            .cached_econ
            .as_ref()
            .is_some_and(|e| !e.balanced)
    );

    let st = &mut h.state_mut().0.ui_state.studio_42b.tactics_62;
    st.tab = Studio62Tab::Tactics;
    st.show_artillery_rings = true;
    st.show_sightlines = true;
    let ov_tac = ov_for(&mut h.state_mut().0);
    assert!(!ov_tac.artillery_rings.is_empty() && !ov_tac.sightline_overlays.is_empty());
    act62(&mut h, UiAction62::RunSeedSweep);
    let best = h
        .state()
        .0
        .ui_state
        .studio_42b
        .tactics_62
        .cached_sweep
        .as_ref()
        .unwrap()
        .best_seed;
    act62(&mut h, UiAction62::ApplySweepSeed(best));
    assert_eq!(h.state().0.ui_state.terrain_sculpt.landscape.seed, best);
    h.run_steps(2);
    assert_invariants(&h, "tactics_tab");

    act62(&mut h, UiAction62::ToggleMinimapDock);
    let _ = ov_for(&mut h.state_mut().0);
    h.run_steps(2);
    assert!(
        h.state()
            .0
            .ui_state
            .studio_42b
            .tactics_62
            .cached_minimap
            .is_some()
    );
    act62(&mut h, UiAction62::TeleportCameraXy([1234.0, -567.0]));
    let pos = h.state().0.cameras.perspective.position;
    assert!((pos.x - 1234.0).abs() < 1.0 && (pos.y + 567.0).abs() < 1.0);
    assert_invariants(&h, "minimap_open");

    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!h.state().0.ui_state.studio_42b.tactics_62.open);

    // Regression: `.phy` cache invalidation clears tactics caches without touching economy.
    {
        let st = &mut h.state_mut().0.ui_state.studio_42b.tactics_62;
        assert!(st.cached_arty.is_some() && st.cached_rush.is_some());
        assert!(st.cached_sight.is_some() && st.cached_walk.is_some());
        st.invalidate_phy_caches();
        assert!(st.cached_arty.is_none() && st.cached_rush.is_none());
        assert!(st.cached_sight.is_none() && st.cached_walk.is_none());
        assert!(st.cached_econ.is_some());
    }

    // Regression: team polarity eyebrow disambiguation + FrontXZ Box zone & Polygon view hint.
    h.state_mut().0.handle_shortcut(ShortcutAction::ToolZones);
    h.state_mut()
        .0
        .ui_state
        .studio_42b
        .tactics_62
        .zone
        .selected_kind = MapZoneKind::TriggerHurt;
    h.run_steps(2);
    assert!(h.query_by_label("SPERREN / BETRIFFT").is_some());
    h.state_mut()
        .0
        .ui_state
        .studio_42b
        .tactics_62
        .zone
        .selected_kind = MapZoneKind::VehicleSpawn;
    h.run_steps(2);
    assert!(h.query_by_label("ERLAUBT / AKTIV FÜR").is_some());

    // Regression: FrontXZ drag creates valid 3D zone; empty SwapSelectionBeNf logs hint.
    let empty_log_0 = h.state().0.ui_state.compile_log.len();
    act62(&mut h, UiAction62::SwapSelectionBeNf);
    assert!(h.state().0.ui_state.compile_log.len() > empty_log_0);
    {
        let z = &mut h.state_mut().0.ui_state.studio_42b.tactics_62.zone;
        z.shape = ZoneDrawShape::Box;
        z.ortho_drag_start = Some([-256.0, 0.0, 32.0]);
        z.ortho_drag_curr = Some([256.0, 0.0, 224.0]);
        z.ortho_drag_view = Some(1);
        z.ortho_depth_center = 128.0;
    }
    assert!(ov_for(&mut h.state_mut().0).zone_preview.is_some());
}
