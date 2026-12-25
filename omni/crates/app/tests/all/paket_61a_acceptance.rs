//! Paket 6.1a Acceptance Suite (`omni-app`):
//! - Guardian popover diagnostics row (`[3D-Leck-Radar]` / `[Kollisions-Geist]`) invariants in
//!   DE & EN: `fixed_rest_controls == 24 <= 25` (closed, open, ghost active), zero banned
//!   Ubuntu-Light glyphs, AccessKit labels, `Ctrl+K` Quick Search discovery, and 1-undo
//!   `GuardianAutoFix` resolving `eng_brush_solidonspawn_trap` + `face_exceeds_126_luxels`.
//! - Live 3D Voxel Leak Radar -> `leak_polyline` + `leak_banner`, unfiltered green/red Collision
//!   Ghost ignoring Quick-Hide & Z-Cutaway, `areaportal_leak`, and `2^N` `spawn_chain_deadlock`.

use std::collections::BTreeMap;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{Lang, StudioHost, UiAction, UiAction61a, UiFrameMetrics};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session, canonical_map_hash};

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
                        "vp_61a",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn assert_no_banned_glyphs(h: &Harness<'_, HostState>, ctx: &str) {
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
            }
        }
    }
}

fn box_block(min: [f64; 3], max: [f64; 3], material: &str) -> BlockSpec {
    BlockSpec::Bounds {
        min: PositionSpec::absolute(min[0], min[1], min[2]),
        max: PositionSpec::absolute(max[0], max[1], max[2]),
        material: Some(material.to_owned()),
    }
}

fn add_box_cmd(name: &str, min: [f64; 3], max: [f64; 3], material: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: box_block(min, max, material),
    }
}

fn finding_codes(sess: &Session) -> Vec<String> {
    sess.run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect()
}

#[test]
fn paket_61a_guardian_controls_invariants_and_autofixes() {
    for (lang, de) in [(Lang::De, true), (Lang::En, false)] {
        let sess = Session::new_empires_starter().expect("empires starter");
        let mut h = make_harness(sess, lang);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        // Open Guardian popover and inspect both 6.1a controls.
        h.state_mut().0.ui_state.show_guardian_popover = true;
        h.run_steps(3);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        let radar_lbl = if de { "3D-Leck-Radar" } else { "3D Leak Radar" };
        let ghost_lbl = if de {
            "Kollisions-Geist"
        } else {
            "Collision Ghost"
        };
        h.get_by_role_and_label(egui::accesskit::Role::Button, radar_lbl);
        let ghost_btn = h.get_by_role_and_label(egui::accesskit::Role::Button, ghost_lbl);
        assert_no_banned_glyphs(
            &h,
            if de {
                "6.1a Guardian DE"
            } else {
                "6.1a Guardian EN"
            },
        );

        // Toggle Collision Ghost active and re-check rest controls & glyphs.
        ghost_btn.click();
        h.run_steps(3);
        assert!(
            h.state()
                .0
                .ui_state
                .studio_42b
                .diagnostics_61a
                .show_collision_ghost
        );
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);
        assert_no_banned_glyphs(
            &h,
            if de {
                "6.1a Ghost Active DE"
            } else {
                "6.1a Ghost Active EN"
            },
        );

        // Ctrl+K Quick Search finds both 6.1a diagnostic commands.
        let arc = h.state().0.backend().session();
        let sess_ref = arc.lock().unwrap();
        h.state_mut().0.ui_state.search_query =
            if de { "leck-radar" } else { "leak radar" }.to_owned();
        let radar_hits = h.state().0.ui_state.filter_quick_search(&sess_ref, 8);
        assert!(
            radar_hits.iter().any(|hit| hit.label == radar_lbl),
            "expected `{radar_lbl}` in quick search hits: {radar_hits:?}"
        );
        h.state_mut().0.ui_state.search_query = if de {
            "kollisions-geist"
        } else {
            "collision ghost"
        }
        .to_owned();
        let ghost_hits = h.state().0.ui_state.filter_quick_search(&sess_ref, 8);
        let expected_search_ghost = if de {
            "Kollisions-Geist (.phy)"
        } else {
            "Collision Ghost (.phy)"
        };
        assert!(
            ghost_hits
                .iter()
                .any(|hit| hit.label == expected_search_ghost),
            "expected `{expected_search_ghost}` in quick search hits: {ghost_hits:?}"
        );
    }

    // GuardianAutoFix resolves `eng_brush_solidonspawn_trap` + `face_exceeds_126_luxels` in 1 undo.
    let mut sess = Session::new_empires_starter().expect("empires starter");
    sess.apply(&[
        add_box_cmd(
            "huge_slab",
            [-2048.0, -2048.0, 32.0],
            [2048.0, 2048.0, 64.0],
            "CONCRETE/CONCRETEFLOOR001A",
        ),
        Command::Object {
            name: Some("bad_eng_brush".to_owned()),
            classname: "emp_eng_map_brush".to_owned(),
            origin: None,
            properties: BTreeMap::from([
                ("initialOwner".to_owned(), "1".to_owned()),
                ("solidOnSpawn".to_owned(), "1".to_owned()),
            ]),
            blocks: vec![box_block(
                [-128.0, -128.0, 80.0],
                [128.0, 128.0, 144.0],
                "CONCRETE/CONCRETEWALL001A",
            )],
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("inject defects");

    let hash_before = canonical_map_hash(sess.map());
    let undo_before = sess.history().undo_len();
    let before = finding_codes(&sess);
    assert!(before.contains(&"eng_brush_solidonspawn_trap".to_owned()));
    assert!(before.contains(&"face_exceeds_126_luxels".to_owned()));

    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::De);
    host.execute_ui_action(UiAction::GuardianAutoFix);

    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.history().undo_len(), undo_before + 1);
        let ent = sess
            .map()
            .entities
            .iter()
            .find(|e| e.name.as_deref() == Some("bad_eng_brush"))
            .expect("bad_eng_brush");
        assert_eq!(ent.properties.get("STFU").map(String::as_str), Some("1"));
        assert!(!ent.properties.contains_key("solidOnSpawn"));
        let after = finding_codes(&sess);
        assert!(!after.contains(&"eng_brush_solidonspawn_trap".to_owned()));
        assert!(!after.contains(&"face_exceeds_126_luxels".to_owned()));
    }

    host.execute_ui_action(UiAction::Undo);
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
}

#[test]
fn paket_61a_voxel_leak_radar_collision_ghost_and_spawn_deadlock() {
    let mat = "CONCRETE/CONCRETEWALL001A";
    let mut sess = Session::new_from_commands(&[
        add_box_cmd("floor", [-16.0, -16.0, -16.0], [528.0, 528.0, 0.0], mat),
        add_box_cmd("ceil", [-16.0, -16.0, 256.0], [528.0, 528.0, 272.0], mat),
        add_box_cmd("west", [-16.0, 0.0, 0.0], [0.0, 512.0, 256.0], mat),
        add_box_cmd("east", [512.0, 0.0, 0.0], [528.0, 512.0, 256.0], mat),
        add_box_cmd("south", [-16.0, -16.0, 0.0], [528.0, 0.0, 256.0], mat),
        add_box_cmd("north", [-16.0, 512.0, 0.0], [528.0, 528.0, 256.0], mat),
        add_box_cmd(
            "blocker_wall",
            [64.0, 64.0, 0.0],
            [160.0, 160.0, 128.0],
            mat,
        ),
        Command::Object {
            name: Some("clean_spawn".to_owned()),
            classname: "emp_info_player_nf".to_owned(),
            origin: Some(PositionSpec::absolute(320.0, 320.0, 48.0)),
            properties: BTreeMap::from([("spawnEnabled".to_owned(), "1".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some("stuck_spawn".to_owned()),
            classname: "emp_info_player_imp".to_owned(),
            origin: Some(PositionSpec::absolute(112.0, 112.0, 8.0)),
            properties: BTreeMap::from([("spawnEnabled".to_owned(), "1".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("room with clean + stuck spawns");

    // Punch a 64x64 HU gap through the east wall -> void leak.
    sess.apply(&[Command::StampOpening {
        targets: vec!["east".to_owned()],
        cutter_id: None,
        cutter_box: Some([[496.0, 224.0, 32.0], [544.0, 288.0, 96.0]]),
        delete_cutter: false,
        cap_material: None,
    }])
    .expect("stamp leak hole");

    // Hide the blocker wall via Quick-Hide so Collision Ghost proves it ignores hidden_ids.
    let wall_id = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("blocker_wall"))
        .expect("blocker_wall")
        .id
        .clone();
    sess.set_selection(vec![wall_id.clone()]);
    sess.hide_selection();

    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::De);
    host.ui_state.studio_43a.z_cutaway_max = Some(32.0);
    host.execute_ui_action(UiAction::Action61a(UiAction61a::RunVoxelLeakRadar));
    host.execute_ui_action(UiAction::Action61a(UiAction61a::ToggleCollisionGhost));

    assert!(host.ui_state.leak_banner.is_some(), "expected leak_banner");
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let ov = host.build_overlay_state(&sess);
        assert!(ov.leak_polyline.len() >= 2, "expected leak_polyline");
        assert!(ov.leak_polyline.iter().flatten().all(|v| v.is_finite()));
        assert!(ov.show_collision_ghost);
        assert_eq!(ov.z_cutaway_max, Some(32.0));
        assert!(
            ov.collision_ghost_blocked_ids.contains(&wall_id),
            "expected blocker_wall `{wall_id}` in {:?}",
            ov.collision_ghost_blocked_ids
        );
        assert!(
            ov.collision_ghost_hulls
                .iter()
                .any(|h| h.blocked && h.edges.len() == 16),
            "expected red stuck 32x32x72 HU spawn hull with cross: {:?}",
            ov.collision_ghost_hulls
        );
        assert!(
            ov.collision_ghost_hulls
                .iter()
                .any(|h| !h.blocked && h.edges.len() == 12),
            "expected green clean 32x32x72 HU spawn hull: {:?}",
            ov.collision_ghost_hulls
        );
    }

    // ClearLeakRadar clears the active leak path and banner cleanly.
    host.execute_ui_action(UiAction::Action61a(UiAction61a::ClearLeakRadar));
    assert!(
        host.ui_state
            .studio_42b
            .diagnostics_61a
            .cached_leak_path
            .is_empty()
    );
    assert!(host.ui_state.leak_banner.is_none());

    // Re-run leak radar, then edit the map -> stale leak path auto-clears on overlay sync.
    host.execute_ui_action(UiAction::Action61a(UiAction61a::RunVoxelLeakRadar));
    assert!(
        host.ui_state
            .studio_42b
            .diagnostics_61a
            .show_voxel_leak_path
    );
    {
        let arc = host.backend().session();
        let mut sess = arc.lock().unwrap();
        sess.apply(&[
            add_box_cmd("div_l", [248.0, 0.0, 0.0], [264.0, 192.0, 256.0], mat),
            add_box_cmd("div_r", [248.0, 320.0, 0.0], [264.0, 512.0, 256.0], mat),
            Command::Object {
                name: Some("bad_portal".to_owned()),
                classname: "func_areaportal".to_owned(),
                origin: None,
                properties: BTreeMap::from([("StartOpen".to_owned(), "1".to_owned())]),
                blocks: vec![box_block(
                    [248.0, 192.0, 0.0],
                    [264.0, 256.0, 256.0],
                    "TOOLS/TOOLSAREAPORTAL",
                )],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("add leaking areaportal");
        let ov_after_edit = host.build_overlay_state(&sess);
        assert!(
            ov_after_edit.leak_polyline.is_empty(),
            "stale leak path must clear after map edit"
        );
        assert!(
            !host
                .ui_state
                .studio_42b
                .diagnostics_61a
                .show_voxel_leak_path
        );
        assert!(host.ui_state.leak_banner.is_none());
        assert!(finding_codes(&sess).contains(&"areaportal_leak".to_owned()));
    }

    // 2^N Flag-Push spawn-chain deadlock check.
    let flag_cmd = |name: &str, num: &str, owner: &str, x: f64| Command::Object {
        name: Some(name.to_owned()),
        classname: "emp_cap_point".to_owned(),
        origin: Some(PositionSpec::absolute(x, 0.0, 64.0)),
        properties: BTreeMap::from([
            ("pointNumber".to_owned(), num.to_owned()),
            ("initialOwner".to_owned(), owner.to_owned()),
            ("canNFCap".to_owned(), "1".to_owned()),
            ("canImpCap".to_owned(), "1".to_owned()),
        ]),
        blocks: vec![box_block(
            [x - 64.0, -64.0, 0.0],
            [x + 64.0, 64.0, 128.0],
            "TOOLS/TOOLSTRIGGER",
        )],
        block_ids: Vec::new(),
        connections: Vec::new(),
    };
    let spawn_cmd = |name: &str, cls: &str, num: &str, x: f64| Command::Object {
        name: Some(name.to_owned()),
        classname: cls.to_owned(),
        origin: Some(PositionSpec::absolute(x, 256.0, 8.0)),
        properties: BTreeMap::from([
            ("pointNumber".to_owned(), num.to_owned()),
            ("spawnEnabled".to_owned(), "1".to_owned()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    };
    let fp_sess = Session::new_from_commands(&[
        flag_cmd("cap_1", "1", "3", -1024.0),
        flag_cmd("cap_2", "2", "0", 0.0),
        flag_cmd("cap_3", "3", "2", 1024.0),
        spawn_cmd("be_p1_spawn", "emp_info_player_imp", "1", -1024.0),
        spawn_cmd("nf_p3_spawn", "emp_info_player_nf", "3", 1024.0),
    ])
    .expect("3-flag flag-push session");
    assert!(finding_codes(&fp_sess).contains(&"spawn_chain_deadlock".to_owned()));
}
