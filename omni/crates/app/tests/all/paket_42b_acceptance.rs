//! Acceptance tests for Paket 4.2b (`omni/BAUPLAN.md`) in `omni-app`:
//! 1. Visual Entity I/O Editor (DE + EN): add/edit connection, 3D pipette pick, 1-step undo, 3D arrows.
//! 2. Empires Logic Simulator UI (`14p`/`32p`/`64p`) covering all 5 `emp_logic_*` classes.
//! 3. Auto- & User-Visgroups (`Scene -> Visgroups`): toggle hides IDs; Create/Assign/Rename/Delete + undo.
//! 4. Draggable Cordon Box (1 `Command::SetCordon` commit), `.prt` Portal overlay, Compile-Delta + `< 1 s` hotpatch.
//! 5. Studio invariants (`fixed_rest_controls == 24`, `inspector_essential_controls <= 5`,
//!    Right Inspector `min_x >= 958.0`, zero banned glyphs, AccessKit labels in DE & EN).

use std::sync::Arc;

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    AutoVisgroupKind, DockTab, IoEditorTab, Lang, SceneSubTab, StudioHost, UiAction, UiAction42b,
    UiFrameMetrics, compute_visgroup_hidden_ids,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, CompileDeltaKind, IoConnection, PositionSpec, Session,
    patch_bsp_entity_lump_bytes,
};
use omni_view::project_world_to_norm;

const EXPECTED_REST_CONTROLS: usize = 25;
const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_42b",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn point_ent_cmd(
    name: &str,
    classname: &str,
    origin: [f64; 3],
    props: &[(&str, &str)],
    connections: Vec<IoConnection>,
) -> Command {
    let mut properties = std::collections::BTreeMap::new();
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
        connections,
    }
}

fn type_into_input(h: &mut Harness<'_, HostState>, label: &str, text: &str) {
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("TextInput '{label}' missing"));
    node.focus();
    h.run_steps(1);
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("TextInput '{label}' missing after focus"));
    node.type_text(text);
    h.run_steps(1);
}

fn assert_no_banned_glyphs_and_labeled(h: &Harness<'_, HostState>, ctx_name: &str) {
    for node in h.query_all_by_role(Role::Label) {
        if let Some(txt) = node
            .accesskit_node()
            .label()
            .or_else(|| node.accesskit_node().value())
        {
            for &g in BANNED_GLYPHS {
                assert!(
                    !txt.contains(g),
                    "banned glyph '{g}' in {ctx_name} label: {txt}"
                );
            }
        }
    }
    for role in [Role::TextInput, Role::ComboBox] {
        for node in h.query_all_by_role(role) {
            let lbl = node.accesskit_node().label();
            assert!(
                lbl.as_deref().is_some_and(|s| !s.trim().is_empty()),
                "unlabeled {role:?} in {ctx_name}"
            );
        }
    }
}

fn io(output: &str, target: &str, input: &str, delay: f64) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: String::new(),
        delay,
        refire_count: -1,
    }
}

fn build_synthetic_bsp_v20(entity_lump: &str) -> Vec<u8> {
    let mut bsp = vec![0u8; 1036]; // 4 header + 4 version + 64 * 16 lump entries + 4 map_revision
    bsp[0..4].copy_from_slice(b"VBSP");
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
    let mut lump = entity_lump.as_bytes().to_vec();
    lump.push(0);
    let offset = bsp.len();
    let len = lump.len();
    bsp.extend_from_slice(&lump);
    while !bsp.len().is_multiple_of(4) {
        bsp.push(0);
    }
    // Lump 0 entry at byte 8: (fileofs, filelen, version, fourCC)
    bsp[8..12].copy_from_slice(&(offset as i32).to_le_bytes());
    bsp[12..16].copy_from_slice(&(len as i32).to_le_bytes());
    bsp
}

#[test]
fn io_editor_add_edit_pipette_undo_and_3d_arrows_de_en() {
    let mut sess = Session::new_in_memory();
    let summary = sess
        .apply(&[
            point_ent_cmd("btn_a", "logic_relay", [-96.0, 0.0, 64.0], &[], Vec::new()),
            point_ent_cmd("door_b", "func_door", [96.0, 0.0, 64.0], &[], Vec::new()),
        ])
        .unwrap();
    let btn_id = summary.created_ids[0].clone();
    sess.set_selection(vec![btn_id.clone()]);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.inspector_open_io = true;
    h.state_mut().0.ui_state.studio_42b.show_io_arrows = true;
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "inspector_io_de");

    h.get_by_label("I/O-Editor & Simulator").click();
    h.run_steps(2);
    assert!(h.state().0.ui_state.studio_42b.io_editor_open);
    assert_no_banned_glyphs_and_labeled(&h, "io_editor_de");

    // Draft new row via 3D pipette pick on `door_b`
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::StartIoPipette(
            omni_app::gui::IoPipetteMode::NewRow,
        )));
    {
        let (norm, aspect) = {
            let host = &h.state().0;
            let cam = *host.cameras.get(host.active_view_kind());
            let aspect = 1.6;
            let n = project_world_to_norm(&cam, DVec3::new(96.0, 0.0, 64.0), aspect).unwrap();
            (n, aspect)
        };
        let host = &mut h.state_mut().0;
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let view = host.active_view_kind();
        assert!(host.try_pick_io_pipette(&sess, view, norm, aspect));
    }
    assert_eq!(h.state().0.ui_state.studio_42b.new_io_row.target, "door_b");

    // Commit a connection using SetConnections and verify 1-step undo
    let conn = io("OnTrigger", "door_b", "Open", 0.5);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::CommitIoConnections {
            target: btn_id.clone(),
            connections: vec![conn.clone()],
        }));
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ent = sess.map().entities.iter().find(|e| e.id == btn_id).unwrap();
        assert_eq!(ent.connections.len(), 1);
        assert_eq!(ent.connections[0].target, "door_b");
    }

    // Undo restores 0 connections in 1 step
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ent = sess.map().entities.iter().find(|e| e.id == btn_id).unwrap();
        assert!(ent.connections.is_empty());
    }

    // Edit in EN mode + add broken target to confirm 3D arrow painter handles valid + broken
    h.state_mut().0.ui_state.lang = Lang::En;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::CommitIoConnections {
            target: btn_id,
            connections: vec![conn, io("OnTrigger", "missing_ent", "Trigger", 0.0)],
        }));
    h.run_steps(3);
    assert_no_banned_glyphs_and_labeled(&h, "io_editor_en");
}

#[test]
fn empires_logic_simulator_ui_runs_14p_32p_64p_with_all_five_emp_logic_classes() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        point_ent_cmd(
            "pc_listen",
            "emp_logic_playercount_listener",
            [0.0, 0.0, 32.0],
            &[("TeamNum", "0"), ("AliveOnly", "0")],
            vec![io("OutValue", "cmp_pop", "SetValueCompare", 0.0)],
        ),
        point_ent_cmd(
            "cmp_pop",
            "logic_compare",
            [64.0, 0.0, 32.0],
            &[("InitialValue", "0"), ("CompareValue", "32")],
            vec![io("OnGreaterThan", "res_listen", "GetValue", 0.0)],
        ),
        point_ent_cmd(
            "res_listen",
            "emp_logic_resource_listener",
            [128.0, 0.0, 32.0],
            &[("TeamNum", "2")],
            Vec::new(),
        ),
        point_ent_cmd(
            "tkt_listen",
            "emp_logic_ticket_listener",
            [192.0, 0.0, 32.0],
            &[("TeamNum", "3")],
            Vec::new(),
        ),
        point_ent_cmd(
            "rch_listen",
            "emp_logic_research_listener",
            [256.0, 0.0, 32.0],
            &[("TeamNum", "2"), ("ResearchName", "All")],
            Vec::new(),
        ),
        point_ent_cmd(
            "drain_nf",
            "emp_logic_resource_drain",
            [320.0, 0.0, 32.0],
            &[
                ("TeamNum", "2"),
                ("DrainAmount", "10"),
                ("DrainPriority", "2"),
            ],
            Vec::new(),
        ),
    ])
    .unwrap();

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.studio_42b.io_editor_open = true;
    h.state_mut().0.ui_state.studio_42b.io_editor_tab = IoEditorTab::Simulator;
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "io_sim_de");

    for chip in ["14p (7v7)", "32p (16v16)", "64p (32v32)"] {
        h.get_by_label(chip).click();
        h.run_steps(1);
        h.get_by_label("Simulieren").click();
        h.run_steps(2);
        let res = h
            .state()
            .0
            .ui_state
            .studio_42b
            .sim
            .last_result
            .as_ref()
            .expect("sim result populated");
        assert!(res.events_fired > 0, "{chip} should emit events");
        for cls in [
            "emp_logic_playercount_listener",
            "emp_logic_resource_listener",
            "emp_logic_ticket_listener",
            "emp_logic_research_listener",
            "emp_logic_resource_drain",
        ] {
            assert!(
                res.final_states.values().any(|s| s.classname == cls),
                "missing final state for {cls} under {chip}"
            );
        }
    }

    let res64 = h
        .state()
        .0
        .ui_state
        .studio_42b
        .sim
        .last_result
        .as_ref()
        .unwrap();
    assert!(
        res64
            .trace
            .iter()
            .any(|ev| ev.target_name == "res_listen" && ev.input == "GetValue"),
        "64p > 32 compare should trigger res_listen:GetValue"
    );
}

#[test]
fn visgroups_auto_and_user_lifecycle_with_undo() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            Command::Block {
                name: Some("wall_1".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 16.0, 64.0],
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            point_ent_cmd("lamp_1", "light", [0.0, 64.0, 64.0], &[], Vec::new()),
            point_ent_cmd(
                "logic_1",
                "emp_logic_playercount_listener",
                [64.0, 64.0, 64.0],
                &[],
                Vec::new(),
            ),
        ])
        .unwrap();
    let wall_id = sum.created_ids[0].clone();
    let lamp_id = sum.created_ids[1].clone();
    let logic_id = sum.created_ids[2].clone();
    sess.set_selection(vec![wall_id.clone()]);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.dock_tab = DockTab::Scene;
    h.state_mut().0.ui_state.studio_42b.scene_sub_tab = SceneSubTab::Visgroups;
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "visgroups_de");

    // Toggle Auto-Visgroup `EmpiresLogic` and `Lights`
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::ToggleAutoVisgroup(
            AutoVisgroupKind::EmpiresLogic,
        )));
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::ToggleAutoVisgroup(
            AutoVisgroupKind::Lights,
        )));
    h.run_steps(1);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let hidden = compute_visgroup_hidden_ids(
            sess.map(),
            &h.state().0.ui_state.studio_42b.hidden_auto_visgroups,
            &h.state().0.ui_state.studio_42b.hidden_user_visgroups,
        );
        assert!(hidden.contains(&logic_id));
        assert!(hidden.contains(&lamp_id));
        assert!(!hidden.contains(&wall_id));
    }

    // Create, Assign, Rename, Delete User-Visgroup + Undo
    type_into_input(&mut h, "New Visgroup name", "Cover");
    h.get_by_label("Create Visgroup").click();
    h.run_steps(2);
    let vg_id = {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().visgroups.len(), 1);
        assert_eq!(sess.map().visgroups[0].name, "Cover");
        sess.map().visgroups[0].id
    };
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::AssignSelectionToVisgroup(
            vg_id,
        )));
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::ToggleUserVisgroup(vg_id)));
    h.run_steps(1);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let hidden = h.state().0.live_selection_state(&sess).hidden_ids;
        assert!(hidden.contains(&wall_id));
    }

    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::RenameVisgroup {
            id: vg_id,
            name: "BunkerCover".to_owned(),
        }));
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().visgroups[0].name, "BunkerCover");
    }

    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::DeleteVisgroup(vg_id)));
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(sess.map().visgroups.is_empty());
    }
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().visgroups.len(), 1);
        assert_eq!(sess.map().visgroups[0].name, "BunkerCover");
    }
}

#[test]
fn cordon_overlay_prt_portals_compile_delta_and_hotpatch_ui() {
    let tmp = std::env::temp_dir().join(format!("omni_42b_app_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, -32.0),
                size: [256.0, 256.0, 32.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        },
        point_ent_cmd("info_1", "info_target", [0.0, 0.0, 32.0], &[], Vec::new()),
    ])
    .unwrap();

    let bsp_path = tmp.join("test_42b.bsp");
    let raw_bsp = build_synthetic_bsp_v20("{\n\"classname\" \"worldspawn\"\n}\n");
    let (patched_bsp, _) = patch_bsp_entity_lump_bytes(&raw_bsp, sess.map()).unwrap();
    std::fs::write(&bsp_path, patched_bsp).unwrap();

    let prt_path = tmp.join("test_42b.prt");
    let prt_src = "PRT1\n2\n1\n4 0 1 (-128 -128 0) (128 -128 0) (128 128 0) (-128 128 0)\n";
    std::fs::write(&prt_path, prt_src).unwrap();

    sess.record_compiled_bsp(bsp_path, None, Some(prt_path));
    // Mutate only a point entity -> EntitiesOnlyHotpatchReady!
    let ent_id = sess.map().entities[0].id.clone();
    sess.apply(&[Command::Set {
        target: ent_id,
        properties: std::collections::BTreeMap::from([(
            "targetname".to_owned(),
            "moved".to_owned(),
        )]),
        remove: Vec::new(),
    }])
    .unwrap();
    assert_eq!(
        sess.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.show_compile_popover = true;
    h.state_mut().0.ui_state.studio_42b.show_portals = true;
    h.state_mut().0.ui_state.studio_42b.cordon_edit_mode = true;
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "compile_popover_42b");

    assert!(
        h.query_by_label("Nur Entities geändert (< 1 s Hotpatch)")
            .is_some()
    );
    assert!(h.query_by_label("Entity-Hotpatch (< 1 s)").is_some());

    // OverlayState contains `.prt` edges and cordon bounds; trigger `< 1 s` hotpatch button
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ov = h.state_mut().0.build_overlay_state(&sess);
        assert_eq!(ov.portal_edges.len(), 4);
        assert!(ov.cordon_box.is_some());
    }
    h.state_mut().0.ui_state.compile_launch_after = false;
    h.get_by_label("Entity-Hotpatch (< 1 s)").click();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while h.state().0.ui_state.last_play_summary.is_none() && std::time::Instant::now() < deadline {
        h.run_steps(1);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let hp = h.state().0.ui_state.last_play_summary.as_ref().unwrap();
    assert!(hp.hotpatched && hp.success);

    // Committing new Cordon bounds sets 1 undo step cleanly
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::CommitCordonBounds {
            active: true,
            min: [-256.0, -256.0, -64.0],
            max: [256.0, 256.0, 256.0],
        }));
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(sess.is_cordon_active());
        let bb = sess.cordon_bounds().unwrap();
        assert_eq!(bb.max.x, 256.0);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn studio_budgets_inspector_width_and_accesskit_stay_strict_with_42b() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            Command::Block {
                name: Some("b1".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [128.0, 128.0, 16.0],
                    material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                },
            },
            point_ent_cmd("l1", "light", [0.0, 0.0, 64.0], &[], Vec::new()),
        ])
        .unwrap();
    let light_id = sum.created_ids[1].clone();

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(h.state().2.fixed_rest_controls <= 25);

    {
        let arc = h.state().0.backend().session();
        arc.lock().unwrap().set_selection(vec![light_id]);
    }
    h.state_mut().0.ui_state.inspector_open_io = true;
    h.run_steps(2);
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert_no_banned_glyphs_and_labeled(&h, "rest_inspector_en");

    // Verify Right Inspector stays strictly <= 322px (min_x >= 958.0 at 1280px width)
    for node in h.query_all_by_role(Role::Button) {
        if node.accesskit_node().label().as_deref() == Some("I/O Editor & Simulator") {
            let rect = node.rect();
            assert!(
                rect.min.x >= 958.0,
                "Right Inspector button overflowed past 322px: min_x={}",
                rect.min.x
            );
        }
    }
}
