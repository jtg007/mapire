//! Regression test ensuring in-game invisible Source tool/trigger brush entities
//! (`emp_comm_restrict` / `TOOLS/TOOLSTRIGGER`, `TOOLS/TOOLSPLAYERCLIP`, etc.) are automatically
//! hidden during live Playtest (`F5` / `Shift+F5` / `F6`) and restored on `Esc`.

use std::sync::Arc;

use omni_app::gui::{Lang, StudioHost};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PlaytestMode, PositionSpec, Session};
use omni_view::{OffscreenRenderer, ViewportTarget, is_ingame_invisible_tool_block};

#[test]
fn playtest_hides_toolstrigger_and_clip_brushes_until_exit() {
    let mut sess = Session::new_in_memory();
    let out = sess
        .apply(&[
            Command::Block {
                name: Some("floor".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-512.0, -512.0, -32.0),
                    max: PositionSpec::absolute(512.0, 512.0, 0.0),
                    material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                },
            },
            Command::Block {
                name: Some("player_clip_ramp".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(128.0, -64.0, 0.0),
                    max: PositionSpec::absolute(192.0, 64.0, 64.0),
                    material: Some("TOOLS/TOOLSPLAYERCLIP".to_owned()),
                },
            },
            Command::Object {
                name: Some("roof_restrict".to_owned()),
                classname: "emp_comm_restrict".to_owned(),
                origin: None,
                properties: Default::default(),
                blocks: vec![BlockSpec::Bounds {
                    min: PositionSpec::absolute(-128.0, -128.0, 128.0),
                    max: PositionSpec::absolute(128.0, 128.0, 320.0),
                    material: Some("TOOLS/TOOLSTRIGGER".to_owned()),
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("setup playtest map");

    let floor_id = out.created_ids[0].clone();
    let clip_id = out.created_ids[1].clone();
    let trigger_ent_id = out.created_ids[2].clone();

    {
        let map = sess.map();
        let floor_blk = map.blocks.iter().find(|b| b.id == floor_id).expect("floor");
        let clip_blk = map.blocks.iter().find(|b| b.id == clip_id).expect("clip");
        let trig_ent = map
            .entities
            .iter()
            .find(|e| e.id == trigger_ent_id)
            .expect("trigger");
        assert!(!is_ingame_invisible_tool_block(floor_blk));
        assert!(is_ingame_invisible_tool_block(clip_blk));
        assert!(trig_ent.blocks.iter().all(is_ingame_invisible_tool_block));
    }

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend, Lang::En);
    host.ui_state.show_tool_brushes = true;

    let mut off = OffscreenRenderer::new().expect("gpu");
    let mut target = ViewportTarget::new(wgpu::TextureFormat::Rgba8Unorm);
    let dev = off.device().clone();
    let queue = off.queue().clone();

    host.enter_playtest_72(PlaytestMode::Vehicle);
    host.render_viewport_if_dirty(off.renderer_mut(), &mut target, &dev, &queue);
    assert!(
        !off.renderer().show_tool_brushes(),
        "tool-brush overlay must be suppressed during active Playtest"
    );

    host.exit_playtest_72();
    host.render_viewport_if_dirty(off.renderer_mut(), &mut target, &dev, &queue);
    assert!(
        off.renderer().show_tool_brushes(),
        "tool-brush overlay preference must be restored immediately after exiting Playtest"
    );
}

#[test]
fn playtest_preserves_editor_selection_while_suppressing_inspector_and_gizmos() {
    let mut sess = Session::new_in_memory();
    let out = sess
        .apply(&[Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-256.0, -256.0, -32.0),
                max: PositionSpec::absolute(256.0, 256.0, 0.0),
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        }])
        .expect("floor");
    let floor_id = out.created_ids[0].clone();
    sess.set_selection(vec![floor_id.clone()]);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend.clone(), Lang::En);
    host.ui_state.face_edit.show_luxel_grid = true;
    host.ui_state.studio_42b.show_io_arrows = true;

    host.enter_playtest_72(PlaytestMode::Infantry);
    assert!(host.is_playtest_active());
    assert!(host.ui_state.studio_42b.playtest_72.summary.active);
    assert_eq!(
        backend.session().lock().unwrap().selection(),
        vec![floor_id.clone()],
        "entering Playtest must never destroy the user's editor selection"
    );

    host.exit_playtest_72();
    assert!(!host.is_playtest_active());
    assert!(!host.ui_state.studio_42b.playtest_72.summary.active);
    assert!(host.ui_state.face_edit.show_luxel_grid);
    assert!(host.ui_state.studio_42b.show_io_arrows);
    assert_eq!(
        backend.session().lock().unwrap().selection(),
        vec![floor_id],
        "exiting Playtest must restore the exact pre-playtest selection and inspector state"
    );
}

#[test]
fn playtest_hides_editor_only_spawn_and_helper_point_entities() {
    use omni_app::gui::is_ingame_invisible_helper_entity;
    use omni_session::Entity;

    assert!(is_ingame_invisible_helper_entity(&Entity::point(
        "sp_be",
        "emp_info_player_imp"
    )));
    assert!(is_ingame_invisible_helper_entity(&Entity::point(
        "sp_nf",
        "emp_info_player_nf"
    )));
    assert!(is_ingame_invisible_helper_entity(&Entity::point(
        "res_logic",
        "emp_resource_point"
    )));
    assert!(is_ingame_invisible_helper_entity(&Entity::point(
        "cube",
        "env_cubemap"
    )));
    for extra in [
        "emp_logic_resource_listener",
        "logic_case",
        "math_counter",
        "path_track",
        "move_rope",
        "keyframe_rope",
        "info_null",
    ] {
        assert!(
            is_ingame_invisible_helper_entity(&Entity::point("h", extra)),
            "{extra} must be hidden during Playtest"
        );
    }
    assert!(
        !is_ingame_invisible_helper_entity(&Entity::point("res_rock", "emp_resource_point_prop")),
        "visible resource node rock prop must remain rendered during Playtest"
    );
    assert!(
        !is_ingame_invisible_helper_entity(&Entity::point(
            "be_vf",
            "emp_building_imp_vehiclefactory"
        )),
        "visible Empires buildings must remain rendered during Playtest"
    );
}

#[test]
fn playtest_hides_brush_entity_wireframe_outlines() {
    use omni_view::{OverlayState, PlaytestOverlay, SceneMeshBuilder, SelectionState};
    use std::collections::BTreeMap;

    let mut sess = Session::new_in_memory();
    let _ = sess
        .apply(&[Command::Object {
            name: Some("btn".to_owned()),
            classname: "func_button".to_owned(),
            origin: None,
            properties: BTreeMap::new(),
            blocks: vec![BlockSpec::Bounds {
                min: PositionSpec::absolute(0.0, 0.0, 32.0),
                max: PositionSpec::absolute(16.0, 32.0, 64.0),
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            }],
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("func_button");

    let sel = SelectionState::default();
    let editor_mesh = SceneMeshBuilder::build_with_models(
        sess.map(),
        &sel,
        &OverlayState::default(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
    );
    assert!(
        !editor_mesh.line_vertices.is_empty(),
        "editor mode must draw brush-entity outlines"
    );

    let play_ov = OverlayState {
        playtest_overlay: Some(PlaytestOverlay {
            active: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let empty_sess = Session::new_in_memory();
    let play_empty = SceneMeshBuilder::build_with_models(
        empty_sess.map(),
        &sel,
        &play_ov,
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
    );
    let play_mesh = SceneMeshBuilder::build_with_models(
        sess.map(),
        &sel,
        &play_ov,
        &BTreeMap::new(),
        &BTreeMap::new(),
        false,
    );
    assert_eq!(
        play_mesh.line_vertices.len(),
        play_empty.line_vertices.len(),
        "active Playtest must add 0 brush-entity wireframe outline verts (got {} vs empty {})",
        play_mesh.line_vertices.len(),
        play_empty.line_vertices.len()
    );
}

#[test]
fn playtest_suppresses_tactical_and_editor_overlays_until_exit() {
    let sess = Session::new_empires_starter().expect("starter");
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend.clone(), Lang::En);
    assert!(host.ui_state.studio_42b.empires_61b.show_tactical_overlays);

    let before = {
        let g = backend.session();
        let s = g.lock().unwrap();
        host.build_overlay_state(&s)
    };
    assert!(
        !before.emp_tactical_overlays.is_empty(),
        "editor mode must show Empires tactical overlays when enabled"
    );

    host.enter_playtest_72(PlaytestMode::Infantry);
    let during = {
        let g = backend.session();
        let s = g.lock().unwrap();
        host.build_overlay_state(&s)
    };
    assert!(
        during.emp_tactical_overlays.is_empty()
            && during.heatmap_cells.is_empty()
            && !during.show_grid
            && !during.show_move_gizmo
            && during.cordon_box.is_none(),
        "active Playtest must suppress all editor overlays"
    );

    host.exit_playtest_72();
    let after = {
        let g = backend.session();
        let s = g.lock().unwrap();
        host.build_overlay_state(&s)
    };
    assert!(
        !after.emp_tactical_overlays.is_empty(),
        "tactical overlays must return immediately after exiting Playtest"
    );
}
