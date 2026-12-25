//! Paket `3.2d` regression tests for Blocks 1, 2, and 5 across `omni-mcp`, `omni-view`, and `omni-app`:
//! - `owner.lock` IPC auto-attach (`connect_or_host_mcp_project`), live GUI handover preserving
//!   unsaved edits & undo stack + transparent agent IPC forwarding, and multi-client IPC concurrency
//! - MCP `look` without `out_path` returning real PNG base64 / `ContentBlock::image`, `describe`
//!   returning `selection`, and `OffscreenRenderer` skybox reset across maps
//! - Live UI hardening: `Block (B)` exiting Face Mode, `Ctrl+K` tool activation, `Space`
//!   hovered-pane maximize, Marquee & `Ctrl+A` excluding hidden skybox/nodraw brushes,
//!   non-modal unsaved-changes protection, and Inspector face-switch refresh.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use egui_kittest::Harness;
use glam::DVec3;
use omni_app::connect_or_host_mcp_project;
use omni_app::gui::{
    EditMode, EditorUiState, Lang, PaneKind, PendingDiscardAction, ShortcutAction, StudioHost,
    ToolKind, ViewLookProvider, render_studio_frame,
};
use omni_mcp::{
    IpcClientBackend, IpcServer, LocalSessionBackend, McpBackend, ToolRequest,
    default_window_endpoint, parse_tool_call, request_gui_handover,
};
use omni_session::{
    BlockSpec, Command, DescribeKind, FaceSelector, LookProvider, LookRequest, PositionSpec,
    Session,
};
use omni_view::{
    Camera, OffscreenRenderer, RenderOptions, SkyboxUpload, ViewKind, pick_marquee_ids_with_options,
};
use serde_json::json;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_app_32d_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn single_owner_auto_attach_live_gui_handover_and_multi_client_ipc_work_end_to_end() {
    let tmp = TempDir::new("handover");
    let proj_dir = tmp.path().join("shared_arena.mapire");

    // 1. Headless MCP starts first and owns `proj_dir`, publishing its IPC endpoint into `owner.json`.
    let (agent_backend, agent_ipc_server) =
        connect_or_host_mcp_project(&proj_dir).expect("host headless MCP project");
    assert!(
        agent_ipc_server.is_some(),
        "first MCP instance must host IpcServer"
    );

    // Apply an unsaved block via headless MCP (`dirty == true`, `undo_depth == 1`).
    let applied = agent_backend
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "block", "name": "agent_bunker", "origin": [0, 0, 0], "size": [128, 128, 96]}
            ]),
        })
        .expect("agent apply block");
    let bunker_id = applied["created_ids"][0].as_str().unwrap().to_owned();

    // 2. Second `connect_or_host_mcp_project(&proj_dir)` auto-attaches over IPC instead of failing!
    let (peer_backend, peer_server) =
        connect_or_host_mcp_project(&proj_dir).expect("second MCP auto-attaches");
    assert!(
        peer_server.is_none(),
        "second MCP must attach as IPC client"
    );

    let ov = peer_backend
        .execute(ToolRequest::Overview)
        .expect("peer overview over IPC");
    assert_eq!(ov["blocks"], json!(1));
    assert_eq!(ov["dirty"], json!(true));
    assert_eq!(ov["undo_depth"], json!(1));

    // `describe` now includes `selection`, and `find` accepts both `q` and `query` + accurate error hint!
    let desc = peer_backend
        .execute(ToolRequest::Describe {
            kind: DescribeKind::Command,
            name: "fit_texture".to_owned(),
        })
        .expect("peer describe");
    assert!(desc["selection"].is_array());
    let find_alias = parse_tool_call(
        "find",
        Some(
            json!({"kind": "block", "query": "agent_bunker"})
                .as_object()
                .unwrap()
                .clone(),
        ),
    )
    .expect("find query alias");
    let found_via_alias = peer_backend.execute(find_alias).expect("execute find");
    assert_eq!(found_via_alias["total"], json!(1));
    let find_err = parse_tool_call(
        "find",
        Some(json!({"kind": "bogus"}).as_object().unwrap().clone()),
    )
    .unwrap_err();
    assert!(find_err.contains("\"q\":"));

    // 3. Multi-client concurrent IPC calls complete without head-of-line blocking or error.
    let handles: Vec<_> = (0..6)
        .map(|_| {
            let client = Arc::clone(&peer_backend);
            thread::spawn(move || {
                for _ in 0..4 {
                    let res = client
                        .execute(ToolRequest::Overview)
                        .expect("concurrent overview");
                    assert_eq!(res["blocks"], json!(1));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("concurrent IPC worker join");
    }

    // 4. User opens `omni edit` GUI on `proj_dir` -> GUI requests handover from headless agent,
    // adopts unsaved map + full undo history, binds GUI `IpcServer`, and headless agent forwards
    // subsequent calls seamlessly into the new GUI window!
    let owner_info = omni_session::read_active_owner_info(&proj_dir).expect("active owner info");
    assert!(owner_info.is_headless_agent);
    let agent_ep = owner_info.ipc_endpoint.expect("agent IPC endpoint");

    let gui_ep = default_window_endpoint(&format!(
        "gui_test_{}",
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
    .expect("gui endpoint");
    let bundle =
        request_gui_handover(&agent_ep, Some(gui_ep.clone())).expect("request GUI handover");
    let mut gui_sess = Session::adopt_handover(bundle).expect("adopt handover in GUI");
    gui_sess
        .set_owner_ipc_endpoint(Some(gui_ep.clone()), false)
        .expect("publish GUI endpoint");
    assert_eq!(gui_sess.map().blocks.len(), 1);
    assert_eq!(gui_sess.map().blocks[0].id, bunker_id);
    assert!(gui_sess.dirty());
    // GUI inherited the agent's undo history!
    gui_sess.undo().unwrap();
    assert_eq!(gui_sess.map().blocks.len(), 0);
    gui_sess.redo().unwrap();
    assert_eq!(gui_sess.map().blocks.len(), 1);

    let gui_backend = Arc::new(LocalSessionBackend::new(gui_sess));
    let _gui_ipc =
        IpcServer::bind(&gui_ep, gui_backend.clone() as Arc<dyn McpBackend>).expect("bind GUI IPC");
    let mut host = StudioHost::new_with_endpoint(gui_backend, Lang::En, Some(gui_ep.clone()));

    // Original headless `agent_backend` STILL works by transparently forwarding to `gui_ep`!
    agent_backend
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "object", "name": "forwarded_sun", "classname": "light", "origin": [64, 64, 128]}
            ]),
        })
        .expect("headless agent forwards apply to GUI");
    assert!(
        host.poll_external_updates(),
        "StudioHost O(1) revision/activity poll must detect forwarded agent mutation"
    );
    assert_eq!(host.ui_state.agent_last_tool.as_deref(), Some("apply"));
    assert!(host.ui_state.agent_can_undo);

    // Third `connect_or_host_mcp_project(&proj_dir)` now auto-attaches directly to the GUI window!
    let (third_backend, third_server) =
        connect_or_host_mcp_project(&proj_dir).expect("third MCP attaches to GUI");
    assert!(third_server.is_none());
    let ov_gui = third_backend.execute(ToolRequest::Overview).unwrap();
    assert_eq!(ov_gui["blocks"], json!(1));
    assert_eq!(ov_gui["entities"], json!(1));
    let _ = IpcClientBackend::new(&gui_ep)
        .execute(ToolRequest::Overview)
        .unwrap();
}

#[test]
fn look_without_out_path_returns_inline_png_base64_and_offscreen_clears_stale_skybox() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::Block {
        name: Some("floor".to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(-128.0, -128.0, -16.0),
            size: [256.0, 256.0, 16.0],
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    }])
    .unwrap();

    // On Wine without Vulkan ICD, GPU adapter creation may legitimately return `Err`; on Linux it must succeed.
    let provider = ViewLookProvider::new();
    let capture = match provider.capture(
        sess.map(),
        &BTreeSet::new(),
        &BTreeSet::new(),
        &[],
        &LookRequest {
            view: "quad".to_owned(),
            width: 160,
            height: 120,
            out_path: None,
            ..LookRequest::default()
        },
    ) {
        Ok(c) => c,
        Err(err) if cfg!(windows) && err.contains("NoGpuAdapter") => return,
        Err(err) if cfg!(windows) && err.contains("no suitable GPU") => return,
        Err(err) => panic!("ViewLookProvider capture failed: {err}"),
    };
    assert_eq!((capture.width, capture.height), (160, 120));
    assert!(capture.bytes_len > 64);
    let b64 = capture
        .png_base64
        .expect("look without out_path must populate png_base64");
    // Standard PNG signature `\x89PNG\r\n\x1a\n` encodes to Base64 prefix `iVBORw0KGgo`.
    assert!(
        b64.starts_with("iVBORw0KGgo"),
        "expected valid PNG base64 header, got prefix `{}`",
        &b64[..b64.len().min(16)]
    );

    // Verify `OffscreenRenderer` clears skybox when switching from a skybox map to a map without skyname!
    let mut offscreen = OffscreenRenderer::new().expect("init offscreen");
    let mut sky_map = sess.map().clone();
    sky_map
        .world_properties
        .insert("skyname".to_owned(), "test_red_sky".to_owned());
    let red_face = vec![255u8, 20, 20, 255];
    let sky_upload = SkyboxUpload {
        skyname: "test_red_sky".to_owned(),
        face_size: 1,
        faces_rgba8: std::array::from_fn(|_| red_face.clone()),
    };
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(DVec3::new(0.0, 0.0, 64.0), DVec3::new(0.0, 200.0, 180.0));

    let opts_with_sky = RenderOptions {
        width: 64,
        height: 64,
        skybox: Some(sky_upload),
        ..RenderOptions::default()
    };
    let _ = offscreen
        .render_rgba(&sky_map, &cam, &opts_with_sky)
        .expect("render with skybox");
    assert_eq!(offscreen.renderer().skybox_name(), Some("test_red_sky"));

    // Second render of SAME map with `opts.skybox = None` (simulating `resolve_map_skybox_upload` cache hit)
    // must KEEP `"test_red_sky"` loaded!
    let opts_cached = RenderOptions {
        width: 64,
        height: 64,
        skybox: None,
        ..RenderOptions::default()
    };
    let _ = offscreen
        .render_rgba(&sky_map, &cam, &opts_cached)
        .expect("render cached skybox");
    assert_eq!(offscreen.renderer().skybox_name(), Some("test_red_sky"));

    // Rendering a map WITHOUT `skyname` must automatically clear the stale skybox!
    let _ = offscreen
        .render_rgba(sess.map(), &cam, &opts_cached)
        .expect("render map without skyname");
    assert_eq!(offscreen.renderer().skybox_name(), None);
}

#[test]
fn ui_hardening_face_mode_exit_marquee_tool_filter_unsaved_guard_and_inspector_face_refresh() {
    let mut starter = Session::new_empires_starter().expect("create starter");
    let solid_out = starter
        .apply(&[Command::Block {
            name: Some("interior_crate".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
            },
        }])
        .unwrap();
    let crate_id = solid_out.created_ids[0].clone();
    starter
        .apply(&[Command::Texture {
            target: crate_id.clone(),
            material: "CONCRETE/CONCRETEFLOOR001A".to_owned(),
            face: Some(FaceSelector::Index(2)),
            u_offset: Some(12.0),
            v_offset: None,
            u_scale: Some(0.75),
            v_scale: Some(0.75),
            rotation: None,
        }])
        .unwrap();

    // 1. Marquee selection excludes `TOOLS/TOOLSSKYBOX` walls unless `show_tool_brushes == true`.
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::ZERO, 16_384.0);
    let hits_hidden_tools = pick_marquee_ids_with_options(
        starter.map(),
        &BTreeSet::new(),
        false,
        &top,
        1.0,
        [0.0, 0.0],
        [1.0, 1.0],
    );
    let hits_shown_tools = pick_marquee_ids_with_options(
        starter.map(),
        &BTreeSet::new(),
        true,
        &top,
        1.0,
        [0.0, 0.0],
        [1.0, 1.0],
    );
    assert!(
        hits_shown_tools.len() > hits_hidden_tools.len(),
        "skybox shell walls must be excluded when show_tool_brushes=false"
    );

    let backend = Arc::new(LocalSessionBackend::new(starter));
    let mut host = StudioHost::new(backend, Lang::En);

    // 2. `Ctrl+A` (`SelectAllVisible`) also excludes invisible skybox shell brushes when `show_tool_brushes=false`.
    host.ui_state.show_tool_brushes = false;
    host.handle_shortcut(ShortcutAction::SelectAll);
    let count_no_tools = host.backend().session().lock().unwrap().selection().len();
    host.ui_state.show_tool_brushes = true;
    host.handle_shortcut(ShortcutAction::SelectAll);
    let count_with_tools = host.backend().session().lock().unwrap().selection().len();
    assert!(count_with_tools > count_no_tools);
    host.ui_state.show_tool_brushes = false;

    // 3. Entering Face Mode (`3`) then switching to `Block (B)` exits Face Mode cleanly!
    host.backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![crate_id.clone()]);
    host.handle_shortcut(ShortcutAction::ModeFace);
    host.ui_state.selected_face = Some(2);
    assert_eq!(host.ui_state.edit_mode, EditMode::Face);
    host.handle_shortcut(ShortcutAction::ToolBlock);
    assert_eq!(host.ui_state.tool, ToolKind::Block);
    assert_eq!(host.ui_state.edit_mode, EditMode::Object);
    assert_eq!(host.ui_state.selected_face, None);

    // 4. `Ctrl+K` quick search finds `"Block"` tool and `QuickCommand::GuardianAutoFix`.
    host.ui_state.search_query = "autofix".to_owned();
    let hits = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        host.ui_state.filter_quick_search(&sess, 8)
    };
    assert!(hits.iter().any(|h| h.command.is_some()));
    host.ui_state.search_query = "block".to_owned();
    let tool_hits = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        host.ui_state.filter_quick_search(&sess, 8)
    };
    assert!(tool_hits.iter().any(|h| h.tool == Some(ToolKind::Block)));

    // 5. `Space` (`ViewMaximize`) promotes `hovered_pane` before maximizing out of Quad view.
    host.ui_state.quad_view = true;
    host.ui_state.active_pane = PaneKind::Perspective3D;
    host.hovered_pane = Some(ViewKind::SideYZ);
    host.handle_shortcut(ShortcutAction::ViewMaximize);
    assert!(!host.ui_state.quad_view);
    assert_eq!(host.ui_state.active_pane, PaneKind::SideYZ);

    // 6. Non-modal unsaved-changes guard intercepts window close, `NewEmptyMap`, AND Drag-&-Drop!
    assert!(host.has_unsaved_user_edits());
    assert!(
        !host.request_close_window(),
        "first CloseRequested on dirty session must open inline confirmation instead of exiting"
    );
    assert_eq!(
        host.ui_state.pending_discard,
        Some(PendingDiscardAction::CloseWindow)
    );
    host.ui_state.pending_discard = None;

    let tmp_dnd = TempDir::new("dnd_guard");
    let drop_vmf = tmp_dnd.path().join("incoming.vmf");
    fs::write(&drop_vmf, "world\n{\n}\n").unwrap();
    host.on_file_dropped(drop_vmf.clone());
    assert_eq!(
        host.ui_state.pending_discard,
        Some(PendingDiscardAction::OpenPath(drop_vmf))
    );
    host.ui_state.pending_discard = None;

    // 7. Inspector refreshes drafts immediately when `selected_face` switches on the same block!
    let sess_for_ui = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let mut s = Session::new_in_memory();
        let b = s
            .apply(&[Command::Block {
                name: Some("multi_face".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            }])
            .unwrap();
        let bid = b.created_ids[0].clone();
        s.apply(&[Command::Texture {
            target: bid.clone(),
            material: "CONCRETE/CONCRETEFLOOR001A".to_owned(),
            face: Some(FaceSelector::Index(2)),
            u_offset: Some(16.0),
            v_offset: None,
            u_scale: Some(0.75),
            v_scale: Some(0.75),
            rotation: None,
        }])
        .unwrap();
        s.set_selection(vec![bid]);
        drop(sess);
        s
    };
    struct InspState {
        ui: EditorUiState,
        sess: Session,
    }
    let mut harness = Harness::new_ui_state(
        |ui, st: &mut InspState| {
            let _ = render_studio_frame(ui, &mut st.ui, &st.sess);
        },
        InspState {
            ui: EditorUiState {
                edit_mode: EditMode::Face,
                selected_face: Some(0),
                ..EditorUiState::default()
            },
            sess: sess_for_ui,
        },
    );
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui.inspector_draft_material,
        "DEV/DEV_MEASUREWALL01A"
    );
    assert!((harness.state().ui.inspector_draft_scale - 0.25).abs() < 1e-6);

    // Switch to face 2 on the SAME block -> drafts immediately update to face 2's material & scale!
    harness.state_mut().ui.selected_face = Some(2);
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui.inspector_draft_material,
        "CONCRETE/CONCRETEFLOOR001A"
    );
    assert!((harness.state().ui.inspector_draft_scale - 0.75).abs() < 1e-6);

    // Undo face 2's texture change -> revision change immediately refreshes Inspector drafts back to face 0 defaults!
    harness.state_mut().sess.undo().unwrap();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui.inspector_draft_material,
        "DEV/DEV_MEASUREWALL01A"
    );
    let _ = BTreeMap::<String, String>::new();
}
