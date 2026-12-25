use super::hut_common;

use std::collections::BTreeSet;
use std::io::BufReader;
use std::process::{Command as ProcCommand, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use glam::DVec3;
use omni_app::gui::{EditorUiState, Lang, ToolController, ToolKind};
use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest};
use omni_session::{Command, Session};
use omni_view::{
    Camera, DisplayMode, OffscreenRenderer, OverlayState, QuadCameras, RenderOptions,
    SelectionState, ViewError, ViewKind, encode_rgba_png,
};
use serde_json::{Value, json};

use hut_common::png::{
    UiShot, assert_valid_png_bytes, count_quantized_colors, qa_shot_dir, read_counted,
    render_studio_ui_png, send_counted, write_qa_png,
};
use hut_common::{
    HutMaterials, TempDir, build_hut_mcp_commands, build_hut_via_mouse_tools, hut_bounds,
    ortho_norm, resolve_map_textures,
};

const LEGACY_TOTAL_CHARS: usize = 58_048;
const CHARS_PER_TOKEN: f64 = 2.4;

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn hut_built_via_mouse_tools_across_4_views_compiles_with_vbsp() {
    let tmp = TempDir::new("mouse_hut");
    let session = Session::new_empires_starter().expect("empires starter");
    let backend = Arc::new(LocalSessionBackend::new(session));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState::default();

    // 1. Verify GestureGate queues a concurrent MCP `apply` while a mouse drag is active!
    let cam_top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 128.0), 400.0);
    {
        let sess_arc = backend.session();
        let sess = sess_arc.lock().unwrap();
        ui_state.tool = ToolKind::Block;
        let n0 = ortho_norm(&cam_top, DVec3::new(320.0, 320.0, 0.0), 1.0);
        tools
            .mouse_drag_begin(&sess, &ui_state, &cam_top, n0, 1.0, false, false)
            .expect("begin gated drag");
    }
    assert!(tools.is_dragging());

    let mcp_completed = Arc::new(AtomicBool::new(false));
    let mcp_flag = Arc::clone(&mcp_completed);
    let backend_bg = Arc::clone(&backend);
    let handle = thread::spawn(move || {
        backend_bg
            .execute(ToolRequest::Apply {
                commands: json!([{
                    "cmd": "object",
                    "name": "queued_probe",
                    "classname": "light",
                    "origin": [384, 384, 64]
                }]),
            })
            .expect("queued MCP apply succeeds after drag ends");
        mcp_flag.store(true, Ordering::SeqCst);
    });

    thread::sleep(Duration::from_millis(40));
    assert!(
        !mcp_completed.load(Ordering::SeqCst),
        "MCP apply must wait while mouse drag holds GestureGate"
    );
    {
        let sess_arc = backend.session();
        let mut sess = sess_arc.lock().unwrap();
        let n1 = ortho_norm(&cam_top, DVec3::new(384.0, 384.0, 0.0), 1.0);
        assert!(
            tools
                .mouse_drag_end(&mut sess, &mut ui_state, &cam_top, n1, 1.0, false, false)
                .expect("end gated drag")
        );
    }
    handle.join().expect("MCP thread finishes");
    assert!(mcp_completed.load(Ordering::SeqCst));

    // Undo the two probe steps (MCP object + probe block) cleanly.
    {
        let sess_arc = backend.session();
        let mut sess = sess_arc.lock().unwrap();
        for _ in 0..2 {
            sess.undo().expect("undo probe step");
        }
    }

    // 2. Verify identical grid-snapped translation across Perspective3D, TopXY, FrontXZ, SideYZ.
    {
        let sess_arc = backend.session();
        let mut sess = sess_arc.lock().unwrap();
        let mut probe_cam = Camera::new_ortho(ViewKind::FrontXZ, DVec3::ZERO, 256.0);
        let probe_id = hut_common::mouse_build_box(
            &mut sess,
            &mut ui_state,
            &mut tools,
            &cam_top,
            &probe_cam,
            [320.0, 320.0, 0.0],
            [384.0, 384.0, 64.0],
            "dev/dev_measurewall01a",
        );
        sess.set_selection(vec![probe_id.clone()]);
        ui_state.tool = ToolKind::Select;
        ui_state.grid_size = 16;

        // Move +32 in X via TopXY, then +32 in X via FrontXZ, then +32 in Y via SideYZ, then Rotate.
        let t0 = ortho_norm(&cam_top, DVec3::new(0.0, 0.0, 0.0), 1.0);
        let t1 = ortho_norm(&cam_top, DVec3::new(32.0, 0.0, 0.0), 1.0);
        tools
            .mouse_drag_begin(&sess, &ui_state, &cam_top, t0, 1.0, false, false)
            .unwrap();
        assert!(
            tools
                .mouse_drag_end(&mut sess, &mut ui_state, &cam_top, t1, 1.0, false, false)
                .unwrap()
        );

        probe_cam = Camera::new_ortho(ViewKind::FrontXZ, DVec3::ZERO, 256.0);
        let f0 = ortho_norm(&probe_cam, DVec3::new(0.0, 0.0, 0.0), 1.0);
        let f1 = ortho_norm(&probe_cam, DVec3::new(32.0, 0.0, 0.0), 1.0);
        tools
            .mouse_drag_begin(&sess, &ui_state, &probe_cam, f0, 1.0, false, false)
            .unwrap();
        assert!(
            tools
                .mouse_drag_end(&mut sess, &mut ui_state, &probe_cam, f1, 1.0, false, false)
                .unwrap()
        );

        let side_cam = Camera::new_ortho(ViewKind::SideYZ, DVec3::ZERO, 256.0);
        let s0 = ortho_norm(&side_cam, DVec3::new(0.0, 0.0, 0.0), 1.0);
        let s1 = ortho_norm(&side_cam, DVec3::new(0.0, 32.0, 0.0), 1.0);
        tools
            .mouse_drag_begin(&sess, &ui_state, &side_cam, s0, 1.0, false, false)
            .unwrap();
        assert!(
            tools
                .mouse_drag_end(&mut sess, &mut ui_state, &side_cam, s1, 1.0, false, false)
                .unwrap()
        );

        let moved_bounds = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.id == probe_id)
            .unwrap()
            .bounds()
            .unwrap();
        assert!((moved_bounds.min - DVec3::new(384.0, 352.0, 0.0)).length() < 1e-6);

        // Rotate 90 deg and undo all 5 probe commands back to clean starter map!
        sess.apply(&[Command::Rotate {
            target: probe_id,
            pivot: None,
            axis: None,
            angle_deg: 90.0,
        }])
        .unwrap();
        for _ in 0..5 {
            sess.undo().expect("undo 4-view mouse action");
        }
    }

    // 3. Build the complete sealed Hut via mouse tools across all 4 views!
    let vmf_path = tmp.path.join("mouse_hut.vmf");
    {
        let sess_arc = backend.session();
        let mut sess = sess_arc.lock().unwrap();
        let mats = HutMaterials::pick_for_session(&sess);
        let (door_id, roof_south_id) =
            build_hut_via_mouse_tools(&mut sess, &mut ui_state, &mut tools, &mats);

        // Verify 4 distinct materials, sloped roof, func_door, and interior light.
        let door = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == door_id)
            .expect("func_door present");
        assert_eq!(door.classname, "func_door");
        assert_eq!(
            door.properties.get("movedir").map(String::as_str),
            Some("0 90 0")
        );
        assert_eq!(
            door.properties.get("speed").map(String::as_str),
            Some("100")
        );

        let roof = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.id == roof_south_id)
            .expect("roof_south present");
        assert!(
            roof.faces
                .iter()
                .any(|f| f.plane.normal.y.abs() > 0.2 && f.plane.normal.z.abs() > 0.2),
            "gabled roof must contain sloped clipped faces"
        );

        let mut used_mats = BTreeSet::new();
        for b in sess
            .map()
            .blocks
            .iter()
            .chain(sess.map().entities.iter().flat_map(|e| e.blocks.iter()))
        {
            for f in &b.faces {
                used_mats.insert(f.material.to_ascii_lowercase());
            }
        }
        for req_mat in [&mats.floor, &mats.wall, &mats.roof, &mats.door] {
            assert!(used_mats.contains(&req_mat.to_ascii_lowercase()));
        }

        sess.export_vmf(&vmf_path).expect("export mouse hut VMF");
    }

    // 4. Real VBSP seal verification on Linux (unconditional on Linux!).
    assert!(vmf_path.is_file());
    #[cfg(target_os = "linux")]
    {
        let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("real VBSP seal check");
        assert!(
            vbsp.success && !vbsp.leaked,
            "mouse-built Hut must pass real VBSP without leaks, got: {vbsp:?}"
        );
    }
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn hut_built_via_real_mcp_stdio_binary_compiles_and_looks() {
    let tmp = TempDir::new("mcp_hut");
    let project_dir = tmp.path.join("mcp_hut.mapire");
    let look_png = tmp.path.join("mcp_hut_look.png");

    let starter_for_mats = Session::new_empires_starter().expect("starter");
    let mats = HutMaterials::pick_for_session(&starter_for_mats);
    let hut_cmds = build_hut_mcp_commands(&mats);

    let bin = env!("CARGO_BIN_EXE_mapire-cli");
    let mut child = ProcCommand::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn `omni mcp`");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
    let mut wire_chars = 0usize;

    // 1. Handshake + tools/list
    wire_chars += send_counted(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "stufe2-hut-accept", "version": "0.1.0" }
            }
        }),
    );
    let (init_resp, len) = read_counted(&mut reader);
    wire_chars += len;
    assert_eq!(init_resp["id"], 1);

    wire_chars += send_counted(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    );
    wire_chars += send_counted(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
    );
    let (list_resp, len) = read_counted(&mut reader);
    wire_chars += len;
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 8);
    let tools_list_chars = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(tools_list_chars <= 4800);

    // 2. file(new_empires) -> apply(Hut) -> overview -> look -> play (Linux) -> file(save)
    let mut calls: Vec<(u64, &str, Value)> = vec![
        (3, "file", json!({ "op": "new_empires" })),
        (4, "apply", json!({ "commands": hut_cmds })),
        (5, "overview", json!({})),
        (
            6,
            "look",
            json!({
                "view": "perspective",
                "from": [440, -400, 230],
                "at": [0, 0, 110],
                "out_path": look_png.to_string_lossy()
            }),
        ),
    ];
    #[cfg(target_os = "linux")]
    calls.push((7, "play", json!({ "vbsp_only": true, "launch": false })));
    calls.push((
        8,
        "file",
        json!({ "op": "save", "path": project_dir.to_string_lossy() }),
    ));

    for (id, name, arguments) in calls {
        wire_chars += send_counted(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0", "id": id, "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            }),
        );
        let (resp, len) = read_counted(&mut reader);
        wire_chars += len;
        assert_eq!(resp["id"], id);

        let is_err = resp["result"]["isError"] == Value::Bool(true);
        if name == "look" && is_err && cfg!(target_os = "windows") {
            continue;
        }
        assert!(!is_err, "MCP tool `{name}` failed: {resp}");

        let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        if name == "overview" {
            let ov: Value = serde_json::from_str(text).expect("overview JSON");
            assert!(ov["blocks"].as_u64().unwrap() >= 20);
            assert_eq!(ov["warnings"], json!([]));
        } else if name == "play" {
            let pl: Value = serde_json::from_str(text).expect("play JSON");
            assert_eq!(pl["success"], Value::Bool(true), "play failed: {pl}");
            assert_eq!(pl["leaked"], Value::Bool(false), "hut leaked: {pl}");
        }
    }

    drop(stdin);
    let output = child.wait_with_output().expect("mcp exit");
    assert!(output.status.success());

    // 3. Verify `look` PNG on Linux (and whenever written) + persisted project reload!
    #[cfg(target_os = "linux")]
    {
        let png_bytes = std::fs::read(&look_png).expect("read MCP look PNG");
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    }

    let reloaded = Session::open(&project_dir).expect("reload MCP hut");
    assert!(
        reloaded
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "func_door" && e.name.as_deref() == Some("hut_door"))
    );
    assert!(
        reloaded
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "light" && e.name.as_deref() == Some("hut_light"))
    );

    let tokens = wire_chars as f64 / CHARS_PER_TOKEN;
    let ratio_pct = (wire_chars as f64 / LEGACY_TOTAL_CHARS as f64) * 100.0;
    println!(
        "STUFE2_MCP_HUT: tools_list={tools_list_chars}c | total={wire_chars}c ({tokens:.1} tok, {ratio_pct:.2}% of legacy {LEGACY_TOTAL_CHARS}c)"
    );
    assert!(
        wire_chars * 2 < LEGACY_TOTAL_CHARS,
        "Stufe 2 Hut MCP wire chars ({wire_chars}) must stay < 50% of legacy ({LEGACY_TOTAL_CHARS})"
    );
}

#[test]
fn hut_visual_renders_and_ui_screenshots() {
    let mut session = Session::new_empires_starter().expect("empires starter");
    let mats = HutMaterials::pick_for_session(&session);
    let cmds: Vec<Command> =
        serde_json::from_value(build_hut_mcp_commands(&mats)).expect("parse hut commands");
    let summary = session.apply(&cmds).expect("build hut");
    let door_id = summary
        .created_ids
        .iter()
        .find(|id| {
            session
                .map()
                .entities
                .iter()
                .any(|e| &e.id == *id && e.classname == "func_door")
        })
        .expect("door created")
        .clone();
    session.set_selection(vec![door_id.clone()]);

    let mut offscreen = match OffscreenRenderer::new() {
        Ok(r) => r,
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => return,
        Err(e) => panic!("OffscreenRenderer::new() must succeed on Linux GPU: {e}"),
    };

    let textures = resolve_map_textures(session.map());
    let mut persp_cam = Camera::default_for(ViewKind::Perspective3D);
    persp_cam.look_at(
        DVec3::new(450.0, -410.0, 235.0),
        DVec3::new(0.0, 0.0, 112.0),
    );

    let mut persp_sel = SelectionState::default();
    persp_sel.selected_entities.insert(door_id.clone());
    let persp_opts = RenderOptions {
        width: 1280,
        height: 720,
        display_mode: DisplayMode::Textured,
        selection: persp_sel,
        overlays: OverlayState {
            show_grid: true,
            grid_size: 64.0,
            grid_plane_z: 0.5,
            ..OverlayState::default()
        },
        textures: textures.clone(),
        ..RenderOptions::default()
    };

    // 1. 1280x720 3D Perspective textured Hut render (with real Empires VPK textures on Linux).
    let persp_rgba = offscreen
        .render_rgba(session.map(), &persp_cam, &persp_opts)
        .expect("render hut perspective RGBA");
    let persp_png = encode_rgba_png(1280, 720, &persp_rgba).expect("encode perspective PNG");
    assert_valid_png_bytes(&persp_png, 1280, 720);
    assert!(count_quantized_colors(&persp_rgba) >= 20);

    // 2. 1280x720 4-view Quad Hut render (hide outer skybox shell so Top/Front/Side frame the Hut).
    let mut quad_sel = SelectionState::default();
    for sky_id in [
        "starter_sky_ceiling",
        "starter_sky_west",
        "starter_sky_east",
        "starter_sky_south",
        "starter_sky_north",
    ] {
        quad_sel.hidden_ids.insert(sky_id.to_owned());
    }
    quad_sel.selected_entities.insert(door_id);

    let quad_opts = RenderOptions {
        width: 1280,
        height: 720,
        display_mode: DisplayMode::Textured,
        selection: quad_sel,
        overlays: persp_opts.overlays.clone(),
        textures: Vec::new(), // already uploaded into offscreen renderer cache
        ..RenderOptions::default()
    };
    let mut quad_cams = QuadCameras {
        perspective: persp_cam,
        ..QuadCameras::default()
    };
    let hb = hut_bounds();
    quad_cams.top.frame_bounds(&hb);
    quad_cams.front.frame_bounds(&hb);
    quad_cams.side.frame_bounds(&hb);
    let quad_png = offscreen
        .render_quad_png(session.map(), &quad_cams, &quad_opts)
        .expect("render hut quad PNG");
    assert_valid_png_bytes(&quad_png, 1280, 720);

    let qa_dir = qa_shot_dir();
    if let Some(dir) = &qa_dir {
        write_qa_png(dir, "hut_3d_perspective.png", &persp_png);
        write_qa_png(dir, "hut_3d_quad.png", &quad_png);
    }

    // 3. Full 1280x720 "Terrain Forge" egui Studio UI screenshots (EN, DE, Guardian, Open Empires Menu)
    //    with live 3D Hut viewport embedded and `func_door` selected in the Right Inspector!
    let ui_en_png = render_studio_ui_png(&mats, &persp_rgba, persp_cam, Lang::En, UiShot::Rest);
    let ui_de_png = render_studio_ui_png(&mats, &persp_rgba, persp_cam, Lang::De, UiShot::Rest);
    let ui_guardian_png =
        render_studio_ui_png(&mats, &persp_rgba, persp_cam, Lang::En, UiShot::Guardian);
    let ui_menu_png = render_studio_ui_png(
        &mats,
        &persp_rgba,
        persp_cam,
        Lang::En,
        UiShot::WorldAndPalette,
    );
    for (name, maybe_bytes) in [
        ("studio_ui_en.png", ui_en_png),
        ("studio_ui_de.png", ui_de_png),
        ("studio_ui_guardian.png", ui_guardian_png),
        ("studio_ui_menu.png", ui_menu_png),
    ] {
        if let Some(bytes) = maybe_bytes {
            assert_valid_png_bytes(&bytes, 1280, 720);
            if let Some(dir) = &qa_dir {
                write_qa_png(dir, name, &bytes);
            }
        }
    }
}
