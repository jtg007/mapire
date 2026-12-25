//! Paket 3.3 GUI & MCP acceptance tests: dialog-free Compile & Launch Popover (`Shift+F9` /
//! Play-Chevron), compile profiles, validated custom flags, Empires launch options, live streaming
//! compile telemetry in `StudioHost`, and compact MCP `play` tool responses.

use std::cell::RefCell;
#[cfg(not(target_os = "windows"))]
use std::fs;
use std::rc::Rc;
#[cfg(not(target_os = "windows"))]
use std::sync::Arc;
#[cfg(not(target_os = "windows"))]
use std::time::{Duration, Instant};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
#[cfg(not(target_os = "windows"))]
use omni_app::gui::StudioHost;
use omni_app::gui::{
    EditorUiState, Lang, LogicalKey, ShortcutAction, UiAction, UiFrameMetrics,
    build_practice_room_commands, lookup_logical, render_studio_frame,
};
#[cfg(not(target_os = "windows"))]
use omni_mcp::{LocalSessionBackend, McpBackend};
use omni_mcp::{ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{
    DisplayModeOption, LightingQualityPreset, LightmapQualityPreset, NativeCompileProfile,
    PropIndirectMode, Session,
};
use serde_json::json;

struct HarnessState {
    ui_state: EditorUiState,
    session: Session,
    last_actions: Rc<RefCell<Vec<UiAction>>>,
    last_metrics: Rc<RefCell<UiFrameMetrics>>,
}

fn run_harness(state: HarnessState) -> (Harness<'static, HarnessState>, UiFrameMetrics) {
    let metrics_ref = Rc::clone(&state.last_metrics);
    let mut harness = Harness::new_ui_state(
        |ui, st: &mut HarnessState| {
            let (actions, metrics) = render_studio_frame(ui, &mut st.ui_state, &st.session);
            *st.last_actions.borrow_mut() = actions;
            *st.last_metrics.borrow_mut() = metrics;
        },
        state,
    );
    harness.run_steps(2);
    let metrics = *metrics_ref.borrow();
    (harness, metrics)
}

#[cfg(not(target_os = "windows"))]
fn build_practice_session(project_dir: &std::path::Path) -> Session {
    let mut session = Session::new_in(project_dir).expect("create temp session");
    session
        .apply(&build_practice_room_commands())
        .expect("build practice room");
    session.save().expect("save temp session");
    session
}

#[test]
fn compile_popover_opens_via_chevron_and_shift_f9_and_builds_validated_play_request() {
    // Verify `Shift+F9` maps cleanly to `ShortcutAction::ToggleCompilePopover`.
    assert_eq!(
        lookup_logical(LogicalKey::F9, false, true, false),
        Some(ShortcutAction::ToggleCompilePopover)
    );

    let mut session = Session::new_in_memory();
    session
        .apply(&build_practice_room_commands())
        .expect("build practice room");
    let state = HarnessState {
        ui_state: EditorUiState::default(),
        session,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, metrics) = run_harness(state);
    assert_eq!(metrics.fixed_rest_controls, 25);
    assert!(metrics.fixed_rest_controls <= 25);

    // Click Play-Chevron -> emits `ToggleCompilePopover`.
    assert!(harness.query_by_label("Compile & Launch Options").is_some());
    harness.get_by_label("Compile & Launch Options").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::ToggleCompilePopover)
    );

    // Open popover and interact with profiles, options, display mode, resolution & custom flags.
    harness.state_mut().ui_state.show_compile_popover = true;
    harness.run_steps(2);
    assert!(harness.query_by_label("Compile & Launch").is_some());
    assert!(harness.query_by_label("VBSP Only").is_some());
    assert!(harness.query_by_label("Fast").is_some());
    assert!(harness.query_by_label("Final LDR+HDR").is_some());
    assert!(harness.query_by_label("Cordon Only").is_some());

    harness.get_by_label("Final LDR+HDR").click();
    harness.run_steps(1);
    assert_eq!(
        harness.state().ui_state.compile_profile,
        NativeCompileProfile::FinalLdrHdr
    );

    harness.get_by_label("Borderless").click();
    harness.run_steps(1);
    assert_eq!(
        harness.state().ui_state.launch_options.display_mode,
        DisplayModeOption::Borderless
    );

    harness.get_by_label("1920×1080").click();
    harness.run_steps(1);
    assert_eq!(harness.state().ui_state.launch_options.width, Some(1920));
    assert_eq!(harness.state().ui_state.launch_options.height, Some(1080));

    // Verify `build_play_request` maps all UI fields faithfully.
    {
        let st = &mut harness.state_mut().ui_state;
        st.compile_custom_flags.vbsp = "-threads 4".to_owned();
        st.compile_custom_flags.vvis = "-threads 4".to_owned();
        st.compile_custom_flags.vrad = "-bounce 2".to_owned();
        st.launch_options.extra_args = "-novid -console".to_owned();
        st.launch_options.prefer_steam = false;
        st.compile_auto_pak = true;
    }
    let req = harness.state().ui_state.build_play_request(false);
    assert_eq!(req.profile, Some(NativeCompileProfile::FinalLdrHdr));
    assert!(!req.launch);
    assert!(req.auto_pak);
    assert_eq!(req.custom_flags.vbsp, "-threads 4");
    assert_eq!(req.custom_flags.vrad, "-bounce 2");
    assert_eq!(
        req.launch_options.display_mode,
        DisplayModeOption::Borderless
    );
    assert_eq!(req.launch_options.width, Some(1920));
    assert_eq!(req.launch_options.height, Some(1080));
    assert!(!req.launch_options.prefer_steam);
    assert_eq!(req.launch_options.extra_args, "-novid -console");

    // Forbidden shell metacharacter in flags must surface live validation error in UI.
    harness.state_mut().ui_state.compile_custom_flags.vbsp = "-threads 4; bad".to_owned();
    harness.run_steps(2);
    assert!(
        harness
            .state()
            .ui_state
            .compile_custom_flags
            .validate()
            .is_err()
    );
    assert!(
        harness
            .query_by_label_contains("disallowed character")
            .is_some()
    );

    // Unchecking `Launch Empires after compile` updates primary CTA and hides duplicate button.
    harness.state_mut().ui_state.compile_launch_after = false;
    harness.run_steps(1);
    assert!(harness.query_by_label("Compile (F9)").is_some());
    assert!(harness.query_by_label("Compile Only").is_none());
    harness.state_mut().ui_state.compile_launch_after = true;

    // Switch to German and verify clean localized popover labels (no English leftovers).
    harness.state_mut().ui_state.lang = Lang::De;
    harness.run_steps(2);
    assert!(harness.query_by_label("Kompilieren & Starten").is_some());
    assert!(harness.query_by_label("Nur VBSP").is_some());
    assert!(harness.query_by_label("Nur Cordon").is_some());
    assert!(harness.query_by_label("Randlos").is_some());
    assert!(harness.query_by_label("Nur kompilieren").is_some());
}

#[cfg(not(target_os = "windows"))]
struct CleanupGuard {
    dirs: Vec<std::path::PathBuf>,
    files: Vec<std::path::PathBuf>,
}

#[cfg(not(target_os = "windows"))]
impl Drop for CleanupGuard {
    fn drop(&mut self) {
        for f in &self.files {
            let _ = fs::remove_file(f);
        }
        for d in &self.dirs {
            let _ = fs::remove_dir_all(d);
        }
    }
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn studio_host_streaming_compile_populates_telemetry_and_popover_renders_metrics() {
    #[cfg(not(target_os = "windows"))]
    {
        let tmp_dir = std::env::temp_dir().join(format!("omni_p33_gui_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let project_dir = tmp_dir.join(format!("omni_p33_gui_test_{}.mapire", std::process::id()));
        let mut cleanup = CleanupGuard {
            dirs: vec![tmp_dir.clone()],
            files: Vec::new(),
        };

        let session = build_practice_session(&project_dir);
        let backend = Arc::new(LocalSessionBackend::new(session));
        let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);

        // Open popover via `Shift+F9` shortcut, then trigger `Play (F9)` with `launch_after = false`.
        host.handle_shortcut(ShortcutAction::ToggleCompilePopover);
        assert!(host.ui_state.show_compile_popover);
        host.ui_state.compile_profile = NativeCompileProfile::Fast;
        host.ui_state.compile_auto_pak = false;
        host.ui_state.compile_launch_after = false;

        host.handle_shortcut(ShortcutAction::Play);
        assert!(host.ui_state.compile_running);
        assert!(host.has_pending_background_work());

        let deadline = Instant::now() + Duration::from_secs(60);
        while host.has_pending_background_work() && Instant::now() < deadline {
            host.poll_external_updates();
            std::thread::sleep(Duration::from_millis(25));
        }
        host.poll_external_updates();

        if let Some(p) = host
            .ui_state
            .last_play_summary
            .as_ref()
            .and_then(|s| s.deployed_bsp_path.clone())
        {
            cleanup.files.push(p);
        }

        assert!(!host.ui_state.compile_running);
        let summary = host
            .ui_state
            .last_play_summary
            .as_ref()
            .expect("last_play_summary must be populated after compile");
        assert!(
            summary.success,
            "StudioHost Fast compile failed:\n{}",
            host.ui_state.compile_log.join("\n")
        );
        assert!(summary.telemetry.is_some());
        assert!(!host.ui_state.compile_log.is_empty());

        // Render the popover with populated telemetry to verify zero layout/clip panics.
        let mut snap = Session::new_in_memory();
        snap.apply(&build_practice_room_commands()).unwrap();
        let state = HarnessState {
            ui_state: host.ui_state.clone(),
            session: snap,
            last_actions: Rc::new(RefCell::new(Vec::new())),
            last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
        };
        let (harness, _) = run_harness(state);
        assert!(
            harness
                .query_by_label("BSP BUDGET, VVIS & EDICTS")
                .is_some()
        );
        drop(cleanup);
    }
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn mcp_play_tool_supports_paket_3_3_options_within_token_budgets() {
    // 1. Startup `tools/list` schema budget <= 4,800 chars (`<= 2,000` tokens).
    let defs_json = serde_json::to_string(&tool_definitions()).expect("serialize tool definitions");
    assert!(
        defs_json.len() <= 4_800,
        "tools/list budget exceeded: {} > 4800",
        defs_json.len()
    );
    assert!(defs_json.contains("\"profile\""));
    assert!(defs_json.contains("\"display_mode\""));
    assert!(defs_json.contains("\"auto_pak\""));

    // 2. Verify JSON parsing of extended `ToolRequest::Play` options.
    let parsed = parse_tool_call(
        "play",
        json!({
            "profile": "cordon_only",
            "launch": false,
            "auto_pak": false,
            "vbsp_flags": "-threads 4",
            "display_mode": "borderless",
            "width": 1920,
            "height": 1080,
            "prefer_steam": false
        })
        .as_object()
        .cloned(),
    )
    .expect("parse extended MCP play call");
    let ToolRequest::Play { request } = parsed else {
        panic!("expected ToolRequest::Play");
    };
    assert_eq!(request.profile, Some(NativeCompileProfile::CordonOnly));
    assert!(!request.launch);
    assert!(!request.auto_pak);
    assert_eq!(request.custom_flags.vbsp, "-threads 4");
    assert_eq!(
        request.launch_options.display_mode,
        DisplayModeOption::Borderless
    );
    assert_eq!(request.launch_options.width, Some(1920));
    assert_eq!(request.launch_options.height, Some(1080));

    // 3. Execute live MCP `play` (`vbsp_only` -> zero deploy pollution) & verify compact budget.
    #[cfg(not(target_os = "windows"))]
    {
        let tmp_dir = std::env::temp_dir().join(format!("omni_p33_mcp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let project_dir = tmp_dir.join(format!("omni_p33_mcp_test_{}.mapire", std::process::id()));
        let session = build_practice_session(&project_dir);
        let backend = LocalSessionBackend::new(session);

        let play_req = parse_tool_call(
            "play",
            json!({
                "profile": "vbsp_only",
                "launch": false,
                "auto_pak": false
            })
            .as_object()
            .cloned(),
        )
        .expect("parse vbsp_only call");
        let resp = backend.execute(play_req).expect("execute live MCP play");
        let _ = fs::remove_dir_all(&tmp_dir);

        let encoded = serde_json::to_string(&resp).expect("serialize play response");
        assert!(
            encoded.len() <= 1_680,
            "MCP play response exceeded 700-token (1,680-char) budget: len={} body={encoded}",
            encoded.len()
        );
        assert_eq!(resp.get("success"), Some(&json!(true)));
        assert!(resp.get("headline").is_some(), "missing headline: {resp}");
        assert!(
            resp.get("used_edicts").is_some(),
            "missing used_edicts: {resp}"
        );
        assert!(
            resp.get("free_edicts").is_some(),
            "missing free_edicts: {resp}"
        );
    }
}

#[test]
fn compile_popover_selectable_aaa_lighting_and_adaptive_lightmaps_sync_to_play_request_and_mcp() {
    let mut session = Session::new_in_memory();
    session
        .apply(&build_practice_room_commands())
        .expect("build practice room");
    let ui_state = EditorUiState {
        show_compile_popover: true,
        ..EditorUiState::default()
    };
    let state = HarnessState {
        ui_state,
        session,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, _) = run_harness(state);

    // Default Fast -> Draft lighting, KeepManual lightmaps; switching to Final LDR+HDR -> AAA Baked.
    harness.get_by_label("Final LDR+HDR").click();
    harness.run_steps(1);
    assert_eq!(
        harness
            .state()
            .ui_state
            .compile_lighting
            .resolve(NativeCompileProfile::FinalLdrHdr)
            .preset,
        LightingQualityPreset::AaaBaked
    );

    // Select Ultra lighting + AAA Budget lightmaps explicitly.
    harness.get_by_label("Ultra").click();
    harness.run_steps(1);
    harness.get_by_label("AAA Budget").click();
    harness.run_steps(1);
    let req = harness.state().ui_state.build_play_request(false);
    assert_eq!(
        req.lighting.preset,
        Some(LightingQualityPreset::UltraCinematic)
    );
    assert_eq!(
        req.lighting.lightmap_preset,
        LightmapQualityPreset::AaaBalanced
    );

    // Switch to German and verify localized lighting & lightmap controls render cleanly.
    harness.state_mut().ui_state.lang = Lang::De;
    harness.run_steps(2);
    assert!(harness.query_by_label("AAA-Licht").is_some());
    assert!(harness.query_by_label("AAA-Budget").is_some());
    assert!(harness.query_by_label("Scharf").is_some());

    // MCP `play` parses selectable lighting/lightmap options cleanly & stays <= 4,800 chars.
    let defs_json = serde_json::to_string(&tool_definitions()).unwrap();
    assert!(
        defs_json.len() <= 4_800,
        "tools/list exceeded 4,800 chars: {}",
        defs_json.len()
    );
    let parsed = parse_tool_call(
        "play",
        json!({
            "profile": "final_ldr_hdr",
            "lighting_preset": "aaa_baked",
            "lightmap_preset": "aaa_balanced",
            "ambient_occlusion": true,
            "soft_sun_deg": 2.5,
            "prop_ambient": true,
            "prop_indirect_mode": "modern",
            "launch": false
        })
        .as_object()
        .cloned(),
    )
    .expect("parse MCP play lighting options");
    let ToolRequest::Play { request } = parsed else {
        panic!("expected ToolRequest::Play");
    };
    assert_eq!(
        request.lighting.preset,
        Some(LightingQualityPreset::AaaBaked)
    );
    assert_eq!(
        request.lighting.lightmap_preset,
        LightmapQualityPreset::AaaBalanced
    );
    assert_eq!(request.lighting.ambient_occlusion, Some(true));
    assert_eq!(request.lighting.soft_sun_deg, Some(2.5));
    assert_eq!(request.lighting.prop_ambient, Some(true));
    assert_eq!(
        request.lighting.prop_indirect_mode,
        Some(PropIndirectMode::Modern)
    );
}
