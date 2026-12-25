//! Paket 8.1 Acceptance Suite (`omni-app`):
//! - DE/EN invariants (`fixed_rest_controls == 25 <= 25`, 100% AccessKit labels, 0 banned glyphs,
//!   fits `1280x720`) on closed chrome, Welt dock card, `ToolKind::Chalk` dock + markers,
//!   Agent Popover, and Ghost Preview top-center banner.
//! - Shortcut `M` / `Esc` drag-cancel + return to `Select`, `Ctrl+M` intact, all 3 keymap profiles
//!   conflict-free, and `Ctrl+K` Quick Search discovery.
//! - Human/agent 3D-Chalk roundtrip (`find(kind:"chalk")`, `overview`, `OverlayState`, `FocusChalk`,
//!   `ClearChalk`).
//! - Ghost Preview E2E (`apply(preview:true)` -> live map untouched -> `OverlayState.ghost_preview`
//!   -> discard -> auto-stage mode -> accept in 1 Undo -> `UiAction::Undo` exact hash -> conflict).
//! - Autonomous Agent Loop with real `ViewLookProvider` (skipping GPU render only on `NoGpuAdapter`
//!   / headless Wine environments).

use std::sync::{Arc, Mutex};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    DockTab, KeymapProfile, Lang, LogicalKey, ShortcutAction, StudioHost, ToolKind, UiAction,
    UiAction81, UiFrameMetrics, ViewLookProvider, lookup_logical_for_profile,
    validate_profile_table, validate_shortcut_table,
};
use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call};
use omni_session::{
    BlockSpec, ChalkAuthor, ChalkKind, Command, FindKind, FindMode, FindQuery, LookRequest,
    PositionSpec, Session, canonical_map_hash,
};
use serde_json::json;

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
static CATALOG_LOCK: Mutex<()> = Mutex::new(());
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(
    session: Session,
    lang: Lang,
) -> (Harness<'static, HostState>, Arc<LocalSessionBackend>) {
    let backend = Arc::new(LocalSessionBackend::new(session));
    let host = StudioHost::new(Arc::clone(&backend), lang);
    let harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_81",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        );
    (harness, backend)
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str) {
    assert_eq!(
        h.state().2.fixed_rest_controls,
        EXPECTED_REST_CONTROLS,
        "{ctx}: fixed_rest_controls drift"
    );
    assert!(h.state().2.fixed_rest_controls <= 25);
    for role in [
        egui::accesskit::Role::Button,
        egui::accesskit::Role::Label,
        egui::accesskit::Role::CheckBox,
        egui::accesskit::Role::Slider,
    ] {
        for node in h.query_all_by_role(role) {
            let lbl = node.accesskit_node().label().unwrap_or_default();
            if role != egui::accesskit::Role::Label {
                assert!(!lbl.is_empty(), "{ctx}: unlabeled {role:?}");
            }
            for &ch in BANNED_GLYPHS {
                assert!(!lbl.contains(ch), "{ctx}: banned '{ch}' in `{lbl}`");
            }
        }
    }
}

fn assert_button_in_viewport(h: &Harness<'_, HostState>, label: &str, ctx: &str) {
    let nodes: Vec<_> = h.query_all_by_label(label).collect();
    assert!(!nodes.is_empty(), "{ctx}: `{label}` missing");
    for node in nodes {
        let r = node.rect();
        assert!(
            r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
            "{ctx}: `{label}` clipped outside 1280x720: {r:?}"
        );
    }
}

fn mk_block(name: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::Absolute(min),
            max: PositionSpec::Absolute(max),
            material: Some(mat.to_owned()),
        },
    }
}

fn map_hash(backend: &LocalSessionBackend) -> String {
    let arc = backend.session();
    let g = arc.lock().unwrap();
    canonical_map_hash(g.map()).to_string()
}

#[test]
fn paket_81_de_en_invariants_shortcuts_and_quick_search() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    validate_shortcut_table().expect("omni shortcut table valid");
    for &profile in KeymapProfile::ALL {
        validate_profile_table(profile).expect("profile shortcut table valid");
        assert_eq!(
            lookup_logical_for_profile(profile, LogicalKey::Char('m'), false, false, false),
            Some(ShortcutAction::ToolChalk)
        );
    }
    assert_eq!(
        lookup_logical_for_profile(
            KeymapProfile::Omni,
            LogicalKey::Char('m'),
            true,
            false,
            false
        ),
        Some(ShortcutAction::ConvexMerge)
    );
    assert_eq!(
        lookup_logical_for_profile(
            KeymapProfile::Hammer,
            LogicalKey::Char('m'),
            true,
            false,
            false
        ),
        Some(ShortcutAction::OpenPasteSpecial)
    );

    for lang in [Lang::De, Lang::En] {
        let mut sess = Session::new_in_memory();
        sess.apply(&[mk_block(
            "floor",
            [-256.0, -256.0, -16.0],
            [256.0, 256.0, 0.0],
            "CONCRETE/CONCRETEFLOOR001A",
        )])
        .unwrap();
        sess.add_chalk_marker(
            ChalkAuthor::Human,
            ChalkKind::Pin,
            [64.0, 32.0, 0.0],
            None,
            "Wandlücke".to_owned(),
            None,
        )
        .unwrap();
        sess.add_chalk_marker(
            ChalkAuthor::Agent,
            ChalkKind::Arrow,
            [0.0, 0.0, 16.0],
            Some([128.0, 0.0, 16.0]),
            "Zugang".to_owned(),
            None,
        )
        .unwrap();

        let (mut h, backend) = make_harness(sess, lang);
        h.run();
        assert_invariants(&h, "rest");

        // Welt dock card visible & conflict-free
        h.state_mut().0.ui_state.dock_tab = DockTab::World;
        h.state_mut().0.ui_state.settings.show_advanced = true;
        h.run();
        let card_lbl = if lang == Lang::De {
            "3D-Kreide (M) & Agent-Vorschau"
        } else {
            "3D Chalk (M) & Agent Preview"
        };
        assert!(
            h.query_by_label(card_lbl).is_some(),
            "{lang:?}: Welt card missing"
        );
        assert_invariants(&h, "welt_card");

        // `M` activates Chalk tool, `Esc` cancels drag first, second `Esc` returns to Select
        h.state_mut().0.handle_shortcut(ShortcutAction::ToolChalk);
        assert_eq!(h.state().0.ui_state.tool, ToolKind::Chalk);
        h.run();
        assert_invariants(&h, "chalk_dock_with_markers");
        let clear_lbl = if lang == Lang::De {
            "Alle löschen"
        } else {
            "Clear all"
        };
        assert_button_in_viewport(&h, clear_lbl, "chalk_dock");

        h.state_mut().0.ui_state.chalk_81.drag_start = Some([0.0, 0.0, 0.0]);
        h.state_mut().0.ui_state.chalk_81.drag_current = Some([64.0, 64.0, 0.0]);
        h.state_mut().0.backend().gesture_gate().begin_gesture();
        h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
        assert_eq!(h.state().0.ui_state.tool, ToolKind::Chalk);
        assert!(!h.state().0.backend().gesture_gate().is_active());
        h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
        assert_eq!(h.state().0.ui_state.tool, ToolKind::Select);

        // Stage a ghost preview so Agent Popover & top-center Banner both render
        backend
            .execute(ToolRequest::ApplyPreview {
                commands: json!([{
                    "cmd": "block",
                    "name": "ghost_box",
                    "min": [64, 64, 0],
                    "max": [128, 128, 64]
                }]),
            })
            .unwrap();
        let accept_lbl = if lang == Lang::De {
            "Übernehmen"
        } else {
            "Accept"
        };
        let discard_lbl = if lang == Lang::De {
            "Verwerfen"
        } else {
            "Discard"
        };
        // Floating ghost banner visible when Agent Popover is closed
        h.state_mut().0.ui_state.show_agent_popover = false;
        h.run();
        assert!(h.state().0.ui_state.agent_has_ghost_preview);
        assert_invariants(&h, "ghost_banner");
        assert_eq!(h.query_all_by_label(accept_lbl).count(), 1);
        assert_eq!(h.query_all_by_label(discard_lbl).count(), 1);
        assert_button_in_viewport(&h, accept_lbl, "ghost_banner");
        assert_button_in_viewport(&h, discard_lbl, "ghost_banner");

        // Opening Agent Popover hides the redundant floating banner to avoid overlap
        h.state_mut().0.ui_state.show_agent_popover = true;
        h.run();
        assert_invariants(&h, "agent_popover");
        assert_eq!(h.query_all_by_label(accept_lbl).count(), 1);
        assert_eq!(h.query_all_by_label(discard_lbl).count(), 1);
        assert_button_in_viewport(&h, accept_lbl, "agent_popover");
        assert_button_in_viewport(&h, discard_lbl, "agent_popover");

        // `Ctrl+K` Quick Search exposes Chalk + Ghost Preview commands
        let queries = if lang == Lang::De {
            ["3d-kreide", "geistervorschau", "übernehmen", "verwerfen"]
        } else {
            ["3d chalk", "ghost preview", "accept agent", "discard agent"]
        };
        let arc = backend.session();
        let sess_guard = arc.lock().unwrap();
        for q in queries {
            h.state_mut().0.ui_state.search_query = q.to_owned();
            let hits = h.state().0.ui_state.filter_quick_search(&sess_guard, 20);
            assert!(
                hits.iter().any(|hit| hit
                    .target_id
                    .as_deref()
                    .is_some_and(|id| id.starts_with("__omni_81:"))),
                "{lang:?}: Ctrl+K missing __omni_81 hit for `{q}`"
            );
        }
    }
}

#[test]
fn paket_81_chalk_human_agent_roundtrip_and_focus() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut host = StudioHost::new(
        Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
        Lang::En,
    );
    let backend = host.backend();

    // Human chalk marker added directly on session
    let human_id = {
        let arc = backend.session();
        let mut sess = arc.lock().unwrap();
        sess.add_chalk_marker(
            ChalkAuthor::Human,
            ChalkKind::Pin,
            [160.0, 64.0, 32.0],
            None,
            "human gap note".to_owned(),
            None,
        )
        .unwrap()
        .id
    };

    // MCP overview & find(kind:"chalk") both see human chalk
    let ov = backend.execute(ToolRequest::Overview).unwrap();
    assert_eq!(ov["chalk_count"].as_u64(), Some(1));
    let found = backend
        .execute(ToolRequest::Find {
            query: FindQuery {
                kind: Some(FindKind::Chalk),
                ..FindQuery::default()
            },
        })
        .unwrap();
    assert_eq!(found["total"].as_u64(), Some(1));
    assert_eq!(found["items"][0]["label"].as_str(), Some("human gap note"));

    // MCP apply([{"cmd":"chalk",...}]) adds an agent marker without altering Undo/map hash
    let hash_before = {
        let arc = backend.session();
        canonical_map_hash(arc.lock().unwrap().map())
    };
    backend
        .execute(ToolRequest::Apply {
            commands: json!([{
                "cmd": "chalk",
                "op": "add",
                "author": "agent",
                "kind": "box",
                "pos": [0, 0, 0],
                "end_pos": [64, 64, 64],
                "label": "agent review box"
            }]),
        })
        .unwrap();
    let hash_after = {
        let arc = backend.session();
        canonical_map_hash(arc.lock().unwrap().map())
    };
    assert_eq!(hash_before, hash_after);

    // UI overlay includes both persisted markers plus live drag preview
    host.ui_state.tool = ToolKind::Chalk;
    host.ui_state.chalk_81.kind = ChalkKind::Arrow;
    host.ui_state.chalk_81.drag_start = Some([10.0, 20.0, 0.0]);
    host.ui_state.chalk_81.drag_current = Some([90.0, 20.0, 0.0]);
    let overlays = {
        let arc = backend.session();
        let sess = arc.lock().unwrap();
        host.build_overlay_state(&sess)
    };
    assert_eq!(overlays.chalk_overlays.len(), 3);
    assert!(
        overlays
            .chalk_overlays
            .iter()
            .any(|m| !m.is_agent && m.id == human_id)
    );
    assert!(overlays.chalk_overlays.iter().any(|m| m.is_agent));
    assert!(
        overlays
            .chalk_overlays
            .iter()
            .any(|m| m.id == "__drag_preview")
    );

    // FocusChalk aims perspective camera at marker
    let prev_pos = host.cameras.perspective.position;
    host.execute_ui_action(UiAction::Action81(UiAction81::FocusChalk(human_id)));
    assert_ne!(host.cameras.perspective.position, prev_pos);
    let forward = host.cameras.perspective.basis().0;
    let to_marker = (DVec3::new(160.0, 64.0, 32.0) - host.cameras.perspective.position).normalize();
    assert!(forward.dot(to_marker) > 0.99);

    // ClearChalk empties all markers
    host.execute_ui_action(UiAction::Action81(UiAction81::ClearChalk));
    let remaining = {
        let arc = backend.session();
        arc.lock().unwrap().chalk_markers().len()
    };
    assert_eq!(remaining, 0);
}

#[test]
fn paket_81_ghost_preview_discard_autostage_accept_undo_and_conflict() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut sess = Session::new_in_memory();
    let base_block_id = sess
        .apply(&[mk_block(
            "base_pillar",
            [-32.0, -32.0, 0.0],
            [32.0, 32.0, 96.0],
            "CONCRETE/CONCRETEWALL001A",
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    let orig_hash = canonical_map_hash(sess.map()).to_string();

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);

    // 1. Explicit preview:true stages ghost without mutating live map
    let req = parse_tool_call(
        "apply",
        json!({
            "preview": true,
            "commands": [
                { "cmd": "block", "name": "new_wall", "min": [128, -32, 0], "max": [144, 32, 96] },
                { "cmd": "delete", "target": base_block_id }
            ]
        })
        .as_object()
        .cloned(),
    )
    .unwrap();
    let staged = backend.execute(req).unwrap();
    assert_eq!(staged["staged_preview"].as_bool(), Some(true));
    assert!(host.poll_external_updates());
    assert!(host.ui_state.agent_has_ghost_preview);
    assert_eq!(map_hash(&backend), orig_hash);
    {
        let arc = backend.session();
        let sess_g = arc.lock().unwrap();
        let ghost = host
            .build_overlay_state(&sess_g)
            .ghost_preview
            .expect("ghost");
        assert_eq!(ghost.added_blocks.len(), 1);
        assert_eq!(ghost.deleted_aabbs.len(), 1);
    }

    // 2. Discard clears ghost leaving live map untouched
    host.execute_ui_action(UiAction::Action81(UiAction81::DiscardGhostPreview));
    assert!(!host.ui_state.agent_has_ghost_preview);
    assert_eq!(map_hash(&backend), orig_hash);
    assert!(
        host.build_overlay_state(&backend.session().lock().unwrap())
            .ghost_preview
            .is_none()
    );

    // 3. ToggleGhostPreviewMode auto-stages normal `apply` -> Accept commits in 1 Undo -> Undo reverts
    host.execute_ui_action(UiAction::Action81(UiAction81::ToggleGhostPreviewMode));
    assert!(host.ui_state.agent_preview_mode);
    let auto_cmd =
        json!([{ "cmd": "block", "name": "staged_auto", "min": [64, 0, 0], "max": [96, 64, 64] }]);
    let staged2 = backend
        .execute(ToolRequest::Apply { commands: auto_cmd })
        .unwrap();
    assert_eq!(staged2["staged_preview"].as_bool(), Some(true));
    assert!(host.poll_external_updates());
    assert!(host.ui_state.agent_has_ghost_preview);

    host.execute_ui_action(UiAction::Action81(UiAction81::AcceptGhostPreview));
    assert!(!host.ui_state.agent_has_ghost_preview);
    assert_ne!(map_hash(&backend), orig_hash);
    host.execute_ui_action(UiAction::Undo);
    assert_eq!(map_hash(&backend), orig_hash);

    // 4. Stale preview conflict surfaced visibly in compile_log without mutating map
    let stale_cmd =
        json!([{ "cmd": "block", "name": "stale_block", "min": [0, 96, 0], "max": [32, 128, 32] }]);
    backend
        .execute(ToolRequest::ApplyPreview {
            commands: stale_cmd,
        })
        .unwrap();
    let concurrent = mk_block(
        "concurrent",
        [-96.0, 0.0, 0.0],
        [-64.0, 32.0, 32.0],
        "BRICK/BRICKWALL001A",
    );
    backend
        .session()
        .lock()
        .unwrap()
        .apply(&[concurrent])
        .unwrap();
    let pre_conflict_hash = map_hash(&backend);
    host.execute_ui_action(UiAction::Action81(UiAction81::AcceptGhostPreview));
    assert!(
        host.ui_state
            .compile_log
            .iter()
            .any(|l| l.to_ascii_lowercase().contains("conflict"))
    );
    assert_eq!(pre_conflict_hash, map_hash(&backend));
}

fn raycast_x(backend: &LocalSessionBackend, y: f64, z: f64) -> serde_json::Value {
    let q = FindQuery {
        mode: FindMode::Raycast,
        from: Some([0.0, y, z]),
        dir: Some([1.0, 0.0, 0.0]),
        max_dist: Some(512.0),
        ..FindQuery::default()
    };
    backend.execute(ToolRequest::Find { query: q }).unwrap()
}

fn build_gapped_room() -> Session {
    let mut sess = Session::new_in_memory();
    let (f, w) = ("CONCRETE/CONCRETEFLOOR001A", "BRICK/BRICKWALL001A");
    // Deliberate east-wall gap (`x = 128..144`, `y = -64..64`, `z = 0..128` left open)
    let cmds = vec![
        mk_block("floor", [-144.0, -144.0, -16.0], [144.0, 144.0, 0.0], f),
        mk_block("ceil", [-144.0, -144.0, 128.0], [144.0, 144.0, 144.0], f),
        mk_block("west", [-144.0, -144.0, 0.0], [-128.0, 144.0, 128.0], w),
        mk_block("north", [-128.0, 128.0, 0.0], [144.0, 144.0, 128.0], w),
        mk_block("south", [-128.0, -144.0, 0.0], [144.0, -128.0, 128.0], w),
        mk_block("east_n", [128.0, 64.0, 0.0], [144.0, 128.0, 128.0], w),
        mk_block("east_s", [128.0, -128.0, 0.0], [144.0, -64.0, 128.0], w),
    ];
    sess.apply(&cmds).unwrap();
    let p = [128.0, 0.0, 64.0];
    let lbl = "seal gap".to_owned();
    sess.add_chalk_marker(ChalkAuthor::Human, ChalkKind::Pin, p, None, lbl, None)
        .unwrap();
    sess
}

#[test]
fn paket_81_autonomous_agent_loop_with_contact_sheet_and_raycast() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let backend = Arc::new(LocalSessionBackend::new(build_gapped_room()));
    backend.set_look_provider(Arc::new(ViewLookProvider::new()));

    // 1. Agent reads chalk marker & raycast confirms the open east-wall gap (`hit == false`)
    let q = FindQuery {
        kind: Some(FindKind::Chalk),
        ..FindQuery::default()
    };
    let pin = &backend.execute(ToolRequest::Find { query: q }).unwrap()["items"][0];
    let ty = pin["origin"][1].as_f64().unwrap();
    let tz = pin["origin"][2].as_f64().unwrap();
    assert_eq!(raycast_x(&backend, ty, tz)["hit"].as_bool(), Some(false));

    // 2. Contact sheet via real `ViewLookProvider` (skip only on Wine / NoGpuAdapter)
    let out_png = std::env::temp_dir().join(format!("omni_81_cs_{}.png", std::process::id()));
    let request = LookRequest {
        view: "contact_sheet".into(),
        from: Some([-64.0, -48.0, 64.0]),
        at: None,
        width: 1280,
        height: 720,
        out_path: Some(out_png.to_string_lossy().into_owned()),
        show_chalk: true,
    };
    match backend.execute(ToolRequest::Look { request }) {
        Ok(val) => {
            let bytes = std::fs::read(&out_png).expect("contact sheet PNG written");
            let _ = std::fs::remove_file(&out_png);
            assert!(bytes.len() > 25_000, "PNG too small: {}", bytes.len());
            assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
            let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
            let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
            assert_eq!((w, h), (1280, 720));
            assert_eq!(
                (val["width"].as_u64(), val["height"].as_u64()),
                (Some(1280), Some(720))
            );
        }
        Err(err) => {
            let m = err.to_string();
            let skip = m.contains("NoGpuAdapter")
                || m.contains("no suitable graphics adapter")
                || m.contains("Failed to find an appropriate adapter");
            assert!(skip, "unexpected look(contact_sheet) error: {m}");
        }
    }

    // 3. Agent seals gap via apply -> raycast now hits sealing wall
    let seal = json!([{"cmd":"block","name":"seal","min":[128,-64,0],"max":[144,64,128]}]);
    backend
        .execute(ToolRequest::Apply { commands: seal })
        .unwrap();
    let hit = raycast_x(&backend, ty, tz);
    assert_eq!(hit["hit"].as_bool(), Some(true));
    assert_eq!(hit["result"]["kind"].as_str(), Some("block"));
}
