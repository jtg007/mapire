//! Paket 8.1 audit regression tests (`#494` / `#501`):
//! - Document switch (`reset_session_ui_state`) discards stale `ghost_preview` and clears caches.
//! - Top-center `ghost_banner_81` clears the top-left viewport pill (`3D View`) at `1280x720` and
//!   shifts below Playtest HUD when active.
//!
//! Ortho Chalk padding & brush-entity AABB dedup live as unit tests in `tools_chalk_81` & `host_actions_81`.

use std::sync::{Arc, Mutex};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::{Lang, StudioHost, UiAction, UiFrameMetrics};
use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest};
use omni_session::Session;
use serde_json::json;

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
                        "vp_81_edges",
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

#[test]
fn document_switch_discards_stale_ghost_preview() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);

    backend
        .execute(ToolRequest::ApplyPreview {
            commands: json!([{
                "cmd": "block",
                "name": "doc_a_ghost",
                "min": [0, 0, 0],
                "max": [64, 64, 64]
            }]),
        })
        .unwrap();
    assert!(host.poll_external_updates());
    assert!(host.ui_state.agent_has_ghost_preview);
    {
        let arc = backend.session();
        let sess = arc.lock().unwrap();
        assert!(host.build_overlay_state(&sess).ghost_preview.is_some());
    }

    // Switching to a new empty map must discard Doc A's ghost preview & clear all cached state.
    host.execute_ui_action(UiAction::NewEmptyMap);
    assert!(backend.ghost_preview().is_none());
    assert!(!host.ui_state.agent_has_ghost_preview);
    assert!(host.ui_state.agent_ghost_summary.is_none());
    // One poll syncs `activity_seq` from the discard without resurrecting Doc A's preview.
    let _ = host.poll_external_updates();
    assert!(!host.ui_state.agent_has_ghost_preview);
    assert!(host.ui_state.agent_ghost_summary.is_none());
    assert!(!host.poll_external_updates());
    let arc = backend.session();
    let sess = arc.lock().unwrap();
    assert!(host.build_overlay_state(&sess).ghost_preview.is_none());
}

#[test]
fn ghost_banner_does_not_overlap_top_viewport_pill_and_shifts_for_playtest() {
    let _g = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for lang in [Lang::De, Lang::En] {
        let (mut h, backend) = make_harness(Session::new_in_memory(), lang);
        backend
            .execute(ToolRequest::ApplyPreview {
                commands: json!([{
                    "cmd": "block",
                    "name": "ghost_banner_check",
                    "min": [0, 0, 0],
                    "max": [64, 64, 64]
                }]),
            })
            .unwrap();
        h.run();

        let accept_lbl = if lang == Lang::De {
            "Übernehmen"
        } else {
            "Accept"
        };
        let views_lbl = if lang == Lang::De {
            "3D-Ansicht"
        } else {
            "3D View"
        };
        let banner_btn = h.get_by_label(accept_lbl).rect();
        let pill_btn = h.get_by_label(views_lbl).rect();
        assert!(
            banner_btn.min.y > pill_btn.max.y + 4.0,
            "{lang:?}: ghost banner ({banner_btn:?}) overlaps viewport pill ({pill_btn:?})"
        );
        assert!(
            !banner_btn.intersects(pill_btn),
            "{lang:?}: ghost banner intersects 3D View pill"
        );
        assert!(
            banner_btn.min.y >= 48.0,
            "{lang:?}: banner too high: {banner_btn:?}"
        );

        let normal_y = banner_btn.min.y;
        h.state_mut()
            .0
            .ui_state
            .studio_42b
            .playtest_72
            .summary
            .active = true;
        h.run();
        let playtest_y = h.get_by_label(accept_lbl).rect().min.y;
        assert!(
            playtest_y >= normal_y + 38.0,
            "{lang:?}: banner should shift below Playtest HUD (normal={normal_y}, playtest={playtest_y})"
        );
    }
}
