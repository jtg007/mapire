//! Paket 5.1a Wave 4 Acceptance Suite (`omni-app`):
//! - Promoted `T` (`ToolKind::Terrain` / `Gelände`) shortcut across Omni/Hammer/Blender profiles.
//! - Crisp 2x3 sculpted Studio Tool Grid (`fixed_rest_controls == 24 <= 25`, 1 slot left for `Z`).
//! - Contextual `dock_terrain` panel (6 brushes, sliders, toggles, Create/Subdivide/Stitch).
//! - `CreateDisplacement` Power-3 conversion + `TOOLS/TOOLSNODRAW` sides + 1-step Undo.
//! - Live mouse drag (`Raise` + `Ramp`) with `GestureGate`, zero `Session` mutation during drag,
//!   live `OverlayState.disp_overrides` & `sculpt_brush_preview`, cross-tile seam stitching,
//!   `prop_static` auto-regrounding, 1-step Undo, and clean `Escape` cancel.

use std::collections::BTreeMap;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    KeymapProfile, Lang, LogicalKey, PaneKind, ShortcutAction, StudioHost, ToolKind, UiAction,
    UiAction51a, UiFrameMetrics, lookup_logical_for_profile, shortcuts, validate_profile_table,
    validate_shortcut_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, PositionSpec, SculptBrushKind, Session, sample_displacement_height_at,
};
use omni_view::{Camera, ViewKind, project_world_to_norm};

const EXPECTED_REST_CONTROLS: usize = 25;
const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_51a",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn make_box_cmd(name: &str, min: [f64; 3], max: [f64; 3]) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(min),
            size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
            material: Some("NATURE/GRASSFLOOR001A".to_owned()),
        },
    }
}

fn assert_no_banned_glyphs(h: &Harness<'_, HostState>, context: &str) {
    for node in h.query_all_by_role(egui::accesskit::Role::Button) {
        if let Some(lbl) = node.accesskit_node().label() {
            for &ch in BANNED_GLYPHS {
                assert!(
                    !lbl.contains(ch),
                    "{context}: banned glyph '{ch}' in button label `{lbl}`"
                );
            }
        }
    }
    for node in h.query_all_by_role(egui::accesskit::Role::Label) {
        if let Some(lbl) = node.accesskit_node().label() {
            for &ch in BANNED_GLYPHS {
                assert!(
                    !lbl.contains(ch),
                    "{context}: banned glyph '{ch}' in label `{lbl}`"
                );
            }
        }
    }
}

fn seam_max_delta(sess: &Session, id_a: &str, id_b: &str) -> f64 {
    let ba = sess.map().blocks.iter().find(|b| b.id == id_a).unwrap();
    let bb = sess.map().blocks.iter().find(|b| b.id == id_b).unwrap();
    let ga = ba
        .faces
        .iter()
        .find_map(|f| f.displacement.as_deref())
        .unwrap();
    let gb = bb
        .faces
        .iter()
        .find_map(|f| f.displacement.as_deref())
        .unwrap();
    let ra = ba.reconstruct().unwrap();
    let rb = bb.reconstruct().unwrap();
    let fa = ra
        .faces
        .iter()
        .find(|f| ba.faces[f.face_index].displacement.is_some())
        .unwrap();
    let fb = rb
        .faces
        .iter()
        .find(|f| bb.faces[f.face_index].displacement.is_some())
        .unwrap();
    let (pa, _) = ga
        .eval_world_positions(&fa.vertices, fa.normal_out)
        .unwrap();
    let (pb, _) = gb
        .eval_world_positions(&fb.vertices, fb.normal_out)
        .unwrap();
    let mut max_d = 0.0_f64;
    for a in pa.iter().filter(|p| (p.x - 512.0).abs() < 1e-2) {
        let best = pb
            .iter()
            .filter(|p| (p.x - 512.0).abs() < 1e-2 && (p.y - a.y).abs() < 1e-2)
            .map(|b| (a.z - b.z).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(best.is_finite(), "missing seam partner for {a:?}");
        max_d = max_d.max(best);
    }
    max_d
}

struct DispHarness {
    harness: Harness<'static, HostState>,
    tile_a: String,
    tile_b: String,
    prop_id: String,
    to_screen: Box<dyn Fn(DVec3) -> egui::Pos2>,
}

fn setup_topxy_disp_harness() -> DispHarness {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            make_box_cmd("tile_a", [0.0, 0.0, -16.0], [512.0, 512.0, 0.0]),
            make_box_cmd("tile_b", [512.0, 0.0, -16.0], [1024.0, 512.0, 0.0]),
        ])
        .unwrap();
    let (tile_a, tile_b) = (sum.created_ids[0].clone(), sum.created_ids[1].clone());
    sess.apply(&[Command::CreateDisplacement {
        targets: vec![tile_a.clone(), tile_b.clone()],
        face_indices: Vec::new(),
        power: 3,
    }])
    .unwrap();
    let mut props = BTreeMap::new();
    props.insert(
        "model".to_owned(),
        "models/common/props_general/concretebarrier.mdl".to_owned(),
    );
    let prop_sum = sess
        .apply(&[Command::Object {
            name: Some("seam_prop".to_owned()),
            classname: "prop_static".to_owned(),
            origin: Some(PositionSpec::Absolute([512.0, 256.0, 0.0])),
            properties: props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap();
    let prop_id = prop_sum.created_ids[0].clone();

    let mut h = make_harness(sess, Lang::En);
    let mut cam = Camera::default_for(ViewKind::TopXY);
    cam.position = DVec3::new(512.0, 256.0, 1400.0);
    cam.ortho_half_height = 512.0;
    *h.state_mut().0.cameras.get_mut(ViewKind::TopXY) = cam;
    h.state_mut().0.ui_state.active_pane = PaneKind::TopXY;
    h.state_mut().0.handle_shortcut(ShortcutAction::ToolTerrain);
    h.run_steps(2);

    let (vp_w, vp_h) = h.state().0.viewport_desired_px();
    let pane = egui::Rect::from_min_max(
        egui::pos2(260.0, 720.0 - 24.0 - vp_h as f32),
        egui::pos2(260.0 + vp_w as f32, 720.0 - 24.0),
    );
    let aspect = pane.width() as f64 / pane.height() as f64;
    let to_screen = Box::new(move |w: DVec3| {
        let n = project_world_to_norm(&cam, w, aspect).expect("project world point");
        egui::pos2(
            pane.left() + n[0] as f32 * pane.width(),
            pane.top() + n[1] as f32 * pane.height(),
        )
    });
    DispHarness {
        harness: h,
        tile_a,
        tile_b,
        prop_id,
        to_screen,
    }
}

#[test]
fn shortcut_t_tool_grid_accesskit_and_glyph_safety_de_en() {
    validate_shortcut_table().expect("shortcut table must stay duplicate-free");
    assert!(!shortcuts::RESERVED_KEYS.contains(&LogicalKey::Char('T')));
    assert!(!shortcuts::RESERVED_KEYS.contains(&LogicalKey::Char('Z')));
    assert!(!shortcuts::RESERVED_KEYS.contains(&LogicalKey::F5));
    assert_eq!(
        shortcuts::lookup_logical(LogicalKey::F5, false, false, false),
        Some(ShortcutAction::PlaytestInfantry)
    );

    for &profile in KeymapProfile::ALL {
        validate_profile_table(profile).expect("profile table must stay duplicate-free");
        assert_eq!(
            lookup_logical_for_profile(profile, LogicalKey::Char('t'), false, false, false),
            Some(ShortcutAction::ToolTerrain),
            "profile {profile:?} must bind unmodified T to ToolTerrain"
        );
    }

    for (lang, tile_lbl, brushes, create_lbl, subdiv_lbl, stitch_lbl) in [
        (
            Lang::En,
            "Terrain",
            ["Raise", "Lower", "Smooth", "Flatten", "Cliff", "Ramp"],
            "Selection -> Displacement",
            "Subdivide (Smooth)",
            "Stitch Seams",
        ),
        (
            Lang::De,
            "Gelände",
            ["Heben", "Senken", "Glätten", "Abflachen", "Klippe", "Rampe"],
            "Auswahl -> Displacement",
            "Subdivide (Glätten)",
            "Nähte stitchen",
        ),
    ] {
        let mut sess = Session::new_in_memory();
        let created = sess
            .apply(&[make_box_cmd(
                "plain_block",
                [0.0, 0.0, -16.0],
                [256.0, 256.0, 0.0],
            )])
            .unwrap();
        let mut h = make_harness(sess, lang);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);
        assert_eq!(h.state().2.inspector_essential_controls, 0);
        assert!(h.query_by_label(tile_lbl).is_some());
        assert_no_banned_glyphs(&h, "resting chrome");

        // Switch via `T` shortcut and confirm dock_terrain controls & labels.
        h.state_mut().0.handle_shortcut(ShortcutAction::ToolTerrain);
        assert_eq!(h.state().0.ui_state.tool, ToolKind::Terrain);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        for b in brushes {
            assert!(
                h.query_by_label(b).is_some(),
                "missing brush tile `{b}` in {lang:?}"
            );
        }
        assert!(h.query_by_label(create_lbl).is_some());
        assert!(h.query_by_label(subdiv_lbl).is_some());
        assert!(h.query_by_label(stitch_lbl).is_some());
        assert_no_banned_glyphs(&h, "dock_terrain");

        // Quick search surfaces Terrain tool hit.
        h.state_mut().0.ui_state.search_query = if lang == Lang::De {
            "gelände".to_owned()
        } else {
            "terrain".to_owned()
        };
        let hits = {
            let arc = h.state().0.backend().session();
            let s = arc.lock().unwrap();
            h.state().0.ui_state.filter_quick_search(&s, 12)
        };
        assert!(hits.iter().any(|hit| hit.tool == Some(ToolKind::Terrain)));

        // Selecting a block keeps right inspector compact (<= 5 essential controls).
        h.state_mut()
            .0
            .execute_ui_action(UiAction::SelectIds(created.created_ids.clone()));
        h.run_steps(2);
        assert!((1..=5).contains(&h.state().2.inspector_essential_controls));
    }
}

#[test]
fn create_displacement_sets_power3_nodraw_sides_and_one_step_undo() {
    let mut sess = Session::new_in_memory();
    let created = sess
        .apply(&[make_box_cmd(
            "terrain_base",
            [0.0, 0.0, -32.0],
            [512.0, 512.0, 0.0],
        )])
        .unwrap();
    let block_id = created.created_ids[0].clone();
    sess.set_selection(vec![block_id.clone()]);

    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
    host.execute_ui_action(UiAction::Action51a(UiAction51a::CreateDisplacement {
        power: 3,
    }));

    let arc = host.backend().session();
    {
        let s = arc.lock().unwrap();
        let blk = s.map().blocks.iter().find(|b| b.id == block_id).unwrap();
        let disp_faces: Vec<_> = blk
            .faces
            .iter()
            .filter(|f| f.displacement.is_some())
            .collect();
        assert_eq!(disp_faces.len(), 1);
        assert_eq!(disp_faces[0].displacement.as_ref().unwrap().power, 3);
        for f in blk.faces.iter().filter(|f| f.displacement.is_none()) {
            assert_eq!(f.material.to_ascii_uppercase(), "TOOLS/TOOLSNODRAW");
        }
    }

    host.execute_ui_action(UiAction::Undo);
    let s = arc.lock().unwrap();
    let blk = s.map().blocks.iter().find(|b| b.id == block_id).unwrap();
    assert!(blk.faces.iter().all(|f| f.displacement.is_none()));
}

#[test]
fn live_terrain_drag_raise_and_ramp_preview_stitch_reground_undo_and_esc_cancel() {
    let DispHarness {
        harness: mut h,
        tile_a,
        tile_b,
        prop_id,
        to_screen,
    } = setup_topxy_disp_harness();
    let gate = h.state().0.backend().gesture_gate();
    let arc = h.state().0.backend().session();
    let p0 = to_screen(DVec3::new(512.0, 256.0, 0.0));
    let p1 = to_screen(DVec3::new(544.0, 256.0, 0.0));

    // Hover shows concentric brush cursor without creating overrides.
    h.hover_at(p0);
    h.run_steps(1);
    {
        let s = arc.lock().unwrap();
        let ov = h.state_mut().0.build_overlay_state(&s);
        assert!(ov.sculpt_brush_preview.is_some());
        assert!(ov.disp_overrides.is_empty());
    }

    // 1. Live Raise drag holds GestureGate with ZERO Session mutation until drop.
    let rev_before = arc.lock().unwrap().revision();
    h.drag_at(p0);
    h.run_steps(1);
    h.hover_at(p1);
    h.run_steps(1);
    assert!(gate.is_active());
    assert_eq!(
        h.state().0.ui_state.terrain_sculpt.live_drag_brush,
        Some(SculptBrushKind::Raise)
    );
    {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev_before);
        let ov = h.state_mut().0.build_overlay_state(&s);
        assert!(!ov.disp_overrides.is_empty());
        assert!(ov.sculpt_brush_preview.is_some());
    }

    h.drop_at(p1);
    h.run_steps(2);
    assert!(!gate.is_active());
    {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev_before + 1);
        let raised_z = sample_displacement_height_at(&s.map().blocks, 512.0, 256.0, None).unwrap();
        assert!(
            raised_z > 5.0,
            "expected raised terrain Z > 5 HU, got {raised_z}"
        );
        let seam_err = seam_max_delta(&s, &tile_a, &tile_b);
        assert!(
            seam_err < 1e-4,
            "expected stitched seam delta < 1e-4 HU, got {seam_err}"
        );
        let prop_z = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == prop_id)
            .unwrap()
            .origin()
            .unwrap()
            .z;
        assert!(
            prop_z > 1.0,
            "expected prop_static auto-regrounded > 1 HU, got {prop_z}"
        );
    }

    // 1-step Undo restores BOTH terrain and prop_static back to Z=0.
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    {
        let s = arc.lock().unwrap();
        let terrain_z = sample_displacement_height_at(&s.map().blocks, 512.0, 256.0, None).unwrap();
        let prop_z = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == prop_id)
            .unwrap()
            .origin()
            .unwrap()
            .z;
        assert!(terrain_z.abs() < 1e-4, "terrain undo failed: {terrain_z}");
        assert!(prop_z.abs() < 1e-4, "prop undo failed: {prop_z}");
    }

    // 2. Live Ramp drag from raised hill down to flat ground populates ramp_start & disp_overrides
    //    and cancels cleanly on Escape with zero Session mutation.
    h.state_mut().0.execute_ui_action(UiAction::Redo);
    h.run_steps(1);
    h.state_mut().0.ui_state.terrain_sculpt.brush = SculptBrushKind::Ramp;
    let p_end = to_screen(DVec3::new(768.0, 256.0, 0.0));
    let rev_before_cancel = arc.lock().unwrap().revision();
    let (scene_v0, _, ov_v0) = h.state().0.live_frame_versions();
    h.drag_at(p0);
    h.run_steps(1);
    h.hover_at(p_end);
    h.run_steps(1);
    assert!(gate.is_active());
    let (scene_v1, _, ov_v1) = h.state().0.live_frame_versions();
    assert_eq!(
        scene_v1, scene_v0,
        "live terrain drag must NOT bump scene_version (zero static SceneMesh rebuild)"
    );
    assert!(
        ov_v1 > ov_v0,
        "live terrain drag MUST bump overlay_version for lag-free immediate redraws"
    );
    {
        let s = arc.lock().unwrap();
        let ov = h.state_mut().0.build_overlay_state(&s);
        assert!(ov.sculpt_brush_preview.and_then(|p| p.ramp_start).is_some());
        assert!(!ov.disp_overrides.is_empty());
    }
    h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    assert!(!gate.is_active());
    assert!(h.state().0.ui_state.terrain_sculpt.ramp_start.is_none());
    assert!(
        h.state().0.live_frame_versions().2 > ov_v1,
        "cancel_terrain_drag must bump overlay_version to clear stale preview"
    );
    {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev_before_cancel);
        let ov = h.state_mut().0.build_overlay_state(&s);
        assert!(ov.disp_overrides.is_empty());
    }
    h.drop_at(p_end);
    h.run_steps(1);
}
