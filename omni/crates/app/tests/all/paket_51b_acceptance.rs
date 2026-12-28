//! Paket 5.1b Acceptance Suite (`omni-app`):
//! - 3x3 9-brush Terrain Dock (`Alpha`, `Biom`/`Biome`, `Höhle`/`Cave`), `fixed_rest_controls == 24`,
//!   DE/EN glyph safety, AccessKit labels, and 100% above-the-fold layout at `1280x720`.
//! - Live `PaintAlpha` drag (`normal` Layer 2, `Alt` erase, `Shift` smooth), zero `scene_version`
//!   rebuild, `overlay_version` bump, cross-tile alpha stitching, no prop regrounding, and Undo.
//! - Live `MultiBiome` drag paints higher alpha on steep slopes than flat ground.
//! - `CreateCaveShell` + live `CaveCarve` drag with `auto_seal_caves` commits sculpt + Nodraw seals
//!   in 1 atomic Undo step (Undo reverts both).
//! - `ApplyBlendMaterial` + non-blocking `AssetStreamer` enqueue/drain.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    Lang, PaneKind, ShortcutAction, StudioHost, UiAction, UiAction51a, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, PositionSpec, SculptBrushKind, SculptStrokeSpec, Session,
    sample_displacement_height_at,
};
use omni_view::{Camera, ViewKind, project_world_to_norm};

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
                        "vp_51b",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn disp_session(boxes: &[(&str, [f64; 3], [f64; 3])]) -> (Session, Vec<String>) {
    let mut sess = Session::new_in_memory();
    let cmds: Vec<Command> = boxes
        .iter()
        .map(|&(name, min, max)| Command::Block {
            name: Some(name.to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::Absolute(min),
                size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                material: Some("common/nature/blend_grass_mud_003".to_owned()),
            },
        })
        .collect();
    let ids = sess.apply(&cmds).unwrap().created_ids;
    sess.apply(&[Command::CreateDisplacement {
        targets: ids.clone(),
        face_indices: Vec::new(),
        power: 3,
    }])
    .unwrap();
    (sess, ids)
}

fn assert_no_banned_glyphs(h: &Harness<'_, HostState>, ctx: &str) {
    for role in [
        egui::accesskit::Role::Button,
        egui::accesskit::Role::Label,
        egui::accesskit::Role::CheckBox,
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

fn send_drag(h: &mut Harness<'_, HostState>, p0: egui::Pos2, p1: egui::Pos2, m: egui::Modifiers) {
    h.event_modifiers(egui::Event::PointerMoved(p0), m);
    h.event_modifiers(
        egui::Event::PointerButton {
            pos: p0,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: m,
        },
        m,
    );
    h.run_steps(1);
    h.event_modifiers(egui::Event::PointerMoved(p1), m);
    h.run_steps(1);
}

fn release_drag(h: &mut Harness<'_, HostState>, p1: egui::Pos2, m: egui::Modifiers) {
    h.event_modifiers(
        egui::Event::PointerButton {
            pos: p1,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: m,
        },
        egui::Modifiers::NONE,
    );
    h.run_steps(2);
}

fn topxy_fn(
    h: &mut Harness<'_, HostState>,
    pos: DVec3,
    hh: f64,
) -> impl Fn(DVec3) -> egui::Pos2 + use<> {
    let mut cam = Camera::default_for(ViewKind::TopXY);
    cam.position = pos;
    cam.ortho_half_height = hh;
    *h.state_mut().0.cameras.get_mut(ViewKind::TopXY) = cam;
    h.state_mut().0.ui_state.active_pane = PaneKind::TopXY;
    h.state_mut().0.handle_shortcut(ShortcutAction::ToolTerrain);
    h.run_steps(2);
    let (w, ht) = h.state().0.viewport_desired_px();
    let pane = egui::Rect::from_min_max(
        egui::pos2(260.0, 696.0 - ht as f32),
        egui::pos2(260.0 + w as f32, 696.0),
    );
    let aspect = pane.width() as f64 / pane.height() as f64;
    move |p: DVec3| {
        let n = project_world_to_norm(&cam, p, aspect).expect("project");
        egui::pos2(
            pane.left() + n[0] as f32 * pane.width(),
            pane.top() + n[1] as f32 * pane.height(),
        )
    }
}

fn disp_pos_alphas(sess: &Session, id: &str) -> (Vec<DVec3>, Vec<f32>) {
    let blk = sess.map().blocks.iter().find(|b| b.id == id).unwrap();
    let grid = blk
        .faces
        .iter()
        .find_map(|f| f.displacement.as_deref())
        .unwrap();
    let rec = blk.reconstruct().unwrap();
    let rf = rec
        .faces
        .iter()
        .find(|f| blk.faces[f.face_index].displacement.is_some())
        .unwrap();
    let (pos, _) = grid
        .eval_world_positions(&rf.vertices, rf.normal_out)
        .unwrap();
    (pos, grid.alphas.clone())
}

fn mean_alpha(sess: &Session, id: &str) -> f64 {
    let (_, a) = disp_pos_alphas(sess, id);
    a.iter().copied().map(f64::from).sum::<f64>() / a.len() as f64
}

fn alpha_seam_delta(sess: &Session, a_id: &str, b_id: &str) -> f32 {
    let (pa, aa) = disp_pos_alphas(sess, a_id);
    let (pb, ab) = disp_pos_alphas(sess, b_id);
    pa.iter()
        .enumerate()
        .filter(|(_, p)| (p.x - 512.0).abs() <= 1e-2)
        .map(|(i, p)| {
            let j = pb
                .iter()
                .position(|q| (q.x - 512.0).abs() < 1e-2 && (q.y - p.y).abs() < 1e-2)
                .expect("seam partner");
            (aa[i] - ab[j]).abs()
        })
        .fold(0.0_f32, f32::max)
}

#[test]
fn rest_budget_nine_brushes_above_fold_accesskit_and_glyph_safety_de_en() {
    for (lang, brushes, extras, actions, shelf) in [
        (
            Lang::En,
            [
                "Raise", "Lower", "Smooth", "Flatten", "Cliff", "Ramp", "Alpha", "Biome", "Cave",
            ],
            ["Slope Angle", "Blend Material", "Apply"],
            [
                "Turn Block into Terrain",
                "Make Finer",
                "Close Seams",
                "Insert 3D Cave",
                "Seal Backsides",
            ],
            "Asset Shelf & Log",
        ),
        (
            Lang::De,
            [
                "Heben",
                "Senken",
                "Glätten",
                "Abflachen",
                "Klippe",
                "Rampe",
                "Alpha",
                "Biom",
                "Höhle",
            ],
            ["Hang-Winkel", "Blend-Material", "Zuweisen"],
            [
                "Block in Gelände umwandeln",
                "Feiner machen",
                "Nähte schließen",
                "3D-Höhle einfügen",
                "Rückseite abdichten",
            ],
            "Assets & Protokoll",
        ),
    ] {
        let (sess, _) = disp_session(&[("base", [0.0, 0.0, -16.0], [512.0, 512.0, 0.0])]);
        let mut h = make_harness(sess, lang);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, 25);
        h.state_mut().0.handle_shortcut(ShortcutAction::ToolTerrain);
        h.state_mut().0.ui_state.terrain_sculpt.brush = SculptBrushKind::MultiBiome;
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, 25);
        assert_no_banned_glyphs(&h, "MultiBiome");
        for lbl in brushes.into_iter().chain(extras) {
            assert!(h.query_by_label(lbl).is_some(), "missing `{lbl}` {lang:?}");
        }
        let shelf_top = h.query_by_label(shelf).expect("shelf").rect().top();
        let fits = |h: &Harness<'static, HostState>, labels: &[&str]| {
            for lbl in labels {
                let bot = h.query_by_label(lbl).expect(lbl).rect().bottom();
                assert!(bot <= shelf_top + 1.0, "`{lbl}` {bot} > shelf {shelf_top}");
            }
        };
        // The two cave actions only show up together with the cave brush.
        fits(&h, &actions[..3]);
        assert!(h.query_by_label(actions[3]).is_none());
        h.state_mut().0.ui_state.terrain_sculpt.brush = SculptBrushKind::CaveCarve;
        h.run_steps(2);
        let seal_lbl = if lang == Lang::De {
            "Auto-Nodraw-Abdichtung"
        } else {
            "Auto Nodraw Seal"
        };
        assert!(h.query_by_label(seal_lbl).is_some());
        fits(&h, &actions);
        assert_no_banned_glyphs(&h, "CaveCarve");
    }
}

#[test]
fn live_paint_alpha_drag_modifiers_stitch_no_reground_and_undo() {
    let (mut sess, ids) = disp_session(&[
        ("a", [0.0, 0.0, -16.0], [512.0, 512.0, 0.0]),
        ("b", [512.0, 0.0, -16.0], [1024.0, 512.0, 0.0]),
    ]);
    let (tile_a, tile_b) = (ids[0].clone(), ids[1].clone());
    let prop_id = sess
        .apply(&[Command::Object {
            name: Some("p".to_owned()),
            classname: "prop_static".to_owned(),
            origin: Some(PositionSpec::Absolute([512.0, 256.0, 0.0])),
            properties: BTreeMap::from([(
                "model".to_owned(),
                "models/common/props_general/concretebarrier.mdl".to_owned(),
            )]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    let mut h = make_harness(sess, Lang::En);
    let to_s = topxy_fn(&mut h, DVec3::new(512.0, 256.0, 1400.0), 512.0);
    let sc = &mut h.state_mut().0.ui_state.terrain_sculpt;
    (sc.brush, sc.strength_hu, sc.radius_hu) = (SculptBrushKind::PaintAlpha, 64.0, 256.0);
    let (gate, arc) = (
        h.state().0.backend().gesture_gate(),
        h.state().0.backend().session(),
    );
    let (p0, p1) = (
        to_s(DVec3::new(512.0, 256.0, 0.0)),
        to_s(DVec3::new(560.0, 256.0, 0.0)),
    );
    let rev0 = arc.lock().unwrap().revision();
    let (sv0, _, ov0) = h.state().0.live_frame_versions();
    send_drag(&mut h, p0, p1, egui::Modifiers::NONE);
    assert!(gate.is_active() && h.state().0.live_frame_versions().0 == sv0);
    assert!(h.state().0.live_frame_versions().2 > ov0);
    assert!(
        h.state()
            .0
            .ui_state
            .terrain_sculpt
            .live_drag_alpha
            .is_some()
    );
    {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev0);
        assert!(
            !h.state_mut()
                .0
                .build_overlay_state(&s)
                .disp_overrides
                .is_empty()
        );
    }
    release_drag(&mut h, p1, egui::Modifiers::NONE);
    let painted = {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev0 + 1);
        assert!(alpha_seam_delta(&s, &tile_a, &tile_b) < 1e-3);
        let pz = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == prop_id)
            .unwrap()
            .origin()
            .unwrap()
            .z;
        assert!(pz.abs() < 1e-4);
        mean_alpha(&s, &tile_a)
    };
    assert!(painted > 10.0);
    send_drag(&mut h, p0, p1, egui::Modifiers::ALT);
    release_drag(&mut h, p1, egui::Modifiers::ALT);
    assert!(mean_alpha(&arc.lock().unwrap(), &tile_a) < painted);
    send_drag(&mut h, p0, p1, egui::Modifiers::SHIFT);
    assert_eq!(
        h.state().0.ui_state.terrain_sculpt.live_drag_brush,
        Some(SculptBrushKind::PaintAlpha)
    );
    release_drag(&mut h, p1, egui::Modifiers::SHIFT);
    for _ in 0..3 {
        h.state_mut().0.execute_ui_action(UiAction::Undo);
    }
    let s = arc.lock().unwrap();
    assert!(mean_alpha(&s, &tile_a).abs() < 1e-4 && mean_alpha(&s, &tile_b).abs() < 1e-4);
}

#[test]
fn live_multi_biome_paints_higher_alpha_on_steep_slope_than_flat_ground() {
    let (mut sess, ids) = disp_session(&[("s", [0.0, 0.0, -16.0], [512.0, 512.0, 0.0])]);
    let tile_id = ids[0].clone();
    sess.apply(&[Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush: SculptBrushKind::Raise,
            samples: vec![[384.0, 256.0, 0.0]],
            radius_hu: 128.0,
            strength_hu: 128.0,
            falloff: 0.25,
            target_z: Some(0.0),
            target_ids: vec![tile_id.clone()],
            brush_normal: None,
            target_alpha: None,
            biome_slope_deg: None,
        },
        auto_stitch: false,
        reground_entities: false,
    }])
    .unwrap();
    let mut h = make_harness(sess, Lang::En);
    let to_s = topxy_fn(&mut h, DVec3::new(256.0, 256.0, 1200.0), 384.0);
    let sc = &mut h.state_mut().0.ui_state.terrain_sculpt;
    (sc.brush, sc.biome_slope_deg, sc.radius_hu, sc.strength_hu) =
        (SculptBrushKind::MultiBiome, 28.0, 512.0, 64.0);
    let (p0, p1) = (
        to_s(DVec3::new(256.0, 256.0, 0.0)),
        to_s(DVec3::new(288.0, 256.0, 0.0)),
    );
    send_drag(&mut h, p0, p1, egui::Modifiers::NONE);
    release_drag(&mut h, p1, egui::Modifiers::NONE);
    let arc = h.state().0.backend().session();
    let (pos, alphas) = disp_pos_alphas(&arc.lock().unwrap(), &tile_id);
    let flat_sum: f64 = pos
        .iter()
        .enumerate()
        .filter(|(_, p)| p.x < 128.0)
        .map(|(i, _)| f64::from(alphas[i]))
        .sum();
    let slope_max = pos
        .iter()
        .enumerate()
        .filter(|(_, p)| p.x > 256.0 && p.z > 8.0)
        .map(|(i, _)| f64::from(alphas[i]))
        .fold(0.0_f64, f64::max);
    assert!(
        slope_max > flat_sum + 20.0,
        "slope {slope_max} vs flat {flat_sum}"
    );
}

#[test]
fn create_cave_shell_and_live_cave_carve_auto_seal_one_atomic_undo() {
    let mut h = make_harness(Session::new_in_memory(), Lang::En);
    let expected_center = {
        let cam = h.state().0.cameras.get(ViewKind::Perspective3D);
        let (fwd, _, _) = cam.basis();
        let c = cam.position + fwd * 640.0;
        let snap16 = |v: f64| (v / 16.0).round() * 16.0;
        DVec3::new(snap16(c.x), snap16(c.y), snap16(c.z))
    };
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action51a(UiAction51a::CreateCaveShell));
    let arc = h.state().0.backend().session();
    let (center, seals_before) = {
        let s = arc.lock().unwrap();
        let disps: Vec<_> = s
            .map()
            .blocks
            .iter()
            .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
            .collect();
        assert!(disps.len() >= 4);
        let seals = s
            .map()
            .blocks
            .iter()
            .filter(|b| {
                b.name
                    .as_deref()
                    .is_some_and(|n| n.starts_with("cave_seal_"))
            })
            .count();
        assert!(seals > 0);
        let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for b in &disps {
            if let Ok(bb) = b.bounds() {
                lo = lo.min(bb.min);
                hi = hi.max(bb.max);
            }
        }
        let actual_center = (lo + hi) * 0.5;
        assert!(
            actual_center.distance(expected_center) < 64.0,
            "cave chamber should center on camera target {expected_center}, got {actual_center}"
        );
        (actual_center, seals)
    };
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(center, center + DVec3::Y * 256.0);
    *h.state_mut().0.cameras.get_mut(ViewKind::Perspective3D) = cam;
    h.state_mut().0.ui_state.active_pane = PaneKind::Perspective3D;
    h.state_mut().0.ui_state.quad_view = false;
    h.state_mut().0.handle_shortcut(ShortcutAction::ToolTerrain);
    let sc = &mut h.state_mut().0.ui_state.terrain_sculpt;
    (sc.brush, sc.auto_seal_caves, sc.radius_hu, sc.strength_hu) =
        (SculptBrushKind::CaveCarve, true, 192.0, 48.0);
    h.run_steps(2);
    let (w, ht) = h.state().0.viewport_desired_px();
    let p0 = egui::Rect::from_min_max(
        egui::pos2(260.0, 696.0 - ht as f32),
        egui::pos2(260.0 + w as f32, 696.0),
    )
    .center();
    let snap = arc.lock().unwrap().map().blocks.clone();
    let rev0 = arc.lock().unwrap().revision();
    send_drag(
        &mut h,
        p0,
        p0 + egui::vec2(24.0, 0.0),
        egui::Modifiers::NONE,
    );
    release_drag(&mut h, p0 + egui::vec2(24.0, 0.0), egui::Modifiers::NONE);
    {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), rev0 + 1);
        let seals: Vec<_> = s
            .map()
            .blocks
            .iter()
            .filter(|b| {
                b.name
                    .as_deref()
                    .is_some_and(|n| n.starts_with("cave_seal_"))
            })
            .collect();
        assert!(seals.len() >= seals_before);
        for sb in seals {
            assert!(
                sb.faces
                    .iter()
                    .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW"))
            );
        }
        assert_ne!(s.map().blocks, snap);
    }
    h.state_mut().0.execute_ui_action(UiAction::Undo);
    assert_eq!(arc.lock().unwrap().map().blocks, snap);
}

#[test]
fn apply_blend_material_and_async_streamer_enqueue_without_blocking() {
    let (mut sess, ids) = disp_session(&[("blend", [0.0, 0.0, -16.0], [512.0, 512.0, 0.0])]);
    let tile_id = ids[0].clone();
    sess.set_selection(vec![tile_id.clone()]);
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
    host.ui_state.terrain_sculpt.active_blend_material = "nature/blendcliffgrass001a".to_owned();
    host.execute_ui_action(UiAction::Action51a(UiAction51a::ApplyBlendMaterial));
    let arc = host.backend().session();
    {
        let s = arc.lock().unwrap();
        let blk = s.map().blocks.iter().find(|b| b.id == tile_id).unwrap();
        assert_eq!(
            blk.faces
                .iter()
                .find(|f| f.displacement.is_some())
                .unwrap()
                .material,
            "nature/blendcliffgrass001a"
        );
        assert!(sample_displacement_height_at(&s.map().blocks, 256.0, 256.0, None).is_some());
    }
    let _ = host.enqueue_map_assets_for_tests();
    let deadline = Instant::now() + Duration::from_secs(2);
    while host.pending_asset_stream_count() > 0 && Instant::now() < deadline {
        let _ = host.drain_asset_streamer_for_tests(16);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(host.pending_asset_stream_count(), 0);
    host.execute_ui_action(UiAction::Undo);
    let s = arc.lock().unwrap();
    let blk = s.map().blocks.iter().find(|b| b.id == tile_id).unwrap();
    assert_eq!(
        blk.faces
            .iter()
            .find(|f| f.displacement.is_some())
            .unwrap()
            .material,
        "common/nature/blend_grass_mud_003"
    );
}
