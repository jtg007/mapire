//! Paket 5.3 Acceptance Suite (`omni-app`):
//! - Non-modal "Straßen, Vegetation & Wasser" floating sheet invariants in DE & EN:
//!   `fixed_rest_controls == 24 <= 25` (closed & open), zero banned Ubuntu-Light glyphs across
//!   Roads / Foliage / Water tabs, AccessKit labels, fits cleanly inside `1280x720`, mutual
//!   exclusion with `landscape_sheet`, and Escape dismissal.
//! - End-to-end valley workflow via `StudioHost`: `AddDefaultValleyRoad` -> road spline preview
//!   -> `GradeRoadSpline` -> `SprayProps` + `DressBaseArea` + `ApplyBatchPropFades` ->
//!   `CreateWaterVolume` -> revision-cached `water_depth_markers` -> unbound water cubemap
//!   autofix counted & cleared in 1 undo step.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    DockTab, DressingTab, Lang, StudioHost, ToolKind, UiAction, UiAction52, UiAction53,
    UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    Command, DEFAULT_WATER_MATERIAL, GroundProps, PropAmount, Session, SuggestedFix,
    WaterVolumeSpec, is_foliage_model, sample_displacement_height_at,
};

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
                        "vp_53",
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

fn assert_in_720p(rect: egui::Rect, label: &str) {
    assert!(
        rect.min.x >= 260.0 && rect.max.x <= 1280.0 && rect.min.y >= 40.0 && rect.max.y <= 696.0,
        "`{label}` out of 1280x720 bounds: {rect:?}"
    );
}

#[test]
fn paket_53_sheet_invariants_tabs_and_escape_de_en() {
    for (lang, de) in [(Lang::De, true), (Lang::En, false)] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.state_mut().0.ui_state.dock_tab = DockTab::World;
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        // Open sheet from World tab card.
        let card_lbl = if de {
            "Straßen, Vegetation & Wasser"
        } else {
            "Roads, Foliage & Water"
        };
        h.get_by_label(card_lbl).click();
        h.run_steps(4);
        assert!(h.state().0.ui_state.terrain_sculpt.dressing.open);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        // Check Roads tab labels, sliders, and bounds.
        assert_in_720p(
            h.get_by_label(if de { "Tal-Route" } else { "Valley Route" })
                .rect(),
            "Valley Route",
        );
        assert_in_720p(
            h.get_by_label(if de {
                "Bankett & Straße anwenden"
            } else {
                "Apply Road Bench"
            })
            .rect(),
            "Apply Road Bench",
        );
        for sl in if de {
            ["Breite", "Schulter", "Max. Steigung"]
        } else {
            ["Width", "Shoulder", "Max Grade"]
        } {
            let n = h.get_by_role_and_label(egui::accesskit::Role::Slider, sl);
            assert_in_720p(n.rect(), sl);
        }
        assert_no_banned_glyphs(&h, if de { "5.3 Roads DE" } else { "5.3 Roads EN" });

        // Switch to Foliage tab.
        h.get_by_label(if de { "Vegetation" } else { "Foliage" })
            .click();
        h.run_steps(3);
        assert_eq!(
            h.state().0.ui_state.terrain_sculpt.dressing.tab,
            DressingTab::Foliage
        );
        for biome in if de {
            [
                "Alpen-Kiefer",
                "Canyon",
                "Küste",
                "Inseln",
                "Mesa",
                "Bergfestung",
            ]
        } else {
            [
                "Alpine Pine",
                "Canyon",
                "Coast",
                "Islands",
                "Mesa",
                "Mountain Fortress",
            ]
        } {
            assert_in_720p(h.get_by_label(biome).rect(), biome);
        }
        assert_in_720p(
            h.get_by_label(if de {
                "Prop-Zone sprühen"
            } else {
                "Spray Prop Zone"
            })
            .rect(),
            "Spray Prop Zone",
        );
        assert_no_banned_glyphs(
            &h,
            if de {
                "5.3 Foliage DE"
            } else {
                "5.3 Foliage EN"
            },
        );

        // Switch to Water tab.
        h.get_by_label(if de { "Wasser" } else { "Water" }).click();
        h.run_steps(3);
        assert_eq!(
            h.state().0.ui_state.terrain_sculpt.dressing.tab,
            DressingTab::Water
        );
        for mat in ["Canals", "Coast", "Dev Water"] {
            assert_in_720p(h.get_by_label(mat).rect(), mat);
        }
        assert_in_720p(
            h.get_by_label(if de {
                "Source-Wasser einfügen"
            } else {
                "Insert Source Water"
            })
            .rect(),
            "Insert Source Water",
        );
        assert_in_720p(
            h.get_by_label(if de {
                "Wasser-Cubemaps binden"
            } else {
                "Bind Water Cubemaps"
            })
            .rect(),
            "Bind Water Cubemaps",
        );
        assert_no_banned_glyphs(&h, if de { "5.3 Water DE" } else { "5.3 Water EN" });

        // Mutual exclusion with landscape_sheet.
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
        assert!(h.state().0.ui_state.terrain_sculpt.landscape.open);
        assert!(!h.state().0.ui_state.terrain_sculpt.dressing.open);
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action53(UiAction53::ToggleDressingSheet));
        assert!(h.state().0.ui_state.terrain_sculpt.dressing.open);
        assert!(!h.state().0.ui_state.terrain_sculpt.landscape.open);

        // Escape dismisses cleanly.
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(!h.state().0.ui_state.terrain_sculpt.dressing.open);
    }
}

#[test]
fn paket_53_end_to_end_roads_props_water_overlays_and_autofix() {
    let mut host = StudioHost::new(
        Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
        Lang::De,
    );
    {
        let ls = &mut host.ui_state.terrain_sculpt.landscape;
        ls.world_span_hu = 4096.0;
        ls.tiles_per_side = 4;
        ls.erosion_droplets = 200;
        ls.props = GroundProps::of_amount(PropAmount::None);
        ls.auto_foundation_structures = false;
    }
    host.execute_ui_action(UiAction::Action52(UiAction52::InsertLandscape));

    // 1. Default valley road -> context-scoped spline preview -> grade road bench.
    host.ui_state.terrain_sculpt.dressing.open = true;
    host.ui_state.terrain_sculpt.dressing.tab = DressingTab::Roads;
    host.execute_ui_action(UiAction::Action53(UiAction53::AddDefaultValleyRoad));
    assert!(
        host.ui_state.terrain_sculpt.dressing.road_waypoints.len() >= 2,
        "expected default valley waypoints"
    );
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let ov_roads = host.build_overlay_state(&sess);
        assert!(
            ov_roads.road_spline_preview.len() >= 8,
            "expected smooth road_spline_preview points while Roads tab is open"
        );
        host.ui_state.terrain_sculpt.dressing.tab = DressingTab::Foliage;
        assert!(
            host.build_overlay_state(&sess)
                .road_spline_preview
                .is_empty()
        );
        host.ui_state.terrain_sculpt.dressing.tab = DressingTab::Water;
        assert!(
            host.build_overlay_state(&sess)
                .road_spline_preview
                .is_empty()
        );
        host.ui_state.terrain_sculpt.dressing.tab = DressingTab::Roads;
        host.ui_state.terrain_sculpt.dressing.open = false;
        assert!(
            host.build_overlay_state(&sess)
                .road_spline_preview
                .is_empty()
        );
        host.ui_state.terrain_sculpt.dressing.open = true;
    }
    host.execute_ui_action(UiAction::Action53(UiAction53::GradeRoadSpline));
    let grade = host
        .ui_state
        .terrain_sculpt
        .dressing
        .last_road_max_grade_deg
        .expect("grade readout recorded");
    assert!(grade <= 28.0 + 1e-3, "road grade {grade} exceeded 28°");

    // 2. Spray props, dress base area, and apply batch snap & fades.
    host.execute_ui_action(UiAction::Action53(UiAction53::SprayProps));
    host.execute_ui_action(UiAction::Action53(UiAction53::DressBaseArea));
    host.execute_ui_action(UiAction::Action53(UiAction53::ApplyBatchPropFades));
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let props: Vec<_> = sess
            .map()
            .entities
            .iter()
            .filter(|e| e.classname == "prop_static")
            .collect();
        assert!(!props.is_empty(), "expected sprayed/base props");
        for p in props {
            let model = p.properties.get("model").map_or("", String::as_str);
            if is_foliage_model(model) {
                assert_eq!(
                    p.properties.get("disableselfshadowing").map(String::as_str),
                    Some("1")
                );
                assert_eq!(
                    p.properties.get("ignorenormals").map(String::as_str),
                    Some("1")
                );
            }
        }
    }

    // 3. Create water volume -> context-scoped revision-cached water_depth_markers.
    let ground = {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        sample_displacement_height_at(&sess.map().blocks, 0.0, 0.0, None).expect("terrain")
    };
    host.ui_state.terrain_sculpt.dressing.water_level_z = ground + 48.0;
    host.ui_state.terrain_sculpt.dressing.water_half_extent_hu = 512.0;
    host.ui_state.terrain_sculpt.dressing.open = true;
    host.ui_state.terrain_sculpt.dressing.tab = DressingTab::Water;
    host.ui_state.tool = ToolKind::Select;
    host.execute_ui_action(UiAction::Action53(UiAction53::CreateWaterVolume));
    let rev_after_water = {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let ov1 = host.build_overlay_state(&sess);
        assert!(
            !ov1.water_depth_markers.is_empty(),
            "expected water_depth_markers while Water tab is open"
        );
        let rev = sess.revision();
        assert_eq!(
            host.ui_state.terrain_sculpt.dressing.cached_depth_rev,
            Some(rev)
        );
        let ov2 = host.build_overlay_state(&sess);
        assert_eq!(ov1.water_depth_markers, ov2.water_depth_markers);

        // Sheet closed + Select tool -> clean viewport (no depth markers).
        host.ui_state.terrain_sculpt.dressing.open = false;
        assert!(
            host.build_overlay_state(&sess)
                .water_depth_markers
                .is_empty()
        );

        // Sheet closed + Terrain tool -> live depth markers visible while sculpting riverbeds.
        host.ui_state.tool = ToolKind::Terrain;
        assert_eq!(
            host.build_overlay_state(&sess).water_depth_markers,
            ov1.water_depth_markers
        );
        host.ui_state.tool = ToolKind::Select;
        rev
    };
    assert_eq!(
        host.ui_state.terrain_sculpt.dressing.cached_depth_rev,
        Some(rev_after_water)
    );

    // 4. Unbound water block -> GuardianAutoFix clears water_missing_cubemap_binding in 1 undo step.
    {
        let arc = host.backend().session();
        let mut sess = arc.lock().unwrap();
        sess.apply(&[Command::CreateWaterVolume {
            spec: WaterVolumeSpec {
                name: Some("unbound_pool".to_owned()),
                min_xy: [1024.0, 1024.0],
                max_xy: [1408.0, 1408.0],
                water_z: 64.0,
                bottom_z: -64.0,
                water_material: DEFAULT_WATER_MATERIAL.to_owned(),
                blend_shoreline_alpha: false,
                emit_shoreline_overlays: false,
                bind_cubemaps: false,
            },
        }])
        .unwrap();
        let report = sess.run_checks();
        assert!(report.findings.iter().any(|f| {
            f.code == "water_missing_cubemap_binding"
                && f.fix == Some(SuggestedFix::BindWaterCubemaps)
        }));
    }

    host.execute_ui_action(UiAction::GuardianAutoFix);
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        assert!(
            !sess
                .run_checks()
                .findings
                .iter()
                .any(|f| f.code == "water_missing_cubemap_binding"),
            "GuardianAutoFix must clear water_missing_cubemap_binding"
        );
    }

    host.execute_ui_action(UiAction::Undo);
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    assert!(
        sess.run_checks()
            .findings
            .iter()
            .any(|f| f.code == "water_missing_cubemap_binding"),
        "1-step Undo must restore water_missing_cubemap_binding finding"
    );
}

#[test]
fn paket_53_depth_strip_four_digit_counts_and_overlay_toggle_bump() {
    let mut h = make_harness(Session::new_in_memory(), Lang::De);
    {
        let dr = &mut h.state_mut().0.ui_state.terrain_sculpt.dressing;
        dr.open = true;
        dr.tab = DressingTab::Roads;
        dr.road_waypoints = vec![[0.0, 0.0, 0.0], [512.0, 0.0, 0.0]];
        dr.last_road_max_grade_deg = Some(31.5);
        dr.road_max_grade_deg = 28.0;
        dr.cached_shallow_count = 1234;
        dr.cached_caution_count = 5678;
        dr.cached_drown_count = 9012;
    }
    h.run_steps(3);
    // Apply Road Bench must remain disabled without displacements even with >= 2 waypoints.
    let apply_btn = h.get_by_label("Bankett & Straße anwenden");
    assert!(
        apply_btn.accesskit_node().is_disabled(),
        "Apply Road Bench must stay disabled when map has no displacements"
    );
    // Grade badge must honestly warn above limit (never hardcoded `<= 28°`).
    assert!(
        h.query_by_label("Max. Steigung: 31.5° (> 28°!)").is_some(),
        "expected warning badge for 31.5° > 28°"
    );

    // Toggling 3D Road Preview checkbox must bump overlay_version.
    let before_ov = h.state().0.live_frame_versions().2;
    h.get_by_label("3D-Routenvorschau").click();
    h.run_steps(2);
    let after_road_ov = h.state().0.live_frame_versions().2;
    assert!(
        after_road_ov > before_ov,
        "toggling 3D Road Preview must bump overlay_version ({before_ov} -> {after_road_ov})"
    );

    // Switch to Water tab and verify 4-digit depth strip stays inside sheet width (<= 696px).
    h.get_by_label("Wasser").click();
    h.run_steps(3);
    let strip = h.get_by_role_and_label(
        egui::accesskit::Role::Label,
        "Furt <=48: 1234 · 48-64 HU: 5678 · Ertrink >64: 9012",
    );
    let b = strip.rect();
    assert!(
        b.min.x >= 276.0 && b.max.x <= 696.0 && b.max.y <= 696.0,
        "4-digit depth strip overflowed sheet bounds: {b:?}"
    );
    assert_no_banned_glyphs(&h, "5.3 4-digit depth strip DE");

    // Toggling Ford/Drown Depth checkbox must bump overlay_version too.
    let before_water_ov = h.state().0.live_frame_versions().2;
    h.get_by_label("Furt-/Ertrink-Tiefe (48-64 HU)").click();
    h.run_steps(2);
    let after_water_ov = h.state().0.live_frame_versions().2;
    assert!(
        after_water_ov > before_water_ov,
        "toggling Ford/Drown Depth must bump overlay_version ({before_water_ov} -> {after_water_ov})"
    );
}
