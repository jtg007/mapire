//! Paket 6.1b Acceptance Suite (`omni-app`): sheet invariants (DE/EN, `24 <= 25`, glyphs, a11y,
//! `1280x720`, mutual exclusion, Escape, `Ctrl+K`), heatmaps, VF overlay, roof guard, camo sync.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    Empires61bTab, HeatmapMode, Lang, StudioHost, UiAction, UiAction52, UiAction53, UiAction61b,
    UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BiomeDressingKind, BlockSpec, Command, PositionSpec, Session, camo_skin_for_biome,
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
                        "vp_61b",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str) {
    assert_eq!(
        h.state().2.fixed_rest_controls,
        EXPECTED_REST_CONTROLS,
        "{ctx}: rest controls drifted"
    );
    assert!(h.state().2.fixed_rest_controls <= 25);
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
            if role == egui::accesskit::Role::Button {
                let r = node.rect();
                if let Some(lbl) = node.accesskit_node().label()
                    && !lbl.starts_with("emp_")
                {
                    assert!(
                        r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
                        "{ctx}: button `{lbl}` clips outside 1280x720: {r:?}"
                    );
                }
            }
        }
    }
}

fn finding_codes(host: &StudioHost) -> Vec<String> {
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    sess.run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect()
}

fn assert_search_hit(h: &mut Harness<'_, HostState>, query: &str, label: &str) {
    h.state_mut().0.ui_state.show_search = true;
    h.state_mut().0.ui_state.search_query = query.to_owned();
    h.run_steps(2);
    assert!(
        h.query_all_by_role(egui::accesskit::Role::Button).any(|n| n
            .accesskit_node()
            .label()
            .is_some_and(|l| l.contains(label))),
        "Ctrl+K missing `{label}` for `{query}`"
    );
}

fn ov_for(host: &mut StudioHost) -> omni_view::OverlayState {
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    host.build_overlay_state(&sess)
}

fn map_with_elevated_roof() -> Session {
    let mut sess = Session::new_in_memory();
    let floor = Command::Block {
        name: Some("floor".to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(-1024.0, -1024.0, -64.0),
            max: PositionSpec::absolute(1024.0, 1024.0, 0.0),
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    };
    let roof = Command::Block {
        name: Some("roof".to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(-256.0, -256.0, 0.0),
            max: PositionSpec::absolute(256.0, 256.0, 192.0),
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    };
    sess.apply(&[floor, roof]).expect("build roof map");
    sess
}

#[test]
fn paket_61b_sheet_invariants_tabs_and_templates_de_en() {
    for (lang, de) in [(Lang::De, true), (Lang::En, false)] {
        let mut h = make_harness(Session::new_empires_starter().expect("starter"), lang);
        h.run_steps(2);
        assert_invariants(
            &h,
            if de {
                "6.1b closed DE"
            } else {
                "6.1b closed EN"
            },
        );
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
        assert!(h.state().0.ui_state.terrain_sculpt.landscape.open);
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
        assert!(h.state().0.ui_state.studio_42b.empires_61b.open);
        assert!(!h.state().0.ui_state.terrain_sculpt.landscape.open);
        assert!(!h.state().0.ui_state.terrain_sculpt.dressing.open);
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action53(UiAction53::ToggleDressingSheet));
        assert!(h.state().0.ui_state.terrain_sculpt.dressing.open);
        assert!(!h.state().0.ui_state.studio_42b.empires_61b.open);
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
        assert!(h.state().0.ui_state.studio_42b.empires_61b.open);
        assert!(!h.state().0.ui_state.terrain_sculpt.dressing.open);

        // Tab 1: Build Grid
        h.run_steps(3);
        assert_invariants(
            &h,
            if de {
                "6.1b BuildGrid DE"
            } else {
                "6.1b BuildGrid EN"
            },
        );
        let restrict_lbl = if de {
            "Dächer mit emp_comm_restrict sperren"
        } else {
            "Restrict roofs with emp_comm_restrict"
        };
        h.get_by_role_and_label(egui::accesskit::Role::Button, restrict_lbl);
        let tac_lbl = if de {
            "3D-Empires-Overlays (Türme, Radar, VF-Ausfahrt)"
        } else {
            "3D Empires Overlays (Turrets, Radar, VF Exit)"
        };
        h.get_by_role_and_label(egui::accesskit::Role::CheckBox, tac_lbl);

        // Tab 2: 55+ Templates
        let tmpl_tab = if de { "55+ Vorlagen" } else { "55+ Templates" };
        h.get_by_role_and_label(egui::accesskit::Role::Button, tmpl_tab)
            .click();
        h.run_steps(3);
        assert_eq!(
            h.state().0.ui_state.studio_42b.empires_61b.tab,
            Empires61bTab::Templates
        );
        assert_invariants(
            &h,
            if de {
                "6.1b Templates DE"
            } else {
                "6.1b Templates EN"
            },
        );
        let mine_lbl = if de {
            "VF mit emp_mine_restrict"
        } else {
            "VF with emp_mine_restrict"
        };
        h.get_by_role_and_label(egui::accesskit::Role::CheckBox, mine_lbl);
        h.get_by_role_and_label(egui::accesskit::Role::Button, "emp_building_imp_airfactory");

        // Tab: commander switch
        let (tab, place) = if de {
            ("Schalter", "Schalter setzen")
        } else {
            ("Switch", "Place Switch")
        };
        h.get_by_role_and_label(egui::accesskit::Role::Button, tab)
            .click();
        h.run_steps(3);
        assert_invariants(&h, if de { "Switch DE" } else { "Switch EN" });
        h.get_by_role_and_label(egui::accesskit::Role::Button, place);

        // Tab 3: Camo & Sync
        h.get_by_role_and_label(egui::accesskit::Role::Button, "Camo & Sync")
            .click();
        h.run_steps(3);
        assert_eq!(
            h.state().0.ui_state.studio_42b.empires_61b.tab,
            Empires61bTab::Camo
        );
        assert_invariants(&h, if de { "6.1b Camo DE" } else { "6.1b Camo EN" });
        let apply_lbl = if de {
            "Camo-Skin setzen"
        } else {
            "Apply Camo Skin"
        };
        let sync_lbl = if de {
            "An Biom anpassen"
        } else {
            "Sync from Biome"
        };
        h.get_by_role_and_label(egui::accesskit::Role::Button, apply_lbl);
        h.get_by_role_and_label(egui::accesskit::Role::Button, sync_lbl);

        // Escape dismisses the sheet.
        h.key_press(egui::Key::Escape);
        h.run_steps(3);
        assert!(!h.state().0.ui_state.studio_42b.empires_61b.open);

        // Ctrl+K Quick Search discovery.
        let roof_hit = if de {
            "Dächer mit emp_comm_restrict sperren"
        } else {
            "Restrict Roofs (emp_comm_restrict)"
        };
        let tools_hit = if de {
            "Empires-Bauraster & Vorlagen"
        } else {
            "Empires Build Grid & Templates"
        };
        assert_search_hit(&mut h, "emp_comm_restrict", roof_hit);
        assert_search_hit(&mut h, "bauraster", tools_hit);
    }
}

#[test]
fn paket_61b_heatmaps_roof_restrict_vf_overlays_and_camo_sync() {
    let mut host = StudioHost::new(
        Arc::new(LocalSessionBackend::new(map_with_elevated_roof())),
        Lang::En,
    );

    // 1. Open sheet on Build Grid tab and verify roof count + clearance caches populate & stay cached.
    host.execute_ui_action(UiAction::Action61b(UiAction61b::ToggleEmpiresSheet));
    let _ = ov_for(&mut host);
    let roof_rev = host.ui_state.studio_42b.empires_61b.cached_roof_rev;
    let clr_key = host.ui_state.studio_42b.empires_61b.cached_clearance_key;
    assert!(host.ui_state.studio_42b.empires_61b.cached_roof_count >= 1);
    assert!(
        host.ui_state
            .studio_42b
            .empires_61b
            .cached_clearance
            .is_some()
    );
    assert!(roof_rev.is_some() && clr_key.is_some());
    let _ = ov_for(&mut host);
    assert_eq!(
        host.ui_state.studio_42b.empires_61b.cached_roof_rev,
        roof_rev
    );
    assert_eq!(
        host.ui_state.studio_42b.empires_61b.cached_clearance_key,
        clr_key
    );

    // 2. Commander Build and Vehicle Slope heatmaps populate `overlays.heatmap_cells`.
    host.ui_state.studio_42b.empires_61b.heatmap_mode = HeatmapMode::CommanderBuild;
    assert!(
        !ov_for(&mut host).heatmap_cells.is_empty(),
        "CommanderBuild heatmap"
    );

    host.ui_state.studio_42b.empires_61b.heatmap_mode = HeatmapMode::VehicleSlope;
    assert!(
        !ov_for(&mut host).heatmap_cells.is_empty(),
        "VehicleSlope heatmap"
    );

    host.ui_state.studio_42b.empires_61b.heatmap_mode = HeatmapMode::Off;
    assert!(ov_for(&mut host).heatmap_cells.is_empty());

    // 3. Placing a VF spawns both VF and `emp_mine_restrict` and emits exit-lane tactical overlay.
    host.ui_state.studio_42b.empires_61b.vf_with_mine_restrict = true;
    host.execute_ui_action(UiAction::Action61b(UiAction61b::PlaceTemplate(
        "emp_building_imp_vehiclefactory".to_owned(),
    )));
    let ov_vf = {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let has_vf = sess
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "emp_building_imp_vehiclefactory");
        let has_mr = sess
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "emp_mine_restrict");
        assert!(has_vf && has_mr, "VF + emp_mine_restrict required");
        host.build_overlay_state(&sess)
    };
    assert!(
        ov_vf
            .emp_tactical_overlays
            .iter()
            .any(|o| o.forward_xy.is_some() && o.exit_lane_length_hu > 0.0),
        "VF exit lane overlay missing"
    );

    // 4. 1-click RestrictBuildableRoofs clears `unrestricted_buildable_roof`.
    assert!(
        finding_codes(&host).contains(&"unrestricted_buildable_roof".to_owned()),
        "expected unrestricted_buildable_roof before fix"
    );
    host.execute_ui_action(UiAction::Action61b(UiAction61b::RestrictBuildableRoofs));
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        assert!(
            sess.map()
                .entities
                .iter()
                .any(|e| e.classname == "emp_comm_restrict"),
            "expected emp_comm_restrict created"
        );
    }
    assert!(
        !finding_codes(&host).contains(&"unrestricted_buildable_roof".to_owned()),
        "unrestricted_buildable_roof should clear after RestrictBuildableRoofs"
    );

    // Also verify GuardianAutoFix handles an unrestricted roof in a fresh map.
    let mut g_host = StudioHost::new(
        Arc::new(LocalSessionBackend::new(map_with_elevated_roof())),
        Lang::En,
    );
    assert!(finding_codes(&g_host).contains(&"unrestricted_buildable_roof".to_owned()));
    g_host.execute_ui_action(UiAction::GuardianAutoFix);
    assert!(!finding_codes(&g_host).contains(&"unrestricted_buildable_roof".to_owned()));

    // 5. SyncBiomeCamoSkin and SyncSkinFromBiome update `emp_info_params.Skin`.
    host.execute_ui_action(UiAction::Action61b(UiAction61b::SyncBiomeCamoSkin(4)));
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let p = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_info_params")
            .expect("emp_info_params created");
        assert_eq!(p.properties.get("Skin").map(String::as_str), Some("4"));
    }

    host.ui_state.terrain_sculpt.dressing.biome = BiomeDressingKind::Mesa;
    let expected = camo_skin_for_biome(BiomeDressingKind::Mesa)
        .as_u8()
        .to_string();
    host.execute_ui_action(UiAction::Action61b(UiAction61b::SyncSkinFromBiome));
    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let p = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_info_params")
            .expect("emp_info_params exists");
        assert_eq!(
            p.properties.get("Skin").map(String::as_str),
            Some(expected.as_str())
        );
    }
}

fn map_with_selected_gate() -> Session {
    let mut sess = map_with_elevated_roof();
    let cmds: Vec<Command> = serde_json::from_str(
        r#"[{"cmd":"block","name":"leaf","min":[0,300,0],"max":[128,316,96]},
            {"cmd":"tie_to_entity","targets":["leaf"],"classname":"func_door"}]"#,
    )
    .unwrap();
    sess.apply(&cmds).unwrap();
    let door = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_door");
    let door = door.unwrap().id.clone();
    sess.set_selection([door]);
    sess
}

/// The gate from above plus a prop and a flag, all selected together.
fn map_with_gate_prop_and_flag() -> Session {
    let mut sess = map_with_selected_gate();
    let cmds: Vec<Command> = serde_json::from_str(
        r#"[{"cmd":"object","classname":"prop_static","name":"desk","origin":[64,500,0],"properties":{"model":"models/props_lab/generator.mdl"}},
            {"cmd":"object","classname":"emp_cap_point","name":"mid","origin":[0,600,0],"properties":{"targetname":"mid","pointNumber":"1"}}]"#,
    )
    .unwrap();
    sess.apply(&cmds).unwrap();
    let wanted = ["func_door", "prop_static", "emp_cap_point"];
    let all = sess.map().entities.iter();
    let picked = all.filter(|e| wanted.contains(&e.classname.as_str()));
    let picked: Vec<_> = picked.map(|e| e.id.clone()).collect();
    sess.set_selection(picked);
    sess
}

/// `OMNI_WRITE_QA_SHOTS=<dir>` writes a picture of the tab, for a look by eye.
#[test]
fn write_commander_switch_tab_pictures() {
    let Some(dir) = std::env::var_os("OMNI_WRITE_QA_SHOTS").filter(|v| !v.is_empty()) else {
        return;
    };
    let empty = Session::new_empires_starter().expect("starter");
    for (name, sess, lang) in [
        ("commander_switch_empty_de.png", empty, Lang::De),
        (
            "commander_switch_prop_de.png",
            map_with_gate_prop_and_flag(),
            Lang::De,
        ),
        (
            "commander_switch_gate_en.png",
            map_with_selected_gate(),
            Lang::En,
        ),
    ] {
        let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), lang);
        host.execute_ui_action(UiAction::Action61b(UiAction61b::OpenCommanderSwitch));
        let mut h = Harness::builder()
            .with_size(egui::vec2(1280.0, 720.0))
            .wgpu()
            .build_ui_state(
                |ui, h: &mut StudioHost| {
                    let _ = h.draw_ui(ui, None);
                },
                host,
            );
        h.run_steps(8);
        let img = h.render().expect("wgpu render");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw());
        std::fs::write(std::path::Path::new(&dir).join(name), png.unwrap()).unwrap();
    }
}

#[test]
fn commander_switch_takes_the_selected_prop_flag_and_typed_name() {
    let mut h = make_harness(map_with_gate_prop_and_flag(), Lang::En);
    let host = &mut h.state_mut().0;
    host.ui_state.studio_42b.empires_61b.switch_label = "DOOR BUTTON".to_owned();
    host.execute_ui_action(UiAction::Action61b(UiAction61b::PlaceCommanderSwitch));
    let arc = h.state_mut().0.backend().session();
    let sess = arc.lock().unwrap();
    let by = |name: &str| {
        let mut all = sess.map().entities.iter();
        all.find(|e| e.name.as_deref() == Some(name)).cloned()
    };
    let switch = by("door_button").expect("named after the plate");
    assert_eq!(switch.properties["rendermode"], "10");
    let near = switch.origin().unwrap() - glam::DVec3::new(64.0, 500.0, 0.0);
    assert!(near.length() <= 128.0 + 1e-6, "{near}");
    assert!(by("door_button_label").is_some());
    let mut wires = by("mid").unwrap().connections.into_iter();
    assert!(wires.any(|c| c.output == "OnImpCap" && c.target == "door_button_own_be"));
    let mut wires = by("door_button_pressed").unwrap().connections.into_iter();
    assert!(wires.any(|c| c.input == "Toggle"));
}

#[test]
fn commander_switch_button_connects_the_selected_gate() {
    let mut h = make_harness(map_with_selected_gate(), Lang::En);
    let host = &mut h.state_mut().0;
    for _ in 0..2 {
        host.execute_ui_action(UiAction::Action61b(UiAction61b::PlaceCommanderSwitch));
    }
    let arc = h.state_mut().0.backend().session();
    let sess = arc.lock().unwrap();
    let by = |name: &str| {
        let mut all = sess.map().entities.iter();
        all.find(|e| e.name.as_deref() == Some(name)).cloned()
    };
    let relay = by("commander_switch_1_pressed").expect("first switch");
    assert!(
        relay
            .connections
            .iter()
            .any(|c| c.target == "commander_switch_1_part1" && c.input == "Toggle")
    );
    assert!(
        by("commander_switch_2").is_some(),
        "second press, second switch"
    );
}
