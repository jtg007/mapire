//! Regression tests for beginner-friendly DE/EN help tooltips ("simple, not like Hammer!"),
//! plain-language FGD property/class/spawnflag/I/O explanations, tool-scoped disambiguation,
//! glyph safety, banned-skin safety (`rockcliff_cluster*` skin 0), and Inspector UI quirk fixes.

use std::cell::RefCell;
use std::rc::Rc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::help_tips::{
    control_help_tooltip, control_help_tooltip_for_tool, fgd_class_description,
    fgd_property_tooltip, fgd_spawnflag_label_and_tip, io_port_tooltip,
};
use omni_app::gui::{
    EditorUiState, Lang, ToolKind, UiAction, UiFrameMetrics, concise_fgd_label,
    next_allowed_prop_skin, render_studio_frame,
};
use omni_session::{BlockSpec, Command, PositionSpec, Session};

const BANNED_OR_TOFU_GLYPHS: &[char] = &[
    '▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×', '✓', '⇧', '≈', '±',
];

fn assert_glyph_clean(s: &str, ctx: &str) {
    for &ch in BANNED_OR_TOFU_GLYPHS {
        assert!(!s.contains(ch), "forbidden/tofu glyph '{ch}' in {ctx}: {s}");
    }
}

#[test]
fn primary_tools_former_hammer_jargon_and_dynamic_labels_have_plain_de_and_en_tooltips() {
    let pairs = [
        ("Auswahl", "Select"),
        ("Block", "Block"),
        ("Schnitt", "Clip"),
        ("Objekt", "Entity"),
        ("Objekt  4", "Object  4"),
        ("Maß", "Measure"),
        ("Gelände", "Terrain"),
        ("Zonen", "Zones"),
        ("Nur VBSP", "VBSP Only"),
        ("Nur Cordon", "Cordon Only"),
        ("Entity-Hotpatch (< 1 s)", "Entity-Hotpatch (< 1 s)"),
        (".prt-Portale anzeigen", "Show .prt Portals"),
        ("Visgroups", "Visgroups"),
        ("An Entity", "Tie to Entity"),
        ("Laub-VRAD setzen", "Fix Foliage VRAD"),
        ("Laub-VRAD OK", "Foliage VRAD OK"),
        ("16-HU VIS-Kragen (NODRAW)", "16-HU VIS collar (NODRAW)"),
        ("Source-2 Hotspot", "Source-2 Hotspot"),
        ("3D Luxel-Grid", "3D Luxel-Grid"),
        ("Hügel-Kerne (toolsnodraw)", "Hill Cores (toolsnodraw)"),
        (
            "Sektor-Viscluster (1024-HU Raster)",
            "Sector Visclusters (1024-HU Grid)",
        ),
        (
            "Empfohlene Gesamt-Optimierung (1 Undo)",
            "Apply Recommended Optimization (1 Undo)",
        ),
        (
            "Dächer mit emp_comm_restrict sperren",
            "Restrict roofs with emp_comm_restrict",
        ),
        ("VF mit emp_mine_restrict", "VF with emp_mine_restrict"),
        ("Minimap speichern", "Save minimap"),
        ("FastDL .bsp.bz2 packen", "Pack FastDL .bsp.bz2"),
        ("3D-Skybox-Ring erzeugen", "Build 3D Skybox Ring"),
        (
            "BSP -> VMF dekompilieren & öffnen",
            "Decompile & Open BSP -> VMF",
        ),
        ("1-Klick BSP-Rescue", "1-Click BSP Rescue"),
        ("Smart Rebase ausführen", "Run Smart Rebase"),
        (".nav prüfen", "Verify .nav"),
        ("3D-Kreide (M)", "3D Chalk (M)"),
        ("Alpen-Mittag", "Alpine Noon"),
        ("Power-4 -> Power-3", "Power-4 -> Power-3"),
        ("Fog farz >= 49152", "Fog farz >= 49152"),
        ("sky_camera 1:1", "sky_camera 1:1"),
        ("ef_baseswap", "ef_baseswap"),
        ("Valve 3-Basis $ssbump", "Valve 3-Basis $ssbump"),
    ];

    for (de_lbl, en_lbl) in pairs {
        let de_tip = control_help_tooltip(de_lbl, Lang::De)
            .unwrap_or_else(|| panic!("missing DE tooltip for '{de_lbl}'"));
        let en_tip = control_help_tooltip(en_lbl, Lang::En)
            .unwrap_or_else(|| panic!("missing EN tooltip for '{en_lbl}'"));
        assert!(
            de_tip.len() >= 25,
            "DE tooltip too short for '{de_lbl}': {de_tip}"
        );
        assert!(
            en_tip.len() >= 25,
            "EN tooltip too short for '{en_lbl}': {en_tip}"
        );
        assert_ne!(
            de_tip, en_tip,
            "DE and EN tooltips should be localized for '{de_lbl}'"
        );
        assert_glyph_clean(de_tip, de_lbl);
        assert_glyph_clean(en_tip, en_lbl);
    }

    for lbl in [
        "Raster: 16",
        "Auf 3 Auswahl anwenden",
        "Bild bei 2 Auswahl ersetzen",
        "+2 Zubehör",
        "Skin 2/5",
        "Auf 16 HU rasten",
        "Sichere Probleme beheben (4)",
        "Brushes backen (3)",
        "Klein · 208 m",
        "Mittel · 333 m",
    ] {
        let tip = control_help_tooltip(lbl, Lang::De)
            .unwrap_or_else(|| panic!("missing dynamic DE tooltip for '{lbl}'"));
        assert_glyph_clean(tip, lbl);
    }

    for lbl in [
        "Snap: 32",
        "Apply to 3 selected",
        "Replace image on 2 selected",
        "+2 Linked",
        "Skin 1/4",
        "Auto-Fix Safe Issues (4)",
        "Bake Brushes (3)",
        "Medium · 333 m",
    ] {
        let tip = control_help_tooltip(lbl, Lang::En)
            .unwrap_or_else(|| panic!("missing dynamic EN tooltip for '{lbl}'"));
        assert_glyph_clean(tip, lbl);
    }
}

#[test]
fn tool_scoped_and_starter_size_labels_never_collide_across_unrelated_features() {
    // Starter map size "Mittel · 333 m" must explain battlefield map span, NOT prop fade distance!
    let starter_size_de = control_help_tooltip("Mittel · 333 m", Lang::De).unwrap();
    let prop_fade_de = control_help_tooltip("Mittel", Lang::De).unwrap();
    assert_ne!(starter_size_de, prop_fade_de);
    assert!(starter_size_de.contains("Startkarte") || starter_size_de.contains("Schlachtfeld"));

    // "Boden": Block tool = flat floor slab vs Terrain tool = 9 ground sculpt brushes.
    let block_floor =
        control_help_tooltip_for_tool("Boden", Lang::De, Some(ToolKind::Block)).unwrap();
    let terrain_ground =
        control_help_tooltip_for_tool("Boden", Lang::De, Some(ToolKind::Terrain)).unwrap();
    assert_ne!(block_floor, terrain_ground);

    // "Clip" and "Box": Select tool = slice / 6-face cage vs Zones tool = barrier / rectangular zone.
    let select_clip =
        control_help_tooltip_for_tool("Clip", Lang::En, Some(ToolKind::Select)).unwrap();
    let zones_clip =
        control_help_tooltip_for_tool("Clip", Lang::En, Some(ToolKind::Zones)).unwrap();
    assert_ne!(select_clip, zones_clip);

    let select_box =
        control_help_tooltip_for_tool("Box", Lang::De, Some(ToolKind::Select)).unwrap();
    let zones_box = control_help_tooltip_for_tool("Box", Lang::De, Some(ToolKind::Zones)).unwrap();
    let chalk_box = control_help_tooltip_for_tool("Box", Lang::De, Some(ToolKind::Chalk)).unwrap();
    assert_ne!(select_box, zones_box);
    assert_ne!(select_box, chalk_box);
    assert_ne!(zones_box, chalk_box);

    // "Auto" and "Cancel" must remain context-neutral rather than leaking resolution/compile tips.
    let auto_en = control_help_tooltip("Auto", Lang::En).unwrap();
    assert!(!auto_en.contains("resolution"), "{auto_en}");
    let cancel_en = control_help_tooltip("Cancel", Lang::En).unwrap();
    let cancel_compile_en = control_help_tooltip("Cancel · vbsp", Lang::En).unwrap();
    assert_ne!(cancel_en, cancel_compile_en);
}

#[test]
fn prop_skin_stepper_skips_banned_rockcliff_ssbump_skin_0() {
    let session = Session::new_in_memory();
    let cliff = "models/props_wasteland/rockcliff_cluster01a.mdl";
    let step_from_2 = next_allowed_prop_skin(&session, cliff, 2, 3);
    assert_eq!(
        step_from_2, 1,
        "rockcliff skin 2 must skip banned skin 0 -> 1"
    );
    let step_from_1 = next_allowed_prop_skin(&session, cliff, 1, 3);
    assert_eq!(step_from_1, 2, "rockcliff skin 1 must advance to 2");

    // Ordinary unbanned multi-skin prop still cycles 0 -> 1 -> 2 -> 0 normally.
    let barrel = "models/props_c17/oildrum001.mdl";
    assert_eq!(next_allowed_prop_skin(&session, barrel, 2, 3), 0);
}

#[test]
fn fgd_properties_classes_spawnflags_and_io_ports_explain_hammer_quirks_plainly() {
    let snd_de = fgd_property_tooltip(Some("ambient_generic"), "health", "Volume", "", Lang::De);
    let snd_en = fgd_property_tooltip(Some("ambient_generic"), "health", "Volume", "", Lang::En);
    assert!(
        snd_de.contains("Lautstärke") && snd_de.contains("10"),
        "{snd_de}"
    );
    assert!(
        snd_en.contains("Volume") && snd_en.contains("10"),
        "{snd_en}"
    );

    let camo_de = fgd_property_tooltip(Some("emp_info_params"), "Skin", "Skin", "", Lang::De);
    assert!(camo_de.contains("Tarnmuster"), "{camo_de}");

    let hp_de = fgd_property_tooltip(Some("func_door"), "health", "Health", "", Lang::De);
    assert!(
        hp_de.contains("Trefferpunkte") || hp_de.contains("Schaden"),
        "{hp_de}"
    );

    for key in [
        "lip",
        "movedir",
        "wait",
        "farz",
        "STFU",
        "pointNumber",
        "teamOwner",
        "linearMap",
        "_light",
        "detailvbsp",
        "maxpropscreenwidth",
    ] {
        let de = fgd_property_tooltip(None, key, "", "", Lang::De);
        let en = fgd_property_tooltip(None, key, "", "", Lang::En);
        assert!(de.contains(&format!("[{key}]")), "{de}");
        assert!(de.lines().count() >= 2 && en.lines().count() >= 2);
        assert_glyph_clean(&de, key);
        assert_glyph_clean(&en, key);
    }

    assert_eq!(concise_fgd_label("STFU", "", Lang::De), "Sofort gebaut");
    assert_eq!(
        concise_fgd_label("skyname", "", Lang::De),
        "Himmel (Skybox)"
    );
    assert_eq!(
        concise_fgd_label("teamOwner", "Owned By", Lang::En),
        "Owned By"
    );
    assert_eq!(
        concise_fgd_label("teamOwner", "Owned By", Lang::De),
        "Start-Team"
    );
    assert_eq!(
        concise_fgd_label("skin", "Skin", Lang::De),
        "Variante (Skin)"
    );
    assert_eq!(
        concise_fgd_label("Skin", "Map Skin", Lang::De),
        "Karten-Stil"
    );

    for cls in [
        "worldspawn",
        "func_detail",
        "func_areaportal",
        "func_occluder",
        "emp_cap_point",
        "emp_eng_map_brush",
        "env_fog_controller",
        "sky_camera",
        "prop_static",
    ] {
        let de_cls = fgd_class_description(cls, "", Lang::De);
        let en_cls = fgd_class_description(cls, "", Lang::En);
        assert!(
            !de_cls.starts_with(' '),
            "leading space in {cls}: '{de_cls}'"
        );
        assert!(de_cls.len() > 25 && de_cls != "Spiel-Objekt dieser Karte.");
        assert!(en_cls.len() > 25 && en_cls != "Map gameplay or scenery object.");
        assert_glyph_clean(&de_cls, cls);
        assert_glyph_clean(&en_cls, cls);
    }

    let (_, toggle_en_tip) = fgd_spawnflag_label_and_tip("func_door", 32, "Toggle", Lang::En);
    assert!(toggle_en_tip.contains("[Toggle]"), "{toggle_en_tip}");

    for (port, is_out) in [
        ("OnPressed", true),
        ("OnStartTouch", true),
        ("OnNFCap", true),
        ("OnImpCap", true),
        ("InputNFDisable", false),
        ("InputImpDisable", false),
        ("Open", false),
        ("Trigger", false),
        ("Kill", false),
    ] {
        let de_tip = io_port_tooltip(port, None, is_out, true);
        let en_tip = io_port_tooltip(port, None, is_out, false);
        assert!(!de_tip.contains("Ereignis (WENN") && !de_tip.contains("Aktion (... DANN"));
        assert_ne!(de_tip, en_tip);
        assert_glyph_clean(&de_tip, port);
        assert_glyph_clean(&en_tip, port);
    }
}

#[test]
fn world_block_inspector_shows_clickable_block_faces_card_and_unfolds_faces() {
    let mut session = Session::new_in_memory();
    let created = session
        .apply(&[Command::Block {
            name: Some("wall".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [128.0, 32.0, 128.0],
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        }])
        .unwrap();
    session.set_selection(created.created_ids);

    struct St {
        ui: EditorUiState,
        sess: Session,
        metrics: Rc<RefCell<UiFrameMetrics>>,
        actions: Rc<RefCell<Vec<UiAction>>>,
    }
    let st = St {
        ui: EditorUiState {
            lang: Lang::De,
            ..EditorUiState::default()
        },
        sess: session,
        metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
        actions: Rc::new(RefCell::new(Vec::new())),
    };
    let mut h = Harness::new_ui_state(
        |ui, s: &mut St| {
            let (acts, m) = render_studio_frame(ui, &mut s.ui, &s.sess);
            *s.actions.borrow_mut() = acts;
            *s.metrics.borrow_mut() = m;
        },
        st,
    );
    h.run_steps(2);

    assert_eq!(h.state().metrics.borrow().fixed_rest_controls, 25);
    assert!(h.query_by_label("Alle Eigenschaften (FGD)").is_none());
    assert!(!h.state().ui.inspector_open_props);
    h.get_by_label("Block-Flächen").click();
    h.run_steps(2);
    assert!(h.state().ui.inspector_open_props);
    assert!(h.query_by_label("#0  CONCRETE/CONCRETEWALL001A").is_some());
}
