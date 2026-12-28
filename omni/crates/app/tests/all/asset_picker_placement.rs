//! Paket 3.1c Acceptance Suite: Contextual Pre-Placement Prop (`.mdl`), Entity (FGD), and
//! Brush-Material Browser with lazy VPK thumbnails, banned-model/skin protection, VRAD foliage
//! flags, `"solid"` collision, real MDL floor/wall/ceiling grounding, and rest-chrome budget.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    EditorUiState, Lang, PlacementKind, PropEntityClass, ShortcutAction, StudioHost,
    ToolController, ToolKind,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, EntityCategory, MaterialCategory, PositionSpec, PropCategory, Session,
    is_foliage_model,
};
use omni_view::{Camera, ViewKind, project_world_to_norm};

fn build_room_session() -> (Session, String) {
    let mut sess = Session::new_in_memory();
    let res = sess
        .apply(&[
            Command::Block {
                name: Some("arena_floor".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-1024.0, -1024.0, -32.0),
                    max: PositionSpec::absolute(1024.0, 1024.0, 0.0),
                    material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
                },
            },
            Command::Block {
                name: Some("ceiling_slab".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-256.0, -256.0, 256.0),
                    max: PositionSpec::absolute(256.0, 256.0, 288.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
        ])
        .unwrap();
    (sess, res.created_ids[0].clone())
}

#[test]
fn prop_picker_places_solid_safe_skin_foliage_vrad_and_enforces_bans_and_surfaces() {
    let (sess, _) = build_room_session();
    let catalog = sess.assets();

    // 1. Catalog filters unconditionally banned static/guardian models (including spruce & bigbush1a)
    // and never misclassifies `streetsign*` as foliage!
    let all_props = catalog.list_props("", PropCategory::All, false, 400);
    assert!(!all_props.is_empty());
    for bad in [
        "lighttree04a",
        "lighttree04b",
        "lighttree04c",
        "lake/spruce_",
        "shrubs/bigbush1a",
        "palms/palm01.mdl",
    ] {
        assert!(
            all_props
                .iter()
                .all(|p| !p.model.to_ascii_lowercase().contains(bad)),
            "banned model `{bad}` leaked into prop browser"
        );
    }
    assert!(
        !is_foliage_model("models/props_c17/streetsign001c.mdl"),
        "streetsign must not match 'tree' foliage rule"
    );
    assert!(is_foliage_model(
        "models/common/props_foliage/lake/blackcw_tall.mdl"
    ));

    // Brush-material search for "metal" / "concrete" must NEVER leak `models/` VertexLitGeneric VMTs.
    for q in ["metal", "concrete", "wall"] {
        let mats = catalog.search_brush_materials(q, MaterialCategory::All, 64);
        assert!(
            mats.iter()
                .all(|m| !m.to_ascii_lowercase().starts_with("models/")),
            "brush material query `{q}` leaked models/ shader"
        );
    }

    // Canyon cliff clusters MUST default to skin 2 (never banned $ssbump skin 0).
    let rocks = catalog.list_props("rockcliff_cluster01b", PropCategory::Rocks, false, 16);
    assert!(
        !rocks.is_empty(),
        "expected rockcliff_cluster01b in prop catalog"
    );
    assert_eq!(rocks[0].default_skin, 2);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Entity,
        placement_kind: PlacementKind::Props,
        active_prop_class: PropEntityClass::Static,
        grid_size: 16,
        ..EditorUiState::default()
    };

    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(DVec3::new(0.0, -320.0, 128.0), DVec3::new(64.0, 0.0, 0.0));
    let n_floor = project_world_to_norm(&persp, DVec3::new(64.0, 0.0, 0.0), 1.0).unwrap();

    // 2. Place rockcliff_cluster01b with skin=0 (even in Dynamic!) -> auto-upgrades to skin 1 + solid 6!
    ui_state.active_prop_model = "models/canyonrocks/rockcliff_cluster01b.mdl".to_owned();
    ui_state.active_prop_class = PropEntityClass::Dynamic;
    ui_state.active_prop_skin = 0;
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let id = tools
            .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
            .unwrap()
            .expect("placed cliff rock");
        let ent = s.map().entities.iter().find(|e| e.id == id).unwrap();
        assert_eq!(ent.properties.get("skin").map(String::as_str), Some("2"));
        assert_eq!(ent.properties.get("solid").map(String::as_str), Some("6"));
        assert!(ent.origin().unwrap().z.abs() < 1e-2);
        s.undo().unwrap();
        assert!(s.map().entities.iter().all(|e| e.id != id));
    }

    // 3. Place foliage tree -> auto-sets VRAD disableselfshadowing=1, ignorenormals=1, solid=6!
    ui_state.active_prop_class = PropEntityClass::Static;
    ui_state.active_prop_model = "models/common/props_foliage/lake/blackcw_tall.mdl".to_owned();
    ui_state.active_prop_skin = 0;
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let id = tools
            .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
            .unwrap()
            .expect("placed foliage tree");
        let ent = s.map().entities.iter().find(|e| e.id == id).unwrap();
        assert_eq!(ent.classname, "prop_static");
        assert_eq!(ent.properties.get("solid").map(String::as_str), Some("6"));
        assert_eq!(
            ent.properties
                .get("disableselfshadowing")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            ent.properties.get("ignorenormals").map(String::as_str),
            Some("1")
        );
    }

    // 4. Unconditionally banned models (`lighttree04a`, `lake/spruce_tall`, `palms/palm01`) MUST
    // be rejected even in Dynamic mode (matching Guardian Severity::Error).
    for bad in [
        "models/common/props_foliage/lighttree04a.mdl",
        "models/common/props_foliage/lake/spruce_tall.mdl",
        "models/common/props_foliage/palms/palm01.mdl",
    ] {
        ui_state.active_prop_model = bad.to_owned();
        ui_state.active_prop_class = PropEntityClass::Dynamic;
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        assert!(
            tools
                .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
                .is_err(),
            "banned model `{bad}` must be rejected"
        );
    }

    // 5. Live Empires VPK checks: real MDL grounding (floor, ceiling, building skirt, flagpole, G).
    if catalog.has_live_models() {
        // Centered rigid prop (`girder1.mdl`, z=[-16..+16]) on floor -> z = +16 (Ctrl -> 0).
        ui_state.active_prop_model = "models/common/props_general/girder1.mdl".to_owned();
        ui_state.active_prop_class = PropEntityClass::Static;
        let girder_id = {
            let sess_arc = backend.session();
            let mut s = sess_arc.lock().unwrap();
            let id = tools
                .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
                .unwrap()
                .expect("placed girder1");
            let z = s
                .map()
                .entities
                .iter()
                .find(|e| e.id == id)
                .unwrap()
                .origin()
                .unwrap()
                .z;
            assert!(
                (z - 16.0).abs() < 0.5,
                "girder1 should lift to z~16, got {z}"
            );

            // Clicking the ceiling at z=256 MUST hang girder1 BELOW the ceiling (`z <= 240.5`),
            // never shove it up into z=272!
            let mut cam_up = Camera::default_for(ViewKind::Perspective3D);
            cam_up.look_at(DVec3::new(0.0, 0.0, 96.0), DVec3::new(0.0, 0.0, 256.0));
            let cid = tools
                .mouse_click_with_input(
                    &mut s,
                    &mut ui_state,
                    &cam_up,
                    [0.5, 0.5],
                    1.0,
                    false,
                    false,
                )
                .unwrap()
                .expect("placed girder1 on ceiling");
            let cz = s
                .map()
                .entities
                .iter()
                .find(|e| e.id == cid)
                .unwrap()
                .origin()
                .unwrap()
                .z;
            assert!(
                cz <= 241.0,
                "ceiling prop must drop below ceiling z=256, got {cz}"
            );

            // Lift girder1 to z=120 then press `G` (SnapToGround) -> returns to z=+16!
            s.apply(&[Command::Move {
                target: id.clone(),
                delta: Some([0.0, 0.0, 104.0]),
                to: None,
                texture_lock: false,
            }])
            .unwrap();
            s.set_selection(vec![id.clone()]);
            id
        };
        let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
        host.handle_shortcut(ShortcutAction::SnapToGround);
        {
            let sess_arc = backend.session();
            let s = sess_arc.lock().unwrap();
            let gz = s
                .map()
                .entities
                .iter()
                .find(|e| e.id == girder_id)
                .unwrap()
                .origin()
                .unwrap()
                .z;
            assert!((gz - 16.0).abs() < 0.5, "G snap girder1 z={gz}");
        }

        // Building model with underground foundation skirt (`imp_barracks.mdl`) stays at z = 0!
        ui_state.active_prop_model =
            "models/imperial/buildings/barracks/imp_barracks.mdl".to_owned();
        if let Some(hdr) = catalog.inspect_model(&ui_state.active_prop_model) {
            assert!(
                hdr.prop_ground_z_offset(&ui_state.active_prop_model).abs() < 1e-3,
                "building foundation skirt must stay at z=0"
            );
        }

        // Non-$staticprop model (`flagpole01_neutral.mdl`) auto-promotes to `prop_dynamic`!
        ui_state.active_prop_model = "models/common/props_system/flagpole01_neutral.mdl".to_owned();
        ui_state.active_prop_class = PropEntityClass::Static;
        {
            let sess_arc = backend.session();
            let mut s = sess_arc.lock().unwrap();
            let id = tools
                .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
                .unwrap()
                .expect("placed flagpole");
            let ent = s.map().entities.iter().find(|e| e.id == id).unwrap();
            assert_eq!(ent.classname, "prop_dynamic");
        }
    }
}

#[test]
fn contextual_left_dock_shows_prop_entity_and_material_pickers_without_cluttering_rest_ui() {
    let (mut sess, floor_id) = build_room_session();
    sess.set_selection(vec![floor_id.clone()]);
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let host = StudioHost::new(Arc::clone(&backend), Lang::En);
    let fake_tex = egui::TextureId::Managed(0);

    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            move |ui, h: &mut StudioHost| {
                let _ = h.draw_ui(ui, Some(fake_tex));
            },
            host,
        );
    harness.run_steps(2);

    // 1. The palette only shows up with a placing tool. Its `Prop (.mdl)` row opens the props.
    assert!(harness.query_by_label("Prop (.mdl)").is_none());
    let ui_state = &mut harness.state_mut().ui_state;
    ui_state.activate_tool(ToolKind::Block);
    ui_state.show_build_prefabs = true;
    harness.run_steps(2);
    harness.get_by_label("Prop (.mdl)").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.tool, ToolKind::Entity);
    assert_eq!(
        harness.state().ui_state.placement_kind,
        PlacementKind::Props
    );
    assert!(harness.query_all_by_label("Props").next().is_some());
    assert!(harness.query_by_label("Entities").is_some());
    assert!(harness.query_by_label("Audio/VFX").is_some());

    // Filter `Rocks` -> select `rockcliff_cluster01b` -> skin auto-sets to 1!
    harness.get_by_label("Rocks").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.prop_category, PropCategory::Rocks);
    harness
        .get_all_by_label("rockcliff_cluster01b")
        .next()
        .expect("rockcliff_cluster01b row")
        .click();
    harness.run_steps(2);
    assert!(
        harness
            .state()
            .ui_state
            .active_prop_model
            .contains("rockcliff_cluster01b")
    );
    assert_eq!(harness.state().ui_state.active_prop_skin, 2);

    // Switch to `Entities` -> filter `Spawns/CV` -> pick `emp_nf_commander`!
    harness.get_by_label("Entities").click();
    harness.run_steps(2);
    harness.get_by_label("Spawns/CV").click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.entity_category,
        EntityCategory::CommandSpawns
    );
    harness.get_by_label("emp_nf_commander").click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.active_entity_class,
        "emp_nf_commander"
    );

    // 2. Click `Block` tool tile -> Left Dock shows Material Picker without corrupting Inspector draft!
    let prev_draft = harness.state().ui_state.inspector_draft_material.clone();
    harness.get_by_label("Block").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.tool, ToolKind::Block);
    harness.get_by_label("Special / Tools").click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.material_category,
        MaterialCategory::DevTools
    );
    harness.state_mut().ui_state.material_query = "toolsnodraw".to_owned();
    harness.run_steps(2);
    harness
        .get_all_by_label("tools/toolsnodraw")
        .next()
        .expect("toolsnodraw row")
        .click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.active_material,
        "TOOLS/TOOLSNODRAW"
    );
    assert_eq!(
        harness.state().ui_state.inspector_draft_material,
        prev_draft,
        "browsing materials must not corrupt inspector_draft_material"
    );
    harness.get_by_label("Apply to 1 selected").click();
    harness.run_steps(2);
    let sess_arc = backend.session();
    let s = sess_arc.lock().unwrap();
    let applied_mat = &s
        .map()
        .blocks
        .iter()
        .find(|b| b.id == floor_id)
        .unwrap()
        .faces[0]
        .material;
    assert_eq!(applied_mat, "TOOLS/TOOLSNODRAW");

    // 3. Empires-first entity ranking: core Empires entities surface at top; HL2 AI junk hidden by default.
    let top_ents = s
        .assets()
        .search_point_entities("", EntityCategory::All, 20);
    assert!(
        top_ents
            .iter()
            .take(6)
            .any(|e| e.classname.starts_with("emp_")),
        "Empires gameplay entities must rank at the top of Entities picker, got: {:?}",
        top_ents
            .iter()
            .take(6)
            .map(|e| &e.classname)
            .collect::<Vec<_>>()
    );
    assert!(
        top_ents.iter().all(|e| !e.classname.starts_with("ai_")),
        "HL2 singleplayer `ai_*` junk must not clutter default Entities picker"
    );

    // 4. Searching `"skybox"` MUST surface `tools/toolsskybox` first (never buried behind skybox/* faces).
    let sky_mats = s
        .assets()
        .search_brush_materials("skybox", MaterialCategory::All, 16);
    assert!(
        sky_mats
            .first()
            .is_some_and(|m| m.eq_ignore_ascii_case("tools/toolsskybox")),
        "query `skybox` must rank tools/toolsskybox first, got: {sky_mats:?}"
    );

    // 5. Real Empires FGD classnames (`emp_cap_model`, `emp_building_*_vehiclefactory`, `repairstation`)
    // classify & rank accurately whenever live Empires FGD is loaded.
    let res_flags =
        s.assets()
            .search_point_entities("cap_model", EntityCategory::ResourcesFlags, 16);
    if s.assets().fgd_class("emp_cap_model").is_some() {
        assert!(
            res_flags.iter().any(|e| e.classname == "emp_cap_model"),
            "emp_cap_model must classify under ResourcesFlags"
        );
    }

    // 6. Simultaneous Left Dock + Bottom Shelf (Textures with block selected) + compact height in German
    // must render cleanly with zero panics and keep Asset Shelf & Log footer reachable.
    drop(s);
    harness.state_mut().ui_state.lang = Lang::De;
    harness.state_mut().ui_state.tool = ToolKind::Entity;
    harness.state_mut().ui_state.placement_kind = PlacementKind::Props;
    harness.state_mut().ui_state.show_shelf = true;
    harness.state_mut().ui_state.shelf_tab = omni_app::gui::ShelfTab::Textures;
    harness.run_steps(2);
    assert!(harness.query_by_label("Assets & Protokoll").is_some());
}

#[test]
fn optional_dock_visual_qa_snapshots_render_cleanly() {
    let Ok(out_dir) = std::env::var("OMNI_WRITE_DOCK_QA") else {
        return;
    };
    let dir = std::path::PathBuf::from(out_dir);
    std::fs::create_dir_all(&dir).expect("create QA dir");

    let shots: [(&str, ToolKind, omni_app::gui::DockTab, PlacementKind, bool); 5] = [
        (
            "qa_01_rest_build.png",
            ToolKind::Select,
            omni_app::gui::DockTab::Build,
            PlacementKind::Entities,
            false,
        ),
        (
            "qa_02_entity_entities.png",
            ToolKind::Entity,
            omni_app::gui::DockTab::Build,
            PlacementKind::Entities,
            false,
        ),
        (
            "qa_03_entity_props.png",
            ToolKind::Entity,
            omni_app::gui::DockTab::Build,
            PlacementKind::Props,
            false,
        ),
        (
            "qa_04_block_materials.png",
            ToolKind::Block,
            omni_app::gui::DockTab::Build,
            PlacementKind::Props,
            false,
        ),
        (
            "qa_05_scene_shelf.png",
            ToolKind::Select,
            omni_app::gui::DockTab::Scene,
            PlacementKind::Props,
            true,
        ),
    ];

    for (fname, tool, tab, kind, show_shelf) in shots {
        let sess = Session::new_empires_starter().expect("empires starter");
        let backend = Arc::new(LocalSessionBackend::new(sess));
        let mut host = StudioHost::new(backend, Lang::En);
        host.ui_state.tool = tool;
        host.ui_state.dock_tab = tab;
        host.ui_state.placement_kind = kind;
        host.ui_state.show_shelf = show_shelf;
        if show_shelf {
            host.ui_state.shelf_tab = omni_app::gui::ShelfTab::Textures;
        }
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1280.0, 720.0))
            .wgpu()
            .build_ui_state(
                |ui, h: &mut StudioHost| {
                    let _ = h.draw_ui(ui, None);
                },
                host,
            );
        // Run 12 steps so lazy 2-per-frame VPK thumbnails finish decoding for visible tiles!
        harness.run_steps(12);
        let img = harness.render().expect("wgpu render");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw())
            .expect("encode png");
        std::fs::write(dir.join(fname), png).expect("write qa png");
    }
}
