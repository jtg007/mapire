//! Painting plants, rocks and roads with the terrain tool.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::{DVec2, DVec3};
use omni_app::gui::{Lang, PaneKind, ShortcutAction, StudioHost, UiFrameMetrics};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, Entity, PositionSpec, Session, snap_to_track};
use omni_view::{Camera, ViewKind, project_world_to_norm};

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

/// Flat terrain of 4096 x 4096 HU seen from above, with the terrain tool active.
fn terrain_from_above() -> (Harness<'static, HostState>, impl Fn(DVec3) -> egui::Pos2) {
    let mut session = Session::new_in_memory();
    let tile = |x: f64, y: f64| Command::Block {
        name: None,
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute([x, y, -16.0]),
            size: [1024.0, 1024.0, 16.0],
            material: Some("NATURE/GRASSFLOOR001A".to_owned()),
        },
    };
    let tiles: Vec<_> = (0..16)
        .map(|i| tile(f64::from(i % 4) * 1024.0, f64::from(i / 4) * 1024.0))
        .collect();
    let targets = session.apply(&tiles).expect("ground").created_ids;
    let terrain = Command::CreateDisplacement {
        targets,
        face_indices: Vec::new(),
        power: 3,
    };
    session.apply(&[terrain]).expect("terrain");

    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), Lang::En);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (host, texture, metrics): &mut HostState| {
                let handle = texture.get_or_insert_with(|| {
                    let black = egui::ColorImage::filled([4, 4], egui::Color32::BLACK);
                    ui.ctx()
                        .load_texture("viewport", black, egui::TextureOptions::NEAREST)
                });
                *metrics = host.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        );
    let mut cam = Camera::default_for(ViewKind::TopXY);
    cam.position = DVec3::new(2048.0, 2048.0, 3000.0);
    cam.ortho_half_height = 2048.0;
    let host = &mut h.state_mut().0;
    *host.cameras.get_mut(ViewKind::TopXY) = cam;
    host.ui_state.active_pane = PaneKind::TopXY;
    host.handle_shortcut(ShortcutAction::ToolTerrain);
    h.run_steps(2);
    let (w, ht) = h.state().0.viewport_desired_px();
    let pane = egui::Rect::from_min_max(
        egui::pos2(260.0, 696.0 - ht as f32),
        egui::pos2(260.0 + w as f32, 696.0),
    );
    let aspect = f64::from(pane.width()) / f64::from(pane.height());
    let to_screen = move |at: DVec3| {
        let n = project_world_to_norm(&cam, at, aspect).expect("on screen");
        pane.min + egui::vec2(n[0] as f32 * pane.width(), n[1] as f32 * pane.height())
    };
    (h, to_screen)
}

#[test]
fn plant_brush_paints_and_removes_with_one_undo_step_each() {
    let (mut h, to_screen) = terrain_from_above();
    let arc = h.state().0.backend().session();
    let plants = |rocks: bool| {
        let s = arc.lock().unwrap();
        let models = s.map().entities.iter().map(|e| {
            let model = e.properties.get("model");
            model.map_or("concretebarrier", String::as_str).to_owned()
        });
        let props =
            models.filter(|m| !m.contains("concretebarrier") && m.contains("rock") == rocks);
        props.count()
    };
    let (from, to) = (
        to_screen(DVec3::new(200.0, 256.0, 0.0)),
        to_screen(DVec3::new(824.0, 256.0, 0.0)),
    );
    h.get_by_label("Rocks").click();
    h.run_steps(2);
    let brush = &mut h.state_mut().0.ui_state.terrain_sculpt;
    brush.radius_hu = 256.0;
    brush.plants.density_percent = 100.0;

    // The preview shows exactly what the stroke adds.
    let revision = arc.lock().unwrap().revision();
    h.hover_at(from);
    h.run_steps(1);
    h.drag_at(from);
    h.run_steps(1);
    h.hover_at(to);
    h.run_steps(1);
    let preview = {
        let s = arc.lock().unwrap();
        assert_eq!(s.revision(), revision, "nothing changes during the stroke");
        let ghost = h.state_mut().0.build_overlay_state(&s).ghost_preview;
        ghost.expect("preview").added_entities.len()
    };
    h.drop_at(to);
    h.run_steps(2);
    let painted = plants(true);
    assert!(painted >= 3, "{painted} rocks");
    assert_eq!(painted, preview);
    assert_eq!(plants(false), 0, "only rocks");

    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert_eq!(plants(true), 0, "one undo step");
    h.state_mut().0.handle_shortcut(ShortcutAction::Redo);
    h.run_steps(2);
    assert_eq!(plants(true), painted);

    // A click without dragging paints once.
    h.hover_at(to);
    h.run_steps(1);
    h.drag_at(to);
    h.drop_at(to);
    h.run_steps(2);
    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert_eq!(plants(true), painted, "the click was one step");

    // Shift and Alt remove them again, also with one step.
    for mods in [egui::Modifiers::SHIFT, egui::Modifiers::ALT] {
        let press = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: mods,
        };
        h.event_modifiers(egui::Event::PointerMoved(from), mods);
        h.event_modifiers(press(from, true), mods);
        h.run_steps(1);
        h.event_modifiers(egui::Event::PointerMoved(to), mods);
        h.run_steps(1);
        h.event_modifiers(press(to, false), mods);
        h.run_steps(2);
        assert!(plants(true) < painted, "{mods:?} removes");
        h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
        h.run_steps(2);
        assert_eq!(plants(true), painted);
    }
}

#[test]
fn dragging_builds_a_road_that_attaches_to_the_next_one() {
    let (mut h, to_screen) = terrain_from_above();
    let arc = h.state().0.backend().session();
    let road_pieces = || {
        let s = arc.lock().unwrap();
        let overlays = s.map().entities.iter();
        overlays
            .filter(|e| e.classname == "info_overlay")
            .cloned()
            .collect::<Vec<Entity>>()
    };
    let draw = |points: &[[f64; 2]], h: &mut Harness<'static, HostState>| {
        let spots: Vec<_> = points
            .iter()
            .map(|p| to_screen(DVec3::new(p[0], p[1], 0.0)))
            .collect();
        h.hover_at(spots[0]);
        h.run_steps(1);
        h.drag_at(spots[0]);
        for spot in &spots {
            h.hover_at(*spot);
            h.run_steps(1);
        }
        let preview = {
            let s = arc.lock().unwrap();
            h.state_mut().0.build_overlay_state(&s).road_spline_preview
        };
        assert!(preview.len() > 4, "the line is visible while dragging");
        h.drop_at(spots[spots.len() - 1]);
        h.run_steps(2);
    };
    h.get_by_label("Road").click();
    h.run_steps(2);
    assert!(h.query_by_label("Density").is_none());

    // From west to east through the middle.
    draw(
        &[[300.0, 2048.0], [2000.0, 2048.0], [3700.0, 2048.0]],
        &mut h,
    );
    let first = road_pieces();
    assert!(first.len() >= 3, "{first:?}");

    // From the south and released a little before the first road.
    draw(
        &[[2048.0, 300.0], [2048.0, 1000.0], [2048.0, 1800.0]],
        &mut h,
    );
    let mut second = road_pieces();
    second.retain(|e| !first.iter().any(|f| f.id == e.id));
    let end = snap_to_track(&second, DVec2::new(2048.0, 2048.0), 400.0).expect("second road");
    assert!(
        (end - DVec2::splat(2048.0)).length() < 96.0,
        "meets the first road: {end}"
    );

    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert_eq!(road_pieces(), first, "one undo step");
}

#[test]
fn dragging_builds_a_river_with_water_volume_and_undoes_in_one_step() {
    let (mut h, to_screen) = terrain_from_above();
    let arc = h.state().0.backend().session();
    h.get_by_label("River").click();
    h.run_steps(2);

    let pts = [[400.0, 2048.0], [2048.0, 2048.0], [3600.0, 2048.0]];
    let spots: Vec<_> = pts
        .iter()
        .map(|p| to_screen(DVec3::new(p[0], p[1], 0.0)))
        .collect();
    h.hover_at(spots[0]);
    h.run_steps(1);
    h.drag_at(spots[0]);
    for spot in &spots {
        h.hover_at(*spot);
        h.run_steps(1);
    }
    let preview = {
        let s = arc.lock().unwrap();
        h.state_mut().0.build_overlay_state(&s).road_spline_preview
    };
    assert!(preview.len() > 4, "live river path visible while dragging");
    h.drop_at(*spots.last().unwrap());
    h.run_steps(2);

    {
        let s = arc.lock().unwrap();
        let has_water = s.map().blocks.iter().any(|b| {
            b.faces
                .iter()
                .any(|f| omni_session::is_water_material(&f.material))
        });
        assert!(has_water, "river drag must create a Source water block");
        assert!(
            s.map()
                .entities
                .iter()
                .any(|e| e.classname == "water_lod_control")
        );
        assert!(
            s.map()
                .entities
                .iter()
                .any(|e| e.classname == "env_cubemap")
        );
        let mid_z =
            omni_session::sample_displacement_height_at(&s.map().blocks, 2048.0, 2048.0, None)
                .expect("mid river height");
        assert!(
            mid_z < -20.0,
            "riverbed should be carved below surface (got {mid_z:.1} HU)"
        );
    }

    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    let s = arc.lock().unwrap();
    let has_water = s.map().blocks.iter().any(|b| {
        b.faces
            .iter()
            .any(|f| omni_session::is_water_material(&f.material))
    });
    assert!(!has_water, "river creation must undo cleanly in 1 step");
    assert!(s.map().entities.is_empty(), "water entities undone cleanly");
}

/// Writes pictures of the tool's side panel when `OMNI_WRITE_DOCK_QA` names a folder.
#[test]
fn optional_brush_snapshots() {
    let Ok(out_dir) = std::env::var("OMNI_WRITE_DOCK_QA") else {
        return;
    };
    let dir = std::path::PathBuf::from(out_dir);
    std::fs::create_dir_all(&dir).expect("create QA dir");
    for (lang, brush) in [
        (Lang::De, None),
        (Lang::De, Some("Felsen")),
        (Lang::De, Some("Straße")),
        (Lang::En, Some("Rocks")),
    ] {
        let mut host = StudioHost::new(
            Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
            lang,
        );
        host.handle_shortcut(ShortcutAction::ToolTerrain);
        let mut h = Harness::builder()
            .with_size(egui::vec2(1280.0, 720.0))
            .wgpu()
            .build_ui_state(
                |ui, h: &mut StudioHost| {
                    h.draw_ui(ui, None);
                },
                host,
            );
        h.run_steps(2);
        if let Some(label) = brush {
            h.get_by_label(label).click();
        }
        h.run_steps(3);
        let img = h.render().expect("render brush snapshot");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw())
            .expect("encode png");
        let name = format!("brush_{lang:?}_{}.png", brush.unwrap_or("sculpt"));
        std::fs::write(dir.join(name), png).expect("write snapshot");
    }
}

#[test]
fn river_brush_berm_does_not_bury_adjacent_dry_structure_stairs() {
    use glam::DVec3;
    use omni_app::gui::plant_brush::build_river_commands;
    use omni_session::{
        BlockSpec, Command, DEFAULT_WATER_MATERIAL, PositionSpec, StarterGround, StarterOptions,
        StarterSize, sample_displacement_height_at,
    };

    let opts = StarterOptions {
        ground: StarterGround::Flat,
        size: StarterSize::Small,
        ..Default::default()
    };
    let mut sess = Session::new_from_starter(&opts).expect("starter");
    let _ = sess
        .apply(&[
            Command::Block {
                name: Some("disp_tile".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-2048.0, -2048.0, -64.0),
                    max: PositionSpec::absolute(2048.0, 2048.0, 88.0),
                    material: Some("NATURE/BLEND_GRASS_ROCK".to_owned()),
                },
            },
            Command::Block {
                name: Some("dry_stairs".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-704.0, -1104.0, 96.0),
                    max: PositionSpec::absolute(-608.0, -944.0, 104.0),
                    material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                },
            },
        ])
        .expect("setup blocks");
    let disp_id = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("disp_tile"))
        .unwrap()
        .id
        .clone();
    let _ = sess
        .apply(&[Command::CreateDisplacement {
            targets: vec![disp_id],
            face_indices: Vec::new(),
            power: 3,
        }])
        .expect("create disp");

    let line = vec![
        DVec3::new(-1200.0, 400.0, 88.0),
        DVec3::new(0.0, 0.0, 88.0),
        DVec3::new(1200.0, -400.0, 88.0),
    ];
    let (cmds, water_z) =
        build_river_commands(sess.map(), &line, 560.0, 34.0, DEFAULT_WATER_MATERIAL)
            .expect("river commands");
    let _ = sess.apply(&cmds).expect("apply river");
    let z_stairs = sample_displacement_height_at(&sess.map().blocks, -620.0, -1024.0, None)
        .expect("terrain height at stairs");
    assert!(
        z_stairs <= 96.0,
        "river perimeter berm (water_z={water_z}) must not raise terrain above dry stairs floor z=96 (got z={z_stairs:.2})"
    );
}

#[test]
fn a_river_through_a_hill_leaves_no_invisible_block_in_its_bed() {
    use glam::DVec3;
    use omni_app::gui::plant_brush::build_river_commands;
    use omni_session::{DEFAULT_WATER_MATERIAL, StarterOptions, sample_displacement_height_at};

    for (spec, from, to) in [
        ("mesa:small", (-2600.0, 400.0), (-600.0, -1600.0)),
        ("highlands:small", (-1200.0, -1200.0), (1200.0, 1200.0)),
    ] {
        let mut sess = Session::new_from_starter(&StarterOptions::parse(spec).unwrap()).unwrap();
        let before = sess.map().clone();
        let line: Vec<DVec3> = (0..=10)
            .map(|i| {
                let t = f64::from(i) / 10.0;
                let x = from.0 + (to.0 - from.0) * t;
                let y = from.1 + (to.1 - from.1) * t;
                let z = sample_displacement_height_at(&before.blocks, x, y, None).unwrap();
                DVec3::new(x, y, z)
            })
            .collect();
        let (cmds, _) =
            build_river_commands(sess.map(), &line, 560.0, 36.0, DEFAULT_WATER_MATERIAL)
                .expect("river commands");
        sess.apply(&cmds).expect("apply river");
        let mut findings = sess.run_checks().findings.into_iter();
        let left = findings.find(|f| f.code == "hidden_ground_in_hole");
        assert!(left.is_none(), "{spec}: {left:?}");
        sess.undo().expect("undo");
        assert_eq!(sess.map(), &before, "{spec}: one undo step");
    }
}

#[test]
fn a_river_through_a_hill_gets_even_sides_and_spares_buildings() {
    use glam::{DVec2, DVec3};
    use omni_app::gui::plant_brush::build_river_commands;
    use omni_session::{
        BlockSpec, DEFAULT_WATER_MATERIAL, PositionSpec, StarterOptions,
        sample_displacement_height_at,
    };

    let start = || Session::new_from_starter(&StarterOptions::parse("mesa:small").unwrap());
    let height = |sess: &Session, p: DVec2| {
        sample_displacement_height_at(&sess.map().blocks, p.x, p.y, None).unwrap()
    };
    let (from, to) = (DVec2::new(-2600.0, 400.0), DVec2::new(-600.0, -1600.0));
    let along = (to - from).normalize();
    let across = DVec2::new(-along.y, along.x);
    let dig = |sess: &mut Session| {
        let line: Vec<DVec3> = (0..=10)
            .map(|i| from.lerp(to, f64::from(i) / 10.0))
            .map(|p| p.extend(height(sess, p)))
            .collect();
        let (cmds, _) =
            build_river_commands(sess.map(), &line, 560.0, 36.0, DEFAULT_WATER_MATERIAL)
                .expect("river commands");
        sess.apply(&cmds).expect("apply river");
    };

    // Walls of 75 to 80 degrees had folds with dark shadows in the game.
    let mut sess = start().unwrap();
    let before = start().unwrap();
    dig(&mut sess);
    let mut cut = 0;
    for t in [0.3, 0.4, 0.5, 0.6, 0.7] {
        for side in [-1.0, 1.0] {
            let at = |i: i32| from.lerp(to, t) + across * side * 64.0 * f64::from(i);
            for i in 1..14 {
                let (a, b) = (height(&sess, at(i)), height(&sess, at(i + 1)));
                if b < height(&before, at(i + 1)) - 1.0 {
                    let deg = ((b - a) / 64.0).atan().to_degrees();
                    assert!(deg < 63.0, "{deg:.0} degrees at {}", at(i));
                    cut += 1;
                }
            }
        }
    }
    assert!(cut > 40, "the river must cut through the hill ({cut})");

    // A house on the hill beside the river keeps the ground below it.
    let mut sess = start().unwrap();
    let house = from.lerp(to, 0.5) + across * 560.0;
    let floor = height(&sess, house).round();
    let corner = |x: f64, y: f64, z: f64| PositionSpec::absolute(house.x + x, house.y + y, z);
    sess.apply(&[Command::Block {
        name: Some("house".to_owned()),
        shape: BlockSpec::Bounds {
            min: corner(-96.0, -96.0, floor),
            max: corner(96.0, 96.0, floor + 128.0),
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    }])
    .unwrap();
    let ground: Vec<DVec2> = (0..25)
        .map(|i| house + DVec2::new(f64::from(i % 5 - 2), f64::from(i / 5 - 2)) * 48.0)
        .collect();
    let old: Vec<f64> = ground.iter().map(|p| height(&sess, *p)).collect();
    dig(&mut sess);
    for (p, old) in ground.iter().zip(old) {
        let new = height(&sess, *p);
        assert!(
            (new - old).abs() < 1.0,
            "ground below the house {old:.0} -> {new:.0}"
        );
    }
}
