//! Paket 5.2 Acceptance Suite (`omni-app`):
//! - Non-modal "Landschaft einfügen" / "Insert Landscape" sheet opened from Build Dock card
//!   (`Alpengelände + Straße` preserved!), `fixed_rest_controls == 24 <= 25` (closed & open),
//!   DE/EN AccessKit labels, zero banned Ubuntu-Light glyphs, fits cleanly inside `1280x720`.
//! - `Ctrl+K` Quick Search entries for both landscape insertion and structure stitching.
//! - `MountainFortress` insertion with `synthesize_textures = true` & `auto_foundation_structures`
//!   over a pre-existing bunker: displacements + foundation plinth + zero floor protrusion +
//!   `_v1` GPU `pending_blend_uploads` + 1-step atomic Undo reverting everything.
//! - Standalone `UiAction52::StitchTerrainToStructures` with 1-step Undo.
//! - Custom heightmap badge + clear, plus project save/reopen re-queuing `omni_synth/` GPU blends.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{Lang, StudioHost, UiAction, UiAction52, UiFrameMetrics};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, CustomHeightmapGrid, GroundProps, LandscapeArchetype, PositionSpec,
    PropAmount, Session, block_has_displacement, is_foundation_block,
    sample_displacement_height_at,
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
                        "vp_52",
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

fn bunker_session(floor_min: [f64; 3], size: [f64; 3]) -> Session {
    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::Block {
        name: Some("test_bunker".to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(floor_min),
            size,
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    }])
    .unwrap();
    sess
}

fn temp_project_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_p52_app_{tag}_{nanos}.mapire"));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn landscape_sheet_ui_de_en_fits_720p_and_preserves_rest_budget() {
    for (lang, expect_de) in [(Lang::De, true), (Lang::En, false)] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        let alpine_lbl = if expect_de {
            "Alpengelände + Straße"
        } else {
            "Alpine Terrain + Road"
        };
        assert!(
            h.query_by_label(alpine_lbl).is_some(),
            "existing alpine terrain card `{alpine_lbl}` must remain intact"
        );

        let open_lbl = if expect_de {
            "Landschaft einfügen"
        } else {
            "Insert Landscape"
        };
        h.get_by_label(open_lbl).click();
        h.run_steps(4);
        assert!(h.state().0.ui_state.terrain_sculpt.landscape.open);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        let archetypes: [&str; 6] = if expect_de {
            [
                "Canyon",
                "Küste",
                "Inseln",
                "Hochland",
                "Mesa",
                "Bergfestung",
            ]
        } else {
            [
                "Canyon",
                "Coast",
                "Islands",
                "Highlands",
                "Mesa",
                "Mountain Fortress",
            ]
        };
        for arch_lbl in archetypes {
            let node = h.get_by_label(arch_lbl);
            let b = node.rect();
            assert!(
                b.min.x >= 260.0 && b.max.x <= 1280.0 && b.min.y >= 40.0 && b.max.y <= 696.0,
                "archetype `{arch_lbl}` out of 1280x720 bounds: {b:?}"
            );
        }

        let checkboxes: [&str; 6] = if expect_de {
            [
                "Klippen-Überhänge",
                "Rampen & Korridore",
                "Prefab-Pockets",
                "Bäume: Normal",
                "Auto-Fundament & Anpassen",
                "Prozedurale Textur (_v1)",
            ]
        } else {
            [
                "Cliff Overhangs",
                "Ramps & Corridors",
                "Prefab Pockets",
                "Trees: Normal",
                "Auto-Foundation & Stitch",
                "Procedural Texture (_v1)",
            ]
        };
        for cb_lbl in checkboxes {
            let node = h.get_by_label(cb_lbl);
            let b = node.rect();
            assert!(
                b.max.y <= 696.0 && b.max.x <= 1280.0,
                "checkbox `{cb_lbl}` clipped at 1280x720: {b:?}"
            );
        }

        let sliders: [&str; 3] = if expect_de {
            ["Höhe", "Erosion", "Struktur-Kragen"]
        } else {
            ["Height", "Erosion", "Structure Collar"]
        };
        for sl_lbl in sliders {
            let node = h.get_by_role_and_label(egui::accesskit::Role::Slider, sl_lbl);
            assert!(
                node.rect().max.y <= 696.0,
                "slider `{sl_lbl}` clipped at 1280x720"
            );
        }

        let pick_hm = h.get_by_label("Heightmap (PNG/PGM)...");
        assert!(pick_hm.rect().max.y <= 696.0);

        let stitch_lbl = if expect_de {
            "An Gebäude anpassen"
        } else {
            "Stitch to Structures"
        };
        let stitch_btn = h.get_by_label(stitch_lbl);
        assert!(
            stitch_btn.rect().max.y <= 696.0,
            "footer `{stitch_lbl}` clipped below status bar: {:?}",
            stitch_btn.rect()
        );

        let insert_btns: Vec<_> = h.query_all_by_label(open_lbl).collect();
        assert!(
            insert_btns.len() >= 2,
            "expected both dock card and sheet CTA `{open_lbl}`"
        );
        for btn in insert_btns {
            assert!(
                btn.rect().max.y <= 696.0 && btn.rect().max.x <= 1280.0,
                "`{open_lbl}` out of 1280x720: {:?}",
                btn.rect()
            );
        }

        assert_no_banned_glyphs(&h, if expect_de { "5.2 DE" } else { "5.2 EN" });
        assert!(
            h.query_by_label(if expect_de { "Schließen" } else { "Close" })
                .is_some()
        );
    }
}

#[test]
fn quick_search_surfaces_landscape_and_stitch_actions() {
    let sess = Session::new_in_memory();
    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.show_search = true;
    h.state_mut().0.ui_state.search_query = "landschaft".to_owned();
    h.run_steps(2);
    h.get_all_by_label("Landschaft einfügen")
        .find(|n| n.rect().min.x > 300.0)
        .expect("Quick Search landscape hit")
        .click();
    h.run_steps(4);
    assert!(h.state().0.ui_state.terrain_sculpt.landscape.open);

    h.state_mut().0.ui_state.terrain_sculpt.landscape.open = false;
    h.state_mut().0.ui_state.show_search = true;
    h.state_mut().0.ui_state.search_query = "anpassen".to_owned();
    h.run_steps(2);
    assert!(h.query_by_label("Gelände an Gebäude anpassen").is_some());
}

#[test]
fn insert_mountain_fortress_with_synth_and_foundation_undoes_in_one_step() {
    let sess = bunker_session([-256.0, -256.0, 512.0], [512.0, 512.0, 160.0]);
    let initial_blocks = sess.map().blocks.len();
    let initial_ents = sess.map().entities.len();
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::De);

    {
        let ls = &mut host.ui_state.terrain_sculpt.landscape;
        ls.open = true;
        ls.archetype = LandscapeArchetype::MountainFortress;
        ls.seed = 77;
        ls.world_span_hu = 4096.0;
        ls.tiles_per_side = 4;
        ls.erosion_droplets = 400;
        ls.cliff_overhangs = true;
        ls.add_corridors = true;
        ls.add_pockets = true;
        ls.props = GroundProps::default();
        ls.auto_foundation_structures = true;
        ls.collar_width_hu = 128.0;
        ls.synthesize_textures = true;
    }

    host.execute_ui_action(UiAction::Action52(UiAction52::InsertLandscape));
    assert!(!host.ui_state.terrain_sculpt.landscape.open);
    assert!(
        !host
            .ui_state
            .terrain_sculpt
            .landscape
            .last_pockets
            .is_empty()
    );

    let uploads = host.pending_blend_upload_names();
    assert_eq!(uploads.len(), 1, "expected 1 queued _v1 blend upload");
    assert!(
        uploads[0].starts_with("omni_synth/fortress_alpine_granite_")
            && uploads[0].ends_with("_v1"),
        "unexpected synth material name: {}",
        uploads[0]
    );
    assert!(host.has_uploaded_material(&uploads[0]));

    {
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let disps: Vec<_> = sess
            .map()
            .blocks
            .iter()
            .filter(|b| block_has_displacement(b))
            .collect();
        let foundations: Vec<_> = sess
            .map()
            .blocks
            .iter()
            .filter(|b| is_foundation_block(b))
            .collect();
        assert!(!disps.is_empty(), "expected displacement patches");
        assert!(!foundations.is_empty(), "expected foundation plinth block");

        // Verify zero terrain protrusion above bunker floor top inside the footprint.
        for sx in [-128.0_f64, 0.0, 128.0] {
            for sy in [-128.0_f64, 0.0, 128.0] {
                if let Some(z) = sample_displacement_height_at(&sess.map().blocks, sx, sy, None) {
                    assert!(
                        z <= 512.0 + 1.0,
                        "terrain protruded into bunker at ({sx}, {sy}): z={z:.2} > 512.0"
                    );
                }
            }
        }
    }

    host.execute_ui_action(UiAction::Undo);
    let arc = host.backend().session();
    let sess = arc.lock().unwrap();
    assert_eq!(sess.map().blocks.len(), initial_blocks);
    assert_eq!(sess.map().entities.len(), initial_ents);
    assert!(sess.map().blocks.iter().all(|b| !block_has_displacement(b)));
    assert!(sess.map().blocks.iter().all(|b| !is_foundation_block(b)));
}

#[test]
fn standalone_stitch_terrain_to_structures_and_one_step_undo() {
    let sess = Session::new_in_memory();
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
    {
        let ls = &mut host.ui_state.terrain_sculpt.landscape;
        ls.archetype = LandscapeArchetype::Highlands;
        ls.world_span_hu = 4096.0;
        ls.tiles_per_side = 4;
        ls.erosion_droplets = 200;
        ls.props = GroundProps::of_amount(PropAmount::None);
        ls.auto_foundation_structures = false;
    }
    host.execute_ui_action(UiAction::Action52(UiAction52::InsertLandscape));

    let bunker_id = {
        let arc = host.backend().session();
        let mut s = arc.lock().unwrap();
        // The bunker floats a little above the ground, so it needs a foundation.
        let ground = sample_displacement_height_at(&s.map().blocks, 0.0, 0.0, None).unwrap();
        let floor = ((ground + 96.0) / 16.0).ceil() * 16.0;
        let id = s
            .apply(&[Command::Block {
                name: Some("later_bunker".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::Absolute([-192.0, -192.0, floor]),
                    size: [384.0, 384.0, 160.0],
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            }])
            .unwrap()
            .created_ids[0]
            .clone();
        s.set_selection(vec![id.clone()]);
        assert!(s.map().blocks.iter().all(|b| !is_foundation_block(b)));
        id
    };

    host.execute_ui_action(UiAction::Action52(UiAction52::StitchTerrainToStructures));
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        let found_count = s
            .map()
            .blocks
            .iter()
            .filter(|b| is_foundation_block(b))
            .count();
        assert!(found_count >= 1, "expected foundation for `{bunker_id}`");
    }

    host.execute_ui_action(UiAction::Undo);
    let arc = host.backend().session();
    let s = arc.lock().unwrap();
    assert!(s.map().blocks.iter().all(|b| !is_foundation_block(b)));
}

#[test]
fn custom_heightmap_clear_and_reopened_project_queues_synth_blend() {
    let dir = temp_project_dir("reopen_synth");
    let sess = Session::new_in_memory();
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);

    // Custom heightmap badge + clear flow inside the live sheet.
    host.ui_state.terrain_sculpt.landscape.custom_heightmap = Some(CustomHeightmapGrid {
        width: 4,
        height: 4,
        samples_norm: vec![0.5; 16],
    });
    host.ui_state.terrain_sculpt.landscape.custom_heightmap_name =
        Some("alpine_demo.pgm".to_owned());
    host.execute_ui_action(UiAction::Action52(UiAction52::ClearCustomHeightmap));
    assert!(
        host.ui_state
            .terrain_sculpt
            .landscape
            .custom_heightmap
            .is_none()
    );
    assert!(
        host.ui_state
            .terrain_sculpt
            .landscape
            .custom_heightmap_name
            .is_none()
    );

    // Insert synthesized `_v1` landscape on an UNSAVED map, then Save As -> verify VMT+VTFs
    // materialize on disk AND reopening streams them asynchronously off-thread (zero UI disk I/O).
    {
        let ls = &mut host.ui_state.terrain_sculpt.landscape;
        ls.archetype = LandscapeArchetype::Canyon;
        ls.world_span_hu = 2048.0;
        ls.tiles_per_side = 4;
        ls.erosion_droplets = 100;
        ls.props = GroundProps::of_amount(PropAmount::None);
        ls.synthesize_textures = true;
    }
    host.execute_ui_action(UiAction::Action52(UiAction52::InsertLandscape));
    let expected_mat = host.pending_blend_upload_names()[0].clone();
    host.save_project_to_path(dir.clone());
    assert!(
        dir.join("materials")
            .join(format!("{expected_mat}.vmt"))
            .is_file(),
        "Save As from unsaved map must persist synthesized _v1 VMT+VTF files"
    );
    drop(host);

    let mut reopened = StudioHost::new(
        Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
        Lang::En,
    );
    reopened.open_resolved_path(&dir);
    assert!(
        reopened.pending_asset_stream_count() >= 1,
        "reopened project must queue omni_synth material asynchronously on AssetStreamer"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while reopened.pending_asset_stream_count() > 0 && std::time::Instant::now() < deadline {
        let _ = reopened.drain_asset_streamer_for_tests(8);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        reopened.has_uploaded_material(&expected_mat),
        "expected `{expected_mat}` decoded off-thread and marked uploaded"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
