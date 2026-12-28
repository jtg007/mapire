//! Paket 7.1a Acceptance Suite (`omni-app`):
//! - DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit
//!   labels, fits `1280x720`) on closed chrome + all 3 tabs of `"Assets, .mprefab & PBR"`.
//! - Build dock launcher card, `Ctrl+K` Quick Search entries, mutual exclusion + Escape.
//! - End-to-end UI worker flows:
//!   1. Scan `.mprefab` library -> place -> mutate v2 -> amber `UPDATE` badge -> Hot-Reload -> Undo/Redo.
//!   2. 3-brush doorway blockout -> `ReplaceSelectedBlockout` (`WorldspawnVisNodraw`) -> opening
//!      preserved, `prop_static` at `anchor_hu`, 16-HU `TOOLS/TOOLSNODRAW` sealers -> Undo restores.
//!   3. Export blockout `.glb` -> inspect `.glb` (3-way VPhysics OK) -> compile via StudioMDL when present.
//!   4. Build PBR Valve 3-Basis `$ssbump` brush material -> apply to block -> `CUSTOM` badge visible!

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    Assets71aState, Assets71aTab, Assets71aWorkerStatus, DockTab, Lang, StudioHost, ToolKind,
    UiAction, UiAction52, UiAction53, UiAction61b, UiAction62, UiAction63a, UiAction63b,
    UiAction71a, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, BlockoutSealerMode, BrushBumpMode, Command, MPREFAB_ID_KEY, MPREFAB_ROLE_KEY,
    MPREFAB_ROLE_VIS_SEALER, MPREFAB_SCHEMA_VERSION, MPREFAB_SHA256_KEY, MprefabBoundsHu,
    MprefabCollisionMeta, MprefabGeometryMeta, MprefabManifest, MprefabScaleMeta,
    MprefabVisBlocker, PositionSpec, Session, global_asset_catalog, write_mprefab_bundle,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
static CATALOG_LOCK: Mutex<()> = Mutex::new(());
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn a71a<'a>(h: &'a Harness<'_, HostState>) -> &'a Assets71aState {
    &h.state().0.ui_state.studio_42b.assets_71a
}

fn a71a_mut<'a>(h: &'a mut Harness<'_, HostState>) -> &'a mut Assets71aState {
    &mut h.state_mut().0.ui_state.studio_42b.assets_71a
}

fn wait_workers(h: &mut Harness<'_, HostState>) {
    let deadline = Instant::now() + Duration::from_secs(45);
    while matches!(a71a(h).status, Assets71aWorkerStatus::Running { .. })
        && Instant::now() < deadline
    {
        h.state_mut().0.poll_external_updates();
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        !matches!(a71a(h).status, Assets71aWorkerStatus::Running { .. }),
        "7.1a worker timeout"
    );
}

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_71a",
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
            if role == egui::accesskit::Role::Button {
                let r = node.rect();
                assert!(
                    r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
                    "{ctx}: button `{lbl}` clips outside 1280x720: {r:?}"
                );
            }
        }
    }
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

fn act71a(h: &mut Harness<'_, HostState>, a: UiAction71a) {
    h.state_mut().0.execute_ui_action(UiAction::Action71a(a));
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_71a_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_synthetic_mprefab(path: &Path, asset_id: &str, sha256: &str, marker: u8) {
    let model_path = format!("models/mapire_custom/{asset_id}/{asset_id}.mdl");
    let manifest = MprefabManifest {
        schema_version: MPREFAB_SCHEMA_VERSION,
        asset_id: asset_id.to_owned(),
        kind: "structure".to_owned(),
        scale: MprefabScaleMeta::default(),
        bounds_hu: MprefabBoundsHu {
            min: [-192.0, -64.0, 0.0],
            max: [192.0, 64.0, 256.0],
            size: [384.0, 128.0, 256.0],
        },
        ground_origin_hu: [0.0, 0.0, 0.0],
        model_path: model_path.clone(),
        surfaceprop: "concrete".to_owned(),
        geometry: MprefabGeometryMeta::default(),
        collision: MprefabCollisionMeta {
            mode: "explicit_hulls".to_owned(),
            solid_count: 3,
            auto_generated: false,
            phy_concave_flag: false,
            surfaceprop: "concrete".to_owned(),
        },
        materials: vec![format!("models/mapire_custom/{asset_id}/mat0.vmt")],
        pak_files: vec![model_path.clone()],
        vis_blockers: vec![MprefabVisBlocker {
            name: "vis_full".to_owned(),
            material: "tools/toolsnodraw".to_owned(),
            min_hu: [-160.0, -32.0, 0.0],
            max_hu: [160.0, 32.0, 224.0],
        }],
        zones: Vec::new(),
        preview: None,
        source_sha256: Some(sha256.to_owned()),
    };
    let mut game_files = BTreeMap::new();
    game_files.insert(model_path, vec![b'I', b'D', b'S', b'T', marker]);
    let src_meta = serde_json::json!({ "sha256": sha256 });
    write_mprefab_bundle(path, &manifest, Some(src_meta), &game_files, None)
        .expect("write synthetic mprefab");
}

fn write_ppm_p6(path: &Path, w: usize, h: usize, rgb_fn: impl Fn(usize, usize) -> [u8; 3]) {
    let mut data = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&rgb_fn(x, y));
        }
    }
    fs::write(path, data).expect("write ppm");
}

fn create_doorway_blockout(sess: &mut Session) -> Vec<String> {
    let out = sess
        .apply(&[
            Command::Block {
                name: Some("door_left".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-192.0, -64.0, 0.0),
                    max: PositionSpec::absolute(-64.0, 64.0, 256.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::Block {
                name: Some("door_right".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(64.0, -64.0, 0.0),
                    max: PositionSpec::absolute(192.0, 64.0, 256.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::Block {
                name: Some("door_lintel".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-64.0, -64.0, 128.0),
                    max: PositionSpec::absolute(64.0, 64.0, 256.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
        ])
        .expect("create 3-brush doorway blockout");
    assert_eq!(out.created_ids.len(), 3);
    out.created_ids
}

#[test]
fn rest_chrome_de_en_all_tabs_build_card_ctrl_k_and_mutual_exclusion() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (lang, s1, s2, s3) in [
        (
            Lang::De,
            "Eigene Modelle & Texturen",
            ".glb zu .mprefab (StudioMDL)",
            "PBR & $ssbump Textur-Importer",
        ),
        (
            Lang::En,
            "Own Models & Textures",
            ".glb to .mprefab (StudioMDL)",
            "PBR & $ssbump Material Importer",
        ),
    ] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_invariants(&h, "rest");

        h.state_mut().0.ui_state.dock_tab = DockTab::World;

        h.state_mut().0.ui_state.settings.show_advanced = true;
        h.run_steps(2);
        assert!(
            h.query_by_label(s1).is_some(),
            "missing World dock launcher card"
        );
        h.state_mut().0.ui_state.dock_tab = DockTab::Build;

        // Open sheet without triggering filesystem scan on default cwd in invariant check.
        a71a_mut(&mut h).initial_scan_done = true;
        act71a(&mut h, UiAction71a::ToggleAssets71aSheet);
        h.run_steps(2);
        assert_invariants(&h, "tab_mprefab");

        a71a_mut(&mut h).tab = Assets71aTab::GlbStudioMdl;
        h.run_steps(2);
        assert_invariants(&h, "tab_glb");

        a71a_mut(&mut h).tab = Assets71aTab::PbrBrush;
        h.run_steps(2);
        assert_invariants(&h, "tab_pbr");

        a71a_mut(&mut h).open = false;
        assert_search_hit(&mut h, "mprefab", s1);
        assert_search_hit(&mut h, "studiomdl", s2);
        assert_search_hit(&mut h, "ssbump", s3);
    }

    // Mutual exclusion across sibling sheets + Escape dismissal.
    let mut h = make_harness(Session::new_in_memory(), Lang::De);
    a71a_mut(&mut h).initial_scan_done = true;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action52(UiAction52::ToggleLandscapeSheet));
    act71a(&mut h, UiAction71a::ToggleAssets71aSheet);
    assert!(a71a(&h).open && !h.state().0.ui_state.terrain_sculpt.landscape.open);
    for act in [
        UiAction::Action53(UiAction53::ToggleDressingSheet),
        UiAction::Action61b(UiAction61b::ToggleEmpiresSheet),
        UiAction::Action62(UiAction62::ToggleTacticsSheet),
        UiAction::Action63a(UiAction63a::ToggleReleaseSheet),
        UiAction::Action63b(UiAction63b::ToggleWorld63bSheet),
    ] {
        h.state_mut().0.execute_ui_action(act);
        assert!(!a71a(&h).open);
        act71a(&mut h, UiAction71a::ToggleAssets71aSheet);
        assert!(a71a(&h).open);
    }
    h.run_steps(2);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!a71a(&h).open);
}

#[test]
fn mprefab_scan_place_stale_hot_reload_and_doorway_vis_sealer_undo() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let proj_dir = unique_temp_dir("mprefab");
    let lib_dir = proj_dir.join("mprefabs");
    fs::create_dir_all(&lib_dir).unwrap();
    let bundle_path = lib_dir.join("door_gate_01.mprefab");
    write_synthetic_mprefab(&bundle_path, "door_gate_01", "sha_v1_aaa", 1);

    let mut sess = Session::new_in(&proj_dir).expect("create temp project");
    let doorway_ids = create_doorway_blockout(&mut sess);

    let mut h = make_harness(sess, Lang::De);
    a71a_mut(&mut h).initial_scan_done = true;
    a71a_mut(&mut h).open = true;

    // 1. Scan library -> select -> place -> Undo/Redo.
    h.state_mut()
        .0
        .spawn_scan_mprefab_library_71a(Some(lib_dir.clone()));
    wait_workers(&mut h);
    assert!(matches!(
        a71a(&h).status,
        Assets71aWorkerStatus::Done { .. }
    ));
    assert_eq!(a71a(&h).library_entries.len(), 1);

    act71a(&mut h, UiAction71a::SelectMprefab(0));
    act71a(&mut h, UiAction71a::PlaceSelectedMprefab);
    wait_workers(&mut h);
    assert!(matches!(
        a71a(&h).status,
        Assets71aWorkerStatus::Done { .. }
    ));
    let v1_sha = {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let sha = s
            .map()
            .entities
            .iter()
            .find(|e| {
                e.classname == "prop_static"
                    && e.properties.get(MPREFAB_ID_KEY).map(String::as_str) == Some("door_gate_01")
            })
            .and_then(|e| e.properties.get(MPREFAB_SHA256_KEY).cloned())
            .expect("expected placed v1 prop_static with digest");
        assert!(sha.starts_with("b3:"), "expected b3: digest, got {sha}");
        s.undo().unwrap();
        assert!(
            !s.map()
                .entities
                .iter()
                .any(|e| e.classname == "prop_static")
        );
        s.redo().unwrap();
        assert!(
            s.map()
                .entities
                .iter()
                .any(|e| e.classname == "prop_static")
        );
        sha
    };

    // 2. Mutate bundle to v2 -> re-scan -> amber UPDATE badge -> Hot-Reload -> Undo reverts.
    write_synthetic_mprefab(&bundle_path, "door_gate_01", "sha_v2_bbb", 2);
    act71a(&mut h, UiAction71a::ScanMprefabLibrary);
    wait_workers(&mut h);
    assert_eq!(a71a(&h).stale_hits.len(), 1);
    h.run_steps(2);
    assert!(
        h.query_by_label_contains("door_gate_01 UPDATE").is_some(),
        "missing amber UPDATE badge for stale .mprefab"
    );
    act71a(&mut h, UiAction71a::HotReloadAllStale);
    wait_workers(&mut h);
    assert!(a71a(&h).stale_hits.is_empty());
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let v2_sha = s
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "prop_static")
            .and_then(|e| e.properties.get(MPREFAB_SHA256_KEY).cloned())
            .expect("expected hot-reloaded v2 prop_static");
        assert!(v2_sha.starts_with("b3:") && v2_sha != v1_sha);
        s.undo().unwrap();
        assert!(s.map().entities.iter().any(|e| {
            e.classname == "prop_static"
                && e.properties.get(MPREFAB_SHA256_KEY).map(String::as_str) == Some(v1_sha.as_str())
        }));
        // Remove standalone placed instance before doorway replacement check.
        s.undo().unwrap();
    }

    // 3. Replace 3-brush doorway blockout with 16-HU VIS-Sealer -> opening preserved + Undo!
    h.state_mut()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(doorway_ids.clone());
    a71a_mut(&mut h).sealer_mode = BlockoutSealerMode::WorldspawnVisNodraw;
    a71a_mut(&mut h).sealer_inset_hu = 16.0;
    act71a(&mut h, UiAction71a::ReplaceSelectedBlockout);
    wait_workers(&mut h);
    assert!(matches!(
        a71a(&h).status,
        Assets71aWorkerStatus::Done { .. }
    ));
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let m = s.map();
        let prop = m
            .entities
            .iter()
            .find(|e| e.classname == "prop_static")
            .expect("doorway replacement prop_static");
        assert_eq!(prop.origin().unwrap().to_array(), [0.0, 0.0, 0.0]);
        let sealers: Vec<_> = m
            .blocks
            .iter()
            .filter(|b| {
                b.editor_meta
                    .as_ref()
                    .and_then(|em| em.extra_properties.get(MPREFAB_ROLE_KEY))
                    .map(String::as_str)
                    == Some(MPREFAB_ROLE_VIS_SEALER)
            })
            .collect();
        assert!(!sealers.is_empty(), "expected 16-HU nodraw VIS sealers");
        for sb in &sealers {
            assert!(sb.faces.iter().all(|f| f.material == "TOOLS/TOOLSNODRAW"));
            let bb = sb.bounds().unwrap();
            let blocks_opening = bb.min.x < 16.0 && bb.max.x > -16.0 && bb.min.z < 96.0;
            assert!(
                !blocks_opening,
                "VIS sealer must preserve doorway opening: {bb:?}"
            );
        }
        s.undo().unwrap();
        let ids: BTreeSet<&str> = s.map().blocks.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(
            ids,
            doorway_ids.iter().map(String::as_str).collect(),
            "Undo must restore original 3-brush doorway"
        );
    }

    let _ = fs::remove_dir_all(&proj_dir);
}

#[test]
fn blockout_glb_export_inspect_compile_and_pbr_ssbump_custom_badge() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let proj_dir = unique_temp_dir("glb_pbr");
    let mut sess = Session::new_in(&proj_dir).expect("create temp project");
    let doorway_ids = create_doorway_blockout(&mut sess);
    sess.set_selection(doorway_ids.clone());

    let mut h = make_harness(sess, Lang::De);
    a71a_mut(&mut h).initial_scan_done = true;

    // 1. Export doorway blockout -> .glb -> inspect (3-way VPhysics passes!).
    let glb_path = proj_dir.join("exports").join("door_gate.glb");
    h.state_mut()
        .0
        .spawn_export_blockout_glb_71a(glb_path.clone());
    wait_workers(&mut h);
    assert!(glb_path.is_file(), "exported .glb missing");

    h.state_mut().0.spawn_inspect_glb_path_71a(glb_path.clone());
    wait_workers(&mut h);
    let rep = a71a(&h)
        .glb_inspection
        .as_ref()
        .expect("glb inspection report");
    assert!(
        rep.collision_ok(),
        "3-way VPhysics must pass: {:?}",
        rep.collision_error
    );
    assert_eq!(rep.collision.as_ref().unwrap().solid_count, 3);

    // 2. When studiomdl++ is installed, compile .glb -> .mprefab via UI worker too!
    act71a(&mut h, UiAction71a::ScanMprefabLibrary);
    wait_workers(&mut h);
    if a71a(&h).studiomdl_label.is_some() {
        let out_mp = proj_dir.join("mprefabs").join("door_gate_compiled.mprefab");
        h.state_mut()
            .0
            .spawn_compile_glb_path_71a(glb_path.clone(), out_mp.clone());
        wait_workers(&mut h);
        assert!(
            matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
            "compile failed: {:?}",
            a71a(&h).status
        );
        assert!(out_mp.is_file());
        assert!(a71a(&h).last_compiled_glb.is_some());
    }

    // 3. Build PBR Valve 3-Basis $ssbump brush material -> apply -> CUSTOM badge visible!
    let tex_dir = proj_dir.join("tex");
    fs::create_dir_all(&tex_dir).unwrap();
    let albedo = tex_dir.join("brick_albedo.ppm");
    let height = tex_dir.join("brick_height.ppm");
    write_ppm_p6(&albedo, 16, 16, |x, y| {
        if (x + y) % 2 == 0 {
            [170, 96, 72]
        } else {
            [145, 82, 60]
        }
    });
    write_ppm_p6(&height, 16, 16, |x, y| {
        let v = if x % 4 == 0 || y % 4 == 0 { 80 } else { 200 };
        [v, v, v]
    });

    let slug = format!("brick71a_{}", std::process::id());
    let expected_mat = format!("omni_pbr/{slug}");
    {
        let st = a71a_mut(&mut h);
        st.pbr_slug = slug.clone();
        st.pbr_bump_mode = BrushBumpMode::ValveSsbump;
        st.pbr_max_res = 512;
        st.pbr_albedo_path = Some(albedo);
        st.pbr_height_path = Some(height);
    }
    act71a(&mut h, UiAction71a::BuildPbrBrushMaterial);
    wait_workers(&mut h);
    assert!(
        matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
        "PBR build failed: {:?}",
        a71a(&h).status
    );
    let vmt_path = proj_dir
        .join(".omni_assets/game/materials/omni_pbr")
        .join(format!("{slug}.vmt"));
    let vmt_text = fs::read_to_string(&vmt_path).expect("read generated vmt");
    assert!(
        vmt_text.contains("\"$ssbump\" \"1\""),
        "missing $ssbump in VMT: {vmt_text}"
    );
    assert!(global_asset_catalog().is_custom_brush_material(&expected_mat));

    act71a(&mut h, UiAction71a::ApplyPbrMaterialToSelection);
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let blk = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == doorway_ids[0])
            .unwrap();
        assert!(
            blk.faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case(&expected_mat))
        );
    }

    h.state_mut().0.ui_state.dock_tab = DockTab::Build;
    h.state_mut().0.ui_state.tool = ToolKind::Block;
    h.state_mut().0.ui_state.material_query = slug;
    h.run_steps(2);
    assert!(
        h.query_by_label_contains(&format!("{expected_mat} CUSTOM"))
            .is_some(),
        "material picker must render CUSTOM badge for `{expected_mat}`"
    );

    let _ = fs::remove_dir_all(&proj_dir);
}
