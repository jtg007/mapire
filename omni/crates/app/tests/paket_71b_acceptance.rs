//! Paket 7.1b Acceptance Suite (`omni-app`):
//! - DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit
//!   labels, fits `1280x720`) on closed chrome + Tab 4 (`Bake & Scale`) empty & populated, plus
//!   `Ctrl+K` Quick Search hits for `"propper"` and `"true-scale"`.
//! - End-to-end UI worker flows (serialized under `CATALOG_LOCK`):
//!   1. 3-brush doorway arch -> `BakeSelectedBrushesToProp` -> 1 `prop_static`
//!      (`_omni_propper_id`, `models/omni_propper/...`) -> `UnbakeSelectedPropToBrushes` ->
//!      3 editable brushes restored -> Undo/Redo restores cleanly.
//!   2. Baked `prop_static` -> `scale_target = 1.45` -> `BakeSelectedPropTrueScale` ->
//!      `model = "models/mapire_scaled/..."`, `modelscale` removed, `_omni_scale_source_model` set
//!      -> `ResetSelectedPropScale` -> original 1:1 model restored.
//!   3. Two `prop_static`s with `modelscale = "1.35"` -> `BakeAllScaledProps` -> BOTH updated to
//!      the exact same deduplicated `models/mapire_scaled/...` path and `modelscale` removed.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    Assets71aState, Assets71aTab, Assets71aWorkerStatus, Lang, StudioHost, UiAction, UiAction71a,
    UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_MODEL_ROOT_POSIX,
    PositionSpec, SCALE_CACHE_KEY_PROP, SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY,
    SCALED_MODEL_ROOT_POSIX, Session, discover_empires_game_dir, discover_studiomdl_summary,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
static CATALOG_LOCK: Mutex<()> = Mutex::new(());
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("omni_71b_app_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn a71a<'a>(h: &'a Harness<'_, HostState>) -> &'a Assets71aState {
    &h.state().0.ui_state.studio_42b.assets_71a
}

fn a71a_mut<'a>(h: &'a mut Harness<'_, HostState>) -> &'a mut Assets71aState {
    &mut h.state_mut().0.ui_state.studio_42b.assets_71a
}

fn act71a(h: &mut Harness<'_, HostState>, a: UiAction71a) {
    h.state_mut().0.execute_ui_action(UiAction::Action71a(a));
}

fn wait_workers(h: &mut Harness<'_, HostState>) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while matches!(a71a(h).status, Assets71aWorkerStatus::Running { .. })
        && Instant::now() < deadline
    {
        h.state_mut().0.poll_external_updates();
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        !matches!(a71a(h).status, Assets71aWorkerStatus::Running { .. }),
        "7.1b worker timeout"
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
                        "vp_71b",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str, allow_right_inspector_scroll: bool) {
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
                let in_scrolled_inspector = allow_right_inspector_scroll && r.min.x >= 960.0;
                assert!(
                    r.min.x >= -1.0
                        && r.max.x <= 1281.0
                        && (in_scrolled_inspector || (r.min.y >= -1.0 && r.max.y <= 721.0)),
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

fn create_doorway_arch(sess: &mut Session) -> Vec<String> {
    let out = sess
        .apply(&[
            Command::Block {
                name: Some("pier_left".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-192.0, -64.0, 0.0),
                    max: PositionSpec::absolute(-64.0, 64.0, 192.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
            Command::Block {
                name: Some("pier_right".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(64.0, -64.0, 0.0),
                    max: PositionSpec::absolute(192.0, 64.0, 192.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
            Command::Block {
                name: Some("lintel".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-192.0, -64.0, 192.0),
                    max: PositionSpec::absolute(192.0, 64.0, 256.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
        ])
        .expect("create 3-brush doorway arch");
    assert_eq!(out.created_ids.len(), 3);
    out.created_ids
}

#[test]
fn bake_scale_tab_invariants_de_en_and_ctrl_k() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (lang, propper_lbl, scale_lbl) in [
        (
            Lang::De,
            "Brushes -> prop_static backen (Propper++ & Scale)",
            "True-Scale .mdl/.phy Rebake (Stock VPK & Custom)",
        ),
        (
            Lang::En,
            "Bake Brushes to prop_static (Propper++ & Scale)",
            "True-Scale .mdl/.phy Rebake (Stock VPK & Custom)",
        ),
    ] {
        let mut sess = Session::new_in_memory();
        let props = BTreeMap::from([
            (
                "model".to_owned(),
                "models/omni_propper/door_abc123/door_abc123.mdl".to_owned(),
            ),
            (PROPPER_ID_KEY.to_owned(), "door_abc123".to_owned()),
            (PROPPER_BRUSH_COUNT_KEY.to_owned(), "3".to_owned()),
            ("modelscale".to_owned(), "1.35".to_owned()),
        ]);
        let ent = sess
            .apply(&[Command::Object {
                name: Some("propper_ui_test".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
                properties: props,
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            }])
            .expect("insert prop_static");

        let mut h = make_harness(sess, lang);
        h.run_steps(2);
        assert_invariants(&h, "rest", false);

        a71a_mut(&mut h).initial_scan_done = true;
        act71a(
            &mut h,
            UiAction71a::OpenAssets71aTab(Assets71aTab::BakeScale),
        );
        h.run_steps(2);
        assert_invariants(&h, "tab_bake_scale_empty", false);

        h.state_mut()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .set_selection(ent.created_ids);
        h.run_steps(2);
        assert_invariants(&h, "tab_bake_scale_selected", true);

        a71a_mut(&mut h).open = false;
        assert_search_hit(&mut h, "propper", propper_lbl);
        assert_search_hit(&mut h, "true-scale", scale_lbl);
    }
}

#[test]
fn end_to_end_propper_bake_unbake_and_true_scale_ui_workers() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let game_dir = discover_empires_game_dir();
    if discover_studiomdl_summary(game_dir.as_deref()).is_none() {
        eprintln!(
            "SKIP end_to_end_propper_bake_unbake_and_true_scale_ui_workers: studiomdl++ missing"
        );
        return;
    }

    let tmp = TempDir::new("e2e");
    let proj_dir = tmp.path().join("proj_71b.mapire");
    let mut sess = Session::new_in(&proj_dir).expect("create temp project");
    let arch_ids = create_doorway_arch(&mut sess);
    sess.set_selection(arch_ids);

    let mut h = make_harness(sess, Lang::De);
    a71a_mut(&mut h).initial_scan_done = true;
    a71a_mut(&mut h).open = true;
    a71a_mut(&mut h).tab = Assets71aTab::BakeScale;
    a71a_mut(&mut h).propper_name = "door_arch_71b".to_owned();

    // 1. Propper++ bake 3 brushes -> 1 prop_static.
    act71a(&mut h, UiAction71a::BakeSelectedBrushesToProp);
    wait_workers(&mut h);
    assert!(
        matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
        "Propper++ bake failed: {:?}",
        a71a(&h).status
    );
    let (baked_ent_id, original_propper_model) = {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        assert!(s.map().blocks.is_empty(), "3 brushes must be replaced");
        let props: Vec<_> = s
            .map()
            .entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case("prop_static"))
            .collect();
        assert_eq!(props.len(), 1);
        let ent = props[0];
        assert!(ent.properties.contains_key(PROPPER_ID_KEY));
        let model = ent.properties.get("model").cloned().unwrap_or_default();
        assert!(
            model.starts_with(&format!("{PROPPER_MODEL_ROOT_POSIX}/")),
            "unexpected Propper++ model path: {model}"
        );
        (ent.id.clone(), model)
    };
    assert_eq!(
        a71a(&h).last_propper_model.as_deref(),
        Some(original_propper_model.as_str())
    );

    // 2. Unbake -> 3 editable brushes restored -> Undo/Redo restores cleanly.
    act71a(&mut h, UiAction71a::UnbakeSelectedPropToBrushes);
    wait_workers(&mut h);
    assert!(
        matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
        "Propper++ unbake failed: {:?}",
        a71a(&h).status
    );
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        assert_eq!(s.map().blocks.len(), 3);
        assert!(s.map().entities.is_empty());

        s.undo().expect("undo unbake");
        assert!(s.map().blocks.is_empty());
        assert_eq!(s.map().entities.len(), 1);

        s.redo().expect("redo unbake");
        assert_eq!(s.map().blocks.len(), 3);
        assert!(s.map().entities.is_empty());

        // Return to baked prop_static for True-Scale rebake tests.
        s.undo().expect("undo back to baked prop");
        assert_eq!(s.map().entities.len(), 1);
        s.set_selection(vec![baked_ent_id.clone()]);
    }

    // 3. True-Scale 1.45x bake -> Reset back to 1:1.
    a71a_mut(&mut h).scale_target = 1.45;
    act71a(&mut h, UiAction71a::BakeSelectedPropTrueScale);
    wait_workers(&mut h);
    assert!(
        matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
        "True-Scale 1.45x bake failed: {:?}",
        a71a(&h).status
    );
    let scaled_prefix = format!("{SCALED_MODEL_ROOT_POSIX}/");
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let ent = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == baked_ent_id)
            .expect("baked prop present");
        let model = ent.properties.get("model").cloned().unwrap_or_default();
        assert!(
            model.starts_with(&scaled_prefix),
            "expected scaled model path, got `{model}`"
        );
        assert!(!ent.properties.contains_key("modelscale"));
        assert!(!ent.properties.contains_key("uniformscale"));
        assert_eq!(
            ent.properties
                .get(SCALE_SOURCE_MODEL_KEY)
                .map(String::as_str),
            Some(original_propper_model.as_str())
        );
    }

    act71a(&mut h, UiAction71a::ResetSelectedPropScale);
    assert!(matches!(
        a71a(&h).status,
        Assets71aWorkerStatus::Done { .. }
    ));
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let ent = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == baked_ent_id)
            .expect("reset prop present");
        assert_eq!(
            ent.properties.get("model").map(String::as_str),
            Some(original_propper_model.as_str())
        );
        assert!(!ent.properties.contains_key(SCALE_SOURCE_MODEL_KEY));
        assert!(!ent.properties.contains_key(SCALE_FACTOR_KEY));
        assert!(!ent.properties.contains_key(SCALE_CACHE_KEY_PROP));
    }

    // 4. Two prop_statics with modelscale="1.35" -> deduplicated batch bake.
    let second_id = {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let out = s
            .apply(&[
                Command::Set {
                    target: baked_ent_id.clone(),
                    properties: BTreeMap::from([("modelscale".to_owned(), "1.35".to_owned())]),
                    remove: Vec::new(),
                },
                Command::Object {
                    name: Some("propper_clone".to_owned()),
                    classname: "prop_static".to_owned(),
                    origin: Some(PositionSpec::absolute(512.0, 0.0, 0.0)),
                    properties: BTreeMap::from([
                        ("model".to_owned(), original_propper_model.clone()),
                        ("modelscale".to_owned(), "1.35".to_owned()),
                    ]),
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                },
            ])
            .expect("set 1.35x on 2 prop_statics");
        out.created_ids[0].clone()
    };

    act71a(&mut h, UiAction71a::BakeAllScaledProps);
    wait_workers(&mut h);
    assert!(
        matches!(a71a(&h).status, Assets71aWorkerStatus::Done { .. }),
        "Batch True-Scale bake failed: {:?}",
        a71a(&h).status
    );
    {
        let arc = h.state().0.backend().session();
        let s = arc.lock().unwrap();
        let e1 = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == baked_ent_id)
            .unwrap();
        let e2 = s.map().entities.iter().find(|e| e.id == second_id).unwrap();
        let m1 = e1.properties.get("model").cloned().unwrap_or_default();
        let m2 = e2.properties.get("model").cloned().unwrap_or_default();
        assert!(m1.starts_with(&scaled_prefix), "unexpected m1 `{m1}`");
        assert_eq!(m1, m2, "identical props must share one deduplicated model");
        assert!(!e1.properties.contains_key("modelscale"));
        assert!(!e2.properties.contains_key("modelscale"));
    }
}
