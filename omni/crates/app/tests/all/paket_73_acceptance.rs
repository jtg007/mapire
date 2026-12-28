//! Paket 7.3 Acceptance Suite (`omni-app`):
//! - DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit
//!   labels, fits `1280x720`) on closed chrome + all 3 tabs of `"BSP-Rescue, Rebase & Server"`.
//! - Welt dock launcher card, `Ctrl+K` Quick Search entries, mutual exclusion + Escape.
//! - End-to-end UI worker flows:
//!   1. Dirty map (Power-4 disp, banned prop, rockcliff skin 0, `farz -1`, divided `sky_camera`)
//!      -> `spawn_analyze_rescue_73` -> `exec_apply_bsp_rescue_73` -> 0 findings -> Undo exact hash.
//!   2. Power-3 disp + `info_overlay` (`BasisOrigin`) + Cordon + `CameraBookmark`
//!      -> `exec_apply_smart_rebase_73` shifts map, `CameraBookmark`, and viewport camera -> Undo!
//!   3. Synthetic `.nav` (+ real `con_district402.nav` if present) -> `spawn_verify_nav_73` +
//!      `spawn_deploy_server_73`.
//!   4. Sealed Power-3 disp room compiled via `vbsp++` -> `spawn_rescue_map_73` -> auto-rescue!

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    DockTab, Lang, RebaseModeChoice, Rescue73State, Rescue73Tab, Rescue73WorkerStatus, StudioHost,
    UiAction, UiAction52, UiAction53, UiAction61b, UiAction62, UiAction63a, UiAction63b,
    UiAction71a, UiAction73, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    CameraBookmark, Command, DisplacementGrid, PlayRequest, Session, canonical_map_hash,
    format_dispinfo_vmf,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
use crate::CATALOG_LOCK;
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn r73<'a>(h: &'a Harness<'_, HostState>) -> &'a Rescue73State {
    &h.state().0.ui_state.studio_42b.rescue_73
}

fn r73_mut<'a>(h: &'a mut Harness<'_, HostState>) -> &'a mut Rescue73State {
    &mut h.state_mut().0.ui_state.studio_42b.rescue_73
}

fn wait_workers(h: &mut Harness<'_, HostState>) {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        h.state_mut().0.poll_external_updates();
        if !r73(h).is_busy() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "7.3 worker timeout: status={:?}",
            r73(h).status
        );
        std::thread::sleep(Duration::from_millis(15));
    }
}

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_73",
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

fn act73(h: &mut Harness<'_, HostState>, a: UiAction73) {
    h.state_mut().0.execute_ui_action(UiAction::Action73(a));
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_73_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn box_sides_vmf(
    base_id: u32,
    lo: [f64; 3],
    hi: [f64; 3],
    mat: &str,
    disp: Option<&str>,
) -> String {
    let ([x0, y0, z0], [x1, y1, z1]) = (lo, hi);
    let planes = [
        (
            format!("({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})"),
            disp,
        ),
        (
            format!("({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})"),
            None,
        ),
        (
            format!("({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})"),
            None,
        ),
        (
            format!("({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})"),
            None,
        ),
        (
            format!("({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})"),
            None,
        ),
        (
            format!("({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})"),
            None,
        ),
    ];
    let mut s = String::new();
    for (i, (p, d)) in planes.iter().enumerate() {
        let id = base_id + i as u32;
        s.push_str(&format!("\t\tside\n\t\t{{\n\t\t\t\"id\" \"{id}\"\n\t\t\t\"plane\" \"{p}\"\n\t\t\t\"material\" \"{mat}\"\n\t\t\t\"uaxis\" \"[1 0 0 0] 0.25\"\n\t\t\t\"vaxis\" \"[0 -1 0 0] 0.25\"\n\t\t\t\"rotation\" \"0\"\n\t\t\t\"lightmapscale\" \"16\"\n\t\t\t\"smoothing_groups\" \"0\"\n"));
        if let Some(txt) = d {
            s.push_str(txt);
            s.push('\n');
        }
        s.push_str("\t\t}\n");
    }
    s
}

type SolidSpec<'a> = ([f64; 3], [f64; 3], &'a str, Option<&'a str>);

fn write_vmf_solid_world(path: &PathBuf, solids: &[SolidSpec<'_>], ents: &str) {
    let mut vmf = String::from(
        "world\n{\n\t\"id\" \"1\"\n\t\"mapversion\" \"1\"\n\t\"classname\" \"worldspawn\"\n",
    );
    for (i, &(lo, hi, mat, disp)) in solids.iter().enumerate() {
        let sides = box_sides_vmf((i as u32 + 1) * 10, lo, hi, mat, disp);
        vmf.push_str(&format!(
            "\tsolid\n\t{{\n\t\t\"id\" \"{}\"\n{sides}\t}}\n",
            i + 2
        ));
    }
    vmf.push_str("}\n");
    vmf.push_str(ents);
    fs::write(path, vmf).expect("write vmf");
}

fn write_dirty_vmf(path: &PathBuf) {
    let d = format_dispinfo_vmf(&DisplacementGrid::flat(4, [0.0, 0.0, 0.0]).unwrap());
    let solids = [
        (
            [0.0, 0.0, -32.0],
            [512.0, 512.0, 0.0],
            "DEV/DEV_MEASUREGENERIC01B",
            Some(d.as_str()),
        ),
        (
            [64.0, 64.0, 0.0],
            [64.5, 64.5, 0.5],
            "DEV/DEV_MEASUREWALL01A",
            None,
        ),
    ];
    let ents = "entity\n{\n\t\"id\" \"100\"\n\t\"classname\" \"prop_static\"\n\t\"model\" \"models/props_foliage/lighttree04a.mdl\"\n\t\"origin\" \"128 128 0\"\n}\n\
entity\n{\n\t\"id\" \"101\"\n\t\"classname\" \"prop_static\"\n\t\"model\" \"models/nature/rockcliff_cluster01a.mdl\"\n\t\"skin\" \"0\"\n\t\"origin\" \"256 256 0\"\n}\n\
entity\n{\n\t\"id\" \"102\"\n\t\"classname\" \"env_fog_controller\"\n\t\"fogenable\" \"0\"\n\t\"spawnflags\" \"0\"\n\t\"farz\" \"-1\"\n\t\"fogstart\" \"4096\"\n\t\"fogend\" \"24576\"\n\t\"fogcolor\" \"180 200 220\"\n}\n\
entity\n{\n\t\"id\" \"103\"\n\t\"classname\" \"sky_camera\"\n\t\"scale\" \"16\"\n\t\"fogenable\" \"1\"\n\t\"fogstart\" \"256\"\n\t\"fogend\" \"1536\"\n\t\"fogcolor\" \"0 0 0\"\n}\n\
entity\n{\n\t\"id\" \"104\"\n\t\"classname\" \"emp_info_player_imp\"\n\t\"origin\" \"192 192 -8\"\n}\n";
    write_vmf_solid_world(path, &solids, ents);
}

fn write_rebase_vmf(path: &PathBuf) {
    let d = format_dispinfo_vmf(&DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).unwrap());
    let solids = [(
        [0.0, 0.0, -32.0],
        [512.0, 512.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
        Some(d.as_str()),
    )];
    let ents = "entity\n{\n\t\"id\" \"50\"\n\t\"classname\" \"info_overlay\"\n\t\"origin\" \"128 64 32\"\n\t\"BasisOrigin\" \"128 64 32\"\n\t\"sides\" \"10\"\n}\n";
    write_vmf_solid_world(path, &solids, ents);
}

fn write_sealed_disp_vmf(path: &PathBuf) {
    let d = format_dispinfo_vmf(&DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).unwrap());
    let (w, s, f) = (
        "DEV/DEV_MEASUREWALL01A",
        "TOOLS/TOOLSSKYBOX",
        "DEV/DEV_MEASUREGENERIC01B",
    );
    let solids = [
        ([-32.0, -32.0, -96.0], [544.0, 544.0, -64.0], w, None),
        ([-32.0, -32.0, 256.0], [544.0, 544.0, 288.0], s, None),
        ([-32.0, -32.0, -64.0], [0.0, 544.0, 256.0], w, None),
        ([512.0, -32.0, -64.0], [544.0, 544.0, 256.0], w, None),
        ([0.0, -32.0, -64.0], [512.0, 0.0, 256.0], w, None),
        ([0.0, 512.0, -64.0], [512.0, 544.0, 256.0], w, None),
        ([0.0, 0.0, -32.0], [512.0, 512.0, 0.0], f, Some(d.as_str())),
    ];
    let ents = "entity\n{\n\t\"id\" \"90\"\n\t\"classname\" \"light_environment\"\n\t\"origin\" \"64 64 128\"\n\t\"angles\" \"-45 30 0\"\n\t\"_light\" \"255 245 220 200\"\n}\n\
entity\n{\n\t\"id\" \"91\"\n\t\"classname\" \"env_fog_controller\"\n\t\"fogenable\" \"1\"\n\t\"spawnflags\" \"1\"\n\t\"farz\" \"49152\"\n\t\"fogstart\" \"2048\"\n\t\"fogend\" \"16384\"\n\t\"fogcolor\" \"180 200 220\"\n}\n\
entity\n{\n\t\"id\" \"92\"\n\t\"classname\" \"emp_info_player_imp\"\n\t\"origin\" \"128 128 16\"\n}\n";
    write_vmf_solid_world(path, &solids, ents);
}

fn push_nav_area(buf: &mut Vec<u8>, id: u32, nw: [f32; 3], se: [f32; 3], dirs: [&[u32]; 4]) {
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for c in nw.into_iter().chain(se) {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&nw[2].to_le_bytes());
    buf.extend_from_slice(&se[2].to_le_bytes());
    for links in dirs {
        buf.extend_from_slice(&(links.len() as u32).to_le_bytes());
        for &t in links {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    buf.push(0);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&[0u8; 8 + 8 + 16 + 4 + 4]);
}

#[test]
fn rescue_73_invariants_de_en_all_tabs_ctrl_k_and_mutual_exclusion() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (lang, s1, s2, s3) in [
        (
            Lang::De,
            "Alte Karte retten (.bsp)",
            "Hammer++ Smart Rebase",
            ".nav-Prüfer & Server/Bot-Smoke",
        ),
        (
            Lang::En,
            "Rescue an Old Map (.bsp)",
            "Hammer++ Smart Rebase",
            ".nav Verifier & Server/Bot Smoke",
        ),
    ] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_invariants(&h, "rest");

        h.state_mut().0.ui_state.dock_tab = DockTab::World;

        h.state_mut().0.ui_state.settings.show_advanced = true;
        h.run_steps(2);
        assert!(
            h.query_by_label(if lang == Lang::De {
                "Karte retten"
            } else {
                "Map Rescue"
            })
            .is_some(),
            "missing World dock launcher card"
        );
        h.state_mut().0.ui_state.dock_tab = DockTab::Build;

        r73_mut(&mut h).server_checked = true;
        act73(&mut h, UiAction73::ToggleRescue73Sheet);
        h.run_steps(2);
        assert_invariants(&h, "tab_bsp_rescue");

        r73_mut(&mut h).tab = Rescue73Tab::SmartRebase;
        h.run_steps(2);
        assert_invariants(&h, "tab_smart_rebase");

        r73_mut(&mut h).tab = Rescue73Tab::NavServer;
        h.run_steps(2);
        assert_invariants(&h, "tab_nav_server");

        r73_mut(&mut h).open = false;
        assert_search_hit(&mut h, "rescue", s1);
        assert_search_hit(&mut h, "rebase", s2);
        assert_search_hit(&mut h, "srcds", s3);
    }

    let mut h = make_harness(Session::new_in_memory(), Lang::De);
    r73_mut(&mut h).server_checked = true;
    for act in [
        UiAction::Action52(UiAction52::ToggleLandscapeSheet),
        UiAction::Action53(UiAction53::ToggleDressingSheet),
        UiAction::Action61b(UiAction61b::ToggleEmpiresSheet),
        UiAction::Action62(UiAction62::ToggleTacticsSheet),
        UiAction::Action63a(UiAction63a::ToggleReleaseSheet),
        UiAction::Action63b(UiAction63b::ToggleWorld63bSheet),
        UiAction::Action71a(UiAction71a::ToggleAssets71aSheet),
    ] {
        act73(&mut h, UiAction73::ToggleRescue73Sheet);
        assert!(r73(&h).open);
        h.state_mut().0.execute_ui_action(act);
        assert!(!r73(&h).open, "sibling sheet must close rescue_73");
    }
    act73(&mut h, UiAction73::ToggleRescue73Sheet);
    assert!(r73(&h).open);
    h.run_steps(2);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!r73(&h).open, "Esc must close rescue_73 sheet");
}

#[test]
fn end_to_end_bsp_rescue_smart_rebase_camera_sync_nav_and_decompile() {
    let _catalog_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = unique_temp_dir("e2e");

    // 1. Dirty map -> analyze -> 1-Click BSP-Rescue -> 0 findings -> Undo exact hash.
    let dirty_vmf = dir.join("dirty.vmf");
    write_dirty_vmf(&dirty_vmf);
    let dirty_sess = Session::import_vmf(&dirty_vmf).expect("import dirty vmf");
    let before_rescue_hash = canonical_map_hash(dirty_sess.map());
    let mut h = make_harness(dirty_sess, Lang::De);
    r73_mut(&mut h).server_checked = true;
    h.state_mut().0.spawn_analyze_rescue_73();
    wait_workers(&mut h);
    let rep = r73(&h).rescue_report.as_ref().expect("rescue report");
    assert!(rep.findings.len() >= 5, "{:?}", rep.findings);
    assert!(rep.power4_count >= 1);
    h.state_mut().0.exec_apply_bsp_rescue_73();
    wait_workers(&mut h);
    assert!(matches!(r73(&h).status, Rescue73WorkerStatus::Done { .. }));
    assert!(
        r73(&h).rescue_report.as_ref().unwrap().findings.is_empty(),
        "{:?}",
        r73(&h).rescue_report
    );
    {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        s.undo().unwrap();
        assert_eq!(canonical_map_hash(s.map()), before_rescue_hash);
    }

    // 2. Smart Rebase -> shifts map, info_overlay.BasisOrigin, Cordon, CameraBookmark, AND 3D cam.
    let rebase_vmf = dir.join("rebase.vmf");
    write_rebase_vmf(&rebase_vmf);
    let mut rb_sess = Session::import_vmf(&rebase_vmf).expect("import rebase vmf");
    rb_sess
        .apply(&[Command::SetCordon {
            active: true,
            min: Some([0.0, 0.0, -64.0]),
            max: Some([512.0, 512.0, 256.0]),
        }])
        .unwrap();
    rb_sess.add_camera_bookmark(CameraBookmark {
        name: "Mid".into(),
        position: [100.0, 200.0, 300.0],
        yaw_deg: 0.0,
        pitch_deg: 0.0,
    });
    let before_rb_hash = canonical_map_hash(rb_sess.map());
    let mut hr = make_harness(rb_sess, Lang::De);
    r73_mut(&mut hr).rebase_mode = RebaseModeChoice::ManualDelta;
    let delta = [1024.0, -512.0, 256.0];
    r73_mut(&mut hr).rebase_manual_delta = delta;
    let cam_before = hr.state().0.cameras.perspective.position;
    let top_before = hr.state().0.cameras.top.position;
    let front_before = hr.state().0.cameras.front.position;
    let side_before = hr.state().0.cameras.side.position;
    hr.state_mut().0.exec_apply_smart_rebase_73();
    let cam_eq = |a: DVec3, b: DVec3| assert!((a - b).length() < 1e-6, "{a:?} != {b:?}");
    let shift = DVec3::from_array(delta);
    cam_eq(
        hr.state().0.cameras.perspective.position,
        cam_before + shift,
    );
    cam_eq(hr.state().0.cameras.top.position, top_before + shift);
    cam_eq(hr.state().0.cameras.front.position, front_before + shift);
    cam_eq(hr.state().0.cameras.side.position, side_before + shift);
    {
        let arc = hr.state().0.backend().session();
        let s = arc.lock().unwrap();
        assert_eq!(s.camera_bookmarks()[0].position, [1124.0, -312.0, 556.0]);
        let ov = s
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "info_overlay")
            .unwrap();
        assert_eq!(
            ov.properties.get("BasisOrigin").map(String::as_str),
            Some("1152 -448 288")
        );
    }
    hr.state_mut().0.execute_ui_action(UiAction::Undo);
    cam_eq(hr.state().0.cameras.perspective.position, cam_before);
    cam_eq(hr.state().0.cameras.top.position, top_before);
    cam_eq(hr.state().0.cameras.front.position, front_before);
    cam_eq(hr.state().0.cameras.side.position, side_before);
    {
        let arc = hr.state().0.backend().session();
        let s = arc.lock().unwrap();
        assert_eq!(canonical_map_hash(s.map()), before_rb_hash);
        assert_eq!(s.camera_bookmarks()[0].position, [100.0, 200.0, 300.0]);
    }
    hr.state_mut().0.execute_ui_action(UiAction::Redo);
    cam_eq(
        hr.state().0.cameras.perspective.position,
        cam_before + shift,
    );
    cam_eq(hr.state().0.cameras.top.position, top_before + shift);
    cam_eq(hr.state().0.cameras.front.position, front_before + shift);
    cam_eq(hr.state().0.cameras.side.position, side_before + shift);
    // Document switch at same revision=1 must bump doc_generation & invalidate cached RebasePlan.
    let mut hr_cache = make_harness(Session::import_vmf(&rebase_vmf).unwrap(), Lang::De);
    r73_mut(&mut hr_cache).server_checked = true;
    r73_mut(&mut hr_cache).open = true;
    r73_mut(&mut hr_cache).tab = Rescue73Tab::SmartRebase;
    r73_mut(&mut hr_cache).rebase_mode = RebaseModeChoice::CenterToOrigin;
    hr_cache.run_steps(2);
    let gen_before = r73(&hr_cache).doc_generation;
    let alt_vmf = dir.join("alt_far.vmf");
    write_vmf_solid_world(
        &alt_vmf,
        &[(
            [2048.0, 2048.0, 0.0],
            [2560.0, 2560.0, 64.0],
            "DEV/DEV_MEASUREWALL01A",
            None,
        )],
        "",
    );
    hr_cache.state_mut().0.open_resolved_path(&alt_vmf);
    assert_eq!(r73(&hr_cache).doc_generation, gen_before.wrapping_add(1));
    assert_eq!(
        hr_cache
            .state()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .revision(),
        1
    );
    r73_mut(&mut hr_cache).open = true;
    r73_mut(&mut hr_cache).tab = Rescue73Tab::SmartRebase;
    r73_mut(&mut hr_cache).rebase_mode = RebaseModeChoice::CenterToOrigin;
    hr_cache.run_steps(2);
    assert!(
        hr_cache
            .query_by_label_contains("Delta: (-2304, -2304, 0) HU")
            .is_some(),
        "stale RebasePlan cache was not invalidated across rev=1 doc switch"
    );

    // 3. Synthetic .nav (+ real con_district402.nav if present) & isolated deploy helper.
    let mut bytes = Vec::new();
    for v in [0xFEED_FACEu32, 16, 0, 1024] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.push(1);
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&2u32.to_le_bytes());
    push_nav_area(
        &mut bytes,
        1,
        [0.0, 0.0, 0.0],
        [256.0, 256.0, 0.0],
        [&[], &[2], &[], &[]],
    );
    push_nav_area(
        &mut bytes,
        2,
        [256.0, 0.0, 0.0],
        [512.0, 256.0, 0.0],
        [&[], &[], &[], &[1]],
    );
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let syn_nav = dir.join("syn.nav");
    fs::write(&syn_nav, bytes).unwrap();
    hr.state_mut().0.spawn_verify_nav_73(syn_nav);
    wait_workers(&mut hr);
    let nav_rep = r73(&hr).nav_report.as_ref().expect("nav report");
    assert_eq!((nav_rep.area_count, nav_rep.component_count), (2, 1));
    assert!(matches!(r73(&hr).status, Rescue73WorkerStatus::Done { .. }));

    let real_nav = omni_session::discover_dedicated_server(None)
        .map(|srv| srv.game_dir.join("maps").join("con_district402.nav"));
    if let Some(real_nav) = real_nav.filter(|p| p.is_file()) {
        hr.state_mut().0.spawn_verify_nav_73(real_nav);
        wait_workers(&mut hr);
        assert!(r73(&hr).nav_report.as_ref().unwrap().area_count > 100);
    }

    let stub_bsp = dir.join("custom_test_73.bsp");
    fs::write(&stub_bsp, b"VBSP").unwrap();
    hr.state_mut()
        .0
        .spawn_deploy_server_73(stub_bsp, dir.join("iso_srv"), "custom_test_73".into());
    wait_workers(&mut hr);
    assert!(r73(&hr).last_deploy.is_some());

    // 4. Real vbsp++ sealed disp room -> decompile -> load into session -> auto-rescue check!
    let sealed_vmf = dir.join("sealed_disp.vmf");
    write_sealed_disp_vmf(&sealed_vmf);
    let mut sealed_sess = Session::import_vmf(&sealed_vmf).expect("import sealed disp");
    if let Ok(sum) = sealed_sess.play(&PlayRequest {
        vbsp_only: true,
        launch: false,
        auto_pak: false,
        ..PlayRequest::default()
    }) && sum.success
        && let Some(bsp_path) = sum.bsp_path
    {
        let mut hd = make_harness(Session::new_in_memory(), Lang::De);
        r73_mut(&mut hd).server_checked = true;
        hd.state_mut()
            .0
            .spawn_rescue_map_73(bsp_path, Some(dir.join("rescued.mapire")));
        wait_workers(&mut hd);
        let rescued = r73(&hd).last_rescue.as_ref().expect("rescued map");
        let ds = &rescued.stats;
        assert!(ds.displacements >= 1, "{ds:?}");
        assert!(
            r73(&hd).rescue_report.is_some(),
            "auto-rescue check must run after decompile"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
