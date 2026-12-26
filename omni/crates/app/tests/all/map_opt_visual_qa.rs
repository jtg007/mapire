//! Env-gated (`OMNI_OPT_VISUAL_QA_DIR=<dir>`) 4-layer Visual & Real Source Compile A/B QA harness:
//! 1. `1280x720` `egui_kittest` wgpu PNGs of all 4 Optimization Panel tabs (DE + EN) + World dock.
//! 2. `1280x720` VPK-textured + `OffscreenRenderer` 3D PNGs (before, tools ON, VIS X-Ray, tools OFF).
//! 3. Full `vbsp++` + Full `vvis++` + `vrad++` A/B compile (`emp_opt_raw.bsp` vs `emp_opt_opt.bsp`).
//! 4. Writes `ab_metrics.json` and `views.json` for `tools/capture_map_views.py` real in-game QA.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use egui_kittest::Harness;
use glam::DVec3;
use omni_app::gui::workspace_host::StudioHost;
use omni_app::gui::{DockTab, Lang, OptTab, UiAction, UiActionOpt, ViewLookProvider};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    Aabb, BlockSpec, Command, LightmapQualityPreset, LookProvider, LookRequest, Map,
    NativeCompileProfile, OptimizeMapCmd, OptimizeMapOp, PlayRequest, PositionSpec, Session,
    StarterOptions, VisPassConfig, analyze_bsp_budget, audit_map_optimization,
    block_has_displacement, compute_live_vis_xray, detect_poking_vis_cores, load_prt_file,
    sample_displacement_height_at,
};
use omni_view::{
    Camera, HeatmapCellOverlay, OffscreenRenderer, OverlayState, RenderOptions, SightlineOverlay,
    ViewKind, ZonePreviewOverlay, encode_rgba_png,
};
use serde_json::{Value, json};

const WINDOW: egui::Vec2 = egui::vec2(1280.0, 720.0);

fn opt_cmd(op: OptimizeMapOp) -> Command {
    Command::OptimizeMap(Box::new(OptimizeMapCmd { op }))
}

fn box_cmd(name: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(lo[0], lo[1], lo[2]),
            max: PositionSpec::absolute(hi[0], hi[1], hi[2]),
            material: Some(mat.to_owned()),
        },
    }
}

fn save_ui_shot(h: &mut Harness<'static, StudioHost>, out: &Path) {
    h.run_steps(3);
    let img = h.render().expect("render ui shot");
    let png = encode_rgba_png(img.width(), img.height(), img.as_raw()).expect("encode png");
    fs::write(out, png).expect("write ui png");
}

fn render_gui_qa_sheets(ui_dir: &Path) {
    fs::create_dir_all(ui_dir).expect("mkdir ui");
    let make = |lang: Lang| {
        let mut s = Session::new_from_starter(&StarterOptions::parse("canyon:small").unwrap())
            .expect("starter");
        let _ = s.apply(&[opt_cmd(OptimizeMapOp::ClearVisHelpers {
            include_manual: true,
        })]);
        Harness::builder().with_size(WINDOW).wgpu().build_ui_state(
            |ui, host: &mut StudioHost| {
                host.draw_ui(ui, None);
            },
            StudioHost::new(Arc::new(LocalSessionBackend::new(s)), lang),
        )
    };
    let mut h_de = make(Lang::De);
    h_de.state_mut().ui_state.dock_tab = DockTab::World;
    save_ui_shot(&mut h_de, &ui_dir.join("01_world_dock_de.png"));
    h_de.state_mut()
        .execute_ui_action(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet));
    for (tab, fname) in [
        (OptTab::VisAndHints, "02_opt_tab1_vis_de.png"),
        (OptTab::CullingAndDraws, "03_opt_tab2_culling_de.png"),
        (OptTab::TerrainWaterPhysics, "04_opt_tab3_terrain_de.png"),
        (OptTab::AuditAndReport, "05_opt_tab4_report_de.png"),
    ] {
        h_de.state_mut().ui_state.studio_42b.opt.tab = tab;
        save_ui_shot(&mut h_de, &ui_dir.join(fname));
    }
    h_de.state_mut().ui_state.studio_42b.opt.open = false;
    h_de.state_mut().ui_state.settings.open = true;
    h_de.state_mut().ui_state.settings.active_gpu_info = Some("Vulkan · Studio GPU".to_owned());
    save_ui_shot(&mut h_de, &ui_dir.join("07_settings_renderer_de.png"));

    let mut h_en = make(Lang::En);
    h_en.state_mut()
        .execute_ui_action(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet));
    h_en.state_mut().ui_state.studio_42b.opt.tab = OptTab::VisAndHints;
    save_ui_shot(&mut h_en, &ui_dir.join("06_opt_tab1_vis_en.png"));
}

struct QaScene {
    sess: Session,
    door_id: String,
    blast_id: String,
    bunker: [f64; 3],
    low_xy: [f64; 2],
    water_z: f64,
    peak: [f64; 3],
    disp_bb: Aabb,
}

fn build_qa_scene(proj_dir: &Path) -> QaScene {
    let mut sess = Session::new_from_starter_in(
        &StarterOptions::parse("canyon:small:noon:17").expect("spec"),
        proj_dir,
    )
    .expect("starter");
    sess.apply(&[opt_cmd(OptimizeMapOp::ClearVisHelpers {
        include_manual: true,
    })])
    .expect("clear starter vis");

    let map = sess.map();
    let disp_bb = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
        .reduce(|a, c| Aabb {
            min: a.min.min(c.min),
            max: a.max.max(c.max),
        })
        .expect("disp bounds");

    let (mut low_xy, mut low_z) = ([0.0_f64; 2], f64::INFINITY);
    let (mut high_xy, mut high_z) = ([0.0_f64; 2], f64::NEG_INFINITY);
    for ix in -6_i32..=6 {
        for iy in -6_i32..=6 {
            let (x, y) = (f64::from(ix) * 256.0, f64::from(iy) * 256.0);
            if x < disp_bb.min.x + 768.0
                || x > disp_bb.max.x - 768.0
                || y < disp_bb.min.y + 768.0
                || y > disp_bb.max.y - 768.0
            {
                continue;
            }
            if let Some(z) = sample_displacement_height_at(&map.blocks, x, y, None) {
                if z < low_z {
                    (low_z, low_xy) = (z, [x, y]);
                }
                if z > high_z {
                    (high_z, high_xy) = (z, [x, y]);
                }
            }
        }
    }
    let snap16 = |v: f64| (v / 16.0).round() * 16.0;
    let water_z = snap16(low_z + 40.0);
    let bx = snap16((low_xy[0] + 512.0).clamp(disp_bb.min.x + 768.0, disp_bb.max.x - 768.0));
    let by = snap16((low_xy[1] + 256.0).clamp(disp_bb.min.y + 768.0, disp_bb.max.y - 768.0));
    let b_ground = sample_displacement_height_at(&map.blocks, bx, by, None).unwrap_or(low_z);
    let bz = snap16(b_ground.max(water_z + 48.0));
    let wm = "CONCRETE/CONCRETEWALL001A";

    let mut cmds = vec![
        box_cmd(
            "giant_valley_water",
            [
                disp_bb.min.x + 256.0,
                disp_bb.min.y + 256.0,
                disp_bb.min.z - 64.0,
            ],
            [disp_bb.max.x - 256.0, disp_bb.max.y - 256.0, water_z],
            "NATURE/WATER_CANALS_WATER2",
        ),
        box_cmd(
            "bunker_floor",
            [bx - 256.0, by - 192.0, bz - 64.0],
            [bx + 256.0, by + 192.0, bz],
            wm,
        ),
        box_cmd(
            "bunker_roof",
            [bx - 256.0, by - 192.0, bz + 224.0],
            [bx + 256.0, by + 192.0, bz + 256.0],
            wm,
        ),
        box_cmd(
            "bunker_back",
            [bx - 256.0, by + 160.0, bz],
            [bx + 256.0, by + 192.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_left",
            [bx - 256.0, by - 192.0, bz],
            [bx - 224.0, by + 160.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_right",
            [bx + 224.0, by - 192.0, bz],
            [bx + 256.0, by + 160.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_front_l",
            [bx - 224.0, by - 192.0, bz],
            [bx - 64.0, by - 160.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_front_r",
            [bx + 64.0, by - 192.0, bz],
            [bx + 224.0, by - 160.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_lintel",
            [bx - 64.0, by - 192.0, bz + 160.0],
            [bx + 64.0, by - 160.0, bz + 224.0],
            wm,
        ),
        box_cmd(
            "bunker_door_opening",
            [bx - 64.0, by - 192.0, bz],
            [bx + 64.0, by - 160.0, bz + 160.0],
            wm,
        ),
        box_cmd(
            "bunker_blast_wall",
            [bx + 352.0, by - 448.0, bz - 64.0],
            [bx + 384.0, by + 192.0, bz + 192.0],
            wm,
        ),
        box_cmd(
            "rare_crate",
            [bx - 160.0, by + 32.0, bz],
            [bx - 96.0, by + 96.0, bz + 64.0],
            "CONCRETE/CONCRETEFLOOR005A",
        ),
    ];
    cmds.push(Command::Object {
        name: Some("bunker_light".to_owned()),
        classname: "light".to_owned(),
        origin: Some(PositionSpec::absolute(bx, by, bz + 176.0)),
        properties: BTreeMap::from([("_light".to_owned(), "255 235 200 450".to_owned())]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    });
    for (idx, (px, py, model)) in [
        (bx - 128.0, by - 360.0, "models/props_c17/oildrum001.mdl"),
        (
            bx + 160.0,
            by - 360.0,
            "models/props_junk/wood_crate001a.mdl",
        ),
        (
            disp_bb.max.x - 32.0,
            disp_bb.max.y - 32.0,
            "models/props_foliage/bush_small01.mdl",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let pz = sample_displacement_height_at(&map.blocks, px, py, None).unwrap_or(bz);
        cmds.push(Command::Object {
            name: Some(format!("qa_prop_{idx}")),
            classname: "prop_static".to_owned(),
            origin: Some(PositionSpec::absolute(px, py, pz)),
            properties: BTreeMap::from([
                ("model".to_owned(), model.to_owned()),
                ("solid".to_owned(), "6".to_owned()),
                ("fademaxdist".to_owned(), "6000".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        });
    }
    let out = sess.apply(&cmds).expect("apply qa scene");
    QaScene {
        sess,
        door_id: out.created_ids[9].clone(),
        blast_id: out.created_ids[10].clone(),
        bunker: [bx, by, bz],
        low_xy,
        water_z,
        peak: [high_xy[0], high_xy[1], high_z],
        disp_bb,
    }
}

fn render_3d_shot(
    off: &mut OffscreenRenderer,
    map: &Map,
    from: [f64; 3],
    at: [f64; 3],
    show_tools: bool,
    overlays: OverlayState,
    out: &Path,
) {
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(DVec3::from_array(from), DVec3::from_array(at));
    let opts = RenderOptions {
        width: 1280,
        height: 720,
        show_tool_brushes: show_tools,
        overlays,
        ..RenderOptions::default()
    };
    fs::write(out, off.render_map_png(map, &cam, &opts).expect("3d png")).expect("write");
}

fn render_vpk_shot(look: &ViewLookProvider, map: &Map, from: [f64; 3], at: [f64; 3], out: &Path) {
    let _ = look.capture(
        map,
        &BTreeSet::new(),
        &BTreeSet::new(),
        &[],
        &LookRequest {
            view: "3d".to_owned(),
            width: 1280,
            height: 720,
            from: Some(from),
            at: Some(at),
            out_path: Some(out.to_string_lossy().into_owned()),
            ..LookRequest::default()
        },
    );
}

fn compile_and_measure(sess: &mut Session, off: &mut OffscreenRenderer, dst_bsp: &Path) -> Value {
    let audit = audit_map_optimization(sess.map());
    let bench = off
        .benchmark_frames(
            sess.map(),
            &Camera::default_for(ViewKind::Perspective3D),
            &RenderOptions::default(),
            2,
        )
        .expect("bench");
    sess.save().expect("save");
    let t0 = Instant::now();
    let play = sess
        .play(&PlayRequest {
            profile: Some(NativeCompileProfile::FinalLdrHdr),
            launch: false,
            auto_pak: true,
            ..PlayRequest::default()
        })
        .expect("compile bsp");
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        play.success && !play.leaked,
        "compile failed: {:?}",
        play.diagnostics
    );
    let bsp = play.bsp_path.clone().expect("bsp path");
    fs::copy(&bsp, dst_bsp).expect("copy bsp");
    let prt = play.prt_path.as_deref().and_then(|p| load_prt_file(p).ok());
    let budget = analyze_bsp_budget(&fs::read(&bsp).expect("read bsp")).ok();
    json!({
        "compile_secs": secs,
        "toolchain": play.toolchain,
        "telemetry": play.telemetry,
        "bsp_bytes": fs::metadata(&bsp).map(|m| m.len()).unwrap_or(0),
        "prt_portals": prt.as_ref().map(|p| p.num_portals),
        "prt_leafs": prt.as_ref().map(|p| p.num_leafs),
        "render_triangles": bench.triangle_count,
        "audit": audit,
        "bsp_budget": budget,
    })
}

#[test]
fn run_opt_visual_and_compile_ab_qa_on_request() {
    let Ok(out_root) = std::env::var("OMNI_OPT_VISUAL_QA_DIR") else {
        return;
    };
    let root = PathBuf::from(out_root);
    let (ui_dir, vp_dir) = (root.join("ui"), root.join("viewport"));
    let (raw_proj, opt_proj) = (
        root.join("emp_opt_raw.mapire"),
        root.join("emp_opt_opt.mapire"),
    );
    let _ = fs::remove_dir_all(&raw_proj);
    let _ = fs::remove_dir_all(&opt_proj);
    fs::create_dir_all(&vp_dir).expect("mkdir viewport");

    let mut qa = build_qa_scene(&raw_proj);
    render_gui_qa_sheets(&ui_dir);

    let mut off = OffscreenRenderer::new().expect("wgpu offscreen");
    let look = ViewLookProvider::new();
    let ov_from = [
        qa.bunker[0] - 1600.0,
        qa.bunker[1] - 1800.0,
        qa.peak[2] + 850.0,
    ];
    let ov_at = [qa.bunker[0], qa.bunker[1], qa.bunker[2] + 64.0];
    render_3d_shot(
        &mut off,
        qa.sess.map(),
        ov_from,
        ov_at,
        false,
        OverlayState::default(),
        &vp_dir.join("01_before_tools_off.png"),
    );
    render_vpk_shot(
        &look,
        qa.sess.map(),
        ov_from,
        ov_at,
        &vp_dir.join("01b_before_vpk_textured.png"),
    );
    let raw_m = compile_and_measure(&mut qa.sess, &mut off, &root.join("emp_opt_raw.bsp"));
    qa.sess.save_as(&opt_proj).expect("save as opt");
    let mut opt_sess = qa.sess;
    let poly = vec![
        [qa.peak[0] - 224.0, qa.peak[1] - 224.0],
        [qa.peak[0] + 224.0, qa.peak[1] - 224.0],
        [qa.peak[0] + 224.0, qa.peak[1] + 224.0],
        [qa.peak[0] - 224.0, qa.peak[1] + 224.0],
    ];
    opt_sess
        .apply(&[
            opt_cmd(OptimizeMapOp::FullRecommended {
                vis: VisPassConfig::default(),
                shore_margin_hu: 256.0,
                disp_flatness_tol_hu: 8.0,
                strip_outer_hull_coll: true,
                lightmap_preset: LightmapQualityPreset::Performance64p,
            }),
            opt_cmd(OptimizeMapOp::ManualHillCorePolygon {
                points_xy: poly.clone(),
                cover_hu: 32.0,
                target_top_z: None,
            }),
            opt_cmd(OptimizeMapOp::PlaceVerticalHintCurtain {
                start_xy: [qa.bunker[0] - 1024.0, qa.bunker[1] - 768.0],
                end_xy: [qa.bunker[0] + 1024.0, qa.bunker[1] - 768.0],
                plane_z_override: None,
            }),
            opt_cmd(OptimizeMapOp::EmbedOccluder {
                targets: vec![qa.blast_id],
                auto_major_walls: false,
                max_auto: 1,
            }),
            opt_cmd(OptimizeMapOp::ConvertToAreaportalWindow {
                targets: vec![qa.door_id],
                fade_start_hu: 800,
                fade_end_hu: 1_400,
            }),
            opt_cmd(OptimizeMapOp::ConsolidateRareMaterials { max_uses: 6 }),
        ])
        .expect("apply full optimization");
    assert!(detect_poking_vis_cores(opt_sess.map(), 16.0).is_empty());

    render_3d_shot(
        &mut off,
        opt_sess.map(),
        ov_from,
        ov_at,
        true,
        OverlayState::default(),
        &vp_dir.join("02_after_tools_on.png"),
    );
    let xray = compute_live_vis_xray(
        opt_sess.map(),
        [qa.bunker[0], qa.bunker[1] - 960.0, qa.bunker[2] + 96.0],
        None,
    );
    let mut xray_ov = OverlayState::default();
    for &(pos, half, class) in &xray.cells {
        xray_ov.heatmap_cells.push(HeatmapCellOverlay {
            pos,
            half_extent_hu: half,
            class,
        });
    }
    for &(start, end) in &xray.leak_rays {
        xray_ov.sightline_overlays.push(SightlineOverlay {
            start,
            end,
            color: [1.0, 0.32, 0.12, 0.92],
        });
    }
    xray_ov.zone_preview = Some(ZonePreviewOverlay {
        points_xy: poly,
        z_min: qa.peak[2] - 256.0,
        z_max: qa.peak[2] + 64.0,
        color: [0.22, 0.85, 0.95, 0.92],
    });
    render_3d_shot(
        &mut off,
        opt_sess.map(),
        ov_from,
        ov_at,
        false,
        xray_ov,
        &vp_dir.join("03_after_live_vis_xray.png"),
    );
    render_3d_shot(
        &mut off,
        opt_sess.map(),
        ov_from,
        ov_at,
        false,
        OverlayState::default(),
        &vp_dir.join("04_after_tools_off.png"),
    );
    render_vpk_shot(
        &look,
        opt_sess.map(),
        ov_from,
        ov_at,
        &vp_dir.join("04b_after_vpk_textured.png"),
    );

    let opt_m = compile_and_measure(&mut opt_sess, &mut off, &root.join("emp_opt_opt.bsp"));
    let metrics = json!({ "raw": raw_m, "opt": opt_m, "xray_hidden_pct": xray.hidden_pct });
    fs::write(
        root.join("ab_metrics.json"),
        serde_json::to_string_pretty(&metrics).unwrap(),
    )
    .unwrap();

    let safe_cam = |name: &str, x: f64, y: f64, z: f64, pitch: f64, yaw: f64| {
        let cx = x.clamp(qa.disp_bb.min.x + 256.0, qa.disp_bb.max.x - 256.0);
        let cy = y.clamp(qa.disp_bb.min.y + 256.0, qa.disp_bb.max.y - 256.0);
        let g = sample_displacement_height_at(&opt_sess.map().blocks, cx, cy, None)
            .unwrap_or(qa.bunker[2]);
        json!([name, cx, cy, z.max(g + 74.0), pitch, yaw])
    };
    let cams = json!([
        safe_cam(
            "overview",
            qa.bunker[0] - 1400.0,
            qa.bunker[1] - 1600.0,
            qa.peak[2] + 720.0,
            22.0,
            48.0
        ),
        safe_cam(
            "ridge_grazing",
            qa.peak[0] - 640.0,
            qa.peak[1] - 320.0,
            qa.peak[2] + 140.0,
            12.0,
            26.0
        ),
        safe_cam(
            "valley_choke",
            qa.bunker[0],
            qa.bunker[1] - 1024.0,
            qa.bunker[2] + 96.0,
            4.0,
            90.0
        ),
        safe_cam(
            "shoreline_water",
            qa.low_xy[0] - 550.0,
            qa.low_xy[1] - 550.0,
            qa.water_z + 220.0,
            20.0,
            45.0
        ),
        safe_cam(
            "bunker_door_near",
            qa.bunker[0],
            qa.bunker[1] - 420.0,
            qa.bunker[2] + 74.0,
            2.0,
            90.0
        ),
        safe_cam(
            "bunker_door_far",
            qa.bunker[0],
            qa.bunker[1] - 1850.0,
            qa.bunker[2] + 140.0,
            5.0,
            90.0
        ),
    ]);
    let views = json!({ "emp_opt_raw": cams, "emp_opt_opt": cams });
    fs::write(
        root.join("views.json"),
        serde_json::to_string_pretty(&views).unwrap(),
    )
    .unwrap();
}
