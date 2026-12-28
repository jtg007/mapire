//! Watching the agent: the camera glides to new parts, they glow and a line says what happens.

use std::sync::Arc;
use std::time::Duration;

use egui_kittest::Harness;
use glam::DVec3;
use omni_app::gui::{Lang, StudioHost};
use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest};
use omni_session::{HeightmapOptions, Session};
use omni_view::{OffscreenRenderer, RenderOptions, encode_rgba_png};
use serde_json::json;

use crate::CATALOG_LOCK;
use crate::hut_common::png::{qa_shot_dir, write_qa_png};

fn build(backend: &LocalSessionBackend, x: f64) {
    let commands = json!([
        {"cmd":"block","min":[x,2000,0],"max":[x + 128.0,2128,128],"material":"brick/brickwall001a"},
        {"cmd":"object","classname":"light","origin":[x + 64.0,1900,200]}
    ]);
    backend.execute(ToolRequest::Apply { commands }).unwrap();
}

fn distance_to(host: &StudioHost, x: f64) -> f64 {
    let at = DVec3::new(x + 64.0, 2000.0, 64.0);
    (host.cameras.perspective.position - at).length()
}

#[test]
fn camera_glow_and_caption_follow_the_agent() {
    let _guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    build(&backend, -300.0);
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::De);
    host.poll_external_updates();

    build(&backend, 6000.0);
    assert!(host.poll_external_updates());
    assert!(host.is_showing_agent_work());
    let caption = host.ui_state.agent_caption.clone().unwrap();
    assert_eq!(caption, "fertig: Licht (2 neue Teile)");
    std::thread::sleep(Duration::from_millis(1150));
    host.poll_external_updates();
    assert!(
        distance_to(&host, 6000.0) < 1200.0,
        "{}",
        distance_to(&host, 6000.0)
    );

    // After the user moved the camera it stays with them; the glow still shows the work.
    host.zoom_camera_scaled(1.0, false);
    host.poll_external_updates();
    let before = host.cameras.perspective.position;
    build(&backend, -6000.0);
    host.poll_external_updates();
    std::thread::sleep(Duration::from_millis(60));
    host.poll_external_updates();
    assert_eq!(host.cameras.perspective.position, before);
    assert!(host.is_showing_agent_work());
}

fn view_of(host: &mut StudioHost, backend: &LocalSessionBackend) -> Vec<u8> {
    let arc = backend.session();
    let sess = arc.lock().unwrap();
    let options = RenderOptions {
        width: 1280,
        height: 720,
        overlays: host.build_overlay_state(&sess),
        ..RenderOptions::default()
    };
    let mut renderer = OffscreenRenderer::new().unwrap();
    renderer
        .render_rgba(sess.map(), &host.cameras.perspective, &options)
        .unwrap()
}

/// Only with `OMNI_WRITE_QA_SHOTS` and `OMNI_QA_PROJECT` (a copy of a project): the view of the
/// whole map from above that the window goes to while the agent works on logic.
#[test]
fn overview_of_a_real_map_for_the_eye() {
    let (Some(dir), Some(project)) = (qa_shot_dir(), std::env::var_os("OMNI_QA_PROJECT")) else {
        return;
    };
    let _guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let backend = Arc::new(LocalSessionBackend::new(Session::open(project).unwrap()));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::De);
    host.poll_external_updates();
    let commands = json!([{"cmd":"object","classname":"logic_relay","origin":[0,0,900]}]);
    backend.execute(ToolRequest::Apply { commands }).unwrap();
    host.poll_external_updates();
    std::thread::sleep(Duration::from_millis(1150));
    host.poll_external_updates();
    let png = encode_rgba_png(1280, 720, &view_of(&mut host, &backend)).unwrap();
    write_qa_png(&dir, "overview.png", &png);
}

/// Only with `OMNI_WRITE_QA_SHOTS`: pictures of the window while the agent builds on a landscape,
/// and of the landscape sheet with a loaded picture.
#[test]
fn pictures_for_the_eye() {
    let Some(dir) = qa_shot_dir() else {
        return;
    };
    let _guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let picture = dir.join("hills.pgm");
    let mut bytes = b"P5\n65 65\n255\n".to_vec();
    for i in 0..65 * 65 {
        let (x, y) = (f64::from(i % 65) - 32.0, f64::from(i / 65) - 32.0);
        bytes.push((x.hypot(y) * 9.0 - 90.0).clamp(0.0, 255.0) as u8);
    }
    std::fs::write(&picture, bytes).unwrap();
    let mut session = Session::new_in_memory();
    let options = HeightmapOptions {
        max_z: Some(900.0),
        size_hu: Some(8192.0),
        weather: Some(0.6),
        ..HeightmapOptions::default()
    };
    session.import_heightmap(&picture, &options).unwrap();
    let backend = Arc::new(LocalSessionBackend::new(session));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::De);
    host.poll_external_updates();
    let commands = (0..12)
        .map(|k| {
            let x = f64::from(k % 4) * 200.0;
            let y = f64::from(k / 4) * 200.0;
            json!({"cmd":"block","min":[x,y,10],"max":[x + 96.0,y + 96.0,106.0]})
        })
        .collect();
    backend
        .execute(ToolRequest::Apply {
            commands: serde_json::Value::Array(commands),
        })
        .unwrap();
    host.poll_external_updates();
    std::thread::sleep(Duration::from_millis(1150));
    host.poll_external_updates();

    let view = view_of(&mut host, &backend);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .wgpu()
        .build_ui_state(
            |ui, (host, rgba, tex): &mut (StudioHost, Vec<u8>, Option<egui::TextureHandle>)| {
                let handle = tex.get_or_insert_with(|| {
                    let image = egui::ColorImage::from_rgba_unmultiplied([1280, 720], rgba);
                    ui.ctx()
                        .load_texture("agent_live", image, egui::TextureOptions::LINEAR)
                });
                host.draw_ui(ui, Some(handle.id()));
            },
            (host, view, None),
        );
    for name in ["agent_live.png", "heightmap_sheet.png"] {
        if name == "heightmap_sheet.png" {
            let landscape = &mut harness.state_mut().0.ui_state.terrain_sculpt.landscape;
            landscape.open = true;
            landscape.custom_heightmap =
                Some(omni_session::load_custom_heightmap_from_path(&picture).unwrap());
            landscape.custom_heightmap_name = Some("hills.pgm".to_owned());
        }
        harness.run_steps(3);
        let image = harness.render().unwrap();
        let png = encode_rgba_png(image.width(), image.height(), image.as_raw()).unwrap();
        write_qa_png(&dir, name, &png);
    }
}
