use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui_kittest::Harness;
use omni_app::gui::{DockTab, Lang, StudioHost};
use omni_mcp::LocalSessionBackend;
use omni_session::{Command, Session};
use omni_view::{Camera, encode_rgba_png};
use serde_json::Value;

use super::{HutMaterials, build_hut_mcp_commands};

pub fn send_counted<W: Write>(writer: &mut W, msg: &Value) -> usize {
    let encoded = serde_json::to_string(msg).expect("serialize JSON-RPC");
    let len = encoded.len();
    writeln!(writer, "{encoded}").expect("write JSON-RPC line");
    writer.flush().expect("flush stdin");
    len
}

pub fn read_counted<R: BufRead>(reader: &mut R) -> (Value, usize) {
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read stdout");
    assert!(n > 0, "unexpected EOF from `omni mcp`");
    let trimmed = line.trim();
    let val: Value = serde_json::from_str(trimmed)
        .unwrap_or_else(|e| panic!("invalid JSON-RPC `{trimmed}`: {e}"));
    (val, trimmed.len())
}

/// Validates PNG signature, IHDR dimensions, IDAT payload, IEND marker, and every chunk's CRC32.
pub fn assert_valid_png_bytes(bytes: &[u8], expected_w: u32, expected_h: u32) {
    assert!(bytes.len() > 33, "PNG too small: {} bytes", bytes.len());
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let (mut saw_ihdr, mut saw_idat, mut saw_iend) = (false, false, false);
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data = &bytes[pos + 8..pos + 8 + len];
        let crc = u32::from_be_bytes(bytes[pos + 8 + len..pos + 12 + len].try_into().unwrap());
        let mut calc = 0xFFFF_FFFFu32;
        for &b in ctype.iter().chain(data.iter()) {
            calc ^= u32::from(b);
            for _ in 0..8 {
                calc = (calc >> 1) ^ (0xEDB8_8320 & (calc & 1).wrapping_neg());
            }
        }
        assert_eq!(crc, !calc, "PNG CRC mismatch");
        match &ctype {
            b"IHDR" => {
                assert_eq!(data.len(), 13);
                assert_eq!(
                    u32::from_be_bytes(data[0..4].try_into().unwrap()),
                    expected_w
                );
                assert_eq!(
                    u32::from_be_bytes(data[4..8].try_into().unwrap()),
                    expected_h
                );
                saw_ihdr = true;
            }
            b"IDAT" => saw_idat = !data.is_empty(),
            b"IEND" => saw_iend = true,
            _ => {}
        }
        pos += 12 + len;
    }
    assert!(saw_ihdr && saw_idat && saw_iend && pos == bytes.len());
}

/// Counts quantized distinct RGB buckets in an RGBA8 buffer.
pub fn count_quantized_colors(rgba: &[u8]) -> usize {
    let mut set = BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        set.insert([px[0] / 8, px[1] / 8, px[2] / 8]);
    }
    set.len()
}

/// Counts quantized distinct RGB buckets inside a pixel sub-rectangle of a `width x height` image.
pub fn count_region_colors(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> usize {
    let mut set = BTreeSet::new();
    let w = width as usize;
    for y in (y0 as usize)..(y1 as usize) {
        for x in (x0 as usize)..(x1 as usize) {
            let idx = (y * w + x) * 4;
            set.insert([rgba[idx] / 8, rgba[idx + 1] / 8, rgba[idx + 2] / 8]);
        }
    }
    set.len()
}

/// Optional QA screenshot directory: set `OMNI_WRITE_QA_SHOTS=<directory>` to write PNGs there.
pub fn qa_shot_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("OMNI_WRITE_QA_SHOTS").filter(|v| !v.is_empty())?);
    fs::create_dir_all(&dir).expect("create QA scratch dir");
    Some(dir)
}

pub fn write_qa_png(dir: &Path, filename: &str, bytes: &[u8]) {
    let path = dir.join(filename);
    fs::write(&path, bytes).expect("write QA PNG");
    println!("QA_SCREENSHOT: {} ({} bytes)", path.display(), bytes.len());
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UiShot {
    Rest,
    Guardian,
    WorldAndPalette,
}

/// Renders a full `1280x720` `egui_kittest` wgpu Studio UI screenshot with live 3D Hut viewport.
pub fn render_studio_ui_png(
    mats: &HutMaterials,
    viewport_rgba: &[u8],
    persp_cam: Camera,
    lang: Lang,
    shot: UiShot,
) -> Option<Vec<u8>> {
    struct UiShotState {
        host: StudioHost,
        viewport_tex: Option<egui::TextureHandle>,
        rgba: Vec<u8>,
    }

    let mut sess = Session::new_empires_starter().expect("starter for UI shot");
    let cmds: Vec<Command> =
        serde_json::from_value(build_hut_mcp_commands(mats)).expect("parse hut commands");
    let summary = sess.apply(&cmds).expect("build hut for UI shot");
    let door_id = summary
        .created_ids
        .iter()
        .find(|id| {
            sess.map()
                .entities
                .iter()
                .any(|e| &e.id == *id && e.classname == "func_door")
        })
        .expect("door created")
        .clone();
    sess.set_selection(vec![door_id]);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend, lang);
    host.cameras.perspective = persp_cam;
    host.ui_state.show_guardian_popover = shot == UiShot::Guardian;
    if shot == UiShot::WorldAndPalette {
        host.ui_state.dock_tab = DockTab::World;
        host.ui_state.show_search = true;
    }
    let state = UiShotState {
        host,
        viewport_tex: None,
        rgba: viewport_rgba.to_vec(),
    };

    let build_harness = move || {
        Harness::builder()
            .with_size(egui::Vec2::new(1280.0, 720.0))
            .wgpu()
            .build_ui_state(
                |ui, st: &mut UiShotState| {
                    let handle = st.viewport_tex.get_or_insert_with(|| {
                        let image = egui::ColorImage::from_rgba_unmultiplied([1280, 720], &st.rgba);
                        ui.ctx()
                            .load_texture("hut_3d_preview", image, egui::TextureOptions::LINEAR)
                    });
                    let metrics = st.host.draw_ui(ui, Some(handle.id()));
                    assert_eq!(metrics.fixed_rest_controls, 25);
                    assert!(metrics.fixed_rest_controls <= 25);
                    assert!((1..=5).contains(&metrics.inspector_essential_controls));
                },
                state,
            )
    };

    let mut harness = if cfg!(target_os = "windows") {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(build_harness)).ok()?
    } else {
        build_harness()
    };

    harness.run_steps(2);
    let img = harness.render().expect("egui_kittest wgpu render");
    assert_eq!((img.width(), img.height()), (1280, 720));
    assert!(count_quantized_colors(img.as_raw()) >= 15);
    let center_colors = count_region_colors(img.as_raw(), img.width(), 240, 140, 860, 580);
    assert!(
        center_colors >= 20,
        "central 3D viewport area in studio UI must render live 3D scene, got only {center_colors} colors"
    );
    let png = encode_rgba_png(img.width(), img.height(), img.as_raw()).expect("encode UI PNG");
    Some(png)
}
