//! Orbitable 3D `.pcf` particle preview cards for the Right Inspector (`160x120`) and the
//! Left Dock Audio/VFX Partikel browser (`224x96`). Strictly non-blocking (zero disk I/O!).

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, FontId, Frame, Layout, Margin, Rect,
    RichText, Role, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, WidgetInfo, vec2,
};
use omni_session::Entity;
use omni_view::render_particle_preview_software;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::particle_viewport::entity_effect_name;
use crate::gui::state::EditorUiState;
use crate::gui::studio_43b_state::{
    DEFAULT_PARTICLE_PREVIEW_YAW_DEG, StreamedParticleEffect, UiAction43b,
};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

const INSPECTOR_PREVIEW_W: u32 = 160;
const INSPECTOR_PREVIEW_H: u32 = 120;
const BROWSER_PREVIEW_W: u32 = 224;
const BROWSER_PREVIEW_H: u32 = 96;
const MAX_PARTICLE_PREVIEW_TEX_CACHE: usize = 64;
const PARTICLE_REPAINT_INTERVAL_MS: u64 = 33;

type PreviewTexKey = (String, i32, u64, u32, u32);

#[derive(Default, Clone)]
struct ParticlePreviewTexCache {
    textures: BTreeMap<PreviewTexKey, TextureHandle>,
    order: VecDeque<PreviewTexKey>,
}

/// Renders the compact `160x120` orbitable 3D `.pcf` particle card in the 316px Right Inspector
/// (replaces `cone_helper.mdl` for `info_particle_system` entities).
pub(crate) fn draw_inspector_particle_preview_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let Some(effect_name) = entity_effect_name(entity) else {
        return;
    };
    theme::studio_card_frame().show(ui, |ui| {
        draw_particle_preview_body(
            ui,
            state,
            &effect_name,
            INSPECTOR_PREVIEW_W,
            INSPECTOR_PREVIEW_H,
            true,
            actions,
        );
    });
}

/// Renders the compact `224x96` orbitable 3D `.pcf` particle preview embedded inside the 240px
/// Left Dock `Audio/VFX -> Partikel` browser.
pub(crate) fn draw_browser_particle_preview_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let effect_name = state.studio_43b.active_particle.trim().to_owned();
    if effect_name.is_empty() {
        return;
    }
    let compact_frame = Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_CARD))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(6, 6));
    compact_frame.show(ui, |ui| {
        draw_particle_preview_body(
            ui,
            state,
            &effect_name,
            BROWSER_PREVIEW_W,
            BROWSER_PREVIEW_H,
            false,
            actions,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_particle_preview_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    effect_name: &str,
    width: u32,
    height: u32,
    show_reset: bool,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let effect_key = effect_name.trim().to_ascii_lowercase();
    let yaw_deg = if state.studio_43b.particle_preview_yaw_deg.is_finite() {
        state.studio_43b.particle_preview_yaw_deg.rem_euclid(360.0)
    } else {
        DEFAULT_PARTICLE_PREVIEW_YAW_DEG
    };
    let yaw_bucket = (yaw_deg.round() as i32).rem_euclid(360);
    let playing = state.studio_43b.particle_playing;
    let sim_t = state.studio_43b.particle_sim_time_sec();
    let time_bucket = (sim_t.max(0.0) * 30.0) as u64;

    let cached_preview = state.studio_43b.preview_particle(&effect_key).cloned();
    if cached_preview.is_none()
        && state.studio_43b.particle_preview_target_name.as_deref() != Some(effect_key.as_str())
    {
        actions.push(UiAction::Action43b(UiAction43b::RequestParticleEffect(
            effect_key.clone(),
        )));
    }
    if playing && cached_preview.is_some() {
        ui.ctx()
            .request_repaint_after(Duration::from_millis(PARTICLE_REPAINT_INTERVAL_MS));
    }

    let header = if show_reset {
        if de {
            format!("3D-PARTIKEL · {yaw_bucket}°")
        } else {
            format!("3D PARTICLE · {yaw_bucket}°")
        }
    } else {
        format!("VFX · {yaw_bucket}°")
    };

    let (reset_lbl, replay_lbl) = if de {
        ("Partikel-Vorschau zurücksetzen", "Partikel neu starten")
    } else {
        ("Reset particle preview", "Replay particles")
    };
    let play_lbl = match (playing, de) {
        (true, true) => "Partikel-Vorschau pausieren",
        (true, false) => "Pause particle preview",
        (false, true) => "Partikel-Vorschau abspielen",
        (false, false) => "Play particle preview",
    };
    let orbit_lbl = match (show_reset, de) {
        (true, true) => "3D-Partikel drehen",
        (true, false) => "Orbit 3D particle preview",
        (false, true) => "Browser-Partikel drehen",
        (false, false) => "Orbit browser particle preview",
    };
    let small_btn = |ui: &mut Ui, text: &str, a11y: &str| {
        let btn = ui.small_button(text).on_hover_text(a11y);
        btn.widget_info(|| WidgetInfo::labeled(Role::Button, true, a11y));
        btn.clicked()
    };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let lbl = RichText::new(header).size(9.5).strong();
        ui.label(lbl.color(theme::TEXT_SUBTLE));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if show_reset && small_btn(ui, "Reset", reset_lbl) {
                actions.push(UiAction::Action43b(UiAction43b::ResetParticlePreviewYaw));
            }
            if small_btn(ui, "Replay", replay_lbl) {
                actions.push(UiAction::Action43b(UiAction43b::ReplayParticles));
            }
            if small_btn(ui, if playing { "Pause" } else { "Play" }, play_lbl) {
                actions.push(UiAction::Action43b(UiAction43b::ToggleParticlePlay));
            }
        });
    });
    ui.add_space(4.0);

    ui.vertical_centered(|ui| {
        let (rect, resp) = ui.allocate_exact_size(vec2(width as f32, height as f32), Sense::drag());
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, orbit_lbl));
        let resp = resp.on_hover_text(if de {
            "Links/rechts ziehen, um die 3D-Partikelvorschau zu drehen."
        } else {
            "Drag left or right to rotate the 3D particle preview."
        });

        if resp.dragged() {
            let dx = f64::from(resp.drag_delta().x);
            if dx.abs() > 0.0 {
                state.studio_43b.particle_preview_yaw_deg = (yaw_deg + dx * 0.9).rem_euclid(360.0);
                ui.ctx().request_repaint();
            }
        }

        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            p.rect(
                rect,
                CornerRadius::same(5),
                Color32::from_rgb(0x14, 0x17, 0x1F),
                Stroke::new(
                    1.0,
                    if resp.hovered() || resp.dragged() {
                        theme::ACCENT
                    } else {
                        theme::BORDER_CARD
                    },
                ),
                StrokeKind::Inside,
            );
            if let Some(preview) = cached_preview.as_deref() {
                let tex = get_or_rasterize_particle_texture(
                    ui.ctx(),
                    &effect_key,
                    yaw_bucket,
                    time_bucket,
                    width,
                    height,
                    preview,
                );
                let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                p.image(tex.id(), rect.shrink(1.0), uv, Color32::WHITE);
            } else {
                let msg = if de {
                    "Lade Partikel..."
                } else {
                    "Loading particles..."
                };
                p.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    msg,
                    FontId::proportional(10.5),
                    theme::TEXT_MUTED,
                );
            }
        }
    });

    ui.add_space(3.0);
    let meta = if let Some(preview) = cached_preview.as_deref() {
        let layer_n = preview.effect.layers.len();
        let word = if de {
            "Layer"
        } else if layer_n == 1 {
            "layer"
        } else {
            "layers"
        };
        format!("{effect_name} · {layer_n} {word}")
    } else {
        effect_name.to_owned()
    };
    let font = FontId::monospace(9.5);
    let fitted = truncate_to_width(ui.painter(), &meta, &font, ui.available_width().max(40.0));
    ui.label(RichText::new(fitted).font(font).color(theme::TEXT_MUTED));
}

#[allow(clippy::too_many_arguments)]
fn get_or_rasterize_particle_texture(
    ctx: &egui::Context,
    effect_key: &str,
    yaw_bucket: i32,
    time_bucket: u64,
    width: u32,
    height: u32,
    preview: &StreamedParticleEffect,
) -> TextureHandle {
    let cache_id = egui::Id::unique("omni_particle_preview_3d_tex_cache");
    let key = (
        effect_key.to_owned(),
        yaw_bucket,
        time_bucket,
        width,
        height,
    );
    let existing = ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<ParticlePreviewTexCache>(cache_id);
        let tex = cache.textures.get(&key).cloned()?;
        cache.order.retain(|existing| existing != &key);
        cache.order.push_back(key.clone());
        Some(tex)
    });
    if let Some(tex) = existing {
        return tex;
    }

    let rgba = render_particle_preview_software(
        &preview.effect,
        &preview.textures,
        f64::from(yaw_bucket),
        time_bucket as f64 / 30.0,
        width,
        height,
    );
    let img = ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba);
    let handle = ctx.load_texture(
        format!("particle_preview_{effect_key}_{yaw_bucket}_{time_bucket}_{width}x{height}"),
        img,
        TextureOptions::LINEAR,
    );
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<ParticlePreviewTexCache>(cache_id);
        cache.order.retain(|existing| existing != &key);
        while cache.order.len() >= MAX_PARTICLE_PREVIEW_TEX_CACHE {
            if let Some(evicted) = cache.order.pop_front() {
                cache.textures.remove(&evicted);
            }
        }
        cache.order.push_back(key.clone());
        cache.textures.insert(key, handle.clone());
    });
    handle
}
