//! Orbitable 3D StudioMDL preview card inside the 316px Right Inspector (zero disk I/O!).

use std::collections::{BTreeMap, VecDeque};

use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, FontId, Layout, Rect, RichText, Role, Sense,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, WidgetInfo, vec2,
};
use omni_session::{Entity, Session};
use omni_view::{entity_model_lookup_key, entity_skin, render_model_preview_software};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_43b_state::{StreamedPreviewModel, UiAction43b};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

const PREVIEW_W: u32 = 160;
const PREVIEW_H: u32 = 120;
const MAX_PREVIEW_TEX_CACHE: usize = 64;

#[derive(Default, Clone)]
struct PropPreviewTexCache {
    epoch: u64,
    textures: BTreeMap<(String, i32), TextureHandle>,
    order: VecDeque<(String, i32)>,
}

fn sync_prop_preview_cache_epoch(ctx: &egui::Context, epoch: u64) {
    let cache_id = egui::Id::unique("omni_prop_preview_3d_tex_cache");
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<PropPreviewTexCache>(cache_id);
        if cache.epoch != epoch {
            cache.epoch = epoch;
            cache.textures.clear();
            cache.order.clear();
        }
    });
}

/// Renders the compact 160x120 StudioMDL preview card for a selected entity resolving to `.mdl`.
/// Strictly non-blocking: emits `RequestPropPreviewModel` on cache miss instead of reading VPKs.
pub(crate) fn draw_prop_preview_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let Some(model_path) = session
        .assets()
        .resolve_entity_model_path(&entity.classname, &entity.properties)
    else {
        return;
    };
    let de = state.lang == Lang::De;
    let model_key = entity_model_lookup_key(entity);
    let skin = entity_skin(entity);
    let fname = model_path.rsplit(['/', '\\']).next().unwrap_or(&model_path);
    let yaw_deg = if state.studio_43b.prop_preview_yaw_deg.is_finite() {
        state.studio_43b.prop_preview_yaw_deg.rem_euclid(360.0)
    } else {
        35.0
    };
    let yaw_bucket = (yaw_deg.round() as i32).rem_euclid(360);

    let cached_preview = state.studio_43b.preview_model(&model_key).cloned();
    if cached_preview.is_none()
        && state.studio_43b.prop_preview_target_key.as_deref() != Some(model_key.as_str())
    {
        actions.push(UiAction::Action43b(UiAction43b::RequestPropPreviewModel {
            key: model_key.clone(),
            model_path: model_path.clone(),
            skin,
        }));
    }

    theme::studio_card_frame().show(ui, |ui| {
        let header = if de {
            format!("3D-VORSCHAU · {yaw_bucket}°")
        } else {
            format!("3D PREVIEW · {yaw_bucket}°")
        };
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(header)
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_SUBTLE),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let reset_btn = ui.small_button("Reset");
                reset_btn.widget_info(|| {
                    WidgetInfo::labeled(
                        Role::Button,
                        true,
                        if de {
                            "3D-Vorschau zurücksetzen"
                        } else {
                            "Reset 3D Preview"
                        },
                    )
                });
                if crate::gui::help_tips::with_help_tip(reset_btn, ui, "Reset").clicked() {
                    actions.push(UiAction::Action43b(UiAction43b::ResetPropPreviewYaw));
                }
            });
        });
        ui.add_space(5.0);

        ui.vertical_centered(|ui| {
            let (rect, resp) =
                ui.allocate_exact_size(vec2(PREVIEW_W as f32, PREVIEW_H as f32), Sense::drag());
            resp.widget_info(|| {
                WidgetInfo::labeled(
                    Role::Button,
                    true,
                    if de {
                        "3D-Vorschau drehen"
                    } else {
                        "Orbit 3D Preview"
                    },
                )
            });
            let resp = resp.on_hover_text(if de {
                "Mit gedrückter Maustaste links/rechts ziehen, um das 3D-Modell rundum zu drehen."
            } else {
                "Drag left or right to rotate the 3D model preview."
            });

            if resp.dragged() {
                let dx = f64::from(resp.drag_delta().x);
                if dx.abs() > 0.0 {
                    state.studio_43b.prop_preview_yaw_deg = (yaw_deg + dx * 0.9).rem_euclid(360.0);
                    ui.ctx().request_repaint();
                }
            }

            if ui.is_rect_visible(rect) {
                let p = ui.painter();
                p.rect(
                    rect,
                    CornerRadius::same(5),
                    Color32::from_rgb(0x16, 0x1A, 0x22),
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
                    sync_prop_preview_cache_epoch(
                        ui.ctx(),
                        state.studio_42b.assets_71a.thumb_cache_epoch,
                    );
                    let tex =
                        get_or_rasterize_preview_texture(ui.ctx(), &model_key, yaw_bucket, preview);
                    let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    p.image(tex.id(), rect.shrink(1.0), uv, Color32::WHITE);
                } else {
                    let msg = if de {
                        "Lade 3D-Vorschau..."
                    } else {
                        "Loading 3D preview..."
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

        ui.add_space(4.0);
        let meta = if let Some(preview) = cached_preview.as_deref() {
            let sub_n = preview.asset.submeshes.len();
            let sub_word = if de {
                if sub_n == 1 { "Submesh" } else { "Submeshes" }
            } else if sub_n == 1 {
                "submesh"
            } else {
                "submeshes"
            };
            format!("{fname} · Skin {skin} · {sub_n} {sub_word}")
        } else {
            format!("{fname} · Skin {skin}")
        };
        let font = FontId::monospace(9.5);
        let fitted = truncate_to_width(ui.painter(), &meta, &font, ui.available_width().max(40.0));
        ui.label(RichText::new(fitted).font(font).color(theme::TEXT_MUTED));
    });
}

fn get_or_rasterize_preview_texture(
    ctx: &egui::Context,
    model_key: &str,
    yaw_bucket: i32,
    preview: &StreamedPreviewModel,
) -> TextureHandle {
    let cache_id = egui::Id::unique("omni_prop_preview_3d_tex_cache");
    let key = (model_key.to_owned(), yaw_bucket);
    let existing = ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<PropPreviewTexCache>(cache_id);
        cache.textures.get(&key).cloned()
    });
    if let Some(tex) = existing {
        return tex;
    }

    let rgba = render_model_preview_software(
        &preview.asset,
        &preview.textures,
        f64::from(yaw_bucket),
        PREVIEW_W,
        PREVIEW_H,
    );
    let img = ColorImage::from_rgba_unmultiplied([PREVIEW_W as usize, PREVIEW_H as usize], &rgba);
    let handle = ctx.load_texture(
        format!("prop_preview_{model_key}_{yaw_bucket}"),
        img,
        TextureOptions::LINEAR,
    );
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<PropPreviewTexCache>(cache_id);
        while cache.order.len() >= MAX_PREVIEW_TEX_CACHE {
            if let Some(evicted) = cache.order.pop_front() {
                cache.textures.remove(&evicted);
            }
        }
        cache.order.push_back(key.clone());
        cache.textures.insert(key, handle.clone());
    });
    handle
}
