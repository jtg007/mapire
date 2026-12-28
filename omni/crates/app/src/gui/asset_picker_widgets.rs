//! Asset Browser rows, 2-column VPK Material thumbnail tiles, Skin stepper capsule,
//! Selected Prop footer, and localized category labels for `asset_picker.rs`.

use std::collections::{BTreeMap, VecDeque};

use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Rect, Role, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{MdlHeaderInfo, PropCatalogEntry, PropCategory, Session};

use crate::gui::asset_picker_labels::{material_fallback_color, material_tooltip};
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, ROW_DIVIDER, ROW_HOVER, ROW_SELECTED,
    RowBadge, WELL_BG, WELL_BORDER, paint_micro_badge, truncate_to_width,
};
use crate::gui::theme;

const MAX_THUMBS_PER_FRAME: usize = 2;
const THUMB_MAX_DIM: u32 = 64;
const MAX_THUMB_CACHE: usize = 384;

#[derive(Default, Clone)]
struct VpkThumbCache {
    epoch: u64,
    textures: BTreeMap<String, Option<TextureHandle>>,
    order: VecDeque<String>,
}

/// Clears decoded VPK/custom material thumbnails whenever Paket 7.1a refreshes custom asset roots.
pub(crate) fn sync_thumb_cache_epoch(ctx: &egui::Context, epoch: u64) {
    let cache_id = egui::Id::unique("omni_vpk_thumb_cache");
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<VpkThumbCache>(cache_id);
        if cache.epoch != epoch {
            cache.epoch = epoch;
            cache.textures.clear();
            cache.order.clear();
        }
    });
}

/// Recessed `[ - | Skin 0 | + ]` stepper capsule aligned cleanly with the `Static | Dyn` track.
pub(crate) fn skin_stepper_capsule(
    ui: &mut Ui,
    id_salt: &str,
    session: &Session,
    state: &mut EditorUiState,
    max_skins: i32,
    width: f32,
) {
    let de = state.lang == Lang::De;
    let skin = &mut state.active_prop_skin;
    let (rect, _) = ui.allocate_exact_size(vec2(width, 24.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect(
            rect,
            theme::RADIUS_MD,
            WELL_BG,
            Stroke::new(1.0, WELL_BORDER),
            StrokeKind::Inside,
        );
    }
    let btn_w = 22.0;
    let dec_r_rect = Rect::from_min_max(
        pos2(rect.left() + 1.0, rect.top() + 1.0),
        pos2(rect.left() + btn_w, rect.bottom() - 1.0),
    );
    let inc_r_rect = Rect::from_min_max(
        pos2(rect.right() - btn_w, rect.top() + 1.0),
        pos2(rect.right() - 1.0, rect.bottom() - 1.0),
    );

    let clean_model = state.active_prop_model.replace('\\', "/");
    let banned = session.assets().banned_models();
    let prev_target = (0..*skin)
        .rev()
        .find(|&cand| banned.check_static_prop(&clean_model, cand).is_none());
    let next_target = ((*skin + 1)..max_skins)
        .find(|&cand| banned.check_static_prop(&clean_model, cand).is_none());
    let can_dec = prev_target.is_some();
    let can_inc = next_target.is_some();
    let dec_r = ui.interact(
        dec_r_rect,
        ui.make_persistent_id((id_salt, "dec")),
        if can_dec {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let inc_r = ui.interact(
        inc_r_rect,
        ui.make_persistent_id((id_salt, "inc")),
        if can_inc {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let prev_lbl = if de {
        "Vorheriger Skin"
    } else {
        "Previous skin"
    };
    let next_lbl = if de { "Nächster Skin" } else { "Next skin" };
    dec_r.widget_info(|| WidgetInfo::labeled(Role::Button, can_dec, prev_lbl));
    inc_r.widget_info(|| WidgetInfo::labeled(Role::Button, can_inc, next_lbl));
    let skin_tip = if de {
        "Farb-/Textur-Variante (Skin) für neu platzierte Modelle wählen (defekte Engine-Skins werden übersprungen)."
    } else {
        "Select texture/camouflage variant (skin) for newly placed props (broken engine skins are skipped)."
    };
    let dec_r = dec_r.on_hover_text(skin_tip);
    let inc_r = inc_r.on_hover_text(skin_tip);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        for (r, sym, enabled, hov) in [
            (dec_r_rect, "-", can_dec, dec_r.hovered()),
            (inc_r_rect, "+", can_inc, inc_r.hovered()),
        ] {
            if enabled && hov {
                p.rect_filled(r, CornerRadius::same(4), theme::SURFACE_HOVER);
            }
            let fg = if !enabled {
                theme::TEXT_SUBTLE
            } else if hov {
                theme::TEXT_TITLE
            } else {
                theme::TEXT_MUTED
            };
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                sym,
                FontId::proportional(12.0),
                fg,
            );
        }
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            format!("Skin {skin}"),
            FontId::monospace(10.0),
            theme::TEXT,
        );
    }
    if let Some(prev) = prev_target
        && dec_r.clicked()
    {
        *skin = prev;
        ui.ctx().request_repaint();
    }
    if let Some(next) = next_target
        && inc_r.clicked()
    {
        *skin = next;
        ui.ctx().request_repaint();
    }
}

/// Compact pinned footer summary for the currently active `.mdl` prop (bottom of Prop Browser).
pub(crate) fn draw_selected_prop_footer(
    ui: &mut Ui,
    state: &EditorUiState,
    session: &Session,
    hdr: Option<&MdlHeaderInfo>,
) {
    let de = state.lang == Lang::De;
    let fname = state
        .active_prop_model
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&state.active_prop_model);
    let foliage = omni_session::is_foliage_model(&state.active_prop_model);
    let banned_warn = session
        .assets()
        .banned_models()
        .check_static_prop(&state.active_prop_model, state.active_prop_skin);

    let full_w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(full_w, 40.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let border = if banned_warn.is_some() {
            theme::WARN_BORDER
        } else {
            theme::BORDER_CARD
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            Color32::from_rgb(0x18, 0x1B, 0x23),
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let tag_badge = if banned_warn.is_some() {
            Some(RowBadge {
                text: if de { "GESPERRT" } else { "BANNED" },
                bg: theme::WARN_BG,
                border: theme::WARN_BORDER,
                fg: theme::WARN_TEXT,
            })
        } else if foliage {
            Some(RowBadge {
                text: "VRAD",
                bg: theme::SUCCESS_BG,
                border: theme::SUCCESS_BORDER,
                fg: theme::SUCCESS_TEXT,
            })
        } else {
            hdr.map(|h| RowBadge {
                text: if !h.is_static_prop {
                    "DYN"
                } else if de {
                    "STATISCH"
                } else {
                    "STATIC"
                },
                bg: CHIP_ACTIVE_BG,
                border: CHIP_ACTIVE_BORDER,
                fg: CHIP_ACTIVE_TEXT,
            })
        };

        let badge_w = tag_badge.map_or(0.0, |b| {
            paint_micro_badge(p, pos2(rect.right() - 7.0, rect.top() + 12.0), b) + 6.0
        });
        let title_font = FontId::proportional(11.0);
        let title_str = truncate_to_width(
            p,
            fname,
            &title_font,
            (rect.width() - 16.0 - badge_w).max(40.0),
        );
        p.text(
            pos2(rect.left() + 8.0, rect.top() + 12.0),
            Align2::LEFT_CENTER,
            title_str,
            title_font,
            theme::TEXT_TITLE,
        );

        let line2 = if banned_warn.is_some() {
            if de {
                "Skin gesperrt — Skin wechseln".to_owned()
            } else {
                "Skin banned — switch skin".to_owned()
            }
        } else if let Some(h) = hdr {
            let wx = (h.hull_max[0] - h.hull_min[0]).abs();
            let wy = (h.hull_max[1] - h.hull_min[1]).abs();
            let wz = (h.hull_max[2] - h.hull_min[2]).abs();
            let skin_word = match (h.skin_count, de) {
                (1, true) => "Skin",
                (_, true) => "Skins",
                (1, false) => "skin",
                (_, false) => "skins",
            };
            format!(
                "{wx:.0}×{wy:.0}×{wz:.0} HU  ·  {} {skin_word}",
                h.skin_count
            )
        } else {
            state.active_prop_class.classname().to_owned()
        };
        let l2_font = FontId::monospace(9.5);
        p.text(
            pos2(rect.left() + 8.0, rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, &line2, &l2_font, (rect.width() - 16.0).max(24.0)),
            l2_font,
            if banned_warn.is_some() {
                theme::WARN
            } else {
                theme::TEXT_MUTED
            },
        );
    }
    let _ = resp.on_hover_text(&state.active_prop_model);
}

/// Flat scannable row inside a recessed list well (or subtle card in wide Bottom Shelf grid).
#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_asset_row(
    ui: &mut Ui,
    dot: Color32,
    title: &str,
    sub: &str,
    badge: Option<RowBadge<'_>>,
    selected: bool,
    width: f32,
    shelf_card: bool,
) -> bool {
    let w = width.max(120.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, title));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if selected {
            ROW_SELECTED
        } else if resp.hovered() {
            ROW_HOVER
        } else if shelf_card {
            Color32::from_rgb(0x16, 0x19, 0x20)
        } else {
            Color32::TRANSPARENT
        };
        if shelf_card {
            let brd = if selected {
                theme::ACCENT
            } else if resp.hovered() {
                theme::BORDER_STRONG
            } else {
                WELL_BORDER
            };
            p.rect(
                rect,
                CornerRadius::same(5),
                bg,
                Stroke::new(1.0, brd),
                StrokeKind::Inside,
            );
        } else {
            if bg != Color32::TRANSPARENT {
                p.rect_filled(rect, CornerRadius::ZERO, bg);
            }
            p.line_segment(
                [
                    pos2(rect.left() + 8.0, rect.bottom() - 0.5),
                    pos2(rect.right() - 8.0, rect.bottom() - 0.5),
                ],
                Stroke::new(1.0, ROW_DIVIDER),
            );
            if selected {
                let rail = Rect::from_min_max(
                    pos2(rect.left(), rect.top() + 2.0),
                    pos2(rect.left() + 2.5, rect.bottom() - 2.0),
                );
                p.rect_filled(rail, CornerRadius::same(1), theme::ACCENT);
            }
        }

        p.circle_filled(pos2(rect.left() + 12.0, rect.center().y), 3.0, dot);
        let badge_w = badge.map_or(0.0, |b| {
            paint_micro_badge(p, pos2(rect.right() - 7.0, rect.top() + 11.5), b) + 6.0
        });
        let text_x = rect.left() + 22.0;
        let title_w = (rect.right() - text_x - 8.0 - badge_w).max(36.0);
        let sub_w = (rect.right() - text_x - 8.0).max(36.0);
        let t_font = FontId::proportional(11.0);
        let s_font = FontId::proportional(9.5);
        p.text(
            pos2(text_x, rect.top() + 11.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, title, &t_font, title_w),
            t_font,
            if selected {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        if !sub.is_empty() {
            p.text(
                pos2(text_x, rect.bottom() - 9.5),
                Align2::LEFT_CENTER,
                truncate_to_width(p, sub, &s_font, sub_w),
                s_font,
                theme::TEXT_SUBTLE,
            );
        }
    }
    let row_tip = if sub.is_empty() {
        title.to_owned()
    } else {
        format!("{title}\n{sub}")
    };
    let clicked = resp.on_hover_text(row_tip).clicked();
    if clicked {
        ui.ctx().request_repaint();
    }
    clicked
}

pub(crate) fn prop_row_button(
    ui: &mut Ui,
    entry: &PropCatalogEntry,
    selected: bool,
    width: f32,
    shelf_card: bool,
) -> bool {
    let dot = match entry.category {
        PropCategory::Foliage => theme::SUCCESS,
        PropCategory::Rocks => Color32::from_rgb(0xA4, 0x8F, 0x7A),
        PropCategory::Structures => theme::ACCENT,
        PropCategory::Vehicles => theme::WARN,
        PropCategory::Military => Color32::from_rgb(0xE0, 0x6C, 0x75),
        PropCategory::CoverProps | PropCategory::All => Color32::from_rgb(0x7D, 0x9C, 0xC2),
    };
    let skin_lbl;
    let badge = if entry.is_foliage {
        Some(RowBadge {
            text: "VRAD",
            bg: theme::SUCCESS_BG,
            border: theme::SUCCESS_BORDER,
            fg: theme::SUCCESS_TEXT,
        })
    } else if entry.default_skin > 0 {
        skin_lbl = format!("S{}", entry.default_skin);
        Some(RowBadge {
            text: &skin_lbl,
            bg: theme::WARN_BG,
            border: theme::WARN_BORDER,
            fg: theme::WARN_TEXT,
        })
    } else {
        None
    };
    flat_asset_row(
        ui,
        dot,
        &entry.label,
        &entry.folder,
        badge,
        selected,
        width,
        shelf_card,
    )
}

/// Visual 2-column / multi-column Material Thumbnail Tile (`108×72` in dock, `114×78` in shelf).
pub(crate) fn material_thumb_tile(
    ui: &mut Ui,
    material: &str,
    lang: Lang,
    selected: bool,
    width: f32,
    height: f32,
    mut load_thumb: impl FnMut() -> Option<TextureHandle>,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let is_custom = omni_session::global_asset_catalog().is_custom_brush_material(material);
    let a11y = if is_custom {
        format!("{material} CUSTOM")
    } else {
        material.to_owned()
    };
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &a11y));

    if ui.is_rect_visible(rect) {
        let thumb = load_thumb();
        let p = ui.painter();
        let (bg, border, sw) = if selected {
            (ROW_SELECTED, theme::ACCENT, 1.5)
        } else if resp.hovered() {
            (theme::SURFACE_HOVER, theme::BORDER_STRONG, 1.0)
        } else {
            (Color32::from_rgb(0x17, 0x1A, 0x22), WELL_BORDER, 1.0)
        };
        p.rect(
            rect,
            CornerRadius::same(5),
            bg,
            Stroke::new(sw, border),
            StrokeKind::Inside,
        );

        let thumb_rect = Rect::from_min_max(
            pos2(rect.left() + 4.0, rect.top() + 4.0),
            pos2(rect.right() - 4.0, rect.bottom() - 22.0),
        );
        if let Some(tex) = thumb {
            let uv = aspect_cover_uv(tex.resolution_vec2(), thumb_rect.size());
            p.image(tex.id(), thumb_rect, uv, Color32::WHITE);
        } else {
            p.rect_filled(
                thumb_rect,
                CornerRadius::same(3),
                material_fallback_color(material),
            );
        }
        p.rect_stroke(
            thumb_rect,
            CornerRadius::same(3),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 0x16)),
            StrokeKind::Inside,
        );
        if is_custom {
            let pill = Rect::from_min_size(
                pos2(thumb_rect.right() - 44.0, thumb_rect.top() + 3.0),
                vec2(41.0, 13.0),
            );
            p.rect_filled(pill, CornerRadius::same(3), theme::SUCCESS_BG);
            p.rect_stroke(
                pill,
                CornerRadius::same(3),
                Stroke::new(1.0, theme::SUCCESS_BORDER),
                StrokeKind::Inside,
            );
            p.text(
                pill.center(),
                Align2::CENTER_CENTER,
                "CUSTOM",
                FontId::monospace(7.5),
                theme::SUCCESS_TEXT,
            );
        }

        let name = material.rsplit(['/', '\\']).next().unwrap_or(material);
        let font = FontId::proportional(10.0);
        let label = truncate_to_width(p, name, &font, (rect.width() - 10.0).max(20.0));
        p.text(
            pos2(rect.left() + 5.0, rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            label,
            font,
            if selected {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
    }
    let clicked = resp.clicked();
    if clicked {
        ui.ctx().request_repaint();
    }
    let _ = resp.on_hover_text(material_tooltip(material, lang));
    clicked
}

pub(crate) fn fetch_or_decode_thumbnail(
    ctx: &egui::Context,
    session: &Session,
    material: &str,
    decoded_this_frame: &mut usize,
    pending_more: &mut bool,
) -> Option<TextureHandle> {
    let key = material.replace('\\', "/").to_ascii_lowercase();
    let cache_id = egui::Id::unique("omni_vpk_thumb_cache");
    let hit = ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<VpkThumbCache>(cache_id);
        cache.textures.get(&key).cloned()
    });
    if let Some(existing) = hit {
        return existing;
    }
    if !session.assets().has_live_materials() {
        return None;
    }
    if *decoded_this_frame >= MAX_THUMBS_PER_FRAME {
        *pending_more = true;
        return None;
    }
    *decoded_this_frame += 1;
    let handle = session
        .assets()
        .load_texture_thumbnail(material, THUMB_MAX_DIM)
        .map(|tex| {
            let img = ColorImage::from_rgba_unmultiplied(
                [tex.width as usize, tex.height as usize],
                &tex.rgba8,
            );
            ctx.load_texture(format!("vpk_thumb_{key}"), img, TextureOptions::LINEAR)
        });
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<VpkThumbCache>(cache_id);
        while cache.order.len() >= MAX_THUMB_CACHE {
            if let Some(evicted) = cache.order.pop_front() {
                cache.textures.remove(&evicted);
            }
        }
        cache.order.push_back(key.clone());
        cache.textures.insert(key, handle.clone());
    });
    handle
}

fn aspect_cover_uv(tex_size: egui::Vec2, rect_size: egui::Vec2) -> Rect {
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 || rect_size.x <= 0.0 || rect_size.y <= 0.0 {
        return Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    }
    let tex_aspect = tex_size.x / tex_size.y;
    let rect_aspect = rect_size.x / rect_size.y;
    if rect_aspect > tex_aspect {
        let keep_v = (tex_aspect / rect_aspect).clamp(0.2, 1.0);
        let pad = (1.0 - keep_v) * 0.5;
        Rect::from_min_max(pos2(0.0, pad), pos2(1.0, 1.0 - pad))
    } else {
        let keep_u = (rect_aspect / tex_aspect).clamp(0.2, 1.0);
        let pad = (1.0 - keep_u) * 0.5;
        Rect::from_min_max(pos2(pad, 0.0), pos2(1.0 - pad, 1.0))
    }
}
