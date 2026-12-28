//! Non-modal inline "Landschaft einfügen" / "Insert Landscape" floating sheet (`Paket 5.2`).
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits cleanly inside `1280x720`.

use egui::{
    Align, Align2, Button, Color32, CornerRadius, DragValue, FontId, Frame, Layout, Margin, Rect,
    RichText, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{LandscapeArchetype, Session, flat_floor_area};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::prop_choice::{draw_prop_page, prop_amount_rows};
use crate::gui::state::EditorUiState;
use crate::gui::studio_52_state::{
    LANDSCAPE_SIZE_PRESETS_HU, LANDSCAPE_TILE_PRESETS, LandscapeGenState, UiAction52,
    archetype_label,
};
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, truncate_to_width,
};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (420.0, 610.0);

/// Renders the non-modal floating "Landschaft einfügen" / "Insert Landscape" sheet when open.
pub fn draw_landscape_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.terrain_sculpt.landscape.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        // First back from the models to the settings, then close.
        if state.terrain_sculpt.landscape.choosing.take().is_none() {
            state.terrain_sculpt.landscape.open = false;
            return;
        }
    }
    let de = state.lang == Lang::De;
    let has_disps = session
        .map()
        .blocks
        .iter()
        .any(|b| b.faces.iter().any(|f| f.displacement.is_some()));
    let max_w = SHEET_MAX.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = SHEET_MAX.1.min((panel_rect.height() - 118.0).max(220.0));
    let ax = SHEET_POS
        .0
        .max(panel_rect.left() + 12.0)
        .min((panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0));
    let ay = panel_rect.top() + 50.0;

    egui::Area::new(egui::Id::unique("omni_landscape_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            let has_floor = flat_floor_area(session.map()).is_some();
            let ground = (has_disps, has_floor);
            draw_sheet_body(ui, state, max_w - 24.0, max_h, ground, de, actions);
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    cw: f32,
    max_h: f32,
    (has_disps, has_floor): (bool, bool),
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let lang = state.lang;
    let ls = &mut state.terrain_sculpt.landscape;
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(cw);
            ui.spacing_mut().item_spacing.y = 5.0;
            if ls.choosing.is_some() {
                let palette = (state.active_prop_model.as_str(), state.active_prop_skin);
                let (props, choosing) = (&mut ls.props, &mut ls.choosing);
                let id = "omni_landscape_models";
                let inner_max_h = (max_h - 20.0).max(180.0);
                draw_prop_page(
                    ui,
                    id,
                    cw,
                    inner_max_h,
                    props,
                    ls.archetype,
                    choosing,
                    palette,
                    de,
                );
                return;
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(pick(de, "Landschaft einfügen", "Insert Landscape"))
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if mini_btn(ui, "X", pick(de, "Schließen", "Close"), vec2(24.0, 22.0)).clicked()
                    {
                        ls.open = false;
                    }
                    // Here it is always in sight and takes no line from the settings below.
                    let label = "Heightmap (PNG/PGM)...";
                    if mini_btn(ui, label, label, vec2(160.0, 22.0)).clicked() {
                        actions.push(UiAction::Action52(UiAction52::PickCustomHeightmap));
                    }
                });
            });
            let scroll_h = (max_h - 86.0).max(140.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_landscape_scroll")
                .auto_shrink([false, true])
                .max_height(scroll_h)
                .show(ui, |ui| {
                    let iw = (cw - 8.0).max(180.0);
                    ui.set_width(iw);
                    ui.spacing_mut().item_spacing.y = 5.0;
                    caption(ui, pick(de, "ARCHETYP", "ARCHETYPE"));
                    draw_archetype_grid(ui, &mut ls.archetype, lang, iw);
                    draw_seed_and_size_rows(ui, ls, has_floor, de, iw);
                    caption(ui, pick(de, "FORM & EROSION", "SHAPE & EROSION"));
                    draw_heightmap_row(ui, ls, de, iw, actions);
                    if has_disps {
                        draw_terrain_picture_row(ui, ls.custom_heightmap.is_some(), de, actions);
                    }
                    slider_row(
                        ui,
                        pick(de, "Höhe", "Height"),
                        &mut ls.amplitude_hu,
                        64.0..=1280.0,
                        " HU",
                        iw,
                    );
                    if ls.custom_heightmap.is_some() {
                        let mut percent = ls.heightmap_weather * 100.0;
                        let label = pick(de, "Verwitterung", "Weathering");
                        if slider_row(ui, label, &mut percent, 0.0..=100.0, " %", iw) {
                            ls.heightmap_weather = (percent / 100.0).clamp(0.0, 1.0);
                        }
                    } else {
                        let mut drops = ls.erosion_droplets as f64;
                        if slider_row(ui, "Erosion", &mut drops, 0.0..=6000.0, "", iw) {
                            ls.erosion_droplets = (drops.round() as usize).min(6000);
                        }
                    }
                    slider_row(
                        ui,
                        pick(de, "Struktur-Kragen", "Structure Collar"),
                        &mut ls.collar_width_hu,
                        32.0..=256.0,
                        " HU",
                        iw,
                    );
                    caption(ui, pick(de, "OPTIONEN", "OPTIONS"));
                    draw_checkboxes(ui, ls, de);
                    caption(ui, pick(de, "PFLANZEN & FELSEN", "PLANTS & ROCKS"));
                    let (props, choosing) = (&mut ls.props, &mut ls.choosing);
                    prop_amount_rows(
                        ui,
                        "omni_landscape",
                        iw,
                        1,
                        props,
                        ls.archetype,
                        choosing,
                        de,
                    );
                });
            ui.add_space(2.0);
            draw_footer(ui, has_disps, de, cw, actions);
        });
}

fn draw_archetype_grid(ui: &mut Ui, selected: &mut LandscapeArchetype, lang: Lang, cw: f32) {
    let (gap, h) = (5.0, 28.0);
    let cell_w = ((cw - gap * 2.0) / 3.0).floor().max(72.0);
    for row in LandscapeArchetype::ALL.chunks_exact(3) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (i, &arch) in row.iter().enumerate() {
                let w = if i == 2 {
                    (cw - (cell_w + gap) * 2.0).max(cell_w)
                } else {
                    cell_w
                };
                let lbl = archetype_label(arch, lang);
                if chip(ui, w, h, lbl, *selected == arch, Some(theme::ACCENT)).clicked() {
                    *selected = arch;
                }
            }
        });
    }
}

fn draw_seed_and_size_rows(
    ui: &mut Ui,
    ls: &mut LandscapeGenState,
    has_floor: bool,
    de: bool,
    cw: f32,
) {
    // Only a map with a flat floor has a size that a landscape could fill.
    let whole_map = ls.whole_map && has_floor;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let lbl = ui.label(RichText::new("Seed").size(10.5).color(theme::TEXT_MUTED));
        let mut seed_i = (ls.seed % 1_000_000) as i64;
        if ui
            .add(DragValue::new(&mut seed_i).range(0..=999_999).speed(1.0))
            .labelled_by(lbl.id)
            .changed()
        {
            ls.seed = seed_i.max(0) as u64;
        }
        let rl = pick(de, "Zufall", "Random");
        if mini_btn(ui, rl, rl, vec2(56.0, 22.0)).clicked() {
            ls.randomize_seed();
        }
        // The tiles of a whole map follow from its size.
        if whole_map {
            return;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for &t in LANDSCAPE_TILE_PRESETS.iter().rev() {
                if chip(
                    ui,
                    38.0,
                    22.0,
                    &format!("{t}x{t}"),
                    ls.tiles_per_side == t,
                    None,
                )
                .clicked()
                {
                    ls.tiles_per_side = t;
                }
            }
            ui.label(
                RichText::new(pick(de, "Kacheln", "Tiles"))
                    .size(10.0)
                    .color(theme::TEXT_SUBTLE),
            );
        });
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(52.0, 22.0),
            egui::Label::new(
                RichText::new(pick(de, "Größe", "Size"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            ),
        );
        let count = if has_floor { 4.0 } else { 3.0 };
        let chip_w = ((cw - 52.0 - 4.0 * count) / count).floor().max(60.0);
        if has_floor {
            let label = pick(de, "Ganze Karte", "Whole map");
            if chip(ui, chip_w, 22.0, label, whole_map, None).clicked() {
                ls.whole_map = true;
            }
        }
        for &span in &LANDSCAPE_SIZE_PRESETS_HU {
            let active = !whole_map && (ls.world_span_hu - span).abs() < 1.0;
            if chip(ui, chip_w, 22.0, &format!("{span:.0} HU"), active, None).clicked() {
                ls.world_span_hu = span;
                ls.whole_map = false;
            }
        }
    });
}

fn draw_checkboxes(ui: &mut Ui, ls: &mut LandscapeGenState, de: bool) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let cliffs = pick(de, "Klippen-Überhänge", "Cliff Overhangs");
        checkbox(ui, &mut ls.cliff_overhangs, cliffs);
        // A loaded picture keeps its own shape.
        if ls.custom_heightmap.is_none() {
            let ramps = pick(de, "Rampen & Korridore", "Ramps & Corridors");
            checkbox(ui, &mut ls.add_corridors, ramps);
            let pockets = pick(de, "Prefab-Pockets", "Prefab Pockets");
            checkbox(ui, &mut ls.add_pockets, pockets);
        }
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let stitch = pick(de, "Auto-Fundament & Anpassen", "Auto-Foundation & Stitch");
        checkbox(ui, &mut ls.auto_foundation_structures, stitch);
        let texture = pick(de, "Prozedurale Textur (_v1)", "Procedural Texture (_v1)");
        checkbox(ui, &mut ls.synthesize_textures, texture);
    });
}

/// Name of the loaded picture with the button that takes it away.
fn draw_heightmap_row(
    ui: &mut Ui,
    ls: &LandscapeGenState,
    de: bool,
    cw: f32,
    actions: &mut Vec<UiAction>,
) {
    let Some(name) = ls.custom_heightmap_name.as_deref() else {
        return;
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let font = FontId::monospace(10.0);
        let short = truncate_to_width(ui.painter(), name, &font, (cw - 48.0).max(48.0));
        Frame::NONE
            .fill(CHIP_ACTIVE_BG)
            .stroke(Stroke::new(1.0, CHIP_ACTIVE_BORDER))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(6, 3))
            .show(ui, |ui| {
                let text = RichText::new(short).monospace().size(10.0);
                ui.label(text.color(CHIP_ACTIVE_TEXT));
            });
        let clr = pick(de, "Heightmap entfernen", "Clear heightmap");
        if mini_btn(ui, "X", clr, vec2(22.0, 22.0)).clicked() {
            actions.push(UiAction::Action52(UiAction52::ClearCustomHeightmap));
        }
    });
}

/// Shape the terrain that is there after the loaded picture, or save it as one.
fn draw_terrain_picture_row(ui: &mut Ui, loaded: bool, de: bool, actions: &mut Vec<UiAction>) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if loaded {
            let label = pick(
                de,
                "Vorhandenes Gelände umformen",
                "Reshape existing terrain",
            );
            if mini_btn(ui, label, label, vec2(184.0, 24.0)).clicked() {
                actions.push(UiAction::Action52(UiAction52::ReshapeTerrain));
            }
        }
        let label = pick(de, "Gelände als Bild...", "Terrain as picture...");
        if mini_btn(ui, label, label, vec2(136.0, 24.0)).clicked() {
            actions.push(UiAction::Action52(UiAction52::ExportHeightmap));
        }
    });
}

fn draw_footer(ui: &mut Ui, has_disps: bool, de: bool, cw: f32, actions: &mut Vec<UiAction>) {
    let gap = 6.0;
    let sec_w = ((cw - gap) * 0.46).floor().max(118.0);
    let pri_w = (cw - gap - sec_w).max(120.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        let sl = pick(de, "An Gebäude anpassen", "Stitch to Structures");
        let tip = if has_disps {
            pick(
                de,
                "Passt bestehendes Terrain an Gebäude-Grundrisse an und setzt Fundamente.",
                "Stitches existing terrain to structure footprints and adds foundations.",
            )
        } else {
            pick(
                de,
                "Zuerst ein Hügel-Gelände oder eine Landschaft in die Karte einfügen.",
                "Insert hill terrain or a landscape into the map first.",
            )
        };
        let (fill, border, fg) = if has_disps {
            (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT)
        } else {
            (
                Color32::from_rgb(0x18, 0x1B, 0x22),
                theme::BORDER,
                theme::TEXT_SUBTLE,
            )
        };
        let sr = ui
            .add_enabled(
                has_disps,
                Button::new(RichText::new(sl).size(11.0).color(fg))
                    .fill(fill)
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(theme::RADIUS_SM)
                    .min_size(vec2(sec_w, 30.0)),
            )
            .on_hover_text(tip)
            .on_disabled_hover_text(tip);
        sr.widget_info(|| WidgetInfo::labeled(Role::Button, has_disps, sl));
        if sr.clicked() {
            actions.push(UiAction::Action52(UiAction52::StitchTerrainToStructures));
        }
        let il = pick(de, "Landschaft einfügen", "Insert Landscape");
        let ir = ui.add(
            Button::new(
                RichText::new(il)
                    .size(11.5)
                    .color(theme::PLAY_TEXT)
                    .strong(),
            )
            .fill(theme::PLAY_BG)
            .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(pri_w, 30.0)),
        );
        ir.widget_info(|| WidgetInfo::labeled(Role::Button, true, il));
        let ir = crate::gui::help_tips::with_help_tip(ir, ui, il);
        if ir.clicked() {
            actions.push(UiAction::Action52(UiAction52::InsertLandscape));
        }
    });
}

pub(crate) fn mini_btn(ui: &mut Ui, text: &str, a11y: &str, size: egui::Vec2) -> egui::Response {
    let r = ui.add(
        Button::new(RichText::new(text).size(10.5).color(theme::TEXT))
            .fill(theme::SURFACE_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
            .corner_radius(theme::RADIUS_SM)
            .min_size(size),
    );
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, a11y));
    crate::gui::help_tips::with_help_tip(r, ui, a11y)
}

pub(crate) fn chip(
    ui: &mut Ui,
    w: f32,
    h: f32,
    label: &str,
    active: bool,
    accent: Option<Color32>,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let (bg, border, fg) = if active {
            (
                CHIP_ACTIVE_BG,
                accent.unwrap_or(CHIP_ACTIVE_BORDER),
                theme::TEXT_TITLE,
            )
        } else if resp.hovered() {
            (
                theme::SURFACE_HOVER,
                theme::BORDER_STRONG,
                theme::TEXT_TITLE,
            )
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED)
        };
        let p = ui.painter();
        p.rect(
            rect,
            theme::RADIUS_SM,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let font = FontId::proportional(10.5);
        let txt = truncate_to_width(p, label, &font, (rect.width() - 8.0).max(20.0));
        p.text(rect.center(), Align2::CENTER_CENTER, txt, font, fg);
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

pub(crate) fn slider_row(
    ui: &mut Ui,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    suffix: &str,
    cw: f32,
) -> bool {
    let mut changed = false;
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        let lbl = ui.horizontal(|ui| {
            let l = ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
            let l = crate::gui::help_tips::with_help_tip(l, ui, label);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:.0}{suffix}", *val))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT),
                );
            });
            l
        });
        ui.spacing_mut().slider_width = (cw - 4.0).max(120.0);
        let resp = ui
            .add(egui::Slider::new(val, range).show_value(false).step_by(1.0))
            .labelled_by(lbl.inner.id);
        resp.widget_info(|| WidgetInfo::labeled(Role::Slider, true, label));
        let resp = crate::gui::help_tips::with_help_tip(resp, ui, label);
        changed = resp.changed();
    });
    changed
}

fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) {
    let v = *checked;
    let r = ui.checkbox(checked, RichText::new(label).size(10.0).color(theme::TEXT));
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, v, label));
    crate::gui::help_tips::with_help_tip(r, ui, label);
}

pub(crate) fn caption(ui: &mut Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(9.5)
            .color(theme::TEXT_SUBTLE)
            .strong(),
    );
}

const fn pick<'a>(de: bool, d: &'a str, e: &'a str) -> &'a str {
    if de { d } else { e }
}
