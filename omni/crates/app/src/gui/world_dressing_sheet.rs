//! Non-modal inline "Straßen, Vegetation & Wasser" floating sheet (`Paket 5.3`).
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits cleanly inside `1280x720`.

use egui::{
    Align, Button, Color32, CornerRadius, FontId, Frame, Layout, Margin, Rect, RichText, Role,
    Sense, Stroke, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{BiomeDressingKind, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::{caption, chip, mini_btn, slider_row};
use crate::gui::state::EditorUiState;
use crate::gui::studio_53_state::{
    DressingTab, UiAction53, WATER_MATERIAL_PRESETS, WorldDressingState, biome_label,
};
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, truncate_to_width,
};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (420.0, 610.0);

/// Renders the non-modal floating "Straßen, Vegetation & Wasser" sheet when open.
pub fn draw_world_dressing_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.terrain_sculpt.dressing.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.terrain_sculpt.dressing.open = false;
        actions.push(UiAction::Action53(UiAction53::OverlayToggleChanged));
        return;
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

    egui::Area::new(egui::Id::unique("omni_world_dressing_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(ui, state, max_w - 24.0, has_disps, de, actions);
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    cw: f32,
    has_disps: bool,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let lang = state.lang;
    let dr = &mut state.terrain_sculpt.dressing;
    let title = pick(de, "Straßen, Vegetation & Wasser", "Roads, Foliage & Water");
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(cw);
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if mini_btn(ui, "X", pick(de, "Schließen", "Close"), vec2(24.0, 22.0)).clicked()
                    {
                        dr.open = false;
                        actions.push(UiAction::Action53(UiAction53::OverlayToggleChanged));
                    }
                });
            });
            let tabs = [
                (DressingTab::Roads, pick(de, "Straßen", "Roads")),
                (DressingTab::Foliage, pick(de, "Vegetation", "Foliage")),
                (DressingTab::Water, pick(de, "Wasser", "Water")),
            ];
            let prev_tab = dr.tab;
            chip_row(ui, cw, 26.0, 4.0, &tabs, &mut dr.tab, theme::ACCENT);
            if dr.tab != prev_tab {
                actions.push(UiAction::Action53(UiAction53::OverlayToggleChanged));
            }
            ui.add_space(2.0);
            match dr.tab {
                DressingTab::Roads => draw_roads_tab(ui, dr, has_disps, de, cw, actions),
                DressingTab::Foliage => draw_foliage_tab(ui, dr, lang, de, cw, actions),
                DressingTab::Water => draw_water_tab(ui, dr, de, cw, actions),
            }
        });
}

fn draw_roads_tab(
    ui: &mut Ui,
    dr: &mut WorldDressingState,
    has_disps: bool,
    de: bool,
    cw: f32,
    actions: &mut Vec<UiAction>,
) {
    caption(ui, pick(de, "WEGPUNKTE", "WAYPOINTS"));
    ui.horizontal(|ui| {
        let cnt = dr.road_waypoints.len();
        let txt = format!("{cnt} {}", pick(de, "Punkte", "points"));
        ui.label(RichText::new(txt).monospace().size(10.5).color(theme::TEXT));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (lbl, w, act) in [
                (
                    pick(de, "Leeren", "Clear"),
                    52.0,
                    UiAction53::ClearRoadWaypoints,
                ),
                (
                    pick(de, "+ Punkt", "+ Point"),
                    60.0,
                    UiAction53::AddCameraTargetWaypoint,
                ),
                (
                    pick(de, "Tal-Route", "Valley Route"),
                    84.0,
                    UiAction53::AddDefaultValleyRoad,
                ),
            ] {
                if mini_btn(ui, lbl, lbl, vec2(w, 22.0)).clicked() {
                    actions.push(UiAction::Action53(act));
                }
            }
        });
    });

    caption(ui, pick(de, "BANKETT-PARAMETER", "TRACK BENCH"));
    slider_row(
        ui,
        pick(de, "Breite", "Width"),
        &mut dr.road_width_hu,
        384.0..=640.0,
        " HU",
        cw,
    );
    slider_row(
        ui,
        pick(de, "Schulter", "Shoulder"),
        &mut dr.road_shoulder_hu,
        128.0..=320.0,
        " HU",
        cw,
    );
    slider_row(
        ui,
        pick(de, "Max. Steigung", "Max Grade"),
        &mut dr.road_max_grade_deg,
        12.0..=28.0,
        "°",
        cw,
    );

    caption(ui, pick(de, "OPTIONEN", "OPTIONS"));
    checkbox(
        ui,
        &mut dr.place_road_overlays,
        pick(de, "Straßen-Overlays", "Road Overlays"),
    );
    checkbox(
        ui,
        &mut dr.place_cliff_overlays,
        pick(de, "Klippen-Overlays", "Cliff Overlays"),
    );
    if checkbox(
        ui,
        &mut dr.show_road_preview,
        pick(de, "3D-Routenvorschau", "3D Road Preview"),
    ) {
        actions.push(UiAction::Action53(UiAction53::OverlayToggleChanged));
    }

    if let Some(deg) = dr.last_road_max_grade_deg {
        let limit = dr.road_max_grade_deg;
        let over = deg > limit;
        let col = if over { theme::WARN } else { theme::SUCCESS };
        let txt = match (de, over) {
            (true, true) => format!("Max. Steigung: {deg:.1}° (> {limit:.0}°!)"),
            (false, true) => format!("Max grade: {deg:.1}° (> {limit:.0}°!)"),
            (true, false) => format!("Max. Steigung: {deg:.1}° (<= {limit:.0}°)"),
            (false, false) => format!("Max grade: {deg:.1}° (<= {limit:.0}°)"),
        };
        badge_strip(ui, cw, col, &txt);
    }
    ui.add_space(2.0);
    let cta = pick(de, "Bankett & Straße anwenden", "Apply Road Bench");
    if btn(ui, cw, 30.0, cta, has_disps, true).clicked() {
        actions.push(UiAction::Action53(UiAction53::GradeRoadSpline));
    }
}

fn draw_foliage_tab(
    ui: &mut Ui,
    dr: &mut WorldDressingState,
    lang: Lang,
    de: bool,
    cw: f32,
    actions: &mut Vec<UiAction>,
) {
    caption(ui, pick(de, "BIOM-PRESET", "BIOME PRESET"));
    for row in BiomeDressingKind::ALL.chunks_exact(3) {
        let items = [
            (row[0], biome_label(row[0], lang)),
            (row[1], biome_label(row[1], lang)),
            (row[2], biome_label(row[2], lang)),
        ];
        chip_row(ui, cw, 28.0, 5.0, &items, &mut dr.biome, theme::SUCCESS);
    }

    caption(ui, pick(de, "STREUUNG", "SCATTER"));
    slider_row(
        ui,
        "Radius",
        &mut dr.spray_radius_hu,
        192.0..=1536.0,
        " HU",
        cw,
    );
    slider_row(
        ui,
        pick(de, "Abstand", "Spacing"),
        &mut dr.spray_spacing_hu,
        96.0..=384.0,
        " HU",
        cw,
    );

    caption(ui, pick(de, "OPTIONEN", "OPTIONS"));
    checkbox(
        ui,
        &mut dr.align_to_normal,
        pick(de, "An Hang ausrichten", "Align to Slope"),
    );
    checkbox(ui, &mut dr.snap_to_terrain, "Smart Prop Snap");
    checkbox(
        ui,
        &mut dr.apply_four_tier_fades,
        pick(de, "4-Stufen-Prop-Fade", "4-Tier Prop Fade"),
    );

    ui.add_space(2.0);
    if btn(
        ui,
        cw,
        30.0,
        pick(de, "Prop-Zone sprühen", "Spray Prop Zone"),
        true,
        true,
    )
    .clicked()
    {
        actions.push(UiAction::Action53(UiAction53::SprayProps));
    }
    let half = ((cw - 6.0) * 0.5).floor().max(110.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if btn(
            ui,
            half,
            28.0,
            pick(de, "Basis dekorieren", "Dress Base Area"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action53(UiAction53::DressBaseArea));
        }
        if btn(ui, cw - 6.0 - half, 28.0, "Smart Snap + Fade", true, false).clicked() {
            actions.push(UiAction::Action53(UiAction53::ApplyBatchPropFades));
        }
    });
}

fn draw_water_tab(
    ui: &mut Ui,
    dr: &mut WorldDressingState,
    de: bool,
    cw: f32,
    actions: &mut Vec<UiAction>,
) {
    caption(ui, pick(de, "VOLUMEN", "VOLUME"));
    slider_row(
        ui,
        pick(de, "Wasserstand Z", "Water Level Z"),
        &mut dr.water_level_z,
        -256.0..=512.0,
        " HU",
        cw,
    );
    slider_row(
        ui,
        pick(de, "Halbe Ausdehnung", "Half-Extent"),
        &mut dr.water_half_extent_hu,
        128.0..=2048.0,
        " HU",
        cw,
    );

    caption(ui, "MATERIAL");
    let mut mat_idx = WATER_MATERIAL_PRESETS
        .iter()
        .position(|&(_, m)| dr.water_material.eq_ignore_ascii_case(m))
        .unwrap_or(0);
    let prev = mat_idx;
    let items = [
        (0, WATER_MATERIAL_PRESETS[0].0),
        (1, WATER_MATERIAL_PRESETS[1].0),
        (2, WATER_MATERIAL_PRESETS[2].0),
    ];
    chip_row(ui, cw, 26.0, 5.0, &items, &mut mat_idx, theme::ACCENT);
    if mat_idx != prev {
        dr.water_material = WATER_MATERIAL_PRESETS[mat_idx].1.to_owned();
    }

    caption(ui, pick(de, "OPTIONEN", "OPTIONS"));
    let mut shore = dr.paint_shoreline_alpha && dr.place_shoreline_overlays;
    if checkbox(
        ui,
        &mut shore,
        pick(de, "Ufer-Alpha & Overlays", "Shoreline Alpha & Overlays"),
    ) {
        dr.paint_shoreline_alpha = shore;
        dr.place_shoreline_overlays = shore;
    }
    checkbox(
        ui,
        &mut dr.auto_bind_cubemaps,
        pick(de, "Auto-Cubemaps binden", "Auto-bind Cubemaps"),
    );
    if checkbox(
        ui,
        &mut dr.show_ford_depth_overlay,
        pick(
            de,
            "Furt-/Ertrink-Tiefe (48-64 HU)",
            "Ford/Drown Depth (48-64 HU)",
        ),
    ) {
        actions.push(UiAction::Action53(UiAction53::OverlayToggleChanged));
    }

    draw_depth_strip(ui, dr, de, cw);
    ui.add_space(2.0);
    if btn(
        ui,
        cw,
        30.0,
        pick(de, "Source-Wasser einfügen", "Insert Source Water"),
        true,
        true,
    )
    .clicked()
    {
        actions.push(UiAction::Action53(UiAction53::CreateWaterVolume));
    }
    if btn(
        ui,
        cw,
        28.0,
        pick(de, "Wasser-Cubemaps binden", "Bind Water Cubemaps"),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action53(UiAction53::BindWaterCubemaps));
    }
}

fn draw_depth_strip(ui: &mut Ui, dr: &WorldDressingState, de: bool, cw: f32) {
    let (sh, ca, dn) = (
        dr.cached_shallow_count,
        dr.cached_caution_count,
        dr.cached_drown_count,
    );
    let tiles = [
        (
            Color32::from_rgb(0x28, 0xD1, 0x7C),
            format!("{} <=48: {sh}", pick(de, "Furt", "Ford")),
        ),
        (
            Color32::from_rgb(0xF5, 0xB8, 0x2E),
            format!("48-64 HU: {ca}"),
        ),
        (
            Color32::from_rgb(0xEF, 0x44, 0x44),
            format!("{} >64: {dn}", pick(de, "Ertrink", "Drown")),
        ),
    ];
    let tip = pick(
        de,
        "Panzer-Tiefe: Furt <= 48 HU (sicher), Vorsicht 48-64 HU, Ertrinken > 64 HU",
        "Tank depth: Ford <= 48 HU (safe), Caution 48-64 HU, Drown > 64 HU",
    );
    let summary = format!("{} · {} · {}", tiles[0].1, tiles[1].1, tiles[2].1);
    let (gap, inner_w) = (4.0, (cw - 16.0).max(160.0));
    let tile_w = ((inner_w - gap * 2.0) / 3.0).floor().max(48.0);
    Frame::NONE
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_width(inner_w);
            let (rect, resp) = ui.allocate_exact_size(vec2(inner_w, 18.0), Sense::hover());
            resp.widget_info(|| WidgetInfo::labeled(Role::Label, true, &summary));
            let _ = resp.on_hover_text(tip);
            let (p, font) = (ui.painter(), FontId::monospace(9.0));
            for (i, (dot, seg)) in tiles.into_iter().enumerate() {
                let x0 = rect.left() + i as f32 * (tile_w + gap);
                let tw = if i == 2 {
                    (rect.right() - x0).max(tile_w)
                } else {
                    tile_w
                };
                let tr = Rect::from_min_size(pos2(x0, rect.top()), vec2(tw, rect.height()));
                let cp = p.with_clip_rect(tr);
                cp.circle_filled(pos2(tr.left() + 4.0, tr.center().y), 3.0, dot);
                let txt = truncate_to_width(&cp, &seg, &font, (tw - 12.0).max(16.0));
                cp.text(
                    pos2(tr.left() + 10.0, tr.center().y),
                    egui::Align2::LEFT_CENTER,
                    txt,
                    font.clone(),
                    theme::TEXT,
                );
            }
        });
}

fn badge_strip(ui: &mut Ui, cw: f32, col: Color32, text: &str) {
    Frame::NONE
        .fill(CHIP_ACTIVE_BG)
        .stroke(Stroke::new(1.0, CHIP_ACTIVE_BORDER))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_width((cw - 18.0).max(160.0));
            ui.horizontal(|ui| {
                let (drect, _) = ui.allocate_exact_size(vec2(8.0, 12.0), Sense::hover());
                ui.painter().circle_filled(drect.center(), 3.0, col);
                ui.label(
                    RichText::new(text)
                        .monospace()
                        .size(9.5)
                        .color(CHIP_ACTIVE_TEXT),
                );
            });
        });
}

fn chip_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    cw: f32,
    h: f32,
    gap: f32,
    items: &[(T, &str); 3],
    selected: &mut T,
    accent: Color32,
) {
    let w = ((cw - gap * 2.0) / 3.0).floor().max(72.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(val, label)) in items.iter().enumerate() {
            let tw = if i == 2 {
                (cw - (w + gap) * 2.0).max(w)
            } else {
                w
            };
            if chip(ui, tw, h, label, *selected == val, Some(accent)).clicked() {
                *selected = val;
            }
        }
    });
}

fn btn(ui: &mut Ui, w: f32, h: f32, label: &str, enabled: bool, primary: bool) -> egui::Response {
    let (fill, border, fg) = if !enabled {
        (
            Color32::from_rgb(0x18, 0x1B, 0x22),
            theme::BORDER,
            theme::TEXT_SUBTLE,
        )
    } else if primary {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT)
    };
    let text = RichText::new(label)
        .size(if primary { 11.5 } else { 10.5 })
        .color(fg);
    let r = ui.add_enabled(
        enabled,
        Button::new(if primary { text.strong() } else { text })
            .fill(fill)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(w, h)),
    );
    r.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));
    crate::gui::help_tips::with_help_tip(r, ui, label)
}

fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> bool {
    let v = *checked;
    let resp = ui.checkbox(checked, RichText::new(label).size(10.5).color(theme::TEXT));
    resp.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, v, label));
    crate::gui::help_tips::with_help_tip(resp, ui, label).changed()
}

const fn pick<'a>(de: bool, d: &'a str, e: &'a str) -> &'a str {
    if de { d } else { e }
}
