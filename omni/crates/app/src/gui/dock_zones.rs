//! Left Studio Dock panel for the `Z` Zones tool (`Paket 6.2`):
//! Category filter, all 13 color-coded Empires/Bot/Clip zones, Box/Polygon shape switch,
//! Team selector, Height chips, TriggerHurt damage slider, Polygon controls, and 1-click placement.

use egui::{
    Align2, Button, Color32, FontId, RichText, Role, Sense, Stroke, StrokeKind, TextEdit, Ui,
    WidgetInfo, pos2, vec2,
};
use omni_session::{MapZoneCategory, MapZoneKind, MapZoneTeam, map_zone_spec};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::chip;
use crate::gui::state::EditorUiState;
use crate::gui::studio_62_state::{UiAction62, ZoneDrawShape};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

const HEIGHT_PRESETS_HU: [f64; 3] = [192.0, 384.0, 1024.0];

/// Renders the contextual Left Dock body when `ToolKind::Zones` is active.
pub(crate) fn draw_zones_dock_panel(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let cw = ui.available_width();
    let z = &mut state.studio_42b.tactics_62.zone;
    let mut dirty_overlay = false;

    ui.spacing_mut().item_spacing.y = 2.0;
    dock_eyebrow(ui, t("ZONEN-KATEGORIE", "ZONE CATEGORY"));
    let cats = [
        (None, t("Alle", "All")),
        (Some(MapZoneCategory::Clip), "Clip"),
        (Some(MapZoneCategory::Empires), "Empires"),
        (Some(MapZoneCategory::Bot), "Bot"),
    ];
    let cat_w = ((cw - 9.0) * 0.25).floor().max(42.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (i, &(val, lbl)) in cats.iter().enumerate() {
            let wi = if i == 3 {
                (cw - (cat_w + 3.0) * 3.0).max(cat_w)
            } else {
                cat_w
            };
            if chip(ui, wi, 20.0, lbl, z.category_filter == val, None).clicked() {
                z.category_filter = val;
            }
        }
    });

    dock_eyebrow(ui, t("13 ZONEN-TYPEN", "13 ZONE TYPES"));
    for &kind in &MapZoneKind::ALL {
        let spec = map_zone_spec(kind);
        if z.category_filter.is_some_and(|c| spec.category != c) {
            continue;
        }
        let lbl = if de { spec.label_de } else { spec.label_en };
        let [r, g, b, _] = spec.color_rgba;
        let swatch = Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8);
        if zone_type_row(ui, cw, lbl, swatch, z.selected_kind == kind).clicked() {
            z.selected_kind = kind;
            dirty_overlay = true;
        }
    }

    ui.add_space(2.0);
    dock_eyebrow(ui, t("FORM", "SHAPE"));
    let half_w = ((cw - 4.0) * 0.5).floor().max(64.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if chip(
            ui,
            half_w,
            20.0,
            "Box",
            z.shape == ZoneDrawShape::Box,
            Some(theme::ACCENT),
        )
        .clicked()
            && z.shape != ZoneDrawShape::Box
        {
            z.shape = ZoneDrawShape::Box;
            z.clear_draft();
            dirty_overlay = true;
        }
        let rw = (cw - half_w - 4.0).max(half_w);
        if chip(
            ui,
            rw,
            20.0,
            "Polygon",
            z.shape == ZoneDrawShape::Polygon,
            Some(theme::ACCENT),
        )
        .clicked()
            && z.shape != ZoneDrawShape::Polygon
        {
            z.shape = ZoneDrawShape::Polygon;
            z.clear_draft();
            dirty_overlay = true;
        }
    });

    let active_spec = map_zone_spec(z.selected_kind);
    if active_spec.supports_team {
        let team_eyebrow = match z.selected_kind {
            MapZoneKind::InfantryRestrict
            | MapZoneKind::VehicleRepair
            | MapZoneKind::VehicleSpawn => t("ERLAUBT / AKTIV FÜR", "ALLOWS / ENABLED FOR"),
            _ => t("SPERREN / BETRIFFT", "AFFECTS / BLOCKS"),
        };
        dock_eyebrow(ui, team_eyebrow);
        let teams = [
            (MapZoneTeam::All, t("Alle", "All")),
            (MapZoneTeam::Be, "BE"),
            (MapZoneTeam::Nf, "NF"),
        ];
        let tw = ((cw - 6.0) / 3.0).floor().max(48.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for (i, &(tm, lbl)) in teams.iter().enumerate() {
                let wi = if i == 2 {
                    (cw - (tw + 3.0) * 2.0).max(tw)
                } else {
                    tw
                };
                if chip(ui, wi, 20.0, lbl, z.team == tm, Some(theme::ACCENT)).clicked() {
                    z.team = tm;
                }
            }
        });
    }

    dock_eyebrow(ui, t("HÖHE (HU)", "HEIGHT (HU)"));
    let hw = ((cw - 6.0) / 3.0).floor().max(48.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (i, &h_val) in HEIGHT_PRESETS_HU.iter().enumerate() {
            let wi = if i == 2 {
                (cw - (hw + 3.0) * 2.0).max(hw)
            } else {
                hw
            };
            let lbl = format!("{h_val:.0} HU");
            let selected = (z.height_hu - h_val).abs() < 0.5;
            if chip(ui, wi, 20.0, &lbl, selected, Some(theme::ACCENT)).clicked() {
                z.height_hu = h_val;
                dirty_overlay = true;
            }
        }
    });

    if z.selected_kind == MapZoneKind::TriggerHurt {
        let dl = ui.label(
            RichText::new(t("Schaden (HP/s)", "Damage (HP/s)"))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        let sld = egui::Slider::new(&mut z.damage, 1..=500).suffix(" HP");
        ui.add(sld).labelled_by(dl.id);
    }

    if active_spec.category == MapZoneCategory::Bot {
        let tl = ui.label(
            RichText::new(t("Bot Nav-Tags", "Bot Nav Tags"))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        let te = TextEdit::singleline(&mut z.nav_tags)
            .desired_width(cw)
            .hint_text("tank, infantry");
        ui.add(te).labelled_by(tl.id);
    }

    if z.shape == ZoneDrawShape::Polygon {
        let pts = z.polygon_pts_xy.len();
        let cnt_txt = if de {
            format!("Polygon-Punkte: {pts} (min. 3)")
        } else {
            format!("Polygon vertices: {pts} (min 3)")
        };
        ui.label(RichText::new(cnt_txt).size(10.5).color(theme::TEXT_MUTED));
        let bw = ((cw - 4.0) * 0.5).floor().max(64.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let finish_lbl = t("Fertigstellen", "Finish");
            let fbtn = ui.add_enabled(
                pts >= 3,
                Button::new(
                    RichText::new(finish_lbl)
                        .size(11.0)
                        .color(theme::PLAY_TEXT)
                        .strong(),
                )
                .fill(theme::PLAY_BG)
                .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
                .corner_radius(theme::RADIUS_SM)
                .min_size(vec2(bw, 26.0)),
            );
            fbtn.widget_info(|| WidgetInfo::labeled(Role::Button, pts >= 3, finish_lbl));
            if crate::gui::help_tips::with_help_tip(fbtn, ui, finish_lbl).clicked() {
                actions.push(UiAction::Action62(UiAction62::FinishZonePolygon));
            }
            let cancel_lbl = t("Abbrechen", "Cancel");
            let cbtn = ui.add_enabled(
                pts > 0,
                Button::new(RichText::new(cancel_lbl).size(11.0).color(theme::TEXT))
                    .fill(theme::SURFACE_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                    .corner_radius(theme::RADIUS_SM)
                    .min_size(vec2((cw - bw - 4.0).max(bw), 26.0)),
            );
            cbtn.widget_info(|| WidgetInfo::labeled(Role::Button, pts > 0, cancel_lbl));
            if crate::gui::help_tips::with_help_tip(cbtn, ui, cancel_lbl).clicked() {
                actions.push(UiAction::Action62(UiAction62::CancelZonePolygon));
            }
        });
    }

    ui.add_space(4.0);
    let place_lbl = t("Zone am Fokus platzieren", "Place Zone at Focus");
    let pbtn = ui.add(
        Button::new(
            RichText::new(place_lbl)
                .size(11.0)
                .color(theme::PLAY_TEXT)
                .strong(),
        )
        .fill(theme::PLAY_BG)
        .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(cw, 24.0)),
    );
    pbtn.widget_info(|| WidgetInfo::labeled(Role::Button, true, place_lbl));
    if crate::gui::help_tips::with_help_tip(pbtn, ui, place_lbl).clicked() {
        actions.push(UiAction::Action62(UiAction62::PlaceZoneActive));
    }

    let hint = match z.shape {
        ZoneDrawShape::Box => t(
            "Im Viewport ziehen für Box-Zone.",
            "Drag in viewport to draw box zone.",
        ),
        ZoneDrawShape::Polygon => t(
            "Klicken für Eckpunkte, Enter schließt.",
            "Click vertices, Enter finishes polygon.",
        ),
    };
    ui.label(RichText::new(hint).size(9.5).color(theme::TEXT_SUBTLE));

    if dirty_overlay {
        actions.push(UiAction::Action62(UiAction62::OverlayChanged));
    }
}

fn zone_type_row(
    ui: &mut Ui,
    width: f32,
    label: &str,
    swatch: Color32,
    active: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 19.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border, fg) = if active {
            (theme::ACCENT_SOFT, theme::ACCENT, theme::TEXT_TITLE)
        } else if resp.hovered() {
            (
                theme::SURFACE_HOVER,
                theme::BORDER_STRONG,
                theme::TEXT_TITLE,
            )
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT)
        };
        p.rect(
            rect,
            theme::RADIUS_SM,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let sw_rect = egui::Rect::from_center_size(
            pos2(rect.left() + 10.0, rect.center().y),
            vec2(10.0, 10.0),
        );
        p.rect_filled(sw_rect, egui::CornerRadius::same(2), swatch);
        let font = FontId::proportional(10.5);
        let fitted = truncate_to_width(p, label, &font, (rect.width() - 26.0).max(40.0));
        p.text(
            pos2(rect.left() + 20.0, rect.center().y),
            Align2::LEFT_CENTER,
            fitted,
            font,
            fg,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}
