//! Non-modal inline "Bauplätze & Vorlagen" / "Build Sites & Templates" floating
//! sheet (`Paket 6.1b`). Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits `1280x720`.

use egui::{
    Align, Align2, Button, Color32, CornerRadius, FontId, Frame, Layout, Margin, Rect, RichText,
    Role, Sense, Stroke, StrokeKind, TextEdit, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{
    BiomeDressingKind, ClearanceGaugeResult, ClearanceVehicleProfile, EMPIRES_ENTITY_TEMPLATES,
    EmpBuildingKind, EmpFaction, EmpiresCamoSkin, EmpiresEntityTemplate, GaugeClearanceStatus,
    Session, camo_skin_for_biome, plan_commander_switch_links,
};

use crate::gui::chrome::UiAction;
use crate::gui::commander_switch_tab::draw_commander_switch_tab;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::{caption, chip, mini_btn};
use crate::gui::state::EditorUiState;
use crate::gui::studio_61b_state::{
    ALL_TEMPLATE_CATEGORIES, Empires61bState, Empires61bTab, HeatmapMode, UiAction61b,
    building_label, category_label,
};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (420.0, 610.0);

/// Renders the non-modal floating "Bauplätze & Vorlagen" sheet when open.
pub fn draw_empires_tools_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.empires_61b.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.empires_61b.open = false;
        actions.push(UiAction::Action61b(UiAction61b::OverlayChanged));
        return;
    }
    let (de, biome) = (state.lang == Lang::De, state.terrain_sculpt.dressing.biome);
    let max_w = SHEET_MAX.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = SHEET_MAX.1.min((panel_rect.height() - 118.0).max(220.0));
    let ax = SHEET_POS.0.clamp(
        panel_rect.left() + 12.0,
        (panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0),
    );
    let ay = panel_rect.top() + 50.0;
    egui::Area::new(egui::Id::unique("omni_empires_tools_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            let st = &mut state.studio_42b.empires_61b;
            draw_sheet_body(ui, st, session, biome, max_w - 24.0, de, actions);
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    st: &mut Empires61bState,
    session: &Session,
    biome: BiomeDressingKind,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let title = t("Bauplätze & Vorlagen", "Build Sites & Templates");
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
                    if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                        st.open = false;
                        actions.push(UiAction::Action61b(UiAction61b::OverlayChanged));
                    }
                });
            });
            let tabs = [
                (Empires61bTab::BuildGrid, t("Bauraster", "Build Grid")),
                (Empires61bTab::Templates, t("55+ Vorlagen", "55+ Templates")),
                (Empires61bTab::CommanderSwitch, t("Schalter", "Switch")),
                (Empires61bTab::Camo, "Camo & Sync"),
            ];
            if chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT)) {
                actions.push(UiAction::Action61b(UiAction61b::OverlayChanged));
            }
            ui.add_space(2.0);
            match st.tab {
                Empires61bTab::BuildGrid => draw_build_grid_tab(ui, st, cw, de, actions),
                Empires61bTab::Templates => draw_templates_tab(ui, st, cw, de, actions),
                Empires61bTab::CommanderSwitch => {
                    let picked = session.selection();
                    let links = plan_commander_switch_links(session.map(), &picked, "switch");
                    draw_commander_switch_tab(ui, st, &links, cw, de, actions);
                }
                Empires61bTab::Camo => draw_camo_tab(ui, st, biome, cw, de, actions),
            }
        });
}

fn draw_build_grid_tab(
    ui: &mut Ui,
    st: &mut Empires61bState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let ac = Some(theme::ACCENT);
    let modes = [
        (HeatmapMode::Off, t("Aus", "Off")),
        (
            HeatmapMode::CommanderBuild,
            t("Commander-Bau", "Commander Build"),
        ),
        (
            HeatmapMode::VehicleSlope,
            t("Fahrzeug-Hang", "Vehicle Slope"),
        ),
    ];
    caption(ui, t("HEATMAP-MODUS", "HEATMAP MODE"));
    let mut dirty = chip_row(ui, cw, 25.0, &modes, &mut st.heatmap_mode, ac);

    caption(ui, t("FRAKTION & GEBÄUDE", "FACTION & BUILDING"));
    let factions = [(EmpFaction::Be, "BE"), (EmpFaction::Nf, "NF")];
    dirty |= chip_row(ui, cw, 24.0, &factions, &mut st.faction, ac);
    for chunk in EmpBuildingKind::ALL.chunks_exact(4) {
        let items: Vec<_> = chunk.iter().map(|&k| (k, building_label(k, de))).collect();
        dirty |= chip_row(ui, cw, 24.0, &items, &mut st.building, None);
    }

    caption(ui, t("DURCHFAHRTS-LEHRE", "CLEARANCE GAUGE"));
    let profs = [
        (
            ClearanceVehicleProfile::Infantry,
            t("Infanterie", "Infantry"),
        ),
        (ClearanceVehicleProfile::Apc, "APC"),
        (ClearanceVehicleProfile::HeavyTank, "Heavy"),
        (ClearanceVehicleProfile::Commander, "Comm"),
    ];
    dirty |= chip_row(ui, cw, 24.0, &profs, &mut st.clearance_profile, ac);
    draw_clearance_pill(ui, st.cached_clearance, cw, de);

    let tac_lbl = t(
        "3D-Empires-Overlays (Türme, Radar, VF-Ausfahrt)",
        "3D Empires Overlays (Turrets, Radar, VF Exit)",
    );
    dirty |= checkbox(ui, &mut st.show_tactical_overlays, tac_lbl);
    if dirty {
        actions.push(UiAction::Action61b(UiAction61b::OverlayChanged));
    }

    ui.add_space(2.0);
    caption(ui, t("DACH-EXPLOIT SCHUTZ", "ROOF EXPLOIT GUARD"));
    let n = st.cached_roof_count;
    let (bg, border, fg) = if n == 0 {
        (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
        )
    } else {
        (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
    };
    let badge = if de {
        format!("Unzulässige Dächer: {n}")
    } else {
        format!("Unrestricted roofs: {n}")
    };
    pill_box(ui, cw, bg, border, 5, |ui| {
        ui.label(RichText::new(badge).size(11.0).color(fg).strong());
    });
    let r_lbl = t(
        "Dächer mit emp_comm_restrict sperren",
        "Restrict roofs with emp_comm_restrict",
    );
    if cta_button(ui, cw, r_lbl, n > 0).clicked() {
        actions.push(UiAction::Action61b(UiAction61b::RestrictBuildableRoofs));
    }
}

fn draw_clearance_pill(ui: &mut Ui, result: Option<ClearanceGaugeResult>, cw: f32, de: bool) {
    use GaugeClearanceStatus as S;
    let t = |d, e| if de { d } else { e };
    let (tag, detail, bg, border, fg) = match result {
        Some(r) => {
            let (tag, bg, br, fg) = match r.status {
                S::Pass => (
                    t("Frei", "Clear"),
                    theme::SUCCESS_BG,
                    theme::SUCCESS_BORDER,
                    theme::SUCCESS_TEXT,
                ),
                S::Tight => (
                    t("Eng", "Tight"),
                    theme::WARN_BG,
                    theme::WARN_BORDER,
                    theme::WARN_TEXT,
                ),
                S::Blocked => (
                    t("Blockiert", "Blocked"),
                    theme::ERROR_BG,
                    theme::ERROR_BORDER,
                    theme::ERROR_TEXT,
                ),
            };
            let det = format!(
                "{} {:.0} / H {:.0} HU | {:.1} deg",
                t("B", "W"),
                r.clear_width_hu,
                r.clear_height_hu,
                r.slope_deg
            );
            (tag, det, bg, br, fg)
        }
        None => (
            t("Bereit", "Ready"),
            t("Noch nicht geprüft", "Not yet probed").to_owned(),
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
        ),
    };
    pill_box(ui, cw, bg, border, 4, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(tag).size(11.0).color(fg).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(detail).monospace().size(10.0).color(fg));
            });
        });
    });
}

fn draw_templates_tab(
    ui: &mut Ui,
    st: &mut Empires61bState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let fl = ui.label(
        RichText::new(t("Vorlage filtern", "Filter template"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let edit = TextEdit::singleline(&mut st.template_filter)
        .desired_width(cw)
        .hint_text(t("emp_building_... suchen", "Search emp_* class"));
    ui.add(edit).labelled_by(fl.id);

    let cats: Vec<_> = ALL_TEMPLATE_CATEGORIES
        .iter()
        .map(|&c| (c, category_label(c, de)))
        .collect();
    chip_row(ui, cw, 22.0, &cats[..4], &mut st.template_category, None);
    chip_row(ui, cw, 22.0, &cats[4..], &mut st.template_category, None);
    checkbox(
        ui,
        &mut st.vf_with_mine_restrict,
        t("VF mit emp_mine_restrict", "VF with emp_mine_restrict"),
    );

    let q = st.template_filter.trim().to_ascii_lowercase();
    let matches: Vec<&'static EmpiresEntityTemplate> = EMPIRES_ENTITY_TEMPLATES
        .iter()
        .filter(|e| st.template_category.is_none_or(|c| e.category == c))
        .filter(|e| q.is_empty() || e.classname.to_ascii_lowercase().contains(&q))
        .collect();
    let cnt = if de {
        format!(
            "{} von {} Vorlagen",
            matches.len(),
            EMPIRES_ENTITY_TEMPLATES.len()
        )
    } else {
        format!(
            "{} of {} templates",
            matches.len(),
            EMPIRES_ENTITY_TEMPLATES.len()
        )
    };
    caption(ui, &cnt);

    egui::ScrollArea::vertical()
        .id_salt("omni_empires_templates_scroll")
        .max_height(320.0)
        .show(ui, |ui| {
            ui.set_width((cw - 8.0).max(160.0));
            ui.spacing_mut().item_spacing.y = 3.0;
            if matches.is_empty() {
                ui.label(
                    RichText::new(t("Keine passenden Vorlagen", "No matching templates"))
                        .size(11.0)
                        .color(theme::TEXT_SUBTLE),
                );
                return;
            }
            let rw = ui.available_width();
            for tmpl in matches {
                if template_row(ui, rw, tmpl).clicked() {
                    actions.push(UiAction::Action61b(UiAction61b::PlaceTemplate(
                        tmpl.classname.to_owned(),
                    )));
                }
            }
        });
}

fn template_row(ui: &mut Ui, width: f32, tmpl: &EmpiresEntityTemplate) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 26.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, tmpl.classname));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, br) = if resp.hovered() {
            (theme::SURFACE_HOVER, theme::ACCENT)
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT)
        };
        p.rect(
            rect,
            theme::RADIUS_SM,
            bg,
            Stroke::new(1.0, br),
            StrokeKind::Inside,
        );
        let [r, g, b, _] = tmpl.overlay_color;
        p.circle_filled(
            pos2(rect.left() + 10.0, rect.center().y),
            4.0,
            Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8),
        );
        let (badge, b_bg, b_fg) = if tmpl.is_solid {
            ("Solid", theme::WARN_BG, theme::WARN_TEXT)
        } else {
            ("Point", theme::PLAY_BG, theme::ACCENT)
        };
        let brect =
            Rect::from_center_size(pos2(rect.right() - 26.0, rect.center().y), vec2(40.0, 16.0));
        p.rect_filled(brect, CornerRadius::same(3), b_bg);
        p.text(
            brect.center(),
            Align2::CENTER_CENTER,
            badge,
            FontId::monospace(9.5),
            b_fg,
        );
        let font = FontId::monospace(10.5);
        let txt = truncate_to_width(p, tmpl.classname, &font, (rect.width() - 70.0).max(60.0));
        p.text(
            pos2(rect.left() + 20.0, rect.center().y),
            Align2::LEFT_CENTER,
            txt,
            font,
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
    }
    resp
}

fn draw_camo_tab(
    ui: &mut Ui,
    st: &mut Empires61bState,
    biome: BiomeDressingKind,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, "EMPIRES CAMO-SKIN (emp_info_params)");
    let labels: Vec<_> = EmpiresCamoSkin::ALL
        .iter()
        .map(|&s| {
            (
                s,
                format!(
                    "{} ({})",
                    if de { s.label_de() } else { s.label_en() },
                    s.as_u8()
                ),
            )
        })
        .collect();
    let refs: Vec<_> = labels.iter().map(|(s, l)| (*s, l.as_str())).collect();
    chip_row(ui, cw, 26.0, &refs[..4], &mut st.selected_skin, None);
    chip_row(ui, cw, 26.0, &refs[4..], &mut st.selected_skin, None);

    let m = camo_skin_for_biome(biome);
    let m_lbl = if de { m.label_de() } else { m.label_en() };
    let b_lbl = crate::gui::studio_53_state::biome_label(
        biome,
        if de {
            crate::gui::i18n::Lang::De
        } else {
            crate::gui::i18n::Lang::En
        },
    );
    let hint = format!(
        "{}: {b_lbl} -> {m_lbl} ({})",
        t("Aktives Biom", "Active biome"),
        m.as_u8()
    );
    ui.label(RichText::new(hint).size(10.5).color(theme::TEXT_MUTED));
    ui.add_space(4.0);
    if cta_button(ui, cw, t("Camo-Skin setzen", "Apply Camo Skin"), true).clicked() {
        actions.push(UiAction::Action61b(UiAction61b::SyncBiomeCamoSkin(
            st.selected_skin.as_u8(),
        )));
    }
    if cta_button(ui, cw, t("An Biom anpassen", "Sync from Biome"), false).clicked() {
        actions.push(UiAction::Action61b(UiAction61b::SyncSkinFromBiome));
    }
}

pub(crate) fn chip_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    cw: f32,
    h: f32,
    items: &[(T, &str)],
    active: &mut T,
    accent: Option<Color32>,
) -> bool {
    let (prev, n, gap) = (*active, items.len(), 4.0_f32);
    let w = ((cw - gap * (n.saturating_sub(1) as f32)) / n.max(1) as f32)
        .floor()
        .max(48.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(val, lbl)) in items.iter().enumerate() {
            let wi = if i + 1 == n {
                (cw - (w + gap) * i as f32).max(w)
            } else {
                w
            };
            if chip(ui, wi, h, lbl, *active == val, accent).clicked() {
                *active = val;
            }
        }
    });
    *active != prev
}

pub(crate) fn pill_box(
    ui: &mut Ui,
    cw: f32,
    bg: Color32,
    border: Color32,
    py: i8,
    add: impl FnOnce(&mut Ui),
) {
    Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::symmetric(8, py))
        .show(ui, |ui| {
            ui.set_width((cw - 18.0).max(160.0));
            add(ui);
        });
}

fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> bool {
    let prev = *checked;
    let resp = ui.checkbox(checked, RichText::new(label).size(10.5).color(theme::TEXT));
    resp.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, *checked, label));
    let _ = crate::gui::help_tips::with_help_tip(resp, ui, label);
    *checked != prev
}

pub(crate) fn cta_button(ui: &mut Ui, cw: f32, label: &str, primary: bool) -> egui::Response {
    let (bg, br, fg) = if primary {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT)
    };
    let r = ui.add(
        Button::new(RichText::new(label).size(11.5).color(fg).strong())
            .fill(bg)
            .stroke(Stroke::new(1.0, br))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(cw, 28.0)),
    );
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    crate::gui::help_tips::with_help_tip(r, ui, label)
}
