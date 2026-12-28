//! Guardian popover gauge, stat tiles, Auto-Fix CTA, finding rows, and severity styling.

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Rect, RichText, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{CheckFinding, CheckReport, Severity, SuggestedFix};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::icons::{IconKind, paint_icon};
use crate::gui::theme;

pub(crate) fn draw_guardian_diagnostics_row(
    ui: &mut Ui,
    content_w: f32,
    state: &crate::gui::state::EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    use crate::gui::studio_61a_state::UiAction61a;
    let de = state.lang == Lang::De;
    let ghost_on = state.studio_42b.diagnostics_61a.show_collision_ghost;
    let leak_on = state.studio_42b.diagnostics_61a.show_voxel_leak_path;
    let btn_w = if leak_on {
        ((content_w - 26.0 - 12.0) * 0.5).floor()
    } else {
        ((content_w - 6.0) * 0.5).floor()
    };
    let (radar_lbl, radar_tip) = if de {
        (
            "3D-Leck-Radar",
            "Prüft, ob die Karte rundum dicht ist, und zeichnet undichte Stellen als Linie direkt ins 3D-Fenster.",
        )
    } else {
        (
            "3D Leak Radar",
            "Checks whether the map is sealed watertight and draws any leak path directly in the 3D view.",
        )
    };
    let (ghost_lbl, ghost_tip) = if de {
        (
            "Kollisions-Geist",
            "Zeigt im 3D-Fenster die echten Kollisions-Hüllen (Grün = frei begehbar, Rot = blockiert) — auch bei ausgeblendeten Wänden.",
        )
    } else {
        (
            "Collision Ghost",
            "Shows true physics collision hulls in 3D (Green = clear, Red = blocked) — even when walls are temporarily hidden.",
        )
    };
    let clear_tip = if de {
        "Leck-Pfad ausblenden"
    } else {
        "Clear leak path"
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if diag_row_button(ui, btn_w, radar_lbl, false)
            .on_hover_text(radar_tip)
            .clicked()
        {
            actions.push(UiAction::Action61a(UiAction61a::RunVoxelLeakRadar));
        }
        if leak_on {
            let (rect, resp) = ui.allocate_exact_size(vec2(26.0, 26.0), Sense::click());
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, clear_tip));
            if ui.is_rect_visible(rect) {
                let p = ui.painter();
                let (bg, border, fg) = if resp.hovered() {
                    (theme::ERROR_BG, theme::ERROR, theme::ERROR_TEXT)
                } else {
                    (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED)
                };
                p.rect(
                    rect,
                    theme::RADIUS_SM,
                    bg,
                    Stroke::new(1.0, border),
                    StrokeKind::Inside,
                );
                p.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "X",
                    FontId::proportional(11.5),
                    fg,
                );
            }
            if resp.on_hover_text(clear_tip).clicked() {
                actions.push(UiAction::Action61a(UiAction61a::ClearLeakRadar));
            }
        }
        if diag_row_button(ui, btn_w, ghost_lbl, ghost_on)
            .on_hover_text(ghost_tip)
            .clicked()
        {
            actions.push(UiAction::Action61a(UiAction61a::ToggleCollisionGhost));
        }
    });
}

fn diag_row_button(ui: &mut Ui, width: f32, label: &str, active_emerald: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 26.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border, fg) = if active_emerald {
            (theme::SUCCESS_BG, theme::SUCCESS, theme::SUCCESS_TEXT)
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
        let galley = p.layout_no_wrap(label.to_owned(), FontId::proportional(11.5), fg);
        p.galley(
            pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
    }
    resp
}

pub(crate) fn draw_autofix_cta_button(
    ui: &mut Ui,
    width: f32,
    label: &str,
    enabled: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        vec2(width, 32.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border, fg, icon) = if enabled {
            let fill = if resp.hovered() {
                theme::CTA_FILL_HOVER
            } else {
                theme::CTA_FILL
            };
            (
                fill,
                theme::CTA_BORDER,
                theme::CTA_TEXT,
                IconKind::AutoFixSpark,
            )
        } else {
            (
                theme::SURFACE_INPUT,
                theme::BORDER_INPUT,
                theme::TEXT_SUBTLE,
                IconKind::CheckMark,
            )
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let galley = p.layout_no_wrap(label.to_owned(), FontId::proportional(12.5), fg);
        let total_w = 15.0 + 7.0 + galley.size().x;
        let start_x = rect.center().x - total_w * 0.5;
        paint_icon(
            p,
            Rect::from_center_size(pos2(start_x + 7.5, rect.center().y), vec2(15.0, 15.0)),
            icon,
            fg,
        );
        p.galley(
            pos2(start_x + 22.0, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

pub(crate) fn draw_painted_gauge(ui: &mut Ui, ratio: f32, bar_color: Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, 8.0), Sense::hover());
    let p = ui.painter();
    p.rect(
        rect,
        CornerRadius::same(4),
        theme::SURFACE_INPUT,
        Stroke::new(1.0, theme::BORDER_INPUT),
        StrokeKind::Inside,
    );
    let fill_w = (rect.width() * ratio).max(if ratio > 0.0 { 8.0 } else { 0.0 });
    if fill_w > 0.0 {
        let fill_rect =
            Rect::from_min_size(rect.min, vec2(fill_w.min(rect.width()), rect.height()));
        p.rect_filled(fill_rect, CornerRadius::same(4), bar_color);
    }
}

pub(crate) fn draw_mini_stats_row(ui: &mut Ui, items: [(&str, usize); 3]) {
    let gap = 6.0;
    let tile_w = ((ui.available_width() - gap * 2.0) / 3.0).max(80.0);
    ui.horizontal(|ui| {
        for (idx, (label, value)) in items.into_iter().enumerate() {
            if idx > 0 {
                ui.add_space(gap);
            }
            let (rect, _) = ui.allocate_exact_size(vec2(tile_w, 40.0), Sense::hover());
            let p = ui.painter();
            p.rect(
                rect,
                theme::RADIUS_SM,
                theme::SURFACE_INPUT,
                Stroke::new(1.0, theme::BORDER_INPUT),
                StrokeKind::Inside,
            );
            p.text(
                pos2(rect.left() + 8.0, rect.top() + 12.0),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(10.0),
                theme::TEXT_SUBTLE,
            );
            p.text(
                pos2(rect.left() + 8.0, rect.bottom() - 12.0),
                Align2::LEFT_CENTER,
                value.to_string(),
                FontId::monospace(13.0),
                theme::TEXT_TITLE,
            );
        }
    });
}

pub(crate) fn draw_finding_row(
    ui: &mut Ui,
    content_w: f32,
    lang: Lang,
    finding: &CheckFinding,
    actions: &mut Vec<UiAction>,
) {
    let (bg_tint, border_col, text_col, dot_col) = severity_palette(finding.severity);
    let row_bg = match finding.severity {
        Severity::Error | Severity::Warning => bg_tint,
        Severity::Info | Severity::Ok => theme::SURFACE_INPUT,
    };
    let row_border = match finding.severity {
        Severity::Error | Severity::Warning => border_col,
        Severity::Info | Severity::Ok => theme::BORDER_INPUT,
    };
    let sev_tag = match (finding.severity, lang) {
        (Severity::Error, Lang::De) => "FEHL",
        (Severity::Error, Lang::En) => "ERR",
        (Severity::Warning, _) => "WARN",
        (Severity::Info, _) => "INFO",
        (Severity::Ok, _) => "OK",
    };
    let msg = match lang {
        Lang::En => finding.message_en.as_str(),
        Lang::De => finding.message_de.as_str(),
    };
    let clickable = !finding.target_ids.is_empty();
    let frame = Frame::NONE
        .fill(row_bg)
        .stroke(Stroke::new(1.0, row_border))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::symmetric(9, 6));
    let inner = frame.show(ui, |ui| {
        ui.set_width((content_w - 22.0).max(200.0));
        ui.horizontal_top(|ui| {
            let (drect, _) = ui.allocate_exact_size(vec2(42.0, 16.0), Sense::hover());
            let p = ui.painter();
            p.circle_filled(pos2(drect.left() + 4.0, drect.top() + 8.0), 3.4, dot_col);
            p.text(
                pos2(drect.left() + 11.5, drect.top() + 8.0),
                Align2::LEFT_CENTER,
                sev_tag,
                FontId::monospace(9.5),
                dot_col,
            );
            let text = RichText::new(msg).size(11.5).color(text_col);
            if clickable {
                if ui
                    .add(egui::Button::selectable(false, text).wrap())
                    .clicked()
                {
                    actions.push(UiAction::SelectIds(finding.target_ids.clone()));
                }
            } else {
                ui.add(egui::Label::new(text).wrap());
            }
        });
        if finding.code == "dynamic_light_64p" && !finding.target_ids.is_empty() {
            ui.add_space(3.0);
            let b = ui.small_button("-> light_spot + env_sprite");
            if crate::gui::help_tips::with_help_tip(b, ui, "-> light_spot + env_sprite").clicked() {
                actions.push(UiAction::PromptDynamicLightConvert(
                    finding.target_ids.clone(),
                ));
            }
        } else if let Some(label) = finding.fix.as_ref().and_then(|fix| own_button(fix, lang)) {
            ui.add_space(3.0);
            let b = ui.small_button(label);
            if crate::gui::help_tips::with_help_tip(b, ui, label).clicked() {
                actions.push(UiAction::GuardianFix(finding.code.clone()));
            }
        } else if finding.code.starts_with("fgd_") {
            ui.add_space(3.0);
            let lbl = match lang {
                Lang::De => "Entity-Bericht",
                Lang::En => "Entity Report",
            };
            let b = ui.small_button(lbl);
            if crate::gui::help_tips::with_help_tip(b, ui, lbl).clicked() {
                actions.push(UiAction::OpenEntityReport);
            }
        }
    });
    if clickable && inner.response.clicked() {
        actions.push(UiAction::SelectIds(finding.target_ids.clone()));
    }
}

/// Repairs that change a lot of the map are not part of the repair of all findings.
const fn own_button(fix: &SuggestedFix, lang: Lang) -> Option<&'static str> {
    match (fix, lang) {
        (SuggestedFix::LiftMap { .. }, Lang::De) => Some("Ganze Karte anheben"),
        (SuggestedFix::LiftMap { .. }, Lang::En) => Some("Lift Whole Map"),
        (SuggestedFix::MakeBaseRoom, Lang::De) => Some("Platz schaffen"),
        (SuggestedFix::MakeBaseRoom, Lang::En) => Some("Make Room"),
        _ => None,
    }
}

pub(crate) const fn severity_sort_rank(severity: Severity) -> u8 {
    match severity {
        Severity::Error => 0,
        Severity::Warning => 1,
        Severity::Info => 2,
        Severity::Ok => 3,
    }
}

pub(crate) fn count_safe_autofixes(report: &CheckReport) -> usize {
    report
        .findings
        .iter()
        .filter(|f| {
            matches!(
                f.fix,
                Some(
                    SuggestedFix::FixFogController { .. }
                        | SuggestedFix::SyncSkyCameraFog
                        | SuggestedFix::SetEntityProperty { .. }
                        | SuggestedFix::SetEntityProperties { .. }
                        | SuggestedFix::ConvertBrushToFuncDetail { .. }
                        | SuggestedFix::SnapBlocksToGrid { .. }
                        | SuggestedFix::DowngradeDisplacementPower { .. }
                        | SuggestedFix::SealDisplacementBacksides { .. }
                        | SuggestedFix::BindWaterCubemaps
                        | SuggestedFix::NodrawWaterSides { .. }
                        | SuggestedFix::HideFlagZones { .. }
                        | SuggestedFix::AddMissingEntityHint { .. }
                        | SuggestedFix::OptimizeLightmaps64p
                        | SuggestedFix::RenameEntityKey { .. }
                        | SuggestedFix::RestrictBuildableRoofs { .. }
                        | SuggestedFix::SyncBiomeCamoSkin { .. }
                        | SuggestedFix::AddBoundaryWall
                        | SuggestedFix::LowerHiddenGround
                        | SuggestedFix::FillHills
                        | SuggestedFix::LimitHills
                )
            )
        })
        .count()
}

pub(crate) fn severity_palette(severity: Severity) -> (Color32, Color32, Color32, Color32) {
    match severity {
        Severity::Ok => (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
            theme::SUCCESS,
        ),
        Severity::Info => (
            theme::PLAY_BG,
            theme::PLAY_BORDER,
            theme::TEXT,
            theme::ACCENT,
        ),
        Severity::Warning => (
            theme::WARN_BG,
            theme::WARN_BORDER,
            theme::WARN_TEXT,
            theme::WARN,
        ),
        Severity::Error => (
            theme::ERROR_BG,
            theme::ERROR_BORDER,
            theme::ERROR_TEXT,
            theme::ERROR,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_session::CheckCategory;

    #[test]
    fn count_safe_autofixes_includes_51b_displacement_fixes() {
        let mk = |code: &str, category: CheckCategory, fix: SuggestedFix| CheckFinding {
            code: code.to_owned(),
            category,
            severity: Severity::Warning,
            message_en: code.to_owned(),
            message_de: code.to_owned(),
            target_ids: vec!["b-1".to_owned()],
            fix: Some(fix),
        };
        let mut report = omni_session::Session::new_in_memory().run_checks();
        report.findings = vec![
            mk(
                "disp_power_4_banned",
                CheckCategory::SourceBudgets,
                SuggestedFix::DowngradeDisplacementPower {
                    block_ids: vec!["b-1".to_owned()],
                },
            ),
            mk(
                "unsealed_cave_displacement",
                CheckCategory::LeakRadar,
                SuggestedFix::SealDisplacementBacksides {
                    block_ids: vec!["b-2".to_owned()],
                },
            ),
            mk(
                "water_missing_cubemap_binding",
                CheckCategory::EmpiresRules,
                SuggestedFix::BindWaterCubemaps,
            ),
            mk(
                "foliage_missing_vrad_flags",
                CheckCategory::PropsAndModels,
                SuggestedFix::SetEntityProperties {
                    entity_ids: vec!["e-1".to_owned()],
                    properties: vec![("disableselfshadowing".to_owned(), "1".to_owned())],
                },
            ),
            mk(
                "face_exceeds_126_luxels",
                CheckCategory::SourceBudgets,
                SuggestedFix::OptimizeLightmaps64p,
            ),
            mk(
                "eng_brush_solidonspawn_trap",
                CheckCategory::EmpiresRules,
                SuggestedFix::RenameEntityKey {
                    entity_ids: vec!["e-2".to_owned()],
                    old_key: "solidOnSpawn".to_owned(),
                    new_key: "STFU".to_owned(),
                },
            ),
            mk(
                "unrestricted_buildable_roof",
                CheckCategory::EmpiresRules,
                SuggestedFix::RestrictBuildableRoofs {
                    block_ids: vec!["b-roof".to_owned()],
                },
            ),
            mk(
                "biome_camo_skin_mismatch",
                CheckCategory::EmpiresRules,
                SuggestedFix::SyncBiomeCamoSkin { skin: 2 },
            ),
        ];
        assert_eq!(count_safe_autofixes(&report), 8);
    }
}
