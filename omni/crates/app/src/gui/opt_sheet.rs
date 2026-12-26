//! Non-modal 4-tab floating "Karten-Optimierung / Map Optimization" sheet (`egui::Area`,
//! zero modal popups, zero banned glyphs, 100% AccessKit labels, fits cleanly inside `1280x720`).

use egui::{Align, Frame, Layout, Margin, Rect, RichText, Stroke, Ui, pos2, vec2};
use omni_session::{MapOptimizationAudit, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::{caption, mini_btn};
use crate::gui::opt_sheet_tabs::draw_vis_hints_tab;
use crate::gui::opt_sheet_tabs_more::{draw_culling_tab, draw_terrain_physics_tab};
use crate::gui::release_sheet::telemetry_pill;
use crate::gui::state::EditorUiState;
use crate::gui::studio_opt_state::{OptDrawMode, OptTab, StudioOptState, UiActionOpt};
use crate::gui::tactics_sym_widgets::{chip_row, cta_button, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (456.0, 614.0);

/// Draws the non-modal floating "Karten-Optimierung / Map Optimization" sheet when open.
pub fn draw_opt_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.opt.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if state.studio_42b.opt.draw_mode.is_some() {
            actions.push(UiAction::ActionOpt(UiActionOpt::CancelDrawMode));
        } else {
            state.studio_42b.opt.open = false;
        }
        return;
    }
    if !state.show_search
        && state.studio_42b.opt.draw_mode == Some(OptDrawMode::HillCorePolygon)
        && state.studio_42b.opt.draft_points_xy.len() >= 3
        && ctx.input(|i| i.key_pressed(egui::Key::Enter))
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::CommitHillPolygon));
    }
    let de = state.lang == Lang::De;
    let max_w = SHEET_MAX.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = SHEET_MAX.1.min((panel_rect.height() - 118.0).max(240.0));
    let ax = SHEET_POS.0.clamp(
        panel_rect.left() + 12.0,
        (panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0),
    );
    let ay = panel_rect.top() + 50.0;
    egui::Area::new(egui::Id::unique("omni_map_opt_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(ui, state, session, max_w - 24.0, max_h, de, actions);
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    cw: f32,
    max_h: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let audit = state.studio_42b.opt.cached_audit_for(session).clone();

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(cw);
            ui.set_max_width(cw);
            ui.spacing_mut().item_spacing.y = 4.5;

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(t("Karten-Optimierung", "Map Optimization"))
                        .size(13.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                        actions.push(UiAction::ActionOpt(UiActionOpt::CloseOptSheet));
                    }
                });
            });

            let has_warn = !audit.poking_core_ids.is_empty()
                || !audit.bad_occluder_edge_ids.is_empty()
                || audit.distinct_water_heights > 1;
            let (fg, bg, br) = if has_warn {
                (theme::WARN_TEXT, theme::WARN_BG, theme::WARN_BORDER)
            } else {
                (theme::TEXT, theme::SURFACE_INPUT, theme::BORDER_INPUT)
            };
            let kpi = format!(
                "VIS {:.0}%  ·  {}: {}  ·  Fades: {}  ·  LM {:.1} MiB",
                audit.hidden_valley_pairs_pct,
                t("Verdeckt", "Unseen"),
                audit.unseen_face_count,
                audit.tightenable_prop_fades,
                audit.lightmap_budget.estimated_ldr_hdr_mb,
            );
            telemetry_pill(ui, cw, &kpi, fg, bg, br);

            let cta_lbl = t(
                "Empfohlene Gesamt-Optimierung (1 Undo)",
                "Apply Recommended Optimization (1 Undo)",
            );
            if cta_button(ui, cw, cta_lbl, true).clicked() {
                actions.push(UiAction::ActionOpt(UiActionOpt::RunFullRecommended));
            }

            let tabs = [
                (OptTab::VisAndHints, "VIS & Hints"),
                (OptTab::CullingAndDraws, "Culling"),
                (
                    OptTab::TerrainWaterPhysics,
                    t("Terrain & Physik", "Terrain & Physics"),
                ),
                (OptTab::AuditAndReport, t("Bericht", "Report")),
            ];
            let _ = chip_row(
                ui,
                cw,
                25.0,
                &tabs,
                &mut state.studio_42b.opt.tab,
                Some(theme::ACCENT),
            );
            ui.add_space(2.0);

            let scroll_h = (max_h - 196.0).max(140.0);
            let scroll_salt = match state.studio_42b.opt.tab {
                OptTab::VisAndHints => "omni_opt_vis_scroll",
                OptTab::CullingAndDraws => "omni_opt_cull_scroll",
                OptTab::TerrainWaterPhysics => "omni_opt_terr_scroll",
                OptTab::AuditAndReport => "omni_opt_rep_scroll",
            };
            let show_tools = state.show_tool_brushes;
            egui::ScrollArea::vertical()
                .id_salt(scroll_salt)
                .auto_shrink([false, true])
                .max_height(scroll_h)
                .show(ui, |ui| {
                    let iw = (cw - 8.0).max(160.0);
                    ui.set_width(iw);
                    ui.spacing_mut().item_spacing.y = 4.5;
                    match state.studio_42b.opt.tab {
                        OptTab::VisAndHints => draw_vis_hints_tab(
                            ui,
                            &mut state.studio_42b.opt,
                            &audit,
                            session,
                            show_tools,
                            iw,
                            de,
                            actions,
                        ),
                        OptTab::CullingAndDraws => {
                            draw_culling_tab(ui, &mut state.studio_42b.opt, &audit, iw, de, actions)
                        }
                        OptTab::TerrainWaterPhysics => draw_terrain_physics_tab(
                            ui,
                            &mut state.studio_42b.opt,
                            &audit,
                            iw,
                            de,
                            actions,
                        ),
                        OptTab::AuditAndReport => {
                            draw_audit_report_tab(ui, &audit, iw, de, actions);
                        }
                    }
                });

            ui.add_space(2.0);
            draw_footer_status(ui, &state.studio_42b.opt, cw, de);
        });
}

fn draw_footer_status(ui: &mut Ui, st: &StudioOptState, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let (bg, br, fg, text) = if let Some(mode) = st.draw_mode {
        let msg = match mode {
            OptDrawMode::HillCorePolygon => format!(
                "{} ({} {})",
                t(
                    "Zeichne Hügel-Polygon: Ecken klicken, Startpunkt/Enter schließt, Esc bricht ab",
                    "Drawing Hill Polygon: click corners, click start or press Enter to finish, Esc cancels",
                ),
                st.draft_points_xy.len(),
                t("Pkt", "pts")
            ),
            OptDrawMode::ValleyChokeCurtain => format!(
                "{} ({}/2)",
                t(
                    "Tal-Vorhang: 2 Punkte quer über das Tal klicken, Esc beendet",
                    "Valley Curtain: click 2 points across the valley, Esc exits",
                ),
                st.draft_points_xy.len()
            ),
        };
        (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT, msg)
    } else if let Some((is_err, msg)) = &st.status_note {
        if *is_err {
            (
                theme::ERROR_BG,
                theme::ERROR_BORDER,
                theme::ERROR_TEXT,
                msg.clone(),
            )
        } else {
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
                msg.clone(),
            )
        }
    } else {
        (
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            t(
                "Alle Aktionen sind atomar (1 Undo-Schritt).",
                "Every action is atomic (1 undo step).",
            )
            .to_owned(),
        )
    };
    pill_box(ui, cw, bg, br, 4, |ui| {
        ui.add(egui::Label::new(RichText::new(text).size(10.0).color(fg)).wrap());
    });
}

fn draw_audit_report_tab(
    ui: &mut Ui,
    audit: &MapOptimizationAudit,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(
        ui,
        t(
            "10-PUNKTE OPTIMIERUNGS-BERICHT",
            "10-POINT OPTIMIZATION REPORT",
        ),
    );

    let hill_state_lbl = match audit.hill_state.as_str() {
        "fine" => "OK",
        "empty" => t("Fehlt", "Missing"),
        "outdated" => t("Veraltet", "Outdated"),
        other => other,
    };
    let rows: [(&str, String, u8, Option<UiActionOpt>); 10] = [
        (
            t("VIS-Kerne & Sky-Hint", "VIS Cores & Sky Hint"),
            format!(
                "{} ({:.0}%, {} {})",
                hill_state_lbl,
                audit.hidden_valley_pairs_pct,
                audit.poking_core_ids.len(),
                t("Durchst.", "poke")
            ),
            if !audit.poking_core_ids.is_empty() {
                2
            } else if audit.hill_state == "fine" {
                0
            } else {
                1
            },
            Some(if !audit.poking_core_ids.is_empty() {
                UiActionOpt::SnapAllHillCores {
                    unify_and_cap: true,
                }
            } else {
                UiActionOpt::ApplyVisPass
            }),
        ),
        (
            t("Tal-Vorhänge (Hint)", "Valley Choke Hints"),
            format!("{}/{}", audit.choke_hint_count, audit.suggested_choke_hints),
            u8::from(audit.choke_hint_count == 0 && audit.suggested_choke_hints > 0),
            Some(UiActionOpt::ApplyVisPass),
        ),
        (
            "Sky Visclusters",
            format!("{}", audit.viscluster_count),
            u8::from(audit.oversized_single_viscluster || audit.viscluster_count == 0),
            Some(UiActionOpt::ApplyVisPass),
        ),
        (
            t("Verdeckte Flächen", "Unseen Faces"),
            format!("{}", audit.unseen_face_count),
            u8::from(audit.unseen_face_count > 0),
            Some(UiActionOpt::StripUnseenFacesNodraw),
        ),
        (
            "Raycast Prop-Fades",
            format!("{} {}", audit.tightenable_prop_fades, t("offen", "open")),
            u8::from(audit.tightenable_prop_fades > 0),
            Some(UiActionOpt::TightenPropFadesRaycast),
        ),
        (
            t("Occluder & Kanten", "Occluders & Edges"),
            format!(
                "{} ({} {})",
                audit.occluder_count,
                audit.bad_occluder_edge_ids.len(),
                t("Kanten", "bad")
            ),
            if !audit.bad_occluder_edge_ids.is_empty() {
                2
            } else {
                0
            },
            (!audit.bad_occluder_edge_ids.is_empty()).then_some(UiActionOpt::FixOccluderEdges),
        ),
        (
            t("Seltene Materialien", "Rare Materials"),
            format!(
                "{} Mat / {} Props",
                audit.rare_material_count, audit.rare_prop_model_count
            ),
            u8::from(audit.rare_material_count > 0),
            Some(UiActionOpt::ConsolidateRareMaterials),
        ),
        (
            t("Wasser & Multi-Z", "Water & Multi-Z"),
            format!(
                "{} ({:.0}%, {} Z)",
                audit.trimmable_water_ids.len(),
                audit.buried_water_pct,
                audit.distinct_water_heights
            ),
            if audit.distinct_water_heights > 1 {
                2
            } else {
                u8::from(!audit.trimmable_water_ids.is_empty())
            },
            Some(UiActionOpt::TrimBuriedWater),
        ),
        (
            "Displacement LOD",
            format!(
                "{} P3->P2 ({} Coll)",
                audit.reducible_power3_tiles, audit.outer_disp_coll_strippable
            ),
            u8::from(audit.reducible_power3_tiles > 0 || audit.outer_disp_coll_strippable > 0),
            Some(UiActionOpt::AdaptiveDisplacementLod),
        ),
        (
            t("Physik & Lightmaps", "Physics & Lightmaps"),
            format!(
                "{} Props · {:.1} MiB",
                audit.solid_diet_props, audit.lightmap_budget.estimated_ldr_hdr_mb
            ),
            u8::from(audit.solid_diet_props > 0),
            Some(UiActionOpt::PropPhysicsDiet),
        ),
    ];

    for (idx, (label, value, severity, fix)) in rows.into_iter().enumerate() {
        let dot_col = match severity {
            0 => theme::SUCCESS,
            1 => theme::WARN,
            _ => theme::ERROR_TEXT,
        };
        ui.push_id(("opt_rep_row", idx), |ui| {
            ui.horizontal(|ui| {
                ui.set_width(cw);
                let (dot_rect, _) = ui.allocate_exact_size(vec2(10.0, 14.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.5, dot_col);
                ui.label(RichText::new(label).size(10.5).color(theme::TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(act) = fix
                        && severity > 0
                        && mini_btn(ui, "Fix", label, vec2(32.0, 20.0)).clicked()
                    {
                        actions.push(UiAction::ActionOpt(act));
                    }
                    ui.label(RichText::new(value).size(10.0).color(theme::TEXT_MUTED));
                });
            });
        });
    }

    ui.add_space(4.0);
    if action_btn(
        ui,
        cw,
        t("Bericht aktualisieren", "Refresh Audit"),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::RefreshAudit));
    }
}
