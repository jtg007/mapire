//! Tab bodies for [`crate::gui::assets_71a_sheet`]: `.mprefab & Sealer`, `.glb & StudioMDL`,
//! and `PBR & $ssbump`. Zero modal popups, zero banned glyphs, 100% AccessKit labels.

use egui::{CornerRadius, Frame, Margin, RichText, Role, Sense, Stroke, Ui, WidgetInfo, vec2};
use omni_session::{BlockoutSealerMode, GlbCollisionMode, Session};

use crate::gui::assets_71a_sheet::{short_dir_label, short_path_label};
use crate::gui::assets_71a_sheet_pbr::{
    count_selected_blocks, draw_glb_inspection_card, draw_surfaceprop_and_res_chips,
};
use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{drag_f64_field, labeled_text_input, telemetry_pill};
use crate::gui::studio_71a_state::{
    Assets71aState, Assets71aWorkerStatus, GlbScaleChoice, UiAction71a,
};
use crate::gui::tactics_sym_widgets::chip_row;
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

pub(crate) fn draw_mprefab_sealer_tab(
    ui: &mut Ui,
    st: &mut Assets71aState,
    session: &Session,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = matches!(st.status, Assets71aWorkerStatus::Running { .. });

    caption(ui, t(".MPREFAB-BIBLIOTHEK", ".MPREFAB LIBRARY"));
    let dir_txt = short_dir_label(
        st.custom_library_dir.as_deref(),
        t(
            "Standard (mprefabs, asset-forge/dist)",
            "Default (mprefabs, asset-forge/dist)",
        ),
    );
    telemetry_pill(
        ui,
        cw,
        &dir_txt,
        theme::TEXT_MUTED,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    let bw = ((cw - 6.0) * 0.5).floor().max(90.0);
    let rw = (cw - 6.0 - bw).max(90.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(ui, bw, t("Ordner...", "Folder..."), !busy, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::BrowseMprefabDir));
        }
        if action_btn(ui, rw, t("Scannen", "Scan"), !busy, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::ScanMprefabLibrary));
        }
    });

    Frame::NONE
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::symmetric(4, 4))
        .show(ui, |ui| {
            ui.set_width((cw - 10.0).max(160.0));
            ui.vertical(|ui| {
                egui::ScrollArea::vertical()
                    .id_salt("omni_71a_catalog_list")
                    .max_height(152.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let row_w = (ui.available_width() - 2.0).max(120.0);
                        if st.library_entries.is_empty() {
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(t(
                                    "Keine .mprefab-Bundles gefunden.",
                                    "No .mprefab bundles found.",
                                ))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                            ui.add_space(4.0);
                            return;
                        }
                        for (idx, entry) in st.library_entries.iter().enumerate() {
                            let selected = st.selected_mprefab == Some(idx);
                            let stale = st.stale_hit_for(&entry.asset_id).is_some();
                            let sx = (entry.bounds_max_hu[0] - entry.bounds_min_hu[0]).abs();
                            let sy = (entry.bounds_max_hu[1] - entry.bounds_min_hu[1]).abs();
                            let sz = (entry.bounds_max_hu[2] - entry.bounds_min_hu[2]).abs();
                            let col_txt = if entry.solid_count == 0 {
                                "nonsolid".to_owned()
                            } else {
                                format!("{} hull(s)", entry.solid_count)
                            };
                            let detail = format!("{sx:.0}x{sy:.0}x{sz:.0} HU | {col_txt}");
                            if mprefab_row(ui, row_w, &entry.asset_id, &detail, selected, stale)
                                .clicked()
                            {
                                actions.push(UiAction::Action71a(UiAction71a::SelectMprefab(idx)));
                            }
                        }
                    });
            });
        });

    let has_sel_mp = st.selected_entry().is_some();
    let stale_n = st.stale_hits.len();
    let third = ((cw - 8.0) / 3.0).floor().max(72.0);
    let last_w = (cw - 8.0 - third * 2.0).max(third);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if action_btn(
            ui,
            third,
            t("Platzieren", "Place"),
            !busy && has_sel_mp,
            true,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(UiAction71a::PlaceSelectedMprefab));
        }
        if action_btn(ui, third, "Hot-Reload", !busy && has_sel_mp, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::HotReloadSelectedMprefab));
        }
        let stale_lbl = if stale_n > 0 {
            format!("{} ({stale_n})", t("Veraltete neu laden", "Reload Stale"))
        } else {
            t("Veraltete neu laden", "Reload Stale").to_owned()
        };
        if action_btn(ui, last_w, &stale_lbl, !busy && stale_n > 0, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::HotReloadAllStale));
        }
    });

    ui.add_space(6.0);
    caption(ui, "BLOCKOUT -> .MPREFAB AUTO-VIS-SEALER");
    let modes = [
        (BlockoutSealerMode::WorldspawnVisNodraw, "VIS-Sealer"),
        (BlockoutSealerMode::PlayerclipCore, "Playerclip"),
        (BlockoutSealerMode::RemoveBlockout, t("Entfernen", "Remove")),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &modes,
        &mut st.sealer_mode,
        Some(theme::ACCENT),
    );
    let mode_desc = match st.sealer_mode {
        BlockoutSealerMode::WorldspawnVisNodraw => {
            t("16-HU VIS-Sealer (nodraw)", "16-HU VIS Sealer (nodraw)")
        }
        BlockoutSealerMode::PlayerclipCore => t("Playerclip-Kern (8 HU)", "Playerclip Core (8 HU)"),
        BlockoutSealerMode::RemoveBlockout => t("Blockout entfernen", "Remove Blockout"),
    };
    ui.label(RichText::new(mode_desc).size(9.5).color(theme::TEXT_MUTED));

    let half = ((cw - 10.0) * 0.5).max(110.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_f64_field(
            ui,
            half,
            "Inset HU",
            &mut st.sealer_inset_hu,
            0.0..=64.0,
            1.0,
        );
        drag_f64_field(
            ui,
            half,
            "Yaw deg",
            &mut st.place_yaw_deg,
            -360.0..=360.0,
            5.0,
        );
    });
    drag_f64_field(ui, cw, "Scale", &mut st.place_scale, 0.1..=10.0, 0.05);

    let sel_blocks = count_selected_blocks(session);
    let sel_note = if de {
        format!("{sel_blocks} Block/Brush-Elemente gewählt")
    } else {
        format!("{sel_blocks} block/brush items selected")
    };
    ui.label(RichText::new(sel_note).size(9.5).color(theme::TEXT_MUTED));
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let can_replace = !busy && has_sel_mp && sel_blocks > 0;
        if action_btn(
            ui,
            bw,
            t("Auswahl ersetzen", "Replace Selection"),
            can_replace,
            true,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(UiAction71a::ReplaceSelectedBlockout));
        }
        if action_btn(ui, rw, "Blockout -> .glb", !busy && sel_blocks > 0, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::ExportSelectedBlockoutGlb));
        }
    });
}

pub(crate) fn draw_glb_studiomdl_tab(
    ui: &mut Ui,
    st: &mut Assets71aState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = matches!(st.status, Assets71aWorkerStatus::Running { .. });

    match st.studiomdl_label.as_deref() {
        Some(lbl) => telemetry_pill(
            ui,
            cw,
            &format!("Toolchain: {lbl}"),
            theme::SUCCESS_TEXT,
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
        ),
        None => telemetry_pill(
            ui,
            cw,
            t(
                "StudioMDL nicht gefunden - .glb-Prüfung aktiv",
                "StudioMDL not found - .glb inspect available",
            ),
            theme::WARN_TEXT,
            theme::WARN_BG,
            theme::WARN_BORDER,
        ),
    }

    caption(ui, t(".GLB QUELLE & SKALIERUNG", ".GLB SOURCE & SCALE"));
    let glb_name = short_path_label(
        st.glb_path.as_deref(),
        t("Keine .glb gewählt", "No .glb selected"),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let pill_w = (cw - 84.0).max(120.0);
        telemetry_pill(
            ui,
            pill_w,
            &glb_name,
            theme::TEXT,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        );
        if action_btn(ui, 78.0, ".glb...", !busy, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::BrowseGlbFile));
        }
    });
    let scale_r1 = [
        (GlbScaleChoice::Source52, "Source 52.49"),
        (GlbScaleChoice::Metric, "Metric 39.37"),
    ];
    let _ = chip_row(
        ui,
        cw,
        23.0,
        &scale_r1,
        &mut st.glb_scale,
        Some(theme::ACCENT),
    );
    let scale_r2 = [
        (GlbScaleChoice::Grid48, "Grid 48"),
        (GlbScaleChoice::Grid64, "Grid 64"),
        (GlbScaleChoice::Hu, "1:1 HU"),
    ];
    let _ = chip_row(
        ui,
        cw,
        23.0,
        &scale_r2,
        &mut st.glb_scale,
        Some(theme::ACCENT),
    );

    caption(
        ui,
        t("3-WEGE VPHYSICS KOLLISION", "3-WAY VPHYSICS COLLISION"),
    );
    let cols_r1 = [
        (GlbCollisionMode::Auto, "Auto"),
        (GlbCollisionMode::ExplicitHulls, "UCX_*"),
        (GlbCollisionMode::AutoConvex, "Auto-Convex"),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &cols_r1,
        &mut st.glb_collision_mode,
        Some(theme::ACCENT),
    );
    let cols_r2 = [
        (GlbCollisionMode::Nonsolid, "Nonsolid"),
        (GlbCollisionMode::ClipBrushes, "Clip-Brushes"),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &cols_r2,
        &mut st.glb_collision_mode,
        Some(theme::ACCENT),
    );
    ui.label(
        RichText::new(t(
            "Explizite UCX_* / Auto-Convex (ohne stilles Shrinkwrap)",
            "Explicit UCX_* / Auto-Convex (zero silent shrinkwrap)",
        ))
        .size(9.5)
        .color(theme::TEXT_MUTED),
    );

    labeled_text_input(ui, cw, "Asset ID (opt.)", &mut st.glb_asset_id_override);
    draw_surfaceprop_and_res_chips(ui, cw, &mut st.glb_surfaceprop, &mut st.glb_max_texture_px);

    let has_glb = st.glb_path.is_some();
    if action_btn(
        ui,
        cw,
        t("VPhysics prüfen", "Inspect VPhysics"),
        !busy && has_glb,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action71a(UiAction71a::InspectGlb));
    }

    if let Some(ref rep) = st.glb_inspection {
        draw_glb_inspection_card(ui, rep, cw);
    }

    let bw = ((cw - 6.0) * 0.5).floor().max(100.0);
    let rw = (cw - 6.0 - bw).max(100.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let can_compile = !busy && has_glb;
        if action_btn(
            ui,
            bw,
            t("Kompilieren -> .mprefab", "Compile -> .mprefab"),
            can_compile,
            true,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(UiAction71a::CompileGlbToMprefab));
        }
        let can_place = !busy && st.last_compiled_glb.is_some();
        if action_btn(ui, rw, t("Platzieren", "Place"), can_place, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::PlaceCompiledGlb));
        }
    });
}

fn mprefab_row(
    ui: &mut Ui,
    w: f32,
    asset_id: &str,
    detail: &str,
    selected: bool,
    stale: bool,
) -> egui::Response {
    let bg = if selected {
        theme::ACCENT_SOFT
    } else {
        theme::SURFACE_CARD
    };
    let br = if selected {
        theme::ACCENT
    } else {
        theme::BORDER
    };
    let a11y = if stale {
        format!("{asset_id} UPDATE {detail}")
    } else {
        format!("{asset_id} {detail}")
    };
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &a11y));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect(
            rect,
            CornerRadius::same(4),
            bg,
            Stroke::new(1.0, br),
            egui::StrokeKind::Inside,
        );
        p.text(
            egui::pos2(rect.left() + 8.0, rect.top() + 11.0),
            egui::Align2::LEFT_CENTER,
            asset_id,
            egui::FontId::monospace(10.5),
            if selected {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        p.text(
            egui::pos2(rect.left() + 8.0, rect.bottom() - 9.5),
            egui::Align2::LEFT_CENTER,
            detail,
            egui::FontId::proportional(9.5),
            theme::TEXT_MUTED,
        );
        if stale {
            let pill = egui::Rect::from_center_size(
                egui::pos2(rect.right() - 30.0, rect.top() + 11.0),
                vec2(48.0, 14.0),
            );
            p.rect_filled(pill, CornerRadius::same(3), theme::WARN_BG);
            p.rect_stroke(
                pill,
                CornerRadius::same(3),
                Stroke::new(1.0, theme::WARN_BORDER),
                egui::StrokeKind::Inside,
            );
            p.text(
                pill.center(),
                egui::Align2::CENTER_CENTER,
                "UPDATE",
                egui::FontId::monospace(8.0),
                theme::WARN_TEXT,
            );
        }
    }
    resp
}
