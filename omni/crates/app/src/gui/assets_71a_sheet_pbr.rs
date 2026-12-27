//! PBR & `$ssbump` tab body and shared chip/inspection helpers for
//! [`crate::gui::assets_71a_sheet`]. Zero modal popups, zero banned glyphs, 100% AccessKit labels.

use egui::{RichText, Role, Stroke, Ui, WidgetInfo, vec2};
use omni_session::{BrushBumpMode, ColorLutPreset, GlbInspectionReport, SecretShaderKind, Session};

use crate::gui::assets_71a_sheet::{sanitize_slug_preview, short_path_label};
use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{labeled_text_input, telemetry_pill};
use crate::gui::studio_71a_state::{
    Assets71aState, Assets71aWorkerStatus, PbrMapSlot, UiAction71a,
};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet::{action_btn, drag_f32};

pub(crate) fn draw_pbr_brush_tab(
    ui: &mut Ui,
    st: &mut Assets71aState,
    session: &Session,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = matches!(st.status, Assets71aWorkerStatus::Running { .. });

    caption(ui, "MATERIAL & $SSBUMP");
    labeled_text_input(ui, cw, "Slug", &mut st.pbr_slug);
    let slug_preview = format!("omni_pbr/{}", sanitize_slug_preview(&st.pbr_slug));
    telemetry_pill(
        ui,
        cw,
        &slug_preview,
        theme::SUCCESS_TEXT,
        theme::SUCCESS_BG,
        theme::SUCCESS_BORDER,
    );

    let bumps = [
        (BrushBumpMode::ValveSsbump, "Valve 3-Basis $ssbump"),
        (BrushBumpMode::TangentNormalMap, "DX9 Normalmap"),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &bumps,
        &mut st.pbr_bump_mode,
        Some(theme::ACCENT),
    );
    draw_surfaceprop_and_res_chips(ui, cw, &mut st.pbr_surfaceprop, &mut st.pbr_max_res);
    drag_f32(ui, cw, "Bump Scale", &mut st.pbr_bump_scale, 0.5..=8.0, 0.1);
    checkbox(
        ui,
        &mut st.pbr_invert_normal_green,
        t(
            "Normal-Y umkehren (OpenGL -> DX9)",
            "Flip Normal-Y (OpenGL -> DX9)",
        ),
    );

    caption(
        ui,
        t(
            "TEXTUR-KANÄLE (PNG/TGA/PPM)",
            "TEXTURE CHANNELS (PNG/TGA/PPM)",
        ),
    );
    for (slot, label) in [
        (PbrMapSlot::Albedo, "Albedo *"),
        (PbrMapSlot::Height, "Height"),
        (PbrMapSlot::Normal, "Normal"),
        (PbrMapSlot::Roughness, "Roughness"),
        (PbrMapSlot::Ao, "AO"),
    ] {
        let name = short_path_label(
            st.pbr_map_path(slot).map(std::path::PathBuf::as_path),
            t("(keine)", "(none)"),
        );
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let lbl_w = 68.0;
            ui.add_sized(
                vec2(lbl_w, 22.0),
                egui::Label::new(RichText::new(label).size(10.0).color(theme::TEXT_MUTED)),
            );
            let pill_w = (cw - lbl_w - 86.0).max(80.0);
            telemetry_pill(
                ui,
                pill_w,
                &name,
                theme::TEXT,
                theme::SURFACE_INPUT,
                theme::BORDER_INPUT,
            );
            let btn_lbl = format!("{} ({label})", t("Wählen", "Browse"));
            let short_btn = t("Wählen...", "Browse...");
            let resp = ui.add_enabled(
                !busy,
                egui::Button::new(RichText::new(short_btn).size(10.0).color(theme::TEXT))
                    .fill(theme::SURFACE_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                    .corner_radius(theme::RADIUS_SM)
                    .min_size(vec2(74.0, 22.0)),
            );
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, !busy, &btn_lbl));
            if resp.clicked() {
                actions.push(UiAction::Action71a(UiAction71a::BrowsePbrMap(slot)));
            }
        });
    }

    let bw = ((cw - 6.0) * 0.5).floor().max(100.0);
    let rw = (cw - 6.0 - bw).max(100.0);
    let can_build = !busy && st.pbr_albedo_path.is_some();
    let can_apply =
        !busy && st.last_built_pbr_material.is_some() && count_selected_blocks(session) > 0;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(ui, bw, t("VTF/VMT bauen", "Build VTF/VMT"), can_build, true).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::BuildPbrBrushMaterial));
        }
        if action_btn(
            ui,
            rw,
            t("Auf Auswahl anwenden", "Apply to Selection"),
            can_apply,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(
                UiAction71a::ApplyPbrMaterialToSelection,
            ));
        }
    });

    ui.add_space(6.0);
    caption(
        ui,
        t(
            "SPEZIAL-ASSETS (LUT & SHADER)",
            "SPECIAL ASSETS (LUT & SHADER)",
        ),
    );
    let lut_row1 = [
        (ColorLutPreset::SolDesert, "Sol"),
        (ColorLutPreset::UmbraIndigo, "Umbra"),
        (ColorLutPreset::HydroStorm, "Hydro"),
    ];
    let lut_row2 = [
        (ColorLutPreset::GoldVault, "Gold"),
        (ColorLutPreset::OverdriveCrimson, "Crimson"),
        (ColorLutPreset::AlpineSteel, "Alpine"),
    ];
    let _ = chip_row(
        ui,
        cw,
        22.0,
        &lut_row1,
        &mut st.secret_lut_preset,
        Some(theme::ACCENT),
    );
    let _ = chip_row(
        ui,
        cw,
        22.0,
        &lut_row2,
        &mut st.secret_lut_preset,
        Some(theme::ACCENT),
    );
    let shader_row = [
        (SecretShaderKind::EnergyConduitScroll, "Conduit"),
        (SecretShaderKind::PortalRefractVeil, "Portal"),
        (SecretShaderKind::CheapFloodWater, "Flood"),
        (SecretShaderKind::StatusStripToggle, "LED Strip"),
    ];
    let _ = chip_row(
        ui,
        cw,
        22.0,
        &shader_row,
        &mut st.secret_shader_kind,
        Some(theme::ACCENT),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(
            ui,
            bw,
            t("LUT + Entität erzeugen", "Generate LUT + Entity"),
            !busy,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(UiAction71a::GenerateSecretLutPreset));
        }
        if action_btn(
            ui,
            rw,
            t("Shader erzeugen", "Generate Shader"),
            !busy,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(UiAction71a::GenerateSecretShaderPreset));
        }
    });
}

pub(crate) fn draw_surfaceprop_and_res_chips(
    ui: &mut Ui,
    cw: f32,
    surfaceprop: &mut String,
    max_res: &mut u32,
) {
    let mut sp = match surfaceprop.as_str() {
        "metal" => 1u8,
        "wood" => 2u8,
        "rock" => 3u8,
        _ => 0u8,
    };
    let sps = [
        (0u8, "concrete"),
        (1u8, "metal"),
        (2u8, "wood"),
        (3u8, "rock"),
    ];
    if chip_row(ui, cw, 22.0, &sps, &mut sp, Some(theme::ACCENT)) {
        *surfaceprop = match sp {
            1 => "metal",
            2 => "wood",
            3 => "rock",
            _ => "concrete",
        }
        .to_owned();
    }
    let res = [(512u32, "512 px"), (1024u32, "1024 px")];
    let _ = chip_row(ui, cw, 22.0, &res, max_res, Some(theme::ACCENT));
}

pub(crate) fn draw_glb_inspection_card(ui: &mut Ui, rep: &GlbInspectionReport, cw: f32) {
    if let Some(ref err) = rep.collision_error {
        pill_box(ui, cw, theme::ERROR_BG, theme::ERROR_BORDER, 5, |ui| {
            ui.label(
                RichText::new(format!("! {}: {}", err.code, err.message))
                    .size(10.0)
                    .color(theme::ERROR_TEXT)
                    .strong(),
            );
            for issue in err.issues.iter().take(4) {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "  - {} ({}): {}",
                            issue.node_name, issue.code, issue.reason
                        ))
                        .size(9.5)
                        .color(theme::ERROR_TEXT),
                    )
                    .wrap(),
                );
            }
        });
    } else if let Some(ref col) = rep.collision {
        let warn = !col.warnings.is_empty();
        let (bg, br, fg) = if warn {
            (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
        } else {
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
            )
        };
        let sx = (rep.bounds_max_hu[0] - rep.bounds_min_hu[0]).abs();
        let sy = (rep.bounds_max_hu[1] - rep.bounds_min_hu[1]).abs();
        let sz = (rep.bounds_max_hu[2] - rep.bounds_min_hu[2]).abs();
        pill_box(ui, cw, bg, br, 5, |ui| {
            ui.label(
                RichText::new(format!(
                    "VPhysics OK: {} | {} hull(s) | {sx:.0}x{sy:.0}x{sz:.0} HU",
                    col.resolved_mode, col.solid_count
                ))
                .size(10.0)
                .color(fg)
                .strong(),
            );
            ui.label(
                RichText::new(format!(
                    "tris={} | ucx={} | id={}",
                    rep.triangle_count,
                    rep.explicit_hull_names.len(),
                    rep.suggested_asset_id
                ))
                .size(9.5)
                .color(fg),
            );
            for w in col.warnings.iter().take(2) {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("! {}: {}", w.node_name, w.reason))
                            .size(9.5)
                            .color(theme::WARN_TEXT),
                    )
                    .wrap(),
                );
            }
        });
    }
}

pub(crate) fn count_selected_blocks(session: &Session) -> usize {
    crate::gui::host_actions_71a::resolve_selected_block_ids_71a(session).len()
}
