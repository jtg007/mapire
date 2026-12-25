//! Secondary sections of the inline `Face-Edit-Sheet` (`Shift+A`):
//! - 32 Smoothing Groups (4×8 clickable grid) + `Auto-Smooth (<= 45°)` + `Reset (0)`
//! - Lightmap scale presets (`8 | 16 | 32 | 64`), live Luxel readout, `3D Luxel-Grid` toggle,
//!   `64p Lightmap-Opt (<= 126)`, and `Verdeckte -> Nodraw`
//! - `Material Suchen / Ersetzen` (`Find` / `Replace with` + `Exact` checkbox)

use egui::{Button, Color32, RichText, Stroke, Ui, vec2};
use omni_session::{
    FaceRef, LightmapQualityPreset, MAX_SOURCE_LUXELS_PER_FACE, Session, SurfaceOpKind,
};

use crate::gui::chrome::UiAction;
use crate::gui::face_edit_sheet::{FaceEditPatch, compact_btn, section_eyebrow};
use crate::gui::face_edit_state::selected_brush_target_ids;
use crate::gui::state::EditorUiState;
use crate::gui::theme;

const LIGHTMAP_PRESETS: &[u32] = &[8, 16, 32, 64];
const COL_OVER_LIMIT: Color32 = Color32::from_rgb(0xFF, 0x4A, 0x5A);

/// Renders Smoothing Groups (32), Lightmap / 3D Luxel-Grid, and Material Find/Replace sections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_face_edit_ext_sections(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    targets: &[FaceRef],
    primary_luxels: Option<(f64, f64)>,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let has_targets = !targets.is_empty();
    let op_targets = selected_brush_target_ids(session);

    draw_smoothing_groups(ui, state, targets, &op_targets, has_targets, actions);
    ui.separator();
    draw_lightmap_and_surface_ops(
        ui,
        state,
        targets,
        &op_targets,
        primary_luxels,
        has_targets,
        de,
        actions,
    );
    ui.separator();
    draw_material_replace(ui, state, &op_targets, de, actions);
}

fn draw_smoothing_groups(
    ui: &mut Ui,
    state: &mut EditorUiState,
    targets: &[FaceRef],
    op_targets: &[String],
    has_targets: bool,
    actions: &mut Vec<UiAction>,
) {
    section_eyebrow(ui, "Smoothing Groups (32)");

    let cell_w = ((ui.available_width() - 21.0) / 8.0).floor().max(26.0);
    for row in 0..4u32 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for col in 0..8u32 {
                let idx = row * 8 + col;
                let bit = 1u32 << idx;
                let active = (state.face_edit.draft_smoothing_groups & bit) != 0;
                let (fill, border, fg) = if active {
                    (theme::ACCENT, theme::ACCENT_HOVER, theme::ACCENT_TEXT)
                } else {
                    (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED)
                };
                let label = format!("{}", idx + 1);
                let btn = Button::new(RichText::new(label).monospace().size(9.5).color(fg))
                    .fill(fill)
                    .stroke(Stroke::new(1.0, border))
                    .min_size(vec2(cell_w, 16.0));
                if ui.add_enabled(has_targets, btn).clicked() {
                    let next = state.face_edit.draft_smoothing_groups ^ bit;
                    state.face_edit.draft_smoothing_groups = next;
                    actions.push(UiAction::ApplyFaceEdit(
                        FaceEditPatch {
                            smoothing_groups: Some(next),
                            ..Default::default()
                        }
                        .into_cmd(targets),
                    ));
                }
            }
        });
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui.add(compact_btn("Auto-Smooth (<= 45°)", false)).clicked() {
            actions.push(UiAction::RunSurfaceOp(SurfaceOpKind::AutoSmooth {
                targets: op_targets.to_vec(),
                max_angle_deg: 45.0,
            }));
        }
        if ui
            .add_enabled(has_targets, compact_btn("Reset (0)", false))
            .clicked()
        {
            state.face_edit.draft_smoothing_groups = 0;
            actions.push(UiAction::ApplyFaceEdit(
                FaceEditPatch {
                    smoothing_groups: Some(0),
                    ..Default::default()
                }
                .into_cmd(targets),
            ));
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_lightmap_and_surface_ops(
    ui: &mut Ui,
    state: &mut EditorUiState,
    targets: &[FaceRef],
    op_targets: &[String],
    primary_luxels: Option<(f64, f64)>,
    has_targets: bool,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    section_eyebrow(ui, "Lightmap & 3D Luxel-Grid");

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.label(RichText::new("Scale").size(10.5).color(theme::TEXT_MUTED));
        for &lm in LIGHTMAP_PRESETS {
            let active = state.face_edit.draft_lightmap_scale == lm;
            let (fill, border, fg) = if active {
                (theme::ACCENT, theme::ACCENT_HOVER, theme::ACCENT_TEXT)
            } else {
                (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT)
            };
            let btn = Button::new(
                RichText::new(format!("{lm}"))
                    .monospace()
                    .size(10.5)
                    .color(fg),
            )
            .fill(fill)
            .stroke(Stroke::new(1.0, border))
            .min_size(vec2(32.0, 21.0));
            if ui.add_enabled(has_targets, btn).clicked() {
                state.face_edit.draft_lightmap_scale = lm;
                actions.push(UiAction::ApplyFaceEdit(
                    FaceEditPatch {
                        lightmap_scale: Some(lm),
                        ..Default::default()
                    }
                    .into_cmd(targets),
                ));
            }
        }
        if let Some((lu, lv)) = primary_luxels {
            let over = lu > MAX_SOURCE_LUXELS_PER_FACE || lv > MAX_SOURCE_LUXELS_PER_FACE;
            let col = if over { COL_OVER_LIMIT } else { theme::TEXT };
            let txt = format!("{lu:.0} × {lv:.0} Luxel");
            ui.add_space(4.0);
            ui.label(
                RichText::new(txt)
                    .monospace()
                    .size(10.5)
                    .color(col)
                    .strong(),
            );
        }
    });

    ui.checkbox(&mut state.face_edit.show_luxel_grid, "3D Luxel-Grid");
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .add(compact_btn("64p Lightmap-Opt (<= 126)", true))
            .clicked()
        {
            actions.push(UiAction::RunSurfaceOp(SurfaceOpKind::OptimizeLightmaps64p));
        }
        if ui
            .add(compact_btn(
                if de {
                    "Verdeckte -> Nodraw"
                } else {
                    "Hidden -> Nodraw"
                },
                false,
            ))
            .clicked()
        {
            actions.push(UiAction::RunSurfaceOp(SurfaceOpKind::NodrawHiddenFaces {
                targets: op_targets.to_vec(),
            }));
        }
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.label(
            RichText::new(if de { "Stufe:" } else { "Tier:" })
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        for &(preset, lbl) in &[
            (LightmapQualityPreset::Performance64p, "64p Perf"),
            (
                LightmapQualityPreset::AaaBalanced,
                if de { "AAA-Stufe" } else { "AAA Tier" },
            ),
            (
                LightmapQualityPreset::CrispHero,
                if de { "Scharf" } else { "Crisp" },
            ),
        ] {
            if ui.add(compact_btn(lbl, false)).clicked() {
                actions.push(UiAction::RunSurfaceOp(
                    SurfaceOpKind::OptimizeLightmapsPreset { preset },
                ));
            }
        }
    });
}

fn draw_material_replace(
    ui: &mut Ui,
    state: &mut EditorUiState,
    op_targets: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    section_eyebrow(
        ui,
        if de {
            "Material Suchen / Ersetzen"
        } else {
            "Material Find / Replace"
        },
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add(
            egui::TextEdit::singleline(&mut state.face_edit.replace_find)
                .hint_text(if de { "Suchen" } else { "Find" })
                .desired_width((ui.available_width() * 0.48).max(80.0)),
        );
        ui.add(
            egui::TextEdit::singleline(&mut state.face_edit.replace_with)
                .hint_text(if de { "Ersetzen durch" } else { "Replace with" })
                .desired_width(ui.available_width().max(80.0)),
        );
    });
    ui.horizontal(|ui| {
        ui.checkbox(
            &mut state.face_edit.replace_exact,
            if de { "Exakt" } else { "Exact" },
        );
        let ready = !state.face_edit.replace_find.trim().is_empty()
            && !state.face_edit.replace_with.trim().is_empty();
        if ui
            .add_enabled(
                ready,
                compact_btn(if de { "Ersetzen" } else { "Replace" }, false),
            )
            .clicked()
        {
            actions.push(UiAction::RunSurfaceOp(SurfaceOpKind::ReplaceMaterial {
                find: state.face_edit.replace_find.trim().to_owned(),
                replace: state.face_edit.replace_with.trim().to_owned(),
                targets: op_targets.to_vec(),
                exact: state.face_edit.replace_exact,
            }));
        }
    });
}
