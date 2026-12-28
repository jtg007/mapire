//! Inline non-modal Face-Edit-Sheet (`Umschalt+A` / `Shift+A`) — anchored inside `CentralPanel`
//! with zero modal popups and zero fixed rest-chrome cost (`BAUPLAN.md` Paket 4.1c).

use egui::{Align, Button, DragValue, Frame, Layout, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{Command, FaceRef, FaceSelector, JustifyMode, Session, UvAlignMode};

use crate::gui::chrome::UiAction;
use crate::gui::face_edit_sheet_ext::draw_face_edit_ext_sections;
use crate::gui::face_edit_state::active_face_targets;
use crate::gui::i18n::Lang;
use crate::gui::theme;

use crate::gui::state::EditorUiState;

/// Draws the anchored inline non-modal `Face-Edit-Sheet` card inside `CentralPanel`.
pub fn draw_face_edit_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let pointer_busy = ui.ctx().egui_is_using_pointer();
    state.face_edit.sync_from_session(
        session,
        state.selected_face,
        state.selected_sub_block_id.as_deref(),
        pointer_busy,
    );

    let de = state.lang == Lang::De;
    let targets = active_face_targets(
        session,
        state.selected_face,
        state.selected_sub_block_id.as_deref(),
    );
    let primary_luxels = state.face_edit.primary_luxels;

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            let content_w = 360.0;
            ui.set_width(content_w);
            ui.spacing_mut().item_spacing.y = 2.0;

            draw_header(ui, state, de);
            ui.separator();

            let body_max_h = (ui.available_height() - 2.0).clamp(140.0, 560.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_face_edit_sheet_scroll")
                .max_height(body_max_h)
                .show(ui, |ui| {
                    ui.set_width(content_w - 6.0);
                    ui.spacing_mut().item_spacing.y = 2.0;

                    draw_material_and_pipette_section(ui, state, &targets, de, actions);
                    ui.separator();
                    draw_uv_projection_section(ui, state, &targets, de, actions);
                    ui.separator();
                    draw_face_edit_ext_sections(
                        ui,
                        state,
                        session,
                        &targets,
                        primary_luxels,
                        de,
                        actions,
                    );
                });
        });
}

fn draw_header(ui: &mut Ui, state: &mut EditorUiState, de: bool) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(if de {
                "Flächen-Editor"
            } else {
                "Face Edit Sheet"
            })
            .size(13.5)
            .color(theme::TEXT_TITLE)
            .strong(),
        );
        ui.label(
            RichText::new(if de { "Umschalt+A" } else { "Shift+A" })
                .monospace()
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                state.face_edit.open = false;
            }
            if lock_pill(ui, "SL", state.face_edit.scale_lock)
                .on_hover_text(if de {
                    "Skalierung sperren (SL): Zieht die Textur beim Vergrößern einer Wand mit, statt sie öfter zu wiederholen."
                } else {
                    "Scale Lock (SL): Stretches the texture with the wall when resizing instead of tiling more copies."
                })
                .clicked()
            {
                state.face_edit.scale_lock = !state.face_edit.scale_lock;
            }
            if lock_pill(ui, "TL", state.face_edit.texture_lock)
                .on_hover_text(if de {
                    "Textur-Sperre (TL): Hält das Muster fest am Block verankert, wenn du ihn verschiebst (z. B. Türschilder wandern sauber mit)."
                } else {
                    "Texture Lock (TL): Keeps texture alignment glued to the block while moving it (e.g. door graphics move cleanly with the door)."
                })
                .clicked()
            {
                state.face_edit.texture_lock = !state.face_edit.texture_lock;
            }
        });
    });
}

fn lock_pill(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let (fill, border, fg) = if active {
        (theme::ACCENT, theme::ACCENT_HOVER, theme::ACCENT_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED)
    };
    ui.add(
        Button::new(
            RichText::new(label)
                .monospace()
                .size(10.5)
                .strong()
                .color(fg),
        )
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .min_size(vec2(28.0, 21.0)),
    )
}

fn draw_material_and_pipette_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    targets: &[FaceRef],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let has_targets = !targets.is_empty();
    let mat_hdr = ui.label(
        RichText::new("MATERIAL & PIPETTE")
            .size(10.0)
            .color(theme::ACCENT)
            .strong(),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add(
            egui::TextEdit::singleline(&mut state.face_edit.draft_material)
                .hint_text("Material")
                .desired_width((ui.available_width() - 134.0).max(90.0)),
        )
        .labelled_by(mat_hdr.id);
        let mat_ok = has_targets && !state.face_edit.draft_material.trim().is_empty();
        if ui
            .add_enabled(
                mat_ok,
                compact_btn(if de { "Übernehmen" } else { "Apply" }, true),
            )
            .clicked()
        {
            actions.push(UiAction::ApplyFaceEdit(
                FaceEditPatch {
                    material: Some(state.face_edit.draft_material.trim().to_owned()),
                    ..Default::default()
                }
                .into_cmd(targets),
            ));
        }
        if ui
            .add(compact_btn("Pipette", false))
            .on_hover_text(if de {
                "Aktive Fläche als Quelle für Alt+RMT übernehmen"
            } else {
                "Sample active face as Alt+RMB wrap source"
            })
            .clicked()
        {
            actions.push(UiAction::PickFacePipette);
        }
    });
    let src_text = match &state.face_edit.pipette_source {
        Some(src) => match &src.face {
            Some(FaceSelector::Index(i)) => format!("{} [F{i}]", src.target),
            Some(FaceSelector::Cardinal(c)) => format!("{} [{c}]", src.target),
            None => src.target.clone(),
        },
        None => if de {
            "Alt+RMT: Kante abwickeln"
        } else {
            "Alt+RMB: Wrap edge"
        }
        .to_owned(),
    };
    ui.add(
        egui::Label::new(RichText::new(src_text).size(10.0).color(
            if state.face_edit.pipette_source.is_some() {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
        ))
        .truncate(),
    );
}

fn draw_uv_projection_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    targets: &[FaceRef],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let has_targets = !targets.is_empty();
    let (synced_scale, synced_offset, synced_rot) = state.face_edit.synced_uv;
    section_eyebrow(ui, if de { "UV-Projektion" } else { "UV Projection" });

    let mut commit_scale = false;
    let mut commit_offset = false;
    let mut commit_rot = false;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let lu = ui.label(
            RichText::new(if de { "U-Skala" } else { "U Scale" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let ru = ui
            .add_enabled(
                has_targets,
                DragValue::new(&mut state.face_edit.draft_u_scale)
                    .speed(0.02)
                    .range(-16.0..=16.0)
                    .max_decimals(3),
            )
            .labelled_by(lu.id);
        ui.add_space(6.0);
        let lv = ui.label(
            RichText::new(if de { "V-Skala" } else { "V Scale" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let rv = ui
            .add_enabled(
                has_targets,
                DragValue::new(&mut state.face_edit.draft_v_scale)
                    .speed(0.02)
                    .range(-16.0..=16.0)
                    .max_decimals(3),
            )
            .labelled_by(lv.id);
        if (ru.drag_stopped() || ru.lost_focus() || rv.drag_stopped() || rv.lost_focus())
            && ((state.face_edit.draft_u_scale - synced_scale[0]).abs() > 1e-6
                || (state.face_edit.draft_v_scale - synced_scale[1]).abs() > 1e-6)
        {
            commit_scale = true;
        }
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let lu = ui.label(
            RichText::new(if de { "U-Versatz" } else { "U Offset" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let ru = ui
            .add_enabled(
                has_targets,
                DragValue::new(&mut state.face_edit.draft_u_offset)
                    .speed(1.0)
                    .max_decimals(1),
            )
            .labelled_by(lu.id);
        ui.add_space(4.0);
        let lv = ui.label(
            RichText::new(if de { "V-Versatz" } else { "V Offset" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let rv = ui
            .add_enabled(
                has_targets,
                DragValue::new(&mut state.face_edit.draft_v_offset)
                    .speed(1.0)
                    .max_decimals(1),
            )
            .labelled_by(lv.id);
        if (ru.drag_stopped() || ru.lost_focus() || rv.drag_stopped() || rv.lost_focus())
            && ((state.face_edit.draft_u_offset - synced_offset[0]).abs() > 1e-6
                || (state.face_edit.draft_v_offset - synced_offset[1]).abs() > 1e-6)
        {
            commit_offset = true;
        }
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let lr = ui.label(
            RichText::new(if de { "Drehung °" } else { "Rotation °" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let rr = ui
            .add_enabled(
                has_targets,
                DragValue::new(&mut state.face_edit.draft_rotation)
                    .speed(1.0)
                    .range(-360.0..=360.0)
                    .max_decimals(1),
            )
            .labelled_by(lr.id);
        if (rr.drag_stopped() || rr.lost_focus())
            && (state.face_edit.draft_rotation - synced_rot).abs() > 1e-6
        {
            commit_rot = true;
        }
        ui.add_space(6.0);
        let world_btn = ui
            .add_enabled(
                has_targets,
                compact_btn(if de { "Welt" } else { "World" }, false),
            )
            .on_hover_text(if de {
                "Welt-Ausrichtung: Richtet die Textur am festen Weltraster aus, sodass Nachbarwände nahtlos zusammenpassen."
            } else {
                "World alignment: Projects texture along global world axes so neighboring walls tile seamlessly together."
            });
        if world_btn.clicked() {
            actions.push(UiAction::ApplyFaceEdit(
                FaceEditPatch {
                    align: Some(UvAlignMode::World),
                    ..Default::default()
                }
                .into_cmd(targets),
            ));
        }
        let face_btn = ui
            .add_enabled(
                has_targets,
                compact_btn(if de { "Fläche" } else { "Face" }, false),
            )
            .on_hover_text(if de {
                "Flächen-Ausrichtung: Legt die Textur flach parallel auf diese schräge Wand oder Rampe (verhindert Verzerrungen an Schrägen)."
            } else {
                "Face alignment: Projects texture flat onto this angled wall or ramp so sloped surfaces don't stretch."
            });
        if face_btn.clicked() {
            actions.push(UiAction::ApplyFaceEdit(
                FaceEditPatch {
                    align: Some(UvAlignMode::Face),
                    ..Default::default()
                }
                .into_cmd(targets),
            ));
        }
    });

    if commit_scale
        && state.face_edit.draft_u_scale.abs() > 1e-6
        && state.face_edit.draft_v_scale.abs() > 1e-6
    {
        actions.push(UiAction::ApplyFaceEdit(
            FaceEditPatch {
                u_scale: Some(state.face_edit.draft_u_scale),
                v_scale: Some(state.face_edit.draft_v_scale),
                ..Default::default()
            }
            .into_cmd(targets),
        ));
    }
    if commit_offset {
        actions.push(UiAction::ApplyFaceEdit(
            FaceEditPatch {
                u_offset: Some(state.face_edit.draft_u_offset),
                v_offset: Some(state.face_edit.draft_v_offset),
                ..Default::default()
            }
            .into_cmd(targets),
        ));
    }
    if commit_rot {
        actions.push(UiAction::ApplyFaceEdit(
            FaceEditPatch {
                rotation: Some(state.face_edit.draft_rotation),
                ..Default::default()
            }
            .into_cmd(targets),
        ));
    }

    let justify_btns = [
        ("L", JustifyMode::Left),
        ("R", JustifyMode::Right),
        (if de { "O" } else { "T" }, JustifyMode::Top),
        (if de { "U" } else { "B" }, JustifyMode::Bottom),
        (if de { "Mitte" } else { "C" }, JustifyMode::Center),
        ("Fit", JustifyMode::Fit),
    ];
    ui.add_space(1.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let btn_w = ((ui.available_width() - 15.0) / 6.0).floor().max(34.0);
        for (lbl, mode) in justify_btns {
            let btn = Button::new(RichText::new(lbl).size(10.5).color(theme::TEXT))
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .min_size(vec2(btn_w, 19.0));
            let r = ui.add_enabled(has_targets, btn);
            if crate::gui::help_tips::with_help_tip(r, ui, lbl).clicked() {
                actions.push(UiAction::ApplyFaceEdit(
                    FaceEditPatch {
                        justify: Some(mode),
                        treat_as_one: state.face_edit.treat_as_one,
                        ..Default::default()
                    }
                    .into_cmd(targets),
                ));
            }
        }
    });

    ui.horizontal(|ui| {
        let tao_lbl = if de { "Als Einheit" } else { "Treat as One" };
        let tao_cb = ui.checkbox(&mut state.face_edit.treat_as_one, tao_lbl);
        crate::gui::help_tips::with_help_tip(tao_cb, ui, tao_lbl);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let hs = ui.add_enabled(has_targets, compact_btn("Source-2 Hotspot", true));
            if crate::gui::help_tips::with_help_tip(hs, ui, "Source-2 Hotspot").clicked() {
                actions.push(UiAction::ApplyFaceEdit(
                    FaceEditPatch {
                        hotspot: true,
                        ..Default::default()
                    }
                    .into_cmd(targets),
                ));
            }
        });
    });
}

#[derive(Default)]
pub(crate) struct FaceEditPatch {
    pub material: Option<String>,
    pub u_scale: Option<f64>,
    pub v_scale: Option<f64>,
    pub u_offset: Option<f64>,
    pub v_offset: Option<f64>,
    pub rotation: Option<f64>,
    pub align: Option<UvAlignMode>,
    pub justify: Option<JustifyMode>,
    pub treat_as_one: bool,
    pub lightmap_scale: Option<u32>,
    pub smoothing_groups: Option<u32>,
    pub hotspot: bool,
}

impl FaceEditPatch {
    pub(crate) fn into_cmd(self, targets: &[FaceRef]) -> Command {
        Command::FaceEdit {
            targets: targets.to_vec(),
            material: self.material,
            u_scale: self.u_scale,
            v_scale: self.v_scale,
            u_offset: self.u_offset,
            v_offset: self.v_offset,
            rotation: self.rotation,
            align: self.align,
            justify: self.justify,
            treat_as_one: self.treat_as_one,
            lightmap_scale: self.lightmap_scale,
            smoothing_groups: self.smoothing_groups,
            hotspot: self.hotspot,
            tex_size: Some([256, 256]),
        }
    }
}

pub(crate) fn section_eyebrow(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .size(10.5)
            .color(theme::TEXT_MUTED)
            .strong(),
    );
}

pub(crate) fn compact_btn(label: &str, accent: bool) -> Button<'_> {
    let (fill, border, fg) = if accent {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT)
    };
    Button::new(RichText::new(label).size(10.5).color(fg))
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .min_size(vec2(0.0, 20.0))
}
