use std::path::PathBuf;

use egui::{Frame, Margin, RichText, Stroke, Ui, pos2};
use omni_session::{
    AlignAxis, AlignMode, ArchShapeParams, AtmospherePreset, BuildRecipeKind, CheckReport, Command,
    Session, StarterOptions, SurfaceOpKind,
};

use crate::gui::arch_shapes_popover::draw_arch_shapes_popover;
use crate::gui::asset_picker::{
    draw_entity_picker_body, draw_material_picker_body, draw_prop_picker_body,
};
use crate::gui::brush_ops_popover::draw_brush_ops_popover;
use crate::gui::chrome_sheets::{draw_central_sheets_and_overlays, draw_status_bar};
use crate::gui::face_edit_sheet::draw_face_edit_sheet;
use crate::gui::inspector::draw_context_inspector;
use crate::gui::left_dock::draw_left_dock;
use crate::gui::overlays::{draw_project_popover_card, draw_raycast_command_palette};
use crate::gui::presets::SmartPreset;
use crate::gui::state::{EditorUiState, ShelfTab};
use crate::gui::studio_controls::underline_tab_bar;
use crate::gui::theme;
use crate::gui::tie_entity_popover::draw_tie_entity_popover;
use crate::gui::top_bar::draw_top_bar;
use crate::gui::viewport_hud::{draw_floating_viewport_pill, draw_viewport_hud};
use crate::gui::welcome_card::draw_welcome_card;

/// Actions emitted by the menu-free 2026 UI chrome, Left Studio Dock, Command Palette, and Inspector.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    /// Opens the start map selection.
    NewEmpiresStarter,
    /// Builds the chosen starting map (asks first when edits are unsaved).
    CreateStarter(StarterOptions),
    NewPracticeRoom,
    NewEmptyMap,
    OpenProject,
    OpenProjectFolder,
    OpenPath(PathBuf),
    Save,
    SaveAs,
    SaveToPath(PathBuf),
    ExportVmf,
    ExportVmfToPath(PathBuf),
    BumpReleaseVersion,
    Undo,
    Redo,
    CopySelection,
    PasteClipboard,
    SelectAllVisible,
    ConfirmClip(bool),
    DuplicateSelection,
    RotateSelection90,
    SnapToGround,
    FlipSelection([f64; 3]),
    FitTextureSelection,
    DeleteSelection,
    HideSelected,
    IsolateSelected,
    UnhideAll,
    FrameSelection,
    ApplyAtmosphere(AtmospherePreset),
    SetSkybox(String),
    GenerateAlpineTerrain,
    ComputeMinimapOverview,
    RunIoAudit,
    VbspSealCheck,
    Play,
    CompileOnly,
    CancelCompile,
    ToggleCompilePopover,
    AgentTogglePause,
    AgentUndoLast,
    SetTargetPlayers(u32),
    SetStructuralGrid(u32),
    GuardianAutoFix,
    /// Repairs only the findings with this code.
    GuardianFix(String),
    OpenTieToEntity,
    TieToEntity(String),
    MoveToWorld,
    HollowSelection(f64),
    StampOpeningSelection {
        delete_cutter: bool,
    },
    ConvexMergeSelection,
    SnapSelectionVertices(f64),
    WeldSelectionVertices(f64),
    AlignSelection(AlignAxis, AlignMode),
    DistributeSelection(AlignAxis, bool),
    CenterSelectionOrigins,
    OpenArchShapesPopover,
    InsertArchShape {
        shape: ArchShapeParams,
        yaw_deg: f64,
        tie_to_detail: bool,
    },
    InsertBuildRecipe {
        recipe: BuildRecipeKind,
        yaw_deg: f64,
        width_hu: f64,
        length_hu: f64,
        height_hu: f64,
    },
    InsertPreset(SmartPreset),
    SelectIds(Vec<String>),
    ApplyCommands(Vec<Command>),
    ToggleFaceEditSheet,
    ApplyFaceEdit(Command),
    RunSurfaceOp(SurfaceOpKind),
    PickFacePipette,
    ToggleMapProperties,
    ToggleEntityReport,
    OpenEntityReport,
    StartTargetnamePipette {
        targets: Vec<String>,
        key: String,
    },
    PromptDynamicLightConvert(Vec<String>),
    ConfirmDynamicLightConvert {
        targets: Vec<String>,
        with_glow_sprite: bool,
    },
    ConfirmDiscard,
    SaveAndProceedDiscard,
    Settings(crate::gui::settings_state::SettingsAction),
    Action42b(crate::gui::studio_42b_state::UiAction42b),
    Action43a(crate::gui::studio_43a_state::UiAction43a),
    Action43b(crate::gui::studio_43b_state::UiAction43b),
    Action51a(crate::gui::studio_51a_state::UiAction51a),
    Action52(crate::gui::studio_52_state::UiAction52),
    Action53(crate::gui::studio_53_state::UiAction53),
    Action61a(crate::gui::studio_61a_state::UiAction61a),
    Action61b(crate::gui::studio_61b_state::UiAction61b),
    Action62(crate::gui::studio_62_state::UiAction62),
    Action63a(crate::gui::studio_63a_state::UiAction63a),
    Action63b(crate::gui::studio_63b_state::UiAction63b),
    Action71a(crate::gui::studio_71a_state::UiAction71a),
    Action72(crate::gui::studio_72_state::UiAction72),
    Action73(crate::gui::studio_73_state::UiAction73),
    Action81(crate::gui::studio_81_state::UiAction81),
    ActionOpt(crate::gui::studio_opt_state::UiActionOpt),
}

/// Live count of rendered controls for `BAUPLAN.md` section 11 control-budget enforcement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UiFrameMetrics {
    pub fixed_rest_controls: usize,
    pub inspector_essential_controls: usize,
}

/// Draws the entire docked "Terrain Forge" studio shell (zero modal popups, zero 90s menus).
pub fn draw_studio_ui(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
) -> (Vec<UiAction>, UiFrameMetrics) {
    draw_studio_ui_with_viewport(ui, state, session, |_ui| {})
}

/// Draws the studio shell while letting the caller paint the live 3D/4-view viewport inside
/// `CentralPanel` directly underneath the frosted floating viewport pill and inline overlays.
pub fn draw_studio_ui_with_viewport<F>(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    paint_viewport: F,
) -> (Vec<UiAction>, UiFrameMetrics)
where
    F: FnOnce(&mut Ui),
{
    draw_studio_ui_with_report(ui, state, session, None, paint_viewport)
}

/// Like [`draw_studio_ui_with_viewport`], reusing a revision-cached [`CheckReport`] when supplied
/// so hover/orbit frames perform zero redundant guardian passes (`Paket 3.2d`).
pub fn draw_studio_ui_with_report<F>(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    cached_report: Option<&CheckReport>,
    paint_viewport: F,
) -> (Vec<UiAction>, UiFrameMetrics)
where
    F: FnOnce(&mut Ui),
{
    let mut actions = Vec::new();
    let mut metrics = UiFrameMetrics::default();
    crate::gui::help_tips::set_ui_help_context(ui.ctx(), state.lang, state.tool);
    let owned_report;
    let report = match cached_report {
        Some(r) => r,
        None => {
            owned_report = session.run_checks_non_blocking().0;
            &owned_report
        }
    };

    draw_top_bar(ui, state, session, report, &mut actions, &mut metrics);
    draw_status_bar(ui, state, session, report, &mut metrics);
    draw_left_dock(ui, state, session, &mut actions, &mut metrics);

    if !session.selection().is_empty() && !state.studio_42b.playtest_72.summary.active {
        draw_context_inspector(ui, state, session, &mut actions, &mut metrics);
    }

    if state.show_shelf {
        draw_bottom_shelf(ui, state, session, &mut actions);
    }

    draw_central_viewport_host(
        ui,
        state,
        session,
        report,
        &mut actions,
        &mut metrics,
        paint_viewport,
    );

    (actions, metrics)
}

fn bar_frame() -> Frame {
    Frame::NONE
        .fill(theme::SURFACE)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .inner_margin(Margin::symmetric(10, 8))
}

fn draw_bottom_shelf(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let s = state.strings();
    egui::Panel::bottom("omni_bottom_shelf")
        .resizable(true)
        .min_size(180.0)
        .default_size(236.0)
        .frame(bar_frame())
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let full_w = ui.available_width();
            let tabs = [
                ("Props (.mdl)", None, state.shelf_tab == ShelfTab::Props),
                (
                    s.shelf_textures,
                    None,
                    state.shelf_tab == ShelfTab::Textures,
                ),
                (
                    s.shelf_entities,
                    None,
                    state.shelf_tab == ShelfTab::Entities,
                ),
                (s.shelf_log, None, state.shelf_tab == ShelfTab::Log),
            ];
            if let Some(idx) = underline_tab_bar(ui, "omni_bottom_shelf_tabs", full_w, &tabs, false)
            {
                state.shelf_tab = match idx {
                    0 => ShelfTab::Props,
                    1 => ShelfTab::Textures,
                    2 => ShelfTab::Entities,
                    _ => ShelfTab::Log,
                };
            }
            ui.add_space(6.0);
            match state.shelf_tab {
                ShelfTab::Props => draw_prop_picker_body(ui, state, session, true),
                ShelfTab::Textures => draw_material_picker_body(ui, state, session, actions, true),
                ShelfTab::Entities => draw_entity_picker_body(ui, state, session, true),
                ShelfTab::Log => {
                    if state.compile_running {
                        let cancel_lbl = match state.lang {
                            crate::gui::i18n::Lang::De => "Kompilierung abbrechen",
                            crate::gui::i18n::Lang::En => "Cancel Compile",
                        };
                        ui.horizontal(|ui| {
                            let stage = state.compile_stage.as_deref().unwrap_or("vbsp");
                            ui.label(
                                RichText::new(format!("{stage}..."))
                                    .size(11.0)
                                    .color(theme::WARN)
                                    .strong(),
                            );
                            if crate::gui::help_tips::with_help_tip(
                                ui.button(cancel_lbl),
                                ui,
                                cancel_lbl,
                            )
                            .clicked()
                            {
                                actions.push(UiAction::CancelCompile);
                            }
                        });
                    }
                    let log_h = ui.available_height().max(48.0);
                    egui::ScrollArea::vertical()
                        .id_salt("omni_shelf_log_scroll")
                        .min_scrolled_height(log_h.min(64.0))
                        .max_height(log_h)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            if state.compile_log.is_empty() {
                                let empty_log = match state.lang {
                                    crate::gui::i18n::Lang::De => {
                                        "Noch kein Protokoll — erscheint automatisch beim Kompilieren (F9)."
                                    }
                                    crate::gui::i18n::Lang::En => {
                                        "No log output yet — appears automatically when compiling (F9)."
                                    }
                                };
                                ui.label(RichText::new(empty_log).size(11.0).color(theme::TEXT_SUBTLE));
                            } else {
                                for line in &state.compile_log {
                                    ui.monospace(line);
                                }
                            }
                        });
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_central_viewport_host<F>(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    report: &CheckReport,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
    paint_viewport: F,
) where
    F: FnOnce(&mut Ui),
{
    let s = state.strings();
    egui::CentralPanel::default()
        .frame(Frame::NONE.fill(theme::CANVAS).inner_margin(Margin::ZERO))
        .show(ui, |ui| {
            let panel_rect = ui.max_rect();

            paint_viewport(ui);
            let hud_painter = ui
                .ctx()
                .layer_painter(egui::LayerId::new(
                    egui::Order::Middle,
                    egui::Id::unique("omni_viewport_hud_triad"),
                ))
                .with_clip_rect(panel_rect);
            draw_viewport_hud(&hud_painter, panel_rect, state);
            draw_floating_viewport_pill(ui.ctx(), panel_rect, state, actions, metrics);
            draw_welcome_card(ui.ctx(), panel_rect, state, session, actions, s);

            if state.show_project_popover {
                egui::Area::new(egui::Id::unique("omni_project_popover_card"))
                    .fixed_pos(pos2(10.0, 50.0))
                    .order(egui::Order::Foreground)
                    .show(ui.ctx(), |ui| {
                        draw_project_popover_card(ui, state, actions, s);
                    });
            }

            if state.show_search {
                let pal_w = 460.0_f32.min((panel_rect.width() - 24.0).max(280.0));
                let cx = panel_rect.center().x - pal_w * 0.5;
                let has_banner = state.pending_discard.is_some() || state.leak_banner.is_some();
                let pal_y = panel_rect.top() + if has_banner { 112.0 } else { 48.0 };
                egui::Area::new(egui::Id::unique("omni_raycast_command_palette"))
                    .fixed_pos(pos2(cx.max(panel_rect.left() + 12.0), pal_y))
                    .order(egui::Order::Foreground)
                    .show(ui.ctx(), |ui| {
                        ui.set_width(pal_w);
                        draw_raycast_command_palette(ui, state, session, actions, s);
                    });
            }

            if state.show_tie_entity_popover {
                let pop_w = 460.0_f32.min((panel_rect.width() - 24.0).max(280.0));
                let cx = (panel_rect.center().x - pop_w * 0.5).max(panel_rect.left() + 12.0);
                let max_card_h = (panel_rect.height() - 168.0).max(180.0);
                egui::Area::new(egui::Id::unique("omni_tie_entity_popover"))
                    .fixed_pos(pos2(cx, panel_rect.top() + 48.0))
                    .order(egui::Order::Foreground)
                    .show(ui.ctx(), |ui| {
                        ui.set_max_width(pop_w);
                        ui.set_max_height(max_card_h);
                        draw_tie_entity_popover(ui, state, actions);
                    });
            }

            if state.show_brush_ops_popover {
                let pop_w = 364.0_f32.min((panel_rect.width() - 24.0).max(280.0));
                let cx = (panel_rect.center().x - pop_w * 0.5).max(panel_rect.left() + 12.0);
                let max_card_h = (panel_rect.height() - 168.0).max(180.0);
                egui::Area::new(egui::Id::unique("omni_brush_ops_popover"))
                    .fixed_pos(pos2(cx, panel_rect.top() + 48.0))
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .show(ui.ctx(), |ui| {
                        ui.set_max_width(pop_w);
                        ui.set_max_height(max_card_h);
                        draw_brush_ops_popover(ui, state, session, actions);
                    });
            }

            if state.show_arch_shapes_popover {
                let pop_w = 460.0_f32.min((panel_rect.width() - 24.0).max(280.0));
                let cx = (panel_rect.center().x - pop_w * 0.5).max(panel_rect.left() + 12.0);
                let max_card_h = (panel_rect.height() - 168.0).max(180.0);
                egui::Area::new(egui::Id::unique("omni_arch_shapes_popover"))
                    .fixed_pos(pos2(cx, panel_rect.top() + 48.0))
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .show(ui.ctx(), |ui| {
                        ui.set_max_width(pop_w);
                        ui.set_max_height(max_card_h);
                        draw_arch_shapes_popover(ui, state, actions);
                    });
            }

            if state.face_edit.open {
                let pop_w = 376.0_f32.min((panel_rect.width() - 24.0).max(280.0));
                let max_card_h = (panel_rect.height() - 116.0).max(180.0);
                egui::Area::new(egui::Id::unique("omni_face_edit_sheet"))
                    .fixed_pos(pos2(panel_rect.left() + 12.0, panel_rect.top() + 48.0))
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .show(ui.ctx(), |ui| {
                        ui.set_max_width(pop_w);
                        ui.set_max_height(max_card_h);
                        draw_face_edit_sheet(ui, state, session, actions);
                    });
            }

            draw_central_sheets_and_overlays(
                ui.ctx(),
                panel_rect,
                state,
                session,
                report,
                actions,
                s,
            );
        });
}
