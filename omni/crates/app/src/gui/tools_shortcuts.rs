//! Executes shortcut actions on the session and the editor state.

use omni_session::{Command, Session};
use omni_view::{GizmoMode, QuadCameras};

use crate::gui::chrome::UiAction;
use crate::gui::look_adapter::compute_map_bounds;
use crate::gui::shortcuts::ShortcutAction;
use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::tools_helpers::selection_bounds;
use crate::gui::viewport_input::view_kind_for_pane;

pub(crate) fn apply_shortcut_action(
    session: &mut Session,
    ui_state: &mut EditorUiState,
    cameras: &mut QuadCameras,
    action: ShortcutAction,
    cancel_fn: impl FnOnce(),
) -> Result<Option<UiAction>, String> {
    match action {
        ShortcutAction::ToolSelect => {
            cancel_fn();
            ui_state.tool = ToolKind::Select;
            ui_state.clear_sub_selection();
        }
        ShortcutAction::ToolBlock => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Block);
        }
        ShortcutAction::ToolClip => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Clip);
        }
        ShortcutAction::ToolEntity => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Entity);
        }
        ShortcutAction::ToolMeasure => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Measure);
        }
        ShortcutAction::ToolTerrain => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Terrain);
        }
        ShortcutAction::ToolZones => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Zones);
        }
        ShortcutAction::ToolChalk => {
            cancel_fn();
            ui_state.activate_tool(ToolKind::Chalk);
        }
        ShortcutAction::ModeVertex => {
            cancel_fn();
            ui_state.tool = ToolKind::Select;
            ui_state.edit_mode = EditMode::Object;
            ui_state.selected_face = None;
            ui_state.clear_sub_selection();
            ui_state.gizmo_mode = GizmoMode::Vertex;
        }
        ShortcutAction::ModeEdge => {
            cancel_fn();
            ui_state.tool = ToolKind::Select;
            ui_state.edit_mode = EditMode::Object;
            ui_state.selected_face = None;
            ui_state.clear_sub_selection();
            ui_state.gizmo_mode = GizmoMode::Edge;
        }
        ShortcutAction::ModeFace => {
            cancel_fn();
            ui_state.clear_sub_selection();
            ui_state.edit_mode = EditMode::Face;
        }
        ShortcutAction::ModeObject => {
            cancel_fn();
            ui_state.edit_mode = EditMode::Object;
            ui_state.selected_face = None;
            ui_state.clear_sub_selection();
            ui_state.gizmo_mode = GizmoMode::Universal;
        }
        ShortcutAction::ToggleFaceEditSheet => {
            return Ok(Some(UiAction::ToggleFaceEditSheet));
        }
        ShortcutAction::ToggleRotateGizmo => {
            cancel_fn();
            ui_state.tool = ToolKind::Select;
            ui_state.edit_mode = EditMode::Object;
            ui_state.selected_face = None;
            ui_state.clear_sub_selection();
            ui_state.gizmo_mode = if ui_state.gizmo_mode == GizmoMode::Rotate {
                GizmoMode::Universal
            } else {
                GizmoMode::Rotate
            };
        }
        ShortcutAction::SnapToGround => return Ok(Some(UiAction::SnapToGround)),
        ShortcutAction::GridFiner => ui_state.grid_finer(),
        ShortcutAction::GridCoarser => ui_state.grid_coarser(),
        ShortcutAction::ViewMaximize => {
            cancel_fn();
            ui_state.toggle_quad_view();
        }
        ShortcutAction::ViewToggleQuad => {
            cancel_fn();
            ui_state.toggle_quad_or_return_3d();
        }
        ShortcutAction::ToggleToolBrushes => ui_state.toggle_tool_brushes(),
        ShortcutAction::FrameSelection => {
            let bounds =
                selection_bounds(session).unwrap_or_else(|| compute_map_bounds(session.map()));
            cameras.frame_all(&bounds);
        }
        ShortcutAction::ToggleShelf => ui_state.show_shelf = !ui_state.show_shelf,
        ShortcutAction::ToggleSearch => {
            ui_state.show_search = !ui_state.show_search;
            ui_state.search_focus_pending = ui_state.show_search;
        }
        ShortcutAction::ToggleCheatSheet => {
            ui_state.show_cheatsheet = !ui_state.show_cheatsheet;
        }
        ShortcutAction::HideSelected => session.hide_selection(),
        ShortcutAction::IsolateSelected => session.isolate_selection(),
        ShortcutAction::UnhideAll => session.unhide_all(),
        ShortcutAction::Undo => return Ok(Some(UiAction::Undo)),
        ShortcutAction::Redo => return Ok(Some(UiAction::Redo)),
        ShortcutAction::Copy => return Ok(Some(UiAction::CopySelection)),
        ShortcutAction::Paste => return Ok(Some(UiAction::PasteClipboard)),
        ShortcutAction::OpenPasteSpecial => {
            return Ok(Some(UiAction::Action43a(
                crate::gui::studio_43a_state::UiAction43a::OpenPasteSpecial,
            )));
        }
        ShortcutAction::SelectAll => return Ok(Some(UiAction::SelectAllVisible)),
        ShortcutAction::Confirm => return Ok(Some(UiAction::ConfirmClip(false))),
        ShortcutAction::ConfirmFlip => return Ok(Some(UiAction::ConfirmClip(true))),
        ShortcutAction::Duplicate => {
            if !session.selection().is_empty() {
                return Ok(Some(UiAction::DuplicateSelection));
            }
        }
        ShortcutAction::Rotate90 => {
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let cmds = crate::gui::prop_companions::build_rotate_90_commands(
                session,
                &hidden,
                ui_state.link_prop_companions,
            );
            if !cmds.is_empty() {
                return Ok(Some(UiAction::ApplyCommands(cmds)));
            }
        }
        ShortcutAction::TieToEntity => return Ok(Some(UiAction::OpenTieToEntity)),
        ShortcutAction::MoveToWorld => return Ok(Some(UiAction::MoveToWorld)),
        ShortcutAction::ConvexMerge => return Ok(Some(UiAction::ConvexMergeSelection)),
        ShortcutAction::OpenFile => return Ok(Some(UiAction::OpenProject)),
        ShortcutAction::OpenProjectFolder => return Ok(Some(UiAction::OpenProjectFolder)),
        ShortcutAction::Save => return Ok(Some(UiAction::Save)),
        ShortcutAction::SaveAs => return Ok(Some(UiAction::SaveAs)),
        ShortcutAction::ExportVmf => return Ok(Some(UiAction::ExportVmf)),
        ShortcutAction::Delete => {
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let cmds: Vec<Command> = crate::gui::prop_companions::expand_targets_with_companions(
                session,
                &hidden,
                &session.selection(),
                ui_state.link_prop_companions,
            )
            .into_iter()
            .map(|target| Command::Delete { target })
            .collect();
            if !cmds.is_empty() {
                return Ok(Some(UiAction::ApplyCommands(cmds)));
            }
        }
        ShortcutAction::Play => return Ok(Some(UiAction::Play)),
        ShortcutAction::ToggleCompilePopover => {
            return Ok(Some(UiAction::ToggleCompilePopover));
        }
        ShortcutAction::PlaytestInfantry => {
            return Ok(Some(UiAction::Action72(
                crate::gui::studio_72_state::UiAction72::EnterPlaytest(
                    omni_session::PlaytestMode::Infantry,
                ),
            )));
        }
        ShortcutAction::PlaytestVehicle => {
            return Ok(Some(UiAction::Action72(
                crate::gui::studio_72_state::UiAction72::EnterPlaytest(
                    omni_session::PlaytestMode::Vehicle,
                ),
            )));
        }
        ShortcutAction::PlaytestCommander => {
            return Ok(Some(UiAction::Action72(
                crate::gui::studio_72_state::UiAction72::EnterPlaytest(
                    omni_session::PlaytestMode::Commander,
                ),
            )));
        }
        ShortcutAction::Cancel => {
            let had_overlay = ui_state.settings.open
                || ui_state.show_project_popover
                || ui_state.show_search
                || ui_state.show_cheatsheet
                || ui_state.show_about_card
                || ui_state.show_agent_popover
                || ui_state.show_guardian_popover
                || ui_state.show_compile_popover
                || ui_state.show_tie_entity_popover
                || ui_state.show_brush_ops_popover
                || ui_state.show_arch_shapes_popover
                || ui_state.face_edit.open
                || ui_state.inspector_42a.has_active_overlay()
                || ui_state.studio_42b.has_active_overlay()
                || ui_state.studio_43a.has_active_overlay()
                || ui_state.pending_discard.is_some();
            cancel_fn();
            ui_state.close_overlays();
            if !had_overlay && ui_state.compile_running {
                return Ok(Some(UiAction::CancelCompile));
            }
        }
        ShortcutAction::FlyForward
        | ShortcutAction::FlyBack
        | ShortcutAction::FlyLeft
        | ShortcutAction::FlyRight
        | ShortcutAction::FlyDown
        | ShortcutAction::FlyUp
        | ShortcutAction::DragDuplicate
        | ShortcutAction::DragFreeSnap => {}
        ShortcutAction::ToolOverlay | ShortcutAction::ToolDecal => {
            cancel_fn();
            ui_state.start_image_placement(action == ShortcutAction::ToolDecal);
        }
        ShortcutAction::ToggleProblems => {
            ui_state.show_guardian_popover = !ui_state.show_guardian_popover;
        }
        ShortcutAction::FlipHorizontal | ShortcutAction::FlipVertical => {
            let kind = view_kind_for_pane(ui_state.active_pane);
            let vertical = action == ShortcutAction::FlipVertical;
            let axis = crate::gui::host_nudge::flip_axis(cameras.get(kind), vertical);
            return Ok(Some(UiAction::FlipSelection(axis)));
        }
        // Handled by `StudioHost::try_keyboard_edit`.
        ShortcutAction::NudgeLeft
        | ShortcutAction::NudgeRight
        | ShortcutAction::NudgeForward
        | ShortcutAction::NudgeBack
        | ShortcutAction::NudgeUp
        | ShortcutAction::NudgeDown
        | ShortcutAction::ToggleMouseLook => {}
    }
    Ok(None)
}
