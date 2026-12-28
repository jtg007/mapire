use omni_session::{Command, FaceSelector, PlayRequest};

use crate::gui::chrome::UiAction;
use crate::gui::grounding::build_snap_to_ground_commands;
pub(crate) use crate::gui::host_world_actions::block_on_simple;
use crate::gui::i18n::Lang;
use crate::gui::insert_place::shift_commands;
use crate::gui::look_adapter::compute_map_bounds;
use crate::gui::state::PendingDiscardAction;
use crate::gui::tools_drag::all_visible_ids;
use crate::gui::tools_helpers::selection_bounds;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub fn execute_ui_action(&mut self, action: UiAction) {
        if self.try_execute_extension_ui_action(&action) {
            return;
        }
        match action {
            UiAction::NewEmpiresStarter => {
                self.ui_state.close_overlays();
                self.ui_state.starter.open = true;
            }
            UiAction::CreateStarter(opts) => {
                if self.has_unsaved_user_edits() {
                    self.ui_state.pending_discard = Some(PendingDiscardAction::CreateStarter(opts));
                } else {
                    self.replace_with_starter(&opts);
                }
            }
            UiAction::NewPracticeRoom => {
                if self.has_unsaved_user_edits() {
                    self.ui_state.pending_discard = Some(PendingDiscardAction::NewPracticeRoom);
                } else {
                    self.replace_with_practice_room();
                }
            }
            UiAction::NewEmptyMap => {
                if self.has_unsaved_user_edits() {
                    self.ui_state.pending_discard = Some(PendingDiscardAction::NewEmptyMap);
                } else {
                    self.replace_with_empty_map();
                }
            }
            UiAction::OpenProject => {
                if self.has_unsaved_user_edits() {
                    self.ui_state.pending_discard = Some(PendingDiscardAction::OpenProject);
                } else {
                    self.spawn_open_file_dialog();
                }
            }
            UiAction::OpenProjectFolder => {
                if self.has_unsaved_user_edits() {
                    self.ui_state.pending_discard = Some(PendingDiscardAction::OpenProjectFolder);
                } else {
                    self.spawn_open_folder_dialog();
                }
            }
            UiAction::OpenPath(path) => self.request_open_path(path),
            UiAction::Save => self.save_current_or_prompt(),
            UiAction::SaveAs => self.spawn_save_as_dialog(),
            UiAction::SaveToPath(path) => self.save_project_to_path(path),
            UiAction::ExportVmf => self.spawn_export_vmf_dialog(),
            UiAction::ExportVmfToPath(path) => self.export_vmf_to_path(path),
            UiAction::BumpReleaseVersion => self.exec_bump_release_version(),
            UiAction::Undo => {
                let ok = {
                    let sess_arc = self.backend().session();
                    let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.undo().is_ok()
                };
                if ok {
                    self.sync_viewport_rebase_delta_from_session();
                    self.ui_state.clear_sub_selection();
                    self.ui_state.selected_sub_block_id = None;
                    self.bump_scene();
                }
            }
            UiAction::Redo => {
                let ok = {
                    let sess_arc = self.backend().session();
                    let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.redo().is_ok()
                };
                if ok {
                    self.sync_viewport_rebase_delta_from_session();
                    self.ui_state.clear_sub_selection();
                    self.ui_state.selected_sub_block_id = None;
                    self.bump_scene();
                }
            }
            UiAction::CopySelection => {
                let sess_arc = self.backend().session();
                let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let count = self.clipboard.copy_selection(&sess);
                if count > 0 {
                    let msg = if self.ui_state.lang == Lang::De {
                        format!("{count} Element(e) kopiert")
                    } else {
                        format!("Copied {count} item(s) to clipboard")
                    };
                    self.ui_state.compile_log.push(msg);
                }
            }
            UiAction::PasteClipboard => {
                let cmds = self.clipboard.peek_paste_commands(self.ui_state.grid_size);
                if !cmds.is_empty() {
                    let sess_arc = self.backend().session();
                    let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    match sess.apply(&cmds) {
                        Ok(summary) => {
                            self.clipboard.commit_paste();
                            if !summary.created_ids.is_empty() {
                                sess.set_selection(summary.created_ids);
                                self.ui_state.selected_face = None;
                                self.ui_state.selected_sub_block_id = None;
                                self.ui_state.clear_sub_selection();
                            }
                            self.bump_scene();
                        }
                        Err(err) => self.ui_state.compile_log.push(format!("Paste: {err}")),
                    }
                }
            }
            UiAction::SelectAllVisible => {
                let show_tools = self.ui_state.show_tool_brushes;
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let hidden = self.effective_hidden_ids(&sess);
                let ids = all_visible_ids(&sess, &hidden, show_tools);
                sess.set_selection(ids);
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            UiAction::ConfirmClip(flip) => {
                if self.ui_state.tool == crate::gui::state::ToolKind::Zones {
                    self.exec_finish_zone_polygon();
                    return;
                }
                let cam = *self.cameras.get(self.active_view_kind());
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                match self
                    .tools
                    .confirm_active_tool(&mut sess, &self.ui_state, &cam, flip)
                {
                    Ok(true) => self.bump_scene(),
                    Ok(false) => {}
                    Err(err) => self.ui_state.compile_log.push(err),
                }
            }
            UiAction::DuplicateSelection => {
                let offset = [f64::from(self.ui_state.grid_size), 0.0, 0.0];
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let hidden = self.effective_hidden_ids(&sess);
                let base_sel = sess.selection();
                let primary_count = base_sel.len();
                let targets = crate::gui::prop_companions::expand_targets_with_companions(
                    &sess,
                    &hidden,
                    &base_sel,
                    self.ui_state.link_prop_companions,
                );
                let cmds: Vec<Command> = targets
                    .into_iter()
                    .map(|target| Command::Duplicate {
                        target,
                        offset,
                        new_name: None,
                    })
                    .collect();
                if !cmds.is_empty()
                    && let Ok(summary) = sess.apply(&cmds)
                {
                    if !summary.created_ids.is_empty() {
                        let keep = summary.created_ids.len().min(primary_count);
                        sess.set_selection(summary.created_ids.into_iter().take(keep));
                        self.ui_state.selected_face = None;
                        self.ui_state.selected_sub_block_id = None;
                        self.ui_state.clear_sub_selection();
                    }
                    self.bump_scene();
                }
            }
            UiAction::RotateSelection90 => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let hidden = self.effective_hidden_ids(&sess);
                let cmds = crate::gui::prop_companions::build_rotate_90_commands(
                    &sess,
                    &hidden,
                    self.ui_state.link_prop_companions,
                );
                if !cmds.is_empty() && sess.apply(&cmds).is_ok() {
                    self.ui_state.clear_sub_selection();
                    self.bump_scene();
                }
            }
            UiAction::SnapToGround => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let hidden = self.effective_hidden_ids(&sess);
                let cmds = build_snap_to_ground_commands(
                    &sess,
                    &hidden,
                    self.ui_state.link_prop_companions,
                );
                if !cmds.is_empty() && sess.apply(&cmds).is_ok() {
                    self.ui_state.clear_sub_selection();
                    self.bump_scene();
                }
            }
            UiAction::FlipSelection(axis) => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let pivot = selection_bounds(&sess)
                    .map(|b| omni_session::PositionSpec::Absolute(b.center().to_array()));
                let cmds: Vec<Command> = sess
                    .selection()
                    .into_iter()
                    .map(|target| Command::Flip {
                        target,
                        axis,
                        pivot: pivot.clone(),
                    })
                    .collect();
                if !cmds.is_empty() && sess.apply(&cmds).is_ok() {
                    self.ui_state.clear_sub_selection();
                    self.bump_scene();
                }
            }
            UiAction::FitTextureSelection => {
                let face = self.ui_state.selected_face.map(FaceSelector::Index);
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let sel = sess.selection();
                let cmds: Vec<Command> = if sel.len() == 1
                    && let Some((edit_bid, _)) =
                        crate::gui::tools_drag_subobj::selected_editable_block(
                            &sess,
                            &self.ui_state,
                        ) {
                    vec![Command::FitTexture {
                        target: edit_bid,
                        face,
                        tex_size: Some([256, 256]),
                    }]
                } else {
                    sel.into_iter()
                        .filter(|id| {
                            sess.map().blocks.iter().any(|b| &b.id == id)
                                || sess
                                    .map()
                                    .entities
                                    .iter()
                                    .any(|e| &e.id == id && e.is_brush_entity())
                        })
                        .map(|target| Command::FitTexture {
                            target,
                            face: face.clone(),
                            tex_size: Some([256, 256]),
                        })
                        .collect()
                };
                if !cmds.is_empty() && sess.apply(&cmds).is_ok() {
                    self.bump_scene();
                }
            }
            UiAction::DeleteSelection => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let hidden = self.effective_hidden_ids(&sess);
                let targets = crate::gui::prop_companions::expand_targets_with_companions(
                    &sess,
                    &hidden,
                    &sess.selection(),
                    self.ui_state.link_prop_companions,
                );
                let cmds: Vec<Command> = targets
                    .into_iter()
                    .map(|target| Command::Delete { target })
                    .collect();
                if !cmds.is_empty() && sess.apply(&cmds).is_ok() {
                    self.ui_state.selected_face = None;
                    self.ui_state.selected_sub_block_id = None;
                    self.ui_state.clear_sub_selection();
                    self.bump_scene();
                }
            }
            UiAction::HideSelected => {
                let sess_arc = self.backend().session();
                sess_arc
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .hide_selection();
                self.bump_scene();
            }
            UiAction::IsolateSelected => {
                let sess_arc = self.backend().session();
                sess_arc
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .isolate_selection();
                self.bump_scene();
            }
            UiAction::UnhideAll => {
                let sess_arc = self.backend().session();
                sess_arc
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .unhide_all();
                self.bump_scene();
            }
            UiAction::FrameSelection => {
                let bounds = {
                    let sess_arc = self.backend().session();
                    let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    selection_bounds(&sess).unwrap_or_else(|| compute_map_bounds(sess.map()))
                };
                self.cameras.frame_all(&bounds);
                self.bump_camera();
            }
            UiAction::ApplyAtmosphere(preset) => self.exec_apply_atmosphere(preset),
            UiAction::SetSkybox(skyname) => self.exec_set_skybox(skyname),
            UiAction::GenerateAlpineTerrain => self.exec_generate_alpine_terrain(),
            UiAction::ComputeMinimapOverview => self.exec_compute_minimap_overview(),
            UiAction::RunIoAudit => self.exec_run_io_audit(),
            UiAction::VbspSealCheck => {
                self.open_log_shelf();
                self.spawn_play_worker(PlayRequest {
                    vbsp_only: true,
                    launch: false,
                    auto_pak: false,
                    ..PlayRequest::default()
                });
            }
            UiAction::Play | UiAction::CompileOnly if self.stop_compile_without_tools() => {}
            UiAction::Play => {
                let req = self
                    .ui_state
                    .build_play_request(self.ui_state.compile_launch_after);
                self.spawn_play_worker(req);
            }
            UiAction::CompileOnly => {
                let req = self.ui_state.build_play_request(false);
                self.spawn_play_worker(req);
            }
            UiAction::CancelCompile => {
                self.cancel_play_worker();
            }
            UiAction::ToggleCompilePopover => {
                self.ui_state.show_compile_popover = !self.ui_state.show_compile_popover;
                if self.ui_state.show_compile_popover {
                    self.ui_state.show_guardian_popover = false;
                    self.ui_state.show_agent_popover = false;
                }
            }
            UiAction::AgentTogglePause => {
                self.backend().set_paused(self.ui_state.agent_paused);
            }
            UiAction::AgentUndoLast => {
                if let Err(err) = self.backend().undo_last_agent_step() {
                    self.ui_state.compile_log.push(format!("Agent undo: {err}"));
                } else {
                    self.sync_viewport_rebase_delta_from_session();
                    self.bump_scene();
                }
            }
            UiAction::SetTargetPlayers(players) => {
                let sess_arc = self.backend().session();
                sess_arc
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .set_target_players(players);
                self.bump_scene();
            }
            UiAction::SetStructuralGrid(grid_hu) => self.exec_set_structural_grid(grid_hu),
            UiAction::OpenTieToEntity => self.exec_open_tie_to_entity(),
            UiAction::TieToEntity(classname) => self.exec_tie_to_entity(classname),
            UiAction::MoveToWorld => self.exec_move_to_world(),
            UiAction::HollowSelection(thickness) => self.exec_hollow_selection(thickness),
            UiAction::StampOpeningSelection { delete_cutter } => {
                self.exec_stamp_opening_selection(delete_cutter);
            }
            UiAction::ConvexMergeSelection => self.exec_convex_merge_selection(),
            UiAction::SnapSelectionVertices(grid_hu) => self.exec_snap_selection_vertices(grid_hu),
            UiAction::WeldSelectionVertices(tol_hu) => self.exec_weld_selection_vertices(tol_hu),
            UiAction::AlignSelection(axis, mode) => self.exec_align_selection(axis, mode),
            UiAction::DistributeSelection(axis, equal_gaps) => {
                self.exec_distribute_selection(axis, equal_gaps);
            }
            UiAction::CenterSelectionOrigins => self.exec_center_selection_origins(),
            UiAction::OpenArchShapesPopover => self.exec_open_arch_shapes_popover(),
            UiAction::InsertArchShape {
                shape,
                yaw_deg,
                tie_to_detail,
            } => {
                self.exec_insert_arch_shape(shape, yaw_deg, tie_to_detail);
            }
            UiAction::InsertBuildRecipe {
                recipe,
                yaw_deg,
                width_hu,
                length_hu,
                height_hu,
            } => {
                self.exec_insert_build_recipe(recipe, yaw_deg, width_hu, length_hu, height_hu);
            }
            UiAction::GuardianAutoFix => self.exec_guardian_auto_fix(None),
            UiAction::GuardianFix(code) => self.exec_guardian_auto_fix(Some(&[code])),
            UiAction::InsertPreset(preset) => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let mut cmds = preset.commands(sess.map(), &self.ui_state.active_material);
                shift_commands(&mut cmds, self.insert_spot(&sess));
                match sess.apply(&cmds) {
                    Ok(summary) => {
                        if !summary.created_ids.is_empty() {
                            sess.set_selection(summary.created_ids);
                        }
                        self.bump_scene();
                    }
                    Err(err) => self.ui_state.compile_log.push(format!("Preset: {err}")),
                }
            }
            UiAction::SelectIds(ids) => {
                let sess_arc = self.backend().session();
                sess_arc
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .set_selection(ids);
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            UiAction::ApplyCommands(cmds) => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                match sess.apply(&cmds) {
                    Ok(_) => self.bump_scene(),
                    Err(err) => self.ui_state.compile_log.push(err.to_string()),
                }
            }
            UiAction::ConfirmDiscard => {
                if let Some(pending) = self.ui_state.pending_discard.take() {
                    self.perform_discardable_action(pending);
                }
            }
            UiAction::SaveAndProceedDiscard => {
                self.save_current_or_prompt();
                if !self.has_unsaved_user_edits()
                    && let Some(pending) = self.ui_state.pending_discard.take()
                {
                    self.perform_discardable_action(pending);
                }
            }
            UiAction::ToggleFaceEditSheet
            | UiAction::ApplyFaceEdit(_)
            | UiAction::RunSurfaceOp(_)
            | UiAction::PickFacePipette
            | UiAction::ToggleMapProperties
            | UiAction::ToggleEntityReport
            | UiAction::OpenEntityReport
            | UiAction::StartTargetnamePipette { .. }
            | UiAction::PromptDynamicLightConvert(_)
            | UiAction::ConfirmDynamicLightConvert { .. }
            | UiAction::Settings(_)
            | UiAction::Action42b(_)
            | UiAction::Action43a(_)
            | UiAction::Action43b(_)
            | UiAction::Action51a(_)
            | UiAction::Action52(_)
            | UiAction::Action53(_)
            | UiAction::Action61a(_)
            | UiAction::Action61b(_)
            | UiAction::Action62(_)
            | UiAction::Action63a(_)
            | UiAction::Action63b(_)
            | UiAction::Action71a(_)
            | UiAction::Action72(_)
            | UiAction::Action73(_)
            | UiAction::Action81(_)
            | UiAction::ActionOpt(_) => {}
        }
    }
}
