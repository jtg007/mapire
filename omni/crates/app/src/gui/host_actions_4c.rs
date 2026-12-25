//! Paket 4.1c `UiAction` handlers & `Alt+RMB` seamless corner UV wrapping on [`StudioHost`].

use omni_session::{
    Command, FaceRef, FaceSelector, MAX_SOURCE_LUXELS_PER_FACE, SurfaceOpKind,
    face_luxel_dimensions,
};
use omni_view::{PickHit, ScenePicker, ViewKind};

use crate::gui::chrome::UiAction;
use crate::gui::face_edit_state::primary_face_info;
use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::state::EditMode;
use crate::gui::tools_drag_subobj::selected_editable_block;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Dispatches Paket 4.1c actions without bloating `host_actions.rs`. Returns `true` if handled.
    pub(crate) fn try_execute_ui_action_4c(&mut self, action: &UiAction) -> bool {
        match action {
            UiAction::ToggleFaceEditSheet => {
                self.ui_state.face_edit.open = !self.ui_state.face_edit.open;
                if self.ui_state.face_edit.open {
                    self.ui_state.show_tie_entity_popover = false;
                    self.ui_state.show_brush_ops_popover = false;
                    self.ui_state.show_arch_shapes_popover = false;
                    self.ui_state.studio_42b.io_editor_open = false;
                    self.ui_state.studio_42b.io_pipette = None;
                    self.ui_state.show_search = false;
                    self.ui_state.search_focus_pending = false;
                    self.ui_state.face_edit.synced_key = None;
                }
                true
            }
            UiAction::PickFacePipette => {
                let sess_arc = self.backend().session();
                let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                let de = self.ui_state.lang == Lang::De;
                if let Some((bid, fidx, _, _)) = primary_face_info(
                    &sess,
                    self.ui_state.selected_face,
                    self.ui_state.selected_sub_block_id.as_deref(),
                ) {
                    self.ui_state.face_edit.pipette_source = Some(FaceRef {
                        target: bid.clone(),
                        face: Some(FaceSelector::Index(fidx)),
                    });
                    let msg = if de {
                        format!("Pipette aufgenommen: {bid} [F{fidx}]")
                    } else {
                        format!("Pipette picked: {bid} [F{fidx}]")
                    };
                    self.ui_state.compile_log.push(msg);
                } else {
                    let msg = if de {
                        "Pipette: Keine Fläche ausgewählt"
                    } else {
                        "Pipette: No face selected"
                    };
                    self.ui_state.compile_log.push(msg.to_owned());
                }
                true
            }
            UiAction::ApplyFaceEdit(cmd) => {
                let sess_arc = self.backend().session();
                let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                match sess.apply(std::slice::from_ref(cmd)) {
                    Ok(_) => {
                        self.ui_state.face_edit.synced_key = None;
                        self.bump_scene();
                    }
                    Err(err) => self.ui_state.compile_log.push(format!("FaceEdit: {err}")),
                }
                true
            }
            UiAction::RunSurfaceOp(op) => {
                self.exec_surface_op_4c(op.clone());
                true
            }
            _ => false,
        }
    }

    fn exec_surface_op_4c(&mut self, op: SurfaceOpKind) {
        let de = self.ui_state.lang == Lang::De;
        let cmd = Command::SurfaceOp { op: op.clone() };
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                let count = summary.modified_ids.len();
                let msg = match op {
                    SurfaceOpKind::AutoSmooth { max_angle_deg, .. } => {
                        if de {
                            format!(
                                "Auto-Smooth (<= {max_angle_deg:.0}°): {count} Block/Entity aktualisiert"
                            )
                        } else {
                            format!(
                                "Auto-Smooth (<= {max_angle_deg:.0}°): {count} block/entity updated"
                            )
                        }
                    }
                    SurfaceOpKind::OptimizeLightmaps64p => {
                        let max_lux = compute_max_map_luxels(&sess);
                        if de {
                            format!(
                                "64p Lightmap-Opt: {count} Blöcke/Entities angepasst (max {max_lux:.0} Luxel <= {MAX_SOURCE_LUXELS_PER_FACE:.0})"
                            )
                        } else {
                            format!(
                                "64p Lightmap Opt: {count} blocks/entities updated (max {max_lux:.0} luxels <= {MAX_SOURCE_LUXELS_PER_FACE:.0})"
                            )
                        }
                    }
                    SurfaceOpKind::OptimizeLightmapsPreset { preset } => {
                        let max_lux = compute_max_map_luxels(&sess);
                        if de {
                            format!(
                                "Lightmap-Preset `{}`: {count} Blöcke/Entities angepasst (max {max_lux:.0} Luxel)",
                                preset.as_str()
                            )
                        } else {
                            format!(
                                "Lightmap preset `{}`: {count} blocks/entities updated (max {max_lux:.0} luxels)",
                                preset.as_str()
                            )
                        }
                    }
                    SurfaceOpKind::NodrawHiddenFaces { .. } => {
                        if de {
                            format!("Verdeckte -> Nodraw: {count} Blöcke/Entities aktualisiert")
                        } else {
                            format!("Hidden -> Nodraw: {count} blocks/entities updated")
                        }
                    }
                    SurfaceOpKind::ReplaceMaterial { find, replace, .. } => {
                        if de {
                            format!("Material ersetzt ({find} -> {replace}): {count} aktualisiert")
                        } else {
                            format!("Material replaced ({find} -> {replace}): {count} updated")
                        }
                    }
                };
                self.ui_state.face_edit.synced_key = None;
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("SurfaceOp: {err}")),
        }
    }

    /// Handles `Alt+RMB` (or `Shift+Alt+RMB` planar) seamless UV wrapping from `pipette_source`
    /// (falling back to the currently selected block/child face) onto the picked face under `norm`.
    /// Updates `pipette_source` to the newly wrapped face for continuous chaining around corners.
    pub fn handle_alt_rmb_wrap(
        &mut self,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        planar: bool,
    ) -> bool {
        let cam = *self.cameras.get(view);
        let ray = cam.screen_ray(norm[0], norm[1], aspect);
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let model_bounds = collect_entity_model_bounds(sess.map());
        let hidden = self.effective_hidden_ids(&sess);
        let picker = ScenePicker::build_with_options(
            sess.map(),
            &hidden,
            &model_bounds,
            self.ui_state.show_tool_brushes,
        );
        let Some(detailed) =
            picker.pick_detailed_with_cutaway(ray, self.ui_state.studio_43a.z_cutaway_max)
        else {
            return false;
        };
        let (hit_block_id, hit_face_idx, hit_entity_id) = match detailed.hit {
            PickHit::BlockFace {
                block_id,
                face_index,
                ..
            } => (block_id, face_index, None),
            PickHit::Entity { entity_id, .. } => {
                let (Some(bid), Some(fidx)) = (detailed.brush_block_id, detailed.brush_face_index)
                else {
                    return false;
                };
                (bid, fidx, Some(entity_id))
            }
        };

        let source = if let Some(src) = self.ui_state.face_edit.pipette_source.clone() {
            src
        } else if let Some((edit_bid, _)) = selected_editable_block(&sess, &self.ui_state) {
            FaceRef {
                target: edit_bid,
                face: Some(FaceSelector::Index(
                    self.ui_state.selected_face.unwrap_or(0),
                )),
            }
        } else {
            return false;
        };

        let target = FaceRef {
            target: hit_block_id.clone(),
            face: Some(FaceSelector::Index(hit_face_idx)),
        };
        let cmd = Command::WrapFaceUv {
            source,
            target: target.clone(),
            planar,
        };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(_) => {
                self.ui_state.face_edit.pipette_source = Some(target);
                self.ui_state.edit_mode = EditMode::Face;
                if let Some(ent_id) = hit_entity_id {
                    sess.set_selection(vec![ent_id]);
                    self.ui_state.selected_sub_block_id = Some(hit_block_id.clone());
                } else {
                    sess.set_selection(vec![hit_block_id.clone()]);
                    self.ui_state.selected_sub_block_id = None;
                }
                self.ui_state.selected_face = Some(hit_face_idx);
                self.ui_state.clear_sub_selection();
                self.ui_state.face_edit.synced_key = None;
                let msg = if de {
                    format!("UV abgewickelt -> {hit_block_id} [F{hit_face_idx}]")
                } else {
                    format!("UV wrapped -> {hit_block_id} [F{hit_face_idx}]")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
                true
            }
            Err(err) => {
                self.ui_state.compile_log.push(format!("WrapFaceUv: {err}"));
                false
            }
        }
    }
}

fn compute_max_map_luxels(session: &omni_session::Session) -> f64 {
    let mut max_lux = 0.0_f64;
    let map = session.map();
    let all_blocks = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()));
    for blk in all_blocks {
        let Ok(rec) = blk.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            if let Some(face) = blk.faces.get(rf.face_index) {
                let (lu, lv) = face_luxel_dimensions(face, &rf.vertices);
                if lu.is_finite() && lv.is_finite() {
                    max_lux = max_lux.max(lu.max(lv));
                }
            }
        }
    }
    max_lux
}
