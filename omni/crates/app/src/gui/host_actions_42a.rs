//! Paket 4.2a `UiAction` handlers & 3D Targetname Pipette viewport picking on [`StudioHost`].

use omni_session::{Command, Session};
use omni_view::{PickHit, ScenePicker, ViewKind};

use crate::gui::chrome::UiAction;
use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::inspector_42a_state::{DynamicLightPromptState, TargetnamePipette};
use crate::gui::inspector_smartedit::commit_props_command;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Dispatches Paket 4.2a actions without bloating `host_actions.rs`. Returns `true` if handled.
    pub(crate) fn try_execute_ui_action_42a(&mut self, action: &UiAction) -> bool {
        match action {
            UiAction::ToggleMapProperties => {
                let open = !self.ui_state.inspector_42a.map_properties_open;
                if open {
                    self.dismiss_conflicting_inline_sheets();
                    self.ui_state.inspector_42a.open_map_properties();
                } else {
                    self.ui_state.inspector_42a.map_properties_open = false;
                }
                true
            }
            UiAction::ToggleEntityReport => {
                let open = !self.ui_state.inspector_42a.entity_report_open;
                if open {
                    self.dismiss_conflicting_inline_sheets();
                    self.ui_state.inspector_42a.open_entity_report();
                } else {
                    self.ui_state.inspector_42a.entity_report_open = false;
                }
                true
            }
            UiAction::OpenEntityReport => {
                self.dismiss_conflicting_inline_sheets();
                self.ui_state.inspector_42a.open_entity_report();
                true
            }
            UiAction::StartTargetnamePipette { targets, key } => {
                let de = self.ui_state.lang == Lang::De;
                if self.ui_state.inspector_42a.pipette_matches(targets, key) {
                    self.ui_state.inspector_42a.targetname_pipette = None;
                    let msg = if de {
                        "Targetname-Pipette abgebrochen"
                    } else {
                        "Targetname pipette cancelled"
                    };
                    self.ui_state.compile_log.push(msg.to_owned());
                } else {
                    self.ui_state.inspector_42a.targetname_pipette = Some(TargetnamePipette {
                        targets: targets.clone(),
                        key: key.clone(),
                    });
                    let msg = if de {
                        format!("Pipette aktiv für `{key}`: Entity in 3D anklicken")
                    } else {
                        format!("Pipette active for `{key}`: click an entity in 3D")
                    };
                    self.ui_state.compile_log.push(msg);
                }
                true
            }
            UiAction::PromptDynamicLightConvert(targets) => {
                self.ui_state.show_guardian_popover = false;
                self.ui_state.inspector_42a.map_properties_open = false;
                self.ui_state.inspector_42a.dynamic_light_prompt =
                    Some(DynamicLightPromptState::new(targets.clone()));
                true
            }
            UiAction::ConfirmDynamicLightConvert {
                targets,
                with_glow_sprite,
            } => {
                self.exec_convert_dynamic_lights(targets.clone(), *with_glow_sprite);
                true
            }
            _ => false,
        }
    }

    fn dismiss_conflicting_inline_sheets(&mut self) {
        self.ui_state.face_edit.open = false;
        self.ui_state.studio_42b.io_editor_open = false;
        self.ui_state.studio_42b.io_pipette = None;
        self.ui_state.show_search = false;
        self.ui_state.search_focus_pending = false;
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
        self.ui_state.show_guardian_popover = false;
    }

    fn exec_convert_dynamic_lights(&mut self, targets: Vec<String>, with_glow_sprite: bool) {
        let de = self.ui_state.lang == Lang::De;
        let cmd = Command::ConvertDynamicLights {
            targets,
            with_glow_sprite,
        };
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                self.ui_state.inspector_42a.dynamic_light_prompt = None;
                self.ui_state.inspector_last_revision = 0;
                self.ui_state.inspector_42a.batch_sync_key = None;
                let msg = if de {
                    format!(
                        "light_dynamic konvertiert: {} modifiziert, {} neu (1 Undo-Schritt)",
                        summary.modified_ids.len(),
                        summary.created_ids.len()
                    )
                } else {
                    format!(
                        "Converted light_dynamic: {} modified, {} created (1 undo step)",
                        summary.modified_ids.len(),
                        summary.created_ids.len()
                    )
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                self.ui_state
                    .compile_log
                    .push(format!("ConvertDynamicLights: {err}"));
            }
        }
    }

    /// Intercepts a viewport primary click when the 3D Targetname Pipette is active, assigns the
    /// picked entity's `targetname` (or `name` / `id`), and clears the pipette in 1 undo step.
    pub(crate) fn try_pick_targetname_pipette(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some(pipette) = self.ui_state.inspector_42a.targetname_pipette.clone() else {
            return false;
        };
        let de = self.ui_state.lang == Lang::De;
        let cam = *self.cameras.get(view);
        let ray = cam.screen_ray(norm[0], norm[1], aspect);
        let model_bounds = collect_entity_model_bounds(sess.map());
        let hidden = self.effective_hidden_ids(sess);
        let picker = ScenePicker::build_with_options(
            sess.map(),
            &hidden,
            &model_bounds,
            self.ui_state.show_tool_brushes,
        );
        let Some(hit) =
            picker.pick_detailed_with_cutaway(ray, self.ui_state.studio_43a.z_cutaway_max)
        else {
            let msg = if de {
                "Pipette: Keine Entity unter dem Cursor (Esc abbricht)"
            } else {
                "Pipette: No entity under cursor (Esc cancels)"
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return true;
        };
        let PickHit::Entity { entity_id, .. } = hit.hit else {
            let msg = if de {
                "Pipette: Block getroffen - bitte eine Entity anklicken"
            } else {
                "Pipette: Hit a block - click an entity instead"
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return true;
        };
        let picked_name = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == entity_id)
            .and_then(|e| {
                e.properties
                    .get("targetname")
                    .filter(|s| !s.trim().is_empty())
                    .cloned()
                    .or_else(|| e.name.clone().filter(|s| !s.trim().is_empty()))
            })
            .unwrap_or_else(|| entity_id.clone());

        let cmd = commit_props_command(&pipette.targets, &pipette.key, picked_name.clone());
        match sess.apply(&[cmd]) {
            Ok(_) => {
                self.ui_state.inspector_42a.targetname_pipette = None;
                self.ui_state.inspector_last_revision = 0;
                self.ui_state.inspector_42a.batch_sync_key = None;
                self.ui_state.inspector_42a.world_draft_rev = u64::MAX;
                let msg = format!("Pipette: `{}` = `{picked_name}`", pipette.key);
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                self.ui_state.compile_log.push(format!("Pipette: {err}"));
            }
        }
        true
    }
}
