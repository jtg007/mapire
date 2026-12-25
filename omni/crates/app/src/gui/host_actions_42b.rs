//! Paket 4.2b action handlers, 3D I/O pipette picking, `GestureGate`-protected Cordon handle
//! dragging, `.prt`/Cordon `OverlayState` sync, and extracted `RunIoAudit` helper on [`StudioHost`].

use omni_session::{Command, EmpiresSimScenario, Session, VisgroupOpKind};
use omni_view::{OverlayState, PickHit, ScenePicker, ViewKind};

use crate::gui::chrome::UiAction;
use crate::gui::cordon_overlay_2d::{
    begin_cordon_drag, effective_cordon_bounds, pick_cordon_handle, update_cordon_drag,
};
use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::studio_42b_state::{IoEditorTab, IoPipetteMode, UiAction42b};
use crate::gui::viewport_input::ViewportInputFrame;
use crate::gui::workspace_host::StudioHost;

const MAX_PORTAL_WIREFRAME_EDGES: usize = 8_000;

impl StudioHost {
    /// Dispatches `UiAction::Action42b(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_42b(&mut self, action: &UiAction) -> bool {
        let UiAction::Action42b(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction42b::OpenIoEditor => self.open_io_editor(IoEditorTab::Connections),
            UiAction42b::OpenIoSimulator => self.open_io_editor(IoEditorTab::Simulator),
            UiAction42b::ToggleIoEditor => {
                if self.ui_state.studio_42b.io_editor_open {
                    self.ui_state.studio_42b.io_editor_open = false;
                    self.ui_state.studio_42b.io_pipette = None;
                } else {
                    self.open_io_editor(IoEditorTab::Connections);
                }
            }
            UiAction42b::CloseIoEditor => {
                self.ui_state.studio_42b.io_editor_open = false;
                self.ui_state.studio_42b.io_pipette = None;
            }
            UiAction42b::StartIoPipette(mode) => {
                if self.ui_state.studio_42b.io_pipette == Some(mode) {
                    self.ui_state.studio_42b.io_pipette = None;
                } else {
                    self.ui_state.inspector_42a.targetname_pipette = None;
                    self.ui_state.studio_42b.io_pipette = Some(mode);
                }
            }
            UiAction42b::CancelIoPipette => self.ui_state.studio_42b.io_pipette = None,
            UiAction42b::CommitIoConnections {
                target,
                connections,
            } => self.exec_set_connections(target, connections),
            UiAction42b::DeleteIoConnection { target, index } => {
                self.exec_delete_connection(target, index);
            }
            UiAction42b::RunIoSimulation => self.exec_run_io_simulation(),
            UiAction42b::ToggleAutoVisgroup(kind) => {
                let set = &mut self.ui_state.studio_42b.hidden_auto_visgroups;
                if !set.remove(&kind) {
                    set.insert(kind);
                }
                self.refresh_visgroup_cache_now();
                self.bump_scene();
            }
            UiAction42b::ToggleUserVisgroup(id) => {
                let set = &mut self.ui_state.studio_42b.hidden_user_visgroups;
                if !set.remove(&id) {
                    set.insert(id);
                }
                self.refresh_visgroup_cache_now();
                self.bump_scene();
            }
            UiAction42b::CreateVisgroup { name } => {
                self.exec_visgroup_op(VisgroupOpKind::Create { name, color: None });
            }
            UiAction42b::RenameVisgroup { id, name } => {
                self.exec_visgroup_op(VisgroupOpKind::Rename { id, name });
            }
            UiAction42b::DeleteVisgroup(id) => {
                self.ui_state.studio_42b.hidden_user_visgroups.remove(&id);
                self.exec_visgroup_op(VisgroupOpKind::Delete { id });
                self.refresh_visgroup_cache_now();
            }
            UiAction42b::AssignSelectionToVisgroup(id) => {
                let targets = {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.selection()
                };
                if !targets.is_empty() {
                    self.exec_visgroup_op(VisgroupOpKind::Assign { id, targets });
                    self.refresh_visgroup_cache_now();
                }
            }
            UiAction42b::RemoveSelectionFromVisgroup(id) => {
                let targets = {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.selection()
                };
                if !targets.is_empty() {
                    self.exec_visgroup_op(VisgroupOpKind::Remove { id, targets });
                    self.refresh_visgroup_cache_now();
                }
            }
            UiAction42b::SetCordonActive(active) => {
                self.exec_apply_42b(
                    Command::SetCordon {
                        active,
                        min: None,
                        max: None,
                    },
                    "SetCordon",
                );
            }
            UiAction42b::ToggleCordonEditMode => {
                self.ui_state.studio_42b.cordon_edit_mode =
                    !self.ui_state.studio_42b.cordon_edit_mode;
                if !self.ui_state.studio_42b.cordon_edit_mode {
                    self.cancel_cordon_drag();
                }
                self.bump_scene();
            }
            UiAction42b::CommitCordonBounds { active, min, max } => {
                self.exec_apply_42b(
                    Command::SetCordon {
                        active,
                        min: Some(min),
                        max: Some(max),
                    },
                    "SetCordon",
                );
            }
            UiAction42b::ToggleShowPortals => {
                self.ui_state.studio_42b.show_portals = !self.ui_state.studio_42b.show_portals;
                self.bump_scene();
            }
            UiAction42b::LoadPortalsFile => self.exec_load_sibling_portals(),
            UiAction42b::LoadPortalsFromPath(path) => self.exec_load_portals_from_path(&path),
            UiAction42b::HotpatchEntities => {
                let mut req = self
                    .ui_state
                    .build_play_request(self.ui_state.compile_launch_after);
                req.hotpatch_entities = true;
                self.spawn_play_worker(req);
            }
        }
        true
    }

    /// Runs the I/O graph audit and logs findings into the Shelf Log (extracted from `host_actions.rs`).
    pub(crate) fn exec_run_io_audit(&mut self) {
        let audit = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.audit_io_logic()
        };
        let msg = if self.ui_state.lang == Lang::De {
            format!(
                "I/O-Prüfung: {} Kanten, {} defekte Ziele, {} verwaiste Trigger, {} 0s-Zyklen",
                audit.edge_count,
                audit.broken_targets.len(),
                audit.orphan_triggers.len(),
                audit.zero_delay_cycles.len()
            )
        } else {
            format!(
                "I/O Graph Audit: {} edges, {} broken targets, {} orphan triggers, {} zero-delay cycles",
                audit.edge_count,
                audit.broken_targets.len(),
                audit.orphan_triggers.len(),
                audit.zero_delay_cycles.len()
            )
        };
        self.ui_state.compile_log.push(msg);
        for broken in &audit.broken_targets {
            self.ui_state.compile_log.push(format!(
                "  [BROKEN] {}:{} -> {}:{}",
                broken.from_name, broken.output, broken.target, broken.input
            ));
        }
        for warn in &audit.warnings {
            self.ui_state.compile_log.push(format!("  [WARN] {warn}"));
        }
        self.open_log_shelf();
    }

    fn open_io_editor(&mut self, tab: IoEditorTab) {
        self.ui_state.face_edit.open = false;
        self.ui_state.inspector_42a.map_properties_open = false;
        self.ui_state.inspector_42a.entity_report_open = false;
        self.ui_state.inspector_42a.dynamic_light_prompt = None;
        self.ui_state.show_search = false;
        self.ui_state.search_focus_pending = false;
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
        self.ui_state.show_guardian_popover = false;
        self.ui_state.studio_42b.io_editor_open = true;
        self.ui_state.studio_42b.io_editor_tab = tab;
        self.ui_state.studio_42b.io_draft_rev = u64::MAX;
    }

    fn exec_set_connections(
        &mut self,
        target: String,
        connections: Vec<omni_session::IoConnection>,
    ) {
        self.exec_apply_42b(
            Command::SetConnections {
                target,
                connections,
            },
            "SetConnections",
        );
        self.ui_state.studio_42b.io_draft_rev = u64::MAX;
    }

    fn exec_delete_connection(&mut self, target: String, index: usize) {
        let next = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ent) = sess.map().entities.iter().find(|e| e.id == target) else {
                return;
            };
            let mut conns = ent.connections.clone();
            if index >= conns.len() {
                return;
            }
            conns.remove(index);
            conns
        };
        self.exec_set_connections(target, next);
    }

    fn exec_visgroup_op(&mut self, op: VisgroupOpKind) {
        self.exec_apply_42b(Command::VisgroupOp { op }, "VisgroupOp");
    }

    fn exec_apply_42b(&mut self, cmd: Command, tag: &str) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.apply(&[cmd]) {
            Ok(_) => self.bump_scene(),
            Err(err) => self.ui_state.compile_log.push(format!("{tag}: {err}")),
        }
    }

    fn exec_run_io_simulation(&mut self) {
        let sim = &self.ui_state.studio_42b.sim;
        let mut scenario = EmpiresSimScenario::from_preset(sim.population_preset);
        scenario.nf_resources = sim.nf_resources;
        scenario.be_resources = sim.be_resources;
        scenario.nf_tickets = sim.nf_tickets;
        scenario.be_tickets = sim.be_tickets;
        let target = (!sim.trigger_target.trim().is_empty()).then(|| sim.trigger_target.trim());
        let output = (!sim.trigger_output.trim().is_empty()).then(|| sim.trigger_output.trim());
        let max_t = sim.max_time_s.max(0.5);
        let result = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.simulate_io_with_scenario(target, output, scenario, max_t)
        };
        self.ui_state.studio_42b.sim.last_result = Some(result);
    }

    fn exec_load_sibling_portals(&mut self) {
        let candidate = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.compile_delta_record()
                .and_then(|r| {
                    r.prt_path
                        .clone()
                        .or_else(|| Some(r.bsp_path.with_extension("prt")))
                })
                .filter(|p| p.is_file())
                .or_else(|| {
                    sess.source_vmf()
                        .map(|p| p.with_extension("prt"))
                        .filter(|p| p.is_file())
                })
        };
        if let Some(path) = candidate {
            self.exec_load_portals_from_path(&path);
        } else {
            let msg = if self.ui_state.lang == Lang::De {
                "Keine .prt-Datei gefunden (zuerst VBSP/Voll-Compile ausfuehren)."
            } else {
                "No .prt file found (run VBSP or a full compile first)."
            };
            self.ui_state.compile_log.push(msg.to_owned());
        }
    }

    fn exec_load_portals_from_path(&mut self, path: &std::path::Path) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.load_portals_from_file(path) {
            Ok(count) => {
                self.ui_state.studio_42b.show_portals = true;
                self.ui_state.studio_42b.portal_edge_cache.clear();
                self.ui_state.studio_42b.portal_cache_gen = None;
                self.ui_state
                    .compile_log
                    .push(format!("Loaded .prt: {count} portals"));
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!(".prt: {err}")),
        }
    }

    /// Intercepts viewport primary click when the 3D I/O Editor pipette is active.
    pub fn try_pick_io_pipette(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some(mode) = self.ui_state.studio_42b.io_pipette else {
            return false;
        };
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
            return true;
        };
        let PickHit::Entity { entity_id, .. } = hit.hit else {
            return true;
        };
        let picked = sess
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
            .unwrap_or(entity_id);
        match mode {
            IoPipetteMode::EditingRow(idx) => {
                if let Some(row) = self.ui_state.studio_42b.io_drafts.get_mut(idx) {
                    row.target = picked.clone();
                }
            }
            IoPipetteMode::NewRow => self.ui_state.studio_42b.new_io_row.target = picked.clone(),
        }
        self.ui_state.studio_42b.io_pipette = None;
        self.ui_state
            .compile_log
            .push(format!("I/O Pipette: `{picked}`"));
        true
    }

    pub(crate) fn try_cordon_drag_start(
        &mut self,
        sess: &Session,
        frame: &ViewportInputFrame,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if !self.ui_state.studio_42b.cordon_edit_mode {
            return false;
        }
        let Some((_, pane_rect, _)) = frame.panes.iter().find(|(v, _, _)| *v == view) else {
            return false;
        };
        let bounds = effective_cordon_bounds(sess, self.ui_state.studio_42b.cordon_drag.as_ref());
        let cam = *self.cameras.get(view);
        let Some(handle) = pick_cordon_handle(&cam, *pane_rect, aspect, norm, bounds) else {
            return false;
        };
        let Some(drag) = begin_cordon_drag(handle, &cam, norm, aspect, bounds) else {
            return false;
        };
        self.backend().gesture_gate().begin_gesture();
        self.ui_state.studio_42b.cordon_drag = Some(drag);
        self.bump_scene();
        true
    }

    pub(crate) fn try_cordon_drag_move(
        &mut self,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let Some(drag) = self.ui_state.studio_42b.cordon_drag.as_mut() else {
            return false;
        };
        let cam = *self.cameras.get(view);
        if update_cordon_drag(
            drag,
            &cam,
            norm,
            aspect,
            f64::from(self.ui_state.grid_size),
            ctrl,
        ) {
            self.bump_scene();
        }
        true
    }

    pub(crate) fn try_cordon_drag_end(&mut self, sess: &mut Session) -> bool {
        let Some(drag) = self.ui_state.studio_42b.cordon_drag.take() else {
            return false;
        };
        self.backend().gesture_gate().end_gesture();
        let active = sess.is_cordon_active();
        if drag.preview_bounds != drag.start_bounds {
            let cmd = Command::SetCordon {
                active,
                min: Some(drag.preview_bounds.0),
                max: Some(drag.preview_bounds.1),
            };
            if let Err(err) = sess.apply(&[cmd]) {
                self.ui_state.compile_log.push(format!("SetCordon: {err}"));
            }
        }
        self.bump_scene();
        true
    }

    pub(crate) fn cancel_cordon_drag(&mut self) {
        if self.ui_state.studio_42b.cordon_drag.take().is_some() {
            self.backend().gesture_gate().end_gesture();
            self.bump_scene();
        }
    }

    /// Computes union of `session.hidden_ids()` and cached Auto-/User-Visgroup hidden IDs.
    pub(crate) fn effective_hidden_ids(
        &self,
        sess: &Session,
    ) -> std::collections::BTreeSet<String> {
        crate::gui::studio_42b_state::effective_hidden_ids(sess, &self.ui_state.studio_42b)
    }

    fn refresh_visgroup_cache_now(&mut self) {
        self.ui_state.studio_42b.bump_visgroup_gen();
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        self.ui_state
            .studio_42b
            .refresh_visgroup_hidden_ids(sess.map(), sess.revision());
    }

    /// Builds the live [`OverlayState`] (including Cordon wireframe bounds and `.prt` portal edges)
    /// used identically by the GPU renderer and acceptance tests.
    pub fn build_overlay_state(&mut self, sess: &Session) -> OverlayState {
        let active_cam = *self.cameras.get(self.active_view_kind());
        let mut overlays = self.tools.overlay_state(sess, &self.ui_state, &active_cam);
        self.sync_42b_overlays(sess, &mut overlays);
        self.sync_43a_overlays(sess, &mut overlays);
        self.sync_43b_overlays(sess, &mut overlays);
        self.sync_51a_overlays(sess, &mut overlays);
        self.sync_53_overlays(sess, &mut overlays);
        self.sync_61a_overlays(sess, &mut overlays);
        self.sync_61b_overlays(sess, &mut overlays);
        self.sync_62_overlays(sess, &mut overlays);
        self.sync_81_overlays(sess, &mut overlays);
        self.sync_plant_overlay(sess.map(), &mut overlays);
        self.sync_72_overlays(sess, &mut overlays);
        overlays
    }

    /// Populates `OverlayState` with live Cordon wireframe bounds and cached `.prt` portal edges.
    pub(crate) fn sync_42b_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let active = sess.is_cordon_active();
        overlays.cordon_active = active;
        if self.ui_state.studio_42b.cordon_edit_mode || active {
            overlays.cordon_box = Some(effective_cordon_bounds(
                sess,
                self.ui_state.studio_42b.cordon_drag.as_ref(),
            ));
        } else {
            overlays.cordon_box = None;
        }
        if self.ui_state.studio_42b.show_portals
            && let Some(prt) = sess.last_portals()
        {
            let portal_gen = sess.portal_gen();
            if self.ui_state.studio_42b.portal_cache_gen != Some(portal_gen) {
                self.ui_state.studio_42b.portal_edge_cache =
                    prt.wireframe_edges(MAX_PORTAL_WIREFRAME_EDGES);
                self.ui_state.studio_42b.portal_cache_gen = Some(portal_gen);
            }
            overlays.portal_edges = self.ui_state.studio_42b.portal_edge_cache.clone();
        } else {
            overlays.portal_edges.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::LocalSessionBackend;
    use omni_session::{Command, IoConnection, PortalFile, PortalPolygon, PositionSpec, Session};
    use omni_view::ScenePicker;

    use crate::gui::chrome::UiAction;
    use crate::gui::i18n::Lang;
    use crate::gui::studio_42b_state::UiAction42b;
    use crate::gui::tools_helpers::all_visible_ids;
    use crate::gui::visgroup_classify::AutoVisgroupKind;
    use crate::gui::workspace_host::StudioHost;

    #[test]
    fn visgroup_hidden_entity_is_excluded_from_picking_select_all_and_portal_cache_uses_gen() {
        let mut sess = Session::new_in_memory();
        let sum = sess
            .apply(&[Command::Object {
                name: Some("lamp".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![IoConnection {
                    output: "OnUser1".to_owned(),
                    target: "!self".to_owned(),
                    input: "TurnOff".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            }])
            .unwrap();
        let light_id = sum.created_ids[0].clone();

        let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
        host.execute_ui_action(UiAction::Action42b(UiAction42b::ToggleAutoVisgroup(
            AutoVisgroupKind::Lights,
        )));

        let arc = host.backend().session();
        let mut sess = arc.lock().unwrap();
        let hidden = host.effective_hidden_ids(&sess);
        assert!(hidden.contains(&light_id));
        assert!(!all_visible_ids(&sess, &hidden, false).contains(&light_id));
        let picker =
            ScenePicker::build_with_options(sess.map(), &hidden, &Default::default(), false);
        let ray = omni_view::Ray {
            origin: glam::DVec3::new(0.0, -256.0, 64.0),
            dir: glam::DVec3::Y,
        };
        assert!(picker.pick(ray).is_none());

        // Same `(num_leafs=2, num_portals=1)` with different vertices must invalidate via `portal_gen`
        host.ui_state.studio_42b.show_portals = true;
        let p1 = PortalFile {
            format: "PRT1".to_owned(),
            num_leafs: 2,
            num_portals: 1,
            portals: vec![PortalPolygon {
                leaf_a: 0,
                leaf_b: 1,
                vertices: vec![[0.0, 0.0, 0.0], [64.0, 0.0, 0.0], [64.0, 64.0, 0.0]],
            }],
        };
        let p2 = PortalFile {
            format: "PRT1".to_owned(),
            num_leafs: 2,
            num_portals: 1,
            portals: vec![PortalPolygon {
                leaf_a: 0,
                leaf_b: 1,
                vertices: vec![[512.0, 0.0, 0.0], [576.0, 0.0, 0.0], [576.0, 64.0, 0.0]],
            }],
        };
        sess.set_last_portals(Some(p1));
        let ov1 = host.build_overlay_state(&sess);
        assert_eq!(ov1.portal_edges[0].0[0], 0.0);

        sess.set_last_portals(Some(p2));
        let ov2 = host.build_overlay_state(&sess);
        assert_eq!(ov2.portal_edges[0].0[0], 512.0);
    }
}
