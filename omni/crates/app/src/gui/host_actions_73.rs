//! Paket 7.3 action handlers on [`StudioHost`]. Off-lock background workers live in
//! [`crate::gui::host_actions_73_workers`].

use std::path::PathBuf;

use glam::DVec3;
use omni_session::{
    BspRescueOptions, BspRescueOutcome, Command, RebaseMapCmd, Session, compute_rebase_delta,
    sanitize_map_name,
};

use crate::gui::chrome::UiAction;
use crate::gui::host_actions_73_workers::Picker73Kind;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::{compute_map_bounds, large_map_editor_start_pose};
use crate::gui::studio_73_state::{Rescue73Tab, Rescue73WorkerStatus, UiAction73};
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Dispatches `UiAction::Action73(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_73(&mut self, action: &UiAction) -> bool {
        let UiAction::Action73(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction73::ToggleRescue73Sheet => self.exec_toggle_rescue_73_sheet(),
            UiAction73::OpenRescue73Tab(tab) => self.exec_open_rescue_73_tab(tab),
            UiAction73::RescueMap => self.exec_browse_picker_73(Picker73Kind::BspFile),
            UiAction73::RescueOtherMap(path) => self.spawn_rescue_map_73(path, None),
            UiAction73::AnalyzeBspRescue => self.spawn_analyze_rescue_73(),
            UiAction73::ApplyBspRescue => self.exec_apply_bsp_rescue_73(),
            UiAction73::RepairOneKind(code) => {
                self.spawn_apply_bsp_rescue_73(BspRescueOptions::only(&code));
            }
            UiAction73::ApplySmartRebase => self.exec_apply_smart_rebase_73(),
            UiAction73::BrowseNavFile => self.exec_browse_picker_73(Picker73Kind::NavFile),
            UiAction73::VerifyNavMesh => {
                if let Some(path) = self.ui_state.studio_42b.rescue_73.nav_path.clone() {
                    self.spawn_verify_nav_73(path);
                } else {
                    self.finish_73_err("Nav", "select a .nav file first");
                }
            }
            UiAction73::BrowseDeployDir => self.exec_browse_picker_73(Picker73Kind::DeployDir),
            UiAction73::BrowseSmokeBsp => self.exec_browse_picker_73(Picker73Kind::SmokeBsp),
            UiAction73::DeployIsolatedServer => self.exec_deploy_default_73(),
            UiAction73::RunBotSmoke => self.spawn_bot_smoke_73(),
        }
        true
    }

    fn exec_toggle_rescue_73_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.rescue_73.open;
        self.ui_state.studio_42b.rescue_73.open = next;
        if next {
            self.close_other_sheets_for_73();
            self.maybe_discover_server_73();
        }
        self.bump_overlay();
    }

    fn exec_open_rescue_73_tab(&mut self, tab: Rescue73Tab) {
        self.ui_state.studio_42b.rescue_73.open = true;
        self.ui_state.studio_42b.rescue_73.tab = tab;
        self.close_other_sheets_for_73();
        self.maybe_discover_server_73();
        self.bump_overlay();
    }

    fn maybe_discover_server_73(&mut self) {
        if !self.ui_state.studio_42b.rescue_73.server_checked && self.discover_73.is_none() {
            self.spawn_discover_server_73();
        }
    }

    fn close_other_sheets_for_73(&mut self) {
        self.ui_state.terrain_sculpt.landscape.open = false;
        self.ui_state.terrain_sculpt.dressing.open = false;
        self.ui_state.studio_42b.empires_61b.open = false;
        self.ui_state.studio_42b.tactics_62.open = false;
        self.ui_state.studio_42b.release_63a.open = false;
        self.ui_state.studio_42b.world_63b.open = false;
        self.ui_state.studio_42b.assets_71a.open = false;
        self.ui_state.studio_42b.opt.close_overlay();
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
        self.ui_state.show_agent_popover = false;
        self.ui_state.show_guardian_popover = false;
        self.ui_state.show_compile_popover = false;
        self.ui_state.face_edit.open = false;
        self.ui_state.inspector_42a.map_properties_open = false;
        self.ui_state.inspector_42a.entity_report_open = false;
        self.ui_state.studio_42b.io_editor_open = false;
        self.ui_state.studio_43a.paste_special_open = false;
        self.ui_state.studio_43a.instance_prompt = None;
        self.ui_state.show_search = false;
        self.ui_state.search_focus_pending = false;
        self.ui_state.show_project_popover = false;
    }

    /// Runs 1-Click BSP-Rescue off-lock and commits precomputed spawn lifts in one Undo step.
    pub fn exec_apply_bsp_rescue_73(&mut self) {
        self.spawn_apply_bsp_rescue_73(BspRescueOptions::default());
    }

    /// Drains any pending `Session` rebase camera delta and translates all 4 viewport cameras.
    pub(crate) fn sync_viewport_rebase_delta_from_session(&mut self) {
        let maybe_delta = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.take_pending_viewport_rebase_delta()
        };
        if let Some(delta_hu) = maybe_delta {
            let shift = DVec3::from_array(delta_hu);
            self.cameras.perspective.position += shift;
            self.cameras.top.position += shift;
            self.cameras.front.position += shift;
            self.cameras.side.position += shift;
            self.bump_camera();
        }
    }

    /// Commits `Command::RebaseMap` in one Undo step and syncs all 4 viewport cameras via Session.
    pub fn exec_apply_smart_rebase_73(&mut self) {
        let mode = self.ui_state.studio_42b.rescue_73.rebase_target_mode();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            compute_rebase_delta(sess.map(), mode).and_then(|delta_hu| {
                let mag = delta_hu[0].abs() + delta_hu[1].abs() + delta_hu[2].abs();
                if mag < 1e-9 {
                    return Err("Rebase delta is zero (map already aligned)".to_owned());
                }
                let cmd = Command::RebaseMap(Box::new(RebaseMapCmd { delta_hu }));
                sess.apply(&[cmd])
                    .map(|_| delta_hu)
                    .map_err(|e| e.to_string())
            })
        };
        match res {
            Ok(delta_hu) => {
                self.sync_viewport_rebase_delta_from_session();
                self.finish_73_ok(
                    format!(
                        "Rebase ausgeführt: d=({:.0}, {:.0}, {:.0}) HU",
                        delta_hu[0], delta_hu[1], delta_hu[2]
                    ),
                    format!(
                        "Rebased map by d=({:.0}, {:.0}, {:.0}) HU",
                        delta_hu[0], delta_hu[1], delta_hu[2]
                    ),
                );
            }
            Err(e) => self.finish_73_err("SmartRebase", e),
        }
    }

    fn exec_deploy_default_73(&mut self) {
        let st = &self.ui_state.studio_42b.rescue_73;
        let bsp_opt = st.smoke_bsp_path.clone().or_else(|| st.bsp_path.clone());
        let Some(bsp_path) = bsp_opt else {
            return self.finish_73_err("Deploy", "select a .bsp file first");
        };
        let Some(target_root) = st.deploy_dir.clone() else {
            return self.finish_73_err("Deploy", "select an isolated target folder first");
        };
        let raw_name = bsp_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom_map");
        let map_name = sanitize_map_name(raw_name);
        self.spawn_deploy_server_73(bsp_path, target_root, map_name);
    }

    pub(crate) fn install_rescued_session_73(
        &mut self,
        new_sess: Session,
        bsp_path: PathBuf,
        outcome: BspRescueOutcome,
    ) {
        self.cancel_active_interaction();
        let bounds = compute_map_bounds(new_sess.map());
        let start_pose = large_map_editor_start_pose(new_sess.map(), &bounds);
        {
            let sess_arc = self.backend().session();
            let mut guard = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.flush_autosave();
            self.sync_doc_identity_from(&new_sess);
            *guard = new_sess;
        }
        self.apply_editor_map_framing(&bounds, start_pose);
        self.reset_session_ui_state();
        self.queue_project_synth_materials();
        let st = &mut self.ui_state.studio_42b.rescue_73;
        st.open = true;
        st.tab = Rescue73Tab::BspRescue;
        st.bsp_path = Some(bsp_path.clone());
        st.smoke_bsp_path = Some(bsp_path);
        st.rescue_report = Some(outcome.after.clone());
        st.rescue_phy_hulls = outcome.phy_hulls.clone();
        let left = outcome.after.findings.len();
        self.dialogs.remember_path(&outcome.project_dir);
        self.ui_state.studio_42b.rescue_73.last_rescue = Some(outcome);
        self.bump_scene();
        self.bump_camera();
        if left == 0 {
            self.finish_73_ok("Karte gerettet".to_owned(), "Map rescued".to_owned());
        } else {
            self.finish_73_ok(
                format!("Karte gerettet, {left} Dinge sind noch offen"),
                format!("Map rescued, {left} thing(s) left to do"),
            );
        }
    }

    pub(crate) fn finish_73_ok(&mut self, msg_de: String, msg_en: String) {
        self.ui_state.studio_42b.rescue_73.status = Rescue73WorkerStatus::Done {
            msg_de: msg_de.clone(),
            msg_en: msg_en.clone(),
        };
        let msg = if self.ui_state.lang == Lang::De {
            msg_de
        } else {
            msg_en
        };
        self.ui_state.compile_log.push(msg);
        self.bump_scene();
    }

    pub(crate) fn finish_73_err(&mut self, tag: &str, err: impl std::fmt::Display) {
        let msg = err.to_string();
        self.ui_state.studio_42b.rescue_73.status = Rescue73WorkerStatus::Error(msg.clone());
        self.ui_state.compile_log.push(format!("{tag}: {msg}"));
        self.open_log_shelf();
        self.bump_overlay();
    }

    pub(crate) fn report_73_stale(&mut self, tag: &str) {
        self.finish_73_ok(
            format!("{tag}: Veraltet - Karte wurde inzwischen geändert"),
            format!("{tag}: Discarded stale result after map changed"),
        );
    }

    pub(crate) fn report_73_busy(&mut self, tag: &str) {
        let msg = if self.ui_state.lang == Lang::De {
            format!("{tag}: Ein anderer 7.3-Auftrag läuft bereits")
        } else {
            format!("{tag}: Another 7.3 task is already running")
        };
        self.ui_state.compile_log.push(msg);
        self.bump_overlay();
    }
}
