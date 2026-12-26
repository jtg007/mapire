//! Extension action dispatch and world/guardian/release action handlers extracted from
//! [`crate::gui::host_actions`] so `host_actions.rs` stays well below the 500-line ceiling.

use std::collections::BTreeMap;

use omni_session::{AtmospherePreset, Command, bump_map_version};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Routes Paket 4c..7.3 extension actions to their dedicated feature handlers.
    pub(crate) fn try_execute_extension_ui_action(&mut self, action: &UiAction) -> bool {
        self.try_execute_settings_action(action)
            || self.try_execute_ui_action_4c(action)
            || self.try_execute_ui_action_42a(action)
            || self.try_execute_ui_action_42b(action)
            || self.try_execute_ui_action_43a(action)
            || self.try_execute_ui_action_43b(action)
            || self.try_execute_ui_action_51a(action)
            || self.try_execute_ui_action_52(action)
            || self.try_execute_ui_action_53(action)
            || self.try_execute_ui_action_61a(action)
            || self.try_execute_ui_action_61b(action)
            || self.try_execute_ui_action_62(action)
            || self.try_execute_ui_action_63a(action)
            || self.try_execute_ui_action_63b(action)
            || self.try_execute_ui_action_71a(action)
            || self.try_execute_ui_action_72(action)
            || self.try_execute_ui_action_73(action)
            || self.try_execute_ui_action_81(action)
            || self.try_execute_ui_action_opt(action)
    }

    pub(crate) fn exec_bump_release_version(&mut self) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let current = sess
            .map()
            .world_properties
            .get("comment")
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| sess.overview().map_name);
        let next = bump_map_version(&current);
        let cmd = Command::Set {
            target: "world".to_owned(),
            properties: BTreeMap::from([("comment".to_owned(), next.clone())]),
            remove: Vec::new(),
        };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    format!("Release erhöht: {current} -> {next}")
                } else {
                    format!("Release bumped: {current} -> {next}")
                };
                self.ui_state.compile_log.push(msg);
                self.open_log_shelf();
                self.bump_scene();
            }
            Err(err) => {
                let prefix = if de { "Version" } else { "Version bump" };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
            }
        }
    }

    pub(crate) fn exec_apply_atmosphere(&mut self, preset: AtmospherePreset) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let de = self.ui_state.lang == Lang::De;
        match sess.apply_atmosphere_preset(preset, true, false) {
            Ok(()) => {
                let msg = if de {
                    format!("Atmosphäre gesetzt: {preset:?} + 3D-Skybox")
                } else {
                    format!("Atmosphere applied: {preset:?} + 3D Skybox (Undoable)")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                let prefix = if de { "Atmosphäre" } else { "Atmosphere" };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
            }
        }
    }

    pub(crate) fn exec_set_skybox(&mut self, skyname: String) {
        let clean = skyname.trim().to_owned();
        if clean.is_empty() {
            return;
        }
        let mut props = BTreeMap::new();
        props.insert("skyname".to_owned(), clean.clone());
        let cmd = Command::Set {
            target: "world".to_owned(),
            properties: props,
            remove: Vec::new(),
        };
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    format!("Skybox gesetzt: `{clean}`")
                } else {
                    format!("Skybox set: `{clean}` (Undoable)")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Skybox: {err}")),
        }
    }

    pub(crate) fn exec_compute_minimap_overview(&mut self) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let name = sess.overview().map_name;
        let de = self.ui_state.lang == Lang::De;
        match sess.update_minimap_overview(&name) {
            Ok((_, txt)) => {
                let summary_line = txt.lines().next().unwrap_or("emp_info_map_overview");
                let msg = if de {
                    format!("Minimap-Übersicht aktualisiert für `{name}` ({summary_line})")
                } else {
                    format!("Minimap overview updated for `{name}` ({summary_line})")
                };
                for line in txt.lines() {
                    self.ui_state.compile_log.push(line.to_owned());
                }
                self.ui_state.compile_log.push(msg);
                self.open_log_shelf();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Minimap: {err}")),
        }
    }

    pub(crate) fn exec_guardian_auto_fix(&mut self, codes: Option<&[String]>) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let de = self.ui_state.lang == Lang::De;
        match sess.apply_suggested_fixes(codes) {
            Ok(summary) => {
                let msg = if de {
                    format!(
                        "Wächter Auto-Fix: {} behoben, {} Befehle",
                        summary.applied_codes.len(),
                        summary.commands_run
                    )
                } else {
                    format!(
                        "Guardian auto-fix: {} applied, {} commands",
                        summary.applied_codes.len(),
                        summary.commands_run
                    )
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Auto-Fix: {err}")),
        }
    }
}
