//! World-level map replacement, starter/empty map resets, procedural terrain generation,
//! and discard-confirmation execution helpers on [`StudioHost`].

use glam::{DVec2, DVec3};
use omni_session::{
    ErosionConfig, RoadSpline, ScatterConfig, Session, StarterOptions, TerrainGenConfig,
};

use crate::gui::i18n::Lang;
use crate::gui::look_adapter::{compute_map_bounds, large_map_editor_start_pose};
use crate::gui::presets::build_practice_room_commands;
use crate::gui::state::{PendingDiscardAction, ShelfTab};
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub fn has_unsaved_user_edits(&self) -> bool {
        let sess_arc = self.backend().session();
        let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        sess.dirty() && sess.history().undo_len() > 0
    }

    pub(crate) fn perform_discardable_action(&mut self, action: PendingDiscardAction) {
        match action {
            PendingDiscardAction::CloseWindow => self.request_immediate_window_exit(),
            PendingDiscardAction::CreateStarter(opts) => self.replace_with_starter(&opts),
            PendingDiscardAction::NewPracticeRoom => self.replace_with_practice_room(),
            PendingDiscardAction::NewEmptyMap => self.replace_with_empty_map(),
            PendingDiscardAction::OpenProject => self.spawn_open_file_dialog(),
            PendingDiscardAction::OpenProjectFolder => self.spawn_open_folder_dialog(),
            PendingDiscardAction::OpenPath(path) => self.open_resolved_path(&path),
        }
    }

    pub(crate) fn replace_with_starter(&mut self, opts: &StarterOptions) {
        match Session::new_from_starter(opts) {
            Ok(mut new_sess) => {
                if let Some(ep) = self.ipc_endpoint().map(str::to_owned) {
                    let _ = new_sess.set_owner_ipc_endpoint(Some(ep), false);
                }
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
                self.bump_scene();
                self.bump_camera();
            }
            Err(err) => self.ui_state.compile_log.push(err.to_string()),
        }
    }

    pub(crate) fn replace_with_practice_room(&mut self) {
        let mut new_sess = match Session::new_from_commands(&build_practice_room_commands()) {
            Ok(s) => s,
            Err(err) => {
                let msg = if self.ui_state.lang == Lang::De {
                    format!("Übungsraum-Fehler: {err}")
                } else {
                    format!("Practice room error: {err}")
                };
                self.ui_state.compile_log.push(msg);
                return;
            }
        };
        if let Some(ep) = self.ipc_endpoint().map(str::to_owned) {
            let _ = new_sess.set_owner_ipc_endpoint(Some(ep), false);
        }
        self.cancel_active_interaction();
        let bounds = compute_map_bounds(new_sess.map());
        {
            let sess_arc = self.backend().session();
            let mut guard = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.flush_autosave();
            self.sync_doc_identity_from(&new_sess);
            *guard = new_sess;
        }
        self.cameras.frame_all(&bounds);
        // Position the 3D perspective camera *inside* the sealed room looking at the crate & light.
        self.cameras.perspective.look_at(
            DVec3::new(-208.0, -136.0, 112.0),
            DVec3::new(64.0, 16.0, 48.0),
        );
        self.reset_session_ui_state();
        self.bump_scene();
        self.bump_camera();
    }

    pub(crate) fn replace_with_empty_map(&mut self) {
        let mut new_sess = Session::new_in_memory();
        if let Some(ep) = self.ipc_endpoint().map(str::to_owned) {
            let _ = new_sess.set_owner_ipc_endpoint(Some(ep), false);
        }
        self.cancel_active_interaction();
        {
            let sess_arc = self.backend().session();
            let mut guard = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.flush_autosave();
            self.sync_doc_identity_from(&new_sess);
            *guard = new_sess;
        }
        self.reset_session_ui_state();
        // Explicit "Empty Map" request gives a clean canvas immediately without re-showing Welcome.
        self.ui_state.welcome_dismissed = true;
        self.bump_scene();
    }

    pub(crate) fn exec_generate_alpine_terrain(&mut self) {
        let hf_cfg = TerrainGenConfig {
            width: 33,
            height: 33,
            world_min: DVec2::new(-1024.0, -1024.0),
            world_max: DVec2::new(1024.0, 1024.0),
            base_z: 0.0,
            amplitude_hu: 256.0,
            ..TerrainGenConfig::default()
        };
        let erosion = ErosionConfig {
            droplets: 800,
            ..ErosionConfig::default()
        };
        let roads = vec![RoadSpline::new(vec![
            DVec2::new(-896.0, -640.0),
            DVec2::new(0.0, 0.0),
            DVec2::new(896.0, 640.0),
        ])];
        let scatter = ScatterConfig {
            max_props: 24,
            ..ScatterConfig::default()
        };

        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let de = self.ui_state.lang == Lang::De;
        match sess.add_terrain_layer(&hf_cfg, &erosion, &roads, Some(&scatter)) {
            Ok((blocks, props)) => {
                let msg = if de {
                    format!(
                        "Alpengelände erzeugt: {blocks} Blöcke + {props} Props (rückgängig machbar)"
                    )
                } else {
                    format!("Alpine terrain generated: {blocks} brushes + {props} props (Undoable)")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                let prefix = if de { "Gelände" } else { "Terrain" };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
            }
        }
    }

    pub(crate) fn open_log_shelf(&mut self) {
        self.ui_state.show_shelf = true;
        self.ui_state.shelf_tab = ShelfTab::Log;
    }
}

pub(crate) fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    let mut pinned = Box::pin(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}
