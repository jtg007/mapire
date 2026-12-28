//! File dialog orchestration, non-destructive VMF open/export, Save As, and Drag-&-Drop
//! handlers on [`StudioHost`].

use std::path::{Path, PathBuf};

use omni_mcp::request_gui_handover;
use omni_session::{Session, SessionError, StarterOptions};
use winit::event::WindowEvent;

use crate::gui::file_dialogs::{
    DialogOutcome, FileDialogKind, FileDialogOutcome, OpenTarget, has_project_ancestor,
    normalize_export_vmf_path, normalize_save_project_path, resolve_open_target,
    suggest_export_vmf_name, suggest_project_filename,
};
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::{compute_map_bounds, large_map_editor_start_pose};
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub(crate) fn spawn_open_file_dialog(&mut self) {
        let preferred = self.preferred_dialog_dir();
        self.dialogs.spawn(
            FileDialogKind::OpenFile,
            preferred.as_deref(),
            self.ui_state.lang,
        );
    }

    pub(crate) fn spawn_open_folder_dialog(&mut self) {
        let preferred = self.preferred_dialog_dir();
        self.dialogs.spawn(
            FileDialogKind::OpenProjectFolder,
            preferred.as_deref(),
            self.ui_state.lang,
        );
    }

    pub(crate) fn spawn_save_as_dialog(&mut self) {
        let (suggested_name, preferred) = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                suggest_project_filename(&sess),
                self.preferred_dialog_dir_with(&sess),
            )
        };
        self.dialogs.spawn(
            FileDialogKind::SaveProjectAs { suggested_name },
            preferred.as_deref(),
            self.ui_state.lang,
        );
    }

    pub(crate) fn spawn_export_vmf_dialog(&mut self) {
        let (suggested_name, preferred) = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                suggest_export_vmf_name(&sess),
                self.preferred_dialog_dir_with(&sess),
            )
        };
        self.dialogs.spawn(
            FileDialogKind::ExportVmf { suggested_name },
            preferred.as_deref(),
            self.ui_state.lang,
        );
    }

    pub(crate) fn apply_dialog_outcome(&mut self, outcome: DialogOutcome) {
        let de = self.ui_state.lang == Lang::De;
        match outcome {
            DialogOutcome::Path(FileDialogOutcome {
                kind,
                selected: Some(path),
            }) => match kind {
                FileDialogKind::OpenFile | FileDialogKind::OpenProjectFolder => {
                    self.open_resolved_path(&path);
                }
                FileDialogKind::SaveProjectAs { .. } => self.save_project_to_path(path),
                FileDialogKind::ExportVmf { .. } => self.export_vmf_to_path(path),
                FileDialogKind::ExportHeightmap => self.export_heightmap_to_path(&path),
            },
            DialogOutcome::HeightmapLoaded { path, result } => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| path.to_string_lossy().into_owned());
                match result {
                    Ok(grid) => {
                        let (w, h) = (grid.width, grid.height);
                        self.ui_state.terrain_sculpt.landscape.custom_heightmap = Some(grid);
                        self.ui_state.terrain_sculpt.landscape.custom_heightmap_name =
                            Some(name.clone());
                        let msg = if de {
                            format!("Heightmap geladen: {name} ({w}x{h})")
                        } else {
                            format!("Loaded heightmap: {name} ({w}x{h})")
                        };
                        self.ui_state.compile_log.push(msg);
                    }
                    Err(err) => {
                        let prefix = if de {
                            "Heightmap fehlgeschlagen"
                        } else {
                            "Heightmap failed"
                        };
                        self.ui_state
                            .compile_log
                            .push(format!("{prefix} ({name}): {err}"));
                        self.open_log_shelf();
                    }
                }
            }
            DialogOutcome::Path(FileDialogOutcome { selected: None, .. })
            | DialogOutcome::Cancelled => {}
        }
    }

    /// Opens a `.vmf` file (non-destructively), a `.mapire` project folder, or `map.toml`.
    pub fn open_resolved_path(&mut self, path: &Path) {
        let de = self.ui_state.lang == Lang::De;
        let target = match resolve_open_target(path) {
            Ok(t) => t,
            Err(err) => {
                let prefix = if de {
                    "Öffnen fehlgeschlagen"
                } else {
                    "Open failed"
                };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
                return;
            }
        };

        if let OpenTarget::ProjectDir(ref target_dir) = target {
            let already_open = {
                let sess_arc = self.backend().session();
                let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                sess.project_dir()
                    .is_some_and(|cur| same_existing_path(cur, target_dir))
            };
            if already_open {
                let prefix = if de {
                    "Bereits geöffnet"
                } else {
                    "Already open"
                };
                self.ui_state
                    .compile_log
                    .push(format!("{prefix}: {}", target_dir.display()));
                return;
            }
        }

        let gui_ep = self.ipc_endpoint().map(str::to_owned);
        let loaded = match &target {
            OpenTarget::VmfFile(vmf) => Session::import_vmf(vmf)
                .map_err(|err| format!("import VMF `{}`: {err}", vmf.display()))
                .map(|mut s| {
                    if let Some(ref ep) = gui_ep {
                        let _ = s.set_owner_ipc_endpoint(Some(ep.clone()), false);
                    }
                    s
                }),
            OpenTarget::ProjectDir(dir) => open_project_or_handover(dir, gui_ep.as_deref()),
        };
        match loaded {
            Ok(new_sess) => {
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
                let (verb, remember_target) = match (&target, de) {
                    (OpenTarget::VmfFile(vmf), true) => ("VMF importiert", vmf.as_path()),
                    (OpenTarget::VmfFile(vmf), false) => ("Imported VMF", vmf.as_path()),
                    (OpenTarget::ProjectDir(dir), true) => ("Projekt geöffnet", dir.as_path()),
                    (OpenTarget::ProjectDir(dir), false) => ("Opened project", dir.as_path()),
                };
                self.dialogs.remember_path(remember_target);
                self.remember_recent_file(remember_target);
                self.ui_state
                    .compile_log
                    .push(format!("{verb}: {}", remember_target.display()));
                self.bump_scene();
                self.bump_camera();
            }
            Err(err) => {
                let prefix = if de {
                    "Öffnen fehlgeschlagen"
                } else {
                    "Open failed"
                };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    pub(crate) fn save_current_or_prompt(&mut self) {
        let has_dir = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.project_dir().is_some()
        };
        if !has_dir {
            self.spawn_save_as_dialog();
            return;
        }
        let de = self.ui_state.lang == Lang::De;
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.save() {
            Ok(()) => {
                if let Some(dir) = sess.project_dir() {
                    let verb = if de { "Gespeichert:" } else { "Saved" };
                    self.ui_state
                        .compile_log
                        .push(format!("{verb} {}", dir.display()));
                }
            }
            Err(err) => {
                let prefix = if de {
                    "Speichern fehlgeschlagen"
                } else {
                    "Save failed"
                };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    /// Resets per-document UI state (face selection, leak banner, and cached Inspector drafts)
    /// whenever the active `Session` is replaced by Open/Drop/New.
    pub(crate) fn reset_session_ui_state(&mut self) {
        self.ui_state.selected_face = None;
        self.ui_state.selected_sub_block_id = None;
        self.ui_state.clear_sub_selection();
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
        self.ui_state.terrain_sculpt.landscape.open = false;
        self.ui_state.terrain_sculpt.landscape.last_pockets.clear();
        self.ui_state.terrain_sculpt.dressing.reset_session();
        self.ui_state.face_edit.reset_session();
        self.ui_state.inspector_42a.reset_session();
        self.ui_state.studio_42b.reset_session();
        self.ui_state.studio_42b.diagnostics_61a.reset_session();
        self.ui_state.studio_42b.empires_61b.reset_session();
        self.ui_state.studio_42b.tactics_62.reset_session();
        self.ui_state.studio_43a.reset_session();
        self.luxel_cache.clear();
        self.ui_state.compile_lightmap_budget_cache = None;
        self.ui_state.last_measure_readout = None;
        self.ui_state.leak_banner = None;
        self.ui_state.pending_discard = None;
        self.ui_state.welcome_dismissed = false;
        self.ui_state.chalk_81.reset_session();
        self.backend().discard_ghost_preview();
        self.ui_state.agent_has_ghost_preview = false;
        self.ui_state.agent_ghost_summary = None;
        self.last_ghost_preview_id = None;
        self.cache_81.clear();
        self.ui_state.inspector_last_target = None;
        self.ui_state.inspector_last_face = None;
        self.ui_state.inspector_last_revision = 0;
        self.ui_state.inspector_entity_drafts.clear();
        self.abort_play_worker_for_document_switch();
        self.abort_release_worker_for_document_switch();
        self.abort_63b_workers_for_document_switch();
        self.abort_71a_workers_for_document_switch();
        self.abort_73_workers_for_document_switch();
        self.exit_playtest_for_document_switch();
        self.invalidate_cached_checks();
        self.schedule_asset_cache_reset();
    }

    pub fn save_project_to_path(&mut self, raw_path: PathBuf) {
        let de = self.ui_state.lang == Lang::De;
        let target_dir = normalize_save_project_path(raw_path);
        if has_project_ancestor(&target_dir) {
            let msg = if de {
                format!(
                    "Speichern fehlgeschlagen: `{}` liegt in einem bestehenden .mapire-Ordner",
                    target_dir.display()
                )
            } else {
                format!(
                    "Save failed: cannot nest `{}` inside an existing .mapire project folder",
                    target_dir.display()
                )
            };
            self.ui_state.compile_log.push(msg);
            self.open_log_shelf();
            return;
        }
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.save_as(&target_dir) {
            Ok(()) => {
                self.sync_doc_identity_from(&sess);
                drop(sess);
                self.dialogs.remember_path(&target_dir);
                self.remember_recent_file(&target_dir);
                let verb = if de { "Gespeichert:" } else { "Saved" };
                self.ui_state
                    .compile_log
                    .push(format!("{verb} {}", target_dir.display()));
            }
            Err(err) => {
                drop(sess);
                let prefix = if de {
                    "Speichern fehlgeschlagen"
                } else {
                    "Save failed"
                };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    pub fn export_vmf_to_path(&mut self, raw_path: PathBuf) {
        let de = self.ui_state.lang == Lang::De;
        let out_path = normalize_export_vmf_path(raw_path);
        let sess_arc = self.backend().session();
        let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.export_vmf(&out_path) {
            Ok(()) => {
                self.dialogs.remember_path(&out_path);
                let verb = if de { "VMF exportiert" } else { "Exported VMF" };
                self.ui_state
                    .compile_log
                    .push(format!("{verb}: {}", out_path.display()));
            }
            Err(err) => {
                let prefix = if de {
                    "Export fehlgeschlagen"
                } else {
                    "Export failed"
                };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    /// Handles `winit` file Drag-&-Drop window events; returns `true` if handled.
    pub(crate) fn handle_drop_window_event(&mut self, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::HoveredFile(path) => {
                self.on_file_hovered(path.clone());
                true
            }
            WindowEvent::HoveredFileCancelled => {
                self.on_file_hover_cancelled();
                true
            }
            WindowEvent::DroppedFile(path) => {
                self.on_file_dropped(path.clone());
                true
            }
            _ => false,
        }
    }

    pub fn on_file_hovered(&mut self, path: PathBuf) {
        self.ui_state.hovered_drop_path = Some(path);
    }

    pub fn on_file_hover_cancelled(&mut self) {
        self.ui_state.hovered_drop_path = None;
    }

    pub fn on_file_dropped(&mut self, path: PathBuf) {
        self.ui_state.hovered_drop_path = None;
        self.request_open_path(path);
    }

    /// Opens `path`, staging a non-modal `PendingDiscardAction::OpenPath` banner if valid and the
    /// active map has unsaved user edits (skipping the prompt for invalid paths or the already-open project).
    pub(crate) fn request_open_path(&mut self, path: PathBuf) {
        if let Ok(target) = resolve_open_target(&path) {
            let already_open = match &target {
                OpenTarget::ProjectDir(target_dir) => {
                    let sess_arc = self.backend().session();
                    let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.project_dir()
                        .is_some_and(|cur| same_existing_path(cur, target_dir))
                }
                OpenTarget::VmfFile(_) => false,
            };
            if !already_open && self.has_unsaved_user_edits() {
                self.ui_state.pending_discard =
                    Some(crate::gui::state::PendingDiscardAction::OpenPath(path));
                return;
            }
        }
        self.open_resolved_path(&path);
    }

    fn preferred_dialog_dir(&self) -> Option<PathBuf> {
        let sess_arc = self.backend().session();
        let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.preferred_dialog_dir_with(&sess)
    }

    fn preferred_dialog_dir_with(&self, sess: &Session) -> Option<PathBuf> {
        if let Some(dir) = self.dialogs.last_dir()
            && dir.is_dir()
        {
            return Some(dir.to_path_buf());
        }
        if let Some(proj) = sess.project_dir()
            && let Some(parent) = proj.parent().filter(|p| p.is_dir())
        {
            return Some(parent.to_path_buf());
        }
        if let Some(src) = sess.source_vmf()
            && let Some(parent) = src.parent().filter(|p| p.is_dir())
        {
            return Some(parent.to_path_buf());
        }
        None
    }
}

fn same_existing_path(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

/// Opens `.mapire` directory `dir`, seamlessly taking over ownership + undo history from a
/// headless `omni mcp` agent if `owner.lock` indicates an active headless owner (`BAUPLAN.md` §4).
pub(crate) fn open_project_or_handover(
    dir: &Path,
    gui_endpoint: Option<&str>,
) -> Result<Session, String> {
    let mut sess = match Session::open(dir) {
        Ok(s) => s,
        Err(SessionError::AlreadyOwned {
            ipc_endpoint: Some(ref agent_ep),
            is_headless_agent: true,
            ..
        }) if gui_endpoint.is_some() => {
            let bundle = request_gui_handover(agent_ep, gui_endpoint.map(str::to_owned))
                .map_err(|e| format!("handover from `{agent_ep}` failed: {e}"))?;
            Session::adopt_handover(bundle)
                .map_err(|e| format!("adopt handover `{}`: {e}", dir.display()))?
        }
        Err(err) => return Err(format!("open `{}`: {err}", dir.display())),
    };
    if let Some(ep) = gui_endpoint {
        let _ = sess.set_owner_ipc_endpoint(Some(ep.to_owned()), false);
    }
    Ok(sess)
}

/// Opens or initializes the starting [`Session`] for `omni edit` (supports `.mapire` dirs,
/// `map.toml`, and `.vmf` files directly, plus live GUI handover from a headless MCP owner).
pub(crate) fn open_initial_session_with_handover(
    path_opt: Option<&Path>,
    starter: Option<&StarterOptions>,
    gui_endpoint: Option<&str>,
) -> Result<Session, String> {
    let mut sess = if let Some(path) = path_opt {
        if path.is_file() {
            match resolve_open_target(path)? {
                OpenTarget::VmfFile(vmf) => Session::import_vmf(&vmf)
                    .map_err(|err| format!("import VMF `{}`: {err}", vmf.display()))?,
                OpenTarget::ProjectDir(dir) => open_project_or_handover(&dir, gui_endpoint)?,
            }
        } else {
            if !path.exists() {
                let looks_like_file = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("vmf"))
                    || path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case("map.toml"));
                if looks_like_file {
                    return Err(format!("file not found: `{}`", path.display()));
                }
            }
            if path.join("map.toml").is_file() {
                open_project_or_handover(path, gui_endpoint)?
            } else if path.is_dir() && dir_is_non_empty(path) {
                return Err(format!(
                    "directory `{}` is not a Mapire project (missing map.toml) and is not empty",
                    path.display()
                ));
            } else if let Some(opts) = starter {
                Session::new_from_starter_in(opts, path)
                    .map_err(|err| format!("create starter `{}`: {err}", path.display()))?
            } else {
                Session::new_in(path)
                    .map_err(|err| format!("create `{}`: {err}", path.display()))?
            }
        }
    } else if let Some(opts) = starter {
        Session::new_from_starter(opts).map_err(|err| format!("create Empires starter: {err}"))?
    } else {
        Session::new_in_memory()
    };
    if let Some(ep) = gui_endpoint {
        let _ = sess.set_owner_ipc_endpoint(Some(ep.to_owned()), false);
    }
    Ok(sess)
}

fn dir_is_non_empty(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .and_then(|mut it| it.next())
        .is_some()
}

pub(crate) fn doc_identity(sess: &Session) -> (Option<PathBuf>, Option<PathBuf>) {
    (
        sess.project_dir().map(Path::to_path_buf),
        sess.source_vmf().map(Path::to_path_buf),
    )
}

impl crate::gui::workspace_host::StudioHost {
    pub(crate) fn sync_doc_identity_from(&mut self, sess: &Session) {
        self.last_doc_identity = doc_identity(sess);
        self.last_session_revision = sess.revision();
    }

    pub(crate) fn sync_revision_from(&mut self, sess: &Session) {
        self.last_session_revision = sess.revision();
    }

    pub fn request_close_window(&mut self) -> bool {
        if self.ui_state.pending_discard
            == Some(crate::gui::state::PendingDiscardAction::CloseWindow)
        {
            self.ui_state.pending_discard = None;
            return true;
        }
        if self.has_unsaved_user_edits() {
            self.ui_state.pending_discard =
                Some(crate::gui::state::PendingDiscardAction::CloseWindow);
            return false;
        }
        true
    }

    pub(crate) fn request_immediate_window_exit(&mut self) {
        self.pending_window_exit = true;
    }

    pub(crate) fn take_pending_window_exit(&mut self) -> bool {
        std::mem::take(&mut self.pending_window_exit)
    }

    pub(crate) fn schedule_asset_cache_reset(&mut self) {
        self.uploaded_materials.clear();
        self.pending_blend_uploads.clear();
        self.attempted_models.clear();
        self.last_assets_sync_version = 0;
        self.pending_cache_reset = true;
        self.reset_43b_asset_cache();
    }
}
