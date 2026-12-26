//! Paket 6.3a action handlers, cached `MinimapTerrainCache` preview pipeline (zero `Map::clone()`
//! during slider/style/annotation edits), real annotation undo/redo stack, and non-blocking
//! background Dedicated Server / FastDL release bundle worker on [`StudioHost`].

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use omni_session::{
    MapReleaseConfig, MinimapEditorConfig, MinimapOverview, ReleaseBundleResult, ReleaseStage,
    Session, apply_map_config_preset, build_minimap_terrain_cache,
    compute_minimap_overview_for_config, render_minimap_from_cache,
    sample_displacement_height_and_normal_at, sanitize_map_name, write_atomic_release_bundle,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::minimap_editor_canvas::{briefing_hash, clear_transient_drag, framing_hash};
use crate::gui::studio_63a_state::{
    MAX_ANNOTATION_UNDO, MINIMAP_PREVIEW_SIZE_PX, Release63aState, ReleaseBundleStatus,
    ReleaseSheetTab, UiAction63a,
};
use crate::gui::workspace_host::StudioHost;

/// Non-blocking receiver for an in-flight background `write_atomic_release_bundle` thread.
pub(crate) struct ActiveReleaseWorker {
    pub(crate) rx: mpsc::Receiver<Result<ReleaseBundleResult, String>>,
    pub(crate) output_dir: String,
}

impl StudioHost {
    /// Dispatches `UiAction::Action63a(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_63a(&mut self, action: &UiAction) -> bool {
        let UiAction::Action63a(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction63a::ToggleReleaseSheet => self.exec_toggle_release_sheet(),
            UiAction63a::RefreshMinimapPreview => self.sync_minimap_preview(None),
            UiAction63a::SyncOverviewFrom3dCamera => self.exec_sync_overview_from_3d_camera(),
            UiAction63a::ApplyConfigPreset(preset) => self.exec_apply_config_preset(preset),
            UiAction63a::SaveReleaseConfig => self.exec_save_release_config(),
            UiAction63a::AtomicReleaseBump(stage) => self.exec_atomic_release_bump(stage),
            UiAction63a::ExportReleaseBundle => self.exec_export_release_bundle(),
            UiAction63a::TeleportFromMinimap(xy) => self.exec_teleport_from_minimap(xy),
            UiAction63a::CommitMinimapEdits => self.exec_commit_minimap_edits(),
            UiAction63a::UndoLastAnnotation => self.exec_undo_last_annotation(),
            UiAction63a::RedoLastAnnotation => self.exec_redo_last_annotation(),
            UiAction63a::ClearAnnotations => self.exec_clear_annotations(),
            UiAction63a::ResetMinimapStyle => self.exec_reset_minimap_style(),
        }
        true
    }

    fn exec_toggle_release_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.release_63a.open;
        self.ui_state.studio_42b.release_63a.open = next;
        clear_transient_drag(&mut self.ui_state.studio_42b.release_63a);
        if next {
            self.ui_state.terrain_sculpt.landscape.open = false;
            self.ui_state.terrain_sculpt.dressing.open = false;
            self.ui_state.studio_42b.empires_61b.open = false;
            self.ui_state.studio_42b.tactics_62.open = false;
            self.ui_state.studio_42b.world_63b.open = false;
            self.ui_state.studio_42b.assets_71a.open = false;
            self.ui_state.studio_42b.rescue_73.open = false;
            self.ui_state.studio_42b.opt.close_overlay();
            self.ui_state.show_tie_entity_popover = false;
            self.ui_state.show_brush_ops_popover = false;
            self.ui_state.show_arch_shapes_popover = false;
            self.ui_state.face_edit.open = false;
            self.ui_state.inspector_42a.map_properties_open = false;
            self.ui_state.inspector_42a.entity_report_open = false;
            self.ui_state.studio_42b.io_editor_open = false;
            self.ui_state.studio_43a.paste_special_open = false;
            self.ui_state.studio_43a.instance_prompt = None;
            self.ui_state.show_search = false;
            self.ui_state.search_focus_pending = false;
            self.ui_state.show_project_popover = false;
            {
                let arc = self.backend().session();
                let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                let st = &mut self.ui_state.studio_42b.release_63a;
                st.draft = sess.resolved_release_config();
                st.draft_synced_rev = Some(sess.revision());
                st.preview_key = None;
                st.bsp_check_key = None;
                refresh_compiled_bsp_flag(&sess, st);
            }
            self.sync_minimap_preview(None);
        }
        self.bump_overlay();
    }

    fn exec_sync_overview_from_3d_camera(&mut self) {
        let cam = self.cameras.perspective;
        let pos = [cam.position.x, cam.position.y, cam.position.z];
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.sync_overview_camera_from_3d(
                pos,
                -cam.pitch_rad.to_degrees(),
                cam.yaw_rad.to_degrees(),
            )
        };
        match res {
            Ok(id) => {
                self.log_63a(
                    format!(
                        "emp_info_map_overview synchronisiert ({id}: {:.0}, {:.0}, {:.0})",
                        pos[0], pos[1], pos[2]
                    ),
                    format!(
                        "Synced emp_info_map_overview ({id}: {:.0}, {:.0}, {:.0})",
                        pos[0], pos[1], pos[2]
                    ),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_63a("OverviewCam", err),
        }
    }

    fn exec_apply_config_preset(&mut self, preset: omni_session::MapConfigPresetId) {
        let (draft, rev) = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = if self
                .ui_state
                .studio_42b
                .release_63a
                .draft_synced_rev
                .is_some()
            {
                self.ui_state.studio_42b.release_63a.draft.clone()
            } else {
                sess.resolved_release_config()
            };
            apply_map_config_preset(&mut next, preset);
            sess.set_release_config(next);
            (sess.resolved_release_config(), sess.revision())
        };
        let st = &mut self.ui_state.studio_42b.release_63a;
        st.draft = draft;
        st.draft_synced_rev = Some(rev);
        self.log_63a(
            format!("Config-Preset angewendet: {preset:?}"),
            format!("Applied config preset: {preset:?}"),
        );
        self.bump_scene();
    }

    fn exec_save_release_config(&mut self) {
        let resolved = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let next = self.ui_state.studio_42b.release_63a.draft.clone();
            sess.set_release_config(next);
            let res = sess.resolved_release_config();
            let st = &mut self.ui_state.studio_42b.release_63a;
            st.draft = res.clone();
            st.draft_synced_rev = Some(sess.revision());
            st.bsp_check_key = None;
            refresh_compiled_bsp_flag(&sess, st);
            res
        };
        self.sync_minimap_preview(Some(&resolved));
        let map_name = resolved.map_name;
        self.log_63a(
            format!("Release-Config & Briefing gespeichert ({map_name})"),
            format!("Saved release config & briefing ({map_name})"),
        );
        self.bump_scene();
    }

    fn exec_atomic_release_bump(&mut self, stage: Option<ReleaseStage>) {
        let has_draft_sync = self
            .ui_state
            .studio_42b
            .release_63a
            .draft_synced_rev
            .is_some();
        let draft_copy = self.ui_state.studio_42b.release_63a.draft.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            if has_draft_sync {
                sess.set_release_config(draft_copy);
            }
            sess.atomic_release_bump(stage).inspect(|_| {
                let st = &mut self.ui_state.studio_42b.release_63a;
                st.draft = sess.resolved_release_config();
                st.draft_synced_rev = Some(sess.revision());
                st.preview_key = None;
                st.bsp_check_key = None;
                refresh_compiled_bsp_flag(&sess, st);
            })
        };
        match res {
            Ok((old_name, next_name)) => {
                self.sync_minimap_preview(None);
                self.log_63a(
                    format!("Atomarer Release-Bump: {old_name} -> {next_name}"),
                    format!("Atomic release bump: {old_name} -> {next_name}"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_63a("ReleaseBump", err),
        }
    }

    fn exec_export_release_bundle(&mut self) {
        if self.release_worker.is_some() {
            return;
        }
        let st_r = &self.ui_state.studio_42b.release_63a;
        let (custom_dir, write_bz2) = (st_r.custom_output_dir.clone(), st_r.write_fastdl_bz2);
        let commit_draft = st_r.open && st_r.draft_synced_rev.is_some();
        let draft_copy = st_r.draft.clone();
        let (map_snap, cfg, output_root, compiled_bsp, rev) = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            if commit_draft {
                sess.set_release_config(draft_copy);
            }
            let (map_snap, cfg) = sess.prepare_release_bundle_snapshot();
            let proj_dir = sess.project_dir().map(Path::to_path_buf);
            let out_root = custom_dir
                .or_else(|| proj_dir.as_ref().map(|d| d.join("release")))
                .unwrap_or_else(|| std::env::temp_dir().join("omni_release"));
            let bsp = proj_dir
                .as_deref()
                .and_then(|d| find_compiled_bsp(d, &cfg.map_name));
            (map_snap, cfg, out_root, bsp, sess.revision())
        };
        let st = &mut self.ui_state.studio_42b.release_63a;
        if commit_draft {
            st.draft = cfg.clone();
            st.draft_synced_rev = Some(rev);
        }
        st.compiled_bsp_found = compiled_bsp.is_some();
        let map_name = cfg.map_name.clone();
        let out_display = output_root.to_string_lossy().into_owned();
        st.bundle_status = ReleaseBundleStatus::Running {
            map_name: map_name.clone(),
        };
        self.log_63a(
            format!("Release-Export gestartet ({map_name}) -> {out_display}"),
            format!("Started release bundle export ({map_name}) -> {out_display}"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn_res = thread::Builder::new()
            .name("omni-release-bundle".to_owned())
            .spawn(move || {
                let res = write_atomic_release_bundle(
                    &map_snap,
                    &cfg,
                    &output_root,
                    compiled_bsp.as_deref(),
                    write_bz2,
                )
                .map_err(|e| e.to_string());
                let _ = tx.send(res);
            });
        match spawn_res {
            Ok(_) => {
                self.release_worker = Some(ActiveReleaseWorker {
                    rx,
                    output_dir: out_display,
                });
            }
            Err(err) => {
                let msg = format!("worker spawn failed: {err}");
                self.ui_state.studio_42b.release_63a.bundle_status =
                    ReleaseBundleStatus::Error(msg.clone());
                self.fail_63a("ReleaseExport", msg);
            }
        }
    }

    /// Polls any in-flight background release bundle worker without blocking the UI thread.
    pub(crate) fn poll_release_worker(&mut self) -> bool {
        let outcome = match self.release_worker.as_ref() {
            Some(w) => match w.rx.try_recv() {
                Ok(res) => Some((w.output_dir.clone(), res)),
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => Some((
                    w.output_dir.clone(),
                    Err("release worker terminated unexpectedly".to_owned()),
                )),
            },
            None => return false,
        };
        self.release_worker = None;
        let Some((output_dir, res)) = outcome else {
            return false;
        };
        match res {
            Ok(bundle) => {
                let file_count = 7usize
                    + usize::from(bundle.bsp_path.is_some())
                    + usize::from(bundle.fastdl_bz2_path.is_some());
                let bz2_note = bundle
                    .fastdl_bz2_bytes
                    .map(|b| format!(", .bsp.bz2 {:.1} KB", b as f64 / 1024.0))
                    .unwrap_or_default();
                let summary_de = format!(
                    "Release-Paket bereit: {} ({file_count} Dateien{bz2_note}, Tunnel: {}, Skybox ignoriert: {})",
                    bundle.map_name, bundle.tunnel_cells, bundle.excluded_skybox_blocks
                );
                let summary_en = format!(
                    "Release bundle ready: {} ({file_count} files{bz2_note}, tunnels: {}, skybox ignored: {})",
                    bundle.map_name, bundle.tunnel_cells, bundle.excluded_skybox_blocks
                );
                self.ui_state.studio_42b.release_63a.bundle_status = ReleaseBundleStatus::Done {
                    summary_de: summary_de.clone(),
                    summary_en: summary_en.clone(),
                    output_dir: bundle.output_root.to_string_lossy().into_owned(),
                };
                self.log_63a(summary_de, summary_en);
            }
            Err(err) => {
                self.ui_state.studio_42b.release_63a.bundle_status =
                    ReleaseBundleStatus::Error(err.clone());
                self.fail_63a("ReleaseExport", format!("{err} ({output_dir})"));
            }
        }
        true
    }

    /// Detaches any pending release worker and drops cached terrain grid on document switch.
    pub(crate) fn abort_release_worker_for_document_switch(&mut self) {
        self.release_worker = None;
        self.minimap_terrain_cache = None;
    }

    fn exec_teleport_from_minimap(&mut self, xy: [f64; 2]) {
        let ground_z = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sample_displacement_height_and_normal_at(&sess.map().blocks, xy[0], xy[1], None)
                .map(|(z, _)| z)
        };
        let cam = &mut self.cameras.perspective;
        cam.position.x = xy[0];
        cam.position.y = xy[1];
        if let Some(gz) = ground_z {
            cam.position.z = cam.position.z.max(gz + 256.0);
        } else if cam.position.z < 256.0 {
            cam.position.z = 512.0;
        }
        self.bump_camera();
    }

    fn exec_commit_minimap_edits(&mut self) {
        let map_name = self.persist_minimap_draft_and_refresh();
        self.log_63a(
            format!("Minimap-Änderungen gespeichert ({map_name})"),
            format!("Saved minimap edits ({map_name})"),
        );
    }

    fn exec_undo_last_annotation(&mut self) {
        let st = &mut self.ui_state.studio_42b.release_63a;
        if let Some(prev) = st.annotation_undo.pop() {
            if st.annotation_redo.len() >= MAX_ANNOTATION_UNDO {
                st.annotation_redo.remove(0);
            }
            st.annotation_redo.push(std::mem::replace(
                &mut st.draft.briefing.editor.annotations,
                prev,
            ));
            self.persist_minimap_draft_and_refresh();
        }
    }

    fn exec_redo_last_annotation(&mut self) {
        let st = &mut self.ui_state.studio_42b.release_63a;
        if let Some(next) = st.annotation_redo.pop() {
            if st.annotation_undo.len() >= MAX_ANNOTATION_UNDO {
                st.annotation_undo.remove(0);
            }
            st.annotation_undo.push(std::mem::replace(
                &mut st.draft.briefing.editor.annotations,
                next,
            ));
            self.persist_minimap_draft_and_refresh();
        }
    }

    fn exec_clear_annotations(&mut self) {
        let st = &mut self.ui_state.studio_42b.release_63a;
        if !st.draft.briefing.editor.annotations.is_empty() {
            st.push_annotation_undo();
            st.draft.briefing.editor.annotations.clear();
            self.persist_minimap_draft_and_refresh();
        }
    }

    fn exec_reset_minimap_style(&mut self) {
        let ed = &mut self.ui_state.studio_42b.release_63a.draft.briefing.editor;
        let kept = std::mem::take(&mut ed.annotations);
        *ed = MinimapEditorConfig {
            annotations: kept,
            ..MinimapEditorConfig::default()
        };
        self.persist_minimap_draft_and_refresh();
    }

    fn persist_minimap_draft_and_refresh(&mut self) -> String {
        let resolved = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let next = self.ui_state.studio_42b.release_63a.draft.clone();
            sess.set_release_config(next);
            let res = sess.resolved_release_config();
            let st = &mut self.ui_state.studio_42b.release_63a;
            st.draft = res.clone();
            st.draft_synced_rev = Some(sess.revision());
            st.preview_key = None;
            res
        };
        self.sync_minimap_preview(Some(&resolved));
        self.bump_scene();
        resolved.map_name
    }

    /// Reuses [`MinimapTerrainCache`] on `(session_rev, framing_hash)` hits — zero `Map::clone()`
    /// and zero `512x512` grid rebuild during interactive styling, toggle, or annotation drags.
    pub(crate) fn sync_minimap_preview(&mut self, explicit_cfg: Option<&MapReleaseConfig>) {
        let rebuild = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let rev = sess.revision();
            let st = &mut self.ui_state.studio_42b.release_63a;
            if explicit_cfg.is_none() && st.draft_synced_rev != Some(rev) {
                st.draft = sess.resolved_release_config();
                st.draft_synced_rev = Some(rev);
                st.bsp_check_key = None;
            }
            refresh_compiled_bsp_flag(&sess, st);
            if st.tab != ReleaseSheetTab::Minimap
                && explicit_cfg.is_none()
                && st.preview_key.is_some()
            {
                return;
            }
            let cfg = match explicit_cfg {
                Some(c) => c.clone(),
                None => {
                    let mut c = sess.resolved_release_config();
                    c.briefing = st.draft.briefing.clone();
                    c
                }
            };
            let key = (rev, briefing_hash(&cfg.briefing));
            if st.preview_key == Some(key) && st.preview_rgb.is_some() {
                return;
            }
            let cache_key = (rev, framing_hash(&cfg.briefing));
            if let Some((ck, cache, ov)) = self.minimap_terrain_cache.as_ref()
                && *ck == cache_key
            {
                let rendered = render_minimap_from_cache(
                    cache,
                    sess.map(),
                    ov,
                    MINIMAP_PREVIEW_SIZE_PX,
                    &cfg.briefing,
                );
                store_preview_result(st, key, ov.clone(), rendered);
                None
            } else {
                let overview = compute_minimap_overview_for_config(sess.map(), &cfg);
                Some((key, cache_key, sess.map().clone(), overview, cfg.briefing))
            }
        };
        if let Some((key, cache_key, map, overview, briefing)) = rebuild {
            let cache = build_minimap_terrain_cache(&map, &overview);
            let rendered = render_minimap_from_cache(
                &cache,
                &map,
                &overview,
                MINIMAP_PREVIEW_SIZE_PX,
                &briefing,
            );
            store_preview_result(
                &mut self.ui_state.studio_42b.release_63a,
                key,
                overview.clone(),
                rendered,
            );
            self.minimap_terrain_cache = Some((cache_key, cache, overview));
        }
    }

    fn log_63a(&mut self, de_msg: String, en_msg: String) {
        self.ui_state
            .compile_log
            .push(if self.ui_state.lang == Lang::De {
                de_msg
            } else {
                en_msg
            });
    }

    fn fail_63a(&mut self, tag: &str, err: impl std::fmt::Display) {
        self.ui_state.compile_log.push(format!("{tag}: {err}"));
        self.open_log_shelf();
    }
}

fn store_preview_result(
    st: &mut Release63aState,
    key: (u64, u64),
    overview: MinimapOverview,
    rendered: omni_session::MinimapRenderResult,
) {
    st.preview_bounds_label = format!(
        "X: {:.0}..{:.0}\nY: {:.0}..{:.0}",
        overview.min_bounds_x, overview.max_bounds_x, overview.max_bounds_y, overview.min_bounds_y
    );
    st.preview_sector_px = overview.sector_width;
    st.preview_overview = Some(overview);
    st.preview_tunnel_cells = rendered.tunnel_cells;
    st.preview_excluded_skybox = rendered.excluded_skybox_blocks;
    st.preview_rgb = Some((rendered.size_px, rendered.rgb8));
    st.preview_key = Some(key);
    st.preview_dirty_tex = true;
}

fn refresh_compiled_bsp_flag(sess: &Session, st: &mut Release63aState) {
    let proj_dir = sess.project_dir().map(Path::to_path_buf);
    let safe_name = sanitize_map_name(&st.draft.map_name);
    let key = (proj_dir.clone(), safe_name.clone());
    if st.bsp_check_key.as_ref() != Some(&key) {
        st.compiled_bsp_found = proj_dir
            .as_deref()
            .and_then(|d| find_compiled_bsp(d, &safe_name))
            .is_some();
        st.bsp_check_key = Some(key);
    }
}

fn find_compiled_bsp(project_dir: &Path, map_name: &str) -> Option<PathBuf> {
    for rel in [
        format!("build/{map_name}.bsp"),
        format!("maps/{map_name}.bsp"),
    ] {
        let cand = project_dir.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}
