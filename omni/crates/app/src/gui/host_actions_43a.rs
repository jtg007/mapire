//! Paket 4.3a action handlers (`Paste Special`, `func_instance`, User Prefabs, Camera Bookmarks,
//! Z-Cutaway, RMB+Wheel Fly Speed, Short-RMB Context Menu, Keymap Profiles) on [`StudioHost`].

use std::f64::consts::PI;
use std::path::Path;
use std::time::{Duration, Instant};

use glam::DVec3;
use omni_session::{CameraBookmark, Command, Session};
use omni_view::{OverlayState, ViewKind, snap_to_grid};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::compute_map_bounds;
use crate::gui::state::PaneKind;
use crate::gui::studio_43a_state::{
    ContextMenuState, MAX_FLY_SPEED_HU_S, MIN_FLY_SPEED_HU_S, UiAction43a,
};
use crate::gui::workspace_host::StudioHost;

const MAX_PITCH_RAD: f64 = 89.0 * (PI / 180.0);
const FLY_SPEED_STEP_FACTOR: f64 = 1.22;
const FLY_HUD_DURATION: Duration = Duration::from_millis(1500);

impl StudioHost {
    /// Returns the active RMB camera fly speed in Hammer Units per second.
    pub const fn fly_speed_hu_s(&self) -> f64 {
        self.ui_state.studio_43a.fly_speed_hu_s
    }

    /// Scales camera fly speed smoothly by `1.22` per scroll step, clamped `[64, 8192]`.
    pub fn adjust_fly_speed(&mut self, steps: f64) {
        if !steps.is_finite() || steps == 0.0 {
            return;
        }
        let mag = steps.abs();
        let whole = mag.floor() as usize;
        let frac = mag - whole as f64;
        let mut next = self.ui_state.studio_43a.fly_speed_hu_s;
        for _ in 0..whole.min(256) {
            next = if steps > 0.0 {
                (next * FLY_SPEED_STEP_FACTOR).min(MAX_FLY_SPEED_HU_S)
            } else {
                (next / FLY_SPEED_STEP_FACTOR).max(MIN_FLY_SPEED_HU_S)
            };
            if (steps > 0.0 && next >= MAX_FLY_SPEED_HU_S)
                || (steps < 0.0 && next <= MIN_FLY_SPEED_HU_S)
            {
                break;
            }
        }
        if frac > 0.0 {
            let f = 1.0 + (FLY_SPEED_STEP_FACTOR - 1.0) * frac;
            next = if steps > 0.0 { next * f } else { next / f };
        }
        self.ui_state.studio_43a.fly_speed_hu_s =
            next.clamp(MIN_FLY_SPEED_HU_S, MAX_FLY_SPEED_HU_S);
        self.ui_state.studio_43a.fly_speed_hud_until = Some(Instant::now() + FLY_HUD_DURATION);
    }

    /// Adjusts the horizontal Z-Cutaway plane (`Alt+Wheel`) by `grid_size` HU per step.
    /// Initializes from selection/map ceiling on first tick and clears above `map_max_z + 256`.
    pub fn adjust_z_cutaway(&mut self, steps: f64) {
        if !steps.is_finite() || steps == 0.0 {
            return;
        }
        let grid = f64::from(self.ui_state.grid_size.max(1));
        let (sel_max_z, map_max_z) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let sel_max = crate::gui::tools_helpers::selection_bounds(&sess).map(|b| b.max.z);
            let map_max = compute_map_bounds(sess.map()).max.z;
            (sel_max, map_max)
        };
        let ceiling = sel_max_z.unwrap_or(map_max_z);
        let cur = self.ui_state.studio_43a.z_cutaway_max.unwrap_or(ceiling);
        let next = cur + steps * grid;
        self.ui_state.studio_43a.z_cutaway_max = if next > map_max_z + 256.0 {
            None
        } else {
            Some(next)
        };
        self.bump_scene();
    }

    /// Opens the non-modal short-RMB viewport context menu at `screen_pos`.
    pub fn open_context_menu(&mut self, screen_pos: egui::Pos2) {
        if self.try_chalk_rmb_remove(screen_pos) {
            return;
        }
        self.dismiss_conflicting_43a_overlays(false, false, true);
        self.ui_state.studio_43a.context_menu = Some(ContextMenuState { screen_pos });
    }

    /// Syncs `OverlayState` with `z_cutaway_max` and revision+gen cached `func_instance` edges.
    pub(crate) fn sync_43a_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        overlays.z_cutaway_max = self.ui_state.studio_43a.z_cutaway_max;
        let key = (sess.revision(), sess.instance_gen());
        if self.ui_state.studio_43a.instance_edge_cache_key != Some(key) {
            self.ui_state.studio_43a.instance_edge_cache = sess.collect_instance_preview_edges();
            self.ui_state.studio_43a.instance_edge_cache_key = Some(key);
        }
        overlays.instance_preview_edges = self.ui_state.studio_43a.instance_edge_cache.clone();
    }

    /// Dispatches `UiAction::Action43a(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_43a(&mut self, action: &UiAction) -> bool {
        let UiAction::Action43a(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction43a::SetKeymapProfile(profile) => {
                self.ui_state.studio_43a.keymap_profile = profile;
                let de = self.ui_state.lang == Lang::De;
                let msg = if de {
                    format!("Tastenprofil: {}", profile.label())
                } else {
                    format!("Keymap profile: {}", profile.label())
                };
                self.ui_state.compile_log.push(msg);
            }
            UiAction43a::OpenPasteSpecial => {
                self.dismiss_conflicting_43a_overlays(true, false, false);
                self.ui_state.studio_43a.paste_special_open = true;
            }
            UiAction43a::ApplyPasteSpecial => self.exec_apply_paste_special(),
            UiAction43a::ClearZCutaway => {
                self.ui_state.studio_43a.z_cutaway_max = None;
                self.bump_scene();
            }
            UiAction43a::SetZCutaway(val) => {
                self.ui_state.studio_43a.z_cutaway_max = val.filter(|z| z.is_finite());
                self.bump_scene();
            }
            UiAction43a::OpenInstancePrompt(mode) => {
                self.dismiss_conflicting_43a_overlays(false, true, false);
                self.ui_state.studio_43a.instance_prompt = Some(mode);
            }
            UiAction43a::ConfirmCreateInstance => self.exec_confirm_create_instance(),
            UiAction43a::EnterInstanceEdit(id) => self.exec_enter_instance_edit(&id),
            UiAction43a::ExitInstanceEdit { save } => self.exec_exit_instance_edit(save),
            UiAction43a::CollapseInstance(id) => self.exec_collapse_instance(&id),
            UiAction43a::ConfirmSavePrefab => self.exec_confirm_save_prefab(),
            UiAction43a::PlaceUserPrefab(path) => self.exec_place_user_prefab(&path),
            UiAction43a::AddCameraBookmark => self.exec_add_camera_bookmark(),
            UiAction43a::JumpCameraBookmark(idx) => self.exec_jump_camera_bookmark(idx),
            UiAction43a::RemoveCameraBookmark(idx) => self.exec_remove_camera_bookmark(idx),
            UiAction43a::RefreshUserPrefabs => {
                self.ui_state.studio_43a.invalidate_user_prefabs_cache();
            }
            UiAction43a::CloseContextMenu => {
                self.ui_state.studio_43a.context_menu = None;
            }
        }
        true
    }

    fn dismiss_conflicting_43a_overlays(
        &mut self,
        keep_paste: bool,
        keep_prompt: bool,
        keep_menu: bool,
    ) {
        if !keep_paste {
            self.ui_state.studio_43a.paste_special_open = false;
        }
        if !keep_prompt {
            self.ui_state.studio_43a.instance_prompt = None;
        }
        if !keep_menu {
            self.ui_state.studio_43a.context_menu = None;
        }
        self.ui_state.show_search = false;
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
    }

    fn exec_apply_paste_special(&mut self) {
        let mode = self.ui_state.studio_43a.paste_draft.to_clone_mode();
        let auto_number_names = self.ui_state.studio_43a.paste_draft.auto_number_names;
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = sess.selection();
        if targets.is_empty() {
            return;
        }
        let cmd = Command::PasteSpecial {
            targets,
            mode,
            auto_number_names,
        };
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                let n = summary.created_ids.len();
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                    self.ui_state.selected_face = None;
                    self.ui_state.selected_sub_block_id = None;
                    self.ui_state.clear_sub_selection();
                }
                self.ui_state.studio_43a.paste_special_open = false;
                self.ui_state
                    .compile_log
                    .push(format!("Paste Special: +{n} clone(s)"));
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("Paste Special: {err}")),
        }
    }

    fn exec_confirm_create_instance(&mut self) {
        let name = self
            .ui_state
            .studio_43a
            .instance_name_draft
            .trim()
            .to_owned();
        if name.is_empty() {
            return;
        }
        let fixup = self.ui_state.studio_43a.instance_fixup_draft;
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.create_func_instance_from_selection(&name, fixup) {
            Ok((ent_id, path)) => {
                self.ui_state.studio_43a.instance_prompt = None;
                self.ui_state.studio_43a.instance_name_draft.clear();
                self.ui_state.studio_43a.instance_edge_cache_key = None;
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.ui_state
                    .compile_log
                    .push(format!("func_instance `{ent_id}` -> {}", path.display()));
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("func_instance: {err}")),
        }
    }

    fn exec_enter_instance_edit(&mut self, entity_id: &str) {
        let bounds = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            match sess.enter_instance_edit(entity_id) {
                Ok(path) => {
                    self.ui_state
                        .compile_log
                        .push(format!("Editing instance: {}", path.display()));
                    self.ui_state.selected_face = None;
                    self.ui_state.selected_sub_block_id = None;
                    self.ui_state.clear_sub_selection();
                    self.ui_state.studio_43a.instance_edge_cache_key = None;
                    Some(compute_map_bounds(sess.map()))
                }
                Err(err) => {
                    self.ui_state
                        .compile_log
                        .push(format!("Instance edit: {err}"));
                    None
                }
            }
        };
        if let Some(b) = bounds {
            self.cameras.frame_all(&b);
            self.bump_camera();
            self.bump_scene();
        }
    }

    fn exec_exit_instance_edit(&mut self, save: bool) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.exit_instance_edit(save) {
            Ok(saved_path) => {
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.ui_state.studio_43a.instance_edge_cache_key = None;
                let msg = match saved_path {
                    Some(p) => format!("Saved instance: {}", p.display()),
                    None => "Discarded instance edits".to_owned(),
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("Exit instance: {err}")),
        }
    }

    fn exec_collapse_instance(&mut self, entity_id: &str) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.collapse_func_instance(entity_id) {
            Ok(summary) => {
                self.ui_state.studio_43a.instance_edge_cache_key = None;
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                    self.ui_state.selected_face = None;
                    self.ui_state.selected_sub_block_id = None;
                    self.ui_state.clear_sub_selection();
                }
                self.ui_state
                    .compile_log
                    .push("Collapsed func_instance".to_owned());
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Collapse: {err}")),
        }
    }

    fn exec_confirm_save_prefab(&mut self) {
        let name = self
            .ui_state
            .studio_43a
            .instance_name_draft
            .trim()
            .to_owned();
        if name.is_empty() {
            return;
        }
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.save_selection_as_prefab(&name, None) {
            Ok(entry) => {
                self.ui_state.studio_43a.instance_prompt = None;
                self.ui_state.studio_43a.instance_name_draft.clear();
                self.ui_state.studio_43a.invalidate_user_prefabs_cache();
                self.ui_state
                    .compile_log
                    .push(format!("Saved prefab `{}`", entry.name));
            }
            Err(err) => self.ui_state.compile_log.push(format!("Prefab: {err}")),
        }
    }

    fn exec_place_user_prefab(&mut self, path: &Path) {
        let cam = *self.cameras.get(self.active_view_kind());
        let raw_origin = if cam.kind == ViewKind::Perspective3D {
            cam.position + cam.basis().0 * 256.0
        } else {
            cam.position
        };
        let grid = f64::from(self.ui_state.grid_size.max(1));
        let origin = snap_to_grid(raw_origin, grid).to_array();
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.place_user_prefab(path, origin, 0.0) {
            Ok(summary) => {
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                    self.ui_state.selected_face = None;
                    self.ui_state.selected_sub_block_id = None;
                    self.ui_state.clear_sub_selection();
                }
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("Place prefab: {err}")),
        }
    }

    fn exec_add_camera_bookmark(&mut self) {
        let cam = *self.cameras.get(ViewKind::Perspective3D);
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let raw_name = self.ui_state.studio_43a.bookmark_name_draft.trim();
        let name = if raw_name.is_empty() {
            format!("Cam {}", sess.camera_bookmarks().len() + 1)
        } else {
            raw_name.to_owned()
        };
        let bm = CameraBookmark {
            name: name.clone(),
            position: cam.position.to_array(),
            yaw_deg: cam.yaw_rad * (180.0 / PI),
            pitch_deg: cam.pitch_rad * (180.0 / PI),
        };
        sess.add_camera_bookmark(bm);
        self.ui_state.studio_43a.bookmark_name_draft.clear();
        self.ui_state
            .compile_log
            .push(format!("Bookmark added: `{name}`"));
    }

    fn exec_jump_camera_bookmark(&mut self, idx: usize) {
        let bm = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.camera_bookmarks().get(idx).cloned()
        };
        if let Some(bm) = bm {
            self.ui_state.active_pane = PaneKind::Perspective3D;
            let cam = self.cameras.get_mut(ViewKind::Perspective3D);
            cam.position = DVec3::from_array(bm.position);
            cam.yaw_rad = bm.yaw_deg * (PI / 180.0);
            cam.pitch_rad = (bm.pitch_deg * (PI / 180.0)).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            self.bump_camera();
        }
    }

    fn exec_remove_camera_bookmark(&mut self, idx: usize) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let _ = sess.remove_camera_bookmark(idx);
    }
}
