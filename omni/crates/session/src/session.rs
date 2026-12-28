use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use omni_commands::{Command, History};
use omni_map::Map;
use omni_source::PortalFile;
use serde_json::Value;

use crate::autosave::{AutosaveConfig, AutosaveSnapshot, AutosaveWorker};
use crate::build_order::split_plan_commands;
use crate::chalk_81::{
    ChalkMarker, ChalkOp, is_chalk_value, parse_chalk_ops, validate_chalk_batch,
};
use crate::compile_delta::CompileDeltaRecord;
use crate::empires::LeakSummary;
use crate::error::SessionError;
use crate::facade::{ApplySummary, extract_raw_command_items, parse_indexed_commands};
use crate::instances::InstanceEditFrame;
use crate::lock::{OwnerInfo, OwnerLock};
use crate::storage::{ProjectMetadata, SavedFilesChecksum, clamp_target_players};
use crate::user_prefabs::{BookmarkRebaseSync, CameraBookmark, translate_camera_bookmarks};

/// Active map editing session owning map history, selection, visibility, project lock, and autosave worker.
pub struct Session {
    pub(crate) project_dir: Option<PathBuf>,
    pub(crate) metadata: ProjectMetadata,
    pub(crate) history: History,
    pub(crate) selection: BTreeSet<String>,
    pub(crate) hidden_ids: BTreeSet<String>,
    pub(crate) last_leak: Option<LeakSummary>,
    pub(crate) compile_delta: Option<CompileDeltaRecord>,
    pub(crate) last_portals: Option<PortalFile>,
    pub(crate) portal_gen: u64,
    pub(crate) source_vmf: Option<PathBuf>,
    pub(crate) dirty: bool,
    pub(crate) recovered_from_autosave: bool,
    pub(crate) saved_checksum: Option<SavedFilesChecksum>,
    pub(crate) autosave_config: AutosaveConfig,
    pub(crate) autosave_gen: u64,
    pub(crate) revision: u64,
    pub(crate) instance_stack: Vec<InstanceEditFrame>,
    pub(crate) instance_root: OnceLock<PathBuf>,
    pub(crate) instance_gen: u64,
    pub(crate) camera_bookmarks: Vec<CameraBookmark>,
    pub(crate) bookmark_rebase_sync: BookmarkRebaseSync,
    pub(crate) pending_viewport_rebase_delta: Option<[f64; 3]>,
    pub(crate) chalk_markers: Vec<ChalkMarker>,
    pub(crate) chalk_next_seq: u64,
    pub(crate) owner_ipc_endpoint: Option<String>,
    pub(crate) owner_is_headless: bool,
    pub(crate) lock: Option<OwnerLock>,
    pub(crate) autosave: Option<AutosaveWorker>,
}

impl Session {
    /// Creates a new unsaved in-memory session with an empty map.
    pub fn new_in_memory() -> Self {
        crate::asset_global::global_asset_catalog().set_project_custom_asset_root(None);
        Self::from_initial_map(Map::new(), ProjectMetadata::default(), false)
    }

    pub(crate) fn from_initial_map(map: Map, metadata: ProjectMetadata, dirty: bool) -> Self {
        Self {
            project_dir: None,
            metadata,
            history: History::new(map),
            selection: BTreeSet::new(),
            hidden_ids: BTreeSet::new(),
            last_leak: None,
            compile_delta: None,
            last_portals: None,
            portal_gen: 0,
            source_vmf: None,
            dirty,
            recovered_from_autosave: false,
            saved_checksum: None,
            autosave_config: AutosaveConfig::default(),
            autosave_gen: 0,
            revision: 1,
            instance_stack: Vec::new(),
            instance_root: OnceLock::new(),
            instance_gen: 0,
            camera_bookmarks: Vec::new(),
            bookmark_rebase_sync: BookmarkRebaseSync::default(),
            pending_viewport_rebase_delta: None,
            chalk_markers: Vec::new(),
            chalk_next_seq: 1,
            owner_ipc_endpoint: None,
            owner_is_headless: false,
            lock: None,
            autosave: None,
        }
    }

    /// Creates and saves a new `.mapire` project directory, acquiring the single-owner lock
    /// and starting the background autosave worker.
    pub fn new_in(project_dir: impl AsRef<Path>) -> Result<Self, SessionError> {
        Self::new_in_with_config(project_dir, AutosaveConfig::default())
    }

    /// Like `new_in`, with custom autosave timing (useful for tests).
    pub fn new_in_with_config(
        project_dir: impl AsRef<Path>,
        autosave_config: AutosaveConfig,
    ) -> Result<Self, SessionError> {
        let mut session = Self::new_in_memory();
        session.autosave_config = autosave_config;
        session.save_as(project_dir)?;
        Ok(session)
    }

    /// Imports a `.vmf` file and saves it as a new `.mapire` project directory without modifying
    /// the original `.vmf`.
    pub fn import_vmf_into(
        vmf_path: impl AsRef<Path>,
        project_dir: impl AsRef<Path>,
    ) -> Result<Self, SessionError> {
        let mut session = Self::import_vmf(vmf_path)?;
        session.save_as(project_dir)?;
        Ok(session)
    }

    /// Publishes the active IPC endpoint onto `owner.lock` / `owner.json` (and remembers it for
    /// subsequent `save_as` calls on in-memory sessions).
    pub fn set_owner_ipc_endpoint(
        &mut self,
        ipc_endpoint: Option<String>,
        is_headless_agent: bool,
    ) -> Result<(), SessionError> {
        self.owner_ipc_endpoint = ipc_endpoint.clone();
        self.owner_is_headless = is_headless_agent;
        if let Some(lock) = &mut self.lock {
            lock.set_ipc_endpoint(ipc_endpoint, is_headless_agent)?;
        }
        Ok(())
    }

    /// Returns `(ipc_endpoint, is_headless_agent)` configured for this session owner.
    pub fn owner_ipc(&self) -> (Option<String>, bool) {
        (self.owner_ipc_endpoint.clone(), self.owner_is_headless)
    }

    /// Applies an atomic command batch (1 undo step), updates selection, and schedules autosave.
    pub fn apply(&mut self, commands: &[Command]) -> Result<ApplySummary, SessionError> {
        let prev_comment = crate::release_ops::world_comment(self.history.map());
        let (next_history, outcome) = self.history.apply(commands)?;
        self.history = next_history;
        let bm_delta = self.bookmark_rebase_sync.apply_for_commands(commands);
        if !self.is_editing_instance() {
            translate_camera_bookmarks(
                self.project_dir.as_deref(),
                &mut self.camera_bookmarks,
                bm_delta,
            );
            if bm_delta[0].abs() + bm_delta[1].abs() + bm_delta[2].abs() > 1e-12 {
                let prev = self.pending_viewport_rebase_delta.unwrap_or([0.0; 3]);
                let next = [
                    prev[0] + bm_delta[0],
                    prev[1] + bm_delta[1],
                    prev[2] + bm_delta[2],
                ];
                self.pending_viewport_rebase_delta =
                    (next[0].abs() + next[1].abs() + next[2].abs() >= 1e-12).then_some(next);
            }
        }
        self.metadata.sync_from_map(self.history.map());
        if outcome.undone > 0 || outcome.redone > 0 {
            let next_comment = crate::release_ops::world_comment(self.history.map());
            if next_comment != prev_comment {
                self.metadata.release.map_name = next_comment
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(omni_source::sanitize_map_name)
                    .unwrap_or_default();
            }
        }
        self.prune_selection();
        if outcome.undone == 0
            && outcome.redone == 0
            && commands.iter().any(|c| {
                matches!(
                    c,
                    Command::PlaceMprefab(_) | Command::ReplaceBlockoutWithMprefab(_)
                )
            })
            && let Some(prop_id) = outcome.created_ids.iter().rev().find(|id| {
                self.history.map().entities.iter().any(|e| {
                    &e.id == *id
                        && e.properties
                            .get(omni_commands::MPREFAB_ROLE_KEY)
                            .is_some_and(|r| r == omni_commands::MPREFAB_ROLE_PROP)
                })
            })
        {
            self.selection.clear();
            self.selection.insert(prop_id.clone());
        } else if outcome.undone == 0
            && outcome.redone == 0
            && commands
                .iter()
                .any(|c| matches!(c, Command::BakeBrushesToProp(_)))
            && let Some(prop_id) = outcome.created_ids.iter().rev().find(|id| {
                self.history.map().entities.iter().any(|e| {
                    &e.id == *id && e.properties.contains_key(omni_commands::PROPPER_ID_KEY)
                })
            })
        {
            self.selection.clear();
            self.selection.insert(prop_id.clone());
        } else if outcome.undone == 0
            && outcome.redone == 0
            && commands
                .iter()
                .any(|c| matches!(c, Command::UnbakePropToBrushes(_)))
        {
            let restored: BTreeSet<String> = outcome
                .created_ids
                .iter()
                .filter(|id| self.history.map().blocks.iter().any(|b| &b.id == *id))
                .cloned()
                .collect();
            if !restored.is_empty() {
                self.selection = restored;
            }
        }
        if !commands.is_empty() {
            self.dirty = true;
            self.bump_revision();
            self.schedule_autosave(true);
        }

        Ok(ApplySummary {
            created_ids: outcome.created_ids,
            modified_ids: outcome.modified_ids,
            deleted_ids: outcome.deleted_ids,
            undone: outcome.undone,
            redone: outcome.redone,
            undo_depth: self.history.undo_len(),
            redo_depth: self.history.redo_len(),
            selection: self.selection(),
        })
    }

    /// Parses a JSON command batch and applies map commands (1 undo step) plus optional `"cmd": "chalk"` ops.
    pub fn apply_json(&mut self, commands_json: &Value) -> Result<ApplySummary, SessionError> {
        let (plan_edits, commands_json) = split_plan_commands(commands_json)?;
        let raw_items = extract_raw_command_items(&commands_json)?;
        let mut raw_chalk = Vec::new();
        let mut raw_map = Vec::new();
        for (idx, item) in raw_items.into_iter().enumerate() {
            if is_chalk_value(item) {
                raw_chalk.push((idx, item));
            } else {
                raw_map.push((idx, item));
            }
        }
        let chalk_ops = parse_chalk_ops(&raw_chalk)?;
        validate_chalk_batch(&self.chalk_markers, &chalk_ops)?;
        let map_commands = parse_indexed_commands(&raw_map)?;

        let mut summary = if map_commands.is_empty() {
            ApplySummary {
                created_ids: Vec::new(),
                modified_ids: Vec::new(),
                deleted_ids: Vec::new(),
                undone: 0,
                redone: 0,
                undo_depth: self.history.undo_len(),
                redo_depth: self.history.redo_len(),
                selection: self.selection(),
            }
        } else {
            self.apply(&map_commands)?
        };

        for op in chalk_ops {
            match op {
                ChalkOp::Add {
                    author,
                    kind,
                    pos,
                    end_pos,
                    label,
                    color,
                } => {
                    let created =
                        self.add_chalk_marker(author, kind, pos, end_pos, label, color)?;
                    summary.created_ids.push(created.id);
                }
                ChalkOp::Remove { id } => {
                    let target = id.trim().to_owned();
                    if self.remove_chalk_marker(&target) {
                        summary.deleted_ids.push(target);
                    }
                }
                ChalkOp::Clear => {
                    let removed_ids: Vec<String> =
                        self.chalk_markers.iter().map(|m| m.id.clone()).collect();
                    if self.clear_chalk_markers() > 0 {
                        summary.deleted_ids.extend(removed_ids);
                    }
                }
            }
        }
        for edit in plan_edits {
            self.edit_map_plan(edit);
        }
        Ok(summary)
    }

    pub fn undo(&mut self) -> Result<ApplySummary, SessionError> {
        self.apply(&[Command::Undo { steps: 1 }])
    }

    pub fn redo(&mut self) -> Result<ApplySummary, SessionError> {
        self.apply(&[Command::Redo { steps: 1 }])
    }

    /// Drains any accumulated viewport rebase delta queued by `RebaseMap`, `Undo`, or `Redo`.
    pub fn take_pending_viewport_rebase_delta(&mut self) -> Option<[f64; 3]> {
        self.pending_viewport_rebase_delta.take()
    }

    /// Monotonic O(1) session state counter bumped on every map, selection, visibility, leak, or metadata change.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Puts `map` in place of the open one without an undo step, for projects that are being made.
    pub(crate) fn replace_map(&mut self, map: Map) {
        self.metadata.sync_from_map(&map);
        self.history = History::new(map);
        self.dirty = true;
        self.bump_revision();
    }

    pub(crate) fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn map(&self) -> &Map {
        self.history.map()
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    pub fn metadata(&self) -> &ProjectMetadata {
        &self.metadata
    }

    pub fn metadata_mut(&mut self) -> &mut ProjectMetadata {
        self.dirty = true;
        self.bump_revision();
        &mut self.metadata
    }

    /// Returns the target player count (`2..=64`, default `64`) used for Empires edict/vehicle budgets.
    pub fn target_players(&self) -> u32 {
        clamp_target_players(self.metadata.target_players)
    }

    /// Updates target player count (clamped `2..=64`), marks the session dirty, and schedules autosave.
    pub fn set_target_players(&mut self, players: u32) {
        let clamped = clamp_target_players(players);
        if self.metadata.target_players != clamped {
            self.metadata.target_players = clamped;
            self.dirty = true;
            self.bump_revision();
            self.schedule_autosave(true);
        }
    }

    pub fn project_dir(&self) -> Option<&Path> {
        self.project_dir.as_deref()
    }

    pub fn source_vmf(&self) -> Option<&Path> {
        self.source_vmf.as_deref()
    }

    pub fn owner_info(&self) -> Option<&OwnerInfo> {
        self.lock.as_ref().map(OwnerLock::info)
    }

    pub fn dirty(&self) -> bool {
        self.dirty
    }

    pub fn recovered_from_autosave(&self) -> bool {
        self.recovered_from_autosave
    }

    pub fn selection(&self) -> Vec<String> {
        self.selection.iter().cloned().collect()
    }

    pub fn set_selection(&mut self, ids: impl IntoIterator<Item = String>) {
        let next: BTreeSet<String> = ids.into_iter().collect();
        if next != self.selection {
            self.selection = next;
            self.prune_selection();
            self.bump_revision();
        }
    }

    pub fn selection_set(&self) -> &BTreeSet<String> {
        &self.selection
    }

    pub fn hidden_ids(&self) -> &BTreeSet<String> {
        &self.hidden_ids
    }

    pub fn hide_selection(&mut self) {
        let taken = std::mem::take(&mut self.selection);
        if !taken.is_empty() {
            for id in taken {
                self.hidden_ids.insert(id);
            }
            self.bump_revision();
        }
    }

    pub fn isolate_selection(&mut self) {
        if self.selection.is_empty() {
            return;
        }
        let map = self.history.map();
        let mut hidden = BTreeSet::new();
        for b in &map.blocks {
            if !self.selection.contains(&b.id) {
                hidden.insert(b.id.clone());
            }
        }
        for e in &map.entities {
            if !self.selection.contains(&e.id) {
                hidden.insert(e.id.clone());
            }
        }
        if self.hidden_ids != hidden {
            self.hidden_ids = hidden;
            self.bump_revision();
        }
    }

    pub fn unhide_all(&mut self) {
        if !self.hidden_ids.is_empty() {
            self.hidden_ids.clear();
            self.bump_revision();
        }
    }

    pub fn last_leak(&self) -> Option<&LeakSummary> {
        self.last_leak.as_ref()
    }

    pub fn clear_leak(&mut self) {
        if self.last_leak.take().is_some() {
            self.bump_revision();
        }
    }

    pub(crate) fn set_last_leak(&mut self, leak: Option<LeakSummary>) {
        if self.last_leak != leak {
            self.last_leak = leak;
            self.bump_revision();
        }
    }

    /// Blocks until any scheduled background autosave has been written and synced to disk.
    pub fn flush_autosave(&self) -> Result<(), SessionError> {
        match &self.autosave {
            Some(worker) => worker.flush(),
            None => Ok(()),
        }
    }

    pub(crate) fn schedule_autosave(&mut self, dirty_since_save: bool) {
        if self.is_editing_instance() {
            return;
        }
        let Some(worker) = &self.autosave else {
            return;
        };
        self.autosave_gen += 1;
        worker.schedule(AutosaveSnapshot {
            generation: self.autosave_gen,
            metadata: self.metadata.clone(),
            history: self.history.clone(),
            dirty_since_save,
            baseline_checksum: self.saved_checksum.clone(),
        });
    }

    fn prune_selection(&mut self) {
        let map = self.history.map();
        let exists = |id: &String| {
            map.blocks.iter().any(|b| &b.id == id) || map.entities.iter().any(|e| &e.id == id)
        };
        self.selection.retain(exists);
        self.hidden_ids.retain(exists);
    }
}
