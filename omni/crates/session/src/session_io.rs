//! Project creation, open, VMF import/export, handover, and atomic save operations for [`Session`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use omni_commands::History;
use omni_source::{read_vmf, write_vmf};

use crate::assets_71a_migrate::{copy_vmf_companions, vmf_companion_root};
use crate::atomic::canonicalize_for_compare;
use crate::autosave::{AutosaveConfig, AutosaveWorker, clear_autosave, load_valid_autosave};
use crate::chalk_81::{load_chalk_markers, persist_chalk_markers, remove_chalk_file};
use crate::compile_delta::load_compile_delta_and_portals;
use crate::error::SessionError;
use crate::instances_support::copy_referenced_instances;
use crate::lock::OwnerLock;
use crate::session::Session;
use crate::storage::{ProjectMetadata, read_project_files, write_project_files};
use crate::user_prefabs::{BookmarkRebaseSync, load_camera_bookmarks, persist_camera_bookmarks};

impl Session {
    /// Opens an existing `.mapire` project directory, acquiring the single-owner lock,
    /// recovering any newer valid autosave generation, and starting the autosave worker.
    pub fn open(project_dir: impl AsRef<Path>) -> Result<Self, SessionError> {
        Self::open_with_config(project_dir, AutosaveConfig::default())
    }

    /// Opens `project_dir` into `self`, safely releasing our own lock first when reloading the
    /// project directory that `self` already holds open (preventing same-PID self-lock errors).
    pub fn open_into(&mut self, project_dir: impl AsRef<Path>) -> Result<(), SessionError> {
        let target = project_dir.as_ref();
        let same_dir = self
            .project_dir
            .as_deref()
            .is_some_and(|cur| canonicalize_for_compare(cur) == canonicalize_for_compare(target));
        if same_dir {
            // Validate project files while still holding our lock before releasing it.
            let _ = read_project_files(target)?;
            let cfg = self.autosave_config;
            let _ = self.autosave.take();
            let _ = self.lock.take();
            *self = Self::open_with_config(target, cfg)?;
        } else {
            *self = Self::open(target)?;
        }
        Ok(())
    }

    /// Opens an existing `.mapire` project directory with custom autosave timing.
    pub fn open_with_config(
        project_dir: impl AsRef<Path>,
        autosave_config: AutosaveConfig,
    ) -> Result<Self, SessionError> {
        let dir = project_dir.as_ref().to_path_buf();
        // The lock creates its folder, so a mistyped path would leave an empty project behind.
        if !dir.is_dir() {
            read_project_files(&dir)?;
        }
        let lock = OwnerLock::acquire(&dir)?;
        let loaded = read_project_files(&dir)?;

        let mut metadata = loaded.metadata;
        let mut history = loaded
            .history
            .unwrap_or_else(|| History::new(loaded.map.clone()));
        let mut dirty = false;
        let mut recovered_from_autosave = false;
        let mut autosave_gen = 0u64;

        if let Some(recovered) = load_valid_autosave(&dir) {
            autosave_gen = recovered.generation;
            let baseline_matches = recovered.baseline_checksum.as_ref() == Some(&loaded.checksum);
            if recovered.dirty_since_save && baseline_matches {
                metadata = recovered.metadata;
                history = recovered.history;
                dirty = true;
                recovered_from_autosave = true;
            }
        }

        // Legacy `.mapire` projects imported before VMF ID separation can contain a world block
        // and an entity with the same numeric `id` (e.g. terrain tile `184` and lamppost `184`),
        // causing viewport selection, inspector, and edits on the entity to hit the block instead.
        // Deduplicate deterministically on open while preserving `vmf_entity_id`/`vmf_solid_id`.
        if history.map().has_duplicate_ids() {
            let mut separated = history.map().clone();
            separated.separate_duplicate_ids();
            history = History::new(separated);
        }

        metadata.sync_from_map(history.map());
        let (compile_delta, last_portals, portal_gen) = load_compile_delta_and_portals(&dir);
        let camera_bookmarks = load_camera_bookmarks(&dir);
        let (chalk_markers, chalk_next_seq) = load_chalk_markers(&dir);
        let source_vmf = metadata.imported_vmf.as_deref().map(PathBuf::from);
        let autosave = AutosaveWorker::start(dir.clone(), autosave_config)?;
        if dir.join("materials").join("skybox").is_dir() {
            crate::asset_global::global_asset_catalog().register_custom_skybox_root(dir.clone());
        }
        let omni_assets = dir.join(".omni_assets").join("game");
        crate::asset_global::global_asset_catalog()
            .set_project_custom_asset_root(omni_assets.is_dir().then_some(omni_assets));

        Ok(Self {
            project_dir: Some(dir),
            metadata,
            history,
            selection: BTreeSet::new(),
            hidden_ids: BTreeSet::new(),
            last_leak: None,
            compile_delta,
            last_portals,
            portal_gen,
            source_vmf,
            dirty,
            recovered_from_autosave,
            saved_checksum: Some(loaded.checksum),
            autosave_config,
            autosave_gen,
            revision: 1,
            instance_stack: Vec::new(),
            instance_root: OnceLock::new(),
            instance_gen: 0,
            camera_bookmarks,
            bookmark_rebase_sync: BookmarkRebaseSync::default(),
            pending_viewport_rebase_delta: None,
            chalk_markers,
            chalk_next_seq,
            owner_ipc_endpoint: None,
            owner_is_headless: false,
            lock: Some(lock),
            autosave: Some(autosave),
        })
    }

    /// Imports a `.vmf` file into an unsaved in-memory session without touching the original `.vmf`.
    pub fn import_vmf(vmf_path: impl AsRef<Path>) -> Result<Self, SessionError> {
        let path = vmf_path.as_ref();
        let map = read_vmf(path)?;
        crate::asset_global::global_asset_catalog()
            .set_project_custom_asset_root(vmf_companion_root(path));
        let canonical = canonicalize_for_compare(path);
        let mut metadata = ProjectMetadata {
            imported_vmf: Some(canonical.to_string_lossy().into_owned()),
            ..ProjectMetadata::default()
        };
        metadata.sync_from_map(&map);
        Ok(Self {
            project_dir: None,
            metadata,
            history: History::new(map),
            selection: BTreeSet::new(),
            hidden_ids: BTreeSet::new(),
            last_leak: None,
            compile_delta: None,
            last_portals: None,
            portal_gen: 0,
            source_vmf: Some(canonical),
            dirty: true,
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
        })
    }

    /// Saves the current map and metadata atomically to the active `.mapire` project directory.
    pub fn save(&mut self) -> Result<(), SessionError> {
        if self.is_editing_instance() {
            return Err(SessionError::InvalidConfig(
                "cannot save main project while editing a func_instance; exit instance edit first"
                    .to_owned(),
            ));
        }
        let Some(dir) = self.project_dir.clone() else {
            return Err(SessionError::NoProjectPath);
        };
        self.save_to_locked_dir(&dir)
    }

    /// Saves the session to a (possibly new) `.mapire` directory, acquiring its lock and starting
    /// its background autosave worker if switching directories.
    pub fn save_as(&mut self, dir: impl AsRef<Path>) -> Result<(), SessionError> {
        if self.is_editing_instance() {
            return Err(SessionError::InvalidConfig(
                "cannot save main project while editing a func_instance; exit instance edit first"
                    .to_owned(),
            ));
        }
        let target_dir = dir.as_ref().to_path_buf();
        let switching = self.project_dir.as_deref().is_none_or(|cur| {
            canonicalize_for_compare(cur) != canonicalize_for_compare(&target_dir)
        });

        if switching {
            let old_base = self.resolve_instance_base_dir();
            let mut new_lock = OwnerLock::acquire(&target_dir)?;
            if self.owner_ipc_endpoint.is_some() || self.owner_is_headless {
                let _ = new_lock
                    .set_ipc_endpoint(self.owner_ipc_endpoint.clone(), self.owner_is_headless);
            }
            let checksum = write_project_files(&target_dir, &self.metadata, &self.history)?;
            copy_referenced_instances(self.history.map(), &old_base, &target_dir)?;
            let _ = crate::world_landscape::ensure_synthesized_materials_written(
                self.history.map(),
                &target_dir,
            )?;
            let _ = crate::assets_71a_migrate::migrate_custom_assets_on_save_as(
                self.history.map(),
                self.project_dir.as_deref(),
                &target_dir,
            )?;
            if self.project_dir.is_none()
                && let Some(vmf) = &self.source_vmf
            {
                copy_vmf_companions(self.history.map(), vmf, &target_dir)?;
            }
            let omni_assets = target_dir.join(".omni_assets").join("game");
            crate::asset_global::global_asset_catalog()
                .set_project_custom_asset_root(omni_assets.is_dir().then_some(omni_assets));
            if !self.camera_bookmarks.is_empty() {
                persist_camera_bookmarks(Some(&target_dir), &self.camera_bookmarks);
            }
            if !self.chalk_markers.is_empty() {
                persist_chalk_markers(Some(&target_dir), &self.chalk_markers, self.chalk_next_seq)?;
            } else {
                remove_chalk_file(&target_dir)?;
            }
            let new_worker = AutosaveWorker::start(target_dir.clone(), self.autosave_config)?;

            self.autosave = Some(new_worker);
            self.lock = Some(new_lock);
            self.project_dir = Some(target_dir);
            self.saved_checksum = Some(checksum);
            self.dirty = false;
            self.recovered_from_autosave = false;
            self.bump_revision();
            Ok(())
        } else {
            self.save_to_locked_dir(&target_dir)
        }
    }

    /// Exports the current map to a `.vmf` file, refusing to overwrite an imported source `.vmf`.
    /// When the export directory differs from the session's instance base directory, referenced
    /// relative `func_instance` `.vmf` files are copied alongside the exported VMF atomically.
    pub fn export_vmf(&self, out_path: impl AsRef<Path>) -> Result<(), SessionError> {
        self.export_vmf_map(self.history.map(), out_path)
    }

    /// Exports an explicit `map` snapshot (e.g. with non-destructive compile-time lightmap tiering)
    /// while preserving the non-destructive source-VMF guard and copying referenced `func_instance`s.
    pub(crate) fn export_vmf_map(
        &self,
        map: &omni_map::Map,
        out_path: impl AsRef<Path>,
    ) -> Result<(), SessionError> {
        if self.is_editing_instance() {
            return Err(SessionError::InvalidConfig(
                "cannot export main VMF while editing a func_instance; exit instance edit first"
                    .to_owned(),
            ));
        }
        let target = out_path.as_ref();
        let target_canon = canonicalize_for_compare(target);

        if let Some(src) = &self.source_vmf
            && canonicalize_for_compare(src) == target_canon
        {
            return Err(SessionError::NonDestructiveVmfGuard {
                path: target.to_path_buf(),
            });
        }
        if let Some(imported) = &self.metadata.imported_vmf
            && canonicalize_for_compare(Path::new(imported)) == target_canon
        {
            return Err(SessionError::NonDestructiveVmfGuard {
                path: target.to_path_buf(),
            });
        }

        write_vmf(map, target)?;
        let out_dir = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let base_dir = self.resolve_instance_base_dir();
        copy_referenced_instances(map, &base_dir, out_dir)?;
        Ok(())
    }

    fn save_to_locked_dir(&mut self, dir: &Path) -> Result<(), SessionError> {
        if let Some(worker) = &self.autosave {
            worker.discard_pending();
        }
        let checksum = write_project_files(dir, &self.metadata, &self.history)?;
        let _ =
            crate::world_landscape::ensure_synthesized_materials_written(self.history.map(), dir)?;
        let omni_assets = dir.join(".omni_assets").join("game");
        crate::asset_global::global_asset_catalog()
            .set_project_custom_asset_root(omni_assets.is_dir().then_some(omni_assets));
        clear_autosave(dir);
        self.saved_checksum = Some(checksum);
        self.dirty = false;
        self.recovered_from_autosave = false;
        self.bump_revision();
        Ok(())
    }
}
