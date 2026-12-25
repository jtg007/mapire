//! Asset, guardian, I/O logic, world-generation, play, and MCP facade helpers on [`Session`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use omni_checks::{CheckReport, normalize_structural_grid_hu};
use omni_commands::{
    Command, DynamicLightConversionPreview, History, preview_dynamic_light_conversion,
};
use omni_logic::{IoAuditReport, IoSimResult, audit_io_logic, simulate_io_trigger};
use omni_map::Map;
use omni_source::{
    AtmospherePreset, MinimapOverview, ParticleEntry, SoundCategory, SoundEntry, SoundscapeEntry,
    VbspCheckOptions, VbspCheckResult, check_vmf_seal,
};
use omni_terrain::{ErosionConfig, LandscapeConfig, RoadSpline, ScatterConfig, TerrainGenConfig};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::assets::{FgdClassInfo, FgdClassSummary, SessionTexture};
use crate::assets_audio_vfx::SessionParticleBundle;
use crate::autosave::{AutosaveConfig, AutosaveWorker};
use crate::chalk_81::load_chalk_markers;
use crate::compile_delta::load_compile_delta_and_portals;
use crate::describe::{DescribeKind, DescribeResult, describe_topic};
use crate::empires::{
    LeakSummary, PlayRequest, PlaySummary, PreparedPlayJob, apply_play_outcome, execute_play,
    prepare_play_job,
};
use crate::error::SessionError;
use crate::facade::{
    FindQuery, FindResult, MapOverview, build_overview_with_chalk, run_find_with_chalk,
};
use crate::guardian::{
    AutoFixSummary, apply_suggested_fixes as run_apply_suggested_fixes,
    apply_suggested_fixes_for_players as run_apply_fixes_for_players,
    apply_suggested_fixes_with_grid as run_apply_fixes_with_grid,
    run_checks_cached_with_grid as run_guardian_checks_cached_with_grid,
    run_checks_with_grid as run_guardian_checks_with_grid,
};
use crate::lock::OwnerLock;
use crate::session::Session;
use crate::storage::{ProjectMetadata, SavedFilesChecksum};
use crate::user_prefabs::{BookmarkRebaseSync, load_camera_bookmarks};
use crate::world_landscape::{self, LandscapeInsertSummary};
use crate::world_ops;

/// Complete in-memory session state transferred from a headless `omni mcp` owner to `omni edit`
/// when a user opens the window on an agent-owned project (`BAUPLAN.md` §4 "Ein Besitzer").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHandoverBundle {
    pub project_dir: Option<PathBuf>,
    pub metadata: ProjectMetadata,
    pub history: History,
    pub selection: BTreeSet<String>,
    pub hidden_ids: BTreeSet<String>,
    pub last_leak: Option<LeakSummary>,
    pub source_vmf: Option<PathBuf>,
    pub dirty: bool,
    pub recovered_from_autosave: bool,
    pub saved_checksum: Option<SavedFilesChecksum>,
    pub autosave_gen: u64,
}

impl Session {
    /// Releases the single-owner file lock on this session and exports its full live state
    /// (`Map`, `History`, selection, dirty state) so a newly opened GUI window can take over.
    pub fn release_for_gui_handover(&mut self) -> Result<SessionHandoverBundle, SessionError> {
        if !self.owner_is_headless {
            return Err(SessionError::InvalidConfig(
                "GUI handover is only permitted from a headless MCP owner".to_owned(),
            ));
        }
        if let Some(worker) = self.autosave.take() {
            let _ = worker.flush();
        }
        let bundle = SessionHandoverBundle {
            project_dir: self.project_dir.take(),
            metadata: self.metadata.clone(),
            history: self.history.clone(),
            selection: self.selection.clone(),
            hidden_ids: self.hidden_ids.clone(),
            last_leak: self.last_leak.clone(),
            source_vmf: self.source_vmf.clone(),
            dirty: self.dirty,
            recovered_from_autosave: self.recovered_from_autosave,
            saved_checksum: self.saved_checksum.clone(),
            autosave_gen: self.autosave_gen,
        };
        // Drop OS lock + sidecar immediately so the GUI process can acquire exclusive ownership.
        self.lock = None;
        self.revision = self.revision.wrapping_add(1);
        Ok(bundle)
    }

    /// Adopts a [`SessionHandoverBundle`] exported by a headless MCP agent, acquiring exclusive
    /// single-owner lock and background autosave on its project directory.
    pub fn adopt_handover(bundle: SessionHandoverBundle) -> Result<Self, SessionError> {
        let autosave_config = AutosaveConfig::default();
        let (lock, autosave) = match &bundle.project_dir {
            Some(dir) => {
                let l = OwnerLock::acquire(dir)?;
                let w = AutosaveWorker::start(dir.clone(), autosave_config)?;
                (Some(l), Some(w))
            }
            None => (None, None),
        };
        let (compile_delta, last_portals, portal_gen) = bundle
            .project_dir
            .as_deref()
            .map(load_compile_delta_and_portals)
            .unwrap_or((None, None, 0));
        let camera_bookmarks = bundle
            .project_dir
            .as_deref()
            .map(load_camera_bookmarks)
            .unwrap_or_default();
        let (chalk_markers, chalk_next_seq) = bundle
            .project_dir
            .as_deref()
            .map(load_chalk_markers)
            .unwrap_or((Vec::new(), 1));
        let mut session = Self {
            project_dir: bundle.project_dir,
            metadata: bundle.metadata,
            history: bundle.history,
            selection: bundle.selection,
            hidden_ids: bundle.hidden_ids,
            last_leak: bundle.last_leak,
            compile_delta,
            last_portals,
            portal_gen,
            source_vmf: bundle.source_vmf,
            dirty: bundle.dirty,
            recovered_from_autosave: bundle.recovered_from_autosave,
            saved_checksum: bundle.saved_checksum,
            autosave_config,
            autosave_gen: bundle.autosave_gen,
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
            lock,
            autosave,
        };
        if session.dirty {
            session.schedule_autosave(true);
        }
        Ok(session)
    }

    /// Creates a clean in-memory session seeded by executing `cmds` through `omni-commands` and
    /// adopting the resulting map as the initial undo baseline (`undo_len() == 0`, `dirty == false`).
    pub fn new_from_commands(cmds: &[Command]) -> Result<Self, SessionError> {
        let (applied, _) = History::new(Map::new()).apply(cmds)?;
        let map = applied.map().clone();
        let mut metadata = ProjectMetadata::default();
        metadata.sync_from_map(&map);
        Ok(Self::from_initial_map(map, metadata, false))
    }

    /// Runs VBSP leak/seal validation on an exported `.vmf` file via `omni-source`.
    pub fn check_vmf_seal(
        vmf_path: impl AsRef<Path>,
        game_dir: Option<PathBuf>,
    ) -> Result<VbspCheckResult, SessionError> {
        let opts = VbspCheckOptions {
            game_dir,
            ..VbspCheckOptions::default()
        };
        check_vmf_seal(vmf_path.as_ref(), &opts)
            .map_err(|e| SessionError::Compile(format!("vbsp check failed: {e}")))
    }

    /// Compiles the current map via the compiler pipeline, captures any `.lin` leak polyline +
    /// DE/EN explanation, and optionally launches Empires (`Paket 2.4`).
    pub fn play(&mut self, req: &PlayRequest) -> Result<PlaySummary, SessionError> {
        execute_play(self, req)
    }

    /// Exports a staged `.vmf` under the `Session` lock so compilation can run on a background
    /// thread without holding the `Session` mutex (`Paket 3.2d`).
    pub fn prepare_play_job(&self, req: &PlayRequest) -> Result<PreparedPlayJob, SessionError> {
        prepare_play_job(self, req)
    }

    /// Applies the leak/clear outcome of a completed [`PreparedPlayJob`] back onto this `Session`.
    pub fn apply_play_outcome(&mut self, summary: &PlaySummary, leak: Option<LeakSummary>) {
        apply_play_outcome(self, summary, leak);
    }

    pub fn assets(&self) -> &'static crate::AssetCatalog {
        global_asset_catalog()
    }

    pub fn search_materials(&self, query: &str, limit: usize) -> Vec<String> {
        global_asset_catalog().search_materials(query, limit)
    }

    pub fn load_texture_rgba(&self, material: &str) -> Option<SessionTexture> {
        global_asset_catalog().load_texture_rgba(material)
    }

    pub fn search_entity_classes(&self, query: &str, limit: usize) -> Vec<FgdClassSummary> {
        global_asset_catalog().search_entity_classes(query, limit)
    }

    pub fn fgd_class(&self, classname: &str) -> Option<FgdClassInfo> {
        global_asset_catalog().fgd_class(classname)
    }

    pub fn search_sounds(
        &self,
        query: &str,
        category: Option<SoundCategory>,
        limit: usize,
    ) -> Vec<SoundEntry> {
        global_asset_catalog().search_sounds(query, category, limit)
    }

    pub fn search_soundscapes(&self, query: &str, limit: usize) -> Vec<SoundscapeEntry> {
        global_asset_catalog().search_soundscapes(query, limit)
    }

    pub fn search_particles(&self, query: &str, limit: usize) -> Vec<ParticleEntry> {
        global_asset_catalog().search_particles(query, limit)
    }

    pub fn audio_vfx_counts(&self) -> (usize, usize, usize) {
        global_asset_catalog().audio_vfx_counts()
    }

    pub fn audio_vfx_is_live(&self) -> bool {
        global_asset_catalog().audio_vfx_is_live()
    }

    pub fn load_particle_effect(&self, effect_name: &str) -> Option<SessionParticleBundle> {
        global_asset_catalog().load_particle_effect(effect_name)
    }

    /// Returns the structural-grid guard step (`0`, `16`, `32`, or `64` HU) persisted in `map.toml`.
    pub fn structural_grid_hu(&self) -> u32 {
        normalize_structural_grid_hu(self.metadata().structural_grid_hu)
    }

    /// Updates the structural-grid guard step (normalized to `0 | 16 | 32 | 64` HU), marks the
    /// session dirty, bumps revision, and schedules autosave when changed.
    pub fn set_structural_grid_hu(&mut self, grid_hu: u32) {
        let normalized = normalize_structural_grid_hu(grid_hu);
        if self.metadata().structural_grid_hu != normalized {
            self.metadata_mut().structural_grid_hu = normalized;
            self.schedule_autosave(true);
        }
    }

    /// Runs all Empires & Source guardians scaled to `self.target_players()` and `self.structural_grid_hu()`.
    pub fn run_checks(&self) -> CheckReport {
        run_guardian_checks_with_grid(self.map(), self.target_players(), self.structural_grid_hu())
    }

    /// Runs all Empires & Source guardians scaled to an explicit `players` count (`2..=64`)
    /// using `self.structural_grid_hu()`.
    pub fn run_checks_for_players(&self, players: u32) -> CheckReport {
        run_guardian_checks_with_grid(self.map(), players, self.structural_grid_hu())
    }

    /// Runs all Empires & Source guardians scaled to explicit `players` and `structural_grid_hu`.
    pub fn run_checks_with_grid(&self, players: u32, structural_grid_hu: u32) -> CheckReport {
        run_guardian_checks_with_grid(self.map(), players, structural_grid_hu)
    }

    /// Runs all Empires & Source guardians with zero disk/VPK `.phy` I/O using only cached hulls.
    /// Returns `(report, uncached_model_paths)` for background streaming via `AssetStreamer`.
    pub fn run_checks_non_blocking(&self) -> (CheckReport, Vec<String>) {
        run_guardian_checks_cached_with_grid(
            self.map(),
            self.target_players(),
            self.structural_grid_hu(),
        )
    }

    /// Runs the pure-Rust 3D voxel void-leak radar directly against the current in-memory map.
    pub fn run_live_leak_radar(&self) -> omni_map::VoxelLeakResult {
        omni_map::run_3d_voxel_leak_radar(self.map())
    }

    /// Resolves cached VPhysics `.phy` convex hulls for all solid `prop_static` models in the map.
    pub fn collect_map_phy_hulls(
        &self,
    ) -> std::collections::BTreeMap<String, omni_map::PhyModelHulls> {
        global_asset_catalog().collect_map_phy_hulls(self.map())
    }

    /// Zero-I/O snapshot of cached `.phy` hulls for all solid `prop_static` models in the map.
    /// Returns `(cached_hulls, uncached_model_paths)`.
    pub fn collect_cached_map_phy_hulls(
        &self,
    ) -> (
        std::collections::BTreeMap<String, omni_map::PhyModelHulls>,
        Vec<String>,
    ) {
        global_asset_catalog().collect_cached_map_phy_hulls(self.map())
    }

    /// Applies safe 1-click guardian `SuggestedFix` items atomically as a single undoable step.
    pub fn apply_suggested_fixes(
        &mut self,
        codes: Option<&[String]>,
    ) -> Result<AutoFixSummary, SessionError> {
        run_apply_suggested_fixes(self, codes)
    }

    /// Applies safe 1-click guardian `SuggestedFix` items evaluated at an explicit `players` target.
    pub fn apply_suggested_fixes_for_players(
        &mut self,
        players: u32,
        codes: Option<&[String]>,
    ) -> Result<AutoFixSummary, SessionError> {
        run_apply_fixes_for_players(self, players, codes)
    }

    /// Applies safe 1-click guardian `SuggestedFix` items evaluated at explicit `players` and `structural_grid_hu`.
    pub fn apply_suggested_fixes_with_grid(
        &mut self,
        players: u32,
        structural_grid_hu: u32,
        codes: Option<&[String]>,
    ) -> Result<AutoFixSummary, SessionError> {
        run_apply_fixes_with_grid(self, players, structural_grid_hu, codes)
    }

    /// Computes the exact lights and I/O connections affected by `ConvertDynamicLights` without mutating the map.
    pub fn preview_dynamic_light_conversion(
        &self,
        targets: &[String],
        with_glow_sprite: bool,
    ) -> DynamicLightConversionPreview {
        preview_dynamic_light_conversion(self.map(), targets, with_glow_sprite)
    }

    /// Audits Source Entity I/O connections (broken targets, orphan triggers, 0-delay cycles).
    pub fn audit_io_logic(&self) -> IoAuditReport {
        audit_io_logic(self.map())
    }

    /// Runs a deterministic discrete-event Source I/O simulation from `(target, output)`.
    pub fn simulate_io_trigger(&self, target: &str, output: &str, max_time_s: f64) -> IoSimResult {
        simulate_io_trigger(self.map(), target, output, max_time_s)
    }

    /// Applies an Empires atmosphere preset (sun, master fog `farz >= 49152`, optional 3D skybox +
    /// `sky_camera` with undivided fog distances, optional cubemaps) as one undoable step.
    pub fn apply_atmosphere_preset(
        &mut self,
        preset: AtmospherePreset,
        add_sky_camera: bool,
        add_cubemaps: bool,
    ) -> Result<(), SessionError> {
        world_ops::apply_atmosphere(self, preset, add_sky_camera, add_cubemaps)
    }

    /// Updates `emp_info_map_overview` for `map_name` and returns `(MinimapOverview, resource_txt)`.
    pub fn update_minimap_overview(
        &mut self,
        map_name: &str,
    ) -> Result<(MinimapOverview, String), SessionError> {
        world_ops::update_minimap_overview(self, map_name)
    }

    /// Generates eroded Power-3 terrain displacements + nodraw cavity sealers + optional props
    /// and inserts them as one undoable step, returning `(blocks_added, props_added)`.
    pub fn add_terrain_layer(
        &mut self,
        hf_cfg: &TerrainGenConfig,
        erosion: &ErosionConfig,
        roads: &[RoadSpline],
        scatter: Option<&ScatterConfig>,
    ) -> Result<(usize, usize), SessionError> {
        world_ops::add_terrain_layer(self, hf_cfg, erosion, roads, scatter)
    }

    /// Inserts a full Paket 5.2 landscape (archetype or custom heightmap, pockets, corridors,
    /// optional cliff overhangs, optional `_vN` synthesized materials, optional prop scatter, and
    /// optional structure stitching + auto-foundations) as one undoable step.
    pub fn insert_landscape(
        &mut self,
        cfg: &LandscapeConfig,
    ) -> Result<LandscapeInsertSummary, SessionError> {
        world_landscape::insert_landscape(self, cfg)
    }

    pub fn overview(&self) -> MapOverview {
        build_overview_with_chalk(
            self.project_dir(),
            self.metadata(),
            self.history(),
            self.selection_set(),
            self.dirty(),
            self.recovered_from_autosave(),
            self.chalk_markers(),
        )
    }

    pub fn find(&self, query: &FindQuery) -> FindResult {
        run_find_with_chalk(
            self.map(),
            self.selection_set(),
            self.chalk_markers(),
            query,
        )
    }

    pub fn describe(kind: DescribeKind, name: &str) -> Result<DescribeResult, SessionError> {
        describe_topic(kind, name)
    }
}
