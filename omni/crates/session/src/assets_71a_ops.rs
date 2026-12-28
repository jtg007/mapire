//! Phase 7 Paket 7.1a session workflows: custom `.mprefab` & PBR brush root registration,
//! off-lock library scanning/staging, stale Hot-Reload detection, `.glb` inspection/compile,
//! blockout `.glb` export, and Auto-Pakfile search-root discovery.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::{env, fs};

use omni_commands::{
    GlbCollisionIssue, GlbCollisionMode, GlbScalePreset, MPREFAB_ID_KEY, MPREFAB_ROLE_KEY,
    MPREFAB_ROLE_PROP, MPREFAB_SHA256_KEY, MprefabManifest,
};
use omni_map::Map;
use omni_source::{
    BlockoutGlbExportResult, GlbCompileRequest, GlbInspectionReport, LoadedMprefabBundle,
    MaterialLibrary, ModelLibrary, MprefabLibraryEntry, PbrBrushImportRequest,
    PbrBrushImportResult, compile_glb_to_mprefab, discover_mprefab_library, export_blockout_glb,
    extract_mprefab_to_asset_root, import_pbr_brush_material, inspect_glb_file,
    load_mprefab_bundle,
};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::assets::AssetCatalog;
use crate::assets_catalog_materials::is_non_brush_material;
use crate::error::SessionError;
use crate::session::Session;
use crate::world_63b_ops::{build_skybox_index, custom_skybox_fallback_root};

/// Relative staging directory inside a saved `.mapire` project for `.mprefab` & PBR brush assets.
pub const OMNI_ASSETS_SUBDIR: &str = ".omni_assets/game";
const ASSET_FOLDERS: [&str; 5] = ["materials", "models", "sound", "particles", "scripts"];

/// Shared fallback staging directory for `.mprefab` & PBR brush assets on unsaved maps.
pub fn custom_asset_fallback_root() -> PathBuf {
    env::temp_dir().join("omni_custom_assets").join("game")
}

/// Summary returned after loading, extracting, and registering an `.mprefab` bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagedMprefabInfo {
    pub bundle_path: PathBuf,
    pub asset_id: String,
    pub model_path: String,
    pub source_sha256: String,
    pub manifest: MprefabManifest,
    pub extracted_files: usize,
    pub staging_root: PathBuf,
    pub has_preview: bool,
    pub phy_hull_count: usize,
    pub is_archive: bool,
}

/// Placed `.mprefab` asset whose on-disk bundle differs from placed instance SHA-256 metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaleMprefabHit {
    pub asset_id: String,
    pub bundle_path: PathBuf,
    pub model_path: String,
    pub placed_count: usize,
    pub placed_sha256s: Vec<String>,
    pub disk_sha256: String,
}

/// Outcome returned after compiling a `.glb` to `.mprefab`, extracting, and registering it live.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledAndStagedGlb {
    pub staged: StagedMprefabInfo,
    pub cache_hit: bool,
    pub cache_key: String,
    pub compile_duration_ms: u64,
    pub studiomdl_log: String,
    pub solid_count: u32,
    pub collision_mode: String,
    pub collision_warnings: Vec<GlbCollisionIssue>,
}

/// Active project custom asset root, independent custom skybox roots, and indexed brush VMTs.
#[derive(Debug, Default)]
pub(crate) struct CustomRootState {
    pub(crate) project_asset_root: Option<PathBuf>,
    /// Where the project keeps its own files, even while there are none yet.
    wanted_root: Option<PathBuf>,
    /// Which of [`ASSET_FOLDERS`] existed when the root was mounted.
    mounted_folders: Vec<&'static str>,
    pub(crate) skybox_roots: Vec<PathBuf>,
    pub(crate) brush_materials: Vec<String>,
}

impl AssetCatalog {
    /// Replaces the active project's custom asset root (using `set_custom_roots` on both
    /// `MaterialLibrary` and `ModelLibrary`) while preserving independent skybox roots, so
    /// switching from Project A to Project B never leaks custom materials or models.
    ///
    /// No-ops cleanly when the active root is unchanged (avoiding unnecessary cache wipes on
    /// `Session::new_in_memory` / `new_empires_starter`).
    pub fn set_project_custom_asset_root(&self, root: Option<PathBuf>) {
        self.apply_project_custom_asset_root(root, false);
    }

    /// Mounts or force-refreshes the active project custom asset root (`.omni_assets/game` or
    /// fallback dir) across BOTH `materials` and `models` and clears caches for Live Hot-Reload.
    pub fn register_custom_asset_root(&self, root: PathBuf) {
        self.apply_project_custom_asset_root(Some(root), true);
    }

    /// Mounts own files again when a folder such as `materials` was added since; `false` if not.
    pub(crate) fn mount_new_project_folders(&self) -> bool {
        let Ok(state) = self.custom_roots.read() else {
            return false;
        };
        let (wanted, mounted) = (state.wanted_root.clone(), state.mounted_folders.clone());
        drop(state);
        let is_new = wanted
            .as_deref()
            .is_some_and(|root| asset_folders(root) != mounted);
        if is_new {
            self.apply_project_custom_asset_root(wanted, true);
        }
        is_new
    }

    fn apply_project_custom_asset_root(&self, root: Option<PathBuf>, force_refresh: bool) {
        let folders = root.as_deref().map(asset_folders).unwrap_or_default();
        let valid_root = root.clone().filter(|_| !folders.is_empty());
        let (mat_roots, mdl_roots) = {
            let Ok(mut state) = self.custom_roots.write() else {
                return;
            };
            state.wanted_root = root;
            if !force_refresh && state.project_asset_root == valid_root {
                return;
            }
            state.mounted_folders = folders;
            state.project_asset_root = valid_root.clone();
            let mut m_roots = state.skybox_roots.clone();
            let mut d_roots = Vec::new();
            let mut brush = Vec::new();
            if let Some(ref r) = valid_root {
                let mats_dir = r.join("materials");
                if mats_dir.is_dir() {
                    if let Some(pos) = m_roots.iter().position(|p| p == r) {
                        m_roots.remove(pos);
                    }
                    m_roots.push(r.clone());
                    brush = scan_custom_brush_vmts(&mats_dir, r);
                }
                if r.join("models").is_dir() {
                    d_roots.push(r.clone());
                }
            }
            state.brush_materials = brush;
            (m_roots, d_roots)
        };

        let next_skyboxes = if let Ok(mut guard) = self.materials.write() {
            if let Some(lib) = guard.as_mut() {
                lib.set_custom_roots(mat_roots);
                Some(build_skybox_index(Some(lib)))
            } else if !mat_roots.is_empty() {
                let mut lib = MaterialLibrary::from_sources(Vec::new(), Vec::new());
                lib.set_custom_roots(mat_roots);
                let idx = build_skybox_index(Some(&lib));
                *guard = Some(lib);
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(idx) = next_skyboxes
            && let Ok(mut sky_guard) = self.skyboxes.write()
        {
            *sky_guard = idx;
        }

        if let Ok(mut guard) = self.models.write() {
            if let Some(lib) = guard.as_mut() {
                lib.set_custom_roots(mdl_roots);
            } else if !mdl_roots.is_empty() {
                let mut lib = ModelLibrary::empty();
                lib.set_custom_roots(mdl_roots);
                *guard = Some(lib);
            }
        }

        self.invalidate_asset_caches();
    }

    /// Returns `true` when `mat` was indexed from the active project's custom asset root.
    pub fn is_custom_brush_material(&self, mat: &str) -> bool {
        let key = normalize_material_key(mat);
        if key.is_empty() {
            return false;
        }
        self.custom_roots
            .read()
            .map(|state| state.brush_materials.iter().any(|m| m == &key))
            .unwrap_or(false)
    }

    /// Clears cached MDL headers, LOD0 meshes, `.phy` hulls, thumbnails, and skyboxes.
    pub fn invalidate_asset_caches(&self) {
        if let Ok(mut c) = self.mdl_cache.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.mesh_cache.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.phy_cache.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.thumb_cache.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.ground_notes.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.skybox_cache.lock() {
            c.clear();
        }
    }
}

/// Discovers default `.mprefab` library directories in deterministic priority order:
/// `<map_dir>/mprefabs`, `./mprefabs`, `../mapire-asset-forge/dist`, and `OMNI_MPREFAB_DIRS`.
pub fn default_mprefab_library_dirs(map_path: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |cand: PathBuf| {
        if !dirs.iter().any(|d: &PathBuf| d == &cand) {
            dirs.push(cand);
        }
    };
    if let Some(mp) = map_path {
        let base = if mp.is_file() || mp.extension().is_some() {
            mp.parent().unwrap_or(mp)
        } else {
            mp
        };
        push_unique(base.join("mprefabs"));
    }
    push_unique(PathBuf::from("mprefabs"));
    push_unique(PathBuf::from("../mapire-asset-forge/dist"));
    if let Some(extra) = env::var_os("OMNI_MPREFAB_DIRS") {
        for p in env::split_paths(&extra) {
            if !p.as_os_str().is_empty() {
                push_unique(p);
            }
        }
    }
    dirs
}

/// Scans `dirs` for valid Schema v1 `.mprefab` archives and unpacked bundle folders.
pub fn scan_mprefab_library_entries(dirs: &[PathBuf]) -> Vec<MprefabLibraryEntry> {
    discover_mprefab_library(dirs)
}

/// Loads an `.mprefab` bundle, extracts `game/*` atomically into `staging_root`, and registers
/// `staging_root` in `global_asset_catalog()`. Safe to call off the `Session` lock.
pub fn stage_mprefab_bundle_offlock(
    bundle_path: &Path,
    staging_root: &Path,
) -> Result<StagedMprefabInfo, String> {
    let bundle = load_mprefab_bundle(bundle_path)
        .map_err(|e| format!("failed to load .mprefab `{}`: {e}", bundle_path.display()))?;
    stage_loaded_bundle(&bundle, staging_root)
}

fn stage_loaded_bundle(
    bundle: &LoadedMprefabBundle,
    staging_root: &Path,
) -> Result<StagedMprefabInfo, String> {
    let written = extract_mprefab_to_asset_root(bundle, staging_root)
        .map_err(|e| format!("failed to extract .mprefab `{}`: {e}", bundle.asset_id()))?;
    global_asset_catalog().register_custom_asset_root(staging_root.to_path_buf());
    let sha = bundle_effective_sha256(bundle);
    Ok(StagedMprefabInfo {
        bundle_path: bundle.bundle_path.clone(),
        asset_id: bundle.manifest.asset_id.clone(),
        model_path: bundle.manifest.model_path.clone(),
        source_sha256: sha,
        manifest: bundle.manifest.clone(),
        extracted_files: written.len(),
        staging_root: staging_root.to_path_buf(),
        has_preview: bundle.preview_png.is_some(),
        phy_hull_count: bundle.phy_hulls.len(),
        is_archive: bundle.is_archive,
    })
}

/// Compares placed `_omni_mprefab_id` / `_omni_mprefab_sha256` props in `map` against on-disk
/// bundles discovered in `library`, flagging any asset whose disk hash differs.
pub fn detect_stale_placed_mprefabs(
    map: &Map,
    library: &[MprefabLibraryEntry],
) -> Vec<StaleMprefabHit> {
    let mut placed: BTreeMap<String, (usize, BTreeSet<String>)> = BTreeMap::new();
    for ent in &map.entities {
        let Some(asset_id) = prop_ci(ent, MPREFAB_ID_KEY) else {
            continue;
        };
        let role = prop_ci(ent, MPREFAB_ROLE_KEY);
        let is_prop = role == Some(MPREFAB_ROLE_PROP)
            || (role.is_none() && ent.classname.eq_ignore_ascii_case("prop_static"));
        if !is_prop {
            continue;
        }
        let sha = prop_ci(ent, MPREFAB_SHA256_KEY).unwrap_or("").to_owned();
        let entry = placed.entry(asset_id.to_owned()).or_default();
        entry.0 += 1;
        entry.1.insert(sha);
    }
    if placed.is_empty() {
        return Vec::new();
    }

    let lib_by_id: BTreeMap<&str, &MprefabLibraryEntry> =
        library.iter().map(|e| (e.asset_id.as_str(), e)).collect();
    let mut hits = Vec::new();
    for (asset_id, (count, shas)) in placed {
        let Some(lib_entry) = lib_by_id.get(asset_id.as_str()) else {
            continue;
        };
        let Ok(bundle) = load_mprefab_bundle(&lib_entry.bundle_path) else {
            continue;
        };
        let disk_sha = bundle_effective_sha256(&bundle);
        if shas.iter().any(|placed_sha| placed_sha != &disk_sha) {
            hits.push(StaleMprefabHit {
                asset_id,
                bundle_path: bundle.bundle_path,
                model_path: bundle.manifest.model_path,
                placed_count: count,
                placed_sha256s: shas.into_iter().collect(),
                disk_sha256: disk_sha,
            });
        }
    }
    hits
}

/// Imports a PBR / Valve `$ssbump` brush material into `asset_root` and registers it live in
/// `global_asset_catalog()`. Safe to call off the `Session` lock.
pub fn import_pbr_brush_material_offlock(
    req: &PbrBrushImportRequest,
    asset_root: &Path,
) -> Result<PbrBrushImportResult, String> {
    let res = import_pbr_brush_material(asset_root, req)
        .map_err(|e| format!("PBR brush import `{}` failed: {e}", req.slug))?;
    global_asset_catalog().register_custom_asset_root(asset_root.to_path_buf());
    Ok(res)
}

/// Headlessly inspects a `.glb` file and runs 3-way collision validation without StudioMDL.
pub fn inspect_glb_offlock(
    path: &Path,
    scale_preset: GlbScalePreset,
    collision_mode: GlbCollisionMode,
    asset_id_override: Option<&str>,
) -> Result<GlbInspectionReport, String> {
    inspect_glb_file(path, asset_id_override, scale_preset, collision_mode)
        .map_err(|e| format!("failed to inspect .glb `{}`: {e}", path.display()))
}

/// Compiles a `.glb` directly to `.mprefab` via `studiomdl++`, extracts `game/*` into
/// `staging_root`, and registers it live in `global_asset_catalog()`.
pub fn compile_glb_to_mprefab_offlock(
    req: &GlbCompileRequest,
    staging_root: &Path,
) -> Result<CompiledAndStagedGlb, String> {
    let compiled = compile_glb_to_mprefab(req)
        .map_err(|e| format!("GLB compile `{}` failed: {e}", req.glb_path.display()))?;
    let staged = stage_loaded_bundle(&compiled.bundle, staging_root)?;
    Ok(CompiledAndStagedGlb {
        staged,
        cache_hit: compiled.cache_hit,
        cache_key: compiled.cache_key,
        compile_duration_ms: compiled.compile_duration_ms,
        studiomdl_log: compiled.studiomdl_log,
        solid_count: compiled.collision.solid_count as u32,
        collision_mode: compiled.collision.resolved_mode,
        collision_warnings: compiled.collision.warnings,
    })
}

/// Exports selected worldspawn or brush-entity blocks from `map` to a `.glb` with `UCX_*` hulls.
pub fn export_blockout_glb_from_map(
    map: &Map,
    block_ids: &[String],
    out_path: &Path,
    scale_preset: GlbScalePreset,
    write_sidecar: bool,
) -> Result<BlockoutGlbExportResult, String> {
    let wanted: BTreeSet<&str> = block_ids.iter().map(String::as_str).collect();
    let mut blocks = Vec::new();
    let mut seen = BTreeSet::new();
    for blk in &map.blocks {
        if wanted.contains(blk.id.as_str()) && seen.insert(blk.id.as_str()) {
            blocks.push(blk);
        }
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            if wanted.contains(blk.id.as_str()) && seen.insert(blk.id.as_str()) {
                blocks.push(blk);
            }
        }
    }
    if blocks.is_empty() {
        return Err("no matching blockout blocks found for .glb export".to_owned());
    }
    export_blockout_glb(&blocks, out_path, scale_preset, true, write_sidecar)
        .map_err(|e| format!("blockout .glb export failed: {e}"))
}

pub(crate) fn collect_play_search_roots(session: &Session) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |cand: PathBuf| {
        if !roots.iter().any(|r: &PathBuf| r == &cand) {
            roots.push(cand);
        }
    };
    if let Some(proj) = session.project_dir() {
        let omni_assets = proj.join(".omni_assets").join("game");
        if omni_assets.is_dir() {
            push_unique(omni_assets);
        }
        push_unique(proj.to_path_buf());
    }
    let asset_fb = custom_asset_fallback_root();
    if asset_fb.join("materials").is_dir() || asset_fb.join("models").is_dir() {
        push_unique(asset_fb);
    }
    let sky_fb = custom_skybox_fallback_root();
    if sky_fb.join("materials").is_dir() || sky_fb.join(omni_source::FOLIAGE_RAD_FILENAME).is_file()
    {
        push_unique(sky_fb);
    }
    if let Some(src_parent) = session.source_vmf().and_then(Path::parent) {
        push_unique(src_parent.to_path_buf());
    }
    roots
}

impl Session {
    /// Returns `<map_dir>/.omni_assets/game` when saved, else [`custom_asset_fallback_root`].
    pub fn asset_staging_root(&self) -> PathBuf {
        self.project_dir()
            .map(|dir| dir.join(".omni_assets").join("game"))
            .unwrap_or_else(custom_asset_fallback_root)
    }

    /// Loads, extracts into [`Self::asset_staging_root`], and live-registers an `.mprefab`.
    pub fn stage_mprefab_bundle(
        &self,
        bundle_path: &Path,
    ) -> Result<StagedMprefabInfo, SessionError> {
        stage_mprefab_bundle_offlock(bundle_path, &self.asset_staging_root())
            .map_err(SessionError::InvalidConfig)
    }

    /// Scans default library dirs (plus `extra_dirs`) and flags placed stale `.mprefab` assets.
    pub fn detect_stale_mprefabs(&self, extra_dirs: &[PathBuf]) -> Vec<StaleMprefabHit> {
        let mut dirs = default_mprefab_library_dirs(self.project_dir());
        for d in extra_dirs {
            if !dirs.iter().any(|existing| existing == d) {
                dirs.push(d.clone());
            }
        }
        let lib = scan_mprefab_library_entries(&dirs);
        detect_stale_placed_mprefabs(self.map(), &lib)
    }

    /// Exports selected blockout brushes to a glTF 2.0 `.glb` with `UCX_*` collision hulls.
    pub fn export_blockout_glb(
        &self,
        block_ids: &[String],
        out_path: &Path,
        scale_preset: GlbScalePreset,
        write_sidecar: bool,
    ) -> Result<BlockoutGlbExportResult, SessionError> {
        export_blockout_glb_from_map(self.map(), block_ids, out_path, scale_preset, write_sidecar)
            .map_err(SessionError::InvalidConfig)
    }

    /// Imports a PBR / `$ssbump` brush material into [`Self::asset_staging_root`] and registers it live.
    pub fn import_pbr_brush_material(
        &self,
        req: &PbrBrushImportRequest,
    ) -> Result<PbrBrushImportResult, SessionError> {
        import_pbr_brush_material_offlock(req, &self.asset_staging_root())
            .map_err(SessionError::InvalidConfig)
    }
}

/// Discovers a runnable `studiomdl++` / `studiomdl` binary using the exact same
/// Native/Wine/Proton checks as [`compile_glb_to_mprefab_offlock`].
pub fn discover_studiomdl_summary(game_dir: Option<&Path>) -> Option<(String, PathBuf)> {
    omni_source::discover_studiomdl(game_dir, None).map(|tc| (tc.display_label(), tc.executable))
}

fn bundle_effective_sha256(bundle: &LoadedMprefabBundle) -> String {
    let mut hasher = blake3::Hasher::new();
    if let Some(sha) = bundle
        .source_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hasher.update(b"src:");
        hasher.update(sha.as_bytes());
    }
    hasher.update(b"|manifest:");
    if let Ok(raw) = serde_json::to_vec(&bundle.raw_manifest) {
        hasher.update(&raw);
    }
    hasher.update(b"|files:");
    for (k, v) in &bundle.game_files {
        hasher.update(k.as_bytes());
        hasher.update(&(v.len() as u64).to_le_bytes());
        hasher.update(v);
    }
    format!("b3:{}", hasher.finalize().to_hex())
}

fn scan_custom_brush_vmts(mats_dir: &Path, root: &Path) -> Vec<String> {
    let mut found = BTreeSet::new();
    let pbr_dir = mats_dir.join("omni_pbr");
    if pbr_dir.is_dir() {
        collect_vmts_recursive(&pbr_dir, root, &mut found);
    }
    collect_vmts_recursive(mats_dir, root, &mut found);
    let mut out: Vec<String> = found.into_iter().collect();
    out.sort_by(|a, b| {
        let ap = !a.starts_with("omni_pbr/");
        let bp = !b.starts_with("omni_pbr/");
        ap.cmp(&bp).then_with(|| a.cmp(b))
    });
    out
}

fn collect_vmts_recursive(dir: &Path, root: &Path, out: &mut BTreeSet<String>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_vmts_recursive(&path, root, out);
        } else if ft.is_file()
            && let Ok(rel) = path.strip_prefix(root)
            && let Some(s) = rel.to_str()
        {
            let norm = s.replace('\\', "/").to_ascii_lowercase();
            if let Some(rest) = norm.strip_prefix("materials/")
                && let Some(mat) = rest.strip_suffix(".vmt")
                && !is_non_brush_material(mat)
                && !mat.starts_with("omni_sky/")
                && !mat.starts_with("omni_detail/")
            {
                out.insert(mat.to_owned());
            }
        }
    }
}

fn normalize_material_key(raw: &str) -> String {
    let s = raw
        .trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    s.strip_suffix(".vmt").unwrap_or(&s).to_owned()
}

fn prop_ci<'a>(ent: &'a omni_map::Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn asset_folders(root: &Path) -> Vec<&'static str> {
    let mut found = ASSET_FOLDERS.to_vec();
    found.retain(|dir| root.join(dir).is_dir());
    found
}
