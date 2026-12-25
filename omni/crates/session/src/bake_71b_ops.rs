//! Phase 7 Paket 7.1b session workflows: Propper++ brush-to-prop off-lock compilation &
//! backup loading, True-Scale candidate discovery, SHA-256 cache inspection, and deduplicated
//! off-lock scaled prop baking.
//!
//! Lock discipline: NEVER hold a `Session` lock across StudioMDL or disk baking, and ALWAYS
//! drop `AssetCatalog` `materials`/`models` `RwLock` read guards BEFORE calling
//! `AssetCatalog::register_custom_asset_root(...)` (which acquires write locks).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_commands::{
    MPREFAB_ID_KEY, PROP_BAKE_RECIPE_VERSION, PROPPER_ID_KEY, PROPPER_MODEL_ROOT_POSIX,
    PropperCollisionMode, PropperSourceBackup, SCALE_SOURCE_MODEL_KEY, SCALED_MODEL_ROOT_POSIX,
    ScaleBakeOriginKind, compute_scaled_prop_cache_key, is_identity_prop_scale,
    parse_entity_pending_scale, validate_mprefab_asset_id, validate_prop_scale,
};
use omni_map::{Block, Entity, Map, normalize_model_path};
use omni_source::{
    PropperBakeRequest, PropperBakeResult, ScalePropBakeRequest, ScalePropBakeResult,
    bake_brushes_to_prop_static, bake_scaled_prop, default_scale_bake_cache_root,
    extract_model_for_scale_bake,
};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::assets_71a_ops::custom_asset_fallback_root;

const BAKE_META_FILE: &str = "bake_meta.json";

/// Discovered `prop_static` carrying an unbaked uniform `modelscale` / `uniformscale != 1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaledPropCandidate {
    pub entity_id: String,
    pub canonical_model: String,
    pub current_model: String,
    pub pending_scale: f64,
    pub origin_kind: ScaleBakeOriginKind,
    pub is_already_baked: bool,
}

/// Fast SHA-256 disk-cache readiness state for a `(canonical_model, scale)` rebake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaleCacheStatus {
    Identity,
    Cached(PathBuf),
    Unbaked,
    Unavailable(String),
}

#[derive(Debug, Deserialize)]
struct CacheMetaHeader {
    cache_key: String,
    recipe_version: u32,
    files: Vec<String>,
}

/// Returns `<staging_root>/../propper`, matching `omni_source::propper_bake`.
pub fn propper_backup_dir_for_staging(staging_root: &Path) -> PathBuf {
    staging_root
        .parent()
        .unwrap_or(staging_root)
        .join("propper")
}

/// Returns `<staging_root>/../propper/<prop_id>.blocks.json`.
pub fn propper_backup_path(staging_root: &Path, prop_id: &str) -> PathBuf {
    propper_backup_dir_for_staging(staging_root).join(format!("{prop_id}.blocks.json"))
}

/// Loads the non-destructive [`PropperSourceBackup`] JSON for a Propper++ `prop_static` entity,
/// checking `staging_root` first and falling back to [`custom_asset_fallback_root`].
pub fn load_propper_backup_for_entity(
    staging_root: &Path,
    ent: &Entity,
) -> Result<PropperSourceBackup, String> {
    let raw_id = prop_ci(ent, PROPPER_ID_KEY).ok_or_else(|| {
        format!(
            "entity '{}' lacks `{PROPPER_ID_KEY}` metadata required for Propper++ unbake",
            ent.id
        )
    })?;
    let prop_id = validate_mprefab_asset_id(raw_id)?;

    let primary = propper_backup_path(staging_root, &prop_id);
    let fallback = propper_backup_path(&custom_asset_fallback_root(), &prop_id);
    let path = if primary.is_file() {
        primary
    } else if fallback.is_file() {
        fallback
    } else {
        return Err(format!(
            "Propper++ backup `{prop_id}.blocks.json` not found in `{}` or `{}`",
            primary.display(),
            fallback.display()
        ));
    };

    let text = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read Propper++ backup `{}`: {e}", path.display()))?;
    let backup: PropperSourceBackup = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse Propper++ backup `{}`: {e}", path.display()))?;
    if backup.prop_id != prop_id {
        return Err(format!(
            "Propper++ backup `{}` prop_id mismatch: expected `{prop_id}`, got `{}`",
            path.display(),
            backup.prop_id
        ));
    }
    Ok(backup)
}

/// Compiles selected brushes into a `$staticprop` `.mdl`/`.phy` via `studiomdl++` off the
/// `Session` lock, drops the `MaterialLibrary` read guard, and then live-registers `staging_root`.
pub fn bake_brushes_to_prop_offlock(
    blocks: Vec<Block>,
    prop_name: &str,
    surfaceprop: &str,
    collision_mode: PropperCollisionMode,
    staging_root: &Path,
    game_dir: Option<&Path>,
) -> Result<PropperBakeResult, String> {
    let req = PropperBakeRequest {
        prop_name: prop_name.to_owned(),
        blocks,
        surfaceprop: surfaceprop.to_owned(),
        collision_mode,
        asset_root: staging_root.to_path_buf(),
        game_dir: game_dir.map(Path::to_path_buf),
        explicit_studiomdl_dir: None,
    };
    let cat = global_asset_catalog();
    let result = {
        let mats_guard = cat
            .materials
            .read()
            .map_err(|_| "AssetCatalog materials lock poisoned".to_owned())?;
        let mats_opt = mats_guard.as_ref();
        bake_brushes_to_prop_static(&req, mats_opt)
            .map_err(|e| format!("Propper++ bake `{prop_name}` failed: {e}"))
    }?;
    // `mats_guard` is strictly dropped before `register_custom_asset_root` acquires write locks.
    cat.register_custom_asset_root(staging_root.to_path_buf());
    Ok(result)
}

/// Finds every `prop_static` with `modelscale`/`uniformscale != 1.0` and classifies its origin
/// (`CustomMprefab` vs `StockVpkProp`) and lossless canonical source model.
pub fn collect_scaled_prop_candidates(map: &Map) -> Vec<ScaledPropCandidate> {
    let scaled_prefix = format!("{SCALED_MODEL_ROOT_POSIX}/");
    let custom_prefix = "models/mapire_custom/";
    let propper_prefix = format!("{PROPPER_MODEL_ROOT_POSIX}/");

    let mut out = Vec::new();
    for ent in &map.entities {
        let Some(pending_scale) = parse_entity_pending_scale(ent) else {
            continue;
        };
        let Some(raw_model) = prop_ci(ent, "model") else {
            continue;
        };
        let current_model = normalize_model_path(raw_model);
        if current_model.is_empty()
            || current_model.starts_with('*')
            || !current_model.ends_with(".mdl")
        {
            continue;
        }
        let source_override = prop_ci(ent, SCALE_SOURCE_MODEL_KEY)
            .map(normalize_model_path)
            .filter(|s| !s.is_empty() && s.ends_with(".mdl"));
        let is_already_baked =
            source_override.is_some() || current_model.starts_with(&scaled_prefix);
        let canonical_model = source_override.unwrap_or_else(|| current_model.clone());
        let origin_kind = if canonical_model.starts_with(custom_prefix)
            || canonical_model.starts_with(&propper_prefix)
            || prop_ci(ent, MPREFAB_ID_KEY).is_some()
            || prop_ci(ent, PROPPER_ID_KEY).is_some()
        {
            ScaleBakeOriginKind::CustomMprefab
        } else {
            ScaleBakeOriginKind::StockVpkProp
        };

        out.push(ScaledPropCandidate {
            entity_id: ent.id.clone(),
            canonical_model,
            current_model,
            pending_scale,
            origin_kind,
            is_already_baked,
        });
    }
    out
}

/// Checks whether `(canonical_model, scale, origin_kind)` is identity, already cached on disk,
/// unbaked, or unavailable (missing model library/source).
pub fn inspect_scale_bake_cache_status(
    canonical_model: &str,
    scale: f64,
    origin_kind: ScaleBakeOriginKind,
    cache_root: Option<&Path>,
) -> ScaleCacheStatus {
    let q_scale = match validate_prop_scale(scale, false) {
        Ok(q) => q,
        Err(msg) => return ScaleCacheStatus::Unavailable(msg),
    };
    if is_identity_prop_scale(q_scale) {
        return ScaleCacheStatus::Identity;
    }

    let cat = global_asset_catalog();
    let cache_key = {
        let models_guard = match cat.models.read() {
            Ok(g) => g,
            Err(_) => {
                return ScaleCacheStatus::Unavailable(
                    "AssetCatalog models lock poisoned".to_owned(),
                );
            }
        };
        let Some(models_lib) = models_guard.as_ref() else {
            return ScaleCacheStatus::Unavailable("no model library loaded".to_owned());
        };
        let mats_guard = match cat.materials.read() {
            Ok(g) => g,
            Err(_) => {
                return ScaleCacheStatus::Unavailable(
                    "AssetCatalog materials lock poisoned".to_owned(),
                );
            }
        };
        let mats_opt = mats_guard.as_ref();
        let src = match extract_model_for_scale_bake(models_lib, mats_opt, canonical_model) {
            Ok(s) => s,
            Err(e) => return ScaleCacheStatus::Unavailable(e.to_string()),
        };
        match compute_scaled_prop_cache_key(
            origin_kind,
            &src.source_sha256,
            q_scale,
            PROP_BAKE_RECIPE_VERSION,
        ) {
            Ok(k) => k,
            Err(msg) => return ScaleCacheStatus::Unavailable(msg),
        }
    };

    let cache_dir = cache_root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_scale_bake_cache_root)
        .join(&cache_key);
    if is_valid_scale_cache_dir(&cache_dir, &cache_key) {
        ScaleCacheStatus::Cached(cache_dir)
    } else {
        ScaleCacheStatus::Unbaked
    }
}

/// Bakes (or resolves from cache) a single uniformly scaled `prop_static` variant off the
/// `Session` lock, dropping BOTH `models` and `materials` read guards before live registration.
pub fn bake_scaled_prop_offlock(
    canonical_model: &str,
    scale: f64,
    origin_kind: ScaleBakeOriginKind,
    staging_root: &Path,
    cache_root: Option<&Path>,
    game_dir: Option<&Path>,
) -> Result<ScalePropBakeResult, String> {
    let req = ScalePropBakeRequest {
        canonical_model_path: canonical_model.to_owned(),
        scale,
        origin_kind,
        asset_root: staging_root.to_path_buf(),
        cache_root: cache_root.map(Path::to_path_buf),
        game_dir: game_dir.map(Path::to_path_buf),
        explicit_studiomdl_dir: None,
    };
    let cat = global_asset_catalog();
    let result = {
        let models_guard = cat
            .models
            .read()
            .map_err(|_| "AssetCatalog models lock poisoned".to_owned())?;
        let Some(models_lib) = models_guard.as_ref() else {
            return Err("no model library loaded for True-Scale rebake".to_owned());
        };
        let mats_guard = cat
            .materials
            .read()
            .map_err(|_| "AssetCatalog materials lock poisoned".to_owned())?;
        let mats_opt = mats_guard.as_ref();
        bake_scaled_prop(&req, models_lib, mats_opt)
            .map_err(|e| format!("True-Scale bake `{canonical_model}` ({scale:.2}x) failed: {e}"))
    }?;
    // BOTH read guards are strictly dropped before `register_custom_asset_root` acquires write locks.
    cat.register_custom_asset_root(staging_root.to_path_buf());
    Ok(result)
}

/// Deduplicates all pending scaled `prop_static` entities in `map` by `(canonical_model,
/// quantized_scale)` so identical instances compile only ONCE, then registers `staging_root` once.
pub fn bake_all_pending_scaled_props_offlock(
    map: &Map,
    staging_root: &Path,
    cache_root: Option<&Path>,
    game_dir: Option<&Path>,
) -> Result<Vec<(Vec<String>, ScalePropBakeResult)>, String> {
    let candidates = collect_scaled_prop_candidates(map);
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let mut groups: BTreeMap<(String, u32), (ScaleBakeOriginKind, f64, Vec<String>)> =
        BTreeMap::new();
    for cand in candidates {
        let q_scale = validate_prop_scale(cand.pending_scale, false).map_err(|msg| {
            format!(
                "invalid pending scale on '{}' ({}): {msg}",
                cand.entity_id, cand.canonical_model
            )
        })?;
        if is_identity_prop_scale(q_scale) {
            continue;
        }
        let scale_key = (q_scale * 100.0).round() as u32;
        let entry = groups
            .entry((cand.canonical_model, scale_key))
            .or_insert_with(|| (cand.origin_kind, q_scale, Vec::new()));
        entry.2.push(cand.entity_id);
    }
    if groups.is_empty() {
        return Ok(Vec::new());
    }

    let cat = global_asset_catalog();
    let results = {
        let models_guard = cat
            .models
            .read()
            .map_err(|_| "AssetCatalog models lock poisoned".to_owned())?;
        let Some(models_lib) = models_guard.as_ref() else {
            return Err("no model library loaded for batch True-Scale rebake".to_owned());
        };
        let mats_guard = cat
            .materials
            .read()
            .map_err(|_| "AssetCatalog materials lock poisoned".to_owned())?;
        let mats_opt = mats_guard.as_ref();

        let mut out = Vec::with_capacity(groups.len());
        for ((canonical_model, _), (origin_kind, q_scale, entity_ids)) in groups {
            let req = ScalePropBakeRequest {
                canonical_model_path: canonical_model.clone(),
                scale: q_scale,
                origin_kind,
                asset_root: staging_root.to_path_buf(),
                cache_root: cache_root.map(Path::to_path_buf),
                game_dir: game_dir.map(Path::to_path_buf),
                explicit_studiomdl_dir: None,
            };
            let baked = bake_scaled_prop(&req, models_lib, mats_opt).map_err(|e| {
                format!("True-Scale bake `{canonical_model}` ({q_scale:.2}x) failed: {e}")
            })?;
            out.push((entity_ids, baked));
        }
        out
    };
    // BOTH read guards are strictly dropped before `register_custom_asset_root` acquires write locks.
    cat.register_custom_asset_root(staging_root.to_path_buf());
    Ok(results)
}

fn is_valid_scale_cache_dir(cache_dir: &Path, expected_key: &str) -> bool {
    let Ok(raw) = fs::read(cache_dir.join(BAKE_META_FILE)) else {
        return false;
    };
    let Ok(meta) = serde_json::from_slice::<CacheMetaHeader>(&raw) else {
        return false;
    };
    if meta.cache_key != expected_key || meta.recipe_version != PROP_BAKE_RECIPE_VERSION {
        return false;
    }
    meta.files.iter().all(|rel| {
        Path::new(rel)
            .file_name()
            .is_some_and(|name| cache_dir.join(name).is_file())
    })
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
