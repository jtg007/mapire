//! Schema v1 `.mprefab` bundle reader, deterministic writer, asset-root extractor, and library
//! scanner (opens real `../mapire-asset-forge/dist/*.mprefab` archives via `zip_io`, Paket 7.1a).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{MprefabManifest, normalize_mprefab_posix_path};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::phy::{RawPhyHull, parse_phy_bytes};
use crate::vpk::{AssetError, is_safe_rel_asset_path};
use crate::zip_io::{read_zip_archive, write_zip_archive};

/// Validated `.mprefab` archive or unpacked bundle folder loaded into memory.
#[derive(Debug, Clone)]
pub struct LoadedMprefabBundle {
    pub bundle_path: PathBuf,
    pub is_archive: bool,
    pub manifest: MprefabManifest,
    pub raw_manifest: Value,
    pub preview_png: Option<Vec<u8>>,
    pub game_files: BTreeMap<String, Vec<u8>>,
    pub source_sha256: Option<String>,
    pub compile_cache_key: Option<String>,
    pub phy_hulls: Vec<RawPhyHull>,
}

impl LoadedMprefabBundle {
    pub fn asset_id(&self) -> &str {
        &self.manifest.asset_id
    }

    pub fn model_path(&self) -> &str {
        &self.manifest.model_path
    }
}

/// Lightweight summary row returned by [`discover_mprefab_library`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprefabLibraryEntry {
    pub asset_id: String,
    pub kind: String,
    pub bundle_path: PathBuf,
    pub model_path: String,
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub solid_count: u32,
    pub has_preview: bool,
    pub vis_blocker_count: usize,
    pub zone_count: usize,
}

/// Load and validate an `.mprefab` ZIP archive or unpacked directory containing `manifest.json`.
pub fn load_mprefab_bundle(path: &Path) -> Result<LoadedMprefabBundle, AssetError> {
    if !path.exists() {
        return Err(AssetError::NotFound(path.to_string_lossy().into_owned()));
    }
    let is_archive = path.is_file();
    let (all_entries, canon_path) = if is_archive {
        let bytes = fs::read(path)?;
        let raw = read_zip_archive(&bytes)?;
        (
            raw,
            fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        )
    } else {
        let mut raw = BTreeMap::new();
        collect_dir_entries(path, path, &mut raw)?;
        (
            raw,
            fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        )
    };

    // Case-insensitive entry lookup while normalizing game/ payloads to lowercase POSIX.
    let mut manifest_bytes: Option<&[u8]> = None;
    let mut preview_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut game_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (k, v) in &all_entries {
        let low = k.replace('\\', "/").to_ascii_lowercase();
        let low = low.trim_start_matches('/');
        if low == "manifest.json" {
            manifest_bytes = Some(v.as_slice());
        } else if let Some(rest) = low.strip_prefix("game/") {
            let norm = normalize_mprefab_posix_path(rest).map_err(AssetError::InvalidFormat)?;
            game_files.insert(norm, v.clone());
        } else {
            preview_map.insert(low.to_owned(), v.clone());
        }
    }

    let raw_manifest_slice = manifest_bytes.ok_or_else(|| {
        AssetError::InvalidFormat(format!("missing manifest.json inside `{}`", path.display()))
    })?;
    let raw_manifest: Value = serde_json::from_slice(raw_manifest_slice).map_err(|err| {
        AssetError::InvalidFormat(format!(
            "malformed manifest.json in `{}`: {err}",
            path.display()
        ))
    })?;
    let manifest: MprefabManifest =
        serde_json::from_value(raw_manifest.clone()).map_err(|err| {
            AssetError::InvalidFormat(format!(
                "invalid Schema v1 manifest.json in `{}`: {err}",
                path.display()
            ))
        })?;
    manifest.validate().map_err(AssetError::InvalidFormat)?;

    for req in &manifest.pak_files {
        let norm = normalize_mprefab_posix_path(&req.replace('\\', "/").to_ascii_lowercase())
            .map_err(AssetError::InvalidFormat)?;
        if !game_files.contains_key(&norm) {
            return Err(AssetError::InvalidFormat(format!(
                ".mprefab `{}` missing declared game/ file `{norm}`",
                path.display()
            )));
        }
    }

    let source_sha256 = manifest.source_sha256.clone().or_else(|| {
        raw_manifest
            .get("source")
            .and_then(|s| s.get("sha256"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    });
    let compile_cache_key = raw_manifest
        .get("source")
        .and_then(|s| s.get("compile_cache_key").or_else(|| s.get("cache_key")))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let preview_png = manifest
        .preview
        .as_deref()
        .map(|p| p.trim().replace('\\', "/").to_ascii_lowercase())
        .and_then(|p| preview_map.get(p.trim_start_matches('/')).cloned());

    let phy_hulls = if manifest.is_solid()
        && let Some(stem) = manifest.model_path.strip_suffix(".mdl")
        && let Some(phy_bytes) = game_files.get(&format!("{stem}.phy"))
    {
        parse_phy_bytes(phy_bytes)
            .ok()
            .flatten()
            .map(|m| m.hulls)
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    Ok(LoadedMprefabBundle {
        bundle_path: canon_path,
        is_archive,
        manifest,
        raw_manifest,
        preview_png,
        game_files,
        source_sha256,
        compile_cache_key,
        phy_hulls,
    })
}

/// Write a deterministic `STORE` `.mprefab` ZIP archive atomically to `out_path`.
pub fn write_mprefab_bundle(
    out_path: &Path,
    manifest: &MprefabManifest,
    source_meta: Option<Value>,
    game_files: &BTreeMap<String, Vec<u8>>,
    preview_png: Option<&[u8]>,
) -> Result<(), AssetError> {
    manifest.validate().map_err(AssetError::InvalidFormat)?;
    let mut manifest_val = serde_json::to_value(manifest)
        .map_err(|err| AssetError::InvalidFormat(format!("manifest serialize failed: {err}")))?;
    if let Some(src) = source_meta
        && let Some(obj) = manifest_val.as_object_mut()
    {
        obj.insert("source".to_owned(), src);
    }
    let manifest_json = serde_json::to_vec_pretty(&manifest_val)
        .map_err(|err| AssetError::InvalidFormat(format!("manifest JSON failed: {err}")))?;

    let mut entries = BTreeMap::new();
    entries.insert(
        "manifest.json".to_owned(),
        [manifest_json, b"\n".to_vec()].concat(),
    );
    for (rel, payload) in game_files {
        let norm = normalize_mprefab_posix_path(&rel.replace('\\', "/").to_ascii_lowercase())
            .map_err(AssetError::InvalidFormat)?;
        entries.insert(format!("game/{norm}"), payload.clone());
    }
    if let Some(png) = preview_png {
        let raw_name = manifest.preview.as_deref().unwrap_or("preview.png");
        let norm_name = raw_name.replace('\\', "/");
        if norm_name.starts_with('/') || !is_safe_rel_asset_path(&norm_name) {
            return Err(AssetError::InvalidFormat(format!(
                "unsafe preview path `{raw_name}` in .mprefab manifest"
            )));
        }
        entries.insert(norm_name, png.to_vec());
    }
    let zip_bytes = write_zip_archive(&entries);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    atomic_write_bytes(out_path, &zip_bytes)
}

/// Atomically extract all `game/` payloads of `bundle` under `asset_root` (idempotent overwrite).
pub fn extract_mprefab_to_asset_root(
    bundle: &LoadedMprefabBundle,
    asset_root: &Path,
) -> Result<Vec<PathBuf>, AssetError> {
    let mut written = Vec::with_capacity(bundle.game_files.len());
    for (rel, payload) in &bundle.game_files {
        if !is_safe_rel_asset_path(rel) {
            return Err(AssetError::InvalidFormat(format!(
                "unsafe path `{rel}` in .mprefab `{}`",
                bundle.asset_id()
            )));
        }
        let target = asset_root.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let needs_write = match fs::read(&target) {
            Ok(existing) => existing != *payload,
            Err(_) => true,
        };
        if needs_write {
            atomic_write_bytes(&target, payload)?;
        }
        written.push(target);
    }
    Ok(written)
}

/// Scan `dirs` in deterministic order for valid `.mprefab` archives and unpacked bundle folders.
pub fn discover_mprefab_library(dirs: &[PathBuf]) -> Vec<MprefabLibraryEntry> {
    let mut by_id: BTreeMap<String, MprefabLibraryEntry> = BTreeMap::new();
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        children.sort_by_key(|p| {
            p.file_name()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
        });
        for cand in children {
            let is_mprefab_file = cand.is_file()
                && cand
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("mprefab"));
            let is_mprefab_dir = cand.is_dir() && cand.join("manifest.json").is_file();
            if !is_mprefab_file && !is_mprefab_dir {
                continue;
            }
            let Ok(bundle) = load_mprefab_bundle(&cand) else {
                continue;
            };
            let (bmin, bmax) = bundle.manifest.bounds_hu.normalized();
            by_id
                .entry(bundle.manifest.asset_id.clone())
                .or_insert_with(|| MprefabLibraryEntry {
                    asset_id: bundle.manifest.asset_id.clone(),
                    kind: bundle.manifest.kind.clone(),
                    bundle_path: bundle.bundle_path.clone(),
                    model_path: bundle.manifest.model_path.clone(),
                    bounds_min_hu: bmin,
                    bounds_max_hu: bmax,
                    solid_count: bundle.manifest.collision.solid_count,
                    has_preview: bundle.preview_png.is_some(),
                    vis_blocker_count: bundle.manifest.vis_blockers.len(),
                    zone_count: bundle.manifest.zones.len(),
                });
        }
    }
    by_id.into_values().collect()
}

fn collect_dir_entries(
    dir: &Path,
    root: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), AssetError> {
    let rd = fs::read_dir(dir)?;
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_dir_entries(&path, root, out)?;
        } else if ft.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            let key = rel.to_string_lossy().replace('\\', "/");
            if is_safe_rel_asset_path(&key) {
                out.insert(key, fs::read(&path)?);
            }
        }
    }
    Ok(())
}
