//! Pure-Rust Source StudioMDL (`.mdl` v44–49) header reader & banned-model validator (Raum 2).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::empires_starter::BannedModelsConfig;
use crate::vpk::{AssetError, VpkDirectory, is_safe_rel_asset_path, normalize_vpk_path};

pub const MDL_MAGIC: &[u8; 4] = b"IDST";
/// Source `STUDIOHDR_FLAGS_STATIC_PROP` (`studio.h`): required for `prop_static`.
pub const STUDIOHDR_FLAGS_STATIC_PROP: u32 = 0x0000_0010;

/// Parsed metadata from a Source StudioMDL `.mdl` header (v44–49).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdlHeaderInfo {
    pub version: i32,
    pub checksum: i32,
    pub name: String,
    pub length: i32,
    pub hull_min: [f32; 3],
    pub hull_max: [f32; 3],
    pub view_bbmin: [f32; 3],
    pub view_bbmax: [f32; 3],
    pub flags: u32,
    pub is_static_prop: bool,
    pub skin_count: usize,
    pub textures: Vec<String>,
    pub cdmaterials: Vec<String>,
}

impl MdlHeaderInfo {
    /// Validate this model against `omni/games/empires/banned_models.toml` and `$staticprop`.
    pub fn check_static_prop_rules(&self, skin: i32) -> Option<String> {
        if !self.is_static_prop {
            return Some(format!(
                "model `{}` lacks $staticprop flag (0x10) and cannot be placed as prop_static",
                self.name
            ));
        }
        if let Ok(banned) = BannedModelsConfig::load_default()
            && let Some(reason) = banned.check_static_prop(&self.name, skin)
        {
            return Some(reason);
        }
        None
    }

    /// Computes a safe upward Z offset (HU) to stand a prop flush on a floor surface based on its
    /// parsed `.mdl` `hull_min.z`.
    ///
    /// Rocks, cliffs, foliage, and Empires buildings/walls with underground foundation skirts
    /// naturally sit at `0.0`, while centered rigid props (`hull_min.z < -2.0`, e.g. `girder1`,
    /// `urban_acbox`, `urban_adsign`) are lifted cleanly by `-hull_min.z` so they stand flush.
    pub fn prop_ground_z_offset(&self, model_path: &str) -> f64 {
        let low = model_path.replace('\\', "/").to_ascii_lowercase();
        let embeds_naturally = low.contains("rock")
            || low.contains("cliff")
            || low.contains("/buildings/")
            || low.contains("foundation")
            || is_foliage_model(&low);
        if embeds_naturally {
            return 0.0;
        }
        let z_min = f64::from(self.hull_min[2]);
        if z_min.is_finite() && z_min < -2.0 && z_min > -512.0 {
            -z_min
        } else {
            0.0
        }
    }
}

/// Returns `true` when `model_path` is foliage requiring mandatory VRAD `-StaticPropPolys` flags
/// (`disableselfshadowing = 1`, `ignorenormals = 1` per Hard Source Engine Rules).
pub fn is_foliage_model(model_path: &str) -> bool {
    omni_map::is_foliage_model(model_path)
}

/// Returns the audited safe default skin index for `model_path` (`2` for `rockcliff_cluster*`
/// instead of banned `$ssbump skin 0`, falling back to the first non-banned skin in `0..8`).
pub fn safe_default_skin(model_path: &str, banned: &BannedModelsConfig) -> i32 {
    let preferred = omni_map::safe_default_skin_for_model(model_path);
    if banned.check_static_prop(model_path, preferred).is_none() {
        return preferred;
    }
    for skin in 0..8 {
        if banned.check_static_prop(model_path, skin).is_none() {
            return skin;
        }
    }
    0
}

/// Parse a Source `.mdl` header (`IDST`, versions 44..=49).
pub fn parse_mdl_header(data: &[u8]) -> Result<MdlHeaderInfo, AssetError> {
    if data.len() < 240 || &data[0..4] != MDL_MAGIC {
        return Err(AssetError::InvalidFormat(
            "invalid MDL header (expected `IDST` and >= 240 bytes)".to_owned(),
        ));
    }
    let version = read_i32(data, 4);
    if !(44..=49).contains(&version) {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported MDL version {version} (expected 44..=49)"
        )));
    }
    let checksum = read_i32(data, 8);
    let name = read_fixed_cstr(&data[12..76]).replace('\\', "/");
    let length = read_i32(data, 76);
    let hull_min = read_vec3(data, 104);
    let hull_max = read_vec3(data, 116);
    let view_bbmin = read_vec3(data, 128);
    let view_bbmax = read_vec3(data, 140);
    let flags = read_u32(data, 152);
    let is_static_prop = (flags & STUDIOHDR_FLAGS_STATIC_PROP) != 0;

    let num_textures = read_i32(data, 204).max(0) as usize;
    let tex_index = read_i32(data, 208).max(0) as usize;
    let num_cdtextures = read_i32(data, 212).max(0) as usize;
    let cdtex_index = read_i32(data, 216).max(0) as usize;
    let num_skinfamilies = read_i32(data, 224).max(1) as usize;

    let mut textures = Vec::with_capacity(num_textures.min(256));
    for i in 0..num_textures.min(256) {
        let entry_off = tex_index.saturating_add(i * 64);
        if entry_off + 4 > data.len() {
            break;
        }
        let rel = read_i32(data, entry_off);
        let Some(abs) = entry_off.checked_add_signed(rel as isize) else {
            continue;
        };
        let tex = read_cstr_at(data, abs)
            .replace('\\', "/")
            .trim_matches('/')
            .to_owned();
        if !tex.is_empty() {
            textures.push(tex);
        }
    }

    let mut cdmaterials = Vec::with_capacity(num_cdtextures.min(64));
    for i in 0..num_cdtextures.min(64) {
        let off_pos = cdtex_index.saturating_add(i * 4);
        if off_pos + 4 > data.len() {
            break;
        }
        let str_off = read_i32(data, off_pos).max(0) as usize;
        let dir = read_cstr_at(data, str_off)
            .replace('\\', "/")
            .trim_matches('/')
            .to_owned();
        if !dir.is_empty() {
            cdmaterials.push(dir);
        }
    }

    Ok(MdlHeaderInfo {
        version,
        checksum,
        name,
        length,
        hull_min,
        hull_max,
        view_bbmin,
        view_bbmax,
        flags,
        is_static_prop,
        skin_count: num_skinfamilies,
        textures,
        cdmaterials,
    })
}

/// Read-only Empires `.mdl` asset library backed by `models_dir.vpk`, `models_legacy_dir.vpk`,
/// shared HL2/HL2MP VPKs, and loose `models/` directories (preserving exact on-disk paths on Linux).
#[derive(Debug, Clone)]
pub struct ModelLibrary {
    base_loose_files: BTreeMap<String, PathBuf>,
    base_models: Vec<String>,
    custom_roots: Vec<PathBuf>,
    loose_roots: Vec<PathBuf>,
    loose_files: BTreeMap<String, PathBuf>,
    vpks: Vec<VpkDirectory>,
    models: Vec<String>,
}

impl ModelLibrary {
    pub fn open_empires(game_dir: &Path) -> Result<Self, AssetError> {
        let empires_root = game_dir.parent().unwrap_or(game_dir);
        let mut vpks = Vec::new();
        for path in [
            game_dir.join("models_dir.vpk"),
            game_dir.join("models_legacy_dir.vpk"),
            empires_root.join("hl2").join("hl2_misc_dir.vpk"),
            empires_root.join("hl2").join("hl2_misc.vpk"),
            empires_root.join("hl2mp").join("hl2mp_pak_dir.vpk"),
            empires_root.join("hl2mp").join("hl2mp_pak.vpk"),
        ] {
            if path.is_file()
                && let Ok(vpk) = VpkDirectory::open(&path)
            {
                vpks.push(vpk);
            }
        }
        let mut loose_roots = Vec::new();
        let mut loose_files = BTreeMap::new();
        let mut unique = BTreeSet::new();
        for root in [
            game_dir.to_path_buf(),
            game_dir.join("download"),
            empires_root.join("hl2"),
            empires_root.join("hl2mp"),
        ] {
            if root.join("models").is_dir() {
                collect_loose_models(&root.join("models"), &root, &mut loose_files, &mut unique);
                loose_roots.push(root);
            }
        }
        for vpk in &vpks {
            for entry in vpk.entry_names() {
                if entry.ends_with(".mdl") {
                    unique.insert(entry.to_owned());
                }
            }
        }
        let models: Vec<String> = unique.into_iter().collect();
        Ok(Self {
            base_loose_files: loose_files.clone(),
            base_models: models.clone(),
            custom_roots: Vec::new(),
            loose_roots,
            loose_files,
            vpks,
            models,
        })
    }

    /// Create an empty model library (useful for custom `.mprefab` roots and unit tests).
    pub fn empty() -> Self {
        Self {
            base_loose_files: BTreeMap::new(),
            base_models: Vec::new(),
            custom_roots: Vec::new(),
            loose_roots: Vec::new(),
            loose_files: BTreeMap::new(),
            vpks: Vec::new(),
            models: Vec::new(),
        }
    }

    /// Replace all mounted custom project roots (preserving base VPK/game entries cleanly) so
    /// switching projects never leaks prior project's custom models into the active catalog.
    pub fn set_custom_roots(&mut self, roots: Vec<PathBuf>) {
        self.custom_roots.clear();
        self.loose_files = self.base_loose_files.clone();
        self.models = self.base_models.clone();
        for root in roots {
            self.add_custom_root(root);
        }
    }

    /// Mount or refresh a custom asset root at highest precedence (overriding older custom roots
    /// and VPKs so Live Hot-Reload immediately reads updated `.mdl`/`.vvd`/`.dx90.vtx`/`.phy`).
    pub fn add_custom_root(&mut self, root: PathBuf) {
        if let Some(pos) = self.custom_roots.iter().position(|p| p == &root) {
            self.custom_roots.remove(pos);
        }
        self.custom_roots.push(root.clone());
        let models_dir = root.join("models");
        if !models_dir.is_dir() {
            return;
        }
        let mut unique: BTreeSet<String> = self.models.iter().cloned().collect();
        collect_loose_models_mode(&models_dir, &root, &mut self.loose_files, &mut unique, true);
        self.models = unique.into_iter().collect();
    }

    /// Returns mounted custom roots in registration order (last entry has highest precedence).
    pub fn custom_roots(&self) -> &[PathBuf] {
        &self.custom_roots
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Returns all sorted, deduplicated `.mdl` paths across mounted VPKs and loose `models/`.
    pub fn all_models(&self) -> &[String] {
        &self.models
    }

    /// Tells whether `rel_path` exists in a mounted folder or VPK; reads no file contents.
    pub fn has_model(&self, rel_path: &str) -> bool {
        let norm = normalize_vpk_path(rel_path);
        self.models.binary_search(&norm).is_ok()
            || (is_safe_rel_asset_path(&norm)
                && self
                    .custom_roots
                    .iter()
                    .chain(&self.loose_roots)
                    .any(|root| root.join(&norm).is_file()))
    }

    /// List `.mdl` entries across mounted VPKs matching case-insensitive substring `query`.
    pub fn search_models(&self, query: &str, limit: usize) -> Vec<String> {
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        let cap = limit.max(1);
        self.models
            .iter()
            .filter(|entry| q.is_empty() || entry.contains(&q))
            .take(cap)
            .cloned()
            .collect()
    }

    /// Read raw model asset bytes (`.mdl`, `.vvd`, `.dx90.vtx`, etc.) from custom roots,
    /// loose files, or VPKs (latest custom root always wins for Live Hot-Reload).
    pub fn read_asset_bytes(&self, rel_path: &str) -> Result<Vec<u8>, AssetError> {
        let norm = normalize_vpk_path(rel_path);
        if !is_safe_rel_asset_path(&norm) {
            return Err(AssetError::InvalidFormat(format!(
                "unsafe model asset path `{rel_path}`"
            )));
        }
        for root in self.custom_roots.iter().rev() {
            let full = root.join(&norm);
            if full.is_file() {
                return Ok(fs::read(full)?);
            }
        }
        if let Some(full) = self.loose_files.get(&norm)
            && full.is_file()
        {
            return Ok(fs::read(full)?);
        }
        for root in &self.loose_roots {
            let full = root.join(&norm);
            if full.is_file() {
                return Ok(fs::read(full)?);
            }
        }
        for vpk in &self.vpks {
            if vpk.contains(&norm) {
                return vpk.read_entry(&norm);
            }
        }
        Err(AssetError::NotFound(norm))
    }

    /// Read and parse an `.mdl` header from loose files or mounted VPKs (case-insensitive on Linux).
    pub fn inspect_model(&self, rel_path: &str) -> Result<MdlHeaderInfo, AssetError> {
        let bytes = self.read_asset_bytes(rel_path)?;
        parse_mdl_header(&bytes)
    }

    /// Load and parse full LOD0 static geometry (`.mdl` + `.vvd` + `.dx90.vtx`) for `rel_path`.
    pub fn load_mesh(
        &self,
        rel_path: &str,
        skin: i32,
    ) -> Result<crate::mdl_mesh::MdlMesh, AssetError> {
        crate::mdl_mesh::load_mdl_mesh_from_library(self, rel_path, skin)
    }

    /// Load and parse read-only IVP convex collision hulls from the sibling `.phy` asset.
    ///
    /// Replaces a case-insensitive `.mdl` suffix with `.phy`, searches loose files and mounted
    /// VPKs via [`Self::read_asset_bytes`], and returns `None` when absent, empty, or malformed.
    pub fn load_model_phy(&self, model_path: &str) -> Option<crate::phy::RawPhyModel> {
        let norm = normalize_vpk_path(model_path);
        let phy_path = if let Some(stem) = norm.strip_suffix(".mdl") {
            format!("{stem}.phy")
        } else if norm.ends_with(".phy") {
            norm
        } else {
            format!("{norm}.phy")
        };
        let bytes = self.read_asset_bytes(&phy_path).ok()?;
        crate::phy::parse_phy_bytes(&bytes).ok().flatten()
    }
}

fn collect_loose_models(
    dir: &Path,
    root: &Path,
    loose_files: &mut BTreeMap<String, PathBuf>,
    out: &mut BTreeSet<String>,
) {
    collect_loose_models_mode(dir, root, loose_files, out, false);
}

fn collect_loose_models_mode(
    dir: &Path,
    root: &Path,
    loose_files: &mut BTreeMap<String, PathBuf>,
    out: &mut BTreeSet<String>,
    overwrite: bool,
) {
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
            collect_loose_models_mode(&path, root, loose_files, out, overwrite);
        } else if ft.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && (ext.eq_ignore_ascii_case("mdl")
                || ext.eq_ignore_ascii_case("vvd")
                || ext.eq_ignore_ascii_case("vtx")
                || ext.eq_ignore_ascii_case("phy"))
            && let Ok(rel) = path.strip_prefix(root)
        {
            let key = normalize_vpk_path(&rel.to_string_lossy());
            let is_mdl = ext.eq_ignore_ascii_case("mdl");
            if overwrite {
                loose_files.insert(key.clone(), path);
            } else {
                loose_files.entry(key.clone()).or_insert(path);
            }
            if is_mdl {
                out.insert(key);
            }
        }
    }
}

fn read_fixed_cstr(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn read_cstr_at(data: &[u8], offset: usize) -> String {
    if offset >= data.len() {
        return String::new();
    }
    let slice = &data[offset..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

#[inline]
fn read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn read_f32(d: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn read_vec3(d: &[u8], off: usize) -> [f32; 3] {
    [read_f32(d, off), read_f32(d, off + 4), read_f32(d, off + 8)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_synthetic_v48_mdl_header_and_checks_staticprop() {
        let mut buf = vec![0u8; 320];
        buf[0..4].copy_from_slice(MDL_MAGIC);
        buf[4..8].copy_from_slice(&48i32.to_le_bytes());
        buf[12..34].copy_from_slice(b"props/test_crate.mdl\0\0");
        buf[76..80].copy_from_slice(&320i32.to_le_bytes());
        buf[104..108].copy_from_slice(&(-16.0f32).to_le_bytes());
        buf[116..120].copy_from_slice(&16.0f32.to_le_bytes());
        buf[152..156].copy_from_slice(&STUDIOHDR_FLAGS_STATIC_PROP.to_le_bytes());
        buf[224..228].copy_from_slice(&2i32.to_le_bytes()); // 2 skins

        let hdr = parse_mdl_header(&buf).expect("parse mdl");
        assert_eq!(hdr.version, 48);
        assert_eq!(hdr.name, "props/test_crate.mdl");
        assert!(hdr.is_static_prop);
        assert_eq!(hdr.skin_count, 2);
        assert_eq!(hdr.hull_min[0], -16.0);
        assert_eq!(hdr.hull_max[0], 16.0);
        assert!(hdr.check_static_prop_rules(0).is_none());
    }
}
