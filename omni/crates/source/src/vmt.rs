//! Empires `MaterialLibrary` (VPK + loose `materials/` -> VMT render hints & RGBA8 textures).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub use crate::vmt_parse::{
    VmtRenderHints, parse_vmt_basetexture, parse_vmt_include, parse_vmt_render_hints,
};
use crate::vmt_parse::{normalize_material_ref, parse_vmt_overrides};
use crate::vpk::{AssetError, VpkDirectory, is_safe_rel_asset_path, normalize_vpk_path};
use crate::vtf::{VtfSpriteSheet, decode_vtf_rgba8, parse_vtf_sprite_sheet};

/// Decoded RGBA8 texture ready for upload to `omni-view` / `wgpu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTexture {
    pub material: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Decoded `WorldVertexTransition` (or single-layer) material with optional secondary layer and blend mask.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedBlendMaterial {
    pub material: String,
    pub base: DecodedTexture,
    pub base2: Option<DecodedTexture>,
    pub blend_modulate: Option<DecodedTexture>,
    pub base_transform: [f32; 4],
    pub base2_transform: [f32; 4],
    pub blend_mask_transform: [f32; 4],
    /// `$seamless_scale`, if the texture is projected from three sides.
    pub seamless_scale: Option<f32>,
}

/// Read-only material & texture loader backed by Empires VPK archives and loose `materials/`.
#[derive(Debug, Clone)]
pub struct MaterialLibrary {
    base_loose_roots: Vec<PathBuf>,
    base_loose_files: BTreeMap<String, PathBuf>,
    base_materials: BTreeSet<String>,
    custom_roots: Vec<PathBuf>,
    loose_roots: Vec<PathBuf>,
    loose_files: BTreeMap<String, PathBuf>,
    custom_files: BTreeSet<String>,
    vpks: Vec<VpkDirectory>,
    materials: Vec<String>,
}

impl MaterialLibrary {
    /// Mount Empires + shared HL2 VPKs and loose `materials/` directories in `gameinfo.txt` order.
    pub fn open_empires(game_dir: &Path) -> Result<Self, AssetError> {
        let mut loose_roots = Vec::new();
        let mut vpks = Vec::new();
        let empires_root = game_dir.parent().unwrap_or(game_dir);

        let vpk_candidates = [
            game_dir.join("materials_dir.vpk"),
            game_dir.join("materials_legacy_dir.vpk"),
            game_dir.join("models_dir.vpk"),
            game_dir.join("models_legacy_dir.vpk"),
            empires_root.join("hl2").join("hl2_textures_dir.vpk"),
            empires_root.join("hl2").join("hl2_textures.vpk"),
            empires_root.join("hl2").join("hl2_misc_dir.vpk"),
            empires_root.join("hl2").join("hl2_misc.vpk"),
            empires_root.join("hl2mp").join("hl2mp_pak_dir.vpk"),
            empires_root.join("hl2mp").join("hl2mp_pak.vpk"),
        ];
        for path in vpk_candidates {
            if path.is_file()
                && let Ok(vpk) = VpkDirectory::open(&path)
            {
                vpks.push(vpk);
            }
        }

        let loose_candidates = [
            game_dir.to_path_buf(),
            game_dir.join("download"),
            empires_root.join("hl2"),
            empires_root.join("hl2mp"),
        ];
        for root in loose_candidates {
            if root.join("materials").is_dir() {
                loose_roots.push(root);
            }
        }

        let mut library = Self::from_sources(loose_roots, vpks);
        library.add_builtin_materials();
        Ok(library)
    }

    /// Lists the ground materials built into Omni; their files are never needed on disk.
    fn add_builtin_materials(&mut self) {
        for m in omni_map::TERRAIN_MATERIALS {
            self.base_materials.insert(m.name.to_owned());
        }
        self.materials = self.base_materials.iter().cloned().collect();
    }

    /// Construct a library from explicit loose roots and already-opened VPKs (great for tests).
    pub fn from_sources(loose_roots: Vec<PathBuf>, vpks: Vec<VpkDirectory>) -> Self {
        let mut set = BTreeSet::new();
        let mut loose_files = BTreeMap::new();
        for vpk in &vpks {
            for entry in vpk.entry_names() {
                if let Some(mat) = strip_material_vmt(entry) {
                    set.insert(mat.to_owned());
                }
            }
        }
        for root in &loose_roots {
            collect_loose_materials(
                &root.join("materials"),
                root,
                &mut loose_files,
                None,
                &mut set,
                false,
            );
        }
        Self {
            base_loose_roots: loose_roots.clone(),
            base_loose_files: loose_files.clone(),
            base_materials: set.clone(),
            custom_roots: Vec::new(),
            loose_roots,
            loose_files,
            custom_files: BTreeSet::new(),
            vpks,
            materials: set.into_iter().collect(),
        }
    }

    /// Mount an extra loose project/custom asset root at highest precedence (overriding VPKs/older
    /// roots) and mark its discovered materials as custom (for skybox `CUSTOM` badges, Paket 6.3b).
    pub fn add_custom_root(&mut self, dir: PathBuf) {
        if !dir.join("materials").is_dir() {
            return;
        }
        if let Some(pos) = self.custom_roots.iter().position(|p| p == &dir) {
            self.custom_roots.remove(pos);
        }
        self.custom_roots.push(dir.clone());
        if let Some(pos) = self.loose_roots.iter().position(|p| p == &dir) {
            self.loose_roots.remove(pos);
        }
        self.loose_roots.insert(0, dir.clone());
        let mut set: BTreeSet<String> = self.materials.iter().cloned().collect();
        collect_loose_materials(
            &dir.join("materials"),
            &dir,
            &mut self.loose_files,
            Some(&mut self.custom_files),
            &mut set,
            true,
        );
        self.materials = set.into_iter().collect();
    }

    /// Replace all mounted custom project roots (preserving base VPK/game entries cleanly) so
    /// switching projects never leaks prior project's custom materials into the active catalog.
    pub fn set_custom_roots(&mut self, roots: Vec<PathBuf>) {
        self.custom_roots.clear();
        self.loose_roots = self.base_loose_roots.clone();
        self.loose_files = self.base_loose_files.clone();
        self.custom_files.clear();
        self.materials = self.base_materials.iter().cloned().collect();
        for root in roots {
            self.add_custom_root(root);
        }
    }

    pub(crate) fn is_custom_asset(&self, rel_path: &str) -> bool {
        let norm = normalize_vpk_path(rel_path);
        if self.custom_files.contains(&norm) {
            return true;
        }
        self.has_asset(&norm) && !self.vpks.iter().any(|v| v.contains(&norm))
    }

    pub fn len(&self) -> usize {
        self.materials.len()
    }

    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    pub fn all_materials(&self) -> &[String] {
        &self.materials
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<String> {
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        let cap = limit.max(1);
        self.materials
            .iter()
            .filter(|m| q.is_empty() || m.contains(&q))
            .take(cap)
            .cloned()
            .collect()
    }

    /// Fast O(log N) existence check across loose index, loose roots, and VPK directories.
    pub fn has_asset(&self, rel_path: &str) -> bool {
        let norm = normalize_vpk_path(rel_path);
        if !is_safe_rel_asset_path(&norm) {
            return false;
        }
        if self.loose_files.contains_key(&norm) {
            return true;
        }
        if self.loose_roots.iter().any(|r| r.join(&norm).is_file()) {
            return true;
        }
        self.vpks.iter().any(|v| v.contains(&norm))
            || builtin_material(&norm).is_some()
            || norm.starts_with(&format!("materials/{}.", omni_map::LABEL_MATERIAL))
    }

    /// Read raw file bytes (`materials/...`) checking loose roots first (case-insensitive), then VPKs.
    pub fn read_asset_bytes(&self, rel_path: &str) -> Result<Vec<u8>, AssetError> {
        let norm = normalize_vpk_path(rel_path);
        if !is_safe_rel_asset_path(&norm) {
            return Err(AssetError::InvalidFormat(format!(
                "unsafe material asset path `{rel_path}`"
            )));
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
        if let Some(m) = builtin_material(&norm) {
            return Ok(m.vmt_text().into_bytes());
        }
        if let Some(label) = crate::label_font::label_file(&norm) {
            return Ok(label);
        }
        Err(AssetError::NotFound(norm))
    }

    pub fn read_vmt(&self, material: &str) -> Result<String, AssetError> {
        let norm = normalize_material_ref(material);
        let bytes = self.read_asset_bytes(&format!("materials/{norm}.vmt"))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Resolve the first existing VMT material path from a StudioMDL's `material_candidates`.
    pub fn resolve_first_material(&self, candidates: &[String]) -> Option<String> {
        for cand in candidates {
            let norm = normalize_material_ref(cand);
            if !norm.is_empty() && self.has_asset(&format!("materials/{norm}.vmt")) {
                return Some(norm);
            }
        }
        None
    }

    /// Read parsed VMT render hints (`$alphatest`, `$translucent`, `$nocull`, `$color`, base tex),
    /// following Valve `Patch` `include` chains up to 4 hops with accurate override semantics.
    pub fn read_vmt_hints(&self, material: &str) -> Result<VmtRenderHints, AssetError> {
        self.resolve_vmt_hints(&normalize_material_ref(material), 0)
    }

    fn resolve_vmt_hints(
        &self,
        material: &str,
        depth: usize,
    ) -> Result<VmtRenderHints, AssetError> {
        if depth > 4 {
            return Err(AssetError::InvalidFormat(format!(
                "VMT include cycle while resolving `{material}`"
            )));
        }
        let vmt_text = self.read_vmt(material)?;
        let ov = parse_vmt_overrides(&vmt_text);
        if let Some(included) = ov.include.clone()
            && let Ok(base) = self.resolve_vmt_hints(&included, depth + 1)
        {
            return Ok(ov.apply_over(base));
        }
        Ok(ov.into_hints())
    }

    /// Resolve a material's VMT (`$basetexture`, following `Patch` `include` up to 4 hops),
    /// read its `.vtf`, and decode the full-resolution mip into RGBA8.
    pub fn load_rgba(&self, material: &str) -> Result<DecodedTexture, AssetError> {
        let norm = normalize_material_ref(material);
        let hints = self.read_vmt_hints(&norm)?;
        let base_tex = hints.basetexture.or(hints.basetexture2).ok_or_else(|| {
            AssetError::InvalidFormat(format!("VMT `{norm}` has no `$basetexture`"))
        })?;
        self.decode_texture_path(&norm, &base_tex)
    }

    /// Decode `$basetexture` (required) plus optional `$basetexture2` and `$blendmodulatetexture`.
    /// Missing or corrupt optional secondary/mask VTFs degrade cleanly to `None`.
    pub fn load_blend_material(&self, material: &str) -> Result<DecodedBlendMaterial, AssetError> {
        let norm = normalize_material_ref(material);
        let hints = self.read_vmt_hints(&norm)?;
        let base_tex = hints
            .basetexture
            .as_deref()
            .or(hints.basetexture2.as_deref())
            .ok_or_else(|| {
                AssetError::InvalidFormat(format!("VMT `{norm}` has no `$basetexture`"))
            })?;
        let base = self.decode_texture_path(&norm, base_tex)?;
        let base2 = hints
            .basetexture2
            .as_deref()
            .and_then(|tex| self.decode_texture_path(tex, tex).ok());
        let blend_modulate = hints
            .blendmodulatetexture
            .as_deref()
            .and_then(|tex| self.decode_texture_path(tex, tex).ok());
        Ok(DecodedBlendMaterial {
            material: norm,
            base,
            base2,
            blend_modulate,
            base_transform: hints.basetexture_transform,
            base2_transform: hints.basetexture2_transform,
            blend_mask_transform: hints.blend_mask_transform,
            seamless_scale: hints.seamless_scale,
        })
    }

    fn decode_texture_path(
        &self,
        label: &str,
        tex_path: &str,
    ) -> Result<DecodedTexture, AssetError> {
        let vtf_bytes = self.read_asset_bytes(&format!("materials/{tex_path}.vtf"))?;
        let img = decode_vtf_rgba8(&vtf_bytes).map_err(AssetError::InvalidFormat)?;
        Ok(DecodedTexture {
            material: label.to_owned(),
            width: img.width,
            height: img.height,
            rgba8: img.rgba8,
        })
    }

    /// Resolve a material's VMT `$basetexture`, read its `.vtf`, and parse its optional
    /// VTF 7.3+ sprite-sheet resource (`[0x10, 0x00, 0x00]`).
    pub fn load_sprite_sheet(&self, material: &str) -> Option<VtfSpriteSheet> {
        let norm = normalize_material_ref(material);
        let hints = self.read_vmt_hints(&norm).ok()?;
        let base_tex = hints.basetexture.or(hints.basetexture2)?;
        let vtf_bytes = self
            .read_asset_bytes(&format!("materials/{base_tex}.vtf"))
            .ok()?;
        parse_vtf_sprite_sheet(&vtf_bytes)
    }
}

/// Ground material built into Omni for the file `materials/<name>.vmt`.
pub(crate) fn builtin_material(rel_path: &str) -> Option<&'static omni_map::TerrainMaterial> {
    if !rel_path.ends_with(".vmt") {
        return None;
    }
    omni_map::terrain_material(rel_path)
}

fn strip_material_vmt(entry: &str) -> Option<&str> {
    entry.strip_prefix("materials/")?.strip_suffix(".vmt")
}

fn collect_loose_materials(
    current: &Path,
    root: &Path,
    loose_files: &mut BTreeMap<String, PathBuf>,
    mut custom_files: Option<&mut BTreeSet<String>>,
    out: &mut BTreeSet<String>,
    overwrite: bool,
) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_loose_materials(
                &path,
                root,
                loose_files,
                custom_files.as_deref_mut(),
                out,
                overwrite,
            );
        } else if ft.is_file()
            && let Ok(rel) = path.strip_prefix(root)
            && let Some(rel_str) = rel.to_str()
        {
            let norm = normalize_vpk_path(rel_str);
            if norm.ends_with(".vmt") || norm.ends_with(".vtf") {
                if overwrite {
                    loose_files.insert(norm.clone(), path);
                } else {
                    loose_files.entry(norm.clone()).or_insert(path);
                }
                if let Some(cf) = custom_files.as_deref_mut() {
                    cf.insert(norm.clone());
                }
                if let Some(mat) = strip_material_vmt(&norm) {
                    out.insert(mat.to_owned());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_path_traversal_on_loose_read() {
        let lib = MaterialLibrary::from_sources(vec![PathBuf::from(".")], Vec::new());
        assert!(lib.read_asset_bytes("../../etc/passwd").is_err());
        assert!(lib.read_asset_bytes("C:/Windows/win.ini").is_err());
    }
}
