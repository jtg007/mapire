//! Pure-Rust automatic custom-asset scanner & lossless Lump-40 BSP Pakfile packer (Paket 3.3).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::{
    CustomAssetSource, OfficialContent, atomic_write_bytes, discover_game_custom_sources,
    is_bsp_cubemap_vtf, normalize_material_name, resolve_existing_file,
};
use crate::bsp_pak::{
    BspLumpDirEntry, LUMP_PAKFILE, list_bsp_pakfile_names, pack_files_into_bsp_bytes,
    parse_bsp_header, read_bsp_pakfile_entries,
};
use crate::bsp_telemetry::parse_bsp_entities_from_bytes;
use crate::builtin_materials::builtin_material_file;
use crate::mdl::parse_mdl_header;
use crate::vpk::{AssetError, is_safe_rel_asset_path, normalize_vpk_path};

pub use crate::bsp_autopak_scan::extract_vmt_asset_refs;

const LUMP_GAME_LUMP: usize = 35;
const LUMP_TEXDATA_STRING_DATA: usize = 43;
const SPRP_ID: u32 = u32::from_be_bytes(*b"sprp");

const SKY_SUFFIXES: &[&str] = &["bk", "dn", "ft", "lf", "rt", "up"];
const MODEL_COMPANIONS: &[&str] = &[
    ".vvd",
    ".dx90.vtx",
    ".dx80.vtx",
    ".sw.vtx",
    ".vtx",
    ".phy",
    ".ani",
];
const MATERIAL_ENTITY_KEYS: &[&str] = &["material", "overlaymaterial", "detailmaterial"];
const SOUND_PREFIX_CHARS: &[char] = &[
    '*', '#', '@', '>', '<', '^', ')', '(', '}', '!', '$', '?', '&', '~', '`', '+', '%',
];

/// Input parameters for [`auto_pack_bsp`].
#[derive(Debug, Clone)]
pub struct AutoPakRequest {
    pub bsp_path: PathBuf,
    pub game_dir: PathBuf,
    pub search_roots: Vec<PathBuf>,
    pub map_name: Option<String>,
}

/// Structured result returned by [`auto_pack_bsp`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoPakReport {
    pub packed: Vec<String>,
    pub already_in_bsp: Vec<String>,
    pub official_count: usize,
    pub missing: Vec<String>,
    pub pakfile_bytes: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<String>,
}

/// Scans `req.bsp_path` for referenced non-official assets (including `empires/custom/*` and
/// custom 6-face `skyname` `.vmt`/`.vtf` files) and packs them losslessly into Lump 40.
pub fn auto_pack_bsp(req: &AutoPakRequest) -> Result<AutoPakReport, AssetError> {
    let bsp_bytes = fs::read(&req.bsp_path)?;
    let (_version, lumps) = parse_bsp_header(&bsp_bytes)?;
    let existing_names = list_bsp_pakfile_names(&bsp_bytes)?;
    let existing_stored = read_bsp_pakfile_entries(&bsp_bytes)?;
    let official = OfficialContent::load(&req.game_dir)?;
    let custom_sources = discover_game_custom_sources(&req.game_dir);

    let mut collector = AssetCollector {
        official,
        search_roots: req.search_roots.clone(),
        custom_sources,
        existing_names,
        existing_stored,
        packed: BTreeMap::new(),
        already_in_bsp: BTreeSet::new(),
        official_hits: BTreeSet::new(),
        missing: BTreeSet::new(),
        seen: BTreeSet::new(),
        diagnostics: Vec::new(),
    };

    let tex_lump = lumps[LUMP_TEXDATA_STRING_DATA];
    let tex_slice =
        &bsp_bytes[tex_lump.offset as usize..(tex_lump.offset + tex_lump.length) as usize];
    for raw_mat in tex_slice.split(|&b| b == 0) {
        let s = String::from_utf8_lossy(raw_mat).trim().to_owned();
        if !s.is_empty() {
            collector.material(&s, true);
        }
    }

    let entities = parse_bsp_entities_from_bytes(&bsp_bytes)?;
    for ent in &entities {
        scan_entity_assets(ent, &mut collector);
    }

    let (sprp_models, sprp_diags) = parse_static_prop_models(&bsp_bytes, lumps[LUMP_GAME_LUMP]);
    collector.diagnostics.extend(sprp_diags);
    for mdl in sprp_models {
        collector.model(&mdl);
    }

    let map_stem = req
        .map_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_ascii_lowercase())
        .or_else(|| {
            req.bsp_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
        })
        .unwrap_or_default();
    if !map_stem.is_empty() {
        collector.material(&format!("maps/{map_stem}"), false);
        collector.material(&format!("vgui/maps/{map_stem}"), false);
        collector.file(&format!("resource/maps/{map_stem}.txt"), false);
    }

    let mut pakfile_bytes = lumps[LUMP_PAKFILE].length as usize;
    if !collector.packed.is_empty() {
        let pairs: Vec<(&str, &[u8])> = collector
            .packed
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let updated_bsp = pack_files_into_bsp_bytes(&bsp_bytes, &pairs)?;
        let (_v, updated_lumps) = parse_bsp_header(&updated_bsp)?;
        pakfile_bytes = updated_lumps[LUMP_PAKFILE].length as usize;
        atomic_write_bytes(&req.bsp_path, &updated_bsp)?;
    }

    if !collector.missing.is_empty() {
        let preview: Vec<&str> = collector
            .missing
            .iter()
            .take(6)
            .map(String::as_str)
            .collect();
        collector.diagnostics.push(format!(
            "{} referenced asset(s) missing locally and not in stock VPKs: {}",
            collector.missing.len(),
            preview.join(", ")
        ));
    }

    Ok(AutoPakReport {
        packed: collector.packed.into_keys().collect(),
        already_in_bsp: collector.already_in_bsp.into_iter().collect(),
        official_count: collector.official_hits.len(),
        missing: collector.missing.into_iter().collect(),
        pakfile_bytes,
        diagnostics: collector.diagnostics,
    })
}

fn scan_entity_assets(ent: &[(String, String)], collector: &mut AssetCollector) {
    let cls = ent
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("classname"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_default();

    if cls == "worldspawn" {
        if let Some((_, sky)) = ent.iter().find(|(k, _)| k.eq_ignore_ascii_case("skyname")) {
            let sky_clean = sky.trim();
            if !sky_clean.is_empty() {
                let trimmed_stem = sky_clean.strip_suffix('_');
                for suf in SKY_SUFFIXES {
                    collector.material(&format!("skybox/{sky_clean}{suf}"), true);
                    collector.material(&format!("skybox/{sky_clean}_hdr{suf}"), false);
                    collector.material(&format!("skybox/{sky_clean}hdr{suf}"), false);
                    if let Some(stem) = trimmed_stem {
                        collector.material(&format!("skybox/{stem}_hdr_{suf}"), false);
                    }
                }
            }
        }
        if let Some((_, detail)) = ent
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("detailvbsp"))
        {
            let clean = detail.trim();
            if !clean.is_empty() {
                let required = !clean.eq_ignore_ascii_case("detail.vbsp");
                collector.file(clean, required);
            }
        }
    }

    for (raw_k, raw_v) in ent {
        let k = raw_k.to_ascii_lowercase();
        let val = raw_v.trim();
        if val.is_empty() {
            continue;
        }
        let low = val.to_ascii_lowercase();
        if MATERIAL_ENTITY_KEYS.contains(&k.as_str()) {
            if k == "material"
                && val
                    .trim_start_matches('-')
                    .bytes()
                    .all(|b| b.is_ascii_digit())
            {
                continue;
            }
            collector.material(val, true);
        } else if (k == "texture" && cls == "infodecal")
            || (k == "model" && (low.ends_with(".vmt") || low.ends_with(".spr")))
        {
            collector.material(val, true);
        } else if k == "model" && low.ends_with(".mdl") {
            collector.model(val);
        } else if k == "message" && cls == "ambient_generic" {
            let snd = val.trim_start_matches(SOUND_PREFIX_CHARS).trim();
            let snd_low = snd.to_ascii_lowercase();
            if snd_low.ends_with(".wav") || snd_low.ends_with(".mp3") {
                let rel = if snd_low.starts_with("sound/") {
                    snd.to_owned()
                } else {
                    format!("sound/{snd}")
                };
                collector.file(&rel, false);
            }
        }
    }
}

struct AssetCollector {
    official: OfficialContent,
    search_roots: Vec<PathBuf>,
    custom_sources: Vec<CustomAssetSource>,
    existing_names: BTreeSet<String>,
    existing_stored: BTreeMap<String, Vec<u8>>,
    packed: BTreeMap<String, Vec<u8>>,
    already_in_bsp: BTreeSet<String>,
    official_hits: BTreeSet<String>,
    missing: BTreeSet<String>,
    seen: BTreeSet<String>,
    diagnostics: Vec<String>,
}

enum LocateHit {
    InBsp,
    Official,
    PackFile(PathBuf),
    PackCustom(usize),
    /// Ground material that ships with the editor.
    PackBuiltin(Vec<u8>),
    Missing,
}

impl AssetCollector {
    fn locate(&self, rel: &str) -> LocateHit {
        if self.existing_names.contains(rel) {
            return LocateHit::InBsp;
        }
        for root in &self.search_roots {
            if let Some(p) = resolve_existing_file(root, rel) {
                return LocateHit::PackFile(p);
            }
        }
        if self.official.contains(rel) {
            return LocateHit::Official;
        }
        for (idx, src) in self.custom_sources.iter().enumerate() {
            if src.contains(rel) {
                return LocateHit::PackCustom(idx);
            }
        }
        builtin_material_file(rel).map_or(LocateHit::Missing, LocateHit::PackBuiltin)
    }

    fn exists(&self, rel: &str) -> bool {
        !matches!(self.locate(rel), LocateHit::Missing)
    }

    fn file(&mut self, raw_rel: &str, required: bool) -> Option<Vec<u8>> {
        let rel = normalize_vpk_path(raw_rel);
        if rel.is_empty() || !is_safe_rel_asset_path(&rel) {
            return None;
        }
        if self.seen.contains(&rel) {
            return self
                .packed
                .get(&rel)
                .or_else(|| self.existing_stored.get(&rel))
                .cloned();
        }
        self.seen.insert(rel.clone());

        match self.locate(&rel) {
            LocateHit::InBsp => {
                self.already_in_bsp.insert(rel.clone());
                let stored = self.existing_stored.get(&rel).cloned();
                if stored.is_none() && (rel.ends_with(".vmt") || rel.ends_with(".mdl")) {
                    self.diagnostics.push(format!(
                        "compressed Lump-40 entry `{rel}` skipped for transitive asset scan"
                    ));
                }
                stored
            }
            LocateHit::Official => {
                self.official_hits.insert(rel);
                None
            }
            LocateHit::PackFile(path) => match fs::read(&path) {
                Ok(data) => {
                    self.packed.insert(rel, data.clone());
                    Some(data)
                }
                Err(err) => {
                    self.diagnostics.push(format!(
                        "cannot read custom asset `{}`: {err}",
                        path.display()
                    ));
                    None
                }
            },
            LocateHit::PackBuiltin(data) => {
                self.packed.insert(rel, data.clone());
                Some(data)
            }
            LocateHit::PackCustom(idx) => match self.custom_sources[idx].read_if_present(&rel) {
                Ok(Some(data)) => {
                    self.packed.insert(rel, data.clone());
                    Some(data)
                }
                Ok(None) => None,
                Err(msg) => {
                    self.diagnostics.push(msg);
                    None
                }
            },
            LocateHit::Missing => {
                if required {
                    self.missing.insert(rel);
                }
                None
            }
        }
    }

    fn material(&mut self, raw_name: &str, required: bool) {
        let norm = normalize_material_name(raw_name);
        if norm.is_empty() {
            return;
        }
        let vmt_rel = format!("materials/{norm}.vmt");
        let Some(bytes) = self.file(&vmt_rel, required) else {
            return;
        };
        let text = String::from_utf8_lossy(&bytes);
        let (textures, sub_mats) = extract_vmt_asset_refs(&text);
        for tex in textures {
            let vtf_rel = format!("materials/{tex}.vtf");
            let req = !is_bsp_cubemap_vtf(&vtf_rel);
            self.file(&vtf_rel, req);
        }
        for sub in sub_mats {
            self.material(&sub, true);
        }
    }

    fn model(&mut self, raw_name: &str) {
        let rel = normalize_vpk_path(raw_name);
        if !rel.ends_with(".mdl") {
            return;
        }
        let Some(mdl_bytes) = self.file(&rel, true) else {
            return;
        };
        let stem = &rel[..rel.len() - 4];
        for suf in MODEL_COMPANIONS {
            self.file(&format!("{stem}{suf}"), false);
        }
        let Ok(hdr) = parse_mdl_header(&mdl_bytes) else {
            self.diagnostics.push(format!(
                "custom model `{rel}` header unreadable; its VMT materials were not scanned"
            ));
            return;
        };
        let cds: Vec<String> = if hdr.cdmaterials.is_empty() {
            vec![String::new()]
        } else {
            hdr.cdmaterials
                .iter()
                .map(|c| {
                    let clean = normalize_vpk_path(c);
                    if clean.is_empty() || clean.ends_with('/') {
                        clean
                    } else {
                        format!("{clean}/")
                    }
                })
                .collect()
        };
        for tex in &hdr.textures {
            let candidates: Vec<String> = cds.iter().map(|cd| format!("{cd}{tex}")).collect();
            let chosen = candidates
                .iter()
                .find(|c| self.exists(&format!("materials/{}.vmt", normalize_material_name(c))))
                .or_else(|| candidates.first());
            if let Some(mat) = chosen {
                self.material(mat, true);
            }
        }
    }
}

fn parse_static_prop_models(bsp_bytes: &[u8], lump: BspLumpDirEntry) -> (Vec<String>, Vec<String>) {
    let raw = &bsp_bytes[lump.offset as usize..(lump.offset + lump.length) as usize];
    if raw.len() < 4 {
        return (Vec::new(), Vec::new());
    }
    let count = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if count <= 0 || 4 + (count as usize).saturating_mul(16) > raw.len() {
        return (Vec::new(), Vec::new());
    }
    for idx in 0..count as usize {
        let base = 4 + idx * 16;
        let id = u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
        let flags = u16::from_le_bytes([raw[base + 4], raw[base + 5]]);
        let offset =
            i32::from_le_bytes([raw[base + 8], raw[base + 9], raw[base + 10], raw[base + 11]]);
        let length = i32::from_le_bytes([
            raw[base + 12],
            raw[base + 13],
            raw[base + 14],
            raw[base + 15],
        ]);
        if id != SPRP_ID {
            continue;
        }
        if (flags & 1) != 0 {
            return (
                Vec::new(),
                vec!["compressed sprp game lump: static prop models were not scanned".to_owned()],
            );
        }
        let Ok(off) = usize::try_from(offset) else {
            return (
                Vec::new(),
                vec!["malformed sprp game lump offset: static prop models skipped".to_owned()],
            );
        };
        let Ok(len) = usize::try_from(length) else {
            return (
                Vec::new(),
                vec!["malformed sprp game lump length: static prop models skipped".to_owned()],
            );
        };
        let lump_end = off.saturating_add(len);
        if len < 4 || lump_end > bsp_bytes.len() {
            return (
                Vec::new(),
                vec!["out-of-bounds sprp game lump: static prop models skipped".to_owned()],
            );
        }
        let entries = i32::from_le_bytes([
            bsp_bytes[off],
            bsp_bytes[off + 1],
            bsp_bytes[off + 2],
            bsp_bytes[off + 3],
        ]);
        if entries < 0
            || off
                .saturating_add(4)
                .saturating_add((entries as usize).saturating_mul(128))
                > lump_end
        {
            return (
                Vec::new(),
                vec![
                    "malformed sprp model dictionary count: static prop models skipped".to_owned(),
                ],
            );
        }
        if entries == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut names = Vec::with_capacity(entries as usize);
        for e in 0..entries as usize {
            let start = off + 4 + e * 128;
            let slot = &bsp_bytes[start..start + 128];
            let nul = slot.iter().position(|&b| b == 0).unwrap_or(slot.len());
            let name = String::from_utf8_lossy(&slot[..nul]).trim().to_owned();
            if !name.is_empty() {
                names.push(name);
            }
        }
        return (names, Vec::new());
    }
    (Vec::new(), Vec::new())
}
