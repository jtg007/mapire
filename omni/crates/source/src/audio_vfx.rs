//! VPK + loose audio, soundscape KeyValues, and binary DMX `.pcf` particle scanner (Paket 4.3b).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use crate::audio_vfx_parse::{parse_pcf_system_names, parse_soundscape_str};
use crate::pcf_def::{PcfSystemBundle, PcfSystemDef, builtin_particle_bundle, parse_pcf_systems};
use crate::soundscape_pack::builtin_soundscapes;
use crate::vpk::{VpkDirectory, is_safe_rel_asset_path, normalize_vpk_path};

const MAX_BUNDLE_DEPTH: usize = 3;
const MAX_BUNDLE_SYSTEMS: usize = 12;

/// Coarse browser category inferred from a Source sound asset path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SoundCategory {
    Ambient,
    Combat,
    Vehicles,
    Buildings,
    Nature,
    UiVoice,
    Other,
}

/// One sound file relative to `sound/` (lowercase forward-slash path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundEntry {
    pub path: String,
    pub category: SoundCategory,
}

/// One parsed soundscape block from `scripts/soundscapes*.txt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundscapeEntry {
    pub name: String,
    pub source_file: String,
    pub dsp: Option<i32>,
    pub sample_wave: Option<String>,
}

/// One `DmeParticleSystemDefinition` discovered inside a binary `.pcf` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParticleEntry {
    pub name: String,
    pub pcf_file: String,
}

/// Classify a Source sound path (with or without leading `sound/`) into a browser category.
pub fn classify_sound_category(path: &str) -> SoundCategory {
    let mut norm = normalize_vpk_path(path);
    if let Some(stripped) = norm.strip_prefix("sound/") {
        norm = stripped.to_owned();
    }
    if norm.contains("buildings/") || norm.contains("building_") {
        SoundCategory::Buildings
    } else if norm.starts_with("ambient/creatures/")
        || norm.starts_with("ambient/wind/")
        || norm.starts_with("ambient/levels/forest/")
        || norm.starts_with("ambient/atmosphere/weather/")
        || norm.contains("/weather/")
        || norm.contains("/forest/")
        || norm.contains("thunder")
        || norm.contains("rain")
        || norm.contains("bird")
        || norm.contains("wind")
    {
        SoundCategory::Nature
    } else if norm.starts_with("vehicles/") || norm.contains("/vehicles/") {
        SoundCategory::Vehicles
    } else if norm.starts_with("weapons/")
        || norm.starts_with("explosion/")
        || norm.contains("/weapons/")
        || norm.contains("/explosion/")
        || norm.contains("grenade")
        || norm.contains("cannon")
        || norm.contains("missile")
        || norm.contains("artillery")
    {
        SoundCategory::Combat
    } else if norm.starts_with("ui/")
        || norm.starts_with("vo/")
        || norm.starts_with("hl1/fvox/")
        || norm.starts_with("music/")
    {
        SoundCategory::UiVoice
    } else if norm.starts_with("ambient/") || norm.contains("/ambient/") {
        SoundCategory::Ambient
    } else {
        SoundCategory::Other
    }
}

fn sound_entries(paths: impl IntoIterator<Item = String>) -> Vec<SoundEntry> {
    let of = |path: String| (classify_sound_category(&path), path);
    let entry = |(category, path)| SoundEntry { path, category };
    paths.into_iter().map(of).map(entry).collect()
}

/// Read-only index of sounds, soundscapes, and `.pcf` particle systems from disk/VPKs or fallback.
#[derive(Debug, Clone)]
pub struct AudioVfxLibrary {
    sounds: Vec<SoundEntry>,
    soundscapes: Vec<SoundscapeEntry>,
    particles: Vec<ParticleEntry>,
    game_dir: Option<PathBuf>,
    loose_pcf_paths: BTreeMap<String, PathBuf>,
    vpk_paths: Vec<PathBuf>,
    live: bool,
}

impl AudioVfxLibrary {
    /// Scan loose directories and VPKs in an Empires install, falling back offline if empty.
    pub fn open_empires(game_dir: &Path) -> Self {
        let empires_root = game_dir.parent().unwrap_or(game_dir);
        let mut sound_set = BTreeSet::<String>::new();
        let mut soundscape_map = BTreeMap::<String, SoundscapeEntry>::new();
        let mut particle_map = BTreeMap::<String, ParticleEntry>::new();
        let mut loose_pcf_paths = BTreeMap::<String, PathBuf>::new();

        let sound_dir = game_dir.join("sound");
        if sound_dir.is_dir() {
            collect_loose_sounds(&sound_dir, &sound_dir, &mut sound_set);
        }
        for scripts_dir in [
            game_dir.join("scripts"),
            empires_root.join("hl2").join("scripts"),
        ] {
            if scripts_dir.is_dir() {
                scan_loose_soundscapes(&scripts_dir, &mut soundscape_map);
            }
        }
        let particles_dir = game_dir.join("particles");
        if particles_dir.is_dir() {
            scan_loose_particles(&particles_dir, &mut particle_map, &mut loose_pcf_paths);
        }
        let vpk_paths = collect_vpk_paths(game_dir, empires_root);
        for vpk_path in &vpk_paths {
            if let Ok(vpk) = VpkDirectory::open(vpk_path) {
                scan_vpk_entries(&vpk, &mut sound_set, &mut soundscape_map, &mut particle_map);
            }
        }

        if sound_set.is_empty() && soundscape_map.is_empty() && particle_map.is_empty() {
            return Self::builtin_fallback();
        }
        for own in builtin_soundscapes() {
            soundscape_map.insert(own.name.to_ascii_lowercase(), own);
        }
        Self {
            sounds: sound_entries(sound_set),
            soundscapes: soundscape_map.into_values().collect(),
            particles: particle_map.into_values().collect(),
            game_dir: Some(game_dir.to_path_buf()),
            loose_pcf_paths,
            vpk_paths,
            live: true,
        }
    }

    /// Reads the sounds, soundscapes and particle effects in a project's own game folder.
    pub fn of_folder(root: &Path) -> Self {
        let mut sounds = BTreeSet::new();
        let mut soundscapes = BTreeMap::new();
        let mut particles = BTreeMap::new();
        let mut loose_pcf_paths = BTreeMap::new();
        let sound_dir = root.join("sound");
        collect_loose_sounds(&sound_dir, &sound_dir, &mut sounds);
        scan_loose_soundscapes(&root.join("scripts"), &mut soundscapes);
        scan_loose_particles(
            &root.join("particles"),
            &mut particles,
            &mut loose_pcf_paths,
        );
        Self {
            sounds: sound_entries(sounds),
            soundscapes: soundscapes.into_values().collect(),
            particles: particles.into_values().collect(),
            game_dir: Some(root.to_path_buf()),
            loose_pcf_paths,
            vpk_paths: Vec::new(),
            live: true,
        }
    }

    /// Curated authentic Empires 2.39 sound, soundscape, and particle catalog for offline/Wine.
    pub fn builtin_fallback() -> Self {
        const SOUNDS: &[&str] = &[
            "ambient/atmosphere/ambient battle.wav",
            "ambient/atmosphere/weather/rumble_rain.wav",
            "ambient/atmosphere/weather/thunder1.wav",
            "ambient/buildings/armory/ambience.wav",
            "ambient/buildings/barracks/ambience.wav",
            "ambient/buildings/building_create.wav",
            "ambient/buildings/building_place.wav",
            "ambient/buildings/radar/ambience.wav",
            "ambient/buildings/refinery/ambience.wav",
            "ambient/buildings/vf/ambience.wav",
            "ambient/creatures/bird1.wav",
            "explosion/grenade2.wav",
            "explosion/grenade3.wav",
            "ui/gamestartup01.mp3",
            "ui/hittick.wav",
            "vehicles/afv/afv_idle_loop.wav",
            "vehicles/afv/afv_reverse.wav",
            "vo/commander/armory.wav",
            "vo/commander/attack_location.wav",
            "weapons/155mm_howitzer_whistle.wav",
            "weapons/blizzerd/boltrifle.wav",
            "weapons/blizzerd/rifle.wav",
        ];
        const SOUNDSCAPES: &[(&str, &str, Option<i32>, Option<&str>)] = &[
            ("GenericIndoor", "scripts/soundscapes.txt", Some(17), None),
            ("GenericOutdoor", "scripts/soundscapes.txt", Some(0), None),
            (
                "emp_canyon",
                "scripts/soundscapes_emp_canyon.txt",
                Some(20),
                Some("ambient/atmosphere/weather/rumble_rain.wav"),
            ),
            (
                "emp_crossroads",
                "scripts/soundscapes_emp_crossroads.txt",
                Some(0),
                Some("ambient/atmosphere/ambient battle.wav"),
            ),
            (
                "emp_duststorm",
                "scripts/soundscapes_emp_duststorm.txt",
                Some(1),
                None,
            ),
            (
                "emp_midbridge",
                "scripts/soundscapes_emp_midbridge.txt",
                Some(0),
                Some("ambient/creatures/bird1.wav"),
            ),
            (
                "emp_mvalley",
                "scripts/soundscapes_emp_mvalley.txt",
                Some(0),
                Some("ambient/creatures/bird1.wav"),
            ),
        ];
        const PARTICLES: &[(&str, &str)] = &[
            ("building_bloom", "particles/buildings.pcf"),
            ("building_damage", "particles/buildings.pcf"),
            ("building_flame", "particles/buildings.pcf"),
            ("building_sabotaged", "particles/buildings.pcf"),
            ("building_unbuilt", "particles/buildings.pcf"),
            ("explosion_nuke", "particles/explosion_nuke.pcf"),
            ("nuke_base_flame", "particles/explosion_nuke.pcf"),
            ("nuke_base_smoke", "particles/explosion_nuke.pcf"),
            ("nuke_explode", "particles/explosion_nuke.pcf"),
            ("nuke_plume_smoke", "particles/explosion_nuke.pcf"),
        ];
        Self {
            sounds: sound_entries(SOUNDS.iter().map(|p| (*p).to_owned())),
            soundscapes: SOUNDSCAPES
                .iter()
                .map(|(n, f, dsp, w)| SoundscapeEntry {
                    name: (*n).to_owned(),
                    source_file: (*f).to_owned(),
                    dsp: *dsp,
                    sample_wave: w.map(str::to_owned),
                })
                .chain(builtin_soundscapes())
                .collect(),
            particles: PARTICLES
                .iter()
                .map(|(n, f)| ParticleEntry {
                    name: (*n).to_owned(),
                    pcf_file: (*f).to_owned(),
                })
                .collect(),
            game_dir: None,
            loose_pcf_paths: BTreeMap::new(),
            vpk_paths: Vec::new(),
            live: false,
        }
    }

    pub fn is_live(&self) -> bool {
        self.live
    }

    pub fn sounds(&self) -> &[SoundEntry] {
        &self.sounds
    }

    pub fn soundscapes(&self) -> &[SoundscapeEntry] {
        &self.soundscapes
    }

    pub fn particles(&self) -> &[ParticleEntry] {
        &self.particles
    }

    pub fn search_sounds(
        &self,
        query: &str,
        category: Option<SoundCategory>,
        limit: usize,
    ) -> Vec<&SoundEntry> {
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        self.sounds
            .iter()
            .filter(|e| category.is_none_or(|c| e.category == c))
            .filter(|e| q.is_empty() || e.path.to_ascii_lowercase().contains(&q))
            .take(limit.max(1))
            .collect()
    }

    pub fn search_soundscapes(&self, query: &str, limit: usize) -> Vec<&SoundscapeEntry> {
        let q = query.trim().to_ascii_lowercase();
        self.soundscapes
            .iter()
            .filter(|e| {
                q.is_empty()
                    || e.name.to_ascii_lowercase().contains(&q)
                    || e.source_file.to_ascii_lowercase().contains(&q)
            })
            .take(limit.max(1))
            .collect()
    }

    pub fn search_particles(&self, query: &str, limit: usize) -> Vec<&ParticleEntry> {
        let q = query.trim().to_ascii_lowercase();
        self.particles
            .iter()
            .filter(|e| {
                q.is_empty()
                    || e.name.to_ascii_lowercase().contains(&q)
                    || e.pcf_file.to_ascii_lowercase().contains(&q)
            })
            .take(limit.max(1))
            .collect()
    }

    /// Load a particle system definition and its recursively referenced children (depth `<= 3`,
    /// max `12` systems, cycle-safe) from loose/VPK `.pcf` files, falling back offline if absent.
    pub fn load_particle_bundle(&self, effect_name: &str) -> Option<PcfSystemBundle> {
        let trimmed = effect_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let target = trimmed.to_ascii_lowercase();
        if self.live
            && let Some(entry) = self
                .particles
                .iter()
                .find(|p| p.name.to_ascii_lowercase() == target)
        {
            let mut parsed_files = BTreeMap::<String, Vec<PcfSystemDef>>::new();
            let mut visited = BTreeSet::<String>::new();
            let mut systems = Vec::<PcfSystemDef>::new();
            self.collect_bundle_system(
                &entry.name,
                &entry.pcf_file,
                0,
                &mut parsed_files,
                &mut visited,
                &mut systems,
            );
            if !systems.is_empty() {
                let root = systems[0].name.clone();
                return Some(PcfSystemBundle { root, systems });
            }
        }
        builtin_particle_bundle(trimmed)
    }

    fn collect_bundle_system(
        &self,
        sys_name: &str,
        hint_pcf: &str,
        depth: usize,
        cache: &mut BTreeMap<String, Vec<PcfSystemDef>>,
        visited: &mut BTreeSet<String>,
        out: &mut Vec<PcfSystemDef>,
    ) {
        if depth > MAX_BUNDLE_DEPTH || out.len() >= MAX_BUNDLE_SYSTEMS {
            return;
        }
        let key = sys_name.to_ascii_lowercase();
        if !visited.insert(key.clone()) {
            return;
        }
        let pcf_file = self.resolve_pcf_for_system(&key, hint_pcf);
        if !cache.contains_key(&pcf_file) {
            let defs = self
                .read_pcf_bytes(&pcf_file)
                .map(|b| parse_pcf_systems(&b))
                .unwrap_or_default();
            cache.insert(pcf_file.clone(), defs);
        }
        let Some(found) = cache
            .get(&pcf_file)
            .and_then(|defs| defs.iter().find(|d| d.name.to_ascii_lowercase() == key))
            .cloned()
        else {
            return;
        };
        let children = found.children.clone();
        out.push(found);
        for child in children {
            if out.len() >= MAX_BUNDLE_SYSTEMS {
                break;
            }
            self.collect_bundle_system(&child.name, &pcf_file, depth + 1, cache, visited, out);
        }
    }

    fn resolve_pcf_for_system(&self, lower_name: &str, fallback_pcf: &str) -> String {
        self.particles
            .iter()
            .find(|p| p.name.to_ascii_lowercase() == lower_name && p.pcf_file == fallback_pcf)
            .or_else(|| {
                self.particles
                    .iter()
                    .find(|p| p.name.to_ascii_lowercase() == lower_name)
            })
            .map_or_else(|| fallback_pcf.to_owned(), |p| p.pcf_file.clone())
    }

    fn read_pcf_bytes(&self, pcf_file: &str) -> Option<Vec<u8>> {
        let norm = normalize_vpk_path(pcf_file);
        if !is_safe_rel_asset_path(&norm) {
            return None;
        }
        if let Some(full) = self.loose_pcf_paths.get(&norm)
            && full.is_file()
        {
            return fs::read(full).ok();
        }
        if let Some(dir) = &self.game_dir {
            let full = dir.join(&norm);
            if full.is_file() {
                return fs::read(full).ok();
            }
        }
        for vpk_path in &self.vpk_paths {
            if let Ok(vpk) = VpkDirectory::open(vpk_path)
                && vpk.contains(&norm)
            {
                return vpk.read_entry(&norm).ok();
            }
        }
        None
    }
}

fn collect_vpk_paths(game_dir: &Path, empires_root: &Path) -> Vec<PathBuf> {
    let mut paths = vec![
        game_dir.join("scripts_dir.vpk"),
        game_dir.join("misc_dir.vpk"),
    ];
    if let Ok(rd) = fs::read_dir(game_dir) {
        let mut sound_vpks = Vec::new();
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.starts_with("sound") && name.ends_with("_dir.vpk") {
                sound_vpks.push(entry.path());
            }
        }
        sound_vpks.sort();
        paths.extend(sound_vpks);
    }
    let hl2 = empires_root.join("hl2");
    paths.push(hl2.join("hl2_sound_misc_dir.vpk"));
    paths.push(hl2.join("hl2_misc_dir.vpk"));
    paths.into_iter().filter(|p| p.is_file()).collect()
}

fn scan_vpk_entries(
    vpk: &VpkDirectory,
    sounds: &mut BTreeSet<String>,
    soundscapes: &mut BTreeMap<String, SoundscapeEntry>,
    particles: &mut BTreeMap<String, ParticleEntry>,
) {
    let names: Vec<String> = vpk.entry_names().map(str::to_owned).collect();
    for entry in names {
        if let Some(rel) = entry.strip_prefix("sound/")
            && is_sound_ext(rel)
        {
            sounds.insert(rel.to_owned());
        } else if is_soundscape_txt(&entry)
            && let Ok(bytes) = vpk.read_entry(&entry)
        {
            insert_soundscapes(&String::from_utf8_lossy(&bytes), &entry, soundscapes);
        } else if entry.starts_with("particles/")
            && entry.ends_with(".pcf")
            && let Ok(bytes) = vpk.read_entry(&entry)
        {
            insert_particles(&bytes, &entry, particles);
        }
    }
}

fn collect_loose_sounds(dir: &Path, root: &Path, out: &mut BTreeSet<String>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_loose_sounds(&path, root, out);
        } else if ft.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            let norm = normalize_vpk_path(&rel.to_string_lossy());
            if is_sound_ext(&norm) {
                out.insert(norm);
            }
        }
    }
}

fn sorted_regular_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in rd.flatten() {
        if let Ok(ft) = entry.file_type()
            && ft.is_file()
        {
            files.push(entry.path());
        }
    }
    files.sort();
    files
}

fn scan_loose_soundscapes(dir: &Path, out: &mut BTreeMap<String, SoundscapeEntry>) {
    for path in sorted_regular_files(dir) {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let rel = format!("scripts/{}", fname.to_ascii_lowercase());
        if is_soundscape_txt(&rel)
            && let Ok(bytes) = fs::read(&path)
        {
            insert_soundscapes(&String::from_utf8_lossy(&bytes), &rel, out);
        }
    }
}

fn scan_loose_particles(
    dir: &Path,
    out: &mut BTreeMap<String, ParticleEntry>,
    loose_paths: &mut BTreeMap<String, PathBuf>,
) {
    for path in sorted_regular_files(dir) {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.to_ascii_lowercase().ends_with(".pcf")
            && let Ok(bytes) = fs::read(&path)
        {
            let rel = format!("particles/{}", fname.to_ascii_lowercase());
            loose_paths.entry(rel.clone()).or_insert(path);
            insert_particles(&bytes, &rel, out);
        }
    }
}

fn insert_soundscapes(src: &str, source_file: &str, out: &mut BTreeMap<String, SoundscapeEntry>) {
    for sc in parse_soundscape_str(src, source_file) {
        out.entry(sc.name.to_ascii_lowercase()).or_insert(sc);
    }
}

fn insert_particles(bytes: &[u8], pcf_file: &str, out: &mut BTreeMap<String, ParticleEntry>) {
    for name in parse_pcf_system_names(bytes) {
        out.entry(name.to_ascii_lowercase())
            .or_insert_with(|| ParticleEntry {
                name,
                pcf_file: pcf_file.to_owned(),
            });
    }
}

fn is_sound_ext(path: &str) -> bool {
    path.ends_with(".wav") || path.ends_with(".mp3") || path.ends_with(".ogg")
}

fn is_soundscape_txt(rel: &str) -> bool {
    let fname = rel.rsplit('/').next().unwrap_or(rel);
    rel.starts_with("scripts/")
        && fname.starts_with("soundscapes")
        && fname.ends_with(".txt")
        && !fname.contains("manifest")
}
