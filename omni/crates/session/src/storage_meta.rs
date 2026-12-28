use std::collections::BTreeMap;
use std::path::Path;

use omni_checks::{DEFAULT_STRUCTURAL_GRID_HU, normalize_structural_grid_hu};
use omni_map::{Map, VisgroupDef, VmfPreservedBlocks};
use omni_source::{MapReleaseConfig, MinimapAnnotation, MinimapEditorConfig};
use serde::{Deserialize, Serialize};

use crate::build_order::MapPlan;
use crate::error::SessionError;

pub const PROJECT_FORMAT_VERSION: u32 = 1;
pub const DEFAULT_GRID_SIZE: f64 = 16.0;
pub const DEFAULT_SKY: &str = "sky_day01_01";
pub const MIN_SAFE_FOG_FARZ: f64 = 49152.0;
pub const DEFAULT_FOG_FARZ: f64 = 65536.0;
pub const MIN_TARGET_PLAYERS: u32 = 2;
pub const MAX_TARGET_PLAYERS: u32 = 64;
pub const DEFAULT_TARGET_PLAYERS: u32 = 64;

fn default_target_players() -> u32 {
    DEFAULT_TARGET_PLAYERS
}

fn default_structural_grid_hu() -> u32 {
    DEFAULT_STRUCTURAL_GRID_HU
}

fn is_default_release(cfg: &MapReleaseConfig) -> bool {
    *cfg == MapReleaseConfig::default()
}

pub(crate) fn normalize_release_config(cfg: &mut MapReleaseConfig) {
    cfg.refinery_multiplier = normalize_f64(cfg.refinery_multiplier);
    cfg.res_mult_be = normalize_f64(cfg.res_mult_be);
    cfg.res_mult_nf = normalize_f64(cfg.res_mult_nf);
    cfg.reinf_mult_be = normalize_f64(cfg.reinf_mult_be);
    cfg.reinf_mult_nf = normalize_f64(cfg.reinf_mult_nf);
    cfg.vote_commander_limit = normalize_f64(cfg.vote_commander_limit);
    cfg.research_multiplier = normalize_f64(cfg.research_multiplier);
    cfg.briefing.min_zoom = normalize_f64(cfg.briefing.min_zoom);
    cfg.briefing.max_zoom = normalize_f64(cfg.briefing.max_zoom);
    normalize_minimap_editor(&mut cfg.briefing.editor);
}

fn normalize_minimap_editor(editor: &mut MinimapEditorConfig) {
    let d = MinimapEditorConfig::default();
    editor.grid_opacity = clamp_finite_f32(editor.grid_opacity, 0.0, 1.0, d.grid_opacity);
    editor.brightness = clamp_finite_f32(editor.brightness, 0.6, 1.4, d.brightness);
    editor.contrast = clamp_finite_f32(editor.contrast, 0.7, 1.5, d.contrast);
    editor.bounds_padding_pct =
        clamp_finite_f64(editor.bounds_padding_pct, 0.0, 35.0, d.bounds_padding_pct);
    editor.bounds_offset_x_hu = normalize_finite_f64(editor.bounds_offset_x_hu);
    editor.bounds_offset_y_hu = normalize_finite_f64(editor.bounds_offset_y_hu);
    for ann in &mut editor.annotations {
        match ann {
            MinimapAnnotation::Polyline {
                width_hu,
                points_xy,
                ..
            } => {
                *width_hu = clamp_finite_f64(*width_hu, 32.0, 2048.0, 192.0);
                for p in points_xy.iter_mut() {
                    p[0] = normalize_finite_f64(p[0]);
                    p[1] = normalize_finite_f64(p[1]);
                }
            }
            MinimapAnnotation::ZoneRect { min_xy, max_xy, .. } => {
                let (ax, ay) = (
                    normalize_finite_f64(min_xy[0]),
                    normalize_finite_f64(min_xy[1]),
                );
                let (bx, by) = (
                    normalize_finite_f64(max_xy[0]),
                    normalize_finite_f64(max_xy[1]),
                );
                *min_xy = [ax.min(bx), ay.min(by)];
                *max_xy = [ax.max(bx), ay.max(by)];
            }
            MinimapAnnotation::Label { pos_xy, scale, .. } => {
                pos_xy[0] = normalize_finite_f64(pos_xy[0]);
                pos_xy[1] = normalize_finite_f64(pos_xy[1]);
                *scale = clamp_finite_f32(*scale, 0.5, 2.5, 1.0);
            }
        }
    }
}

fn clamp_finite_f32(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    let clean = if value.is_finite() { value } else { fallback };
    normalize_f32(clean.clamp(min, max))
}

fn clamp_finite_f64(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    let clean = if value.is_finite() { value } else { fallback };
    normalize_f64(clean.clamp(min, max))
}

fn normalize_finite_f64(value: f64) -> f64 {
    if value.is_finite() {
        normalize_f64(value)
    } else {
        0.0
    }
}

fn normalize_f32(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

pub fn clamp_target_players(players: u32) -> u32 {
    players.clamp(MIN_TARGET_PLAYERS, MAX_TARGET_PLAYERS)
}

pub const MAP_TOML_FILE: &str = "map.toml";
pub const BLOCKS_JSONL_FILE: &str = "blocks.jsonl";
pub const OBJECTS_JSONL_FILE: &str = "objects.jsonl";
pub const TERRAIN_DIR: &str = "terrain";
pub const LOCAL_DIR: &str = ".local";
pub const HISTORY_JSON_FILE: &str = "history.json";

/// Fog settings persisted in `map.toml` (enforcing Source Engine `farz >= 49152`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FogSettings {
    pub enabled: bool,
    pub farz: f64,
    pub start: f64,
    pub end: f64,
    pub color: [u8; 3],
}

impl Default for FogSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            farz: DEFAULT_FOG_FARZ,
            start: 1024.0,
            end: 16384.0,
            color: [180, 195, 210],
        }
    }
}

/// Top-level project metadata stored in `<project>.mapire/map.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectMetadata {
    pub format_version: u32,
    pub grid_size: f64,
    pub sky: String,
    pub fog: FogSettings,
    #[serde(default = "default_target_players")]
    pub target_players: u32,
    #[serde(default = "default_structural_grid_hu")]
    pub structural_grid_hu: u32,
    #[serde(default)]
    pub world_properties: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visgroups: Vec<VisgroupDef>,
    #[serde(default, skip_serializing_if = "VmfPreservedBlocks::is_empty")]
    pub vmf_extra: VmfPreservedBlocks,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imported_vmf: Option<String>,
    #[serde(default, skip_serializing_if = "is_default_release")]
    pub release: MapReleaseConfig,
    /// Order in which an agent builds this map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<MapPlan>,
}

impl Default for ProjectMetadata {
    fn default() -> Self {
        Self {
            format_version: PROJECT_FORMAT_VERSION,
            grid_size: DEFAULT_GRID_SIZE,
            sky: DEFAULT_SKY.to_owned(),
            fog: FogSettings::default(),
            target_players: DEFAULT_TARGET_PLAYERS,
            structural_grid_hu: DEFAULT_STRUCTURAL_GRID_HU,
            world_properties: BTreeMap::new(),
            visgroups: Vec::new(),
            vmf_extra: VmfPreservedBlocks::default(),
            imported_vmf: None,
            release: MapReleaseConfig::default(),
            plan: None,
        }
    }
}

impl ProjectMetadata {
    pub fn validate(&self, path: &Path) -> Result<(), SessionError> {
        if self.format_version != PROJECT_FORMAT_VERSION {
            return Err(SessionError::UnsupportedVersion {
                path: path.to_path_buf(),
                found: self.format_version,
                supported: PROJECT_FORMAT_VERSION,
            });
        }
        if !self.grid_size.is_finite() || self.grid_size <= 0.0 {
            return Err(SessionError::InvalidConfig(format!(
                "grid_size must be a positive finite number, got {}",
                self.grid_size
            )));
        }
        if !self.fog.farz.is_finite() || self.fog.farz < MIN_SAFE_FOG_FARZ {
            return Err(SessionError::InvalidConfig(format!(
                "fog.farz must be >= {MIN_SAFE_FOG_FARZ} (Hard Source Engine Rule), got {}",
                self.fog.farz
            )));
        }
        if !self.fog.start.is_finite() || !self.fog.end.is_finite() {
            return Err(SessionError::InvalidConfig(
                "fog.start and fog.end must be finite numbers".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn normalized(&self) -> Self {
        let mut copy = self.clone();
        copy.grid_size = normalize_f64(copy.grid_size);
        copy.fog.farz = normalize_f64(copy.fog.farz);
        copy.fog.start = normalize_f64(copy.fog.start);
        copy.fog.end = normalize_f64(copy.fog.end);
        copy.target_players = clamp_target_players(copy.target_players);
        copy.structural_grid_hu = normalize_structural_grid_hu(copy.structural_grid_hu);
        normalize_release_config(&mut copy.release);
        copy
    }

    /// Synchronizes `world_properties`, `visgroups`, `vmf_extra`, `sky`, and `fog` from the
    /// authoritative [`Map`] (`worldspawn` + Master `env_fog_controller`) so `map.toml` never
    /// drifts from `Map` (`BAUPLAN.md` §2 "Eine Karte") while clamping `fog.farz >= 49152` on disk
    /// so broken legacy maps remain saveable before Guardian fixes are applied.
    pub fn sync_from_map(&mut self, map: &Map) {
        self.world_properties = map.world_properties.clone();
        self.visgroups = map.visgroups.clone();
        self.vmf_extra = map.vmf_extra.clone();

        if let Some(sky) = map
            .world_properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("skyname"))
            .map(|(_, v)| v.trim())
            .filter(|s| !s.is_empty())
        {
            self.sky = sky.to_owned();
        } else {
            self.sky = DEFAULT_SKY.to_owned();
        }

        let fog_ent = map
            .entities
            .iter()
            .find(|e| {
                e.classname.eq_ignore_ascii_case("env_fog_controller")
                    && e.properties
                        .get("spawnflags")
                        .and_then(|s| s.trim().parse::<u32>().ok())
                        .is_some_and(|fl| (fl & 1) != 0)
            })
            .or_else(|| {
                map.entities
                    .iter()
                    .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
            });

        let mut fog = FogSettings::default();
        if let Some(ent) = fog_ent {
            let get_ci = |want: &str| {
                ent.properties
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(want))
                    .map(|(_, v)| v.trim())
            };
            if let Some(en) = get_ci("fogenable") {
                fog.enabled = en != "0";
            }
            if let Some(st) = get_ci("fogstart").and_then(|s| s.parse::<f64>().ok())
                && st.is_finite()
            {
                fog.start = st;
            }
            if let Some(en) = get_ci("fogend").and_then(|s| s.parse::<f64>().ok())
                && en.is_finite()
            {
                fog.end = en;
            }
            if let Some(fz) = get_ci("farz").and_then(|s| s.parse::<f64>().ok())
                && fz.is_finite()
            {
                fog.farz = fz.max(MIN_SAFE_FOG_FARZ);
            }
            if let Some(col) = get_ci("fogcolor") {
                let mut it = col.split_whitespace();
                if let (Some(Ok(r)), Some(Ok(g)), Some(Ok(b))) = (
                    it.next().map(str::parse::<u8>),
                    it.next().map(str::parse::<u8>),
                    it.next().map(str::parse::<u8>),
                ) {
                    fog.color = [r, g, b];
                }
            }
        }
        self.fog = fog;
    }
}

pub fn normalize_f64(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}
