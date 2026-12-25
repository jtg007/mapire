//! Authentic Empires 2.39 Map Config (`cfg/maps/<map>.cfg`) and Briefing (`resource/maps/<map>.txt`) model.

use serde::{Deserialize, Serialize};

/// Preset selector for Empires 2.39 server-side map config overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapConfigPresetId {
    Standard,
    FastEconomy,
    FixedSpawns,
    QuickCommander,
    InfantryNoResearch,
}

/// Sector coordinate label placement mode rendered onto the tactical minimap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimapCoordMode {
    #[default]
    AllCells,
    PerimeterOnly,
    RulersOnly,
    Hidden,
}

/// Cartographic color grading theme for the rendered Empires minimap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimapTheme {
    #[default]
    EmpiresClassic,
    TacticalDark,
    HighContrast,
}

/// Visual stroke style for polyline route annotations on the minimap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimapStrokeKind {
    MainRoad,
    FlankRoute,
    TunnelPath,
}

/// Semantic hatch/tint style for rectangular tactical zone overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimapZoneOverlayKind {
    Tunnel,
    Danger,
    NoGo,
    Objective,
}

/// Callout label color palette matching Empires team and tactical hues.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimapAnnotationColor {
    #[default]
    Neutral,
    BeBlue,
    NfRed,
    Gold,
    Cyan,
}

/// World-space user annotation baked into the rendered minimap (survives padding/framing changes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MinimapAnnotation {
    Polyline {
        kind: MinimapStrokeKind,
        width_hu: f64,
        points_xy: Vec<[f64; 2]>,
    },
    ZoneRect {
        kind: MinimapZoneOverlayKind,
        min_xy: [f64; 2],
        max_xy: [f64; 2],
    },
    Label {
        pos_xy: [f64; 2],
        text: String,
        color: MinimapAnnotationColor,
        scale: f32,
    },
}

fn default_true() -> bool {
    true
}

fn default_grid_opacity() -> f32 {
    0.78
}

fn default_brightness() -> f32 {
    1.0
}

fn default_contrast() -> f32 {
    1.06
}

/// Cartographic styling, framing, coordinate mode, and annotation edits for the minimap renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimapEditorConfig {
    #[serde(default)]
    pub coord_mode: MinimapCoordMode,
    #[serde(default)]
    pub theme: MinimapTheme,
    #[serde(default = "default_true")]
    pub show_contours: bool,
    #[serde(default = "default_true")]
    pub show_markers: bool,
    #[serde(default = "default_true")]
    pub show_compass: bool,
    #[serde(default = "default_grid_opacity")]
    pub grid_opacity: f32,
    #[serde(default = "default_brightness")]
    pub brightness: f32,
    #[serde(default = "default_contrast")]
    pub contrast: f32,
    #[serde(default)]
    pub bounds_padding_pct: f64,
    #[serde(default)]
    pub bounds_offset_x_hu: f64,
    #[serde(default)]
    pub bounds_offset_y_hu: f64,
    #[serde(default)]
    pub annotations: Vec<MinimapAnnotation>,
}

impl Default for MinimapEditorConfig {
    fn default() -> Self {
        Self {
            coord_mode: MinimapCoordMode::AllCells,
            theme: MinimapTheme::EmpiresClassic,
            show_contours: true,
            show_markers: true,
            show_compass: true,
            grid_opacity: default_grid_opacity(),
            brightness: default_brightness(),
            contrast: default_contrast(),
            bounds_padding_pct: 0.0,
            bounds_offset_x_hu: 0.0,
            bounds_offset_y_hu: 0.0,
            annotations: Vec::new(),
        }
    }
}

impl MinimapEditorConfig {
    pub(crate) fn clamped_grid_opacity(&self) -> f32 {
        finite_or(self.grid_opacity, default_grid_opacity()).clamp(0.0, 1.0)
    }

    pub(crate) fn clamped_brightness(&self) -> f32 {
        finite_or(self.brightness, default_brightness()).clamp(0.6, 1.4)
    }

    pub(crate) fn clamped_contrast(&self) -> f32 {
        finite_or(self.contrast, default_contrast()).clamp(0.7, 1.5)
    }

    pub(crate) fn clamped_padding_pct(&self) -> f64 {
        if self.bounds_padding_pct.is_finite() {
            self.bounds_padding_pct.clamp(0.0, 35.0)
        } else {
            0.0
        }
    }

    pub(crate) fn sanitized_offset_xy(&self) -> (f64, f64) {
        let ox = if self.bounds_offset_x_hu.is_finite() {
            self.bounds_offset_x_hu
        } else {
            0.0
        };
        let oy = if self.bounds_offset_y_hu.is_finite() {
            self.bounds_offset_y_hu
        } else {
            0.0
        };
        (ox, oy)
    }
}

fn finite_or(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

/// Briefing and minimap display settings persisted into `resource/maps/<map>.txt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapBriefingConfig {
    pub nf_description: String,
    pub nf_objective: String,
    pub imp_description: String,
    pub imp_objective: String,
    /// `None` = automatic (`256` px for maps `<= 20,480` HU, `205` px for larger maps).
    pub sector_override_px: Option<u32>,
    pub min_zoom: f64,
    pub max_zoom: f64,
    pub tunnel_layer: bool,
    pub draw_sector_grid: bool,
    #[serde(default)]
    pub editor: MinimapEditorConfig,
}

impl Default for MapBriefingConfig {
    fn default() -> Self {
        Self {
            nf_description: "Built with Mapire.".to_owned(),
            nf_objective:
                "Build refineries to gain resources and destroy the enemy command vehicle."
                    .to_owned(),
            imp_description: "Built with Mapire.".to_owned(),
            imp_objective:
                "Build refineries to gain resources and destroy the enemy command vehicle."
                    .to_owned(),
            sector_override_px: None,
            min_zoom: 1.0,
            max_zoom: 0.25,
            tunnel_layer: true,
            draw_sector_grid: true,
            editor: MinimapEditorConfig::default(),
        }
    }
}

/// Release bundle configuration driving `cfg/maps/<map>.cfg` and `resource/maps/<map>.txt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapReleaseConfig {
    pub map_name: String,
    pub ef_baseswap: bool,
    pub refinery_multiplier: f64,
    pub res_mult_be: f64,
    pub res_mult_nf: f64,
    pub reinf_mult_be: f64,
    pub reinf_mult_nf: f64,
    pub vote_commander_time: u32,
    pub vote_commander_limit: f64,
    pub research_multiplier: f64,
    pub custom_cvars: String,
    pub briefing: MapBriefingConfig,
}

impl Default for MapReleaseConfig {
    fn default() -> Self {
        Self {
            map_name: "emp_untitled_a1".to_owned(),
            ef_baseswap: false,
            refinery_multiplier: 1.0,
            res_mult_be: 1.0,
            res_mult_nf: 1.0,
            reinf_mult_be: 1.0,
            reinf_mult_nf: 1.0,
            vote_commander_time: 90,
            vote_commander_limit: 0.5,
            research_multiplier: 1.0,
            custom_cvars: String::new(),
            briefing: MapBriefingConfig::default(),
        }
    }
}

/// Apply an authentic Empires 2.39 preset to `cfg`, preserving `map_name`, `custom_cvars`, and `briefing`.
pub fn apply_map_config_preset(cfg: &mut MapReleaseConfig, preset: MapConfigPresetId) {
    match preset {
        MapConfigPresetId::Standard => {
            cfg.ef_baseswap = false;
            cfg.refinery_multiplier = 1.0;
            cfg.res_mult_be = 1.0;
            cfg.res_mult_nf = 1.0;
            cfg.reinf_mult_be = 1.0;
            cfg.reinf_mult_nf = 1.0;
            cfg.vote_commander_time = 90;
            cfg.vote_commander_limit = 0.5;
            cfg.research_multiplier = 1.0;
        }
        MapConfigPresetId::FastEconomy => {
            cfg.ef_baseswap = false;
            cfg.refinery_multiplier = 2.0;
            cfg.res_mult_be = 1.5;
            cfg.res_mult_nf = 1.5;
            cfg.reinf_mult_be = 1.25;
            cfg.reinf_mult_nf = 1.25;
            cfg.vote_commander_time = 90;
            cfg.vote_commander_limit = 0.5;
            cfg.research_multiplier = 1.5;
        }
        MapConfigPresetId::FixedSpawns => {
            cfg.ef_baseswap = false;
            cfg.refinery_multiplier = 1.0;
            cfg.res_mult_be = 1.0;
            cfg.res_mult_nf = 1.0;
            cfg.reinf_mult_be = 1.0;
            cfg.reinf_mult_nf = 1.0;
            cfg.vote_commander_time = 60;
            cfg.vote_commander_limit = 0.5;
            cfg.research_multiplier = 1.0;
        }
        MapConfigPresetId::QuickCommander => {
            cfg.ef_baseswap = false;
            cfg.refinery_multiplier = 1.0;
            cfg.res_mult_be = 1.25;
            cfg.res_mult_nf = 1.25;
            cfg.reinf_mult_be = 1.0;
            cfg.reinf_mult_nf = 1.0;
            cfg.vote_commander_time = 45;
            cfg.vote_commander_limit = 0.3;
            cfg.research_multiplier = 1.25;
        }
        MapConfigPresetId::InfantryNoResearch => {
            cfg.ef_baseswap = false;
            cfg.refinery_multiplier = 0.5;
            cfg.res_mult_be = 0.5;
            cfg.res_mult_nf = 0.5;
            cfg.reinf_mult_be = 1.5;
            cfg.reinf_mult_nf = 1.5;
            cfg.vote_commander_time = 60;
            cfg.vote_commander_limit = 0.5;
            cfg.research_multiplier = 0.0;
        }
    }
}

/// Render a clean UTF-8 LF Empires 2.39 `cfg/maps/<map>.cfg` file.
pub fn render_map_cfg(cfg: &MapReleaseConfig) -> String {
    let map_name = crate::release::sanitize_map_name(&cfg.map_name);
    let mut out = String::new();
    out.push_str(&format!(
        "// Empires 2.39 map configuration for {map_name}\n\
         // Generated by Omni\n\n\
         ef_baseswap {baseswap}\n\
         emp_sv_refinery_multiplier {ref_mult}\n\
         emp_sv_resource_multiplier_be {res_be}\n\
         emp_sv_resource_multiplier_nf {res_nf}\n\
         emp_sv_reinforcement_multiplier_be {reinf_be}\n\
         emp_sv_reinforcement_multiplier_nf {reinf_nf}\n\
         emp_sv_vote_commander_time {vote_time}\n\
         emp_sv_vote_commander_limit {vote_limit}\n\
         emp_sv_research_multiplier {research}\n",
        baseswap = u8::from(cfg.ef_baseswap),
        ref_mult = format_cvar_float(cfg.refinery_multiplier, 1.0),
        res_be = format_cvar_float(cfg.res_mult_be, 1.0),
        res_nf = format_cvar_float(cfg.res_mult_nf, 1.0),
        reinf_be = format_cvar_float(cfg.reinf_mult_be, 1.0),
        reinf_nf = format_cvar_float(cfg.reinf_mult_nf, 1.0),
        vote_time = cfg.vote_commander_time,
        vote_limit = format_cvar_float(cfg.vote_commander_limit.clamp(0.0, 1.0), 0.5),
        research = format_cvar_float(cfg.research_multiplier, 1.0),
    ));

    let custom_lines: Vec<String> = cfg
        .custom_cvars
        .split(['\r', '\n'])
        .map(sanitize_cfg_line)
        .filter(|line| !line.is_empty())
        .collect();
    if !custom_lines.is_empty() {
        out.push_str("\n// Custom server cvars\n");
        for line in custom_lines {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out
}

/// Sanitize text for single-line Valve KeyValues strings (`\r`/`\n`/control chars stripped, `"` -> `'`).
pub fn sanitize_kv_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch == '\r' || ch == '\n' || ch == '\t' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else if ch.is_control() {
            continue;
        } else if ch == '"' {
            out.push('\'');
            prev_space = false;
        } else {
            out.push(ch);
            prev_space = ch == ' ';
        }
    }
    let trimmed = out.trim_end_matches(|c: char| c.is_whitespace() || c == '\\');
    trimmed.trim_start().to_owned()
}

fn sanitize_cfg_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch == '\t' {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    let trimmed = out.trim_end_matches(|c: char| c.is_whitespace() || c == '\\');
    trimmed.trim_start().to_owned()
}

pub(crate) fn format_cvar_float(val: f64, fallback: f64) -> String {
    let clean = if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback
    };
    let rounded = clean.round();
    if (clean - rounded).abs() < 1e-6 {
        format!("{}", rounded as i64)
    } else {
        let s = format!("{clean:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}
