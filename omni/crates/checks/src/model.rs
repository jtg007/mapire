//! Data models for `omni-checks`: severities, categories, vehicle headroom, and suggested fixes.

use serde::{Deserialize, Serialize};

pub const DEFAULT_TARGET_PLAYERS: u32 = 64;
pub const MIN_TARGET_PLAYERS: u32 = 2;
pub const MAX_TARGET_PLAYERS: u32 = 64;
pub const TARGET_PLAYER_PRESETS: [u32; 4] = [16, 32, 48, 64];

pub const DEFAULT_STRUCTURAL_GRID_HU: u32 = 16;
pub const STRUCTURAL_GRID_PRESETS: [u32; 4] = [0, 16, 32, 64];

/// Normalizes a structural-grid guard step (`0` = off, `<= 16` -> `16`, `<= 32` -> `32`, else `64`).
pub fn normalize_structural_grid_hu(grid_hu: u32) -> u32 {
    if grid_hu == 0 {
        0
    } else if grid_hu <= 16 {
        16
    } else if grid_hu <= 32 {
        32
    } else {
        64
    }
}

const fn default_structural_grid_hu() -> u32 {
    DEFAULT_STRUCTURAL_GRID_HU
}

/// Diagnostic severity ordered from least to most severe (`Ok < Info < Warning < Error`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Ok,
    Info,
    Warning,
    Error,
}

impl Severity {
    pub fn max(self, other: Self) -> Self {
        if other > self { other } else { self }
    }
}

/// Logical grouping of Empires & Source Engine checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckCategory {
    EdictsAndVehicles,
    SourceBudgets,
    AtmosphereFog,
    EmpiresRules,
    VisAndPortals,
    LeakRadar,
    VehicleClearance,
    TacticalBalance,
    PropsAndModels,
}

/// Configurable parameters scaling Empires runtime budgets to target server size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckConfig {
    pub target_players: u32,
    #[serde(default = "default_structural_grid_hu")]
    pub structural_grid_hu: u32,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            target_players: DEFAULT_TARGET_PLAYERS,
            structural_grid_hu: DEFAULT_STRUCTURAL_GRID_HU,
        }
    }
}

impl CheckConfig {
    pub fn with_target_players(target_players: u32) -> Self {
        Self {
            target_players: target_players.clamp(MIN_TARGET_PLAYERS, MAX_TARGET_PLAYERS),
            structural_grid_hu: DEFAULT_STRUCTURAL_GRID_HU,
        }
    }

    pub fn with_structural_grid(mut self, grid_hu: u32) -> Self {
        self.structural_grid_hu = normalize_structural_grid_hu(grid_hu);
        self
    }

    pub fn with_players_and_grid(target_players: u32, structural_grid_hu: u32) -> Self {
        Self {
            target_players: target_players.clamp(MIN_TARGET_PLAYERS, MAX_TARGET_PLAYERS),
            structural_grid_hu: normalize_structural_grid_hu(structural_grid_hu),
        }
    }

    pub fn clamped_players(self) -> u32 {
        self.target_players
            .clamp(MIN_TARGET_PLAYERS, MAX_TARGET_PLAYERS)
    }

    pub fn normalized_structural_grid_hu(self) -> u32 {
        normalize_structural_grid_hu(self.structural_grid_hu)
    }
}

/// Structured, actionable 1-click fix hint attached to a finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SuggestedFix {
    FixFogController {
        farz: u32,
    },
    SyncSkyCameraFog,
    SetEntityProperty {
        entity_ids: Vec<String>,
        key: String,
        value: String,
    },
    SetEntityProperties {
        entity_ids: Vec<String>,
        properties: Vec<(String, String)>,
    },
    ConvertBrushToFuncDetail {
        block_ids: Vec<String>,
    },
    SnapBlocksToGrid {
        block_ids: Vec<String>,
        grid_hu: u32,
    },
    DowngradeDisplacementPower {
        block_ids: Vec<String>,
    },
    SealDisplacementBacksides {
        block_ids: Vec<String>,
    },
    BindWaterCubemaps,
    /// Puts nodraw on the sides and bottoms of water.
    NodrawWaterSides {
        block_ids: Vec<String>,
    },
    /// Puts nodraw on capture zones, which the game would draw as an orange box.
    HideFlagZones {
        entity_ids: Vec<String>,
    },
    OptimizeLightmaps64p,
    RenameEntityKey {
        entity_ids: Vec<String>,
        old_key: String,
        new_key: String,
    },
    AddMissingEntityHint {
        classname: String,
        missing_count: usize,
    },
    RestrictBuildableRoofs {
        block_ids: Vec<String>,
    },
    SyncBiomeCamoSkin {
        skin: u8,
    },
    /// Closes the map with an invisible wall along its border.
    AddBoundaryWall,
    /// Lifts the whole map.
    LiftMap {
        lift_hu: i32,
    },
    /// Keeps players and buildings off hills nobody can walk onto.
    LimitHills,
    /// Fills the hills with hidden blocks, so that the game does not draw what lies behind them.
    FillHills,
    /// Moves the hidden blocks below a generated landscape out of dug holes.
    LowerHiddenGround,
    /// Levels ground and moves loose objects, so that a base has room for factory and radar.
    MakeBaseRoom,
    /// Converts thin non-blocking side/top/bottom faces on `func_occluder` brushes to `toolsnodraw`.
    FixOccluderEdges,
}

/// Single diagnostic emitted by `omni-checks`, localized in EN and DE.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckFinding {
    pub code: String,
    pub category: CheckCategory,
    pub severity: Severity,
    pub message_en: String,
    pub message_de: String,
    pub target_ids: Vec<String>,
    pub fix: Option<SuggestedFix>,
}

/// Empires networked edict budget & estimated buildable vehicle capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VehicleHeadroom {
    pub target_players: u32,
    pub used_edicts: usize,
    pub max_edicts: usize,
    pub free_edicts: usize,
    pub warn_static_edicts: usize,
    pub max_static_edicts: usize,
    pub player_reserved_edicts: usize,
    pub building_reserved_edicts: usize,
    pub estimated_buildable_vehicles: usize,
    pub status: Severity,
}

/// Complete report returned by `run_all_checks` / `run_all_checks_with_config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckReport {
    pub overall: Severity,
    pub target_players: u32,
    pub structural_grid_hu: u32,
    pub headroom: VehicleHeadroom,
    pub brush_count: usize,
    pub brush_side_count: usize,
    pub static_prop_count: usize,
    pub findings: Vec<CheckFinding>,
}

impl CheckReport {
    pub fn error_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
            .count()
    }

    pub fn info_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Info)
            .count()
    }

    pub fn ok(&self) -> bool {
        self.error_count() == 0
    }

    pub fn summary_en(&self) -> String {
        format!(
            "Empires Check ({}p): {} error(s), {} warning(s) · Edicts {}/{} (~{} vehicles free) · {} brushes",
            self.target_players,
            self.error_count(),
            self.warning_count(),
            self.headroom.used_edicts,
            self.headroom.max_edicts,
            self.headroom.estimated_buildable_vehicles,
            self.brush_count
        )
    }

    pub fn summary_de(&self) -> String {
        format!(
            "Empires-Prüfung ({} Sp.): {} Fehler, {} Warnung(en) · Edicts {}/{} (~{} Fahrzeuge frei) · {} Blöcke",
            self.target_players,
            self.error_count(),
            self.warning_count(),
            self.headroom.used_edicts,
            self.headroom.max_edicts,
            self.headroom.estimated_buildable_vehicles,
            self.brush_count
        )
    }
}
