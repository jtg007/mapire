use omni_map::{Face, LightmapQualityPreset, RopeChainSpec, TracktrainSpec, WeatherSpec};
use serde::{Deserialize, Serialize};

pub const DEFAULT_WALL_THICKNESS: f64 = 16.0;
pub const DEFAULT_WALL_MATERIAL: &str = "DEV/DEV_MEASUREWALL01A";
pub const DEFAULT_FLOOR_MATERIAL: &str = "DEV/DEV_MEASUREGENERIC01B";

/// 3D world position given either as explicit coordinates or relative to a named anchor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PositionSpec {
    Absolute([f64; 3]),
    AnchorString(String),
    AnchorOffset {
        anchor: String,
        #[serde(default)]
        offset: [f64; 3],
    },
}

impl PositionSpec {
    /// Creates an absolute position in Source Hammer Units.
    pub fn absolute(x: f64, y: f64, z: f64) -> Self {
        Self::Absolute([x, y, z])
    }

    /// Creates a relational anchor reference (e.g. `"room1.east"`).
    pub fn anchor(expr: impl Into<String>) -> Self {
        Self::AnchorString(expr.into())
    }

    /// Creates a relational anchor reference with an additive `[dx, dy, dz]` offset.
    pub fn anchor_offset(anchor: impl Into<String>, offset: [f64; 3]) -> Self {
        Self::AnchorOffset {
            anchor: anchor.into(),
            offset,
        }
    }
}

/// Geometry specification for creating a convex block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BlockSpec {
    Box {
        origin: PositionSpec,
        size: [f64; 3],
        #[serde(default)]
        material: Option<String>,
    },
    Bounds {
        min: PositionSpec,
        max: PositionSpec,
        #[serde(default)]
        material: Option<String>,
    },
    Faces {
        faces: Vec<Face>,
    },
}

/// Selects either a numeric face index or a cardinal face direction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FaceSelector {
    Index(usize),
    Cardinal(String),
}

/// Selects all faces (when `face` is `None`) or specific matching faces on a block/entity target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceRef {
    pub target: String,
    #[serde(default)]
    pub face: Option<FaceSelector>,
}

fn default_auto_smooth_deg() -> f64 {
    45.0
}

pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}

/// Map- or selection-wide surface maintenance operations flattened onto `Command::SurfaceOp`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SurfaceOpKind {
    AutoSmooth {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_auto_smooth_deg")]
        max_angle_deg: f64,
    },
    OptimizeLightmaps64p,
    OptimizeLightmapsPreset {
        preset: LightmapQualityPreset,
    },
    NodrawHiddenFaces {
        #[serde(default)]
        targets: Vec<String>,
    },
    ReplaceMaterial {
        find: String,
        replace: String,
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default)]
        exact: bool,
    },
}

/// Hammer visgroup operations flattened onto `Command::VisgroupOp`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum VisgroupOpKind {
    Create {
        name: String,
        #[serde(default)]
        color: Option<[u8; 3]>,
    },
    Rename {
        id: u32,
        name: String,
    },
    Delete {
        id: u32,
    },
    Assign {
        id: u32,
        targets: Vec<String>,
    },
    Remove {
        id: u32,
        targets: Vec<String>,
    },
}

/// World coordinate axis used by `Align` and `Distribute`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignAxis {
    X,
    Y,
    Z,
}

/// Reference edge or center used by `Align`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignMode {
    Min,
    Center,
    Max,
}

fn default_arch_segments() -> u32 {
    8
}

fn default_tunnel_segments() -> u32 {
    8
}

fn default_cylinder_sides() -> u32 {
    12
}

fn default_stair_steps() -> u32 {
    8
}

pub(crate) fn default_true() -> bool {
    true
}

pub(crate) fn default_disp_power() -> u8 {
    3
}

pub(crate) fn default_cave_size() -> [f64; 3] {
    [512.0, 512.0, 320.0]
}

pub(crate) fn default_cave_wall_thickness() -> f64 {
    32.0
}

pub(crate) fn default_cave_seal_margin() -> f64 {
    16.0
}

pub(crate) fn default_collar_width_hu() -> f64 {
    128.0
}

pub(crate) fn default_seed_42() -> u64 {
    42
}

pub(crate) fn default_roof_restrict_height() -> f64 {
    192.0
}

pub(crate) fn default_map_zone_team() -> omni_map::MapZoneTeam {
    omni_map::MapZoneTeam::All
}

pub(crate) fn default_hurt_damage() -> u32 {
    20
}

pub(crate) fn default_symmetry_source_side() -> omni_map::SymmetrySourceSide {
    omni_map::SymmetrySourceSide::Auto
}

/// Parametric architecture shape parameters flattened onto `Command::ArchShape`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum ArchShapeParams {
    Arch {
        width_hu: f64,
        depth_hu: f64,
        wall_height_hu: f64,
        arch_rise_hu: f64,
        thickness_hu: f64,
        #[serde(default = "default_arch_segments")]
        segments: u32,
    },
    Tunnel {
        clear_width_hu: f64,
        length_hu: f64,
        wall_height_hu: f64,
        arch_rise_hu: f64,
        thickness_hu: f64,
        #[serde(default = "default_tunnel_segments")]
        segments: u32,
        #[serde(default)]
        liner_material: Option<String>,
        #[serde(default = "default_true")]
        seal_collar: bool,
    },
    Cylinder {
        radius_hu: f64,
        height_hu: f64,
        #[serde(default = "default_cylinder_sides")]
        sides: u32,
        #[serde(default)]
        hollow_thickness_hu: Option<f64>,
    },
    Wedge {
        size: [f64; 3],
    },
    Stairs {
        width_hu: f64,
        length_hu: f64,
        height_hu: f64,
        #[serde(default = "default_stair_steps")]
        step_count: u32,
        #[serde(default = "default_true")]
        auto_player_clip: bool,
    },
}

/// Curated symmetric Empires architecture and defense recipes for `Command::BuildRecipe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildRecipeKind {
    SymmetricBridge,
    SymmetricBunker,
    RetainingWall,
    MountainTunnelBlastGate,
}

/// Parametric array layout modes flattened onto `Command::PasteSpecial`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ArrayCloneMode {
    Linear {
        count: u32,
        offset: [f64; 3],
        #[serde(default)]
        rotation_step_deg: [f64; 3],
    },
    Radial {
        count: u32,
        pivot: [f64; 3],
        total_angle_deg: f64,
        #[serde(default = "default_true")]
        rotate_items: bool,
        #[serde(default)]
        height_step_hu: f64,
    },
    Grid {
        counts: [u32; 3],
        spacing: [f64; 3],
    },
    Spline {
        control_points: Vec<[f64; 3]>,
        count: u32,
        #[serde(default = "default_true")]
        align_tangent: bool,
    },
}

/// Tagged World FX specification executed by `Command::PlaceWorldFx`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorldFxSpec {
    RopeChain(RopeChainSpec),
    Tracktrain(TracktrainSpec),
    Weather(WeatherSpec),
}

pub(crate) fn default_wall_thickness() -> f64 {
    DEFAULT_WALL_THICKNESS
}

pub(crate) fn default_one() -> usize {
    1
}

/// Size factor that leaves a map as it is.
pub(crate) fn unchanged_size() -> f64 {
    1.0
}
