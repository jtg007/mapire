//! Typed payload definitions for `Command::OptimizeMap` (atomic undoable map optimization).

use omni_map::{LightmapQualityPreset, VisPassConfig};
use serde::{Deserialize, Serialize};

fn default_cover_hu() -> f64 {
    32.0
}
fn default_true() -> bool {
    true
}
fn default_max_auto_occ() -> usize {
    8
}
fn default_fade_start() -> u32 {
    1_400
}
fn default_fade_end() -> u32 {
    2_200
}
fn default_rare_uses() -> usize {
    2
}
fn default_shore_margin() -> f64 {
    256.0
}
fn default_flatness_tol() -> f64 {
    6.0
}

/// Unified command payload for `Command::OptimizeMap`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeMapCmd {
    #[serde(flatten)]
    pub op: OptimizeMapOp,
}

/// Specific map optimization action executed atomically as 1 undo step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OptimizeMapOp {
    /// Runs the full recommended optimization suite (VIS, unseen faces, fades, water, disps, physics, lightmaps).
    FullRecommended {
        #[serde(default)]
        vis: VisPassConfig,
        #[serde(default = "default_shore_margin")]
        shore_margin_hu: f64,
        #[serde(default = "default_flatness_tol")]
        disp_flatness_tol_hu: f64,
        #[serde(default = "default_true")]
        strip_outer_hull_coll: bool,
        #[serde(default)]
        lightmap_preset: LightmapQualityPreset,
    },
    /// Runs the configurable Auto / Hybrid / Manual VIS pass (hill cores, sky hint, sector visclusters, chokes).
    ApplyVisPass {
        #[serde(default)]
        config: VisPassConfig,
    },
    /// Extrudes a user-drawn 2D polygon into convex `TOOLS/TOOLSNODRAW` hill cores strictly below terrain.
    ManualHillCorePolygon {
        points_xy: Vec<[f64; 2]>,
        #[serde(default = "default_cover_hu")]
        cover_hu: f64,
        #[serde(default)]
        target_top_z: Option<f64>,
    },
    /// Snaps targeted (or all) hill cores safely below terrain, optionally unifying Z and placing `vis_hint_plane`.
    SnapHillCoresBelowTerrain {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_cover_hu")]
        cover_hu: f64,
        #[serde(default = "default_true")]
        unify_and_cap_hint: bool,
    },
    /// Places a `16 HU`-thick vertical `TOOLSSKIP`/`TOOLSHINT` valley curtain between two XY points.
    PlaceVerticalHintCurtain {
        start_xy: [f64; 2],
        end_xy: [f64; 2],
        #[serde(default)]
        plane_z_override: Option<f64>,
    },
    /// Removes generated VIS helpers (optionally also clearing manual cores & manual curtains).
    ClearVisHelpers {
        #[serde(default)]
        include_manual: bool,
    },
    /// Embeds `func_occluder` inside selected wall blocks or automatically inside major interior walls.
    EmbedOccluder {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default)]
        auto_major_walls: bool,
        #[serde(default = "default_max_auto_occ")]
        max_auto: usize,
    },
    /// Converts thin non-blocking side/top/bottom faces on existing `func_occluder`s to `TOOLS/TOOLSNODRAW`.
    FixOccluderEdges,
    /// Converts selected opening block(s) into `func_areaportalwindow` + linked fade `func_brush`.
    ConvertToAreaportalWindow {
        targets: Vec<String>,
        #[serde(default = "default_fade_start")]
        fade_start_hu: u32,
        #[serde(default = "default_fade_end")]
        fade_end_hu: u32,
    },
    /// Tightens `prop_static` fade distances via deterministic 3D raycast line-of-sight analysis.
    TightenPropFadesRaycast {
        #[serde(default)]
        max_fog_cull_hu: Option<f64>,
    },
    /// Strips guaranteed-unseen coplanar and terrain-buried brush faces to `TOOLS/TOOLSNODRAW`.
    StripUnseenFacesNodraw,
    /// Consolidates rare (`<= max_uses`) non-tool brush materials into the dominant same-folder material.
    ConsolidateRareMaterials {
        #[serde(default = "default_rare_uses")]
        max_uses: usize,
    },
    /// Crops oversized water brushes buried under hills to wet cells + shore margin and adds `water_lod_control`.
    TrimBuriedWater {
        #[serde(default = "default_shore_margin")]
        shore_margin_hu: f64,
    },
    /// Downsamples flat/outer Power-3 displacements to Power-2, stitches seams, and sets outer collision flags.
    AdaptiveDisplacementLod {
        #[serde(default = "default_flatness_tol")]
        flatness_tol_hu: f64,
        #[serde(default = "default_true")]
        strip_outer_hull_coll: bool,
    },
    /// Sets `solid = 0` on outer-border, skybox, small-bush, and unreachable high-roof `prop_static`s.
    PropPhysicsDiet,
}
