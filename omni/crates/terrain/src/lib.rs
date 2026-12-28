//! Deterministic `f64` terrain heightfields, alpine/hydraulic erosion, vehicle-safe road grading,
//! Empires-compliant prop distribution, and Power-3 VMF displacement export with nodraw sealers.
//!
//! `omni-terrain` has zero filesystem access and depends only on `omni-map` within the workspace.

mod archetypes;
mod battlefield;
mod displacements;
mod erosion;
mod ground_props;
mod heightfield;
mod landscape;
mod natural;
mod noise;
mod overhangs;
mod pads;
mod roads;
mod seed_sweep;
mod terrain_base;
mod tex_synth;
mod vegetation;

pub use archetypes::{LandscapeArchetype, default_network, generate_archetype_heightfield};
pub use battlefield::{
    GroundSet, NetworkRequest, NetworkRoute, NetworkSpot, RouteNetwork, SpotKind,
    plan_route_network,
};
pub use displacements::{
    DISP_POWER, DISP_SIDE_VERTS, DispPatchSummary, DisplacementConfig, build_displacement_patches,
    build_terrain_map_layer,
};
pub use erosion::{
    ErosionConfig, apply_alpine_sharpen, apply_hydraulic_erosion, apply_thermal_erosion,
    erode_heightfield,
};
pub use ground_props::{
    GroundProp, GroundProps, PropAmount, PropKind, PropPick, known_props, usual_props,
};
pub use heightfield::{HeightField, TerrainGenConfig};
pub use landscape::{
    CustomHeightmapGrid, LandscapeBuildOutput, LandscapeConfig, PrefabPocketSpec, RampCorridorSpec,
    ResolvedPocket, apply_cliff_overhangs, apply_prefab_pockets, build_landscape_layer,
    carve_ramps_and_corridors, generate_landscape_heightfield, heightfield_from_custom_grid,
};
pub use natural::{rock_share, weather};
pub use noise::{SeededRng, fbm_2d, ridged_alpine_2d, value_noise_2d};
pub use roads::{
    MAX_EMPIRES_VEHICLE_GRADE_DEG, MIN_EMPIRES_TANK_ROAD_WIDTH_HU, RoadSample, RoadSpline,
    grade_roads_into_heightfield, max_profile_grade_deg, nearest_road_clearance,
    sample_catmull_rom,
};
pub use seed_sweep::{SeedSweepCandidate, SeedSweepReport, evaluate_seed_sweep};
pub use tex_synth::{
    SYNTH_TEX_VERSION, SynthTexturePreset, SynthesizedTextureSet, synth_material_name,
    synthesize_material_by_name, synthesize_textures,
};
pub use vegetation::{
    PropSpecies, ScatterConfig, four_tier_fade_distances, is_banned_prop_model, is_foliage_model,
    scatter_props,
};
