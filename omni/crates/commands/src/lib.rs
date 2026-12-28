//! Deterministic map command execution, relational anchors, short IDs, and persistent history.
//!
//! `omni-commands` has zero filesystem access and depends only on `omni-map` in the workspace.

mod anchor;
mod command;
mod command_types;
mod command_types_71a;
mod command_types_71b;
mod command_types_73;
mod command_types_motion;
mod command_types_opt;
mod command_types_overlay;
mod command_types_secret;
mod error;
mod exec;
mod exec_73;
mod exec_arch;
mod exec_arrange;
mod exec_array_clone;
mod exec_array_names;
mod exec_assets_71a;
mod exec_bake_71b;
mod exec_brush_entity;
mod exec_commander_switch;
mod exec_csg;
mod exec_disp;
mod exec_disp_cave;
mod exec_disp_reground;
mod exec_dispatch_ext;
mod exec_empires_61b;
mod exec_entity_ops;
mod exec_face_ops;
mod exec_io_vis_cordon;
mod exec_label;
mod exec_modify;
mod exec_motion;
mod exec_opt;
mod exec_overlay_clip;
mod exec_overlays;
mod exec_polygon;
mod exec_recipes;
mod exec_recipes_gate;
mod exec_secret_portal;
mod exec_secret_weapons;
mod exec_shape;
mod exec_shape_terrain;
mod exec_symmetry_62;
mod exec_symmetry_62_part;
mod exec_vertex;
mod exec_world_63b;
mod exec_world_dressing;
mod exec_zones_sym_62;
mod history;
mod history_pool;
mod ids;
mod targets;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_arch_recipes;
#[cfg(test)]
mod tests_array_clone;
#[cfg(test)]
mod tests_brush_entity;
#[cfg(test)]
mod tests_csg_arrange;
#[cfg(test)]
mod tests_disp;
#[cfg(test)]
mod tests_disp_cave;
#[cfg(test)]
mod tests_empires_61b;
#[cfg(test)]
mod tests_entity_ops;
#[cfg(test)]
mod tests_face_edit;
#[cfg(test)]
mod tests_io_vis_cordon;
#[cfg(test)]
mod tests_motion;
#[cfg(test)]
mod tests_secret_weapons;
#[cfg(test)]
mod tests_shape_terrain;
#[cfg(test)]
mod tests_world_dressing;
#[cfg(test)]
mod tests_zones_sym_62;

pub use anchor::VALID_ANCHORS;
pub use command::{
    AlignAxis, AlignMode, ApplyScaledPropBakeCmd, ArchShapeParams, ArrayCloneMode,
    BakeBrushesToPropCmd, BlockSpec, BspRescueCmd, BuildRecipeKind, Command, CommanderSwitchAction,
    CommanderSwitchSpec, EditOverlayCmd, FaceRef, FaceSelector, HotReloadMprefabCmd, LaunchPadSpec,
    LiftSpec, OptimizeMapCmd, OptimizeMapOp, PlaceMprefabCmd, PlaceOverlayCmd, PortalPairSpec,
    PositionSpec, RebaseMapCmd, ReplaceBlockoutCmd, SkyboxSyncSpec, SurfaceImageKind,
    SurfaceOpKind, UnbakePropToBrushesCmd, VisgroupOpKind, WorldFxSpec,
};
pub use command_types_secret::{EMPIRES_VALID_CHASSIS_NAMES, is_valid_empires_chassis};
pub use error::CommandError;
pub use exec_commander_switch::{
    CommanderSwitchLinks, default_press_input, plan_commander_switch_links,
};
pub use exec_entity_ops::{DynamicLightConversionPreview, preview_dynamic_light_conversion};
pub use exec_shape_terrain::ShapeTerrainSpec;
pub use history::{ApplyOutcome, History};
pub use ids::{canonical_map_hash, canonical_map_json};
pub use omni_map::{
    AtmosphereFinishConfig, AtmosphereFinishPlan, BiomeDressingKind, BlockoutReplacePlan,
    BlockoutSealerMode, BuildBlockReason, BuildSiteEval, CheckContext, ClearanceGaugeResult,
    ClearanceVehicleProfile, DEFAULT_VIS_SEALER_INSET_HU, DEFAULT_WATER_MATERIAL, DispQhullIssue,
    DisplacementGrid, EMPIRES_BUILD_TRACE_MASK, EMPIRES_ENTITY_TEMPLATES,
    EMPIRES_TANK_DROWN_DEPTH_HU, EMPIRES_TANK_SAFE_FORD_DEPTH_HU, EmpBuildingKind, EmpBuildingSpec,
    EmpFaction, EmpiresCamoSkin, EmpiresEntityTemplate, EmpiresTemplateCategory, GlbCollisionError,
    GlbCollisionIssue, GlbCollisionMode, GlbCollisionValidationResult, GlbScalePreset,
    HeatmapSample, LightmapBudgetEstimate, LightmapBudgetGrade, LightmapQualityPreset,
    MAX_GLB_ASSET_ID_LEN, MAX_OVERLAY_FACES, MAX_STUDIOHDR_MODELNAME_LEN, MAX_TANK_ROAD_GRADE_DEG,
    MIN_TANK_TRACK_BENCH_WIDTH_HU, MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_MODEL_NAMESPACE,
    MPREFAB_PATH_KEY, MPREFAB_ROLE_KEY, MPREFAB_ROLE_PLAYERCLIP_CORE, MPREFAB_ROLE_PROP,
    MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_VIS_SEALER, MPREFAB_ROLE_ZONE, MPREFAB_SCHEMA_VERSION,
    MPREFAB_SHA256_KEY, MapZoneCategory, MapZoneKind, MapZoneSpec, MapZoneTeam, MprefabBoundsHu,
    MprefabCollisionMeta, MprefabGeometryMeta, MprefabManifest, MprefabPlacementConfig,
    MprefabPlacementOutput, MprefabScaleMeta, MprefabVisBlocker, MprefabZone,
    PLAYERCLIP_SEALER_GRID_HU, PropSpraySpec, RoadBenchReport, RoadBenchSample, RoadBenchSpec,
    RoofExploitHit, RopeChainSpec, SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL, SculptBrushKind,
    SculptStrokeSpec, SkyboxRingConfig, SkyboxRingOutput, SprayKind, StructureFootprint,
    StructureStitchReport, SymmetryMode, SymmetryReport, SymmetrySourceSide, TracktrainSpec,
    VIS_SEALER_GRID_HU, VisHelperConfig, VisHelperPlan, WaterDepthAnalysis, WaterDepthClass,
    WaterDepthSample, WaterVolumeSpec, WeatherKind, WeatherSpec, WorldFxKind, WorldFxOutput,
    analyze_water_ford_depths, analyze_water_ford_depths_in_map, bind_water_cubemaps_in_map,
    build_3d_skybox_ring, build_base_dressing_props, build_cave_shell_blocks,
    build_mprefab_placement, build_roof_aware_weather, build_rope_chain,
    build_structure_foundations, build_tracktrain_route, build_water_volume,
    build_zone_entity_keyvalues, camo_skin_for_biome, classify_block_zone_kind,
    classify_entity_zone_kind, cloud_abyss_sea_material_name, collect_structure_footprints,
    compute_blockout_bounds_and_anchor_hu, compute_commander_build_heatmap,
    compute_vehicle_slope_heatmap, convert_block_to_sealer, derive_glb_asset_id,
    downgrade_power4_blocks_to_3, emp_building_spec, ensure_face_side_ids,
    evaluate_build_site_0x4600402b, evaluate_clearance_at, find_empires_template,
    find_unrestricted_buildable_roofs, grade_road_bench_on_displacements, has_backside_nodraw_seal,
    is_cave_seal_block, is_foundation_block, is_water_material, map_mprefab_zone_type,
    map_zone_spec, measure_map_symmetry, normalize_mprefab_posix_path, plan_atmosphere_finish,
    plan_blockout_replace, plan_vis_helpers, sample_displacement_height_and_normal_at,
    seal_displacement_backsides, skybox_fade_material_name, smart_snap_and_fade_props,
    snap_to_track, spray_props_on_displacements, stitch_displacement_alphas,
    stitch_terrain_to_structures, validate_disp_qhull_safety, validate_glb_collision,
    validate_glb_model_path_budget, validate_mprefab_asset_id,
};
pub use omni_map::{
    BspRescueFinding, BspRescueOptions, BspRescueReport, BspRescueResult, BspRescueSeverity,
    RebasePlan, RebaseTargetMode, analyze_bsp_rescue, apply_bsp_rescue_to_map,
    apply_bsp_rescue_with_spawn_origins, apply_smart_rebase_to_map, compute_rebase_delta,
    map_full_bounds, preview_smart_rebase_readonly,
};
pub use omni_map::{
    MAX_PROPPER_ASSET_ID_LEN, PROP_BAKE_RECIPE_VERSION, PROP_SCALE_DEFAULT, PROP_SCALE_EPS,
    PROP_SCALE_MAX, PROP_SCALE_MIN, PROP_SCALE_STEP, PROPPER_BACKUP_SCHEMA_VERSION,
    PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_MODEL_NAMESPACE, PROPPER_MODEL_ROOT_POSIX,
    PROPPER_SHA256_KEY, PropperCollisionMode, PropperSourceBackup, SCALE_CACHE_KEY_PROP,
    SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY, SCALED_MODEL_NAMESPACE, SCALED_MODEL_ROOT_POSIX,
    ScaleBakeOriginKind, build_propper_backup, build_propper_static_entity,
    compute_scaled_prop_cache_key, derive_propper_asset_id, is_identity_prop_scale,
    parse_entity_pending_scale, propper_model_path, propper_qc_modelname, quantize_prop_scale,
    restore_propper_blocks_world, scale_tag_for_model, scaled_prop_model_path,
    scaled_prop_qc_modelname, scaled_prop_variant_id, sha256_hex, validate_prop_scale,
};
