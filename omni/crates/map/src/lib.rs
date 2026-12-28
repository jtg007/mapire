//! Core map data model and deterministic `f64` convex block geometry.
//!
//! `omni-map` has zero filesystem access and no dependencies on other workspace crates.

mod arch_shapes;
mod arch_vault;
mod array_clone;
mod atmo_finish;
mod battlefield_area;
mod blend_layers;
mod blockout_vis_sealer;
mod boundary_wall;
mod brush_pivot;
mod bsp_rescue;
mod bsp_rescue_checks;
mod collision_bvh;
mod collision_sat;
mod compile_hash;
mod csg;
mod deform;
mod disp_alpha_stitch;
mod disp_bank;
mod disp_cave;
mod disp_cover;
mod disp_grid;
mod disp_paint;
mod disp_prop_catalog;
mod disp_prop_dressing;
mod disp_qhull;
mod disp_road_bench;
mod disp_road_overlays;
mod disp_sculpt;
mod disp_stitch;
mod disp_structure_stitch;
mod disp_vmf;
mod disp_water;
mod economy;
mod empires_base_room;
mod empires_base_room_plan;
mod empires_build_geom;
mod empires_build_grid;
mod empires_build_scene;
mod empires_build_specs;
mod empires_catalog_55;
pub mod empires_rules;
mod error;
mod face_uv;
mod flat_floor;
mod flat_ground_faces;
mod foreign_commander;
mod foreign_map;
mod foreign_match;
mod foreign_sides;
mod geometry;
mod glb_collision;
mod glb_collision_hull;
mod ground_grid;
mod ground_layers;
mod height_image;
mod hill_blockers;
mod hill_limits;
mod hotspot_uv;
mod label_letters;
mod leak_gaps;
mod lightmap_budget;
mod lightmap_smooth;
mod map_opt_audit;
mod map_opt_cull;
mod map_opt_cull_faces;
mod map_opt_terrain;
mod map_opt_vis;
mod map_opt_vis_choke;
mod map_opt_vis_manual;
mod map_resize;
mod map_zones;
mod model;
mod mprefab;
mod mprefab_place;
mod ops;
mod overlay_clip;
mod overlay_frame;
mod overlay_projection;
mod playtest_bvh;
mod playtest_bvh_build;
mod playtest_bvh_geom;
mod playtest_camera;
mod playtest_commander;
mod playtest_sim;
mod playtest_vehicle_sim;
mod playtest_vehicles;
mod polygon_decomp;
mod prop_scaling;
mod propper_backup;
mod reconstruct;
mod scale_gauges;
mod sha256;
mod skybox_ring;
mod skybox_ring_border;
mod skybox_ring_field;
mod skybox_ring_geom;
mod skybox_ring_noise;
mod smart_rebase;
mod spatial_query;
mod spatial_query_geom;
mod sun_shadow;
mod symmetry;
mod symmetry_props;
mod tactics;
mod tactics_nav;
mod terrain_palette;
mod track_overlays;
mod validate;
mod vertex_snap;
mod vis_and_fx;
mod vis_helpers;
mod vmf_meta;
mod voxel_seal;
mod voxel_seal_grid;

#[cfg(test)]
mod tests;
mod walk_area;
mod walk_through;

pub use arch_shapes::{ArchShapeSpec, generate_arch_shape};
pub use array_clone::{
    InstanceFixupStyle, fixup_instance_name, next_numbered_name, sample_catmull_rom_frame,
    transform_subtree,
};
pub use atmo_finish::{AtmosphereFinishConfig, AtmosphereFinishPlan, plan_atmosphere_finish};
pub use battlefield_area::{
    TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME, hidden_ground_in_the_way, needs_boundary_wall,
    plan_boundary_wall,
};
pub use blend_layers::{BlendLayers, blend_layers, detail_sprites_per_mhu2};
pub use blockout_vis_sealer::{
    BlockoutReplacePlan, BlockoutSealerMode, DEFAULT_VIS_SEALER_INSET_HU,
    PLAYERCLIP_SEALER_GRID_HU, VIS_SEALER_GRID_HU, compute_blockout_bounds_and_anchor_hu,
    convert_block_to_sealer, plan_blockout_replace,
};
pub use boundary_wall::{
    BOUNDARY_CLIMB_HU, BOUNDARY_WALL_MATERIAL, BOUNDARY_WALL_PREFIX, BoundaryWallSpec,
    build_boundary_wall, has_boundary_wall, is_tall_clip_wall,
};
pub use brush_pivot::missing_pivot;
pub use bsp_rescue::{
    BspRescueFinding, BspRescueOptions, BspRescueReport, BspRescueResult, BspRescueSeverity,
    analyze_bsp_rescue, apply_bsp_rescue_to_map, apply_bsp_rescue_with_spawn_origins,
};
pub use bsp_rescue_checks::safe_object_place;
pub use collision_bvh::{
    EMPIRES_PLAYER_HULL_HALF_XY, EMPIRES_PLAYER_HULL_HEIGHT, SpawnStuckHit,
    find_stuck_spawns_3d_bvh, transform_phy_hull_world_edges,
};
pub use compile_hash::{format_cordon_vmf_block, geometry_compile_hash, is_baked_compile_entity};
pub use csg::{
    MIN_CSG_SOLID_THICKNESS_HU, block_has_displacement, block_min_thickness_hu,
    convex_merge_blocks, hollow_block, is_block_on_structural_grid, stamp_opening,
    validate_csg_solid,
};
pub use disp_alpha_stitch::stitch_displacement_alphas;
pub use disp_bank::{ValleyBank, valley_bank_strokes};
pub use disp_cave::{
    build_cave_shell_blocks, has_backside_nodraw_seal, is_cave_seal_block,
    seal_displacement_backsides,
};
pub use disp_cover::GROUND_COVER_PAD_HU;
pub use disp_grid::{DisplacementGrid, reduce_face_to_quad_ccw};
pub use disp_paint::{
    apply_alpha_paint_sample, apply_cave_carve_sample, apply_multi_biome_sample,
    smooth_alpha_sample,
};
pub use disp_prop_catalog::model_lacks_vphysics;
pub use disp_prop_dressing::{
    BiomeDressingKind, PropSpraySpec, SprayKind, build_base_dressing_props,
    smart_snap_and_fade_props, spray_props_on_displacements,
};
pub use disp_qhull::{
    DispQhullIssue, downgrade_power4_blocks_to_3, downgrade_power4_to_3, validate_disp_qhull_safety,
};
pub use disp_road_bench::{
    MAX_TANK_ROAD_GRADE_DEG, MIN_TANK_TRACK_BENCH_WIDTH_HU, RoadBenchReport, RoadBenchSample,
    RoadBenchSpec, ensure_face_side_ids, grade_road_bench_on_displacements,
    sample_displacement_height_and_normal_at,
};
pub use disp_sculpt::{
    SculptBrushKind, SculptStrokeSpec, apply_sculpt_sample, apply_sculpt_sample_ext,
    apply_sculpt_stroke, subdivide_displacements,
};
pub use disp_stitch::{
    create_displacement_on_block, sample_displacement_height_at, stitch_displacement_seams,
};
pub use disp_structure_stitch::{
    StructureFootprint, StructureStitchReport, build_structure_foundations,
    clear_terrain_around_structures, collect_structure_footprints, is_foundation_block,
    stitch_terrain_to_structures,
};
pub use disp_vmf::{format_dispinfo_vmf, parse_dispinfo_vmf};
pub use disp_water::{
    DEFAULT_WATER_MATERIAL, EMPIRES_TANK_DROWN_DEPTH_HU, EMPIRES_TANK_SAFE_FORD_DEPTH_HU,
    WaterDepthAnalysis, WaterDepthClass, WaterDepthSample, WaterVolumeSpec,
    analyze_water_ford_depths, analyze_water_ford_depths_in_map, bind_water_cubemaps_in_map,
    build_water_volume, is_water_material,
};
pub use economy::{EconomyReport, TeamEconomySummary, analyze_map_economy};
pub use empires_base_room::{BASE_ROOM_REACH_HU, BaseRoom, find_base_room};
pub use empires_base_room_plan::{BaseRoomPlan, plan_base_room};
pub use empires_build_grid::{
    BuildBlockReason, BuildSiteEval, ClearanceGaugeResult, ClearanceVehicleProfile,
    EMPIRES_BUILD_TRACE_MASK, EmpBuildingKind, EmpBuildingSpec, EmpFaction, HeatmapSample,
    RoofExploitHit, compute_commander_build_heatmap, compute_vehicle_slope_heatmap,
    emp_building_spec, evaluate_build_site_0x4600402b, evaluate_clearance_at,
    find_unrestricted_buildable_roofs,
};
pub use empires_catalog_55::{
    EMPIRES_ENTITY_TEMPLATES, EmpiresCamoSkin, EmpiresEntityTemplate, EmpiresTemplateCategory,
    camo_skin_for_biome, find_empires_template,
};
pub use empires_rules::{
    AssetKind, BANNED_STATIC_MODEL_SUBSTRINGS, BRUSH_ENTITY_PRESETS, BrushEntityPreset,
    CheckContext, FOLIAGE_VRAD_FLAGS, FgdClassSchema, MissingAsset, ModelHullBounds, PhyConvexHull,
    PhyModelHulls, ROCKCLIFF_LOOKALIKE_SKIN, ROCKCLIFF_SAFE_SKIN, check_banned_static_prop,
    find_brush_entity_preset, four_tier_fade_distances, healthy_twin_of_banned_model,
    is_banned_static_prop, is_foliage_model, is_rockcliff_cluster_skin0, is_tree_model,
    normalize_model_path, recommended_prop_fade, safe_default_skin_for_model, shadow_outlives_prop,
    tree_fade_distances,
};
pub use error::GeometryError;
pub use face_uv::{
    JustifyMode, UvAlignMode, align_face_uv, evaluate_face_uv, extrude_face_with_locks,
    justify_faces, rotate_face_uv, rotate_face_uv_preserve, translate_block_with_texture_lock,
    wrap_face_uv_edge,
};
pub use flat_floor::{STARTER_FLOOR_NAME, is_starter_floor_block};
pub use flat_ground_faces::{FLAT_GROUND_MAX_SLOPE_DEG, GroundFaces, ground_faces_by_slope};
pub use foreign_map::{ForeignSetup, is_from_another_game, set_up_for_empires};
pub use geometry::{Aabb, BlockMetrics, Plane, ReconstructedBlock, ReconstructedFace, UvAxis};
pub use glb_collision::{
    AUTO_CONVEX_RATIO_WARN, CONVEXITY_TOL_HU, ConcavityHeuristic, ERR_CONCAVE_HULL,
    ERR_DEGENERATE_HULL, ERR_HULL_LIMIT, ERR_MISSING_EXPLICIT, ERR_MIXED_WINDING, ERR_OPEN_HULL,
    ExplicitHullMesh, GlbCollisionError, GlbCollisionIssue, GlbCollisionMode,
    GlbCollisionValidationResult, GlbNodeRole, MAX_CONVEX_HULLS, MIN_HULL_VOLUME_HU3,
    ValidatedCollisionHull, WARN_AUTO_CONVEX_CONCAVE, classify_glb_node_name,
    validate_glb_collision,
};
pub use ground_grid::{GroundGrid, ground_extent, ground_face, read_ground};
pub use height_image::HeightImage;
pub use hill_blockers::{
    HILL_CORE_PREFIX, HILL_HINT_NAME, HILL_SKY_PREFIX, HillArea, HillBlockers, HillState,
    VIS_HELPER_TAG, hill_state, is_hidden_helper, plan_hill_blockers, plan_map_hills, play_height,
    trim_hill_core,
};
pub use hill_limits::{
    HILL_LIMIT_PREFIX, HillLimits, build_hill_limits, is_hidden_limit, plan_hill_limits,
};
pub use hotspot_uv::{
    HotspotLayout, HotspotRegion, HotspotRole, apply_hotspot_uv, classify_hotspot_role,
    default_trim_hotspot_layout,
};
pub use label_letters::{LABEL_CAPS, LABEL_CELL, LABEL_MATERIAL, LABEL_SHEET, label_cell};
pub use leak_gaps::{HairlineGap, find_hairline_gap};
pub use lightmap_budget::{
    LightmapBudgetEstimate, LightmapBudgetGrade, LightmapQualityPreset, MAX_DISP_LUXELS_PER_FACE,
    SOURCE_LIGHTMAP_PAGE_BYTES, estimate_map_lightmap_budget, min_safe_lightmap_scale_capped,
    optimize_lightmaps_with_preset,
};
pub use lightmap_smooth::{
    LightmapOptReport, MAX_SOURCE_LUXELS_PER_FACE, NodrawBlockRole, auto_smooth_blocks,
    face_luxel_dimensions, min_safe_lightmap_scale, nodraw_hidden_faces,
    nodraw_hidden_faces_scoped, optimize_lightmaps_64p,
};
pub use map_opt_audit::{MapOptimizationAudit, audit_map_optimization};
pub use map_opt_cull::{
    TOOL_AREAPORTAL, TOOL_BLACK, TOOL_OCCLUDER, convert_blocks_to_areaportal_window,
    embed_occluders_in_targets, fix_occluder_edge_faces, plan_auto_wall_occluders,
};
pub use map_opt_cull_faces::{
    MaterialBatchReport, PropFadeUpdate, analyze_material_and_prop_batching,
    find_unseen_faces_for_nodraw, plan_consolidate_rare_materials, plan_raycast_prop_fades,
};
pub use map_opt_terrain::{
    DISP_FLAG_NO_HULL_COLL, DISP_FLAG_NO_PHYSICS_COLL, DISP_FLAG_NO_RAY_COLL,
    DISP_FLAGS_SKYBOX_NO_COLL, DispLodPlan, WaterTrimPlan, distinct_expensive_water_heights,
    plan_adaptive_displacement_lod, plan_prop_physics_diet, plan_trim_buried_water,
};
pub use map_opt_vis::{
    CHOKE_HINT_PREFIX, MANUAL_CHOKE_HINT_PREFIX, MANUAL_CHOKE_TAG, MANUAL_HILL_CORE_PREFIX,
    MANUAL_VIS_CORE_TAG, VisBuildMode, VisPassConfig, VisPassPlan, build_sky_hint_block,
    evaluate_vis_plane_benefit, is_choke_hint_block, is_vis_core_block, plan_vis_pass,
};
pub use map_opt_vis_manual::{
    ManualCoreSnapPlan, VisXraySnapshot, build_manual_hill_core_polygon,
    build_vertical_hint_curtain, compute_live_vis_xray, detect_poking_vis_cores,
    snap_hill_cores_below_terrain,
};
pub use map_resize::{RESIZE_RANGE, lift_map, lift_off_origin, resize_map};
pub use map_zones::{
    MapZoneCategory, MapZoneKind, MapZoneSpec, MapZoneTeam, build_zone_entity_keyvalues,
    classify_block_zone_kind, classify_entity_zone_kind, map_zone_spec,
};
pub use model::{Block, Entity, Face, IoConnection, Map, VisgroupDef, format_origin};
pub use mprefab::{
    GlbScalePreset, MAX_GLB_ASSET_ID_LEN, MAX_STUDIOHDR_MODELNAME_LEN, MPREFAB_ID_KEY,
    MPREFAB_INST_KEY, MPREFAB_MODEL_NAMESPACE, MPREFAB_MODEL_ROOT_POSIX, MPREFAB_PATH_KEY,
    MPREFAB_ROLE_KEY, MPREFAB_ROLE_PLAYERCLIP_CORE, MPREFAB_ROLE_PROP, MPREFAB_ROLE_VIS_BLOCKER,
    MPREFAB_ROLE_VIS_SEALER, MPREFAB_ROLE_ZONE, MPREFAB_SCHEMA_VERSION, MPREFAB_SHA256_KEY,
    MprefabBoundsHu, MprefabCollisionMeta, MprefabGeometryMeta, MprefabManifest,
    MprefabPlacementConfig, MprefabPlacementOutput, MprefabScaleMeta, MprefabVisBlocker,
    MprefabZone, build_mprefab_placement, derive_glb_asset_id, map_mprefab_zone_type,
    normalize_mprefab_posix_path, validate_glb_model_path_budget, validate_mprefab_asset_id,
};
pub use overlay_frame::{
    MAX_OVERLAY_SIZE_HU, MIN_OVERLAY_SIZE_HU, OverlayFrame, upright_overlay_axes,
};
pub use overlay_projection::{
    DEFAULT_DECAL_SIZE_HU, OverlayFaceRef, ProjectedOverlay, ProjectedVertex, faces_under_overlay,
    is_overlay_or_decal, overlay_material, overlay_side_ids, project_overlays,
};
pub use playtest_bvh::{
    CollisionMask, PlaytestBvh, PlaytestGroundSample, PlaytestRayHit, PlaytestWorld,
};
pub use playtest_sim::{
    COMMANDER_DEFAULT_PITCH_DEG, COMMANDER_ZOOM_MAX_HU, COMMANDER_ZOOM_MIN_HU, CommanderCursorEval,
    INFANTRY_CROUCH_SPEED_HU_S, INFANTRY_EYE_CROUCH_HU, INFANTRY_EYE_STAND_HU,
    INFANTRY_GRAVITY_HU_S2, INFANTRY_HALF_XY_HU, INFANTRY_HEIGHT_CROUCH_HU,
    INFANTRY_HEIGHT_STAND_HU, INFANTRY_JUMP_SPEED_HU_S, INFANTRY_MAX_SLOPE_DEG,
    INFANTRY_SPRINT_SPEED_HU_S, INFANTRY_STEP_HEIGHT_HU, INFANTRY_SWIM_SPEED_HU_S,
    INFANTRY_WALK_SPEED_HU_S, INFANTRY_WATER_WADE_DEPTH_HU, InteractableHit, PlaytestCameraPose,
    PlaytestInput, PlaytestMode, PlaytestState, TANK_BRAKE_DECEL_HU_S2, TractionState,
    VEHICLE_FOLLOW_DIST_MAX_HU, VEHICLE_FOLLOW_DIST_MIN_HU, VehicleGroundProbe,
    adjust_playtest_zoom, camera_pose_for_state, cycle_commander_building,
    evaluate_commander_cursor, find_interactable_entity, probe_vehicle_ground,
    rotate_commander_building, spawn_playtest_state, step_commander, step_infantry, step_playtest,
    step_vehicle_analytical, toggle_commander_faction,
};
pub use playtest_vehicles::{
    DEFAULT_VEHICLE_ID, EMPIRES_TIRE_TERRAIN_FRICTION, EMPIRES_VEHICLES, EmpiresVehicleSpec,
    SOURCE_MPH_TO_HU_S, VehicleRigPart, get_empires_vehicle, hull_rotation_matrix,
    next_empires_vehicle_id, rotation_matrix_to_source_angles, vehicle_rig_parts,
};
pub use polygon_decomp::{decompose_polygon_2d, extrude_polygon_2d};
pub use prop_scaling::{
    MAX_PROPPER_ASSET_ID_LEN, PROP_BAKE_RECIPE_VERSION, PROP_SCALE_DEFAULT, PROP_SCALE_EPS,
    PROP_SCALE_MAX, PROP_SCALE_MIN, PROP_SCALE_STEP, PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY,
    PROPPER_MODEL_NAMESPACE, PROPPER_MODEL_ROOT_POSIX, PROPPER_SHA256_KEY, SCALE_CACHE_KEY_PROP,
    SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY, SCALED_MODEL_NAMESPACE, SCALED_MODEL_ROOT_POSIX,
    ScaleBakeOriginKind, compute_scaled_prop_cache_key, derive_propper_asset_id,
    is_identity_prop_scale, parse_entity_pending_scale, propper_model_path, propper_qc_modelname,
    quantize_prop_scale, scale_tag_for_model, scaled_prop_model_path, scaled_prop_qc_modelname,
    scaled_prop_variant_id, validate_prop_scale,
};
pub use propper_backup::{
    PROPPER_BACKUP_SCHEMA_VERSION, PropperCollisionMode, PropperSourceBackup, build_propper_backup,
    build_propper_static_entity, restore_propper_blocks_world,
};
pub use scale_gauges::{
    GaugeClearanceStatus, SCALE_GAUGES, ScaleGaugeKind, ScaleGaugeSpec, evaluate_measure_clearance,
};
pub use sha256::sha256_hex;
pub use skybox_ring::{
    MAX_OVERLAY_FACES, SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL, SkyboxRingConfig,
    SkyboxRingOutput, build_3d_skybox_ring, cloud_abyss_sea_material_name,
    skybox_fade_material_name,
};
pub use skybox_ring_geom::is_skybox_ring_block;
pub use skybox_ring_noise::{
    SkyboxBiome, skybox_ring_material_for_map, skybox_water_material_name,
};
pub use smart_rebase::{
    RebasePlan, RebaseTargetMode, apply_smart_rebase_to_map, compute_rebase_delta, map_full_bounds,
    preview_smart_rebase_readonly,
};
pub use spatial_query::{
    SpatialHit, SpatialHitKind, SurfaceSample, raycast_map, sample_map_surface,
};
pub use sun_shadow::{pitch_and_yaw, shadow_angles, shadow_angles_for_sun};
pub use symmetry::{
    SymmetryMode, SymmetryReport, SymmetrySourceSide, measure_map_symmetry, transform_angles_3d,
    transform_movedir_str, transform_point_xy, transform_yaw_deg,
};
pub use symmetry_props::{
    swap_empires_faction_classname, swap_empires_faction_model, swap_empires_faction_properties,
    swap_targetname_faction_token, transform_info_overlay_properties,
};
pub use tactics::{
    ARTILLERY_WEAPONS, ArtilleryAnalysis, ArtilleryRing, ArtilleryWeaponId, ArtilleryWeaponSpec,
    SightlineAnalysis, SightlineSegment, analyze_artillery_range, analyze_sightlines,
};
pub use tactics_nav::{
    RushTargetTiming, RushTimingAnalysis, RushUnitClass, WalkabilityAnalysis, analyze_rush_timing,
    analyze_walkability,
};
pub use terrain_palette::{
    TERRAIN_MATERIAL_FOLDER, TERRAIN_MATERIALS, TerrainLayer, TerrainMaterial, terrain_material,
    terrain_materials_in,
};
pub use track_overlays::{TRACK_MATERIAL, TrackMark, snap_to_track, track_overlays};
pub use vertex_snap::{snap_block_vertices_to_grid, weld_block_vertices};
pub use vis_and_fx::{
    RopeChainSpec, TracktrainSpec, VisHelperConfig, VisHelperPlan, WeatherKind, WeatherSpec,
    WorldFxKind, WorldFxOutput, build_roof_aware_weather, build_rope_chain, build_tracktrain_route,
    plan_vis_helpers,
};
pub use vis_helpers::{lift_vis_zones_above, vis_zone_holds_water};
pub use vmf_meta::{EditorMeta, VmfPreservedBlocks};
pub use voxel_seal::{VoxelLeakResult, check_areaportal_seal_3d, run_3d_voxel_leak_radar};
pub use walk_through::is_walk_through_brush_entity;
