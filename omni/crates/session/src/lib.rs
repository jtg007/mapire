//! Project persistence, single-owner locking, background autosave, Empires assets/play/guardian/
//! terrain/atmosphere/release facade, and session API for Omni.

mod asset_decals;
mod asset_global;
mod asset_streamer;
mod assets;
mod assets_71a_migrate;
mod assets_71a_ops;
mod assets_audio_vfx;
mod assets_blend;
mod assets_catalog;
mod assets_catalog_materials;
mod assets_models;
mod atomic;
mod autosave;
mod bake_71b_ops;
mod build_order;
mod chalk_81;
mod cheap_ground;
mod command_hints;
mod compile_delta;
mod describe;
mod describe_assets;
mod describe_commands;
mod describe_commands_42a;
mod describe_commands_42b;
mod describe_commands_43a;
mod describe_commands_4a;
mod describe_commands_4b;
mod describe_commands_4c;
mod describe_commands_5a;
mod describe_commands_5b;
mod describe_commands_63b;
mod describe_commands_71a;
mod describe_commands_71b;
mod describe_commands_73;
mod describe_commands_81;
mod describe_commands_motion;
mod describe_commands_opt;
mod describe_commands_overlay;
mod describe_commands_secret;
mod empires;
mod empires_helpers;
mod error;
mod facade;
mod facade_find;
mod flat_ground;
mod guardian;
mod guardian_fixes;
mod guardian_objects;
mod guardian_snap;
mod instances;
mod instances_support;
mod lock;
mod missing_assets;
mod opt_ops;
mod play_minimap;
mod playtest_runtime;
mod playtest_runtime_support;
mod release_ops;
mod rescue_foreign;
mod rescue_foreign_looks;
mod rescue_grass;
mod rescue_leaks;
mod rescue_project;
mod rescue_rebase_73_ops;
mod rescue_source;
mod secret_assets;
mod session;
mod session_io;
mod session_ops;
mod spatial_81_ops;
mod starter_maps;
mod starter_options;
mod starter_preview;
mod storage;
mod storage_meta;
mod storage_terrain;
mod user_prefabs;
mod user_settings;
mod world_63b_ops;
mod world_heightmap;
mod world_landscape;
mod world_landscape_standing;
mod world_ops;

pub use asset_decals::{SessionDecal, overlay_start_size};
pub use asset_global::{global_asset_catalog, reload_global_asset_catalog};
pub use asset_streamer::{AssetStreamEvent, AssetStreamRequest, AssetStreamer};
pub use assets::{
    AssetCatalog, FgdClassInfo, FgdClassSummary, SessionModelMesh, SessionModelSubmesh,
    SessionTexture,
};
pub use assets_71a_ops::{
    CompiledAndStagedGlb, OMNI_ASSETS_SUBDIR, StagedMprefabInfo, StaleMprefabHit,
    compile_glb_to_mprefab_offlock, custom_asset_fallback_root, default_mprefab_library_dirs,
    detect_stale_placed_mprefabs, discover_studiomdl_summary, export_blockout_glb_from_map,
    import_pbr_brush_material_offlock, inspect_glb_offlock, scan_mprefab_library_entries,
    stage_mprefab_bundle_offlock,
};
pub use assets_audio_vfx::SessionParticleBundle;
pub use assets_blend::{SessionBlendMaterial, load_project_blend_material};
pub use assets_catalog::{
    EntityCategory, PropCatalogEntry, PropCategory, classify_entity_category,
    classify_prop_category,
};
pub use assets_catalog_materials::{
    MaterialCategory, classify_material_category, is_source_tool_material,
};
pub use autosave::AutosaveConfig;
pub use bake_71b_ops::{
    ScaleCacheStatus, ScaledPropCandidate, bake_all_pending_scaled_props_offlock,
    bake_brushes_to_prop_offlock, bake_scaled_prop_offlock, collect_scaled_prop_candidates,
    inspect_scale_bake_cache_status, load_propper_backup_for_entity,
    propper_backup_dir_for_staging, propper_backup_path,
};
pub use build_order::{BuildOrder, BuildStage, MapPlan, MapPlanEdit, split_plan_commands};
pub use chalk_81::{
    ChalkAuthor, ChalkKind, ChalkMarker, ChalkOp, DEFAULT_AGENT_CHALK_COLOR,
    DEFAULT_HUMAN_CHALK_COLOR, MAX_CHALK_MARKERS, is_pure_chalk_commands_json,
    validate_chalk_op_json,
};
pub use command_hints::ignored_command_fields;
pub use compile_delta::{
    CompileDeltaKind, CompileDeltaRecord, CompileDeltaStatus, HotpatchOutcome,
};
pub use describe::{DescribeField, DescribeKind, DescribeResult, describe_topic};
pub use empires::{
    LeakSummary, LookCapture, LookProvider, LookRequest, PlayRequest, PlaySummary, PreparedPlayJob,
};
pub use error::SessionError;
pub use facade::{
    ApplySummary, BoundsDto, FindItem, FindKind, FindQuery, FindResult, MapOverview,
    parse_commands_json,
};
pub use flat_ground::{flat_floor_area, flat_floor_to_terrain_cmds};
pub use guardian::AutoFixSummary;
pub use guardian_snap::extend_starter_sky_walls_down_cmds;
pub use lock::{OwnerInfo, read_active_owner_info};
pub use missing_assets::object_warnings;
pub use opt_ops::{audit_map_optimization_offlock, compute_vis_xray_offlock};
pub use playtest_runtime::{
    PlaytestIoEventLog, PlaytestOverlaySnapshot, PlaytestSession,
    collect_map_phy_hulls_for_playtest,
};
pub use rescue_project::{
    BspRescueChoices, BspRescueOutcome, CompilerTrial, default_rescue_dir, rescue_bsp_to_project,
};
pub use rescue_rebase_73_ops::{
    analyze_bsp_rescue_offlock, decompile_bsp_offlock, deploy_isolated_server_offlock,
    discover_dedicated_server_summary, prepare_bsp_rescue_offlock, preview_smart_rebase,
    run_isolated_bot_smoke_offlock, run_isolated_bot_smoke_offlock_cancellable,
    verify_nav_file_offlock,
};
pub use secret_assets::{
    ColorCorrectionPlacement, ColorLutSessionResult, ColorLutSessionSpec,
    WaterLodMinimapSessionSpec, WaterLodOverlayShape,
};
pub use session::Session;
pub use session_ops::SessionHandoverBundle;
pub use spatial_81_ops::{
    CheckFocus, EconomyQuerySummary, FindMode, RescueQuerySummary, TacticsQuerySummary,
    TerrainQuerySummary, audit_io_logic_offlock, economy_query_summary_offlock,
    raycast_map_offlock, rescue_query_summary_offlock, run_checks_offlock, sample_surface_offlock,
    simulate_io_offlock, tactics_query_summary_offlock, terrain_query_summary_offlock,
};
pub use starter_maps::build_starter_map;
pub use starter_options::{StarterGround, StarterOptions, StarterSize};
pub use starter_preview::{StarterPreview, starter_preview};
pub use storage::{
    DEFAULT_FOG_FARZ, DEFAULT_GRID_SIZE, DEFAULT_SKY, DEFAULT_TARGET_PLAYERS, FogSettings,
    MAX_TARGET_PLAYERS, MIN_SAFE_FOG_FARZ, MIN_TARGET_PLAYERS, PROJECT_FORMAT_VERSION,
    ProjectMetadata, SavedFilesChecksum, SerializedProjectFiles, clamp_target_players,
};
pub use user_prefabs::{CameraBookmark, UserPrefabEntry};
pub use user_settings::{
    GraphicsBackend, MAX_RECENT_FILES, ToolStatus, UserSettings, default_settings_path,
    probe_tool_status, user_config_dir,
};
pub use world_63b_ops::{
    PanoramaImportOutcome, apply_panorama_atmosphere_to_session, custom_skybox_fallback_root,
};
pub use world_heightmap::{HeightmapOptions, HeightmapSummary, weathered_landscape};
pub use world_landscape::{LandscapeInsertSummary, load_custom_heightmap_from_path};

// Re-export core model, command, guardian, logic, terrain, and Source DTOs so `omni-mcp` and `omni-app`
// depend strictly on `omni-session`.
pub use omni_checks::{
    CheckCategory, CheckConfig, CheckFinding, CheckReport, DEFAULT_STRUCTURAL_GRID_HU,
    STRUCTURAL_GRID_PRESETS, Severity, SuggestedFix, TARGET_PLAYER_PRESETS, VehicleHeadroom,
    is_non_edict_class, normalize_structural_grid_hu,
};
pub use omni_commands::{
    AlignAxis, AlignMode, ApplyOutcome, ArchShapeParams, ArrayCloneMode, AtmosphereFinishConfig,
    AtmosphereFinishPlan, BiomeDressingKind, BlockSpec, BlockoutReplacePlan, BlockoutSealerMode,
    BuildBlockReason, BuildRecipeKind, BuildSiteEval, ClearanceGaugeResult,
    ClearanceVehicleProfile, Command, CommandError, DEFAULT_VIS_SEALER_INSET_HU,
    DEFAULT_WATER_MATERIAL, DispQhullIssue, DynamicLightConversionPreview,
    EMPIRES_BUILD_TRACE_MASK, EMPIRES_ENTITY_TEMPLATES, EMPIRES_TANK_DROWN_DEPTH_HU,
    EMPIRES_TANK_SAFE_FORD_DEPTH_HU, EditOverlayCmd, EmpBuildingKind, EmpBuildingSpec, EmpFaction,
    EmpiresCamoSkin, EmpiresEntityTemplate, EmpiresTemplateCategory, FaceRef, FaceSelector,
    GlbCollisionError, GlbCollisionIssue, GlbCollisionMode, GlbCollisionValidationResult,
    GlbScalePreset, HeatmapSample, History, HotReloadMprefabCmd, MAX_GLB_ASSET_ID_LEN,
    MAX_OVERLAY_FACES, MAX_STUDIOHDR_MODELNAME_LEN, MAX_TANK_ROAD_GRADE_DEG,
    MIN_TANK_TRACK_BENCH_WIDTH_HU, MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_MODEL_NAMESPACE,
    MPREFAB_PATH_KEY, MPREFAB_ROLE_KEY, MPREFAB_ROLE_PLAYERCLIP_CORE, MPREFAB_ROLE_PROP,
    MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_VIS_SEALER, MPREFAB_ROLE_ZONE, MPREFAB_SCHEMA_VERSION,
    MPREFAB_SHA256_KEY, MapZoneCategory, MapZoneKind, MapZoneSpec, MapZoneTeam, MprefabBoundsHu,
    MprefabCollisionMeta, MprefabGeometryMeta, MprefabManifest, MprefabPlacementConfig,
    MprefabPlacementOutput, MprefabScaleMeta, MprefabVisBlocker, MprefabZone, OptimizeMapCmd,
    OptimizeMapOp, PLAYERCLIP_SEALER_GRID_HU, PlaceMprefabCmd, PlaceOverlayCmd, PositionSpec,
    PropSpraySpec, ReplaceBlockoutCmd, RoadBenchReport, RoadBenchSample, RoadBenchSpec,
    RoofExploitHit, RopeChainSpec, SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL, SkyboxRingConfig,
    SkyboxRingOutput, SprayKind, StructureFootprint, StructureStitchReport, SurfaceImageKind,
    SurfaceOpKind, SymmetryMode, SymmetryReport, SymmetrySourceSide, TracktrainSpec, VALID_ANCHORS,
    VIS_SEALER_GRID_HU, VisHelperConfig, VisHelperPlan, VisgroupOpKind, WaterDepthAnalysis,
    WaterDepthClass, WaterDepthSample, WaterVolumeSpec, WeatherKind, WeatherSpec, WorldFxKind,
    WorldFxOutput, WorldFxSpec, analyze_water_ford_depths, analyze_water_ford_depths_in_map,
    bind_water_cubemaps_in_map, build_3d_skybox_ring, build_base_dressing_props,
    build_cave_shell_blocks, build_mprefab_placement, build_roof_aware_weather, build_rope_chain,
    build_structure_foundations, build_tracktrain_route, build_water_volume, camo_skin_for_biome,
    canonical_map_hash, cloud_abyss_sea_material_name, collect_structure_footprints,
    compute_blockout_bounds_and_anchor_hu, compute_commander_build_heatmap,
    compute_vehicle_slope_heatmap, convert_block_to_sealer, derive_glb_asset_id,
    downgrade_power4_blocks_to_3, emp_building_spec, ensure_face_side_ids,
    evaluate_build_site_0x4600402b, evaluate_clearance_at, find_empires_template,
    find_unrestricted_buildable_roofs, grade_road_bench_on_displacements, has_backside_nodraw_seal,
    is_cave_seal_block, is_foundation_block, is_water_material, map_mprefab_zone_type,
    normalize_mprefab_posix_path, plan_atmosphere_finish, plan_blockout_replace, plan_vis_helpers,
    preview_dynamic_light_conversion, sample_displacement_height_and_normal_at,
    seal_displacement_backsides, skybox_fade_material_name, smart_snap_and_fade_props,
    snap_to_track, spray_props_on_displacements, stitch_displacement_alphas,
    stitch_terrain_to_structures, validate_disp_qhull_safety, validate_glb_collision,
    validate_glb_model_path_budget, validate_mprefab_asset_id,
};
pub use omni_commands::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, MAX_PROPPER_ASSET_ID_LEN,
    PROP_BAKE_RECIPE_VERSION, PROP_SCALE_DEFAULT, PROP_SCALE_EPS, PROP_SCALE_MAX, PROP_SCALE_MIN,
    PROP_SCALE_STEP, PROPPER_BACKUP_SCHEMA_VERSION, PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY,
    PROPPER_MODEL_NAMESPACE, PROPPER_MODEL_ROOT_POSIX, PROPPER_SHA256_KEY, PropperCollisionMode,
    PropperSourceBackup, SCALE_CACHE_KEY_PROP, SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY,
    SCALED_MODEL_NAMESPACE, SCALED_MODEL_ROOT_POSIX, ScaleBakeOriginKind, UnbakePropToBrushesCmd,
    build_propper_backup, build_propper_static_entity, compute_scaled_prop_cache_key,
    derive_propper_asset_id, is_identity_prop_scale, parse_entity_pending_scale,
    propper_model_path, propper_qc_modelname, quantize_prop_scale, restore_propper_blocks_world,
    scale_tag_for_model, scaled_prop_model_path, scaled_prop_qc_modelname, scaled_prop_variant_id,
    sha256_hex, validate_prop_scale,
};
pub use omni_commands::{
    BspRescueCmd, BspRescueFinding, BspRescueOptions, BspRescueReport, BspRescueResult,
    BspRescueSeverity, EMPIRES_VALID_CHASSIS_NAMES, PortalPairSpec, RebaseMapCmd, RebasePlan,
    RebaseTargetMode, SkyboxSyncSpec, analyze_bsp_rescue, apply_bsp_rescue_to_map,
    apply_bsp_rescue_with_spawn_origins, apply_smart_rebase_to_map, compute_rebase_delta,
    is_valid_empires_chassis, map_full_bounds, preview_smart_rebase_readonly,
};
pub use omni_commands::{CommanderSwitchLinks, CommanderSwitchSpec, plan_commander_switch_links};
pub use omni_logic::{
    BrokenTargetFinding, EmpiresSimScenario, EntitySimState, IoAuditReport, IoEdge, IoGraph,
    IoSimResult, IoSimulator, IoTraceEvent, PopulationPreset, ResearchSimEvent, ZeroDelayCycle,
};
pub use omni_map::label_cell;
pub use omni_map::{
    ARTILLERY_WEAPONS, Aabb, ArchShapeSpec, ArtilleryAnalysis, ArtilleryRing, ArtilleryWeaponId,
    ArtilleryWeaponSpec, BRUSH_ENTITY_PRESETS, Block, BrushEntityPreset, CommanderCursorEval,
    DEFAULT_VEHICLE_ID, DisplacementGrid, EMPIRES_PLAYER_HULL_HALF_XY, EMPIRES_PLAYER_HULL_HEIGHT,
    EMPIRES_VEHICLES, EconomyReport, EditorMeta, EmpiresVehicleSpec, Entity, FOLIAGE_VRAD_FLAGS,
    Face, FgdClassSchema, GaugeClearanceStatus, HILL_CORE_PREFIX, HILL_HINT_NAME, HotspotLayout,
    HotspotRegion, HotspotRole, InstanceFixupStyle, InteractableHit, IoConnection, JustifyMode,
    LightmapBudgetEstimate, LightmapBudgetGrade, LightmapOptReport, LightmapQualityPreset,
    MANUAL_CHOKE_HINT_PREFIX, MANUAL_HILL_CORE_PREFIX, MAX_DISP_LUXELS_PER_FACE,
    MAX_SOURCE_LUXELS_PER_FACE, MIN_CSG_SOLID_THICKNESS_HU, Map, MapOptimizationAudit,
    MaterialBatchReport, PhyConvexHull, PhyModelHulls, Plane, PlaytestCameraPose, PlaytestInput,
    PlaytestMode, PlaytestState, RESIZE_RANGE, RushTargetTiming, RushTimingAnalysis, RushUnitClass,
    SCALE_GAUGES, SOURCE_LIGHTMAP_PAGE_BYTES, ScaleGaugeKind, ScaleGaugeSpec, SculptBrushKind,
    SculptStrokeSpec, SightlineAnalysis, SightlineSegment, SpatialHit, SpatialHitKind,
    SpawnStuckHit, SurfaceSample, TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME, TeamEconomySummary,
    TractionState, UvAlignMode, UvAxis, ValleyBank, VisBuildMode, VisPassConfig, VisXraySnapshot,
    VisgroupDef, VmfPreservedBlocks, VoxelLeakResult, WalkabilityAnalysis, align_face_uv,
    analyze_artillery_range, analyze_map_economy, analyze_rush_timing, analyze_sightlines,
    analyze_walkability, apply_hotspot_uv, apply_sculpt_sample, apply_sculpt_sample_ext,
    audit_map_optimization, auto_smooth_blocks, block_has_displacement, block_min_thickness_hu,
    build_zone_entity_keyvalues, check_areaportal_seal_3d, classify_block_zone_kind,
    classify_entity_zone_kind, classify_hotspot_role, compute_live_vis_xray, decompose_polygon_2d,
    default_trim_hotspot_layout, detect_poking_vis_cores, estimate_map_lightmap_budget,
    evaluate_face_uv, evaluate_measure_clearance, evaluate_vis_plane_benefit,
    extrude_face_with_locks, extrude_polygon_2d, face_luxel_dimensions, find_brush_entity_preset,
    find_stuck_spawns_3d_bvh, fixup_instance_name, format_dispinfo_vmf, generate_arch_shape,
    geometry_compile_hash, get_empires_vehicle, hull_rotation_matrix, is_baked_compile_entity,
    is_block_on_structural_grid, is_choke_hint_block, is_skybox_ring_block, is_vis_core_block,
    justify_faces, map_zone_spec, measure_map_symmetry, min_safe_lightmap_scale,
    min_safe_lightmap_scale_capped, next_empires_vehicle_id, next_numbered_name,
    nodraw_hidden_faces, optimize_lightmaps_64p, optimize_lightmaps_with_preset,
    parse_dispinfo_vmf, raycast_map, read_ground, rotate_face_uv, rotation_matrix_to_source_angles,
    run_3d_voxel_leak_radar, sample_catmull_rom_frame, sample_displacement_height_at,
    sample_map_surface, stitch_displacement_seams, swap_empires_faction_classname,
    swap_empires_faction_model, swap_empires_faction_properties, swap_targetname_faction_token,
    transform_angles_3d, transform_movedir_str, transform_phy_hull_world_edges, transform_point_xy,
    transform_subtree, transform_yaw_deg, translate_block_with_texture_lock, valley_bank_strokes,
    vehicle_rig_parts, wrap_face_uv_edge,
};
pub use omni_source::{
    AtmospherePreset, AtmosphereSpec, AutoPakReport, BlockoutGlbExportResult, BrushBumpMode,
    BrushImageInput, BspBudgetReport, BspEntityPatchSummary, BspLumpUsage,
    COMBINED_DETAIL_MATERIAL, CompileCancelToken, CompileLightingOptions, CompileProgressEvent,
    CompileTelemetryReport, CubemapBakeMode, CubemapBakePass, CubemapBakePlan, CubemapBakeReport,
    CustomCompileFlags, DETAIL_SPRITE_HARD_CAP, DETAIL_SPRITE_SAFE_BUDGET, DETAIL_VBSP_FILENAME,
    DecodedPanorama, DecodedSkybox, DetailBudgetReport, DisplayModeOption, EdictBudgetReport,
    FOLIAGE_RAD_FILENAME, FORMAT_BGRA8888, FORMAT_RGBA16161616F, FgdChoice, FgdHelper, FgdIoPort,
    FgdProperty, FgdSpawnflag, GLB_COMPILE_RECIPE_VERSION, GameLaunchOptions, GlbCompileRequest,
    GlbCompileResult, GlbInspectionReport, HIGH_LIGHTMAP_PASS_WARNING_MB, LUMP_LIGHTING,
    LUMP_LIGHTING_HDR, LaunchMode, LightingQualityPreset, LoadedMprefabBundle,
    MAX_ESSENTIAL_FIELDS, MAX_LAUNCH_RESOLUTION, MIN_LAUNCH_RESOLUTION, MapBriefingConfig,
    MapConfigPresetId, MapReleaseConfig, MdlHeaderInfo, MdlVertex, MinimapAnnotation,
    MinimapAnnotationColor, MinimapCoordMode, MinimapEditorConfig, MinimapOverview,
    MinimapRenderResult, MinimapStrokeKind, MinimapTerrainCache, MinimapTheme,
    MinimapZoneOverlayKind, MprefabLibraryEntry, NativeCompileProfile, PanoramaAtmosphere,
    PanoramaConvertOptions, PanoramaConvertResult, PanoramaVtfFormat, ParticleEntry,
    PbrBrushImportRequest, PbrBrushImportResult, PcfChildRef, PcfSystemBundle, PcfSystemDef,
    PhyParseError, PortalFile, PortalPolygon, PropIndirectMode, RawPhyHull, RawPhyModel,
    ReleaseBundleResult, ReleaseStage, ResolvedLightingOptions, SKYBOX_CUBE_SUFFIXES,
    SKYBOX_FOREST_MATERIAL, SKYBOX_TREES_DETAIL_TYPE, SoundCategory, SoundEntry, SoundscapeEntry,
    Staged63bAssetsReport, VTF_DETAIL_FLAGS, VTF_DXT1_FLAGS, VTF_DXT5_FLAGS, VTF_FLAG_NORMAL,
    VTF_FLAG_SSBUMP, VTF_OVERVIEW_FLAGS, VTF_SKYBOX_FLAGS, VbspCheckResult, VbspDiagnostic,
    VmtRenderHints, VtfSpriteSheet, VvisMode, VvisTelemetry, analyze_bsp_budget,
    apply_map_config_preset, bake_valve_ssbump_rgb8, build_combined_detail_sprites_vtf,
    build_detail_vbsp_text, build_foliage_rad_text, build_minimap_terrain_cache,
    build_pbr_brush_material, bump_map_version, bump_map_version_stage, cloud_abyss_sea_vmt_text,
    collect_foliage_rad_models, combined_detail_vmt_text, compile_glb_to_mprefab,
    compress_file_to_bz2, compute_minimap_overview_for_config,
    compute_playable_bounds_excluding_skybox, convert_panorama_to_skybox, count_tunnel_cells,
    discover_empires_game_dir, discover_mprefab_library, encode_bzip2,
    encode_vtf_72_bgr888_overview, estimate_and_clamp_detail_budget, export_blockout_glb,
    extract_mprefab_to_asset_root, extract_panorama_atmosphere, generate_cloud_abyss_sea_vtf,
    generate_skybox_fade_vtf, import_pbr_brush_material, inspect_bsp_packed_cubemaps,
    inspect_glb_file, is_foliage_model, is_point_in_3d_skybox, load_mprefab_bundle,
    load_panorama_bytes, load_panorama_file, load_prt_file, map_res_manifest_text,
    overview_vmt_text, pack_files_into_bsp_bytes, panorama_from_srgb_rgb8, parse_map_cordon_bounds,
    parse_phy_bytes, parse_phy_hulls, parse_prt_str, parse_safe_cli_args,
    patch_bsp_entity_lump_bytes, patch_bsp_entity_lump_file, plan_cubemap_bake, render_map_cfg,
    render_minimap_for_config, render_minimap_from_cache, render_minimap_rgb,
    render_minimap_with_stats, run_cubemap_bake, safe_default_skin, sanitize_kv_text,
    sanitize_map_name, sector_code_at_world, sector_grid_dims, skybox_exclusion_aabbs,
    skybox_fade_vmt_text, skybox_forest_vmt_text, valve_ssbump_basis, vgui_overview_vmt_text,
    write_atomic_release_bundle, write_foliage_rad, write_mprefab_bundle,
    write_paket_63b_world_assets,
};
pub use omni_source::{
    BotSmokeDiagnostic, BotSmokeLevel, BotSmokeReport, BotSmokeRequest, BspDecompileOptions,
    BspDecompileResult, BspDecompileStats, DedicatedServerInstall, IsolatedDeployRequest,
    IsolatedDeployResult, MAX_SPAWN_TO_NAV_DIST_HU, NAV_MAGIC, NavArea, NavMesh,
    NavPairReachability, NavPointLocation, NavVerificationReport, SUPPORTED_NAV_SUBVERSION,
    SUPPORTED_NAV_VERSION, analyze_srcds_smoke_log, decompile_bsp_to_map, decompile_bsp_to_vmf,
    default_decompiled_vmf_path, discover_dedicated_server, nav_components, nav_reachable_from,
    plan_bot_smoke_args, read_nav_bytes, read_nav_file, run_isolated_bot_smoke,
    run_isolated_bot_smoke_cancellable, stage_isolated_server_deploy, verify_nav_mesh_for_map,
};
pub use omni_source::{
    COLOR_LUT_BYTES, COLOR_LUT_DIM, ColorLutParams, ColorLutPreset, ColorLutWriteResult,
    PlayCompileResult, SecretShaderKind, SecretShaderSpec, SecretShaderWriteResult,
    WaterLodMinimapResult, WaterLodMinimapSpec, is_compiler_dir, normalize_empires_game_dir,
    write_color_lut, write_secret_shader, write_waterlod_minimap,
};
pub use omni_source::{
    PropperBakeRequest, PropperBakeResult, ScalePropBakeRequest, ScalePropBakeResult,
    bake_brushes_to_prop_static, bake_scaled_prop, default_scale_bake_cache_root,
};
pub use omni_terrain::{
    CustomHeightmapGrid, DisplacementConfig, ErosionConfig, GroundProp, GroundProps, HeightField,
    LandscapeArchetype, LandscapeBuildOutput, LandscapeConfig, PrefabPocketSpec, PropAmount,
    PropKind, PropPick, PropSpecies, RampCorridorSpec, ResolvedPocket, RoadSpline,
    SYNTH_TEX_VERSION, ScatterConfig, SeedSweepCandidate, SeedSweepReport, SynthTexturePreset,
    SynthesizedTextureSet, TerrainGenConfig, default_network, evaluate_seed_sweep, known_props,
    synth_material_name, synthesize_material_by_name, synthesize_textures, usual_props,
};
