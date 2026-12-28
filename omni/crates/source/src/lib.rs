//! Source Engine integration for Omni: VMF, native VBSP/VVIS/VRAD (`++`), Auto-Pakfile,
//! BSP budget/VVIS/Edict telemetry, Cordon slicing, MDL, VPK/VMT/VTF, FGD, Empires starter,
//! 3D skybox/atmosphere, minimap overview, and release versioning.

mod addon_files;
pub mod atmosphere;
pub mod audio_vfx;
mod audio_vfx_parse;
pub mod bsp_autopak;
mod bsp_autopak_entities;
mod bsp_autopak_scan;
mod bsp_damaged;
pub mod bsp_decompile;
mod bsp_decompile_disp;
mod bsp_decompile_emit;
mod bsp_decompile_geom;
mod bsp_decompile_grass;
mod bsp_decompile_lumps;
mod bsp_decompile_pak;
mod bsp_decompile_sight;
mod bsp_decompile_tools;
pub mod bsp_entity_patch;
pub mod bsp_pak;
pub mod bsp_telemetry;
pub mod builtin_materials;
pub mod bzip2_write;
pub mod color_lut;
pub mod compiler;
pub mod compiler_exec;
mod compiler_gameinfo;
pub mod compiler_lighting;
pub mod compiler_paths;
mod convex_cell;
pub mod cordon;
pub mod cubemap_bake;
mod dedicated_deploy;
pub mod dedicated_smoke;
mod detail_sprites;
pub mod detail_vbsp;
mod doom_level;
mod doom_wad;
mod duke_level;
pub mod dxt;
mod dxt5_resample;
pub mod dxt5_write;
pub mod empires_starter;
pub mod fgd;
mod fgd_builtin;
mod fgd_builtin_emp55;
mod fgd_builtin_extra;
mod fgd_builtin_secret_weapons;
mod fgd_lexer;
pub mod fgd_parser;
mod flat_ground;
pub mod foliage_rad;
pub mod game_launch;
mod glb_accessors;
mod glb_blockout;
pub mod glb_compile;
pub mod glb_io;
mod glb_parse;
mod glb_preview;
mod glb_vmt;
mod goldsource;
mod goldsource_level;
mod goldsource_objects;
mod goldsource_solids;
mod goldsource_textures;
mod hash_util;
pub mod heightmap_io;
mod image_decode;
mod label_font;
pub mod lin;
mod lzma_decode;
pub mod map_config;
pub mod mdl;
pub mod mdl_mesh;
mod mdl_skinning;
mod mdl_vtx;
mod minimap_annotations;
mod minimap_colors;
mod minimap_draw;
mod minimap_files;
mod minimap_font;
mod minimap_grid;
mod minimap_props;
pub mod minimap_render;
mod minimap_spans;
pub mod mprefab_bundle;
pub mod navmesh;
mod navmesh_verify;
mod old_packages;
mod old_textures;
pub mod panorama_decode;
pub mod panorama_skybox;
mod particle_pack;
pub mod pbr_brush_ssbump;
mod pcf_builtin;
pub mod pcf_def;
mod pcf_ops;
mod phy;
pub mod play;
pub mod png_decode;
pub mod prop_scale_bake;
pub mod prop_scale_extract;
mod prop_scale_smd;
pub mod propper_bake;
mod propper_vmt;
pub mod prt;
pub mod release;
mod release_skybox;
mod room_blocks;
mod room_level;
mod room_parts;
mod room_pieces;
mod room_restore;
pub mod secret_shaders;
pub mod skybox;
mod soundscape_pack;
mod starter_layout;
pub mod studiomdl;
pub mod user_paths;
pub mod vbsp;
pub mod vmf;
pub mod vmt;
mod vmt_blend;
mod vmt_decal;
mod vmt_parse;
pub mod vpk;
pub mod vtf;
pub mod vtf_frames;
pub mod vtf_hdr_write;
mod vtf_thumbnail;
pub mod vtf_write;
mod waterlod_draw;
pub mod waterlod_minimap;
mod weather_flakes;
pub mod zip_io;

pub use addon_files::{addon_folder, copy_addon, unpack_gma};
pub use atmosphere::{
    AtmospherePreset, AtmosphereSpec, apply_atmosphere_preset, build_3d_skybox_shell,
    compute_safe_farz_hu, generate_cubemap_grid,
};
pub use audio_vfx::{
    AudioVfxLibrary, ParticleEntry, SoundCategory, SoundEntry, SoundscapeEntry,
    classify_sound_category, parse_pcf_system_names, parse_soundscape_str,
};
pub use bsp_autopak::{AutoPakReport, AutoPakRequest, auto_pack_bsp, extract_vmt_asset_refs};
pub use bsp_decompile::{
    BspDecompileOptions, BspDecompileResult, BspDecompileStats, BspMaterialLook,
    decompile_bsp_to_map, decompile_bsp_to_vmf, default_decompiled_vmf_path,
};
pub use bsp_decompile_grass::{BspDetailPiece, BspDetailShape, BspDetails, read_bsp_details};
pub use bsp_entity_patch::{
    BspEntityPatchSummary, parse_bsp_entity_lump, patch_bsp_entity_lump_bytes,
    patch_bsp_entity_lump_file,
};
pub use bsp_pak::{
    BSP_LUMP_COUNT, BSP_MAGIC, BspBudgetReport, BspLumpDirEntry, BspLumpUsage, LUMP_ENTITIES,
    LUMP_LIGHTING, LUMP_LIGHTING_HDR, LUMP_PAKFILE, analyze_bsp_budget, list_bsp_pakfile_names,
    pack_files_into_bsp_bytes, parse_bsp_header, read_bsp_pakfile_entries,
};
pub use bsp_telemetry::{
    CompileTelemetryReport, EMPIRES_MIN_FREE_EDICTS_RECOMMENDED, EdictBudgetReport,
    HIGH_LIGHTMAP_PASS_WARNING_MB, HIGH_PVS_VISIBLE_WARNING_PCT, NON_EDICT_ENTITY_CLASSES,
    SOURCE_MAX_EDICTS, VvisMode, VvisTelemetry, analyze_bsp_edict_budget_bytes,
    analyze_entity_list_edict_budget, build_compile_telemetry, parse_bsp_entities_from_bytes,
    parse_entity_lump_text, parse_vvis_telemetry,
};
pub use bzip2_write::{compress_file_to_bz2, encode_bzip2, encode_bzip2_level};
pub use color_lut::{
    COLOR_LUT_BYTES, COLOR_LUT_DIM, ColorLutParams, ColorLutPreset, ColorLutWriteResult,
    generate_color_lut_bytes, write_color_lut,
};
pub use compiler::{
    CompileCancelToken, CompileLightingOptions, CompileProgressEvent, CompileStep, CompilerRuntime,
    CompilerToolchain, CustomCompileFlags, LightingQualityPreset, NativeCompileOptions,
    NativeCompileOutcome, NativeCompileProfile, PropIndirectMode, ResolvedLightingOptions,
    build_compile_steps, build_compile_steps_with_flags, build_compile_steps_with_lighting,
    build_compile_steps_with_lights, discover_compiler_toolchain,
    discover_compiler_toolchain_with_override, generate_posix_gameinfo, is_windows_binary,
    parse_safe_cli_args, prepare_posix_gameinfo_dir, run_native_compile,
    run_native_compile_streaming, to_wine_windows_path,
};
pub use cordon::{CordonSliceOutcome, parse_map_cordon_bounds, slice_map_to_cordon};
pub use cubemap_bake::{
    CubemapBakeMode, CubemapBakePass, CubemapBakePlan, CubemapBakeReport,
    inspect_bsp_packed_cubemaps, plan_cubemap_bake, run_cubemap_bake,
};
pub use dedicated_smoke::{
    BotSmokeDiagnostic, BotSmokeLevel, BotSmokeReport, BotSmokeRequest, DedicatedServerInstall,
    IsolatedDeployRequest, IsolatedDeployResult, analyze_srcds_smoke_log,
    discover_dedicated_server, plan_bot_smoke_args, run_isolated_bot_smoke,
    run_isolated_bot_smoke_cancellable, stage_isolated_server_deploy,
};
pub use detail_vbsp::{
    COMBINED_DETAIL_MATERIAL, DETAIL_SPRITE_HARD_CAP, DETAIL_SPRITE_SAFE_BUDGET,
    DETAIL_VBSP_FILENAME, DetailBudgetReport, SKYBOX_FOREST_MATERIAL, SKYBOX_TREES_DETAIL_TYPE,
    Staged63bAssetsReport, build_combined_detail_sprites_vtf, build_detail_vbsp_text,
    cloud_abyss_sea_vmt_text, combined_detail_vmt_text, estimate_and_clamp_detail_budget,
    generate_cloud_abyss_sea_vtf, generate_skybox_fade_vtf, skybox_fade_vmt_text,
    skybox_forest_vmt_text, write_paket_63b_world_assets,
};
pub use dxt::{FORMAT_A8, FORMAT_I8, FORMAT_IA88};
pub use dxt5_write::{
    VTF_DXT1_FLAGS, VTF_DXT5_FLAGS, VTF_FLAG_NORMAL, VTF_FLAG_SSBUMP, apply_metallic_lift_rgba8,
    encode_dxt1_rgb, encode_dxt5_rgba, encode_vtf_72_dxt1_mipmapped,
    encode_vtf_72_dxt1_mipmapped_with_flags, encode_vtf_72_dxt5_mipmapped, nearest_pot_capped,
    prepare_normal_rgba8, resize_rgba8,
};
pub use empires_starter::{
    BannedModelsConfig, MIN_SAFE_FOG_FARZ, StarterConfig, StarterShell, create_empires_starter_map,
    create_starter_map_with_shell, load_starter_config,
};
pub use fgd::{FgdCatalog, FgdClass, MAX_ESSENTIAL_FIELDS, is_shared_base_field};
pub use fgd_parser::{FgdChoice, FgdClassKind, FgdHelper, FgdIoPort, FgdProperty, FgdSpawnflag};
pub use flat_ground::{FLAT_GROUND_FOLDER, FlatGround, ProjectedGround};
pub use foliage_rad::{
    FOLIAGE_RAD_FILENAME, build_foliage_rad_text, collect_foliage_rad_models, write_foliage_rad,
};
pub use glb_compile::{
    GLB_COMPILE_RECIPE_VERSION, GlbCompileRequest, GlbCompileResult, GlbInspectionReport,
    compile_glb_to_mprefab, inspect_glb_file, parse_phy_hulls,
};
pub use glb_io::{
    BLOCKOUT_METADATA_SCHEMA, BlockoutGlbExportResult, GlbVisualSubmesh, ParsedGlbScene,
    export_blockout_glb, load_glb_scene, load_glb_scene_bytes,
};
pub use glb_parse::{GlbMaterialData, parse_glb_container};
pub use heightmap_io::{LoadedHeightmap, decode_heightmap_bytes, load_heightmap_file};
pub use lin::{LeakExplanation, explain_leak, parse_lin, read_lin_for_vmf};
pub use map_config::{
    MapBriefingConfig, MapConfigPresetId, MapReleaseConfig, MinimapAnnotation,
    MinimapAnnotationColor, MinimapCoordMode, MinimapEditorConfig, MinimapStrokeKind, MinimapTheme,
    MinimapZoneOverlayKind, apply_map_config_preset, render_map_cfg, sanitize_kv_text,
};
pub use mdl::{
    MDL_MAGIC, MdlHeaderInfo, ModelLibrary, STUDIOHDR_FLAGS_STATIC_PROP, is_foliage_model,
    parse_mdl_header, safe_default_skin,
};
pub use mdl_mesh::{MdlMesh, MdlSubmesh, MdlVertex, load_mdl_mesh_from_library, parse_mdl_mesh};
pub use minimap_files::{
    MinimapFiles, PreparedMinimap, overview_vmt_text, prepare_minimap_files, vgui_overview_vmt_text,
};
pub use minimap_render::{
    MinimapRenderResult, MinimapTerrainCache, VTF_OVERVIEW_FLAGS, build_minimap_terrain_cache,
    count_tunnel_cells, encode_vtf_72_bgr888_overview, render_minimap_for_config,
    render_minimap_from_cache, render_minimap_rgb, render_minimap_with_stats,
};
pub use mprefab_bundle::{
    LoadedMprefabBundle, MprefabLibraryEntry, discover_mprefab_library,
    extract_mprefab_to_asset_root, load_mprefab_bundle, write_mprefab_bundle,
};
pub use navmesh::{
    MAX_SPAWN_TO_NAV_DIST_HU, NAV_MAGIC, NavArea, NavMesh, NavPairReachability, NavPointLocation,
    NavVerificationReport, SUPPORTED_NAV_SUBVERSION, SUPPORTED_NAV_VERSION, nav_components,
    nav_reachable_from, read_nav_bytes, read_nav_file, verify_nav_mesh_for_map,
};
pub use old_packages::{is_old_package, maps_in_package, unpack_old_map};
pub use panorama_decode::{
    DecodedPanorama, load_panorama_bytes, load_panorama_file, panorama_from_srgb_rgb8,
};
pub use panorama_skybox::{
    PanoramaAtmosphere, PanoramaConvertOptions, PanoramaConvertResult, PanoramaVtfFormat,
    convert_panorama_to_skybox, extract_panorama_atmosphere,
};
pub use pbr_brush_ssbump::{
    BrushBumpMode, BrushImageInput, PbrBrushImportRequest, PbrBrushImportResult,
    bake_valve_ssbump_rgb8, build_pbr_brush_material, import_pbr_brush_material,
    valve_ssbump_basis,
};
pub use pcf_def::{
    PcfChildRef, PcfSystemBundle, PcfSystemDef, builtin_particle_bundle, parse_pcf_systems,
};
pub use phy::{PhyParseError, RawPhyHull, RawPhyModel, parse_phy_bytes};
pub use play::{
    DisplayModeOption, EMPIRES_STEAM_APP_ID, GameLaunchOptions, LaunchMode, LaunchPlan,
    MAX_LAUNCH_RESOLUTION, MIN_LAUNCH_RESOLUTION, PlayCompileOptions, PlayCompileResult,
    build_launch_command, build_launch_plan, build_launch_plan_with_options, compile_for_play,
    compile_for_play_streaming, discover_empires_game_dir, is_empires_game_dir, is_valid_bsp_file,
    launch_empires, launch_empires_with_options,
};
pub use png_decode::{DecodedPngGray, decode_png_gray};
pub use prop_scale_bake::{
    ScalePropBakeRequest, ScalePropBakeResult, bake_scaled_prop, default_scale_bake_cache_root,
};
pub use prop_scale_extract::{
    ExtractedModelExtras, ExtractedScaleSource, MDL_FLAG_FORCE_OPAQUE,
    MDL_FLAG_TRANSLUCENT_TWOPASS, ScaledPropGeometry, ScaledVisualSubmesh,
    extract_model_for_scale_bake, parse_mdl_header_extras, scale_and_prepare_prop_geometry,
    write_scaled_collision_smd, write_scaled_qc, write_scaled_visual_smd,
};
pub use propper_bake::{PropperBakeRequest, PropperBakeResult, bake_brushes_to_prop_static};
pub use propper_vmt::{
    BrushVmtProps, PropperMaterialEntry, PropperVisualBuild, build_propper_vertex_lit_vmt,
    is_nonsolid_tool_brush, is_propper_tool_material, parse_brush_vmt_for_propper,
};
pub use prt::{PortalFile, PortalPolygon, load_prt_file, parse_prt_str};
pub use release::{
    MinimapOverview, OVERVIEW_SIZE_PX, ReleaseBundleResult, ReleaseStage, bump_map_version,
    bump_map_version_stage, compute_minimap_overview, compute_minimap_overview_for_config,
    compute_playable_bounds_excluding_skybox, is_point_in_3d_skybox, map_res_manifest_text,
    sanitize_map_name, sector_code_at_world, sector_grid_dims, skybox_exclusion_aabbs,
    write_atomic_release_bundle,
};
pub use secret_shaders::{
    SecretShaderKind, SecretShaderSpec, SecretShaderWriteResult, write_secret_shader,
};
pub use skybox::{DecodedSkybox, SKYBOX_CUBE_SUFFIXES};
pub use soundscape_pack::builtin_soundscapes;
pub use starter_layout::{
    BASE_PAD_RADIUS_HU, NODE_PAD_RADIUS_HU, StarterLayout, StarterNode, StarterTeam,
};
pub use studiomdl::{
    StudioMdlRunOutput, StudioMdlToolchain, discover_studiomdl, run_studiomdl,
    run_studiomdl_with_flags,
};
pub use user_paths::{
    is_compiler_dir, normalize_empires_game_dir, set_user_compiler_dir, set_user_game_dir,
    user_compiler_dir,
};
pub use vbsp::{
    VbspCheckOptions, VbspCheckResult, VbspDiagnostic, VbspError, check_vmf_seal,
    discover_python_bin, discover_repo_root,
};
pub use vmf::{
    EntityFingerprint, ParseErrorDiag, RebaseMatch, VmfError, export_vmf, import_vmf,
    map_geometry_bounds, normalize_map_bounds, propose_entity_rematches, read_vmf,
    rebase_map_origin, write_vmf,
};
pub use vmt::{
    DecodedBlendMaterial, DecodedTexture, MaterialLibrary, VmtRenderHints, parse_vmt_basetexture,
    parse_vmt_include, parse_vmt_render_hints,
};
pub use vmt_decal::{DecodedDecal, is_decal_material_name};
pub use vpk::{AssetError, VPK_SIGNATURE, VpkDirectory};
pub use vtf::{
    VtfHeader, VtfImage, VtfSpriteSheet, decode_vtf_rgba8, parse_vtf_header, parse_vtf_sprite_sheet,
};
pub use vtf_frames::{
    VTF_FLAG_ANISOTROPIC, VTF_FLAG_CLAMP_S, VTF_FLAG_CLAMP_T, VTF_FLAG_EIGHTBITALPHA,
    VTF_FLAG_NOLOD, VTF_FLAG_NOMIP, VTF_FLAG_TRILINEAR, decode_vtf_frame_rgba8,
    encode_vtf_72_rgba8_frames,
};
pub use vtf_hdr_write::{
    FORMAT_BGRA8888, FORMAT_RGBA16161616F, VTF_DETAIL_FLAGS, VTF_SKYBOX_FLAGS,
    encode_vtf_72_bgr888_skybox, encode_vtf_72_bgra8888_mipmapped, encode_vtf_72_rgba16f,
    f16_to_f32, f32_to_f16,
};
pub use vtf_write::{encode_vtf_72_rgba8, write_synthesized_material_files};
pub use waterlod_minimap::{
    WaterLodMinimapResult, WaterLodMinimapSpec, blank_overlay_rgba8, composite_rgba8_over_rgb8,
    draw_overlay_arrow, draw_overlay_bar, draw_overlay_circle, draw_overlay_ring,
    draw_overlay_sector, waterlod_overview_vmt_text, write_waterlod_minimap,
};
pub use zip_io::{read_zip_archive, write_zip_archive};
