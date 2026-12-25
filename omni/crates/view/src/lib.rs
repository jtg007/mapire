//! 3D viewport rendering, canonical mesh building, picking, and offscreen PNG capture for Omni.
//!
//! `omni-view` depends only on `omni-map` within the workspace and converts canonical `f64`
//! geometry from `Block::reconstruct()` into `f32` GPU buffers for `wgpu` 30.

mod bvh;
mod camera;
mod contact_sheet_81;
mod decals;
mod disp_blend;
mod disp_blend_gpu;
mod disp_chunk_data;
mod disp_chunks;
mod displacement;
mod displacement_seams;
mod entity_bounds;
mod error;
mod fgd_helpers;
mod gizmo;
mod gizmo_cage;
mod gizmo_pick;
mod gizmo_pick_cage;
mod gizmo_pick_screen;
mod gizmo_scene;
mod gizmo_subobj;
mod gpu_buffers;
mod instancing;
mod instancing_store;
mod luxel_overlay;
mod measure_preview;
mod mesh;
mod mesh_block;
mod model_mesh;
mod offscreen;
mod overlay_chalk_81;
mod overlay_compile;
mod overlay_ghost_81;
mod overlay_playtest;
mod overlay_shapes;
mod overlay_tactical;
mod overlay_tactics_62;
mod overlays;
mod particle_gpu;
mod particle_preview;
mod particle_sprites;
mod particles;
mod pick;
mod pick_build;
mod pipelines;
mod png_encode;
mod prop_preview;
mod realtime_lighting;
mod renderer;
mod renderer_draw;
mod renderer_dynamic;
mod renderer_frame;
mod shadow_map;
mod skybox;
mod skybox_3d_preview;
mod textures;
mod vertex;
mod viewport;
mod viewport_target;

pub use bvh::{BvhHit, BvhTriInput, TriBvh};
pub use camera::{Camera, Ray};
pub use contact_sheet_81::ContactSheetOptions;
pub use decals::{
    DECAL_MAT_KIND, DECAL_TEXTURE_PREFIX, DecalMesh, build_decal_mesh, decal_texture_key,
    image_is_lost,
};
pub use disp_blend::BlendMaterialUpload;
pub use displacement::{
    ParsedDispGrid, block_has_displacement, displacement_world_bounds,
    triangulate_displacement_grid,
};
pub use entity_bounds::{
    empires_ground_offset, entity_color, entity_half_extents, entity_local_bounds,
};
pub use error::ViewError;
pub use fgd_helpers::{
    FgdHelperEdge, FgdSphereHandle, append_cubemap_sidelist_edges, append_light_spot_cone_edges,
    append_origin_axis_edges, append_sphere_helper_edges,
};
pub use gizmo_cage::{GizmoMode, face_resize_handle_pos, screen_space_gizmo_radius};
pub use gizmo_pick::{
    GizmoHandle, face_pull_gizmo_radius, move_gizmo_radius, pick_face_pull_gizmo, pick_marquee_ids,
    pick_marquee_ids_with_options, pick_move_gizmo, project_ray_to_axis, project_world_to_norm,
};
pub use gizmo_pick_cage::{
    pick_block_edge_handle, pick_block_face_handle, pick_block_vertex_handle, pick_rotate_gizmo,
    ray_ring_angle_deg, wrapped_angle_delta_deg,
};
pub use gizmo_pick_screen::{
    FACE_COLLINEAR_COS, FaceHandleFilter, pick_block_edge_handle_in_view,
    pick_block_face_handle_in_view, pick_block_vertex_handle_in_view, pick_face_pull_gizmo_in_view,
    pick_move_gizmo_in_view, pick_rotate_gizmo_in_view,
};
pub use gizmo_subobj::{
    EdgeColumn, VertexColumn, edge_columns_in_view, find_selected_editable_block,
    pick_block_edge_column_in_view, pick_block_vertex_column_in_view, pick_sub_axis_gizmo_in_view,
    vertex_columns_in_view,
};
pub use instancing::{
    INSTANCE_FLAG_ALPHA_TEST, INSTANCE_FLAG_SELECTED, INSTANCE_FLAG_TRANSLUCENT,
    INSTANCE_FLAG_UNLIT, InstanceRaw, InstancedModelVertex, ModelInstancePlacement,
    OpaqueInstanceBatch, TranslucentDrawItem, TranslucentDrawKind, sort_translucent_back_to_front,
};
pub use luxel_overlay::{
    LuxelFaceOverlay, LuxelHeatLevel, classify_luxel_heat, compute_block_luxel_overlays,
    compute_scene_luxel_overlays,
};
pub use measure_preview::{
    MeasureReadout, compute_measure_readout, polygon_preview_edges, ray_to_work_plane,
    scale_gauge_wireframe_edges, snap_world_point,
};
pub use mesh::{
    MaterialBatch, SceneMesh, SceneMeshBuilder, SelectionState, TranslucentBrushBatch,
    compute_hammer_uv, compute_selection_bounds, compute_selection_bounds_with_model_bounds,
    compute_selection_bounds_with_models,
};
pub use model_mesh::{
    DEFAULT_STUDIO_SUN_DIR, ViewModelAsset, ViewModelSubmesh, ViewModelVertex,
    entity_model_lookup_key, entity_skin, extract_map_sun_dir, is_ingame_invisible_tool_block,
    is_invisible_shell_block, is_non_solid_tool_material, is_skybox_material, parse_source_angles,
    rotated_bounds_aabb, source_angle_matrix,
};
pub use offscreen::{BenchmarkStats, OffscreenRenderer, RenderOptions};
pub use omni_map::{OverlayFrame, is_overlay_or_decal, overlay_material};
pub use overlay_chalk_81::{ChalkOverlay, ChalkOverlayKind};
pub use overlay_ghost_81::GhostPreviewOverlay;
pub use overlay_playtest::{CommanderCursorOverlay, PlaytestModelPlacement, PlaytestOverlay};
pub use overlays::{
    ArtilleryRingOverlay, ClipPlanePreview, CollisionGhostHull, EmpTacticalOverlay,
    HeatmapCellOverlay, OverlayState, SculptBrushPreview, SightlineOverlay, SymmetryAxisOverlay,
    WaterDepthMarker, ZonePreviewOverlay,
};
pub use particle_preview::render_particle_preview_software;
pub use particle_sprites::synthesize_particle_sprite_rgba;
pub use particles::{
    MAX_BILLBOARDS_PER_EFFECT, ParticleBillboard, ViewParticleEffect, ViewParticleLayerDef,
    evaluate_particle_effect,
};
pub use pick::{DetailedPickHit, PickHit, ScenePicker, sample_ground_below};
pub use png_encode::encode_rgba_png;
pub use prop_preview::render_model_preview_software;
pub use realtime_lighting::{
    ExtractedLighting, GpuLight, LightingUniform, MAX_GPU_LIGHTS, RealtimeOpticsConfig,
    SHADOW_MAP_SIZE, extract_map_lighting,
};
pub use renderer::{DEFAULT_CLEAR_COLOR, DEPTH_FORMAT, ViewRenderer};
pub use skybox::SkyboxUpload;
pub use textures::{
    DEFAULT_TEXTURE_SIZE, TextureCache, TextureUpload, UNLIT_MATERIAL_KEY, canonical_material_key,
    generate_fallback_rgba,
};
pub use vertex::{CameraUniform, DisplayMode, LineVertex, SolidVertex};
pub use viewport::{
    QuadCameras, ViewKind, ViewportLayout, ViewportRect, snap_scalar, snap_to_grid,
};
pub use viewport_target::ViewportTarget;
