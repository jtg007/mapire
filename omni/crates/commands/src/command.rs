use std::collections::BTreeMap;

use omni_map::{
    AtmosphereFinishConfig, Block, Entity, InstanceFixupStyle, IoConnection, JustifyMode,
    MapZoneKind, MapZoneTeam, PropSpraySpec, RoadBenchSpec, SculptStrokeSpec, SkyboxRingConfig,
    SymmetryMode, SymmetrySourceSide, UvAlignMode, VisHelperConfig, WaterVolumeSpec,
};
use serde::{Deserialize, Serialize};

pub use crate::command_types::{
    AlignAxis, AlignMode, ArchShapeParams, ArrayCloneMode, BlockSpec, BuildRecipeKind,
    DEFAULT_FLOOR_MATERIAL, DEFAULT_WALL_MATERIAL, FaceRef, FaceSelector, PositionSpec,
    SurfaceOpKind, VisgroupOpKind, WorldFxSpec,
};
use crate::command_types::{
    default_cave_seal_margin, default_cave_size, default_cave_wall_thickness,
    default_collar_width_hu, default_disp_power, default_hurt_damage, default_map_zone_team,
    default_one, default_roof_restrict_height, default_seed_42, default_symmetry_source_side,
    default_true, default_wall_thickness, is_false, unchanged_size,
};
pub use crate::command_types_71a::{HotReloadMprefabCmd, PlaceMprefabCmd, ReplaceBlockoutCmd};
pub use crate::command_types_71b::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, UnbakePropToBrushesCmd,
};
pub use crate::command_types_73::{BspRescueCmd, RebaseMapCmd};
pub use crate::command_types_overlay::{EditOverlayCmd, PlaceOverlayCmd, SurfaceImageKind};

/// Single authoritative map command shared by scripts, UI, MCP, and undo/redo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    Room {
        #[serde(default)]
        name: Option<String>,
        origin: PositionSpec,
        size: [f64; 3],
        #[serde(default = "default_wall_thickness")]
        wall_thickness: f64,
        #[serde(default)]
        wall_material: Option<String>,
        #[serde(default)]
        floor_material: Option<String>,
        #[serde(default)]
        ceiling_material: Option<String>,
    },
    Block {
        #[serde(default)]
        name: Option<String>,
        #[serde(flatten)]
        shape: BlockSpec,
    },
    Object {
        #[serde(default)]
        name: Option<String>,
        classname: String,
        #[serde(default)]
        origin: Option<PositionSpec>,
        #[serde(default)]
        properties: BTreeMap<String, String>,
        #[serde(default)]
        blocks: Vec<BlockSpec>,
        #[serde(default)]
        block_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        connections: Vec<IoConnection>,
    },
    Set {
        target: String,
        #[serde(default)]
        properties: BTreeMap<String, String>,
        #[serde(default)]
        remove: Vec<String>,
    },
    Texture {
        target: String,
        material: String,
        #[serde(default)]
        face: Option<FaceSelector>,
        #[serde(default)]
        u_offset: Option<f64>,
        #[serde(default)]
        v_offset: Option<f64>,
        #[serde(default)]
        u_scale: Option<f64>,
        #[serde(default)]
        v_scale: Option<f64>,
        #[serde(default)]
        rotation: Option<f64>,
    },
    Move {
        target: String,
        #[serde(default)]
        delta: Option<[f64; 3]>,
        #[serde(default)]
        to: Option<PositionSpec>,
        #[serde(default, skip_serializing_if = "is_false")]
        texture_lock: bool,
    },
    Rename {
        target: String,
        new_name: String,
    },
    Delete {
        target: String,
    },
    Rotate {
        target: String,
        #[serde(default)]
        pivot: Option<PositionSpec>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
        angle_deg: f64,
    },
    Duplicate {
        target: String,
        #[serde(default)]
        offset: [f64; 3],
        #[serde(default)]
        new_name: Option<String>,
    },
    ExtrudeFace {
        target: String,
        face: FaceSelector,
        delta: f64,
        #[serde(default, skip_serializing_if = "is_false")]
        texture_lock: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        scale_lock: bool,
    },
    ClipBlock {
        target: String,
        plane_points: [[f64; 3]; 3],
        #[serde(default)]
        flip: Option<bool>,
        #[serde(default)]
        cap_material: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        keep_both: bool,
    },
    FitTexture {
        target: String,
        #[serde(default)]
        face: Option<FaceSelector>,
        #[serde(default)]
        tex_size: Option<[u32; 2]>,
    },
    /// Moves one or more reconstructed brush vertices `(from, to)` and rebuilds the convex hull.
    DeformBlock {
        target: String,
        moves: Vec<([f64; 3], [f64; 3])>,
    },
    /// Mirrors target block(s)/entity(s) across the plane through `pivot` with normal `axis`.
    Flip {
        target: String,
        axis: [f64; 3],
        #[serde(default)]
        pivot: Option<PositionSpec>,
    },
    /// Moves blocks or existing brush entities into a new or existing brush entity.
    TieToEntity {
        targets: Vec<String>,
        classname: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        properties: BTreeMap<String, String>,
        #[serde(default)]
        target_entity: Option<String>,
    },
    /// Moves brush-entity blocks back to worldspawn geometry losslessly.
    MoveToWorld {
        targets: Vec<String>,
    },
    /// Replaces a convex block with watertight `>= 1 HU` walls (inward if positive, outward if negative).
    Hollow {
        target: String,
        wall_thickness: f64,
    },
    /// Punches a convex cutter opening through one or more blocks using Safe-CSG.
    StampOpening {
        targets: Vec<String>,
        #[serde(default)]
        cutter_id: Option<String>,
        #[serde(default)]
        cutter_box: Option<[[f64; 3]; 2]>,
        #[serde(default)]
        delete_cutter: bool,
        #[serde(default)]
        cap_material: Option<String>,
    },
    /// Merges 2+ convex blocks into one convex solid only when their union is strictly convex.
    ConvexMerge {
        targets: Vec<String>,
        #[serde(default)]
        new_name: Option<String>,
    },
    /// Snaps block vertices to a grid and/or welds vertices together.
    SnapVertices {
        target: String,
        #[serde(default)]
        grid_hu: Option<f64>,
        #[serde(default)]
        weld_tolerance: Option<f64>,
        #[serde(default)]
        weld_to: Option<PositionSpec>,
        #[serde(default)]
        vertices: Vec<[f64; 3]>,
    },
    /// Aligns targets along an axis to the min, center, or max of the selection or reference.
    Align {
        targets: Vec<String>,
        axis: AlignAxis,
        mode: AlignMode,
        #[serde(default)]
        reference: Option<String>,
    },
    /// Distributes 3+ targets evenly along an axis keeping endpoints fixed.
    Distribute {
        targets: Vec<String>,
        axis: AlignAxis,
        #[serde(default)]
        equal_gaps: bool,
    },
    /// Sets `"origin"` on every targeted brush entity to its combined block AABB center.
    CenterOrigins {
        targets: Vec<String>,
    },
    /// Generates a parametric convex architecture shape (`Arch`, `Tunnel`, `Cylinder`, `Wedge`, `Stairs`).
    ArchShape {
        #[serde(default)]
        name: Option<String>,
        origin: PositionSpec,
        #[serde(flatten)]
        shape: ArchShapeParams,
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default)]
        material: Option<String>,
        #[serde(default)]
        tie_to_detail: bool,
    },
    /// Decomposes a simple 2D polygon into minimal convex prisms extruded across `[z_min, z_max]`.
    PolygonBlock {
        #[serde(default)]
        name: Option<String>,
        points_xy: Vec<[f64; 2]>,
        z_min: f64,
        z_max: f64,
        #[serde(default)]
        material: Option<String>,
        #[serde(default)]
        tie_classname: Option<String>,
    },
    /// Builds a curated symmetric multi-brush Empires architecture or defense recipe.
    BuildRecipe {
        #[serde(default)]
        name: Option<String>,
        recipe: BuildRecipeKind,
        origin: PositionSpec,
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default)]
        width_hu: Option<f64>,
        #[serde(default)]
        length_hu: Option<f64>,
        #[serde(default)]
        height_hu: Option<f64>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Applies Face-Edit-Sheet (`Shift+A`) material, UV transform, alignment, justification,
    /// hotspot, lightmap scale, and smoothing group edits to one or more face selections.
    FaceEdit {
        targets: Vec<FaceRef>,
        #[serde(default)]
        material: Option<String>,
        #[serde(default)]
        u_scale: Option<f64>,
        #[serde(default)]
        v_scale: Option<f64>,
        #[serde(default)]
        u_offset: Option<f64>,
        #[serde(default)]
        v_offset: Option<f64>,
        #[serde(default)]
        rotation: Option<f64>,
        #[serde(default)]
        align: Option<UvAlignMode>,
        #[serde(default)]
        justify: Option<JustifyMode>,
        #[serde(default)]
        treat_as_one: bool,
        #[serde(default)]
        lightmap_scale: Option<u32>,
        #[serde(default)]
        smoothing_groups: Option<u32>,
        #[serde(default)]
        hotspot: bool,
        #[serde(default)]
        tex_size: Option<[u32; 2]>,
    },
    /// Wraps material and UV coordinates seamlessly from `source` onto every face in `target`.
    WrapFaceUv {
        source: FaceRef,
        target: FaceRef,
        #[serde(default)]
        planar: bool,
    },
    /// Runs a map- or selection-wide surface op (`AutoSmooth`, `OptimizeLightmaps64p`, etc.).
    SurfaceOp {
        #[serde(flatten)]
        op: SurfaceOpKind,
    },
    /// Sets and/or removes properties across `"world"` and/or multiple entities in one undo step.
    BatchSet {
        targets: Vec<String>,
        #[serde(default)]
        properties: BTreeMap<String, String>,
        #[serde(default)]
        remove: Vec<String>,
    },
    /// Converts `light_dynamic` entities to static `light_spot` + optional `env_sprite` glow
    /// and rewrites targeting I/O connections across the map in one undo step.
    ConvertDynamicLights {
        /// Specific `light_dynamic` IDs/names, or empty to convert all `light_dynamic` entities in the map.
        #[serde(default)]
        targets: Vec<String>,
        /// Spawn a companion `env_sprite` world-space glow for each converted `light_dynamic` (default true).
        #[serde(default = "default_true")]
        with_glow_sprite: bool,
    },
    /// Replaces an entity's Source I/O connection list atomically in one undo step.
    SetConnections {
        target: String,
        connections: Vec<IoConnection>,
    },
    /// Creates, renames, deletes, assigns, or removes Hammer visgroups in one undo step.
    VisgroupOp {
        #[serde(flatten)]
        op: VisgroupOpKind,
    },
    /// Updates the canonical Hammer `cordon` box and active flag in one undo step.
    SetCordon {
        active: bool,
        #[serde(default)]
        min: Option<[f64; 3]>,
        #[serde(default)]
        max: Option<[f64; 3]>,
    },
    /// Duplicates target blocks/entities along a linear, radial, grid, or spline array
    /// with automatic `targetname` and internal I/O renumbering in one atomic undo step.
    PasteSpecial {
        targets: Vec<String>,
        #[serde(flatten)]
        mode: ArrayCloneMode,
        #[serde(default = "default_true")]
        auto_number_names: bool,
    },
    /// Transforms and stamps an external block/entity subtree with optional fixup or auto-numbering
    /// in one atomic undo step.
    StampSubtree {
        blocks: Vec<Block>,
        entities: Vec<Entity>,
        origin: [f64; 3],
        #[serde(default)]
        angles_deg: [f64; 3],
        #[serde(default = "default_true")]
        auto_number_names: bool,
        #[serde(default)]
        fixup_prefix: Option<String>,
        #[serde(default)]
        fixup_style: Option<InstanceFixupStyle>,
    },
    /// Converts target worldspawn block face(s) into flat typed displacements (`Power 2` or `3`).
    CreateDisplacement {
        targets: Vec<String>,
        #[serde(default)]
        face_indices: Vec<usize>,
        #[serde(default = "default_disp_power")]
        power: u8,
    },
    /// Applies a deterministic sculpting stroke across displacements with optional seam stitching
    /// and ground entity/prop auto-regrounding in one atomic undo step.
    SculptDisplacement {
        stroke: SculptStrokeSpec,
        #[serde(default = "default_true")]
        auto_stitch: bool,
        #[serde(default = "default_true")]
        reground_entities: bool,
    },
    /// Subdivides displacements (optionally upgrading `Power 2` to `3`) with cross-tile smoothing,
    /// optional seam stitching, and ground entity/prop auto-regrounding.
    SubdivideDisplacement {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_true")]
        upgrade_power_2_to_3: bool,
        #[serde(default = "default_true")]
        auto_stitch: bool,
        #[serde(default = "default_true")]
        reground_entities: bool,
    },
    /// Stitches coincident displacement border seams and T-junctions across target tiles.
    StitchDisplacements {
        #[serde(default)]
        targets: Vec<String>,
    },
    /// Builds a sculptable 3D cave chamber of inward-facing Power-3 displacements backed by
    /// `TOOLS/TOOLSNODRAW` sealing shell brushes in one atomic undo step.
    CreateCaveShell {
        #[serde(default)]
        name: Option<String>,
        origin: PositionSpec,
        #[serde(default = "default_cave_size")]
        size: [f64; 3],
        #[serde(default = "default_cave_wall_thickness")]
        wall_thickness: f64,
        #[serde(default)]
        material: Option<String>,
        #[serde(default = "default_true")]
        open_south: bool,
    },
    /// Replaces backside `TOOLS/TOOLSNODRAW` sealing brushes behind targeted worldspawn
    /// displacements (or all worldspawn displacements when `targets` is empty).
    SealDisplacementBacksides {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_cave_wall_thickness")]
        thickness_hu: f64,
        #[serde(default = "default_cave_seal_margin")]
        margin_hu: f64,
    },
    /// Downgrades targeted Power-4+ worldspawn displacements (or all Power-4+ blocks when
    /// `targets` is empty) to Power-3 and stitches affected seams.
    DowngradeDisplacementPower {
        #[serde(default)]
        targets: Vec<String>,
    },
    /// Snugs terrain displacement heights & collar alpha around embedded structures/bunkers
    /// and optionally generates 16-HU-snapped Auto-Foundation plinths under floating corners.
    StitchTerrainToStructures {
        #[serde(default)]
        structure_ids: Vec<String>,
        #[serde(default = "default_collar_width_hu")]
        collar_width_hu: f64,
        #[serde(default = "default_true")]
        add_foundations: bool,
        #[serde(default = "default_true")]
        blend_collar_alpha: bool,
        #[serde(default)]
        foundation_material: Option<String>,
    },
    /// Grades a cross-slope-free `<= 28°` tank track bench along a spline on displacements,
    /// paints road alpha, stitches seams, ensures `vmf_side_id`s, and emits road/cliff overlays.
    GradeRoadSpline {
        spec: RoadBenchSpec,
    },
    /// Deterministically sprays biome or custom `prop_static` entities onto displacements,
    /// avoiding water and banned models with 4-tier fades and foliage VRAD flags.
    SprayProps {
        spec: PropSpraySpec,
    },
    /// Smart-snaps targeted (or all) `prop_static` entities onto terrain and applies monotonic
    /// 4-tier fade distances and foliage VRAD flags.
    ApplyBatchPropFades {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_true")]
        snap_to_terrain: bool,
        #[serde(default)]
        align_to_normal: bool,
        #[serde(default = "default_true")]
        apply_four_tier_fades: bool,
    },
    /// Places terrain-snapped Empires tactical base dressing props around commanders/buildings
    /// (or `center_xy`) with cardinal driveway clearances.
    DressBaseArea {
        #[serde(default)]
        center_xy: Option<[f64; 2]>,
        #[serde(default = "default_seed_42")]
        seed: u64,
    },
    /// Creates a Source water brush (`+Z` water face, 5 `TOOLS/TOOLSNODRAW` faces), blends
    /// shoreline alpha, emits `water_lod_control`, binds `env_cubemap.sides`, and emits decals.
    CreateWaterVolume {
        spec: WaterVolumeSpec,
    },
    /// Assigns missing `vmf_side_id`s and binds every `+Z` water face to an `env_cubemap` `sides`.
    BindWaterCubemaps,
    /// Places any of the 57 Empires 2.39 `emp_*` templates with FGD defaults;
    /// vehicle factories optionally include a snapped `emp_mine_restrict` exit lane.
    PlaceEmpiresTemplate {
        classname: String,
        origin: PositionSpec,
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default = "default_true")]
        with_mine_restrict: bool,
    },
    /// Wraps unrestricted buildable roofs (or explicit `block_ids`) in `emp_comm_restrict` brushes.
    RestrictBuildableRoofs {
        #[serde(default)]
        block_ids: Vec<String>,
        #[serde(default = "default_roof_restrict_height")]
        height_hu: f64,
    },
    /// Updates `"Skin"` on every `emp_info_params` entity, or creates one at `[0, 0, 128]`.
    SyncBiomeCamoSkin {
        skin: u8,
    },
    /// Places any of the 13 verified clip, Empires restriction/zone, or Bot nav volumes
    /// from either 2 box corners or a `>= 3` vertex polygon decomposed into convex brushes.
    PlaceZone {
        kind: MapZoneKind,
        /// Either 2 opposite corners `[min_xy, max_xy]` (box) or `>= 3` polygon vertices in XY.
        points_xy: Vec<[f64; 2]>,
        z_min: f64,
        z_max: f64,
        #[serde(default = "default_map_zone_team")]
        team: MapZoneTeam,
        #[serde(default = "default_hurt_damage")]
        damage: u32,
        #[serde(default)]
        nav_tags: String,
    },
    /// Mirrors or rotates the active half of the map across `center_xy`, optionally repairing
    /// existing destination geometry and swapping BE/NF factions and local I/O chains.
    ApplySymmetry {
        mode: SymmetryMode,
        #[serde(default = "default_symmetry_source_side")]
        source_side: SymmetrySourceSide,
        #[serde(default)]
        center_xy: [f64; 2],
        #[serde(default = "default_true")]
        swap_faction: bool,
        #[serde(default = "default_true")]
        repair_existing: bool,
    },
    /// Swaps BE <-> NF classname, model, faction keyvalues, and targetname tokens on `target_ids`.
    SwapSelectionBeNf {
        target_ids: Vec<String>,
    },
    /// Builds a sealed 1:16-scale 3D-skybox outer ring, optional cloud-sea sheets,
    /// `skyboxfade` overlays, and `sky_camera` with undivided world fog distances.
    #[serde(rename = "build_3d_skybox_ring")]
    Build3dSkyboxRing {
        config: SkyboxRingConfig,
    },
    /// Applies HDR tonemap, `env_sun`, `shadow_control`, safe fog + undivided `sky_camera`,
    /// roof-aware soundscapes, unnamed static accent lights, and `detail.vbsp` world properties.
    ApplyAtmosphereFinish {
        config: AtmosphereFinishConfig,
    },
    /// Replaces buried mountain-core nodraw brushes, horizontal HINT/SKIP sky plane, and
    /// upper-air `func_viscluster` entities in one atomic undoable step.
    PlaceVisHelpers {
        config: VisHelperConfig,
    },
    /// Makes the whole map `factor` times as large and lifts it by `lift_hu`. Objects keep their size.
    ResizeMap {
        #[serde(default = "unchanged_size")]
        factor: f64,
        #[serde(default)]
        lift_hu: f64,
    },
    /// Places a rope chain, `func_tracktrain` route, or idempotent roof-aware weather volume.
    PlaceWorldFx {
        spec: WorldFxSpec,
    },
    /// Places a validated Schema v1 `.mprefab` `prop_static` plus optional VIS blockers and zones.
    PlaceMprefab(Box<PlaceMprefabCmd>),
    /// Replaces blockout solids with an `.mprefab` plus opening-preserving VIS sealers or playerclip.
    ReplaceBlockoutWithMprefab(Box<ReplaceBlockoutCmd>),
    /// Hot-reloads all placed instances of an `.mprefab` `asset_id` without deleting blockout sealers.
    HotReloadMprefab(Box<HotReloadMprefabCmd>),
    /// Replaces source brushes with a compiled Propper++ 0-edict `prop_static` in one undo step.
    BakeBrushesToProp(Box<BakeBrushesToPropCmd>),
    /// Restores editable world brushes from a Propper++ `prop_static` using its current transform.
    UnbakePropToBrushes(Box<UnbakePropToBrushesCmd>),
    /// Applies a True-Scale baked `.mdl`+`.phy` variant (or resets to 1.00) across `prop_static`s.
    ApplyScaledPropBake(Box<ApplyScaledPropBakeCmd>),
    /// Shifts all geometry, displacements, entities, overlays, cordons, and VMF cameras atomically.
    RebaseMap(Box<RebaseMapCmd>),
    /// Repairs Empires/Source BSP-Rescue defects atomically in one undo step.
    ApplyBspRescue(Box<BspRescueCmd>),
    /// Places an `info_overlay` or `infodecal` on a surface and binds it to the faces below.
    PlaceOverlay(Box<PlaceOverlayCmd>),
    /// Changes material, size or rotation of an `info_overlay` / `infodecal`.
    EditOverlay(Box<EditOverlayCmd>),
    Undo {
        #[serde(default = "default_one")]
        steps: usize,
    },
    Redo {
        #[serde(default = "default_one")]
        steps: usize,
    },
}
