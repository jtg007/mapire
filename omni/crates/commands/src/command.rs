use std::collections::BTreeMap;

use crate::exec_shape_terrain::ShapeTerrainSpec;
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
pub use crate::command_types_motion::{
    CommanderSwitchAction, CommanderSwitchSpec, LaunchPadSpec, LiftSpec,
};
pub use crate::command_types_opt::{OptimizeMapCmd, OptimizeMapOp};
pub use crate::command_types_overlay::{EditOverlayCmd, PlaceOverlayCmd, SurfaceImageKind};
pub use crate::command_types_secret::{PortalPairSpec, SkyboxSyncSpec};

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
    /// Moves reconstructed brush vertices `(from, to)` and rebuilds the convex hull.
    DeformBlock {
        target: String,
        moves: Vec<([f64; 3], [f64; 3])>,
    },
    /// Mirrors targets across the plane through `pivot` with normal `axis`.
    Flip {
        target: String,
        axis: [f64; 3],
        #[serde(default)]
        pivot: Option<PositionSpec>,
    },
    /// Moves blocks or brush entities into a new or existing brush entity.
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
    /// Replaces a convex block with watertight `>= 1 HU` walls.
    Hollow {
        target: String,
        wall_thickness: f64,
    },
    /// Punches a convex cutter opening through blocks using Safe-CSG.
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
    /// Merges 2+ convex blocks into one solid when their union is strictly convex.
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
    /// Aligns targets along an axis to min, center, or max.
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
    /// Sets `"origin"` on every targeted brush entity to its combined AABB center.
    CenterOrigins {
        targets: Vec<String>,
    },
    /// Generates a parametric convex shape (`Arch`, `Tunnel`, `Cylinder`, `Wedge`, `Stairs`).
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
    /// Decomposes a simple 2D polygon into convex prisms extruded across `[z_min, z_max]`.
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
    /// Builds a symmetric multi-brush Empires architecture or defense recipe.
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
    /// Applies Face-Edit-Sheet (`Shift+A`) edits to face selections.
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
    /// Wraps material and UV coordinates seamlessly from `source` onto `target`.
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
    /// Sets and/or removes properties across `"world"` and/or multiple entities.
    BatchSet {
        targets: Vec<String>,
        #[serde(default)]
        properties: BTreeMap<String, String>,
        #[serde(default)]
        remove: Vec<String>,
    },
    /// Converts `light_dynamic` entities to static `light_spot` + optional `env_sprite` glow.
    ConvertDynamicLights {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_true")]
        with_glow_sprite: bool,
    },
    /// Replaces an entity's Source I/O connection list atomically.
    SetConnections {
        target: String,
        connections: Vec<IoConnection>,
    },
    /// Creates, renames, deletes, assigns, or removes Hammer visgroups.
    VisgroupOp {
        #[serde(flatten)]
        op: VisgroupOpKind,
    },
    /// Updates the canonical Hammer `cordon` box and active flag.
    SetCordon {
        active: bool,
        #[serde(default)]
        min: Option<[f64; 3]>,
        #[serde(default)]
        max: Option<[f64; 3]>,
    },
    /// Duplicates targets along a linear, radial, grid, or spline array with I/O renumbering.
    PasteSpecial {
        targets: Vec<String>,
        #[serde(flatten)]
        mode: ArrayCloneMode,
        #[serde(default = "default_true")]
        auto_number_names: bool,
    },
    /// Stamps an external block/entity subtree with optional fixup or auto-numbering.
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
    /// Converts target worldspawn block face(s) into flat displacements (`Power 2` or `3`).
    CreateDisplacement {
        targets: Vec<String>,
        #[serde(default)]
        face_indices: Vec<usize>,
        #[serde(default = "default_disp_power")]
        power: u8,
    },
    /// Applies a deterministic sculpting stroke across displacements with seam stitching.
    SculptDisplacement {
        stroke: SculptStrokeSpec,
        #[serde(default = "default_true")]
        auto_stitch: bool,
        #[serde(default = "default_true")]
        reground_entities: bool,
    },
    /// Brings the ground to a grid of heights and paint.
    ShapeTerrain(Box<ShapeTerrainSpec>),
    /// Subdivides displacements (optionally upgrading `Power 2` to `3`) with stitching.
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
    /// Stitches coincident displacement border seams and T-junctions.
    StitchDisplacements {
        #[serde(default)]
        targets: Vec<String>,
    },
    /// Builds a sculptable 3D cave chamber backed by `TOOLS/TOOLSNODRAW` sealing shells.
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
    /// Replaces backside `TOOLS/TOOLSNODRAW` sealing brushes behind displacements.
    SealDisplacementBacksides {
        #[serde(default)]
        targets: Vec<String>,
        #[serde(default = "default_cave_wall_thickness")]
        thickness_hu: f64,
        #[serde(default = "default_cave_seal_margin")]
        margin_hu: f64,
    },
    /// Downgrades Power-4+ worldspawn displacements to Power-3 and stitches seams.
    DowngradeDisplacementPower {
        #[serde(default)]
        targets: Vec<String>,
    },
    /// Snugs terrain heights & collar alpha around structures with optional foundations.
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
    /// Grades a tank road bench along a spline on displacements with overlays.
    GradeRoadSpline {
        spec: RoadBenchSpec,
    },
    /// Sprays biome or custom `prop_static` entities onto displacements with fade/VRAD rules.
    SprayProps {
        spec: PropSpraySpec,
    },
    /// Snaps `prop_static` entities onto terrain and applies 4-tier fades and foliage flags.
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
    /// Places tactical base dressing props around commanders/buildings.
    DressBaseArea {
        #[serde(default)]
        center_xy: Option<[f64; 2]>,
        #[serde(default = "default_seed_42")]
        seed: u64,
    },
    /// Creates a Source water volume with shoreline blend, `water_lod_control`, and cubemap.
    CreateWaterVolume {
        spec: WaterVolumeSpec,
    },
    /// Binds every `+Z` water face to an `env_cubemap` `sides`.
    BindWaterCubemaps,
    /// Places any Empires 2.39 `emp_*` template with FGD defaults.
    PlaceEmpiresTemplate {
        classname: String,
        origin: PositionSpec,
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default = "default_true")]
        with_mine_restrict: bool,
    },
    /// Wraps unrestricted buildable roofs in `emp_comm_restrict` brushes.
    RestrictBuildableRoofs {
        #[serde(default)]
        block_ids: Vec<String>,
        #[serde(default = "default_roof_restrict_height")]
        height_hu: f64,
    },
    /// Updates `"Skin"` on every `emp_info_params` entity (or creates one).
    SyncBiomeCamoSkin {
        skin: u8,
    },
    /// Places clip, Empires restriction/zone, or Bot nav volumes from box or polygon XY points.
    PlaceZone {
        kind: MapZoneKind,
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
    /// Mirrors or rotates one half of the map across `center_xy` with optional BE/NF swap.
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
    /// Swaps BE <-> NF classname, model, faction keyvalues, and targetname tokens.
    SwapSelectionBeNf {
        target_ids: Vec<String>,
    },
    /// Builds a sealed 1:16-scale 3D-skybox outer ring and `sky_camera`.
    #[serde(rename = "build_3d_skybox_ring")]
    Build3dSkyboxRing {
        config: SkyboxRingConfig,
    },
    /// Applies HDR tonemap, `env_sun`, `shadow_control`, safe fog, soundscapes, and accent lights.
    ApplyAtmosphereFinish {
        config: AtmosphereFinishConfig,
    },
    /// Replaces mountain-core nodraw brushes, horizontal HINT/SKIP plane, and sky visclusters.
    PlaceVisHelpers {
        config: VisHelperConfig,
    },
    /// Scales the map by `factor` and lifts it by `lift_hu`.
    ResizeMap {
        #[serde(default = "unchanged_size")]
        factor: f64,
        #[serde(default)]
        lift_hu: f64,
    },
    /// Places a rope chain, `func_tracktrain` route, or roof-aware weather volume.
    PlaceWorldFx {
        spec: WorldFxSpec,
    },
    /// Places a Schema v1 `.mprefab` `prop_static` plus optional VIS blockers and zones.
    PlaceMprefab(Box<PlaceMprefabCmd>),
    /// Replaces blockout solids with an `.mprefab` plus VIS sealers or playerclip.
    ReplaceBlockoutWithMprefab(Box<ReplaceBlockoutCmd>),
    /// Hot-reloads all placed instances of an `.mprefab` `asset_id`.
    HotReloadMprefab(Box<HotReloadMprefabCmd>),
    /// Replaces source brushes with a compiled Propper++ 0-edict `prop_static`.
    BakeBrushesToProp(Box<BakeBrushesToPropCmd>),
    /// Restores editable world brushes from a Propper++ `prop_static`.
    UnbakePropToBrushes(Box<UnbakePropToBrushesCmd>),
    /// Applies a True-Scale baked `.mdl`+`.phy` variant across `prop_static`s.
    ApplyScaledPropBake(Box<ApplyScaledPropBakeCmd>),
    /// Shifts all geometry, displacements, entities, overlays, cordons, and cameras.
    RebaseMap(Box<RebaseMapCmd>),
    /// Repairs Empires/Source BSP-Rescue defects atomically.
    ApplyBspRescue(Box<BspRescueCmd>),
    /// Places an `info_overlay` or `infodecal` on a surface.
    PlaceOverlay(Box<PlaceOverlayCmd>),
    /// Changes material, size or rotation of an `info_overlay` / `infodecal`.
    EditOverlay(Box<EditOverlayCmd>),
    /// Runs atomic VIS, culling, water, displacement LOD, or physics map optimization.
    OptimizeMap(Box<OptimizeMapCmd>),
    /// Wires a 3D-skybox `logic_measure_movement` sync rig + undivided 1:1 `sky_camera` fog.
    SetupSkyboxSync(Box<SkyboxSyncSpec>),
    /// Places a 64p-safe paired 1-way `trigger_portal` transit rig with filters/aprons/cushion.
    SetupPortalPair(Box<PortalPairSpec>),
    /// Places a lift for soldiers and vehicles.
    SetupLift(Box<LiftSpec>),
    /// Places a pad that throws soldiers in a calculated arc onto a target.
    SetupLaunchPad(Box<LaunchPadSpec>),
    /// Places a switch the commander presses from above with his Recycle button.
    SetupCommanderSwitch(Box<CommanderSwitchSpec>),
    Undo {
        #[serde(default = "default_one")]
        steps: usize,
    },
    Redo {
        #[serde(default = "default_one")]
        steps: usize,
    },
}
