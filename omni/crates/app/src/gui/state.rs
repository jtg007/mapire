use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use glam::DVec3;
use omni_session::{
    AtmospherePreset, BuildRecipeKind, CompileLightingOptions, CustomCompileFlags, EntityCategory,
    GameLaunchOptions, LightmapBudgetEstimate, LightmapQualityPreset, MaterialCategory,
    NativeCompileProfile, PlaySummary, PropCategory, ScaleGaugeKind,
};
use omni_view::{GizmoMode, MeasureReadout};

use crate::gui::face_edit_state::FaceEditState;
use crate::gui::i18n::Lang;
use crate::gui::inspector_42a_state::Inspector42aState;
use crate::gui::presets::SmartPreset;
pub use crate::gui::prop_companions::PropCompanionPreset;
use crate::gui::studio_42b_state::Studio42bState;
use crate::gui::studio_43a_state::Studio43aState;
use crate::gui::studio_43b_state::Studio43bState;
use crate::gui::surface_images::SurfaceImageState;

pub const GRID_SIZES: &[u32] = &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolKind {
    #[default]
    Select,
    Block,
    Clip,
    Entity,
    Measure,
    Terrain,
    Zones,
    Chalk,
}

/// Beginner-friendly `Block (B)` quick shape presets (`BAUPLAN.md` Paket 3.2c + 4.1b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockShapePreset {
    #[default]
    Block,
    Wall,
    Floor,
    Room,
    Polygon,
}

impl BlockShapePreset {
    /// Default `(height_hu, thickness_hu)` dimensions for each preset.
    pub const fn default_dims(self) -> (u32, u32) {
        match self {
            Self::Block => (64, 16),
            Self::Wall => (128, 16),
            Self::Floor => (16, 16),
            Self::Room => (160, 16),
            Self::Polygon => (64, 16),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditMode {
    #[default]
    Object,
    Face,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMode {
    #[default]
    Textured,
    Shaded,
    Wireframe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShelfTab {
    Props,
    #[default]
    Textures,
    Entities,
    Log,
}

/// Active sub-mode when placing via the `Entity (E)` tool: classic FGD Entities vs VPK `.mdl` Props.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlacementKind {
    #[default]
    Entities,
    Props,
    AudioVfx,
    /// Overlays and decals on surfaces.
    Images,
}

/// Target Source Engine prop entity classname when placing a `.mdl` prop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PropEntityClass {
    #[default]
    Static,
    Dynamic,
}

impl PropEntityClass {
    pub const fn classname(self) -> &'static str {
        match self {
            Self::Static => "prop_static",
            Self::Dynamic => "prop_dynamic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaneKind {
    #[default]
    Perspective3D,
    TopXY,
    FrontXZ,
    SideYZ,
}

/// Primary mode tabs inside the tactile 2026 Left Studio Dock (zero top menus needed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DockTab {
    #[default]
    Build,
    World,
    Scene,
}

/// Actionable studio command surfaced directly inside the `Ctrl+K` Command Bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickCommand {
    NewEmpiresStarter,
    NewPracticeRoom,
    OpenFile,
    OpenProjectFolder,
    Save,
    SaveAs,
    ExportVmf,
    BumpVersion,
    GenerateTerrain,
    Atmosphere(AtmospherePreset),
    MinimapOverview,
    IoAudit,
    VbspSealCheck,
    CompileOptions,
    GuardianAutoFix,
    TieToEntity,
    MoveToWorld,
    HollowSelection,
    StampOpening,
    ConvexMerge,
    SnapVertices,
    CenterOrigins,
    OpenArchShapesPopover,
    InsertStairsPlayerClip,
    InsertBlastGate,
    ToggleFaceEditSheet,
    OptimizeLightmaps64p,
    NodrawHiddenFaces,
    ToggleMapProperties,
    ToggleEntityReport,
    ToggleIoEditor,
    OpenIoSimulator,
    ToggleCordonEdit,
    TogglePortals,
    HotpatchEntities,
    OpenPasteSpecial,
    CreateFuncInstance,
    SaveAsPrefab,
    AddCameraBookmark,
    SetKeymapProfile(crate::gui::keymap_profiles::KeymapProfile),
    ResetZCutaway,
    OpenAudioVfxBrowser,
}

/// Non-modal inline confirmation target when unsaved user edits exist (`BAUPLAN.md` §8 zero popups).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingDiscardAction {
    CloseWindow,
    CreateStarter(omni_session::StarterOptions),
    NewPracticeRoom,
    NewEmptyMap,
    OpenProject,
    OpenProjectFolder,
    OpenPath(PathBuf),
}

/// Match returned by the `Ctrl+K` Raycast-style Command & Goto Palette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub category: &'static str,
    pub label: String,
    pub detail: String,
    pub target_id: Option<String>,
    pub preset: Option<SmartPreset>,
    pub command: Option<QuickCommand>,
    pub tool: Option<ToolKind>,
}

/// Mutable UI state for the menu-free 2026 "Terrain Forge" studio shell.
#[derive(Debug, Clone)]
pub struct EditorUiState {
    pub tool: ToolKind,
    pub edit_mode: EditMode,
    pub gizmo_mode: GizmoMode,
    pub dock_tab: DockTab,
    pub grid_size: u32,
    pub quad_view: bool,
    pub active_pane: PaneKind,
    pub display_mode: DisplayMode,
    pub show_tool_brushes: bool,
    pub lang: Lang,
    pub show_outliner: bool,
    pub show_shelf: bool,
    pub shelf_tab: ShelfTab,
    pub show_project_popover: bool,
    pub show_search: bool,
    pub show_cheatsheet: bool,
    pub show_about_card: bool,
    pub show_agent_popover: bool,
    pub show_guardian_popover: bool,
    pub show_compile_popover: bool,
    pub compile_profile: NativeCompileProfile,
    pub compile_lighting: CompileLightingOptions,
    pub compile_lightmap_budget_cache: Option<(u64, LightmapQualityPreset, LightmapBudgetEstimate)>,
    pub compile_auto_pak: bool,
    pub compile_launch_after: bool,
    pub compile_custom_flags: CustomCompileFlags,
    pub launch_options: GameLaunchOptions,
    pub compile_running: bool,
    pub compile_stage: Option<String>,
    pub last_play_summary: Option<PlaySummary>,
    pub search_focus_pending: bool,
    pub search_query: String,
    pub scene_filter: String,
    pub skybox_query: String,
    /// Whether the list of skies is folded out in the `World` tab.
    pub skybox_list_open: bool,
    pub agent_paused: bool,
    pub agent_status: String,
    pub agent_ipc_endpoint: Option<String>,
    pub agent_last_tool: Option<String>,
    pub agent_last_summary: Option<String>,
    pub agent_can_undo: bool,
    /// What the agent just did, shown at the bottom of the view.
    pub agent_caption: Option<String>,
    pub agent_preview_mode: bool,
    pub agent_has_ghost_preview: bool,
    pub agent_ghost_summary: Option<String>,
    pub chalk_81: crate::gui::studio_81_state::ChalkToolState,
    pub pending_discard: Option<PendingDiscardAction>,
    pub starter: crate::gui::starter_sheet::StarterSheetState,
    pub leak_banner: Option<(String, String)>,
    pub hovered_drop_path: Option<PathBuf>,
    pub hidden_ids: BTreeSet<String>,
    pub selected_face: Option<usize>,
    pub selected_sub_block_id: Option<String>,
    pub selected_sub_vertex: Option<(String, Vec<DVec3>)>,
    pub selected_sub_edge: Option<(String, Vec<DVec3>)>,
    pub show_tie_entity_popover: bool,
    pub tie_entity_query: String,
    pub show_brush_ops_popover: bool,
    pub show_arch_shapes_popover: bool,
    pub arch_popover_tab: u8,
    pub arch_shape_kind: u8,
    pub arch_width_hu: f64,
    pub arch_length_hu: f64,
    pub arch_height_hu: f64,
    pub arch_rise_hu: f64,
    pub arch_thickness_hu: f64,
    pub arch_segments: u32,
    pub arch_yaw_deg: f64,
    pub arch_auto_player_clip: bool,
    pub arch_seal_collar: bool,
    pub arch_tie_detail: bool,
    pub recipe_kind: BuildRecipeKind,
    pub measure_gauge: ScaleGaugeKind,
    pub measure_yaw_deg: f64,
    pub last_measure_readout: Option<MeasureReadout>,
    pub hollow_thickness_hu: f64,
    pub stamp_delete_cutter: bool,
    pub distribute_equal_gaps: bool,
    pub active_material: String,
    pub active_entity_class: String,
    pub placement_kind: PlacementKind,
    pub surface_images: SurfaceImageState,
    pub active_prop_model: String,
    pub active_prop_class: PropEntityClass,
    pub active_prop_skin: i32,
    pub prop_auto_companions: bool,
    pub prop_companion_preset: PropCompanionPreset,
    pub link_prop_companions: bool,
    pub flag_action_target: String,
    pub flag_action_team: u8,
    pub flag_action_kind: u8,
    pub prop_query: String,
    pub prop_category: PropCategory,
    pub entity_query: String,
    pub entity_category: EntityCategory,
    pub material_query: String,
    pub material_category: MaterialCategory,
    pub block_preset: BlockShapePreset,
    pub block_height_hu: u32,
    pub block_thickness_hu: u32,
    pub show_build_prefabs: bool,
    pub welcome_dismissed: bool,
    pub available_materials: Vec<String>,
    pub available_entities: Vec<String>,
    pub compile_log: Vec<String>,
    pub inspector_draft_material: String,
    pub inspector_draft_scale: f64,
    pub inspector_draft_offset: f64,
    pub inspector_entity_drafts: BTreeMap<String, String>,
    pub inspector_last_target: Option<String>,
    pub inspector_last_face: Option<usize>,
    pub inspector_last_revision: u64,
    pub inspector_open_transform: bool,
    pub inspector_draft_pos: [f64; 3],
    pub inspector_open_props: bool,
    pub inspector_open_io: bool,
    pub camera_basis: (DVec3, DVec3, DVec3),
    pub settings: crate::gui::settings_state::SettingsState,
    pub face_edit: FaceEditState,
    pub inspector_42a: Inspector42aState,
    pub studio_42b: Studio42bState,
    pub studio_43a: Studio43aState,
    pub studio_43b: Studio43bState,
    pub terrain_sculpt: crate::gui::studio_51a_state::TerrainSculptState,
}

impl Default for EditorUiState {
    fn default() -> Self {
        Self {
            tool: ToolKind::Select,
            edit_mode: EditMode::Object,
            gizmo_mode: GizmoMode::Universal,
            dock_tab: DockTab::Build,
            grid_size: 16,
            quad_view: false,
            active_pane: PaneKind::Perspective3D,
            display_mode: DisplayMode::Textured,
            show_tool_brushes: false,
            lang: Lang::En,
            show_outliner: false,
            show_shelf: false,
            shelf_tab: ShelfTab::Textures,
            show_project_popover: false,
            show_search: false,
            show_cheatsheet: false,
            show_about_card: false,
            show_agent_popover: false,
            show_guardian_popover: false,
            show_compile_popover: false,
            compile_profile: NativeCompileProfile::Fast,
            compile_lighting: CompileLightingOptions::default(),
            compile_lightmap_budget_cache: None,
            compile_auto_pak: true,
            compile_launch_after: true,
            compile_custom_flags: CustomCompileFlags::default(),
            launch_options: GameLaunchOptions::default(),
            compile_running: false,
            compile_stage: None,
            last_play_summary: None,
            search_focus_pending: false,
            search_query: String::new(),
            scene_filter: String::new(),
            skybox_query: String::new(),
            skybox_list_open: false,
            agent_paused: false,
            agent_status: String::new(),
            agent_ipc_endpoint: None,
            agent_last_tool: None,
            agent_last_summary: None,
            agent_can_undo: false,
            agent_caption: None,
            agent_preview_mode: false,
            agent_has_ghost_preview: false,
            agent_ghost_summary: None,
            chalk_81: crate::gui::studio_81_state::ChalkToolState::default(),
            pending_discard: None,
            starter: crate::gui::starter_sheet::StarterSheetState::default(),
            leak_banner: None,
            hovered_drop_path: None,
            hidden_ids: BTreeSet::new(),
            selected_face: None,
            selected_sub_block_id: None,
            selected_sub_vertex: None,
            selected_sub_edge: None,
            show_tie_entity_popover: false,
            tie_entity_query: String::new(),
            show_brush_ops_popover: false,
            show_arch_shapes_popover: false,
            arch_popover_tab: 0,
            arch_shape_kind: 0,
            arch_width_hu: 256.0,
            arch_length_hu: 64.0,
            arch_height_hu: 128.0,
            arch_rise_hu: 96.0,
            arch_thickness_hu: 24.0,
            arch_segments: 8,
            arch_yaw_deg: 0.0,
            arch_auto_player_clip: true,
            arch_seal_collar: true,
            arch_tie_detail: false,
            recipe_kind: BuildRecipeKind::MountainTunnelBlastGate,
            measure_gauge: ScaleGaugeKind::HeavyTank,
            measure_yaw_deg: 0.0,
            last_measure_readout: None,
            hollow_thickness_hu: 16.0,
            stamp_delete_cutter: true,
            distribute_equal_gaps: false,
            active_material: "CONCRETE/CONCRETEFLOOR001A".to_string(),
            active_entity_class: "light".to_string(),
            placement_kind: PlacementKind::Entities,
            surface_images: SurfaceImageState::default(),
            active_prop_model: "models/common/props_general/concretebarrier.mdl".to_string(),
            active_prop_class: PropEntityClass::Static,
            active_prop_skin: 0,
            prop_auto_companions: true,
            prop_companion_preset: PropCompanionPreset::Auto,
            link_prop_companions: true,
            flag_action_target: String::new(),
            flag_action_team: 0,
            flag_action_kind: 0,
            prop_query: String::new(),
            prop_category: PropCategory::All,
            entity_query: String::new(),
            entity_category: EntityCategory::All,
            material_query: String::new(),
            material_category: MaterialCategory::All,
            block_preset: BlockShapePreset::Block,
            block_height_hu: 64,
            block_thickness_hu: 16,
            show_build_prefabs: false,
            welcome_dismissed: false,
            available_materials: vec![
                "CONCRETE/CONCRETEFLOOR001A".to_string(),
                "CONCRETE/CONCRETEWALL001A".to_string(),
                "BRICK/BRICKWALL001A".to_string(),
                "WOOD/WOODFLOOR001A".to_string(),
                "NATURE/GRASSFLOOR002A".to_string(),
                "METAL/METALWALL001A".to_string(),
                "TOOLS/TOOLSSKYBOX".to_string(),
                "TOOLS/TOOLSNODRAW".to_string(),
            ],
            available_entities: vec![
                "light".to_string(),
                "func_door".to_string(),
                "light_environment".to_string(),
                "env_fog_controller".to_string(),
                "emp_info_player_imp".to_string(),
                "emp_info_player_nf".to_string(),
            ],
            compile_log: Vec::new(),
            inspector_draft_material: "DEV/DEV_MEASUREWALL01A".to_string(),
            inspector_draft_scale: 0.25,
            inspector_draft_offset: 0.0,
            inspector_entity_drafts: BTreeMap::new(),
            inspector_last_target: None,
            inspector_last_face: None,
            inspector_last_revision: 0,
            inspector_open_transform: false,
            inspector_draft_pos: [0.0; 3],
            inspector_open_props: false,
            inspector_open_io: false,
            camera_basis: (
                DVec3::new(-0.66, 0.66, -0.35).normalize(),
                DVec3::new(0.707, 0.707, 0.0),
                DVec3::new(-0.25, 0.25, 0.935).normalize(),
            ),
            settings: crate::gui::settings_state::SettingsState::default(),
            face_edit: FaceEditState::default(),
            inspector_42a: Inspector42aState::default(),
            studio_42b: Studio42bState::default(),
            studio_43a: Studio43aState::default(),
            studio_43b: Studio43bState::default(),
            terrain_sculpt: crate::gui::studio_51a_state::TerrainSculptState::default(),
        }
    }
}
