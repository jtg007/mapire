//! Modern 2026 menu-free "Terrain Forge" dark studio UI (`egui 0.38` + `wgpu 30` + `winit 0.30`).

mod agent_live;
mod agent_popover_81;
mod arch_shapes_popover;
mod asset_picker;
mod asset_picker_labels;
mod asset_picker_materials;
mod asset_picker_widgets;
mod assets_71a_sheet;
mod assets_71a_sheet_pbr;
mod assets_71a_sheet_tabs;
mod assets_71b_tab;
mod audio_vfx_browser;
mod brush_ops_popover;
mod chalk_labels_2d_81;
mod cheat_sheet_43a;
pub mod chrome;
pub mod chrome_sheets;
mod clipboard;
mod commander_switch_tab;
mod compile_popover;
mod compile_popover_42b;
mod compile_popover_lighting;
mod context_menu_43a;
mod cordon_overlay_2d;
mod dock_cards;
mod dock_chalk_81;
mod dock_measure;
mod dock_scene;
mod dock_terrain;
mod dock_visgroups;
mod dock_world;
mod dock_zones;
mod empires_tools_sheet;
mod entity_report_sheet;
mod face_edit_sheet;
mod face_edit_sheet_ext;
mod face_edit_state;
mod fgd_helper_overlay_2d;
pub mod file_dialogs;
mod ghost_banner_81;
mod gizmo_overlay_2d;
mod gizmo_overlay_2d_cage;
mod gizmo_overlay_2d_rotate;
mod gizmo_overlay_2d_subobj;
mod grounding;
pub mod guardian;
mod guardian_widgets;
pub mod help_tips;
mod help_tips_chrome;
mod help_tips_fgd;
mod help_tips_fgd_classes;
mod help_tips_modeling;
mod help_tips_pipeline;
mod help_tips_world;
mod host_actions;
mod host_actions_42a;
mod host_actions_42b;
mod host_actions_43a;
mod host_actions_43b;
mod host_actions_4a;
mod host_actions_4b;
mod host_actions_4c;
mod host_actions_51a;
mod host_actions_52;
mod host_actions_53;
mod host_actions_61a;
mod host_actions_61b;
mod host_actions_62;
mod host_actions_63a;
mod host_actions_63b;
mod host_actions_63b_workers;
mod host_actions_71a;
mod host_actions_71a_apply;
mod host_actions_71a_workers;
mod host_actions_71b;
mod host_actions_72;
mod host_actions_73;
mod host_actions_73_apply;
mod host_actions_73_workers;
mod host_actions_81;
mod host_actions_dispatch;
mod host_actions_opt;
mod host_files;
mod host_heightmap;
mod host_models;
mod host_nudge;
mod host_overlays;
mod host_play;
mod host_playtest_72;
mod host_settings;
mod host_viewport;
mod host_world_actions;
pub mod i18n;
mod i18n_locale;
pub mod icons;
mod icons_brand;
mod insert_place;
mod inspector;
mod inspector_42a_state;
mod inspector_all_props;
mod inspector_batch;
mod inspector_cards;
mod inspector_face;
mod inspector_smartedit;
mod inspector_smartedit_widgets;
mod inspector_transform;
mod instance_prefab_ui;
mod io_editor_rows;
mod io_editor_sheet;
mod io_overlay_2d;
mod io_simulator_panel;
mod keymap_profiles;
mod landscape_sheet;
mod left_dock;
pub mod look_adapter;
mod luxel_overlay_2d;
mod map_properties_sheet;
mod measure_overlay_2d;
mod minimap_dock_2d;
mod minimap_editor_canvas;
mod minimap_editor_panel;
mod opt_sheet;
mod opt_sheet_tabs;
mod opt_sheet_tabs_more;
mod overlays;
mod particle_preview_card;
mod particle_viewport;
mod paste_special_sheet;
pub mod plant_brush;
mod plant_brush_river;
mod playtest_72_hud;
pub mod presets;
mod prop_choice;
mod prop_companion_builders;
mod prop_companion_presets;
mod prop_companions;
mod prop_companions_ui;
mod prop_pictures;
mod prop_preview_card;
mod prop_quick_actions;
mod prop_quick_actions_flag;
mod quick_search;
mod release_sheet;
mod release_sheet_tabs;
mod rescue_73_map_tab;
mod rescue_73_nav_tab;
mod rescue_73_sheet;
mod rescue_73_tabs;
mod settings_sheet;
pub mod settings_state;
pub mod shortcuts;
mod shortcuts_table;
mod shortcuts_table_edit;
mod skybox_picker;
mod starter_sheet;
pub mod state;
mod state_tools;
mod studio_42b_state;
mod studio_43a_state;
mod studio_43b_state;
mod studio_51a_state;
mod studio_52_state;
mod studio_53_state;
mod studio_61a_state;
mod studio_61b_state;
mod studio_62_state;
mod studio_63a_state;
mod studio_63b_state;
mod studio_71a_state;
mod studio_72_state;
mod studio_73_state;
mod studio_81_state;
mod studio_controls;
mod studio_controls_chips;
mod studio_opt_state;
pub mod surface_images;
mod surface_images_ui;
mod tactics_sym_sheet;
mod tactics_sym_widgets;
pub mod theme;
mod tie_entity_popover;
pub mod tools;
mod tools_chalk_81;
mod tools_drag;
mod tools_drag_cage;
mod tools_drag_gizmo;
mod tools_drag_subobj;
mod tools_draw_box;
mod tools_helpers;
mod tools_measure;
mod tools_opt;
mod tools_polygon;
mod tools_shortcuts;
mod tools_terrain;
mod tools_zones;
mod top_bar;
pub mod viewport_hud;
mod viewport_hud_selection;
mod viewport_input;
mod visgroup_classify;
mod welcome_card;
pub mod window;
mod window_gpu;
mod window_mouselook;
pub mod workspace_host;
mod world_63b_sheet;
mod world_63b_sheet_tabs;
mod world_dressing_sheet;

use omni_session::Session;

pub use asset_picker_labels::material_tooltip;
pub use chrome::{UiAction, UiFrameMetrics, draw_studio_ui, draw_studio_ui_with_viewport};
pub use clipboard::StudioClipboard;
pub use face_edit_state::FaceEditState;
pub use help_tips::{
    control_help_tooltip, control_help_tooltip_for_tool, fgd_class_description,
    fgd_property_tooltip, fgd_spawnflag_label_and_tip, io_port_tooltip,
};
pub use host_actions_72::is_ingame_invisible_helper_entity;
pub use i18n::{Lang, UiStrings, concise_fgd_label};
pub use inspector_42a_state::{
    DynamicLightPromptState, EdictFilterMode, EntityReportFilter, EntitySortMode,
    Inspector42aState, TargetnamePipette,
};
pub use keymap_profiles::{
    KeymapProfile, bindings_for_profile, cheat_sheet_rows_for_profile, lookup_logical_for_profile,
    shortcut_hint_for_profile, validate_profile_table,
};
pub use look_adapter::{ViewLookProvider, capture_map_png_to_file, compute_map_bounds};
pub use minimap_editor_canvas::pick_top_annotation_to_erase as pick_minimap_erase_target;
pub use presets::{SmartPreset, build_practice_room_commands};
pub use prop_quick_actions::next_allowed_prop_skin;
pub use settings_state::SettingsAction;
pub use shortcuts::{
    FlyKey, KeyTrigger, LogicalKey, ShortcutAction, ShortcutBinding, all_bindings,
    cheat_sheet_rows, lookup_logical, validate_shortcut_table,
};
pub use state::{
    BlockShapePreset, DisplayMode, DockTab, EditMode, EditorUiState, PaneKind,
    PendingDiscardAction, PlacementKind, PropCompanionPreset, PropEntityClass, QuickCommand,
    SearchHit, ShelfTab, ToolKind,
};
pub use studio_42b_state::{
    CordonDragState, IoDraftRow, IoEditorTab, IoPipetteMode, SceneSubTab, SimUiState,
    Studio42bState, UiAction42b,
};
pub use studio_43a_state::{
    ContextMenuState, InstancePromptMode, PasteSpecialDraft, PasteSpecialTab, Studio43aState,
    UiAction43a,
};
pub use studio_43b_state::{
    AudioVfxTab, FgdRadiusDragState, StreamedParticleEffect, StreamedPreviewModel, Studio43bState,
    UiAction43b,
};
pub use studio_51a_state::{TerrainSculptState, UiAction51a};
pub use studio_52_state::{LandscapeGenState, UiAction52};
pub use studio_53_state::{DressingTab, UiAction53, WorldDressingState};
pub use studio_61a_state::{Diagnostics61aState, UiAction61a};
pub use studio_61b_state::{Empires61bState, Empires61bTab, HeatmapMode, UiAction61b};
pub use studio_62_state::{
    MinimapRasterCache, Studio62State, Studio62Tab, UiAction62, ZoneDrawShape, ZoneToolState,
};
pub use studio_63a_state::{
    MAX_ANNOTATION_UNDO, MINIMAP_PREVIEW_SIZE_PX, MinimapEditTool, Release63aState,
    ReleaseBundleStatus, ReleaseSheetTab, UiAction63a,
};
pub use studio_63b_state::{UiAction63b, World63bState, World63bTab, World63bWorkerStatus};
pub use studio_71a_state::{
    Assets71aState, Assets71aTab, Assets71aWorkerStatus, GlbScaleChoice, PbrMapSlot, UiAction71a,
};
pub use studio_72_state::{PlaytestUiSummary, RealtimeOpticsState, Studio72State, UiAction72};
pub use studio_73_state::{
    RebaseModeChoice, Rescue73State, Rescue73Tab, Rescue73WorkerStatus, UiAction73,
};
pub use studio_81_state::{CHALK_PALETTE, ChalkToolState, UiAction81};
pub use studio_opt_state::{OptDrawMode, OptTab, StudioOptState, UiActionOpt};
pub use theme::apply_terrain_forge_theme;
pub use tools::ToolController;
pub use visgroup_classify::{
    AutoVisgroupKind, classify_block_auto_visgroup, classify_entity_auto_visgroup,
    compute_visgroup_hidden_ids,
};
pub use window::{GuiLaunchOptions, run_gui};
pub use workspace_host::StudioHost;

/// Renders the complete docked studio UI into `ui` (without modal popups or 90s menus) and returns
/// actions plus live control-budget metrics for tests.
pub fn render_studio_frame(
    ui: &mut egui::Ui,
    state: &mut EditorUiState,
    session: &Session,
) -> (Vec<UiAction>, UiFrameMetrics) {
    apply_terrain_forge_theme(ui.ctx());
    draw_studio_ui(ui, state, session)
}
