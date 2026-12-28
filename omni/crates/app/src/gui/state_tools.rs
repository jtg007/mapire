//! Extracted `EditorUiState` tool, grid, view, overlay, and preset helper methods
//! so `state.rs` stays comfortably below the 600-line ceiling.

use omni_session::{BuildRecipeKind, NativeCompileProfile, PlayRequest};

use crate::gui::i18n::UiStrings;
use crate::gui::state::{
    BlockShapePreset, DisplayMode, DockTab, EditMode, EditorUiState, GRID_SIZES, ToolKind,
};

impl EditorUiState {
    pub fn strings(&self) -> UiStrings {
        UiStrings::for_lang(self.lang)
    }

    pub fn grid_finer(&mut self) {
        if let Some(&prev) = GRID_SIZES.iter().rev().find(|&&g| g < self.grid_size) {
            self.grid_size = prev;
        }
    }

    pub fn grid_coarser(&mut self) {
        if let Some(&next) = GRID_SIZES.iter().find(|&&g| g > self.grid_size) {
            self.grid_size = next;
        }
    }

    pub fn toggle_tool_brushes(&mut self) {
        self.show_tool_brushes = !self.show_tool_brushes;
    }

    pub fn cycle_display_mode(&mut self) {
        self.display_mode = match self.display_mode {
            DisplayMode::Textured => DisplayMode::Shaded,
            DisplayMode::Shaded => DisplayMode::Wireframe,
            DisplayMode::Wireframe => DisplayMode::Textured,
        };
    }

    pub fn toggle_quad_view(&mut self) {
        self.quad_view = !self.quad_view;
    }

    /// Toggles cleanly between `3D View` and `4 Views`:
    /// - Leaving `4 Views` always returns to `Perspective3D`.
    /// - From a maximized 2D single view (`Top`/`Front`/`Side`), returns directly to `Perspective3D`.
    /// - From `3D View`, opens `4 Views`.
    pub fn toggle_quad_or_return_3d(&mut self) {
        if self.quad_view {
            self.quad_view = false;
            self.active_pane = crate::gui::state::PaneKind::Perspective3D;
        } else if self.active_pane != crate::gui::state::PaneKind::Perspective3D {
            self.active_pane = crate::gui::state::PaneKind::Perspective3D;
        } else {
            self.quad_view = true;
        }
    }

    pub fn toggle_lang(&mut self) {
        self.lang = self.lang.toggle();
    }

    pub fn close_overlays(&mut self) {
        self.settings.open = false;
        self.starter.open = false;
        self.show_project_popover = false;
        self.show_search = false;
        self.search_focus_pending = false;
        self.show_cheatsheet = false;
        self.show_about_card = false;
        self.show_agent_popover = false;
        self.show_guardian_popover = false;
        self.show_compile_popover = false;
        self.show_tie_entity_popover = false;
        self.show_brush_ops_popover = false;
        self.show_arch_shapes_popover = false;
        self.pending_discard = None;
        self.face_edit.close_overlay();
        self.inspector_42a.close_overlay();
        self.studio_42b.close_overlay();
        self.studio_43a.close_overlay();
    }

    /// Clears transient sub-element vertex/edge selections (after mode/selection/deform changes).
    pub fn clear_sub_selection(&mut self) {
        self.selected_sub_vertex = None;
        self.selected_sub_edge = None;
    }

    /// Follows a nudged vertex or edge so it stays selected.
    pub(crate) fn shift_sub_selection(&mut self, delta: glam::DVec3) {
        for (_, points) in [&mut self.selected_sub_vertex, &mut self.selected_sub_edge]
            .into_iter()
            .flatten()
        {
            for point in points {
                *point += delta;
            }
        }
    }

    /// Opens the `Decals` tab of the Entity tool for overlays or decals.
    pub(crate) fn start_image_placement(&mut self, decal: bool) {
        use omni_session::SurfaceImageKind;
        self.placement_kind = crate::gui::state::PlacementKind::Images;
        self.surface_images.kind = if decal {
            SurfaceImageKind::Decal
        } else {
            SurfaceImageKind::Overlay
        };
        self.show_build_prefabs = false;
        self.activate_tool(ToolKind::Entity);
    }

    /// Builds a [`PlayRequest`] from the current Compile & Launch Popover settings.
    pub fn build_play_request(&self, launch: bool) -> PlayRequest {
        PlayRequest {
            profile: Some(self.compile_profile),
            lighting: self.compile_lighting.clone(),
            vbsp_only: self.compile_profile == NativeCompileProfile::VbspOnly,
            hotpatch_entities: false,
            cordon_only: self.compile_profile == NativeCompileProfile::CordonOnly,
            cordon_bounds: None,
            custom_flags: self.compile_custom_flags.clone(),
            auto_pak: self.compile_auto_pak,
            keep_projected_ground: false,
            deploy: true,
            launch,
            launch_options: self.launch_options.clone(),
            game_dir: None,
            compiler_dir: None,
        }
    }

    /// Switches the active primary tool and exits Face Mode when entering creation/analysis
    /// tools so mouse drags never remain trapped in single-face extrude mode.
    pub fn activate_tool(&mut self, kind: ToolKind) {
        self.tool = kind;
        if matches!(
            kind,
            ToolKind::Block
                | ToolKind::Entity
                | ToolKind::Measure
                | ToolKind::Terrain
                | ToolKind::Zones
                | ToolKind::Chalk
        ) {
            self.dock_tab = DockTab::Build;
            self.show_build_prefabs = false;
            self.edit_mode = EditMode::Object;
            self.selected_face = None;
            self.clear_sub_selection();
        }
    }

    /// Selects a `Block (B)` shape preset and loads its default height & thickness in Hammer Units.
    pub fn select_block_preset(&mut self, preset: BlockShapePreset) {
        self.block_preset = preset;
        let (h, t) = preset.default_dims();
        self.block_height_hu = h;
        self.block_thickness_hu = t;
    }

    /// Loads sensible per-shape defaults when switching parametric shape kind (`0..=4`).
    pub fn apply_arch_shape_defaults(&mut self, kind: u8) {
        self.arch_shape_kind = kind;
        match kind {
            0 => {
                self.arch_width_hu = 256.0;
                self.arch_length_hu = 64.0;
                self.arch_height_hu = 128.0;
                self.arch_rise_hu = 96.0;
                self.arch_thickness_hu = 24.0;
                self.arch_segments = 8;
            }
            1 => {
                self.arch_width_hu = 320.0;
                self.arch_length_hu = 320.0;
                self.arch_height_hu = 160.0;
                self.arch_rise_hu = 96.0;
                self.arch_thickness_hu = 24.0;
                self.arch_segments = 8;
            }
            2 => {
                self.arch_width_hu = 64.0;
                self.arch_height_hu = 128.0;
                self.arch_thickness_hu = 0.0;
                self.arch_segments = 12;
            }
            3 => {
                self.arch_width_hu = 128.0;
                self.arch_length_hu = 192.0;
                self.arch_height_hu = 96.0;
            }
            _ => {
                self.arch_width_hu = 128.0;
                self.arch_length_hu = 192.0;
                self.arch_height_hu = 128.0;
                self.arch_segments = 8;
            }
        }
    }

    /// Loads sensible per-recipe defaults when switching Empires build recipe.
    pub fn apply_recipe_defaults(&mut self, kind: BuildRecipeKind) {
        self.recipe_kind = kind;
        let (w, l, h) = match kind {
            BuildRecipeKind::SymmetricBridge => (320.0, 640.0, 96.0),
            BuildRecipeKind::SymmetricBunker => (384.0, 288.0, 144.0),
            BuildRecipeKind::RetainingWall => (512.0, 96.0, 160.0),
            BuildRecipeKind::MountainTunnelBlastGate => (320.0, 320.0, 256.0),
        };
        self.arch_width_hu = w;
        self.arch_length_hu = l;
        self.arch_height_hu = h;
    }
}
