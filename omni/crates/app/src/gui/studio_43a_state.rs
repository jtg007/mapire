//! Dedicated UI state and action enum for Paket 4.3a (`Paste Special`, `func_instance`,
//! User Prefabs, Camera Bookmarks, Z-Cutaway, RMB+Wheel Fly Speed, Context Menu, Keymap Profiles).

use std::path::PathBuf;
use std::time::Instant;

use omni_session::{ArrayCloneMode, InstanceFixupStyle, UserPrefabEntry};

use crate::gui::keymap_profiles::KeymapProfile;

pub const DEFAULT_FLY_SPEED_HU_S: f64 = 640.0;
pub const MIN_FLY_SPEED_HU_S: f64 = 64.0;
pub const MAX_FLY_SPEED_HU_S: f64 = 8192.0;

/// Active tab inside the inline `Paste Special` / Array-Cloner sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PasteSpecialTab {
    #[default]
    Linear,
    Radial,
    Grid,
    Spline,
}

/// Editable draft parameters for the non-modal `Paste Special` sheet.
#[derive(Debug, Clone, PartialEq)]
pub struct PasteSpecialDraft {
    pub tab: PasteSpecialTab,
    pub linear_count: u32,
    pub linear_offset: [f64; 3],
    pub linear_rot_step_deg: [f64; 3],
    pub radial_count: u32,
    pub radial_pivot: [f64; 3],
    pub radial_total_angle_deg: f64,
    pub radial_rotate_items: bool,
    pub radial_height_step_hu: f64,
    pub grid_counts: [u32; 3],
    pub grid_spacing: [f64; 3],
    pub spline_points: Vec<[f64; 3]>,
    pub spline_count: u32,
    pub spline_align_tangent: bool,
    pub auto_number_names: bool,
}

impl Default for PasteSpecialDraft {
    fn default() -> Self {
        Self {
            tab: PasteSpecialTab::Linear,
            linear_count: 3,
            linear_offset: [128.0, 0.0, 0.0],
            linear_rot_step_deg: [0.0, 0.0, 0.0],
            radial_count: 3,
            radial_pivot: [0.0, 0.0, 0.0],
            radial_total_angle_deg: 360.0,
            radial_rotate_items: true,
            radial_height_step_hu: 0.0,
            grid_counts: [2, 2, 1],
            grid_spacing: [128.0, 128.0, 128.0],
            spline_points: vec![[0.0, 0.0, 0.0], [256.0, 128.0, 0.0], [512.0, 0.0, 0.0]],
            spline_count: 4,
            spline_align_tangent: true,
            auto_number_names: true,
        }
    }
}

impl PasteSpecialDraft {
    /// Converts the active tab draft into an authoritative [`ArrayCloneMode`].
    pub fn to_clone_mode(&self) -> ArrayCloneMode {
        match self.tab {
            PasteSpecialTab::Linear => ArrayCloneMode::Linear {
                count: self.linear_count.clamp(1, 512),
                offset: self.linear_offset,
                rotation_step_deg: self.linear_rot_step_deg,
            },
            PasteSpecialTab::Radial => ArrayCloneMode::Radial {
                count: self.radial_count.clamp(1, 512),
                pivot: self.radial_pivot,
                total_angle_deg: self.radial_total_angle_deg,
                rotate_items: self.radial_rotate_items,
                height_step_hu: self.radial_height_step_hu,
            },
            PasteSpecialTab::Grid => ArrayCloneMode::Grid {
                counts: [
                    self.grid_counts[0].clamp(1, 64),
                    self.grid_counts[1].clamp(1, 64),
                    self.grid_counts[2].clamp(1, 64),
                ],
                spacing: self.grid_spacing,
            },
            PasteSpecialTab::Spline => ArrayCloneMode::Spline {
                control_points: self.spline_points.clone(),
                count: self.spline_count.clamp(1, 512),
                align_tangent: self.spline_align_tangent,
            },
        }
    }
}

/// Active mode for the non-modal inline Create Instance / Save Prefab prompt card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstancePromptMode {
    CreateInstance,
    SavePrefab,
}

/// Screen-space anchor of the non-modal short-RMB viewport context menu.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextMenuState {
    pub screen_pos: egui::Pos2,
}

/// All Paket 4.3a UI actions delegated through `UiAction::Action43a`.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction43a {
    SetKeymapProfile(KeymapProfile),
    OpenPasteSpecial,
    ApplyPasteSpecial,
    ClearZCutaway,
    SetZCutaway(Option<f64>),
    OpenInstancePrompt(InstancePromptMode),
    ConfirmCreateInstance,
    EnterInstanceEdit(String),
    ExitInstanceEdit { save: bool },
    CollapseInstance(String),
    ConfirmSavePrefab,
    PlaceUserPrefab(PathBuf),
    AddCameraBookmark,
    JumpCameraBookmark(usize),
    RemoveCameraBookmark(usize),
    RefreshUserPrefabs,
    CloseContextMenu,
}

/// Per-studio UI state for Paket 4.3a features.
#[derive(Debug, Clone)]
pub struct Studio43aState {
    pub keymap_profile: KeymapProfile,
    pub fly_speed_hu_s: f64,
    pub fly_speed_hud_until: Option<Instant>,
    pub rmb_flying: bool,
    /// Free looking without holding a mouse button.
    pub mouselook: bool,
    pub z_cutaway_max: Option<f64>,
    pub context_menu: Option<ContextMenuState>,
    pub paste_special_open: bool,
    pub paste_draft: PasteSpecialDraft,
    pub instance_prompt: Option<InstancePromptMode>,
    pub instance_name_draft: String,
    pub instance_fixup_draft: InstanceFixupStyle,
    pub bookmark_name_draft: String,
    pub instance_edge_cache: Vec<([f64; 3], [f64; 3])>,
    pub instance_edge_cache_key: Option<(u64, u64)>,
    pub user_prefabs_cache: Vec<UserPrefabEntry>,
    pub user_prefabs_cache_dir: Option<PathBuf>,
}

impl Default for Studio43aState {
    fn default() -> Self {
        Self {
            keymap_profile: KeymapProfile::Omni,
            fly_speed_hu_s: DEFAULT_FLY_SPEED_HU_S,
            fly_speed_hud_until: None,
            rmb_flying: false,
            mouselook: false,
            z_cutaway_max: None,
            context_menu: None,
            paste_special_open: false,
            paste_draft: PasteSpecialDraft::default(),
            instance_prompt: None,
            instance_name_draft: String::new(),
            instance_fixup_draft: InstanceFixupStyle::Prefix,
            bookmark_name_draft: String::new(),
            instance_edge_cache: Vec::new(),
            instance_edge_cache_key: None,
            user_prefabs_cache: Vec::new(),
            user_prefabs_cache_dir: None,
        }
    }
}

impl Studio43aState {
    /// Resets per-document state when opening or creating a map (preserves keymap & fly speed).
    pub fn reset_session(&mut self) {
        self.z_cutaway_max = None;
        self.context_menu = None;
        self.paste_special_open = false;
        self.instance_prompt = None;
        self.instance_name_draft.clear();
        self.bookmark_name_draft.clear();
        self.instance_edge_cache.clear();
        self.instance_edge_cache_key = None;
        self.user_prefabs_cache.clear();
        self.user_prefabs_cache_dir = None;
        self.fly_speed_hud_until = None;
        self.rmb_flying = false;
        self.mouselook = false;
    }

    /// Invalidates cached user prefabs so the next frame reloads the folder once.
    pub fn invalidate_user_prefabs_cache(&mut self) {
        self.user_prefabs_cache_dir = None;
    }

    /// Returns cached user prefabs, reading `<base>/prefabs/` only when `base_dir` changes or
    /// after explicit invalidation (zero per-frame disk I/O).
    pub fn user_prefabs_cached(&mut self, session: &omni_session::Session) -> &[UserPrefabEntry] {
        let base_dir = session.resolve_instance_base_dir();
        if self.user_prefabs_cache_dir.as_deref() != Some(base_dir.as_path()) {
            self.user_prefabs_cache = session.list_user_prefabs(None);
            self.user_prefabs_cache_dir = Some(base_dir);
        }
        &self.user_prefabs_cache
    }

    /// Closes transient inline 4.3a overlays (called on `Esc`).
    pub fn close_overlay(&mut self) {
        self.context_menu = None;
        self.paste_special_open = false;
        self.instance_prompt = None;
    }

    /// Returns `true` when any dismissible 4.3a inline overlay is open.
    pub const fn has_active_overlay(&self) -> bool {
        self.context_menu.is_some() || self.paste_special_open || self.instance_prompt.is_some()
    }
}
