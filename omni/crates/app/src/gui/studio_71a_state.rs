//! Paket 7.1a UI state, actions, worker status, and `Ctrl+K` Quick Search integration for the
//! non-modal "Assets, .mprefab & PBR" studio sheet.

use std::path::PathBuf;

use omni_session::{
    BlockoutSealerMode, BrushBumpMode, ColorLutPreset, CompiledAndStagedGlb,
    DEFAULT_VIS_SEALER_INSET_HU, GlbCollisionMode, GlbInspectionReport, GlbScalePreset,
    MprefabLibraryEntry, PropperCollisionMode, SecretShaderKind, StaleMprefabHit,
};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed through `studio_61a_state.rs` so `quick_search.rs`
/// and `overlays.rs` stay untouched.
pub const SEARCH_TOGGLE_ASSETS_71A_SHEET_ID: &str = "__omni_71a:toggle_assets_sheet";
pub const SEARCH_OPEN_GLB_TAB_ID: &str = "__omni_71a:open_glb_tab";
pub const SEARCH_OPEN_PBR_TAB_ID: &str = "__omni_71a:open_pbr_tab";
pub const SEARCH_OPEN_BAKE_SCALE_TAB_ID: &str = "__omni_71b:open_bake_scale_tab";
pub const SEARCH_OPEN_TRUE_SCALE_TAB_ID: &str = "__omni_71b:open_true_scale_tab";

const DEFAULT_PROPPER_NAME: &str = "propper_arch_01";
const DEFAULT_PROPPER_SURFACEPROP: &str = "concrete";
const DEFAULT_SCALE_TARGET: f64 = 1.25;

/// Active tab inside the non-modal "Assets, .mprefab & PBR" floating sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Assets71aTab {
    #[default]
    MprefabSealer,
    GlbStudioMdl,
    PbrBrush,
    BakeScale,
}

/// Texture input slot for the PBR & `$ssbump` brush material importer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PbrMapSlot {
    Albedo,
    Height,
    Normal,
    Roughness,
    Ao,
}

/// `Copy` scale preset selector for `.glb` inspection & StudioMDL compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlbScaleChoice {
    Source52,
    #[default]
    Metric,
    Grid48,
    Grid64,
    Hu,
}

impl GlbScaleChoice {
    /// Converts this UI chip choice into the domain [`GlbScalePreset`].
    pub const fn to_preset(self) -> GlbScalePreset {
        match self {
            Self::Source52 => GlbScalePreset::Source52,
            Self::Metric => GlbScalePreset::Metric,
            Self::Grid48 => GlbScalePreset::Grid48,
            Self::Grid64 => GlbScalePreset::Grid64,
            Self::Hu => GlbScalePreset::Hu,
        }
    }
}

/// Lifecycle state for off-thread 7.1a scans, `.mprefab` staging, StudioMDL, and PBR builds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Assets71aWorkerStatus {
    #[default]
    Idle,
    Running {
        label_de: String,
        label_en: String,
    },
    Done {
        msg_de: String,
        msg_en: String,
    },
    Error(String),
}

/// Actions emitted by the Build dock card, the 7.1a floating sheet, and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction71a {
    ToggleAssets71aSheet,
    OpenAssets71aTab(Assets71aTab),
    BrowseMprefabDir,
    ScanMprefabLibrary,
    SelectMprefab(usize),
    PlaceSelectedMprefab,
    HotReloadSelectedMprefab,
    HotReloadAllStale,
    ReplaceSelectedBlockout,
    ExportSelectedBlockoutGlb,
    BrowseGlbFile,
    InspectGlb,
    CompileGlbToMprefab,
    PlaceCompiledGlb,
    BrowsePbrMap(PbrMapSlot),
    BuildPbrBrushMaterial,
    ApplyPbrMaterialToSelection,
    BakeSelectedBrushesToProp,
    UnbakeSelectedPropToBrushes,
    BakeSelectedPropTrueScale,
    ResetSelectedPropScale,
    BakeAllScaledProps,
    GenerateSecretLutPreset,
    GenerateSecretShaderPreset,
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone)]
pub struct Assets71aState {
    pub open: bool,
    pub tab: Assets71aTab,
    pub status: Assets71aWorkerStatus,
    pub thumb_cache_epoch: u64,
    pub initial_scan_done: bool,
    pub custom_library_dir: Option<PathBuf>,
    pub library_entries: Vec<MprefabLibraryEntry>,
    pub stale_hits: Vec<StaleMprefabHit>,
    pub selected_mprefab: Option<usize>,
    pub sealer_mode: BlockoutSealerMode,
    pub sealer_inset_hu: f64,
    pub place_yaw_deg: f64,
    pub place_scale: f64,
    pub last_exported_glb: Option<PathBuf>,
    pub studiomdl_label: Option<String>,
    pub studiomdl_checked: bool,
    pub glb_path: Option<PathBuf>,
    pub glb_scale: GlbScaleChoice,
    pub glb_collision_mode: GlbCollisionMode,
    pub glb_surfaceprop: String,
    pub glb_max_texture_px: u32,
    pub glb_asset_id_override: String,
    pub glb_inspection: Option<GlbInspectionReport>,
    pub last_compiled_glb: Option<CompiledAndStagedGlb>,
    pub pbr_slug: String,
    pub pbr_bump_mode: BrushBumpMode,
    pub pbr_max_res: u32,
    pub pbr_bump_scale: f32,
    pub pbr_surfaceprop: String,
    pub pbr_invert_normal_green: bool,
    pub pbr_albedo_path: Option<PathBuf>,
    pub pbr_height_path: Option<PathBuf>,
    pub pbr_normal_path: Option<PathBuf>,
    pub pbr_roughness_path: Option<PathBuf>,
    pub pbr_ao_path: Option<PathBuf>,
    pub last_built_pbr_material: Option<String>,
    pub propper_name: String,
    pub propper_surfaceprop: String,
    pub propper_collision_mode: PropperCollisionMode,
    pub last_propper_model: Option<String>,
    pub scale_target: f64,
    pub last_scaled_model: Option<String>,
    pub secret_lut_preset: ColorLutPreset,
    pub secret_shader_kind: SecretShaderKind,
}

impl Default for Assets71aState {
    fn default() -> Self {
        Self {
            open: false,
            tab: Assets71aTab::MprefabSealer,
            status: Assets71aWorkerStatus::Idle,
            thumb_cache_epoch: 0,
            initial_scan_done: false,
            custom_library_dir: None,
            library_entries: Vec::new(),
            stale_hits: Vec::new(),
            selected_mprefab: None,
            sealer_mode: BlockoutSealerMode::WorldspawnVisNodraw,
            sealer_inset_hu: DEFAULT_VIS_SEALER_INSET_HU,
            place_yaw_deg: 0.0,
            place_scale: 1.0,
            last_exported_glb: None,
            studiomdl_label: None,
            studiomdl_checked: false,
            glb_path: None,
            glb_scale: GlbScaleChoice::Metric,
            glb_collision_mode: GlbCollisionMode::Auto,
            glb_surfaceprop: "concrete".to_owned(),
            glb_max_texture_px: 1024,
            glb_asset_id_override: String::new(),
            glb_inspection: None,
            last_compiled_glb: None,
            pbr_slug: "concrete_pbr_01".to_owned(),
            pbr_bump_mode: BrushBumpMode::ValveSsbump,
            pbr_max_res: 1024,
            pbr_bump_scale: 2.5,
            pbr_surfaceprop: "concrete".to_owned(),
            pbr_invert_normal_green: true,
            pbr_albedo_path: None,
            pbr_height_path: None,
            pbr_normal_path: None,
            pbr_roughness_path: None,
            pbr_ao_path: None,
            last_built_pbr_material: None,
            propper_name: DEFAULT_PROPPER_NAME.to_owned(),
            propper_surfaceprop: DEFAULT_PROPPER_SURFACEPROP.to_owned(),
            propper_collision_mode: PropperCollisionMode::PerBrushConvexHulls,
            last_propper_model: None,
            scale_target: DEFAULT_SCALE_TARGET,
            last_scaled_model: None,
            secret_lut_preset: ColorLutPreset::SolDesert,
            secret_shader_kind: SecretShaderKind::EnergyConduitScroll,
        }
    }
}

impl Assets71aState {
    /// Resets transient sheet state, stale markers, inspection results, and status on New/Open.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.tab = Assets71aTab::MprefabSealer;
        self.status = Assets71aWorkerStatus::Idle;
        self.initial_scan_done = false;
        self.stale_hits.clear();
        self.last_exported_glb = None;
        self.glb_inspection = None;
        self.last_compiled_glb = None;
        self.last_built_pbr_material = None;
        self.propper_name = DEFAULT_PROPPER_NAME.to_owned();
        self.propper_surfaceprop = DEFAULT_PROPPER_SURFACEPROP.to_owned();
        self.propper_collision_mode = PropperCollisionMode::PerBrushConvexHulls;
        self.last_propper_model = None;
        self.scale_target = DEFAULT_SCALE_TARGET;
        self.last_scaled_model = None;
    }

    /// Returns the stale-instance hit for `asset_id` when the on-disk bundle differs.
    pub fn stale_hit_for(&self, asset_id: &str) -> Option<&StaleMprefabHit> {
        self.stale_hits
            .iter()
            .find(|h| h.asset_id.eq_ignore_ascii_case(asset_id))
    }

    /// Returns the currently selected `.mprefab` library entry, if any.
    pub fn selected_entry(&self) -> Option<&MprefabLibraryEntry> {
        self.selected_mprefab
            .and_then(|idx| self.library_entries.get(idx))
    }

    /// Stores a chosen image path inside the matching PBR map slot.
    pub fn set_pbr_map_path(&mut self, slot: PbrMapSlot, path: PathBuf) {
        match slot {
            PbrMapSlot::Albedo => self.pbr_albedo_path = Some(path),
            PbrMapSlot::Height => self.pbr_height_path = Some(path),
            PbrMapSlot::Normal => self.pbr_normal_path = Some(path),
            PbrMapSlot::Roughness => self.pbr_roughness_path = Some(path),
            PbrMapSlot::Ao => self.pbr_ao_path = Some(path),
        }
    }

    /// Returns the configured path for `slot`.
    pub fn pbr_map_path(&self, slot: PbrMapSlot) -> Option<&PathBuf> {
        match slot {
            PbrMapSlot::Albedo => self.pbr_albedo_path.as_ref(),
            PbrMapSlot::Height => self.pbr_height_path.as_ref(),
            PbrMapSlot::Normal => self.pbr_normal_path.as_ref(),
            PbrMapSlot::Roughness => self.pbr_roughness_path.as_ref(),
            PbrMapSlot::Ao => self.pbr_ao_path.as_ref(),
        }
    }
}

/// Appends the 3 Paket 7.1a `Ctrl+K` Quick Search hits in DE and EN.
pub fn push_71a_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de {
                "Eigene Modelle & Texturen"
            } else {
                "Own Models & Textures"
            },
            if de {
                "Bibliothek, VIS-Sealer & Hot-Reload"
            } else {
                "Library, VIS sealer & hot-reload"
            },
            "asset mprefab prefab sealer nodraw hot reload hotreload blockout",
            SEARCH_TOGGLE_ASSETS_71A_SHEET_ID,
        ),
        (
            if de {
                ".glb zu .mprefab (StudioMDL)"
            } else {
                ".glb to .mprefab (StudioMDL)"
            },
            if de {
                "VPhysics prüfen & kompilieren"
            } else {
                "Inspect VPhysics & compile"
            },
            "glb gltf studiomdl ucx vphysics phy compile model",
            SEARCH_OPEN_GLB_TAB_ID,
        ),
        (
            if de {
                "PBR & $ssbump Textur-Importer"
            } else {
                "PBR & $ssbump Material Importer"
            },
            if de {
                "Valve 3-Basis LightmappedGeneric VTF"
            } else {
                "Valve 3-basis LightmappedGeneric VTF"
            },
            "pbr ssbump bump normalmap vtf vmt albedo roughness ao omni_pbr",
            SEARCH_OPEN_PBR_TAB_ID,
        ),
        (
            if de {
                "Brushes -> prop_static backen (Propper++ & Scale)"
            } else {
                "Bake Brushes to prop_static (Propper++ & Scale)"
            },
            if de {
                "Propper++ 0 Edicts, editierbar & Unbake"
            } else {
                "Propper++ 0 edicts, editable & unbake"
            },
            "propper brush bake prop_static unbake scale rebake",
            SEARCH_OPEN_BAKE_SCALE_TAB_ID,
        ),
        (
            "True-Scale .mdl/.phy Rebake (Stock VPK & Custom)",
            if de {
                "Uniformes 1:1 prop_static backen & Reset"
            } else {
                "Bake uniform 1:1 prop_static & reset"
            },
            "true-scale truescale modelscale uniformscale rebake mdl phy stock vpk",
            SEARCH_OPEN_TRUE_SCALE_TAB_ID,
        ),
    ];
    for (lbl, det, kw, sentinel_id) in entries {
        if q.is_empty() || lbl.to_lowercase().contains(q) || kw.contains(q) {
            hits.push(SearchHit {
                category: if de { "Aktion" } else { "Action" },
                label: lbl.to_owned(),
                detail: det.to_owned(),
                target_id: Some(sentinel_id.to_owned()),
                preset: None,
                command: None,
                tool: None,
            });
        }
    }
}

/// Resolves a `__omni_71a:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action71a_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_TOGGLE_ASSETS_71A_SHEET_ID => {
            Some(UiAction::Action71a(UiAction71a::ToggleAssets71aSheet))
        }
        SEARCH_OPEN_GLB_TAB_ID => Some(UiAction::Action71a(UiAction71a::OpenAssets71aTab(
            Assets71aTab::GlbStudioMdl,
        ))),
        SEARCH_OPEN_PBR_TAB_ID => Some(UiAction::Action71a(UiAction71a::OpenAssets71aTab(
            Assets71aTab::PbrBrush,
        ))),
        SEARCH_OPEN_BAKE_SCALE_TAB_ID | SEARCH_OPEN_TRUE_SCALE_TAB_ID => Some(UiAction::Action71a(
            UiAction71a::OpenAssets71aTab(Assets71aTab::BakeScale),
        )),
        _ => None,
    }
}
