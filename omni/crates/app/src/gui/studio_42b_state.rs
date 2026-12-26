//! Dedicated UI state and action enum for Paket 4.2b (Entity I/O Editor, Empires Logic
//! Simulator, Hammer/Empires Visgroups, Draggable Cordon Box, `.prt` Portals, and Hotpatch).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use glam::DVec3;
use omni_session::{IoConnection, IoSimResult, Map, PopulationPreset, Session};

pub use crate::gui::visgroup_classify::{AutoVisgroupKind, compute_visgroup_hidden_ids};

/// Sub-tab selector inside the Left Dock `Scene` tab (`0` new rest controls).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneSubTab {
    #[default]
    Outliner,
    Visgroups,
}

/// Active tab inside the non-modal inline I/O Editor & Simulator sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoEditorTab {
    #[default]
    Connections,
    Simulator,
}

/// Editable string-backed draft row representing one Source `IoConnection`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoDraftRow {
    pub output: String,
    pub target: String,
    pub input: String,
    pub parameter: String,
    pub delay_text: String,
    pub refire_text: String,
}

impl Default for IoDraftRow {
    fn default() -> Self {
        Self {
            output: String::new(),
            target: String::new(),
            input: String::new(),
            parameter: String::new(),
            delay_text: "0".to_owned(),
            refire_text: "-1".to_owned(),
        }
    }
}

impl IoDraftRow {
    pub fn from_connection(conn: &IoConnection) -> Self {
        Self {
            output: conn.output.clone(),
            target: conn.target.clone(),
            input: conn.input.clone(),
            parameter: conn.parameter.clone(),
            delay_text: format_delay(conn.delay),
            refire_text: conn.refire_count.to_string(),
        }
    }

    pub fn to_connection(&self) -> Result<IoConnection, String> {
        let output = self.output.trim();
        let target = self.target.trim();
        let input = self.input.trim();
        if output.is_empty() || target.is_empty() || input.is_empty() {
            return Err("Output, Target, and Input are required".to_owned());
        }
        let delay = self
            .delay_text
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("Invalid delay: {}", self.delay_text))?;
        if !delay.is_finite() || delay < 0.0 {
            return Err("Delay must be finite and >= 0".to_owned());
        }
        let refire_count = self
            .refire_text
            .trim()
            .parse::<i32>()
            .map_err(|_| format!("Invalid refire count: {}", self.refire_text))?;
        Ok(IoConnection {
            output: output.to_owned(),
            target: target.to_owned(),
            input: input.to_owned(),
            parameter: self.parameter.clone(),
            delay,
            refire_count,
        })
    }
}

fn format_delay(delay: f64) -> String {
    if (delay - delay.round()).abs() < 1e-6 {
        format!("{:.0}", delay)
    } else {
        let s = format!("{delay:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Active 3D viewport pipette target inside the I/O Editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoPipetteMode {
    EditingRow(usize),
    NewRow,
}

/// Transient drag state while dragging one of the 6 Cordon Box face handles (`0..6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CordonDragState {
    pub handle: usize,
    pub preview_bounds: ([f64; 3], [f64; 3]),
    pub start_bounds: ([f64; 3], [f64; 3]),
    pub start_world: DVec3,
    pub drag_plane_normal: DVec3,
}

/// Persistent UI state for the Empires Logic Simulator tab.
#[derive(Debug, Clone)]
pub struct SimUiState {
    pub population_preset: PopulationPreset,
    pub nf_resources: f64,
    pub be_resources: f64,
    pub nf_tickets: i32,
    pub be_tickets: i32,
    pub trigger_target: String,
    pub trigger_output: String,
    pub max_time_s: f64,
    pub last_result: Option<IoSimResult>,
}

impl Default for SimUiState {
    fn default() -> Self {
        Self {
            population_preset: PopulationPreset::Mid32,
            nf_resources: 500.0,
            be_resources: 500.0,
            nf_tickets: 250,
            be_tickets: 250,
            trigger_target: String::new(),
            trigger_output: String::new(),
            max_time_s: 10.0,
            last_result: None,
        }
    }
}

/// Cohesive action enum for Paket 4.2b so `chrome.rs` grows by only 1 variant (`Action42b`).
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction42b {
    OpenIoEditor,
    OpenIoSimulator,
    ToggleIoEditor,
    CloseIoEditor,
    StartIoPipette(IoPipetteMode),
    CancelIoPipette,
    CommitIoConnections {
        target: String,
        connections: Vec<IoConnection>,
    },
    DeleteIoConnection {
        target: String,
        index: usize,
    },
    RunIoSimulation,
    ToggleAutoVisgroup(AutoVisgroupKind),
    ToggleUserVisgroup(u32),
    CreateVisgroup {
        name: String,
    },
    RenameVisgroup {
        id: u32,
        name: String,
    },
    DeleteVisgroup(u32),
    AssignSelectionToVisgroup(u32),
    RemoveSelectionFromVisgroup(u32),
    SetCordonActive(bool),
    ToggleCordonEditMode,
    CommitCordonBounds {
        active: bool,
        min: [f64; 3],
        max: [f64; 3],
    },
    ToggleShowPortals,
    LoadPortalsFile,
    LoadPortalsFromPath(PathBuf),
    HotpatchEntities,
}

/// All Paket 4.2b transient UI state kept outside `state.rs` to stay strictly `<= 600` lines.
#[derive(Debug, Clone, Default)]
pub struct Studio42bState {
    pub io_editor_open: bool,
    pub io_editor_tab: IoEditorTab,
    pub show_io_arrows: bool,
    pub io_pipette: Option<IoPipetteMode>,
    pub io_drafts: Vec<IoDraftRow>,
    pub io_draft_entity: Option<String>,
    pub io_draft_rev: u64,
    pub new_io_row: IoDraftRow,
    pub sim: SimUiState,
    pub scene_sub_tab: SceneSubTab,
    pub hidden_auto_visgroups: BTreeSet<AutoVisgroupKind>,
    pub hidden_user_visgroups: BTreeSet<u32>,
    pub visgroup_toggle_gen: u64,
    visgroup_cache_key: Option<(u64, u64)>,
    visgroup_hidden_cache: BTreeSet<String>,
    visgroup_counts_rev: Option<u64>,
    cached_auto_counts: BTreeMap<AutoVisgroupKind, usize>,
    cached_user_counts: BTreeMap<u32, usize>,
    pub new_visgroup_name: String,
    pub rename_visgroup_id: Option<u32>,
    pub rename_visgroup_draft: String,
    pub cordon_edit_mode: bool,
    pub cordon_drag: Option<CordonDragState>,
    pub show_portals: bool,
    pub portal_edge_cache: Vec<([f64; 3], [f64; 3])>,
    pub portal_cache_gen: Option<u64>,
    pub diagnostics_61a: crate::gui::studio_61a_state::Diagnostics61aState,
    pub empires_61b: crate::gui::studio_61b_state::Empires61bState,
    pub tactics_62: crate::gui::studio_62_state::Studio62State,
    pub release_63a: crate::gui::studio_63a_state::Release63aState,
    pub world_63b: crate::gui::studio_63b_state::World63bState,
    pub assets_71a: crate::gui::studio_71a_state::Assets71aState,
    pub playtest_72: crate::gui::studio_72_state::Studio72State,
    pub rescue_73: crate::gui::studio_73_state::Rescue73State,
    pub opt: crate::gui::studio_opt_state::StudioOptState,
}

impl Studio42bState {
    pub fn has_active_overlay(&self) -> bool {
        self.io_editor_open
            || self.io_pipette.is_some()
            || self.cordon_drag.is_some()
            || self.opt.draw_mode.is_some()
    }

    pub fn close_overlay(&mut self) {
        self.io_editor_open = false;
        self.io_pipette = None;
        self.cordon_drag = None;
        self.opt.close_overlay();
    }

    pub fn reset_session(&mut self) {
        self.io_editor_open = false;
        self.io_editor_tab = IoEditorTab::Connections;
        self.io_pipette = None;
        self.io_drafts.clear();
        self.io_draft_entity = None;
        self.io_draft_rev = 0;
        self.new_io_row = IoDraftRow::default();
        self.sim.last_result = None;
        self.hidden_auto_visgroups.clear();
        self.hidden_user_visgroups.clear();
        self.visgroup_toggle_gen = self.visgroup_toggle_gen.wrapping_add(1);
        self.visgroup_cache_key = None;
        self.visgroup_hidden_cache.clear();
        self.visgroup_counts_rev = None;
        self.cached_auto_counts.clear();
        self.cached_user_counts.clear();
        self.new_visgroup_name.clear();
        self.rename_visgroup_id = None;
        self.rename_visgroup_draft.clear();
        self.cordon_edit_mode = false;
        self.cordon_drag = None;
        self.portal_edge_cache.clear();
        self.portal_cache_gen = None;
        self.tactics_62.reset_session();
        self.release_63a.reset_session();
        self.world_63b.reset_session();
        self.assets_71a.reset_session();
        self.playtest_72.reset_session();
        self.rescue_73.reset_session();
        self.opt.reset_session();
    }

    pub fn bump_visgroup_gen(&mut self) {
        self.visgroup_toggle_gen = self.visgroup_toggle_gen.wrapping_add(1);
        self.visgroup_cache_key = None;
    }

    /// Returns the revision+generation-cached set of IDs hidden by Auto- and User-Visgroups.
    pub fn refresh_visgroup_hidden_ids(&mut self, map: &Map, revision: u64) -> &BTreeSet<String> {
        let key = (revision, self.visgroup_toggle_gen);
        if self.visgroup_cache_key != Some(key) {
            self.visgroup_hidden_cache = compute_visgroup_hidden_ids(
                map,
                &self.hidden_auto_visgroups,
                &self.hidden_user_visgroups,
            );
            self.visgroup_cache_key = Some(key);
        }
        &self.visgroup_hidden_cache
    }

    /// Reads the last cached visgroup-hidden IDs without mutating cache state.
    pub fn cached_visgroup_hidden_ids(&self) -> &BTreeSet<String> {
        &self.visgroup_hidden_cache
    }

    /// Returns revision-cached `(auto_counts, user_counts)` so the Visgroups panel never rescans
    /// unchanged maps every frame.
    pub fn refresh_visgroup_counts(
        &mut self,
        map: &Map,
        revision: u64,
    ) -> (&BTreeMap<AutoVisgroupKind, usize>, &BTreeMap<u32, usize>) {
        if self.visgroup_counts_rev != Some(revision) {
            self.cached_auto_counts = crate::gui::visgroup_classify::count_auto_visgroups(map);
            self.cached_user_counts = crate::gui::visgroup_classify::count_user_visgroups(map);
            self.visgroup_counts_rev = Some(revision);
        }
        (&self.cached_auto_counts, &self.cached_user_counts)
    }
}

/// Computes the union of `session.hidden_ids()` and cached Auto-/User-Visgroup hidden IDs.
pub(crate) fn effective_hidden_ids(
    session: &Session,
    studio_42b: &Studio42bState,
) -> BTreeSet<String> {
    let vg = studio_42b.cached_visgroup_hidden_ids();
    if vg.is_empty() {
        return session.hidden_ids().clone();
    }
    let mut union = session.hidden_ids().clone();
    union.extend(vg.iter().cloned());
    union
}
