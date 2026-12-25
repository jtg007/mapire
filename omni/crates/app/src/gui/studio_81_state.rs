//! Paket 8.1 UI state, actions, palette constants, and `Ctrl+K` Quick Search integration
//! for 3D-Chalk (`M`) annotations and translucent Agent Ghost Previews.

use omni_session::{ChalkKind, DEFAULT_HUMAN_CHALK_COLOR};

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values routed via `studio_61a_state.rs` so `quick_search.rs`
/// stays comfortably below the 600-line ceiling.
pub const SEARCH_TOGGLE_CHALK_81_ID: &str = "__omni_81:toggle_chalk";
pub const SEARCH_TOGGLE_GHOST_MODE_81_ID: &str = "__omni_81:toggle_ghost_mode";
pub const SEARCH_ACCEPT_GHOST_81_ID: &str = "__omni_81:accept_ghost";
pub const SEARCH_DISCARD_GHOST_81_ID: &str = "__omni_81:discard_ghost";

/// Four high-contrast 3D-Chalk swatch colors: Amber, Cyan, Magenta, Red.
pub const CHALK_PALETTE: [[f32; 4]; 4] = [
    DEFAULT_HUMAN_CHALK_COLOR, // 0: Amber  #FFD140
    [0.22, 0.74, 0.97, 1.0],   // 1: Cyan   #38BDF8
    [0.96, 0.45, 0.71, 1.0],   // 2: Magenta #F472B6
    [0.97, 0.44, 0.44, 1.0],   // 3: Red    #F87171
];

/// Localized swatch names matching [`CHALK_PALETTE`].
pub const fn chalk_color_name(idx: usize, de: bool) -> &'static str {
    match (idx % CHALK_PALETTE.len(), de) {
        (0, true) => "Bernstein",
        (0, false) => "Amber",
        (1, _) => "Cyan",
        (2, _) => "Magenta",
        (_, true) => "Rot",
        (_, false) => "Red",
    }
}

/// Interactive state for the `M` 3D-Chalk annotation tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ChalkToolState {
    pub kind: ChalkKind,
    pub color_idx: usize,
    pub label_draft: String,
    pub drag_start: Option<[f64; 3]>,
    pub drag_current: Option<[f64; 3]>,
    pub hovered_world: Option<[f64; 3]>,
}

impl Default for ChalkToolState {
    fn default() -> Self {
        Self {
            kind: ChalkKind::Pin,
            color_idx: 0,
            label_draft: String::new(),
            drag_start: None,
            drag_current: None,
            hovered_world: None,
        }
    }
}

impl ChalkToolState {
    /// Returns the active RGBA swatch color clamped to [`CHALK_PALETTE`].
    pub const fn active_color(&self) -> [f32; 4] {
        CHALK_PALETTE[self.color_idx % CHALK_PALETTE.len()]
    }

    /// Clears any in-progress Box/Arrow drag preview.
    pub fn clear_drag(&mut self) -> bool {
        let had = self.drag_start.take().is_some();
        self.drag_current = None;
        had
    }

    /// Resets transient hover and drag coordinates on map reload.
    pub fn reset_session(&mut self) {
        self.drag_start = None;
        self.drag_current = None;
        self.hovered_world = None;
    }
}

/// Cohesive action enum for Paket 8.1 so `chrome.rs` grows by only one variant (`Action81`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction81 {
    ToggleChalkTool,
    ClearChalk,
    DeleteChalk(String),
    FocusChalk(String),
    ToggleGhostPreviewMode,
    AcceptGhostPreview,
    DiscardGhostPreview,
}

/// Appends the four Paket 8.1 `Ctrl+K` Quick Search entries in DE and EN.
pub fn push_81_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de { "3D-Kreide (M)" } else { "3D Chalk (M)" },
            if de {
                "Punkt, Box & Pfeil"
            } else {
                "Pin, Box & Arrow"
            },
            "3d kreide chalk marker pin punkt box pfeil arrow notiz annotation m",
            SEARCH_TOGGLE_CHALK_81_ID,
        ),
        (
            if de {
                "Agent-Geistervorschau umschalten"
            } else {
                "Toggle Agent Ghost Preview"
            },
            if de {
                "Vor Übernahme prüfen"
            } else {
                "Stage before apply"
            },
            "agent geistervorschau ghost preview mode vorschau umschalten toggle",
            SEARCH_TOGGLE_GHOST_MODE_81_ID,
        ),
        (
            if de {
                "Agent-Vorschau übernehmen"
            } else {
                "Accept Agent Preview"
            },
            if de { "1 Undo-Schritt" } else { "1 Undo step" },
            "agent vorschau übernehmen uebernehmen accept ghost preview commit",
            SEARCH_ACCEPT_GHOST_81_ID,
        ),
        (
            if de {
                "Agent-Vorschau verwerfen"
            } else {
                "Discard Agent Preview"
            },
            if de {
                "Karte unverändert"
            } else {
                "Leave map unchanged"
            },
            "agent vorschau verwerfen discard ghost preview cancel abbrechen",
            SEARCH_DISCARD_GHOST_81_ID,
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

/// Resolves a `__omni_81:*` Quick Search sentinel ID into a [`UiAction`].
pub fn action81_from_search_id(id: &str) -> Option<UiAction> {
    match id {
        SEARCH_TOGGLE_CHALK_81_ID => Some(UiAction::Action81(UiAction81::ToggleChalkTool)),
        SEARCH_TOGGLE_GHOST_MODE_81_ID => {
            Some(UiAction::Action81(UiAction81::ToggleGhostPreviewMode))
        }
        SEARCH_ACCEPT_GHOST_81_ID => Some(UiAction::Action81(UiAction81::AcceptGhostPreview)),
        SEARCH_DISCARD_GHOST_81_ID => Some(UiAction::Action81(UiAction81::DiscardGhostPreview)),
        _ => None,
    }
}
