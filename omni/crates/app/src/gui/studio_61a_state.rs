//! Paket 6.1a UI state, actions, and `Ctrl+K` Quick Search integration for the 3D Voxel Leak
//! Radar and unfiltered green/red `.phy` Collision Ghost overlay.

use std::collections::BTreeSet;

use omni_view::CollisionGhostHull;

use crate::gui::chrome::UiAction;
use crate::gui::state::SearchHit;

/// Sentinel `SearchHit.target_id` values emitted by `quick_search.rs` so `state.rs` stays untouched.
pub const SEARCH_VOXEL_LEAK_RADAR_ID: &str = "__omni_61a:voxel_leak_radar";
pub const SEARCH_TOGGLE_COLLISION_GHOST_ID: &str = "__omni_61a:toggle_collision_ghost";

/// Actions emitted by the Guardian diagnostics row and `Ctrl+K` Quick Search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction61a {
    ToggleCollisionGhost,
    RunVoxelLeakRadar,
    ClearLeakRadar,
}

/// Non-persistent UI state nested inside [`crate::gui::studio_42b_state::Studio42bState`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Diagnostics61aState {
    pub show_collision_ghost: bool,
    pub show_voxel_leak_path: bool,
    pub cached_ghost_rev: Option<u64>,
    pub cached_ghost_hulls: Vec<CollisionGhostHull>,
    pub cached_ghost_blocked_ids: BTreeSet<String>,
    pub cached_leak_rev: Option<u64>,
    pub cached_leak_path: Vec<[f64; 3]>,
    pub last_leak_summary: Option<String>,
}

impl Diagnostics61aState {
    /// Resets transient caches and leak-path overlays on New/Open map.
    pub fn reset_session(&mut self) {
        self.show_collision_ghost = false;
        self.show_voxel_leak_path = false;
        self.cached_ghost_rev = None;
        self.cached_ghost_hulls.clear();
        self.cached_ghost_blocked_ids.clear();
        self.cached_leak_rev = None;
        self.cached_leak_path.clear();
        self.last_leak_summary = None;
    }
}

/// Appends the two Paket 6.1a diagnostic commands to `Ctrl+K` Quick Search results.
pub fn push_61a_search_hits(q: &str, de: bool, hits: &mut Vec<SearchHit>) {
    let entries = [
        (
            if de { "3D-Leck-Radar" } else { "3D Leak Radar" },
            if de {
                "Voxel-Dichtigkeit"
            } else {
                "Voxel Seal Check"
            },
            "3d leck leak radar voxel dicht seal void hull path pfad",
            SEARCH_VOXEL_LEAK_RADAR_ID,
        ),
        (
            if de {
                "Kollisions-Geist (.phy)"
            } else {
                "Collision Ghost (.phy)"
            },
            if de {
                "Gruen/Rot Ungefiltert"
            } else {
                "Green/Red Unfiltered"
            },
            "kollision collision geist ghost phy hull spawn stuck blockiert",
            SEARCH_TOGGLE_COLLISION_GHOST_ID,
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
    crate::gui::studio_61b_state::push_61b_search_hits(q, de, hits);
    crate::gui::studio_62_state::push_62_search_hits(q, de, hits);
    crate::gui::studio_63a_state::push_63a_search_hits(q, de, hits);
    crate::gui::studio_63b_state::push_63b_search_hits(q, de, hits);
    crate::gui::studio_71a_state::push_71a_search_hits(q, de, hits);
    crate::gui::studio_72_state::push_72_search_hits(q, de, hits);
    crate::gui::studio_73_state::push_73_search_hits(q, de, hits);
    crate::gui::studio_81_state::push_81_search_hits(q, de, hits);
    crate::gui::studio_opt_state::push_opt_search_hits(q, de, hits);
}

/// Resolves `__omni_52:*`, `__omni_53:*`, and `__omni_61a:*` Quick Search sentinel IDs.
pub fn dispatch_search_sentinel(id: &str) -> Option<UiAction> {
    if let Some(a52) = crate::gui::studio_52_state::action52_from_search_id(id) {
        return Some(UiAction::Action52(a52));
    }
    if let Some(a53) = crate::gui::studio_53_state::action53_from_search_id(id) {
        return Some(UiAction::Action53(a53));
    }
    if let Some(a61b) = crate::gui::studio_61b_state::action61b_from_search_id(id) {
        return Some(UiAction::Action61b(a61b));
    }
    if let Some(a62) = crate::gui::studio_62_state::action62_from_search_id(id) {
        return Some(a62);
    }
    if let Some(a63a) = crate::gui::studio_63a_state::action63a_from_search_id(id) {
        return Some(a63a);
    }
    if let Some(a63b) = crate::gui::studio_63b_state::action63b_from_search_id(id) {
        return Some(a63b);
    }
    if let Some(a71a) = crate::gui::studio_71a_state::action71a_from_search_id(id) {
        return Some(a71a);
    }
    if let Some(a72) = crate::gui::studio_72_state::action72_from_search_id(id) {
        return Some(a72);
    }
    if let Some(a73) = crate::gui::studio_73_state::action73_from_search_id(id) {
        return Some(a73);
    }
    if let Some(a81) = crate::gui::studio_81_state::action81_from_search_id(id) {
        return Some(a81);
    }
    if let Some(aopt) = crate::gui::studio_opt_state::action_opt_from_search_id(id) {
        return Some(aopt);
    }
    match id {
        SEARCH_VOXEL_LEAK_RADAR_ID => Some(UiAction::Action61a(UiAction61a::RunVoxelLeakRadar)),
        SEARCH_TOGGLE_COLLISION_GHOST_ID => {
            Some(UiAction::Action61a(UiAction61a::ToggleCollisionGhost))
        }
        _ => None,
    }
}
