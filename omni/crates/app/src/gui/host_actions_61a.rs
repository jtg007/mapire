//! Paket 6.1a action handlers and overlay sync for the 3D Voxel Leak Radar and unfiltered
//! green/red `.phy` Collision Ghost wireframe hulls on [`StudioHost`].

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec2, DVec3};
use omni_session::{
    Aabb, EMPIRES_PLAYER_HULL_HALF_XY, EMPIRES_PLAYER_HULL_HEIGHT, Map, Session,
    find_stuck_spawns_3d_bvh, global_asset_catalog, transform_phy_hull_world_edges,
};
use omni_view::{CollisionGhostHull, OverlayState};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::studio_61a_state::UiAction61a;
use crate::gui::workspace_host::StudioHost;

const SPAWN_CLASSES: &[&str] = &[
    "emp_info_player_imp",
    "emp_info_player_nf",
    "info_player_start",
];

const BOX_EDGE_INDICES: [(usize, usize); 12] = [
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

const STUCK_CROSS_INDICES: [(usize, usize); 4] = [(0, 7), (1, 6), (2, 5), (3, 4)];
const LEAK_FRAME_PAD_HU: f64 = 256.0;

impl StudioHost {
    /// Dispatches `UiAction::Action61a(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_61a(&mut self, action: &UiAction) -> bool {
        let UiAction::Action61a(sub) = action else {
            return false;
        };
        match *sub {
            UiAction61a::ToggleCollisionGhost => self.exec_toggle_collision_ghost(),
            UiAction61a::RunVoxelLeakRadar => self.exec_run_voxel_leak_radar(),
            UiAction61a::ClearLeakRadar => self.exec_clear_leak_radar(),
        }
        true
    }

    fn exec_toggle_collision_ghost(&mut self) {
        let diag = &mut self.ui_state.studio_42b.diagnostics_61a;
        diag.show_collision_ghost = !diag.show_collision_ghost;
        let active = diag.show_collision_ghost;
        let msg = match (self.ui_state.lang, active) {
            (Lang::De, true) => "Kollisions-Geist: AN (Grün=frei, Rot=blockiert, ungefiltert)",
            (Lang::De, false) => "Kollisions-Geist: AUS",
            (Lang::En, true) => "Collision Ghost: ON (Green=clear, Red=blocked, unfiltered)",
            (Lang::En, false) => "Collision Ghost: OFF",
        };
        self.ui_state.compile_log.push(msg.to_owned());
        self.bump_overlay();
    }

    fn exec_run_voxel_leak_radar(&mut self) {
        let (res, rev) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (sess.run_live_leak_radar(), sess.revision())
        };
        let de = self.ui_state.lang == Lang::De;
        let diag = &mut self.ui_state.studio_42b.diagnostics_61a;
        if res.leaked {
            let pts = res.leak_path_hu.len();
            let cell = res.grid_cell_hu;
            let ent_de = format_leak_entity(&res, true);
            let ent_en = format_leak_entity(&res, false);
            let (exit_de, exit_en) = match res.leak_exit_hu {
                Some([x, y, z]) => (
                    format!(" bei ({x:.0}, {y:.0}, {z:.0}) HU"),
                    format!(" at ({x:.0}, {y:.0}, {z:.0}) HU"),
                ),
                None => (String::new(), String::new()),
            };
            let msg_de =
                format!("3D-Leck-Radar: {ent_de}{exit_de} ({pts} Punkte, Raster {cell:.0} HU)");
            let msg_en =
                format!("3D Leak Radar: {ent_en}{exit_en} ({pts} points, cell {cell:.0} HU)");
            diag.cached_leak_rev = Some(rev);
            diag.cached_leak_path = res.leak_path_hu;
            diag.show_voxel_leak_path = true;
            diag.last_leak_summary = Some(if de { msg_de.clone() } else { msg_en.clone() });
            self.ui_state.leak_banner = Some((msg_de.clone(), msg_en.clone()));
            self.ui_state
                .compile_log
                .push(if de { msg_de } else { msg_en });

            if let Some(exit) = res.leak_exit_hu {
                let p = DVec3::from_array(exit);
                if p.is_finite() {
                    let pad = DVec3::splat(LEAK_FRAME_PAD_HU);
                    let bounds = Aabb {
                        min: p - pad,
                        max: p + pad,
                    };
                    self.cameras.perspective.frame_bounds(&bounds);
                    self.bump_camera();
                }
            }
        } else {
            diag.cached_leak_rev = None;
            diag.cached_leak_path.clear();
            diag.show_voxel_leak_path = false;
            self.ui_state.leak_banner = None;
            let msg_de = "3D-Leck-Radar: Karte dicht (0 Lecks)".to_owned();
            let msg_en = "3D Leak Radar: Map sealed (0 leaks)".to_owned();
            let shown = if de { msg_de } else { msg_en };
            diag.last_leak_summary = Some(shown.clone());
            self.ui_state.compile_log.push(shown);
        }
        self.bump_overlay();
    }

    fn exec_clear_leak_radar(&mut self) {
        let diag = &mut self.ui_state.studio_42b.diagnostics_61a;
        diag.cached_leak_rev = None;
        diag.cached_leak_path.clear();
        diag.show_voxel_leak_path = false;
        diag.last_leak_summary = None;
        self.ui_state.leak_banner = None;
        self.bump_overlay();
    }

    /// Populates leak-path polyline and revision-cached unfiltered green/red Collision Ghost hulls.
    pub(crate) fn sync_61a_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let rev = sess.revision();
        let mut stale_leak = false;
        let mut missing_phy = Vec::new();
        {
            let diag = &mut self.ui_state.studio_42b.diagnostics_61a;
            if diag.show_voxel_leak_path && diag.cached_leak_rev != Some(rev) {
                diag.cached_leak_rev = None;
                diag.cached_leak_path.clear();
                diag.show_voxel_leak_path = false;
                diag.last_leak_summary = None;
                stale_leak = true;
            }
            if diag.show_voxel_leak_path
                && !diag.cached_leak_path.is_empty()
                && overlays.leak_polyline.is_empty()
            {
                overlays.leak_polyline = diag.cached_leak_path.clone();
            }
            if diag.show_collision_ghost {
                if diag.cached_ghost_rev != Some(rev) {
                    let (hulls, blocked_ids, missing) = build_collision_ghost_hulls(sess.map());
                    diag.cached_ghost_hulls = hulls;
                    diag.cached_ghost_blocked_ids = blocked_ids;
                    diag.cached_ghost_rev = Some(rev);
                    missing_phy = missing;
                }
                overlays.show_collision_ghost = true;
                overlays.collision_ghost_hulls = diag.cached_ghost_hulls.clone();
                overlays.collision_ghost_blocked_ids = diag.cached_ghost_blocked_ids.clone();
            } else {
                overlays.show_collision_ghost = false;
                overlays.collision_ghost_hulls.clear();
                overlays.collision_ghost_blocked_ids.clear();
            }
        }
        if stale_leak {
            self.ui_state.leak_banner = None;
        }
        if !missing_phy.is_empty() && global_asset_catalog().has_live_models() {
            for model in missing_phy {
                let _ = self.asset_streamer.request_model_phy(&model);
            }
            self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
        }
    }
}

fn format_leak_entity(res: &omni_session::VoxelLeakResult, de: bool) -> String {
    match (
        res.leaking_classname.as_deref(),
        res.leaking_entity_id.as_deref(),
    ) {
        (Some(c), Some(i)) => format!("{c} ({i})"),
        (Some(c), None) => c.to_owned(),
        (None, Some(i)) => i.to_owned(),
        (None, None) => if de { "Entity" } else { "entity" }.to_owned(),
    }
}

fn build_collision_ghost_hulls(
    map: &Map,
) -> (Vec<CollisionGhostHull>, BTreeSet<String>, Vec<String>) {
    let (ctx, missing_phy) = global_asset_catalog().build_cached_check_context_for_map(map);
    let stuck_hits = find_stuck_spawns_3d_bvh(map, &ctx);
    let mut stuck_spawn_ids: BTreeSet<&str> = BTreeSet::new();
    let mut stuck_blocker_ids: BTreeSet<String> = BTreeSet::new();
    for hit in &stuck_hits {
        stuck_spawn_ids.insert(hit.entity_id.as_str());
        stuck_blocker_ids.insert(hit.blocker_id.clone());
    }

    let mut hulls = Vec::new();
    for ent in &map.entities {
        let cls_low = ent.classname.trim().to_ascii_lowercase();
        let Some(origin) = ent.origin() else {
            continue;
        };
        if !origin.is_finite() {
            continue;
        }
        if cls_low == "prop_static" {
            if get_prop_ci(&ent.properties, "solid").is_some_and(|v| v.trim() == "0") {
                continue;
            }
            let Some(raw_model) = get_prop_ci(&ent.properties, "model") else {
                continue;
            };
            let norm = normalize_model_key(raw_model);
            let angles = get_prop_ci(&ent.properties, "angles")
                .map(parse_angles_deg)
                .unwrap_or(DVec3::ZERO);
            let blocked = stuck_blocker_ids.contains(&ent.id);

            let edges = if let Some(phy) = ctx
                .model_phy_hulls
                .get(&norm)
                .or_else(|| ctx.model_phy_hulls.get(raw_model))
            {
                transform_phy_hull_world_edges(phy, origin, angles)
            } else if let Some(mb) = ctx
                .model_bounds
                .get(&norm)
                .or_else(|| ctx.model_bounds.get(raw_model))
            {
                obb_edges(mb.min, mb.max, origin, angles)
            } else {
                Vec::new()
            };
            if !edges.is_empty() {
                hulls.push(CollisionGhostHull { edges, blocked });
            }
        } else if SPAWN_CLASSES.contains(&cls_low.as_str()) {
            let blocked = stuck_spawn_ids.contains(ent.id.as_str());
            let min = DVec3::new(
                origin.x - EMPIRES_PLAYER_HULL_HALF_XY,
                origin.y - EMPIRES_PLAYER_HULL_HALF_XY,
                origin.z,
            );
            let max = DVec3::new(
                origin.x + EMPIRES_PLAYER_HULL_HALF_XY,
                origin.y + EMPIRES_PLAYER_HULL_HALF_XY,
                origin.z + EMPIRES_PLAYER_HULL_HEIGHT,
            );
            let mut edges = box_edges(min, max, blocked);
            edges.retain(|(a, b)| a.iter().chain(b.iter()).all(|v| v.is_finite()));
            hulls.push(CollisionGhostHull { edges, blocked });
        }
    }
    (hulls, stuck_blocker_ids, missing_phy)
}

fn box_edges(min: DVec3, max: DVec3, add_cross: bool) -> Vec<([f64; 3], [f64; 3])> {
    let corners = [
        DVec3::new(min.x, min.y, min.z),
        DVec3::new(max.x, min.y, min.z),
        DVec3::new(min.x, max.y, min.z),
        DVec3::new(max.x, max.y, min.z),
        DVec3::new(min.x, min.y, max.z),
        DVec3::new(max.x, min.y, max.z),
        DVec3::new(min.x, max.y, max.z),
        DVec3::new(max.x, max.y, max.z),
    ];
    let mut edges: Vec<([f64; 3], [f64; 3])> = BOX_EDGE_INDICES
        .iter()
        .map(|&(a, b)| (corners[a].to_array(), corners[b].to_array()))
        .collect();
    if add_cross {
        for &(a, b) in &STUCK_CROSS_INDICES {
            edges.push((corners[a].to_array(), corners[b].to_array()));
        }
    }
    edges
}

fn obb_edges(
    local_min: DVec3,
    local_max: DVec3,
    origin: DVec3,
    angles_deg: DVec3,
) -> Vec<([f64; 3], [f64; 3])> {
    if !local_min.is_finite() || !local_max.is_finite() || !angles_deg.is_finite() {
        return Vec::new();
    }
    let rot = source_qangle_mat3(angles_deg);
    let corners = [
        DVec3::new(local_min.x, local_min.y, local_min.z),
        DVec3::new(local_max.x, local_min.y, local_min.z),
        DVec3::new(local_min.x, local_max.y, local_min.z),
        DVec3::new(local_max.x, local_max.y, local_min.z),
        DVec3::new(local_min.x, local_min.y, local_max.z),
        DVec3::new(local_max.x, local_min.y, local_max.z),
        DVec3::new(local_min.x, local_max.y, local_max.z),
        DVec3::new(local_max.x, local_max.y, local_max.z),
    ]
    .map(|c| (origin + rot * c).to_array());
    BOX_EDGE_INDICES
        .iter()
        .map(|&(a, b)| (corners[a], corners[b]))
        .collect()
}

/// Source Engine `QAngle(pitch, yaw, roll)` -> rotation matrix using `glam` libm `DVec2::from_angle`.
fn source_qangle_mat3(angles_deg: DVec3) -> DMat3 {
    let pitch = DVec2::from_angle(angles_deg.x.to_radians());
    let yaw = DVec2::from_angle(angles_deg.y.to_radians());
    let roll = DVec2::from_angle(angles_deg.z.to_radians());
    let (cp, sp) = (pitch.x, pitch.y);
    let (cy, sy) = (yaw.x, yaw.y);
    let (cr, sr) = (roll.x, roll.y);
    DMat3::from_cols(
        DVec3::new(cp * cy, cp * sy, -sp),
        DVec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp),
        DVec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp),
    )
}

fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .get(key)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

fn normalize_model_key(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn parse_angles_deg(raw: &str) -> DVec3 {
    let mut it = raw.split_whitespace();
    let next = |it: &mut std::str::SplitWhitespace<'_>| {
        it.next()
            .and_then(|s| s.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .unwrap_or(0.0)
    };
    DVec3::new(next(&mut it), next(&mut it), next(&mut it))
}
