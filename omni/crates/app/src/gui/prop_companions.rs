//! Spatial companion linking for existing/imported maps so moving, rotating, nudging,
//! ground-snapping, duplicating, or deleting a prop optionally takes its attached lights,
//! glows, effects, and sounds along in one atomic Undo step.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_session::{Command, Entity, Map, PositionSpec, Session};
use omni_view::{entity_model_lookup_key, parse_source_angles, source_angle_matrix};

use crate::gui::host_models::collect_entity_model_bounds;
pub use crate::gui::prop_companion_presets::PropCompanionPreset;
pub(crate) use crate::gui::prop_companion_presets::{
    build_prop_companion_commands, detect_prop_kind, preview_companion_summary,
};

/// Companion entities spatially or explicitly attached to one selected host prop.
#[derive(Debug, Clone)]
pub(crate) struct PropCompanionGroup {
    pub host_id: String,
    pub host_origin: DVec3,
    pub companion_ids: Vec<String>,
}

fn is_prop_host(ent: &Entity) -> bool {
    if ent.is_brush_entity() || ent.origin().is_none() {
        return false;
    }
    let low = ent.classname.to_ascii_lowercase();
    low.starts_with("prop_") || low == "emp_resource_point_prop"
}

fn is_companion_classname(classname: &str, host_model_low: &str) -> bool {
    match classname.to_ascii_lowercase().as_str() {
        "light"
        | "light_spot"
        | "light_dynamic"
        | "env_sprite"
        | "env_fire"
        | "env_smokestack"
        | "env_steam"
        | "env_spark"
        | "info_particle_system"
        | "point_spotlight"
        | "ambient_generic" => true,
        "emp_resource_point" => {
            host_model_low.contains("resnode") || host_model_low.contains("resource")
        }
        _ => false,
    }
}

fn entity_model_lower(ent: &Entity) -> String {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("model"))
        .map(|(_, v)| v.trim().replace('\\', "/").to_ascii_lowercase())
        .unwrap_or_default()
}

fn entity_prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn prop_local_bounds(
    ent: &Entity,
    model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
) -> (DVec3, DVec3) {
    let key = entity_model_lookup_key(ent);
    if let Some(&(mn, mx)) = model_bounds.get(&key) {
        return (
            DVec3::from_array(mn.map(f64::from)),
            DVec3::from_array(mx.map(f64::from)),
        );
    }
    let low = entity_model_lower(ent);
    if low.contains("lamppost") {
        (
            DVec3::new(-12.0, -12.0, 0.0),
            DVec3::new(12.0, 108.0, 452.0),
        )
    } else if low.contains("floodlight") {
        (DVec3::new(-24.0, -24.0, 0.0), DVec3::new(24.0, 24.0, 96.0))
    } else {
        (DVec3::new(-32.0, -32.0, 0.0), DVec3::new(32.0, 32.0, 64.0))
    }
}

/// Squared distance from `point` to axis-aligned box `[bmin, bmax]` (`0.0` when inside).
fn point_aabb_dist_sq(p: DVec3, bmin: DVec3, bmax: DVec3) -> f64 {
    let clamped = p.clamp(bmin, bmax);
    (p - clamped).length_squared()
}

/// Finds all companion entities spatially (or via `parentname`) attached to the selected props in
/// `map`, assigning each companion strictly to its single closest prop host so adjacent lamps
/// never steal each other's lights.
pub(crate) fn find_prop_companion_groups(
    map: &Map,
    selected_ids: &[String],
    hidden: &BTreeSet<String>,
) -> Vec<PropCompanionGroup> {
    let sel_set: BTreeSet<&str> = selected_ids.iter().map(String::as_str).collect();
    let selected_hosts: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| sel_set.contains(e.id.as_str()) && !hidden.contains(&e.id) && is_prop_host(e))
        .collect();
    if selected_hosts.is_empty() {
        return Vec::new();
    }

    let model_bounds = collect_entity_model_bounds(map);
    struct HostInfo<'a> {
        ent: &'a Entity,
        origin: DVec3,
        inv_rot: glam::DMat3,
        local_min: DVec3,
        local_max: DVec3,
        model_low: String,
        targetname: Option<&'a str>,
        selected: bool,
    }
    let pad = DVec3::new(28.0, 28.0, 32.0);
    let all_hosts: Vec<HostInfo<'_>> = map
        .entities
        .iter()
        .filter(|e| !hidden.contains(&e.id) && is_prop_host(e))
        .filter_map(|e| {
            let origin = e.origin()?;
            let ang = parse_source_angles(&e.properties);
            let rot = source_angle_matrix(ang[0], ang[1], ang[2]);
            let (local_min, local_max) = prop_local_bounds(e, &model_bounds);
            Some(HostInfo {
                ent: e,
                origin,
                inv_rot: rot.transpose(),
                local_min,
                local_max,
                model_low: entity_model_lower(e),
                targetname: entity_prop_ci(e, "targetname"),
                selected: sel_set.contains(e.id.as_str()),
            })
        })
        .collect();

    let mut by_host: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for cand in &map.entities {
        if sel_set.contains(cand.id.as_str()) || hidden.contains(&cand.id) || cand.is_brush_entity()
        {
            continue;
        }
        let Some(c_origin) = cand.origin() else {
            continue;
        };
        let parent = entity_prop_ci(cand, "parentname");
        let mut best_host: Option<(usize, f64)> = None;
        for (hi, host) in all_hosts.iter().enumerate() {
            if !is_companion_classname(&cand.classname, &host.model_low) {
                continue;
            }
            if let (Some(p), Some(tn)) = (parent, host.targetname)
                && p.eq_ignore_ascii_case(tn)
            {
                best_host = Some((hi, -1.0));
                break;
            }
            let local_p = host.inv_rot * (c_origin - host.origin);
            let pmin = host.local_min - pad;
            let pmax = host.local_max + pad;
            if local_p.x < pmin.x
                || local_p.x > pmax.x
                || local_p.y < pmin.y
                || local_p.y > pmax.y
                || local_p.z < pmin.z
                || local_p.z > pmax.z
            {
                continue;
            }
            let dist_sq = point_aabb_dist_sq(local_p, host.local_min, host.local_max);
            if best_host.is_none_or(|(_, best_d)| dist_sq < best_d) {
                best_host = Some((hi, dist_sq));
            }
        }
        if let Some((hi, _)) = best_host
            && all_hosts[hi].selected
        {
            by_host
                .entry(all_hosts[hi].ent.id.clone())
                .or_default()
                .push(cand.id.clone());
        }
    }

    selected_hosts
        .into_iter()
        .filter_map(|host| {
            let companion_ids = by_host.remove(&host.id)?;
            if companion_ids.is_empty() {
                return None;
            }
            Some(PropCompanionGroup {
                host_id: host.id.clone(),
                host_origin: host.origin()?,
                companion_ids,
            })
        })
        .collect()
}

/// Returns `base_ids` plus all linked companion entity IDs (when `link_enabled` is true).
pub(crate) fn expand_targets_with_companions(
    session: &Session,
    hidden: &BTreeSet<String>,
    base_ids: &[String],
    link_enabled: bool,
) -> Vec<String> {
    let mut out: Vec<String> = base_ids.to_vec();
    if !link_enabled || base_ids.is_empty() {
        return out;
    }
    let mut seen: BTreeSet<String> = base_ids.iter().cloned().collect();
    for grp in find_prop_companion_groups(session.map(), base_ids, hidden) {
        for cid in grp.companion_ids {
            if seen.insert(cid.clone()) {
                out.push(cid);
            }
        }
    }
    out
}

/// Returns `(entity_id, classname)` for every linked companion attached to `session.selection()`.
pub(crate) fn count_linked_companions(
    session: &Session,
    hidden: &BTreeSet<String>,
) -> Vec<(String, String)> {
    let sel = session.selection();
    let mut out = Vec::new();
    for grp in find_prop_companion_groups(session.map(), &sel, hidden) {
        for cid in grp.companion_ids {
            if let Some(ent) = session.map().entities.iter().find(|e| e.id == cid) {
                out.push((cid, ent.classname.clone()));
            }
        }
    }
    out
}

/// Builds atomic 90° rotation commands for `session.selection()`, orbiting each host prop's
/// linked companions around that prop's own origin when `link_enabled` is true.
pub(crate) fn build_rotate_90_commands(
    session: &Session,
    hidden: &BTreeSet<String>,
    link_enabled: bool,
) -> Vec<Command> {
    let sel = session.selection();
    if sel.is_empty() {
        return Vec::new();
    }
    let groups = if link_enabled {
        find_prop_companion_groups(session.map(), &sel, hidden)
    } else {
        Vec::new()
    };
    let mut cmds = Vec::new();
    let mut emitted: BTreeSet<String> = BTreeSet::new();
    for target in sel {
        if let Some(grp) = groups.iter().find(|g| g.host_id == target) {
            let pivot = Some(PositionSpec::Absolute(grp.host_origin.to_array()));
            if emitted.insert(target.clone()) {
                cmds.push(Command::Rotate {
                    target,
                    pivot: pivot.clone(),
                    axis: None,
                    angle_deg: 90.0,
                });
            }
            for cid in &grp.companion_ids {
                if emitted.insert(cid.clone()) {
                    cmds.push(Command::Rotate {
                        target: cid.clone(),
                        pivot: pivot.clone(),
                        axis: None,
                        angle_deg: 90.0,
                    });
                }
            }
        } else if emitted.insert(target.clone()) {
            cmds.push(Command::Rotate {
                target,
                pivot: None,
                axis: None,
                angle_deg: 90.0,
            });
        }
    }
    cmds
}

/// Adds linked companion entity IDs into `sel.selected_entities` during an active live move drag
/// so attached lights & sprites glide visibly alongside the dragged prop in real time.
pub(crate) fn append_move_preview_companions(
    sel: &mut omni_view::SelectionState,
    sess: &Session,
    ui_state: &crate::gui::state::EditorUiState,
) {
    if !ui_state.link_prop_companions {
        return;
    }
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(sess, &ui_state.studio_42b);
    for grp in find_prop_companion_groups(sess.map(), &sess.selection(), &hidden) {
        for cid in grp.companion_ids {
            sel.selected_entities.insert(cid);
        }
    }
}
