//! Verified Source/Empires smart placement, surface start, magnetic face-snapping, and
//! 1-click Snap-to-Ground (`G`) with `Ctrl` manual override (`Paket 3.1b`).

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_session::{
    Command, FOLIAGE_VRAD_FLAGS, PositionSpec, Session, is_foliage_model, safe_default_skin,
};
use omni_view::{Camera, ScenePicker, ViewKind, empires_ground_offset, snap_scalar, snap_to_grid};

use crate::gui::state::{EditorUiState, PlacementKind, PropEntityClass};

const MAGNETIC_FACE_SNAP_TOL_HU: f64 = 8.0;

/// Computes the world position for placing an `Entity (E)` at cursor `norm`.
///
/// - **Default (`ctrl == false`):** Raycasts solid non-skybox geometry, snaps horizontal axes to
///   `grid`, and applies the verified Empires height offset (`emp_imp_commander +16`,
///   `emp_nf_commander +90`, `emp_building_* 0`, `emp_resource_point* +10`,
///   `emp_info_player_* +8`, `light +128` on floor / `normal * 16` off walls & ceilings).
/// - **Manual override (`ctrl == true`):** Places at the exact raw hit/work-plane point with zero
///   grid snap and zero auto-height offset.
///
/// Computes `(world_pos, surface_normal)` for placing an entity or prop at cursor `norm`,
/// honoring an optional horizontal GPU Z-cutaway plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_entity_placement_with_cutaway(
    session: &Session,
    hidden: &BTreeSet<String>,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    classname: &str,
    ctrl: bool,
    z_cutaway_max: Option<f64>,
) -> (DVec3, DVec3) {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let picker = ScenePicker::build(session.map(), hidden);
    let (raw_pt, surface_normal) =
        if let Some((pt, n)) = picker.pick_solid_surface_with_cutaway(ray, z_cutaway_max) {
            (pt, n)
        } else {
            let fallback = camera
                .project_screen_to_work_plane(norm[0], norm[1], aspect, DVec3::ZERO)
                .unwrap_or(DVec3::ZERO);
            (fallback, DVec3::Z)
        };

    if ctrl {
        return (raw_pt, surface_normal);
    }

    let offset = empires_ground_offset(classname, surface_normal);
    let placed = raw_pt + offset;
    let snapped = if surface_normal.z.abs() > 0.7 {
        DVec3::new(
            snap_scalar(placed.x, grid),
            snap_scalar(placed.y, grid),
            placed.z,
        )
    } else {
        let n = surface_normal.normalize_or_zero();
        if n.x.abs() > n.y.abs() {
            DVec3::new(
                placed.x,
                snap_scalar(placed.y, grid),
                snap_scalar(placed.z, grid),
            )
        } else {
            DVec3::new(
                snap_scalar(placed.x, grid),
                placed.y,
                snap_scalar(placed.z, grid),
            )
        }
    };
    (snapped, surface_normal)
}

/// Computes the smart `(start_world, work_normal)` when starting a `Block (B)` draw drag.
///
/// In `Perspective3D` without `Ctrl`, raycasts onto solid surfaces so drawing on top of an
/// existing block starts flush on that block's top face (`z = top_z`) and drawing against a wall
/// starts flush against that wall. With `Ctrl` (or in Ortho views), uses the camera work plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_block_draw_start(
    session: &Session,
    hidden: &BTreeSet<String>,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
    z_cutaway_max: Option<f64>,
) -> Option<(DVec3, DVec3)> {
    if !ctrl && camera.kind == ViewKind::Perspective3D {
        let ray = camera.screen_ray(norm[0], norm[1], aspect);
        let picker = ScenePicker::build(session.map(), hidden);
        if let Some((pt, normal)) = picker.pick_solid_surface_with_cutaway(ray, z_cutaway_max) {
            let n = normal.normalize_or_zero();
            if n.z > 0.5 {
                // On terrain the block sinks in a little, so that it is level and on the grid.
                let uneven = n.z < 0.9999 || (pt.z - pt.z.round()).abs() > 0.01;
                let z = if uneven && grid > 0.0 {
                    (pt.z / grid).floor() * grid
                } else {
                    pt.z
                };
                let snapped = DVec3::new(snap_scalar(pt.x, grid), snap_scalar(pt.y, grid), z);
                return Some((snapped, DVec3::Z));
            }
            if n.z < -0.5 {
                let snapped = DVec3::new(snap_scalar(pt.x, grid), snap_scalar(pt.y, grid), pt.z);
                return Some((snapped, -DVec3::Z));
            }
            if n.x.abs() >= n.y.abs() {
                let snapped = DVec3::new(pt.x, snap_scalar(pt.y, grid), snap_scalar(pt.z, grid));
                return Some((snapped, DVec3::new(n.x.signum(), 0.0, 0.0)));
            }
            let snapped = DVec3::new(snap_scalar(pt.x, grid), pt.y, snap_scalar(pt.z, grid));
            return Some((snapped, DVec3::new(0.0, n.y.signum(), 0.0)));
        }
    }

    let (_, _, work_normal) = camera.work_plane_axes();
    let raw = camera.project_screen_to_work_plane(norm[0], norm[1], aspect, DVec3::ZERO)?;
    let start_world = if ctrl { raw } else { snap_to_grid(raw, grid) };
    Some((start_world, work_normal))
}

/// Magnetically snaps a candidate coordinate along cardinal `axis_dir` (`±X`, `±Y`, `±Z`) to any
/// visible non-selected, non-skybox block boundary within `MAGNETIC_FACE_SNAP_TOL_HU` (8 HU).
pub(crate) fn magnetic_face_snap_coord(
    session: &Session,
    hidden: &BTreeSet<String>,
    axis_dir: DVec3,
    candidate_coord: f64,
    exclude_ids: &BTreeSet<String>,
) -> f64 {
    let ax = axis_dir.abs();
    let comp = if ax.x > 0.999 {
        0
    } else if ax.y > 0.999 {
        1
    } else if ax.z > 0.999 {
        2
    } else {
        return candidate_coord;
    };

    let mut best = candidate_coord;
    let mut best_dist = MAGNETIC_FACE_SNAP_TOL_HU;

    for blk in &session.map().blocks {
        if hidden.contains(&blk.id) || exclude_ids.contains(&blk.id) {
            continue;
        }
        let is_sky = blk
            .faces
            .iter()
            .any(|f| f.material.to_ascii_uppercase().contains("TOOLSSKYBOX"));
        if is_sky {
            continue;
        }
        let Ok(bb) = blk.bounds() else {
            continue;
        };
        let vals = [bb.min.to_array()[comp], bb.max.to_array()[comp]];
        for v in vals {
            let d = (v - candidate_coord).abs();
            if d < best_dist {
                best_dist = d;
                best = v;
            }
        }
    }
    best
}

/// Builds an atomic `Vec<Command>` snapping all currently selected blocks & entities cleanly onto
/// the ground surface below them (`G` shortcut / Floating Pill `Ground`), honoring verified
/// Empires vertical offsets without teleporting interior objects onto overhead ceilings/roofs.
pub(crate) fn build_snap_to_ground_commands(
    session: &Session,
    hidden: &BTreeSet<String>,
    link_companions: bool,
) -> Vec<Command> {
    let selected = session.selection();
    if selected.is_empty() {
        return Vec::new();
    }
    let map = session.map();
    let companion_groups = if link_companions {
        crate::gui::prop_companions::find_prop_companion_groups(map, &selected, hidden)
    } else {
        Vec::new()
    };
    let mut skip: BTreeSet<String> = hidden.clone();
    skip.extend(selected.iter().cloned());
    for grp in &companion_groups {
        skip.extend(grp.companion_ids.iter().cloned());
    }
    // Build ONE ScenePicker BVH for the entire selection instead of rebuilding per item.
    let picker = ScenePicker::build(map, &skip);
    let mut cmds = Vec::new();

    for id in &selected {
        if let Some(blk) = map.blocks.iter().find(|b| &b.id == id)
            && let Ok(bb) = blk.bounds()
        {
            let c = bb.center();
            let (ground_z, _) = picker
                .sample_ground_below_point(c.x, c.y, bb.min.z + 2.0)
                .or_else(|| picker.sample_ground_below_point(c.x, c.y, bb.min.z + 32.0))
                .unwrap_or((0.0, DVec3::Z));
            let dz = ground_z - bb.min.z;
            if dz.abs() > 1e-4 {
                cmds.push(Command::Move {
                    target: blk.id.clone(),
                    delta: Some([0.0, 0.0, dz]),
                    to: None,
                    texture_lock: false,
                });
            }
            continue;
        }

        if let Some(ent) = map.entities.iter().find(|e| &e.id == id) {
            if ent.is_brush_entity() {
                let mut min_z = f64::INFINITY;
                let mut cx = 0.0;
                let mut cy = 0.0;
                let mut count = 0.0;
                for b in &ent.blocks {
                    if let Ok(bb) = b.bounds() {
                        min_z = min_z.min(bb.min.z);
                        let c = bb.center();
                        cx += c.x;
                        cy += c.y;
                        count += 1.0;
                    }
                }
                if count > 0.0 && min_z.is_finite() {
                    let (gx, gy) = (cx / count, cy / count);
                    let (ground_z, _) = picker
                        .sample_ground_below_point(gx, gy, min_z + 2.0)
                        .or_else(|| picker.sample_ground_below_point(gx, gy, min_z + 32.0))
                        .unwrap_or((0.0, DVec3::Z));
                    let dz = ground_z - min_z;
                    if dz.abs() > 1e-4 {
                        cmds.push(Command::Move {
                            target: ent.id.clone(),
                            delta: Some([0.0, 0.0, dz]),
                            to: None,
                            texture_lock: false,
                        });
                    }
                }
            } else if let Some(origin) = ent.origin() {
                let (ground_z, normal) = picker
                    .sample_ground_below_point(origin.x, origin.y, origin.z + 2.0)
                    .or_else(|| {
                        picker.sample_ground_below_point(origin.x, origin.y, origin.z + 32.0)
                    })
                    .or_else(|| {
                        picker.sample_ground_below_point(origin.x, origin.y, origin.z + 128.0)
                    })
                    .unwrap_or((0.0, DVec3::Z));
                let is_prop = ent.classname.to_ascii_lowercase().starts_with("prop_");
                let prop_off = if is_prop {
                    ent.properties
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("model"))
                        .and_then(|(_, m)| {
                            session
                                .assets()
                                .inspect_model(m)
                                .map(|h| h.prop_ground_z_offset(m))
                        })
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let target_z =
                    ground_z + empires_ground_offset(&ent.classname, normal).z + prop_off;
                let dz = target_z - origin.z;
                if dz.abs() > 1e-4 {
                    cmds.push(Command::Move {
                        target: ent.id.clone(),
                        delta: Some([0.0, 0.0, dz]),
                        to: None,
                        texture_lock: false,
                    });
                    if let Some(grp) = companion_groups.iter().find(|g| g.host_id == ent.id) {
                        for cid in &grp.companion_ids {
                            cmds.push(Command::Move {
                                target: cid.clone(),
                                delta: Some([0.0, 0.0, dz]),
                                to: None,
                                texture_lock: false,
                            });
                        }
                    }
                }
            }
        }
    }
    cmds
}

/// Places an `Entity (E)` — either an FGD entity class or a selected Empires `.mdl` Prop
/// (`prop_static` / `prop_dynamic` with automatic VRAD foliage flags, banned-skin guard, and real
/// MDL header grounding) — at cursor `norm` via `Session::apply`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_entity_at_cursor(
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Result<Option<String>, String> {
    if ui_state.placement_kind == PlacementKind::AudioVfx {
        return crate::gui::audio_vfx_browser::place_audio_vfx_at_cursor(
            session, ui_state, camera, norm, aspect, grid, ctrl,
        );
    }
    if ui_state.placement_kind == PlacementKind::Images {
        return crate::gui::surface_images::place_image_at_cursor(
            session, ui_state, camera, norm, aspect, grid, ctrl,
        );
    }
    if ui_state.placement_kind == PlacementKind::Props && !ui_state.active_prop_model.is_empty() {
        return place_prop_at_cursor(session, ui_state, camera, norm, aspect, grid, ctrl);
    }

    let classname = ui_state.active_entity_class.as_str();
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let place_pos = compute_entity_placement_with_cutaway(
        session,
        &hidden,
        camera,
        norm,
        aspect,
        grid,
        classname,
        ctrl,
        ui_state.studio_43a.z_cutaway_max,
    )
    .0;
    let mut props = BTreeMap::new();
    if let Some(info) = session.fgd_class(classname) {
        for p in &info.essential_fields {
            if let Some(def) = &p.default_value
                && !def.is_empty()
            {
                props.insert(p.name.clone(), def.clone());
            }
        }
    }
    // Empires `emp_info_player_*` defaults `spawnEnabled` to 0 in `empires.fgd`, which causes
    // newly placed spawns to stay inactive in-game unless explicitly enabled.
    if classname.eq_ignore_ascii_case("emp_info_player_imp")
        || classname.eq_ignore_ascii_case("emp_info_player_nf")
    {
        props.insert("spawnEnabled".to_owned(), "1".to_owned());
    }
    let summary = session
        .apply(&[Command::Object {
            name: None,
            classname: classname.to_owned(),
            origin: Some(PositionSpec::Absolute(place_pos.to_array())),
            properties: props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .map_err(|e| e.to_string())?;
    if let Some(id) = summary.created_ids.first() {
        session.set_selection(vec![id.clone()]);
        return Ok(Some(id.clone()));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn place_prop_at_cursor(
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Result<Option<String>, String> {
    let model = ui_state.active_prop_model.replace('\\', "/");
    let catalog = session.assets();
    let hdr = catalog.inspect_model(&model);
    let banned = catalog.banned_models();

    // Enforce Empires banned-model & banned-skin rules across BOTH prop_static and prop_dynamic
    // (matching `omni-checks` Guardian Severity::Error) BEFORE any dynamic promotion.
    let max_skin = hdr.as_ref().map_or(7, |h| (h.skin_count.max(1) - 1) as i32);
    let mut skin = ui_state.active_prop_skin.clamp(0, max_skin);
    if banned.check_static_prop(&model, skin).is_some() {
        let safe_skin = safe_default_skin(&model, banned);
        if safe_skin > max_skin {
            return Err(format!(
                "model `{model}` has no non-banned skin within 0..={max_skin}"
            ));
        }
        if let Some(reason) = banned.check_static_prop(&model, safe_skin) {
            return Err(reason);
        }
        skin = safe_skin;
    }

    let mut classname = ui_state.active_prop_class.classname();
    // Auto-promote models lacking `$staticprop` (e.g. Empires flagpoles) to `prop_dynamic`.
    if ui_state.active_prop_class == PropEntityClass::Static
        && hdr.as_ref().is_some_and(|h| !h.is_static_prop)
    {
        classname = "prop_dynamic";
    }

    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let (mut place_pos, surf_n) = compute_entity_placement_with_cutaway(
        session,
        &hidden,
        camera,
        norm,
        aspect,
        grid,
        classname,
        ctrl,
        ui_state.studio_43a.z_cutaway_max,
    );
    if !ctrl && let Some(ref h) = hdr {
        if surf_n.z > 0.7 {
            place_pos.z += h.prop_ground_z_offset(&model);
        } else if surf_n.z < -0.7 {
            // Hanging under a ceiling: push downward by hull_max.z so prop never clips into void.
            let z_top = f64::from(h.hull_max[2]);
            if z_top.is_finite() && z_top > 2.0 && z_top < 512.0 {
                place_pos.z -= z_top;
            }
        } else {
            // Wall placement: push outward along wall normal using horizontal half-extent.
            let hx = (f64::from(h.hull_max[0]) - f64::from(h.hull_min[0])).abs() * 0.5;
            let hy = (f64::from(h.hull_max[1]) - f64::from(h.hull_min[1])).abs() * 0.5;
            let push = (hx.min(hy)).clamp(0.0, 64.0);
            place_pos += surf_n * push;
        }
    }

    let mut props = BTreeMap::new();
    if let Some(info) = session.fgd_class(classname) {
        for p in &info.essential_fields {
            if let Some(def) = &p.default_value
                && !def.is_empty()
            {
                props.insert(p.name.clone(), def.clone());
            }
        }
    }
    props.insert("model".to_owned(), model.clone());
    props.insert("angles".to_owned(), "0 0 0".to_owned());
    props.insert("skin".to_owned(), skin.to_string());
    // Default VPhysics collision ("6") per base.fgd so barriers/rocks/trees are solid in Empires;
    // grass clumps remain non-solid ("0") so infantry/tanks aren't snagged.
    let low_model = model.to_ascii_lowercase();
    let solid = if low_model.contains("props_foliage/grass/") || low_model.contains("grassclump") {
        "0"
    } else {
        "6"
    };
    props.insert("solid".to_owned(), solid.to_owned());
    // Hard Source Engine Rule: foliage props MUST carry disableselfshadowing=1 & ignorenormals=1.
    if is_foliage_model(&model) {
        for (k, v) in FOLIAGE_VRAD_FLAGS {
            props.insert(k.to_owned(), v.to_owned());
        }
    }

    let mut cmds = vec![Command::Object {
        name: None,
        classname: classname.to_owned(),
        origin: Some(PositionSpec::Absolute(place_pos.to_array())),
        properties: props,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }];
    if ui_state.prop_auto_companions {
        let local_bounds = catalog
            .load_model_mesh(&model, skin)
            .map(|m| (m.bounds_min, m.bounds_max))
            .or_else(|| hdr.as_ref().map(|h| (h.hull_min, h.hull_max)));
        let next_cap = crate::gui::prop_quick_actions::next_capture_point_number(session);
        cmds.extend(crate::gui::prop_companions::build_prop_companion_commands(
            &model,
            place_pos,
            [0.0, 0.0, 0.0],
            surf_n,
            local_bounds,
            ui_state.prop_companion_preset,
            next_cap,
        ));
    }

    let summary = session.apply(&cmds).map_err(|e| e.to_string())?;
    if let Some(id) = summary.created_ids.first() {
        session.set_selection(vec![id.clone()]);
        return Ok(Some(id.clone()));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_on_terrain_start_on_the_grid() {
        let options = omni_session::StarterOptions::parse("canyon:small").expect("options");
        let session = Session::new_from_starter(&options).expect("starter");
        let hidden = BTreeSet::new();
        let mut camera = Camera::default_for(ViewKind::Perspective3D);
        for x in [-1500.0, -300.0, 700.0, 1900.0] {
            camera.look_at(DVec3::new(x, 0.0, 3000.0), DVec3::new(x + 10.0, 900.0, 0.0));
            let start = compute_block_draw_start(
                &session,
                &hidden,
                &camera,
                [0.5, 0.5],
                1.5,
                16.0,
                false,
                None,
            );
            let (at, normal) = start.expect("terrain");
            if normal == DVec3::Z {
                assert_eq!(at, (at / 16.0).round() * 16.0, "{at}");
            }
        }
    }
}
