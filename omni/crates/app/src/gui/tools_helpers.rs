use std::collections::BTreeSet;

use glam::DVec3;
use omni_session::{Aabb, Command, Session};
use omni_view::{
    Camera, GizmoHandle, ScenePicker, ViewKind, block_has_displacement,
    compute_selection_bounds_with_model_bounds, face_pull_gizmo_radius, is_invisible_shell_block,
    project_ray_to_axis, snap_scalar, snap_to_grid,
};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::look_adapter::build_selection_state;
use crate::gui::state::{EditMode, EditorUiState};
use crate::gui::tools_drag_subobj::selected_editable_block;

/// Projects a `Block (B)` drag point onto the exact draw plane `(start_world, work_normal)`,
/// snapping ONLY the two tangent axes (pinning the normal component to `start_world`) unless `ctrl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_draw_box_point(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    start_world: DVec3,
    work_normal: DVec3,
    grid: f64,
    ctrl: bool,
) -> Option<DVec3> {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let raw = Camera::project_ray_to_plane(ray, start_world, work_normal)?;
    if ctrl {
        return Some(raw);
    }
    let ax = work_normal.abs();
    if ax.x > 0.5 {
        Some(DVec3::new(
            start_world.x,
            snap_scalar(raw.y, grid),
            snap_scalar(raw.z, grid),
        ))
    } else if ax.y > 0.5 {
        Some(DVec3::new(
            snap_scalar(raw.x, grid),
            start_world.y,
            snap_scalar(raw.z, grid),
        ))
    } else {
        Some(DVec3::new(
            snap_scalar(raw.x, grid),
            snap_scalar(raw.y, grid),
            start_world.z,
        ))
    }
}

pub(crate) fn compute_draw_box_bounds(
    start: DVec3,
    end: DVec3,
    work_normal: DVec3,
    depth: f64,
) -> Aabb {
    let mut min = start.min(end);
    let mut max = start.max(end);
    if (max.x - min.x).abs() < 1e-3 && work_normal.x.abs() > 0.5 {
        if work_normal.x > 0.0 {
            max.x = min.x + depth;
        } else {
            min.x = max.x - depth;
        }
    }
    if (max.y - min.y).abs() < 1e-3 && work_normal.y.abs() > 0.5 {
        if work_normal.y > 0.0 {
            max.y = min.y + depth;
        } else {
            min.y = max.y - depth;
        }
    }
    if (max.z - min.z).abs() < 1e-3 && work_normal.z.abs() > 0.5 {
        if work_normal.z > 0.0 {
            max.z = min.z + depth;
        } else {
            min.z = max.z - depth;
        }
    }
    Aabb { min, max }
}

pub(crate) fn selection_bounds(session: &Session) -> Option<Aabb> {
    selection_bounds_with_hidden(session, session.hidden_ids())
}

pub(crate) fn selection_bounds_with_hidden(
    session: &Session,
    hidden: &BTreeSet<String>,
) -> Option<Aabb> {
    let sel_state = build_selection_state(session.map(), hidden, session.selection_set());
    let model_bounds = collect_entity_model_bounds(session.map());
    compute_selection_bounds_with_model_bounds(session.map(), &sel_state, &model_bounds)
}

pub(crate) fn selection_reference_point(session: &Session) -> Option<DVec3> {
    selection_bounds(session).map(|b| b.center())
}

pub(crate) fn selected_face_drag_info(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
) -> Option<(String, usize, DVec3, DVec3)> {
    let face_idx = ui_state.selected_face?;
    let (block_id, block) = selected_editable_block(session, ui_state)?;
    let face = block.faces.get(face_idx)?;
    let ref_pt = block.bounds().ok()?.center();
    let start_world = camera.project_screen_to_work_plane(norm[0], norm[1], aspect, ref_pt)?;
    Some((block_id, face_idx, face.plane.normal, start_world))
}

/// Returns `true` if the ray at `norm` hits an already-selected block or entity.
pub(crate) fn hit_is_selected(
    session: &Session,
    hidden: &BTreeSet<String>,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pick_tool_brushes: bool,
    z_cutaway_max: Option<f64>,
) -> bool {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let model_bounds = collect_entity_model_bounds(session.map());
    let picker =
        ScenePicker::build_with_options(session.map(), hidden, &model_bounds, pick_tool_brushes);
    picker
        .pick_with_cutaway(ray, z_cutaway_max)
        .is_some_and(|hit| session.selection_set().contains(hit.id()))
}

pub(crate) fn commit_translation(
    session: &mut Session,
    delta: DVec3,
    shift: bool,
    texture_lock: bool,
) -> Result<bool, String> {
    let selected = session.selection();
    if selected.is_empty() || delta.length_squared() < 1e-6 {
        return Ok(false);
    }
    let cmds: Vec<Command> = if shift {
        selected
            .into_iter()
            .map(|target| Command::Duplicate {
                target,
                offset: delta.to_array(),
                new_name: None,
            })
            .collect()
    } else {
        selected
            .into_iter()
            .map(|target| Command::Move {
                target,
                delta: Some(delta.to_array()),
                to: None,
                texture_lock,
            })
            .collect()
    };
    let summary = session.apply(&cmds).map_err(|e| e.to_string())?;
    if shift && !summary.created_ids.is_empty() {
        session.set_selection(summary.created_ids);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_gizmo_move_delta(
    handle: GizmoHandle,
    origin: DVec3,
    start_scalar: f64,
    start_plane_pt: DVec3,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Option<DVec3> {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    if let Some(axis) = handle.axis_dir() {
        let cur_s = project_ray_to_axis(ray, origin, axis)?;
        let raw = cur_s - start_scalar;
        let snapped = if ctrl { raw } else { snap_scalar(raw, grid) };
        Some(axis * snapped)
    } else if let Some(plane_n) = handle.plane_normal() {
        let cur_pt = Camera::project_ray_to_plane(ray, origin, plane_n)?;
        let raw = cur_pt - start_plane_pt;
        let planar = raw - plane_n * raw.dot(plane_n);
        let snapped = if ctrl {
            planar
        } else {
            let s = snap_to_grid(planar, grid);
            s - plane_n * s.dot(plane_n)
        };
        Some(snapped)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_extrude_delta(
    face_center: DVec3,
    face_normal: DVec3,
    start_axis_s: Option<f64>,
    start_world: DVec3,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Option<f64> {
    let raw_delta = if let Some(s0) = start_axis_s {
        let ray = camera.screen_ray(norm[0], norm[1], aspect);
        project_ray_to_axis(ray, face_center, face_normal).map(|s1| s1 - s0)
    } else {
        None
    }
    .or_else(|| {
        camera
            .project_screen_to_work_plane(norm[0], norm[1], aspect, start_world)
            .map(|end_world| (end_world - start_world).dot(face_normal))
    })?;

    Some(if ctrl {
        raw_delta
    } else {
        snap_scalar(raw_delta, grid)
    })
}

/// Returns all visible solid block & entity IDs in `session` for `Ctrl+A` Select All, excluding
/// invisible `TOOLS/TOOLSSKYBOX` & `TOOLS/TOOLSNODRAW` shell brushes unless `show_tool_brushes`.
pub(crate) fn all_visible_ids(
    session: &Session,
    hidden: &BTreeSet<String>,
    show_tool_brushes: bool,
) -> Vec<String> {
    let mut ids = Vec::new();
    for b in &session.map().blocks {
        if hidden.contains(&b.id) {
            continue;
        }
        if !show_tool_brushes && !block_has_displacement(b) && is_invisible_shell_block(b) {
            continue;
        }
        ids.push(b.id.clone());
    }
    for e in &session.map().entities {
        if !hidden.contains(&e.id) {
            ids.push(e.id.clone());
        }
    }
    ids
}

pub(crate) fn clip_plane_normal(view: ViewKind, fallback_camera: &Camera) -> DVec3 {
    match view {
        ViewKind::TopXY => DVec3::Z,
        ViewKind::FrontXZ => DVec3::Y,
        ViewKind::SideYZ => DVec3::X,
        ViewKind::Perspective3D => fallback_camera.work_plane_axes().2,
    }
}

pub(crate) fn clip_confirm_blocks(
    clip_points: &[DVec3],
    clip_view: Option<ViewKind>,
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    flip: bool,
) -> Result<bool, String> {
    if clip_points.len() < 2 {
        return Ok(false);
    }
    let targets: Vec<String> = session
        .selection()
        .into_iter()
        .filter(|id| {
            session.map().blocks.iter().any(|b| &b.id == id)
                || session
                    .map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
        })
        .collect();
    if targets.is_empty() {
        return Err("select a block before confirming a clip plane".to_owned());
    }
    let (p0, p1) = (clip_points[0], clip_points[1]);
    if (p1 - p0).length() < 1e-3 {
        return Err("clip points must be distinct".to_owned());
    }
    let view_normal = clip_plane_normal(clip_view.unwrap_or(camera.kind), camera);
    let p2 = p1 + view_normal * 64.0;
    let cmds: Vec<Command> = targets
        .into_iter()
        .map(|target| Command::ClipBlock {
            target,
            plane_points: [p0.to_array(), p1.to_array(), p2.to_array()],
            flip: Some(flip),
            cap_material: Some(ui_state.active_material.clone()),
            keep_both: false,
        })
        .collect();
    session.apply(&cmds).map_err(|e| e.to_string())?;
    Ok(true)
}

/// Resolved geometry of a single selected block face for Face-Mode (`3`) Pull Arrow picking.
#[derive(Debug, Clone)]
pub(crate) struct FaceHandleInfo {
    pub block_id: String,
    pub face_index: usize,
    pub center: DVec3,
    pub normal: DVec3,
    pub radius: f64,
}

/// Computes the canonical single-face handle when Face Mode (`3`) has one block face selected.
pub(crate) fn selected_face_handle(
    session: &Session,
    ui_state: &EditorUiState,
) -> Option<FaceHandleInfo> {
    if ui_state.edit_mode != EditMode::Face {
        return None;
    }
    let face_idx = ui_state.selected_face?;
    let (block_id, block) = selected_editable_block(session, ui_state)?;
    let rec = block.reconstruct().ok()?;
    let rface = rec.faces.iter().find(|f| f.face_index == face_idx)?;
    if rface.vertices.is_empty() {
        return None;
    }
    let inv_n = 1.0 / (rface.vertices.len() as f64);
    let center = rface.vertices.iter().copied().sum::<DVec3>() * inv_n;
    let radius = face_pull_gizmo_radius(&rface.vertices, center);
    Some(FaceHandleInfo {
        block_id,
        face_index: face_idx,
        center,
        normal: rface.normal_out,
        radius,
    })
}
