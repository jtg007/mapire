//! Hybrid Smart Block-Cage drag controllers: direct 6-face resize, 3D Rotate Rings (15° snap /
//! `Ctrl` smooth), and convex Vertex (`1`) / Edge (`2`) deformation via `omni-commands`.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_session::{Aabb, Command, FaceSelector, PositionSpec, Session};
use omni_view::{
    Camera, FaceHandleFilter, GizmoHandle, GizmoMode, pick_block_face_handle_in_view,
    pick_rotate_gizmo_in_view, project_ray_to_axis, ray_ring_angle_deg, snap_scalar,
    wrapped_angle_delta_deg,
};

use crate::gui::grounding::magnetic_face_snap_coord;
use crate::gui::state::EditorUiState;
use crate::gui::tools_drag_subobj::{
    compute_subobj_deform_delta, pick_subobj_handle, selected_editable_block, try_begin_subobj_drag,
};
use crate::gui::tools_helpers::{selection_bounds, selection_gizmo_origin};

const ROTATE_SNAP_DEG: f64 = 15.0;

/// Live visual preview state held by `ToolController` during interactive drags.
#[derive(Debug, Clone, Default)]
pub(crate) struct DragPreviewState {
    pub box_preview: Option<Aabb>,
    pub move_preview_delta: Option<DVec3>,
    pub rotate_preview: Option<([f64; 3], [f64; 3], f64)>,
    pub deform_preview_moves: Vec<([f64; 3], [f64; 3])>,
    pub deform_z_lock_guide: Option<(DVec3, DVec3, f64)>,
    pub face_resize_preview: Option<(usize, f64)>,
}

impl DragPreviewState {
    pub(crate) fn clear(&mut self) {
        self.box_preview = None;
        self.move_preview_delta = None;
        self.rotate_preview = None;
        self.deform_preview_moves.clear();
        self.deform_z_lock_guide = None;
        self.face_resize_preview = None;
    }
}

/// Drag states handled by the Hybrid Studio Gizmo & Smart Block-Cage (`Paket 3.1b` + `4.1a`).
#[derive(Debug, Clone)]
pub(crate) enum CageDrag {
    FaceResize {
        block_id: String,
        face_index: usize,
        face_normal: DVec3,
        face_center: DVec3,
        start_axis_s: Option<f64>,
        start_world: DVec3,
    },
    RotateRing {
        handle: GizmoHandle,
        pivot: DVec3,
        axis: DVec3,
        start_angle_deg: f64,
    },
    DeformHandle {
        block_id: String,
        handle: GizmoHandle,
        orig_points: Vec<DVec3>,
        anchor: DVec3,
        start_world: DVec3,
        axis_lock: Option<DVec3>,
        start_axis_s: Option<f64>,
    },
}

/// Shared viewport/camera context for screen-space Smart Block-Cage & Rotate picking.
#[derive(Clone, Copy)]
pub(crate) struct CagePickCtx<'a> {
    pub session: &'a Session,
    pub ui_state: &'a EditorUiState,
    pub camera: &'a Camera,
    pub norm: [f64; 2],
    pub aspect: f64,
    pub pane_h_px: f64,
    pub gizmo_radius: f64,
    pub shift: bool,
    pub alt: bool,
}

/// Hit-tests Smart Block-Cage handles (`FaceResize`, `RotateRing`, `SubAxis`, `Vertex`, `Edge`).
pub(crate) fn pick_cage_handle(
    ctx: CagePickCtx<'_>,
    face_filter: FaceHandleFilter,
) -> Option<GizmoHandle> {
    match ctx.ui_state.gizmo_mode {
        GizmoMode::Universal => {
            let (_, blk) = selected_editable_block(ctx.session, ctx.ui_state)?;
            pick_block_face_handle_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                blk,
                ctx.gizmo_radius,
                face_filter,
            )
            .map(|(idx, _, _)| GizmoHandle::FaceResize(idx))
        }
        GizmoMode::Rotate => {
            let bounds = selection_bounds(ctx.session)?;
            let pivot = selection_gizmo_origin(ctx.session, &bounds);
            pick_rotate_gizmo_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                pivot,
                ctx.gizmo_radius,
            )
        }
        GizmoMode::Vertex | GizmoMode::Edge => pick_subobj_handle(ctx),
    }
}

/// Attempts to start a Smart Block-Cage / Rotate / Vertex / Edge drag at `ctx.norm`.
pub(crate) fn try_begin_cage_drag(
    ctx: CagePickCtx<'_>,
    face_filter: FaceHandleFilter,
) -> Option<(CageDrag, GizmoHandle)> {
    let ray = ctx.camera.screen_ray(ctx.norm[0], ctx.norm[1], ctx.aspect);
    match ctx.ui_state.gizmo_mode {
        GizmoMode::Universal => {
            let (block_id, blk) = selected_editable_block(ctx.session, ctx.ui_state)?;
            let (face_index, face_center, face_normal) = pick_block_face_handle_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                blk,
                ctx.gizmo_radius,
                face_filter,
            )?;
            let start_axis_s = project_ray_to_axis(ray, face_center, face_normal);
            let start_world = ctx
                .camera
                .project_screen_to_work_plane(ctx.norm[0], ctx.norm[1], ctx.aspect, face_center)
                .unwrap_or(face_center);
            Some((
                CageDrag::FaceResize {
                    block_id,
                    face_index,
                    face_normal,
                    face_center,
                    start_axis_s,
                    start_world,
                },
                GizmoHandle::FaceResize(face_index),
            ))
        }
        GizmoMode::Rotate => {
            let bounds = selection_bounds(ctx.session)?;
            let pivot = selection_gizmo_origin(ctx.session, &bounds);
            let handle = pick_rotate_gizmo_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                pivot,
                ctx.gizmo_radius,
            )?;
            let axis = handle.rotate_axis_dir()?;
            let start_angle_deg = ray_ring_angle_deg(ray, pivot, axis)?;
            Some((
                CageDrag::RotateRing {
                    handle,
                    pivot,
                    axis,
                    start_angle_deg,
                },
                handle,
            ))
        }
        GizmoMode::Vertex | GizmoMode::Edge => try_begin_subobj_drag(ctx),
    }
}

/// Computes the signed face-resize delta (HU) for `CageDrag::FaceResize`, with grid + magnetic
/// neighbor face-snap unless `ctrl` is held.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_face_resize_delta(
    session: Option<&Session>,
    hidden: &BTreeSet<String>,
    block_id: &str,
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
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let raw_delta = if let Some(s0) = start_axis_s
        && let Some(s1) = project_ray_to_axis(ray, face_center, face_normal)
    {
        s1 - s0
    } else {
        let cur_world =
            camera.project_screen_to_work_plane(norm[0], norm[1], aspect, face_center)?;
        (cur_world - start_world).dot(face_normal)
    };
    if ctrl {
        return Some(raw_delta);
    }
    // Evaluate magnetic snap against the raw cursor coordinate (only once the user actually drags)
    // so nearby neighbors don't cause false zero-drag jumps and coarse grids still snap cleanly.
    if raw_delta.abs() >= 1.0
        && let Some(sess) = session
    {
        let ax = face_normal.abs();
        let comp = if ax.x > 0.999 {
            Some(0)
        } else if ax.y > 0.999 {
            Some(1)
        } else if ax.z > 0.999 {
            Some(2)
        } else {
            None
        };
        if let Some(c) = comp {
            let cur_coord = face_center.to_array()[c];
            let signed = face_normal.to_array()[c].signum();
            let raw_coord = cur_coord + raw_delta * signed;
            let exclude = BTreeSet::from([block_id.to_owned()]);
            let mag = magnetic_face_snap_coord(sess, hidden, face_normal, raw_coord, &exclude);
            if (mag - raw_coord).abs() > 1e-4 {
                return Some((mag - cur_coord) * signed);
            }
        }
    }
    Some(snap_scalar(raw_delta, grid))
}

/// Computes the signed rotation angle (degrees) for `CageDrag::RotateRing` (`15°` snap, or smooth
/// `0.1°` when `ctrl` is held).
pub(crate) fn compute_rotate_delta_deg(
    pivot: DVec3,
    axis: DVec3,
    start_angle_deg: f64,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> Option<f64> {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let cur_deg = ray_ring_angle_deg(ray, pivot, axis)?;
    let raw = wrapped_angle_delta_deg(start_angle_deg, cur_deg);
    let angle = if ctrl {
        (raw * 10.0).round() * 0.1
    } else {
        snap_scalar(raw, ROTATE_SNAP_DEG)
    };
    Some(angle)
}

/// Updates live visual previews (`face_resize_preview`, `rotate_preview`, `deform_preview_moves`)
/// for a `CageDrag`. Returns `true` when any preview value changed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_cage_drag_preview(
    drag: &CageDrag,
    preview: &mut DragPreviewState,
    session: Option<&Session>,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> bool {
    let grid = f64::from(ui_state.grid_size.max(1));
    match drag {
        CageDrag::FaceResize {
            block_id,
            face_index,
            face_normal,
            face_center,
            start_axis_s,
            start_world,
        } => {
            let hidden = session
                .map(|s| {
                    crate::gui::studio_42b_state::effective_hidden_ids(s, &ui_state.studio_42b)
                })
                .unwrap_or_default();
            let next = compute_face_resize_delta(
                session,
                &hidden,
                block_id,
                *face_center,
                *face_normal,
                *start_axis_s,
                *start_world,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            )
            .filter(|d| d.abs() >= 1e-4)
            .map(|d| (*face_index, d));
            if preview.face_resize_preview != next {
                preview.face_resize_preview = next;
                return true;
            }
            false
        }
        CageDrag::RotateRing {
            pivot,
            axis,
            start_angle_deg,
            ..
        } => {
            let next = compute_rotate_delta_deg(
                *pivot,
                *axis,
                *start_angle_deg,
                camera,
                norm,
                aspect,
                ctrl,
            )
            .filter(|a| a.abs() >= 0.05)
            .map(|a| (pivot.to_array(), axis.to_array(), a));
            if preview.rotate_preview != next {
                preview.rotate_preview = next;
                return true;
            }
            false
        }
        CageDrag::DeformHandle {
            block_id,
            orig_points,
            anchor,
            start_world,
            axis_lock,
            start_axis_s,
            ..
        } => {
            let hidden = session
                .map(|s| {
                    crate::gui::studio_42b_state::effective_hidden_ids(s, &ui_state.studio_42b)
                })
                .unwrap_or_default();
            let delta_opt = compute_subobj_deform_delta(
                session,
                &hidden,
                block_id,
                orig_points,
                *anchor,
                *start_world,
                *axis_lock,
                *start_axis_s,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            );
            let next: Vec<([f64; 3], [f64; 3])> = delta_opt
                .filter(|d| d.length_squared() >= 1e-6)
                .map(|delta| {
                    orig_points
                        .iter()
                        .map(|&p| (p.to_array(), (p + delta).to_array()))
                        .collect()
                })
                .unwrap_or_default();
            let next_guide =
                axis_lock.map(|ax| (*anchor, ax, delta_opt.map_or(0.0, |d| d.dot(ax))));
            let changed =
                preview.deform_preview_moves != next || preview.deform_z_lock_guide != next_guide;
            if changed {
                preview.deform_preview_moves = next;
                preview.deform_z_lock_guide = next_guide;
                return true;
            }
            false
        }
    }
}

/// Commits a finished `CageDrag` atomically via `Session::apply(&[Command])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_cage_drag(
    drag: CageDrag,
    session: &mut Session,
    ui_state: &mut EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> Result<bool, String> {
    let grid = f64::from(ui_state.grid_size.max(1));
    match drag {
        CageDrag::FaceResize {
            block_id,
            face_index,
            face_normal,
            face_center,
            start_axis_s,
            start_world,
        } => {
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let Some(delta) = compute_face_resize_delta(
                Some(session),
                &hidden,
                &block_id,
                face_center,
                face_normal,
                start_axis_s,
                start_world,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            ) else {
                return Ok(false);
            };
            if delta.abs() < 1e-4 {
                return Ok(false);
            }
            session
                .apply(&[Command::ExtrudeFace {
                    target: block_id,
                    face: FaceSelector::Index(face_index),
                    delta,
                    texture_lock: ui_state.face_edit.texture_lock,
                    scale_lock: ui_state.face_edit.scale_lock,
                }])
                .map_err(|e| e.to_string())?;
            Ok(true)
        }
        CageDrag::RotateRing {
            pivot,
            axis,
            start_angle_deg,
            ..
        } => {
            let Some(angle_deg) =
                compute_rotate_delta_deg(pivot, axis, start_angle_deg, camera, norm, aspect, ctrl)
            else {
                return Ok(false);
            };
            if angle_deg.abs() < 0.05 {
                return Ok(false);
            }
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let targets = crate::gui::prop_companions::expand_targets_with_companions(
                session,
                &hidden,
                &session.selection(),
                ui_state.link_prop_companions,
            );
            let cmds: Vec<Command> = targets
                .into_iter()
                .map(|target| Command::Rotate {
                    target,
                    pivot: Some(PositionSpec::Absolute(pivot.to_array())),
                    axis: Some(axis.to_array()),
                    angle_deg,
                })
                .collect();
            if cmds.is_empty() {
                return Ok(false);
            }
            session.apply(&cmds).map_err(|e| e.to_string())?;
            Ok(true)
        }
        CageDrag::DeformHandle {
            block_id,
            orig_points,
            anchor,
            start_world,
            axis_lock,
            start_axis_s,
            ..
        } => {
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let Some(delta) = compute_subobj_deform_delta(
                Some(session),
                &hidden,
                &block_id,
                &orig_points,
                anchor,
                start_world,
                axis_lock,
                start_axis_s,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            ) else {
                return Ok(false);
            };
            if delta.length() < 1e-4 {
                return Ok(false);
            }
            let moves: Vec<([f64; 3], [f64; 3])> = orig_points
                .into_iter()
                .map(|p| (p.to_array(), (p + delta).to_array()))
                .collect();
            session
                .apply(&[Command::DeformBlock {
                    target: block_id,
                    moves,
                }])
                .map_err(|e| e.to_string())?;
            ui_state.clear_sub_selection();
            Ok(true)
        }
    }
}
