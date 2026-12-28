//! 3D gizmo hit-testing and constrained gizmo/face-extrude drag initiation for `tools_drag.rs`.

use omni_session::Session;
use omni_view::{
    Camera, FaceHandleFilter, GizmoHandle, GizmoMode, move_gizmo_radius,
    pick_face_pull_gizmo_in_view, pick_move_gizmo_in_view, project_ray_to_axis,
};

use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::tools_drag::ActiveDrag;
use crate::gui::tools_drag_cage::{CagePickCtx, pick_cage_handle, try_begin_cage_drag};
use crate::gui::tools_drag_subobj::selected_editable_block;
use crate::gui::tools_helpers::{
    build_prop_ground_follow, selected_face_drag_info, selected_face_handle, selection_bounds,
    selection_gizmo_origin,
};

/// Hit-tests the currently displayed 3D gizmo handle (Face Pull, Move/Cage, Rotate, Vertex, Edge).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_active_gizmo(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    gizmo_scale_hu: f64,
) -> Option<GizmoHandle> {
    if ui_state.tool != ToolKind::Select {
        return None;
    }
    if ui_state.edit_mode == EditMode::Face {
        let fh = selected_face_handle(session, ui_state)?;
        let eff_r = if gizmo_scale_hu > 1.0 {
            gizmo_scale_hu
        } else {
            fh.radius
        };
        return pick_face_pull_gizmo_in_view(
            camera, norm, aspect, pane_h_px, fh.center, fh.normal, eff_r,
        )
        .then_some(GizmoHandle::FacePull);
    }
    let bounds = selection_bounds(session)?;
    let gizmo_origin = selection_gizmo_origin(session, &bounds);
    let eff_r = if gizmo_scale_hu > 1.0 {
        gizmo_scale_hu
    } else {
        move_gizmo_radius(&bounds)
    };
    let ctx = CagePickCtx {
        session,
        ui_state,
        camera,
        norm,
        aspect,
        pane_h_px,
        gizmo_radius: eff_r,
        shift: false,
        alt: false,
    };
    match ui_state.gizmo_mode {
        GizmoMode::Universal => pick_cage_handle(ctx, FaceHandleFilter::FrontOnly)
            .or_else(|| {
                pick_move_gizmo_in_view(camera, norm, aspect, pane_h_px, gizmo_origin, eff_r)
            })
            .or_else(|| pick_cage_handle(ctx, FaceHandleFilter::RearOnly)),
        GizmoMode::Rotate => pick_cage_handle(ctx, FaceHandleFilter::Any),
        GizmoMode::Vertex | GizmoMode::Edge => pick_cage_handle(ctx, FaceHandleFilter::Any)
            .or_else(|| {
                selected_editable_block(session, ui_state)
                    .is_none()
                    .then(|| {
                        pick_move_gizmo_in_view(
                            camera,
                            norm,
                            aspect,
                            pane_h_px,
                            gizmo_origin,
                            eff_r,
                        )
                    })
                    .flatten()
            }),
    }
}

/// Attempts to start a constrained 3D Gizmo Move, Smart Cage Face-Resize, Rotate Ring,
/// Vertex/Edge deform, or Face-Pull Arrow drag at `norm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_begin_gizmo_drag(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    gizmo_scale_hu: f64,
    allow_universal_cage: bool,
    shift: bool,
    alt: bool,
) -> Option<(ActiveDrag, GizmoHandle)> {
    if ui_state.tool != ToolKind::Select {
        return None;
    }
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    if ui_state.edit_mode == EditMode::Face {
        let fh = selected_face_handle(session, ui_state)?;
        let eff_r = if gizmo_scale_hu > 1.0 {
            gizmo_scale_hu
        } else {
            fh.radius
        };
        if !pick_face_pull_gizmo_in_view(
            camera, norm, aspect, pane_h_px, fh.center, fh.normal, eff_r,
        ) {
            return None;
        }
        let start_s = project_ray_to_axis(ray, fh.center, fh.normal);
        let start_world = camera
            .project_screen_to_work_plane(norm[0], norm[1], aspect, fh.center)
            .unwrap_or(fh.center);
        return Some((
            ActiveDrag::ExtrudeFace {
                block_id: fh.block_id,
                face_index: fh.face_index,
                face_normal: fh.normal,
                face_center: fh.center,
                start_axis_s: start_s,
                start_world,
            },
            GizmoHandle::FacePull,
        ));
    }

    let bounds = selection_bounds(session)?;
    let origin = selection_gizmo_origin(session, &bounds);
    let eff_r = if gizmo_scale_hu > 1.0 {
        gizmo_scale_hu
    } else {
        move_gizmo_radius(&bounds)
    };
    let ctx = CagePickCtx {
        session,
        ui_state,
        camera,
        norm,
        aspect,
        pane_h_px,
        gizmo_radius: eff_r,
        shift,
        alt,
    };

    if matches!(
        ui_state.gizmo_mode,
        GizmoMode::Rotate | GizmoMode::Vertex | GizmoMode::Edge
    ) {
        if let Some((cage_drag, h)) = try_begin_cage_drag(ctx, FaceHandleFilter::Any) {
            return Some((ActiveDrag::Cage(cage_drag), h));
        }
        if ui_state.gizmo_mode == GizmoMode::Rotate
            || selected_editable_block(session, ui_state).is_some()
        {
            return None;
        }
    }

    if allow_universal_cage
        && ui_state.gizmo_mode == GizmoMode::Universal
        && let Some((cage_drag, h)) = try_begin_cage_drag(ctx, FaceHandleFilter::FrontOnly)
    {
        return Some((ActiveDrag::Cage(cage_drag), h));
    }

    let move_hit = pick_move_gizmo_in_view(camera, norm, aspect, pane_h_px, origin, eff_r);
    if allow_universal_cage
        && move_hit.is_none()
        && ui_state.gizmo_mode == GizmoMode::Universal
        && let Some((cage_drag, h)) = try_begin_cage_drag(ctx, FaceHandleFilter::RearOnly)
    {
        return Some((ActiveDrag::Cage(cage_drag), h));
    }

    let handle = move_hit?;
    if handle == GizmoHandle::CenterFree {
        let hidden =
            crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
        return Some((
            ActiveDrag::MoveSelection {
                start_norm: norm,
                ref_point: origin,
                ground_follow: build_prop_ground_follow(session, &hidden, camera),
            },
            GizmoHandle::CenterFree,
        ));
    }

    if let Some(axis) = handle.axis_dir() {
        let start_scalar = project_ray_to_axis(ray, origin, axis)?;
        Some((
            ActiveDrag::GizmoMove {
                handle,
                origin,
                start_scalar,
                start_plane_pt: origin,
            },
            handle,
        ))
    } else if let Some(plane_n) = handle.plane_normal() {
        let start_plane_pt = Camera::project_ray_to_plane(ray, origin, plane_n)?;
        Some((
            ActiveDrag::GizmoMove {
                handle,
                origin,
                start_scalar: 0.0,
                start_plane_pt,
            },
            handle,
        ))
    } else {
        None
    }
}

/// Begins a Face-Mode (`3`) extrusion drag even when starting off the arrow handle.
pub(crate) fn try_begin_face_extrude(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
) -> Option<ActiveDrag> {
    if let Some(fh) = selected_face_handle(session, ui_state) {
        let ray = camera.screen_ray(norm[0], norm[1], aspect);
        let start_axis_s = project_ray_to_axis(ray, fh.center, fh.normal);
        let start_world = camera
            .project_screen_to_work_plane(norm[0], norm[1], aspect, fh.center)
            .unwrap_or(fh.center);
        return Some(ActiveDrag::ExtrudeFace {
            block_id: fh.block_id,
            face_index: fh.face_index,
            face_normal: fh.normal,
            face_center: fh.center,
            start_axis_s,
            start_world,
        });
    }
    let (block_id, face_index, face_normal, start_world) =
        selected_face_drag_info(session, ui_state, camera, norm, aspect)?;
    Some(ActiveDrag::ExtrudeFace {
        block_id,
        face_index,
        face_normal,
        face_center: start_world,
        start_axis_s: None,
        start_world,
    })
}
