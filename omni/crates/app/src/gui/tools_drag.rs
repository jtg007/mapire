use glam::DVec3;
use omni_session::{Command, FaceSelector, Session};
use omni_view::{Camera, GizmoHandle, ViewKind, pick_marquee_ids_with_options, snap_to_grid};

use crate::gui::state::{EditMode, EditorUiState};
use crate::gui::tools_drag_cage::{
    CageDrag, DragPreviewState, commit_cage_drag, update_cage_drag_preview,
};
pub(crate) use crate::gui::tools_drag_gizmo::{
    pick_active_gizmo, try_begin_face_extrude, try_begin_gizmo_drag,
};
use crate::gui::tools_drag_subobj::handle_select_click;
use crate::gui::tools_draw_box::{commit_draw_box_drag, preview_draw_box_bounds};
use crate::gui::tools_helpers::{
    PropGroundFollow, build_prop_ground_follow, commit_translation, eval_extrude_delta,
    eval_gizmo_move_delta, hit_selected_point, selection_reference_point,
};
pub(crate) use crate::gui::tools_helpers::{all_visible_ids, selected_face_handle};

/// Active interactive mouse drag state held by `ToolController`.
#[derive(Debug, Clone)]
pub(crate) enum ActiveDrag {
    MoveSelection {
        start_norm: [f64; 2],
        ref_point: DVec3,
        ground_follow: Option<PropGroundFollow>,
    },
    GizmoMove {
        handle: GizmoHandle,
        origin: DVec3,
        start_scalar: f64,
        start_plane_pt: DVec3,
    },
    DrawBox {
        start_world: DVec3,
        work_normal: DVec3,
    },
    ExtrudeFace {
        block_id: String,
        face_index: usize,
        face_normal: DVec3,
        face_center: DVec3,
        start_axis_s: Option<f64>,
        start_world: DVec3,
    },
    Marquee {
        view_kind: ViewKind,
        start_norm: [f64; 2],
        current_norm: [f64; 2],
        additive: bool,
    },
    Cage(CageDrag),
}

impl ActiveDrag {
    pub(crate) const fn gizmo_handle(&self) -> Option<GizmoHandle> {
        match self {
            Self::GizmoMove { handle, .. } => Some(*handle),
            Self::ExtrudeFace { .. } => Some(GizmoHandle::FacePull),
            Self::Cage(CageDrag::FaceResize { face_index, .. }) => {
                Some(GizmoHandle::FaceResize(*face_index))
            }
            Self::Cage(CageDrag::RotateRing { handle, .. })
            | Self::Cage(CageDrag::DeformHandle { handle, .. }) => Some(*handle),
            _ => None,
        }
    }

    pub(crate) const fn rotate_start_angle_deg(&self) -> Option<f64> {
        match self {
            Self::Cage(CageDrag::RotateRing {
                start_angle_deg, ..
            }) => Some(*start_angle_deg),
            _ => None,
        }
    }

    pub(crate) const fn face_resize_normal(&self) -> Option<DVec3> {
        match self {
            Self::Cage(CageDrag::FaceResize { face_normal, .. }) => Some(*face_normal),
            _ => None,
        }
    }
}

/// Updates live drag preview state (`box_preview`, `move_preview_delta`, Rotate/Deform/FaceResize,
/// or `Marquee` corner). Returns `true` when any visual preview value changed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_drag_preview(
    drag: &mut ActiveDrag,
    preview: &mut DragPreviewState,
    session: Option<&Session>,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> bool {
    let grid = f64::from(ui_state.grid_size);
    match drag {
        ActiveDrag::DrawBox {
            start_world,
            work_normal,
        } => {
            let next = preview_draw_box_bounds(
                *start_world,
                *work_normal,
                ui_state,
                camera,
                norm,
                aspect,
                ctrl,
            );
            if preview.box_preview != next {
                preview.box_preview = next;
                return true;
            }
            false
        }
        ActiveDrag::MoveSelection {
            start_norm,
            ref_point,
            ground_follow,
        } => {
            let next = eval_free_move_delta(
                camera,
                *start_norm,
                norm,
                aspect,
                *ref_point,
                grid,
                ctrl,
                ground_follow.as_ref(),
            );
            if preview.move_preview_delta != next {
                preview.move_preview_delta = next;
                return true;
            }
            false
        }
        ActiveDrag::GizmoMove {
            handle,
            origin,
            start_scalar,
            start_plane_pt,
        } => {
            let next = eval_gizmo_move_delta(
                *handle,
                *origin,
                *start_scalar,
                *start_plane_pt,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            )
            .filter(|d| d.length_squared() >= 1e-6);
            if preview.move_preview_delta != next {
                preview.move_preview_delta = next;
                return true;
            }
            false
        }
        ActiveDrag::ExtrudeFace {
            face_normal,
            face_center,
            start_axis_s,
            start_world,
            ..
        } => {
            let next = eval_extrude_delta(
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
            .filter(|d| d.abs() >= 1e-6)
            .map(|d| *face_normal * d);
            if preview.move_preview_delta != next {
                preview.move_preview_delta = next;
                return true;
            }
            false
        }
        ActiveDrag::Marquee { current_norm, .. } => {
            let changed = current_norm[0] != norm[0] || current_norm[1] != norm[1];
            *current_norm = norm;
            changed
        }
        ActiveDrag::Cage(cage) => {
            update_cage_drag_preview(cage, preview, session, ui_state, camera, norm, aspect, ctrl)
        }
    }
}

/// Commits an active drag strictly through `Session::apply(&[Command])` (or selection update).
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_active_drag(
    drag: ActiveDrag,
    session: &mut Session,
    ui_state: &mut EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    gizmo_scale_hu: f64,
    shift: bool,
    ctrl: bool,
) -> Result<bool, String> {
    let grid = f64::from(ui_state.grid_size);
    match drag {
        ActiveDrag::MoveSelection {
            start_norm,
            ref_point,
            ground_follow,
        } => {
            let Some(delta) = eval_free_move_delta(
                camera,
                start_norm,
                norm,
                aspect,
                ref_point,
                grid,
                ctrl,
                ground_follow.as_ref(),
            ) else {
                return Ok(false);
            };
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            commit_translation(
                session,
                &hidden,
                delta,
                shift,
                ui_state.face_edit.texture_lock,
                ui_state.link_prop_companions,
            )
        }
        ActiveDrag::GizmoMove {
            handle,
            origin,
            start_scalar,
            start_plane_pt,
        } => {
            let Some(delta) = eval_gizmo_move_delta(
                handle,
                origin,
                start_scalar,
                start_plane_pt,
                camera,
                norm,
                aspect,
                grid,
                ctrl,
            ) else {
                return Ok(false);
            };
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            commit_translation(
                session,
                &hidden,
                delta,
                shift,
                ui_state.face_edit.texture_lock,
                ui_state.link_prop_companions,
            )
        }
        ActiveDrag::DrawBox {
            start_world,
            work_normal,
        } => commit_draw_box_drag(
            start_world,
            work_normal,
            session,
            ui_state,
            camera,
            norm,
            aspect,
            ctrl,
        ),
        ActiveDrag::ExtrudeFace {
            block_id,
            face_index,
            face_normal,
            face_center,
            start_axis_s,
            start_world,
        } => {
            let Some(delta) = eval_extrude_delta(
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
            if delta.abs() < 1e-6 {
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
        ActiveDrag::Marquee {
            start_norm,
            additive,
            ..
        } => {
            if (norm[0] - start_norm[0]).abs() < 0.004 && (norm[1] - start_norm[1]).abs() < 0.004 {
                // Treat tiny pointer jitter during a click as a normal point click instead of
                // silently swallowing the selection attempt.
                handle_select_click(
                    session,
                    ui_state,
                    camera,
                    start_norm,
                    aspect,
                    pane_h_px,
                    gizmo_scale_hu,
                    additive || shift,
                )?;
                return Ok(true);
            }
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let hits = pick_marquee_ids_with_options(
                session.map(),
                &hidden,
                ui_state.show_tool_brushes,
                camera,
                aspect,
                start_norm,
                norm,
            );
            if additive || shift {
                let mut sel = session.selection_set().clone();
                sel.extend(hits);
                session.set_selection(sel);
            } else {
                session.set_selection(hits);
            }
            ui_state.selected_face = None;
            Ok(true)
        }
        ActiveDrag::Cage(cage) => {
            commit_cage_drag(cage, session, ui_state, camera, norm, aspect, ctrl)
        }
    }
}

/// Resolves the active drag mode for `ToolKind::Select` (Marquee vs Gizmo vs Face vs Move).
#[allow(clippy::too_many_arguments)]
pub(crate) fn begin_select_drag(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    gizmo_scale_hu: f64,
    viewport_marquee: bool,
    shift: bool,
    alt: bool,
) -> (ActiveDrag, Option<GizmoHandle>) {
    let subobj_mode = ui_state.edit_mode == EditMode::Object
        && matches!(
            ui_state.gizmo_mode,
            omni_view::GizmoMode::Vertex | omni_view::GizmoMode::Edge
        );
    if session.selection().is_empty() {
        return (
            ActiveDrag::Marquee {
                view_kind: camera.kind,
                start_norm: norm,
                current_norm: norm,
                additive: shift,
            },
            None,
        );
    }
    if alt && subobj_mode {
        if let Some((gizmo_drag, handle)) = try_begin_gizmo_drag(
            session,
            ui_state,
            camera,
            norm,
            aspect,
            pane_h_px,
            gizmo_scale_hu,
            viewport_marquee,
            shift,
            alt,
        ) {
            return (gizmo_drag, Some(handle));
        }
        return (
            ActiveDrag::Marquee {
                view_kind: camera.kind,
                start_norm: norm,
                current_norm: norm,
                additive: shift,
            },
            None,
        );
    }
    if alt {
        return (
            ActiveDrag::Marquee {
                view_kind: camera.kind,
                start_norm: norm,
                current_norm: norm,
                additive: shift,
            },
            None,
        );
    }
    if let Some((gizmo_drag, handle)) = try_begin_gizmo_drag(
        session,
        ui_state,
        camera,
        norm,
        aspect,
        pane_h_px,
        gizmo_scale_hu,
        viewport_marquee,
        shift,
        alt,
    ) {
        return (gizmo_drag, Some(handle));
    }
    if ui_state.edit_mode == EditMode::Face
        && let Some(extrude) = try_begin_face_extrude(session, ui_state, camera, norm, aspect)
    {
        return (extrude, None);
    }
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let selected_hit = hit_selected_point(
        session,
        &hidden,
        camera,
        norm,
        aspect,
        pane_h_px,
        ui_state.show_tool_brushes,
        ui_state.studio_43a.z_cutaway_max,
    );
    if viewport_marquee && !shift && selected_hit.is_none() {
        return (
            ActiveDrag::Marquee {
                view_kind: camera.kind,
                start_norm: norm,
                current_norm: norm,
                additive: false,
            },
            None,
        );
    }
    let ref_point = selected_hit
        .or_else(|| selection_reference_point(session))
        .unwrap_or(DVec3::ZERO);
    let ground_follow = build_prop_ground_follow(session, &hidden, camera);
    (
        ActiveDrag::MoveSelection {
            start_norm: norm,
            ref_point,
            ground_follow,
        },
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_free_move_delta(
    camera: &Camera,
    start_norm: [f64; 2],
    norm: [f64; 2],
    aspect: f64,
    ref_point: DVec3,
    grid: f64,
    ctrl: bool,
    ground_follow: Option<&PropGroundFollow>,
) -> Option<DVec3> {
    let raw = camera.drag_delta(start_norm, norm, aspect, ref_point)?;
    if !raw.is_finite() || raw.length() > 16_384.0 {
        return None;
    }
    let mut delta = if ctrl { raw } else { snap_to_grid(raw, grid) };
    if let Some(gf) = ground_follow {
        delta.z = gf.delta_z(delta.x, delta.y);
    }
    (delta.length_squared() >= 1e-6).then_some(delta)
}
