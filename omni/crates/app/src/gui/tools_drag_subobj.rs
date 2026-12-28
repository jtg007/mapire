//! Sub-object editing helpers for Paket 4.1a:
//! - Editable block resolution across world blocks AND brush-entity child blocks.
//! - Ortho stacked Column-Handle ("Spalten-Griff") picking (`Alt` isolates the front vertex/edge).
//! - 3D vertical Z-dragging in `Perspective3D` via BOTH the visible mini-axis triad
//!   (`SubAxisX/Y/Z`) AND `Shift+Drag` vertical Z-lock.
//! - Magnetic vertex-to-vertex snap/weld (`<= 8 HU`) during single-vertex drags.

use glam::DVec3;
use omni_session::{Block, Session};
use omni_view::{
    Camera, GizmoHandle, GizmoMode, PickHit, ScenePicker, pick_block_edge_column_in_view,
    pick_block_vertex_column_in_view, pick_sub_axis_gizmo_in_view, project_ray_to_axis,
    screen_space_gizmo_radius, snap_scalar, snap_to_grid,
};

use crate::gui::gizmo_overlay_2d::GIZMO_SCREEN_PX;
use crate::gui::host_models::{collect_entity_model_bounds, collect_entity_model_pick_bvhs};
use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::tools_drag::pick_active_gizmo;
use crate::gui::tools_drag_cage::{CageDrag, CagePickCtx};

/// Snap/weld radius (Hammer Units) when dragging a single vertex onto another vertex (`!ctrl`).
const VERTEX_SNAP_RADIUS_HU: f64 = 8.0;

/// Resolves the active editable `(block_id, &Block)` for BOTH a single selected world block AND
/// the active child block of a single selected brush entity (`selected_sub_block_id` or `[0]`).
pub(crate) fn selected_editable_block<'a>(
    session: &'a Session,
    ui_state: &EditorUiState,
) -> Option<(String, &'a Block)> {
    let sel = session.selection();
    if sel.len() != 1 {
        return None;
    }
    let id = &sel[0];
    if let Some(block) = session.map().blocks.iter().find(|b| &b.id == id) {
        return Some((block.id.clone(), block));
    }
    let entity = session.map().entities.iter().find(|e| &e.id == id)?;
    if !entity.is_brush_entity() || entity.blocks.is_empty() {
        return None;
    }
    let child = ui_state
        .selected_sub_block_id
        .as_deref()
        .and_then(|bid| entity.blocks.iter().find(|b| b.id == bid))
        .or_else(|| entity.blocks.first())?;
    Some((child.id.clone(), child))
}

/// Returns `(block_id, anchor, points)` for the active `Perspective3D` sub-element mini-triad.
pub(crate) fn active_sub_triad(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
) -> Option<(String, DVec3, Vec<DVec3>)> {
    if camera.kind.is_ortho() {
        return None;
    }
    let (bid, pts) = active_sub_points(session, ui_state)?;
    let inv = 1.0 / (pts.len() as f64);
    let anchor = pts.iter().copied().sum::<DVec3>() * inv;
    Some((bid, anchor, pts))
}

/// Block id and points of the vertex/edge picked in `Vertex` or `Edge` mode.
pub(crate) fn active_sub_points(
    session: &Session,
    ui_state: &EditorUiState,
) -> Option<(String, Vec<DVec3>)> {
    if ui_state.tool != ToolKind::Select || ui_state.edit_mode != EditMode::Object {
        return None;
    }
    let (edit_id, _) = selected_editable_block(session, ui_state)?;
    let (bid, pts) = match ui_state.gizmo_mode {
        GizmoMode::Vertex => ui_state.selected_sub_vertex.as_ref()?,
        GizmoMode::Edge => ui_state.selected_sub_edge.as_ref()?,
        _ => return None,
    };
    (bid == &edit_id && !pts.is_empty()).then(|| (bid.clone(), pts.clone()))
}

/// Shared world-space radius (HU) for the compact `Perspective3D` mini-axis triad (`SubAxisX/Y/Z`).
pub(crate) fn sub_triad_radius(camera: &Camera, anchor: DVec3, pane_h_px: f64) -> f64 {
    screen_space_gizmo_radius(camera, anchor, pane_h_px, GIZMO_SCREEN_PX)
}

/// Hit-tests sub-object handles (`SubAxisX/Y/Z` mini-triad first in `Perspective3D`, then Ortho
/// vertex/edge columns honoring `Alt` single-element isolation).
pub(crate) fn pick_subobj_handle(ctx: CagePickCtx<'_>) -> Option<GizmoHandle> {
    if let Some((_, anchor, _)) = active_sub_triad(ctx.session, ctx.ui_state, ctx.camera) {
        let r = sub_triad_radius(ctx.camera, anchor, ctx.pane_h_px);
        if let Some(axis_h) =
            pick_sub_axis_gizmo_in_view(ctx.camera, ctx.norm, ctx.aspect, ctx.pane_h_px, anchor, r)
        {
            return Some(axis_h);
        }
    }
    let (_, blk) = selected_editable_block(ctx.session, ctx.ui_state)?;
    match ctx.ui_state.gizmo_mode {
        GizmoMode::Vertex => pick_block_vertex_column_in_view(
            ctx.camera,
            ctx.norm,
            ctx.aspect,
            ctx.pane_h_px,
            blk,
            ctx.alt,
        )
        .and_then(|c| c.indices.first().copied())
        .map(GizmoHandle::Vertex),
        GizmoMode::Edge => pick_block_edge_column_in_view(
            ctx.camera,
            ctx.norm,
            ctx.aspect,
            ctx.pane_h_px,
            blk,
            ctx.alt,
        )
        .and_then(|c| c.edge_indices.first().copied())
        .map(GizmoHandle::Edge),
        _ => None,
    }
}

/// Attempts to begin a Vertex/Edge deform drag supporting:
/// - Path A: visible 3D mini-axis triad (`SubAxisX/Y/Z`),
/// - Path B: `Shift+Drag` vertical Z-lock in `Perspective3D`,
/// - Ortho Column-Handles ("Spalten-Griff") moving all stacked vertices/edges (`Alt` = single).
pub(crate) fn try_begin_subobj_drag(ctx: CagePickCtx<'_>) -> Option<(CageDrag, GizmoHandle)> {
    let ray = ctx.camera.screen_ray(ctx.norm[0], ctx.norm[1], ctx.aspect);

    // Path A: Direct visible 3D mini-triad drag in `Perspective3D`.
    if let Some((block_id, anchor, orig_points)) =
        active_sub_triad(ctx.session, ctx.ui_state, ctx.camera)
    {
        let r = sub_triad_radius(ctx.camera, anchor, ctx.pane_h_px);
        if let Some(handle) =
            pick_sub_axis_gizmo_in_view(ctx.camera, ctx.norm, ctx.aspect, ctx.pane_h_px, anchor, r)
            && let Some(axis) = handle.sub_axis_dir()
        {
            let start_axis_s = project_ray_to_axis(ray, anchor, axis);
            let start_world = ctx
                .camera
                .project_screen_to_work_plane(ctx.norm[0], ctx.norm[1], ctx.aspect, anchor)
                .unwrap_or(anchor);
            return Some((
                CageDrag::DeformHandle {
                    block_id,
                    handle,
                    orig_points,
                    anchor,
                    start_world,
                    axis_lock: Some(axis),
                    start_axis_s,
                },
                handle,
            ));
        }
    }

    // Path B / Column drag directly on vertex or edge handle.
    let (block_id, blk) = selected_editable_block(ctx.session, ctx.ui_state)?;
    let z_lock = (!ctx.camera.kind.is_ortho() && ctx.shift).then_some(DVec3::Z);

    match ctx.ui_state.gizmo_mode {
        GizmoMode::Vertex => {
            let col = pick_block_vertex_column_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                blk,
                ctx.alt,
            )?;
            let anchor = col.front_point;
            let idx = *col.indices.first()?;
            let start_axis_s = z_lock.and_then(|ax| project_ray_to_axis(ray, anchor, ax));
            let start_world = ctx
                .camera
                .project_screen_to_work_plane(ctx.norm[0], ctx.norm[1], ctx.aspect, anchor)
                .unwrap_or(anchor);
            Some((
                CageDrag::DeformHandle {
                    block_id,
                    handle: GizmoHandle::Vertex(idx),
                    orig_points: col.points,
                    anchor,
                    start_world,
                    axis_lock: z_lock,
                    start_axis_s,
                },
                GizmoHandle::Vertex(idx),
            ))
        }
        GizmoMode::Edge => {
            let col = pick_block_edge_column_in_view(
                ctx.camera,
                ctx.norm,
                ctx.aspect,
                ctx.pane_h_px,
                blk,
                ctx.alt,
            )?;
            let anchor = (col.front_a + col.front_b) * 0.5;
            let idx = *col.edge_indices.first()?;
            let start_axis_s = z_lock.and_then(|ax| project_ray_to_axis(ray, anchor, ax));
            let start_world = ctx
                .camera
                .project_screen_to_work_plane(ctx.norm[0], ctx.norm[1], ctx.aspect, anchor)
                .unwrap_or(anchor);
            Some((
                CageDrag::DeformHandle {
                    block_id,
                    handle: GizmoHandle::Edge(idx),
                    orig_points: col.endpoints,
                    anchor,
                    start_world,
                    axis_lock: z_lock,
                    start_axis_s,
                },
                GizmoHandle::Edge(idx),
            ))
        }
        _ => None,
    }
}

/// Computes the world-space move delta for a `DeformHandle` drag, honoring optional axis lock
/// (`SubAxisX/Y/Z` or `Shift+Drag` Z-lock) and magnetic `<= 8 HU` vertex-to-vertex snap/weld.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_subobj_deform_delta(
    session: Option<&Session>,
    hidden: &std::collections::BTreeSet<String>,
    block_id: &str,
    orig_points: &[DVec3],
    anchor: DVec3,
    start_world: DVec3,
    axis_lock: Option<DVec3>,
    start_axis_s: Option<f64>,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Option<DVec3> {
    if let Some(axis) = axis_lock {
        let ray = camera.screen_ray(norm[0], norm[1], aspect);
        let raw_s = if let Some(s0) = start_axis_s
            && let Some(s1) = project_ray_to_axis(ray, anchor, axis)
        {
            s1 - s0
        } else {
            let cur_world =
                camera.project_screen_to_work_plane(norm[0], norm[1], aspect, anchor)?;
            (cur_world - start_world).dot(axis)
        };
        let snapped = if ctrl {
            raw_s
        } else {
            snap_scalar(raw_s, grid)
        };
        return Some(axis * snapped);
    }

    let cur_world = camera.project_screen_to_work_plane(norm[0], norm[1], aspect, anchor)?;
    let raw = cur_world - start_world;
    if ctrl {
        return Some(raw);
    }
    if orig_points.len() == 1
        && raw.length() >= 1.0
        && let Some(sess) = session
        && let Some(snap_delta) =
            magnetic_vertex_snap_delta(sess, hidden, block_id, orig_points[0], raw)
    {
        return Some(snap_delta);
    }
    Some(snap_to_grid(raw, grid))
}

fn magnetic_vertex_snap_delta(
    session: &Session,
    hidden: &std::collections::BTreeSet<String>,
    _block_id: &str,
    orig_pt: DVec3,
    raw_delta: DVec3,
) -> Option<DVec3> {
    let raw_pt = orig_pt + raw_delta;
    let expand = VERTEX_SNAP_RADIUS_HU + 0.5;
    let mut best_pt: Option<DVec3> = None;
    let mut best_dist = VERTEX_SNAP_RADIUS_HU;

    let mut check_block = |blk: &Block| {
        let Ok(bb) = blk.bounds() else {
            return;
        };
        if raw_pt.x < bb.min.x - expand
            || raw_pt.x > bb.max.x + expand
            || raw_pt.y < bb.min.y - expand
            || raw_pt.y > bb.max.y + expand
            || raw_pt.z < bb.min.z - expand
            || raw_pt.z > bb.max.z + expand
        {
            return;
        }
        if let Ok((verts, _)) = blk.unique_vertices_and_edges() {
            for v in verts {
                if v.distance(orig_pt) <= 1e-3 {
                    continue;
                }
                let d = v.distance(raw_pt);
                if d <= best_dist {
                    best_dist = d;
                    best_pt = Some(v);
                }
            }
        }
    };

    for blk in &session.map().blocks {
        if !hidden.contains(&blk.id) {
            check_block(blk);
        }
    }
    for ent in &session.map().entities {
        if ent.is_brush_entity() && !hidden.contains(&ent.id) {
            for blk in &ent.blocks {
                if !hidden.contains(&blk.id) {
                    check_block(blk);
                }
            }
        }
    }

    best_pt.map(|pt| pt - orig_pt)
}

/// Handles `ToolKind::Select` click picking across world blocks, brush-entity child blocks/faces,
/// point entities, `SubAxis` mini-triad, and Vertex/Edge sub-element selection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_select_click(
    session: &mut Session,
    ui_state: &mut EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    gizmo_scale_hu: f64,
    shift: bool,
) -> Result<Option<String>, String> {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);

    // In Vertex/Edge mode, clicking a mini-triad axis or vertex/edge handle selects that
    // sub-element directly so its `Perspective3D` XYZ mini-triad appears immediately.
    if !shift
        && ui_state.edit_mode == EditMode::Object
        && matches!(ui_state.gizmo_mode, GizmoMode::Vertex | GizmoMode::Edge)
    {
        if let Some((_, anchor, _)) = active_sub_triad(session, ui_state, camera) {
            let r = sub_triad_radius(camera, anchor, pane_h_px);
            if pick_sub_axis_gizmo_in_view(camera, norm, aspect, pane_h_px, anchor, r).is_some() {
                return Ok(session.selection().into_iter().next());
            }
        }
        if let Some((edit_id, blk)) = selected_editable_block(session, ui_state) {
            let bid = edit_id.clone();
            match ui_state.gizmo_mode {
                GizmoMode::Vertex => {
                    if let Some(col) = pick_block_vertex_column_in_view(
                        camera, norm, aspect, pane_h_px, blk, false,
                    ) {
                        ui_state.selected_sub_vertex = Some((bid, col.points));
                        ui_state.selected_sub_edge = None;
                        return Ok(session.selection().into_iter().next());
                    }
                }
                GizmoMode::Edge => {
                    if let Some(col) =
                        pick_block_edge_column_in_view(camera, norm, aspect, pane_h_px, blk, false)
                    {
                        ui_state.selected_sub_edge = Some((bid, col.endpoints));
                        ui_state.selected_sub_vertex = None;
                        return Ok(session.selection().into_iter().next());
                    }
                }
                _ => {}
            }
        }
    }

    if !shift
        && pick_active_gizmo(
            session,
            ui_state,
            camera,
            norm,
            aspect,
            pane_h_px,
            gizmo_scale_hu,
        )
        .is_some()
    {
        return Ok(session.selection().into_iter().next());
    }

    let model_bounds = collect_entity_model_bounds(session.map());
    let model_bvhs = collect_entity_model_pick_bvhs(session.map());
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let mut picker = ScenePicker::build_with_model_meshes(
        session.map(),
        &hidden,
        &model_bounds,
        &model_bvhs,
        ui_state.show_tool_brushes,
    );
    if ui_state.edit_mode != EditMode::Face {
        picker = picker.with_surface_images(
            session.map(),
            &hidden,
            &ui_state.surface_images.decal_sizes,
        );
    }
    let exact = picker.pick_detailed_with_cutaway(ray, ui_state.studio_43a.z_cutaway_max);
    // Thin props (lamppost poles, flagpoles, floodlights) can be only 3–5 px wide on screen.
    // When the exact center ray missed all point entities (e.g. grazed past a lamppost pole onto
    // snow terrain or sky), check a tight 4 px / 8 px screen-space halo for any point entity
    // strictly closer than the background surface hit.
    let halo_hit = if matches!(
        exact.as_ref().map(|d| (&d.hit, &d.brush_block_id)),
        Some((PickHit::Entity { .. }, None))
    ) {
        None
    } else {
        let max_t = exact
            .as_ref()
            .map_or(240_000.0, |d| (d.hit.distance() - 0.5).max(0.0));
        pick_thin_entity_halo(
            &picker,
            camera,
            norm,
            aspect,
            pane_h_px,
            max_t,
            ui_state.studio_43a.z_cutaway_max,
        )
    };
    let chosen = halo_hit
        .map(|hit| omni_view::DetailedPickHit {
            hit,
            brush_block_id: None,
            brush_face_index: None,
            surface_normal: None,
        })
        .or(exact);

    if let Some(detailed) = chosen {
        let (hit_id, sub_block_id, face_opt) = match detailed.hit {
            PickHit::BlockFace {
                block_id,
                face_index,
                ..
            } => (
                block_id,
                None,
                (ui_state.edit_mode == EditMode::Face).then_some(face_index),
            ),
            PickHit::Entity { entity_id, .. } => (
                entity_id,
                detailed.brush_block_id,
                (ui_state.edit_mode == EditMode::Face)
                    .then_some(detailed.brush_face_index)
                    .flatten(),
            ),
        };
        ui_state.clear_sub_selection();
        if shift {
            let mut sel = session.selection_set().clone();
            if !sel.remove(&hit_id) {
                sel.insert(hit_id.clone());
            }
            session.set_selection(sel);
            if session.selection().len() == 1 {
                ui_state.selected_face = face_opt;
                ui_state.selected_sub_block_id = sub_block_id;
            } else {
                ui_state.selected_face = None;
                ui_state.selected_sub_block_id = None;
            }
        } else {
            session.set_selection(vec![hit_id.clone()]);
            ui_state.selected_sub_block_id = sub_block_id;
            ui_state.selected_face = face_opt;
        }
        Ok(Some(hit_id))
    } else if !shift {
        session.set_selection(Vec::<String>::new());
        ui_state.selected_face = None;
        ui_state.selected_sub_block_id = None;
        ui_state.clear_sub_selection();
        Ok(None)
    } else {
        Ok(session.selection().into_iter().next())
    }
}

/// Probes a tight 4 px / 8 px screen-space ring around `norm` for thin point entities (lampposts,
/// flagpoles, floodlights, small sprites) strictly in front of `max_dist`.
pub(crate) fn pick_thin_entity_halo(
    picker: &ScenePicker,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    max_dist: f64,
    z_cutaway_max: Option<f64>,
) -> Option<PickHit> {
    if max_dist <= 0.0 || !pane_h_px.is_finite() || pane_h_px < 64.0 {
        return None;
    }
    let safe_aspect = aspect.max(0.1);
    let pane_w_px = pane_h_px * safe_aspect;
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const DIRS: [[f64; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [D, D],
        [-D, D],
        [D, -D],
        [-D, -D],
    ];
    for radius_px in [4.0, 8.0] {
        let mut best: Option<PickHit> = None;
        for [dx, dy] in DIRS {
            let nx = (norm[0] + dx * radius_px / pane_w_px).clamp(0.0, 1.0);
            let ny = (norm[1] + dy * radius_px / pane_h_px).clamp(0.0, 1.0);
            let r = camera.screen_ray(nx, ny, safe_aspect);
            let cap = best.as_ref().map_or(max_dist, |h| h.distance());
            if let Some(hit) = picker.pick_point_entity_with_cutaway(r, cap, z_cutaway_max) {
                best = Some(hit);
            }
        }
        if best.is_some() {
            return best;
        }
    }
    None
}
