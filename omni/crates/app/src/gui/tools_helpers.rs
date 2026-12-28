use std::collections::BTreeSet;
use std::sync::Arc;

use glam::DVec3;
use omni_session::{Aabb, Command, Session};
use omni_view::{
    Camera, GizmoHandle, ScenePicker, ViewKind, block_has_displacement,
    compute_selection_bounds_with_model_bounds, face_pull_gizmo_radius, is_invisible_shell_block,
    project_ray_to_axis, snap_scalar, snap_to_grid,
};

use crate::gui::host_models::{collect_entity_model_bounds, collect_entity_model_pick_bvhs};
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
    selection_bounds(session).map(|b| selection_gizmo_origin(session, &b))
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

/// Anchors the Move Gizmo near the lower trunk of tall point props (`height > 192 HU`, e.g.
/// spruce/pine trees) so handles sit at ground-editing height instead of 400+ HU up in the sky,
/// while blocks, brush entities, multi-selections, and compact props stay at `bounds.center()`.
pub(crate) fn selection_gizmo_origin(session: &Session, bounds: &Aabb) -> DVec3 {
    let sel = session.selection();
    if sel.len() == 1
        && bounds.size().z > 192.0
        && let Some(ent) = session.map().entities.iter().find(|e| e.id == sel[0])
        && !ent.is_brush_entity()
    {
        let base_z = ent
            .origin()
            .map(|o| o.z + 48.0)
            .unwrap_or(bounds.min.z + 64.0)
            .clamp(bounds.min.z + 16.0, bounds.center().z);
        return DVec3::new(bounds.center().x, bounds.center().y, base_z);
    }
    bounds.center()
}

/// Cached solid-ground sampler attached to free 3D `prop_static` drags so trees/boulders glide
/// smoothly along sloped terrain without floating or burying.
#[derive(Debug, Clone)]
pub(crate) struct PropGroundFollow {
    picker: Arc<ScenePicker>,
    start_xy: [f64; 2],
    start_ground_z: f64,
}

impl PropGroundFollow {
    pub(crate) fn delta_z(&self, dx: f64, dy: f64) -> f64 {
        let Some((gz, _)) = self.picker.sample_ground_below_point(
            self.start_xy[0] + dx,
            self.start_xy[1] + dy,
            self.start_ground_z + 512.0,
        ) else {
            return 0.0;
        };
        let dz = gz - self.start_ground_z;
        if dz.is_finite() && dz.abs() <= 512.0 {
            dz
        } else {
            0.0
        }
    }
}

/// Builds a ground-following sampler when dragging one or more ground props (`prop_static` /
/// `prop_dynamic` / `prop_physics`) freely in `Perspective3D`.
pub(crate) fn build_prop_ground_follow(
    session: &Session,
    hidden: &BTreeSet<String>,
    camera: &Camera,
) -> Option<PropGroundFollow> {
    if camera.kind.is_ortho() {
        return None;
    }
    let sel = session.selection();
    if sel.is_empty() {
        return None;
    }
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut min_z = f64::INFINITY;
    for id in &sel {
        let ent = session.map().entities.iter().find(|e| &e.id == id)?;
        if ent.is_brush_entity() || !ent.classname.to_ascii_lowercase().starts_with("prop_") {
            return None;
        }
        let o = ent.origin()?;
        sum_x += o.x;
        sum_y += o.y;
        min_z = min_z.min(o.z);
    }
    let inv = 1.0 / (sel.len() as f64);
    let start_xy = [sum_x * inv, sum_y * inv];
    let mut skip = hidden.clone();
    skip.extend(sel);
    let picker = ScenePicker::build(session.map(), &skip);
    let (start_ground_z, _) =
        picker.sample_ground_below_point(start_xy[0], start_xy[1], min_z + 32.0)?;
    Some(PropGroundFollow {
        picker: Arc::new(picker),
        start_xy,
        start_ground_z,
    })
}

/// Returns the exact 3D hit point when the ray at `norm` (or a tight thin-prop halo) hits an
/// already-selected object.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hit_selected_point(
    session: &Session,
    hidden: &BTreeSet<String>,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    pick_tool_brushes: bool,
    z_cutaway_max: Option<f64>,
) -> Option<DVec3> {
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let model_bounds = collect_entity_model_bounds(session.map());
    let model_bvhs = collect_entity_model_pick_bvhs(session.map());
    let picker = ScenePicker::build_with_model_meshes(
        session.map(),
        hidden,
        &model_bounds,
        &model_bvhs,
        pick_tool_brushes,
    );
    let exact = picker.pick_with_cutaway(ray, z_cutaway_max);
    if let Some(hit) = exact.as_ref()
        && session.selection_set().contains(hit.id())
    {
        return Some(hit.point());
    }
    let max_t = exact
        .as_ref()
        .map_or(240_000.0, |h| (h.distance() - 0.5).max(0.0));
    crate::gui::tools_drag_subobj::pick_thin_entity_halo(
        &picker,
        camera,
        norm,
        aspect,
        pane_h_px,
        max_t,
        z_cutaway_max,
    )
    .filter(|hit| session.selection_set().contains(hit.id()))
    .map(|hit| hit.point())
}

pub(crate) fn commit_translation(
    session: &mut Session,
    hidden: &BTreeSet<String>,
    delta: DVec3,
    shift: bool,
    texture_lock: bool,
    link_companions: bool,
) -> Result<bool, String> {
    let selected = session.selection();
    if selected.is_empty() || delta.length_squared() < 1e-6 {
        return Ok(false);
    }
    let primary_count = selected.len();
    let targets = crate::gui::prop_companions::expand_targets_with_companions(
        session,
        hidden,
        &selected,
        link_companions,
    );
    let cmds: Vec<Command> = if shift {
        targets
            .into_iter()
            .map(|target| Command::Duplicate {
                target,
                offset: delta.to_array(),
                new_name: None,
            })
            .collect()
    } else {
        targets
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
        let keep = summary.created_ids.len().min(primary_count);
        session.set_selection(summary.created_ids.into_iter().take(keep));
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

impl crate::gui::tools::ToolController {
    /// Confirms the active 2-point Clip (`X`) plane against the selected block(s) via `Command::ClipBlock`.
    pub fn clip_confirm(
        &mut self,
        session: &mut Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        flip: bool,
    ) -> Result<bool, String> {
        let applied = clip_confirm_blocks(
            &self.clip_points,
            self.clip_view,
            session,
            ui_state,
            camera,
            flip,
        )?;
        if applied {
            self.clip_points.clear();
            self.clip_view = None;
        }
        Ok(applied)
    }

    /// Executes an authoritative `BAUPLAN.md` §8 shortcut action.
    pub fn apply_shortcut(
        &mut self,
        session: &mut Session,
        ui_state: &mut EditorUiState,
        cameras: &mut omni_view::QuadCameras,
        action: crate::gui::shortcuts::ShortcutAction,
    ) -> Result<Option<crate::gui::chrome::UiAction>, String> {
        crate::gui::tools_shortcuts::apply_shortcut_action(
            session,
            ui_state,
            cameras,
            action,
            || self.cancel(),
        )
    }

    /// Confirms the active `Clip (X)` plane or `Block -> Polygon` draft (`Enter`).
    pub fn confirm_active_tool(
        &mut self,
        session: &mut Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        flip: bool,
    ) -> Result<bool, String> {
        if ui_state.tool == crate::gui::state::ToolKind::Block
            && ui_state.block_preset == crate::gui::state::BlockShapePreset::Polygon
        {
            return self
                .polygon
                .commit(session, ui_state)
                .map_err(|e| format!("Polygon: {e}"));
        }
        self.clip_confirm(session, ui_state, camera, flip)
            .map_err(|e| format!("Clip: {e}"))
    }

    /// Builds visual overlays (`grid`, `box_preview`, `clip_plane_preview`, gizmo highlight,
    /// live move preview, and red `.lin` leak line).
    pub fn overlay_state(
        &self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
    ) -> omni_view::OverlayState {
        crate::gui::tools_measure::build_overlay_state(
            session,
            ui_state,
            camera,
            &self.clip_points,
            self.clip_view,
            self.active_gizmo(),
            self.gizmo_scale_hu,
            &self.preview,
        )
    }
}
