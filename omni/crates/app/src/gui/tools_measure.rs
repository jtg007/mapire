//! Interactive `Measure (C)` (`Maßband`) state machine and surface-aware raycast sampling.

use glam::DVec3;
use omni_session::{Plane, Session};
use omni_view::{
    Camera, ClipPlanePreview, GizmoHandle, MeasureReadout, OverlayState, ScenePicker, ViewKind,
    compute_measure_readout, ray_to_work_plane, snap_world_point,
};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::tools_drag_cage::DragPreviewState;
use crate::gui::tools_helpers::clip_plane_normal;

/// Transient state for the interactive `Measure (C)` tape tool (supports both click-drag and 2-click).
#[derive(Default)]
pub(crate) struct MeasureToolState {
    pub start: Option<DVec3>,
    pub end: Option<DVec3>,
    pub active_drag: bool,
    locked: bool,
    picker_cache_key: Option<(u64, bool, u64)>,
    picker_cache: Option<ScenePicker>,
}

impl MeasureToolState {
    pub(crate) fn clear(&mut self) {
        self.start = None;
        self.end = None;
        self.active_drag = false;
        self.locked = false;
        self.picker_cache_key = None;
        self.picker_cache = None;
    }

    pub(crate) fn has_measurement(&self) -> bool {
        self.start.is_some()
    }

    /// Updates live preview end point during cursor hover after click #1 (before click #2 locks).
    pub(crate) fn update_hover(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if self.active_drag || self.locked {
            return false;
        }
        let Some(start) = self.start else {
            return false;
        };
        let Some(pt) =
            self.sample_point(session, ui_state, camera, norm, aspect, Some(start.z), ctrl)
        else {
            return false;
        };
        if self
            .end
            .is_some_and(|prev| (prev - pt).length_squared() < 1e-6)
        {
            return false;
        }
        self.end = Some(pt);
        true
    }

    /// Handles 2-click measuring: click 1 starts, click 2 locks end, click 3 starts fresh.
    pub(crate) fn click(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let plane_z = if self.start.is_some() && !self.locked {
            self.start.map(|p| p.z)
        } else {
            None
        };
        let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, plane_z, ctrl)
        else {
            return false;
        };
        if self.start.is_none() || self.locked {
            self.start = Some(pt);
            self.end = Some(pt);
            self.active_drag = false;
            self.locked = false;
        } else {
            self.end = Some(pt);
            self.active_drag = false;
            self.locked = true;
        }
        true
    }

    /// Starts a click-drag measurement (`begin` -> `move` -> `end`).
    pub(crate) fn drag_begin(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, None, ctrl)
        else {
            return false;
        };
        self.start = Some(pt);
        self.end = Some(pt);
        self.active_drag = true;
        self.locked = false;
        true
    }

    /// Updates drag endpoint in real time.
    pub(crate) fn drag_move(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if !self.active_drag {
            return false;
        }
        let plane_z = self.start.map(|p| p.z);
        let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, plane_z, ctrl)
        else {
            return false;
        };
        if self
            .end
            .is_some_and(|prev| (prev - pt).length_squared() < 1e-6)
        {
            return false;
        }
        self.end = Some(pt);
        true
    }

    /// Completes a drag measurement, leaving a 2-click start open when dragged < 1 HU.
    pub(crate) fn drag_end(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if !self.active_drag {
            return false;
        }
        self.active_drag = false;
        let plane_z = self.start.map(|p| p.z);
        if let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, plane_z, ctrl)
        {
            self.end = Some(pt);
        }
        if let (Some(s), Some(e)) = (self.start, self.end) {
            self.locked = (e - s).length_squared() >= 1.0;
        }
        true
    }

    /// Returns the live [`MeasureReadout`] evaluated against `ui_state.measure_gauge`.
    pub(crate) fn readout(&self, ui_state: &EditorUiState) -> Option<MeasureReadout> {
        let start = self.start?;
        let end = self.end?;
        Some(compute_measure_readout(start, end, ui_state.measure_gauge))
    }

    /// Samples exact surface hits in `Perspective3D` using a `(revision, show_tool_brushes)`-cached
    /// `ScenePicker` (zero per-move rebuilds). In 2D Ortho views, samples directly on the Ortho work
    /// plane so outer roofs/walls never block interior gap measurements.
    #[allow(clippy::too_many_arguments)]
    fn sample_point(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        fallback_plane_z: Option<f64>,
        ctrl: bool,
    ) -> Option<DVec3> {
        if camera.kind == ViewKind::Perspective3D {
            let key = (
                session.revision(),
                ui_state.show_tool_brushes,
                ui_state.studio_42b.visgroup_toggle_gen,
            );
            if self.picker_cache_key != Some(key) || self.picker_cache.is_none() {
                let model_bounds = collect_entity_model_bounds(session.map());
                let hidden = crate::gui::studio_42b_state::effective_hidden_ids(
                    session,
                    &ui_state.studio_42b,
                );
                self.picker_cache = Some(ScenePicker::build_with_options(
                    session.map(),
                    &hidden,
                    &model_bounds,
                    ui_state.show_tool_brushes,
                ));
                self.picker_cache_key = Some(key);
            }
            let ray = camera.screen_ray(norm[0], norm[1], aspect);
            if let Some(picker) = self.picker_cache.as_ref() {
                if let Some(cut_z) = ui_state.studio_43a.z_cutaway_max {
                    if let Some(hit) = picker.pick_detailed_with_cutaway(ray, Some(cut_z)) {
                        return Some(hit.hit.point());
                    }
                } else if let Some((hit_pt, _normal)) = picker.pick_solid_surface(ray) {
                    return Some(hit_pt);
                }
            }
        }
        let plane_z = fallback_plane_z.unwrap_or(0.0);
        let raw = ray_to_work_plane(camera, [norm[0] as f32, norm[1] as f32], aspect, plane_z)?;
        let grid = f64::from(ui_state.grid_size.max(1));
        Some(if ctrl {
            raw
        } else {
            snap_world_point(raw, grid)
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_overlay_state(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    clip_points: &[DVec3],
    clip_view: Option<omni_view::ViewKind>,
    active_gizmo: Option<GizmoHandle>,
    gizmo_scale_hu: f64,
    preview: &DragPreviewState,
) -> OverlayState {
    let clip_plane_preview = if !clip_points.is_empty() {
        let plane = if clip_points.len() >= 2 {
            let p0 = clip_points[0];
            let p1 = clip_points[1];
            let view_n = clip_plane_normal(clip_view.unwrap_or(camera.kind), camera);
            Plane::from_vmf_points([p0, p1, p1 + view_n * 64.0]).ok()
        } else {
            None
        };
        Some(ClipPlanePreview {
            points: clip_points.to_vec(),
            plane,
            half_extent: 192.0,
        })
    } else {
        None
    };
    let leak_polyline = session
        .last_leak()
        .map(|l| l.points.clone())
        .unwrap_or_default();
    OverlayState {
        show_grid: true,
        grid_size: f64::from(ui_state.grid_size.max(1)),
        grid_extent: 2048.0,
        grid_plane_z: 0.0,
        leak_polyline,
        box_preview: preview.box_preview,
        clip_plane_preview,
        active_gizmo,
        move_preview_delta: preview.move_preview_delta,
        show_move_gizmo: ui_state.tool == ToolKind::Select
            && ui_state.edit_mode == EditMode::Object,
        gizmo_mode: ui_state.gizmo_mode,
        gizmo_scale_hu,
        rotate_preview: preview.rotate_preview,
        deform_preview_moves: preview.deform_preview_moves.clone(),
        face_resize_preview: preview.face_resize_preview,
        render_3d_gizmo_handles: true,
        portal_edges: Vec::new(),
        cordon_box: None,
        cordon_active: false,
        instance_preview_edges: Vec::new(),
        fgd_helper_edges: Vec::new(),
        particle_billboards: Vec::new(),
        z_cutaway_max: ui_state.studio_43a.z_cutaway_max,
        disp_overrides: std::collections::BTreeMap::new(),
        sculpt_brush_preview: None,
        water_depth_markers: Vec::new(),
        road_spline_preview: Vec::new(),
        show_collision_ghost: false,
        collision_ghost_hulls: Vec::new(),
        collision_ghost_blocked_ids: Default::default(),
        heatmap_cells: Vec::new(),
        emp_tactical_overlays: Vec::new(),
        artillery_rings: Vec::new(),
        sightline_overlays: Vec::new(),
        symmetry_axis: None,
        zone_preview: None,
        playtest_overlay: None,
        chalk_overlays: Vec::new(),
        ghost_preview: None,
    }
}
