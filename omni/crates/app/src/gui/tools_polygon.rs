//! Interactive `Block (B)` -> `Polygon` mouse drawing tool emitting 1 undoable `Command::PolygonBlock`.

use glam::DVec3;
use omni_session::{Command, Session};
use omni_view::{Camera, ScenePicker, ray_to_work_plane, snap_world_point};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::state::EditorUiState;

/// `(points_xy, cursor_xy, z_base, height_hu)` for live 2D polygon wireframe preview.
pub type PolygonPreview<'a> = (&'a [[f64; 2]], Option<[f64; 2]>, f64, f64);

/// Transient vertex state while clicking out a 2D polygon to extrude into minimal convex prisms.
#[derive(Debug, Default)]
pub(crate) struct PolygonToolState {
    pub points_xy: Vec<[f64; 2]>,
    pub base_z: f64,
    pub cursor_xy: Option<[f64; 2]>,
}

impl PolygonToolState {
    pub(crate) fn clear(&mut self) {
        self.points_xy.clear();
        self.base_z = 0.0;
        self.cursor_xy = None;
    }

    pub(crate) fn point_count(&self) -> usize {
        self.points_xy.len()
    }

    pub(crate) fn pop_vertex(&mut self) -> bool {
        let popped = self.points_xy.pop().is_some();
        if self.points_xy.is_empty() {
            self.base_z = 0.0;
        }
        popped
    }

    /// Updates live cursor vertex preview on hover.
    pub(crate) fn update_hover(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, ctrl) else {
            return false;
        };
        let xy = [pt.x, pt.y];
        if self
            .cursor_xy
            .is_some_and(|p| (p[0] - xy[0]).abs() < 1e-4 && (p[1] - xy[1]).abs() < 1e-4)
        {
            return false;
        }
        self.cursor_xy = Some(xy);
        true
    }

    /// Adds a snapped XY vertex, or closes & commits `Command::PolygonBlock` when clicking on `points_xy[0]`.
    pub(crate) fn click(
        &mut self,
        session: &mut Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> Result<bool, String> {
        let Some(pt) = self.sample_point(session, ui_state, camera, norm, aspect, ctrl) else {
            return Ok(false);
        };
        let xy = [pt.x, pt.y];
        let close_tol = f64::from(ui_state.grid_size).max(12.0);
        if self.points_xy.len() >= 3 {
            let p0 = self.points_xy[0];
            let dx = xy[0] - p0[0];
            let dy = xy[1] - p0[1];
            if (dx * dx + dy * dy).sqrt() <= close_tol {
                return self.commit(session, ui_state);
            }
        }
        if self.points_xy.is_empty() {
            self.base_z = pt.z;
        }
        let dup = self
            .points_xy
            .last()
            .is_some_and(|last| (last[0] - xy[0]).abs() < 0.5 && (last[1] - xy[1]).abs() < 0.5);
        if !dup {
            self.points_xy.push(xy);
        }
        self.cursor_xy = Some(xy);
        Ok(false)
    }

    /// Commits the current vertices as a single undoable `Command::PolygonBlock`.
    pub(crate) fn commit(
        &mut self,
        session: &mut Session,
        ui_state: &EditorUiState,
    ) -> Result<bool, String> {
        if self.points_xy.len() < 3 {
            return Ok(false);
        }
        let height = f64::from(ui_state.block_height_hu.clamp(1, 2048));
        let cmd = Command::PolygonBlock {
            name: None,
            points_xy: self.points_xy.clone(),
            z_min: self.base_z,
            z_max: self.base_z + height,
            material: Some(ui_state.active_material.clone()),
            tie_classname: None,
        };
        let summary = session.apply(&[cmd]).map_err(|e| e.to_string())?;
        if !summary.created_ids.is_empty() {
            session.set_selection(summary.created_ids);
        }
        self.clear();
        Ok(true)
    }

    /// Returns `(points_xy, cursor_xy, z_base, height_hu)` for live 2D wireframe preview.
    pub(crate) fn preview(&self, ui_state: &EditorUiState) -> Option<PolygonPreview<'_>> {
        if self.points_xy.is_empty() {
            return None;
        }
        let height = f64::from(ui_state.block_height_hu.clamp(1, 2048));
        Some((&self.points_xy, self.cursor_xy, self.base_z, height))
    }

    fn sample_point(
        &self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> Option<DVec3> {
        let grid = f64::from(ui_state.grid_size.max(1));
        if self.points_xy.is_empty() && !ctrl {
            let ray = camera.screen_ray(norm[0], norm[1], aspect);
            let model_bounds = collect_entity_model_bounds(session.map());
            let hidden =
                crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
            let picker = ScenePicker::build_with_options(
                session.map(),
                &hidden,
                &model_bounds,
                ui_state.show_tool_brushes,
            );
            if let Some((pt, _)) =
                picker.pick_solid_surface_with_cutaway(ray, ui_state.studio_43a.z_cutaway_max)
            {
                let snapped = snap_world_point(DVec3::new(pt.x, pt.y, 0.0), grid);
                return Some(DVec3::new(snapped.x, snapped.y, pt.z));
            }
        }
        let plane_z = if self.points_xy.is_empty() {
            0.0
        } else {
            self.base_z
        };
        let raw = ray_to_work_plane(camera, [norm[0] as f32, norm[1] as f32], aspect, plane_z)?;
        Some(if ctrl {
            raw
        } else {
            snap_world_point(raw, grid)
        })
    }
}
