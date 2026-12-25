use std::sync::Arc;

use glam::DVec3;
use omni_mcp::GestureGate;
use omni_session::{Aabb, Session};
use omni_view::{
    Camera, GizmoHandle, MeasureReadout, OverlayState, QuadCameras, ViewKind, snap_to_grid,
};

use crate::gui::chrome::UiAction;
use crate::gui::grounding::{compute_block_draw_start, place_entity_at_cursor};
use crate::gui::shortcuts::ShortcutAction;
use crate::gui::state::{BlockShapePreset, EditorUiState, ToolKind};
use crate::gui::tools_drag::{
    ActiveDrag, begin_select_drag, commit_active_drag, pick_active_gizmo, update_drag_preview,
};
use crate::gui::tools_drag_cage::DragPreviewState;
use crate::gui::tools_drag_subobj::handle_select_click;
use crate::gui::tools_helpers::{clip_confirm_blocks, selection_reference_point};
use crate::gui::tools_measure::{MeasureToolState, build_overlay_state};
use crate::gui::tools_polygon::{PolygonPreview, PolygonToolState};
use crate::gui::tools_shortcuts::apply_shortcut_action;

/// Interactive mouse/shortcut tool state machine routing EVERY mutation through `Session::apply`.
///
/// Works identically across `Perspective3D`, `TopXY`, `FrontXZ`, and `SideYZ` views and guards
/// active drags with `GestureGate` so incoming MCP commands wait cleanly until mouse release.
pub struct ToolController {
    gesture_gate: Arc<GestureGate>,
    active_drag: Option<ActiveDrag>,
    hovered_gizmo: Option<GizmoHandle>,
    gizmo_scale_hu: f64,
    pane_h_px: f64,
    preview: DragPreviewState,
    clip_points: Vec<DVec3>,
    clip_view: Option<ViewKind>,
    measure: MeasureToolState,
    polygon: PolygonToolState,
}

impl ToolController {
    pub fn new(gesture_gate: Arc<GestureGate>) -> Self {
        Self {
            gesture_gate,
            active_drag: None,
            hovered_gizmo: None,
            gizmo_scale_hu: 0.0,
            pane_h_px: 720.0,
            preview: DragPreviewState::default(),
            clip_points: Vec::new(),
            clip_view: None,
            measure: MeasureToolState::default(),
            polygon: PolygonToolState::default(),
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.active_drag.is_some() || self.measure.active_drag
    }

    pub fn clip_point_count(&self) -> usize {
        self.clip_points.len()
    }

    pub fn has_measure_or_polygon(&self) -> bool {
        self.measure.has_measurement() || self.polygon.point_count() > 0
    }

    pub fn measure_readout(&self, ui_state: &EditorUiState) -> Option<MeasureReadout> {
        self.measure.readout(ui_state)
    }

    pub fn polygon_preview(&self, ui_state: &EditorUiState) -> Option<PolygonPreview<'_>> {
        self.polygon.preview(ui_state)
    }

    pub fn pop_polygon_vertex(&mut self) -> bool {
        self.polygon.pop_vertex()
    }

    pub fn hovered_gizmo(&self) -> Option<GizmoHandle> {
        self.hovered_gizmo
    }

    pub fn active_gizmo(&self) -> Option<GizmoHandle> {
        self.active_drag
            .as_ref()
            .and_then(ActiveDrag::gizmo_handle)
            .or(self.hovered_gizmo)
    }

    pub fn rotate_start_angle_deg(&self) -> Option<f64> {
        self.active_drag
            .as_ref()
            .and_then(ActiveDrag::rotate_start_angle_deg)
    }

    pub fn face_resize_normal(&self) -> Option<DVec3> {
        self.active_drag
            .as_ref()
            .and_then(ActiveDrag::face_resize_normal)
    }

    pub fn set_gizmo_scale_hu(&mut self, scale_hu: f64) {
        self.gizmo_scale_hu = if scale_hu.is_finite() && scale_hu > 0.0 {
            scale_hu
        } else {
            0.0
        };
    }

    pub fn gizmo_scale_hu(&self) -> f64 {
        self.gizmo_scale_hu
    }

    pub fn set_pane_h_px(&mut self, pane_h_px: f64) {
        if pane_h_px.is_finite() && pane_h_px >= 64.0 {
            self.pane_h_px = pane_h_px;
        }
    }

    pub fn pane_h_px(&self) -> f64 {
        self.pane_h_px
    }

    pub fn box_preview(&self) -> Option<Aabb> {
        self.preview.box_preview
    }

    pub fn move_preview_delta(&self) -> Option<DVec3> {
        self.preview.move_preview_delta
    }

    pub fn rotate_preview(&self) -> Option<([f64; 3], [f64; 3], f64)> {
        self.preview.rotate_preview
    }

    pub fn face_resize_preview(&self) -> Option<(usize, f64)> {
        self.preview.face_resize_preview
    }

    /// Returns `(anchor, axis, delta_hu)` during an axis-locked Vertex/Edge drag (`SubAxis` or `Shift+Drag`).
    pub fn deform_axis_guide(&self) -> Option<(DVec3, DVec3, f64)> {
        self.preview.deform_z_lock_guide
    }

    /// Returns `(view_kind, start_norm, current_norm)` while a Marquee Box-Select drag is active.
    pub fn marquee_rect(&self) -> Option<(ViewKind, [f64; 2], [f64; 2])> {
        match self.active_drag {
            Some(ActiveDrag::Marquee {
                view_kind,
                start_norm,
                current_norm,
                ..
            }) => Some((view_kind, start_norm, current_norm)),
            _ => None,
        }
    }

    /// Updates hovered 3D gizmo, live `Measure (C)` end, or `Polygon` cursor preview.
    pub fn update_hover(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        self.update_hover_with_ctrl(session, ui_state, camera, norm, aspect, false)
    }

    pub fn update_hover_with_ctrl(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if ui_state.tool == ToolKind::Measure {
            return self
                .measure
                .update_hover(session, ui_state, camera, norm, aspect, ctrl);
        }
        if ui_state.tool == ToolKind::Block && ui_state.block_preset == BlockShapePreset::Polygon {
            return self
                .polygon
                .update_hover(session, ui_state, camera, norm, aspect, ctrl);
        }
        if self.active_drag.is_some() {
            return false;
        }
        let next = if ui_state.tool == ToolKind::Select {
            pick_active_gizmo(
                session,
                ui_state,
                camera,
                norm,
                aspect,
                self.pane_h_px,
                self.gizmo_scale_hu,
            )
        } else {
            None
        };
        if next != self.hovered_gizmo {
            self.hovered_gizmo = next;
            true
        } else {
            false
        }
    }

    /// Clears hover highlight when pointer leaves the viewport. Returns `true` iff changed.
    pub fn clear_hover(&mut self) -> bool {
        self.hovered_gizmo.take().is_some()
    }

    /// Cancels any active drag, clip plane, measure tape, or polygon draft and releases `GestureGate`.
    pub fn cancel(&mut self) {
        if self.active_drag.take().is_some() {
            self.gesture_gate.end_gesture();
        }
        self.hovered_gizmo = None;
        self.preview.clear();
        self.clip_points.clear();
        self.clip_view = None;
        self.measure.clear();
        self.polygon.clear();
    }

    /// Handles a left-click in normalized viewport coordinates `[0..1, 0..1]`.
    pub fn mouse_click(
        &mut self,
        session: &mut Session,
        ui_state: &mut EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
    ) -> Result<Option<String>, String> {
        self.mouse_click_with_mods(session, ui_state, camera, norm, aspect, false)
    }

    /// Handles a left-click with `shift` multi-select toggle support (`Paket 3.1`).
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_click_with_mods(
        &mut self,
        session: &mut Session,
        ui_state: &mut EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
    ) -> Result<Option<String>, String> {
        self.mouse_click_with_input(session, ui_state, camera, norm, aspect, shift, false)
    }

    /// Handles a left-click with `shift` (multi-select) and `ctrl` (manual free placement override).
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_click_with_input(
        &mut self,
        session: &mut Session,
        ui_state: &mut EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
    ) -> Result<Option<String>, String> {
        let grid = f64::from(ui_state.grid_size);

        match ui_state.tool {
            ToolKind::Select => handle_select_click(
                session,
                ui_state,
                camera,
                norm,
                aspect,
                self.pane_h_px,
                self.gizmo_scale_hu,
                shift,
            ),
            ToolKind::Clip => {
                let ref_pt = selection_reference_point(session).unwrap_or(DVec3::ZERO);
                let Some(raw_pt) =
                    camera.project_screen_to_work_plane(norm[0], norm[1], aspect, ref_pt)
                else {
                    return Ok(None);
                };
                let pt = if ctrl {
                    raw_pt
                } else {
                    snap_to_grid(raw_pt, grid)
                };
                if self.clip_view != Some(camera.kind) {
                    self.clip_points.clear();
                    self.clip_view = Some(camera.kind);
                }
                if self.clip_points.len() >= 2 {
                    self.clip_points.clear();
                }
                self.clip_points.push(pt);
                Ok(None)
            }
            ToolKind::Entity => {
                place_entity_at_cursor(session, ui_state, camera, norm, aspect, grid, ctrl)
            }
            ToolKind::Block => {
                if ui_state.block_preset == BlockShapePreset::Polygon {
                    self.polygon
                        .click(session, ui_state, camera, norm, aspect, ctrl)?;
                }
                Ok(None)
            }
            ToolKind::Measure => {
                self.measure
                    .click(session, ui_state, camera, norm, aspect, ctrl);
                Ok(None)
            }
            ToolKind::Terrain | ToolKind::Zones | ToolKind::Chalk => Ok(None),
        }
    }

    /// Starts an interactive mouse drag, acquiring `GestureGate` so MCP commands wait cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_drag_begin(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
    ) -> Result<(), String> {
        self.begin_drag_internal(
            session, ui_state, camera, norm, aspect, shift, ctrl, false, false,
        )
    }

    /// Starts a live-viewport drag distinguishing 3D gizmos, direct drags on selected objects,
    /// and Marquee Box-Select on empty/unselected space (`Paket 3.1`).
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_drag_begin_viewport(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
        alt: bool,
    ) -> Result<(), String> {
        self.begin_drag_internal(
            session, ui_state, camera, norm, aspect, shift, ctrl, alt, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_drag_internal(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
        alt: bool,
        viewport_marquee: bool,
    ) -> Result<(), String> {
        if self.active_drag.is_some() {
            self.cancel();
        }
        let grid = f64::from(ui_state.grid_size);

        let drag = match ui_state.tool {
            ToolKind::Select => {
                let (d, h) = begin_select_drag(
                    session,
                    ui_state,
                    camera,
                    norm,
                    aspect,
                    self.pane_h_px,
                    self.gizmo_scale_hu,
                    viewport_marquee,
                    shift,
                    alt,
                );
                if let Some(handle) = h {
                    self.hovered_gizmo = Some(handle);
                }
                d
            }
            ToolKind::Block => {
                if ui_state.block_preset == BlockShapePreset::Polygon {
                    return Ok(());
                }
                let hidden = crate::gui::studio_42b_state::effective_hidden_ids(
                    session,
                    &ui_state.studio_42b,
                );
                let (start_world, work_normal) = compute_block_draw_start(
                    session,
                    &hidden,
                    camera,
                    norm,
                    aspect,
                    grid,
                    ctrl,
                    ui_state.studio_43a.z_cutaway_max,
                )
                .ok_or_else(|| "cannot project block start onto work plane".to_owned())?;
                ActiveDrag::DrawBox {
                    start_world,
                    work_normal,
                }
            }
            ToolKind::Measure => {
                self.measure
                    .drag_begin(session, ui_state, camera, norm, aspect, ctrl);
                return Ok(());
            }
            ToolKind::Clip
            | ToolKind::Entity
            | ToolKind::Terrain
            | ToolKind::Zones
            | ToolKind::Chalk => {
                return Ok(());
            }
        };

        self.gesture_gate.begin_gesture();
        self.active_drag = Some(drag);
        Ok(())
    }

    /// Updates live box-draw, gizmo/move ghost, or marquee preview during an active drag.
    pub fn mouse_drag_move(
        &mut self,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let Some(drag) = self.active_drag.as_mut() else {
            return false;
        };
        update_drag_preview(
            drag,
            &mut self.preview,
            None,
            ui_state,
            camera,
            norm,
            aspect,
            ctrl,
        )
    }

    /// Updates live drag preview with access to `session` so magnetic face-snap matches commit.
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_drag_move_in_session(
        &mut self,
        session: &Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if self.measure.active_drag {
            return self
                .measure
                .drag_move(session, ui_state, camera, norm, aspect, ctrl);
        }
        let Some(drag) = self.active_drag.as_mut() else {
            return false;
        };
        update_drag_preview(
            drag,
            &mut self.preview,
            Some(session),
            ui_state,
            camera,
            norm,
            aspect,
            ctrl,
        )
    }

    /// Commits an interactive drag strictly via `Session::apply(&[Command])` and releases `GestureGate`.
    #[allow(clippy::too_many_arguments)]
    pub fn mouse_drag_end(
        &mut self,
        session: &mut Session,
        ui_state: &mut EditorUiState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
    ) -> Result<bool, String> {
        if self.measure.active_drag {
            return Ok(self
                .measure
                .drag_end(session, ui_state, camera, norm, aspect, ctrl));
        }
        let Some(drag) = self.active_drag.take() else {
            return Ok(false);
        };
        self.preview.clear();
        let result = commit_active_drag(drag, session, ui_state, camera, norm, aspect, shift, ctrl);
        self.gesture_gate.end_gesture();
        result
    }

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
        cameras: &mut QuadCameras,
        action: ShortcutAction,
    ) -> Result<Option<UiAction>, String> {
        apply_shortcut_action(session, ui_state, cameras, action, || self.cancel())
    }

    /// Confirms the active `Clip (X)` plane or `Block -> Polygon` draft (`Enter`).
    pub fn confirm_active_tool(
        &mut self,
        session: &mut Session,
        ui_state: &EditorUiState,
        camera: &Camera,
        flip: bool,
    ) -> Result<bool, String> {
        if ui_state.tool == ToolKind::Block && ui_state.block_preset == BlockShapePreset::Polygon {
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
    ) -> OverlayState {
        build_overlay_state(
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
