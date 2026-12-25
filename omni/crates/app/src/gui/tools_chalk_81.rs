//! Interactive 3D-Chalk (`M`) viewport tool helpers (`hover`, LMB Pin click, LMB Box/Arrow drag
//! guarded by `GestureGate`, Ortho Box thickness padding, and non-fly RMB proximity removal).

use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use egui::{Pos2, Rect};
use glam::DVec3;
use omni_session::{ChalkAuthor, ChalkKind, ChalkMarker, Session};
use omni_view::{Camera, ScenePicker, ViewKind, project_world_to_norm, ray_to_work_plane};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::state::ToolKind;
use crate::gui::workspace_host::StudioHost;

const MIN_CHALK_SPAN_HU: f64 = 4.0;
const CHALK_RMB_REMOVE_RADIUS_PX: f32 = 28.0;
const ORTHO_BOX_HALF_PAD_HU: f64 = 32.0;

/// Computes a deterministic hash of hidden IDs for caching the Chalk `ScenePicker`.
fn hash_hidden_ids(hidden: &BTreeSet<String>) -> u64 {
    let mut h = DefaultHasher::new();
    for id in hidden {
        id.hash(&mut h);
    }
    h.finish()
}

/// Pads flat `ChalkKind::Box` drags symmetrically by `+/- 32 HU` on the view's orthogonal axis
/// so `FrontXZ` / `SideYZ` / `TopXY` drags always produce a visible 3D volume (`>= 64 HU`).
pub(crate) fn pad_flat_chalk_box(
    view: ViewKind,
    mut start: [f64; 3],
    mut end: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let axis = match view {
        ViewKind::FrontXZ => 1,
        ViewKind::SideYZ => 0,
        ViewKind::TopXY => 2,
        ViewKind::Perspective3D => return (start, end),
    };
    if (end[axis] - start[axis]).abs() < 1.0 {
        start[axis] -= ORTHO_BOX_HALF_PAD_HU;
        end[axis] += ORTHO_BOX_HALF_PAD_HU;
    }
    (start, end)
}

/// Returns the anchor point used for proximity hit-testing and screen-space callout labels.
pub(crate) fn chalk_marker_anchor(marker: &ChalkMarker) -> DVec3 {
    let start = DVec3::from_array(marker.pos);
    match (marker.kind, marker.end_pos) {
        (ChalkKind::Pin, _) => start,
        (_, Some(end)) => (start + DVec3::from_array(end)) * 0.5,
        (_, None) => start,
    }
}

/// Finds the closest chalk marker inside `max_px` of `screen_pos` on the given viewport pane.
pub(crate) fn find_nearest_chalk_marker_px(
    markers: &[ChalkMarker],
    cam: &Camera,
    pane_rect: Rect,
    aspect: f64,
    screen_pos: Pos2,
    max_px: f32,
) -> Option<String> {
    let mut best: Option<(f32, String)> = None;
    for marker in markers {
        let mut candidates = vec![DVec3::from_array(marker.pos)];
        if marker.kind == ChalkKind::Pin {
            candidates.push(DVec3::from_array(marker.pos) + DVec3::new(0.0, 0.0, 64.0));
        } else if marker.end_pos.is_some() {
            candidates.push(chalk_marker_anchor(marker));
        }
        for pt in candidates {
            let Some([nx, ny]) = project_world_to_norm(cam, pt, aspect) else {
                continue;
            };
            if !(-0.05..=1.05).contains(&nx) || !(-0.05..=1.05).contains(&ny) {
                continue;
            }
            let sx = pane_rect.left() + (nx as f32) * pane_rect.width();
            let sy = pane_rect.top() + (ny as f32) * pane_rect.height();
            let dist = ((sx - screen_pos.x).powi(2) + (sy - screen_pos.y).powi(2)).sqrt();
            if dist <= max_px && best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
                best = Some((dist, marker.id.clone()));
            }
        }
    }
    best.map(|(_, id)| id)
}

impl StudioHost {
    fn sample_chalk_point(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> Option<DVec3> {
        let cam = *self.cameras.get(view);
        let hidden = self.effective_hidden_ids(sess);
        let key = (
            sess.revision(),
            hash_hidden_ids(&hidden),
            self.ui_state.show_tool_brushes,
        );
        if self.cache_81.chalk_picker_key != Some(key) || self.cache_81.chalk_picker.is_none() {
            let bounds = collect_entity_model_bounds(sess.map());
            self.cache_81.chalk_picker = Some(ScenePicker::build_with_options(
                sess.map(),
                &hidden,
                &bounds,
                self.ui_state.show_tool_brushes,
            ));
            self.cache_81.chalk_picker_key = Some(key);
        }
        let ray = cam.screen_ray(norm[0], norm[1], aspect);
        if let Some(picker) = self.cache_81.chalk_picker.as_ref()
            && let Some((pt, _)) =
                picker.pick_solid_surface_with_cutaway(ray, self.ui_state.studio_43a.z_cutaway_max)
            && pt.is_finite()
        {
            return Some(pt);
        }
        ray_to_work_plane(&cam, [norm[0] as f32, norm[1] as f32], aspect, 0.0)
            .filter(|p| p.is_finite())
    }

    /// Tracks cursor hit point for the 2D hover reticle without triggering a GPU `SceneMesh` rebuild.
    pub(crate) fn try_chalk_hover(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Chalk {
            return false;
        }
        let next = self
            .sample_chalk_point(sess, view, norm, aspect)
            .map(|p| p.to_array());
        self.ui_state.chalk_81.hovered_world = next;
        true
    }

    pub(crate) fn try_chalk_click(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Chalk {
            return false;
        }
        if self.ui_state.chalk_81.kind != ChalkKind::Pin {
            return true;
        }
        let Some(pt) = self.sample_chalk_point(sess, view, norm, aspect) else {
            return true;
        };
        self.commit_human_chalk(sess, ChalkKind::Pin, pt.to_array(), None);
        true
    }

    pub(crate) fn try_chalk_drag_start(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Chalk {
            return false;
        }
        let Some(pt) = self.sample_chalk_point(sess, view, norm, aspect) else {
            return true;
        };
        let arr = pt.to_array();
        self.ui_state.chalk_81.drag_start = Some(arr);
        self.ui_state.chalk_81.drag_current = Some(arr);
        self.backend().gesture_gate().begin_gesture();
        self.bump_overlay();
        true
    }

    pub(crate) fn try_chalk_drag_move(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.chalk_81.drag_start.is_none() {
            return false;
        }
        if let Some(pt) = self.sample_chalk_point(sess, view, norm, aspect) {
            self.ui_state.chalk_81.drag_current = Some(pt.to_array());
            self.bump_overlay();
        }
        true
    }

    pub(crate) fn try_chalk_drag_end(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some(start) = self.ui_state.chalk_81.drag_start.take() else {
            return false;
        };
        let fallback = self.ui_state.chalk_81.drag_current.take().unwrap_or(start);
        let end = self
            .sample_chalk_point(sess, view, norm, aspect)
            .map(|p| p.to_array())
            .unwrap_or(fallback);
        self.backend().gesture_gate().end_gesture();
        let kind = self.ui_state.chalk_81.kind;
        match kind {
            ChalkKind::Pin => {
                self.commit_human_chalk(sess, ChalkKind::Pin, start, None);
            }
            ChalkKind::Box | ChalkKind::Arrow => {
                let len = (DVec3::from_array(end) - DVec3::from_array(start)).length();
                if len >= MIN_CHALK_SPAN_HU {
                    let (s_pos, e_pos) = if kind == ChalkKind::Box {
                        pad_flat_chalk_box(view, start, end)
                    } else {
                        (start, end)
                    };
                    self.commit_human_chalk(sess, kind, s_pos, Some(e_pos));
                } else {
                    self.bump_overlay();
                }
            }
        }
        true
    }

    /// Cancels an active 3D-Chalk Box/Arrow drag and releases `GestureGate`.
    pub(crate) fn cancel_chalk_drag(&mut self) -> bool {
        if self.ui_state.chalk_81.clear_drag() {
            self.backend().gesture_gate().end_gesture();
            self.bump_overlay();
            true
        } else {
            false
        }
    }

    /// Removes the nearest 3D-Chalk marker within `28 px` on a non-fly RMB click while `Chalk` is active.
    pub(crate) fn try_chalk_rmb_remove(&mut self, screen_pos: Pos2) -> bool {
        if self.ui_state.tool != ToolKind::Chalk {
            return false;
        }
        let Some((view, pane_rect, aspect)) = self
            .last_viewport_panes
            .iter()
            .copied()
            .find(|(_, rect, _)| rect.contains(screen_pos))
        else {
            return false;
        };
        let cam = *self.cameras.get(view);
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(hit_id) = find_nearest_chalk_marker_px(
            sess.chalk_markers(),
            &cam,
            pane_rect,
            aspect,
            screen_pos,
            CHALK_RMB_REMOVE_RADIUS_PX,
        ) else {
            return false;
        };
        if sess.remove_chalk_marker(&hit_id) {
            let de = self.ui_state.lang == Lang::De;
            self.ui_state.compile_log.push(if de {
                format!("Kreide entfernt: {hit_id}")
            } else {
                format!("Chalk removed: {hit_id}")
            });
            self.bump_overlay();
            self.bump_scene();
            return true;
        }
        false
    }

    fn commit_human_chalk(
        &mut self,
        sess: &mut Session,
        kind: ChalkKind,
        pos: [f64; 3],
        end_pos: Option<[f64; 3]>,
    ) {
        let label = self.ui_state.chalk_81.label_draft.trim().to_owned();
        let color = self.ui_state.chalk_81.active_color();
        match sess.add_chalk_marker(ChalkAuthor::Human, kind, pos, end_pos, label, Some(color)) {
            Ok(marker) => {
                self.ui_state.chalk_81.label_draft.clear();
                let de = self.ui_state.lang == Lang::De;
                let suffix = if marker.label.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", marker.label)
                };
                self.ui_state.compile_log.push(if de {
                    format!("Kreide gesetzt: {}{suffix}", marker.id)
                } else {
                    format!("Chalk placed: {}{suffix}", marker.id)
                });
                self.bump_overlay();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Chalk: {err}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::LocalSessionBackend;
    use omni_session::{ChalkKind, Session};
    use omni_view::ViewKind;

    use crate::gui::i18n::Lang;
    use crate::gui::state::ToolKind;
    use crate::gui::workspace_host::StudioHost;

    #[test]
    fn ortho_chalk_box_drag_pads_orthogonal_thickness_to_64_hu() {
        let mut host = StudioHost::new(
            Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
            Lang::En,
        );
        host.ui_state.tool = ToolKind::Chalk;
        host.ui_state.chalk_81.kind = ChalkKind::Box;

        for view in [ViewKind::FrontXZ, ViewKind::SideYZ] {
            let arc = host.backend().session();
            let mut sess = arc.lock().unwrap();
            let before = sess.chalk_markers().len();
            assert!(host.try_chalk_drag_start(&sess, view, [0.35, 0.35], 1.5));
            assert!(host.try_chalk_drag_move(&sess, view, [0.65, 0.65], 1.5));
            assert!(host.try_chalk_drag_end(&mut sess, view, [0.65, 0.65], 1.5));
            assert_eq!(sess.chalk_markers().len(), before + 1);
            let marker = sess.chalk_markers().last().unwrap();
            let end = marker.end_pos.expect("Box chalk must have end_pos");
            let dx = (end[0] - marker.pos[0]).abs();
            let dy = (end[1] - marker.pos[1]).abs();
            let dz = (end[2] - marker.pos[2]).abs();
            assert!(
                dx >= 64.0 && dy >= 64.0 && dz >= 64.0,
                "{view:?}: expected >= 64 HU on all 3 axes, got ({dx:.1}, {dy:.1}, {dz:.1})"
            );
        }
    }
}
