//! Keyboard editing that Hammer users expect: nudging, mirroring and the mouselook mode.

use glam::DVec3;
use omni_session::{Command, Session};
use omni_view::{Camera, ViewKind};

use crate::gui::shortcuts::ShortcutAction;
use crate::gui::state::{EditorUiState, PaneKind};
use crate::gui::tools_drag_subobj::active_sub_points;
use crate::gui::viewport_input::pane_kind_for_view;
use crate::gui::workspace_host::StudioHost;

/// A held arrow key: its repeats grow one Undo step instead of creating dozens.
#[derive(Debug, Clone)]
pub(crate) struct NudgeRun {
    action: ShortcutAction,
    revision: u64,
    selection: Vec<String>,
    delta: DVec3,
}

/// World direction of a nudge key in the view of `camera`; `None` for other actions.
pub(crate) fn nudge_direction(camera: &Camera, action: ShortcutAction) -> Option<DVec3> {
    let (right, up) = screen_axes(camera);
    Some(match action {
        ShortcutAction::NudgeRight => right,
        ShortcutAction::NudgeLeft => -right,
        ShortcutAction::NudgeForward => up,
        ShortcutAction::NudgeBack => -up,
        ShortcutAction::NudgeUp => DVec3::Z,
        ShortcutAction::NudgeDown => -DVec3::Z,
        _ => return None,
    })
}

/// World axes closest to "right" and "up" on screen; the 3D view stays on the ground plane.
fn screen_axes(camera: &Camera) -> (DVec3, DVec3) {
    let (forward, right, up) = camera.basis();
    if camera.kind != ViewKind::Perspective3D {
        return (right, up);
    }
    let flat = |v: DVec3| {
        if v.x.abs() >= v.y.abs() {
            DVec3::new(v.x.signum(), 0.0, 0.0)
        } else {
            DVec3::new(0.0, v.y.signum(), 0.0)
        }
    };
    let ahead = flat(forward);
    let side = flat(right);
    // At 45 degrees both could round to the same axis.
    if side.dot(ahead).abs() > 0.5 {
        (ahead.cross(DVec3::Z), ahead)
    } else {
        (side, ahead)
    }
}

/// Mirror axis for "flip horizontally / vertically" as seen in the active view.
pub(crate) fn flip_axis(camera: &Camera, vertical: bool) -> [f64; 3] {
    let (right, up) = screen_axes(camera);
    let axis = match (vertical, camera.kind) {
        (false, _) => right,
        (true, ViewKind::Perspective3D) => DVec3::Z,
        (true, _) => up,
    };
    axis.abs().to_array()
}

fn nudge_commands(session: &Session, ui: &EditorUiState, delta: DVec3) -> Vec<Command> {
    if let Some((block_id, points)) = active_sub_points(session, ui) {
        let moves = points
            .iter()
            .map(|p| (p.to_array(), (*p + delta).to_array()))
            .collect();
        return vec![Command::DeformBlock {
            target: block_id,
            moves,
        }];
    }
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui.studio_42b);
    crate::gui::prop_companions::expand_targets_with_companions(
        session,
        &hidden,
        &session.selection(),
        ui.link_prop_companions,
    )
    .into_iter()
    .map(|target| Command::Move {
        target,
        delta: Some(delta.to_array()),
        to: None,
        texture_lock: true,
    })
    .collect()
}

impl StudioHost {
    /// Moves the selection by one grid step. `repeat` marks a held key.
    ///
    /// Returns `false` when `action` is no nudge or nothing is selected.
    pub fn nudge(&mut self, action: ShortcutAction, repeat: bool) -> bool {
        if self.is_playtest_active() {
            return false;
        }
        if !repeat && let Some(hovered) = self.hovered_pane {
            self.ui_state.active_pane = pane_kind_for_view(hovered);
        }
        let camera = *self.cameras.get(self.active_view_kind());
        let Some(direction) = nudge_direction(&camera, action) else {
            return false;
        };
        let step = direction * f64::from(self.ui_state.grid_size.max(1));
        let backend = self.backend().session();
        let mut session = backend.lock().unwrap_or_else(|e| e.into_inner());
        let selection = session.selection();
        if selection.is_empty() {
            return false;
        }
        let in_sub_mode = active_sub_points(&session, &self.ui_state).is_some();
        let previous = self.nudge_run.take().filter(|run| {
            repeat
                && !in_sub_mode
                && run.action == action
                && run.revision == session.revision()
                && run.selection == selection
        });
        let mut delta = step;
        if let Some(run) = &previous
            && session.undo().is_ok()
        {
            session.set_selection(selection.clone());
            delta += run.delta;
        }
        let commands = nudge_commands(&session, &self.ui_state, delta);
        match session.apply(&commands) {
            Ok(_) => {
                self.ui_state.shift_sub_selection(step);
                self.nudge_run = Some(NudgeRun {
                    action,
                    revision: session.revision(),
                    selection,
                    delta,
                });
            }
            Err(err) => {
                if previous.is_some() {
                    let _ = session.redo();
                }
                self.ui_state.compile_log.push(err.to_string());
            }
        }
        drop(session);
        self.bump_scene();
        true
    }

    /// Switches free looking (mouse turns the 3D camera, WASD flies) on or off.
    pub fn set_mouselook(&mut self, on: bool) {
        let on = on && !self.is_playtest_active();
        if on {
            self.cancel_active_interaction();
            self.ui_state.close_overlays();
            if self.ui_state.quad_view || self.ui_state.active_pane != PaneKind::Perspective3D {
                self.ui_state.active_pane = PaneKind::Perspective3D;
                self.bump_scene();
            }
            self.cam_drag_pane = Some(ViewKind::Perspective3D);
        } else if self.ui_state.studio_43a.mouselook {
            self.end_camera_drag();
        }
        self.ui_state.studio_43a.mouselook = on;
    }

    pub const fn is_mouselook_active(&self) -> bool {
        self.ui_state.studio_43a.mouselook
    }

    /// Actions that never reach the tool controller. Returns `true` when handled.
    pub(crate) fn try_keyboard_edit(&mut self, action: ShortcutAction) -> bool {
        match action {
            ShortcutAction::ToggleMouseLook => {
                self.set_mouselook(!self.is_mouselook_active());
                true
            }
            ShortcutAction::Cancel if self.is_mouselook_active() => {
                self.set_mouselook(false);
                true
            }
            _ => {
                let is_nudge = matches!(
                    action,
                    ShortcutAction::NudgeLeft
                        | ShortcutAction::NudgeRight
                        | ShortcutAction::NudgeForward
                        | ShortcutAction::NudgeBack
                        | ShortcutAction::NudgeUp
                        | ShortcutAction::NudgeDown
                );
                if is_nudge {
                    self.nudge(action, false);
                }
                is_nudge
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(kind: ViewKind, yaw_deg: f64) -> Camera {
        let mut camera = *omni_view::QuadCameras::default().get(kind);
        camera.yaw_rad = yaw_deg.to_radians();
        camera
    }

    #[test]
    fn arrows_follow_the_view() {
        use ShortcutAction::{NudgeForward, NudgeRight, NudgeUp};
        let top = camera(ViewKind::TopXY, 0.0);
        assert_eq!(nudge_direction(&top, NudgeRight), Some(DVec3::X));
        assert_eq!(nudge_direction(&top, NudgeForward), Some(DVec3::Y));
        let front = camera(ViewKind::FrontXZ, 0.0);
        assert_eq!(nudge_direction(&front, NudgeForward), Some(DVec3::Z));
        let looking_north = camera(ViewKind::Perspective3D, 90.0);
        assert_eq!(
            nudge_direction(&looking_north, NudgeForward),
            Some(DVec3::Y)
        );
        assert_eq!(nudge_direction(&looking_north, NudgeRight), Some(DVec3::X));
        assert_eq!(nudge_direction(&looking_north, NudgeUp), Some(DVec3::Z));
    }

    #[test]
    fn right_and_ahead_are_always_perpendicular() {
        for deg in (0..360).step_by(5) {
            let cam = camera(ViewKind::Perspective3D, f64::from(deg));
            let right = nudge_direction(&cam, ShortcutAction::NudgeRight).expect("right");
            let ahead = nudge_direction(&cam, ShortcutAction::NudgeForward).expect("ahead");
            assert!(right.dot(ahead).abs() < 1e-9, "yaw {deg}");
            assert!(right.dot(cam.basis().1) > 0.5, "yaw {deg}");
        }
    }

    #[test]
    fn flips_mirror_as_seen_on_screen() {
        assert_eq!(
            flip_axis(&camera(ViewKind::TopXY, 0.0), false),
            [1.0, 0.0, 0.0]
        );
        assert_eq!(
            flip_axis(&camera(ViewKind::TopXY, 0.0), true),
            [0.0, 1.0, 0.0]
        );
        let cam3d = camera(ViewKind::Perspective3D, 90.0);
        assert_eq!(flip_axis(&cam3d, true), [0.0, 0.0, 1.0]);
    }
}
