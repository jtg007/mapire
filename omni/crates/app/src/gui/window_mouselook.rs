//! Cursor capture for the free-look mode (`Z` in the Hammer profile).

use winit::event::{ElementState, WindowEvent};
use winit::window::{CursorGrabMode, Window};

use crate::gui::workspace_host::StudioHost;

/// Keeps the real cursor in step with [`StudioHost::is_mouselook_active`].
#[derive(Debug, Default)]
pub(crate) struct MouselookCursor {
    captured: bool,
}

impl MouselookCursor {
    pub(crate) fn sync(&mut self, host: &StudioHost, window: &Window) {
        let want = host.is_mouselook_active();
        if want == self.captured {
            return;
        }
        if want {
            // X11 only confines, Wayland only locks; without either the mode still works.
            let _ = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
        }
        window.set_cursor_visible(!want);
        self.captured = want;
    }

    /// Swallows pointer events while looking around; a click ends the mode.
    pub(crate) fn intercept(host: &mut StudioHost, event: &WindowEvent) -> bool {
        if !host.is_mouselook_active() {
            return false;
        }
        match event {
            WindowEvent::MouseInput { state, .. } => {
                if *state == ElementState::Pressed {
                    host.set_mouselook(false);
                }
                true
            }
            WindowEvent::CursorMoved { .. } => true,
            _ => false,
        }
    }
}
