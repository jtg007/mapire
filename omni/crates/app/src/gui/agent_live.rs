//! Lets the user watch the agent build: new parts glow, the camera glides there and a line at the
//! bottom says in plain words what is happening.

use std::time::{Duration, Instant};

use egui::{Align2, Button, Color32, CornerRadius, Frame, Margin, Rect, RichText, Stroke, pos2};
use glam::DVec3;
use omni_mcp::{AgentStep, Spot};
use omni_session::Aabb;
use omni_view::{Camera, ChalkOverlay, ChalkOverlayKind};

use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::theme;
use crate::gui::workspace_host::StudioHost;

const GLOW: Duration = Duration::from_millis(3200);
const CAPTION: Duration = Duration::from_secs(7);
const FLIGHT: Duration = Duration::from_millis(1100);
/// The camera belongs to the user for this long after they moved it.
const HANDS_OFF: Duration = Duration::from_secs(8);
/// Work spread wider than this gets no flight; the whole map would shrink to a dot.
const MAX_FLIGHT_SPAN_HU: f64 = 7000.0;
/// Small things are shown with this much room around them.
const MIN_HALF_VIEW_HU: f64 = 150.0;
const GLOW_COLOR: [f32; 3] = [0.22, 0.74, 0.97];
const CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);

#[derive(Debug, Clone)]
struct Flight {
    from: Camera,
    to: Camera,
    start: Instant,
}

/// What the window currently shows of the agent's work.
#[derive(Debug, Default)]
pub(crate) struct AgentLive {
    glow: Vec<(Spot, Instant)>,
    flight: Option<Flight>,
    caption_until: Option<Instant>,
    last_own_move: Option<Instant>,
    /// Camera version after the last movement made here.
    seen_camera: u64,
}

impl AgentLive {
    pub(crate) fn is_moving(&self) -> bool {
        self.flight.is_some() || !self.glow.is_empty()
    }

    /// Glowing boxes for the 3D view.
    pub(crate) fn overlays(&self) -> impl Iterator<Item = ChalkOverlay> + '_ {
        self.glow.iter().map(|((low, high), start)| {
            let age = start.elapsed().as_secs_f32() / GLOW.as_secs_f32();
            // Bright at first, then two calm pulses while it fades.
            let wave = (1.0 - 2.0 * (age * 2.0).fract()).abs();
            let pulse = wave * wave * (3.0 - 2.0 * wave);
            let alpha = ((1.0 - age) * (0.65 + 0.35 * pulse)).clamp(0.0, 1.0);
            let [r, g, b] = GLOW_COLOR;
            let fill = alpha * 0.6 + 0.4;
            ChalkOverlay {
                id: "__agent_live".to_owned(),
                kind: ChalkOverlayKind::Box,
                pos: low.map(|v| v - 2.0),
                end_pos: Some(high.map(|v| v + 2.0)),
                label: String::new(),
                color: [r * fill, g * fill, b * fill, alpha],
                is_agent: true,
            }
        })
    }
}

fn eased(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Camera between two poses, turning the short way round.
fn between(from: &Camera, to: &Camera, t: f64) -> Camera {
    use std::f64::consts::{PI, TAU};
    let t = eased(t);
    let turn = (to.yaw_rad - from.yaw_rad + PI).rem_euclid(TAU) - PI;
    let mut cam = *to;
    cam.position = from.position.lerp(to.position, t);
    cam.yaw_rad = from.yaw_rad + turn * t;
    cam.pitch_rad = from.pitch_rad + (to.pitch_rad - from.pitch_rad) * t;
    cam
}

/// Where the camera should go to show `spot`, `None` when it is in good view already.
fn view_of(cam: &Camera, spot: &Spot) -> Option<Camera> {
    let (low, high) = (DVec3::from_array(spot.0), DVec3::from_array(spot.1));
    let center = (low + high) * 0.5;
    let half = ((high - low) * 0.5).max(DVec3::splat(MIN_HALF_VIEW_HU));
    if half.max_element() * 2.0 > MAX_FLIGHT_SPAN_HU {
        return None;
    }
    let mut to = *cam;
    to.frame_bounds(&Aabb::new(center - half, center + half).ok()?);
    let (forward, _, _) = cam.basis();
    let away = center - cam.position;
    let wanted = (to.position - center).length();
    let in_view = away.normalize_or_zero().dot(forward) > 0.93
        && (wanted * 0.5..wanted * 1.8).contains(&away.length());
    (!in_view).then_some(to)
}

/// One line about a finished step.
fn caption_of(step: &AgentStep, de: bool) -> String {
    let t = |d: &str, e: &str| (if de { d } else { e }).to_owned();
    if step.failed {
        return t(
            "hat etwas versucht, das nicht ging, und korrigiert es",
            "tried something that did not work and corrects it",
        );
    }
    match step.tool.as_str() {
        "apply" => {
            if step.undone > 0 {
                return t("nimmt einen Schritt zurück", "takes a step back");
            }
            let mut parts = Vec::new();
            if step.created > 0 {
                let kind = if step.main_kind.is_empty() {
                    t("Blöcke", "blocks")
                } else {
                    step.main_kind.clone()
                };
                let word = t("baut", "builds");
                parts.push(format!("{word} {} ({kind})", step.created));
            }
            if step.modified > 0 {
                parts.push(format!("{} {}", t("ändert", "changes"), step.modified));
            }
            if step.deleted > 0 {
                parts.push(format!("{} {}", t("entfernt", "removes"), step.deleted));
            }
            if parts.is_empty() {
                t("macht Notizen in der Karte", "takes notes in the map")
            } else {
                parts.join(", ")
            }
        }
        "look" => t("sieht sich die Karte an", "looks at the map"),
        "check" => t("prüft die Karte", "checks the map"),
        "play" => t("hat die Karte gebaut", "has built the map"),
        "file" => t("arbeitet mit Dateien", "works with files"),
        _ => t("sucht und liest nach", "searches and reads"),
    }
}

impl StudioHost {
    /// Takes over new steps of the agent and moves camera and glow. `true` when something changed.
    pub(crate) fn tick_agent_live(&mut self) -> bool {
        let now = Instant::now();
        let mut changed = false;
        if self.camera_version != self.agent_live.seen_camera {
            // Someone else moved the camera, so it stays with them for a while.
            if self.agent_live.seen_camera != 0 {
                self.agent_live.last_own_move = Some(now);
            }
            self.agent_live.flight = None;
            self.agent_live.seen_camera = self.camera_version;
        }
        let de = self.ui_state.lang == Lang::De;
        for step in self.backend().take_agent_steps() {
            self.ui_state.agent_caption = Some(caption_of(&step, de));
            self.agent_live.caption_until = Some(now + CAPTION);
            self.agent_live
                .glow
                .extend(step.spots.iter().map(|spot| (*spot, now)));
            if let Some(around) = &step.around {
                self.fly_to_agent(around, now);
            }
            changed = true;
        }
        if self.agent_live.caption_until.is_some_and(|end| now >= end) {
            self.agent_live.caption_until = None;
            self.ui_state.agent_caption = None;
            changed = true;
        }
        if !self.agent_live.glow.is_empty() {
            self.agent_live
                .glow
                .retain(|(_, start)| now.duration_since(*start) < GLOW);
            self.bump_overlay();
            changed = true;
        }
        if let Some(flight) = &self.agent_live.flight {
            let t = now.duration_since(flight.start).as_secs_f64() / FLIGHT.as_secs_f64();
            self.cameras.perspective = between(&flight.from, &flight.to, t);
            if t >= 1.0 {
                self.agent_live.flight = None;
            }
            self.bump_camera();
            self.agent_live.seen_camera = self.camera_version;
            changed = true;
        }
        changed
    }

    fn fly_to_agent(&mut self, around: &Spot, now: Instant) {
        let live = &self.agent_live;
        let busy = live
            .last_own_move
            .is_some_and(|at| now.duration_since(at) < HANDS_OFF);
        if busy
            || self.ui_state.settings.keep_own_camera
            || self.cam_drag_pane.is_some()
            || self.is_playtest_active()
        {
            return;
        }
        let from = self.cameras.perspective;
        if let Some(to) = view_of(&from, around) {
            self.agent_live.flight = Some(Flight {
                from,
                to,
                start: now,
            });
        }
    }
}

/// Line at the bottom of the view while the agent works.
pub(crate) fn draw_agent_caption(ctx: &egui::Context, view: Rect, state: &mut EditorUiState) {
    let Some(text) = state.agent_caption.clone() else {
        return;
    };
    if view.width() < 320.0 || view.height() < 160.0 || state.show_agent_popover {
        return;
    }
    let de = state.lang == Lang::De;
    egui::Area::new(egui::Id::unique("omni_agent_caption"))
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(pos2(view.center().x, view.bottom() - 46.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width((view.width() - 32.0).clamp(280.0, 620.0));
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(0x0E, 0x1E, 0x2A, 0xE6))
                .stroke(Stroke::new(1.0, CYAN))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(RichText::new("Agent").size(11.5).color(CYAN).strong());
                        ui.label(RichText::new(text).size(11.5).color(theme::TEXT_TITLE));
                        let follows = !state.settings.keep_own_camera;
                        let label = match (follows, de) {
                            (true, true) => "Kamera folgt",
                            (true, false) => "Camera follows",
                            (false, true) => "Kamera bleibt",
                            (false, false) => "Camera stays",
                        };
                        let button =
                            Button::new(RichText::new(label).size(10.5).color(theme::TEXT))
                                .fill(theme::SURFACE_INPUT)
                                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                                .corner_radius(theme::RADIUS_SM);
                        let clicked =
                            crate::gui::help_tips::with_help_tip(ui.add(button), ui, label)
                                .clicked();
                        if clicked {
                            state.settings.keep_own_camera = follows;
                        }
                    });
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_goes_to_new_work_and_stays_when_it_is_in_view() {
        let cam = Camera::new_perspective(DVec3::ZERO, 0.0, -20.0);
        let spot = ([-4000.0, 0.0, 0.0], [-3900.0, 100.0, 100.0]);
        let there = view_of(&cam, &spot).expect("behind the camera");
        assert!(view_of(&there, &spot).is_none(), "already in view");
        let wide = ([-9000.0, -9000.0, 0.0], [9000.0, 9000.0, 100.0]);
        assert!(view_of(&cam, &wide).is_none());
        assert_eq!(between(&cam, &there, 1.0).position, there.position);
        assert_eq!(between(&cam, &there, 0.0).position, cam.position);
    }

    #[test]
    fn captions_are_plain_words() {
        let mut step = AgentStep {
            tool: "apply".to_owned(),
            created: 12,
            deleted: 1,
            main_kind: "light".to_owned(),
            ..AgentStep::default()
        };
        assert_eq!(caption_of(&step, false), "builds 12 (light), removes 1");
        step.undone = 1;
        assert_eq!(caption_of(&step, true), "nimmt einen Schritt zurück");
    }
}
