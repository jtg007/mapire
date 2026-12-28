//! Lets the user watch the agent build: new parts glow, the camera glides there and a line at the
//! bottom says in plain words what is happening.

use std::time::{Duration, Instant};

use egui::{Align2, Button, Color32, CornerRadius, Frame, Margin, Rect, RichText, Stroke, pos2};
use glam::{DVec2, DVec3};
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
const HANDS_OFF: Duration = Duration::from_secs(20);
/// After a close look at new work the camera goes back to the view of the whole map.
const CLOSE_LOOK: Duration = Duration::from_secs(5);
/// Steep, so that high houses do not hide the streets.
const OVERVIEW_PITCH_DEG: f64 = -80.0;
/// Narrower than most windows, so that the whole map surely fits.
const OVERVIEW_ASPECT: f64 = 1.35;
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
    back_to_overview: Option<Instant>,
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

/// The whole map from above, its long side across the window.
fn overview_of(cam: &Camera, map: &Aabb) -> Camera {
    let (center, size) = (map.center(), map.size());
    let turned = size.y > size.x;
    let (across, deep) = if turned {
        (size.y, size.x)
    } else {
        (size.x, size.y)
    };
    let mut to = *cam;
    to.yaw_rad = if turned { 0.0 } else { 90.0_f64.to_radians() };
    to.pitch_rad = OVERVIEW_PITCH_DEG.to_radians();
    let half = (cam.fov_y_deg.clamp(20.0, 120.0) * 0.5).to_radians();
    let edge = DVec2::from_angle(half);
    let slope = edge.y / edge.x;
    let fit = (across / OVERVIEW_ASPECT).max(deep) * 0.5 / slope;
    let away = fit + (deep + size.z) * 0.25;
    to.position = center - to.basis().0 * away;
    to.far = to.far.max(away + size.length());
    to
}

/// A class in words that need no manual.
fn plain_kind(class: &str, de: bool) -> &'static str {
    let has = |parts: &[&str]| parts.iter().any(|p| class.contains(p));
    let (german, english) = if has(&["info_node", "nav_"]) {
        ("Wegpunkte", "path points")
    } else if has(&["info_player"]) {
        ("Startplätze", "spawn points")
    } else if has(&["cap_point", "cap_model"]) {
        ("Flaggen", "flags")
    } else if has(&["resource", "res_node"]) {
        ("Rohstoffpunkte", "resource points")
    } else if has(&["npc_", "generic_actor", "aiscripted", "scripted_"]) {
        ("Figuren", "characters")
    } else if has(&["path_track", "tracktrain"]) {
        ("Schienen und Bahn", "tracks and train")
    } else if has(&["ambient_", "soundscape"]) {
        ("Klang", "sound")
    } else if has(&["fog", "particle", "env_"]) {
        ("Effekte", "effects")
    } else if has(&["light"]) {
        ("Licht", "light")
    } else if has(&["prop_"]) {
        ("Gegenstände", "props")
    } else if has(&["door"]) {
        ("Türen und Tore", "doors and gates")
    } else if has(&["text", "message"]) {
        ("Meldungen", "messages")
    } else if has(&["logic_", "math_", "trigger_", "filter_", "point_", "timer"]) {
        ("Spielregeln", "game rules")
    } else {
        ("Objekte", "objects")
    };
    if de { german } else { english }
}

/// What a step is about: the agent's own words, else the kind of the new parts.
fn subject_of(step: &AgentStep, de: bool) -> String {
    let blocks = if de { "Blöcke" } else { "blocks" };
    if !step.doing.is_empty() {
        step.doing.clone()
    } else if !step.main_kind.is_empty() {
        plain_kind(&step.main_kind.to_ascii_lowercase(), de).to_owned()
    } else if !step.main_name.is_empty() {
        format!("{blocks}, {}", step.main_name)
    } else {
        blocks.to_owned()
    }
}

/// One line about what is going on right now.
fn caption_while(step: &AgentStep, de: bool) -> String {
    let (german, english) = match step.tool.as_str() {
        "apply" if step.created > 0 || !step.doing.is_empty() => {
            let what = subject_of(step, de);
            let (now, parts) = if de {
                ("baut gerade", "Teile")
            } else {
                ("is building", "parts")
            };
            return match step.created {
                0 => format!("{now}: {what}"),
                n => format!("{now}: {what} ({n} {parts})"),
            };
        }
        "apply" => ("ändert gerade die Karte …", "is changing the map …"),
        "check" => ("prüft gerade die Karte …", "is checking the map …"),
        "play" => (
            "macht die Karte fertig für das Spiel, das kann dauern …",
            "is getting the map ready for the game, this can take a while …",
        ),
        "look" => ("sieht sich die Karte an …", "is looking at the map …"),
        "file" => ("arbeitet mit Dateien …", "is working with files …"),
        _ => ("sucht und liest nach …", "is searching and reading …"),
    };
    (if de { german } else { english }).to_owned()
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
                parts.push(format!("{} {}", step.created, t("neue Teile", "new parts")));
            }
            if step.modified > 0 {
                parts.push(format!("{} {}", step.modified, t("geändert", "changed")));
            }
            if step.deleted > 0 {
                parts.push(format!("{} {}", step.deleted, t("entfernt", "removed")));
            }
            if parts.is_empty() {
                t("macht Notizen in der Karte", "takes notes in the map")
            } else {
                let (done, parts) = (t("fertig", "done"), parts.join(", "));
                if step.created == 0 && step.doing.is_empty() {
                    format!("{done}: {parts}")
                } else {
                    format!("{done}: {} ({parts})", subject_of(step, de))
                }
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
            self.agent_live.back_to_overview = None;
            self.agent_live.seen_camera = self.camera_version;
        }
        let de = self.ui_state.lang == Lang::De;
        for step in self.backend().take_agent_steps() {
            self.ui_state.agent_caption = Some(caption_of(&step, de));
            self.agent_live.caption_until = Some(now + CAPTION);
            self.agent_live
                .glow
                .extend(step.spots.iter().map(|spot| (*spot, now)));
            if matches!(step.tool.as_str(), "apply" | "play") && !step.failed {
                self.follow_agent(step.around.as_ref(), now);
            }
            changed = true;
        }
        // Asked after taking the steps, so it never hides the result of a finished one.
        if let Some(step) = self.backend().current_step() {
            let text = Some(caption_while(&step, de));
            changed |= self.ui_state.agent_caption != text;
            self.ui_state.agent_caption = text;
            self.agent_live.caption_until = Some(now + CAPTION);
        }
        let look_is_over = self.agent_live.back_to_overview;
        if look_is_over.is_some_and(|end| now >= end) {
            self.follow_agent(None, now);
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

    /// Close to `around` when there is something to see in one place, else above the whole map.
    fn follow_agent(&mut self, around: Option<&Spot>, now: Instant) {
        self.agent_live.back_to_overview = None;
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
        let is_small = |s: &&Spot| (0..3).all(|i| s.1[i] - s.0[i] <= MAX_FLIGHT_SPAN_HU);
        let to = if let Some(spot) = around.filter(is_small) {
            self.agent_live.back_to_overview = Some(now + CLOSE_LOOK);
            view_of(&from, spot)
        } else {
            let to = overview_of(&from, &self.cached_map_bounds);
            let is_there = from.position.distance(to.position) < 64.0
                && (from.pitch_rad - to.pitch_rad).abs() < 0.02;
            (!is_there).then_some(to)
        };
        if let Some(to) = to {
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
    fn the_overview_shows_every_corner_of_the_map() {
        let cam = Camera::new_perspective(DVec3::ZERO, 0.0, -20.0);
        for size in [
            [9400.0, 3000.0, 2400.0],
            [3000.0, 9400.0, 500.0],
            [8192.0; 3],
        ] {
            let half = DVec3::from_array(size) * 0.5;
            let from_above = overview_of(&cam, &Aabb::new(-half, half).unwrap());
            let (forward, right, up) = from_above.basis();
            let slope = (from_above.fov_y_deg * 0.5).to_radians().tan();
            for (x, y) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let to = half * DVec3::new(x, y, -1.0) - from_above.position;
                let far = to.dot(forward);
                assert!(far > 0.0);
                assert!((to.dot(up) / far).abs() < slope, "{size:?}");
                assert!((to.dot(right) / far).abs() < slope * 1.5, "{size:?}");
            }
        }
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
        let told = caption_of(&step, false);
        assert_eq!(told, "done: light (12 new parts, 1 removed)");
        assert_eq!(caption_while(&step, false), "is building: light (12 parts)");
        step.main_kind.clear();
        step.main_name = "haus".to_owned();
        let told = caption_while(&step, true);
        assert_eq!(told, "baut gerade: Blöcke, haus (12 Teile)");
        step.doing = "Häuser an der Straße".to_owned();
        let told = caption_while(&step, true);
        assert_eq!(told, "baut gerade: Häuser an der Straße (12 Teile)");
        let told = caption_of(&step, true);
        assert_eq!(
            told,
            "fertig: Häuser an der Straße (12 neue Teile, 1 entfernt)"
        );
        step.undone = 1;
        assert_eq!(caption_of(&step, true), "nimmt einen Schritt zurück");
    }
}
