//! Interactive 2D/3D viewport tools for Manual Hill-Core Polygon drawing and 2-Click Vertical
//! Valley Hint Curtains with a terrain-first `pick_tool_brushes = false` raycast guard.

use glam::DVec3;
use omni_session::{Command, Map, OptimizeMapCmd, OptimizeMapOp, Session};
use omni_view::{ScenePicker, ViewKind, ZonePreviewOverlay};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::studio_opt_state::{OptDrawMode, StudioOptState};
use crate::gui::workspace_host::StudioHost;

const POLYGON_PREVIEW_COLOR: [f32; 4] = [0.22, 0.85, 0.95, 0.92];
const CURTAIN_PREVIEW_COLOR: [f32; 4] = [0.98, 0.72, 0.18, 0.92];

/// Builds a live wireframe [`ZonePreviewOverlay`] for active manual hill-core polygon or curtain draws.
pub fn build_opt_draw_preview_overlay(
    opt: &StudioOptState,
    map: &Map,
) -> Option<ZonePreviewOverlay> {
    let mode = opt.draw_mode?;
    let mut pts = opt.draft_points_xy.clone();
    if let Some(h) = opt.hover_xy {
        let same = pts
            .last()
            .is_some_and(|l| (h[0] - l[0]).abs() < 1.0 && (h[1] - l[1]).abs() < 1.0);
        if !same {
            pts.push(h);
        }
    }
    if pts.len() < 2 {
        return None;
    }
    let (z_min, z_max, color) = match mode {
        OptDrawMode::HillCorePolygon => (
            opt.draft_base_z - 128.0,
            opt.draft_base_z + 192.0,
            POLYGON_PREVIEW_COLOR,
        ),
        OptDrawMode::ValleyChokeCurtain => {
            let z_top = opt
                .cached_audit
                .as_ref()
                .and_then(|a| a.current_plane_z.or(a.optimal_plane_z))
                .unwrap_or(opt.draft_base_z + 512.0);
            let z_lo = map
                .blocks
                .iter()
                .filter_map(|b| b.bounds().ok().map(|bb| bb.min.z))
                .fold(f64::INFINITY, f64::min);
            let lo = if z_lo.is_finite() {
                z_lo.min(opt.draft_base_z - 64.0)
            } else {
                opt.draft_base_z - 64.0
            };
            (lo, z_top.max(lo + 128.0), CURTAIN_PREVIEW_COLOR)
        }
    };
    Some(ZonePreviewOverlay {
        points_xy: pts,
        z_min,
        z_max,
        color,
    })
}

impl StudioHost {
    /// Picks a world point for optimization drawing with `pick_tool_brushes = false` so visible
    /// `vis_hint_plane`, `vis_cluster_*`, and `toolsskybox` brushes never intercept terrain clicks.
    fn pick_opt_world_point(
        &self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> Option<DVec3> {
        let cam = *self.cameras.get(view);
        let ray = cam.screen_ray(norm[0], norm[1], aspect);
        let grid = f64::from(self.ui_state.grid_size.max(16));
        let snap = |v: f64| (v / grid).round() * grid;
        let hidden = self.effective_hidden_ids(sess);
        let bounds = collect_entity_model_bounds(sess.map());
        // CRITICAL: `pick_tool_brushes = false` ensures `vis_hint_plane` never blocks terrain picks!
        let picker = ScenePicker::build_with_options(sess.map(), &hidden, &bounds, false);
        if let Some((p, _)) =
            picker.pick_solid_surface_with_cutaway(ray, self.ui_state.studio_43a.z_cutaway_max)
        {
            return Some(DVec3::new(snap(p.x), snap(p.y), p.z));
        }
        let plane_z = self.ui_state.studio_42b.opt.draft_base_z;
        if ray.dir.z.abs() > 1e-6 {
            let t = (plane_z - ray.origin.z) / ray.dir.z;
            if t > 0.0 && t.is_finite() {
                let p = ray.origin + ray.dir * t;
                return Some(DVec3::new(snap(p.x), snap(p.y), plane_z));
            }
        }
        None
    }

    pub(crate) fn try_opt_hover(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.studio_42b.opt.draw_mode.is_none() {
            return false;
        }
        let next = self
            .pick_opt_world_point(sess, view, norm, aspect)
            .map(|p| [p.x, p.y]);
        if self.ui_state.studio_42b.opt.hover_xy != next {
            self.ui_state.studio_42b.opt.hover_xy = next;
            self.bump_overlay();
        }
        true
    }

    /// Test helper routing a viewport click directly through the real terrain-first picker.
    pub fn opt_viewport_click(&mut self, view: ViewKind, norm: [f64; 2], aspect: f64) -> bool {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        self.try_opt_click(&mut sess, view, norm, aspect)
    }

    pub(crate) fn try_opt_click(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some(mode) = self.ui_state.studio_42b.opt.draw_mode else {
            return false;
        };
        let Some(hit) = self.pick_opt_world_point(sess, view, norm, aspect) else {
            return true;
        };
        let xy = [hit.x, hit.y];
        let grid = f64::from(self.ui_state.grid_size.max(16));
        match mode {
            OptDrawMode::HillCorePolygon => {
                if self.ui_state.studio_42b.opt.draft_points_xy.is_empty() {
                    self.ui_state.studio_42b.opt.draft_base_z = hit.z;
                }
                let close_tol = (grid * 2.0).max(64.0);
                let close_to_start = self.ui_state.studio_42b.opt.draft_points_xy.len() >= 3
                    && self
                        .ui_state
                        .studio_42b
                        .opt
                        .draft_points_xy
                        .first()
                        .is_some_and(|s| {
                            let dx = xy[0] - s[0];
                            let dy = xy[1] - s[1];
                            (dx * dx + dy * dy).sqrt() <= close_tol
                        });
                if close_to_start {
                    self.commit_opt_hill_polygon_in_session(sess);
                } else {
                    let dup = self
                        .ui_state
                        .studio_42b
                        .opt
                        .draft_points_xy
                        .last()
                        .is_some_and(|l| (l[0] - xy[0]).abs() < 1.0 && (l[1] - xy[1]).abs() < 1.0);
                    if !dup {
                        self.ui_state.studio_42b.opt.draft_points_xy.push(xy);
                        self.bump_overlay();
                    }
                }
            }
            OptDrawMode::ValleyChokeCurtain => {
                if self.ui_state.studio_42b.opt.draft_points_xy.is_empty() {
                    self.ui_state.studio_42b.opt.draft_base_z = hit.z;
                    self.ui_state.studio_42b.opt.draft_points_xy.push(xy);
                    self.bump_overlay();
                } else {
                    let start_xy = self.ui_state.studio_42b.opt.draft_points_xy[0];
                    let plane_z_override = self
                        .ui_state
                        .studio_42b
                        .opt
                        .use_custom_plane_z
                        .then_some(self.ui_state.studio_42b.opt.custom_plane_z);
                    let cmd = Command::OptimizeMap(Box::new(OptimizeMapCmd {
                        op: OptimizeMapOp::PlaceVerticalHintCurtain {
                            start_xy,
                            end_xy: xy,
                            plane_z_override,
                        },
                    }));
                    let de = self.ui_state.lang == Lang::De;
                    match sess.apply(&[cmd]) {
                        Ok(out) => {
                            if !out.created_ids.is_empty() {
                                sess.set_selection(out.created_ids);
                            }
                            self.ui_state.studio_42b.opt.clear_draw_draft();
                            self.ui_state.studio_42b.opt.invalidate_caches();
                            let msg = if de {
                                "Vertikaler Tal-Vorhang (Hint/Skip) platziert".to_owned()
                            } else {
                                "Placed vertical valley hint/skip curtain".to_owned()
                            };
                            self.ui_state.studio_42b.opt.status_note = Some((false, msg.clone()));
                            self.ui_state.compile_log.push(msg);
                            self.bump_scene();
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            self.ui_state.studio_42b.opt.clear_draw_draft();
                            self.ui_state.studio_42b.opt.status_note = Some((true, msg.clone()));
                            self.ui_state
                                .compile_log
                                .push(format!("ChokeCurtain: {msg}"));
                            self.bump_overlay();
                        }
                    }
                }
            }
        }
        true
    }

    pub(crate) fn commit_opt_hill_polygon_in_session(&mut self, sess: &mut Session) {
        let pts = self.ui_state.studio_42b.opt.draft_points_xy.clone();
        if pts.len() < 3 {
            return;
        }
        let cover_hu = self.ui_state.studio_42b.opt.vis_cfg.cover_hu;
        let cmd = Command::OptimizeMap(Box::new(OptimizeMapCmd {
            op: OptimizeMapOp::ManualHillCorePolygon {
                points_xy: pts,
                cover_hu,
                target_top_z: None,
            },
        }));
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(out) => {
                let n = out.created_ids.len();
                if !out.created_ids.is_empty() {
                    sess.set_selection(out.created_ids);
                }
                self.ui_state.studio_42b.opt.clear_draw_draft();
                self.ui_state.studio_42b.opt.draw_mode = None;
                self.ui_state.studio_42b.opt.invalidate_caches();
                let msg = if de {
                    format!("Manueller Hügel-Kern erzeugt ({n} konvexe Brushes)")
                } else {
                    format!("Created manual hill core ({n} convex brush(es))")
                };
                self.ui_state.studio_42b.opt.status_note = Some((false, msg.clone()));
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                let msg = err.to_string();
                self.ui_state.studio_42b.opt.status_note = Some((true, msg.clone()));
                self.ui_state
                    .compile_log
                    .push(format!("HillPolygon: {msg}"));
                self.bump_overlay();
            }
        }
    }

    pub(crate) fn cancel_opt_draw(&mut self) {
        if self.ui_state.studio_42b.opt.draw_mode.is_some()
            || !self.ui_state.studio_42b.opt.draft_points_xy.is_empty()
        {
            self.ui_state.studio_42b.opt.draw_mode = None;
            self.ui_state.studio_42b.opt.clear_draw_draft();
            self.bump_overlay();
        }
    }
}
