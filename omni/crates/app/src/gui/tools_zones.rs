//! Interactive `Z` Zone drawing handlers (`Box` drag & `Polygon` click/Enter) emitting 1
//! undoable `Command::PlaceZone` plus live 3D `ZonePreviewOverlay` generation (`Paket 6.2`).

use glam::DVec3;
use omni_session::{Command, Session, map_zone_spec};
use omni_view::{ScenePicker, ViewKind, ZonePreviewOverlay, ray_to_work_plane, snap_world_point};

use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::state::ToolKind;
use crate::gui::studio_62_state::{ZoneDrawShape, ZoneToolState};
use crate::gui::workspace_host::StudioHost;

const MIN_BOX_SPAN_HU: f64 = 16.0;
const FOCUS_ZONE_HALF_HU: f64 = 128.0;

/// Builds a live 3D wireframe [`ZonePreviewOverlay`] for an active Box drag or Polygon draft.
pub fn build_zone_preview_overlay(zone: &ZoneToolState) -> Option<ZonePreviewOverlay> {
    let spec = map_zone_spec(zone.selected_kind);
    let (points_xy, z_min, z_max) = if let (Some(s), Some(e), Some(vcode)) = (
        zone.ortho_drag_start,
        zone.ortho_drag_curr,
        zone.ortho_drag_view,
    ) {
        let (pts, zlo, zhi) = ortho_box_bounds(s, e, vcode, zone.ortho_depth_center)?;
        let (x0, x1) = (pts[0][0], pts[1][0]);
        let (y0, y1) = (pts[0][1], pts[1][1]);
        (vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]], zlo, zhi)
    } else {
        let height = zone.height_hu.clamp(16.0, 4096.0);
        let points_xy = match zone.shape {
            ZoneDrawShape::Box => {
                let a = zone.drag_start_xy?;
                let b = zone.drag_curr_xy.unwrap_or(a);
                let (min_x, max_x) = (a[0].min(b[0]), a[0].max(b[0]));
                let (min_y, max_y) = (a[1].min(b[1]), a[1].max(b[1]));
                if (max_x - min_x).abs() < 1.0 && (max_y - min_y).abs() < 1.0 {
                    return None;
                }
                vec![
                    [min_x, min_y],
                    [max_x, min_y],
                    [max_x, max_y],
                    [min_x, max_y],
                ]
            }
            ZoneDrawShape::Polygon => {
                if zone.polygon_pts_xy.is_empty() {
                    return None;
                }
                let mut pts = zone.polygon_pts_xy.clone();
                if let Some(h) = zone.hover_xy {
                    let last = *pts.last().unwrap_or(&h);
                    if (h[0] - last[0]).abs() > 0.5 || (h[1] - last[1]).abs() > 0.5 {
                        pts.push(h);
                    }
                }
                if pts.len() < 2 {
                    return None;
                }
                pts
            }
        };
        (points_xy, zone.base_z, zone.base_z + height)
    };
    Some(ZonePreviewOverlay {
        points_xy,
        z_min,
        z_max,
        color: spec.color_rgba,
    })
}

fn ortho_box_bounds(
    s: [f64; 3],
    e: [f64; 3],
    view_code: u8,
    depth_center: f64,
) -> Option<(Vec<[f64; 2]>, f64, f64)> {
    let snap = |v: f64| (v / 16.0).round() * 16.0;
    let z_min = s[2].min(e[2]);
    let z_max = s[2].max(e[2]).max(z_min + MIN_BOX_SPAN_HU);
    if view_code == 1 {
        let (x0, x1) = (s[0].min(e[0]), s[0].max(e[0]));
        if x1 - x0 < MIN_BOX_SPAN_HU {
            return None;
        }
        let yc = snap(depth_center);
        Some((
            vec![[x0, yc - FOCUS_ZONE_HALF_HU], [x1, yc + FOCUS_ZONE_HALF_HU]],
            z_min,
            z_max,
        ))
    } else {
        let (y0, y1) = (s[1].min(e[1]), s[1].max(e[1]));
        if y1 - y0 < MIN_BOX_SPAN_HU {
            return None;
        }
        let xc = snap(depth_center);
        Some((
            vec![[xc - FOCUS_ZONE_HALF_HU, y0], [xc + FOCUS_ZONE_HALF_HU, y1]],
            z_min,
            z_max,
        ))
    }
}

/// Constructs a `Command::PlaceZone` from the current `zone` settings and XY footprint.
pub fn build_place_zone_command(
    zone: &ZoneToolState,
    points_xy: Vec<[f64; 2]>,
    base_z: f64,
) -> Command {
    Command::PlaceZone {
        kind: zone.selected_kind,
        points_xy,
        z_min: base_z,
        z_max: base_z + zone.height_hu.clamp(16.0, 4096.0),
        team: zone.team,
        damage: zone.damage,
        nav_tags: zone.nav_tags.trim().to_owned(),
    }
}

/// Commits the current `Polygon` draft via `Command::PlaceZone` (1 undo step!).
pub fn commit_zone_polygon(
    session: &mut Session,
    zone: &mut ZoneToolState,
) -> Result<bool, String> {
    if zone.polygon_pts_xy.len() < 3 {
        return Ok(false);
    }
    let cmd = build_place_zone_command(zone, zone.polygon_pts_xy.clone(), zone.base_z);
    let summary = session.apply(&[cmd]).map_err(|e| e.to_string())?;
    if !summary.created_ids.is_empty() {
        session.set_selection(summary.created_ids);
    }
    zone.clear_draft();
    Ok(true)
}

impl StudioHost {
    fn sample_zone_at(
        &self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        plane_z: f64,
        ctrl: bool,
    ) -> Option<DVec3> {
        let cam = *self.cameras.get(view);
        let grid = f64::from(self.ui_state.grid_size.max(1));
        if !ctrl {
            let ray = cam.screen_ray(norm[0], norm[1], aspect);
            let hidden = self.effective_hidden_ids(sess);
            let bounds = collect_entity_model_bounds(sess.map());
            let picker = ScenePicker::build_with_options(
                sess.map(),
                &hidden,
                &bounds,
                self.ui_state.show_tool_brushes,
            );
            if let Some((pt, _)) =
                picker.pick_solid_surface_with_cutaway(ray, self.ui_state.studio_43a.z_cutaway_max)
            {
                let s = snap_world_point(DVec3::new(pt.x, pt.y, 0.0), grid);
                return Some(DVec3::new(s.x, s.y, pt.z));
            }
        }
        let raw = ray_to_work_plane(&cam, [norm[0] as f32, norm[1] as f32], aspect, plane_z)?;
        Some(if ctrl {
            raw
        } else {
            snap_world_point(raw, grid)
        })
    }

    pub(crate) fn try_zone_hover(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Zones {
            return false;
        }
        let z = &self.ui_state.studio_42b.tactics_62.zone;
        if z.shape != ZoneDrawShape::Polygon || z.polygon_pts_xy.is_empty() {
            return true;
        }
        if let Some(pt) = self.sample_zone_at(sess, view, norm, aspect, z.base_z, ctrl) {
            let next = Some([pt.x, pt.y]);
            let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
            if zone.hover_xy != next {
                zone.hover_xy = next;
                self.bump_overlay();
            }
        }
        true
    }

    pub(crate) fn try_zone_click(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Zones {
            return false;
        }
        let z = &self.ui_state.studio_42b.tactics_62.zone;
        if z.shape != ZoneDrawShape::Polygon {
            return true;
        }
        if matches!(view, ViewKind::FrontXZ | ViewKind::SideYZ) {
            let msg = if self.ui_state.lang == Lang::De {
                "Polygon-Zonen bitte in 3D oder Draufsicht (TopXY) zeichnen"
            } else {
                "Draw Polygon zones in 3D or TopXY view"
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return true;
        }
        let plane_z = if z.polygon_pts_xy.is_empty() {
            0.0
        } else {
            z.base_z
        };
        let Some(pt) = self.sample_zone_at(sess, view, norm, aspect, plane_z, ctrl) else {
            return true;
        };
        let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
        let xy = [pt.x, pt.y];
        if zone.polygon_pts_xy.is_empty() {
            zone.base_z = pt.z;
        }
        let dup = zone
            .polygon_pts_xy
            .last()
            .is_some_and(|p| (p[0] - xy[0]).abs() < 0.5 && (p[1] - xy[1]).abs() < 0.5);
        if !dup {
            zone.polygon_pts_xy.push(xy);
        }
        zone.hover_xy = Some(xy);
        self.bump_overlay();
        true
    }

    pub(crate) fn try_zone_drag_start(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Zones {
            return false;
        }
        if self.ui_state.studio_42b.tactics_62.zone.shape != ZoneDrawShape::Box {
            return true;
        }
        let Some(pt) = self.sample_zone_at(sess, view, norm, aspect, 0.0, ctrl) else {
            return true;
        };
        let depth_center = match view {
            ViewKind::FrontXZ => self.cameras.get(view).position.y,
            ViewKind::SideYZ => self.cameras.get(view).position.x,
            _ => 0.0,
        };
        let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
        if let Some(vcode) = ortho_view_code(view) {
            zone.ortho_drag_start = Some(pt.to_array());
            zone.ortho_drag_curr = Some(pt.to_array());
            zone.ortho_drag_view = Some(vcode);
            zone.ortho_depth_center = depth_center;
        } else {
            zone.base_z = pt.z;
            zone.drag_start_xy = Some([pt.x, pt.y]);
            zone.drag_curr_xy = Some([pt.x, pt.y]);
        }
        self.backend().gesture_gate().begin_gesture();
        self.bump_overlay();
        true
    }

    pub(crate) fn try_zone_drag_move(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let z = &self.ui_state.studio_42b.tactics_62.zone;
        if z.drag_start_xy.is_none() && z.ortho_drag_start.is_none() {
            return false;
        }
        let pz = z.base_z;
        if let Some(pt) = self.sample_zone_at(sess, view, norm, aspect, pz, ctrl) {
            let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
            if zone.ortho_drag_start.is_some() {
                zone.ortho_drag_curr = Some(pt.to_array());
            } else {
                zone.drag_curr_xy = Some([pt.x, pt.y]);
            }
            self.bump_overlay();
        }
        true
    }

    pub(crate) fn try_zone_drag_end(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let (xy_start, o_start, o_curr, o_view, o_depth, pz) = {
            let z = &self.ui_state.studio_42b.tactics_62.zone;
            (
                z.drag_start_xy,
                z.ortho_drag_start,
                z.ortho_drag_curr,
                z.ortho_drag_view,
                z.ortho_depth_center,
                z.base_z,
            )
        };
        if xy_start.is_none() && o_start.is_none() {
            return false;
        }
        let sampled = self.sample_zone_at(sess, view, norm, aspect, pz, ctrl);
        let (cmd, selected_kind) = if let (Some(s), Some(vcode)) = (o_start, o_view) {
            let e = sampled.map(|p| p.to_array()).or(o_curr).unwrap_or(s);
            let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
            zone.clear_draft();
            let cmd = ortho_box_bounds(s, e, vcode, o_depth).map(|(pts, z_min, z_max)| {
                Command::PlaceZone {
                    kind: zone.selected_kind,
                    points_xy: pts,
                    z_min,
                    z_max,
                    team: zone.team,
                    damage: zone.damage,
                    nav_tags: zone.nav_tags.trim().to_owned(),
                }
            });
            (cmd, zone.selected_kind)
        } else {
            let start = xy_start.unwrap();
            let end = sampled
                .map(|p| [p.x, p.y])
                .or(self.ui_state.studio_42b.tactics_62.zone.drag_curr_xy)
                .unwrap_or(start);
            let (dx, dy) = ((end[0] - start[0]).abs(), (end[1] - start[1]).abs());
            let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
            let base_z = zone.base_z;
            zone.clear_draft();
            let cmd = (dx >= MIN_BOX_SPAN_HU && dy >= MIN_BOX_SPAN_HU)
                .then(|| build_place_zone_command(zone, vec![start, end], base_z));
            (cmd, zone.selected_kind)
        };
        self.backend().gesture_gate().end_gesture();
        if let Some(cmd) = cmd {
            match sess.apply(&[cmd]) {
                Ok(out) => {
                    if !out.created_ids.is_empty() {
                        sess.set_selection(out.created_ids);
                    }
                    let de = self.ui_state.lang == Lang::De;
                    let spec = map_zone_spec(selected_kind);
                    let lbl = if de { spec.label_de } else { spec.label_en };
                    self.ui_state.compile_log.push(if de {
                        format!("Zone platziert: {lbl}")
                    } else {
                        format!("Zone placed: {lbl}")
                    });
                    self.bump_scene();
                }
                Err(err) => self.ui_state.compile_log.push(format!("PlaceZone: {err}")),
            }
        } else {
            self.bump_overlay();
        }
        true
    }

    pub(crate) fn cancel_zone_draft(&mut self) {
        let zone = &mut self.ui_state.studio_42b.tactics_62.zone;
        let (had_drag, had_any) = (
            zone.drag_start_xy.is_some() || zone.ortho_drag_start.is_some(),
            zone.has_draft(),
        );
        zone.clear_draft();
        if had_drag {
            self.backend().gesture_gate().end_gesture();
        }
        if had_any {
            self.bump_overlay();
        }
    }

    pub(crate) fn build_focus_zone_box(&self, target_xyz: [f64; 3]) -> Vec<[f64; 2]> {
        let (x, y) = (target_xyz[0], target_xyz[1]);
        vec![
            [x - FOCUS_ZONE_HALF_HU, y - FOCUS_ZONE_HALF_HU],
            [x + FOCUS_ZONE_HALF_HU, y + FOCUS_ZONE_HALF_HU],
        ]
    }
}

const fn ortho_view_code(view: ViewKind) -> Option<u8> {
    match view {
        ViewKind::FrontXZ => Some(1),
        ViewKind::SideYZ => Some(2),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::LocalSessionBackend;
    use omni_session::{MapZoneKind, Session};
    use omni_view::ViewKind;

    use crate::gui::i18n::Lang;
    use crate::gui::state::ToolKind;
    use crate::gui::studio_62_state::ZoneDrawShape;
    use crate::gui::workspace_host::StudioHost;

    #[test]
    fn front_xz_box_places_valid_zone_and_polygon_logs_hint() {
        let mut host = StudioHost::new(
            Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
            Lang::De,
        );
        host.ui_state.tool = ToolKind::Zones;
        host.ui_state.studio_42b.tactics_62.zone.selected_kind = MapZoneKind::TriggerHurt;
        host.cameras.front.position.y = 128.0;
        let arc = host.backend().session();
        let mut sess = arc.lock().unwrap();
        assert!(host.try_zone_drag_start(&sess, ViewKind::FrontXZ, [0.25, 0.25], 1.5, true));
        assert!(host.try_zone_drag_move(&sess, ViewKind::FrontXZ, [0.75, 0.75], 1.5, true));
        assert!(host.try_zone_drag_end(&mut sess, ViewKind::FrontXZ, [0.75, 0.75], 1.5, true));
        let ent = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "trigger_hurt")
            .expect("FrontXZ Box drag must create trigger_hurt");
        let bb = ent.blocks[0].bounds().unwrap();
        assert!((bb.min.y - 0.0).abs() < 1.0 && (bb.max.y - 256.0).abs() < 1.0);
        assert!(bb.max.x - bb.min.x >= 16.0 && bb.max.z - bb.min.z >= 16.0);

        host.ui_state.studio_42b.tactics_62.zone.shape = ZoneDrawShape::Polygon;
        let logs0 = host.ui_state.compile_log.len();
        assert!(host.try_zone_click(&mut sess, ViewKind::SideYZ, [0.5, 0.5], 1.5, false));
        assert!(
            host.ui_state
                .studio_42b
                .tactics_62
                .zone
                .polygon_pts_xy
                .is_empty()
        );
        assert!(host.ui_state.compile_log.len() > logs0);
    }
}
