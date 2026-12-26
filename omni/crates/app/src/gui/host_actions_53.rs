//! Paket 5.3 action handlers and revision-cached overlay synchronization on [`StudioHost`].

use glam::DVec2;
use omni_session::{
    Block, Command, Entity, PropSpraySpec, RoadBenchSpec, Session, SprayKind, WaterDepthClass,
    WaterVolumeSpec, analyze_water_ford_depths_in_map, block_has_displacement, is_water_material,
    sample_catmull_rom_frame, sample_displacement_height_and_normal_at,
};
use omni_view::{OverlayState, WaterDepthMarker};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::ToolKind;
use crate::gui::studio_53_state::{DressingTab, UiAction53};
use crate::gui::workspace_host::StudioHost;

const ROAD_PREVIEW_STEP_HU: f64 = 128.0;
const ROAD_PREVIEW_LIFT_HU: f64 = 8.0;
const GRADE_SAMPLE_STEP_HU: f64 = 64.0;
const CAMERA_TARGET_DIST_HU: f64 = 640.0;

impl StudioHost {
    /// Dispatches `UiAction::Action53(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_53(&mut self, action: &UiAction) -> bool {
        let UiAction::Action53(sub) = action else {
            return false;
        };
        match *sub {
            UiAction53::ToggleDressingSheet => self.exec_toggle_dressing_sheet(),
            UiAction53::AddDefaultValleyRoad => self.exec_add_default_valley_road(),
            UiAction53::AddCameraTargetWaypoint => self.exec_add_camera_target_waypoint(),
            UiAction53::ClearRoadWaypoints => self.exec_clear_road_waypoints(),
            UiAction53::GradeRoadSpline => self.exec_grade_road_spline(),
            UiAction53::SprayProps => self.exec_spray_props(),
            UiAction53::DressBaseArea => self.exec_dress_base_area(),
            UiAction53::ApplyBatchPropFades => self.exec_apply_batch_prop_fades(),
            UiAction53::CreateWaterVolume => self.exec_create_water_volume(),
            UiAction53::BindWaterCubemaps => self.exec_bind_water_cubemaps(),
            UiAction53::OverlayToggleChanged => self.bump_overlay(),
        }
        true
    }

    fn exec_toggle_dressing_sheet(&mut self) {
        let next = !self.ui_state.terrain_sculpt.dressing.open;
        self.ui_state.terrain_sculpt.dressing.open = next;
        if next {
            self.ui_state.terrain_sculpt.landscape.open = false;
            self.ui_state.studio_42b.empires_61b.open = false;
            self.ui_state.studio_42b.tactics_62.open = false;
            self.ui_state.studio_42b.release_63a.open = false;
            self.ui_state.studio_42b.world_63b.open = false;
            self.ui_state.studio_42b.assets_71a.open = false;
            self.ui_state.studio_42b.rescue_73.open = false;
            self.ui_state.studio_42b.opt.close_overlay();
            self.ui_state.show_tie_entity_popover = false;
            self.ui_state.show_brush_ops_popover = false;
            self.ui_state.show_arch_shapes_popover = false;
            self.ui_state.face_edit.open = false;
            self.ui_state.inspector_42a.map_properties_open = false;
            self.ui_state.inspector_42a.entity_report_open = false;
            self.ui_state.studio_42b.io_editor_open = false;
            self.ui_state.studio_43a.paste_special_open = false;
            self.ui_state.studio_43a.instance_prompt = None;
            self.ui_state.show_search = false;
            self.ui_state.search_focus_pending = false;
            self.ui_state.show_project_popover = false;
        }
        self.bump_overlay();
    }

    fn camera_target_xyz(&self) -> [f64; 3] {
        let cam = self.cameras.get(self.active_view_kind());
        let p = if cam.kind.is_ortho() {
            cam.position
        } else {
            let (forward, _, _) = cam.basis();
            cam.position + forward * CAMERA_TARGET_DIST_HU
        };
        p.to_array()
    }

    fn exec_add_default_valley_road(&mut self) {
        let wps = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            default_valley_waypoints(&sess.map().blocks)
        };
        let n = wps.len();
        self.ui_state.terrain_sculpt.dressing.road_waypoints = wps;
        self.ui_state
            .terrain_sculpt
            .dressing
            .last_road_max_grade_deg = None;
        self.log_53(
            format!("Tal-Route geladen ({n} Wegpunkte)"),
            format!("Loaded valley route ({n} waypoints)"),
        );
        self.bump_overlay();
    }

    fn exec_add_camera_target_waypoint(&mut self) {
        let target = self.camera_target_xyz();
        let wp = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let xy = clamp_xy_to_disp(&sess.map().blocks, [target[0], target[1]]);
            let z = sample_z(&sess.map().blocks, xy[0], xy[1]).unwrap_or(target[2]);
            [xy[0], xy[1], z]
        };
        self.ui_state
            .terrain_sculpt
            .dressing
            .road_waypoints
            .push(wp);
        let n = self.ui_state.terrain_sculpt.dressing.road_waypoints.len();
        let (x, y, z) = (wp[0], wp[1], wp[2]);
        self.log_53(
            format!("Wegpunkt #{n} bei ({x:.0}, {y:.0}, {z:.0}) HU"),
            format!("Added waypoint #{n} at ({x:.0}, {y:.0}, {z:.0}) HU"),
        );
        self.bump_overlay();
    }

    fn exec_clear_road_waypoints(&mut self) {
        self.ui_state.terrain_sculpt.dressing.road_waypoints.clear();
        self.ui_state
            .terrain_sculpt
            .dressing
            .last_road_max_grade_deg = None;
        self.bump_overlay();
    }

    fn exec_grade_road_spline(&mut self) {
        let dr = self.ui_state.terrain_sculpt.dressing.clone();
        let (width_hu, shoulder_hu, max_grade_deg) = (
            dr.road_width_hu.clamp(384.0, 640.0),
            dr.road_shoulder_hu.clamp(128.0, 320.0),
            dr.road_max_grade_deg.clamp(12.0, 28.0),
        );
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            if self.ui_state.terrain_sculpt.dressing.road_waypoints.len() < 2 {
                self.ui_state.terrain_sculpt.dressing.road_waypoints =
                    default_valley_waypoints(&sess.map().blocks);
            }
            let control_points: Vec<[f64; 2]> = self
                .ui_state
                .terrain_sculpt
                .dressing
                .road_waypoints
                .iter()
                .map(|p| [p[0], p[1]])
                .collect();
            let spec = RoadBenchSpec {
                control_points: control_points.clone(),
                width_hu,
                shoulder_hu,
                max_grade_deg,
                paint_road_alpha: true,
                emit_road_overlays: dr.place_road_overlays,
                overlay_material: None,
                emit_cliff_overlays: dr.place_cliff_overlays,
                cliff_overlay_material: None,
            };
            sess.apply(&[Command::GradeRoadSpline { spec }]).map(|o| {
                let g =
                    measure_max_road_grade_deg(&sess.map().blocks, &control_points).unwrap_or(0.0);
                (o.modified_ids.len(), o.created_ids.len(), g)
            })
        };
        match res {
            Ok((m, c, g)) => {
                self.ui_state
                    .terrain_sculpt
                    .dressing
                    .last_road_max_grade_deg = Some(g);
                self.ui_state
                    .terrain_sculpt
                    .dressing
                    .invalidate_depth_cache();
                self.log_53(
                    format!("Bankett-Straße: {m} Tiles, {c} Overlays, Max {g:.1}°"),
                    format!("Graded road bench: {m} tiles, {c} overlays, max {g:.1}°"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("RoadBench", err),
        }
    }

    fn exec_spray_props(&mut self) {
        let cam = self.camera_target_xyz();
        let dr = &self.ui_state.terrain_sculpt.dressing;
        let (biome, radius_hu, spacing_hu, seed, align_to_normal) = (
            dr.biome,
            dr.spray_radius_hu.clamp(192.0, 1536.0),
            dr.spray_spacing_hu.clamp(96.0, 384.0),
            dr.spray_seed,
            dr.align_to_normal,
        );
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let center = clamp_xy_to_disp(&sess.map().blocks, [cam[0], cam[1]]);
            let spec = PropSpraySpec {
                center,
                radius_hu,
                spacing_hu,
                seed,
                biome,
                kind: SprayKind::All,
                custom_model: None,
                custom_skin: 0,
                align_to_normal,
                max_slope_deg: 36.0,
                min_z: None,
                max_z: None,
                max_props: 64,
            };
            sess.apply(&[Command::SprayProps { spec }])
                .map(|o| (o.created_ids.len(), center))
        };
        match res {
            Ok((n, c)) => {
                self.log_53(
                    format!("Prop-Zone: {n} Props bei ({:.0}, {:.0}) HU", c[0], c[1]),
                    format!("Prop zone: {n} props at ({:.0}, {:.0}) HU", c[0], c[1]),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("SprayProps", err),
        }
    }

    fn exec_dress_base_area(&mut self) {
        let cam = self.camera_target_xyz();
        let seed = self.ui_state.terrain_sculpt.dressing.spray_seed;
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let center = clamp_xy_to_disp(&sess.map().blocks, [cam[0], cam[1]]);
            sess.apply(&[Command::DressBaseArea {
                center_xy: Some(center),
                seed,
            }])
            .map(|o| (o.created_ids.len(), center))
        };
        match res {
            Ok((n, c)) => {
                self.log_53(
                    format!(
                        "Basis dekoriert: {n} Props bei ({:.0}, {:.0}) HU",
                        c[0], c[1]
                    ),
                    format!("Dressed base: {n} props at ({:.0}, {:.0}) HU", c[0], c[1]),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("DressBaseArea", err),
        }
    }

    fn exec_apply_batch_prop_fades(&mut self) {
        let dr = &self.ui_state.terrain_sculpt.dressing;
        let (snap_to_terrain, align_to_normal, apply_four_tier_fades) = (
            dr.snap_to_terrain,
            dr.align_to_normal,
            dr.apply_four_tier_fades,
        );
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let targets: Vec<String> = sess
                .selection()
                .into_iter()
                .filter(|id| {
                    sess.map()
                        .entities
                        .iter()
                        .any(|e| &e.id == id && e.classname == "prop_static")
                })
                .collect();
            sess.apply(&[Command::ApplyBatchPropFades {
                targets,
                snap_to_terrain,
                align_to_normal,
                apply_four_tier_fades,
            }])
            .map(|o| o.modified_ids.len())
        };
        match res {
            Ok(n) => {
                self.log_53(
                    format!("Smart Snap & Fade: {n} Props aktualisiert"),
                    format!("Smart Snap & Fade: updated {n} prop(s)"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("PropFades", err),
        }
    }

    fn exec_create_water_volume(&mut self) {
        let cam = self.camera_target_xyz();
        let dr = &self.ui_state.terrain_sculpt.dressing;
        let (water_z, half, water_material, alpha, overlays, cubemaps) = (
            dr.water_level_z.clamp(-256.0, 512.0),
            dr.water_half_extent_hu.clamp(128.0, 2048.0),
            dr.water_material.clone(),
            dr.paint_shoreline_alpha,
            dr.place_shoreline_overlays,
            dr.auto_bind_cubemaps,
        );
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let center = water_center_xy(&sess.map().blocks, [cam[0], cam[1]]);
            let (min_xy, max_xy) = (
                [center[0] - half, center[1] - half],
                [center[0] + half, center[1] + half],
            );
            let bottom_z = compute_water_bottom_z(&sess.map().blocks, min_xy, max_xy, water_z);
            let spec = WaterVolumeSpec {
                name: None,
                min_xy,
                max_xy,
                water_z,
                bottom_z,
                water_material,
                blend_shoreline_alpha: alpha,
                emit_shoreline_overlays: overlays,
                bind_cubemaps: cubemaps,
            };
            sess.apply(&[Command::CreateWaterVolume { spec }])
                .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => {
                self.ui_state
                    .terrain_sculpt
                    .dressing
                    .invalidate_depth_cache();
                self.log_53(
                    format!("Source-Wasser eingefügt: Z={water_z:.0} HU, {n} Objekte"),
                    format!("Inserted Source water: Z={water_z:.0} HU, {n} created"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("WaterVolume", err),
        }
    }

    fn exec_bind_water_cubemaps(&mut self) {
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::BindWaterCubemaps])
                .map(|o| (o.modified_ids.len(), o.created_ids.len()))
        };
        match res {
            Ok((m, c)) => {
                self.log_53(
                    format!("Wasser-Cubemaps: {m} geändert, {c} neu"),
                    format!("Water cubemaps: {m} updated, {c} created"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_53("WaterCubemaps", err),
        }
    }

    fn log_53(&mut self, de_msg: String, en_msg: String) {
        self.ui_state
            .compile_log
            .push(if self.ui_state.lang == Lang::De {
                de_msg
            } else {
                en_msg
            });
    }

    fn fail_53(&mut self, tag: &str, err: impl std::fmt::Display) {
        self.ui_state.compile_log.push(format!("{tag}: {err}"));
        self.open_log_shelf();
    }

    /// Populates context-scoped `road_spline_preview` and revision-cached `water_depth_markers`.
    pub(crate) fn sync_53_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let tool = self.ui_state.tool;
        let dr = &mut self.ui_state.terrain_sculpt.dressing;
        let show_road = dr.open
            && dr.tab == DressingTab::Roads
            && dr.show_road_preview
            && dr.road_waypoints.len() >= 2;
        if show_road {
            overlays.road_spline_preview =
                build_road_preview_points(&sess.map().blocks, &dr.road_waypoints);
        } else {
            overlays.road_spline_preview.clear();
        }
        let water_tab_open = dr.open && dr.tab == DressingTab::Water;
        let need_counts = water_tab_open || dr.show_ford_depth_overlay;
        if need_counts {
            let rev = sess.revision();
            if dr.cached_depth_rev != Some(rev) {
                let step_hu = adaptive_water_step_hu(&sess.map().blocks, &sess.map().entities);
                let a = analyze_water_ford_depths_in_map(sess.map(), step_hu);
                let markers = a
                    .samples
                    .into_iter()
                    .map(|s| WaterDepthMarker {
                        pos: s.pos,
                        depth_hu: s.depth_hu,
                        class: match s.class {
                            WaterDepthClass::ShallowFord => 0,
                            WaterDepthClass::CautionZone => 1,
                            WaterDepthClass::DrownZone => 2,
                        },
                    })
                    .collect();
                dr.cached_depth_markers = markers;
                (
                    dr.cached_shallow_count,
                    dr.cached_caution_count,
                    dr.cached_drown_count,
                ) = (a.shallow_count, a.caution_count, a.drown_count);
                dr.cached_depth_rev = Some(rev);
            }
        }
        if dr.show_ford_depth_overlay && (water_tab_open || tool == ToolKind::Terrain) {
            overlays.water_depth_markers = dr.cached_depth_markers.clone();
        } else {
            overlays.water_depth_markers.clear();
        }
    }
}

fn sample_z(blocks: &[Block], x: f64, y: f64) -> Option<f64> {
    sample_displacement_height_and_normal_at(blocks, x, y, None).map(|(z, _)| z)
}

fn displacement_xy_bounds(blocks: &[Block]) -> Option<([f64; 2], [f64; 2])> {
    let (mut mn, mut mx, mut any) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2], false);
    for a in blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
    {
        mn = [mn[0].min(a.min.x), mn[1].min(a.min.y)];
        mx = [mx[0].max(a.max.x), mx[1].max(a.max.y)];
        any = true;
    }
    any.then_some((mn, mx))
}

fn clamp_xy_to_disp(blocks: &[Block], xy: [f64; 2]) -> [f64; 2] {
    displacement_xy_bounds(blocks).map_or(xy, |(mn, mx)| {
        [xy[0].clamp(mn[0], mx[0]), xy[1].clamp(mn[1], mx[1])]
    })
}

fn water_center_xy(blocks: &[Block], cam_xy: [f64; 2]) -> [f64; 2] {
    displacement_xy_bounds(blocks).map_or(cam_xy, |(mn, mx)| {
        if cam_xy[0] >= mn[0] && cam_xy[0] <= mx[0] && cam_xy[1] >= mn[1] && cam_xy[1] <= mx[1] {
            cam_xy
        } else {
            [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5]
        }
    })
}

fn compute_water_bottom_z(blocks: &[Block], mn: [f64; 2], mx: [f64; 2], wz: f64) -> f64 {
    let mut min_z = wz - 128.0;
    for ix in 0..=4 {
        let x = mn[0] + (mx[0] - mn[0]) * (ix as f64 / 4.0);
        for iy in 0..=4 {
            let y = mn[1] + (mx[1] - mn[1]) * (iy as f64 / 4.0);
            if let Some(hz) = sample_z(blocks, x, y) {
                min_z = min_z.min(hz - 96.0);
            }
        }
    }
    min_z.min(wz - 128.0)
}

fn default_valley_waypoints(blocks: &[Block]) -> Vec<[f64; 3]> {
    let (mn, mx) = displacement_xy_bounds(blocks).unwrap_or(([-512.0; 2], [512.0; 2]));
    let (px, py) = ((mx[0] - mn[0]) * 0.12, (mx[1] - mn[1]) * 0.12);
    [
        [mn[0] + px, mn[1] + py],
        [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5],
        [mx[0] - px, mx[1] - py],
    ]
    .into_iter()
    .map(|[x, y]| [x, y, sample_z(blocks, x, y).unwrap_or(0.0)])
    .collect()
}

pub(crate) fn build_road_preview_points(blocks: &[Block], wps: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for seg in wps.windows(2) {
        let (a, b) = (
            DVec2::new(seg[0][0], seg[0][1]),
            DVec2::new(seg[1][0], seg[1][1]),
        );
        let steps = ((a.distance(b) / ROAD_PREVIEW_STEP_HU).ceil() as usize).clamp(4, 32);
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            let xy = a.lerp(b, t);
            let z = sample_z(blocks, xy.x, xy.y).unwrap_or(seg[0][2] + (seg[1][2] - seg[0][2]) * t);
            out.push([xy.x, xy.y, z + ROAD_PREVIEW_LIFT_HU]);
        }
    }
    if let Some(last) = wps.last() {
        out.push([
            last[0],
            last[1],
            sample_z(blocks, last[0], last[1]).unwrap_or(last[2]) + ROAD_PREVIEW_LIFT_HU,
        ]);
    }
    out
}

fn adaptive_water_step_hu(blocks: &[Block], entities: &[Entity]) -> f64 {
    let mut max_span = 0.0_f64;
    for b in blocks
        .iter()
        .chain(entities.iter().flat_map(|e| e.blocks.iter()))
        .filter(|b| b.faces.iter().any(|f| is_water_material(&f.material)))
    {
        if let Ok(a) = b.bounds() {
            max_span = max_span.max(a.max.x - a.min.x).max(a.max.y - a.min.y);
        }
    }
    (max_span / 9.0).clamp(160.0, 320.0)
}

fn measure_max_road_grade_deg(blocks: &[Block], pts: &[[f64; 2]]) -> Option<f64> {
    if pts.len() < 2 {
        return None;
    }
    let ctrl_3d: Vec<[f64; 3]> = pts.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    let total_len: f64 = pts
        .windows(2)
        .map(|w| DVec2::from_array(w[0]).distance(DVec2::from_array(w[1])))
        .sum();
    let steps = ((total_len / GRADE_SAMPLE_STEP_HU).ceil() as usize).clamp(16, 256);
    let (mut prev, mut max_deg): (Option<(DVec2, f64)>, Option<f64>) = (None, None);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let Some((pos, _, _)) = sample_catmull_rom_frame(&ctrl_3d, t) else {
            continue;
        };
        let xy = DVec2::new(pos.x, pos.y);
        let Some(z) = sample_z(blocks, xy.x, xy.y) else {
            continue;
        };
        if let Some((pxy, pz)) = prev {
            let h = xy.distance(pxy);
            if h > 1.0 {
                let deg = DVec2::new(h, (z - pz).abs()).to_angle().to_degrees();
                max_deg = Some(max_deg.map_or(deg, |m| m.max(deg)));
            }
        }
        prev = Some((xy, z));
    }
    max_deg
}
