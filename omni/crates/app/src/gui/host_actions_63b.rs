//! Paket 6.3b action handlers on [`StudioHost`]. Off-lock background workers live in
//! [`crate::gui::host_actions_63b_workers`].

use std::path::Path;

use omni_session::{
    Command, Map, RopeChainSpec, TracktrainSpec, WeatherSpec, WorldFxSpec,
    sample_displacement_height_and_normal_at,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::studio_63b_state::{UiAction63b, World63bTab, World63bWorkerStatus};
use crate::gui::workspace_host::StudioHost;

const CAMERA_FOCUS_DIST_HU: f64 = 640.0;

impl StudioHost {
    /// Dispatches `UiAction::Action63b(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_63b(&mut self, action: &UiAction) -> bool {
        let UiAction::Action63b(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction63b::ToggleWorld63bSheet => self.exec_toggle_world_63b_sheet(),
            UiAction63b::OpenCustomSkyboxEditor => self.exec_open_custom_skybox_editor(),
            UiAction63b::PickPanoramaFile => self.exec_pick_panorama_file(),
            UiAction63b::ImportPanoramaPath(path) => self.exec_import_panorama_path(path),
            UiAction63b::Build3dSkyboxRing => self.exec_build_3d_skybox_ring(),
            UiAction63b::ApplyAtmosphereFinish => self.exec_apply_atmosphere_finish(),
            UiAction63b::StageDetailAndRadAssets => self.exec_stage_detail_and_rad_assets(),
            UiAction63b::PlanOrBakeCubemaps { run_bake } => self.exec_cubemaps_63b(run_bake),
            UiAction63b::PlaceVisHelpers => self.exec_place_vis_helpers(),
            UiAction63b::PlaceRopeChain => self.exec_place_rope_chain(),
            UiAction63b::PlaceTracktrain => self.exec_place_tracktrain(),
            UiAction63b::PlaceRoofAwareWeather => self.exec_place_roof_aware_weather(),
        }
        true
    }

    fn exec_toggle_world_63b_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.world_63b.open;
        if next {
            self.open_world_63b_sheet();
        } else {
            self.ui_state.studio_42b.world_63b.open = false;
            self.bump_overlay();
        }
    }

    fn exec_open_custom_skybox_editor(&mut self) {
        self.ui_state.studio_42b.world_63b.tab = World63bTab::SkyboxPanorama;
        self.open_world_63b_sheet();
    }

    fn open_world_63b_sheet(&mut self) {
        self.ui_state.studio_42b.world_63b.open = true;
        self.ui_state.terrain_sculpt.landscape.open = false;
        self.ui_state.terrain_sculpt.dressing.open = false;
        self.ui_state.studio_42b.empires_61b.open = false;
        self.ui_state.studio_42b.tactics_62.open = false;
        self.ui_state.studio_42b.release_63a.open = false;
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
        self.bump_overlay();
    }

    fn exec_build_3d_skybox_ring(&mut self) {
        let cfg = self.ui_state.studio_42b.world_63b.ring_cfg.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::Build3dSkyboxRing { config: cfg }])
                .map(|o| (o.created_ids.len(), o.deleted_ids.len()))
        };
        match res {
            Ok((c, d)) => self.finish_63b_ok(
                format!("3D-Skybox-Ring erzeugt (+{c}, -{d})"),
                format!("Built 3D skybox ring (+{c}, -{d})"),
            ),
            Err(err) => self.finish_63b_err("SkyboxRing", err),
        }
    }

    fn exec_apply_atmosphere_finish(&mut self) {
        let cfg = self.ui_state.studio_42b.world_63b.atmo_cfg.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::ApplyAtmosphereFinish { config: cfg }])
                .map(|o| (o.created_ids.len(), o.modified_ids.len()))
        };
        match res {
            Ok((c, m)) => self.finish_63b_ok(
                format!("Atmosphäre-Finish angewendet (+{c} neu, {m} aktualisiert)"),
                format!("Applied atmosphere finish (+{c} created, {m} updated)"),
            ),
            Err(err) => self.finish_63b_err("Atmosphere", err),
        }
    }

    fn exec_place_vis_helpers(&mut self) {
        let cfg = self.ui_state.studio_42b.world_63b.vis_cfg.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::PlaceVisHelpers { config: cfg }])
                .map(|o| (o.created_ids.len(), o.deleted_ids.len()))
        };
        match res {
            Ok((c, d)) => self.finish_63b_ok(
                format!("VIS-Helper erzeugt (+{c}, -{d})"),
                format!("Placed VIS helpers (+{c}, -{d})"),
            ),
            Err(err) => self.finish_63b_err("VisHelpers", err),
        }
    }

    fn exec_place_roof_aware_weather(&mut self) {
        let st = &self.ui_state.studio_42b.world_63b;
        let spec = WeatherSpec {
            kind: st.weather_kind,
            density: st.weather_density.clamp(10, 100),
            ..WeatherSpec::default()
        };
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::PlaceWorldFx {
                spec: WorldFxSpec::Weather(spec),
            }])
            .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => self.finish_63b_ok(
                format!("Wetter-Volumen erzeugt ({n} Entity)"),
                format!("Placed weather volume ({n} entity)"),
            ),
            Err(err) => self.finish_63b_err("Weather", err),
        }
    }

    fn exec_place_rope_chain(&mut self) {
        let focus = self.camera_focus_63b();
        let st = &self.ui_state.studio_42b.world_63b;
        let (slack, half) = (
            st.rope_slack.clamp(0.0, 4096.0),
            st.rope_span_hu.clamp(128.0, 4096.0) * 0.5,
        );
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let z = ground_z_63b(sess.map(), focus[0], focus[1]).unwrap_or(0.0) + 192.0;
            let spec = RopeChainSpec {
                points: vec![
                    [focus[0] - half, focus[1], z],
                    [focus[0], focus[1], z],
                    [focus[0] + half, focus[1], z],
                ],
                slack,
                ..RopeChainSpec::default()
            };
            sess.apply(&[Command::PlaceWorldFx {
                spec: WorldFxSpec::RopeChain(spec),
            }])
            .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => self.finish_63b_ok(
                format!("Seil-Kette platziert ({n} Knoten)"),
                format!("Placed rope chain ({n} nodes)"),
            ),
            Err(err) => self.finish_63b_err("RopeChain", err),
        }
    }

    fn exec_place_tracktrain(&mut self) {
        let focus = self.camera_focus_63b();
        let st = &self.ui_state.studio_42b.world_63b;
        let (speed, loop_route) = (st.train_speed.clamp(40.0, 2000.0), st.train_loop);
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let z = ground_z_63b(sess.map(), focus[0], focus[1]).unwrap_or(0.0) + 48.0;
            let (fx, fy) = (focus[0], focus[1]);
            let points = if loop_route {
                vec![
                    [fx - 256.0, fy - 256.0, z],
                    [fx + 256.0, fy - 256.0, z],
                    [fx + 256.0, fy + 256.0, z],
                    [fx - 256.0, fy + 256.0, z],
                ]
            } else {
                vec![[fx - 384.0, fy, z], [fx, fy, z], [fx + 384.0, fy, z]]
            };
            let spec = TracktrainSpec {
                points,
                speed,
                loop_route,
                ..TracktrainSpec::default()
            };
            sess.apply(&[Command::PlaceWorldFx {
                spec: WorldFxSpec::Tracktrain(spec),
            }])
            .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => self.finish_63b_ok(
                format!("Tracktrain-Route platziert ({n} Entities)"),
                format!("Placed tracktrain route ({n} entities)"),
            ),
            Err(err) => self.finish_63b_err("Tracktrain", err),
        }
    }

    fn camera_focus_63b(&self) -> [f64; 3] {
        let cam = self.cameras.get(self.active_view_kind());
        let (forward, _, _) = cam.basis();
        let p = if cam.kind.is_ortho() {
            cam.position
        } else {
            cam.position + forward * CAMERA_FOCUS_DIST_HU
        };
        p.to_array()
    }

    pub(crate) fn finish_63b_ok(&mut self, de_msg: String, en_msg: String) {
        self.ui_state.studio_42b.world_63b.status = World63bWorkerStatus::Done {
            summary_de: de_msg.clone(),
            summary_en: en_msg.clone(),
        };
        self.log_63b(de_msg, en_msg);
        self.bump_scene();
    }

    pub(crate) fn finish_63b_err(&mut self, tag: &str, err: impl std::fmt::Display) {
        let msg = err.to_string();
        self.ui_state.studio_42b.world_63b.status = World63bWorkerStatus::Error(msg.clone());
        self.fail_63b(tag, msg);
    }

    pub(crate) fn log_63b(&mut self, de_msg: String, en_msg: String) {
        let msg = if self.ui_state.lang == Lang::De {
            de_msg
        } else {
            en_msg
        };
        self.ui_state.compile_log.push(msg);
    }

    pub(crate) fn fail_63b(&mut self, tag: &str, err: impl std::fmt::Display) {
        self.ui_state.compile_log.push(format!("{tag}: {err}"));
        self.open_log_shelf();
    }
}

fn ground_z_63b(map: &Map, x: f64, y: f64) -> Option<f64> {
    if let Some((z, _)) = sample_displacement_height_and_normal_at(&map.blocks, x, y, None) {
        return Some(z);
    }
    map.blocks
        .iter()
        .filter(|b| {
            !b.faces
                .iter()
                .all(|f| f.material.to_ascii_lowercase().contains("toolsskybox"))
        })
        .filter_map(|b| b.bounds().ok())
        .filter(|a| x >= a.min.x && x <= a.max.x && y >= a.min.y && y <= a.max.y)
        .map(|a| a.max.z)
        .reduce(f64::max)
}

pub(crate) fn find_compiled_bsp_63b(
    game_dir: &Path,
    project_dir: Option<&Path>,
    map_name: &str,
) -> Option<std::path::PathBuf> {
    let game_bsp = game_dir.join("maps").join(format!("{map_name}.bsp"));
    if game_bsp.is_file() {
        return Some(game_bsp);
    }
    let proj = project_dir?;
    ["build", "maps"].into_iter().find_map(|sub| {
        let cand = proj.join(sub).join(format!("{map_name}.bsp"));
        cand.is_file().then_some(cand)
    })
}
