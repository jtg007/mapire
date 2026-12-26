//! Paket 6.2 action handlers and zero-I/O revision-cached overlay/report sync on [`StudioHost`].

use omni_session::{
    Command, Session, analyze_artillery_range, analyze_map_economy, analyze_rush_timing,
    analyze_sightlines, analyze_walkability, evaluate_seed_sweep, global_asset_catalog,
    measure_map_symmetry,
};
use omni_view::{ArtilleryRingOverlay, OverlayState, SightlineOverlay, SymmetryAxisOverlay};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::minimap_dock_2d::build_minimap_cache;
use crate::gui::minimap_editor_canvas::framing_hash;
use crate::gui::state::ToolKind;
use crate::gui::studio_62_state::{Studio62Tab, UiAction62, sym_mode_code};
use crate::gui::tools_zones::{
    build_place_zone_command, build_zone_preview_overlay, commit_zone_polygon,
};
use crate::gui::workspace_host::StudioHost;

const ARTY_BE_COLOR: [f32; 4] = [0.28, 0.65, 0.98, 0.90];
const ARTY_NF_COLOR: [f32; 4] = [0.96, 0.44, 0.24, 0.90];
const SIGHT_CLEAR_COLOR: [f32; 4] = [0.35, 0.90, 0.56, 0.85];
const SIGHT_BASE_WARN_COLOR: [f32; 4] = [0.98, 0.62, 0.20, 0.92];
const CAMERA_FOCUS_DIST_HU: f64 = 640.0;

impl StudioHost {
    /// Dispatches `UiAction::Action62(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_62(&mut self, action: &UiAction) -> bool {
        let UiAction::Action62(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction62::ToggleTacticsSheet => self.exec_toggle_tactics_sheet(),
            UiAction62::ToggleMinimapDock => {
                let next = !self.ui_state.studio_42b.tactics_62.minimap_open;
                self.ui_state.studio_42b.tactics_62.minimap_open = next;
                if next {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    let cfg = sess.resolved_release_config();
                    self.ui_state.studio_42b.tactics_62.cached_minimap =
                        Some(build_minimap_cache(sess.map(), sess.revision(), &cfg));
                }
                self.bump_overlay();
            }
            UiAction62::OverlayChanged => self.bump_overlay(),
            UiAction62::PlaceZoneActive => self.exec_place_zone_at_focus(),
            UiAction62::FinishZonePolygon => self.exec_finish_zone_polygon(),
            UiAction62::CancelZonePolygon => self.cancel_zone_draft(),
            UiAction62::ApplySymmetry => self.exec_apply_symmetry(),
            UiAction62::SwapSelectionBeNf => self.exec_swap_selection_be_nf(),
            UiAction62::RunSeedSweep => self.exec_run_seed_sweep(),
            UiAction62::ApplySweepSeed(seed) => self.exec_apply_sweep_seed(seed),
            UiAction62::TeleportCameraXy(xy) => self.exec_teleport_camera_xy(xy),
        }
        true
    }

    fn exec_toggle_tactics_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.tactics_62.open;
        self.ui_state.studio_42b.tactics_62.open = next;
        if next {
            self.ui_state.terrain_sculpt.landscape.open = false;
            self.ui_state.terrain_sculpt.dressing.open = false;
            self.ui_state.studio_42b.empires_61b.open = false;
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

    fn exec_place_zone_at_focus(&mut self) {
        let cam = self.cameras.get(self.active_view_kind());
        let (forward, _, _) = cam.basis();
        let target = if cam.kind.is_ortho() {
            cam.position
        } else {
            cam.position + forward * CAMERA_FOCUS_DIST_HU
        };
        let box_pts = self.build_focus_zone_box(target.to_array());
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let cmd = build_place_zone_command(
                &self.ui_state.studio_42b.tactics_62.zone,
                box_pts,
                target.z.max(0.0) - 32.0,
            );
            sess.apply(&[cmd]).map(|out| {
                if !out.created_ids.is_empty() {
                    sess.set_selection(out.created_ids.clone());
                }
                out.created_ids.len()
            })
        };
        match res {
            Ok(n) => {
                self.log_62(
                    format!("Zone am Fokus platziert ({n} Brush/Entity)"),
                    format!("Placed zone at focus ({n} brush/entity)"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_62("PlaceZone", err),
        }
    }

    pub(crate) fn exec_finish_zone_polygon(&mut self) {
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            commit_zone_polygon(&mut sess, &mut self.ui_state.studio_42b.tactics_62.zone)
        };
        match res {
            Ok(true) => {
                self.log_62(
                    "Polygon-Zone erstellt".to_owned(),
                    "Polygon zone created".to_owned(),
                );
                self.bump_scene();
            }
            Ok(false) => {}
            Err(err) => self.fail_62("PolygonZone", err),
        }
    }

    fn exec_apply_symmetry(&mut self) {
        let st = &self.ui_state.studio_42b.tactics_62;
        let cmd = Command::ApplySymmetry {
            mode: st.sym_mode,
            source_side: st.sym_source,
            center_xy: [0.0, 0.0],
            swap_faction: st.sym_swap_faction,
            repair_existing: st.sym_repair_existing,
        };
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[cmd])
                .map(|o| (o.created_ids.len(), o.deleted_ids.len()))
        };
        match res {
            Ok((created, deleted)) => {
                self.ui_state.studio_42b.tactics_62.invalidate_caches();
                self.log_62(
                    format!("Symmetrie angewendet: +{created} erstellt, -{deleted} bereinigt"),
                    format!("Applied symmetry: +{created} created, -{deleted} cleaned"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_62("ApplySymmetry", err),
        }
    }

    fn exec_swap_selection_be_nf(&mut self) {
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let target_ids = sess.selection();
            if target_ids.is_empty() {
                None
            } else {
                Some(
                    sess.apply(&[Command::SwapSelectionBeNf { target_ids }])
                        .map(|o| o.modified_ids.len()),
                )
            }
        };
        match res {
            None => self.log_62(
                "BE <-> NF: keine Auswahl".to_owned(),
                "BE <-> NF: nothing selected".to_owned(),
            ),
            Some(Ok(m)) => {
                self.ui_state.studio_42b.tactics_62.invalidate_caches();
                self.log_62(
                    format!("BE <-> NF getauscht ({m} Element(e))"),
                    format!("Swapped BE <-> NF ({m} item(s))"),
                );
                self.bump_scene();
            }
            Some(Err(err)) => self.fail_62("SwapBeNf", err),
        }
    }

    fn exec_run_seed_sweep(&mut self) {
        let ls = &self.ui_state.terrain_sculpt.landscape;
        let report =
            evaluate_seed_sweep(ls.archetype, ls.seed, 8, ls.world_span_hu, ls.amplitude_hu);
        let best = report.best_seed;
        self.ui_state.studio_42b.tactics_62.cached_sweep = Some(report);
        self.log_62(
            format!("Seed-Sweep abgeschlossen: bester Seed #{best}"),
            format!("Seed sweep complete: best seed #{best}"),
        );
    }

    fn exec_apply_sweep_seed(&mut self, seed: u64) {
        self.ui_state.terrain_sculpt.landscape.seed = seed;
        self.log_62(
            format!("Landschafts-Seed #{seed} übernommen"),
            format!("Applied landscape seed #{seed}"),
        );
    }

    fn exec_teleport_camera_xy(&mut self, xy: [f64; 2]) {
        let cam = self.active_camera_mut();
        cam.position.x = xy[0];
        cam.position.y = xy[1];
        if !cam.kind.is_ortho() && cam.position.z < 256.0 {
            cam.position.z = 512.0;
        }
        self.bump_camera();
    }

    fn log_62(&mut self, de_msg: String, en_msg: String) {
        self.ui_state
            .compile_log
            .push(if self.ui_state.lang == Lang::De {
                de_msg
            } else {
                en_msg
            });
    }

    fn fail_62(&mut self, tag: &str, err: impl std::fmt::Display) {
        self.ui_state.compile_log.push(format!("{tag}: {err}"));
        self.open_log_shelf();
    }

    /// Populates zero-I/O revision-cached Paket 6.2 tactical overlays & sheet analytics.
    pub(crate) fn sync_62_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let rev = sess.revision();
        let map = sess.map();
        let active_tool = self.ui_state.tool;
        let st = &mut self.ui_state.studio_42b.tactics_62;

        if st.cached_rev != Some(rev) {
            st.cached_rev = Some(rev);
            st.cached_sym = None;
            st.cached_sym_mode = None;
            st.cached_econ = None;
            st.cached_arty = None;
            st.cached_rush = None;
            st.cached_sight = None;
            st.cached_walk = None;
            st.cached_minimap = None;
        }

        overlays.zone_preview = if active_tool == ToolKind::Zones {
            build_zone_preview_overlay(&st.zone)
        } else {
            None
        };

        let need_sym_report = st.open && st.tab == Studio62Tab::Symmetry;
        if need_sym_report && (st.cached_sym.is_none() || st.cached_sym_mode != Some(st.sym_mode)) {
            st.cached_sym = Some(measure_map_symmetry(map, st.sym_mode, [0.0, 0.0]));
            st.cached_sym_mode = Some(st.sym_mode);
        }

        if st.open && st.tab == Studio62Tab::Economy && st.cached_econ.is_none() {
            st.cached_econ = Some(analyze_map_economy(map));
        }

        let need_arty = st.show_artillery_rings || (st.open && st.tab == Studio62Tab::Tactics);
        let need_sight = st.show_sightlines || (st.open && st.tab == Studio62Tab::Tactics);
        let need_tactics = st.open && st.tab == Studio62Tab::Tactics;

        let need_arty_eval = need_arty
            && st
                .cached_arty
                .as_ref()
                .is_none_or(|(w, _)| *w != st.artillery_weapon);
        let need_sight_eval = need_sight && st.cached_sight.is_none();
        let need_rush_eval = need_tactics && st.cached_rush.is_none();
        let need_walk_eval = need_tactics && st.cached_walk.is_none();

        if need_arty_eval || need_sight_eval || need_rush_eval || need_walk_eval {
            let (ctx, _missing) = global_asset_catalog().build_cached_check_context_for_map(map);
            if need_arty_eval {
                let rep = analyze_artillery_range(map, &ctx, st.artillery_weapon, None);
                st.cached_arty = Some((st.artillery_weapon, rep));
            }
            if need_sight_eval {
                st.cached_sight = Some(analyze_sightlines(map, &ctx));
            }
            if need_rush_eval {
                st.cached_rush = Some(analyze_rush_timing(map, &ctx));
            }
            if need_walk_eval {
                st.cached_walk = Some(analyze_walkability(map, &ctx));
            }
        }

        overlays.symmetry_axis = st.show_sym_axis.then(|| {
            let (z_hu, span_hu) = if map.blocks.is_empty() {
                (16.0, 8192.0)
            } else {
                let b = crate::gui::look_adapter::compute_map_bounds(map);
                let span = (b.max.x - b.min.x).max(b.max.y - b.min.y);
                let safe_span = if span.is_finite() && span >= 256.0 {
                    span.clamp(1024.0, 32_768.0)
                } else {
                    8192.0
                };
                let z = if b.min.z.is_finite() {
                    b.min.z + 16.0
                } else {
                    16.0
                };
                (z, safe_span)
            };
            SymmetryAxisOverlay {
                center_xy: [0.0, 0.0],
                mode: sym_mode_code(st.sym_mode),
                z_hu,
                span_hu,
            }
        });

        overlays.artillery_rings = if st.show_artillery_rings
            && let Some((_, arty)) = st.cached_arty.as_ref()
        {
            arty.rings
                .iter()
                .map(|r| ArtilleryRingOverlay {
                    points: r.rim_points.clone(),
                    color: if r.label.starts_with("be") {
                        ARTY_BE_COLOR
                    } else {
                        ARTY_NF_COLOR
                    },
                })
                .collect()
        } else {
            Vec::new()
        };

        overlays.sightline_overlays = if st.show_sightlines
            && let Some(sight) = st.cached_sight.as_ref()
        {
            sight
                .longest_sightlines
                .iter()
                .map(|s| SightlineOverlay {
                    start: s.from,
                    end: s.to,
                    color: if s.from_label.contains("base") && s.to_label.contains("base") {
                        SIGHT_BASE_WARN_COLOR
                    } else {
                        SIGHT_CLEAR_COLOR
                    },
                })
                .collect()
        } else {
            Vec::new()
        };

        if st.minimap_open {
            let cfg = sess.resolved_release_config();
            let fhash = framing_hash(&cfg.briefing);
            if st
                .cached_minimap
                .as_ref()
                .is_none_or(|c| c.rev != rev || c.cfg_hash != fhash)
            {
                st.cached_minimap = Some(build_minimap_cache(map, rev, &cfg));
            }
        }
    }
}
