//! Action dispatch and live 3D overlay synchronization (Live VIS X-Ray, puncture highlights,
//! and manual polygon/curtain wireframes) for the Map Optimization panel on [`StudioHost`].

use omni_session::{
    Command, LightmapQualityPreset, OptimizeMapCmd, OptimizeMapOp, Session, SurfaceOpKind,
    compute_live_vis_xray, detect_poking_vis_cores,
};
use omni_view::{HeatmapCellOverlay, OverlayState, SightlineOverlay};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::studio_opt_state::{OptDrawMode, OptTab, UiActionOpt};
use crate::gui::tools_opt::build_opt_draw_preview_overlay;
use crate::gui::workspace_host::StudioHost;

const XRAY_LEAK_COLOR: [f32; 4] = [1.0, 0.32, 0.12, 0.92];

impl StudioHost {
    /// Dispatches `UiAction::ActionOpt(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_opt(&mut self, action: &UiAction) -> bool {
        let UiAction::ActionOpt(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiActionOpt::ToggleOptSheet => {
                if self.ui_state.studio_42b.opt.open {
                    self.ui_state.studio_42b.opt.close_overlay();
                    self.bump_overlay();
                } else {
                    self.open_opt_sheet(None);
                }
            }
            UiActionOpt::OpenOptSheetTab(tab) => self.open_opt_sheet(Some(tab)),
            UiActionOpt::CloseOptSheet => {
                self.ui_state.studio_42b.opt.close_overlay();
                self.bump_overlay();
            }
            UiActionOpt::RunFullRecommended => self.exec_opt_full_recommended(),
            UiActionOpt::ApplyVisPass => {
                let cfg = self.ui_state.studio_42b.opt.effective_vis_cfg();
                self.exec_opt_cmd(
                    OptimizeMapOp::ApplyVisPass { config: cfg },
                    "VIS-Pass angewendet",
                    "Applied VIS pass",
                );
            }
            UiActionOpt::ClearVisHelpers { include_manual } => self.exec_opt_cmd(
                OptimizeMapOp::ClearVisHelpers { include_manual },
                "VIS-Helper entfernt",
                "Cleared VIS helpers",
            ),
            UiActionOpt::StartDrawMode(mode) => self.exec_start_opt_draw(mode),
            UiActionOpt::CommitHillPolygon => {
                let arc = self.backend().session();
                let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                self.commit_opt_hill_polygon_in_session(&mut sess);
            }
            UiActionOpt::CancelDrawMode => self.cancel_opt_draw(),
            UiActionOpt::SnapSelectedHillCores { unify_and_cap } => {
                let targets = {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.selection()
                };
                if targets.is_empty() {
                    self.finish_opt_err(
                        "Auswahl fehlt: Hügel-Kern wählen",
                        "Select a hill core first",
                    );
                } else {
                    let cover_hu = self.ui_state.studio_42b.opt.vis_cfg.cover_hu;
                    self.exec_opt_cmd(
                        OptimizeMapOp::SnapHillCoresBelowTerrain {
                            targets,
                            cover_hu,
                            unify_and_cap_hint: unify_and_cap,
                        },
                        "Hügel-Kerne unter Terrain gesnappt",
                        "Snapped hill cores below terrain",
                    );
                }
            }
            UiActionOpt::SnapAllHillCores { unify_and_cap } => {
                let cover_hu = self.ui_state.studio_42b.opt.vis_cfg.cover_hu;
                self.exec_opt_cmd(
                    OptimizeMapOp::SnapHillCoresBelowTerrain {
                        targets: Vec::new(),
                        cover_hu,
                        unify_and_cap_hint: unify_and_cap,
                    },
                    "Alle Hügel-Kerne angeglichen + Sky-Hint gesetzt",
                    "Unified all hill cores + capped sky hint",
                );
            }
            UiActionOpt::ToggleVisXray => {
                self.ui_state.studio_42b.opt.show_vis_xray =
                    !self.ui_state.studio_42b.opt.show_vis_xray;
                self.ui_state.studio_42b.opt.cached_xray_key = None;
                self.bump_overlay();
            }
            UiActionOpt::ToggleShowToolBrushes => {
                self.ui_state.show_tool_brushes = !self.ui_state.show_tool_brushes;
                self.bump_scene();
            }
            UiActionOpt::EmbedOccluderSelected => {
                let targets = {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.selection()
                };
                self.exec_opt_cmd(
                    OptimizeMapOp::EmbedOccluder {
                        targets,
                        auto_major_walls: false,
                        max_auto: 1,
                    },
                    "func_occluder eingebettet",
                    "Embedded func_occluder",
                );
            }
            UiActionOpt::AutoEmbedWallOccluders => {
                let max_auto = self.ui_state.studio_42b.opt.max_auto_occluders;
                self.exec_opt_cmd(
                    OptimizeMapOp::EmbedOccluder {
                        targets: Vec::new(),
                        auto_major_walls: true,
                        max_auto,
                    },
                    "Auto-Occluder in Hauptwänden platziert",
                    "Placed auto wall occluders",
                );
            }
            UiActionOpt::FixOccluderEdges => self.exec_opt_cmd(
                OptimizeMapOp::FixOccluderEdges,
                "Occluder-Kanten auf TOOLSNODRAW gesetzt",
                "Fixed occluder edge faces to TOOLSNODRAW",
            ),
            UiActionOpt::ConvertToAreaportalWindow => {
                let targets = {
                    let arc = self.backend().session();
                    let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.selection()
                };
                let st = &self.ui_state.studio_42b.opt;
                self.exec_opt_cmd(
                    OptimizeMapOp::ConvertToAreaportalWindow {
                        targets,
                        fade_start_hu: st.areaportal_fade_start,
                        fade_end_hu: st.areaportal_fade_end,
                    },
                    "func_areaportalwindow + Fade-Brush erstellt",
                    "Converted selection to func_areaportalwindow",
                );
            }
            UiActionOpt::TightenPropFadesRaycast => self.exec_opt_cmd(
                OptimizeMapOp::TightenPropFadesRaycast {
                    max_fog_cull_hu: None,
                },
                "Prop-Fades per Raycast gestrafft",
                "Tightened prop fades via raycast",
            ),
            UiActionOpt::StripUnseenFacesNodraw => self.exec_opt_cmd(
                OptimizeMapOp::StripUnseenFacesNodraw,
                "Verdeckte Flächen auf TOOLSNODRAW gesetzt",
                "Stripped unseen faces to TOOLSNODRAW",
            ),
            UiActionOpt::ConsolidateRareMaterials => {
                let max_uses = self.ui_state.studio_42b.opt.rare_mat_max_uses;
                self.exec_opt_cmd(
                    OptimizeMapOp::ConsolidateRareMaterials { max_uses },
                    "Seltene Materialien gebündelt",
                    "Consolidated rare materials",
                );
            }
            UiActionOpt::TrimBuriedWater => {
                let shore_margin_hu = self.ui_state.studio_42b.opt.shore_margin_hu;
                self.exec_opt_cmd(
                    OptimizeMapOp::TrimBuriedWater { shore_margin_hu },
                    "Vergrabenes Wasser getrimmt + water_lod_control",
                    "Trimmed buried water + added water_lod_control",
                );
            }
            UiActionOpt::AdaptiveDisplacementLod => {
                let st = &self.ui_state.studio_42b.opt;
                self.exec_opt_cmd(
                    OptimizeMapOp::AdaptiveDisplacementLod {
                        flatness_tol_hu: st.disp_flatness_tol_hu,
                        strip_outer_hull_coll: st.strip_outer_hull_coll,
                    },
                    "Adaptives Displacement-LOD angewendet",
                    "Applied adaptive displacement LOD",
                );
            }
            UiActionOpt::PropPhysicsDiet => self.exec_opt_cmd(
                OptimizeMapOp::PropPhysicsDiet,
                "Prop-Physik-Diät (solid=0) angewendet",
                "Applied prop physics diet (solid=0)",
            ),
            UiActionOpt::ApplyLightmapPreset(preset) => self.exec_opt_lightmap_preset(preset),
            UiActionOpt::SelectIdsAndFocus(ids) => {
                if !ids.is_empty() {
                    let arc = self.backend().session();
                    let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.set_selection(ids);
                    drop(sess);
                    self.execute_ui_action(UiAction::FrameSelection);
                }
            }
            UiActionOpt::RefreshAudit => {
                self.ui_state.studio_42b.opt.invalidate_caches();
                self.bump_overlay();
            }
        }
        true
    }

    fn open_opt_sheet(&mut self, tab: Option<OptTab>) {
        if let Some(t) = tab {
            self.ui_state.studio_42b.opt.tab = t;
        }
        self.ui_state.studio_42b.opt.open = true;
        self.ui_state.studio_42b.world_63b.open = false;
        self.ui_state.terrain_sculpt.landscape.open = false;
        self.ui_state.terrain_sculpt.dressing.open = false;
        self.ui_state.studio_42b.empires_61b.open = false;
        self.ui_state.studio_42b.tactics_62.open = false;
        self.ui_state.studio_42b.release_63a.open = false;
        self.ui_state.studio_42b.assets_71a.open = false;
        self.ui_state.studio_42b.rescue_73.open = false;
        self.ui_state.show_tie_entity_popover = false;
        self.ui_state.show_brush_ops_popover = false;
        self.ui_state.show_arch_shapes_popover = false;
        self.ui_state.face_edit.open = false;
        self.ui_state.inspector_42a.map_properties_open = false;
        self.ui_state.inspector_42a.entity_report_open = false;
        self.ui_state.studio_42b.io_editor_open = false;
        self.ui_state.studio_43a.paste_special_open = false;
        self.ui_state.show_search = false;
        self.ui_state.search_focus_pending = false;
        self.ui_state.show_project_popover = false;
        self.ui_state.studio_42b.opt.invalidate_caches();
        self.bump_overlay();
    }

    fn exec_start_opt_draw(&mut self, mode: OptDrawMode) {
        let same = self.ui_state.studio_42b.opt.draw_mode == Some(mode);
        self.ui_state.studio_42b.opt.clear_draw_draft();
        self.ui_state.studio_42b.opt.draw_mode = (!same).then_some(mode);
        if !same {
            self.ui_state.show_tool_brushes = true;
            self.bump_scene();
        } else {
            self.bump_overlay();
        }
    }

    fn exec_opt_full_recommended(&mut self) {
        let st = &self.ui_state.studio_42b.opt;
        let op = OptimizeMapOp::FullRecommended {
            vis: st.effective_vis_cfg(),
            shore_margin_hu: st.shore_margin_hu,
            disp_flatness_tol_hu: st.disp_flatness_tol_hu,
            strip_outer_hull_coll: st.strip_outer_hull_coll,
            lightmap_preset: st.lightmap_preset,
        };
        self.exec_opt_cmd(
            op,
            "Gesamt-Optimierung abgeschlossen (1 Undo)",
            "Full recommended optimization complete (1 undo)",
        );
    }

    fn exec_opt_lightmap_preset(&mut self, preset: LightmapQualityPreset) {
        let cmd = Command::SurfaceOp {
            op: SurfaceOpKind::OptimizeLightmapsPreset { preset },
        };
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[cmd]).map(|o| o.modified_ids.len())
        };
        match res {
            Ok(m) => self.finish_opt_ok(
                format!("Lightmaps optimiert ({preset:?}, {m} aktualisiert)"),
                format!("Optimized lightmaps ({preset:?}, {m} updated)"),
            ),
            Err(err) => self.finish_opt_err(&err.to_string(), &err.to_string()),
        }
    }

    fn exec_opt_cmd(&mut self, op: OptimizeMapOp, de_prefix: &str, en_prefix: &str) {
        let cmd = Command::OptimizeMap(Box::new(OptimizeMapCmd { op }));
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[cmd]).map(|o| {
                (
                    o.created_ids.len(),
                    o.modified_ids.len(),
                    o.deleted_ids.len(),
                )
            })
        };
        match res {
            Ok((c, m, d)) => self.finish_opt_ok(
                format!("{de_prefix} (+{c}, ~{m}, -{d})"),
                format!("{en_prefix} (+{c}, ~{m}, -{d})"),
            ),
            Err(err) => {
                let s = err.to_string();
                self.finish_opt_err(&s, &s);
            }
        }
    }

    fn finish_opt_ok(&mut self, de_msg: String, en_msg: String) {
        let msg = if self.ui_state.lang == Lang::De {
            de_msg
        } else {
            en_msg
        };
        self.ui_state.studio_42b.opt.invalidate_caches();
        self.ui_state.studio_42b.opt.status_note = Some((false, msg.clone()));
        self.ui_state.compile_log.push(msg);
        self.bump_scene();
    }

    fn finish_opt_err(&mut self, de_msg: &str, en_msg: &str) {
        let msg = if self.ui_state.lang == Lang::De {
            de_msg.to_owned()
        } else {
            en_msg.to_owned()
        };
        self.ui_state.studio_42b.opt.status_note = Some((true, msg.clone()));
        self.ui_state.compile_log.push(format!("Optimize: {msg}"));
        self.bump_overlay();
    }

    /// Populates live VIS X-Ray cells/leak rays, crimson puncture alerts, and manual draw wireframes.
    pub(crate) fn sync_opt_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let map = sess.map();
        let rev = sess.revision();
        let cam_pos = self
            .cameras
            .get(self.active_view_kind())
            .position
            .to_array();
        let st = &mut self.ui_state.studio_42b.opt;

        if st.draw_mode.is_some()
            && let Some(zp) = build_opt_draw_preview_overlay(st, map)
        {
            overlays.zone_preview = Some(zp);
        }

        if st.show_vis_xray {
            let q_cam = [
                (cam_pos[0] / 64.0).round() as i64,
                (cam_pos[1] / 64.0).round() as i64,
                (cam_pos[2] / 64.0).round() as i64,
            ];
            let pz_opt = st.use_custom_plane_z.then_some(st.custom_plane_z);
            let pz_bits = pz_opt.map_or(i64::MIN, |z| (z * 16.0).round() as i64);
            let key = (rev, q_cam, pz_bits);
            if st.cached_xray_key != Some(key) {
                st.cached_xray = Some(compute_live_vis_xray(map, cam_pos, pz_opt));
                st.cached_xray_key = Some(key);
            }
            if let Some(xr) = &st.cached_xray {
                for &(pos, half, class) in &xr.cells {
                    overlays.heatmap_cells.push(HeatmapCellOverlay {
                        pos,
                        half_extent_hu: half,
                        class,
                    });
                }
                for &(start, end) in &xr.leak_rays {
                    overlays.sightline_overlays.push(SightlineOverlay {
                        start,
                        end,
                        color: XRAY_LEAK_COLOR,
                    });
                }
            }
        }

        if st.open || st.show_vis_xray {
            if st.cached_poking_rev != Some(rev) {
                st.cached_poking_pos = detect_poking_vis_cores(map, 8.0)
                    .into_iter()
                    .map(|(_, pos)| pos)
                    .collect();
                st.cached_poking_rev = Some(rev);
            }
            for &poke_pos in &st.cached_poking_pos {
                overlays.heatmap_cells.push(HeatmapCellOverlay {
                    pos: [poke_pos[0], poke_pos[1], poke_pos[2] + 16.0],
                    half_extent_hu: 96.0,
                    class: 2,
                });
            }
        }
    }
}
