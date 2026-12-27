//! Paket 6.1b action handlers and zero-I/O revision-cached overlay sync on [`StudioHost`].

use glam::DVec2;
use omni_session::{
    Command, CommanderSwitchSpec, EmpiresCamoSkin, Entity, Map, PositionSpec, Session,
    camo_skin_for_biome, compute_commander_build_heatmap, compute_vehicle_slope_heatmap,
    evaluate_clearance_at, find_empires_template, find_unrestricted_buildable_roofs,
    global_asset_catalog, plan_commander_switch_links, sample_displacement_height_and_normal_at,
};
use omni_view::{EmpTacticalOverlay, HeatmapCellOverlay, OverlayState};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::studio_61b_state::{Empires61bTab, HeatmapMode, UiAction61b};
use crate::gui::workspace_host::StudioHost;

const CAMERA_TARGET_DIST_HU: f64 = 640.0;
const VF_EXIT_LANE_LENGTH_HU: f64 = 512.0;
const ROOF_RESTRICT_HEIGHT_HU: f64 = 192.0;
const BIG_PROP_HU: f32 = 200.0;

impl StudioHost {
    /// Dispatches `UiAction::Action61b(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_61b(&mut self, action: &UiAction) -> bool {
        let UiAction::Action61b(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction61b::ToggleEmpiresSheet => self.exec_toggle_empires_sheet(),
            UiAction61b::OverlayChanged => self.bump_overlay(),
            UiAction61b::PlaceTemplate(classname) => self.exec_place_template(classname),
            UiAction61b::PlaceCommanderSwitch => self.exec_place_commander_switch(),
            UiAction61b::OpenCommanderSwitch => {
                self.ui_state.studio_42b.empires_61b.tab = Empires61bTab::CommanderSwitch;
                if !self.ui_state.studio_42b.empires_61b.open {
                    self.exec_toggle_empires_sheet();
                }
            }
            UiAction61b::RestrictBuildableRoofs => self.exec_restrict_buildable_roofs(),
            UiAction61b::SyncBiomeCamoSkin(skin) => self.exec_sync_biome_camo_skin(skin),
            UiAction61b::SyncSkinFromBiome => self.exec_sync_skin_from_biome(),
        }
        true
    }

    fn exec_toggle_empires_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.empires_61b.open;
        self.ui_state.studio_42b.empires_61b.open = next;
        if next {
            self.ui_state.terrain_sculpt.landscape.open = false;
            self.ui_state.terrain_sculpt.dressing.open = false;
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

    fn camera_target_and_forward_xy(&self) -> ([f64; 3], [f64; 2]) {
        let cam = self.cameras.get(self.active_view_kind());
        let (forward, _, _) = cam.basis();
        let target = if cam.kind.is_ortho() {
            cam.position
        } else {
            cam.position + forward * CAMERA_TARGET_DIST_HU
        };
        let fxy = DVec2::new(forward.x, forward.y);
        let fwd_xy = if fxy.is_finite() && fxy.length_squared() > 1e-8 {
            fxy.normalize().to_array()
        } else {
            [1.0, 0.0]
        };
        (target.to_array(), fwd_xy)
    }

    fn exec_place_template(&mut self, classname: String) {
        let (target, _) = self.camera_target_and_forward_xy();
        let with_mine_restrict = self.ui_state.studio_42b.empires_61b.vf_with_mine_restrict;
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let z = ground_z_at(sess.map(), target[0], target[1], target[2]).unwrap_or(target[2]);
            let cmd = Command::PlaceEmpiresTemplate {
                classname: classname.clone(),
                origin: PositionSpec::Absolute([target[0], target[1], z]),
                yaw_deg: 0.0,
                with_mine_restrict,
            };
            sess.apply(&[cmd]).map(|out| {
                if !out.created_ids.is_empty() {
                    sess.set_selection(out.created_ids.clone());
                }
                (out.created_ids.len(), [target[0], target[1], z])
            })
        };
        match res {
            Ok((count, [x, y, z])) => {
                self.log_61b(
                    format!("Vorlage platziert: `{classname}` ({count} Entities bei {x:.0}, {y:.0}, {z:.0} HU)"),
                    format!("Placed template: `{classname}` ({count} entities at {x:.0}, {y:.0}, {z:.0} HU)"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_61b("PlaceTemplate", err),
        }
    }

    /// Places a commander switch in view; the selected gate, light or relay is what it moves.
    fn exec_place_commander_switch(&mut self) {
        let (target, _) = self.camera_target_and_forward_xy();
        let st = &self.ui_state.studio_42b.empires_61b;
        let (owner, label) = (st.switch_owner, st.switch_label.trim().to_owned());
        let mut building = st.switch_building;
        let cooldown = f64::from(st.switch_cooldown_s);
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let z = ground_z_at(sess.map(), target[0], target[1], target[2]).unwrap_or(target[2]);
            let name = free_switch_name(sess.map(), &label);
            let links = plan_commander_switch_links(sess.map(), &sess.selection(), &name);
            let linked = links.actions.len();
            let mut yaw = None;
            if let Some(id) = &links.prop {
                building = "camera";
                let mut all = sess.map().entities.iter();
                if let Some(turned) = all.find(|e| e.id == *id).and_then(big_prop_yaw) {
                    (building, yaw) = ("wall", Some(turned));
                }
            }
            let mut cmds = links.naming;
            cmds.push(Command::SetupCommanderSwitch(Box::new(
                CommanderSwitchSpec {
                    name: name.clone(),
                    origin: links.prop.is_none().then_some([target[0], target[1], z]),
                    team: match links.flag {
                        Some(_) => String::new(),
                        None => owner.to_owned(),
                    },
                    flag: links.flag,
                    yaw,
                    building: Some(building.to_owned()),
                    model: None,
                    prop: links.prop,
                    label: (!label.is_empty()).then_some(label),
                    label_yaw: None,
                    size: None,
                    cooldown: Some(cooldown),
                    message: None,
                    destructible: None,
                    actions: links.actions,
                },
            )));
            sess.apply(&cmds).map(|_| {
                let switch = sess.map().entities.iter();
                let mut switch = switch.filter(|e| e.name.as_deref() == Some(name.as_str()));
                let id = switch.next().map(|e| e.id.clone());
                sess.set_selection(id);
                (name, linked)
            })
        };
        match res {
            Ok((name, linked)) => {
                self.log_61b(
                    format!("Commander-Schalter `{name}` gesetzt, verbunden mit {linked} Teilen"),
                    format!("Placed commander switch `{name}`, connected to {linked} parts"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_61b("PlaceCommanderSwitch", err),
        }
    }

    fn exec_restrict_buildable_roofs(&mut self) {
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let cmd = Command::RestrictBuildableRoofs {
                block_ids: Vec::new(),
                height_hu: ROOF_RESTRICT_HEIGHT_HU,
            };
            sess.apply(&[cmd]).map(|out| out.created_ids.len())
        };
        match res {
            Ok(n) => {
                self.ui_state.studio_42b.empires_61b.invalidate_phy_caches();
                self.ui_state.studio_42b.tactics_62.invalidate_phy_caches();
                self.log_61b(
                    format!("Dach-Exploit Schutz: {n} emp_comm_restrict Volumen erstellt"),
                    format!("Roof exploit guard: created {n} emp_comm_restrict volume(s)"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_61b("RestrictRoofs", err),
        }
    }

    fn exec_sync_biome_camo_skin(&mut self, skin: u8) {
        if let Some(parsed) = EmpiresCamoSkin::from_u8(skin) {
            self.ui_state.studio_42b.empires_61b.selected_skin = parsed;
        }
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::SyncBiomeCamoSkin { skin }])
                .map(|o| (o.created_ids.len(), o.modified_ids.len()))
        };
        match res {
            Ok((c, m)) => {
                self.log_61b(
                    format!("emp_info_params Skin={skin} gesetzt ({c} neu, {m} aktualisiert)"),
                    format!("Set emp_info_params Skin={skin} ({c} created, {m} updated)"),
                );
                self.bump_scene();
            }
            Err(err) => self.fail_61b("SyncCamoSkin", err),
        }
    }

    fn exec_sync_skin_from_biome(&mut self) {
        let biome = self.ui_state.terrain_sculpt.dressing.biome;
        let skin = camo_skin_for_biome(biome);
        self.ui_state.studio_42b.empires_61b.selected_skin = skin;
        self.exec_sync_biome_camo_skin(skin.as_u8());
    }

    fn log_61b(&mut self, de_msg: String, en_msg: String) {
        self.ui_state
            .compile_log
            .push(if self.ui_state.lang == Lang::De {
                de_msg
            } else {
                en_msg
            });
    }

    fn fail_61b(&mut self, tag: &str, err: impl std::fmt::Display) {
        self.ui_state.compile_log.push(format!("{tag}: {err}"));
        self.open_log_shelf();
    }

    /// Populates zero-I/O revision-cached heatmap cells, `emp_*` tactical overlays, roof-exploit
    /// counts, and live clearance gauge readings on [`OverlayState`].
    pub(crate) fn sync_61b_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let rev = sess.revision();
        let (target_xyz, fwd_xy) = self.camera_target_and_forward_xy();
        let map = sess.map();
        let mut missing_phy = Vec::new();
        let mut cached_ctx = None;

        {
            let st = &mut self.ui_state.studio_42b.empires_61b;
            let q_target = [
                (target_xyz[0] / 16.0).round() as i64,
                (target_xyz[1] / 16.0).round() as i64,
                (target_xyz[2] / 16.0).round() as i64,
            ];
            let q_fwd = [
                (fwd_xy[0] * 100.0).round() as i32,
                (fwd_xy[1] * 100.0).round() as i32,
            ];
            let heatmap_key = (rev, st.heatmap_mode, st.faction, st.building);
            let clearance_key = (rev, q_target, q_fwd, st.clearance_profile);
            let build_grid_open = st.open && st.tab == Empires61bTab::BuildGrid;

            let need_heatmap = st.heatmap_mode != HeatmapMode::Off
                && (st.cached_heatmap_key != Some(heatmap_key)
                    || (st.heatmap_mode == HeatmapMode::CommanderBuild
                        && st.cached_rev != Some(rev)));
            let need_heatmap_ctx = need_heatmap && st.heatmap_mode == HeatmapMode::CommanderBuild;
            let need_roofs = build_grid_open && st.cached_roof_rev != Some(rev);
            let need_clearance = build_grid_open && st.cached_clearance_key != Some(clearance_key);

            if need_heatmap_ctx || need_roofs || need_clearance {
                let (ctx, missing) = global_asset_catalog().build_cached_check_context_for_map(map);
                missing_phy = missing;
                cached_ctx = Some(ctx);
                st.cached_rev = Some(rev);
            }

            if st.heatmap_mode == HeatmapMode::Off {
                overlays.heatmap_cells.clear();
            } else {
                if need_heatmap {
                    let samples = match st.heatmap_mode {
                        HeatmapMode::CommanderBuild => {
                            let ctx = cached_ctx
                                .as_ref()
                                .expect("check context prepared for CommanderBuild heatmap");
                            compute_commander_build_heatmap(map, ctx, st.faction, st.building)
                        }
                        HeatmapMode::VehicleSlope => compute_vehicle_slope_heatmap(map),
                        HeatmapMode::Off => Vec::new(),
                    };
                    st.cached_heatmap_cells = samples
                        .into_iter()
                        .map(|s| HeatmapCellOverlay {
                            pos: s.pos,
                            half_extent_hu: s.half_extent_hu,
                            class: s.class,
                        })
                        .collect();
                    st.cached_heatmap_key = Some(heatmap_key);
                }
                overlays.heatmap_cells = st.cached_heatmap_cells.clone();
            }

            if st.show_tactical_overlays {
                if st.cached_tactical_rev != Some(rev) {
                    st.cached_tactical_overlays = collect_emp_tactical_overlays(map);
                    st.cached_tactical_rev = Some(rev);
                }
                overlays.emp_tactical_overlays = st.cached_tactical_overlays.clone();
            } else {
                overlays.emp_tactical_overlays.clear();
            }

            if need_roofs {
                let ctx = cached_ctx
                    .as_ref()
                    .expect("check context prepared for roof check");
                st.cached_roof_count = find_unrestricted_buildable_roofs(map, ctx).len();
                st.cached_roof_rev = Some(rev);
            }
            if need_clearance {
                let ctx = cached_ctx
                    .as_ref()
                    .expect("check context prepared for clearance probe");
                let grounded_z = ground_z_at(map, target_xyz[0], target_xyz[1], target_xyz[2])
                    .unwrap_or(target_xyz[2]);
                st.cached_clearance = Some(evaluate_clearance_at(
                    map,
                    ctx,
                    st.clearance_profile,
                    [target_xyz[0], target_xyz[1], grounded_z],
                    fwd_xy,
                ));
                st.cached_clearance_key = Some(clearance_key);
            }
        }

        if !missing_phy.is_empty() && global_asset_catalog().has_live_models() {
            for model in missing_phy {
                let _ = self.asset_streamer.request_model_phy(&model);
            }
            self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
        }
    }
}

/// Direction of a clickable wall (256 HU along its own Y axis) inside a prop too big for the small
/// camera, or `None` for smaller props.
fn big_prop_yaw(prop: &Entity) -> Option<f64> {
    let model = prop.properties.get("model")?;
    let size = global_asset_catalog().inspect_model(model)?;
    let [x, y] = [0, 1].map(|i| size.hull_max[i] - size.hull_min[i]);
    let angles = prop.properties.get("angles").map_or("", String::as_str);
    let yaw = angles
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok());
    let turn = if x > y { 90.0 } else { 0.0 };
    (x.max(y) >= BIG_PROP_HU).then(|| (yaw.unwrap_or(0.0) + turn) % 360.0)
}

/// Name made from the label (`DOOR BUTTON` becomes `door_button`), or `commander_switch_1`,
/// followed by a number when some part of the map already uses it.
fn free_switch_name(map: &Map, label: &str) -> String {
    let words = label.to_ascii_lowercase();
    let words = words.split(|c: char| !c.is_ascii_alphanumeric());
    let own = words
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let taken = |name: &str| {
        let hit = |other: Option<&str>| other.is_some_and(|o| o.starts_with(name));
        map.entities.iter().any(|e| {
            hit(e.name.as_deref()) || hit(e.properties.get("targetname").map(String::as_str))
        })
    };
    if !own.is_empty() && !taken(&own) {
        return own;
    }
    let stem = if own.is_empty() {
        "commander_switch"
    } else {
        &own
    };
    (1..)
        .map(|n| format!("{stem}_{n}"))
        .find(|name| !taken(name))
        .unwrap_or_default()
}

fn collect_emp_tactical_overlays(map: &Map) -> Vec<EmpTacticalOverlay> {
    let mut out = Vec::new();
    for ent in &map.entities {
        if !ent
            .classname
            .get(..4)
            .is_some_and(|p| p.eq_ignore_ascii_case("emp_"))
        {
            continue;
        }
        let Some(tmpl) = find_empires_template(&ent.classname) else {
            continue;
        };
        if tmpl.overlay_radius_hu.is_none() && !tmpl.has_vf_exit_lane {
            continue;
        }
        let Some(origin) = ent.origin() else {
            continue;
        };
        if !origin.is_finite() {
            continue;
        }
        let (forward_xy, exit_lane_length_hu) = if tmpl.has_vf_exit_lane {
            let yaw_deg = ent
                .properties
                .get("angles")
                .or_else(|| {
                    ent.properties
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("angles"))
                        .map(|(_, v)| v)
                })
                .and_then(|raw| raw.split_whitespace().nth(1))
                .and_then(|tok| tok.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let fwd = DVec2::from_angle(yaw_deg.to_radians());
            (Some([fwd.x, fwd.y]), VF_EXIT_LANE_LENGTH_HU)
        } else {
            (None, 0.0)
        };
        out.push(EmpTacticalOverlay {
            center: origin.to_array(),
            radius_hu: tmpl.overlay_radius_hu.unwrap_or(0.0),
            color: tmpl.overlay_color,
            forward_xy,
            exit_lane_length_hu,
        });
    }
    out
}

fn ground_z_at(map: &Map, x: f64, y: f64, ref_z: f64) -> Option<f64> {
    if let Some((z, _)) = sample_displacement_height_and_normal_at(&map.blocks, x, y, None) {
        return Some(z);
    }
    let mut best_below: Option<f64> = None;
    let mut best_any: Option<f64> = None;
    for blk in &map.blocks {
        let non_ground = blk.faces.is_empty()
            || blk.faces.iter().all(|f| {
                let m = omni_view::canonical_material_key(&f.material);
                m.contains("toolsskybox")
                    || m.contains("toolstrigger")
                    || m.contains("toolshint")
                    || m.contains("toolsskip")
                    || m.contains("toolsareaportal")
                    || m.contains("toolsoccluder")
                    || m.contains("toolsclip")
                    || m.contains("toolsplayerclip")
                    || omni_session::is_water_material(&m)
            });
        if non_ground {
            continue;
        }
        if let Ok(aabb) = blk.bounds()
            && x >= aabb.min.x
            && x <= aabb.max.x
            && y >= aabb.min.y
            && y <= aabb.max.y
        {
            if aabb.max.z <= ref_z + 128.0 {
                best_below = Some(best_below.map_or(aabb.max.z, |cur| cur.max(aabb.max.z)));
            }
            best_any = Some(best_any.map_or(aabb.max.z, |cur| cur.min(aabb.max.z)));
        }
    }
    best_below.or(best_any)
}
