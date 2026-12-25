//! Paket 5.1a action handlers, live `T` sculpting viewport hooks, and `OverlayState` sync
//! on [`StudioHost`].

use omni_session::{Command, FaceSelector, PositionSpec, SculptBrushKind, Session};
use omni_view::{OverlayState, ViewKind};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::{PaneKind, ToolKind};
use crate::gui::studio_51a_state::UiAction51a;
use crate::gui::workspace_host::StudioHost;

const DEFAULT_CAVE_SIZE_HU: [f64; 3] = [512.0, 512.0, 320.0];
const DEFAULT_CAVE_WALL_THICKNESS_HU: f64 = 32.0;
const DEFAULT_SEAL_MARGIN_HU: f64 = 16.0;

impl StudioHost {
    /// Dispatches `UiAction::Action51a(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_51a(&mut self, action: &UiAction) -> bool {
        let UiAction::Action51a(sub) = action else {
            return false;
        };
        match *sub {
            UiAction51a::CreateDisplacement { power } => self.exec_create_displacement(power),
            UiAction51a::SubdivideDisplacement {
                upgrade_power_2_to_3,
            } => self.exec_subdivide_displacements(upgrade_power_2_to_3),
            UiAction51a::StitchDisplacements => self.exec_stitch_displacements(),
            UiAction51a::CreateCaveShell => self.exec_create_cave_shell(),
            UiAction51a::SealDisplacementBacksides => self.exec_seal_displacement_backsides(),
            UiAction51a::ApplyBlendMaterial => self.exec_apply_blend_material(),
        }
        true
    }

    /// Updates `ui_state.terrain_sculpt.hover_hit` when `ToolKind::Terrain` is active.
    /// Does NOT bump `scene_version` so static `SceneMesh` never rebuilds on hover.
    pub(crate) fn try_terrain_hover(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Terrain {
            return false;
        }
        if self.terrain_tool.is_dragging() {
            return true;
        }
        let cam = *self.cameras.get(view);
        let hidden = self.effective_hidden_ids(sess);
        let next_hit = self
            .terrain_tool
            .raycast_surface(
                sess,
                &hidden,
                &cam,
                norm,
                aspect,
                self.ui_state.studio_43a.z_cutaway_max,
                Some(0.0),
            )
            .map(|(p, n)| (p.to_array(), n.to_array()));
        if self.ui_state.terrain_sculpt.hover_hit != next_hit {
            self.ui_state.terrain_sculpt.hover_hit = next_hit;
            self.bump_overlay();
        }
        true
    }

    /// Starts a `GestureGate`-protected zero-mutation live sculpting drag in `ToolKind::Terrain`.
    pub(crate) fn try_terrain_drag_start(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        alt: bool,
    ) -> bool {
        if self.ui_state.tool != ToolKind::Terrain {
            return false;
        }
        let cam = *self.cameras.get(view);
        let hidden = self.effective_hidden_ids(sess);
        if !self.terrain_tool.begin_drag(
            sess,
            &hidden,
            &mut self.ui_state.terrain_sculpt,
            &cam,
            norm,
            aspect,
            self.ui_state.studio_43a.z_cutaway_max,
            shift,
            alt,
        ) {
            return false;
        }
        self.backend().gesture_gate().begin_gesture();
        self.bump_overlay();
        true
    }

    /// Advances the active sculpting drag into `overrides` without bumping `scene_version`.
    pub(crate) fn try_terrain_drag_move(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.try_plant_drag_move(sess, view, norm, aspect) {
            return true;
        }
        if !self.terrain_tool.is_dragging() {
            return false;
        }
        let cam = *self.cameras.get(view);
        let hidden = self.effective_hidden_ids(sess);
        let moved = self.terrain_tool.move_drag(
            sess,
            &hidden,
            &mut self.ui_state.terrain_sculpt,
            &cam,
            norm,
            aspect,
            self.ui_state.studio_43a.z_cutaway_max,
        );
        if moved {
            self.bump_overlay();
        }
        moved
    }

    /// Releases `GestureGate` and commits the stroke (plus cave backside Nodraw seals when
    /// `auto_seal_caves` is enabled) as ONE atomic undoable transaction.
    pub(crate) fn try_terrain_drag_end(&mut self, sess: &mut Session) -> bool {
        let Some((stroke, auto_stitch, reground_entities, touched_block_ids)) = self
            .terrain_tool
            .finish_drag(&mut self.ui_state.terrain_sculpt)
        else {
            return false;
        };
        self.backend().gesture_gate().end_gesture();
        if !stroke.samples.is_empty() {
            let seal_cave = stroke.brush == SculptBrushKind::CaveCarve
                && self.ui_state.terrain_sculpt.auto_seal_caves
                && !touched_block_ids.is_empty();
            let mut cmds = vec![Command::SculptDisplacement {
                stroke,
                auto_stitch,
                reground_entities,
            }];
            if seal_cave {
                cmds.push(Command::SealDisplacementBacksides {
                    targets: touched_block_ids,
                    thickness_hu: DEFAULT_CAVE_WALL_THICKNESS_HU,
                    margin_hu: DEFAULT_SEAL_MARGIN_HU,
                });
            }
            if let Err(err) = sess.apply(&cmds) {
                self.ui_state.compile_log.push(format!("Sculpt: {err}"));
            }
        }
        self.bump_scene();
        true
    }

    /// Cancels an active sculpting drag, releasing `GestureGate` with zero `Session` mutation.
    pub(crate) fn cancel_terrain_drag(&mut self) -> bool {
        if self.cancel_plant_drag() {
            return true;
        }
        if self
            .terrain_tool
            .cancel_drag(&mut self.ui_state.terrain_sculpt)
        {
            self.backend().gesture_gate().end_gesture();
            self.bump_overlay();
            true
        } else {
            false
        }
    }

    /// Populates live `disp_overrides` and `sculpt_brush_preview` without touching static meshes.
    pub(crate) fn sync_51a_overlays(&self, _sess: &Session, overlays: &mut OverlayState) {
        overlays.disp_overrides = self.terrain_tool.overrides().clone();
        overlays.sculpt_brush_preview = if self.ui_state.tool == ToolKind::Terrain {
            self.terrain_tool
                .brush_preview(&self.ui_state.terrain_sculpt)
        } else {
            None
        };
    }

    fn exec_create_displacement(&mut self, power: u8) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets: Vec<String> = sess
            .selection()
            .into_iter()
            .filter(|id| {
                sess.map()
                    .blocks
                    .iter()
                    .any(|b| &b.id == id && !b.faces.iter().any(|f| f.displacement.is_some()))
            })
            .collect();
        let de = self.ui_state.lang == Lang::De;
        if targets.is_empty() {
            let msg = if de {
                "Displacement: Zuerst einen normalen Welt-Block auswählen."
            } else {
                "Displacement: Select a normal worldspawn block first."
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return;
        }
        let count = targets.len();
        let cmd = Command::CreateDisplacement {
            targets,
            face_indices: Vec::new(),
            power,
        };
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    format!("{count} Block/Blöcke zu Power-{power}-Displacement konvertiert")
                } else {
                    format!("Converted {count} block(s) to Power-{power} displacement")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("CreateDisplacement: {err}")),
        }
    }

    fn exec_subdivide_displacements(&mut self, upgrade_power_2_to_3: bool) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = selected_disp_targets(&sess);
        let cmd = Command::SubdivideDisplacement {
            targets,
            upgrade_power_2_to_3,
            auto_stitch: self.ui_state.terrain_sculpt.auto_stitch,
            reground_entities: self.ui_state.terrain_sculpt.reground_entities,
        };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    "Displacements unterteilt & geglättet"
                } else {
                    "Displacements subdivided & smoothed"
                };
                self.ui_state.compile_log.push(msg.to_owned());
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("SubdivideDisplacement: {err}")),
        }
    }

    fn exec_stitch_displacements(&mut self) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = selected_disp_targets(&sess);
        let cmd = Command::StitchDisplacements { targets };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    "Displacement-Nähte gestitcht"
                } else {
                    "Displacement seams stitched"
                };
                self.ui_state.compile_log.push(msg.to_owned());
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("StitchDisplacements: {err}")),
        }
    }

    fn exec_create_cave_shell(&mut self) {
        let view = match self.ui_state.active_pane {
            PaneKind::TopXY => ViewKind::TopXY,
            PaneKind::FrontXZ => ViewKind::FrontXZ,
            PaneKind::SideYZ => ViewKind::SideYZ,
            PaneKind::Perspective3D => ViewKind::Perspective3D,
        };
        let cam = self.cameras.get(view);
        let center = if cam.kind.is_ortho() {
            cam.position
        } else {
            let (forward, _, _) = cam.basis();
            cam.position + forward * 640.0
        };
        let snap16 = |v: f64| (v / 16.0).round() * 16.0;
        // `CreateCaveShell` treats `origin` as the chamber center (`lo = center - size * 0.5`).
        let origin = [snap16(center.x), snap16(center.y), snap16(center.z)];
        let mat = self.ui_state.terrain_sculpt.active_blend_material.trim();
        let material = (!mat.is_empty()).then(|| mat.to_owned());
        let cmd = Command::CreateCaveShell {
            name: None,
            origin: PositionSpec::Absolute(origin),
            size: DEFAULT_CAVE_SIZE_HU,
            wall_thickness: DEFAULT_CAVE_WALL_THICKNESS_HU,
            material,
            open_south: true,
        };
        let de = self.ui_state.lang == Lang::De;
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        match sess.apply(&[cmd]) {
            Ok(outcome) => {
                let disp_ids: Vec<String> = outcome
                    .created_ids
                    .iter()
                    .filter(|id| {
                        sess.map().blocks.iter().any(|b| {
                            &b.id == *id && b.faces.iter().any(|f| f.displacement.is_some())
                        })
                    })
                    .cloned()
                    .collect();
                if !disp_ids.is_empty() {
                    sess.set_selection(disp_ids);
                }
                let msg = if de {
                    format!(
                        "3D-Höhlenhülle bei ({:.0}, {:.0}, {:.0}) HU erstellt",
                        origin[0], origin[1], origin[2]
                    )
                } else {
                    format!(
                        "Created 3D cave shell at ({:.0}, {:.0}, {:.0}) HU",
                        origin[0], origin[1], origin[2]
                    )
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("CreateCaveShell: {err}")),
        }
    }

    fn exec_seal_displacement_backsides(&mut self) {
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let selected = selected_disp_targets(&sess);
        let targets = if !selected.is_empty() {
            selected
        } else {
            non_horizontal_disp_targets(&sess)
        };
        let de = self.ui_state.lang == Lang::De;
        if targets.is_empty() {
            let msg = if de {
                "Abdichten: Keine Höhlen- oder ausgewählten Displacements gefunden."
            } else {
                "Seal Backsides: No cave or selected displacement blocks found."
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return;
        }
        let count = targets.len();
        let cmd = Command::SealDisplacementBacksides {
            targets,
            thickness_hu: DEFAULT_CAVE_WALL_THICKNESS_HU,
            margin_hu: DEFAULT_SEAL_MARGIN_HU,
        };
        match sess.apply(&[cmd]) {
            Ok(_) => {
                let msg = if de {
                    format!("Rückseiten von {count} Displacement(s) mit Nodraw abgedichtet")
                } else {
                    format!("Sealed backsides of {count} displacement(s) with Nodraw")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("SealDisplacementBacksides: {err}")),
        }
    }

    fn exec_apply_blend_material(&mut self) {
        let mat = self
            .ui_state
            .terrain_sculpt
            .active_blend_material
            .trim()
            .to_owned();
        if mat.is_empty() {
            return;
        }
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let selected = selected_disp_targets(&sess);
        let targets = if !selected.is_empty() {
            selected
        } else {
            sess.map()
                .blocks
                .iter()
                .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
                .map(|b| b.id.clone())
                .collect()
        };
        let mut cmds = Vec::new();
        for block_id in &targets {
            if let Some(blk) = sess.map().blocks.iter().find(|b| &b.id == block_id) {
                for (fi, face) in blk.faces.iter().enumerate() {
                    if face.displacement.is_some() {
                        cmds.push(Command::Texture {
                            target: block_id.clone(),
                            material: mat.clone(),
                            face: Some(FaceSelector::Index(fi)),
                            u_offset: None,
                            v_offset: None,
                            u_scale: None,
                            v_scale: None,
                            rotation: None,
                        });
                    }
                }
            }
        }
        let de = self.ui_state.lang == Lang::De;
        if cmds.is_empty() {
            let msg = if de {
                "Blend-Material: Keine Displacement-Flächen vorhanden."
            } else {
                "Blend Material: No displacement faces available."
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return;
        }
        let face_count = cmds.len();
        match sess.apply(&cmds) {
            Ok(_) => {
                let msg = if de {
                    format!("{mat} auf {face_count} Displacement-Fläche(n) zugewiesen")
                } else {
                    format!("Applied {mat} to {face_count} displacement face(s)")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("ApplyBlendMaterial: {err}")),
        }
    }
}

fn selected_disp_targets(sess: &Session) -> Vec<String> {
    sess.selection()
        .into_iter()
        .filter(|id| {
            sess.map()
                .blocks
                .iter()
                .any(|b| &b.id == id && b.faces.iter().any(|f| f.displacement.is_some()))
        })
        .collect()
}

fn non_horizontal_disp_targets(sess: &Session) -> Vec<String> {
    let mut out = Vec::new();
    for blk in &sess.map().blocks {
        if !blk.faces.iter().any(|f| f.displacement.is_some()) {
            continue;
        }
        let Ok(rec) = blk.reconstruct() else {
            continue;
        };
        let is_cave_wall = rec.faces.iter().any(|rf| {
            blk.faces
                .get(rf.face_index)
                .is_some_and(|f| f.displacement.is_some())
                && rf.normal_out.z.abs() < 0.7
        });
        if is_cave_wall {
            out.push(blk.id.clone());
        }
    }
    out
}
