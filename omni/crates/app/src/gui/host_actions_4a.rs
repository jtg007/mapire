//! Paket 4.1a `UiAction` handlers on [`StudioHost`]: `Tie to Entity`, `Move to World`,
//! Safe-CSG (`Hollow`, `Opening Stamp`, `Convex Merge`), `SnapVertices`/`Weld`,
//! `Align`/`Distribute`, `CenterOrigins`, and `Structural-Grid-Guard`.

use std::collections::BTreeMap;

use omni_session::{AlignAxis, AlignMode, Command, Session};

use crate::gui::i18n::Lang;
use crate::gui::tools_drag_subobj::selected_editable_block;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub(crate) fn exec_open_tie_to_entity(&mut self) {
        let has_brush_target = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            !collect_brush_targets(&sess).is_empty()
        };
        if !has_brush_target {
            let msg = if self.ui_state.lang == Lang::De {
                "Tie to Entity: zuerst mindestens einen Block oder eine Brush-Entity auswählen"
            } else {
                "Tie to Entity: select at least one world block or brush entity first"
            };
            self.ui_state.compile_log.push(msg.to_owned());
            return;
        }
        self.ui_state.show_tie_entity_popover = !self.ui_state.show_tie_entity_popover;
        if self.ui_state.show_tie_entity_popover {
            self.ui_state.show_brush_ops_popover = false;
            self.ui_state.show_arch_shapes_popover = false;
            self.ui_state.show_guardian_popover = false;
            self.ui_state.show_agent_popover = false;
            self.ui_state.show_compile_popover = false;
        }
    }

    pub(crate) fn exec_tie_to_entity(&mut self, classname: String) {
        let cls = classname.trim().to_owned();
        if cls.is_empty() {
            return;
        }
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = collect_brush_targets(&sess);
        if targets.is_empty() {
            return;
        }
        let cmd = Command::TieToEntity {
            targets,
            classname: cls.clone(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        };
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                } else if !summary.modified_ids.is_empty() {
                    sess.set_selection(summary.modified_ids);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.ui_state.show_tie_entity_popover = false;
                let msg = if self.ui_state.lang == Lang::De {
                    format!("An `{cls}` gebunden")
                } else {
                    format!("Tied selection to `{cls}`")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Tie: {err}")),
        }
    }

    pub(crate) fn exec_move_to_world(&mut self) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets: Vec<String> = sess
            .selection()
            .into_iter()
            .filter(|id| {
                sess.map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
            })
            .collect();
        if targets.is_empty() {
            return;
        }
        match sess.apply(&[Command::MoveToWorld { targets }]) {
            Ok(summary) => {
                let released_blocks: Vec<String> = summary
                    .modified_ids
                    .into_iter()
                    .filter(|id| sess.map().blocks.iter().any(|b| &b.id == id))
                    .collect();
                if !released_blocks.is_empty() {
                    sess.set_selection(released_blocks);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                let msg = if self.ui_state.lang == Lang::De {
                    "Zurück in worldspawn verschoben"
                } else {
                    "Moved brush entity block(s) back to worldspawn"
                };
                self.ui_state.compile_log.push(msg.to_owned());
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("ToWorld: {err}")),
        }
    }

    pub(crate) fn exec_hollow_selection(&mut self, thickness: f64) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some((target, _)) = selected_editable_block(&sess, &self.ui_state) else {
            self.ui_state.compile_log.push(
                if self.ui_state.lang == Lang::De {
                    "Aushöhlen: genau einen Block (oder Brush-Entity-Block) auswählen"
                } else {
                    "Hollow: select a single block (or brush-entity block)"
                }
                .to_owned(),
            );
            return;
        };
        let target_is_world = sess.map().blocks.iter().any(|b| b.id == target);
        let cmd = Command::Hollow {
            target,
            wall_thickness: thickness,
        };
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                if target_is_world && !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Hollow: {err}")),
        }
    }

    pub(crate) fn exec_stamp_opening_selection(&mut self, delete_cutter: bool) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let sel = sess.selection();
        if sel.len() < 2 {
            self.ui_state.compile_log.push(
                if self.ui_state.lang == Lang::De {
                    "Öffnung stanzen: mindestens Wand + Ausstecher auswählen"
                } else {
                    "Stamp Opening: select wall(s) plus a cutter block"
                }
                .to_owned(),
            );
            return;
        }
        let Some(cutter_id) = pick_opening_cutter_id(&sess, &sel) else {
            self.ui_state.compile_log.push(
                if self.ui_state.lang == Lang::De {
                    "Öffnung stanzen: kein gültiger Ausstecher in der Auswahl"
                } else {
                    "Stamp Opening: no valid single-block cutter in selection"
                }
                .to_owned(),
            );
            return;
        };
        let targets: Vec<String> = sel.into_iter().filter(|id| id != &cutter_id).collect();
        let cmd = Command::StampOpening {
            targets,
            cutter_id: Some(cutter_id),
            cutter_box: None,
            delete_cutter,
            cap_material: Some(self.ui_state.active_material.clone()),
        };
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                // Keep ONLY top-level world block IDs from `created_ids` plus owning entity IDs
                // from `modified_ids` so child block IDs are never mixed with their entity ID
                // (prevents 2x double-translation on subsequent Move/Rotate/Flip edits).
                let mut next_sel: Vec<String> = summary
                    .created_ids
                    .into_iter()
                    .filter(|id| sess.map().blocks.iter().any(|b| &b.id == id))
                    .collect();
                for id in summary.modified_ids {
                    if !next_sel.contains(&id) {
                        next_sel.push(id);
                    }
                }
                if !next_sel.is_empty() {
                    sess.set_selection(next_sel);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Stamp: {err}")),
        }
    }

    pub(crate) fn exec_convex_merge_selection(&mut self) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = sess.selection();
        if targets.len() < 2 {
            return;
        }
        match sess.apply(&[Command::ConvexMerge {
            targets,
            new_name: None,
        }]) {
            Ok(summary) => {
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Merge: {err}")),
        }
    }

    pub(crate) fn exec_snap_selection_vertices(&mut self, grid_hu: f64) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let cmds: Vec<Command> = collect_brush_targets(&sess)
            .into_iter()
            .map(|target| Command::SnapVertices {
                target,
                grid_hu: Some(grid_hu.max(1.0)),
                weld_tolerance: None,
                weld_to: None,
                vertices: Vec::new(),
            })
            .collect();
        if cmds.is_empty() {
            return;
        }
        match sess.apply(&cmds) {
            Ok(_) => {
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("SnapVerts: {err}")),
        }
    }

    pub(crate) fn exec_weld_selection_vertices(&mut self, tolerance_hu: f64) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let cmds: Vec<Command> = collect_brush_targets(&sess)
            .into_iter()
            .map(|target| Command::SnapVertices {
                target,
                grid_hu: None,
                weld_tolerance: Some(tolerance_hu.max(0.1)),
                weld_to: None,
                vertices: Vec::new(),
            })
            .collect();
        if cmds.is_empty() {
            return;
        }
        match sess.apply(&cmds) {
            Ok(_) => {
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("WeldVerts: {err}")),
        }
    }

    pub(crate) fn exec_align_selection(&mut self, axis: AlignAxis, mode: AlignMode) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = sess.selection();
        if targets.len() < 2 {
            return;
        }
        match sess.apply(&[Command::Align {
            targets,
            axis,
            mode,
            reference: None,
        }]) {
            Ok(_) => {
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Align: {err}")),
        }
    }

    pub(crate) fn exec_distribute_selection(&mut self, axis: AlignAxis, equal_gaps: bool) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets = sess.selection();
        if targets.len() < 3 {
            return;
        }
        match sess.apply(&[Command::Distribute {
            targets,
            axis,
            equal_gaps,
        }]) {
            Ok(_) => {
                self.ui_state.clear_sub_selection();
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Distribute: {err}")),
        }
    }

    pub(crate) fn exec_center_selection_origins(&mut self) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let targets: Vec<String> = sess
            .selection()
            .into_iter()
            .filter(|id| {
                sess.map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
            })
            .collect();
        if targets.is_empty() {
            return;
        }
        match sess.apply(&[Command::CenterOrigins { targets }]) {
            Ok(_) => self.bump_scene(),
            Err(err) => self
                .ui_state
                .compile_log
                .push(format!("CenterOrigins: {err}")),
        }
    }

    pub(crate) fn exec_set_structural_grid(&mut self, grid_hu: u32) {
        {
            let sess_arc = self.backend().session();
            sess_arc
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_structural_grid_hu(grid_hu);
        }
        self.invalidate_cached_checks();
        self.bump_scene();
    }
}

fn collect_brush_targets(sess: &Session) -> Vec<String> {
    sess.selection()
        .into_iter()
        .filter(|id| {
            sess.map().blocks.iter().any(|b| &b.id == id)
                || sess
                    .map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
        })
        .collect()
}

/// Picks the smallest-volume single-block solid in `sel` as the `StampOpening` cutter
/// (tie-breaking on the last ID in `sel`).
fn pick_opening_cutter_id(sess: &Session, sel: &[String]) -> Option<String> {
    let mut best: Option<(String, f64)> = None;
    for id in sel {
        let vol = if let Some(blk) = sess.map().blocks.iter().find(|b| &b.id == id) {
            blk.bounds().ok().map(|bb| {
                let s = bb.size();
                s.x * s.y * s.z
            })
        } else if let Some(ent) = sess
            .map()
            .entities
            .iter()
            .find(|e| &e.id == id && e.blocks.len() == 1)
        {
            ent.blocks[0].bounds().ok().map(|bb| {
                let s = bb.size();
                s.x * s.y * s.z
            })
        } else {
            None
        };
        if let Some(v) = vol
            && best.as_ref().is_none_or(|(_, bv)| v <= *bv)
        {
            best = Some((id.clone(), v));
        }
    }
    best.map(|(id, _)| id)
}
