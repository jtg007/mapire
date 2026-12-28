//! Paket 8.1 host actions, agent ghost-preview polling, caches, and 3D overlay synchronization.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_mcp::AgentGhostPreview;
use omni_session::{Block, ChalkKind, Entity, Map, Session};
use omni_view::{
    ChalkOverlay, ChalkOverlayKind, GhostPreviewOverlay, OverlayState, ScenePicker,
    displacement_world_bounds, entity_local_bounds, entity_model_lookup_key, parse_source_angles,
    rotated_bounds_aabb,
};

use crate::gui::chrome::UiAction;
use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::chalk_marker_to_overlay;
use crate::gui::state::{PaneKind, ToolKind};
use crate::gui::studio_81_state::UiAction81;
use crate::gui::tools_chalk_81::chalk_marker_anchor;
use crate::gui::workspace_host::StudioHost;

/// Revision-keyed transient caches for Paket 8.1 (`GhostPreviewOverlay` and Chalk `ScenePicker`).
#[derive(Default)]
pub(crate) struct Cache81 {
    pub ghost_key: Option<(u64, u64)>,
    pub ghost_overlay: Option<GhostPreviewOverlay>,
    pub chalk_picker_key: Option<(u64, u64, bool)>,
    pub chalk_picker: Option<ScenePicker>,
}

impl Cache81 {
    /// Clears all cached overlays and pickers (e.g. on New/Open/discard/reload).
    pub fn clear(&mut self) {
        self.ghost_key = None;
        self.ghost_overlay = None;
        self.chalk_picker_key = None;
        self.chalk_picker = None;
    }

    /// Invalidates only the cached ghost preview overlay.
    pub fn clear_ghost(&mut self) {
        self.ghost_key = None;
        self.ghost_overlay = None;
    }
}

impl StudioHost {
    /// Synchronizes `preview_mode`, `has_ghost_preview`, `ghost_summary`, and bumps overlay
    /// whenever the staged ghost preview ID changes.
    pub(crate) fn sync_81_agent_and_ghost(&mut self) -> bool {
        let act = self.backend().agent_activity();
        let preview_id = self.backend().ghost_preview().map(|p| p.id);
        let mut changed = false;

        if self.ui_state.agent_preview_mode != act.preview_mode {
            self.ui_state.agent_preview_mode = act.preview_mode;
            changed = true;
        }
        if self.ui_state.agent_has_ghost_preview != act.has_ghost_preview {
            self.ui_state.agent_has_ghost_preview = act.has_ghost_preview;
            changed = true;
        }
        if self.ui_state.agent_ghost_summary != act.ghost_summary {
            self.ui_state.agent_ghost_summary = act.ghost_summary;
            changed = true;
        }
        if self.last_ghost_preview_id != preview_id {
            self.last_ghost_preview_id = preview_id;
            self.cache_81.clear_ghost();
            self.bump_overlay();
            changed = true;
        }
        changed
    }

    /// Populates `OverlayState.chalk_overlays` (persisted + active drag preview) and cached
    /// `OverlayState.ghost_preview` (translucent diff of staged agent preview vs live `Map`).
    pub(crate) fn sync_81_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let mut chalk: Vec<ChalkOverlay> = sess
            .chalk_markers()
            .iter()
            .map(chalk_marker_to_overlay)
            .collect();
        if self.ui_state.tool == ToolKind::Chalk
            && let (Some(start), Some(end)) = (
                self.ui_state.chalk_81.drag_start,
                self.ui_state.chalk_81.drag_current,
            )
            && matches!(
                self.ui_state.chalk_81.kind,
                ChalkKind::Box | ChalkKind::Arrow
            )
        {
            let kind = match self.ui_state.chalk_81.kind {
                ChalkKind::Pin => ChalkOverlayKind::Pin,
                ChalkKind::Box => ChalkOverlayKind::Box,
                ChalkKind::Arrow => ChalkOverlayKind::Arrow,
            };
            chalk.push(ChalkOverlay {
                id: "__drag_preview".to_owned(),
                kind,
                pos: start,
                end_pos: Some(end),
                label: self.ui_state.chalk_81.label_draft.clone(),
                color: self.ui_state.chalk_81.active_color(),
                is_agent: false,
            });
        }
        chalk.extend(self.agent_live.overlays());
        overlays.chalk_overlays = chalk;
        overlays.ghost_preview = match self.backend().ghost_preview() {
            Some(preview) => {
                let key = (preview.id, sess.revision());
                if self.cache_81.ghost_key != Some(key) {
                    self.cache_81.ghost_overlay =
                        Some(build_ghost_preview_overlay(&preview, sess.map()));
                    self.cache_81.ghost_key = Some(key);
                }
                self.cache_81.ghost_overlay.clone()
            }
            None => {
                self.cache_81.clear_ghost();
                None
            }
        };
    }

    /// Dispatches `UiAction::Action81(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_81(&mut self, action: &UiAction) -> bool {
        let UiAction::Action81(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction81::ToggleChalkTool => self.exec_toggle_chalk_tool(),
            UiAction81::ClearChalk => self.exec_clear_chalk(),
            UiAction81::DeleteChalk(id) => self.exec_delete_chalk(&id),
            UiAction81::FocusChalk(id) => self.exec_focus_chalk(&id),
            UiAction81::ToggleGhostPreviewMode => self.exec_toggle_ghost_preview_mode(),
            UiAction81::AcceptGhostPreview => self.exec_accept_ghost_preview(),
            UiAction81::DiscardGhostPreview => self.exec_discard_ghost_preview(),
        }
        true
    }

    fn exec_toggle_chalk_tool(&mut self) {
        self.cancel_chalk_drag();
        let next = if self.ui_state.tool == ToolKind::Chalk {
            ToolKind::Select
        } else {
            ToolKind::Chalk
        };
        self.ui_state.activate_tool(next);
        self.bump_overlay();
        self.bump_scene();
    }

    fn exec_clear_chalk(&mut self) {
        let removed = {
            let sess_arc = self.backend().session();
            let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.clear_chalk_markers()
        };
        if removed > 0 {
            let de = self.ui_state.lang == Lang::De;
            self.ui_state.compile_log.push(if de {
                format!("{removed} Kreide-Markierung(en) gelöscht")
            } else {
                format!("Cleared {removed} chalk marker(s)")
            });
            self.bump_overlay();
            self.bump_scene();
        }
    }

    fn exec_delete_chalk(&mut self, id: &str) {
        let removed = {
            let sess_arc = self.backend().session();
            let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.remove_chalk_marker(id)
        };
        if removed {
            self.bump_overlay();
            self.bump_scene();
        }
    }

    fn exec_focus_chalk(&mut self, id: &str) {
        let target = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.chalk_markers()
                .iter()
                .find(|m| m.id == id)
                .map(chalk_marker_anchor)
        };
        let Some(at) = target else {
            return;
        };
        let eye = at + DVec3::new(-220.0, -180.0, 140.0);
        self.cameras.perspective.look_at(eye, at);
        self.ui_state.active_pane = PaneKind::Perspective3D;
        self.bump_camera();
    }

    fn exec_toggle_ghost_preview_mode(&mut self) {
        let next = !self.backend().is_preview_mode();
        self.backend().set_preview_mode(next);
        self.ui_state.agent_preview_mode = next;
        let de = self.ui_state.lang == Lang::De;
        let msg = match (next, de) {
            (true, true) => "Agent-Geistervorschau aktiv",
            (true, false) => "Agent ghost preview mode enabled",
            (false, true) => "Agent-Geistervorschau deaktiviert",
            (false, false) => "Agent ghost preview mode disabled",
        };
        self.ui_state.compile_log.push(msg.to_owned());
    }

    fn exec_accept_ghost_preview(&mut self) {
        let de = self.ui_state.lang == Lang::De;
        let res = self.backend().accept_ghost_preview();
        self.cache_81.clear_ghost();
        self.sync_81_agent_and_ghost();
        match res {
            Ok(Some(sum)) => {
                self.sync_viewport_rebase_delta_from_session();
                self.bump_overlay();
                self.bump_scene();
                let p = if de {
                    "Agent-Vorschau übernommen"
                } else {
                    "Accepted agent preview"
                };
                let (c, m, d) = (
                    sum.created_ids.len(),
                    sum.modified_ids.len(),
                    sum.deleted_ids.len(),
                );
                self.ui_state
                    .compile_log
                    .push(format!("{p} (+{c} ~{m} -{d})"));
            }
            Ok(None) => {}
            Err(err) => {
                let p = if de {
                    "Agent-Vorschau Konflikt"
                } else {
                    "Agent preview conflict"
                };
                self.ui_state.compile_log.push(format!("{p}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    fn exec_discard_ghost_preview(&mut self) {
        let discarded = self.backend().discard_ghost_preview();
        self.cache_81.clear_ghost();
        self.sync_81_agent_and_ghost();
        if discarded {
            let de = self.ui_state.lang == Lang::De;
            let msg = if de {
                "Agent-Vorschau verworfen"
            } else {
                "Discarded agent preview"
            };
            self.ui_state.compile_log.push(msg.to_owned());
            self.bump_overlay();
            self.bump_scene();
        }
    }

    pub(crate) fn has_any_open_overlay_for_cancel(&self) -> bool {
        let u = &self.ui_state;
        u.settings.open
            || u.show_project_popover
            || u.show_search
            || u.show_cheatsheet
            || u.show_about_card
            || u.show_agent_popover
            || u.show_guardian_popover
            || u.show_compile_popover
            || u.show_tie_entity_popover
            || u.show_brush_ops_popover
            || u.show_arch_shapes_popover
            || u.face_edit.open
            || u.inspector_42a.has_active_overlay()
            || u.studio_42b.has_active_overlay()
            || u.studio_43a.has_active_overlay()
            || u.pending_discard.is_some()
    }
}

/// Diffs a staged [`AgentGhostPreview`] against `live_map` into translucent cyan/crimson volumes.
pub(crate) fn build_ghost_preview_overlay(
    preview: &AgentGhostPreview,
    live_map: &Map,
) -> GhostPreviewOverlay {
    let mut added_blocks = Vec::new();
    let mut added_entities = Vec::new();
    let mut added_entity_bounds = BTreeMap::new();
    let mut deleted_aabbs = Vec::new();
    let live_model_bounds = collect_entity_model_bounds(live_map);
    let preview_model_bounds = collect_entity_model_bounds(&preview.preview_map);

    let ids = preview.created_ids.iter().chain(&preview.modified_ids);
    for id in ids {
        if let Some(b) = find_block(&preview.preview_map, id) {
            added_blocks.push(b.clone());
        } else if let Some(e) = preview.preview_map.entities.iter().find(|e| &e.id == id) {
            if !e.is_brush_entity() {
                let key = entity_model_lookup_key(e);
                if let Some(&(lmin, lmax)) = preview_model_bounds.get(&key) {
                    let scale = parse_entity_model_scale(e);
                    let mn = [
                        f64::from(lmin[0]) * scale,
                        f64::from(lmin[1]) * scale,
                        f64::from(lmin[2]) * scale,
                    ];
                    let mx = [
                        f64::from(lmax[0]) * scale,
                        f64::from(lmax[1]) * scale,
                        f64::from(lmax[2]) * scale,
                    ];
                    added_entity_bounds.insert(e.id.clone(), (mn, mx));
                }
            }
            added_entities.push(e.clone());
        }
    }

    // Deduplicate sub-blocks whose parent brush entity is also listed in `deleted_ids`.
    let deleted_sub_blocks: BTreeSet<&str> = preview
        .deleted_ids
        .iter()
        .filter_map(|id| live_map.entities.iter().find(|e| &e.id == id))
        .filter(|ent| ent.is_brush_entity())
        .flat_map(|ent| ent.blocks.iter().map(|b| b.id.as_str()))
        .collect();
    for id in &preview.deleted_ids {
        if deleted_sub_blocks.contains(id.as_str()) {
            continue;
        }
        if let Some(b) = find_block(live_map, id) {
            push_block_aabb(b, &mut deleted_aabbs);
        } else if let Some(ent) = live_map.entities.iter().find(|e| &e.id == id) {
            push_entity_aabb(ent, &live_model_bounds, &mut deleted_aabbs);
        }
    }

    GhostPreviewOverlay {
        added_blocks,
        added_entities,
        deleted_aabbs,
        added_entity_bounds,
    }
}

fn parse_entity_model_scale(ent: &Entity) -> f64 {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("modelscale"))
        .and_then(|(_, v)| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(1.0, |v| v.clamp(0.1, 16.0))
}

fn push_block_aabb(b: &Block, out: &mut Vec<([f64; 3], [f64; 3])>) {
    if let Some(bb) = displacement_world_bounds(b).or_else(|| b.bounds().ok()) {
        out.push((bb.min.to_array(), bb.max.to_array()));
    }
}

fn push_entity_aabb(
    ent: &Entity,
    model_bounds: &BTreeMap<String, ([f32; 3], [f32; 3])>,
    out: &mut Vec<([f64; 3], [f64; 3])>,
) {
    if ent.is_brush_entity() {
        ent.blocks.iter().for_each(|b| push_block_aabb(b, out));
        return;
    }
    let Some(origin) = ent.origin() else { return };
    let key = entity_model_lookup_key(ent);
    let scale = parse_entity_model_scale(ent);
    let (lmin, lmax) = model_bounds
        .get(&key)
        .map(|&(a, b)| (DVec3::from(a.map(f64::from)), DVec3::from(b.map(f64::from))))
        .unwrap_or_else(|| entity_local_bounds(&ent.classname));
    let bb = rotated_bounds_aabb(
        origin,
        lmin * scale,
        lmax * scale,
        parse_source_angles(&ent.properties),
    );
    out.push((bb.min.to_array(), bb.max.to_array()));
}

fn find_block<'a>(map: &'a Map, id: &str) -> Option<&'a Block> {
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .find(|b| b.id == id)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest};
    use omni_session::{BlockSpec, Command, PositionSpec, Session};
    use serde_json::json;

    use super::build_ghost_preview_overlay;

    #[test]
    fn deleted_brush_entity_and_child_block_deduplicates_aabbs() {
        let mut sess = Session::new_in_memory();
        let b_id = sess
            .apply(&[Command::Block {
                name: Some("wall".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::Absolute([0.0, 0.0, 0.0]),
                    max: PositionSpec::Absolute([64.0, 16.0, 128.0]),
                    material: None,
                },
            }])
            .unwrap()
            .created_ids[0]
            .clone();
        let ent_id = sess
            .apply(&[Command::TieToEntity {
                targets: vec![b_id],
                classname: "func_detail".to_owned(),
                name: Some("detail_1".to_owned()),
                properties: Default::default(),
                target_entity: None,
            }])
            .unwrap()
            .created_ids[0]
            .clone();
        let sub_block_id = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == ent_id)
            .unwrap()
            .blocks[0]
            .id
            .clone();

        let backend = Arc::new(LocalSessionBackend::new(sess));
        backend
            .execute(ToolRequest::ApplyPreview {
                commands: json!([{ "cmd": "delete", "target": ent_id }]),
            })
            .unwrap();
        let mut preview = backend.ghost_preview().unwrap();
        preview.deleted_ids.push(sub_block_id);
        let arc = backend.session();
        let sess_g = arc.lock().unwrap();
        let ghost = build_ghost_preview_overlay(&preview, sess_g.map());
        assert_eq!(ghost.deleted_aabbs.len(), 1);
    }
}
