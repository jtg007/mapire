//! Dedicated UI state for Paket 4.1c (`Face-Edit-Sheet`, `TL`/`SL` locks, Pipette, Luxel-Grid,
//! Smoothing Groups, and Material Find/Replace). Kept separate so `state.rs` stays under 600 lines.

use omni_session::{Face, FaceRef, FaceSelector, Session, face_luxel_dimensions};

use crate::gui::state::EditorUiState;
use crate::gui::tools_drag_subobj::selected_editable_block;

/// Mutable UI draft and toggle state backing the inline non-modal `Face-Edit-Sheet` (`Shift+A`).
#[derive(Debug, Clone)]
pub struct FaceEditState {
    pub open: bool,
    pub texture_lock: bool,
    pub scale_lock: bool,
    pub treat_as_one: bool,
    pub show_luxel_grid: bool,
    pub pipette_source: Option<FaceRef>,
    pub draft_material: String,
    pub draft_u_scale: f64,
    pub draft_v_scale: f64,
    pub draft_u_offset: f64,
    pub draft_v_offset: f64,
    pub draft_rotation: f64,
    pub draft_lightmap_scale: u32,
    pub draft_smoothing_groups: u32,
    pub replace_find: String,
    pub replace_with: String,
    pub replace_exact: bool,
    pub synced_key: Option<(String, Option<usize>, u64)>,
    pub primary_luxels: Option<(f64, f64)>,
    pub synced_uv: ([f64; 2], [f64; 2], f64),
}

impl Default for FaceEditState {
    fn default() -> Self {
        Self {
            open: false,
            texture_lock: false,
            scale_lock: false,
            treat_as_one: false,
            show_luxel_grid: false,
            pipette_source: None,
            draft_material: "DEV/DEV_MEASUREWALL01A".to_owned(),
            draft_u_scale: 0.25,
            draft_v_scale: 0.25,
            draft_u_offset: 0.0,
            draft_v_offset: 0.0,
            draft_rotation: 0.0,
            draft_lightmap_scale: 16,
            draft_smoothing_groups: 0,
            replace_find: String::new(),
            replace_with: String::new(),
            replace_exact: false,
            synced_key: None,
            primary_luxels: None,
            synced_uv: ([0.25, 0.25], [0.0, 0.0], 0.0),
        }
    }
}

impl FaceEditState {
    /// Clears document-bound state when switching maps or resetting a session.
    pub fn reset_session(&mut self) {
        self.open = false;
        self.pipette_source = None;
        self.synced_key = None;
        self.primary_luxels = None;
    }

    /// Closes transient overlay state (called from `EditorUiState::close_overlays`).
    pub fn close_overlay(&mut self) {
        self.open = false;
        self.pipette_source = None;
    }

    /// Refreshes draft fields from the active selected face when target, face index, or session
    /// revision changes, without clobbering active `DragValue` pointer scrubs.
    pub fn sync_from_session(
        &mut self,
        session: &Session,
        selected_face: Option<usize>,
        selected_sub_block_id: Option<&str>,
        pointer_busy: bool,
    ) {
        if pointer_busy {
            return;
        }
        let Some((bid, fidx, block)) =
            resolve_primary_block_and_face(session, selected_face, selected_sub_block_id)
        else {
            self.synced_key = None;
            self.primary_luxels = None;
            return;
        };
        let key = (bid, selected_face, session.revision());
        if self.synced_key.as_ref() == Some(&key) {
            return;
        }
        let face = &block.faces[fidx];
        self.draft_material = face.material.clone();
        self.draft_u_scale = face.u_axis.scale;
        self.draft_v_scale = face.v_axis.scale;
        self.draft_u_offset = face.u_axis.offset;
        self.draft_v_offset = face.v_axis.offset;
        self.draft_rotation = face.rotation;
        self.draft_lightmap_scale = face.lightmap_scale.max(1);
        self.draft_smoothing_groups = face.smoothing_groups;
        self.synced_uv = (
            [face.u_axis.scale, face.v_axis.scale],
            [face.u_axis.offset, face.v_axis.offset],
            face.rotation,
        );
        self.primary_luxels = block.reconstruct().ok().and_then(|rec| {
            if selected_face.is_some() {
                rec.faces
                    .iter()
                    .find(|rf| rf.face_index == fidx)
                    .map(|rf| face_luxel_dimensions(face, &rf.vertices))
            } else {
                rec.faces
                    .iter()
                    .filter_map(|rf| {
                        block
                            .faces
                            .get(rf.face_index)
                            .map(|f| face_luxel_dimensions(f, &rf.vertices))
                    })
                    .max_by(|(au, av), (bu, bv)| au.max(*av).total_cmp(&bu.max(*bv)))
            }
        });
        self.synced_key = Some(key);
    }
}

fn resolve_primary_block_and_face<'a>(
    session: &'a Session,
    selected_face: Option<usize>,
    selected_sub_block_id: Option<&str>,
) -> Option<(String, usize, &'a omni_session::Block)> {
    let probe = EditorUiState {
        selected_sub_block_id: selected_sub_block_id.map(str::to_owned),
        ..EditorUiState::default()
    };
    let (bid, block) = selected_editable_block(session, &probe).or_else(|| {
        session.selection().into_iter().find_map(|id| {
            if let Some(b) = session.map().blocks.iter().find(|b| b.id == id) {
                return Some((b.id.clone(), b));
            }
            session
                .map()
                .entities
                .iter()
                .find(|e| e.id == id && e.is_brush_entity())
                .and_then(|e| e.blocks.first().map(|b| (b.id.clone(), b)))
        })
    })?;
    if block.faces.is_empty() {
        return None;
    }
    let fidx = selected_face
        .filter(|&i| i < block.faces.len())
        .unwrap_or(0);
    Some((bid, fidx, block))
}

/// Resolves `(block_id, face_index, &Face, (luxels_u, luxels_v))` for the primary editable face
/// (supports worldspawn blocks, brush-entity child blocks, and multi-block selections).
pub(crate) fn primary_face_info<'a>(
    session: &'a Session,
    selected_face: Option<usize>,
    selected_sub_block_id: Option<&str>,
) -> Option<(String, usize, &'a Face, (f64, f64))> {
    let (bid, fidx, block) =
        resolve_primary_block_and_face(session, selected_face, selected_sub_block_id)?;
    let face = &block.faces[fidx];
    let luxels = block
        .reconstruct()
        .ok()
        .and_then(|rec| {
            rec.faces
                .iter()
                .find(|rf| rf.face_index == fidx)
                .map(|rf| face_luxel_dimensions(face, &rf.vertices))
        })
        .unwrap_or((0.0, 0.0));
    Some((bid, fidx, face, luxels))
}

/// Collects `FaceRef` targets for Face-Edit-Sheet commands from the active selection and face mode.
pub(crate) fn active_face_targets(
    session: &Session,
    selected_face: Option<usize>,
    selected_sub_block_id: Option<&str>,
) -> Vec<FaceRef> {
    let sel = session.selection();
    if sel.len() == 1 {
        let id = &sel[0];
        if session.map().blocks.iter().any(|b| &b.id == id) {
            return vec![FaceRef {
                target: id.clone(),
                face: selected_face.map(FaceSelector::Index),
            }];
        }
        if let Some(ent) = session.map().entities.iter().find(|e| &e.id == id)
            && ent.is_brush_entity()
        {
            if let Some(fidx) = selected_face {
                let bid = selected_sub_block_id
                    .filter(|sid| ent.blocks.iter().any(|b| b.id == *sid))
                    .or_else(|| ent.blocks.first().map(|b| b.id.as_str()));
                if let Some(target) = bid {
                    return vec![FaceRef {
                        target: target.to_owned(),
                        face: Some(FaceSelector::Index(fidx)),
                    }];
                }
            }
            return vec![FaceRef {
                target: ent.id.clone(),
                face: None,
            }];
        }
        return Vec::new();
    }

    sel.into_iter()
        .filter(|id| {
            session.map().blocks.iter().any(|b| &b.id == id)
                || session
                    .map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
        })
        .map(|target| FaceRef { target, face: None })
        .collect()
}

/// Collects target block/brush-entity IDs for `SurfaceOpKind` calls (empty when none selected so
/// callers can fall back to whole-map scope where appropriate).
pub(crate) fn selected_brush_target_ids(session: &Session) -> Vec<String> {
    session
        .selection()
        .into_iter()
        .filter(|id| {
            session.map().blocks.iter().any(|b| &b.id == id)
                || session
                    .map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.is_brush_entity())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_session::{BlockSpec, Command, MAX_SOURCE_LUXELS_PER_FACE, PositionSpec};

    #[test]
    fn sync_from_session_updates_material_and_peak_luxels_for_multi_selection() {
        let mut session = Session::new_in_memory();
        let slab = session
            .apply(&[Command::Block {
                name: Some("slab".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::Absolute([0.0, 0.0, 0.0]),
                    size: [4096.0, 4096.0, 64.0],
                    material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                },
            }])
            .expect("add slab")
            .created_ids[0]
            .clone();
        let pillar = session
            .apply(&[Command::Block {
                name: Some("pillar".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::Absolute([0.0, 0.0, 64.0]),
                    size: [128.0, 128.0, 256.0],
                    material: Some("BRICK/BRICKWALL003A".to_owned()),
                },
            }])
            .expect("add pillar")
            .created_ids[0]
            .clone();

        session.set_selection(vec![slab, pillar]);
        let mut fe = FaceEditState::default();
        fe.sync_from_session(&session, None, None, false);

        assert_eq!(fe.draft_material, "CONCRETE/CONCRETEFLOOR001A");
        assert_eq!(fe.draft_lightmap_scale, 16);
        let (lu, lv) = fe.primary_luxels.expect("multi-selection peak luxels");
        assert!(
            lu > MAX_SOURCE_LUXELS_PER_FACE && lv > MAX_SOURCE_LUXELS_PER_FACE,
            "expected >126 luxels on 4096x4096 slab, got ({lu}, {lv})"
        );
    }
}
