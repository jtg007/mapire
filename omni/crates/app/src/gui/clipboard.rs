use glam::DVec3;
use omni_session::{Block, BlockSpec, Command, Entity, PositionSpec, Session};

/// In-memory multi-object clipboard strictly executing pastes via `omni-commands` (1 Undo step).
#[derive(Debug, Clone, Default)]
pub struct StudioClipboard {
    blocks: Vec<Block>,
    entities: Vec<Entity>,
    paste_count: u32,
}

impl StudioClipboard {
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.entities.is_empty()
    }

    pub fn item_count(&self) -> usize {
        self.blocks.len() + self.entities.len()
    }

    /// Snapshots all currently selected blocks and entities from `session.map()`.
    pub fn copy_selection(&mut self, session: &Session) -> usize {
        let selected = session.selection_set();
        if selected.is_empty() {
            return 0;
        }
        let mut blocks = Vec::new();
        let mut entities = Vec::new();
        for blk in &session.map().blocks {
            if selected.contains(&blk.id) {
                blocks.push(blk.clone());
            }
        }
        for ent in &session.map().entities {
            if selected.contains(&ent.id) {
                entities.push(ent.clone());
            }
        }
        let count = blocks.len() + entities.len();
        if count > 0 {
            self.blocks = blocks;
            self.entities = entities;
            self.paste_count = 0;
        }
        count
    }

    /// Builds an atomic `Vec<Command>` for the next paste step without advancing `paste_count`.
    pub fn peek_paste_commands(&self, grid_size: u32) -> Vec<Command> {
        if self.is_empty() {
            return Vec::new();
        }
        let next_step = self.paste_count.saturating_add(1);
        let step = f64::from(grid_size.max(1)) * f64::from(next_step);
        let delta = DVec3::new(step, 0.0, 0.0);

        let mut cmds = Vec::with_capacity(self.item_count());
        for orig in &self.blocks {
            let mut moved = orig.clone();
            moved.clear_vmf_ids();
            moved.translate(delta);
            cmds.push(Command::Block {
                name: None,
                shape: BlockSpec::Faces { faces: moved.faces },
            });
        }
        for orig in &self.entities {
            let mut moved = orig.clone();
            moved.clear_vmf_ids();
            moved.translate(delta);
            let origin = moved
                .origin()
                .map(|p| PositionSpec::absolute(p.x, p.y, p.z));
            let blocks: Vec<BlockSpec> = moved
                .blocks
                .into_iter()
                .map(|b| BlockSpec::Faces { faces: b.faces })
                .collect();
            cmds.push(Command::Object {
                name: None,
                classname: moved.classname,
                origin,
                properties: moved.properties,
                blocks,
                block_ids: Vec::new(),
                connections: moved.connections,
            });
        }
        cmds
    }

    /// Advances the staggered paste offset counter after `Session::apply` succeeds.
    pub fn commit_paste(&mut self) {
        if !self.is_empty() {
            self.paste_count = self.paste_count.saturating_add(1);
        }
    }

    /// Convenience helper building paste commands and advancing the paste counter immediately.
    pub fn paste_commands(&mut self, grid_size: u32) -> Vec<Command> {
        let cmds = self.peek_paste_commands(grid_size);
        if !cmds.is_empty() {
            self.commit_paste();
        }
        cmds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn copy_and_paste_blocks_and_entities_atomically_with_undo() {
        let mut session = Session::new_in_memory();
        let created = session
            .apply(&[
                Command::Block {
                    name: Some("b1".to_owned()),
                    shape: BlockSpec::Box {
                        origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                        size: [64.0, 64.0, 64.0],
                        material: None,
                    },
                },
                Command::Object {
                    name: Some("l1".to_owned()),
                    classname: "light".to_owned(),
                    origin: Some(PositionSpec::absolute(32.0, 32.0, 96.0)),
                    properties: BTreeMap::from([(
                        "_light".to_owned(),
                        "255 255 255 200".to_owned(),
                    )]),
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: vec![omni_session::IoConnection {
                        output: "OnUser1".to_owned(),
                        target: "b1".to_owned(),
                        input: "Kill".to_owned(),
                        parameter: String::new(),
                        delay: 0.0,
                        refire_count: -1,
                    }],
                },
            ])
            .unwrap();
        session.set_selection(created.created_ids);

        let mut clip = StudioClipboard::default();
        assert_eq!(clip.copy_selection(&session), 2);

        let cmds = clip.paste_commands(16);
        assert_eq!(cmds.len(), 2);
        let pasted = session.apply(&cmds).expect("paste");
        assert_eq!(pasted.created_ids.len(), 2);
        assert_eq!(session.map().blocks.len(), 2);
        assert_eq!(session.map().entities.len(), 2);
        assert_eq!(
            session.map().entities[1].connections.len(),
            1,
            "clipboard paste must preserve outgoing entity I/O connections"
        );

        // Second paste offsets further (+32 X total) and undo reverts cleanly in 1 step.
        let cmds2 = clip.paste_commands(16);
        session.apply(&cmds2).expect("paste 2");
        assert_eq!(session.map().blocks.len(), 3);
        session.undo().expect("undo paste 2");
        assert_eq!(session.map().blocks.len(), 2);
    }
}
