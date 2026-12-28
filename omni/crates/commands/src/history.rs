use std::cell::OnceCell;
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use omni_map::{DisplacementGrid, Map};
use serde::{Deserialize, Serialize};

use crate::command::Command;
use crate::error::CommandError;
use crate::exec::{ExecContext, execute_single};
use crate::exec_overlays::rebind_moved_overlays;
use crate::history_pool::{extract_disp_pool, restore_disp_pool};
use crate::ids::canonicalize_map;

/// Immutable persistent singly linked stack backed by `Arc` (O(1) push/pop/clone).
#[derive(Debug)]
struct PersistentStack<T> {
    head: Arc<StackNode<T>>,
    len: usize,
}

#[derive(Debug)]
enum StackNode<T> {
    Nil,
    Cons(T, Arc<StackNode<T>>),
}

impl<T> Clone for PersistentStack<T> {
    fn clone(&self) -> Self {
        Self {
            head: Arc::clone(&self.head),
            len: self.len,
        }
    }
}

impl<T> PersistentStack<T> {
    fn new() -> Self {
        Self {
            head: Arc::new(StackNode::Nil),
            len: 0,
        }
    }

    fn push(&self, value: T) -> Self {
        Self {
            head: Arc::new(StackNode::Cons(value, Arc::clone(&self.head))),
            len: self.len + 1,
        }
    }

    fn pop(&self) -> Option<(&T, Self)> {
        match self.head.as_ref() {
            StackNode::Nil => None,
            StackNode::Cons(val, rest) => Some((
                val,
                Self {
                    head: Arc::clone(rest),
                    len: self.len - 1,
                },
            )),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn to_vec_top_first(&self) -> Vec<T>
    where
        T: Clone,
    {
        let mut out = Vec::with_capacity(self.len);
        let mut cur = Arc::clone(&self.head);
        while let StackNode::Cons(val, rest) = cur.as_ref() {
            out.push(val.clone());
            cur = Arc::clone(rest);
        }
        out
    }

    fn from_vec_top_first(items: Vec<T>) -> Self {
        let mut stack = Self::new();
        for item in items.into_iter().rev() {
            stack = stack.push(item);
        }
        stack
    }
}

impl<T> Drop for PersistentStack<T> {
    fn drop(&mut self) {
        let mut head = std::mem::replace(&mut self.head, Arc::new(StackNode::Nil));
        while let Ok(node) = Arc::try_unwrap(head) {
            match node {
                StackNode::Nil => break,
                StackNode::Cons(_val, rest) => {
                    head = rest;
                }
            }
        }
    }
}

/// Maximum number of full undo/redo snapshots persisted to `.local/history.json` on disk.
const MAX_PERSISTED_HISTORY_STEPS: usize = 64;

/// Summary of IDs created, modified, deleted, or history steps traversed in an `apply` call.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyOutcome {
    pub created_ids: Vec<String>,
    pub modified_ids: Vec<String>,
    pub deleted_ids: Vec<String>,
    pub undone: usize,
    pub redone: usize,
}

/// Persistent immutable map history with atomic command execution and deterministic ID sequencing.
#[derive(Debug, Clone)]
pub struct History {
    current: Arc<Map>,
    undo_stack: PersistentStack<Arc<Map>>,
    redo_stack: PersistentStack<Arc<Map>>,
    next_seq: u64,
    ever_issued_ids: Arc<BTreeSet<String>>,
}

impl History {
    /// Creates a new history seeded with `initial_map`.
    pub fn new(mut initial_map: Map) -> Self {
        canonicalize_map(&mut initial_map);
        let mut issued = BTreeSet::new();
        for b in &initial_map.blocks {
            issued.insert(b.id.clone());
        }
        for e in &initial_map.entities {
            issued.insert(e.id.clone());
            for b in &e.blocks {
                issued.insert(b.id.clone());
            }
        }
        Self {
            current: Arc::new(initial_map),
            undo_stack: PersistentStack::new(),
            redo_stack: PersistentStack::new(),
            next_seq: 1,
            ever_issued_ids: Arc::new(issued),
        }
    }

    /// Returns the current immutable `Map` snapshot.
    pub fn map(&self) -> &Map {
        self.current.as_ref()
    }

    /// Returns a shared `Arc<Map>` handle to the current snapshot.
    pub fn map_arc(&self) -> Arc<Map> {
        Arc::clone(&self.current)
    }

    /// Returns the monotonic command sequence number that will be used next.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Steps back one snapshot without decrementing `next_seq` or forgetting previously issued IDs.
    pub fn undo(&self) -> Result<Self, CommandError> {
        let result = catch_unwind(AssertUnwindSafe(|| self.undo_inner()));
        match result {
            Ok(res) => res,
            Err(payload) => Err(CommandError::InternalPanic(panic_payload_message(payload))),
        }
    }

    fn undo_inner(&self) -> Result<Self, CommandError> {
        let Some((prev, rest_undo)) = self.undo_stack.pop() else {
            return Err(CommandError::NothingToUndo);
        };
        Ok(Self {
            current: Arc::clone(prev),
            undo_stack: rest_undo,
            redo_stack: self.redo_stack.push(Arc::clone(&self.current)),
            next_seq: self.next_seq,
            ever_issued_ids: Arc::clone(&self.ever_issued_ids),
        })
    }

    /// Steps forward one snapshot on the redo stack.
    pub fn redo(&self) -> Result<Self, CommandError> {
        let result = catch_unwind(AssertUnwindSafe(|| self.redo_inner()));
        match result {
            Ok(res) => res,
            Err(payload) => Err(CommandError::InternalPanic(panic_payload_message(payload))),
        }
    }

    fn redo_inner(&self) -> Result<Self, CommandError> {
        let Some((next, rest_redo)) = self.redo_stack.pop() else {
            return Err(CommandError::NothingToRedo);
        };
        Ok(Self {
            current: Arc::clone(next),
            undo_stack: self.undo_stack.push(Arc::clone(&self.current)),
            redo_stack: rest_redo,
            next_seq: self.next_seq,
            ever_issued_ids: Arc::clone(&self.ever_issued_ids),
        })
    }

    /// Returns a cloned copy of all IDs ever issued by this history (for crash-recovery persistence).
    pub fn ever_issued_ids(&self) -> BTreeSet<String> {
        (*self.ever_issued_ids).clone()
    }

    /// Restores monotonic ID sequencing and `ever_issued_ids` onto a crash-recovered map.
    pub fn from_recovered_map(
        mut map: Map,
        next_seq: u64,
        mut ever_issued_ids: BTreeSet<String>,
    ) -> Self {
        canonicalize_map(&mut map);
        for b in &map.blocks {
            ever_issued_ids.insert(b.id.clone());
        }
        for e in &map.entities {
            ever_issued_ids.insert(e.id.clone());
            for b in &e.blocks {
                ever_issued_ids.insert(b.id.clone());
            }
        }
        Self {
            current: Arc::new(map),
            undo_stack: PersistentStack::new(),
            redo_stack: PersistentStack::new(),
            next_seq: next_seq.max(1),
            ever_issued_ids: Arc::new(ever_issued_ids),
        }
    }

    /// Applies a command batch atomically under a `catch_unwind` boundary.
    ///
    /// - If any command fails or panics, returns `Err` and the original `History` is untouched.
    /// - A batch of mutating commands collapses into a single undo step.
    pub fn apply(&self, commands: &[Command]) -> Result<(Self, ApplyOutcome), CommandError> {
        let result = catch_unwind(AssertUnwindSafe(|| self.apply_inner(commands)));
        match result {
            Ok(res) => res,
            Err(payload) => Err(CommandError::InternalPanic(panic_payload_message(payload))),
        }
    }

    fn apply_inner(&self, commands: &[Command]) -> Result<(Self, ApplyOutcome), CommandError> {
        if commands.is_empty() {
            return Ok((self.clone(), ApplyOutcome::default()));
        }

        let has_history_nav = commands
            .iter()
            .any(|c| matches!(c, Command::Undo { .. } | Command::Redo { .. }));

        if !has_history_nav {
            let mut working_map = (*self.current).clone();
            let mut used_ids = (*self.ever_issued_ids).clone();
            let mut outcome = ApplyOutcome::default();
            let mut seq = self.next_seq;
            let id_hash = OnceCell::new();

            for cmd in commands {
                let mut ctx = ExecContext {
                    map: &mut working_map,
                    used_ids: &mut used_ids,
                    seq,
                    outcome: &mut outcome,
                    id_hash: &id_hash,
                };
                execute_single(&mut ctx, cmd)?;
                seq += 1;
            }
            rebind_moved_overlays(&mut working_map, &self.current, commands, &outcome);

            canonicalize_map(&mut working_map);
            let next_history = Self {
                current: Arc::new(working_map),
                undo_stack: self.undo_stack.push(Arc::clone(&self.current)),
                redo_stack: PersistentStack::new(),
                next_seq: seq,
                ever_issued_ids: Arc::new(used_ids),
            };
            return Ok((next_history, outcome));
        }

        // Batch includes Undo/Redo: execute sequentially on a transactional working History.
        let mut working = self.clone();
        let mut outcome = ApplyOutcome::default();
        for cmd in commands {
            match cmd {
                Command::Undo { steps } => {
                    if *steps == 0 {
                        return Err(CommandError::InvalidArgument {
                            command: "undo",
                            message: "steps must be >= 1".to_string(),
                            expected: r#"{"cmd": "undo", "steps": 1}"#,
                        });
                    }
                    for _ in 0..*steps {
                        working = working.undo()?;
                        outcome.undone += 1;
                    }
                }
                Command::Redo { steps } => {
                    if *steps == 0 {
                        return Err(CommandError::InvalidArgument {
                            command: "redo",
                            message: "steps must be >= 1".to_string(),
                            expected: r#"{"cmd": "redo", "steps": 1}"#,
                        });
                    }
                    for _ in 0..*steps {
                        working = working.redo()?;
                        outcome.redone += 1;
                    }
                }
                other => {
                    let (next, step_out) = working.apply_inner(std::slice::from_ref(other))?;
                    working = next;
                    outcome.created_ids.extend(step_out.created_ids);
                    outcome.modified_ids.extend(step_out.modified_ids);
                    outcome.deleted_ids.extend(step_out.deleted_ids);
                }
            }
        }
        Ok((working, outcome))
    }
}

/// Runs a closure inside `catch_unwind` to verify panic-safety of the command boundary.
#[cfg(test)]
pub(crate) fn run_guarded<F, R>(f: F) -> Result<R, CommandError>
where
    F: FnOnce() -> Result<R, CommandError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => Err(CommandError::InternalPanic(panic_payload_message(payload))),
    }
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

#[derive(Serialize, Deserialize)]
struct HistoryWire {
    current: Map,
    undo_stack: Vec<Map>,
    redo_stack: Vec<Map>,
    next_seq: u64,
    ever_issued_ids: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    disp_pool: Vec<DisplacementGrid>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    disp_refs: Vec<[usize; 5]>,
}

impl Serialize for History {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let undo_arcs: Vec<Arc<Map>> = self
            .undo_stack
            .to_vec_top_first()
            .into_iter()
            .take(MAX_PERSISTED_HISTORY_STEPS)
            .collect();
        let redo_arcs: Vec<Arc<Map>> = self
            .redo_stack
            .to_vec_top_first()
            .into_iter()
            .take(MAX_PERSISTED_HISTORY_STEPS)
            .collect();
        let mut current = (*self.current).clone();
        let mut undo_stack: Vec<Map> = undo_arcs.iter().map(|m| (**m).clone()).collect();
        let mut redo_stack: Vec<Map> = redo_arcs.iter().map(|m| (**m).clone()).collect();
        let (disp_pool, disp_refs) =
            extract_disp_pool(&mut current, &mut undo_stack, &mut redo_stack);
        HistoryWire {
            current,
            undo_stack,
            redo_stack,
            next_seq: self.next_seq,
            ever_issued_ids: (*self.ever_issued_ids).clone(),
            disp_pool,
            disp_refs,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for History {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut wire = HistoryWire::deserialize(deserializer)?;
        restore_disp_pool(
            &mut wire.current,
            &mut wire.undo_stack,
            &mut wire.redo_stack,
            wire.disp_pool,
            wire.disp_refs,
        )?;
        canonicalize_map(&mut wire.current);
        let undo_items = wire
            .undo_stack
            .into_iter()
            .map(|mut m| {
                canonicalize_map(&mut m);
                Arc::new(m)
            })
            .collect();
        let redo_items = wire
            .redo_stack
            .into_iter()
            .map(|mut m| {
                canonicalize_map(&mut m);
                Arc::new(m)
            })
            .collect();
        Ok(Self {
            current: Arc::new(wire.current),
            undo_stack: PersistentStack::from_vec_top_first(undo_items),
            redo_stack: PersistentStack::from_vec_top_first(redo_items),
            next_seq: wire.next_seq.max(1),
            ever_issued_ids: Arc::new(wire.ever_issued_ids),
        })
    }
}
