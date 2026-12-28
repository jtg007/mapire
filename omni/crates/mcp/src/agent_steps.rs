//! What the agent just did and where, so the window can show it while it happens.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Mutex;

use crate::backend::LocalSessionBackend;
use omni_session::{ApplySummary, Block, Entity, Map};
use serde_json::{Value, json};

const MAX_WAITING_STEPS: usize = 16;
const MAX_SPOTS: usize = 24;
const MAX_DOING_CHARS: usize = 60;
/// Carries the agent's own words through the command list; it is taken out before anything runs.
const DOING: &str = "doing";
/// Half size of the marker around objects without a volume.
const POINT_HALF_HU: f64 = 24.0;

/// Corners `(min, max)` of something the agent touched.
pub type Spot = ([f64; 3], [f64; 3]);

/// One tool call, finished or still running.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentStep {
    pub tool: String,
    /// What the agent says it is doing, in its own words. Empty when it said nothing.
    pub doing: String,
    pub created: usize,
    pub modified: usize,
    pub deleted: usize,
    pub undone: usize,
    /// Most common kind among new objects, empty for plain blocks.
    pub main_kind: String,
    /// What most new blocks are called, without their numbers.
    pub main_name: String,
    /// Touched places, at most 24.
    pub spots: Vec<Spot>,
    /// Around everything touched that players will see. Logic, spawns and triggers do not count.
    pub around: Option<Spot>,
    pub failed: bool,
}

/// Steps the window has not shown yet.
#[derive(Debug, Default)]
pub(crate) struct AgentSteps(Mutex<VecDeque<AgentStep>>);

impl AgentSteps {
    pub(crate) fn push(&self, step: AgentStep) {
        let mut steps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if steps.len() == MAX_WAITING_STEPS {
            steps.pop_front();
        }
        steps.push_back(step);
    }

    pub(crate) fn take(&self) -> Vec<AgentStep> {
        let mut steps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        steps.drain(..).collect()
    }
}

impl LocalSessionBackend {
    /// What the agent is doing right now, `None` as soon as the step is finished.
    ///
    /// Ask after [`Self::take_agent_steps`]: a finished step is never reported as running.
    pub fn current_step(&self) -> Option<AgentStep> {
        let act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.current.clone()
    }

    /// Replaces the running step by its result.
    pub(crate) fn finish_step(&self, mut step: AgentStep) {
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(running) = act.current.take() {
            step.doing = running.doing;
        }
        self.steps.push(step);
    }
}

/// Puts the agent's own words in front of its commands.
pub(crate) fn note_doing(commands: &mut Value, doing: &str) {
    let doing: String = doing.split_whitespace().collect::<Vec<_>>().join(" ");
    let doing: String = doing.chars().take(MAX_DOING_CHARS).collect();
    if let (Some(list), false) = (commands.as_array_mut(), doing.is_empty()) {
        list.insert(0, json!({"cmd": DOING, "text": doing}));
    }
}

/// Takes the agent's words out again and says what the commands are about to do.
pub(crate) fn take_doing(commands: &mut Value) -> AgentStep {
    let mut step = AgentStep {
        tool: "apply".to_owned(),
        ..AgentStep::default()
    };
    let Some(list) = commands.as_array_mut() else {
        return step;
    };
    list.retain(|c| {
        let is_note = c["cmd"] == DOING;
        if is_note {
            step.doing = c["text"].as_str().unwrap_or_default().to_owned();
        }
        !is_note
    });
    let text = |c: &Value, key: &str| c[key].as_str().unwrap_or_default().to_owned();
    let (mut kinds, mut names) = (Vec::new(), Vec::new());
    for c in list.iter() {
        match c["cmd"].as_str().unwrap_or_default() {
            "object" => kinds.push(text(c, "classname")),
            "block" | "polygon_block" | "room" => names.push(stem(&text(c, "name")).to_owned()),
            "delete" => step.deleted += 1,
            _ => step.modified += 1,
        }
    }
    step.created = kinds.len() + names.len();
    step.main_kind = most_common(kinds.iter().map(String::as_str));
    step.main_name = most_common(names.iter().map(String::as_str));
    step
}

/// The most common entry that is not empty.
fn most_common<'a>(all: impl Iterator<Item = &'a str>) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for one in all.filter(|one| !one.is_empty()) {
        *counts.entry(one).or_default() += 1;
    }
    let most = counts.into_iter().max_by_key(|(_, count)| *count);
    most.map(|(one, _)| one.to_owned()).unwrap_or_default()
}

fn is_seen_block(block: &Block) -> bool {
    let is_tool = |m: &str| {
        m.replace('\\', "/")
            .to_ascii_uppercase()
            .starts_with("TOOLS/")
    };
    block.faces.iter().any(|f| !is_tool(&f.material))
}

fn is_seen_entity(entity: &Entity) -> bool {
    let class = entity.classname.to_ascii_lowercase();
    if class.starts_with("logic_") || class.starts_with("info_") && !class.contains("particle") {
        return false;
    }
    let shows = ["light", "env_", "prop_", "npc_", "infodecal"];
    entity.blocks.iter().any(is_seen_block)
        || entity.properties.contains_key("model")
        || shows.iter().any(|start| class.starts_with(start))
}

/// `haus12` and `haus7_dach` belong to `haus`.
fn stem(name: &str) -> &str {
    let end = name.find(|c: char| c.is_ascii_digit());
    name[..end.unwrap_or(name.len())].trim_end_matches(['_', '-', ' '])
}

impl AgentStep {
    pub(crate) fn of_apply(map: &Map, applied: &ApplySummary) -> Self {
        let ids = |list: &[String]| list.iter().cloned().collect::<HashSet<_>>();
        let (created, modified) = (ids(&applied.created_ids), ids(&applied.modified_ids));
        let mut step = Self {
            tool: "apply".to_owned(),
            created: applied.created_ids.len(),
            modified: applied.modified_ids.len(),
            deleted: applied.deleted_ids.len(),
            undone: applied.undone,
            ..Self::default()
        };
        let mut names = Vec::new();
        for block in &map.blocks {
            let new = created.contains(&block.id);
            if new && let Some(name) = block.name.as_deref() {
                names.push(stem(name));
            }
            if (new || modified.contains(&block.id))
                && let Ok(b) = block.bounds()
            {
                step.add_spot((b.min.to_array(), b.max.to_array()), is_seen_block(block));
            }
        }
        step.main_name = most_common(names.into_iter());
        let mut kinds = Vec::new();
        for entity in &map.entities {
            let new = created.contains(&entity.id);
            if new {
                kinds.push(entity.classname.as_str());
            }
            if !new && !modified.contains(&entity.id) {
                continue;
            }
            let seen = is_seen_entity(entity);
            for b in entity.blocks.iter().filter_map(|b| b.bounds().ok()) {
                step.add_spot((b.min.to_array(), b.max.to_array()), seen);
            }
            if entity.blocks.is_empty()
                && let Some(at) = entity.origin()
            {
                let low = (at - POINT_HALF_HU).to_array();
                step.add_spot((low, (at + POINT_HALF_HU).to_array()), seen);
            }
        }
        step.main_kind = most_common(kinds.into_iter());
        step
    }

    fn add_spot(&mut self, spot: Spot, seen: bool) {
        if !spot.0.iter().chain(&spot.1).all(|v| v.is_finite()) {
            return;
        }
        if seen {
            let around = self.around.get_or_insert(spot);
            for axis in 0..3 {
                around.0[axis] = around.0[axis].min(spot.0[axis]);
                around.1[axis] = around.1[axis].max(spot.1[axis]);
            }
        }
        if self.spots.len() < MAX_SPOTS {
            self.spots.push(spot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_session::Session;

    fn step_of(commands: Value) -> AgentStep {
        let mut session = Session::new_in_memory();
        let applied = session.apply_json(&commands).unwrap();
        AgentStep::of_apply(session.map(), &applied)
    }

    #[test]
    fn the_words_of_the_agent_travel_with_the_commands_and_never_run() {
        let block = json!({"cmd": "block", "name": "house1"});
        let mut commands = json!([block, {"cmd": "delete", "target": "old"}]);
        note_doing(&mut commands, "  Houses along\nthe street ");
        assert_eq!(commands.as_array().unwrap().len(), 3);
        let step = take_doing(&mut commands);
        assert_eq!(step.doing, "Houses along the street");
        assert_eq!((step.created, step.deleted), (1, 1));
        assert_eq!(step.main_name, "house");
        assert_eq!(commands[0], block);
    }

    #[test]
    fn the_window_looks_only_at_what_players_will_see() {
        let house = |name: &str, at: f64| {
            json!({"cmd": "block", "name": name, "origin": [at, at, at],
                "size": [64, 64, 64], "material": "BRICK/BRICKWALL003A"})
        };
        let relay = json!({"cmd": "object", "name": "win", "classname": "logic_relay",
            "origin": [900, 0, 0]});
        let step = step_of(json!([
            house("house1", 0.0),
            house("house2_roof", 100.0),
            relay
        ]));
        assert_eq!(step.main_name, "house");
        assert_eq!(step.around, Some(([0.0; 3], [164.0; 3])));
        let step = step_of(json!([relay]));
        assert_eq!((step.around, step.spots.len()), (None, 1));
    }
}
