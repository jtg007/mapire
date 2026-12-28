//! Order in which a whole map is built: the idea first, then the few objects that make it work,
//! a test of them in the game, and only then ground plan, looks and finish around it.
//!
//! The plan is a note in the project (`"cmd": "map_plan"`). It never blocks anything and is no
//! part of the map or of its export.

use std::collections::BTreeSet;

use omni_checks::{CheckFinding, Severity};
use omni_logic::audit_io_logic;
use omni_map::{Entity, Map};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::describe_commands_81::expected_command_shape_81;
use crate::error::SessionError;
use crate::session::Session;

const COMMAND: &str = "map_plan";
const MIN_IDEA_CHARS: usize = 20;
const MIN_TESTED_CHARS: usize = 15;
const MAX_TEXT_CHARS: usize = 400;
const MAX_CORE: usize = 60;
const MAX_MISSING: usize = 5;

/// What a team needs before a match can be played at all.
const GROUND_PLAN_CODES: &[&str] = &[
    "asymmetric_resource_distance",
    "asymmetric_team_spawns",
    "base_room_tight",
    "base_without_factory_room",
    "base_without_radar_room",
    "bases_direct_sightline",
    "commander_clearance_blocked",
    "economy_res_asymmetry",
    "missing_boundary_wall",
    "no_sealing_geometry",
    "refinery_missing_resource_target",
    "resource_point_buried_in_solid",
    "road_grade_exceeds_tank_limit",
    "spawn_stuck_in_geometry",
    "unpaired_resource_point",
    "voxel_void_leak",
];

/// Commands that only dress up what stands already.
const LOOKS_COMMANDS: &[&str] = &[
    "apply_atmosphere_finish",
    "apply_batch_prop_fades",
    "build_3d_skybox_ring",
    "dress_base_area",
    "optimize_lightmaps64p",
    "optimize_map",
    "place_overlay",
    "place_world_fx",
    "setup_skybox_sync",
    "spray_props",
];

/// Note about a map that is built from nothing, kept in `map.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapPlan {
    #[serde(default)]
    pub idea: String,
    /// Names of the objects that make the idea work.
    #[serde(default)]
    pub core: Vec<String>,
    /// What was seen when the core was tried in the game.
    #[serde(default)]
    pub tested: String,
    /// Fingerprint of the core at that time.
    #[serde(default)]
    pub tested_core: String,
    /// How bases and routes serve the idea.
    #[serde(default)]
    pub layout: String,
}

/// Fields of `"cmd": "map_plan"`; what is left out stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapPlanEdit {
    #[serde(rename = "cmd")]
    _cmd: String,
    #[serde(default)]
    pub idea: Option<String>,
    #[serde(default)]
    pub core: Option<Vec<String>>,
    #[serde(default)]
    pub tested: Option<String>,
    #[serde(default)]
    pub layout: Option<String>,
    #[serde(default)]
    pub off: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuildStage {
    Idea,
    Core,
    CoreTest,
    GroundPlan,
    Looks,
    Finish,
    Done,
}

/// Where the map stands and what comes next.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BuildOrder {
    #[serde(skip)]
    pub at: BuildStage,
    pub stage: &'static str,
    pub next: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
}

impl BuildStage {
    const fn title(self) -> &'static str {
        match self {
            Self::Idea => "1/6 idea",
            Self::Core => "2/6 core",
            Self::CoreTest => "3/6 core test",
            Self::GroundPlan => "4/6 ground plan",
            Self::Looks => "5/6 looks",
            Self::Finish => "6/6 finish",
            Self::Done => "done",
        }
    }

    const fn next(self) -> &'static str {
        match self {
            Self::Idea => {
                "Say in one sentence what players do here that they do nowhere else: {\"cmd\":\"map_plan\",\"idea\":\"...\"}. Not a whole map? {\"cmd\":\"map_plan\",\"off\":true}."
            }
            Self::Core => {
                "Build only the few objects that make the idea work, named, on the bare ground, then list them: {\"cmd\":\"map_plan\",\"core\":[\"name\"]}. No scenery yet; the ground is a stand-in."
            }
            Self::CoreTest => {
                "Run check(focus:\"io\"), then play and try the core in the game with both teams. Fix it until it works, then note what you saw: {\"cmd\":\"map_plan\",\"tested\":\"...\"}."
            }
            Self::GroundPlan => {
                "Lay out bases, routes, flags and resource points around the core, in plain blocks; a starter map is only a first draft. Then say how it serves the idea: {\"cmd\":\"map_plan\",\"layout\":\"...\"}."
            }
            Self::Looks => {
                "Now buildings, cover, props and textures, then light, fog and sound (apply_atmosphere_finish)."
            }
            Self::Finish => {
                "check with auto_fix, then optimize_map, play with final_ldr_hdr and look from eye level."
            }
            Self::Done => "Save and test whole rounds. Changing the core brings its test back.",
        }
    }
}

impl MapPlan {
    /// The stage without the slow map checks; `GroundPlan` stands for everything after the core.
    pub fn early_stage(&self, map: &Map) -> (BuildStage, Vec<String>) {
        if self.idea.chars().count() < MIN_IDEA_CHARS {
            return (BuildStage::Idea, Vec::new());
        }
        let mut missing: Vec<String> = self
            .core
            .iter()
            .filter(|name| !stands_in(map, name))
            .map(|name| format!("no object is named {name}"))
            .collect();
        let core = self.core_objects(map);
        let ids: BTreeSet<&str> = core.iter().map(|e| e.id.as_str()).collect();
        let broken = audit_io_logic(map).broken_targets.into_iter();
        missing.extend(
            broken
                .filter(|b| ids.contains(b.from_entity_id.as_str()))
                .map(|b| format!("{} calls {}, which does not exist", b.from_name, b.target)),
        );
        if self.core.is_empty() || !missing.is_empty() {
            return (BuildStage::Core, missing);
        }
        if self.tested.is_empty() {
            return (BuildStage::CoreTest, Vec::new());
        }
        if self.tested_core != self.core_fingerprint(map) {
            let note = "the core was changed after its test".to_owned();
            return (BuildStage::CoreTest, vec![note]);
        }
        (BuildStage::GroundPlan, Vec::new())
    }

    /// Where the map stands; `findings` come from the usual map checks.
    pub fn build_order(&self, map: &Map, findings: &[CheckFinding]) -> BuildOrder {
        let (mut at, mut missing) = self.early_stage(map);
        if at == BuildStage::GroundPlan {
            (at, missing) = self.later_stage(map, findings);
        }
        let more = missing.len().saturating_sub(MAX_MISSING);
        missing.truncate(MAX_MISSING);
        if more > 0 {
            missing.push(format!("and {more} more"));
        }
        BuildOrder {
            at,
            stage: at.title(),
            next: at.next(),
            missing,
        }
    }

    /// Tells that `commands` dress up a map whose core does not work yet.
    pub fn too_early(&self, map: &Map, commands: &Value) -> Option<String> {
        let items = crate::facade::extract_raw_command_items(commands).ok()?;
        let names = items.into_iter().filter_map(|i| i.get("cmd")?.as_str());
        let looks = names
            .into_iter()
            .find(|name| LOOKS_COMMANDS.contains(name))?;
        let (at, _) = self.early_stage(map);
        (at < BuildStage::GroundPlan).then(|| {
            format!(
                "{looks} belongs to stage {}, this map is at {}. Work done now may have to be redone. Next: {}",
                BuildStage::Looks.title(),
                at.title(),
                at.next()
            )
        })
    }

    fn later_stage(&self, map: &Map, findings: &[CheckFinding]) -> (BuildStage, Vec<String>) {
        let texts = |wanted: &dyn Fn(&str, Severity) -> bool| -> Vec<String> {
            findings
                .iter()
                .filter(|f| wanted(&f.code, f.severity))
                .map(|f| f.message_en.clone())
                .collect()
        };
        let plan = texts(&|code, severity| {
            severity != Severity::Info
                && (code.starts_with("missing_required_emp_") || GROUND_PLAN_CODES.contains(&code))
        });
        if !plan.is_empty() || self.layout.is_empty() {
            return (BuildStage::GroundPlan, plan);
        }
        let has = |class: &str| {
            let mut classes = map.entities.iter().map(|e| e.classname.as_str());
            classes.any(|c| c.eq_ignore_ascii_case(class))
        };
        let looks = [
            ("light_environment", "no sun (light_environment)"),
            ("env_fog_controller", "no fog (env_fog_controller)"),
            (
                "env_tonemap_controller",
                "no set brightness (env_tonemap_controller)",
            ),
            ("env_soundscape", "no background sound (env_soundscape)"),
        ];
        let looks: Vec<String> = looks
            .iter()
            .filter(|(class, _)| !has(class))
            .map(|(_, text)| (*text).to_owned())
            .collect();
        if !looks.is_empty() {
            return (BuildStage::Looks, looks);
        }
        let errors = texts(&|_, severity| severity == Severity::Error);
        if !errors.is_empty() {
            return (BuildStage::Finish, errors);
        }
        (BuildStage::Done, Vec::new())
    }

    fn core_objects<'a>(&self, map: &'a Map) -> Vec<&'a Entity> {
        let named = |e: &&Entity| self.core.iter().any(|name| is_called(e, name));
        map.entities.iter().filter(named).collect()
    }

    /// Changes when the core works differently, not when it is moved or painted.
    fn core_fingerprint(&self, map: &Map) -> String {
        let mut hash = blake3::Hasher::new();
        for entity in self.core_objects(map) {
            hash.update(entity.classname.as_bytes());
            for (key, value) in &entity.properties {
                let is_place = ["origin", "angles"]
                    .iter()
                    .any(|place| key.eq_ignore_ascii_case(place));
                if !is_place {
                    hash.update(format!("\n{key}={value}").as_bytes());
                }
            }
            for c in &entity.connections {
                let line = format!(
                    "\n{}>{}.{}({})+{}x{}",
                    c.output, c.target, c.input, c.parameter, c.delay, c.refire_count
                );
                hash.update(line.as_bytes());
            }
            hash.update(b"\n\n");
        }
        hash.finalize().to_hex()[..16].to_owned()
    }
}

fn is_called(entity: &Entity, name: &str) -> bool {
    let targetname = entity.properties.get("targetname").map(String::as_str);
    entity.id == name || entity.name.as_deref() == Some(name) || targetname == Some(name)
}

fn stands_in(map: &Map, name: &str) -> bool {
    let own = map.entities.iter().flat_map(|e| &e.blocks);
    let mut blocks = map.blocks.iter().chain(own);
    map.entities.iter().any(|e| is_called(e, name))
        || blocks.any(|b| b.id == name || b.name.as_deref() == Some(name))
}

fn is_plan_value(item: &Value) -> bool {
    item.get("cmd").and_then(Value::as_str) == Some(COMMAND)
}

/// Takes the `map_plan` items out of a command batch and returns them with the rest.
pub fn split_plan_commands(commands: &Value) -> Result<(Vec<MapPlanEdit>, Value), SessionError> {
    let items = crate::facade::extract_raw_command_items(commands)?;
    if !items.iter().any(|item| is_plan_value(item)) {
        return Ok((Vec::new(), commands.clone()));
    }
    let mut edits = Vec::new();
    let mut rest = Vec::new();
    for (index, item) in items.into_iter().enumerate() {
        if !is_plan_value(item) {
            rest.push(item.clone());
            continue;
        }
        let wrong = |message: String| SessionError::CommandJson {
            index: Some(index),
            cmd: Some(COMMAND.to_owned()),
            message,
            expected: expected_command_shape_81(COMMAND),
        };
        let edit: MapPlanEdit =
            serde_json::from_value(item.clone()).map_err(|e| wrong(e.to_string()))?;
        let short = |text: &Option<String>, least: usize| {
            text.as_ref()
                .is_some_and(|t| t.trim().chars().count() < least)
        };
        if short(&edit.idea, MIN_IDEA_CHARS) {
            return Err(wrong("`idea` must be a whole sentence".to_owned()));
        }
        if short(&edit.layout, MIN_IDEA_CHARS) {
            return Err(wrong("`layout` must be a whole sentence".to_owned()));
        }
        if short(&edit.tested, MIN_TESTED_CHARS) {
            return Err(wrong(
                "`tested` must say what you saw in the game".to_owned(),
            ));
        }
        if edit.core.as_ref().is_some_and(|c| c.len() > MAX_CORE) {
            return Err(wrong(format!("`core` holds at most {MAX_CORE} names")));
        }
        edits.push(edit);
    }
    Ok((edits, Value::Array(rest)))
}

impl Session {
    pub fn map_plan(&self) -> Option<&MapPlan> {
        self.metadata.plan.as_ref()
    }

    /// Starts guiding through the build order; done for maps that begin from nothing.
    pub fn start_map_plan(&mut self) {
        self.metadata.plan.get_or_insert_default();
    }

    pub fn edit_map_plan(&mut self, edit: MapPlanEdit) {
        if edit.off {
            self.metadata.plan = None;
        } else {
            let mut plan = self.metadata.plan.take().unwrap_or_default();
            let text = |t: String| t.trim().chars().take(MAX_TEXT_CHARS).collect::<String>();
            if let Some(idea) = edit.idea {
                plan.idea = text(idea);
            }
            if let Some(layout) = edit.layout {
                plan.layout = text(layout);
            }
            if let Some(core) = edit.core {
                plan.core = core;
            }
            if let Some(tested) = edit.tested {
                plan.tested = text(tested);
                plan.tested_core = plan.core_fingerprint(self.history.map());
            }
            self.metadata.plan = Some(plan);
        }
        self.dirty = true;
        self.bump_revision();
        self.schedule_autosave(true);
    }
}
