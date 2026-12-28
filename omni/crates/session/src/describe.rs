use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::asset_global::global_asset_catalog;
use crate::command_hints::{closest_commands, closest_names};
use crate::describe_assets::describe_asset;
use crate::describe_commands::describe_command;
pub use crate::describe_commands::expected_command_shape;
use crate::error::SessionError;
use crate::world_heightmap::{describe_heightmap, is_heightmap_topic};
use omni_source::is_shared_base_field;

/// Topic category accepted by `Session::describe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DescribeKind {
    Command,
    Entity,
    Texture,
    Model,
    Sound,
    Soundscape,
    Particle,
}

impl DescribeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Entity => "entity",
            Self::Texture => "texture",
            Self::Model => "model",
            Self::Sound => "sound",
            Self::Soundscape => "soundscape",
            Self::Particle => "particle",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescribeField {
    pub name: String,
    pub field_type: String,
    pub required: bool,
    pub note: String,
}

const MAX_DESCRIBE_IO_PORTS: usize = 16;
const MAX_FIELD_NOTE_CHARS: usize = 60;
const MAX_CHOICES_CHARS: usize = 72;
const MAX_OTHER_FIELDS_CHARS: usize = 360;
const MAX_SPAWNFLAGS_CHARS: usize = 200;
const MAX_SUMMARY_CHARS: usize = 200;

const UNIVERSAL_BASE_INPUTS: &[&str] = &[
    "kill",
    "killhierarchy",
    "addoutput",
    "fireuser1",
    "fireuser2",
    "fireuser3",
    "fireuser4",
    "setparent",
    "clearparent",
    "setparentattachment",
    "setparentattachmentmaintainoffset",
];

const UNIVERSAL_BASE_OUTPUTS: &[&str] = &["onuser1", "onuser2", "onuser3", "onuser4", "onkilled"];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DescribeResult {
    pub kind: String,
    pub name: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<DescribeField>,
    /// Entity classes: names of the class's remaining keyvalues.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub other_fields: Vec<String>,
    /// Entity classes: `bit=label`, `*` marks flags that are on by default.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spawnflags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// Entity classes: what the running game has taught and no FGD tells.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub game_rules: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub topics: Vec<String>,
}

const BUILTIN_TEXTURE_DOCS: &[(&str, &str)] = &[
    (
        "DEV/DEV_MEASUREWALL01A",
        "Default orange/grey grid dev wall material.",
    ),
    (
        "DEV/DEV_MEASUREGENERIC01B",
        "Default grey grid dev floor/generic material.",
    ),
    (
        "TOOLS/TOOLSNODRAW",
        "Invisible sealed face skipped by rendering.",
    ),
    ("TOOLS/TOOLSSKYBOX", "2D/3D skybox sealing material."),
    ("TOOLS/TOOLSCLIP", "Invisible solid player collision clip."),
    (
        "TOOLS/TOOLSTRIGGER",
        "Invisible brush material for trigger_* entities.",
    ),
];

pub fn describe_topic(kind: DescribeKind, name: &str) -> Result<DescribeResult, SessionError> {
    let trimmed = name.trim();
    match kind {
        DescribeKind::Command if is_heightmap_topic(trimmed) => Ok(describe_heightmap()),
        DescribeKind::Command => describe_command(trimmed).or_else(|err| {
            let topics = closest_commands(trimmed);
            if topics.is_empty() {
                return Err(err);
            }
            Ok(no_exact_match(kind, trimmed, topics))
        }),
        DescribeKind::Entity => describe_entity(trimmed),
        DescribeKind::Texture => describe_texture(trimmed),
        _ => describe_asset(kind, trimmed),
    }
}

pub(crate) fn field(name: &str, field_type: &str, required: bool, note: &str) -> DescribeField {
    DescribeField {
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        required,
        note: note.to_owned(),
    }
}

fn describe_entity(name: &str) -> Result<DescribeResult, SessionError> {
    let lower = name.to_ascii_lowercase();
    let catalog = global_asset_catalog();

    if lower == "all" {
        let topics: Vec<String> = catalog
            .search_entity_classes("", 30)
            .into_iter()
            .map(|c| c.classname)
            .collect();
        return Ok(DescribeResult {
            kind: "entity".to_owned(),
            name: "all".to_owned(),
            summary: format!(
                "Placeable Source / Empires entity classes ({} total; 30 shown, use part of a class name to search).",
                catalog.entity_class_count()
            ),
            topics,
            ..DescribeResult::default()
        });
    }

    if let Some(cls) = catalog.fgd_class(&lower) {
        let fields = cls
            .essential_fields
            .iter()
            .map(|p| {
                let mut note = p.display_name.clone();
                if let Some(def) = &p.default_value
                    && !def.is_empty()
                {
                    note.push_str(&format!(" (default: {def})"));
                }
                let mut note = truncate_ascii(&note, MAX_FIELD_NOTE_CHARS);
                if !p.choices.is_empty() {
                    let choices: Vec<String> = p
                        .choices
                        .iter()
                        .map(|c| format!("{}={}", c.value, c.label))
                        .collect();
                    let choices = truncate_ascii(&choices.join(", "), MAX_CHOICES_CHARS);
                    note.push_str(&format!(": {choices}"));
                }
                field(&p.name, &p.value_type, false, &note)
            })
            .collect();
        let other_fields = within_budget(
            cls.properties
                .iter()
                .filter(|p| !is_shared_base_field(&p.name))
                .filter(|p| !cls.essential_fields.iter().any(|e| e.name == p.name))
                .map(|p| p.name.clone()),
            MAX_OTHER_FIELDS_CHARS,
        );
        let spawnflags = within_budget(
            cls.spawnflags.iter().map(|flag| {
                let on = if flag.default_on { "*" } else { "" };
                format!("{}={}{on}", flag.bit, truncate_ascii(&flag.label, 28))
            }),
            MAX_SPAWNFLAGS_CHARS,
        );
        let inputs = compact_io_ports(&cls.inputs, UNIVERSAL_BASE_INPUTS);
        let outputs = compact_io_ports(&cls.outputs, UNIVERSAL_BASE_OUTPUTS);
        let kind_label = if cls.is_solid {
            "Brush entity"
        } else {
            "Point entity"
        };
        let raw_summary = if cls.description.is_empty() {
            format!("{kind_label} `{}`.", cls.classname)
        } else {
            format!("{kind_label}: {}", cls.description)
        };
        let summary = truncate_ascii(&raw_summary, MAX_SUMMARY_CHARS);
        return Ok(DescribeResult {
            kind: "entity".to_owned(),
            game_rules: omni_checks::game_rules_for(&cls.classname)
                .map(str::to_owned)
                .collect(),
            name: cls.classname,
            summary,
            fields,
            other_fields,
            spawnflags,
            inputs,
            outputs,
            ..DescribeResult::default()
        });
    }

    let (summary, fields) = match lower.as_str() {
        "sky_camera" => (
            "3D skybox origin; fogstart/fogend MUST use undivided world-unit distances.",
            vec![
                field("scale", "int", false, "Usually 16"),
                field("fogstart", "number", false, "Undivided world units"),
                field("fogend", "number", false, "Undivided world units"),
            ],
        ),
        "info_player_start" => (
            "Generic Source spawn point / test player start.",
            vec![field("angles", "pitch yaw roll", false, "Facing direction")],
        ),
        "func_detail" => (
            "Non-vis-blocking architectural detail brush entity.",
            vec![field("blocks", "brush", true, "Detail geometry blocks")],
        ),
        "trigger_multiple" => (
            "Repeatable trigger volume brush entity (use TOOLS/TOOLSTRIGGER).",
            vec![field("wait", "number", false, "Delay between activations")],
        ),
        _ => return suggest_entity_classes(name),
    };

    Ok(DescribeResult {
        kind: "entity".to_owned(),
        name: lower,
        summary: summary.to_owned(),
        fields,
        ..DescribeResult::default()
    })
}

fn no_exact_match(kind: DescribeKind, name: &str, topics: Vec<String>) -> DescribeResult {
    DescribeResult {
        kind: kind.as_str().to_owned(),
        name: name.to_owned(),
        summary: "No exact match; closest names in `topics`.".to_owned(),
        topics,
        ..DescribeResult::default()
    }
}

fn suggest_entity_classes(name: &str) -> Result<DescribeResult, SessionError> {
    let classes = global_asset_catalog().search_entity_classes("", usize::MAX);
    let topics = closest_names(name, classes.iter().map(|c| c.classname.as_str()), 30);
    if topics.is_empty() {
        return Err(SessionError::UnknownTopic {
            kind: "entity".to_owned(),
            name: name.to_owned(),
        });
    }
    Ok(no_exact_match(DescribeKind::Entity, name, topics))
}

/// Keeps items until `max_chars` is used up and says how many are left out.
fn within_budget(items: impl Iterator<Item = String>, max_chars: usize) -> Vec<String> {
    let mut kept = Vec::new();
    let mut used = 0;
    let mut left_out = 0;
    for item in items {
        used += item.chars().count() + 3;
        if used <= max_chars {
            kept.push(item);
        } else {
            left_out += 1;
        }
    }
    if left_out > 0 {
        kept.push(format!("... and {left_out} more"));
    }
    kept
}

fn describe_texture(name: &str) -> Result<DescribeResult, SessionError> {
    let catalog = global_asset_catalog();
    if name.is_empty() || name.eq_ignore_ascii_case("all") {
        return describe_asset(DescribeKind::Texture, "all");
    }

    let upper = name.replace('\\', "/").to_ascii_uppercase();
    if let Some((_, doc)) = BUILTIN_TEXTURE_DOCS.iter().find(|(k, _)| *k == upper) {
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: upper,
            summary: (*doc).to_owned(),
            ..DescribeResult::default()
        });
    }

    let norm = name.trim().replace('\\', "/").to_ascii_lowercase();
    if catalog.search_materials(&norm, usize::MAX).contains(&norm) {
        let dims = catalog
            .load_texture_rgba(&norm)
            .map(|t| format!(" ({}x{} RGBA8)", t.width, t.height))
            .unwrap_or_default();
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: norm,
            summary: format!("Mounted Empires VMT material{dims}."),
            ..DescribeResult::default()
        });
    }
    describe_asset(DescribeKind::Texture, name)
}

fn compact_io_ports(ports: &[omni_source::FgdIoPort], universal_base: &[&str]) -> Vec<String> {
    ports
        .iter()
        .filter(|p| !universal_base.contains(&p.name.trim().to_ascii_lowercase().as_str()))
        .take(MAX_DESCRIBE_IO_PORTS)
        .map(|p| {
            let ty = p.param_type.trim();
            if ty.is_empty() {
                p.name.clone()
            } else {
                format!("{}({ty})", p.name)
            }
        })
        .collect()
}

fn truncate_ascii(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}
