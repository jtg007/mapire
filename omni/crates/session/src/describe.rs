use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::asset_global::global_asset_catalog;
use crate::describe_commands::describe_command;
pub use crate::describe_commands::expected_command_shape;
use crate::error::SessionError;

/// Topic category accepted by `Session::describe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DescribeKind {
    Command,
    Entity,
    Texture,
}

impl DescribeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Entity => "entity",
            Self::Texture => "texture",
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescribeResult {
    pub kind: String,
    pub name: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<DescribeField>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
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
        DescribeKind::Command => describe_command(trimmed),
        DescribeKind::Entity => describe_entity(trimmed),
        DescribeKind::Texture => describe_texture(trimmed),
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
                "Placeable Source / Empires entity classes ({} total in FGD; showing up to 30).",
                catalog.entity_class_count()
            ),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics,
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
                field(
                    &p.name,
                    &p.value_type,
                    false,
                    &truncate_ascii(&note, MAX_FIELD_NOTE_CHARS),
                )
            })
            .collect();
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
            name: cls.classname,
            summary,
            fields,
            inputs,
            outputs,
            example: None,
            topics: Vec::new(),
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
        _ => {
            return Err(SessionError::UnknownTopic {
                kind: "entity".to_owned(),
                name: name.to_owned(),
            });
        }
    };

    Ok(DescribeResult {
        kind: "entity".to_owned(),
        name: lower,
        summary: summary.to_owned(),
        fields,
        inputs: Vec::new(),
        outputs: Vec::new(),
        example: None,
        topics: Vec::new(),
    })
}

fn describe_texture(name: &str) -> Result<DescribeResult, SessionError> {
    let catalog = global_asset_catalog();
    if name.eq_ignore_ascii_case("all") {
        let topics = catalog.search_materials("", 30);
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: "all".to_owned(),
            summary: format!(
                "Mounted Source / Empires materials ({} total; showing up to 30).",
                catalog.material_count()
            ),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics,
        });
    }

    let upper = name.replace('\\', "/").to_ascii_uppercase();
    if let Some((_, doc)) = BUILTIN_TEXTURE_DOCS.iter().find(|(k, _)| *k == upper) {
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: upper,
            summary: (*doc).to_owned(),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics: Vec::new(),
        });
    }

    let matches = catalog.search_materials(name, 10);
    let norm = name.trim().replace('\\', "/").to_ascii_lowercase();
    if matches.iter().any(|m| m == &norm) {
        let dims = catalog
            .load_texture_rgba(&norm)
            .map(|t| format!(" ({}x{} RGBA8)", t.width, t.height))
            .unwrap_or_default();
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: norm,
            summary: format!("Mounted Empires VMT material{dims}."),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics: Vec::new(),
        });
    }

    if !matches.is_empty() {
        return Ok(DescribeResult {
            kind: "texture".to_owned(),
            name: norm,
            summary: format!("Matching mounted materials ({} shown).", matches.len()),
            fields: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            example: None,
            topics: matches,
        });
    }

    Err(SessionError::UnknownTopic {
        kind: "texture".to_owned(),
        name: name.to_owned(),
    })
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
