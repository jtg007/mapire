//! Hints for callers that guessed a name or a field wrong: closest matches and ignored fields.

use omni_commands::Command;
use serde_json::Value;

use crate::describe_commands::{COMMAND_TOPICS, describe_command};

const MAX_SUGGESTIONS: usize = 6;
const MAX_IGNORED_FIELDS: usize = 12;

/// Returns the candidates that look most like `query`: names that contain it first, then typos.
pub(crate) fn closest_names<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    limit: usize,
) -> Vec<String> {
    let query = query.trim().to_ascii_lowercase();
    if query.len() < 2 {
        return Vec::new();
    }
    let max_typos = (query.chars().count() / 4).clamp(1, 3);
    let mut scored: Vec<(usize, &str)> = candidates
        .into_iter()
        .filter_map(|name| {
            let lower = name.to_ascii_lowercase();
            if lower.contains(&query) || (lower.len() >= 3 && query.contains(&lower)) {
                return Some((0, name));
            }
            let typos = edit_distance(&query, &lower);
            (typos <= max_typos).then_some((typos, name))
        })
        .collect();
    scored.sort_by(|a, b| (a.0, a.1.len(), a.1).cmp(&(b.0, b.1.len(), b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, name)| name.to_owned())
        .collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (diagonal + usize::from(ca != *cb))
                .min(above + 1)
                .min(row[j] + 1);
            diagonal = above;
        }
    }
    row[b.len()]
}

pub(crate) fn closest_commands(name: &str) -> Vec<String> {
    closest_names(name, COMMAND_TOPICS.iter().copied(), MAX_SUGGESTIONS)
}

/// Explains why a command could not be read. The flag tells whether the command name is known.
pub(crate) fn explain_command_error(item: &Value, err: &str) -> (String, bool) {
    let Some(name) = item.get("cmd").and_then(Value::as_str) else {
        return (err.to_owned(), false);
    };
    let Ok(known) = describe_command(name) else {
        let near = closest_commands(name);
        let hint = if near.is_empty() {
            String::new()
        } else {
            format!(" Closest: {}.", near.join(", "))
        };
        return (
            format!("unknown command.{hint} describe(command, \"all\") lists all"),
            false,
        );
    };
    let unknown: Vec<&str> = item
        .as_object()
        .into_iter()
        .flat_map(|obj| obj.keys())
        .map(String::as_str)
        .filter(|key| *key != "cmd" && !known.fields.iter().any(|f| f.name == *key))
        .collect();
    if unknown.is_empty() {
        (err.to_owned(), true)
    } else {
        (
            format!("{err}; unknown field(s): {}", unknown.join(", ")),
            true,
        )
    }
}

/// Lists fields of otherwise valid commands that no command reads, as `#index cmd.field`.
///
/// Serde drops such fields without a word, so a typo looks like success to the caller.
pub fn ignored_command_fields(commands: &Value) -> Vec<String> {
    let items: Vec<&Value> = match commands {
        Value::Array(items) => items.iter().collect(),
        Value::Object(obj) => match obj.get("commands") {
            Some(Value::Array(items)) => items.iter().collect(),
            _ => vec![commands],
        },
        _ => Vec::new(),
    };
    let mut ignored = Vec::new();
    for (index, item) in items.into_iter().enumerate() {
        let (Some(obj), Some(name)) = (item.as_object(), item.get("cmd").and_then(Value::as_str))
        else {
            continue;
        };
        // Chalk commands are read elsewhere and do not parse as a map command.
        let Ok(command) = serde_json::from_value::<Command>(item.clone()) else {
            continue;
        };
        let Ok(Value::Object(read)) = serde_json::to_value(&command) else {
            continue;
        };
        if obj.keys().all(|key| read.contains_key(key)) {
            continue;
        }
        let documented = describe_command(name)
            .map(|topic| topic.fields)
            .unwrap_or_default();
        for (key, value) in obj {
            // Fields left at their default may be missing after the round trip.
            let is_default = match value {
                Value::Null | Value::Bool(false) => true,
                Value::Array(items) => items.is_empty(),
                Value::Object(map) => map.is_empty(),
                Value::String(text) => text.is_empty(),
                Value::Number(number) => number.as_f64() == Some(0.0),
                Value::Bool(true) => false,
            };
            let known_default = is_default && documented.iter().any(|f| f.name == *key);
            if key != "cmd" && !read.contains_key(key) && !known_default {
                ignored.push(format!("#{index} {name}.{key}"));
                if ignored.len() >= MAX_IGNORED_FIELDS {
                    return ignored;
                }
            }
        }
    }
    ignored
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn typos_and_parts_of_a_name_find_the_right_command() {
        assert_eq!(closest_commands("blok").first().unwrap(), "block");
        assert!(closest_commands("displacement").contains(&"create_displacement".to_owned()));
        assert!(closest_commands("zzzzzzzz").is_empty());
    }

    #[test]
    fn fields_that_nobody_reads_are_reported() {
        let ignored = ignored_command_fields(&json!([
            {"cmd": "block", "origin": [0, 0, 0], "size": [8, 8, 8], "texture": "A/B"},
            {"cmd": "block", "origin": [0, 0, 0], "size": [8, 8, 8], "material": "A/B"},
            {"cmd": "object", "classname": "light", "keyvalues": {"a": "b"}, "connections": []},
        ]));
        assert_eq!(ignored, ["#0 block.texture", "#2 object.keyvalues"]);
    }

    /// Guards against false alarms: every documented example must be read completely.
    #[test]
    fn documented_examples_have_no_ignored_fields() {
        for topic in COMMAND_TOPICS {
            if let Ok(described) = describe_command(topic)
                && let Some(example) = described.example
            {
                assert!(
                    ignored_command_fields(&example).is_empty(),
                    "{topic}: {:?}",
                    ignored_command_fields(&example)
                );
            }
        }
    }
}
