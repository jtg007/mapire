//! Removes text from tool answers that tells the caller nothing, right before they are sent.
//!
//! The in-process backend and the IPC bridge keep the full answers; only the MCP text shrinks.

use serde_json::{Value, json};

/// Longer id lists are cut: the count says enough, and named objects can be addressed by name.
const MAX_IDS: usize = 40;
const KEPT_IDS: usize = 12;

/// Fields that only matter when they hold something.
const DROP_WHEN_EMPTY: &[&str] = &[
    "selection",
    "created_ids",
    "modified_ids",
    "deleted_ids",
    "redo_depth",
    "undone",
    "redone",
    "more",
];

pub(crate) fn slim_answer(answer: &mut Value) {
    if let Some(obj) = answer.as_object_mut() {
        for key in ["created_ids", "modified_ids", "deleted_ids"] {
            let Some(ids) = obj.get_mut(key).and_then(Value::as_array_mut) else {
                continue;
            };
            let total = ids.len();
            if total > MAX_IDS {
                ids.truncate(KEPT_IDS);
                obj.insert(format!("{key}_total"), json!(total));
            }
        }
        obj.retain(|key, value| !(DROP_WHEN_EMPTY.contains(&key.as_str()) && is_empty(value)));
    }
    compact_fields(answer);
    shorten_numbers(answer);
}

/// `describe`: one line per field instead of four labelled values, ports without `(void)`.
fn compact_fields(answer: &mut Value) {
    for ports in ["inputs", "outputs"] {
        for port in answer
            .get_mut(ports)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(name) = port.as_str().and_then(|p| p.strip_suffix("(void)")) {
                *port = json!(name);
            }
        }
    }
    let Some(fields) = answer.get_mut("fields").and_then(Value::as_array_mut) else {
        return;
    };
    for field in fields {
        let (Some(name), Some(kind), Some(note)) = (
            field["name"].as_str(),
            field["field_type"].as_str(),
            field["note"].as_str(),
        ) else {
            continue;
        };
        let required = if field["required"] == json!(true) {
            ", required"
        } else {
            ""
        };
        *field = json!(format!("{name} ({kind}{required}): {note}"));
    }
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.is_empty(),
        Value::Number(number) => number.as_u64() == Some(0),
        _ => false,
    }
}

/// Writes `48.0` as `48` and `719.9999999999995` as `720`; tiny values stay untouched.
fn shorten_numbers(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(shorten_numbers),
        Value::Object(map) => map.values_mut().for_each(shorten_numbers),
        Value::Number(number) if number.is_f64() => {
            let Some(exact) = number.as_f64() else {
                return;
            };
            if exact != 0.0 && exact.abs() < 0.01 {
                return;
            }
            let rounded = (exact * 1000.0).round() / 1000.0;
            *value = if rounded.fract() == 0.0 && rounded.abs() < 1e15 {
                json!(rounded as i64)
            } else {
                json!(rounded)
            };
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_fields_go_and_numbers_get_short() {
        let mut answer = json!({
            "created_ids": ["b-1"], "deleted_ids": [], "selection": [], "redo_depth": 0,
            "undo_depth": 1, "total": 0, "origin": [48.0, 719.9999999999995, -0.0], "delay": 0.005,
            "properties": {"origin": "1.23456 0 0"},
        });
        slim_answer(&mut answer);
        assert_eq!(
            answer,
            json!({
                "created_ids": ["b-1"], "undo_depth": 1, "total": 0,
                "origin": [48, 720, 0], "delay": 0.005,
                "properties": {"origin": "1.23456 0 0"},
            })
        );
    }

    #[test]
    fn described_fields_become_one_line_each() {
        let mut answer = json!({"fields": [
            {"name": "target", "field_type": "string", "required": true, "note": "Entity ID or name"},
            {"name": "wait", "field_type": "number", "required": false, "note": "Delay"},
        ], "inputs": ["Open(void)", "SetSpeed(float)"]});
        slim_answer(&mut answer);
        assert_eq!(
            answer["fields"],
            json!([
                "target (string, required): Entity ID or name",
                "wait (number): Delay"
            ])
        );
        assert_eq!(answer["inputs"], json!(["Open", "SetSpeed(float)"]));
    }

    #[test]
    fn long_id_lists_keep_a_count() {
        let ids: Vec<String> = (0..60).map(|i| format!("e-{i}")).collect();
        let mut answer = json!({ "created_ids": ids });
        slim_answer(&mut answer);
        assert_eq!(answer["created_ids"].as_array().map(Vec::len), Some(12));
        assert_eq!(answer["created_ids_total"], json!(60));
    }
}
