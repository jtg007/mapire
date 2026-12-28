//! Parts of `find`: connections between objects, and everything near a point.

use glam::DVec3;
use omni_map::{Entity, IoConnection, Map};
use serde_json::{Value, json};

use crate::facade::{FindItem, FindQuery};

const DEFAULT_NEAR_HU: f64 = 512.0;
const MAX_CALLERS: usize = 20;

pub(crate) fn connection_matches(c: &IoConnection, q: &str) -> bool {
    [&c.output, &c.target, &c.input, &c.parameter]
        .iter()
        .any(|part| part.to_ascii_lowercase().contains(q))
}

/// The connection as `set_connections` takes it, without what is usual.
fn connection_json(c: &IoConnection) -> Value {
    let mut out = json!({ "output": c.output, "target": c.target, "input": c.input });
    if let Some(obj) = out.as_object_mut() {
        if !c.parameter.is_empty() {
            obj.insert("parameter".to_owned(), json!(c.parameter));
        }
        if c.delay != 0.0 {
            obj.insert("delay".to_owned(), json!(c.delay));
        }
        if c.refire_count != -1 {
            obj.insert("refire_count".to_owned(), json!(c.refire_count));
        }
    }
    out
}

/// With a text search only the matching connections, otherwise (`id`) all of them in both
/// directions.
pub(crate) fn add_connections(
    item: &mut FindItem,
    map: &Map,
    entity: &Entity,
    q: Option<&str>,
    detailed: bool,
) {
    if !detailed {
        let Some(q) = q.filter(|q| !q.is_empty()) else {
            return;
        };
        item.connections = entity
            .connections
            .iter()
            .filter(|c| connection_matches(c, q))
            .map(connection_json)
            .collect();
        return;
    }
    item.connections = entity.connections.iter().map(connection_json).collect();
    let Some(name) = entity.name.as_deref().filter(|n| !n.is_empty()) else {
        return;
    };
    let name = name.to_ascii_lowercase();
    let calls = |target: &str| {
        let target = target.trim().to_ascii_lowercase();
        match target.split_once('*') {
            Some((start, _)) => name.starts_with(start),
            None => target == name,
        }
    };
    let mut callers = map.entities.iter().flat_map(|source| {
        source
            .connections
            .iter()
            .filter(|c| calls(&c.target))
            .map(|c| {
                let from = source.name.as_deref().filter(|n| !n.is_empty());
                let from = from.unwrap_or(&source.id);
                format!("{from}.{} > {}", c.output, c.input)
            })
    });
    item.called_by = callers.by_ref().take(MAX_CALLERS).collect();
    let more = callers.count();
    if more > 0 {
        item.called_by.push(format!("... and {more} more"));
    }
}

/// Keeps what lies within `max_dist` of `at`, nearest first. With `[x, y]` the height is ignored.
pub(crate) fn keep_near(items: &mut Vec<FindItem>, query: &FindQuery) {
    let Some(at) = query.at.as_deref().filter(|at| at.len() >= 2) else {
        return;
    };
    let flat = at.len() == 2;
    let at = DVec3::new(at[0], at[1], at.get(2).copied().unwrap_or(0.0));
    let reach = query.max_dist.unwrap_or(DEFAULT_NEAR_HU);
    items.retain_mut(|item| {
        let nearest = match (item.bounds, item.origin) {
            (Some(b), _) => at.clamp(DVec3::from_array(b.min), DVec3::from_array(b.max)),
            (None, Some(origin)) => DVec3::from_array(origin),
            (None, None) => return false,
        };
        let gap = nearest - at;
        let dist = if flat {
            gap.truncate().length()
        } else {
            gap.length()
        };
        item.dist = Some((dist * 10.0).round() / 10.0);
        dist <= reach
    });
    items.sort_by(|a, b| {
        a.dist
            .partial_cmp(&b.dist)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}
