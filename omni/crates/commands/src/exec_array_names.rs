use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Block, Entity, Map, next_numbered_name};

pub(crate) fn collect_used_names_lower(map: &Map) -> BTreeSet<String> {
    let mut used = BTreeSet::new();
    let add = |set: &mut BTreeSet<String>, raw: Option<&str>| {
        if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
            set.insert(s.to_ascii_lowercase());
        }
    };
    for b in &map.blocks {
        add(&mut used, b.name.as_deref());
    }
    for e in &map.entities {
        add(&mut used, e.name.as_deref());
        add(&mut used, get_prop_ci(&e.properties, "targetname"));
        for b in &e.blocks {
            add(&mut used, b.name.as_deref());
        }
    }
    used
}

pub(crate) fn renumber_batch(
    blocks: &mut [Block],
    entities: &mut [Entity],
    copy_idx: usize,
    used: &mut BTreeSet<String>,
) {
    let mut src_tns = BTreeMap::new();
    for ent in entities.iter() {
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname").map(str::trim)
            && !tn.is_empty()
            && !tn.starts_with('!')
        {
            src_tns
                .entry(tn.to_ascii_lowercase())
                .or_insert_with(|| tn.to_owned());
        }
    }
    let rename_map: BTreeMap<String, String> = src_tns
        .into_iter()
        .map(|(k, orig)| {
            let next = next_numbered_name(&orig, copy_idx, used);
            used.insert(next.to_ascii_lowercase());
            (k, next)
        })
        .collect();
    for b in blocks.iter_mut() {
        renumber_opt_name(&mut b.name, copy_idx, &rename_map, used);
    }
    for ent in entities.iter_mut() {
        let mut synced = false;
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            && let Some(next_tn) = rename_map.get(&tn.to_ascii_lowercase())
        {
            set_prop_ci(&mut ent.properties, "targetname", next_tn.clone());
            if ent
                .name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(&tn))
            {
                ent.name = Some(next_tn.clone());
                synced = true;
            }
        }
        if !synced {
            renumber_opt_name(&mut ent.name, copy_idx, &rename_map, used);
        }
        for b in &mut ent.blocks {
            renumber_opt_name(&mut b.name, copy_idx, &rename_map, used);
        }
        for key in ["parentname", "target"] {
            if let Some(val) = get_prop_ci(&ent.properties, key)
                && let Some(next_val) = rename_map.get(&val.trim().to_ascii_lowercase())
            {
                set_prop_ci(&mut ent.properties, key, next_val.clone());
            }
        }
        for conn in &mut ent.connections {
            if let Some(next_tgt) = rename_map.get(&conn.target.trim().to_ascii_lowercase()) {
                conn.target = next_tgt.clone();
            }
        }
    }
}

fn renumber_opt_name(
    slot: &mut Option<String>,
    copy_idx: usize,
    rename_map: &BTreeMap<String, String>,
    used: &mut BTreeSet<String>,
) {
    if let Some(orig) = slot.clone().filter(|s| !s.trim().is_empty()) {
        let next = rename_map
            .get(&orig.trim().to_ascii_lowercase())
            .cloned()
            .unwrap_or_else(|| {
                let fresh = next_numbered_name(&orig, copy_idx, used);
                used.insert(fresh.to_ascii_lowercase());
                fresh
            });
        *slot = Some(next);
    }
}

fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, want: &str) -> Option<&'a str> {
    props
        .get(want)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(want))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

fn set_prop_ci(props: &mut BTreeMap<String, String>, want: &str, value: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(want)).cloned() {
        props.insert(existing, value);
    } else {
        props.insert(want.to_owned(), value);
    }
}
