//! VMF helpers for lossless `visgroups`, `editor`, `connections`, `dispinfo`, `group`, `hidden`,
//! `cameras`, `cordon`/`cordons`, and reserved numeric ID extraction.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{EditorMeta, IoConnection, VisgroupDef};

use super::VmfError;
use super::export::{push_escaped, push_tabs};
use super::parser::{ENTRY_BLOCK_BIT, ENTRY_INDEX_MASK, VmfTreeData, parse_raw_tree};

/// Parse top-level `visgroups { visgroup { ... } }` (including nested child visgroups).
pub(crate) fn parse_visgroups_block(tree: &VmfTreeData, block_idx: usize) -> Vec<VisgroupDef> {
    let mut out = Vec::new();
    let mut stack = vec![block_idx];
    while let Some(cur_idx) = stack.pop() {
        let entries = tree.block_entries(cur_idx);
        for &entry in entries.iter().rev() {
            if (entry & ENTRY_BLOCK_BIT) == 0 {
                continue;
            }
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            if tree.block_name(child_idx).eq_ignore_ascii_case("visgroup") {
                stack.push(child_idx);
            }
        }
        if cur_idx != block_idx
            && let Some(def) = parse_single_visgroup(tree, cur_idx)
        {
            out.push(def);
        }
    }
    out
}

/// Returns `true` if `visgroups` contains nested child visgroups or extra keys/subblocks beyond
/// flat `(name, visgroupid, color)` entries.
pub(crate) fn visgroups_has_extra_structure(tree: &VmfTreeData, block_idx: usize) -> bool {
    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) == 0 {
            return true;
        }
        let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
        if !tree.block_name(child_idx).eq_ignore_ascii_case("visgroup") {
            return true;
        }
        for &vg_entry in tree.block_entries(child_idx) {
            if (vg_entry & ENTRY_BLOCK_BIT) != 0 {
                return true;
            }
            let (k, _) = tree.prop_key_val(vg_entry as usize);
            if !k.eq_ignore_ascii_case("name")
                && !k.eq_ignore_ascii_case("visgroupid")
                && !k.eq_ignore_ascii_case("color")
            {
                return true;
            }
        }
    }
    false
}

fn parse_single_visgroup(tree: &VmfTreeData, block_idx: usize) -> Option<VisgroupDef> {
    let mut id: Option<u32> = None;
    let mut name = String::new();
    let mut color = [180u8, 180u8, 180u8];

    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) != 0 {
            continue;
        }
        let (k, v) = tree.prop_key_val(entry as usize);
        if k.eq_ignore_ascii_case("visgroupid") {
            id = v.trim().parse::<u32>().ok();
        } else if k.eq_ignore_ascii_case("name") {
            name = v.into_owned();
        } else if k.eq_ignore_ascii_case("color") {
            let nums: Vec<u8> = v
                .split_whitespace()
                .filter_map(|s| s.parse::<u8>().ok())
                .collect();
            if nums.len() >= 3 {
                color = [nums[0], nums[1], nums[2]];
            }
        }
    }

    Some(VisgroupDef {
        id: id?,
        name,
        color,
    })
}

/// Parse a solid's or entity's `editor { ... }` block into `(visgroup_ids, Option<EditorMeta>)`.
pub(crate) fn parse_editor_block(
    tree: &VmfTreeData,
    block_idx: usize,
) -> (Vec<u32>, Option<EditorMeta>) {
    let mut visgroup_ids = Vec::new();
    let mut meta = EditorMeta {
        extra_properties: BTreeMap::new(),
        ..EditorMeta::default()
    };

    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) != 0 {
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            meta.extra_subblocks
                .push(serialize_raw_subblock(tree, child_idx));
            continue;
        }
        let (k, v) = tree.prop_key_val(entry as usize);
        if k.eq_ignore_ascii_case("visgroupid") {
            if let Ok(id) = v.trim().parse::<u32>()
                && !visgroup_ids.contains(&id)
            {
                visgroup_ids.push(id);
            }
        } else if k.eq_ignore_ascii_case("color") {
            meta.color = Some(v.into_owned());
        } else if k.eq_ignore_ascii_case("groupid") {
            if let Ok(gid) = v.trim().parse::<u64>()
                && gid > 0
            {
                meta.group_id = Some(gid);
            } else {
                meta.extra_properties.insert(k.into_owned(), v.into_owned());
            }
        } else if k.eq_ignore_ascii_case("visgroupshown") {
            meta.visgroupshown = Some(v.into_owned());
        } else if k.eq_ignore_ascii_case("visgroupautoshown") {
            meta.visgroupautoshown = Some(v.into_owned());
        } else if k.eq_ignore_ascii_case("comments") {
            meta.comments = Some(v.into_owned());
        } else if k.eq_ignore_ascii_case("logicalpos") {
            meta.logicalpos = Some(v.into_owned());
        } else {
            meta.extra_properties.insert(k.into_owned(), v.into_owned());
        }
    }

    let opt_meta = (!meta.is_empty()).then_some(meta);
    (visgroup_ids, opt_meta)
}

/// Merge parsed `editor` metadata into existing `Option<EditorMeta>`.
pub(crate) fn merge_editor_meta(dst: &mut Option<EditorMeta>, src: Option<EditorMeta>) {
    let Some(src) = src else {
        return;
    };
    let Some(existing) = dst.as_mut() else {
        *dst = Some(src);
        return;
    };
    if src.color.is_some() {
        existing.color = src.color;
    }
    if src.group_id.is_some() {
        existing.group_id = src.group_id;
    }
    if src.visgroupshown.is_some() {
        existing.visgroupshown = src.visgroupshown;
    }
    if src.visgroupautoshown.is_some() {
        existing.visgroupautoshown = src.visgroupautoshown;
    }
    if src.comments.is_some() {
        existing.comments = src.comments;
    }
    if src.logicalpos.is_some() {
        existing.logicalpos = src.logicalpos;
    }
    existing.extra_properties.extend(src.extra_properties);
    existing.extra_subblocks.extend(src.extra_subblocks);
}

/// Parse an entity's `connections { "<output>" "<target>,<input>,<param>,<delay>,<refire>" }` block.
pub(crate) fn parse_connections_block(tree: &VmfTreeData, block_idx: usize) -> Vec<IoConnection> {
    let mut out = Vec::new();
    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) != 0 {
            continue;
        }
        let (k, v) = tree.prop_key_val(entry as usize);
        if let Some(conn) = IoConnection::parse_vmf_value(k.into_owned(), &v) {
            out.push(conn);
        }
    }
    out
}

/// Scan preserved raw VMF blocks (`group`, `hidden`, etc.) for all numeric `"id"` properties,
/// separating Hammer's two independent ID namespaces (`object_ids` for `world`/`solid`/`entity`/
/// `group` vs `side_ids` for `side` faces).
pub(crate) fn collect_raw_block_numeric_ids(
    raw_blocks: &[String],
    object_ids: &mut BTreeSet<u64>,
    side_ids: &mut BTreeSet<u64>,
) {
    for raw in raw_blocks {
        let Ok(tree) = parse_raw_tree(raw) else {
            continue;
        };
        let mut stack: Vec<usize> = tree
            .root_entries()
            .iter()
            .filter_map(|&e| {
                ((e & ENTRY_BLOCK_BIT) != 0).then_some((e & ENTRY_INDEX_MASK) as usize)
            })
            .collect();
        while let Some(bidx) = stack.pop() {
            let is_side = tree.block_name(bidx).eq_ignore_ascii_case("side");
            for &entry in tree.block_entries(bidx) {
                if (entry & ENTRY_BLOCK_BIT) != 0 {
                    stack.push((entry & ENTRY_INDEX_MASK) as usize);
                } else {
                    let (k, v) = tree.prop_key_val(entry as usize);
                    if k.eq_ignore_ascii_case("id")
                        && let Ok(num) = v.trim().parse::<u64>()
                        && num > 0
                    {
                        if is_side {
                            side_ids.insert(num);
                        } else {
                            object_ids.insert(num);
                        }
                    }
                }
            }
        }
    }
}

/// Iteratively serialize any parsed sub-block (e.g. `dispinfo`, `cameras`, `cordon`, `hidden`,
/// `group`) to canonical LF VMF text rooted at indent 0, preserving all nested properties & blocks.
pub(crate) fn serialize_raw_subblock(tree: &VmfTreeData, root_block_idx: usize) -> String {
    enum Step {
        OpenBlock(usize, usize),
        Prop(usize, usize),
        CloseBlock(usize),
    }

    let mut out = String::with_capacity(512);
    let mut stack = vec![Step::OpenBlock(root_block_idx, 0)];

    while let Some(step) = stack.pop() {
        match step {
            Step::OpenBlock(bidx, indent) => {
                let name = tree.block_name(bidx);
                push_tabs(&mut out, indent);
                out.push_str(&name);
                out.push('\n');
                push_tabs(&mut out, indent);
                out.push_str("{\n");
                stack.push(Step::CloseBlock(indent));
                let entries = tree.block_entries(bidx);
                for &entry in entries.iter().rev() {
                    if (entry & ENTRY_BLOCK_BIT) != 0 {
                        stack.push(Step::OpenBlock(
                            (entry & ENTRY_INDEX_MASK) as usize,
                            indent + 1,
                        ));
                    } else {
                        stack.push(Step::Prop(entry as usize, indent + 1));
                    }
                }
            }
            Step::Prop(pidx, indent) => {
                let (k, v) = tree.prop_key_val(pidx);
                push_tabs(&mut out, indent);
                out.push('"');
                let _ = push_escaped(&mut out, &k);
                out.push_str("\" \"");
                let _ = push_escaped(&mut out, &v);
                out.push_str("\"\n");
            }
            Step::CloseBlock(indent) => {
                push_tabs(&mut out, indent);
                out.push_str("}\n");
            }
        }
    }
    out
}

/// Write a previously serialized VMF block indented by `base_indent` tabs.
pub(crate) fn write_indented_raw_block(out: &mut String, raw: &str, base_indent: usize) {
    for line in raw.lines() {
        push_tabs(out, base_indent);
        out.push_str(line);
        out.push('\n');
    }
}

/// Emit the top-level `visgroups { ... }` block, preserving raw nested hierarchy when unchanged.
pub(crate) fn write_visgroups_section(
    out: &mut String,
    visgroups: &[VisgroupDef],
    visgroups_raw: Option<&str>,
) -> Result<(), VmfError> {
    if let Some(raw) = visgroups_raw
        && let Ok(tree) = parse_raw_tree(raw)
        && let Some(first_block) = tree
            .root_entries()
            .iter()
            .find_map(|&e| ((e & ENTRY_BLOCK_BIT) != 0).then_some((e & ENTRY_INDEX_MASK) as usize))
        && parse_visgroups_block(&tree, first_block) == visgroups
    {
        write_indented_raw_block(out, raw, 0);
        return Ok(());
    }

    out.push_str("visgroups\n{\n");
    for vg in visgroups {
        out.push_str("\tvisgroup\n\t{\n");
        write_kv(out, 2, "name", &vg.name)?;
        write_kv(out, 2, "visgroupid", &vg.id.to_string())?;
        write_kv(
            out,
            2,
            "color",
            &format!("{} {} {}", vg.color[0], vg.color[1], vg.color[2]),
        )?;
        out.push_str("\t}\n");
    }
    out.push_str("}\n");
    Ok(())
}

/// Emit an `editor { ... }` block preserving `color`, `groupid`, `visgroupid`, `comments`,
/// `logicalpos`, visibility flags, and any unknown Hammer/Hammer++ keys/subblocks.
pub(crate) fn write_editor_section(
    out: &mut String,
    indent: usize,
    visgroup_ids: &[u32],
    meta: Option<&EditorMeta>,
) -> Result<(), VmfError> {
    let meta = meta.filter(|m| !m.is_empty());
    if visgroup_ids.is_empty() && meta.is_none() {
        return Ok(());
    }
    push_tabs(out, indent);
    out.push_str("editor\n");
    push_tabs(out, indent);
    out.push_str("{\n");

    if let Some(m) = meta {
        if let Some(color) = &m.color {
            write_kv(out, indent + 1, "color", color)?;
        }
        if let Some(gid) = m.group_id {
            write_kv(out, indent + 1, "groupid", &gid.to_string())?;
        }
    }
    for id in visgroup_ids {
        write_kv(out, indent + 1, "visgroupid", &id.to_string())?;
    }
    let shown = meta
        .and_then(|m| m.visgroupshown.as_deref())
        .or_else(|| (!visgroup_ids.is_empty()).then_some("1"));
    if let Some(v) = shown {
        write_kv(out, indent + 1, "visgroupshown", v)?;
    }
    let autoshown = meta
        .and_then(|m| m.visgroupautoshown.as_deref())
        .or_else(|| (!visgroup_ids.is_empty()).then_some("1"));
    if let Some(v) = autoshown {
        write_kv(out, indent + 1, "visgroupautoshown", v)?;
    }
    if let Some(m) = meta {
        if let Some(comments) = &m.comments {
            write_kv(out, indent + 1, "comments", comments)?;
        }
        if let Some(lpos) = &m.logicalpos {
            write_kv(out, indent + 1, "logicalpos", lpos)?;
        }
        for (k, v) in &m.extra_properties {
            write_kv(out, indent + 1, k, v)?;
        }
        for raw_sub in &m.extra_subblocks {
            write_indented_raw_block(out, raw_sub, indent + 1);
        }
    }

    push_tabs(out, indent);
    out.push_str("}\n");
    Ok(())
}

/// Emit an entity's `connections { ... }` block preserving multiple same-output connections.
pub(crate) fn write_connections_section(
    out: &mut String,
    connections: &[IoConnection],
) -> Result<(), VmfError> {
    if connections.is_empty() {
        return Ok(());
    }
    out.push_str("\tconnections\n\t{\n");
    for conn in connections {
        let val = conn.to_vmf_value();
        write_kv(out, 2, &conn.output, &val)?;
    }
    out.push_str("\t}\n");
    Ok(())
}

fn write_kv(out: &mut String, indent: usize, key: &str, value: &str) -> Result<(), VmfError> {
    push_tabs(out, indent);
    out.push('"');
    push_escaped(out, key)?;
    out.push_str("\" \"");
    push_escaped(out, value)?;
    out.push_str("\"\n");
    Ok(())
}
