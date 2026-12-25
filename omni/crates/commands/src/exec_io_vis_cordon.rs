use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{Map, VisgroupDef};

use crate::anchor::finite_vec3;
use crate::command::VisgroupOpKind;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{find_single_entity_index, push_unique_id, resolve_mutable_targets};

const DEFAULT_CORDON_MIN: [f64; 3] = [-512.0, -512.0, -128.0];
const DEFAULT_CORDON_MAX: [f64; 3] = [512.0, 512.0, 512.0];
const MIN_CORDON_EXTENT: f64 = 16.0;

const DEFAULT_VISGROUP_COLORS: &[[u8; 3]] = &[
    [82, 168, 224],
    [116, 198, 118],
    [232, 168, 72],
    [214, 108, 118],
    [166, 134, 218],
    [88, 196, 192],
    [224, 136, 86],
    [176, 196, 88],
];

const SET_CONNECTIONS_EXPECTED: &str =
    r#"{"cmd": "set_connections", "target": "trigger1", "connections": [...]}"#;
const VISGROUP_OP_EXPECTED: &str =
    r#"{"cmd": "visgroup_op", "op": "create|rename|delete|assign|remove", ...}"#;
const SET_CORDON_EXPECTED: &str =
    r#"{"cmd": "set_cordon", "active": true, "min": [-512, -512, -128], "max": [512, 512, 512]}"#;

fn has_forbidden_io_char(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'"' | b'\r' | b'\n' | b'\0' | 0x1b))
}

pub(crate) fn exec_set_connections(
    ctx: &mut ExecContext<'_>,
    target: &str,
    connections: &[omni_map::IoConnection],
) -> Result<(), CommandError> {
    let eidx = find_single_entity_index(ctx.map, target)?;
    for conn in connections {
        if conn.output.trim().is_empty()
            || conn.target.trim().is_empty()
            || conn.input.trim().is_empty()
            || !conn.delay.is_finite()
            || conn.delay < 0.0
        {
            return Err(CommandError::InvalidArgument {
                command: "set_connections",
                message:
                    "connection output, target, and input must be non-empty and delay finite >= 0.0"
                        .to_string(),
                expected: SET_CONNECTIONS_EXPECTED,
            });
        }
        if has_forbidden_io_char(&conn.output)
            || has_forbidden_io_char(&conn.target)
            || has_forbidden_io_char(&conn.input)
            || has_forbidden_io_char(&conn.parameter)
        {
            return Err(CommandError::InvalidArgument {
                command: "set_connections",
                message: "connection fields must not contain quotes, newlines, NUL, or ESC (\\x1b)"
                    .to_string(),
                expected: SET_CONNECTIONS_EXPECTED,
            });
        }
    }
    let entity_id = ctx.map.entities[eidx].id.clone();
    ctx.map.entities[eidx].connections = connections.to_vec();
    push_unique_id(&mut ctx.outcome.modified_ids, entity_id);
    Ok(())
}

pub(crate) fn exec_visgroup_op(
    ctx: &mut ExecContext<'_>,
    op: &VisgroupOpKind,
) -> Result<(), CommandError> {
    match op {
        VisgroupOpKind::Create { name, color } => exec_visgroup_create(ctx, name, *color),
        VisgroupOpKind::Rename { id, name } => exec_visgroup_rename(ctx, *id, name),
        VisgroupOpKind::Delete { id } => exec_visgroup_delete(ctx, *id),
        VisgroupOpKind::Assign { id, targets } => exec_visgroup_assign(ctx, *id, targets, true),
        VisgroupOpKind::Remove { id, targets } => exec_visgroup_assign(ctx, *id, targets, false),
    }
}

fn validate_visgroup_name(raw: &str) -> Result<String, CommandError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "visgroup_op",
            message: "visgroup name must be non-empty".to_string(),
            expected: VISGROUP_OP_EXPECTED,
        });
    }
    Ok(trimmed.to_string())
}

fn require_visgroup_index(map: &Map, id: u32) -> Result<usize, CommandError> {
    map.visgroups
        .iter()
        .position(|vg| vg.id == id)
        .ok_or_else(|| CommandError::InvalidArgument {
            command: "visgroup_op",
            message: format!("visgroup id {id} not found"),
            expected: VISGROUP_OP_EXPECTED,
        })
}

fn default_visgroup_color(id: u32) -> [u8; 3] {
    let idx = (id.saturating_sub(1) as usize) % DEFAULT_VISGROUP_COLORS.len();
    DEFAULT_VISGROUP_COLORS[idx]
}

fn exec_visgroup_create(
    ctx: &mut ExecContext<'_>,
    name: &str,
    color: Option<[u8; 3]>,
) -> Result<(), CommandError> {
    let clean_name = validate_visgroup_name(name)?;
    let next_id = ctx
        .map
        .visgroups
        .iter()
        .map(|vg| vg.id)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| CommandError::InvalidArgument {
            command: "visgroup_op",
            message: "visgroup ID space exhausted".to_string(),
            expected: VISGROUP_OP_EXPECTED,
        })?;
    ctx.map.visgroups.push(VisgroupDef {
        id: next_id,
        name: clean_name,
        color: color.unwrap_or_else(|| default_visgroup_color(next_id)),
    });
    ctx.map.vmf_extra.visgroups_raw = None;
    Ok(())
}

fn exec_visgroup_rename(
    ctx: &mut ExecContext<'_>,
    id: u32,
    name: &str,
) -> Result<(), CommandError> {
    let clean_name = validate_visgroup_name(name)?;
    let idx = require_visgroup_index(ctx.map, id)?;
    ctx.map.visgroups[idx].name = clean_name;
    ctx.map.vmf_extra.visgroups_raw = None;
    Ok(())
}

fn exec_visgroup_delete(ctx: &mut ExecContext<'_>, id: u32) -> Result<(), CommandError> {
    let idx = require_visgroup_index(ctx.map, id)?;
    ctx.map.visgroups.remove(idx);
    ctx.map.vmf_extra.visgroups_raw = None;
    let out = &mut ctx.outcome.modified_ids;
    for block in &mut ctx.map.blocks {
        strip_visgroup(&mut block.visgroup_ids, id, &block.id, out);
    }
    for entity in &mut ctx.map.entities {
        strip_visgroup(&mut entity.visgroup_ids, id, &entity.id, out);
        for block in &mut entity.blocks {
            strip_visgroup(&mut block.visgroup_ids, id, &block.id, out);
        }
    }
    Ok(())
}

fn strip_visgroup(ids: &mut Vec<u32>, id: u32, owner_id: &str, modified: &mut Vec<String>) {
    let before = ids.len();
    ids.retain(|&vg_id| vg_id != id);
    if ids.len() != before {
        push_unique_id(modified, owner_id.to_string());
    }
}

fn push_unique_copy<T: Ord + Copy>(out: &mut Vec<T>, seen: &mut BTreeSet<T>, items: Vec<T>) {
    for item in items {
        if seen.insert(item) {
            out.push(item);
        }
    }
}

fn exec_visgroup_assign(
    ctx: &mut ExecContext<'_>,
    id: u32,
    targets: &[String],
    assign: bool,
) -> Result<(), CommandError> {
    require_visgroup_index(ctx.map, id)?;
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "visgroup_op",
            message: "targets must be non-empty".to_string(),
            expected: VISGROUP_OP_EXPECTED,
        });
    }
    let (mut block_idx, mut entity_idx, mut ent_block_idx) = (Vec::new(), Vec::new(), Vec::new());
    let (mut seen_b, mut seen_e, mut seen_eb) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        push_unique_copy(&mut block_idx, &mut seen_b, sel.block_indices);
        push_unique_copy(&mut entity_idx, &mut seen_e, sel.entity_indices);
        push_unique_copy(&mut ent_block_idx, &mut seen_eb, sel.entity_blocks);
    }
    for bi in block_idx {
        let block = &mut ctx.map.blocks[bi];
        update_visgroup_ids(&mut block.visgroup_ids, id, assign);
        push_unique_id(&mut ctx.outcome.modified_ids, block.id.clone());
    }
    for ei in entity_idx {
        let entity = &mut ctx.map.entities[ei];
        update_visgroup_ids(&mut entity.visgroup_ids, id, assign);
        push_unique_id(&mut ctx.outcome.modified_ids, entity.id.clone());
    }
    for (ei, bi) in ent_block_idx {
        let block = &mut ctx.map.entities[ei].blocks[bi];
        update_visgroup_ids(&mut block.visgroup_ids, id, assign);
        push_unique_id(&mut ctx.outcome.modified_ids, block.id.clone());
    }
    Ok(())
}

fn update_visgroup_ids(ids: &mut Vec<u32>, id: u32, assign: bool) {
    if assign {
        ids.push(id);
        ids.sort_unstable();
        ids.dedup();
    } else {
        ids.retain(|&v| v != id);
    }
}

pub(crate) fn exec_set_cordon(
    ctx: &mut ExecContext<'_>,
    active: bool,
    min: Option<[f64; 3]>,
    max: Option<[f64; 3]>,
) -> Result<(), CommandError> {
    let min_v = min.map(|v| finite_vec3(v, "set_cordon")).transpose()?;
    let max_v = max.map(|v| finite_vec3(v, "set_cordon")).transpose()?;

    let (lo, hi) = match (min_v, max_v) {
        (Some(a), Some(b)) => (a.min(b), a.max(b)),
        (Some(a), None) => {
            let (_, prev_hi) = existing_or_default_cordon(ctx.map);
            (a.min(prev_hi), a.max(prev_hi))
        }
        (None, Some(b)) => {
            let (prev_lo, _) = existing_or_default_cordon(ctx.map);
            (prev_lo.min(b), prev_lo.max(b))
        }
        (None, None) => existing_or_default_cordon(ctx.map),
    };

    if (hi.x - lo.x) < MIN_CORDON_EXTENT
        || (hi.y - lo.y) < MIN_CORDON_EXTENT
        || (hi.z - lo.z) < MIN_CORDON_EXTENT
    {
        return Err(CommandError::InvalidArgument {
            command: "set_cordon",
            message: "cordon bounds must span at least 16.0 HU on X, Y, and Z".to_string(),
            expected: SET_CORDON_EXPECTED,
        });
    }

    ctx.map.vmf_extra.cordon_raw = Some(format!(
        "cordon\n{{\n\t\"mins\" \"({} {} {})\"\n\t\"maxs\" \"({} {} {})\"\n\t\"active\" \"{}\"\n}}",
        fmt_coord(lo.x),
        fmt_coord(lo.y),
        fmt_coord(lo.z),
        fmt_coord(hi.x),
        fmt_coord(hi.y),
        fmt_coord(hi.z),
        if active { "1" } else { "0" },
    ));
    ctx.map.vmf_extra.cordons_raw = None;
    push_unique_id(&mut ctx.outcome.modified_ids, "world".to_string());
    Ok(())
}

fn existing_or_default_cordon(map: &Map) -> (DVec3, DVec3) {
    let sources = [
        (map.vmf_extra.cordon_raw.as_deref(), true),
        (map.vmf_extra.cordons_raw.as_deref(), true),
        (map.vmf_extra.cordon_raw.as_deref(), false),
        (map.vmf_extra.cordons_raw.as_deref(), false),
    ];
    for (raw, require_active) in sources {
        if let Some(bounds) = raw.and_then(|s| parse_cordon_block(s, require_active)) {
            return bounds;
        }
    }
    (
        DVec3::from_array(DEFAULT_CORDON_MIN),
        DVec3::from_array(DEFAULT_CORDON_MAX),
    )
}

fn parse_cordon_block(raw: &str, require_active: bool) -> Option<(DVec3, DVec3)> {
    let (mut depth, mut root_active) = (0usize, None);
    let (mut root_mins, mut root_maxs) = (None, None);
    let (mut subs, mut cur) = (Vec::new(), None::<(bool, Option<DVec3>, Option<DVec3>)>);
    for line in raw.lines().map(str::trim) {
        if line == "{" {
            depth += 1;
            if depth == 2 {
                cur = Some((false, None, None));
            }
        } else if line == "}" {
            if depth == 2
                && let Some(sub) = cur.take()
            {
                subs.push(sub);
            }
            depth = depth.saturating_sub(1);
        } else if let Some((k, v)) = parse_quoted_pair(line) {
            if depth <= 1 {
                if k.eq_ignore_ascii_case("active") {
                    root_active = Some(v.trim() == "1");
                } else if k.eq_ignore_ascii_case("mins") {
                    root_mins = parse_paren_vec3(&v);
                } else if k.eq_ignore_ascii_case("maxs") {
                    root_maxs = parse_paren_vec3(&v);
                }
            } else if let Some(sub) = cur.as_mut() {
                if depth == 2 && k.eq_ignore_ascii_case("active") {
                    sub.0 = v.trim() == "1";
                } else if k.eq_ignore_ascii_case("mins") && sub.1.is_none() {
                    sub.1 = parse_paren_vec3(&v);
                } else if k.eq_ignore_ascii_case("maxs") && sub.2.is_none() {
                    sub.2 = parse_paren_vec3(&v);
                }
            }
        }
    }
    if !subs.is_empty() {
        return (!require_active || root_active.unwrap_or(true)).then(|| {
            subs.into_iter()
                .filter(|(a, _, _)| !require_active || *a)
                .find_map(|(_, lo, hi)| valid_cordon_pair(lo, hi))
        })?;
    }
    (!require_active || root_active.unwrap_or(false))
        .then(|| valid_cordon_pair(root_mins, root_maxs))?
}

fn valid_cordon_pair(mins: Option<DVec3>, maxs: Option<DVec3>) -> Option<(DVec3, DVec3)> {
    let (a, b) = (mins?, maxs?);
    let lo = a.min(b);
    let hi = a.max(b);
    ((hi.x - lo.x) >= MIN_CORDON_EXTENT
        && (hi.y - lo.y) >= MIN_CORDON_EXTENT
        && (hi.z - lo.z) >= MIN_CORDON_EXTENT)
        .then_some((lo, hi))
}

fn parse_quoted_pair(line: &str) -> Option<(String, String)> {
    let mut parts = Vec::with_capacity(2);
    let mut rest = line.trim();
    for _ in 0..2 {
        let start = rest.find('"')?;
        let after = &rest[start + 1..];
        let end = after.find('"')?;
        parts.push(after[..end].to_owned());
        rest = &after[end + 1..];
    }
    Some((parts.remove(0), parts.remove(0)))
}

fn parse_paren_vec3(raw: &str) -> Option<DVec3> {
    let cleaned = raw.trim().trim_start_matches('(').trim_end_matches(')');
    let mut nums = cleaned.split_whitespace();
    let x: f64 = nums.next()?.parse().ok()?;
    let y: f64 = nums.next()?.parse().ok()?;
    let z: f64 = nums.next()?.parse().ok()?;
    let v = DVec3::new(x, y, z);
    v.is_finite().then_some(v)
}

fn fmt_coord(v: f64) -> String {
    let cleaned = if v.abs() < 1e-9 { 0.0 } else { v };
    let s = format!("{cleaned:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}
