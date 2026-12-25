//! Helpers for `func_instance` resolution, `replace01`..`replace16` substitution, selection
//! centering, recursive instance copying on export, and wireframe preview edge extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use glam::DVec3;
use omni_map::{Aabb, Block, Entity, InstanceFixupStyle, Map};
use omni_source::read_vmf;

use crate::atomic::{atomic_write_bytes, canonicalize_for_compare};
use crate::error::SessionError;
use crate::session::Session;
use crate::storage::DEFAULT_GRID_SIZE;

pub(crate) const MAX_PREVIEW_EDGES: usize = 8_000;
pub(crate) const POINT_ENTITY_HALF_EXTENT: f64 = 8.0;
const EDGE_QUANT_SCALE: f64 = 16.0;

/// Extracts selected blocks/entities, computes their grid-snapped centroid pivot, and returns
/// copies centered around `DVec3::ZERO`.
pub(crate) fn extract_and_center_selection(
    session: &Session,
) -> Result<(Vec<Block>, Vec<Entity>, DVec3), SessionError> {
    let sel = session.selection_set();
    if sel.is_empty() {
        return Err(SessionError::InvalidConfig("selection is empty".to_owned()));
    }
    let map = session.map();
    let mut blocks: Vec<Block> = map
        .blocks
        .iter()
        .filter(|b| sel.contains(&b.id))
        .cloned()
        .collect();
    let mut entities: Vec<Entity> = map
        .entities
        .iter()
        .filter(|e| sel.contains(&e.id))
        .cloned()
        .collect();
    if blocks.is_empty() && entities.is_empty() {
        return Err(SessionError::InvalidConfig(
            "no selected blocks or entities found in current map".to_owned(),
        ));
    }

    let mut bounds: Option<Aabb> = None;
    for b in &blocks {
        if let Ok(aabb) = b.bounds() {
            bounds = Some(merge_aabb(bounds, aabb));
        }
    }
    for e in &entities {
        if !e.blocks.is_empty() {
            for b in &e.blocks {
                if let Ok(aabb) = b.bounds() {
                    bounds = Some(merge_aabb(bounds, aabb));
                }
            }
        } else if let Some(origin) = e.origin() {
            let pt = Aabb {
                min: origin,
                max: origin,
            };
            bounds = Some(merge_aabb(bounds, pt));
        }
    }

    let centroid = bounds.map_or(DVec3::ZERO, |b| (b.min + b.max) * 0.5);
    let raw_grid = session.metadata().grid_size;
    let grid = if raw_grid.is_finite() && raw_grid > 0.0 {
        raw_grid
    } else {
        DEFAULT_GRID_SIZE
    };
    let pivot = DVec3::new(
        normalize_zero((centroid.x / grid).round() * grid),
        normalize_zero((centroid.y / grid).round() * grid),
        normalize_zero((centroid.z / grid).round() * grid),
    );
    let neg_pivot = -pivot;
    for b in &mut blocks {
        b.translate(neg_pivot);
    }
    for e in &mut entities {
        e.translate(neg_pivot);
    }
    Ok((blocks, entities, pivot))
}

/// Recursively copies referenced relative `func_instance` `.vmf` files from `src_base` to
/// `dst_base` atomically (skipping absolute paths, escapes outside `src_base`, and cycles).
pub(crate) fn copy_referenced_instances(
    map: &Map,
    src_base: &Path,
    dst_base: &Path,
) -> Result<(), SessionError> {
    let src_canon = canonicalize_for_compare(src_base);
    let dst_canon = canonicalize_for_compare(dst_base);
    if src_canon == dst_canon {
        return Ok(());
    }
    let mut visited = BTreeSet::new();
    copy_instances_recursive(map, &src_canon, &src_canon, &dst_canon, &mut visited)
}

fn copy_instances_recursive(
    map: &Map,
    parent_dir: &Path,
    src_base: &Path,
    dst_base: &Path,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<(), SessionError> {
    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("func_instance") {
            continue;
        }
        let Some(raw_file) = get_prop_ci(&ent.properties, "file")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let src_canon = if Path::new(raw_file).is_absolute() {
            confined_existing_file(Path::new(raw_file), src_base, raw_file)?
        } else {
            let rel = normalize_rel_vmf_path(raw_file);
            let nested = parent_dir.join(&rel);
            let nested_canon = canonicalize_for_compare(&nested);
            if !nested_canon.starts_with(src_base) {
                return Err(SessionError::InvalidConfig(format!(
                    "func_instance path `{raw_file}` escapes base directory `{}`",
                    src_base.display()
                )));
            }
            if nested_canon.is_file() {
                nested_canon
            } else {
                confined_existing_file(&src_base.join(&rel), src_base, raw_file)?
            }
        };
        if !visited.insert(src_canon.clone()) {
            continue;
        }
        let dst_rel = src_canon.strip_prefix(src_base).map_err(|_| {
            SessionError::InvalidConfig(format!(
                "func_instance path `{raw_file}` escapes base directory `{}`",
                src_base.display()
            ))
        })?;
        let bytes = fs::read(&src_canon)
            .map_err(|e| SessionError::io(format!("read instance `{}`", src_canon.display()), e))?;
        atomic_write_bytes(&dst_base.join(dst_rel), &bytes)?;
        let nested_map = read_vmf(&src_canon)?;
        let next_parent = src_canon.parent().unwrap_or(src_base);
        copy_instances_recursive(&nested_map, next_parent, src_base, dst_base, visited)?;
    }
    Ok(())
}

/// Sanitizes a user-facing name into a portable lowercase filename stem.
pub(crate) fn slugify_filename(name: &str, fallback: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '-' {
            slug.push(lower);
            prev_sep = false;
        } else if !prev_sep && !slug.is_empty() {
            slug.push('_');
            prev_sep = true;
        }
    }
    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    let base = if trimmed.is_empty() {
        fallback
    } else {
        trimmed
    };
    if is_windows_reserved_stem(base) {
        format!("{base}_item")
    } else {
        base.to_owned()
    }
}

fn is_windows_reserved_stem(stem: &str) -> bool {
    matches!(
        stem,
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

pub(crate) fn allocate_unique_vmf_path(dir: &Path, slug: &str) -> PathBuf {
    let first = dir.join(format!("{slug}.vmf"));
    if !first.exists() {
        return first;
    }
    for n in 2.. {
        let cand = dir.join(format!("{slug}_{n}.vmf"));
        if !cand.exists() {
            return cand;
        }
    }
    unreachable!("unbounded counter always finds unused filename")
}

pub(crate) fn normalize_rel_vmf_path(raw: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for part in raw.split(['/', '\\']) {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            out.push(Component::ParentDir);
        } else {
            out.push(part);
        }
    }
    out
}

pub(crate) fn confined_existing_file(
    path: &Path,
    base_canon: &Path,
    raw_file: &str,
) -> Result<PathBuf, SessionError> {
    let canon = canonicalize_for_compare(path);
    if !canon.starts_with(base_canon) {
        return Err(SessionError::InvalidConfig(format!(
            "func_instance path `{raw_file}` escapes base directory `{}`",
            base_canon.display()
        )));
    }
    if !canon.is_file() {
        return Err(SessionError::InvalidConfig(format!(
            "func_instance file `{raw_file}` not found at `{}`",
            canon.display()
        )));
    }
    Ok(canon)
}

pub(crate) fn find_func_instance<'a>(
    map: &'a Map,
    id_or_name: &str,
) -> Result<&'a Entity, SessionError> {
    let needle = id_or_name.trim();
    let entity = map
        .entities
        .iter()
        .find(|e| e.id == needle)
        .or_else(|| {
            map.entities.iter().find(|e| {
                e.name.as_deref() == Some(needle)
                    || get_prop_ci(&e.properties, "targetname")
                        .is_some_and(|tn| tn.eq_ignore_ascii_case(needle))
            })
        })
        .ok_or_else(|| {
            SessionError::InvalidConfig(format!("func_instance `{needle}` not found"))
        })?;
    if !entity.classname.eq_ignore_ascii_case("func_instance") {
        return Err(SessionError::InvalidConfig(format!(
            "entity `{}` is `{}`, expected `func_instance`",
            entity.id, entity.classname
        )));
    }
    Ok(entity)
}

pub(crate) fn instance_transform_params(
    entity: &Entity,
) -> (DVec3, DVec3, Option<String>, InstanceFixupStyle) {
    let origin = entity.origin().unwrap_or(DVec3::ZERO);
    let angles = get_prop_ci(&entity.properties, "angles")
        .map(parse_angles_deg)
        .unwrap_or(DVec3::ZERO);
    let prefix = get_prop_ci(&entity.properties, "targetname")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            entity
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .map(str::to_owned);
    let style = get_prop_ci(&entity.properties, "fixup_style")
        .or_else(|| get_prop_ci(&entity.properties, "fixupstyle"))
        .map(InstanceFixupStyle::from_vmf_value)
        .unwrap_or(InstanceFixupStyle::Prefix);
    (origin, angles, prefix, style)
}

fn parse_angles_deg(raw: &str) -> DVec3 {
    let mut vals = [0.0f64; 3];
    for (slot, tok) in vals.iter_mut().zip(raw.split_whitespace()) {
        if let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
        {
            *slot = v;
        }
    }
    DVec3::from_array(vals)
}

pub(crate) fn extract_replace_vars(props: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (k, v) in props {
        let lower = k.to_ascii_lowercase();
        let Some(suffix) = lower.strip_prefix("replace") else {
            continue;
        };
        if suffix.len() != 2 || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(slot) = suffix.parse::<u8>() else {
            continue;
        };
        if !(1..=16).contains(&slot) {
            continue;
        }
        let mut parts = v.trim().splitn(2, char::is_whitespace);
        let Some(var) = parts.next().filter(|s| s.starts_with('$') && s.len() > 1) else {
            continue;
        };
        let repl = parts.next().unwrap_or("").trim_start();
        out.push((var.to_owned(), repl.to_owned()));
    }
    // Apply longer variable names first so `$door` never corrupts `$door_speed`.
    out.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    out
}

pub(crate) fn apply_replace_vars(entities: &mut [Entity], replacements: &[(String, String)]) {
    for ent in entities {
        if let Some(name) = &mut ent.name {
            for (var, repl) in replacements {
                if name.contains(var.as_str()) {
                    *name = name.replace(var.as_str(), repl);
                }
            }
        }
        for (k, val) in &mut ent.properties {
            if k.to_ascii_lowercase().starts_with("replace") {
                continue;
            }
            for (var, repl) in replacements {
                if val.contains(var.as_str()) {
                    *val = val.replace(var.as_str(), repl);
                }
            }
        }
        for conn in &mut ent.connections {
            for (var, repl) in replacements {
                if conn.target.contains(var.as_str()) {
                    conn.target = conn.target.replace(var.as_str(), repl);
                }
                if conn.parameter.contains(var.as_str()) {
                    conn.parameter = conn.parameter.replace(var.as_str(), repl);
                }
            }
        }
    }
}

pub(crate) fn push_block_edges(block: &Block, out: &mut Vec<([f64; 3], [f64; 3])>) {
    let Ok(recon) = block.reconstruct() else {
        return;
    };
    let mut seen = BTreeSet::new();
    for face in &recon.faces {
        let len = face.vertices.len();
        if len < 2 {
            continue;
        }
        for i in 0..len {
            if out.len() >= MAX_PREVIEW_EDGES {
                return;
            }
            let a = face.vertices[i];
            let b = face.vertices[(i + 1) % len];
            let ka = quantize_pt(a);
            let kb = quantize_pt(b);
            let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
            if seen.insert(key) {
                out.push((a.to_array(), b.to_array()));
            }
        }
    }
}

pub(crate) fn push_box_edges(center: DVec3, half: f64, out: &mut Vec<([f64; 3], [f64; 3])>) {
    let [cx, cy, cz] = center.to_array();
    let corners = [
        [cx - half, cy - half, cz - half],
        [cx + half, cy - half, cz - half],
        [cx + half, cy + half, cz - half],
        [cx - half, cy + half, cz - half],
        [cx - half, cy - half, cz + half],
        [cx + half, cy - half, cz + half],
        [cx + half, cy + half, cz + half],
        [cx - half, cy + half, cz + half],
    ];
    const PAIRS: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in PAIRS {
        if out.len() >= MAX_PREVIEW_EDGES {
            return;
        }
        out.push((corners[a], corners[b]));
    }
}

fn quantize_pt(v: DVec3) -> (i64, i64, i64) {
    (
        (v.x * EDGE_QUANT_SCALE).round() as i64,
        (v.y * EDGE_QUANT_SCALE).round() as i64,
        (v.z * EDGE_QUANT_SCALE).round() as i64,
    )
}

fn merge_aabb(acc: Option<Aabb>, next: Aabb) -> Aabb {
    match acc {
        Some(cur) => Aabb {
            min: cur.min.min(next.min),
            max: cur.max.max(next.max),
        },
        None => next,
    }
}

pub(crate) fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, want: &str) -> Option<&'a str> {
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

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}
