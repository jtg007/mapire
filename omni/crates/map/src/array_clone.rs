//! Deterministic Catmull-Rom spline sampling, numbered naming, and VMF instance subtree transforms.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::model::{Block, Entity};

const MIN_TANGENT_SQ: f64 = 1e-12;
const ANGLE_EPS_DEG: f64 = 1e-9;

/// VMF `func_instance` `fixupstyle` modes controlling how entity names are prefixed or suffixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceFixupStyle {
    Prefix,
    Suffix,
    None,
}

impl InstanceFixupStyle {
    /// Parses a Source VMF `fixupstyle` string (`"0"` = `Prefix`, `"1"` = `Suffix`, `"2"` = `None`).
    pub fn from_vmf_value(raw: &str) -> Self {
        match raw.trim() {
            "1" => Self::Suffix,
            "2" => Self::None,
            _ => Self::Prefix,
        }
    }

    /// Formats this fixup style as its Source VMF `fixupstyle` string value.
    pub fn to_vmf_value(self) -> &'static str {
        match self {
            Self::Prefix => "0",
            Self::Suffix => "1",
            Self::None => "2",
        }
    }
}

/// Evaluates a uniform Catmull-Rom spline across 2+ finite control points at clamped `t` in `[0, 1]`.
/// Returns `(position, unit_tangent, yaw_deg)` where `yaw_deg` is computed via `glam`/`libm`.
pub fn sample_catmull_rom_frame(
    control_points: &[[f64; 3]],
    t: f64,
) -> Option<(DVec3, DVec3, f64)> {
    if control_points.len() < 2 || !t.is_finite() {
        return None;
    }
    let pts: Vec<DVec3> = control_points
        .iter()
        .map(|&raw| DVec3::from_array(raw))
        .collect();
    if pts.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let seg_count = pts.len() - 1;
    let scaled = t.clamp(0.0, 1.0) * (seg_count as f64);
    let seg = (scaled.floor() as usize).min(seg_count - 1);
    let u = (scaled - seg as f64).clamp(0.0, 1.0);
    let (u2, u3) = (u * u, u * u * u);

    let (p1, p2) = (pts[seg], pts[seg + 1]);
    let p0 = if seg == 0 {
        p1 * 2.0 - p2
    } else {
        pts[seg - 1]
    };
    let p3 = if seg + 2 >= pts.len() {
        p2 * 2.0 - p1
    } else {
        pts[seg + 2]
    };

    let c0 = 2.0 * p1;
    let c1 = -p0 + p2;
    let c2 = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3;
    let c3 = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    let pos = 0.5 * (c0 + c1 * u + c2 * u2 + c3 * u3);
    let raw_deriv = 0.5 * (c1 + 2.0 * c2 * u + 3.0 * c3 * u2);
    let dir = if raw_deriv.length_squared() > MIN_TANGENT_SQ {
        raw_deriv
    } else {
        p2 - p1
    };
    if dir.length_squared() <= MIN_TANGENT_SQ {
        return None;
    }
    let tangent = dir.normalize();
    let horiz_sq = tangent.x * tangent.x + tangent.y * tangent.y;
    let raw_yaw = if horiz_sq > MIN_TANGENT_SQ {
        DVec2::new(tangent.x, tangent.y).to_angle().to_degrees()
    } else {
        0.0
    };
    Some((pos, tangent, if raw_yaw == 0.0 { 0.0 } else { raw_yaw }))
}

/// Generates the next unique numbered name avoiding case-insensitive collisions with `used_lower`.
/// Trailing ASCII digits preserve zero-padding width (`turret_01` + 1 -> `turret_02`).
pub fn next_numbered_name(base: &str, copy_index: usize, used_lower: &BTreeSet<String>) -> String {
    let trimmed = base.trim();
    if trimmed.is_empty() {
        return first_unused_suffix("copy_", copy_index.max(1) as u128, 1, used_lower);
    }
    let digit_count = trimmed.bytes().rev().take_while(u8::is_ascii_digit).count();
    if digit_count > 0 {
        let (prefix, digits) = trimmed.split_at(trimmed.len() - digit_count);
        if let Ok(base_num) = digits.parse::<u128>() {
            return first_unused_suffix(
                prefix,
                base_num.saturating_add(copy_index as u128),
                digits.len(),
                used_lower,
            );
        }
    }
    if copy_index == 0 && !used_lower.contains(&trimmed.to_ascii_lowercase()) {
        return trimmed.to_owned();
    }
    let sep = if trimmed.ends_with('_') { "" } else { "_" };
    let stem = format!("{trimmed}{sep}");
    first_unused_suffix(&stem, copy_index.max(1) as u128, 1, used_lower)
}

fn first_unused_suffix(
    prefix: &str,
    start: u128,
    width: usize,
    used_lower: &BTreeSet<String>,
) -> String {
    let mut n = start;
    loop {
        let cand = format!("{prefix}{n:0width$}");
        if !used_lower.contains(&cand.to_ascii_lowercase()) {
            return cand;
        }
        match n.checked_add(1) {
            Some(inc) => n = inc,
            None => return format!("{prefix}overflow"),
        }
    }
}

/// Applies Source `func_instance` name fixup rules, skipping empty or `!`-special targetnames.
pub fn fixup_instance_name(prefix: &str, name: &str, style: InstanceFixupStyle) -> String {
    let (p, n) = (prefix.trim(), name.trim());
    if p.is_empty() || n.is_empty() || n.starts_with('!') || style == InstanceFixupStyle::None {
        return name.to_owned();
    }
    match style {
        InstanceFixupStyle::Prefix => format!("{p}-{n}"),
        InstanceFixupStyle::Suffix => format!("{n}-{p}"),
        InstanceFixupStyle::None => name.to_owned(),
    }
}

/// Rotates a block/entity subtree by Source Euler `angles_deg` (`[pitch, yaw, roll]`) around
/// the origin, translates by `origin`, and optionally applies instance name fixup.
pub fn transform_subtree(
    blocks: &[Block],
    entities: &[Entity],
    origin: DVec3,
    angles_deg: DVec3,
    fixup_prefix: Option<&str>,
    fixup_style: InstanceFixupStyle,
) -> (Vec<Block>, Vec<Entity>) {
    let mut out_blocks = blocks.to_vec();
    let mut out_entities = entities.to_vec();

    if angles_deg.is_finite() {
        let [pitch, yaw, roll] = angles_deg.to_array();
        for b in &mut out_blocks {
            for (axis, deg) in [(DVec3::X, roll), (DVec3::Y, pitch), (DVec3::Z, yaw)] {
                if deg.abs() > ANGLE_EPS_DEG {
                    let _ = b.rotate_around(DVec3::ZERO, axis, deg);
                }
            }
        }
        for e in &mut out_entities {
            if roll.abs() > ANGLE_EPS_DEG {
                let _ = e.rotate_around_axis(DVec3::ZERO, DVec3::X, roll);
            }
            if pitch.abs() > ANGLE_EPS_DEG {
                let _ = e.rotate_around_axis(DVec3::ZERO, DVec3::Y, pitch);
            }
            if yaw.abs() > ANGLE_EPS_DEG {
                let _ = e.rotate_around(DVec3::ZERO, yaw);
            }
        }
    }
    if origin.is_finite() && origin.length_squared() > 0.0 {
        for b in &mut out_blocks {
            b.translate(origin);
        }
        for e in &mut out_entities {
            e.translate(origin);
        }
    }
    if let Some(prefix) = fixup_prefix.map(str::trim).filter(|p| !p.is_empty())
        && fixup_style != InstanceFixupStyle::None
    {
        apply_instance_fixup(&mut out_entities, prefix, fixup_style);
    }
    (out_blocks, out_entities)
}

fn apply_instance_fixup(entities: &mut [Entity], prefix: &str, style: InstanceFixupStyle) {
    let mut rename_map = BTreeMap::new();
    for ent in entities.iter() {
        if let Some(raw) = get_prop_ci(&ent.properties, "targetname").map(str::trim)
            && !raw.is_empty()
            && !raw.starts_with('!')
        {
            rename_map
                .entry(raw.to_ascii_lowercase())
                .or_insert_with(|| fixup_instance_name(prefix, raw, style));
        }
    }
    if rename_map.is_empty() {
        return;
    }
    for ent in entities.iter_mut() {
        if let Some(old_tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            && let Some(new_tn) = rename_map.get(&old_tn.to_ascii_lowercase())
        {
            set_prop_ci(&mut ent.properties, "targetname", new_tn.clone());
            if ent
                .name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(&old_tn))
            {
                ent.name = Some(new_tn.clone());
            }
        }
        for key in ["parentname", "target"] {
            if let Some(val) = get_prop_ci(&ent.properties, key)
                && let Some(mapped) = rename_map.get(&val.trim().to_ascii_lowercase())
            {
                set_prop_ci(&mut ent.properties, key, mapped.clone());
            }
        }
        for conn in &mut ent.connections {
            if let Some(mapped) = rename_map.get(&conn.target.trim().to_ascii_lowercase()) {
                conn.target = mapped.clone();
            }
        }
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
