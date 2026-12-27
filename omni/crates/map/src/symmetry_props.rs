//! Empires 2.39 faction-swapping helpers and right-handed `info_overlay` basis reflection
//! supporting [`crate::symmetry`] (`Paket 6.2`).

use std::collections::BTreeMap;

use glam::DVec3;

use crate::model::format_origin;
use crate::overlay_frame::transform_overlay_basis;
use crate::symmetry::{SymmetryMode, symmetry_linear_mat, transform_point_xy};

/// Swaps Empires faction classname tokens (`_imp_` <-> `_nf_`, `_imp` <-> `_nf`).
pub fn swap_empires_faction_classname(classname: &str) -> String {
    let parts: Vec<&str> = classname.split('_').collect();
    if parts.len() < 2 {
        return classname.to_owned();
    }
    let mut out = String::with_capacity(classname.len() + 2);
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push('_');
        }
        if i > 0 && part.eq_ignore_ascii_case("imp") {
            out.push_str(&match_case(part, "nf"));
        } else if i > 0 && part.eq_ignore_ascii_case("nf") {
            out.push_str(&match_case(part, "imp"));
        } else {
            out.push_str(part);
        }
    }
    out
}

/// Swaps Empires faction model paths (`models/imperial/` <-> `models/nf/`, `/imp_` <-> `/nf_`).
pub fn swap_empires_faction_model(model: &str) -> String {
    let bytes = model.as_bytes();
    let lower: Vec<u8> = bytes.iter().map(u8::to_ascii_lowercase).collect();
    let mut out = String::with_capacity(model.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if let Some((adv, repl)) = match_model_token(&lower, i) {
            out.push_str(repl);
            i += adv;
        } else {
            let ch = model[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Swaps `_`-delimited faction tokens (`be_`/`nf_`/`imp_`, `_be_`/`_nf_`/`_imp_`, `_be`/`_nf`/`_imp`).
pub fn swap_targetname_faction_token(name: &str) -> String {
    let parts: Vec<&str> = name.split('_').collect();
    if parts.len() < 2 {
        return name.to_owned();
    }
    let mut out = String::with_capacity(name.len() + 2);
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push('_');
        }
        let repl = if part.eq_ignore_ascii_case("be") || part.eq_ignore_ascii_case("imp") {
            Some("nf")
        } else if part.eq_ignore_ascii_case("nf") {
            Some("be")
        } else {
            None
        };
        if let Some(target) = repl {
            out.push_str(&match_case(part, target));
        } else {
            out.push_str(part);
        }
    }
    out
}

/// Swaps Empires 2.39 faction-specific entity keyvalues in a cloned property map.
pub fn swap_empires_faction_properties(
    classname: &str,
    props: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut out = props.clone();
    let cls = classname.trim().to_ascii_lowercase();
    match cls.as_str() {
        "emp_cap_point" => {
            swap_value_ci(&mut out, "teamOwner", "1", "2");
            for (nf, be) in [
                ("canNFCap", "canImpCap"),
                ("playersRequiredNF", "playersRequiredImp"),
                ("resToGiveNF", "resToGiveImp"),
                ("reinfToTakeNF", "reinfToTakeImp"),
            ] {
                swap_key_pair_ci(&mut out, nf, be);
            }
        }
        "emp_eng_restrict" => swap_key_pair_ci(&mut out, "restrictImp", "restrictNF"),
        "emp_infantry_restrict" => swap_key_pair_ci(&mut out, "allowBE", "allowNF"),
        "emp_vehicle_repair_brush" | "emp_vehicle_spawn_brush" => {
            swap_key_pair_ci(&mut out, "BEEnabled", "NFEnabled");
        }
        "emp_eng_map_model" => swap_value_ci(&mut out, "initialOwner", "2", "3"),
        "emp_tutorial_bot_spawner" => swap_value_ci(&mut out, "team", "2", "3"),
        "emp_vehicle_preset" => {
            swap_value_ci(&mut out, "teamNumber", "2", "3");
            swap_vehicle_preset_chassis(&mut out);
        }
        "func_nav_avoid" | "func_nav_prefer" => swap_value_ci(&mut out, "team", "2", "3"),
        "func_nav_blocker" => swap_value_ci(&mut out, "teamToBlock", "2", "3"),
        "trigger_hurt" => {
            if let Some(key) = find_key_ci(&out, "spawnflags")
                && let Ok(flags) = out[&key].trim().parse::<u32>()
            {
                let swapped = (flags & !(8192 | 16384))
                    | if flags & 8192 != 0 { 16384 } else { 0 }
                    | if flags & 16384 != 0 { 8192 } else { 0 };
                out.insert(key, swapped.to_string());
            }
        }
        _ if cls.starts_with("emp_logic_") => swap_value_ci(&mut out, "TeamNum", "2", "3"),
        _ if cls.starts_with("emp_team_") => swap_value_ci(&mut out, "team", "2", "3"),
        _ => {}
    }
    out
}

/// Reflects/rotates `info_overlay` basis vectors and `uv0..uv3` coordinates and clears stale `sides`.
///
/// Preserves right-handed local frame orientation (`(BasisU x BasisV) . BasisNormal >= 0`) across
/// improper reflections regardless of wall normal direction by negating `BasisV` and `uv*.y`.
pub fn transform_info_overlay_properties(
    props: &BTreeMap<String, String>,
    origin: DVec3,
    mode: SymmetryMode,
    center_xy: [f64; 2],
) -> BTreeMap<String, String> {
    let mut out = props.clone();
    let basis_key = find_key_ci(&out, "BasisOrigin").unwrap_or_else(|| "BasisOrigin".to_owned());
    let base_pt = out
        .get(&basis_key)
        .and_then(|v| parse_vec3_exact(v))
        .unwrap_or(origin);
    let txy = transform_point_xy([base_pt.x, base_pt.y], mode, center_xy);
    out.insert(
        basis_key,
        format_origin(DVec3::new(txy[0], txy[1], base_pt.z)),
    );

    let sym = symmetry_linear_mat(mode);
    transform_overlay_basis(&mut out, |p| p, |v| sym * v);
    let sides_key = find_key_ci(&out, "sides").unwrap_or_else(|| "sides".to_owned());
    out.insert(sides_key, String::new());
    out
}

pub(crate) fn faction_props_match(
    cls: &str,
    expected: &BTreeMap<String, String>,
    actual: &BTreeMap<String, String>,
) -> bool {
    let keys: &[&str] = match cls {
        "emp_cap_point" => &["teamOwner", "canNFCap", "canImpCap"],
        "emp_eng_restrict" => &["restrictImp", "restrictNF"],
        "emp_infantry_restrict" => &["allowBE", "allowNF"],
        "emp_vehicle_repair_brush" | "emp_vehicle_spawn_brush" => &["BEEnabled", "NFEnabled"],
        "emp_eng_map_model" => &["initialOwner"],
        "emp_tutorial_bot_spawner" => &["team"],
        "emp_vehicle_preset" => &["teamNumber", "chassisType"],
        "func_nav_avoid" | "func_nav_prefer" => &["team"],
        "func_nav_blocker" => &["teamToBlock"],
        "trigger_hurt" => &["spawnflags"],
        _ if cls.starts_with("emp_logic_") => &["TeamNum"],
        _ if cls.starts_with("emp_team_") => &["team"],
        _ => &[],
    };
    keys.iter().all(
        |&k| match (find_key_ci(expected, k), find_key_ci(actual, k)) {
            (Some(a), Some(b)) => expected[&a].trim() == actual[&b].trim(),
            (None, None) => true,
            _ => false,
        },
    )
}

pub(crate) fn parse_vec3_lenient(raw: &str) -> Option<DVec3> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut vals = [0.0f64; 3];
    for (slot, part) in vals.iter_mut().zip(parts) {
        *slot = part.parse().ok()?;
    }
    let v = DVec3::from_array(vals);
    v.is_finite().then_some(v)
}

fn swap_vehicle_preset_chassis(map: &mut BTreeMap<String, String>) {
    // FGD `chassisType`: 0..=6 (NF) <-> 8..=14 (BE); 7 (NF Falcon Aircraft) has no BE twin.
    if let Some(key) = find_key_ci(map, "chassisType")
        && let Ok(val) = map[&key].trim().parse::<i32>()
    {
        let swapped = match val {
            0..=6 => val + 8,
            8..=14 => val - 8,
            _ => val,
        };
        map.insert(key, swapped.to_string());
    }
}

fn match_model_token(lower: &[u8], i: usize) -> Option<(usize, &'static str)> {
    let rest = &lower[i..];
    let is_sep = |b: u8| b == b'/' || b == b'\\';
    if i > 0 && is_sep(lower[i - 1]) {
        if rest.starts_with(b"imperial") && rest.get(8).is_some_and(|&b| is_sep(b)) {
            return Some((8, "nf"));
        }
        if rest.starts_with(b"nf") && rest.get(2).is_some_and(|&b| is_sep(b)) {
            return Some((2, "imperial"));
        }
        if rest.starts_with(b"imp_") {
            return Some((4, "nf_"));
        }
        if rest.starts_with(b"nf_") {
            return Some((3, "imp_"));
        }
    }
    None
}

fn match_case(orig: &str, lower_repl: &str) -> String {
    if orig
        .chars()
        .all(|c| !c.is_ascii_alphabetic() || c.is_ascii_uppercase())
    {
        lower_repl.to_ascii_uppercase()
    } else if orig.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
        let mut ch = lower_repl.chars();
        ch.next()
            .map(|first| first.to_ascii_uppercase().to_string() + ch.as_str())
            .unwrap_or_default()
    } else {
        lower_repl.to_owned()
    }
}

pub(crate) fn find_key_ci(map: &BTreeMap<String, String>, target: &str) -> Option<String> {
    map.keys().find(|k| k.eq_ignore_ascii_case(target)).cloned()
}

fn swap_value_ci(map: &mut BTreeMap<String, String>, key: &str, a: &str, b: &str) {
    if let Some(k) = find_key_ci(map, key) {
        let trimmed = map[&k].trim();
        if trimmed == a {
            map.insert(k, b.to_owned());
        } else if trimmed == b {
            map.insert(k, a.to_owned());
        }
    }
}

fn swap_key_pair_ci(map: &mut BTreeMap<String, String>, a: &str, b: &str) {
    match (find_key_ci(map, a), find_key_ci(map, b)) {
        (Some(ka), Some(kb)) => {
            let va = map.get(&ka).cloned().unwrap_or_default();
            let vb = map.insert(kb, va).unwrap_or_default();
            map.insert(ka, vb);
        }
        (Some(ka), None) => {
            if let Some(v) = map.remove(&ka) {
                map.insert(b.to_owned(), v);
            }
        }
        (None, Some(kb)) => {
            if let Some(v) = map.remove(&kb) {
                map.insert(a.to_owned(), v);
            }
        }
        (None, None) => {}
    }
}

fn parse_vec3_exact(raw: &str) -> Option<DVec3> {
    let mut it = raw.split_whitespace();
    let v = DVec3::new(
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
    );
    (it.next().is_none() && v.is_finite()).then_some(v)
}
