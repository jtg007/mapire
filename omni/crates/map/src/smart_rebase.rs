//! Pure-domain map-wide Smart Rebase (`Paket 7.3`).
//!
//! Shifts world blocks (solids + displacements with Valve220 texture lock), entities (`origin`,
//! `info_overlay.BasisOrigin`, owned blocks + displacements), Hammer/Hammer++ `cordon`/`cordons`
//! (`min`/`max`, `mins`/`maxs`), and Hammer `cameras` (`position`/`look`) in `vmf_extra`.

use std::collections::BTreeMap;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::face_uv::translate_block_with_texture_lock;
use crate::model::{Block, Entity, Map, format_origin};

const MIN_SPAN_EPS: f64 = 1e-6;
const ZERO_EPS: f64 = 1e-9;

/// Target shift specification for [`compute_rebase_delta`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RebaseTargetMode {
    Delta([f64; 3]),
    CenterToOrigin { snap_grid_hu: f64, keep_z: bool },
    NormalizeToLimit { max_abs_hu: f64, snap_grid_hu: f64 },
}

/// Summary returned by [`apply_smart_rebase_to_map`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebasePlan {
    pub delta_hu: [f64; 3],
    pub blocks_shifted: usize,
    pub displacements_shifted: usize,
    pub entities_shifted: usize,
    pub overlays_shifted: usize,
    pub cordons_shifted: usize,
    pub vmf_cameras_shifted: usize,
    pub before_bounds: Option<([f64; 3], [f64; 3])>,
    pub after_bounds: Option<([f64; 3], [f64; 3])>,
}

/// Computes full bounds covering world blocks (including displacements), entity blocks, and origins.
pub fn map_full_bounds(map: &Map) -> Option<([f64; 3], [f64; 3])> {
    let (mut mn, mut mx, mut any) = (
        DVec3::splat(f64::INFINITY),
        DVec3::splat(f64::NEG_INFINITY),
        false,
    );
    for blk in &map.blocks {
        extend_block_bounds(blk, &mut mn, &mut mx, &mut any);
    }
    for ent in &map.entities {
        if let Some(o) = ent.origin() {
            extend_point(&mut mn, &mut mx, &mut any, o);
        }
        if let Some(b) = prop_ci_vec3(&ent.properties, "BasisOrigin") {
            extend_point(&mut mn, &mut mx, &mut any, b);
        }
        for blk in &ent.blocks {
            extend_block_bounds(blk, &mut mn, &mut mx, &mut any);
        }
    }
    (any && mn.is_finite() && mx.is_finite()).then_some((mn.to_array(), mx.to_array()))
}

/// Computes a finite, optionally grid-snapped rebase delta `[dx, dy, dz]` in Hammer Units.
pub fn compute_rebase_delta(map: &Map, mode: RebaseTargetMode) -> Result<[f64; 3], String> {
    match mode {
        RebaseTargetMode::Delta(d) => ensure_finite(d).map(|_| clean_arr(d)),
        RebaseTargetMode::CenterToOrigin {
            snap_grid_hu,
            keep_z,
        } => {
            validate_grid(snap_grid_hu)?;
            let (mn, mx) = map_full_bounds(map)
                .ok_or_else(|| "Map has no geometry or entity origins to rebase.".to_owned())?;
            let delta = [
                snap_coord(-0.5 * (mn[0] + mx[0]), snap_grid_hu),
                snap_coord(-0.5 * (mn[1] + mx[1]), snap_grid_hu),
                if keep_z {
                    0.0
                } else {
                    snap_coord(-0.5 * (mn[2] + mx[2]), snap_grid_hu)
                },
            ];
            ensure_finite(delta).map(|_| clean_arr(delta))
        }
        RebaseTargetMode::NormalizeToLimit {
            max_abs_hu,
            snap_grid_hu,
        } => {
            if !max_abs_hu.is_finite() || max_abs_hu <= 0.0 {
                return Err("max_abs_hu must be finite and positive.".to_owned());
            }
            validate_grid(snap_grid_hu)?;
            let (mn, mx) = map_full_bounds(map)
                .ok_or_else(|| "Map has no geometry or entity origins to rebase.".to_owned())?;
            let mut delta = [0.0; 3];
            for i in 0..3 {
                let span = mx[i] - mn[i];
                if span > 2.0 * max_abs_hu + MIN_SPAN_EPS {
                    return Err(format!(
                        "Map span on axis {i} ({span:.1} HU) exceeds 2 * {max_abs_hu:.1} HU."
                    ));
                }
                if mn[i] >= -max_abs_hu && mx[i] <= max_abs_hu {
                    continue;
                }
                let raw = -0.5 * (mn[i] + mx[i]);
                let snapped = snap_coord(raw, snap_grid_hu);
                let fits = |d: f64| mn[i] + d >= -max_abs_hu && mx[i] + d <= max_abs_hu;
                delta[i] = if fits(snapped) {
                    snapped
                } else if snap_grid_hu > 0.0 {
                    let lo = ((-max_abs_hu - mn[i]) / snap_grid_hu).ceil() * snap_grid_hu;
                    let hi = ((max_abs_hu - mx[i]) / snap_grid_hu).floor() * snap_grid_hu;
                    if lo <= hi { raw.clamp(lo, hi) } else { raw }
                } else {
                    raw
                };
            }
            ensure_finite(delta).map(|_| clean_arr(delta))
        }
    }
}

/// Computes a read-only [`RebasePlan`] without cloning or mutating `map`.
pub fn preview_smart_rebase_readonly(
    map: &Map,
    mode: RebaseTargetMode,
) -> Result<RebasePlan, String> {
    let clean_delta = compute_rebase_delta(map, mode)?;
    let delta = DVec3::from_array(clean_delta);
    let before_bounds = map_full_bounds(map);
    if delta.length_squared() < 1e-18 {
        return Ok(RebasePlan {
            delta_hu: [0.0; 3],
            blocks_shifted: 0,
            displacements_shifted: 0,
            entities_shifted: 0,
            overlays_shifted: 0,
            cordons_shifted: 0,
            vmf_cameras_shifted: 0,
            before_bounds,
            after_bounds: before_bounds,
        });
    }

    let (mut blocks_shifted, mut displacements_shifted) = (0usize, 0usize);
    let (mut entities_shifted, mut overlays_shifted) = (0usize, 0usize);
    for block in &map.blocks {
        displacements_shifted += block
            .faces
            .iter()
            .filter(|f| f.displacement.is_some())
            .count();
        blocks_shifted += 1;
    }
    for ent in &map.entities {
        let is_overlay = ent.classname.trim().eq_ignore_ascii_case("info_overlay");
        let mut moved = prop_ci_vec3(&ent.properties, "origin").is_some();
        moved |= prop_ci_vec3(&ent.properties, "BasisOrigin").is_some();
        for block in &ent.blocks {
            displacements_shifted += block
                .faces
                .iter()
                .filter(|f| f.displacement.is_some())
                .count();
            blocks_shifted += 1;
            moved = true;
        }
        if moved {
            entities_shifted += 1;
            overlays_shifted += usize::from(is_overlay);
        }
    }

    let mut cordons_shifted = 0usize;
    for slot in [&map.vmf_extra.cordon_raw, &map.vmf_extra.cordons_raw] {
        if let Some(raw) = slot.as_deref() {
            cordons_shifted += shift_vmf_raw_blocks(raw, &["min", "max", "mins", "maxs"], delta).1;
        }
    }
    let vmf_cameras_shifted = map.vmf_extra.cameras_raw.as_deref().map_or(0, |raw| {
        shift_vmf_raw_blocks(raw, &["position", "look"], delta).1
    });

    let after_bounds = before_bounds.map(|(mn, mx)| {
        (
            (DVec3::from_array(mn) + delta).to_array(),
            (DVec3::from_array(mx) + delta).to_array(),
        )
    });
    Ok(RebasePlan {
        delta_hu: clean_delta,
        blocks_shifted,
        displacements_shifted,
        entities_shifted,
        overlays_shifted,
        cordons_shifted,
        vmf_cameras_shifted,
        before_bounds,
        after_bounds,
    })
}

/// Applies a finite Hammer-Unit shift across world blocks, entities, overlays, displacements,
/// Hammer `cordon`/`cordons`, and Hammer `cameras` synchronously.
pub fn apply_smart_rebase_to_map(map: &mut Map, delta_hu: [f64; 3]) -> Result<RebasePlan, String> {
    ensure_finite(delta_hu)?;
    let clean_delta = clean_arr(delta_hu);
    let delta = DVec3::from_array(clean_delta);
    let before_bounds = map_full_bounds(map);

    if delta.length_squared() < 1e-18 {
        return Ok(RebasePlan {
            delta_hu: [0.0; 3],
            blocks_shifted: 0,
            displacements_shifted: 0,
            entities_shifted: 0,
            overlays_shifted: 0,
            cordons_shifted: 0,
            vmf_cameras_shifted: 0,
            before_bounds,
            after_bounds: before_bounds,
        });
    }

    let (mut blocks_shifted, mut displacements_shifted) = (0usize, 0usize);
    let (mut entities_shifted, mut overlays_shifted) = (0usize, 0usize);

    for block in &mut map.blocks {
        displacements_shifted += block
            .faces
            .iter()
            .filter(|f| f.displacement.is_some())
            .count();
        translate_block_with_texture_lock(block, delta, true).map_err(|e| e.to_string())?;
        blocks_shifted += 1;
    }

    for ent in &mut map.entities {
        let is_overlay = ent.classname.trim().eq_ignore_ascii_case("info_overlay");
        let mut moved = shift_entity_vec_prop(ent, "origin", delta);
        moved |= shift_entity_vec_prop(ent, "BasisOrigin", delta);
        for block in &mut ent.blocks {
            displacements_shifted += block
                .faces
                .iter()
                .filter(|f| f.displacement.is_some())
                .count();
            translate_block_with_texture_lock(block, delta, true).map_err(|e| e.to_string())?;
            blocks_shifted += 1;
            moved = true;
        }
        if moved {
            entities_shifted += 1;
            overlays_shifted += usize::from(is_overlay);
        }
    }

    let mut cordons_shifted = 0usize;
    for slot in [
        &mut map.vmf_extra.cordon_raw,
        &mut map.vmf_extra.cordons_raw,
    ] {
        if let Some(raw) = slot.as_mut() {
            let (updated, count) =
                shift_vmf_raw_blocks(raw, &["min", "max", "mins", "maxs"], delta);
            if count > 0 {
                *raw = updated;
                cordons_shifted += count;
            }
        }
    }

    let mut vmf_cameras_shifted = 0usize;
    if let Some(raw) = map.vmf_extra.cameras_raw.as_mut() {
        let (updated, count) = shift_vmf_raw_blocks(raw, &["position", "look"], delta);
        if count > 0 {
            *raw = updated;
            vmf_cameras_shifted += count;
        }
    }

    Ok(RebasePlan {
        delta_hu: clean_delta,
        blocks_shifted,
        displacements_shifted,
        entities_shifted,
        overlays_shifted,
        cordons_shifted,
        vmf_cameras_shifted,
        before_bounds,
        after_bounds: map_full_bounds(map),
    })
}

fn shift_entity_vec_prop(ent: &mut Entity, key: &str, delta: DVec3) -> bool {
    let Some(actual) = ent
        .properties
        .keys()
        .find(|k| k.eq_ignore_ascii_case(key))
        .cloned()
    else {
        return false;
    };
    let Some(vec) = ent.properties.get(&actual).and_then(|v| parse_vec3_any(v)) else {
        return false;
    };
    ent.properties.insert(actual, format_origin(vec + delta));
    true
}

fn shift_vmf_raw_blocks(raw: &str, keys: &[&str], delta: DVec3) -> (String, usize) {
    let mut out = String::with_capacity(raw.len() + 32);
    let (mut stack, mut shifted) = (Vec::<bool>::new(), 0usize);
    for chunk in raw.split_inclusive('\n') {
        let (line, eol) = chunk
            .strip_suffix("\r\n")
            .map(|s| (s, "\r\n"))
            .or_else(|| chunk.strip_suffix('\n').map(|s| (s, "\n")))
            .unwrap_or((chunk, ""));
        match line.trim() {
            "{" => {
                stack.push(false);
                out.push_str(chunk);
            }
            "}" => {
                shifted += usize::from(stack.pop().unwrap_or(false));
                out.push_str(chunk);
            }
            _ => match rewrite_quoted_vec_line(line, keys, delta) {
                Some(rewritten) => {
                    out.push_str(&rewritten);
                    out.push_str(eol);
                    if let Some(top) = stack.last_mut() {
                        *top = true;
                    } else {
                        shifted += 1;
                    }
                }
                None => out.push_str(chunk),
            },
        }
    }
    shifted += stack.into_iter().filter(|&b| b).count();
    (out, shifted)
}

fn rewrite_quoted_vec_line(line: &str, keys: &[&str], delta: DVec3) -> Option<String> {
    let b = line.as_bytes();
    let k0 = b.iter().position(|&c| c == b'"')?;
    if !b[..k0].iter().all(u8::is_ascii_whitespace) {
        return None;
    }
    let k1 = k0 + 1 + b[k0 + 1..].iter().position(|&c| c == b'"')?;
    if !keys
        .iter()
        .any(|k| line[k0 + 1..k1].eq_ignore_ascii_case(k))
    {
        return None;
    }
    let v0 = k1 + 1 + b[k1 + 1..].iter().position(|&c| c == b'"')?;
    if !b[k1 + 1..v0].iter().all(u8::is_ascii_whitespace) {
        return None;
    }
    let v1 = v0 + 1 + b[v0 + 1..].iter().position(|&c| c == b'"')?;
    let val = &line[v0 + 1..v1];
    let (pre, inner, suf) = match (val.as_bytes().first(), val.as_bytes().last()) {
        (Some(b'('), Some(b')')) if val.len() >= 2 => ("(", &val[1..val.len() - 1], ")"),
        (Some(b'['), Some(b']')) if val.len() >= 2 => ("[", &val[1..val.len() - 1], "]"),
        _ => ("", val, ""),
    };
    let shifted = format_origin(parse_vec3_any(inner)? + delta);
    Some(format!(
        "{}{pre}{shifted}{suf}{}",
        &line[..=v0],
        &line[v1..]
    ))
}

fn extend_block_bounds(blk: &Block, mn: &mut DVec3, mx: &mut DVec3, any: &mut bool) {
    let Ok(rec) = blk.reconstruct() else {
        return;
    };
    extend_point(mn, mx, any, rec.bounds.min);
    extend_point(mn, mx, any, rec.bounds.max);
    for rf in &rec.faces {
        if let Some(disp) = blk
            .faces
            .get(rf.face_index)
            .and_then(|f| f.displacement.as_deref())
            && let Some((pos, _)) = disp.eval_world_positions(&rf.vertices, rf.normal_out)
        {
            for pt in pos {
                extend_point(mn, mx, any, pt);
            }
        }
    }
}

#[inline]
fn extend_point(mn: &mut DVec3, mx: &mut DVec3, any: &mut bool, pt: DVec3) {
    if pt.is_finite() {
        *mn = mn.min(pt);
        *mx = mx.max(pt);
        *any = true;
    }
}

fn prop_ci_vec3(props: &BTreeMap<String, String>, key: &str) -> Option<DVec3> {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .and_then(|(_, v)| parse_vec3_any(v))
}

fn parse_vec3_any(raw: &str) -> Option<DVec3> {
    let s = raw.trim();
    let inner = s
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .or_else(|| s.strip_prefix('[').and_then(|x| x.strip_suffix(']')))
        .unwrap_or(s);
    let mut it = inner.split_whitespace();
    let (x, y, z): (f64, f64, f64) = (
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
    );
    let v = DVec3::new(x, y, z);
    (it.next().is_none() && v.is_finite()).then_some(v)
}

fn validate_grid(grid: f64) -> Result<(), String> {
    if !grid.is_finite() || grid < 0.0 {
        return Err("snap_grid_hu must be finite and non-negative.".to_owned());
    }
    Ok(())
}

fn ensure_finite(v: [f64; 3]) -> Result<(), String> {
    if DVec3::from_array(v).is_finite() {
        Ok(())
    } else {
        Err("Rebase delta must contain only finite coordinates.".to_owned())
    }
}

#[inline]
fn snap_coord(value: f64, grid: f64) -> f64 {
    if grid > 0.0 {
        (value / grid).round() * grid
    } else {
        value
    }
}

#[inline]
fn clean_arr(v: [f64; 3]) -> [f64; 3] {
    v.map(|c| if c.abs() < ZERO_EPS { 0.0 } else { c })
}
