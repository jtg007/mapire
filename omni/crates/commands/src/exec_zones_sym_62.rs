use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    Block, Entity, Map, MapZoneKind, MapZoneTeam, build_zone_entity_keyvalues, extrude_polygon_2d,
    map_zone_spec, swap_empires_faction_classname, swap_empires_faction_model,
    swap_empires_faction_properties, swap_targetname_faction_token,
};

use crate::command::Command;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_symmetry_62::exec_apply_symmetry;
use crate::targets::{push_unique_id, resolve_mutable_targets};

const GRID_HU: f64 = 16.0;
pub(crate) const IO_REF_KEYS: [&str; 4] = ["target", "NextKey", "altpath", "parentname"];

pub(crate) fn exec_zones_sym_62(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::PlaceZone {
            kind,
            points_xy,
            z_min,
            z_max,
            team,
            damage,
            nav_tags,
        } => exec_place_zone(
            ctx, cmd_bytes, *kind, points_xy, *z_min, *z_max, *team, *damage, nav_tags,
        ),
        Command::ApplySymmetry {
            mode,
            source_side,
            center_xy,
            swap_faction,
            repair_existing,
        } => exec_apply_symmetry(
            ctx,
            cmd_bytes,
            *mode,
            *source_side,
            *center_xy,
            *swap_faction,
            *repair_existing,
        ),
        Command::SwapSelectionBeNf { target_ids } => exec_swap_selection_be_nf(ctx, target_ids),
        _ => unreachable!("non-zones-sym-62 command routed to exec_zones_sym_62"),
    }
}

fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 { 0.0 } else { v }
}

fn snap_floor_16(v: f64) -> f64 {
    clean_zero((v / GRID_HU).floor() * GRID_HU)
}

fn snap_ceil_16(v: f64) -> f64 {
    clean_zero((v / GRID_HU).ceil() * GRID_HU)
}

#[allow(clippy::too_many_arguments)]
fn exec_place_zone(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    kind: MapZoneKind,
    points_xy: &[[f64; 2]],
    z_min: f64,
    z_max: f64,
    team: MapZoneTeam,
    damage: u32,
    nav_tags: &str,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_zone","kind":"eng_restrict","points_xy":[[0,0],[256,256]],"z_min":0,"z_max":128,"team":"be"}"#;
    if points_xy.len() < 2 {
        return Err(invalid(
            "place_zone",
            "points_xy must contain either 2 box corners or >= 3 polygon vertices",
            EXP,
        ));
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        return Err(invalid("place_zone", "z_min and z_max must be finite", EXP));
    }
    if points_xy
        .iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        return Err(invalid(
            "place_zone",
            "all points_xy coordinates must be finite",
            EXP,
        ));
    }

    let z_lo = z_min.min(z_max);
    let z_hi = z_min.max(z_max);
    let z0 = snap_floor_16(z_lo);
    let z1 = snap_ceil_16(z_hi).max(z0 + GRID_HU);
    let spec = map_zone_spec(kind);

    let mut blocks = if points_xy.len() == 2 {
        let [p0, p1] = [points_xy[0], points_xy[1]];
        let x0 = snap_floor_16(p0[0].min(p1[0]));
        let x1 = snap_ceil_16(p0[0].max(p1[0])).max(x0 + GRID_HU);
        let y0 = snap_floor_16(p0[1].min(p1[1]));
        let y1 = snap_ceil_16(p0[1].max(p1[1])).max(y0 + GRID_HU);
        let block = Block::from_aabb(
            "",
            DVec3::new(x0, y0, z0),
            DVec3::new(x1, y1, z1),
            spec.brush_material,
        )?;
        block.validate()?;
        vec![block]
    } else {
        let built = extrude_polygon_2d(points_xy, z0, z1, spec.brush_material)?;
        for blk in &built {
            blk.validate()?;
        }
        built
    };

    if let Some(classname) = spec.classname {
        for (idx, blk) in blocks.iter_mut().enumerate() {
            blk.id = ctx.next_id('b', cmd_bytes, idx as u32 + 1);
        }
        let eid = ctx.next_id('e', cmd_bytes, 0);
        let mut entity = Entity::brush(eid.clone(), classname, blocks);
        entity.properties = build_zone_entity_keyvalues(kind, team, damage, nav_tags);
        ctx.map.entities.push(entity);
        ctx.outcome.created_ids.push(eid);
    } else {
        for (idx, blk) in blocks.iter_mut().enumerate() {
            blk.id = ctx.next_id('b', cmd_bytes, idx as u32);
        }
        for blk in blocks {
            ctx.outcome.created_ids.push(blk.id.clone());
            ctx.map.blocks.push(blk);
        }
    }
    Ok(())
}

fn exec_swap_selection_be_nf(
    ctx: &mut ExecContext<'_>,
    target_ids: &[String],
) -> Result<(), CommandError> {
    if target_ids.is_empty() {
        return Ok(());
    }
    let mut selected = BTreeSet::new();
    for target in target_ids {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        for eidx in sel.entity_indices {
            selected.insert(eidx);
        }
    }
    if selected.is_empty() {
        return Ok(());
    }

    let mut used_names = collect_used_names_excluding(ctx.map, &selected);
    let mut tn_rename = BTreeMap::new();
    let mut pending_tns = Vec::new();
    for &eidx in &selected {
        let ent = &ctx.map.entities[eidx];
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with('!'))
        {
            let swapped = swap_targetname_faction_token(tn);
            if !swapped.eq_ignore_ascii_case(tn) {
                pending_tns.push((eidx, tn.to_owned(), swapped));
            }
        }
    }
    for (_eidx, old_tn, candidate) in pending_tns {
        let key = old_tn.to_ascii_lowercase();
        tn_rename
            .entry(key)
            .or_insert_with(|| make_unique_name(&candidate, &mut used_names));
    }

    for &eidx in &selected {
        let ent = &mut ctx.map.entities[eidx];
        let before = ent.clone();
        let orig_cls = ent.classname.clone();
        ent.classname = swap_empires_faction_classname(&orig_cls);
        ent.properties = swap_empires_faction_properties(&orig_cls, &ent.properties);
        if let Some(model) = get_prop_ci(&ent.properties, "model").map(str::to_owned) {
            let next_model = swap_empires_faction_model(&model);
            if next_model != model {
                set_prop_ci(&mut ent.properties, "model", next_model);
            }
        }
        let mut synced_name = false;
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            && let Some(next_tn) = tn_rename.get(&tn.to_ascii_lowercase())
        {
            set_prop_ci(&mut ent.properties, "targetname", next_tn.clone());
            if ent
                .name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(&tn))
            {
                ent.name = Some(next_tn.clone());
                synced_name = true;
            }
        }
        if !synced_name
            && let Some(raw_name) = ent.name.clone()
            && !raw_name.trim().is_empty()
        {
            let swapped_name = swap_targetname_faction_token(raw_name.trim());
            if !swapped_name.eq_ignore_ascii_case(raw_name.trim()) {
                ent.name = Some(make_unique_name(&swapped_name, &mut used_names));
            }
        }
        rewrite_entity_io_refs(ent, &tn_rename);
        if *ent != before {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }
    Ok(())
}

pub(crate) fn collect_used_names_lower(map: &Map) -> BTreeSet<String> {
    collect_used_names_excluding(map, &BTreeSet::new())
}

fn collect_used_names_excluding(map: &Map, skip_entities: &BTreeSet<usize>) -> BTreeSet<String> {
    let mut used = BTreeSet::new();
    let add = |set: &mut BTreeSet<String>, raw: Option<&str>| {
        if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
            set.insert(s.to_ascii_lowercase());
        }
    };
    for blk in &map.blocks {
        add(&mut used, blk.name.as_deref());
    }
    for (idx, ent) in map.entities.iter().enumerate() {
        if skip_entities.contains(&idx) {
            continue;
        }
        add(&mut used, ent.name.as_deref());
        add(&mut used, get_prop_ci(&ent.properties, "targetname"));
        for blk in &ent.blocks {
            add(&mut used, blk.name.as_deref());
        }
    }
    used
}

pub(crate) fn make_unique_name(base: &str, used: &mut BTreeSet<String>) -> String {
    if used.insert(base.to_ascii_lowercase()) {
        return base.to_owned();
    }
    let sym = format!("{base}_sym");
    if used.insert(sym.to_ascii_lowercase()) {
        return sym;
    }
    for n in 2u32.. {
        let cand = format!("{base}_sym_{n}");
        if used.insert(cand.to_ascii_lowercase()) {
            return cand;
        }
    }
    unreachable!("unbounded suffix search")
}

pub(crate) fn rewrite_entity_io_refs(ent: &mut Entity, rename_map: &BTreeMap<String, String>) {
    if rename_map.is_empty() {
        return;
    }
    for key in IO_REF_KEYS {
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

pub(crate) fn set_prop_ci(props: &mut BTreeMap<String, String>, want: &str, value: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(want)).cloned() {
        props.insert(existing, value);
    } else {
        props.insert(want.to_owned(), value);
    }
}
