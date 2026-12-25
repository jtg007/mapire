//! Atomic undoable executors for Phase 7 Paket 7.3 (`RebaseMap`, `ApplyBspRescue`).
//!
//! Zero `std::fs`, zero `unsafe`, zero raw stdlib float trig.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Block, Map, apply_bsp_rescue_with_spawn_origins, apply_smart_rebase_to_map};

use crate::command::{BspRescueCmd, Command, RebaseMapCmd};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::push_unique_id;

const REBASE_EXP: &str = r#"{"cmd":"rebase_map","delta_hu":[1024,0,0]}"#;
const ZERO_DELTA_SQ_EPS: f64 = 1e-18;

pub(crate) fn exec_73(ctx: &mut ExecContext<'_>, cmd: &Command) -> Result<(), CommandError> {
    match cmd {
        Command::RebaseMap(spec) => exec_rebase_map(ctx, spec),
        Command::ApplyBspRescue(spec) => exec_apply_bsp_rescue(ctx, spec),
        _ => unreachable!("non-7.3 command routed to exec_73"),
    }
}

fn exec_rebase_map(ctx: &mut ExecContext<'_>, spec: &RebaseMapCmd) -> Result<(), CommandError> {
    let [dx, dy, dz] = spec.delta_hu;
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
        return Err(invalid(
            "rebase_map",
            "delta_hu must contain finite coordinates",
            REBASE_EXP,
        ));
    }
    if dx * dx + dy * dy + dz * dz < ZERO_DELTA_SQ_EPS {
        return Err(invalid(
            "rebase_map",
            "delta_hu must be non-zero",
            REBASE_EXP,
        ));
    }

    let mut shifted_ids = Vec::new();
    for blk in &ctx.map.blocks {
        shifted_ids.push(blk.id.clone());
    }
    for ent in &ctx.map.entities {
        let has_vec = has_parseable_vec3(&ent.properties, "origin")
            || has_parseable_vec3(&ent.properties, "BasisOrigin");
        if has_vec || !ent.blocks.is_empty() {
            shifted_ids.push(ent.id.clone());
            for blk in &ent.blocks {
                shifted_ids.push(blk.id.clone());
            }
        }
    }

    apply_smart_rebase_to_map(ctx.map, spec.delta_hu)
        .map_err(|msg| invalid("rebase_map", msg, REBASE_EXP))?;

    for id in shifted_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }
    Ok(())
}

fn exec_apply_bsp_rescue(
    ctx: &mut ExecContext<'_>,
    spec: &BspRescueCmd,
) -> Result<(), CommandError> {
    let before_blocks = snapshot_block_sigs(ctx.map);
    let before_ents: BTreeMap<String, BTreeMap<String, String>> = ctx
        .map
        .entities
        .iter()
        .map(|e| (e.id.clone(), e.properties.clone()))
        .collect();
    let before_ent_count = ctx.map.entities.len();

    let _result = apply_bsp_rescue_with_spawn_origins(
        ctx.map,
        &spec.phy_hulls,
        &spec.options,
        spec.precomputed_spawn_origins.as_ref(),
    );

    // Guarantee unique ID if rescue appended a fallback `env_fog_controller` on a colliding ID.
    if ctx.map.entities.len() > before_ent_count {
        let existing: BTreeSet<String> = before_ents.keys().cloned().collect();
        for ent in ctx.map.entities.iter_mut().skip(before_ent_count) {
            if existing.contains(&ent.id) {
                let mut n = 1u32;
                let fresh = loop {
                    let cand = format!("rescue_fog_controller_{n}");
                    if !existing.contains(&cand) && !ctx.used_ids.contains(&cand) {
                        break cand;
                    }
                    n = n.saturating_add(1);
                };
                ent.id = fresh;
            }
        }
    }

    let after_blocks = snapshot_block_sigs(ctx.map);
    for (id, sig) in &before_blocks {
        match after_blocks.get(id) {
            None => push_unique_id(&mut ctx.outcome.deleted_ids, id.clone()),
            Some(after_sig) if after_sig != sig => {
                push_unique_id(&mut ctx.outcome.modified_ids, id.clone());
            }
            Some(_) => {}
        }
    }

    let mut seen_after_ents = BTreeSet::new();
    for ent in &ctx.map.entities {
        seen_after_ents.insert(ent.id.clone());
        match before_ents.get(&ent.id) {
            None => {
                ctx.used_ids.insert(ent.id.clone());
                push_unique_id(&mut ctx.outcome.created_ids, ent.id.clone());
            }
            Some(prev_props) if prev_props != &ent.properties => {
                push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
            }
            Some(_) => {}
        }
    }
    for id in before_ents.keys() {
        if !seen_after_ents.contains(id) {
            push_unique_id(&mut ctx.outcome.deleted_ids, id.clone());
        }
    }
    Ok(())
}

fn block_sig(blk: &Block) -> (usize, Option<u8>) {
    let max_power = blk
        .faces
        .iter()
        .filter_map(|f| f.displacement.as_ref().map(|d| d.power))
        .max();
    (blk.faces.len(), max_power)
}

fn snapshot_block_sigs(map: &Map) -> BTreeMap<String, (usize, Option<u8>)> {
    let mut out = BTreeMap::new();
    for blk in &map.blocks {
        out.insert(blk.id.clone(), block_sig(blk));
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            out.insert(blk.id.clone(), block_sig(blk));
        }
    }
    out
}

fn has_parseable_vec3(props: &BTreeMap<String, String>, key: &str) -> bool {
    let Some((_, raw)) = props.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) else {
        return false;
    };
    let clean = raw
        .trim()
        .trim_matches(|c| matches!(c, '(' | ')' | '[' | ']'));
    let mut vals = clean.split_whitespace();
    let (Some(x), Some(y), Some(z), None) = (vals.next(), vals.next(), vals.next(), vals.next())
    else {
        return false;
    };
    matches!(
        (x.parse::<f64>(), y.parse::<f64>(), z.parse::<f64>()),
        (Ok(a), Ok(b), Ok(c)) if a.is_finite() && b.is_finite() && c.is_finite()
    )
}
