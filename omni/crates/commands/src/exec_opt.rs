//! Atomic undoable executor for `Command::OptimizeMap` covering all VIS, culling,
//! terrain/water/physics, and lightmap optimization operations.

use std::collections::BTreeSet;

use omni_map::{
    CHOKE_HINT_PREFIX, EditorMeta, HILL_CORE_PREFIX, HILL_HINT_NAME, LightmapQualityPreset,
    MANUAL_CHOKE_HINT_PREFIX, MANUAL_HILL_CORE_PREFIX, SKYBOX_RING_TAG_KEY, VIS_HELPER_TAG,
    VisBuildMode, VisPassConfig, build_manual_hill_core_polygon, build_vertical_hint_curtain,
    convert_blocks_to_areaportal_window, embed_occluders_in_targets, find_unseen_faces_for_nodraw,
    fix_occluder_edge_faces, is_choke_hint_block, is_vis_core_block,
    optimize_lightmaps_with_preset, plan_adaptive_displacement_lod, plan_auto_wall_occluders,
    plan_consolidate_rare_materials, plan_prop_physics_diet, plan_raycast_prop_fades,
    plan_trim_buried_water, plan_vis_pass, snap_hill_cores_below_terrain,
};

use crate::command_types_opt::{OptimizeMapCmd, OptimizeMapOp};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::push_unique_id;

const EXP_OPT: &str = r#"{"cmd":"optimize_map","op":"full_recommended"}"#;
const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";

pub(crate) fn exec_optimize_map(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &OptimizeMapCmd,
) -> Result<(), CommandError> {
    let mut sub_idx = 0u32;
    match &spec.op {
        OptimizeMapOp::FullRecommended {
            vis,
            shore_margin_hu,
            disp_flatness_tol_hu,
            strip_outer_hull_coll,
            lightmap_preset,
        } => {
            run_vis_pass(ctx, cmd_bytes, &mut sub_idx, vis)?;
            run_strip_unseen_faces(ctx);
            run_tighten_prop_fades(ctx, None);
            run_prop_physics_diet(ctx);
            run_trim_buried_water(ctx, cmd_bytes, &mut sub_idx, *shore_margin_hu)?;
            run_adaptive_disp_lod(ctx, *disp_flatness_tol_hu, *strip_outer_hull_coll);
            run_fix_occluder_edges(ctx);
            if *lightmap_preset != LightmapQualityPreset::KeepManual {
                let rep = optimize_lightmaps_with_preset(ctx.map, *lightmap_preset);
                if rep.faces_updated > 0 {
                    push_unique_id(&mut ctx.outcome.modified_ids, "world".to_owned());
                }
            }
            Ok(())
        }
        OptimizeMapOp::ApplyVisPass { config } => {
            run_vis_pass(ctx, cmd_bytes, &mut sub_idx, config)
        }
        OptimizeMapOp::ManualHillCorePolygon {
            points_xy,
            cover_hu,
            target_top_z,
        } => {
            let (blocks, _) =
                build_manual_hill_core_polygon(ctx.map, points_xy, *cover_hu, *target_top_z)
                    .map_err(|m| invalid("optimize_map", m, EXP_OPT))?;
            insert_blocks(ctx, cmd_bytes, &mut sub_idx, blocks, None)?;
            Ok(())
        }
        OptimizeMapOp::SnapHillCoresBelowTerrain {
            targets,
            cover_hu,
            unify_and_cap_hint,
        } => {
            let plan =
                snap_hill_cores_below_terrain(ctx.map, targets, *cover_hu, *unify_and_cap_hint)
                    .map_err(|m| invalid("optimize_map", m, EXP_OPT))?;
            let remove_ids: BTreeSet<String> =
                plan.replacements.iter().map(|(id, _)| id.clone()).collect();
            remove_blocks_if(ctx, |b| remove_ids.contains(&b.id));
            for (_, repls) in plan.replacements {
                insert_blocks(ctx, cmd_bytes, &mut sub_idx, repls, None)?;
            }
            if let Some(hint) = plan.hint_plane {
                remove_blocks_if(ctx, |b| b.name.as_deref() == Some(HILL_HINT_NAME));
                insert_blocks(
                    ctx,
                    cmd_bytes,
                    &mut sub_idx,
                    vec![hint],
                    Some(VIS_HELPER_TAG),
                )?;
            }
            Ok(())
        }
        OptimizeMapOp::PlaceVerticalHintCurtain {
            start_xy,
            end_xy,
            plane_z_override,
        } => {
            let blk = build_vertical_hint_curtain(ctx.map, *start_xy, *end_xy, *plane_z_override)
                .map_err(|m| invalid("optimize_map", m, EXP_OPT))?;
            insert_blocks(ctx, cmd_bytes, &mut sub_idx, vec![blk], None)?;
            Ok(())
        }
        OptimizeMapOp::ClearVisHelpers { include_manual } => {
            remove_blocks_if(ctx, |b| {
                if *include_manual {
                    is_auto_vis_block(b) || is_vis_core_block(b) || is_choke_hint_block(b)
                } else {
                    is_auto_vis_block(b)
                }
            });
            remove_entities_if(ctx, |e| has_tag(e, VIS_HELPER_TAG));
            Ok(())
        }
        OptimizeMapOp::EmbedOccluder {
            targets,
            auto_major_walls,
            max_auto,
        } => {
            let ents = if *auto_major_walls {
                plan_auto_wall_occluders(ctx.map, *max_auto)
            } else {
                embed_occluders_in_targets(ctx.map, targets)
                    .map_err(|m| invalid("optimize_map", m, EXP_OPT))?
            };
            insert_entities(ctx, cmd_bytes, &mut sub_idx, ents)?;
            Ok(())
        }
        OptimizeMapOp::FixOccluderEdges => {
            run_fix_occluder_edges(ctx);
            Ok(())
        }
        OptimizeMapOp::ConvertToAreaportalWindow {
            targets,
            fade_start_hu,
            fade_end_hu,
        } => {
            let (removed, created) =
                convert_blocks_to_areaportal_window(ctx.map, targets, *fade_start_hu, *fade_end_hu)
                    .map_err(|m| invalid("optimize_map", m, EXP_OPT))?;
            let rem_set: BTreeSet<String> = removed.into_iter().collect();
            remove_blocks_if(ctx, |b| rem_set.contains(&b.id));
            insert_entities(ctx, cmd_bytes, &mut sub_idx, created)?;
            Ok(())
        }
        OptimizeMapOp::TightenPropFadesRaycast { max_fog_cull_hu } => {
            run_tighten_prop_fades(ctx, *max_fog_cull_hu);
            Ok(())
        }
        OptimizeMapOp::StripUnseenFacesNodraw => {
            run_strip_unseen_faces(ctx);
            Ok(())
        }
        OptimizeMapOp::ConsolidateRareMaterials { max_uses } => {
            let updates = plan_consolidate_rare_materials(ctx.map, *max_uses);
            apply_face_material_updates(ctx, &updates);
            Ok(())
        }
        OptimizeMapOp::TrimBuriedWater { shore_margin_hu } => {
            run_trim_buried_water(ctx, cmd_bytes, &mut sub_idx, *shore_margin_hu)
        }
        OptimizeMapOp::AdaptiveDisplacementLod {
            flatness_tol_hu,
            strip_outer_hull_coll,
        } => {
            run_adaptive_disp_lod(ctx, *flatness_tol_hu, *strip_outer_hull_coll);
            Ok(())
        }
        OptimizeMapOp::PropPhysicsDiet => {
            run_prop_physics_diet(ctx);
            Ok(())
        }
    }
}

fn run_vis_pass(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    cfg: &VisPassConfig,
) -> Result<(), CommandError> {
    let plan = plan_vis_pass(ctx.map, cfg);
    let drop_manual = cfg.mode == VisBuildMode::Auto;
    remove_blocks_if(ctx, |b| {
        if drop_manual {
            is_auto_vis_block(b)
                || b.name.as_deref().is_some_and(|n| {
                    n.starts_with(MANUAL_HILL_CORE_PREFIX)
                        || n.starts_with(MANUAL_CHOKE_HINT_PREFIX)
                })
        } else {
            is_auto_vis_block(b)
        }
    });
    remove_entities_if(ctx, |e| has_tag(e, VIS_HELPER_TAG));

    let mut blocks = plan.cores;
    blocks.extend(plan.hint_plane);
    blocks.extend(plan.choke_hints);
    insert_blocks(ctx, cmd_bytes, sub_idx, blocks, Some(VIS_HELPER_TAG))?;
    insert_entities(ctx, cmd_bytes, sub_idx, plan.visclusters)?;
    Ok(())
}

fn run_strip_unseen_faces(ctx: &mut ExecContext<'_>) {
    let targets = find_unseen_faces_for_nodraw(ctx.map);
    let updates: Vec<(String, usize, String)> = targets
        .into_iter()
        .map(|(id, fi)| (id, fi, TOOL_NODRAW.to_owned()))
        .collect();
    apply_face_material_updates(ctx, &updates);
}

fn run_tighten_prop_fades(ctx: &mut ExecContext<'_>, max_fog_cull_hu: Option<f64>) {
    let updates = plan_raycast_prop_fades(ctx.map, max_fog_cull_hu);
    for up in updates {
        if let Some(ent) = ctx.map.entities.iter_mut().find(|e| e.id == up.entity_id) {
            set_prop_ci(&mut ent.properties, "fademindist", up.fade_min.to_string());
            set_prop_ci(&mut ent.properties, "fademaxdist", up.fade_max.to_string());
            if up.disable_shadows {
                set_prop_ci(&mut ent.properties, "disableshadows", "1".to_owned());
            }
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }
}

fn run_prop_physics_diet(ctx: &mut ExecContext<'_>) {
    let ids = plan_prop_physics_diet(ctx.map);
    for id in ids {
        if let Some(ent) = ctx.map.entities.iter_mut().find(|e| e.id == id) {
            set_prop_ci(&mut ent.properties, "solid", "0".to_owned());
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }
}

fn run_trim_buried_water(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    shore_margin_hu: f64,
) -> Result<(), CommandError> {
    let plan = plan_trim_buried_water(ctx.map, shore_margin_hu);
    if plan.removed_block_ids.is_empty() && plan.ensure_water_lod_control.is_none() {
        return Ok(());
    }
    if !plan.removed_block_ids.is_empty() {
        let rem: BTreeSet<String> = plan.removed_block_ids.into_iter().collect();
        remove_blocks_if(ctx, |b| rem.contains(&b.id));
        insert_blocks(ctx, cmd_bytes, sub_idx, plan.replacement_blocks, None)?;
    }
    if let Some(lod) = plan.ensure_water_lod_control {
        insert_entities(ctx, cmd_bytes, sub_idx, vec![lod])?;
    }
    Ok(())
}

fn run_adaptive_disp_lod(
    ctx: &mut ExecContext<'_>,
    flatness_tol_hu: f64,
    strip_outer_hull_coll: bool,
) {
    let plan = plan_adaptive_displacement_lod(ctx.map, flatness_tol_hu, strip_outer_hull_coll);
    for blk in plan.updated_blocks {
        if let Some(slot) = ctx.map.blocks.iter_mut().find(|b| b.id == blk.id) {
            *slot = blk;
            push_unique_id(&mut ctx.outcome.modified_ids, slot.id.clone());
        }
    }
}

fn run_fix_occluder_edges(ctx: &mut ExecContext<'_>) {
    let fixes = fix_occluder_edge_faces(ctx.map);
    for (id, next) in fixes {
        if let Some(slot) = ctx.map.entities.iter_mut().find(|e| e.id == id) {
            *slot = next;
            push_unique_id(&mut ctx.outcome.modified_ids, id);
        }
    }
}

fn apply_face_material_updates(ctx: &mut ExecContext<'_>, updates: &[(String, usize, String)]) {
    for (bid, fi, mat) in updates {
        if let Some(blk) = ctx.map.blocks.iter_mut().find(|b| &b.id == bid) {
            if let Some(face) = blk.faces.get_mut(*fi)
                && face.material != *mat
            {
                face.material = mat.clone();
                push_unique_id(&mut ctx.outcome.modified_ids, blk.id.clone());
            }
            continue;
        }
        for ent in &mut ctx.map.entities {
            if let Some(blk) = ent.blocks.iter_mut().find(|b| &b.id == bid)
                && let Some(face) = blk.faces.get_mut(*fi)
                && face.material != *mat
            {
                face.material = mat.clone();
                push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
            }
        }
    }
}

fn insert_blocks(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    blocks: Vec<omni_map::Block>,
    tag: Option<&str>,
) -> Result<(), CommandError> {
    for mut blk in blocks {
        blk.id = ctx.next_id('b', cmd_bytes, *sub_idx);
        *sub_idx = sub_idx.saturating_add(1);
        if let Some(t) = tag {
            let meta = blk.editor_meta.get_or_insert_with(EditorMeta::default);
            meta.extra_properties
                .insert(SKYBOX_RING_TAG_KEY.to_owned(), t.to_owned());
        }
        blk.validate()?;
        ctx.outcome.created_ids.push(blk.id.clone());
        ctx.map.blocks.push(blk);
    }
    Ok(())
}

fn insert_entities(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    entities: Vec<omni_map::Entity>,
) -> Result<(), CommandError> {
    for mut ent in entities {
        ent.id = ctx.next_id('e', cmd_bytes, *sub_idx);
        *sub_idx = sub_idx.saturating_add(1);
        for b in &mut ent.blocks {
            b.id = ctx.next_id('b', cmd_bytes, *sub_idx);
            *sub_idx = sub_idx.saturating_add(1);
            b.validate()?;
        }
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
    Ok(())
}

fn is_auto_vis_block(b: &omni_map::Block) -> bool {
    let tagged = b
        .editor_meta
        .as_ref()
        .and_then(|m| m.extra_properties.get(SKYBOX_RING_TAG_KEY))
        .is_some_and(|v| v == VIS_HELPER_TAG);
    let named = b.name.as_deref().is_some_and(|n| {
        n.starts_with(HILL_CORE_PREFIX) || n == HILL_HINT_NAME || n.starts_with(CHOKE_HINT_PREFIX)
    });
    tagged || named
}

fn has_tag(e: &omni_map::Entity, tag: &str) -> bool {
    e.properties
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case(SKYBOX_RING_TAG_KEY) && v == tag)
}

fn remove_blocks_if(ctx: &mut ExecContext<'_>, pred: impl Fn(&omni_map::Block) -> bool) {
    let mut kept = Vec::with_capacity(ctx.map.blocks.len());
    for blk in ctx.map.blocks.drain(..) {
        if pred(&blk) {
            ctx.outcome.deleted_ids.push(blk.id);
        } else {
            kept.push(blk);
        }
    }
    ctx.map.blocks = kept;
}

fn remove_entities_if(ctx: &mut ExecContext<'_>, pred: impl Fn(&omni_map::Entity) -> bool) {
    let mut kept = Vec::with_capacity(ctx.map.entities.len());
    for ent in ctx.map.entities.drain(..) {
        if pred(&ent) {
            ctx.outcome.deleted_ids.push(ent.id);
        } else {
            kept.push(ent);
        }
    }
    ctx.map.entities = kept;
}

fn set_prop_ci(props: &mut std::collections::BTreeMap<String, String>, key: &str, value: String) {
    let old: Vec<String> = props
        .keys()
        .filter(|k| k.eq_ignore_ascii_case(key) && k.as_str() != key)
        .cloned()
        .collect();
    for k in old {
        props.remove(&k);
    }
    props.insert(key.to_owned(), value);
}
