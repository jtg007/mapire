use std::collections::BTreeSet;

use glam::DVec2;
use omni_map::{
    Entity, PropSpraySpec, RoadBenchSample, RoadBenchSpec, SprayKind, WaterVolumeSpec,
    bind_water_cubemaps_in_map, build_base_dressing_props, build_water_volume,
    clear_terrain_around_structures, collect_structure_footprints, ensure_face_side_ids,
    grade_road_bench_on_displacements, lift_vis_zones_above, smart_snap_and_fade_props,
    spray_props_on_displacements,
};

use crate::command::Command;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_disp_reground::clear_exposed_hidden_ground;
use crate::targets::{push_unique_id, resolve_mutable_targets, validate_optional_name};

/// Free ground around buildings beside a new road, and the transition to the road.
const CLEAR_APRON_HU: f64 = 128.0;
const CLEAR_BLEND_HU: f64 = 160.0;

pub(crate) fn exec_world_dressing_cmd(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::GradeRoadSpline { spec } => exec_grade_road_spline(ctx, cmd_bytes, spec),
        Command::SprayProps { spec } => exec_spray_props(ctx, cmd_bytes, spec),
        Command::ApplyBatchPropFades {
            targets,
            snap_to_terrain,
            align_to_normal,
            apply_four_tier_fades,
        } => exec_apply_batch_prop_fades(
            ctx,
            targets,
            *snap_to_terrain,
            *align_to_normal,
            *apply_four_tier_fades,
        ),
        Command::DressBaseArea { center_xy, seed } => {
            exec_dress_base_area(ctx, cmd_bytes, *center_xy, *seed)
        }
        Command::CreateWaterVolume { spec } => exec_create_water_volume(ctx, cmd_bytes, spec),
        Command::BindWaterCubemaps => exec_bind_water_cubemaps(ctx, cmd_bytes),
        _ => unreachable!("non-world-dressing command routed to exec_world_dressing_cmd"),
    }
}

fn push_created_entities(ctx: &mut ExecContext<'_>, cmd_bytes: &[u8], mut entities: Vec<Entity>) {
    for (idx, ent) in entities.iter_mut().enumerate() {
        ent.id = ctx.next_id('e', cmd_bytes, idx as u32);
    }
    for ent in entities {
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
}

fn snapshot_block_side_ids(ctx: &ExecContext<'_>) -> Vec<Vec<Option<u64>>> {
    ctx.map
        .blocks
        .iter()
        .map(|b| b.faces.iter().map(|f| f.vmf_side_id).collect())
        .collect()
}

fn record_changed_block_side_ids(ctx: &mut ExecContext<'_>, prev: &[Vec<Option<u64>>]) {
    for (i, before) in prev.iter().enumerate() {
        if let Some(block) = ctx.map.blocks.get(i) {
            let changed = before.len() != block.faces.len()
                || before
                    .iter()
                    .zip(&block.faces)
                    .any(|(old, f)| *old != f.vmf_side_id);
            if changed {
                push_unique_id(&mut ctx.outcome.modified_ids, block.id.clone());
            }
        }
    }
}

fn exec_grade_road_spline(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &RoadBenchSpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"grade_road_spline","spec":{"control_points":[[0,0],[512,0]],"width_hu":384,"shoulder_hu":192,"max_grade_deg":24,"paint_road_alpha":true,"emit_road_overlays":true,"overlay_material":null,"emit_cliff_overlays":false,"cliff_overlay_material":null}}"#;
    if spec.control_points.len() < 2 {
        return Err(invalid(
            "grade_road_spline",
            "control_points must contain at least 2 points",
            EXP,
        ));
    }
    if spec
        .control_points
        .iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        return Err(invalid(
            "grade_road_spline",
            "all control_points coordinates must be finite",
            EXP,
        ));
    }
    if !spec.width_hu.is_finite() || spec.width_hu <= 0.0 {
        return Err(invalid(
            "grade_road_spline",
            "width_hu must be finite and > 0",
            EXP,
        ));
    }
    if !spec.shoulder_hu.is_finite() || spec.shoulder_hu < 0.0 {
        return Err(invalid(
            "grade_road_spline",
            "shoulder_hu must be finite and >= 0",
            EXP,
        ));
    }
    if !spec.max_grade_deg.is_finite() || spec.max_grade_deg <= 0.0 {
        return Err(invalid(
            "grade_road_spline",
            "max_grade_deg must be finite and > 0",
            EXP,
        ));
    }

    ensure_face_side_ids(&mut ctx.map.blocks, &mut ctx.map.entities);
    let before = ctx.map.blocks.clone();
    let (report, overlays) = grade_road_bench_on_displacements(&mut ctx.map.blocks, spec)
        .map_err(|msg| invalid("grade_road_spline", msg, EXP))?;
    for id in report.touched_disp_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }

    // Keep graded road shoulders from rising through existing building floors or entry stairs.
    // Buildings elsewhere on the map stay as they are.
    let reach = spec.width_hu * 0.5 + spec.shoulder_hu + CLEAR_APRON_HU + CLEAR_BLEND_HU;
    let building_fps: Vec<_> =
        collect_structure_footprints(&ctx.map.blocks, &ctx.map.entities, &[])
            .into_iter()
            .filter(|fp| {
                let sz = fp.max - fp.min;
                let (lo, hi) = (fp.min.truncate(), fp.max.truncate());
                let near = report.samples.iter().any(|s| {
                    let p = DVec2::new(s.pos[0], s.pos[1]);
                    p.distance(p.clamp(lo, hi)) <= reach
                });
                near && sz.x < 4096.0 && sz.y < 4096.0
            })
            .collect();
    for id in clear_terrain_around_structures(
        &mut ctx.map.blocks,
        &before,
        &building_fps,
        CLEAR_APRON_HU,
        CLEAR_BLEND_HU,
    ) {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }
    clear_exposed_hidden_ground(ctx, cmd_bytes);

    // Clear natural foliage/rocks standing inside the graded roadbed and re-ground remaining
    // props along the sloped road shoulders so trees never block the road or float after grading.
    let clear_r = spec.width_hu * 0.5 + 48.0;
    let reground_r = spec.width_hu * 0.5 + spec.shoulder_hu + 64.0;
    let mut kept = Vec::with_capacity(ctx.map.entities.len());
    let mut shoulder_ids = Vec::new();
    for ent in ctx.map.entities.drain(..) {
        let is_prop = ent.classname.eq_ignore_ascii_case("prop_static");
        if is_prop
            && let Some(origin) = ent.origin()
            && let Some(dist) = min_dist_to_road_xy(origin.truncate(), &report.samples)
        {
            let is_natural = ent
                .properties
                .get("model")
                .is_some_and(|m| SprayKind::All.includes(m));
            if is_natural && dist <= clear_r {
                push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);
                continue;
            }
            if is_natural && dist <= reground_r {
                shoulder_ids.push(ent.id.clone());
            }
        }
        kept.push(ent);
    }
    ctx.map.entities = kept;
    if !shoulder_ids.is_empty() {
        let snapped = smart_snap_and_fade_props(
            &ctx.map.blocks,
            &mut ctx.map.entities,
            &shoulder_ids,
            true,
            false,
            false,
        );
        for id in snapped {
            push_unique_id(&mut ctx.outcome.modified_ids, id);
        }
    }

    push_created_entities(ctx, cmd_bytes, overlays);
    Ok(())
}

fn min_dist_to_road_xy(pt: DVec2, samples: &[RoadBenchSample]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    if samples.len() == 1 {
        return Some(pt.distance(DVec2::new(samples[0].pos[0], samples[0].pos[1])));
    }
    let mut best = f64::INFINITY;
    for pair in samples.windows(2) {
        let a = DVec2::new(pair[0].pos[0], pair[0].pos[1]);
        let b = DVec2::new(pair[1].pos[0], pair[1].pos[1]);
        let ab = b - a;
        let l2 = ab.length_squared();
        let t = if l2 > 1e-9 {
            ((pt - a).dot(ab) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        best = best.min(pt.distance(a + ab * t));
    }
    best.is_finite().then_some(best)
}

fn exec_spray_props(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &PropSpraySpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"spray_props","spec":{"center":[0,0],"radius_hu":512,"spacing_hu":192,"seed":53,"biome":"alpine","custom_model":null,"custom_skin":0,"align_to_normal":true,"max_slope_deg":36,"min_z":null,"max_z":null,"max_props":64}}"#;
    if !spec.center[0].is_finite() || !spec.center[1].is_finite() {
        return Err(invalid("spray_props", "center must be finite", EXP));
    }
    if !spec.radius_hu.is_finite() || spec.radius_hu <= 0.0 {
        return Err(invalid(
            "spray_props",
            "radius_hu must be finite and > 0",
            EXP,
        ));
    }
    if !spec.spacing_hu.is_finite() || spec.spacing_hu <= 0.0 {
        return Err(invalid(
            "spray_props",
            "spacing_hu must be finite and > 0",
            EXP,
        ));
    }
    if !spec.max_slope_deg.is_finite() || spec.max_slope_deg <= 0.0 {
        return Err(invalid(
            "spray_props",
            "max_slope_deg must be finite and > 0",
            EXP,
        ));
    }
    if spec.min_z.is_some_and(|v| !v.is_finite()) || spec.max_z.is_some_and(|v| !v.is_finite()) {
        return Err(invalid(
            "spray_props",
            "min_z and max_z must be finite when specified",
            EXP,
        ));
    }
    if let (Some(lo), Some(hi)) = (spec.min_z, spec.max_z)
        && lo > hi
    {
        return Err(invalid("spray_props", "min_z must be <= max_z", EXP));
    }

    let props = spray_props_on_displacements(&ctx.map.blocks, &ctx.map.entities, spec)
        .map_err(|msg| invalid("spray_props", msg, EXP))?;
    push_created_entities(ctx, cmd_bytes, props);
    Ok(())
}

fn exec_apply_batch_prop_fades(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
    snap_to_terrain: bool,
    align_to_normal: bool,
    apply_four_tier_fades: bool,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"apply_batch_prop_fades","targets":[],"snap_to_terrain":true,"align_to_normal":false,"apply_four_tier_fades":true}"#;
    let resolved_ids: Vec<String> = if targets.is_empty() {
        Vec::new()
    } else {
        let mut unique = BTreeSet::new();
        for target in targets {
            let sel = resolve_mutable_targets(ctx.map, target)?;
            for i in sel.entity_indices {
                unique.insert(ctx.map.entities[i].id.clone());
            }
        }
        if unique.is_empty() {
            return Err(invalid(
                "apply_batch_prop_fades",
                "targets did not resolve to any entities",
                EXP,
            ));
        }
        unique.into_iter().collect()
    };

    let modified = smart_snap_and_fade_props(
        &ctx.map.blocks,
        &mut ctx.map.entities,
        &resolved_ids,
        snap_to_terrain,
        align_to_normal,
        apply_four_tier_fades,
    );
    for id in modified {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }
    Ok(())
}

fn exec_dress_base_area(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    center_xy: Option<[f64; 2]>,
    seed: u64,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"dress_base_area","center_xy":[0,0],"seed":42}"#;
    if let Some(c) = center_xy
        && (!c[0].is_finite() || !c[1].is_finite())
    {
        return Err(invalid(
            "dress_base_area",
            "center_xy coordinates must be finite",
            EXP,
        ));
    }

    let props = build_base_dressing_props(&ctx.map.blocks, &ctx.map.entities, center_xy, seed);
    push_created_entities(ctx, cmd_bytes, props);
    Ok(())
}

fn exec_create_water_volume(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &WaterVolumeSpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"create_water_volume","spec":{"name":"lake","min_xy":[0,0],"max_xy":[512,512],"water_z":64,"bottom_z":-64,"water_material":"NATURE/WATER_CANALS03","blend_shoreline_alpha":true,"emit_shoreline_overlays":true,"bind_cubemaps":true}}"#;
    if !spec.min_xy[0].is_finite()
        || !spec.min_xy[1].is_finite()
        || !spec.max_xy[0].is_finite()
        || !spec.max_xy[1].is_finite()
        || !spec.water_z.is_finite()
        || !spec.bottom_z.is_finite()
    {
        return Err(invalid(
            "create_water_volume",
            "water volume coordinates must be finite",
            EXP,
        ));
    }
    if spec.max_xy[0] <= spec.min_xy[0]
        || spec.max_xy[1] <= spec.min_xy[1]
        || spec.water_z <= spec.bottom_z + 4.0
    {
        return Err(invalid(
            "create_water_volume",
            "require max_xy > min_xy and water_z > bottom_z + 4 HU",
            EXP,
        ));
    }
    let clean_name = validate_optional_name(ctx.map, spec.name.as_deref(), "create_water_volume")?;
    let mut normalized = spec.clone();
    normalized.name = clean_name;

    ensure_face_side_ids(&mut ctx.map.blocks, &mut ctx.map.entities);
    let (mut water_block, entities, touched_disp_ids) =
        build_water_volume(&mut ctx.map.blocks, &ctx.map.entities, &normalized)
            .map_err(|msg| invalid("create_water_volume", msg, EXP))?;
    water_block.validate()?;
    if let Ok(bounds) = water_block.bounds() {
        let (lifted, removed) = lift_vis_zones_above(ctx.map, &bounds);
        for id in lifted {
            push_unique_id(&mut ctx.outcome.modified_ids, id);
        }
        for id in removed {
            push_unique_id(&mut ctx.outcome.deleted_ids, id);
        }
    }
    water_block.id = ctx.next_id('b', cmd_bytes, 0);
    ctx.outcome.created_ids.push(water_block.id.clone());
    ctx.map.blocks.push(water_block);

    for id in touched_disp_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }

    // Clear terrestrial trees/bushes submerged inside deep water (preserving natural rocks!).
    let mut kept = Vec::with_capacity(ctx.map.entities.len());
    for ent in ctx.map.entities.drain(..) {
        let drowned_tree = ent.classname.eq_ignore_ascii_case("prop_static")
            && ent
                .properties
                .get("model")
                .is_some_and(|m| SprayKind::Trees.includes(m))
            && ent.origin().is_some_and(|o| {
                o.x >= spec.min_xy[0]
                    && o.x <= spec.max_xy[0]
                    && o.y >= spec.min_xy[1]
                    && o.y <= spec.max_xy[1]
                    && o.z < spec.water_z - 12.0
            });
        if drowned_tree {
            push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);
            continue;
        }
        kept.push(ent);
    }
    ctx.map.entities = kept;

    push_created_entities(ctx, cmd_bytes, entities);
    Ok(())
}

fn entity_sides_entries(ent: &Entity) -> Vec<(String, String)> {
    ent.properties
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("sides"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn entity_block_side_ids(ent: &Entity) -> Vec<Vec<Option<u64>>> {
    ent.blocks
        .iter()
        .map(|b| b.faces.iter().map(|f| f.vmf_side_id).collect())
        .collect()
}

fn exec_bind_water_cubemaps(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
) -> Result<(), CommandError> {
    let prev_entities: Vec<_> = ctx
        .map
        .entities
        .iter()
        .map(|e| (entity_sides_entries(e), entity_block_side_ids(e)))
        .collect();
    let prev_block_sids = snapshot_block_side_ids(ctx);

    let (_updated_count, created) = bind_water_cubemaps_in_map(ctx.map);

    record_changed_block_side_ids(ctx, &prev_block_sids);
    for (i, (before_sides, before_sids)) in prev_entities.iter().enumerate() {
        if let Some(ent) = ctx.map.entities.get(i)
            && (entity_sides_entries(ent) != *before_sides
                || entity_block_side_ids(ent) != *before_sids)
        {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }
    push_created_entities(ctx, cmd_bytes, created);
    Ok(())
}
