use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use omni_map::{
    Aabb, Block, CheckContext, EmpiresCamoSkin, Entity, find_empires_template,
    find_unrestricted_buildable_roofs, sample_displacement_height_at,
};

use crate::anchor::resolve_position;
use crate::command::{Command, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::{find_entity_block, find_single_block_index, format_origin, push_unique_id};

const GRID_HU: f64 = 16.0;
/// Empires restriction brush entities (`emp_comm_restrict`, `emp_mine_restrict`) do not hide
/// `TOOLS/TOOLSTRIGGER` in C++ `Spawn()`; official Empires BSPs emit `TOOLS/TOOLSNODRAW`.
const RESTRICT_MATERIAL: &str = "TOOLS/TOOLSNODRAW";
const VF_EXIT_LANE_FORWARD_HU: f64 = 416.0;
const VF_MINE_RESTRICT_SIZE_XY: [f64; 2] = [384.0, 384.0];
const VF_MINE_RESTRICT_HEIGHT_HU: f64 = 192.0;
const ROOF_COVERAGE_PROBE_HEIGHT_HU: f64 = 32.0;

pub(crate) fn exec_empires_61b(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::PlaceEmpiresTemplate {
            classname,
            origin,
            yaw_deg,
            with_mine_restrict,
        } => exec_place_empires_template(
            ctx,
            cmd_bytes,
            classname,
            origin,
            *yaw_deg,
            *with_mine_restrict,
        ),
        Command::RestrictBuildableRoofs {
            block_ids,
            height_hu,
        } => exec_restrict_buildable_roofs(ctx, cmd_bytes, block_ids, *height_hu),
        Command::SyncBiomeCamoSkin { skin } => exec_sync_biome_camo_skin(ctx, cmd_bytes, *skin),
        _ => unreachable!("non-empires-61b command routed to exec_empires_61b"),
    }
}

fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 { 0.0 } else { v }
}

fn snap_nearest_16(v: f64) -> f64 {
    clean_zero((v / GRID_HU).round() * GRID_HU)
}

fn snap_floor_16(v: f64) -> f64 {
    clean_zero((v / GRID_HU).floor() * GRID_HU)
}

fn snap_ceil_16(v: f64) -> f64 {
    clean_zero((v / GRID_HU).ceil() * GRID_HU)
}

fn make_box_block(
    id: String,
    min: DVec3,
    max: DVec3,
    material: &str,
) -> Result<Block, CommandError> {
    let block = Block::from_aabb(id, min, max, material)?;
    block.validate()?;
    Ok(block)
}

fn snapped_centered_box(
    center_xy: DVec2,
    size_xy: [f64; 2],
    z_base: f64,
    height: f64,
) -> (DVec3, DVec3) {
    let cx = snap_nearest_16(center_xy.x);
    let cy = snap_nearest_16(center_xy.y);
    let hx = snap_ceil_16(size_xy[0] * 0.5).max(GRID_HU);
    let hy = snap_ceil_16(size_xy[1] * 0.5).max(GRID_HU);
    let z0 = snap_nearest_16(z_base);
    let hz = snap_ceil_16(height).max(GRID_HU);
    (
        DVec3::new(cx - hx, cy - hy, z0),
        DVec3::new(cx + hx, cy + hy, z0 + hz),
    )
}

fn comm_restrict_covers_roof_center(roof_min: DVec3, roof_max: DVec3, other: &Aabb) -> bool {
    let cx = (roof_min.x + roof_max.x) * 0.5;
    let cy = (roof_min.y + roof_max.y) * 0.5;
    other.min.x <= cx
        && cx <= other.max.x
        && other.min.y <= cy
        && cy <= other.max.y
        && other.min.z <= roof_max.z + ROOF_COVERAGE_PROBE_HEIGHT_HU
        && other.max.z >= roof_max.z
}

fn exec_place_empires_template(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    classname: &str,
    origin_spec: &PositionSpec,
    yaw_deg: f64,
    with_mine_restrict: bool,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_empires_template","classname":"emp_building_imp_vehiclefactory","origin":[0,0,0],"yaw_deg":0,"with_mine_restrict":true}"#;
    let Some(tmpl) = find_empires_template(classname) else {
        return Err(invalid(
            "place_empires_template",
            format!("unknown Empires template classname `{}`", classname.trim()),
            EXP,
        ));
    };
    if !yaw_deg.is_finite() {
        return Err(invalid(
            "place_empires_template",
            "yaw_deg must be finite",
            EXP,
        ));
    }
    let origin = resolve_position(ctx.map, origin_spec)?;
    if !origin.is_finite() {
        return Err(invalid(
            "place_empires_template",
            "resolved origin must be finite",
            EXP,
        ));
    }

    if tmpl.is_solid {
        let (min, max) = snapped_centered_box(
            origin.truncate(),
            [tmpl.default_size_hu[0], tmpl.default_size_hu[1]],
            origin.z,
            tmpl.default_size_hu[2],
        );
        let bid = ctx.next_id('b', cmd_bytes, 0);
        let block = make_box_block(bid, min, max, tmpl.default_material)?;
        let eid = ctx.next_id('e', cmd_bytes, 0);
        let mut entity = Entity::brush(eid.clone(), tmpl.classname, vec![block]);
        for &(k, v) in tmpl.default_props {
            entity.properties.insert(k.to_string(), v.to_string());
        }
        ctx.map.entities.push(entity);
        ctx.outcome.created_ids.push(eid);
        return Ok(());
    }

    let eid = ctx.next_id('e', cmd_bytes, 0);
    let mut entity = Entity::point(eid.clone(), tmpl.classname);
    for &(k, v) in tmpl.default_props {
        entity.properties.insert(k.to_string(), v.to_string());
    }
    let pt_origin = DVec3::new(origin.x, origin.y, origin.z + tmpl.ground_offset_hu);
    entity
        .properties
        .insert("origin".to_string(), format_origin(pt_origin));
    entity.properties.insert(
        "angles".to_string(),
        format!("0 {:.1} 0", clean_zero(yaw_deg)),
    );
    ctx.map.entities.push(entity);
    ctx.outcome.created_ids.push(eid);

    if tmpl.has_vf_exit_lane && with_mine_restrict {
        let fwd = DVec2::from_angle(yaw_deg.to_radians());
        let lane_center = origin.truncate() + fwd * VF_EXIT_LANE_FORWARD_HU;
        let lane_z =
            sample_displacement_height_at(&ctx.map.blocks, lane_center.x, lane_center.y, None)
                .unwrap_or(origin.z);
        let z_lo = origin.z.min(lane_z);
        let z_hi = origin.z.max(lane_z) + VF_MINE_RESTRICT_HEIGHT_HU;
        let (min, max) = snapped_centered_box(
            lane_center,
            VF_MINE_RESTRICT_SIZE_XY,
            z_lo,
            (z_hi - z_lo).max(VF_MINE_RESTRICT_HEIGHT_HU),
        );
        let bid = ctx.next_id('b', cmd_bytes, 1);
        let block = make_box_block(bid, min, max, RESTRICT_MATERIAL)?;
        let mid = ctx.next_id('e', cmd_bytes, 2);
        let mut restrict = Entity::brush(mid.clone(), "emp_mine_restrict", vec![block]);
        if let Some(mr_tmpl) = find_empires_template("emp_mine_restrict") {
            for &(k, v) in mr_tmpl.default_props {
                restrict.properties.insert(k.to_string(), v.to_string());
            }
        }
        ctx.map.entities.push(restrict);
        ctx.outcome.created_ids.push(mid);
    }

    Ok(())
}

fn collect_existing_comm_restricts(ctx: &ExecContext<'_>) -> Result<Vec<Aabb>, CommandError> {
    let mut out = Vec::new();
    for ent in &ctx.map.entities {
        if ent.classname.eq_ignore_ascii_case("emp_comm_restrict") {
            for blk in &ent.blocks {
                out.push(blk.bounds()?);
            }
        }
    }
    Ok(out)
}

fn exec_restrict_buildable_roofs(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    block_ids: &[String],
    height_hu: f64,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"restrict_buildable_roofs","block_ids":[],"height_hu":192}"#;
    if !height_hu.is_finite() || height_hu < 32.0 {
        return Err(invalid(
            "restrict_buildable_roofs",
            "height_hu must be finite and >= 32",
            EXP,
        ));
    }
    let clamped_h = height_hu.clamp(64.0, 512.0);

    let roofs: Vec<(DVec3, DVec3)> = if block_ids.is_empty() {
        find_unrestricted_buildable_roofs(ctx.map, &CheckContext::default())
            .into_iter()
            .map(|hit| {
                (
                    DVec3::from_array(hit.roof_min),
                    DVec3::from_array(hit.roof_max),
                )
            })
            .collect()
    } else {
        let mut seen = BTreeSet::new();
        let mut out = Vec::with_capacity(block_ids.len());
        for target in block_ids {
            let block = match find_single_block_index(ctx.map, target) {
                Ok(idx) => &ctx.map.blocks[idx],
                Err(CommandError::TargetNotFound { .. }) => {
                    let Some((eidx, bidx)) = find_entity_block(ctx.map, target)? else {
                        return Err(CommandError::TargetNotFound {
                            target: target.clone(),
                        });
                    };
                    &ctx.map.entities[eidx].blocks[bidx]
                }
                Err(err) => return Err(err),
            };
            if seen.insert(block.id.clone()) {
                let bounds = block.bounds()?;
                out.push((bounds.min, bounds.max));
            }
        }
        out
    };

    let mut existing = collect_existing_comm_restricts(ctx)?;
    let mut created_entities = Vec::new();
    for (idx, (roof_min, roof_max)) in roofs.into_iter().enumerate() {
        let x0 = snap_floor_16(roof_min.x);
        let y0 = snap_floor_16(roof_min.y);
        let x1 = snap_ceil_16(roof_max.x).max(x0 + GRID_HU);
        let y1 = snap_ceil_16(roof_max.y).max(y0 + GRID_HU);
        let min = DVec3::new(x0, y0, roof_max.z);
        let max = DVec3::new(x1, y1, roof_max.z + clamped_h);
        if existing
            .iter()
            .any(|b| comm_restrict_covers_roof_center(roof_min, roof_max, b))
        {
            continue;
        }
        let bid = ctx.next_id('b', cmd_bytes, (idx as u32) * 2);
        let eid = ctx.next_id('e', cmd_bytes, (idx as u32) * 2 + 1);
        let block = make_box_block(bid, min, max, RESTRICT_MATERIAL)?;
        existing.push(Aabb { min, max });
        created_entities.push(Entity::brush(eid, "emp_comm_restrict", vec![block]));
    }

    for ent in created_entities {
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
    Ok(())
}

fn exec_sync_biome_camo_skin(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    skin: u8,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"sync_biome_camo_skin","skin":2}"#;
    let Some(camo) = EmpiresCamoSkin::from_u8(skin) else {
        return Err(invalid(
            "sync_biome_camo_skin",
            format!("skin must be in 0..=6, got {skin}"),
            EXP,
        ));
    };
    let skin_val = camo.as_u8().to_string();
    let mut updated_any = false;
    for ent in &mut ctx.map.entities {
        if ent.classname.eq_ignore_ascii_case("emp_info_params") {
            let stale_keys: Vec<String> = ent
                .properties
                .keys()
                .filter(|k| k.eq_ignore_ascii_case("skin") && k.as_str() != "Skin")
                .cloned()
                .collect();
            for key in stale_keys {
                ent.properties.remove(&key);
            }
            ent.properties.insert("Skin".to_string(), skin_val.clone());
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
            updated_any = true;
        }
    }
    if !updated_any {
        let eid = ctx.next_id('e', cmd_bytes, 0);
        let mut ent = Entity::point(eid.clone(), "emp_info_params");
        if let Some(tmpl) = find_empires_template("emp_info_params") {
            for &(k, v) in tmpl.default_props {
                ent.properties.insert(k.to_string(), v.to_string());
            }
        }
        ent.properties
            .insert("origin".to_string(), "0 0 128".to_string());
        ent.properties.insert("Skin".to_string(), skin_val);
        ctx.map.entities.push(ent);
        ctx.outcome.created_ids.push(eid);
    }
    Ok(())
}
