//! Deterministic atomic executor for `Command::SetupPortalPair`.
//!
//! Zero `std::fs`, zero `unsafe`, zero raw stdlib float trig (`glam` `libm` only).

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use omni_map::{Block, Entity};

use crate::command_types_secret::{
    DEFAULT_PORTAL_LANE_OFFSET_HU, DEFAULT_PORTAL_OPENING_SIZE_HU, PortalPairSpec,
    is_valid_empires_chassis,
};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_secret_weapons::{
    clean_zero, finite_dvec3, fmt_clean_f64, make_point_entity, next_sub, require_non_empty,
};
use crate::targets::{ensure_name_unique, format_origin};

const EXP_PORTAL_PAIR: &str = r#"{"cmd":"setup_portal_pair","name":"rift_north","side_a":[0,0,128],"side_b":[4096,0,128],"yaw_a":0,"yaw_b":180}"#;

const TRIGGER_MATERIAL: &str = "TOOLS/TOOLSTRIGGER";
/// Official Empires restriction brush entities (`emp_mine_restrict`, `emp_comm_restrict`)
/// use `TOOLS/TOOLSNODRAW` because C++ `Spawn()` does not hide `TOOLS/TOOLSTRIGGER`.
const RESTRICT_MATERIAL: &str = "TOOLS/TOOLSNODRAW";

const APRON_LENGTH_HU: f64 = 512.0;
const APRON_MIN_WIDTH_HU: f64 = 512.0;
const APRON_MIN_HEIGHT_HU: f64 = 256.0;
const CUSHION_SIZE_HU: [f64; 3] = [768.0, 768.0, 640.0];

pub(crate) fn exec_setup_portal_pair(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &PortalPairSpec,
) -> Result<(), CommandError> {
    let base = require_non_empty(&spec.name, "name", "setup_portal_pair", EXP_PORTAL_PAIR)?;
    let side_a = finite_dvec3(spec.side_a, "side_a", "setup_portal_pair", EXP_PORTAL_PAIR)?;
    let side_b = finite_dvec3(spec.side_b, "side_b", "setup_portal_pair", EXP_PORTAL_PAIR)?;
    if !spec.yaw_a.is_finite() || !spec.yaw_b.is_finite() {
        return Err(invalid(
            "setup_portal_pair",
            "yaw_a and yaw_b must be finite angles in degrees",
            EXP_PORTAL_PAIR,
        ));
    }

    let opening = finite_dvec3(
        spec.opening_size.unwrap_or(DEFAULT_PORTAL_OPENING_SIZE_HU),
        "opening_size",
        "setup_portal_pair",
        EXP_PORTAL_PAIR,
    )?;
    if opening.x <= 0.0 || opening.y <= 0.0 || opening.z <= 0.0 {
        return Err(invalid(
            "setup_portal_pair",
            "opening_size components must all be strictly positive",
            EXP_PORTAL_PAIR,
        ));
    }

    let lane_offset = spec.lane_offset_hu.unwrap_or(DEFAULT_PORTAL_LANE_OFFSET_HU);
    if !lane_offset.is_finite() || lane_offset <= 0.0 {
        return Err(invalid(
            "setup_portal_pair",
            format!("lane_offset_hu must be finite and > 0.0, got {lane_offset}"),
            EXP_PORTAL_PAIR,
        ));
    }

    let chassis_list = validate_chassis_filter(spec.chassis_filter.as_deref())?;
    let add_aprons = spec.exit_apron_restrict.unwrap_or(true);
    let add_cushion = spec.low_g_cushion_b.unwrap_or(false);

    let names = PortalNames::new(base, chassis_list.len(), add_aprons, add_cushion);
    for nm in names.all_names() {
        ensure_name_unique(ctx.map, &nm, None)?;
    }

    let map_hash = ctx.map_hash();
    let mut sub_idx = 0u32;
    let mut created: Vec<Entity> = Vec::new();

    let (fwd_a, right_a) = yaw_basis(spec.yaw_a);
    let (fwd_b, right_b) = yaw_basis(spec.yaw_b);
    let half_lane = lane_offset * 0.5;

    let pos_a_out = side_a + right_a * half_lane;
    let pos_a_in = side_a - right_a * half_lane;
    let pos_b_out = side_b + right_b * half_lane;
    let pos_b_in = side_b - right_b * half_lane;

    let filter_target = build_chassis_filters(
        ctx,
        &map_hash,
        cmd_bytes,
        &mut sub_idx,
        base,
        &chassis_list,
        (side_a + side_b) * 0.5,
        &mut created,
    );

    let portal_defs = [
        (
            names.a_out.as_str(),
            pos_a_out,
            spec.yaw_a,
            Some(names.b_in.as_str()),
            filter_target.as_deref(),
            false,
        ),
        (names.b_in.as_str(), pos_b_in, spec.yaw_b, None, None, true),
        (
            names.b_out.as_str(),
            pos_b_out,
            spec.yaw_b,
            Some(names.a_in.as_str()),
            filter_target.as_deref(),
            false,
        ),
        (names.a_in.as_str(), pos_a_in, spec.yaw_a, None, None, true),
    ];

    for (pname, center, yaw, remote, filtername, start_disabled) in portal_defs {
        let block = make_rotated_box(
            ctx.next_id_with_hash('b', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
            center,
            opening,
            yaw,
            TRIGGER_MATERIAL,
        )?;
        let mut ent = Entity::brush(
            ctx.next_id_with_hash('e', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
            "trigger_portal",
            vec![block],
        )
        .with_name(pname)
        .with_property("targetname", pname)
        .with_property("origin", format_origin(center))
        .with_property("angles", fmt_yaw_angles(yaw))
        .with_property("StartDisabled", if start_disabled { "1" } else { "0" })
        .with_property("spawnflags", "64");
        if let Some(rm) = remote {
            ent.properties
                .insert("RemotePortal".to_owned(), rm.to_owned());
        }
        if let Some(fnm) = filtername {
            ent.properties
                .insert("filtername".to_owned(), fnm.to_owned());
        }
        created.push(ent);
    }

    for (lname, pos, yaw) in [
        (names.a_exit_landmark.as_str(), pos_a_in, spec.yaw_a),
        (names.b_exit_landmark.as_str(), pos_b_in, spec.yaw_b),
    ] {
        let mut lm = make_point_entity(
            ctx.next_id_with_hash('e', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
            "info_target",
            lname,
            pos,
        );
        lm.properties
            .insert("angles".to_owned(), fmt_yaw_angles(yaw));
        created.push(lm);
    }

    if add_aprons {
        push_exit_aprons(
            ctx,
            &map_hash,
            cmd_bytes,
            &mut sub_idx,
            opening,
            pos_a_in,
            fwd_a,
            spec.yaw_a,
            pos_b_in,
            fwd_b,
            spec.yaw_b,
            &names,
            &mut created,
        )?;
    }

    if add_cushion {
        push_low_g_cushion(
            ctx,
            &map_hash,
            cmd_bytes,
            &mut sub_idx,
            opening,
            pos_b_in,
            spec.yaw_b,
            &names,
            &mut created,
        )?;
    }

    for ent in created {
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_exit_aprons(
    ctx: &mut ExecContext<'_>,
    map_hash: &blake3::Hash,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    opening: DVec3,
    pos_a_in: DVec3,
    fwd_a: DVec3,
    yaw_a: f64,
    pos_b_in: DVec3,
    fwd_b: DVec3,
    yaw_b: f64,
    names: &PortalNames,
    out: &mut Vec<Entity>,
) -> Result<(), CommandError> {
    let apron_size = DVec3::new(
        APRON_LENGTH_HU,
        opening.y.max(APRON_MIN_WIDTH_HU),
        opening.z.max(APRON_MIN_HEIGHT_HU),
    );
    let apron_fwd_dist = opening.x * 0.5 + APRON_LENGTH_HU * 0.5;
    let apron_z_shift = (apron_size.z - opening.z) * 0.5;
    let apron_sides = [
        (
            pos_a_in + fwd_a * apron_fwd_dist + DVec3::new(0.0, 0.0, apron_z_shift),
            yaw_a,
            names.a_mine_restrict.as_str(),
            names.a_comm_restrict.as_str(),
        ),
        (
            pos_b_in + fwd_b * apron_fwd_dist + DVec3::new(0.0, 0.0, apron_z_shift),
            yaw_b,
            names.b_mine_restrict.as_str(),
            names.b_comm_restrict.as_str(),
        ),
    ];
    for (center, yaw, mine_name, comm_name) in apron_sides {
        for (cls, ename) in [
            ("emp_mine_restrict", mine_name),
            ("emp_comm_restrict", comm_name),
        ] {
            let blk = make_rotated_box(
                ctx.next_id_with_hash('b', map_hash, cmd_bytes, next_sub(sub_idx)),
                center,
                apron_size,
                yaw,
                RESTRICT_MATERIAL,
            )?;
            let mut ent = Entity::brush(
                ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx)),
                cls,
                vec![blk],
            );
            ent.name = Some(ename.to_owned());
            ent.properties
                .insert("targetname".to_owned(), ename.to_owned());
            out.push(ent);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_low_g_cushion(
    ctx: &mut ExecContext<'_>,
    map_hash: &blake3::Hash,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    opening: DVec3,
    pos_b_in: DVec3,
    yaw_b: f64,
    names: &PortalNames,
    out: &mut Vec<Entity>,
) -> Result<(), CommandError> {
    let cushion_size = DVec3::from_array(CUSHION_SIZE_HU);
    let cushion_center = DVec3::new(
        pos_b_in.x,
        pos_b_in.y,
        pos_b_in.z - opening.z * 0.5 - cushion_size.z * 0.5,
    );

    let vphys_blk = make_rotated_box(
        ctx.next_id_with_hash('b', map_hash, cmd_bytes, next_sub(sub_idx)),
        cushion_center,
        cushion_size,
        yaw_b,
        TRIGGER_MATERIAL,
    )?;
    let vphys = Entity::brush(
        ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx)),
        "trigger_vphysics_motion",
        vec![vphys_blk],
    )
    .with_name(names.b_vphys_cushion.clone())
    .with_property("targetname", names.b_vphys_cushion.clone())
    .with_property("origin", format_origin(cushion_center))
    .with_property("StartDisabled", "0")
    .with_property("spawnflags", "8")
    .with_property("SetGravityScale", "0.25")
    .with_property("SetVelocityLimit", "420")
    .with_property("SetVelocityLimitDelta", "900");
    out.push(vphys);

    let grav_blk = make_rotated_box(
        ctx.next_id_with_hash('b', map_hash, cmd_bytes, next_sub(sub_idx)),
        cushion_center,
        cushion_size,
        yaw_b,
        TRIGGER_MATERIAL,
    )?;
    let grav = Entity::brush(
        ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx)),
        "trigger_gravity",
        vec![grav_blk],
    )
    .with_name(names.b_grav_cushion.clone())
    .with_property("targetname", names.b_grav_cushion.clone())
    .with_property("origin", format_origin(cushion_center))
    .with_property("StartDisabled", "0")
    .with_property("spawnflags", "1")
    .with_property("gravity", "0.3");
    out.push(grav);
    Ok(())
}

struct PortalNames {
    a_out: String,
    a_in: String,
    b_out: String,
    b_in: String,
    a_exit_landmark: String,
    b_exit_landmark: String,
    a_mine_restrict: String,
    a_comm_restrict: String,
    b_mine_restrict: String,
    b_comm_restrict: String,
    b_vphys_cushion: String,
    b_grav_cushion: String,
    filter_names: Vec<String>,
    add_aprons: bool,
    add_cushion: bool,
}

impl PortalNames {
    fn new(base: &str, chassis_count: usize, add_aprons: bool, add_cushion: bool) -> Self {
        let mut filter_names = Vec::new();
        for i in 0..chassis_count {
            filter_names.push(format!("{base}_filter_{i}"));
        }
        if chassis_count > 1 {
            filter_names.push(format!("{base}_filter"));
            let mut rem = chassis_count;
            let mut chain_idx = 2usize;
            while rem > 5 {
                filter_names.push(format!("{base}_filter_multi_{chain_idx}"));
                rem -= 4;
                chain_idx += 1;
            }
        }
        Self {
            a_out: format!("{base}_a_out"),
            a_in: format!("{base}_a_in"),
            b_out: format!("{base}_b_out"),
            b_in: format!("{base}_b_in"),
            a_exit_landmark: format!("{base}_a_exit_landmark"),
            b_exit_landmark: format!("{base}_b_exit_landmark"),
            a_mine_restrict: format!("{base}_a_apron_mine_restrict"),
            a_comm_restrict: format!("{base}_a_apron_comm_restrict"),
            b_mine_restrict: format!("{base}_b_apron_mine_restrict"),
            b_comm_restrict: format!("{base}_b_apron_comm_restrict"),
            b_vphys_cushion: format!("{base}_b_cushion_vphysics"),
            b_grav_cushion: format!("{base}_b_cushion_gravity"),
            filter_names,
            add_aprons,
            add_cushion,
        }
    }

    fn all_names(&self) -> Vec<String> {
        let mut out = vec![
            self.a_out.clone(),
            self.a_in.clone(),
            self.b_out.clone(),
            self.b_in.clone(),
            self.a_exit_landmark.clone(),
            self.b_exit_landmark.clone(),
        ];
        out.extend(self.filter_names.iter().cloned());
        if self.add_aprons {
            out.push(self.a_mine_restrict.clone());
            out.push(self.a_comm_restrict.clone());
            out.push(self.b_mine_restrict.clone());
            out.push(self.b_comm_restrict.clone());
        }
        if self.add_cushion {
            out.push(self.b_vphys_cushion.clone());
            out.push(self.b_grav_cushion.clone());
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn build_chassis_filters(
    ctx: &mut ExecContext<'_>,
    map_hash: &blake3::Hash,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    base: &str,
    chassis_list: &[String],
    origin: DVec3,
    out: &mut Vec<Entity>,
) -> Option<String> {
    if chassis_list.is_empty() {
        return None;
    }
    let mut leaf_names = Vec::with_capacity(chassis_list.len());
    for (i, chassis) in chassis_list.iter().enumerate() {
        let fname = format!("{base}_filter_{i}");
        let mut filt = make_point_entity(
            ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx)),
            "emp_filter_activator_chassisname",
            &fname,
            origin + DVec3::new(0.0, 0.0, (i as f64) * 16.0),
        );
        filt.properties
            .insert("filterchassisname".to_owned(), chassis.clone());
        filt.properties.insert("Negated".to_owned(), "0".to_owned());
        out.push(filt);
        leaf_names.push(fname);
    }
    if leaf_names.len() == 1 {
        return Some(leaf_names.remove(0));
    }

    // Source `filter_multi` supports 5 slots (`Filter01`..`Filter05`); chain OR nodes if > 5.
    let root_name = format!("{base}_filter");
    let mut cursor = 0usize;
    let mut chain_idx = 1usize;
    while cursor < leaf_names.len() {
        let remaining = leaf_names.len() - cursor;
        let node_name = if chain_idx == 1 {
            root_name.clone()
        } else {
            format!("{base}_filter_multi_{chain_idx}")
        };
        let mut multi = make_point_entity(
            ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx)),
            "filter_multi",
            &node_name,
            origin + DVec3::new(32.0, 0.0, ((chain_idx - 1) as f64) * 16.0),
        );
        multi
            .properties
            .insert("filtertype".to_owned(), "1".to_owned());
        multi
            .properties
            .insert("Negated".to_owned(), "0".to_owned());

        let take = if remaining <= 5 { remaining } else { 4 };
        for slot in 0..take {
            let key = format!("Filter0{}", slot + 1);
            multi
                .properties
                .insert(key, leaf_names[cursor + slot].clone());
        }
        cursor += take;
        if cursor < leaf_names.len() {
            let next_node = format!("{base}_filter_multi_{}", chain_idx + 1);
            multi.properties.insert("Filter05".to_owned(), next_node);
        }
        out.push(multi);
        chain_idx += 1;
    }
    Some(root_name)
}

fn validate_chassis_filter(raw: Option<&[String]>) -> Result<Vec<String>, CommandError> {
    let Some(items) = raw else {
        return Ok(Vec::new());
    };
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for entry in items {
        let trimmed = entry.trim();
        if !is_valid_empires_chassis(trimmed) {
            let hint = if trimmed.eq_ignore_ascii_case("NF Arty Tank") {
                " (did you mean exact Empires FGD name `NF Aty Tank`?)"
            } else if trimmed.eq_ignore_ascii_case("NF Medium Tank") {
                " (did you mean exact Empires FGD name `NF Med Tank`?)"
            } else if trimmed.eq_ignore_ascii_case("Imperial Medium Tank") {
                " (did you mean exact Empires FGD name `Imperial Med Tank`?)"
            } else {
                ""
            };
            return Err(invalid(
                "setup_portal_pair",
                format!("unknown Empires chassis name `{trimmed}`{hint}"),
                EXP_PORTAL_PAIR,
            ));
        }
        if seen.insert(trimmed.to_owned()) {
            out.push(trimmed.to_owned());
        }
    }
    Ok(out)
}

fn yaw_basis(yaw_deg: f64) -> (DVec3, DVec3) {
    let f2 = DVec2::from_angle(yaw_deg.to_radians());
    let fwd = DVec3::new(clean_zero(f2.x), clean_zero(f2.y), 0.0);
    let right = DVec3::new(clean_zero(f2.y), clean_zero(-f2.x), 0.0);
    (fwd, right)
}

fn make_rotated_box(
    id: String,
    center: DVec3,
    size: DVec3,
    yaw_deg: f64,
    material: &str,
) -> Result<Block, CommandError> {
    let half = size * 0.5;
    let mut blk = Block::from_aabb(id, center - half, center + half, material)?;
    if yaw_deg.abs() > 1e-9 {
        blk.rotate_around(center, DVec3::Z, yaw_deg)?;
    }
    blk.validate()?;
    Ok(blk)
}

fn fmt_yaw_angles(yaw_deg: f64) -> String {
    format!("0 {} 0", fmt_clean_f64(yaw_deg))
}
