//! Deterministic atomic executors for `Command::SetupLift` and `Command::SetupLaunchPad`.

use glam::DVec3;
use omni_map::{Block, Entity, IoConnection};

use crate::command_types_motion::{
    DEFAULT_LAUNCH_ARC_HU, DEFAULT_LAUNCH_PAD_SIZE_HU, DEFAULT_LIFT_BLOCK_DAMAGE,
    DEFAULT_LIFT_CYCLE_WAIT_S, DEFAULT_LIFT_MATERIAL, DEFAULT_LIFT_SPEED_DOWN,
    DEFAULT_LIFT_SPEED_UP, EMPIRES_GRAVITY_HU, LaunchPadSpec, LiftSpec, MAX_LAUNCH_SPEED_HU,
    MAX_LIFT_SPEED_DOWN_HU, SAFE_LANDING_SPEED_HU,
};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_secret_weapons::{
    finite_dvec3, fmt_clean_f64, make_point_entity, next_sub, require_non_empty,
};
use crate::targets::ensure_name_unique;

const LIFT: &str = "setup_lift";
const EXP_LIFT: &str =
    r#"{"cmd":"setup_lift","name":"lift_north","min":[-192,-192,0],"max":[192,192,24],"rise":512}"#;
const PAD: &str = "setup_launch_pad";
const EXP_PAD: &str =
    r#"{"cmd":"setup_launch_pad","name":"geyser_1","origin":[0,0,0],"target":[600,0,256]}"#;
const PAD_HEIGHT_HU: f64 = 48.0;

pub(crate) fn exec_setup_lift(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &LiftSpec,
) -> Result<(), CommandError> {
    let base = require_non_empty(&spec.name, "name", LIFT, EXP_LIFT)?;
    let a = finite_dvec3(spec.min, "min", LIFT, EXP_LIFT)?;
    let b = finite_dvec3(spec.max, "max", LIFT, EXP_LIFT)?;
    let (min, max) = (a.min(b), a.max(b));
    let rise = number(LIFT, EXP_LIFT, "rise", spec.rise, 1.0, 32_768.0)?;
    let up = spec.speed_up.unwrap_or(DEFAULT_LIFT_SPEED_UP);
    let up = number(LIFT, EXP_LIFT, "speed_up", up, 1.0, 1000.0)?;
    let down = spec.speed_down.unwrap_or(DEFAULT_LIFT_SPEED_DOWN);
    let down = number(
        LIFT,
        EXP_LIFT,
        "speed_down (vehicles hang in the air behind a faster platform)",
        down,
        1.0,
        MAX_LIFT_SPEED_DOWN_HU,
    )?;
    let wait = spec.cycle_wait.unwrap_or(DEFAULT_LIFT_CYCLE_WAIT_S);
    let wait = number(LIFT, EXP_LIFT, "cycle_wait", wait, 0.0, 3600.0)?;
    let hurt = spec.block_damage.unwrap_or(DEFAULT_LIFT_BLOCK_DAMAGE);
    let hurt = number(LIFT, EXP_LIFT, "block_damage", hurt, 0.0, 10_000.0)?;
    let material = spec
        .material
        .as_deref()
        .map_or(DEFAULT_LIFT_MATERIAL, str::trim);

    let (go_up, go_down) = (format!("{base}_up"), format!("{base}_down"));
    let start = format!("{base}_start");
    let automatic = wait > 0.0;
    for name in [base, &go_up, &go_down] {
        ensure_name_unique(ctx.map, name, None)?;
    }
    if automatic {
        ensure_name_unique(ctx.map, &start, None)?;
    }

    let map_hash = ctx.map_hash();
    let mut sub = 0u32;
    let mut id = |kind: char| ctx.next_id_with_hash(kind, &map_hash, cmd_bytes, next_sub(&mut sub));
    let block = Block::from_aabb(id('b'), min, max, material)?;
    let mut platform = Entity::brush(id('e'), "func_movelinear", vec![block])
        .with_name(base)
        .with_property("targetname", base)
        .with_property("movedir", "-90 0 0")
        .with_property("movedistance", fmt_clean_f64(rise))
        .with_property("speed", fmt_clean_f64(up))
        .with_property("startposition", "0")
        .with_property("blockdamage", fmt_clean_f64(hurt))
        .with_property("startsound", "plats/elevator_move_loop1.wav")
        .with_property("stopsound", "plats/elevator_stop.wav");
    let side = DVec3::new(max.x + 32.0, max.y, max.z + 32.0);
    let mut relay_up = make_point_entity(id('e'), "logic_relay", &go_up, side);
    relay_up.connections = vec![
        fire("OnTrigger", base, "SetSpeed", &fmt_clean_f64(up), 0.0),
        fire("OnTrigger", base, "Open", "", 0.05),
    ];
    let mut relay_down =
        make_point_entity(id('e'), "logic_relay", &go_down, side - DVec3::Y * 32.0);
    relay_down.connections = vec![
        fire("OnTrigger", base, "SetSpeed", &fmt_clean_f64(down), 0.0),
        fire("OnTrigger", base, "Close", "", 0.05),
    ];
    let mut made = Vec::new();
    if automatic {
        platform.connections = vec![
            fire("OnFullyOpen", &go_down, "Trigger", "", wait),
            fire("OnFullyClosed", &go_up, "Trigger", "", wait),
        ];
        let mut auto = make_point_entity(id('e'), "logic_auto", &start, side - DVec3::Y * 64.0);
        auto.properties.insert("spawnflags".into(), "0".into());
        auto.connections = vec![fire("OnMapSpawn", &go_up, "Trigger", "", wait)];
        made.push(auto);
    }
    made.extend([platform, relay_up, relay_down]);
    push_all(ctx, made);
    Ok(())
}

pub(crate) fn exec_setup_launch_pad(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &LaunchPadSpec,
) -> Result<(), CommandError> {
    let base = require_non_empty(&spec.name, "name", PAD, EXP_PAD)?;
    let origin = finite_dvec3(spec.origin, "origin", PAD, EXP_PAD)?;
    let target = finite_dvec3(spec.target, "target", PAD, EXP_PAD)?;
    let arc = spec.arc.unwrap_or(DEFAULT_LAUNCH_ARC_HU);
    let arc = number(PAD, EXP_PAD, "arc", arc, 32.0, 8192.0)?;
    let size = spec.size.unwrap_or(DEFAULT_LAUNCH_PAD_SIZE_HU);
    let size = number(PAD, EXP_PAD, "size", size, 32.0, 1024.0)?;

    let throw = ballistic_throw(origin, target, arc);
    let allowed = spec.allow_fall_damage.unwrap_or(false);
    if throw.landing_speed > SAFE_LANDING_SPEED_HU && !allowed {
        return Err(invalid(
            PAD,
            format!(
                "soldiers would land with {:.0} HU/s and get hurt (safe: {SAFE_LANDING_SPEED_HU}); lower `arc`, raise `target`, or set allow_fall_damage",
                throw.landing_speed
            ),
            EXP_PAD,
        ));
    }
    if throw.velocity.abs().max_element() > MAX_LAUNCH_SPEED_HU {
        return Err(invalid(
            PAD,
            "target is too far away for one throw (faster than 3000 HU/s); raise `arc` or move it closer",
            EXP_PAD,
        ));
    }

    let sound = spec
        .sound
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let sound_name = format!("{base}_sound");
    ensure_name_unique(ctx.map, base, None)?;
    if sound.is_some() {
        ensure_name_unique(ctx.map, &sound_name, None)?;
    }

    let map_hash = ctx.map_hash();
    let mut sub = 0u32;
    let mut id = |kind: char| ctx.next_id_with_hash(kind, &map_hash, cmd_bytes, next_sub(&mut sub));
    let half = DVec3::new(size * 0.5, size * 0.5, 0.0);
    let top = DVec3::new(0.0, 0.0, PAD_HEIGHT_HU);
    let block = Block::from_aabb(
        id('b'),
        origin - half,
        origin + half + top,
        "TOOLS/TOOLSTRIGGER",
    )?;
    let mut pad = Entity::brush(id('e'), "trigger_multiple", vec![block])
        .with_name(base)
        .with_property("targetname", base)
        .with_property("spawnflags", "1")
        .with_property("wait", "0.5")
        .with_property("StartDisabled", "0");
    let v = throw.velocity;
    let kick = format!(
        "basevelocity {} {} {}",
        fmt_clean_f64(v.x.round()),
        fmt_clean_f64(v.y.round()),
        fmt_clean_f64(v.z.round())
    );
    pad.connections = vec![fire("OnStartTouch", "!activator", "AddOutput", &kick, 0.0)];
    let mut made = Vec::new();
    if let Some(file) = sound {
        pad.connections
            .push(fire("OnStartTouch", &sound_name, "PlaySound", "", 0.0));
        let mut noise = make_point_entity(id('e'), "ambient_generic", &sound_name, origin + top);
        for (key, value) in [
            ("message", file),
            ("health", "10"),
            ("pitch", "100"),
            ("pitchstart", "100"),
            ("radius", "1800"),
            ("spawnflags", "48"),
        ] {
            noise.properties.insert(key.to_owned(), value.to_owned());
        }
        made.push(noise);
    }
    made.push(pad);
    push_all(ctx, made);
    Ok(())
}

pub(crate) struct Throw {
    pub(crate) velocity: DVec3,
    pub(crate) landing_speed: f64,
}

/// Start velocity for an arc that peaks `arc` above the higher spot and comes down on `target`.
pub(crate) fn ballistic_throw(origin: DVec3, target: DVec3, arc: f64) -> Throw {
    let peak = origin.z.max(target.z) + arc;
    let rise_speed = (2.0 * EMPIRES_GRAVITY_HU * (peak - origin.z)).sqrt();
    let landing_speed = (2.0 * EMPIRES_GRAVITY_HU * (peak - target.z)).sqrt();
    let seconds = (rise_speed + landing_speed) / EMPIRES_GRAVITY_HU;
    let flat = (target - origin).truncate() / seconds;
    Throw {
        velocity: flat.extend(rise_speed),
        landing_speed,
    }
}

pub(crate) fn number(
    command: &'static str,
    expected: &'static str,
    field: &str,
    value: f64,
    low: f64,
    high: f64,
) -> Result<f64, CommandError> {
    if value.is_finite() && (low..=high).contains(&value) {
        return Ok(value);
    }
    Err(invalid(
        command,
        format!("{field} must be between {low} and {high}, got {value}"),
        expected,
    ))
}

pub(crate) fn fire(
    output: &str,
    target: &str,
    input: &str,
    parameter: &str,
    delay: f64,
) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: parameter.to_owned(),
        delay,
        refire_count: -1,
    }
}

pub(crate) fn push_all(ctx: &mut ExecContext<'_>, entities: Vec<Entity>) {
    for ent in entities {
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
}
