use glam::DVec3;
use omni_map::{
    ArchShapeSpec, Block, Entity, IoConnection, extrude_polygon_2d, generate_arch_shape,
};

use crate::error::CommandError;
use crate::exec_polygon::apply_preset_defaults;
use crate::exec_recipes::{METAL_WALL, RecipeOutput};
use crate::targets::format_origin;

pub(crate) fn build_blast_gate(
    prefix: &str,
    width_hu: Option<f64>,
    length_hu: Option<f64>,
    height_hu: Option<f64>,
    wall_mat: &str,
    liner_mat: &str,
) -> Result<RecipeOutput, CommandError> {
    let clear_w = width_hu.unwrap_or(320.0).max(256.0);
    let clear_h = height_hu.unwrap_or(256.0).max(192.0);
    let tunnel_len = length_hu.unwrap_or(320.0).max(192.0);
    let wall_t = 32.0;
    let arch_rise = (clear_h * 0.35).clamp(64.0, 112.0);
    let wall_h = clear_h - arch_rise;
    let (hw, hl) = (clear_w * 0.5, tunnel_len * 0.5);
    let z_spring = wall_t + wall_h;
    let z_crown = z_spring + arch_rise;
    let z_top = z_crown + wall_t;

    let mut out = RecipeOutput::new();
    let tunnel_spec = ArchShapeSpec::Tunnel {
        origin: DVec3::ZERO,
        clear_width_hu: clear_w,
        length_hu: tunnel_len,
        wall_height_hu: wall_h,
        arch_rise_hu: arch_rise,
        thickness_hu: wall_t,
        segments: 8,
        yaw_deg: 0.0,
        wall_material: wall_mat.to_string(),
        liner_material: liner_mat.to_string(),
        seal_collar: true,
    };
    out.blocks
        .extend(generate_arch_shape(&tunnel_spec, prefix)?);

    // Portal cheek piers + overhanging alpine cornice lintel framing the front (+Y) portal.
    let cheek_d = 32.0;
    out.push_box(
        format!("{prefix}_cheek_left"),
        [-hw - wall_t - 16.0, hl, 0.0],
        [-hw, hl + cheek_d, z_top],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_cheek_right"),
        [hw, hl, 0.0],
        [hw + wall_t + 16.0, hl + cheek_d, z_top],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_cornice"),
        [-hw - wall_t - 32.0, hl, z_crown],
        [hw + wall_t + 32.0, hl + cheek_d + 16.0, z_top + 24.0],
        wall_mat,
    )?;

    // Splayed concrete wing walls funneling Heavy Tanks smoothly into the portal.
    let wing_y0 = hl + cheek_d;
    let wing_len = 128.0;
    let wing_flare = 72.0;
    let wing_t = 32.0;
    let wing_top_z = z_spring + 32.0;
    let left_wing_xy = [
        [-hw - wing_t, wing_y0],
        [-hw, wing_y0],
        [-hw - wing_flare, wing_y0 + wing_len],
        [-hw - wing_t - wing_flare, wing_y0 + wing_len],
    ];
    let right_wing_xy = [
        [hw, wing_y0],
        [hw + wing_t, wing_y0],
        [hw + wing_t + wing_flare, wing_y0 + wing_len],
        [hw + wing_flare, wing_y0 + wing_len],
    ];
    for (idx, blk) in extrude_polygon_2d(&left_wing_xy, 0.0, wing_top_z, wall_mat)?
        .into_iter()
        .enumerate()
    {
        let label = if idx == 0 {
            format!("{prefix}_wing_left")
        } else {
            format!("{prefix}_wing_left_{:02}", idx + 1)
        };
        out.blocks.push((label, blk));
    }
    for (idx, blk) in extrude_polygon_2d(&right_wing_xy, 0.0, wing_top_z, wall_mat)?
        .into_iter()
        .enumerate()
    {
        let label = if idx == 0 {
            format!("{prefix}_wing_right")
        } else {
            format!("{prefix}_wing_right_{:02}", idx + 1)
        };
        out.blocks.push((label, blk));
    }

    // Recessed split double func_door blast leaves with 2 HU center seam and Starts Locked flag.
    let door_y0 = hl - 28.0;
    let door_y1 = hl - 12.0;
    let left_door_name = format!("{prefix}_door_left");
    let right_door_name = format!("{prefix}_door_right");
    out.entities.push((
        left_door_name.clone(),
        build_blast_door(
            &left_door_name,
            [-hw, door_y0, wall_t],
            [-1.0, door_y1, z_crown],
            "0 180 0",
        )?,
    ));
    out.entities.push((
        right_door_name.clone(),
        build_blast_door(
            &right_door_name,
            [1.0, door_y0, wall_t],
            [hw, door_y1, z_crown],
            "0 0 0",
        )?,
    ));

    // Relay unlocking both leaves before opening (100% valid omni-logic I/O targets).
    let relay_name = format!("{prefix}_open_relay");
    let mut relay = Entity::point("", "logic_relay");
    relay
        .properties
        .insert("targetname".to_string(), relay_name.clone());
    relay.properties.insert(
        "origin".to_string(),
        format_origin(DVec3::new(0.0, hl + 16.0, z_top + 48.0)),
    );
    for (target, input, delay) in [
        (&left_door_name, "Unlock", 0.0),
        (&right_door_name, "Unlock", 0.0),
        (&left_door_name, "Open", 0.05),
        (&right_door_name, "Open", 0.05),
    ] {
        relay.connections.push(IoConnection {
            output: "OnTrigger".to_string(),
            target: target.clone(),
            input: input.to_string(),
            parameter: String::new(),
            delay,
            refire_count: -1,
        });
    }
    out.entities.push((relay_name, relay));

    // Overhead portal wash spot light.
    let mut spot = Entity::point("", "light_spot");
    spot.properties.insert(
        "origin".to_string(),
        format_origin(DVec3::new(0.0, hl + 56.0, z_top - 8.0)),
    );
    spot.properties
        .insert("angles".to_string(), "0 0 0".to_string());
    spot.properties
        .insert("pitch".to_string(), "-90".to_string());
    spot.properties
        .insert("_light".to_string(), "255 210 140 500".to_string());
    spot.properties
        .insert("_cone".to_string(), "60".to_string());
    spot.properties
        .insert("_inner_cone".to_string(), "35".to_string());
    spot.properties
        .insert("_quadratic_attn".to_string(), "1".to_string());
    out.entities.push((format!("{prefix}_portal_light"), spot));

    // Symmetric signal beacons flanking the portal opening.
    for (side, x) in [("left", -hw - wall_t * 0.5), ("right", hw + wall_t * 0.5)] {
        let mut sprite = Entity::point("", "env_sprite");
        sprite.properties.insert(
            "origin".to_string(),
            format_origin(DVec3::new(x, wing_y0 + 8.0, z_spring + 16.0)),
        );
        sprite
            .properties
            .insert("model".to_string(), "sprites/glow01.spr".to_string());
        sprite
            .properties
            .insert("renderamt".to_string(), "220".to_string());
        sprite
            .properties
            .insert("rendercolor".to_string(), "255 120 40".to_string());
        sprite
            .properties
            .insert("rendermode".to_string(), "9".to_string());
        sprite
            .properties
            .insert("scale".to_string(), "0.5".to_string());
        sprite
            .properties
            .insert("spawnflags".to_string(), "1".to_string());
        out.entities
            .push((format!("{prefix}_beacon_{side}"), sprite));
    }

    Ok(out)
}

fn build_blast_door(
    targetname: &str,
    min: [f64; 3],
    max: [f64; 3],
    movedir: &str,
) -> Result<Entity, CommandError> {
    let min_v = DVec3::from_array(min);
    let max_v = DVec3::from_array(max);
    let leaf = Block::from_aabb("", min_v, max_v, METAL_WALL)?;
    let center = (min_v + max_v) * 0.5;
    let mut door = Entity::brush("", "func_door", vec![leaf]);
    door.properties
        .insert("targetname".to_string(), targetname.to_string());
    door.properties
        .insert("origin".to_string(), format_origin(center));
    door.properties
        .insert("movedir".to_string(), movedir.to_string());
    door.properties
        .insert("spawnflags".to_string(), "2048".to_string());
    door.properties.insert("wait".to_string(), "-1".to_string());
    door.properties
        .insert("speed".to_string(), "90".to_string());
    door.properties.insert("lip".to_string(), "16".to_string());
    apply_preset_defaults(&mut door)?;
    Ok(door)
}
