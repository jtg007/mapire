use glam::DVec3;
use omni_map::{ArchShapeSpec, Block, Entity, generate_arch_shape, validate_csg_solid};

use crate::anchor::resolve_position;
use crate::command::{BuildRecipeKind, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_arch::validate_prefix;
use crate::exec_recipes_gate::build_blast_gate;
use crate::targets::{ensure_name_unique, format_origin, non_empty_or};

pub(crate) const CONCRETE_WALL: &str = "CONCRETE/CONCRETEWALL001A";
pub(crate) const CONCRETE_FLOOR: &str = "CONCRETE/CONCRETEFLOOR001A";
pub(crate) const METAL_WALL: &str = "METAL/METALWALL001A";
pub(crate) const PLAYERCLIP: &str = "TOOLS/TOOLSPLAYERCLIP";

pub(crate) struct RecipeOutput {
    pub blocks: Vec<(String, Block)>,
    pub entities: Vec<(String, Entity)>,
}

impl RecipeOutput {
    pub(crate) fn new() -> Self {
        Self {
            blocks: Vec::new(),
            entities: Vec::new(),
        }
    }

    pub(crate) fn push_box(
        &mut self,
        name: String,
        min: [f64; 3],
        max: [f64; 3],
        material: &str,
    ) -> Result<(), CommandError> {
        let block = Block::from_aabb("", DVec3::from_array(min), DVec3::from_array(max), material)?;
        validate_csg_solid(&block)?;
        self.blocks.push((name, block));
        Ok(())
    }

    pub(crate) fn push_wedge(
        &mut self,
        name: String,
        origin: [f64; 3],
        size: [f64; 3],
        yaw_deg: f64,
        material: &str,
    ) -> Result<(), CommandError> {
        let spec = ArchShapeSpec::Wedge {
            origin: DVec3::from_array(origin),
            size,
            yaw_deg,
            material: material.to_string(),
        };
        for (_, blk) in generate_arch_shape(&spec, &name)? {
            self.blocks.push((name.clone(), blk));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_build_recipe(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    recipe: BuildRecipeKind,
    origin_spec: &PositionSpec,
    yaw_deg: f64,
    width_hu: Option<f64>,
    length_hu: Option<f64>,
    height_hu: Option<f64>,
    material: Option<&str>,
) -> Result<(), CommandError> {
    if !yaw_deg.is_finite() {
        return Err(CommandError::InvalidArgument {
            command: "build_recipe",
            message: "yaw_deg must be a finite number".to_string(),
            expected: r#"{"cmd": "build_recipe", "recipe": "symmetric_bridge", "origin": [0, 0, 0]}"#,
        });
    }
    validate_opt_positive(width_hu, "width_hu")?;
    validate_opt_positive(length_hu, "length_hu")?;
    validate_opt_positive(height_hu, "height_hu")?;

    let clean_name = validate_prefix(name, "build_recipe")?;
    let origin = resolve_position(ctx.map, origin_spec)?;
    let wall_mat = non_empty_or(material, CONCRETE_WALL);
    let floor_mat = non_empty_or(material, CONCRETE_FLOOR);

    let fallback_tag;
    let prefix = if let Some(nm) = clean_name {
        nm
    } else {
        fallback_tag = default_recipe_prefix(ctx, cmd_bytes, recipe);
        &fallback_tag
    };

    let mut out = match recipe {
        BuildRecipeKind::SymmetricBridge => {
            build_symmetric_bridge(prefix, width_hu, length_hu, height_hu, wall_mat, floor_mat)?
        }
        BuildRecipeKind::SymmetricBunker => {
            build_symmetric_bunker(prefix, width_hu, length_hu, height_hu, wall_mat, floor_mat)?
        }
        BuildRecipeKind::RetainingWall => {
            build_retaining_wall(prefix, width_hu, length_hu, height_hu, wall_mat)?
        }
        BuildRecipeKind::MountainTunnelBlastGate => {
            build_blast_gate(prefix, width_hu, length_hu, height_hu, wall_mat, floor_mat)?
        }
    };

    commit_recipe(
        ctx,
        cmd_bytes,
        clean_name.is_some(),
        recipe == BuildRecipeKind::MountainTunnelBlastGate,
        origin,
        yaw_deg,
        &mut out,
    )
}

fn default_recipe_prefix(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    recipe: BuildRecipeKind,
) -> String {
    let base = match recipe {
        BuildRecipeKind::SymmetricBridge => "bridge",
        BuildRecipeKind::SymmetricBunker => "bunker",
        BuildRecipeKind::RetainingWall => "retaining_wall",
        BuildRecipeKind::MountainTunnelBlastGate => "blast_gate",
    };
    let tag = ctx.next_id('e', cmd_bytes, u32::MAX);
    format!("{base}_{}", tag.trim_start_matches("e-"))
}

fn commit_recipe(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    assign_block_names: bool,
    force_entity_names: bool,
    origin: DVec3,
    yaw_deg: f64,
    out: &mut RecipeOutput,
) -> Result<(), CommandError> {
    let apply_yaw = yaw_deg.abs() > 1e-9;
    let mut sub_index = 0u32;

    let mut ready_blocks = Vec::with_capacity(out.blocks.len());
    for (part_name, mut block) in out.blocks.drain(..) {
        block.translate(origin);
        if apply_yaw {
            block.rotate_around(origin, DVec3::Z, yaw_deg)?;
        }
        validate_csg_solid(&block)?;
        if assign_block_names {
            ensure_name_unique(ctx.map, &part_name, None)?;
            block.name = Some(part_name);
        }
        block.id = ctx.next_id('b', cmd_bytes, sub_index);
        sub_index += 1;
        ready_blocks.push(block);
    }

    let mut ready_entities = Vec::with_capacity(out.entities.len());
    for (ent_name, mut entity) in out.entities.drain(..) {
        if let Some(pos) = entity.origin() {
            entity
                .properties
                .insert("origin".to_string(), format_origin(pos + origin));
        }
        for blk in &mut entity.blocks {
            blk.translate(origin);
        }
        if apply_yaw {
            entity.rotate_around(origin, yaw_deg)?;
        }
        for blk in &mut entity.blocks {
            validate_csg_solid(blk)?;
            blk.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
        }
        if assign_block_names || force_entity_names {
            ensure_name_unique(ctx.map, &ent_name, None)?;
            entity.name = Some(ent_name);
        }
        entity.id = ctx.next_id('e', cmd_bytes, sub_index);
        sub_index += 1;
        ready_entities.push(entity);
    }

    for block in ready_blocks {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    for entity in ready_entities {
        ctx.outcome.created_ids.push(entity.id.clone());
        ctx.map.entities.push(entity);
    }
    Ok(())
}

fn build_symmetric_bridge(
    prefix: &str,
    width_hu: Option<f64>,
    length_hu: Option<f64>,
    height_hu: Option<f64>,
    wall_mat: &str,
    floor_mat: &str,
) -> Result<RecipeOutput, CommandError> {
    let clear_w = width_hu.unwrap_or(320.0).max(256.0);
    let span_len = length_hu.unwrap_or(640.0).max(256.0);
    let elev = height_hu.unwrap_or(96.0).max(32.0);
    let (hw, hl) = (clear_w * 0.5, span_len * 0.5);
    let deck_t = 24.0;
    let parapet_w = 16.0;
    let parapet_h = 32.0;
    let pier_len = 32.0;
    let pier_y = (hl - 64.0).max(48.0);
    let ramp_len = (elev * 2.5).max(160.0);

    let mut out = RecipeOutput::new();
    out.push_box(
        format!("{prefix}_deck"),
        [-hw - parapet_w, -hl, elev - deck_t],
        [hw + parapet_w, hl, elev],
        floor_mat,
    )?;
    out.push_box(
        format!("{prefix}_parapet_left"),
        [-hw - parapet_w, -hl, elev],
        [-hw, hl, elev + parapet_h],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_parapet_right"),
        [hw, -hl, elev],
        [hw + parapet_w, hl, elev + parapet_h],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_pier_south"),
        [-hw, -pier_y - pier_len * 0.5, 0.0],
        [hw, -pier_y + pier_len * 0.5, elev - deck_t],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_pier_north"),
        [-hw, pier_y - pier_len * 0.5, 0.0],
        [hw, pier_y + pier_len * 0.5, elev - deck_t],
        wall_mat,
    )?;
    let ramp_w = clear_w + parapet_w * 2.0;
    out.push_wedge(
        format!("{prefix}_ramp_south"),
        [0.0, -hl - ramp_len * 0.5, 0.0],
        [ramp_w, ramp_len, elev],
        0.0,
        floor_mat,
    )?;
    out.push_wedge(
        format!("{prefix}_ramp_north"),
        [0.0, hl + ramp_len * 0.5, 0.0],
        [ramp_w, ramp_len, elev],
        180.0,
        floor_mat,
    )?;
    out.push_wedge(
        format!("{prefix}_playerclip_south"),
        [0.0, -hl - ramp_len * 0.5, 0.0],
        [clear_w, ramp_len, elev],
        0.0,
        PLAYERCLIP,
    )?;
    out.push_wedge(
        format!("{prefix}_playerclip_north"),
        [0.0, hl + ramp_len * 0.5, 0.0],
        [clear_w, ramp_len, elev],
        180.0,
        PLAYERCLIP,
    )?;
    Ok(out)
}

fn build_symmetric_bunker(
    prefix: &str,
    width_hu: Option<f64>,
    length_hu: Option<f64>,
    height_hu: Option<f64>,
    wall_mat: &str,
    floor_mat: &str,
) -> Result<RecipeOutput, CommandError> {
    let w = width_hu.unwrap_or(384.0).max(192.0);
    let d = length_hu.unwrap_or(288.0).max(192.0);
    let h = height_hu.unwrap_or(144.0).max(112.0);
    let (hw, hd) = (w * 0.5, d * 0.5);
    let (t, ft, rt): (f64, f64, f64) = (24.0, 16.0, 16.0);
    let inner_w = w - 2.0 * t;
    let slit_hw = (inner_w * 0.34).clamp(32.0, 128.0);
    let sill_z = (ft + 40.0).min(h - rt - 40.0);
    let lintel_z = (sill_z + 32.0).min(h - rt - 16.0);
    let door_hw = (inner_w * 0.25).clamp(32.0, 48.0);
    let door_top_z = (ft + 80.0).min(h - rt - 8.0);

    let mut out = RecipeOutput::new();
    out.push_box(
        format!("{prefix}_floor"),
        [-hw, -hd, 0.0],
        [hw, hd, ft],
        floor_mat,
    )?;
    out.push_box(
        format!("{prefix}_roof"),
        [-hw - 16.0, -hd - 16.0, h - rt],
        [hw + 16.0, hd + 16.0, h],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_wall_west"),
        [-hw, -hd, ft],
        [-hw + t, hd, h - rt],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_wall_east"),
        [hw - t, -hd, ft],
        [hw, hd, h - rt],
        wall_mat,
    )?;
    // Front wall (+Y) with symmetric firing embrasure slit.
    out.push_box(
        format!("{prefix}_front_pier_left"),
        [-hw + t, hd - t, ft],
        [-slit_hw, hd, h - rt],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_front_pier_right"),
        [slit_hw, hd - t, ft],
        [hw - t, hd, h - rt],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_front_sill"),
        [-slit_hw, hd - t, ft],
        [slit_hw, hd, sill_z],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_front_lintel"),
        [-slit_hw, hd - t, lintel_z],
        [slit_hw, hd, h - rt],
        wall_mat,
    )?;
    // Rear wall (-Y) with symmetric doorway opening.
    out.push_box(
        format!("{prefix}_rear_pier_left"),
        [-hw + t, -hd, ft],
        [-door_hw, -hd + t, h - rt],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_rear_pier_right"),
        [door_hw, -hd, ft],
        [hw - t, -hd + t, h - rt],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_rear_lintel"),
        [-door_hw, -hd, door_top_z],
        [door_hw, -hd + t, h - rt],
        wall_mat,
    )?;

    let mut light = Entity::point("", "light");
    light.properties.insert(
        "origin".to_string(),
        format_origin(DVec3::new(0.0, 0.0, h - rt - 16.0)),
    );
    light
        .properties
        .insert("_light".to_string(), "255 232 196 220".to_string());
    light
        .properties
        .insert("_quadratic_attn".to_string(), "1".to_string());
    out.entities.push((format!("{prefix}_light"), light));
    Ok(out)
}

fn snap16_min(v: f64, min_hu: f64) -> f64 {
    ((v / 16.0).round() * 16.0).max(min_hu)
}

fn build_retaining_wall(
    prefix: &str,
    width_hu: Option<f64>,
    length_hu: Option<f64>,
    height_hu: Option<f64>,
    wall_mat: &str,
) -> Result<RecipeOutput, CommandError> {
    let w = snap16_min(width_hu.unwrap_or(512.0), 128.0);
    let d = snap16_min(length_hu.unwrap_or(96.0), 48.0);
    let h = snap16_min(height_hu.unwrap_or(160.0), 64.0);
    let (hw, hd) = (w * 0.5, d * 0.5);
    let plinth_h = snap16_min((h * 0.15).clamp(16.0, 32.0), 16.0);
    let coping_h = snap16_min((h * 0.10).clamp(16.0, 32.0), 16.0);
    let stem_d = snap16_min((d * 0.5).max(32.0), 32.0).min(d - 16.0);
    let buttress_d = (d - stem_d).max(16.0);
    let buttress_h = (h - plinth_h - coping_h).max(16.0);
    let buttress_w = 24.0;
    let count = ((w / 128.0).round() as usize).clamp(2, 7);
    let span = (hw - buttress_w * 0.5 - 16.0).max(24.0);

    let mut out = RecipeOutput::new();
    out.push_box(
        format!("{prefix}_plinth"),
        [-hw, -hd, 0.0],
        [hw, hd, plinth_h],
        wall_mat,
    )?;
    out.push_box(
        format!("{prefix}_stem"),
        [-hw, -hd, plinth_h],
        [hw, -hd + stem_d, h - coping_h],
        wall_mat,
    )?;
    // Tie overhanging coping & angled triangular wedge buttresses to `func_detail` so the
    // retaining wall never splits VVIS portals or fails 16-HU structural grid audits.
    let mut detail = Entity::brush("", "func_detail", Vec::new());
    let mut coping = Block::from_aabb(
        "",
        DVec3::new(-hw, -hd, h - coping_h),
        DVec3::new(hw, -hd + stem_d + 8.0, h),
        wall_mat,
    )?;
    coping.name = Some(format!("{prefix}_coping"));
    detail.blocks.push(coping);
    for i in 0..count {
        let bx = -span + 2.0 * span * (i as f64 / (count - 1) as f64);
        let spec = ArchShapeSpec::Wedge {
            origin: DVec3::new(bx, -hd + stem_d + buttress_d * 0.5, plinth_h),
            size: [buttress_w, buttress_d, buttress_h],
            yaw_deg: 180.0,
            material: wall_mat.to_string(),
        };
        let bname = format!("{prefix}_buttress_{:02}", i + 1);
        for (_, mut blk) in generate_arch_shape(&spec, &bname)? {
            blk.name = Some(bname.clone());
            detail.blocks.push(blk);
        }
    }
    out.entities.push((format!("{prefix}_detail"), detail));
    Ok(out)
}

fn validate_opt_positive(val: Option<f64>, field: &'static str) -> Result<(), CommandError> {
    if let Some(v) = val
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(CommandError::InvalidArgument {
            command: "build_recipe",
            message: format!("`{field}` must be finite and > 0"),
            expected: "positive finite Hammer Units",
        });
    }
    Ok(())
}
