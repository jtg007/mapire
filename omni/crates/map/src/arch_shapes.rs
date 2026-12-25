//! Parametric pure-`f64` architecture primitives (`Arch`, `Tunnel`, `Cylinder`, `Wedge`, `Stairs`)
//! emitting strictly convex, watertight, VBSP-ready blocks (`Paket 4.1b`).

use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::arch_vault::{build_arch, build_tunnel, push_box, require_min};
use crate::csg::{MIN_CSG_SOLID_THICKNESS_HU, validate_csg_solid};
use crate::error::GeometryError;
use crate::model::Block;
use crate::polygon_decomp::extrude_convex_ccw_xy;

const PLAYERCLIP_MATERIAL: &str = "TOOLS/TOOLSPLAYERCLIP";
const DEFAULT_MATERIAL: &str = "DEV/DEV_MEASUREWALL01A";
const THICKNESS_EPS: f64 = 1e-4;

/// Parametric architecture shape specification for 1-click brush generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum ArchShapeSpec {
    /// Watertight vertical-spandrel arch centered in XY on `origin`, base at `origin.z`.
    Arch {
        origin: DVec3,
        width_hu: f64,
        depth_hu: f64,
        wall_height_hu: f64,
        arch_rise_hu: f64,
        thickness_hu: f64,
        segments: u32,
        yaw_deg: f64,
        material: String,
    },
    /// Arched tunnel with floor slab, cheek walls, vault liner, and optional 16-HU VIS collar.
    Tunnel {
        origin: DVec3,
        clear_width_hu: f64,
        length_hu: f64,
        wall_height_hu: f64,
        arch_rise_hu: f64,
        thickness_hu: f64,
        segments: u32,
        yaw_deg: f64,
        wall_material: String,
        liner_material: String,
        seal_collar: bool,
    },
    /// Solid or hollow N-gon prism centered in XY on `origin`, base at `origin.z`.
    Cylinder {
        origin: DVec3,
        radius_hu: f64,
        height_hu: f64,
        sides: u32,
        hollow_thickness_hu: Option<f64>,
        yaw_deg: f64,
        material: String,
    },
    /// Right-triangular 5-face convex wedge prism rising along local `+Y`.
    Wedge {
        origin: DVec3,
        size: [f64; 3],
        yaw_deg: f64,
        material: String,
    },
    /// Solid full-depth stepped stairs rising along local `+Y`, with optional `TOOLSPLAYERCLIP` ramp.
    Stairs {
        origin: DVec3,
        width_hu: f64,
        length_hu: f64,
        height_hu: f64,
        step_count: u32,
        yaw_deg: f64,
        material: String,
        auto_player_clip: bool,
    },
}

/// Generates validated `(part_name, block)` pairs for the requested parametric architecture shape.
///
/// Returned blocks have empty `id` fields so callers (`omni-commands`) assign deterministic IDs.
pub fn generate_arch_shape(
    spec: &ArchShapeSpec,
    name_prefix: &str,
) -> Result<Vec<(String, Block)>, GeometryError> {
    let prefix = sanitize_prefix(name_prefix);
    let (parts, origin, yaw_deg) = match spec {
        ArchShapeSpec::Arch {
            origin,
            width_hu,
            depth_hu,
            wall_height_hu,
            arch_rise_hu,
            thickness_hu,
            segments,
            yaw_deg,
            material,
        } => {
            let mat = sanitize_material(material, DEFAULT_MATERIAL);
            let parts = build_arch(
                prefix,
                *width_hu,
                *depth_hu,
                *wall_height_hu,
                *arch_rise_hu,
                *thickness_hu,
                *segments,
                mat,
            )?;
            (parts, *origin, *yaw_deg)
        }
        ArchShapeSpec::Tunnel {
            origin,
            clear_width_hu,
            length_hu,
            wall_height_hu,
            arch_rise_hu,
            thickness_hu,
            segments,
            yaw_deg,
            wall_material,
            liner_material,
            seal_collar,
        } => {
            let wall_mat = sanitize_material(wall_material, DEFAULT_MATERIAL);
            let liner_mat = sanitize_material(liner_material, wall_mat);
            let parts = build_tunnel(
                prefix,
                *clear_width_hu,
                *length_hu,
                *wall_height_hu,
                *arch_rise_hu,
                *thickness_hu,
                *segments,
                wall_mat,
                liner_mat,
                *seal_collar,
            )?;
            (parts, *origin, *yaw_deg)
        }
        ArchShapeSpec::Cylinder {
            origin,
            radius_hu,
            height_hu,
            sides,
            hollow_thickness_hu,
            yaw_deg,
            material,
        } => {
            let mat = sanitize_material(material, DEFAULT_MATERIAL);
            let parts = build_cylinder(
                prefix,
                *radius_hu,
                *height_hu,
                *sides,
                *hollow_thickness_hu,
                mat,
            )?;
            (parts, *origin, *yaw_deg)
        }
        ArchShapeSpec::Wedge {
            origin,
            size,
            yaw_deg,
            material,
        } => {
            let [sx, sy, sz] = *size;
            require_min(sx, MIN_CSG_SOLID_THICKNESS_HU)?;
            require_min(sy, MIN_CSG_SOLID_THICKNESS_HU)?;
            require_min(sz, MIN_CSG_SOLID_THICKNESS_HU)?;
            let mat = sanitize_material(material, DEFAULT_MATERIAL);
            (
                vec![(
                    prefix.to_owned(),
                    build_yz_wedge(sx * 0.5, -sy * 0.5, sy * 0.5, sz, mat)?,
                )],
                *origin,
                *yaw_deg,
            )
        }
        ArchShapeSpec::Stairs {
            origin,
            width_hu,
            length_hu,
            height_hu,
            step_count,
            yaw_deg,
            material,
            auto_player_clip,
        } => {
            let mat = sanitize_material(material, DEFAULT_MATERIAL);
            let parts = build_stairs(
                prefix,
                *width_hu,
                *length_hu,
                *height_hu,
                *step_count,
                mat,
                *auto_player_clip,
            )?;
            (parts, *origin, *yaw_deg)
        }
    };
    finalize_parts(parts, origin, yaw_deg)
}

fn build_cylinder(
    prefix: &str,
    r: f64,
    h: f64,
    sides: u32,
    hollow: Option<f64>,
    mat: &str,
) -> Result<Vec<(String, Block)>, GeometryError> {
    require_min(r, MIN_CSG_SOLID_THICKNESS_HU)?;
    require_min(h, MIN_CSG_SOLID_THICKNESS_HU)?;
    let n = sides.clamp(3, 32) as usize;
    let step = TAU / (n as f64);
    let Some(t) = hollow else {
        let ring: Vec<DVec2> = (0..n)
            .map(|i| DVec2::from_angle(step * (i as f64)) * r)
            .collect();
        return Ok(vec![(
            prefix.to_owned(),
            extrude_convex_ccw_xy("", &ring, 0.0, h, mat)?,
        )]);
    };
    if !t.is_finite() {
        return Err(GeometryError::DegenerateBounds);
    }
    if t < MIN_CSG_SOLID_THICKNESS_HU - THICKNESS_EPS
        || t >= r - MIN_CSG_SOLID_THICKNESS_HU + THICKNESS_EPS
    {
        return Err(GeometryError::MicroSolid);
    }
    let inner_r = r - t;
    let mut parts = Vec::with_capacity(n);
    for i in 0..n {
        let (d0, d1) = (
            DVec2::from_angle(step * (i as f64)),
            DVec2::from_angle(step * ((i + 1) as f64)),
        );
        let quad = [d0 * r, d1 * r, d1 * inner_r, d0 * inner_r];
        parts.push((
            format!("{prefix}_seg_{:02}", i + 1),
            extrude_convex_ccw_xy("", &quad, 0.0, h, mat)?,
        ));
    }
    Ok(parts)
}

fn build_stairs(
    prefix: &str,
    w: f64,
    len: f64,
    h: f64,
    step_count: u32,
    mat: &str,
    auto_clip: bool,
) -> Result<Vec<(String, Block)>, GeometryError> {
    require_min(w, MIN_CSG_SOLID_THICKNESS_HU)?;
    require_min(len, MIN_CSG_SOLID_THICKNESS_HU)?;
    require_min(h, MIN_CSG_SOLID_THICKNESS_HU)?;
    let steps = step_count.clamp(2, 64);
    let (hw, hl, sd, sr) = (
        w * 0.5,
        len * 0.5,
        len / f64::from(steps),
        h / f64::from(steps),
    );
    let mut parts = Vec::with_capacity(steps as usize + usize::from(auto_clip));
    for i in 0..steps {
        let y0 = -hl + sd * f64::from(i);
        let y1 = if i + 1 == steps {
            hl
        } else {
            -hl + sd * f64::from(i + 1)
        };
        let top_z = if i + 1 == steps {
            h
        } else {
            sr * f64::from(i + 1)
        };
        push_box(
            &mut parts,
            format!("{prefix}_step_{:02}", i + 1),
            [-hw, y0, 0.0],
            [hw, y1, top_z],
            mat,
        )?;
    }
    if auto_clip {
        // 5-face convex ramp meeting z=0 one tread ahead and grazing every outer stair nosing.
        parts.push((
            format!("{prefix}_playerclip"),
            build_yz_wedge(hw, -hl - sd, hl - sd, h, PLAYERCLIP_MATERIAL)?,
        ));
    }
    Ok(parts)
}

fn build_yz_wedge(
    half_x: f64,
    y_min: f64,
    y_max: f64,
    height_z: f64,
    mat: &str,
) -> Result<Block, GeometryError> {
    let mut block = Block::from_aabb(
        "",
        DVec3::new(-half_x, y_min, 0.0),
        DVec3::new(half_x, y_max, height_z),
        mat,
    )?;
    block.deform_vertices(&[
        (
            DVec3::new(-half_x, y_min, height_z),
            DVec3::new(-half_x, y_min, 0.0),
        ),
        (
            DVec3::new(half_x, y_min, height_z),
            DVec3::new(half_x, y_min, 0.0),
        ),
    ])?;
    for face in &mut block.faces {
        face.material = mat.to_owned();
    }
    Ok(block)
}

fn finalize_parts(
    mut parts: Vec<(String, Block)>,
    origin: DVec3,
    yaw_deg: f64,
) -> Result<Vec<(String, Block)>, GeometryError> {
    if !origin.is_finite() || !yaw_deg.is_finite() {
        return Err(GeometryError::DegenerateBounds);
    }
    let apply_yaw = yaw_deg.abs() > 1e-9;
    for (_, blk) in &mut parts {
        blk.translate(origin);
        if apply_yaw {
            blk.rotate_around(origin, DVec3::Z, yaw_deg)?;
        }
        validate_csg_solid(blk)?;
    }
    Ok(parts)
}

fn sanitize_material<'a>(raw: &'a str, fallback: &'a str) -> &'a str {
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        return trimmed;
    }
    let fb = fallback.trim();
    if fb.is_empty() { DEFAULT_MATERIAL } else { fb }
}

fn sanitize_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.is_empty() { "shape" } else { trimmed }
}
