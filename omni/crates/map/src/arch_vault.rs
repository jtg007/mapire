//! Internal vertical-spandrel arch and tunnel vault builders shared by `arch_shapes`.

use glam::{DVec2, DVec3};

use crate::csg::MIN_CSG_SOLID_THICKNESS_HU;
use crate::error::GeometryError;
use crate::model::Block;
use crate::polygon_decomp::extrude_convex_ccw_xz;

const MIN_ARCH_PIER_THICKNESS_HU: f64 = 8.0;
const VIS_SEAL_COLLAR_HU: f64 = 16.0;
const NODRAW_MATERIAL: &str = "TOOLS/TOOLSNODRAW";
const THICKNESS_EPS: f64 = 1e-4;

struct SpandrelParams<'a> {
    clear_width_hu: f64,
    y_min: f64,
    y_max: f64,
    z_spring: f64,
    arch_rise_hu: f64,
    z_top: f64,
    segs: u32,
    top_mat: &'a str,
    soffit_mat: &'a str,
    side_mat: &'a str,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_arch(
    prefix: &str,
    w: f64,
    d: f64,
    wall_h: f64,
    rise: f64,
    t: f64,
    segments: u32,
    mat: &str,
) -> Result<Vec<(String, Block)>, GeometryError> {
    require_arch_dims(w, d, wall_h, rise, t, MIN_ARCH_PIER_THICKNESS_HU)?;
    let (hw, hd, z_top, segs) = (w * 0.5, d * 0.5, wall_h + rise + t, segments.clamp(4, 16));
    let mut parts = Vec::with_capacity(segs as usize + 2);
    push_box(
        &mut parts,
        format!("{prefix}_pier_left"),
        [-hw - t, -hd, 0.0],
        [-hw, hd, z_top],
        mat,
    )?;
    push_box(
        &mut parts,
        format!("{prefix}_pier_right"),
        [hw, -hd, 0.0],
        [hw + t, hd, z_top],
        mat,
    )?;
    let sp = SpandrelParams {
        clear_width_hu: w,
        y_min: -hd,
        y_max: hd,
        z_spring: wall_h,
        arch_rise_hu: rise,
        z_top,
        segs,
        top_mat: mat,
        soffit_mat: mat,
        side_mat: mat,
    };
    push_arch_spandrels(&mut parts, prefix, &sp)?;
    Ok(parts)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tunnel(
    prefix: &str,
    cw: f64,
    len: f64,
    wall_h: f64,
    rise: f64,
    t: f64,
    segments: u32,
    wall_mat: &str,
    liner_mat: &str,
    seal_collar: bool,
) -> Result<Vec<(String, Block)>, GeometryError> {
    require_arch_dims(cw, len, wall_h, rise, t, MIN_CSG_SOLID_THICKNESS_HU)?;
    let (hw, hl, segs) = (cw * 0.5, len * 0.5, segments.clamp(4, 12));
    let z_spring = t + wall_h;
    let z_top = z_spring + rise + t;
    let (xl, xr) = (-hw - t, hw + t);
    let mut parts = Vec::with_capacity(segs as usize + if seal_collar { 7 } else { 3 });
    push_box(
        &mut parts,
        format!("{prefix}_floor"),
        [xl, -hl, 0.0],
        [xr, hl, t],
        wall_mat,
    )?;
    push_box(
        &mut parts,
        format!("{prefix}_wall_left"),
        [xl, -hl, t],
        [-hw, hl, z_top],
        wall_mat,
    )?;
    push_box(
        &mut parts,
        format!("{prefix}_wall_right"),
        [hw, -hl, t],
        [xr, hl, z_top],
        wall_mat,
    )?;
    let sp = SpandrelParams {
        clear_width_hu: cw,
        y_min: -hl,
        y_max: hl,
        z_spring,
        arch_rise_hu: rise,
        z_top,
        segs,
        top_mat: wall_mat,
        soffit_mat: liner_mat,
        side_mat: wall_mat,
    };
    push_arch_spandrels(&mut parts, prefix, &sp)?;
    if seal_collar {
        let c = VIS_SEAL_COLLAR_HU;
        push_box(
            &mut parts,
            format!("{prefix}_seal_bottom"),
            [xl - c, -hl, -c],
            [xr + c, hl, 0.0],
            NODRAW_MATERIAL,
        )?;
        push_box(
            &mut parts,
            format!("{prefix}_seal_top"),
            [xl - c, -hl, z_top],
            [xr + c, hl, z_top + c],
            NODRAW_MATERIAL,
        )?;
        push_box(
            &mut parts,
            format!("{prefix}_seal_left"),
            [xl - c, -hl, 0.0],
            [xl, hl, z_top],
            NODRAW_MATERIAL,
        )?;
        push_box(
            &mut parts,
            format!("{prefix}_seal_right"),
            [xr, -hl, 0.0],
            [xr + c, hl, z_top],
            NODRAW_MATERIAL,
        )?;
    }
    Ok(parts)
}

fn push_arch_spandrels(
    parts: &mut Vec<(String, Block)>,
    prefix: &str,
    p: &SpandrelParams<'_>,
) -> Result<(), GeometryError> {
    let hw = p.clear_width_hu * 0.5;
    // Uniform X-spacing traces the exact semi-ellipse while avoiding skinny springing slivers.
    for i in 0..p.segs {
        let x0 = -hw + p.clear_width_hu * (f64::from(i) / f64::from(p.segs));
        let x1 = -hw + p.clear_width_hu * (f64::from(i + 1) / f64::from(p.segs));
        let (u0, u1) = ((x0 / hw).clamp(-1.0, 1.0), (x1 / hw).clamp(-1.0, 1.0));
        let z0 = p.z_spring + p.arch_rise_hu * (1.0 - u0 * u0).max(0.0).sqrt();
        let z1 = p.z_spring + p.arch_rise_hu * (1.0 - u1 * u1).max(0.0).sqrt();
        let profile = [
            DVec2::new(x0, z0),
            DVec2::new(x1, z1),
            DVec2::new(x1, p.z_top),
            DVec2::new(x0, p.z_top),
        ];
        let blk = extrude_convex_ccw_xz(
            "",
            &profile,
            p.y_min,
            p.y_max,
            p.top_mat,
            p.soffit_mat,
            p.side_mat,
        )?;
        parts.push((format!("{prefix}_arch_{:02}", i + 1), blk));
    }
    Ok(())
}

fn require_arch_dims(
    span: f64,
    depth: f64,
    wall_h: f64,
    rise: f64,
    t: f64,
    min_t: f64,
) -> Result<(), GeometryError> {
    require_min(span, MIN_CSG_SOLID_THICKNESS_HU)?;
    require_min(depth, MIN_CSG_SOLID_THICKNESS_HU)?;
    require_min(rise, MIN_CSG_SOLID_THICKNESS_HU)?;
    if !wall_h.is_finite() || wall_h < 0.0 {
        return Err(GeometryError::DegenerateBounds);
    }
    require_min(t, min_t)
}

pub(crate) fn push_box(
    parts: &mut Vec<(String, Block)>,
    name: String,
    min: [f64; 3],
    max: [f64; 3],
    mat: &str,
) -> Result<(), GeometryError> {
    parts.push((
        name,
        Block::from_aabb("", DVec3::from_array(min), DVec3::from_array(max), mat)?,
    ));
    Ok(())
}

pub(crate) fn require_min(val: f64, min: f64) -> Result<(), GeometryError> {
    if !val.is_finite() {
        return Err(GeometryError::DegenerateBounds);
    }
    if val < min - THICKNESS_EPS {
        return Err(GeometryError::MicroSolid);
    }
    Ok(())
}
