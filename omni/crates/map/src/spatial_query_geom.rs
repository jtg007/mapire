//! Private geometry, prop-transform, tool-shell, and water helpers for [`crate::spatial_query`].

use std::collections::BTreeMap;

use glam::{DMat3, DVec2, DVec3};

use crate::collision_sat::source_qangle_mat3;
use crate::disp_water::{
    EMPIRES_TANK_DROWN_DEPTH_HU, EMPIRES_TANK_SAFE_FORD_DEPTH_HU, is_water_material,
};
use crate::empires_rules::{PhyModelHulls, normalize_model_path};
use crate::model::{Block, Entity, Map};
use crate::playtest_bvh_build::{NON_SOLID_TOOLS, SOLID_BRUSH_ENTITIES, parse_angles_deg, prop_ci};

pub(crate) const PROP_CLS: &[&str] = &["prop_static", "prop_dynamic", "prop_dynamic_override"];

pub(crate) fn orient_tri(
    a: DVec3,
    b: DVec3,
    c: DVec3,
    ref_dir: DVec3,
) -> Option<(DVec3, DVec3, DVec3)> {
    let raw = (b - a).cross(c - a);
    let len = raw.length();
    if !len.is_finite() || len < 1e-6 {
        return None;
    }
    let u = raw / len;
    Some(if u.dot(ref_dir) < -1e-9 {
        (c, b, -u)
    } else {
        (b, c, u)
    })
}

pub(crate) fn xform_vert(v: [f32; 3], o: DVec3, r: DMat3, s: f64) -> DVec3 {
    o + r * (DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])) * s)
}

pub(crate) fn resolve_prop_xform<'a>(
    e: &Entity,
    ph: &'a BTreeMap<String, PhyModelHulls>,
) -> Option<(&'a PhyModelHulls, DVec3, DMat3, f64)> {
    if prop_ci(&e.properties, "solid").is_some_and(|v| v.trim() == "0") {
        return None;
    }
    let (orig, raw) = (e.origin()?, prop_ci(&e.properties, "model")?);
    let phy = ph.get(&normalize_model_path(raw)).or_else(|| ph.get(raw))?;
    let sc = prop_ci(&e.properties, "modelscale")
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.01)
        .unwrap_or(1.0);
    let ang = prop_ci(&e.properties, "angles")
        .map(parse_angles_deg)
        .unwrap_or(DVec3::ZERO);
    Some((phy, orig, source_qangle_mat3(ang), sc))
}

pub(crate) fn is_solid_brush_ent(cls: &str, ent: &Entity) -> bool {
    let ns = cls == "func_brush"
        && prop_ci(&ent.properties, "Solidity").is_some_and(|v| v.trim() == "1");
    SOLID_BRUSH_ENTITIES.contains(&cls) && !ns
}

pub(crate) fn is_skipped_shell(blk: &Block) -> bool {
    if blk.faces.iter().any(|f| is_water_material(&f.material)) {
        return true;
    }
    blk.faces.iter().all(|f| {
        let n = f.material.trim().replace('\\', "/").to_ascii_lowercase();
        let b = n
            .trim_start_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or(n.as_str());
        NON_SOLID_TOOLS.contains(&b)
            || b.starts_with("toolsarea")
            || matches!(
                b,
                "toolsclip" | "toolsplayerclip" | "toolsnpcclip" | "toolsblockbullets"
            )
    })
}

pub(crate) fn collect_water(map: &Map) -> Vec<(f64, f64, Vec<DVec2>)> {
    let eb = map.entities.iter().filter(|e| {
        let c = e.classname.trim().to_ascii_lowercase();
        c == "func_water_analog" || is_solid_brush_ent(&c, e)
    });
    let mut out = Vec::new();
    for blk in map.blocks.iter().chain(eb.flat_map(|e| &e.blocks)) {
        if !blk
            .faces
            .iter()
            .any(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9)
        {
            continue;
        }
        let Ok(rec) = blk.reconstruct() else { continue };
        for rf in &rec.faces {
            let is_top_water =
                is_water_material(&blk.faces[rf.face_index].material) && rf.normal_out.z > 0.9;
            if is_top_water && rf.vertices.len() >= 3 {
                let poly = rf.vertices.iter().map(|v| v.truncate()).collect();
                out.push((rec.bounds.min.z, rec.bounds.max.z, poly));
            }
        }
    }
    out
}

pub(crate) fn map_z_span(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut inc = |z: f64| {
        if z.is_finite() {
            lo = lo.min(z);
            hi = hi.max(z);
        }
    };
    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        let Ok(rec) = blk.reconstruct() else { continue };
        inc(rec.bounds.min.z);
        inc(rec.bounds.max.z);
        for rf in &rec.faces {
            if let Some(d) = blk.faces[rf.face_index].displacement.as_deref()
                && let Some((pos, _)) = d.eval_world_positions(&rf.vertices, rf.normal_out)
            {
                pos.iter().for_each(|p| inc(p.z));
            }
        }
    }
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if PROP_CLS.contains(&cls.as_str())
            && let Some((phy, o, r, s)) = resolve_prop_xform(ent, phy_hulls)
        {
            phy.hulls
                .iter()
                .flat_map(|h| &h.vertices)
                .for_each(|&v| inc(xform_vert(v, o, r, s).z));
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

pub(crate) fn in_xy(pt: DVec2, poly: &[DVec2]) -> bool {
    let (mut pos, mut neg) = (false, false);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let cr = (b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x);
        pos |= cr > 1e-6;
        neg |= cr < -1e-6;
        if pos && neg {
            return false;
        }
    }
    poly.len() >= 3
}

pub(crate) fn classify_ford(depth_hu: f64) -> &'static str {
    if depth_hu <= EMPIRES_TANK_SAFE_FORD_DEPTH_HU {
        "shallow_ford"
    } else if depth_hu <= EMPIRES_TANK_DROWN_DEPTH_HU {
        "caution"
    } else {
        "drown"
    }
}

pub(crate) fn hit_slope_deg(n: DVec3) -> f64 {
    let l2 = n.length_squared();
    if !l2.is_finite() || l2 <= 1e-18 {
        return 0.0;
    }
    let u = n / l2.sqrt();
    // Angle from +Z in [0, 180] via glam/libm atan2 (no stdlib trig).
    DVec2::new(u.z, (u.x * u.x + u.y * u.y).sqrt())
        .to_angle()
        .to_degrees()
}
