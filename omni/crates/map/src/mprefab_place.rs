//! Placement projection helpers for `.mprefab` Schema v1 manifests.
//!
//! Emits native `prop_static` entities, inscribed 16-HU `TOOLS/TOOLSNODRAW` VIS-blocker blocks,
//! and mapped Empires zone brush entities tagged with `_omni_mprefab_*` metadata.

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};

use crate::empires_rules::{
    FOLIAGE_VRAD_FLAGS, is_foliage_model, recommended_prop_fade, safe_default_skin_for_model,
};
use crate::map_zones::{MapZoneTeam, build_zone_entity_keyvalues, map_zone_spec};
use crate::model::{Block, Entity, format_origin};
use crate::mprefab::{
    MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_PATH_KEY, MPREFAB_ROLE_KEY, MPREFAB_ROLE_PROP,
    MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_ZONE, MPREFAB_SHA256_KEY, MprefabBoundsHu,
    MprefabManifest, MprefabZone, map_mprefab_zone_type, normalize_mprefab_posix_path,
};
use crate::polygon_decomp::extrude_polygon_2d;
use crate::vmf_meta::EditorMeta;

const VIS_BLOCKER_MATERIAL: &str = "TOOLS/TOOLSNODRAW";
const VIS_GRID_HU: f64 = 16.0;
const SAFE_COORD_LIMIT_HU: f64 = 16_288.0;

/// Configuration for projecting one [`MprefabManifest`] instance into native `omni-map` nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct MprefabPlacementConfig {
    pub origin_hu: [f64; 3],
    pub yaw_deg: f64,
    pub scale: f64,
    pub emit_vis_blockers: bool,
    pub emit_zones: bool,
    pub bundle_path_hint: String,
}

/// Native `omni-map` entities and worldspawn VIS-blocker solids emitted for one placement.
#[derive(Debug, Clone, PartialEq)]
pub struct MprefabPlacementOutput {
    pub prop_entity: Entity,
    pub vis_blocks: Vec<Block>,
    pub zone_entities: Vec<Entity>,
}

/// Builds a native `prop_static` entity, inscribed 16-HU VIS-blocker blocks, and tagged zone
/// brush entities representing one placed `.mprefab` instance.
pub fn build_mprefab_placement(
    manifest: &MprefabManifest,
    inst_id: &str,
    config: &MprefabPlacementConfig,
    source_sha256: Option<&str>,
) -> Result<MprefabPlacementOutput, String> {
    manifest.validate()?;
    if inst_id.trim().is_empty() {
        return Err("mprefab instance id must not be empty".to_owned());
    }
    if !config.origin_hu.iter().all(|v| v.is_finite())
        || !config.yaw_deg.is_finite()
        || !config.scale.is_finite()
        || config.scale <= 0.0
    {
        return Err("mprefab placement origin/yaw/scale must be finite with scale > 0".to_owned());
    }
    let yaw = config.yaw_deg.rem_euclid(360.0);
    let sha = source_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            manifest
                .source_sha256
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });
    let path_hint = config.bundle_path_hint.trim();
    let model = normalize_mprefab_posix_path(&manifest.model_path)?;

    let mut prop = Entity::point(inst_id, "prop_static").with_name(manifest.asset_id.clone());
    prop.properties.insert("model".to_owned(), model.clone());
    prop.properties.insert(
        "origin".to_owned(),
        format_origin(DVec3::from_array(config.origin_hu)),
    );
    prop.properties
        .insert("angles".to_owned(), format!("0 {} 0", fmt_num(yaw)));
    if (config.scale - 1.0).abs() > 1e-4 {
        prop.properties
            .insert("modelscale".to_owned(), fmt_num(config.scale));
    }
    prop.properties.insert(
        "solid".to_owned(),
        if manifest.is_solid() { "6" } else { "0" }.to_owned(),
    );
    prop.properties.insert(
        "skin".to_owned(),
        safe_default_skin_for_model(&model).to_string(),
    );
    if is_foliage_model(&model) {
        for (k, v) in FOLIAGE_VRAD_FLAGS {
            prop.properties.insert(k.to_owned(), v.to_owned());
        }
    }
    let (fmin, fmax) = recommended_prop_fade(&model, manifest.footprint_radius_hu(config.scale));
    prop.properties
        .insert("fademindist".to_owned(), fmin.to_string());
    prop.properties
        .insert("fademaxdist".to_owned(), fmax.to_string());
    insert_mprefab_meta(
        &mut prop.properties,
        &manifest.asset_id,
        inst_id,
        MPREFAB_ROLE_PROP,
        sha,
        path_hint,
    );

    let mut vis_blocks = Vec::new();
    if config.emit_vis_blockers && !manifest.vis_blockers.is_empty() {
        for (idx, vb) in manifest.vis_blockers.iter().enumerate() {
            let Some((bmin, bmax)) = inscribed_world_vis_aabb(
                vb.min_hu,
                vb.max_hu,
                config.origin_hu,
                yaw,
                VIS_GRID_HU,
                config.scale,
            ) else {
                continue;
            };
            let bid = format!("{inst_id}_vis_{idx}");
            if let Ok(mut blk) = Block::from_aabb(
                bid,
                DVec3::from_array(bmin),
                DVec3::from_array(bmax),
                VIS_BLOCKER_MATERIAL,
            ) {
                blk.name = Some(vb.name.clone());
                blk.editor_meta = Some(mprefab_editor_meta(
                    &manifest.asset_id,
                    inst_id,
                    MPREFAB_ROLE_VIS_BLOCKER,
                    sha,
                ));
                vis_blocks.push(blk);
            }
        }
    }

    let mut zone_entities = Vec::new();
    if config.emit_zones && !manifest.zones.is_empty() {
        let cs = DVec2::from_angle(yaw.to_radians());
        for (idx, zone) in manifest.zones.iter().enumerate() {
            let Some(kind) = map_mprefab_zone_type(&zone.zone_type) else {
                continue;
            };
            let Some((ring, z0, z1)) = project_zone_hull(zone, config.origin_hu, cs, config.scale)
            else {
                continue;
            };
            let spec = map_zone_spec(kind);
            let Ok(mut blocks) = extrude_polygon_2d(&ring, z0, z1, spec.brush_material) else {
                continue;
            };
            let zid = format!("{inst_id}_zone_{idx}");
            for (bi, blk) in blocks.iter_mut().enumerate() {
                blk.id = format!("{zid}_b{bi}");
                blk.name = Some(zone.name.clone());
            }
            let classname = spec.classname.unwrap_or("func_detail");
            let mut ent = Entity::brush(zid, classname, blocks).with_name(zone.name.clone());
            if spec.classname.is_some() {
                ent.properties
                    .extend(build_zone_entity_keyvalues(kind, MapZoneTeam::All, 20, ""));
            }
            insert_mprefab_meta(
                &mut ent.properties,
                &manifest.asset_id,
                inst_id,
                MPREFAB_ROLE_ZONE,
                sha,
                path_hint,
            );
            zone_entities.push(ent);
        }
    }

    Ok(MprefabPlacementOutput {
        prop_entity: prop,
        vis_blocks,
        zone_entities,
    })
}

pub(crate) fn mprefab_editor_meta(
    asset_id: &str,
    inst_id: &str,
    role: &str,
    sha256: Option<&str>,
) -> EditorMeta {
    let mut extra = BTreeMap::new();
    if !asset_id.is_empty() {
        extra.insert(MPREFAB_ID_KEY.to_owned(), asset_id.to_owned());
    }
    if !inst_id.is_empty() {
        extra.insert(MPREFAB_INST_KEY.to_owned(), inst_id.to_owned());
    }
    extra.insert(MPREFAB_ROLE_KEY.to_owned(), role.to_owned());
    if let Some(sha) = sha256.filter(|s| !s.is_empty()) {
        extra.insert(MPREFAB_SHA256_KEY.to_owned(), sha.to_owned());
    }
    EditorMeta {
        extra_properties: extra,
        ..EditorMeta::default()
    }
}

fn insert_mprefab_meta(
    props: &mut BTreeMap<String, String>,
    asset_id: &str,
    inst_id: &str,
    role: &str,
    sha256: Option<&str>,
    path_hint: &str,
) {
    props.insert(MPREFAB_ID_KEY.to_owned(), asset_id.to_owned());
    props.insert(MPREFAB_INST_KEY.to_owned(), inst_id.to_owned());
    props.insert(MPREFAB_ROLE_KEY.to_owned(), role.to_owned());
    if let Some(sha) = sha256 {
        props.insert(MPREFAB_SHA256_KEY.to_owned(), sha.to_owned());
    }
    if !path_hint.is_empty() {
        props.insert(MPREFAB_PATH_KEY.to_owned(), path_hint.to_owned());
    }
}

fn fmt_num(v: f64) -> String {
    let clean = if v.abs() < 1e-9 { 0.0 } else { v };
    let s = format!("{clean:.4}");
    let t = s.trim_end_matches('0').trim_end_matches('.');
    if t.is_empty() || t == "-0" {
        "0".to_owned()
    } else {
        t.to_owned()
    }
}

fn snap_interval_inward(lo: f64, hi: f64, grid: f64) -> Option<(f64, f64)> {
    let eps = 1e-6 * grid;
    let s_lo = ((lo - eps) / grid).ceil() * grid;
    let s_hi = ((hi + eps) / grid).floor() * grid;
    let clean = |v: f64| if v.abs() < eps { 0.0 } else { v };
    if s_hi - s_lo < grid - eps {
        None
    } else {
        Some((clean(s_lo), clean(s_hi)))
    }
}

fn inscribed_world_vis_aabb(
    local_min: [f64; 3],
    local_max: [f64; 3],
    origin: [f64; 3],
    yaw_deg: f64,
    grid: f64,
    scale: f64,
) -> Option<([f64; 3], [f64; 3])> {
    let (mn, mx) = MprefabBoundsHu {
        min: [
            local_min[0] * scale,
            local_min[1] * scale,
            local_min[2] * scale,
        ],
        max: [
            local_max[0] * scale,
            local_max[1] * scale,
            local_max[2] * scale,
        ],
        size: [0.0; 3],
    }
    .normalized();
    if mx[0] <= mn[0] || mx[1] <= mn[1] || mx[2] <= mn[2] {
        return None;
    }
    let (z0, z1) = snap_interval_inward(origin[2] + mn[2], origin[2] + mx[2], grid)?;
    let (lcx, lcy) = (0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]));
    let (hx, hy) = (0.5 * (mx[0] - mn[0]), 0.5 * (mx[1] - mn[1]));
    let cs = DVec2::from_angle(yaw_deg.to_radians());
    let (cos_t, sin_t) = (
        if cs.x.abs() < 1e-12 { 0.0 } else { cs.x },
        if cs.y.abs() < 1e-12 { 0.0 } else { cs.y },
    );
    let cx = origin[0] + lcx * cos_t - lcy * sin_t;
    let cy = origin[1] + lcx * sin_t + lcy * cos_t;
    if sin_t == 0.0 || cos_t == 0.0 {
        let (whx, why) = if sin_t == 0.0 { (hx, hy) } else { (hy, hx) };
        let (x0, x1) = snap_interval_inward(cx - whx, cx + whx, grid)?;
        let (y0, y1) = snap_interval_inward(cy - why, cy + why, grid)?;
        return Some(([x0, y0, z0], [x1, y1, z1]));
    }
    // Conservative inscribed axis-aligned rectangle inside rotated XY box.
    let (c, s) = (cos_t.abs(), sin_t.abs());
    let a = (hx / (2.0 * c)).min(hy / (2.0 * s));
    let b = (hx / (2.0 * s)).min(hy / (2.0 * c));
    let (ihx, ihy) = if s * a + c * b <= hy && c * a + s * b <= hx {
        (a, b)
    } else {
        let t = (hx / (c + s)).min(hy / (c + s));
        (t, t)
    };
    let (x0, x1) = snap_interval_inward(cx - ihx, cx + ihx, grid)?;
    let (y0, y1) = snap_interval_inward(cy - ihy, cy + ihy, grid)?;
    Some(([x0, y0, z0], [x1, y1, z1]))
}

fn project_zone_hull(
    zone: &MprefabZone,
    origin: [f64; 3],
    cs: DVec2,
    scale: f64,
) -> Option<(Vec<[f64; 2]>, f64, f64)> {
    let mut pts_xy = Vec::new();
    let (mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut push_pt = |lx: f64, ly: f64, lz: f64| {
        let (sx, sy, sz) = (lx * scale, ly * scale, lz * scale);
        let wx =
            (origin[0] + sx * cs.x - sy * cs.y).clamp(-SAFE_COORD_LIMIT_HU, SAFE_COORD_LIMIT_HU);
        let wy =
            (origin[1] + sx * cs.y + sy * cs.x).clamp(-SAFE_COORD_LIMIT_HU, SAFE_COORD_LIMIT_HU);
        let wz = (origin[2] + sz).clamp(-SAFE_COORD_LIMIT_HU, SAFE_COORD_LIMIT_HU);
        pts_xy.push([wx, wy]);
        z0 = z0.min(wz);
        z1 = z1.max(wz);
    };
    if zone.vertices_hu.is_empty() {
        let [x0, y0, lz0] = zone.min_hu;
        let [x1, y1, lz1] = zone.max_hu;
        for &(px, py) in &[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            push_pt(px, py, lz0);
            push_pt(px, py, lz1);
        }
    } else {
        for &[px, py, pz] in &zone.vertices_hu {
            push_pt(px, py, pz);
        }
    }
    if z1 - z0 < 1.0 {
        return None;
    }
    pts_xy.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts_xy.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
    if pts_xy.len() < 3 {
        return None;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for p in &pts_xy {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 1e-6
        {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for p in pts_xy.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 1e-6
        {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    (lower.len() >= 3).then_some((lower, z0, z1))
}
