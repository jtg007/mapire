//! Emitters for `prop_static`, `info_overlay`, `env_cubemap`, and safe pakfile asset extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use glam::DVec3;
use omni_map::{Entity, Map};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::bsp_decompile_lumps::ParsedBspLumps;
use crate::bsp_decompile_pak::{BspMaterialResolver, is_cubemap_vtf, is_safe_custom_asset_parts};
use crate::vpk::AssetError;

const MAX_EXTRACTED_PAK_BYTES: usize = 512 * 1024 * 1024;

pub(crate) fn alloc_entity_id(counter: &mut u64) -> u64 {
    let id = *counter;
    *counter += 1;
    id
}

pub(crate) fn emit_static_props(
    map: &mut Map,
    lumps: &ParsedBspLumps,
    next_ent_id: &mut u64,
) -> usize {
    let mut count = 0usize;
    for sp in &lumps.static_props {
        let eid = alloc_entity_id(next_ent_id);
        let mut ent = Entity::point(format!("sp_{eid}"), "prop_static");
        ent.vmf_entity_id = Some(eid);
        ent.properties.insert("model".to_owned(), sp.model.clone());
        ent.properties
            .insert("origin".to_owned(), fmt_f32_3(sp.origin));
        ent.properties
            .insert("angles".to_owned(), fmt_f32_3(sp.angles));
        ent.properties
            .insert("skin".to_owned(), sp.skin.to_string());
        ent.properties
            .insert("solid".to_owned(), sp.solid.to_string());
        ent.properties
            .insert("fademindist".to_owned(), fmt_f(sp.fade_min));
        ent.properties
            .insert("fademaxdist".to_owned(), fmt_f(sp.fade_max));
        ent.properties
            .insert("fadescale".to_owned(), fmt_f(sp.fade_scale));
        if sp.tint[3] != 0 && (sp.tint[0] != 255 || sp.tint[1] != 255 || sp.tint[2] != 255) {
            ent.properties.insert(
                "rendercolor".to_owned(),
                format!("{} {} {}", sp.tint[0], sp.tint[1], sp.tint[2]),
            );
        }
        if (sp.scale[0] - 1.0).abs() > 1e-4 {
            ent.properties
                .insert("uniformscale".to_owned(), fmt_f(sp.scale[0]));
        }
        ent.properties.insert(
            "disableshadows".to_owned(),
            if (sp.flags & 0x02) != 0 { "1" } else { "0" }.to_owned(),
        );
        ent.properties.insert(
            "disableselfshadowing".to_owned(),
            if (sp.flags & 0x40) != 0 { "1" } else { "0" }.to_owned(),
        );
        ent.properties.insert(
            "ignorenormals".to_owned(),
            if (sp.flags & 0x08) != 0 { "1" } else { "0" }.to_owned(),
        );
        map.entities.push(ent);
        count += 1;
    }
    count
}

pub(crate) fn emit_overlays(
    map: &mut Map,
    lumps: &ParsedBspLumps,
    resolver: &mut BspMaterialResolver,
    face_to_side_id: &BTreeMap<usize, u64>,
    next_ent_id: &mut u64,
) -> usize {
    let mut count = 0usize;
    for ov in &lumps.overlays {
        let mat = resolver.resolve(lumps.texinfo_material(ov.texinfo));
        let mut sides = Vec::new();
        let mut seen = BTreeSet::new();
        for &f in &ov.faces {
            if let Ok(fi) = usize::try_from(f)
                && let Some(&sid) = face_to_side_id.get(&fi)
                && seen.insert(sid)
            {
                sides.push(sid.to_string());
            }
        }
        let n = DVec3::new(
            f64::from(ov.basis_normal[0]),
            f64::from(ov.basis_normal[1]),
            f64::from(ov.basis_normal[2]),
        )
        .normalize_or_zero();
        let bu = DVec3::new(
            f64::from(ov.uv_points[0][2]),
            f64::from(ov.uv_points[1][2]),
            f64::from(ov.uv_points[2][2]),
        );
        let bu = if bu.length_squared() > 1e-6 {
            bu.normalize()
        } else {
            DVec3::X
        };
        let mut bv = n.cross(bu).normalize_or_zero();
        if ov.uv_points[3][2] != 0.0 {
            bv = -bv;
        }
        let eid = alloc_entity_id(next_ent_id);
        let mut ent = Entity::point(format!("ov_{eid}"), "info_overlay");
        ent.vmf_entity_id = Some(eid);
        ent.properties
            .insert("origin".to_owned(), fmt_f32_3(ov.origin));
        ent.properties
            .insert("BasisOrigin".to_owned(), fmt_f32_3(ov.origin));
        ent.properties
            .insert("BasisNormal".to_owned(), fmt_f32_3(ov.basis_normal));
        ent.properties.insert("BasisU".to_owned(), fmt_dvec3(bu));
        ent.properties.insert("BasisV".to_owned(), fmt_dvec3(bv));
        ent.properties.insert("material".to_owned(), mat);
        ent.properties.insert("sides".to_owned(), sides.join(" "));
        ent.properties.insert("StartU".to_owned(), fmt_f(ov.u_min));
        ent.properties.insert("EndU".to_owned(), fmt_f(ov.u_max));
        ent.properties.insert("StartV".to_owned(), fmt_f(ov.v_min));
        ent.properties.insert("EndV".to_owned(), fmt_f(ov.v_max));
        ent.properties
            .insert("RenderOrder".to_owned(), ov.render_order.to_string());
        for i in 0..4 {
            ent.properties.insert(
                format!("uv{i}"),
                format!(
                    "{} {} 0",
                    fmt_f(ov.uv_points[i][0]),
                    fmt_f(ov.uv_points[i][1])
                ),
            );
        }
        map.entities.push(ent);
        count += 1;
    }
    count
}

pub(crate) fn emit_cubemaps(map: &mut Map, lumps: &ParsedBspLumps, next_ent_id: &mut u64) -> usize {
    let mut existing = BTreeSet::new();
    for ent in &map.entities {
        if ent.classname.eq_ignore_ascii_case("env_cubemap")
            && let Some(o) = ent.origin()
        {
            existing.insert((o.x.round() as i32, o.y.round() as i32, o.z.round() as i32));
        }
    }
    let mut count = 0usize;
    for cm in &lumps.cubemaps {
        let key = (cm.origin[0], cm.origin[1], cm.origin[2]);
        if !existing.insert(key) {
            continue;
        }
        let eid = alloc_entity_id(next_ent_id);
        let mut ent = Entity::point(format!("cm_{eid}"), "env_cubemap");
        ent.vmf_entity_id = Some(eid);
        ent.properties.insert(
            "origin".to_owned(),
            format!("{} {} {}", key.0, key.1, key.2),
        );
        ent.properties
            .insert("cubemapsize".to_owned(), cm.size.to_string());
        map.entities.push(ent);
        count += 1;
    }
    count
}

pub(crate) fn extract_pakfile_assets(
    pakfile: &BTreeMap<String, Vec<u8>>,
    resolver: &BspMaterialResolver,
    assets_root: &Path,
) -> Result<usize, AssetError> {
    let mut count = 0usize;
    let mut total_bytes = 0usize;
    for (entry_name, bytes) in pakfile {
        let Some(parts) = is_safe_custom_asset_parts(entry_name) else {
            continue;
        };
        let low = parts.join("/").to_ascii_lowercase();
        if is_cubemap_vtf(&low) {
            continue;
        }
        if let Some(mat_low) = low
            .strip_prefix("materials/")
            .and_then(|s| s.strip_suffix(".vmt"))
            && resolver.is_patch_vmt(mat_low)
        {
            continue;
        }
        let Some(next_total) = total_bytes
            .checked_add(bytes.len())
            .filter(|&t| t <= MAX_EXTRACTED_PAK_BYTES)
        else {
            return Err(AssetError::InvalidFormat(format!(
                "extracted BSP pakfile exceeds {MAX_EXTRACTED_PAK_BYTES} bytes"
            )));
        };
        let mut dest = assets_root.to_path_buf();
        for p in &parts {
            dest.push(p);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_bytes(&dest, bytes)?;
        total_bytes = next_total;
        count += 1;
    }
    Ok(count)
}

fn fmt_f(v: f32) -> String {
    let c = if v.is_finite() && v.abs() > 1e-6 {
        v
    } else {
        0.0
    };
    let s = format!("{c:.4}");
    let t = s.trim_end_matches('0').trim_end_matches('.');
    if t.is_empty() || t == "-0" {
        "0".to_owned()
    } else {
        t.to_owned()
    }
}

fn fmt_f32_3(v: [f32; 3]) -> String {
    format!("{} {} {}", fmt_f(v[0]), fmt_f(v[1]), fmt_f(v[2]))
}

fn fmt_dvec3(v: DVec3) -> String {
    format!(
        "{} {} {}",
        fmt_f(v.x as f32),
        fmt_f(v.y as f32),
        fmt_f(v.z as f32)
    )
}
