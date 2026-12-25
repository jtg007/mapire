//! Source Water Engine volume builder, `48–64 HU` Empires tank ford/drown analyzer, shoreline
//! alpha/overlay integration, and automatic `env_cubemap` `sides` binding (`Paket 5.3`).

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_alpha_stitch::stitch_displacement_alphas;
use crate::disp_grid::clean_alpha;
use crate::disp_paint::{read_snap_alphas, write_back_alphas};
use crate::disp_road_bench::ensure_face_side_ids;
use crate::disp_road_overlays::make_info_overlay;
use crate::disp_stitch::{
    DispHeightIndex, DispPatchSnap, collect_disp_snaps, sample_disp_height_normal,
};
use crate::model::{Block, Entity, Map, format_origin};

/// Maximum depth (HU) an Empires tank can safely ford without drowning risk.
pub const EMPIRES_TANK_SAFE_FORD_DEPTH_HU: f64 = 48.0;
/// Depth threshold (HU) above which Empires tanks drown.
pub const EMPIRES_TANK_DROWN_DEPTH_HU: f64 = 64.0;
/// Default Source water surface material assigned to `+Z` water brush faces.
pub const DEFAULT_WATER_MATERIAL: &str = "NATURE/WATER_CANALS03";

const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
/// Native Empires additive foam overlay (`$additive 1`, shipped in Empires VPKs — unlike HL2's
/// `overlays/shorewave001a` whose `UnlitTwoTexture` + `$translucent 1` renders solid black).
const SHORE_OV_MAT: &str = "desert/shore_wave_001";
const SHORE_PAD_HU: f64 = 96.0;
const SHORE_Z_BAND_HU: f64 = 40.0;
const SHORE_ALPHA_GOAL: f32 = 230.0;
const MAX_SHORE_OVS: usize = 16;

/// Returns `true` when `material` represents a playable Source water surface material.
pub fn is_water_material(material: &str) -> bool {
    let low = material.trim().to_ascii_lowercase().replace('\\', "/");
    if [
        "nodraw",
        "clip",
        "skybox",
        "trigger",
        "hint",
        "skip",
        "water_lod",
    ]
    .iter()
    .any(|ex| low.contains(ex))
    {
        return false;
    }
    low.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok.trim_end_matches(|c: char| c.is_ascii_digit()) == "water")
}

/// Empires tank traversal classification for a sampled water depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaterDepthClass {
    ShallowFord,
    CautionZone,
    DrownZone,
}

/// Single sampled depth reading inside a water brush footprint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaterDepthSample {
    pub pos: [f64; 3],
    pub depth_hu: f64,
    pub class: WaterDepthClass,
}

/// Ford-vs-drown analysis summary for one water volume brush.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterDepthAnalysis {
    pub water_z: f64,
    pub samples: Vec<WaterDepthSample>,
    pub shallow_count: usize,
    pub caution_count: usize,
    pub drown_count: usize,
    pub max_depth_hu: f64,
}

/// Specification for constructing a Source-legal water brush and supporting entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterVolumeSpec {
    pub name: Option<String>,
    pub min_xy: [f64; 2],
    pub max_xy: [f64; 2],
    pub water_z: f64,
    pub bottom_z: f64,
    pub water_material: String,
    pub blend_shoreline_alpha: bool,
    pub emit_shoreline_overlays: bool,
    pub bind_cubemaps: bool,
}

/// Builds a Source-legal water brush (`+Z` water face, 5 `TOOLS/TOOLSNODRAW` faces) with a unique
/// `vmf_side_id`, blends shoreline displacement alpha, and emits `water_lod_control`,
/// `env_cubemap` (`sides` bound), and optional shoreline `info_overlay` decals.
pub fn build_water_volume(
    blocks: &mut [Block],
    entities: &[Entity],
    spec: &WaterVolumeSpec,
) -> Result<(Block, Vec<Entity>, Vec<String>), String> {
    let (lo, hi) = (
        DVec2::from_array(spec.min_xy),
        DVec2::from_array(spec.max_xy),
    );
    if !lo.is_finite() || !hi.is_finite() || !spec.water_z.is_finite() || !spec.bottom_z.is_finite()
    {
        return Err("water volume coordinates must be finite".to_owned());
    }
    if hi.x <= lo.x || hi.y <= lo.y || spec.water_z <= spec.bottom_z + 4.0 {
        return Err("invalid water volume extents (require max > min, dz > 4 HU)".to_owned());
    }
    if spec.emit_shoreline_overlays {
        ensure_face_side_ids(blocks, &mut []);
    }
    let mat = if is_water_material(&spec.water_material) {
        spec.water_material.trim()
    } else {
        DEFAULT_WATER_MATERIAL
    };
    let top_sid = next_free_side_id(blocks, entities);
    let block_id = unique_water_id(blocks, spec.name.as_deref());
    let mut wb = Block::from_aabb(
        &block_id,
        DVec3::new(lo.x, lo.y, spec.bottom_z),
        DVec3::new(hi.x, hi.y, spec.water_z),
        TOOL_NODRAW,
    )
    .map_err(|e| e.to_string())?;
    wb.name = spec.name.clone().filter(|s| !s.trim().is_empty());
    let top = wb
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .ok_or("missing +Z water face")?;
    top.material = mat.to_owned();
    top.vmf_side_id = Some(top_sid);

    let (qmin, qmax) = (
        lo - DVec2::splat(SHORE_PAD_HU),
        hi + DVec2::splat(SHORE_PAD_HU),
    );
    let mut touched = BTreeSet::new();
    if spec.blend_shoreline_alpha {
        for snap in collect_disp_snaps(blocks, None, Some((qmin, qmax, 4.0))) {
            let cur = read_snap_alphas(blocks, &snap);
            let mut next = cur.clone();
            for (i, &p) in snap.positions.iter().enumerate() {
                let dz = (p.z - spec.water_z).abs();
                if p.x >= qmin.x
                    && p.x <= qmax.x
                    && p.y >= qmin.y
                    && p.y <= qmax.y
                    && dz <= SHORE_Z_BAND_HU
                {
                    let t = (dz / SHORE_Z_BAND_HU).clamp(0.0, 1.0);
                    let w = 1.0 - t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
                    next[i] = clean_alpha(cur[i] + (SHORE_ALPHA_GOAL - cur[i]) * (w as f32));
                }
            }
            if write_back_alphas(blocks, &snap, &next) > 0 {
                touched.insert(blocks[snap.block_idx].id.clone());
            }
        }
    }
    let touched_ids: Vec<String> = touched.into_iter().collect();
    if !touched_ids.is_empty() {
        stitch_displacement_alphas(blocks, &touched_ids);
    }

    let mut out = Vec::new();
    let ctr = (lo + hi) * 0.5;
    if !entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"))
    {
        out.push(
            Entity::point(format!("{block_id}_lod"), "water_lod_control")
                .with_property(
                    "origin",
                    format_origin(DVec3::new(ctr.x, ctr.y, spec.water_z + 64.0)),
                )
                .with_property("cheapwaterstartdistance", "1024")
                .with_property("cheapwaterenddistance", "2048"),
        );
    }
    if spec.bind_cubemaps {
        // A face can only take its reflection from one cubemap; VBSP complains about more.
        out.push(water_cubemap(
            format!("{block_id}_cubemap_1"),
            ((lo + hi) * 0.5).extend(spec.water_z + 56.0),
            top_sid,
        ));
    }
    if spec.emit_shoreline_overlays {
        let snaps = collect_disp_snaps(blocks, None, Some((lo, hi, 4.0)));
        emit_shore_overlays(blocks, &snaps, &block_id, spec.water_z, lo, hi, &mut out);
    }
    Ok((wb, out, touched_ids))
}

/// Ensures `vmf_side_id`s across `map` and binds every `+Z` water face (worldspawn and
/// brush entities such as `func_water_analog`) to an `env_cubemap` `sides` property.
pub fn bind_water_cubemaps_in_map(map: &mut Map) -> (usize, Vec<Entity>) {
    ensure_face_side_ids(&mut map.blocks, &mut map.entities);
    let mut water = Vec::new();
    for b in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        let Ok(rec) = b.reconstruct() else { continue };
        for rf in &rec.faces {
            let f = &b.faces[rf.face_index];
            if is_water_material(&f.material)
                && f.plane.normal.z > 0.9
                && let Some(sid) = f.vmf_side_id
            {
                water.push((
                    sid,
                    ((rec.bounds.min + rec.bounds.max) * 0.5).truncate(),
                    rec.bounds.max.z,
                ));
            }
        }
    }
    let (mut updated, mut created) = (BTreeSet::new(), Vec::new());
    for (sid, cxy, wz) in water {
        let mut already_bound = false;
        for (ei, e) in map.entities.iter_mut().enumerate() {
            if e.classname.eq_ignore_ascii_case("env_cubemap")
                && collect_prop_sids(&e.properties).contains(&sid)
            {
                if normalize_cubemap_sides(&mut e.properties, None) {
                    updated.insert(ei);
                }
                already_bound = true;
            }
        }
        if already_bound {
            continue;
        }
        let hit = map
            .entities
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if !e.classname.eq_ignore_ascii_case("env_cubemap") {
                    return None;
                }
                let o = e.origin()?;
                let dxy = o.truncate().distance(cxy);
                (dxy <= 1024.0 && (16.0..=256.0).contains(&(o.z - wz))).then_some((i, dxy))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((ei, _)) = hit {
            if normalize_cubemap_sides(&mut map.entities[ei].properties, Some(sid)) {
                updated.insert(ei);
            }
        } else {
            created.push(water_cubemap(
                format!("water_cubemap_{sid}"),
                DVec3::new(cxy.x, cxy.y, wz + 56.0),
                sid,
            ));
        }
    }
    (updated.len(), created)
}

/// Samples floor depths across worldspawn water brushes and classifies Empires tank fordability
/// (`<= 48 HU` shallow ford, `48..=64 HU` caution, `> 64 HU` drown zone), skipping dry islands.
pub fn analyze_water_ford_depths(blocks: &[Block], step_hu: f64) -> Vec<WaterDepthAnalysis> {
    analyze_water_ford_depths_slice(blocks, &[], step_hu)
}

/// Analyzes both worldspawn and brush-entity water volumes across `map`, merging all depth
/// samples into a single summary (taking solid ramps/bridges above riverbeds into account).
pub fn analyze_water_ford_depths_in_map(map: &Map, step_hu: f64) -> WaterDepthAnalysis {
    let per_vol = analyze_water_ford_depths_slice(&map.blocks, &map.entities, step_hu);
    let water_z = per_vol.first().map_or(0.0, |v| v.water_z);
    let mut out = WaterDepthAnalysis {
        water_z,
        samples: Vec::new(),
        shallow_count: 0,
        caution_count: 0,
        drown_count: 0,
        max_depth_hu: 0.0,
    };
    for v in per_vol {
        out.shallow_count += v.shallow_count;
        out.caution_count += v.caution_count;
        out.drown_count += v.drown_count;
        out.max_depth_hu = out.max_depth_hu.max(v.max_depth_hu);
        out.samples.extend(v.samples);
    }
    out
}

fn analyze_water_ford_depths_slice(
    blocks: &[Block],
    entities: &[Entity],
    step_hu: f64,
) -> Vec<WaterDepthAnalysis> {
    let step = if step_hu.is_finite() {
        step_hu.clamp(32.0, 256.0)
    } else {
        64.0
    };
    let solids: Vec<(DVec3, DVec3)> = blocks
        .iter()
        .chain(entities.iter().flat_map(|e| &e.blocks))
        .filter(|b| {
            !b.faces.is_empty()
                && !b
                    .faces
                    .iter()
                    .any(|f| f.displacement.is_some() || is_water_material(&f.material))
                && !b.faces.iter().all(|f| is_tool_material(&f.material))
        })
        .filter_map(|b| b.bounds().ok().map(|a| (a.min, a.max)))
        .collect();
    let water_boxes = collect_water_aabbs(blocks, entities);
    if water_boxes.is_empty() {
        return Vec::new();
    }
    let (mut all_lo, mut all_hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for &(lo, hi) in &water_boxes {
        all_lo = all_lo.min(lo.truncate());
        all_hi = all_hi.max(hi.truncate());
    }
    let disp_index = DispHeightIndex::from_blocks(blocks, all_lo, all_hi);
    water_boxes
        .into_iter()
        .map(|(lo, hi)| {
            let wz = hi.z;
            let (mut samples, mut sh, mut ca, mut dr, mut md) = (Vec::new(), 0, 0, 0, 0.0_f64);
            for y in axis_samples(lo.y, hi.y, step) {
                for x in axis_samples(lo.x, hi.x, step) {
                    let disp_z = disp_index.sample_z(x, y);
                    if disp_z.is_some_and(|z| z >= wz) {
                        continue;
                    }
                    let mut solid_sub: Option<f64> = None;
                    let mut solid_dry = false;
                    for &(a, b) in &solids {
                        if x >= a.x && x <= b.x && y >= a.y && y <= b.y {
                            if a.z <= wz && b.z > wz {
                                solid_dry = true;
                                break;
                            }
                            if b.z <= wz {
                                solid_sub = Some(solid_sub.map_or(b.z, |cur| cur.max(b.z)));
                            }
                        }
                    }
                    if solid_dry {
                        continue;
                    }
                    let fz = match (disp_z, solid_sub) {
                        (Some(dz), Some(sz)) => dz.max(sz),
                        (Some(dz), None) => dz,
                        (None, Some(sz)) => sz,
                        (None, None) => lo.z,
                    };
                    let depth = (wz - fz).max(0.0);
                    let class = if depth <= EMPIRES_TANK_SAFE_FORD_DEPTH_HU {
                        sh += 1;
                        WaterDepthClass::ShallowFord
                    } else if depth <= EMPIRES_TANK_DROWN_DEPTH_HU {
                        ca += 1;
                        WaterDepthClass::CautionZone
                    } else {
                        dr += 1;
                        WaterDepthClass::DrownZone
                    };
                    md = md.max(depth);
                    samples.push(WaterDepthSample {
                        pos: [x, y, wz],
                        depth_hu: depth,
                        class,
                    });
                }
            }
            WaterDepthAnalysis {
                water_z: wz,
                samples,
                shallow_count: sh,
                caution_count: ca,
                drown_count: dr,
                max_depth_hu: md,
            }
        })
        .collect()
}

pub(crate) fn water_surface_at(
    blocks: &[Block],
    entities: &[Entity],
    x: f64,
    y: f64,
) -> Option<f64> {
    collect_water_aabbs(blocks, entities)
        .into_iter()
        .filter(|(a, b)| x >= a.x && x <= b.x && y >= a.y && y <= b.y)
        .map(|(_, b)| b.z)
        .reduce(f64::max)
}

fn collect_water_aabbs(blocks: &[Block], entities: &[Entity]) -> Vec<(DVec3, DVec3)> {
    blocks
        .iter()
        .chain(entities.iter().flat_map(|e| &e.blocks))
        .filter(|b| {
            b.faces
                .iter()
                .any(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9)
        })
        .filter_map(|b| b.bounds().ok().map(|a| (a.min, a.max)))
        .collect()
}

fn is_tool_material(material: &str) -> bool {
    material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
        .starts_with("tools/")
}

fn axis_samples(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    if hi - lo <= step {
        return vec![(lo + hi) * 0.5];
    }
    let (mut out, mut v) = (Vec::new(), lo + step * 0.5);
    while v < hi - 1e-6 {
        out.push(v);
        v += step;
    }
    if out.is_empty() {
        out.push((lo + hi) * 0.5);
    }
    out
}

fn water_cubemap(id: String, origin: DVec3, sid: u64) -> Entity {
    Entity::point(id, "env_cubemap")
        .with_property("origin", format_origin(origin))
        .with_property("sides", sid.to_string())
        .with_property("cubemapsize", "0")
}

fn normalize_cubemap_sides(
    props: &mut std::collections::BTreeMap<String, String>,
    add: Option<u64>,
) -> bool {
    let side_keys: Vec<String> = props
        .keys()
        .filter(|k| k.eq_ignore_ascii_case("sides"))
        .cloned()
        .collect();
    let mut ids = collect_prop_sids(props);
    let added = add.is_some_and(|sid| ids.insert(sid));
    let non_canon = side_keys.len() > 1 || side_keys.iter().any(|k| k != "sides");
    if !added && !non_canon {
        return false;
    }
    for k in side_keys {
        props.remove(&k);
    }
    let s = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    props.insert("sides".to_owned(), s);
    true
}

fn collect_prop_sids(props: &std::collections::BTreeMap<String, String>) -> BTreeSet<u64> {
    props
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("sides"))
        .flat_map(|(_, v)| v.split_whitespace())
        .filter_map(|t| t.parse().ok())
        .collect()
}

fn next_free_side_id(blocks: &[Block], entities: &[Entity]) -> u64 {
    blocks
        .iter()
        .chain(entities.iter().flat_map(|e| &e.blocks))
        .flat_map(|b| &b.faces)
        .filter_map(|f| f.vmf_side_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1)
        .max(1)
}

fn unique_water_id(blocks: &[Block], name: Option<&str>) -> String {
    let used: BTreeSet<&str> = blocks.iter().map(|b| b.id.as_str()).collect();
    let stem = name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("water_volume");
    if !used.contains(stem) {
        return stem.to_owned();
    }
    (1usize..)
        .map(|i| format!("{stem}_{i}"))
        .find(|c| !used.contains(c.as_str()))
        .unwrap()
}

fn emit_shore_overlays(
    blocks: &[Block],
    snaps: &[DispPatchSnap],
    bid: &str,
    wz: f64,
    lo: DVec2,
    hi: DVec2,
    out: &mut Vec<Entity>,
) {
    let mut cands = Vec::new();
    for s in snaps {
        let Some(sid) = blocks[s.block_idx].faces[s.face_idx].vmf_side_id else {
            continue;
        };
        for (vi, &p) in s.positions.iter().enumerate() {
            let dz = (p.z - wz).abs();
            if dz <= 12.0 && p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y {
                cands.push((
                    dz,
                    blocks[s.block_idx].id.clone(),
                    vi,
                    p,
                    s.face_normal,
                    sid,
                ));
            }
        }
    }
    cands.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (&a.1, a.2).cmp(&(&b.1, b.2)))
    });
    let mut placed: Vec<DVec2> = Vec::new();
    for (_, _, _, p, face_n, sid) in cands {
        if placed.len() >= MAX_SHORE_OVS || placed.iter().any(|q| q.distance(p.truncate()) < 208.0)
        {
            continue;
        }
        // The slope leans towards the water, so the wave rolls in against the horizontal normal.
        // Skip steep embankments so foam overlays never stamp vertically across cliff walls.
        let n = sample_disp_height_normal(blocks, p.x, p.y, None).map_or(face_n, |(_, n)| n);
        if n.z < 0.72 {
            continue;
        }
        let sea = DVec3::new(n.x, n.y, 0.0).normalize_or(DVec3::NEG_Y);
        let along = sea.cross(n).normalize_or(DVec3::X);
        placed.push(p.truncate());
        out.push(make_info_overlay(
            format!("{bid}_shore_ov_{}", placed.len()),
            SHORE_OV_MAT,
            p,
            n,
            along,
            72.0,
            48.0,
            1.0,
            &[sid],
        ));
    }
}
