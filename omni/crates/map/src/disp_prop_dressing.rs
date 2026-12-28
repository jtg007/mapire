//! Deterministic Smart Prop Snap, Poisson-disc Prop Spray, batch 4-tier fade assignment, and
//! Empires biome / base tactical perimeter dressing (`Paket 5.3`).

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_prop_catalog::{BASE_PROPS_BE, BASE_PROPS_NF, BIOME_CATALOG, NO_VPHYSICS};
pub use crate::disp_prop_catalog::{BiomeDressingKind, SprayKind};
use crate::disp_road_bench::{sample_displacement_height_and_normal_at, slope_deg};
use crate::disp_water::water_surface_at;
use crate::empires_rules::{
    check_banned_static_prop, is_foliage_model, normalize_model_path, recommended_prop_fade,
    shadow_outlives_prop,
};
use crate::flat_floor::FlatFloors;
use crate::model::{Block, Entity, format_origin};
use crate::sha256::Sha256;

const BASE_RING_R: f64 = 640.0;
const DRIVE_HALF_DEG: f64 = 20.0;
const WATER_PAD_HU: f64 = 12.0;
const ROAD_SHOULDER_PAD_HU: f64 = 48.0;
const DEFAULT_ROAD_HALF_U_HU: f64 = 160.0;
const DEFAULT_ROAD_HALF_V_HU: f64 = 192.0;

/// Specification for deterministic Poisson-disc prop spraying onto displacement terrain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropSpraySpec {
    pub center: [f64; 2],
    pub radius_hu: f64,
    pub spacing_hu: f64,
    pub seed: u64,
    pub biome: BiomeDressingKind,
    #[serde(default, skip_serializing_if = "SprayKind::is_all")]
    pub kind: SprayKind,
    pub custom_model: Option<String>,
    pub custom_skin: i32,
    pub align_to_normal: bool,
    pub max_slope_deg: f64,
    pub min_z: Option<f64>,
    pub max_z: Option<f64>,
    pub max_props: usize,
}

impl Default for PropSpraySpec {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            radius_hu: 512.0,
            spacing_hu: 192.0,
            seed: 53,
            biome: BiomeDressingKind::Alpine,
            kind: SprayKind::All,
            custom_model: None,
            custom_skin: 0,
            align_to_normal: true,
            max_slope_deg: 36.0,
            min_z: None,
            max_z: None,
            max_props: 64,
        }
    }
}

/// Deterministically sprays terrain-snapped, water-avoiding, fade-tiered `prop_static` entities
/// inside `center ± radius_hu` using SHA-256-seeded SplitMix64 Poisson-disc placement.
pub fn spray_props_on_displacements(
    blocks: &[Block],
    existing: &[Entity],
    spec: &PropSpraySpec,
) -> Result<Vec<Entity>, String> {
    if let Some(m) = spec.custom_model.as_deref()
        && let Some(err) = check_banned_static_prop(m, spec.custom_skin)
    {
        return Err(err);
    }
    let ctr = DVec2::from_array(spec.center);
    if !ctr.is_finite()
        || !spec.radius_hu.is_finite()
        || spec.radius_hu <= 0.0
        || !spec.spacing_hu.is_finite()
        || spec.spacing_hu <= 0.0
    {
        return Err(
            "prop spray center, radius, and spacing must be finite and positive".to_owned(),
        );
    }
    if spec.max_props == 0 {
        return Ok(Vec::new());
    }
    let of_kind = |i: &usize| spec.kind.is_all() || spec.kind.includes(BIOME_CATALOG[*i].0);
    let mut palette: Vec<usize> = spec.biome.palette_indices().to_vec();
    palette.retain(of_kind);
    if palette.is_empty() {
        // This biome has none of its own.
        palette = (0..BIOME_CATALOG.len()).filter(of_kind).collect();
    }
    let max_slope = if spec.max_slope_deg.is_finite() {
        spec.max_slope_deg.clamp(1.0, 89.0)
    } else {
        36.0
    };
    let sep = spec.spacing_hu.max(24.0);
    let (sep_sq, ex_sq) = (sep * sep, (sep * 0.5) * (sep * 0.5));
    let ex_xy: Vec<DVec2> = existing
        .iter()
        .filter(|e| e.blocks.is_empty())
        .filter_map(|e| e.origin().map(DVec3::truncate))
        .collect();
    let road_obbs = collect_road_obbs(existing);
    let (mut rng, tag) = (
        SplitMix64::from_spray(spec),
        seed_tag(spec.seed, spec.center),
    );
    let (mut placed, mut out) = (Vec::<DVec2>::new(), Vec::new());
    let buildings = FlatFloors::of(blocks);
    let attempts = spec.max_props.saturating_mul(24).clamp(96, 4096);
    for _ in 0..attempts {
        if out.len() >= spec.max_props {
            break;
        }
        let (u, ang) = (rng.next_f64(), rng.next_f64() * std::f64::consts::TAU);
        let xy = ctr + DVec2::from_angle(ang) * (spec.radius_hu * u.sqrt());
        if placed.iter().any(|p| p.distance_squared(xy) < sep_sq)
            || ex_xy.iter().any(|p| p.distance_squared(xy) < ex_sq)
            || inside_any_road_obb(xy, &road_obbs, ROAD_SHOULDER_PAD_HU)
        {
            continue;
        }
        let terrain = sample_displacement_height_and_normal_at(blocks, xy.x, xy.y, None);
        let ground = terrain.or_else(|| Some((buildings.at(xy)?.0, DVec3::Z)));
        let Some((z, n)) = ground else {
            continue;
        };
        if water_surface_at(blocks, existing, xy.x, xy.y).is_some_and(|wz| z < wz + WATER_PAD_HU) {
            continue;
        }
        if spec.min_z.is_some_and(|lo| lo.is_finite() && z < lo)
            || spec.max_z.is_some_and(|hi| hi.is_finite() && z > hi)
        {
            continue;
        }
        let sd = slope_deg(n);
        if sd > max_slope {
            continue;
        }
        let (model, skin, rad) = match spec.custom_model.as_deref() {
            Some(m) => (m, spec.custom_skin, est_radius(m)),
            None => BIOME_CATALOG[palette[(rng.next_u64() as usize) % palette.len()]],
        };
        let on_road = (rad * 0.85 + 32.0).max(ROAD_SHOULDER_PAD_HU);
        if inside_any_road_obb(xy, &road_obbs, on_road) || buildings.occupied(xy, z, rad * 0.7) {
            continue;
        }
        let (fol, yaw) = (is_foliage_model(model), rng.next_f64() * 360.0);
        let angs = if spec.align_to_normal && !fol {
            align_angles(yaw, n)
        } else {
            [0.0, yaw, 0.0]
        };
        let z_pos = z - slope_embed(sd, 2.0);
        out.push(make_prop(
            format!("spray_{tag}_{:03}", out.len() + 1),
            model,
            skin,
            DVec3::new(xy.x, xy.y, z_pos),
            angs,
            rad,
            fol,
        ));
        placed.push(xy);
    }
    Ok(out)
}

/// Snaps targeted (or all) `prop_static` entities to terrain, optionally aligns pitch/roll for
/// non-foliage props, applies monotonic 4-tier fades and foliage VRAD flags, returning sorted IDs.
pub fn smart_snap_and_fade_props(
    blocks: &[Block],
    entities: &mut [Entity],
    target_ids: &[String],
    snap_to_terrain: bool,
    align_to_normal: bool,
    apply_four_tier_fades: bool,
) -> Vec<String> {
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let mut mod_ids = BTreeSet::new();
    for ent in entities.iter_mut() {
        if !ent.classname.eq_ignore_ascii_case("prop_static")
            || filter
                .as_ref()
                .is_some_and(|ids| !ids.contains(ent.id.as_str()))
        {
            continue;
        }
        let model = ent.properties.get("model").cloned().unwrap_or_default();
        let fol = is_foliage_model(&model);
        let mut ch = false;
        if (snap_to_terrain || align_to_normal)
            && let Some(o) = ent.origin()
            && let Some((z, n)) = sample_displacement_height_and_normal_at(blocks, o.x, o.y, None)
        {
            if snap_to_terrain {
                let tz = z - slope_embed(slope_deg(n), 0.0);
                if (o.z - tz).abs() > 1e-4 {
                    ch |= set_kv(ent, "origin", format_origin(DVec3::new(o.x, o.y, tz)));
                }
            }
            if align_to_normal && !fol {
                let yaw = parse_yaw(ent.properties.get("angles").map(String::as_str));
                ch |= set_kv(ent, "angles", fmt_angles(align_angles(yaw, n)));
            }
        }
        if apply_four_tier_fades {
            ch |= apply_fade_vrad(ent, &model, est_radius(&model), fol);
        }
        if ch {
            mod_ids.insert(ent.id.clone());
        }
    }
    mod_ids.into_iter().collect()
}

/// Generates a tactical perimeter ring of safe VPK base-dressing props around Empires commander or
/// building origins (or `center_xy` fallback) with `>= 256 HU` cardinal driveway clearances.
pub fn build_base_dressing_props(
    blocks: &[Block],
    entities: &[Entity],
    center_xy: Option<[f64; 2]>,
    seed: u64,
) -> Vec<Entity> {
    let road_obbs = collect_road_obbs(entities);
    let has_disp = blocks
        .iter()
        .any(|b| b.faces.iter().any(|f| f.displacement.is_some()));
    let mut bases: Vec<(DVec2, f64, bool)> = Vec::new();
    for e in entities {
        let c = e.classname.to_ascii_lowercase();
        let is_b =
            c == "emp_imp_commander" || c == "emp_nf_commander" || c.starts_with("emp_building_");
        if is_b
            && let Some(o) = e.origin()
            && !bases
                .iter()
                .any(|(b, _, _)| b.distance(o.truncate()) < 1024.0)
        {
            bases.push((o.truncate(), o.z, c.contains("_nf_")));
        }
    }
    if bases.is_empty()
        && let Some(c) = center_xy.map(DVec2::from_array).filter(|v| v.is_finite())
    {
        bases.push((c, 0.0, false));
    }
    let (mut rng, mut out) = (SplitMix64(seed ^ 0x53BA_5E00_D4E5_51A7), Vec::new());
    for (bi, (bxy, fb_z, is_nf)) in bases.into_iter().enumerate() {
        let table = if is_nf { BASE_PROPS_NF } else { BASE_PROPS_BE };
        let mut slot = 0usize;
        for q in 0..4 {
            let (lo, hi) = (
                q as f64 * 90.0 + DRIVE_HALF_DEG + 5.0,
                (q as f64 + 1.0) * 90.0 - DRIVE_HALF_DEG - 5.0,
            );
            for st in 0..2 {
                let deg = lo
                    + (hi - lo)
                        * ((st as f64 + 0.5 + (rng.next_f64() - 0.5) * 0.25).clamp(0.1, 0.9) * 0.5);
                let xy = bxy + DVec2::from_angle(deg.to_radians()) * BASE_RING_R;
                let (model, skin, rad) = table[(slot + rng.next_u64() as usize) % table.len()];
                if inside_any_road_obb(xy, &road_obbs, (rad + 32.0).max(ROAD_SHOULDER_PAD_HU)) {
                    continue;
                }
                let (z, n) =
                    match sample_displacement_height_and_normal_at(blocks, xy.x, xy.y, None) {
                        Some(h) => h,
                        None if !has_disp => (fb_z, DVec3::Z),
                        None => continue,
                    };
                if water_surface_at(blocks, entities, xy.x, xy.y)
                    .is_some_and(|wz| z < wz + WATER_PAD_HU)
                {
                    continue;
                }
                slot += 1;
                let angs = if slope_deg(n) <= 18.0 {
                    align_angles(deg + 90.0, n)
                } else {
                    [0.0, deg + 90.0, 0.0]
                };
                out.push(make_prop(
                    format!("base_{}_prop_{slot:02}", bi + 1),
                    model,
                    skin,
                    DVec3::new(xy.x, xy.y, z - 1.0),
                    angs,
                    rad,
                    false,
                ));
            }
        }
    }
    out
}

fn make_prop(
    id: String,
    model: &str,
    skin: i32,
    orig: DVec3,
    ang: [f64; 3],
    rad: f64,
    fol: bool,
) -> Entity {
    let solid = if fol {
        "0"
    } else if NO_VPHYSICS.contains(&normalize_model_path(model).as_str()) {
        "2"
    } else {
        "6"
    };
    let mut e = Entity::point(id, "prop_static")
        .with_property("model", model)
        .with_property("origin", format_origin(orig))
        .with_property("angles", fmt_angles(ang))
        .with_property("skin", skin.to_string())
        .with_property("solid", solid);
    apply_fade_vrad(&mut e, model, rad, fol);
    e
}

fn apply_fade_vrad(e: &mut Entity, model: &str, rad: f64, fol: bool) -> bool {
    let (fmin, fmax) = recommended_prop_fade(model, rad);
    let mut ch =
        set_kv(e, "fademindist", fmin.to_string()) | set_kv(e, "fademaxdist", fmax.to_string());
    if shadow_outlives_prop(model, fmax) {
        ch |= set_kv(e, "disableshadows", "1".to_owned());
    }
    if fol {
        ch |= set_kv(e, "disableselfshadowing", "1".to_owned())
            | set_kv(e, "ignorenormals", "1".to_owned());
    }
    ch
}

fn set_kv(e: &mut Entity, k: &str, v: String) -> bool {
    if e.properties.get(k).map(String::as_str) == Some(v.as_str()) {
        return false;
    }
    e.properties.insert(k.to_owned(), v);
    true
}

fn est_radius(model: &str) -> f64 {
    let m = normalize_model_path(model);
    const T: &[(&str, f64)] = &[
        ("rockcliff_cluster01", 444.0),
        ("rockcliff_cluster02", 290.0),
        ("rockcliff_cluster03", 162.0),
        ("rock_large_000", 236.0),
        ("rocklarge", 260.0),
        ("rockmedium", 76.0),
        ("spruce_tall", 240.0),
        ("spruce_medium", 190.0),
        ("spruce_windswep", 190.0),
        ("spruce", 160.0),
        ("stone_pine", 200.0),
        ("larch", 185.0),
        ("pine01", 233.0),
        ("fir03", 221.0),
        ("orex", 210.0),
        ("pine02", 190.0),
        ("pine_dead", 160.0),
        ("palm", 140.0),
        ("fir01", 138.0),
        ("poplar", 130.0),
        ("fir04", 129.0),
        ("fir02", 80.0),
        ("roadblock", 84.0),
        ("barrier", 72.0),
        ("bush", 56.0),
        ("fern", 48.0),
        ("hedgehog", 56.0),
        ("crate", 48.0),
        ("pallet", 48.0),
        ("barrel", 32.0),
    ];
    T.iter()
        .find(|(k, _)| m.contains(k))
        .map_or(110.0, |&(_, r)| r)
}

fn align_angles(yaw: f64, normal: DVec3) -> [f64; 3] {
    let n = normal.normalize_or_zero();
    if n.length_squared() < 0.25 {
        return [0.0, yaw, 0.0];
    }
    let ys = DVec2::from_angle(yaw.to_radians());
    let (fwd, left, nz) = (
        DVec3::new(ys.x, ys.y, 0.0),
        DVec3::new(-ys.y, ys.x, 0.0),
        n.z.abs().max(1e-6),
    );
    [
        DVec2::new(nz, n.dot(fwd))
            .to_angle()
            .to_degrees()
            .clamp(-45.0, 45.0),
        yaw,
        -DVec2::new(nz, n.dot(left))
            .to_angle()
            .to_degrees()
            .clamp(-45.0, 45.0),
    ]
}

#[inline]
fn slope_embed(sd: f64, flat: f64) -> f64 {
    if sd > 8.0 {
        4.0 + ((sd - 8.0) / 30.0).clamp(0.0, 1.0) * 4.0
    } else {
        flat
    }
}
fn parse_yaw(raw: Option<&str>) -> f64 {
    raw.and_then(|s| s.split_whitespace().nth(1))
        .and_then(|t| t.parse().ok())
        .filter(|v: &f64| v.is_finite())
        .unwrap_or(0.0)
}
fn fmt_angles(a: [f64; 3]) -> String {
    let c = |v: f64| if v.abs() < 1e-6 { 0.0 } else { v };
    format!("{:.2} {:.2} {:.2}", c(a[0]), c(a[1]), c(a[2]))
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn from_spray(spec: &PropSpraySpec) -> Self {
        let mut h = Sha256::new();
        h.update(b"omni-map-prop-spray");
        for bytes in [
            spec.seed.to_le_bytes(),
            spec.center[0].to_le_bytes(),
            spec.center[1].to_le_bytes(),
            spec.radius_hu.to_le_bytes(),
            spec.spacing_hu.to_le_bytes(),
        ] {
            h.update(&bytes);
        }
        h.update(&[spec.biome as u8]);
        Self(u64::from_str_radix(&h.finalize_hex()[..16], 16).unwrap_or(spec.seed))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn seed_tag(seed: u64, c: [f64; 2]) -> String {
    let mut h = Sha256::new();
    h.update(&seed.to_le_bytes());
    h.update(&c[0].to_le_bytes());
    h.update(&c[1].to_le_bytes());
    h.finalize_hex()[..6].to_owned()
}

struct RoadObb {
    center: DVec2,
    u: DVec2,
    v: DVec2,
    half_u: f64,
    half_v: f64,
}

impl RoadObb {
    fn contains(&self, p: DVec2, pad: f64) -> bool {
        let d = p - self.center;
        d.dot(self.u).abs() <= self.half_u + pad && d.dot(self.v).abs() <= self.half_v + pad
    }
}

fn inside_any_road_obb(p: DVec2, obbs: &[RoadObb], extra_pad_hu: f64) -> bool {
    let pad = extra_pad_hu.max(0.0);
    obbs.iter().any(|o| o.contains(p, pad))
}

/// Collects unpadded oriented 2D road-corridor rectangles from road/track `info_overlay` entities,
/// excluding cliff and shoreline decals (expanded per-prop by hull radius at placement time).
fn collect_road_obbs(entities: &[Entity]) -> Vec<RoadObb> {
    let mut out = Vec::new();
    for e in entities {
        if !e.classname.eq_ignore_ascii_case("info_overlay") {
            continue;
        }
        let mat = prop_ci(&e.properties, "material")
            .unwrap_or("")
            .to_ascii_lowercase();
        let name = e.name.as_deref().unwrap_or("").to_ascii_lowercase();
        let tag = format!("{mat} {name}");
        if tag.contains("cliff")
            || tag.contains("shore")
            || !["road", "track", "asphalt", "mud_road", "dirtroad"]
                .iter()
                .any(|k| tag.contains(k))
        {
            continue;
        }
        let Some(center) = prop_ci(&e.properties, "BasisOrigin")
            .and_then(parse_vec2_from_vec3)
            .or_else(|| e.origin().map(DVec3::truncate))
        else {
            continue;
        };
        let u_raw = prop_ci(&e.properties, "BasisU")
            .and_then(parse_vec2_from_vec3)
            .unwrap_or(DVec2::X);
        let u = if u_raw.length_squared() > 1e-6 {
            u_raw.normalize()
        } else {
            DVec2::X
        };
        let v_raw = prop_ci(&e.properties, "BasisV")
            .and_then(parse_vec2_from_vec3)
            .unwrap_or(DVec2::new(-u.y, u.x));
        let v = if v_raw.length_squared() > 1e-6 && v_raw.normalize().dot(u).abs() < 0.95 {
            v_raw.normalize()
        } else {
            DVec2::new(-u.y, u.x)
        };
        let (hu, hv) = overlay_half_extents(&e.properties);
        out.push(RoadObb {
            center,
            u,
            v,
            half_u: hu,
            half_v: hv,
        });
    }
    out
}

fn overlay_half_extents(props: &BTreeMap<String, String>) -> (f64, f64) {
    let (mut max_u, mut max_v) = (0.0_f64, 0.0_f64);
    for key in ["uv0", "uv1", "uv2", "uv3"] {
        if let Some(p) = prop_ci(props, key).and_then(parse_vec2_from_vec3) {
            max_u = max_u.max(p.x.abs());
            max_v = max_v.max(p.y.abs());
        }
    }
    if max_u >= 8.0 && max_v >= 8.0 {
        return (max_u, max_v);
    }
    let span = |a: &str, b: &str, fb: f64| -> f64 {
        match (
            prop_ci(props, a).and_then(|s| s.trim().parse::<f64>().ok()),
            prop_ci(props, b).and_then(|s| s.trim().parse::<f64>().ok()),
        ) {
            (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && (hi - lo).abs() >= 32.0 => {
                (hi - lo).abs() * 0.5
            }
            _ => fb,
        }
    };
    (
        span("StartU", "EndU", DEFAULT_ROAD_HALF_U_HU),
        span("StartV", "EndV", DEFAULT_ROAD_HALF_V_HU),
    )
}

fn prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .get(key)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

fn parse_vec2_from_vec3(raw: &str) -> Option<DVec2> {
    let mut it = raw.split_whitespace();
    let x: f64 = it.next()?.parse().ok()?;
    let y: f64 = it.next()?.parse().ok()?;
    let _z: f64 = it.next()?.parse().ok()?;
    let v = DVec2::new(x, y);
    v.is_finite().then_some(v)
}
