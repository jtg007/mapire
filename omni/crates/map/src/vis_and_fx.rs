//! World FX builders (rope chains, `func_tracktrain` routes, roof-aware `func_precipitation`)
//! plus re-exports for the VIS-helper generator (`vis_helpers`).

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_water::is_water_material;
use crate::model::{Block, Entity, Map, format_origin};
use crate::skybox_ring_geom::{finite_or, is_skybox_ring_block};
use crate::vis_helpers::{
    TOOL_NODRAW, find_sky_ceiling_bottom_z, is_tool_material, is_tool_skybox,
};

pub use crate::vis_helpers::{VisHelperConfig, VisHelperPlan, plan_vis_helpers};

const TOOL_TRIGGER: &str = "TOOLS/TOOLSTRIGGER";
const MIN_ROOF_CLEARANCE_HU: f64 = 64.0;
const MAX_COMPRESSED_AXES: usize = 64;
/// More weather entities than this only cost object slots.
const MAX_WEATHER_AREAS: usize = 8;
/// `func_precipitation` looks this far above the player for a roof.
const RAIN_LOOKS_UP_HU: f64 = 512.0;

/// World FX category emitted by the builders in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldFxKind {
    RopeChain,
    Tracktrain,
    Weather,
}

/// Output container returned by rope, tracktrain, and weather World FX builders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldFxOutput {
    pub kind: WorldFxKind,
    pub entities: Vec<Entity>,
    pub brush_count: usize,
}

/// Specification for [`build_rope_chain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeChainSpec {
    pub name_prefix: String,
    pub points: Vec<[f64; 3]>,
    pub slack: f64,
    pub width: f64,
    pub subdiv: u32,
    pub material: String,
}

impl Default for RopeChainSpec {
    fn default() -> Self {
        Self {
            name_prefix: "rope".to_owned(),
            points: Vec::new(),
            slack: 128.0,
            width: 2.0,
            subdiv: 2,
            material: "cable/cable.vmt".to_owned(),
        }
    }
}

/// Specification for [`build_tracktrain_route`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracktrainSpec {
    pub name_prefix: String,
    pub points: Vec<[f64; 3]>,
    pub speed: f64,
    pub wheels: f64,
    pub orientation_type: u8,
    pub loop_route: bool,
    pub car_half_extents: [f64; 3],
    pub material: String,
}

impl Default for TracktrainSpec {
    fn default() -> Self {
        Self {
            name_prefix: "train".to_owned(),
            points: Vec::new(),
            speed: 240.0,
            wheels: 64.0,
            orientation_type: 1,
            loop_route: true,
            car_half_extents: [48.0, 24.0, 24.0],
            material: TOOL_NODRAW.to_owned(),
        }
    }
}

/// Weather for `func_precipitation`. Empires only draws `preciptype` `0..=3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeatherKind {
    Rain,
    Snow,
    Ash,
    Snowfall,
    ParticleRain,
    ParticleSnow,
}

impl WeatherKind {
    /// Type 2 follows the player, so its flakes stay visible while running. Type 1 draws snow as
    /// thin streaks that look like rain, and type 3 thins out to nothing at running speed.
    pub fn preciptype(self) -> u8 {
        match self {
            Self::Rain | Self::ParticleRain => 0,
            Self::Snow | Self::Ash | Self::ParticleSnow => 2,
            Self::Snowfall => 3,
        }
    }

    fn color(self) -> &'static str {
        match self {
            Self::Ash => "104 98 92",
            Self::Snow | Self::ParticleSnow | Self::Snowfall => "228 238 248",
            Self::Rain | Self::ParticleRain => "200 215 230",
        }
    }

    /// The game caps the flakes of one entity and ignores `renderamt` beyond that, so denser
    /// weather needs more entities on top of each other.
    fn layers(self, density: u8) -> usize {
        if self.preciptype() == 2 {
            1 + usize::from(density.min(100)) / 34
        } else {
            1
        }
    }
}

/// Specification for [`build_roof_aware_weather`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WeatherSpec {
    pub name: String,
    /// Called `weather` in commands, where `kind` already says which effect to place.
    #[serde(rename = "weather")]
    pub kind: WeatherKind,
    pub density: u8,
    pub cell_size_hu: f64,
    pub sky_padding_hu: f64,
}

impl Default for WeatherSpec {
    fn default() -> Self {
        Self {
            name: "weather_main".to_owned(),
            kind: WeatherKind::Rain,
            density: 65,
            cell_size_hu: 256.0,
            sky_padding_hu: 64.0,
        }
    }
}

/// Emits 1 `move_rope` + `N-1` `keyframe_rope` entities chained via `NextKey`.
pub fn build_rope_chain(spec: &RopeChainSpec) -> Result<WorldFxOutput, String> {
    if spec.points.len() < 2 {
        return Err("rope chain requires at least 2 points".to_owned());
    }
    if spec
        .points
        .iter()
        .any(|&p| !DVec3::from_array(p).is_finite())
    {
        return Err("rope chain points must be finite".to_owned());
    }
    let prefix = sanitize_ident(&spec.name_prefix, "rope");
    let mat = if spec.material.trim().is_empty() {
        "cable/cable.vmt"
    } else {
        spec.material.trim()
    };
    let slack = finite_or(spec.slack, 128.0).clamp(0.0, 4096.0);
    let width = finite_or(spec.width, 2.0).clamp(0.2, 32.0);
    let subdiv = spec.subdiv.clamp(1, 8);

    let mut entities = Vec::with_capacity(spec.points.len());
    for (i, &raw) in spec.points.iter().enumerate() {
        let cls = if i == 0 { "move_rope" } else { "keyframe_rope" };
        let name = format!("{prefix}_{i}");
        let mut ent = Entity::point(&name, cls)
            .with_name(&name)
            .with_property("targetname", &name)
            .with_property("origin", format_origin(DVec3::from_array(raw)))
            .with_property("Slack", format!("{slack:.1}"))
            .with_property("Width", format!("{width:.2}"))
            .with_property("Subdiv", subdiv.to_string())
            .with_property("RopeMaterial", mat);
        if i == 0 {
            ent.properties
                .insert("MoveSpeed".to_owned(), "64".to_owned());
            ent.properties
                .insert("PositionInterpolator".to_owned(), "2".to_owned());
        }
        if i + 1 < spec.points.len() {
            ent.properties
                .insert("NextKey".to_owned(), format!("{prefix}_{}", i + 1));
        }
        entities.push(ent);
    }
    Ok(WorldFxOutput {
        kind: WorldFxKind::RopeChain,
        entities,
        brush_count: 0,
    })
}

/// Emits 1 `func_tracktrain` brush entity (`origin` + Source `+X` yaw) plus `N` chained `path_track` nodes.
pub fn build_tracktrain_route(spec: &TracktrainSpec) -> Result<WorldFxOutput, String> {
    if spec.points.len() < 2 {
        return Err("tracktrain route requires at least 2 points".to_owned());
    }
    if spec
        .points
        .iter()
        .any(|&p| !DVec3::from_array(p).is_finite())
    {
        return Err("tracktrain points must be finite".to_owned());
    }
    let half = DVec3::from_array(spec.car_half_extents);
    if !half.is_finite() || half.x <= 1.0 || half.y <= 1.0 || half.z <= 1.0 {
        return Err("car_half_extents must be finite and > 1 HU".to_owned());
    }
    let prefix = sanitize_ident(&spec.name_prefix, "train");
    let mat = if spec.material.trim().is_empty() {
        TOOL_NODRAW
    } else {
        spec.material.trim()
    };
    let (p0, p1) = (
        DVec3::from_array(spec.points[0]),
        DVec3::from_array(spec.points[1]),
    );
    let dir = p1.truncate() - p0.truncate();
    let yaw_deg = if dir.length_squared() > 1e-6 {
        dir.to_angle().to_degrees()
    } else {
        0.0
    };

    let mut entities = Vec::with_capacity(spec.points.len() + 1);
    let car_id = format!("{prefix}_train");
    let first_track = format!("{prefix}_track_0");
    let car_blk =
        Block::from_aabb(&car_id, p0 - half, p0 + half, mat).map_err(|e| e.to_string())?;
    entities.push(
        Entity::brush(&car_id, "func_tracktrain", vec![car_blk])
            .with_name(&car_id)
            .with_property("targetname", &car_id)
            .with_property("origin", format_origin(p0))
            .with_property("angles", format!("0 {yaw_deg:.2} 0"))
            .with_property("target", &first_track)
            .with_property("startspeed", "0")
            .with_property(
                "speed",
                format!("{:.1}", finite_or(spec.speed, 240.0).max(1.0)),
            )
            .with_property(
                "wheels",
                format!("{:.1}", finite_or(spec.wheels, 64.0).max(1.0)),
            )
            .with_property("orientationtype", spec.orientation_type.min(2).to_string())
            .with_property("height", "0"),
    );

    let n = spec.points.len();
    for (i, &raw) in spec.points.iter().enumerate() {
        let tid = format!("{prefix}_track_{i}");
        let mut node = Entity::point(&tid, "path_track")
            .with_name(&tid)
            .with_property("targetname", &tid)
            .with_property("origin", format_origin(DVec3::from_array(raw)));
        if i + 1 < n {
            node.properties
                .insert("target".to_owned(), format!("{prefix}_track_{}", i + 1));
        } else if spec.loop_route {
            node.properties
                .insert("target".to_owned(), first_track.clone());
        }
        entities.push(node);
    }
    Ok(WorldFxOutput {
        kind: WorldFxKind::Tracktrain,
        entities,
        brush_count: 1,
    })
}

/// Emits 1 to 3 `func_precipitation` brush entities (more with density) whose `TOOLS/TOOLSTRIGGER` brushes cover
/// only open-sky columns via exact compressed 2D grid decomposition (excluding skybox & roofs).
pub fn build_roof_aware_weather(map: &Map, spec: &WeatherSpec) -> Result<WorldFxOutput, String> {
    let playable: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| !is_skybox_ring_block(b))
        .collect();
    let non_sky_solids: Vec<(&Block, DVec3, DVec3)> = playable
        .iter()
        .filter(|b| !b.faces.iter().all(|f| is_tool_skybox(&f.material)))
        .filter_map(|b| b.bounds().ok().map(|a| (*b, a.min, a.max)))
        .collect();
    if non_sky_solids.is_empty() {
        return Err("map has no playable non-skybox geometry for weather volume".to_owned());
    }
    let (mut mn, mut mx) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for &(_, a, b) in &non_sky_solids {
        mn = mn.min(a);
        mx = mx.max(b);
    }
    let floor_z = mn.z;
    let pad = finite_or(spec.sky_padding_hu, 64.0).clamp(0.0, 512.0);
    let top_z = match find_sky_ceiling_bottom_z(&playable, mx.z) {
        Some(ceil_z) => (ceil_z - 16.0).min(mx.z + pad),
        None => mx.z + pad,
    };
    if top_z <= floor_z + 16.0 || mx.x - mn.x < 16.0 || mx.y - mn.y < 16.0 {
        return Err("weather volume bounds are degenerate".to_owned());
    }
    let roofs: Vec<(DVec2, DVec2)> = non_sky_solids
        .iter()
        .filter(|(b, a, _)| {
            a.z >= floor_z + MIN_ROOF_CLEARANCE_HU
                && !b
                    .faces
                    .iter()
                    .any(|f| f.displacement.is_some() || is_water_material(&f.material))
                && !b.faces.iter().all(|f| is_tool_material(&f.material))
        })
        .map(|(_, a, b)| (a.truncate(), b.truncate()))
        .collect();

    // Lower roofs stop the rain themselves: the game looks that far up for something solid.
    let tall: Vec<_> = non_sky_solids
        .iter()
        .filter(|(_, a, _)| a.z >= floor_z + RAIN_LOOKS_UP_HU)
        .map(|(_, a, b)| (a.truncate(), b.truncate()))
        .collect();
    let rect_list = decompose_uncovered_rects(
        mn.truncate(),
        mx.truncate(),
        &roofs,
        finite_or(spec.cell_size_hu, 256.0).clamp(64.0, 1024.0),
    );
    if rect_list.is_empty() {
        return Err("entire playable footprint is covered by roofs".to_owned());
    }
    let id = sanitize_ident(&spec.name, "weather_main");
    let mut entities = Vec::new();
    for (n, area) in weather_areas(rect_list, &tall).into_iter().enumerate() {
        let id = if n == 0 {
            id.clone()
        } else {
            format!("{id}_area_{n}")
        };
        entities.extend(weather_layers(&id, spec, area, floor_z, top_z));
    }
    if entities.is_empty() {
        return Err("no valid precipitation brushes could be constructed".to_owned());
    }
    Ok(WorldFxOutput {
        kind: WorldFxKind::Weather,
        brush_count: entities.iter().map(|e| e.blocks.len()).sum(),
        entities,
    })
}

/// Splits open-sky rectangles into a few entities. The game rains in the whole box around one
/// `func_precipitation`, not only in its brushes: one entity around a tall hall rains inside it.
fn weather_areas(
    rects: Vec<(DVec2, DVec2)>,
    tall_roofs: &[(DVec2, DVec2)],
) -> Vec<Vec<(DVec2, DVec2)>> {
    let size = |(a, b): (DVec2, DVec2)| (b.x - a.x).max(0.0) * (b.y - a.y).max(0.0);
    let under = |area: (DVec2, DVec2)| -> f64 {
        let shared = |r: &(DVec2, DVec2)| size((r.0.max(area.0), r.1.min(area.1)));
        tall_roofs.iter().map(shared).sum()
    };
    let around = |a: (DVec2, DVec2), b: (DVec2, DVec2)| (a.0.min(b.0), a.1.max(b.1));
    let mut areas: Vec<_> = rects.into_iter().map(|r| (r, vec![r])).collect();
    // Ground that the common box covers and neither of the two covered before.
    // Ground below a tall roof counts most, rain would fall inside.
    let waste = |a, b| {
        let both = around(a, b);
        size(both) - size(a) - size(b) + 1000.0 * (under(both) - under(a) - under(b)).max(0.0)
    };
    let merge = |areas: &mut Vec<((DVec2, DVec2), Vec<_>)>, i: usize, j: usize| {
        let (bounds, parts) = areas.remove(i.max(j));
        let kept = &mut areas[i.min(j)];
        kept.0 = around(kept.0, bounds);
        kept.1.extend(parts);
    };
    // Too many: the smallest one joins the neighbour it fits best.
    while areas.len() > MAX_WEATHER_AREAS {
        let by = |a: f64, b: f64| a.total_cmp(&b);
        let all = 0..areas.len();
        let small = all
            .clone()
            .min_by(|&a, &b| by(size(areas[a].0), size(areas[b].0)));
        let small = small.unwrap_or(0);
        let lost = |i: usize| waste(areas[small].0, areas[i].0);
        let partner = all
            .filter(|&i| i != small)
            .min_by(|&a, &b| by(lost(a), lost(b)));
        merge(&mut areas, small, partner.unwrap_or(1));
    }
    // Two that form a clean rectangle become one.
    let pairs = |n: usize| (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)));
    while let Some((i, j)) = pairs(areas.len()).find(|&(i, j)| waste(areas[i].0, areas[j].0) < 1.0)
    {
        merge(&mut areas, i, j);
    }
    areas.into_iter().map(|(_, parts)| parts).collect()
}

/// One `func_precipitation` over `rects`, or several on top of each other for dense snow.
fn weather_layers(
    id: &str,
    spec: &WeatherSpec,
    rects: Vec<(DVec2, DVec2)>,
    floor_z: f64,
    top_z: f64,
) -> Vec<Entity> {
    let mut blocks = Vec::with_capacity(rects.len());
    for (i, (rmin, rmax)) in rects.into_iter().enumerate() {
        let bid = format!("{id}_part_{i}");
        if let Ok(mut blk) = Block::from_aabb(
            &bid,
            DVec3::new(rmin.x, rmin.y, floor_z),
            DVec3::new(rmax.x, rmax.y, top_z),
            TOOL_TRIGGER,
        ) {
            blk.name = Some(bid);
            blocks.push(blk);
        }
    }
    if blocks.is_empty() {
        return Vec::new();
    }
    let layer = |id: &str, blocks: Vec<Block>| {
        Entity::brush(id, "func_precipitation", blocks)
            .with_name(id)
            .with_property("preciptype", spec.kind.preciptype().to_string())
            .with_property("renderamt", spec.density.min(100).to_string())
            .with_property("rendercolor", spec.kind.color())
    };
    let mut entities = vec![layer(id, blocks.clone())];
    for n in 1..spec.kind.layers(spec.density) {
        let id = format!("{id}_layer_{n}");
        let copies = blocks.iter().map(|b| {
            let mut copy = b.clone();
            copy.id = format!("{}_layer_{n}", b.id);
            copy.name = Some(copy.id.clone());
            copy
        });
        entities.push(layer(&id, copies.collect()));
    }
    entities
}

fn decompose_uncovered_rects(
    min_xy: DVec2,
    max_xy: DVec2,
    roofs: &[(DVec2, DVec2)],
    cell_size: f64,
) -> Vec<(DVec2, DVec2)> {
    let (mut xs, mut ys) = (vec![min_xy.x, max_xy.x], vec![min_xy.y, max_xy.y]);
    for &(r0, r1) in roofs {
        xs.push(r0.x.clamp(min_xy.x, max_xy.x));
        xs.push(r1.x.clamp(min_xy.x, max_xy.x));
        ys.push(r0.y.clamp(min_xy.y, max_xy.y));
        ys.push(r1.y.clamp(min_xy.y, max_xy.y));
    }
    sort_dedup_f64(&mut xs);
    sort_dedup_f64(&mut ys);
    if xs.len() > MAX_COMPRESSED_AXES || ys.len() > MAX_COMPRESSED_AXES {
        xs = uniform_stops(min_xy.x, max_xy.x, cell_size, MAX_COMPRESSED_AXES);
        ys = uniform_stops(min_xy.y, max_xy.y, cell_size, MAX_COMPRESSED_AXES);
    }
    let (nx, ny) = (xs.len().saturating_sub(1), ys.len().saturating_sub(1));
    if nx == 0 || ny == 0 {
        return Vec::new();
    }
    let mut active: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut finished = Vec::new();
    for iy in 0..ny {
        let cy = (ys[iy] + ys[iy + 1]) * 0.5;
        let mut run_set = BTreeSet::new();
        let mut start = None;
        for ix in 0..nx {
            let cx = (xs[ix] + xs[ix + 1]) * 0.5;
            let covered = roofs
                .iter()
                .any(|&(a, b)| cx > a.x && cx < b.x && cy > a.y && cy < b.y);
            if !covered {
                start.get_or_insert(ix);
            } else if let Some(s) = start.take() {
                run_set.insert((s, ix));
            }
        }
        if let Some(s) = start {
            run_set.insert((s, nx));
        }
        let mut next_active = Vec::new();
        for (ix0, ix1, y0, _) in active {
            if run_set.contains(&(ix0, ix1)) {
                next_active.push((ix0, ix1, y0, iy + 1));
            } else {
                finished.push((ix0, ix1, y0, iy));
            }
        }
        for &(ix0, ix1) in &run_set {
            if !next_active.iter().any(|&(a, b, _, _)| a == ix0 && b == ix1) {
                next_active.push((ix0, ix1, iy, iy + 1));
            }
        }
        active = next_active;
    }
    finished.extend(active);
    finished
        .into_iter()
        .filter(|&(ix0, ix1, y0, y1)| xs[ix1] - xs[ix0] >= 1.0 && ys[y1] - ys[y0] >= 1.0)
        .map(|(ix0, ix1, y0, y1)| (DVec2::new(xs[ix0], ys[y0]), DVec2::new(xs[ix1], ys[y1])))
        .collect()
}

fn sort_dedup_f64(vals: &mut Vec<f64>) {
    vals.sort_by(f64::total_cmp);
    vals.dedup_by(|a, b| (*a - *b).abs() < 0.5);
}

fn uniform_stops(lo: f64, hi: f64, cell: f64, max_stops: usize) -> Vec<f64> {
    let n = (((hi - lo) / cell).ceil() as usize).clamp(1, max_stops.saturating_sub(1));
    (0..=n)
        .map(|i| lo + (hi - lo) * (i as f64 / n as f64))
        .collect()
}

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let out: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        fallback.to_owned()
    } else {
        out
    }
}
