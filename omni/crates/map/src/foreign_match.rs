//! What turns a playable map of another game into a good one for Empires: flags with names that
//! cost the enemy reinforcements, cover on open stretches, and sound and light that fit.

use glam::DVec3;

use crate::atmo_finish::{AtmosphereFinishConfig, plan_atmosphere_finish};
use crate::foreign_sides::Sides;
use crate::model::{Entity, Map, format_origin};
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::walk_area::{WalkArea, floor_below, headroom};

/// Height of the eyes of a crouching soldier; what is lower hides nobody.
const EYES_HU: f64 = 44.0;
const DIRECTIONS: usize = 8;
const FARTHEST_VIEW_HU: f64 = 2048.0;
/// With a wall this close nobody needs more cover.
const COVER_CLOSE_HU: f64 = 260.0;
/// A place with a view as long as this in some direction is dangerous to cross.
const LONG_VIEW_HU: f64 = 800.0;
/// Free floor around a piece of cover, so nobody and nothing gets stuck.
const FREE_AROUND_HU: f64 = 200.0;
const COVER_SPACING_HU: f64 = 480.0;
const MOST_COVER_PER_HALF: usize = 12;
const MOST_LOOKED_AT: usize = 3000;
const MOST_SOUNDS_OUTSIDE: usize = 5;
const MOST_SOUNDS_INSIDE: usize = 7;
const CEILING_HU: f64 = 1200.0;

/// Reinforcements of a team and how fast a flag takes them from the enemy.
pub(crate) struct Tickets {
    pub(crate) start: u32,
    pub(crate) per_flag: f64,
}

/// A round ends after about half an hour even if nobody gets ahead.
pub(crate) fn tickets(sides: &Sides) -> Tickets {
    let start = match sides.way {
        ..2400.0 => 120,
        ..6000.0 => 180,
        _ => 240,
    };
    let flags = sides.flags.len().max(1) as f64;
    Tickets {
        start,
        per_flag: (0.3 / flags * 100.0).round() / 100.0,
    }
}

/// Shortest free distance in eight directions at eye height.
fn views(world: &PlaytestWorld, place: DVec3) -> [f64; DIRECTIONS] {
    std::array::from_fn(|i| {
        let angle = i as f64 * std::f64::consts::TAU / DIRECTIONS as f64;
        let way = glam::DVec2::from_angle(angle);
        let from = place + DVec3::Z * EYES_HU;
        let hit = world.raycast(
            from.to_array(),
            [way.x, way.y, 0.0],
            FARTHEST_VIEW_HU,
            CollisionMask::Infantry,
        );
        hit.map_or(FARTHEST_VIEW_HU, |hit| hit.t)
    })
}

/// Pieces of cover: model, distance along the front, distance towards the own side.
type Piece = (&'static str, f64, f64);
const FOR_NF: &[&[Piece]] = &[
    &[("models/common/props_general/concretebarrier.mdl", 0.0, 0.0)],
    &[
        ("models/nf/props/nf_crate01.mdl", -40.0, 0.0),
        ("models/nf/props/nf_crate02.mdl", 0.0, 0.0),
        ("models/nf/props/nf_crate03.mdl", 40.0, 4.0),
        ("models/nf/props/nf_barrel01.mdl", 24.0, 42.0),
    ],
];
const FOR_BE: &[&[Piece]] = &[
    &[("models/common/props_general/concretebarrier.mdl", 0.0, 0.0)],
    &[
        ("models/imperial/props/imp_crate2.mdl", -36.0, 0.0),
        ("models/imperial/props/imp_crate3.mdl", 26.0, 0.0),
        ("models/imperial/props/imp_crate3.mdl", -30.0, 60.0),
    ],
];

/// Puts cover where the ways between the bases cross open ground, the same number on both halves.
/// `keep_free` are places of starts, flags and vehicles.
pub(crate) fn cover(
    world: &PlaytestWorld,
    area: &WalkArea,
    sides: &Sides,
    keep_free: &[DVec3],
) -> Vec<Entity> {
    let [to_nf, to_be] = &sides.ways;
    let used = (0..area.places.len()).filter(|&i| {
        let way = to_nf[i] + to_be[i];
        area.even[i] && way < sides.way * 1.7 && to_nf[i].min(to_be[i]) > 500.0
    });
    let used: Vec<usize> = used.collect();
    let every = used.len().div_ceil(MOST_LOOKED_AT).max(1);
    let mut open: Vec<(f64, usize)> = Vec::new();
    for i in used.into_iter().step_by(every) {
        let views = views(world, area.places[i]);
        let nearest = views.iter().copied().fold(f64::INFINITY, f64::min);
        let longest = views.iter().copied().fold(0.0, f64::max);
        if nearest > COVER_CLOSE_HU && longest > LONG_VIEW_HU {
            open.push((views.iter().sum(), i));
        }
    }
    open.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut halves: [Vec<usize>; 2] = Default::default();
    let mut taken = keep_free.to_vec();
    for (_, i) in open {
        let place = area.places[i];
        let half = usize::from(to_nf[i] > to_be[i]);
        let is_apart = |p: &DVec3| p.distance(place) >= COVER_SPACING_HU;
        if halves[half].len() < MOST_COVER_PER_HALF
            && taken.iter().all(is_apart)
            && has_flat_ground(world, place)
        {
            halves[half].push(i);
            taken.push(place);
        }
    }
    let count = halves[0].len().min(halves[1].len());
    let front = (area.places[sides.bases[1]] - area.places[sides.bases[0]])
        .truncate()
        .normalize_or(glam::DVec2::X);
    let mut out = Vec::new();
    for (half, (places, kinds)) in halves.iter().zip([FOR_NF, FOR_BE]).enumerate() {
        let team = ["nf", "imp"][half];
        let front = if half == 0 { front } else { -front };
        for (n, &i) in places.iter().take(count).enumerate() {
            for (k, (model, along, behind)) in kinds[n % kinds.len()].iter().enumerate() {
                let offset = front.perp() * *along - front * *behind;
                let place = area.places[i] + offset.extend(0.0);
                let Some(floor) = floor_below(world, place + DVec3::Z * 16.0, 48.0) else {
                    continue;
                };
                let id = format!("cover_{team}_{}_{}", n + 1, k + 1);
                let turn = front.to_angle().to_degrees().round() + 90.0;
                out.push(
                    Entity::point(id, "prop_static")
                        .with_property("origin", format_origin(floor))
                        .with_property("angles", format!("0 {} 0", turn.rem_euclid(360.0)))
                        .with_property("model", *model)
                        .with_property("solid", "6")
                        .with_property("skin", "0"),
                );
            }
        }
    }
    out
}

/// Level ground with room to walk around.
fn has_flat_ground(world: &PlaytestWorld, place: DVec3) -> bool {
    let around = (0..DIRECTIONS).map(|i| {
        let angle = i as f64 * std::f64::consts::TAU / DIRECTIONS as f64;
        glam::DVec2::from_angle(angle).extend(0.0)
    });
    let level = |offset: DVec3, most: f64| {
        let floor = floor_below(world, place + offset + DVec3::Z * 24.0, 96.0);
        floor.is_some_and(|f| (f.z - place.z).abs() <= most)
    };
    headroom(world, place, 128.0) >= 128.0
        && around
            .into_iter()
            .all(|way| level(way * 64.0, 3.0) && level(way * FREE_AROUND_HU, 40.0))
}

/// A name for the place of a flag that tells soldiers where it is, such as `North Yard`.
pub(crate) fn flag_names(world: &PlaytestWorld, area: &WalkArea, sides: &Sides) -> Vec<String> {
    let places = sides.flags.iter().map(|f| area.places[f.place]);
    let places: Vec<DVec3> = places.collect();
    let count = places.len().max(1) as f64;
    let middle = places.iter().sum::<DVec3>() / count;
    let mut names: Vec<String> = Vec::new();
    for (place, flag) in places.iter().zip(&sides.flags) {
        let offset = *place - middle;
        let side = match (offset.x, offset.y) {
            _ if offset.truncate().length() < 300.0 => "Central",
            (x, y) if x.abs() > y.abs() * 2.0 => ["West", "East"][usize::from(x > 0.0)],
            (x, y) if y.abs() > x.abs() * 2.0 => ["South", "North"][usize::from(y > 0.0)],
            (x, y) if y > 0.0 => ["Northwest", "Northeast"][usize::from(x > 0.0)],
            (x, _) => ["Southwest", "Southeast"][usize::from(x > 0.0)],
        };
        let room = area.room(flag.place, 400.0);
        let kind = match headroom(world, *place, CEILING_HU) {
            h if h < 180.0 && room < 60_000.0 => "Passage",
            h if h < 500.0 => "Hall",
            _ if offset.z > 160.0 => "Heights",
            _ if room < 160_000.0 => "Yard",
            _ => "Square",
        };
        let name = format!("{side} {kind}");
        let same = names.iter().filter(|n| n.starts_with(&name)).count();
        names.push(match same {
            0 => name,
            _ => format!("{name} {}", same + 1),
        });
    }
    names
}

/// Words in the names of textures and the sounds of the place they belong to.
const SOUNDS: &[(&str, &[&str])] = &[
    ("mapire_snow", &["snow", "ice", "frost"]),
    (
        "mapire_desert",
        &["sand", "desert", "dust", "egypt", "adobe"],
    ),
    (
        "mapire_forest",
        &["grass", "forest", "leaves", "bark", "moss"],
    ),
    (
        "mapire_industry",
        &[
            "metal", "pipe", "factory", "machine", "generic", "crete", "steel",
        ],
    ),
    (
        "mapire_city",
        &["brick", "street", "asphalt", "plaster", "road"],
    ),
];

fn sound_outside(map: &Map) -> &'static str {
    let mut counts = [0usize; 5];
    let faces = map.blocks.iter().flat_map(|b| &b.faces);
    for face in faces.filter(|f| f.displacement.is_some() || f.plane.normal.z > 0.7) {
        let name = face.material.to_ascii_lowercase();
        for (count, (_, words)) in counts.iter_mut().zip(SOUNDS) {
            *count += usize::from(words.iter().any(|w| name.contains(w)));
        }
    }
    let sun = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("light_environment"));
    let strength = sun.and_then(|e| {
        let light = e.properties.get("_light")?;
        light.split_whitespace().nth(3)?.parse::<f64>().ok()
    });
    if strength.is_some_and(|s| s < 60.0) {
        return "mapire_night";
    }
    let best = (0..SOUNDS.len()).max_by_key(|&i| (counts[i], SOUNDS.len() - i));
    match best {
        Some(i) if counts[i] > 0 => SOUNDS[i].0,
        _ => "emp_alpine_wind",
    }
}

/// Light that adapts to the eye, distant haze and sounds, as far as the map has none of its own.
pub(crate) fn mood(map: &Map, world: &PlaytestWorld, area: &WalkArea) -> Vec<Entity> {
    let has = |class: &str| {
        let mut all = map.entities.iter();
        all.any(|e| e.classname.eq_ignore_ascii_case(class))
    };
    let config = AtmosphereFinishConfig {
        enable_env_sun: false,
        place_soundscapes: false,
        place_accent_lights: false,
        sync_detail_vbsp: false,
        ..AtmosphereFinishConfig::default()
    };
    let has_exposure = has("env_tonemap_controller");
    let anchor = format_origin(area.places[0] + DVec3::Z * 48.0);
    let planned = plan_atmosphere_finish(map, &config).entities_to_upsert;
    let mut out: Vec<Entity> = planned
        .into_iter()
        .filter(|e| match e.classname.as_str() {
            "logic_auto" => !has_exposure,
            class => !has(class),
        })
        .map(|e| e.with_property("origin", anchor.as_str()))
        .collect();
    if !has("env_soundscape") && !has("env_soundscape_triggerable") {
        out.extend(sounds(map, world, area));
    }
    out
}

/// Sounds for outside and inside, spread so that everybody hears the right one.
fn sounds(map: &Map, world: &PlaytestWorld, area: &WalkArea) -> Vec<Entity> {
    let every = area.places.len().div_ceil(MOST_LOOKED_AT).max(1);
    let places = area.places.iter().step_by(every);
    let measured = places.map(|p| (*p, headroom(world, *p, CEILING_HU)));
    let (outside, inside): (Vec<_>, Vec<_>) = measured.partition(|(_, room)| *room >= 600.0);
    let mut out = Vec::new();
    for (tag, sound, places, most) in [
        ("outside", sound_outside(map), &outside, MOST_SOUNDS_OUTSIDE),
        ("inside", "mapire_bunker", &inside, MOST_SOUNDS_INSIDE),
    ] {
        // Always the place that is farthest away from those chosen before.
        let mut chosen: Vec<(DVec3, f64)> = Vec::new();
        while chosen.len() < most.min(places.len()) {
            let gap = |p: &DVec3| {
                let ways = chosen.iter().map(|(c, _)| c.distance(*p));
                ways.fold(f64::INFINITY, f64::min)
            };
            let farthest = places.iter().max_by(|a, b| gap(&a.0).total_cmp(&gap(&b.0)));
            let Some(&(place, room)) = farthest else {
                break;
            };
            if gap(&place) < 700.0 {
                break;
            }
            chosen.push((place, room));
        }
        let reach = |p: &DVec3| {
            let nearest = chosen.iter().map(|(c, _)| c.distance(*p));
            nearest.fold(f64::INFINITY, f64::min)
        };
        let radius = places.iter().map(|(p, _)| reach(p)).fold(512.0, f64::max);
        for (i, (place, room)) in chosen.iter().enumerate() {
            // The game plays it only with a clear line to the player, so it hangs up high.
            let height = (room - 32.0).clamp(48.0, 512.0);
            out.push(
                Entity::point(format!("sound_{tag}_{}", i + 1), "env_soundscape")
                    .with_property("origin", format_origin(*place + DVec3::Z * height))
                    .with_property("soundscape", sound)
                    .with_property("radius", (radius * 1.2).ceil().min(6000.0).to_string()),
            );
        }
    }
    out
}
