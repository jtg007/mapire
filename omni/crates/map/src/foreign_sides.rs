//! Finds a side for each team in a map of another game, and places for flags between them.

use glam::DVec3;

use crate::model::{Entity, Map};
use crate::walk_area::WalkArea;

const STARTS_PER_TEAM: usize = 16;
/// Starts farther away from the base than this are for later in the round of the other game.
const BASE_REACH_HU: f64 = 1200.0;
/// Two soldiers side by side.
const START_SPACING_HU: f64 = 72.0;
/// A base needs floor for a whole team.
const BASE_ROOM: f64 = 90_000.0;
/// Floor of a few rooms; less is not enough for a match.
const SMALL_AREA: f64 = 1_000_000.0;
/// Below every lamp and next to every prop somebody can stand.
const ANYWHERE: &[&str] = &[
    "info_node",
    "item_",
    "weapon_",
    "prop_",
    "light",
    "ambient_",
    "env_",
];
const FLAG_ROOM_REACH_HU: f64 = 256.0;

/// A flag between the bases.
pub(crate) struct FlagPlace {
    pub(crate) place: usize,
    pub(crate) owner: &'static str,
    /// Direction to the base of the Northern Faction.
    pub(crate) towards_nf: DVec3,
}

pub(crate) struct Sides {
    /// Places and directions for the Northern Faction and the Brenodi Empire.
    pub(crate) starts: [Vec<(DVec3, f64)>; 2],
    pub(crate) flags: Vec<FlagPlace>,
    pub(crate) from_map: bool,
    pub(crate) bases: [usize; 2],
    /// Length of the way from each base to every place.
    pub(crate) ways: [Vec<f64>; 2],
    /// Length of the shortest way between the bases.
    pub(crate) way: f64,
}

/// Explores the map and picks both sides. `None` if there is no place a soldier can stand.
pub(crate) fn find_sides(
    map: &Map,
    explore: impl Fn(&[DVec3]) -> WalkArea,
) -> Option<(WalkArea, Sides)> {
    let mut teams = team_starts(map);
    let mut seeds: Vec<DVec3> = teams.iter().flatten().map(|(p, _)| *p).collect();
    if teams.iter().any(Vec::is_empty) {
        seeds = places_players_stand(map);
    }
    let mut area = explore(&seeds);
    if teams.iter().any(Vec::is_empty) && size_of(&area) < SMALL_AREA {
        // A room somebody leaves only by a switch or a teleport; the map goes on elsewhere.
        let more = places_near(map, ANYWHERE);
        let other = explore(&more);
        if size_of(&other) > size_of(&area) {
            (area, seeds) = (other, more);
        }
    }
    if area.places.is_empty() {
        // Teams that start above the map come into it through a teleport.
        let arrivals = places_near(map, &["info_teleport_destination"]);
        area = explore(&arrivals);
        (teams, seeds) = (Default::default(), arrivals);
        if area.places.is_empty() {
            return None;
        }
    }
    let from_map = teams.iter().all(|t| !t.is_empty());
    let bases = if from_map {
        [area.nearest(teams[0][0].0)?, area.nearest(teams[1][0].0)?]
    } else {
        farthest_pair(&area, seeds.len())?
    };
    let ways = bases.map(|base| area.distances(base));
    let mut starts = teams;
    for side in 0..2 {
        fill_starts(
            &area,
            bases[side],
            &ways[side],
            &ways[1 - side],
            &mut starts[side],
        );
    }
    if starts.iter().any(Vec::is_empty) {
        return None;
    }
    let flags = flag_places(&area, bases, &ways);
    let way = ways[0][bases[1]].min(ways[1][bases[0]]);
    let sides = Sides {
        starts,
        flags,
        from_map,
        bases,
        ways,
        way,
    };
    Some((area, sides))
}

/// The starts of both teams as the map has them, those at the base first.
fn team_starts(map: &Map) -> [Vec<(DVec3, f64)>; 2] {
    let mut teams: [Vec<(DVec3, f64)>; 2] = Default::default();
    for e in &map.entities {
        if prop(e, "StartDisabled") == Some("1") {
            continue;
        }
        let side = match e.classname.trim().to_ascii_lowercase().as_str() {
            "info_player_counterterrorist" | "info_player_combine" | "info_player_allies" => 0,
            "info_player_terrorist" | "info_player_rebel" | "info_player_axis" => 1,
            "info_player_teamspawn" => match prop(e, "TeamNum") {
                Some("3") => 0,
                Some("2") => 1,
                _ => continue,
            },
            _ => continue,
        };
        if let Some(place) = e.origin() {
            teams[side].push((place, yaw_of(e)));
        }
    }
    let far_from = |place: DVec3, others: &[(DVec3, f64)]| {
        let ways = others.iter().map(|(p, _)| p.distance(place));
        ways.fold(f64::INFINITY, f64::min)
    };
    let bases = [0, 1].map(|side| {
        let others = &teams[1 - side];
        let own = teams[side].iter().map(|(p, _)| *p);
        own.max_by(|a, b| far_from(*a, others).total_cmp(&far_from(*b, others)))
    });
    for (team, base) in teams.iter_mut().zip(bases) {
        let Some(base) = base else { continue };
        team.retain(|(p, _)| p.distance(base) <= BASE_REACH_HU);
        team.sort_by(|a, b| a.0.distance(base).total_cmp(&b.0.distance(base)));
        team.truncate(32);
    }
    teams
}

fn size_of(area: &WalkArea) -> f64 {
    area.places.len() as f64 * area.spacing * area.spacing
}

/// Points of all objects whose class starts with one of `starts`.
fn places_near(map: &Map, starts: &[&str]) -> Vec<DVec3> {
    let fitting = map.entities.iter().filter(|e| {
        let class = e.classname.trim().to_ascii_lowercase();
        starts.iter().any(|start| class.starts_with(start))
    });
    fitting.filter_map(Entity::origin).collect()
}

/// Points where people are supposed to stand in the other game.
fn places_players_stand(map: &Map) -> Vec<DVec3> {
    let players = places_near(
        map,
        &[
            "info_player_",
            "info_survivor_",
            "info_teleport_destination",
        ],
    );
    if players.is_empty() {
        return places_near(map, ANYWHERE);
    }
    players
}

fn prop<'a>(e: &'a Entity, key: &str) -> Option<&'a str> {
    let mut all = e.properties.iter();
    let found = all.find(|(k, _)| k.eq_ignore_ascii_case(key));
    found.map(|(_, v)| v.trim())
}

fn yaw_of(e: &Entity) -> f64 {
    let angles = prop(e, "angles").and_then(|a| a.split_whitespace().nth(1)?.parse().ok());
    angles.filter(|a: &f64| a.is_finite()).unwrap_or(0.0)
}

/// Two places with room for a base and the longest way between them, which leads there and back.
/// `seeds` is how many of the first places may start an area of their own.
fn farthest_pair(area: &WalkArea, seeds: usize) -> Option<[usize; 2]> {
    let widest = (0..seeds.min(area.places.len())).map(|i| (area.round_trips(i), i));
    let (all, start) = widest.max_by_key(|(all, i)| (all.len(), std::cmp::Reverse(*i)))?;
    let farthest = |from: usize| -> usize {
        let ways = area.distances(from);
        let mut order = all.clone();
        order.sort_by(|&a, &b| ways[b].total_cmp(&ways[a]));
        let has_room = |&i: &usize| area.room(i, 320.0) >= BASE_ROOM;
        let mut tried = order.iter().copied().take(4000);
        tried.find(has_room).unwrap_or(order[0])
    };
    let first = farthest(start);
    let second = farthest(first);
    Some([first, second])
}

/// Adds starts around the base until a whole team fits.
fn fill_starts(
    area: &WalkArea,
    base: usize,
    own_way: &[f64],
    enemy_way: &[f64],
    starts: &mut Vec<(DVec3, f64)>,
) {
    let mut order: Vec<usize> = (0..own_way.len())
        .filter(|&i| own_way[i] < BASE_REACH_HU && area.even[i])
        .collect();
    order.sort_by(|&a, &b| own_way[a].total_cmp(&own_way[b]));
    // Soldiers look where the way to the enemy begins.
    let gate = order.iter().copied().filter(|&i| own_way[i] > 300.0);
    let gate = gate.min_by(|&a, &b| enemy_way[a].total_cmp(&enemy_way[b]));
    let gate = area.places[gate.unwrap_or(base)];
    for i in order {
        if starts.len() >= STARTS_PER_TEAM {
            break;
        }
        let place = area.places[i];
        if starts
            .iter()
            .all(|(p, _)| p.distance(place) >= START_SPACING_HU)
        {
            let look = (gate - place).truncate();
            starts.push((place, look.to_angle().to_degrees()));
        }
    }
}

fn flag_places(area: &WalkArea, bases: [usize; 2], ways: &[Vec<f64>; 2]) -> Vec<FlagPlace> {
    let total = |i: usize| ways[0][i] + ways[1][i];
    let reachable = |&i: &usize| total(i).is_finite();
    let shortest = (0..area.places.len()).filter(reachable).map(total);
    let shortest = shortest.fold(f64::INFINITY, f64::min);
    if !shortest.is_finite() {
        return Vec::new();
    }
    let shares: &[f64] = match shortest {
        ..2400.0 => &[0.5],
        ..9000.0 => &[0.25, 0.5, 0.75],
        _ => &[0.16, 0.33, 0.5, 0.67, 0.84],
    };
    let mut flags: Vec<FlagPlace> = Vec::new();
    for &share in shares {
        let near = |&i: &usize| {
            let detour = total(i) / shortest;
            detour < 1.3 && (ways[0][i] / total(i) - share).abs() < 0.05
        };
        let apart = |&i: &usize| {
            let mut others = flags.iter().map(|f| area.places[f.place]);
            others.all(|p| p.distance(area.places[i]) > 500.0)
        };
        let all = (0..area.places.len())
            .filter(reachable)
            .filter(near)
            .filter(apart);
        // Looking at every place of a big field is not worth the time.
        let all: Vec<usize> = all.collect();
        let every = all.len().div_ceil(400);
        let worth = |i: usize| {
            let detour = total(i) / shortest - 1.0;
            let off = (ways[0][i] / total(i) - share).abs();
            area.room(i, FLAG_ROOM_REACH_HU) / 200_000.0 - detour - off * 4.0
        };
        let rated = all.into_iter().step_by(every.max(1)).map(|i| (worth(i), i));
        let Some((_, place)) = rated.max_by(|a, b| a.0.total_cmp(&b.0)) else {
            continue;
        };
        let owner = match share {
            s if s < 0.45 => "1",
            s if s > 0.55 => "2",
            _ => "0",
        };
        let towards_nf = (area.places[bases[0]] - area.places[bases[1]]).normalize_or_zero();
        flags.push(FlagPlace {
            place,
            owner,
            towards_nf,
        });
    }
    if flags.is_empty() {
        // At least one, where both teams arrive at about the same time.
        let off = |i: &usize| (ways[0][*i] - ways[1][*i]).abs() + 0.2 * total(*i);
        let fairest = (0..area.places.len()).filter(reachable);
        let fairest = fairest.min_by(|a, b| off(a).total_cmp(&off(b)));
        flags.extend(fairest.map(|place| FlagPlace {
            place,
            owner: "0",
            towards_nf: (area.places[bases[0]] - area.places[bases[1]]).normalize_or_zero(),
        }));
    }
    flags
}

impl Sides {
    /// Adds neutral flags off the main way, so that there is a second way worth taking.
    pub(crate) fn add_side_flags(&mut self, area: &WalkArea) {
        let total = |i: usize| self.ways[0][i] + self.ways[1][i];
        let shares: &[f64] = match self.way {
            ..1800.0 => return,
            ..7000.0 => &[0.5],
            ..f64::INFINITY => &[0.38, 0.62],
            _ => return,
        };
        let fitting: Vec<usize> = (0..area.places.len())
            .filter(|&i| area.even[i] && (1.12..2.0).contains(&(total(i) / self.way)))
            .collect();
        let every = fitting.len().div_ceil(1500).max(1);
        let mut found: Vec<usize> = Vec::new();
        for &share in shares {
            let others = self.flags.iter().map(|f| f.place).chain(found.clone());
            let others: Vec<usize> = others.chain(self.bases).collect();
            let gap = |i: usize| {
                let far = others
                    .iter()
                    .map(|&o| area.places[o].distance(area.places[i]));
                far.fold(f64::INFINITY, f64::min)
            };
            let worth = |i: usize| {
                let off = (self.ways[0][i] / total(i) - share).abs();
                (off < 0.08 && gap(i) > 700.0 && area.room(i, FLAG_ROOM_REACH_HU) > BASE_ROOM * 0.5)
                    .then(|| gap(i) / self.way - off * 4.0)
            };
            let rated = fitting.iter().step_by(every);
            let rated = rated.filter_map(|&i| Some((worth(i)?, i)));
            found.extend(rated.max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, i)| i));
        }
        // One team alone must not get one.
        if found.len() < shares.len() {
            return;
        }
        let [nf, be] = self.bases;
        let towards_nf = (area.places[nf] - area.places[be]).normalize_or_zero();
        self.flags.extend(found.into_iter().map(|place| FlagPlace {
            place,
            owner: "0",
            towards_nf,
        }));
    }

    /// The flag in the middle, or a start if there are no flags.
    pub(crate) fn middle(&self, area: &WalkArea) -> DVec3 {
        let off = |f: &&FlagPlace| (self.ways[0][f.place] - self.ways[1][f.place]).abs();
        let flag = self.flags.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
        flag.map_or(self.starts[0][0].0, |f| area.places[f.place])
    }

    /// Two free places close to the starts of a team.
    pub(crate) fn crates_of(&self, area: &WalkArea, starts: &[(DVec3, f64)]) -> Vec<DVec3> {
        let base = starts[0].0;
        let mut free = area.even_places();
        free.retain(|p| {
            let apart = |(start, _): &(DVec3, f64)| start.distance(*p) > 90.0;
            p.distance(base) < BASE_REACH_HU && starts.iter().all(apart)
        });
        free.sort_by(|a, b| a.distance(base).total_cmp(&b.distance(base)));
        let mut out: Vec<DVec3> = Vec::new();
        for place in free {
            if out.len() < 2 && out.iter().all(|p| p.distance(place) > 90.0) {
                out.push(place);
            }
        }
        out
    }
}
