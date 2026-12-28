//! Walks through a map like a soldier and remembers every place that can be reached.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use glam::{DVec2, DVec3};

use crate::collision_bvh::{EMPIRES_PLAYER_HULL_HALF_XY, EMPIRES_PLAYER_HULL_HEIGHT};
use crate::geometry::Aabb;
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};

/// One step while walking between two places.
const STRIDE_HU: f64 = 32.0;
/// Highest edge a soldier gets over by jumping.
const JUMP_HU: f64 = 40.0;
/// Deepest fall without damage.
const DROP_HU: f64 = 200.0;
const LADDER_REACH_HU: f64 = 72.0;
const STEEPEST_NORMAL_Z: f64 = 0.7;
const HEAD_HU: f64 = 68.0;
const MOST_PLACES: usize = 40_000;
const WIDEST_SPACING: f64 = 512.0;
/// Floors of a building closer than this are the same place.
const FLOOR_HEIGHT_HU: f64 = 48.0;

/// All places that can be reached on foot from the seeds, in a grid with `spacing`.
pub(crate) struct WalkArea {
    pub(crate) places: Vec<DVec3>,
    /// Whether somebody can start there: the floor is even and nothing touches the body.
    pub(crate) even: Vec<bool>,
    ways: Vec<Vec<u32>>,
    pub(crate) spacing: f64,
}

impl WalkArea {
    /// `no_go` are places that hurt, such as the bottom of a pit.
    pub(crate) fn explore(
        world: &PlaytestWorld,
        seeds: &[DVec3],
        no_go: &[Aabb],
        ladders: &[Aabb],
    ) -> Self {
        let mut spacing = 32.0;
        loop {
            let area = Self::explore_grid(world, seeds, no_go, ladders, spacing);
            if area.places.len() < MOST_PLACES || spacing >= WIDEST_SPACING {
                return area;
            }
            spacing *= 2.0;
        }
    }

    fn explore_grid(
        world: &PlaytestWorld,
        seeds: &[DVec3],
        no_go: &[Aabb],
        ladders: &[Aabb],
        spacing: f64,
    ) -> Self {
        let mut area = Self {
            places: Vec::new(),
            even: Vec::new(),
            ways: Vec::new(),
            spacing,
        };
        let mut known: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
        let mut queue = VecDeque::new();
        let cell = |p: DVec3| {
            let xy = (p.truncate() / spacing).round();
            let floor = (p.z / FLOOR_HEIGHT_HU).round();
            (xy.x as i64, xy.y as i64, floor as i64)
        };
        for seed in seeds {
            let Some(start) = floor_below(world, *seed + DVec3::Z * 8.0, 256.0) else {
                continue;
            };
            let id = area.places.len() as u32;
            if let std::collections::btree_map::Entry::Vacant(free) = known.entry(cell(start)) {
                free.insert(id);
                area.places.push(start);
                area.ways.push(Vec::new());
                queue.push_back(id);
            }
        }
        while let Some(from) = queue.pop_front() {
            let here = area.places[from as usize];
            let middle = (here.truncate() / spacing).round();
            let steps = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];
            let goals = steps.map(|(dx, dy)| (middle + DVec2::new(dx, dy)) * spacing);
            let walked = goals.iter().filter_map(|goal| walk(world, here, *goal));
            let climbed = ladders
                .iter()
                .filter_map(|ladder| climb(world, here, ladder));
            for there in walked.chain(climbed) {
                let feet = there + DVec3::Z * 16.0;
                let hurts = |zone: &Aabb| feet.clamp(zone.min, zone.max) == feet;
                if !is_free(world, there) || no_go.iter().any(hurts) || is_deep(world, there) {
                    continue;
                }
                let id = *known.entry(cell(there)).or_insert_with(|| {
                    area.places.push(there);
                    area.ways.push(Vec::new());
                    queue.push_back(area.places.len() as u32 - 1);
                    area.places.len() as u32 - 1
                });
                if id != from {
                    area.ways[from as usize].push(id);
                }
            }
            if area.places.len() >= MOST_PLACES {
                break;
            }
        }
        area
    }

    /// Checks where somebody can start in `world`, which has everything in it that is solid.
    pub(crate) fn with_even_floor(mut self, world: &PlaytestWorld) -> Self {
        self.even = self.places.iter().map(|p| is_even(world, *p)).collect();
        self
    }

    /// Length of the way from `start` to every place, infinite where no way leads.
    pub(crate) fn distances(&self, start: usize) -> Vec<f64> {
        self.distances_where(start, |_| true)
    }

    /// Like [`Self::distances`], but only over places that `fits` allows.
    pub(crate) fn distances_where(&self, start: usize, fits: impl Fn(usize) -> bool) -> Vec<f64> {
        let mut out = vec![f64::INFINITY; self.places.len()];
        let mut queue = BinaryHeap::from([(Reverse(0u64), start)]);
        out[start] = 0.0;
        while let Some((Reverse(at), from)) = queue.pop() {
            if at as f64 > out[from].ceil() {
                continue;
            }
            for &to in &self.ways[from] {
                let to = to as usize;
                if !fits(to) {
                    continue;
                }
                let way = out[from] + self.places[from].distance(self.places[to]);
                if way + 1e-6 < out[to] {
                    out[to] = way;
                    queue.push((Reverse(way.ceil() as u64), to));
                }
            }
        }
        out
    }

    pub(crate) fn even_places(&self) -> Vec<DVec3> {
        let all = self.places.iter().zip(&self.even);
        all.filter(|(_, even)| **even).map(|(p, _)| *p).collect()
    }

    /// Every place one can go to from `start` and come back from.
    pub(crate) fn round_trips(&self, start: usize) -> Vec<usize> {
        let mut back = vec![Vec::new(); self.places.len()];
        for (from, ways) in self.ways.iter().enumerate() {
            for &to in ways {
                back[to as usize].push(from as u32);
            }
        }
        let reach = |ways: &[Vec<u32>]| {
            let mut seen = vec![false; ways.len()];
            let mut next = vec![start as u32];
            while let Some(at) = next.pop() {
                if !std::mem::replace(&mut seen[at as usize], true) {
                    next.extend(&ways[at as usize]);
                }
            }
            seen
        };
        let (there, back) = (reach(&self.ways), reach(&back));
        (0..there.len()).filter(|&i| there[i] && back[i]).collect()
    }

    pub(crate) fn nearest(&self, point: DVec3) -> Option<usize> {
        let far = |i: &usize| self.places[*i].distance_squared(point);
        (0..self.places.len()).min_by(|a, b| far(a).total_cmp(&far(b)))
    }

    /// How much floor there is within `reach` around a place, in square units.
    pub(crate) fn room(&self, at: usize, reach: f64) -> f64 {
        let mut seen = vec![at as u32];
        let mut next = 0;
        while let Some(&from) = seen.get(next) {
            next += 1;
            for &to in &self.ways[from as usize] {
                let offset = self.places[to as usize] - self.places[at];
                if offset.length() <= reach && offset.z.abs() < 32.0 && !seen.contains(&to) {
                    seen.push(to);
                }
            }
        }
        seen.len() as f64 * self.spacing * self.spacing
    }
}

/// The floor under `point`, at most `reach` below.
pub(crate) fn floor_below(world: &PlaytestWorld, point: DVec3, reach: f64) -> Option<DVec3> {
    let hit = world.raycast(
        (point + DVec3::Z * 16.0).to_array(),
        [0.0, 0.0, -1.0],
        reach + 16.0,
        CollisionMask::Infantry,
    )?;
    (hit.normal[2] >= STEEPEST_NORMAL_Z).then(|| DVec3::from_array(hit.point))
}

/// Free height above `point`, at most `reach`.
pub(crate) fn headroom(world: &PlaytestWorld, point: DVec3, reach: f64) -> f64 {
    let from = (point + DVec3::Z).to_array();
    let hit = world.raycast(from, [0.0, 0.0, 1.0], reach, CollisionMask::Infantry);
    hit.map_or(reach, |hit| hit.t + 1.0)
}

/// `true` if a soldier fits at `point`.
pub(crate) fn is_free(world: &PlaytestWorld, point: DVec3) -> bool {
    let half = EMPIRES_PLAYER_HULL_HALF_XY - 0.5;
    let body = Aabb {
        min: point + DVec3::new(-half, -half, JUMP_HU * 0.5),
        max: point + DVec3::new(half, half, EMPIRES_PLAYER_HULL_HEIGHT - 0.5),
    };
    !world.aabb_hits_solid(body, CollisionMask::Infantry)
}

fn is_even(world: &PlaytestWorld, point: DVec3) -> bool {
    let half = EMPIRES_PLAYER_HULL_HALF_XY + 2.0;
    let body = Aabb {
        min: point + DVec3::new(-half, -half, 1.0),
        max: point + DVec3::new(half, half, EMPIRES_PLAYER_HULL_HEIGHT + 4.0),
    };
    !world.aabb_hits_solid(body, CollisionMask::Infantry)
}

fn is_deep(world: &PlaytestWorld, point: DVec3) -> bool {
    let water = world.sample_water_z(point.x, point.y, point.z + 48.0);
    water.is_some_and(|surface| surface > point.z + 48.0)
}

/// Climbs a ladder that starts next to `from` and returns the floor at its upper end.
fn climb(world: &PlaytestWorld, from: DVec3, ladder: &Aabb) -> Option<DVec3> {
    let foot = from.clamp(ladder.min, ladder.max);
    let is_near = foot.truncate().distance(from.truncate()) < LADDER_REACH_HU;
    if !is_near || foot.z > from.z + JUMP_HU || ladder.max.z < from.z + JUMP_HU {
        return None;
    }
    let middle = (ladder.min + ladder.max).truncate() * 0.5;
    let sides = [DVec2::X, DVec2::NEG_X, DVec2::Y, DVec2::NEG_Y];
    let landings = sides.iter().filter_map(|side| {
        let above = (middle + *side * 48.0).extend(ladder.max.z + 16.0);
        floor_below(world, above, 64.0).filter(|floor| is_free(world, *floor))
    });
    landings.max_by(|a, b| a.z.total_cmp(&b.z))
}

/// Walks in a straight line and returns where the feet end up.
fn walk(world: &PlaytestWorld, from: DVec3, goal: DVec2) -> Option<DVec3> {
    let way = goal - from.truncate();
    let steps = (way.length() / STRIDE_HU).ceil().max(1.0);
    let stride = (way / steps).extend(0.0);
    let reach = stride.length() + EMPIRES_PLAYER_HULL_HALF_XY;
    let mut at = from;
    if stride.length() < 1e-6 {
        return Some(at);
    }
    let ahead = stride.normalize();
    for _ in 0..steps as usize {
        let is_open = |height: f64| {
            let from = (at + DVec3::Z * height).to_array();
            let hit = world.raycast(from, ahead.to_array(), reach, CollisionMask::Infantry);
            hit.is_none_or(|hit| hit.normal[2] >= STEEPEST_NORMAL_Z)
        };
        if !is_open(JUMP_HU + 1.0) || !is_open(HEAD_HU) {
            return None;
        }
        let above = at + stride + DVec3::Z * (HEAD_HU - 16.0);
        at = floor_below(world, above, HEAD_HU + DROP_HU)?;
        if at.z > above.z - (HEAD_HU - 16.0) + JUMP_HU {
            return None;
        }
    }
    Some(at)
}
