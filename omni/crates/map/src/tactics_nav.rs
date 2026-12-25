//! Coarse-grid Dijkstra rush-timing and BFS walkability analyzers for Empires 2.39 (`Paket 6.2`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_road_bench::slope_deg;
use crate::economy::find_team_base_origin;
use crate::empires_build_scene::BuildScene;
use crate::empires_rules::CheckContext;
use crate::model::Map;
use crate::tactics::enabled_resource_points;

const GRID_DIM: usize = 32;
const JEEP_SPEED: f64 = 640.0;
const JEEP_MAX_SLOPE: f64 = 28.0;
const JEEP_MAX_FORD: f64 = 52.0;

const TANK_SPEED: f64 = 340.0;
const TANK_MAX_SLOPE: f64 = 24.0;
const TANK_MAX_FORD: f64 = 60.0;

const INF_SPEED: f64 = 250.0;
const INF_SWIM_SPEED: f64 = 140.0;
const INF_MAX_SLOPE: f64 = 45.0;
const INF_SWIM_DEPTH: f64 = 48.0;

/// Unit mobility class used by [`analyze_rush_timing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RushUnitClass {
    Jeep,
    HeavyTank,
    Infantry,
}

impl RushUnitClass {
    const ALL: [Self; 3] = [Self::Jeep, Self::HeavyTank, Self::Infantry];

    const fn max_slope_deg(self) -> f64 {
        match self {
            Self::Jeep => JEEP_MAX_SLOPE,
            Self::HeavyTank => TANK_MAX_SLOPE,
            Self::Infantry => INF_MAX_SLOPE,
        }
    }

    const fn max_ford_hu(self) -> Option<f64> {
        match self {
            Self::Jeep => Some(JEEP_MAX_FORD),
            Self::HeavyTank => Some(TANK_MAX_FORD),
            Self::Infantry => None,
        }
    }

    const fn speed_hu_s(self, water_depth_hu: f64) -> f64 {
        match self {
            Self::Jeep => JEEP_SPEED,
            Self::HeavyTank => TANK_SPEED,
            Self::Infantry => {
                if water_depth_hu > INF_SWIM_DEPTH {
                    INF_SWIM_SPEED
                } else {
                    INF_SPEED
                }
            }
        }
    }
}

/// Travel time from BE and NF bases to one resource point, capture point, or enemy base.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RushTargetTiming {
    pub target_label: String,
    pub target_pos: [f64; 3],
    pub unit: RushUnitClass,
    pub be_seconds: Option<f64>,
    pub nf_seconds: Option<f64>,
}

/// Rush-timing report returned by [`analyze_rush_timing`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RushTimingAnalysis {
    pub timings: Vec<RushTargetTiming>,
}

/// Connected-component walkability report returned by [`analyze_walkability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WalkabilityAnalysis {
    pub vehicle_reachable_pct: f64,
    pub infantry_reachable_pct: f64,
    pub bases_connected_vehicles: bool,
    pub bases_connected_infantry: bool,
    pub isolated_pockets: usize,
}

#[derive(Clone, Copy)]
struct NavCell {
    xy: DVec2,
    z: Option<f64>,
    slope_deg: f64,
    water_depth_hu: f64,
}

struct NavGrid {
    lo: DVec2,
    step: DVec2,
    nx: usize,
    ny: usize,
    cells: Vec<NavCell>,
}

impl NavGrid {
    fn from_scene(scene: &BuildScene) -> Option<Self> {
        let (lo, hi) = scene.playable_bounds_xy()?;
        let span = hi - lo;
        if span.x <= 1.0 || span.y <= 1.0 {
            return None;
        }
        let (nx, ny) = (GRID_DIM, GRID_DIM);
        let step = DVec2::new(span.x / nx as f64, span.y / ny as f64);
        let mut cells = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let y = lo.y + (iy as f64 + 0.5) * step.y;
            for ix in 0..nx {
                let x = lo.x + (ix as f64 + 0.5) * step.x;
                let (z, slope, water_depth) = match scene.sample_surface(x, y, None) {
                    Some((gz, n, _)) => {
                        let wd = scene
                            .water_surface_at(x, y)
                            .map_or(0.0, |wz| (wz - gz).max(0.0));
                        (Some(gz), slope_deg(n), wd)
                    }
                    None => (None, 90.0, 0.0),
                };
                cells.push(NavCell {
                    xy: DVec2::new(x, y),
                    z,
                    slope_deg: slope,
                    water_depth_hu: water_depth,
                });
            }
        }
        Some(Self {
            lo,
            step,
            nx,
            ny,
            cells,
        })
    }

    fn nearest_cell(&self, xy: DVec2) -> usize {
        let ix = (((xy.x - self.lo.x) / self.step.x).floor() as isize)
            .clamp(0, (self.nx - 1) as isize) as usize;
        let iy = (((xy.y - self.lo.y) / self.step.y).floor() as isize)
            .clamp(0, (self.ny - 1) as isize) as usize;
        iy * self.nx + ix
    }

    fn cell_passable(&self, idx: usize, max_slope: f64, max_ford: Option<f64>) -> bool {
        let c = self.cells[idx];
        c.z.is_some()
            && c.slope_deg <= max_slope + 1e-6
            && max_ford.is_none_or(|f| c.water_depth_hu <= f + 1e-6)
    }

    fn neighbors(&self, idx: usize) -> impl Iterator<Item = usize> + '_ {
        let (ix, iy, nx, ny) = (
            (idx % self.nx) as isize,
            (idx / self.nx) as isize,
            self.nx as isize,
            self.ny as isize,
        );
        [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]
        .into_iter()
        .filter_map(move |(dx, dy)| {
            let (tx, ty) = (ix + dx, iy + dy);
            (tx >= 0 && tx < nx && ty >= 0 && ty < ny).then(|| ty as usize * self.nx + tx as usize)
        })
    }

    fn edge_ok(&self, a: usize, b: usize, max_slope: f64, max_ford: Option<f64>) -> bool {
        if !self.cell_passable(b, max_slope, max_ford) {
            return false;
        }
        let (Some(za), Some(zb)) = (self.cells[a].z, self.cells[b].z) else {
            return false;
        };
        let dxy = self.cells[a].xy.distance(self.cells[b].xy);
        dxy <= 1e-6 || DVec2::new(dxy, (zb - za).abs()).to_angle().to_degrees() <= max_slope + 1.0
    }
}

/// Computes deterministic coarse-grid Dijkstra rush times from BE and NF bases to every enabled
/// resource point, capture point, and base.
pub fn analyze_rush_timing(map: &Map, ctx: &CheckContext) -> RushTimingAnalysis {
    let scene = BuildScene::from_map(map, ctx);
    let Some(grid) = NavGrid::from_scene(&scene) else {
        return RushTimingAnalysis {
            timings: Vec::new(),
        };
    };
    let be_base = find_team_base_origin(map, true);
    let nf_base = find_team_base_origin(map, false);
    let targets = collect_rush_targets(map, be_base, nf_base);

    let mut timings = Vec::with_capacity(targets.len() * RushUnitClass::ALL.len());
    for unit in RushUnitClass::ALL {
        let be_dist = be_base.map(|p| dijkstra_times(&grid, grid.nearest_cell(p.truncate()), unit));
        let nf_dist = nf_base.map(|p| dijkstra_times(&grid, grid.nearest_cell(p.truncate()), unit));
        for (label, pos) in &targets {
            let cell = grid.nearest_cell(pos.truncate());
            let be_seconds = be_dist
                .as_ref()
                .and_then(|d| d[cell].is_finite().then_some(d[cell]));
            let nf_seconds = nf_dist
                .as_ref()
                .and_then(|d| d[cell].is_finite().then_some(d[cell]));
            timings.push(RushTargetTiming {
                target_label: label.clone(),
                target_pos: pos.to_array(),
                unit,
                be_seconds,
                nf_seconds,
            });
        }
    }
    RushTimingAnalysis { timings }
}

/// Evaluates BFS connected-component reachability from BE and NF bases for vehicles and infantry.
pub fn analyze_walkability(map: &Map, ctx: &CheckContext) -> WalkabilityAnalysis {
    let scene = BuildScene::from_map(map, ctx);
    let Some(grid) = NavGrid::from_scene(&scene) else {
        return WalkabilityAnalysis {
            vehicle_reachable_pct: 0.0,
            infantry_reachable_pct: 0.0,
            bases_connected_vehicles: false,
            bases_connected_infantry: false,
            isolated_pockets: 0,
        };
    };
    let be_cell = find_team_base_origin(map, true).map(|p| grid.nearest_cell(p.truncate()));
    let nf_cell = find_team_base_origin(map, false).map(|p| grid.nearest_cell(p.truncate()));
    let starts: Vec<usize> = [be_cell, nf_cell].into_iter().flatten().collect();

    let (veh_reach, veh_total) = bfs_reach(&grid, &starts, JEEP_MAX_SLOPE, Some(JEEP_MAX_FORD));
    let (inf_reach, inf_total) = bfs_reach(&grid, &starts, INF_MAX_SLOPE, None);

    let bases_connected_vehicles = match (be_cell, nf_cell) {
        (Some(b), Some(n)) => bfs_reach(&grid, &[b], JEEP_MAX_SLOPE, Some(JEEP_MAX_FORD)).0[n],
        _ => false,
    };
    let bases_connected_infantry = match (be_cell, nf_cell) {
        (Some(b), Some(n)) => bfs_reach(&grid, &[b], INF_MAX_SLOPE, None).0[n],
        _ => false,
    };

    let veh_pct = percentage(veh_reach.iter().filter(|&&v| v).count(), veh_total);
    let inf_pct = percentage(inf_reach.iter().filter(|&&v| v).count(), inf_total);
    let isolated_pockets = count_isolated_components(&grid, &inf_reach, INF_MAX_SLOPE, None);

    WalkabilityAnalysis {
        vehicle_reachable_pct: veh_pct,
        infantry_reachable_pct: inf_pct,
        bases_connected_vehicles,
        bases_connected_infantry,
        isolated_pockets,
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f64,
    idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.cost.total_cmp(&other.cost).is_eq()
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

fn dijkstra_times(grid: &NavGrid, start: usize, unit: RushUnitClass) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; grid.cells.len()];
    let (max_slope, max_ford) = (unit.max_slope_deg(), unit.max_ford_hu());
    if !grid.cell_passable(start, max_slope, max_ford) {
        return dist;
    }
    let mut heap = BinaryHeap::new();
    dist[start] = 0.0;
    heap.push(Reverse(HeapItem {
        cost: 0.0,
        idx: start,
    }));
    while let Some(Reverse(HeapItem { cost, idx })) = heap.pop() {
        if cost > dist[idx] + 1e-12 {
            continue;
        }
        let a = grid.cells[idx];
        let za = a.z.unwrap_or(0.0);
        for nb in grid.neighbors(idx) {
            if !grid.edge_ok(idx, nb, max_slope, max_ford) {
                continue;
            }
            let b = grid.cells[nb];
            let zb = b.z.unwrap_or(za);
            let d3 = (a.xy.distance_squared(b.xy) + (zb - za) * (zb - za)).sqrt();
            let depth = a.water_depth_hu.max(b.water_depth_hu);
            let next_cost = cost + d3 / unit.speed_hu_s(depth);
            if next_cost + 1e-12 < dist[nb] {
                dist[nb] = next_cost;
                heap.push(Reverse(HeapItem {
                    cost: next_cost,
                    idx: nb,
                }));
            }
        }
    }
    dist
}

fn bfs_reach(
    grid: &NavGrid,
    starts: &[usize],
    max_slope: f64,
    max_ford: Option<f64>,
) -> (Vec<bool>, usize) {
    let n = grid.cells.len();
    let total = (0..n)
        .filter(|&i| grid.cell_passable(i, max_slope, max_ford))
        .count();
    let mut seen = vec![false; n];
    for &s in starts {
        if grid.cell_passable(s, max_slope, max_ford) && !seen[s] {
            flood_mark(grid, s, max_slope, max_ford, &mut seen);
        }
    }
    (seen, total)
}

fn count_isolated_components(
    grid: &NavGrid,
    reachable: &[bool],
    max_slope: f64,
    max_ford: Option<f64>,
) -> usize {
    let mut visited = reachable.to_vec();
    let mut pockets = 0usize;
    for i in 0..grid.cells.len() {
        if !visited[i] && grid.cell_passable(i, max_slope, max_ford) {
            pockets += 1;
            flood_mark(grid, i, max_slope, max_ford, &mut visited);
        }
    }
    pockets
}

fn flood_mark(
    grid: &NavGrid,
    start: usize,
    max_slope: f64,
    max_ford: Option<f64>,
    seen: &mut [bool],
) {
    let mut q = VecDeque::from([start]);
    seen[start] = true;
    while let Some(idx) = q.pop_front() {
        for nb in grid.neighbors(idx) {
            if !seen[nb] && grid.edge_ok(idx, nb, max_slope, max_ford) {
                seen[nb] = true;
                q.push_back(nb);
            }
        }
    }
}

fn collect_rush_targets(
    map: &Map,
    be_base: Option<DVec3>,
    nf_base: Option<DVec3>,
) -> Vec<(String, DVec3)> {
    let mut out = Vec::new();
    if let Some(p) = be_base {
        out.push(("be_base".to_owned(), p));
    }
    if let Some(p) = nf_base {
        out.push(("nf_base".to_owned(), p));
    }
    for (i, p) in enabled_resource_points(map).into_iter().enumerate() {
        out.push((format!("res_{}", i + 1), p));
    }
    let mut cap_idx = 0usize;
    for ent in &map.entities {
        if !ent.classname.trim().eq_ignore_ascii_case("emp_cap_point") {
            continue;
        }
        let pos = ent.origin().or_else(|| {
            let (sum, cnt) = ent
                .blocks
                .iter()
                .filter_map(|b| b.bounds().ok().map(|bb| bb.center()))
                .fold((DVec3::ZERO, 0usize), |(s, c), p| (s + p, c + 1));
            (cnt > 0).then(|| sum / cnt as f64)
        });
        if let Some(p) = pos {
            cap_idx += 1;
            out.push((format!("cap_{cap_idx}"), p));
        }
    }
    out
}

fn percentage(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (part as f64 / total as f64) * 100.0
    }
}
