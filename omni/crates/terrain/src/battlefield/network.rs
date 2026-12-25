//! Route network of a battlefield: corner bases, resource points, junctions and curved tank
//! routes between them. Every seed bends, moves and connects them differently, always fair.

use glam::DVec2;

use super::frame::{Frame, lerp, smooth};
use crate::archetypes::LandscapeArchetype;
use crate::landscape::{PrefabPocketSpec, RampCorridorSpec};
use crate::noise::SeededRng;
use crate::roads::sample_catmull_rom;

/// Heights of pads and routes stay on this grid.
const PAD_GRID_HU: f64 = 16.0;
/// Steepest planned route: 9.5°, far below what tanks climb.
const PLANNED_GRADE: f64 = 0.167;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpotKind {
    /// Corner base (Brenodi Empire south-west, Northern Faction north-east).
    Base,
    Resource,
    Junction,
}

/// One flat place of the network.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkSpot {
    pub kind: SpotKind,
    pub center: DVec2,
    pub radius_hu: f64,
    pub z: f64,
}

/// One curved route, already sampled into short straight pieces with a height each.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkRoute {
    pub points: Vec<(DVec2, f64)>,
    pub width_hu: f64,
    /// Main routes carry the armies, side routes are for flanking.
    pub main: bool,
}

/// Fair route network; spot 0 is the Brenodi Empire base, spot 1 the Northern Faction base.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteNetwork {
    pub spots: Vec<NetworkSpot>,
    pub routes: Vec<NetworkRoute>,
}

/// Size and height wishes for [`plan_route_network`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetworkRequest {
    pub archetype: LandscapeArchetype,
    pub world_min: DVec2,
    pub world_max: DVec2,
    pub base_z: f64,
    /// Terrain height; hills in the valley floor are chosen from it.
    pub amplitude_hu: f64,
    pub seed: u64,
    pub base_radius_hu: f64,
    pub resource_radius_hu: f64,
}

struct Draft {
    kind: SpotKind,
    /// `u` runs from base to base, `v` across it (positive to the north-west corner).
    uv: DVec2,
    lift: f64,
}

struct Plan {
    spots: Vec<Draft>,
    links: Vec<(usize, usize, bool)>,
}

impl Plan {
    fn spot(&mut self, kind: SpotKind, u: f64, v: f64) -> usize {
        self.spots.push(Draft {
            kind,
            uv: DVec2::new(u, v),
            lift: 0.0,
        });
        self.spots.len() - 1
    }

    fn main(&mut self, a: usize, b: usize) {
        self.links.push((a, b, true));
    }

    fn side(&mut self, a: usize, b: usize) {
        self.links.push((a, b, false));
    }
}

/// Lays out one half of the network; the other half follows from symmetry.
fn draft(archetype: LandscapeArchetype, rng: &mut SeededRng, citadel_z: f64) -> Plan {
    use SpotKind::{Base, Junction, Resource};
    let mut plan = Plan {
        spots: Vec::new(),
        links: Vec::new(),
    };
    let base = plan.spot(Base, -1.0, 0.0);
    let mut j = |spread: f64| rng.next_range(-spread, spread);

    if archetype == LandscapeArchetype::Coast {
        // The sea takes the south-east corner; both teams share corner, valley and beach.
        let corner = plan.spot(Resource, 0.0, 0.98 + j(0.03));
        let valley = plan.spot(Junction, 0.0, 0.46 + j(0.06));
        let middle = plan.spot(Resource, 0.0, -0.02 + j(0.06));
        let beach = plan.spot(Resource, 0.0, -0.46 + j(0.03));
        let gate = plan.spot(Junction, -0.50 + j(0.04), 0.16 + j(0.05));
        let hill = plan.spot(Resource, -0.50 + j(0.03), 0.50 + j(0.03));
        plan.main(base, hill);
        plan.main(hill, corner);
        plan.main(base, gate);
        plan.main(gate, middle);
        plan.side(gate, valley);
        plan.side(corner, valley);
        plan.side(valley, middle);
        plan.main(base, beach);
        plan.side(middle, beach);
        return plan;
    }

    let corner = plan.spot(Resource, j(0.03), 0.99 + j(0.02));
    let expansion = plan.spot(Resource, -0.50 + j(0.05), 0.50 + j(0.03));
    let corner_far = corner; // The partner corner is reached through symmetry.
    let variant = match archetype {
        LandscapeArchetype::MountainFortress => 2,
        LandscapeArchetype::Mesa => [1, 3, 0][(j(1.5) + 1.5) as usize % 3],
        _ => (j(2.0) + 2.0) as usize % 4,
    };
    match variant {
        // Ring along the edges, S-curve through the middle.
        0 => {
            let bend = plan.spot(Junction, -0.03 + j(0.07), 0.36 + j(0.07));
            let middle = plan.spot(Resource, 0.0, 0.0);
            plan.main(base, expansion);
            plan.main(expansion, corner);
            plan.main(base, bend);
            plan.main(bend, middle);
            plan.side(bend, corner);
            plan.links.push((base, usize::MAX - corner_far, true));
        }
        // Three lanes with cross links.
        1 => {
            let gate = plan.spot(Junction, -0.50 + j(0.05), -0.04 + j(0.08));
            let flank = plan.spot(Resource, j(0.06), 0.52 + j(0.05));
            let middle = plan.spot(Resource, 0.0, 0.0);
            plan.main(base, gate);
            plan.main(gate, middle);
            plan.main(base, expansion);
            plan.main(expansion, flank);
            plan.side(expansion, corner);
            plan.side(gate, usize::MAX - flank);
            plan.side(flank, middle);
            plan.side(flank, corner);
        }
        // Inner ring around a central massif or citadel.
        2 => {
            let west = plan.spot(Junction, -0.46 + j(0.03), j(0.05));
            let north = plan.spot(Resource, j(0.05), 0.46 + j(0.03));
            plan.main(base, west);
            plan.main(west, north);
            plan.main(west, usize::MAX - north);
            plan.main(base, expansion);
            plan.side(expansion, corner);
            plan.side(north, corner);
            if archetype == LandscapeArchetype::MountainFortress {
                let citadel = plan.spot(Resource, 0.0, 0.0);
                plan.spots[citadel].lift = citadel_z;
                plan.side(north, citadel);
            }
        }
        // Two parallel valleys joined in the middle.
        _ => {
            let upper = plan.spot(Junction, -0.44 + j(0.05), 0.34 + j(0.04));
            let lower = plan.spot(Junction, -0.48 + j(0.05), -0.32 + j(0.04));
            let cross = plan.spot(Resource, j(0.05), 0.40 + j(0.04));
            let middle = plan.spot(Resource, 0.0, 0.0);
            plan.main(base, upper);
            plan.main(upper, cross);
            plan.main(base, lower);
            plan.main(lower, usize::MAX - cross);
            plan.side(cross, middle);
            plan.side(upper, expansion);
            plan.side(expansion, corner);
            plan.side(cross, corner);
        }
    }
    plan
}

/// Plans a complete, fair route network. The same request always gives the same network.
pub fn plan_route_network(req: &NetworkRequest) -> RouteNetwork {
    let frame = Frame::new(req.archetype, req.world_min, req.world_max, req.seed);
    let mut rng = SeededRng::from_seed(req.seed, "omni-route-network");
    let reach = frame.reach();
    let base_radius = req.base_radius_hu.min(reach * 0.34);
    let resource_radius = req.resource_radius_hu.min(reach * 0.13);
    let junction_radius = (reach * 0.10).clamp(resource_radius, 1280.0);
    let main_width = (reach * 0.155).clamp(256.0, 2048.0);
    // Mountains stand between the corner bases and the map border.
    let rim = (reach * 0.10).clamp(128.0, 1150.0);
    let corner = 1.0 - (rim + base_radius * 0.98) / reach;

    let citadel = (req.amplitude_hu * 0.34 / PAD_GRID_HU).round() * PAD_GRID_HU;
    let plan = draft(req.archetype, &mut rng, citadel);
    let water = matches!(
        req.archetype,
        LandscapeArchetype::Coast | LandscapeArchetype::Islands
    );
    // Valley floors rise and fall gently; near water they keep a safe distance above it.
    let relief = match req.archetype {
        LandscapeArchetype::Highlands => 0.30,
        LandscapeArchetype::Canyon => 0.20,
        LandscapeArchetype::MountainFortress => 0.16,
        LandscapeArchetype::Mesa => 0.13,
        LandscapeArchetype::Coast => 0.11,
        LandscapeArchetype::Islands => 0.08,
    } * req.amplitude_hu;
    let floor = req.base_z + relief + if water { 128.0 } else { 0.0 };

    let mut spots = Vec::with_capacity(plan.spots.len() * 2);
    // `mirror[i]` is the spot that belongs to spot `i` on the other side.
    let mut index = Vec::new();
    for d in &plan.spots {
        // Corner resource points sit a little further out than the bases.
        let far = if d.uv.y.abs() > 0.9 { 1.05 } else { 1.0 };
        let norm = DVec2::new(d.uv.x - d.uv.y, d.uv.x + d.uv.y) * corner * far;
        let center = frame.to_world(norm);
        let radius = match d.kind {
            SpotKind::Base => base_radius,
            SpotKind::Resource => resource_radius,
            SpotKind::Junction => junction_radius,
        };
        let wave = frame.noise(center, reach * 0.62, 0x11, 2);
        let z = floor + relief * wave + d.lift;
        let spot = NetworkSpot {
            kind: d.kind,
            center,
            radius_hu: radius,
            z: (z / PAD_GRID_HU).round() * PAD_GRID_HU,
        };
        let other = NetworkSpot {
            center: frame.partner(center),
            ..spot.clone()
        };
        let own = spots.len();
        let shared = other.center.distance(center) < 1.0;
        spots.push(spot);
        if !shared {
            spots.push(other);
        }
        index.push((own, if shared { own } else { own + 1 }));
    }
    let resolve = |i: usize| -> (usize, usize) {
        if i < index.len() {
            index[i]
        } else {
            let (own, other) = index[usize::MAX - i];
            (other, own)
        }
    };

    let mut links: Vec<(usize, usize, bool)> = Vec::new();
    for &(a, b, main) in &plan.links {
        links.push((resolve(a).0, resolve(b).0, main));
    }
    limit_grades(&mut spots, &links, &index);

    let mut routes = Vec::with_capacity(links.len() * 2);
    for (&(a, b, main), &(pa, pb, _)) in links.iter().zip(&plan.links) {
        let shared = resolve(pa).1 == a && resolve(pb).1 == b;
        let bend = |rng: &mut SeededRng| {
            let side = if rng.next_f64_unit() < 0.5 { -1.0 } else { 1.0 };
            side * rng.next_range(0.05, 0.13)
        };
        let (b1, b2) = (bend(&mut rng), bend(&mut rng));
        let (b1, b2) = if shared { (0.0, 0.0) } else { (b1, b2 * 0.7) };
        let width_hu = if main {
            main_width
        } else {
            (main_width * 0.6).max(main_width.min(576.0))
        };
        let inside = frame.half - DVec2::splat(rim * 0.6 + width_hu * 0.5);
        let clamp = |p: DVec2| {
            let d = p - frame.center;
            frame.center + d.clamp(-inside, inside)
        };
        let points = trace(&spots[a], &spots[b], b1, b2, clamp);
        if !shared {
            routes.push(NetworkRoute {
                points: points.iter().map(|&(p, z)| (frame.partner(p), z)).collect(),
                width_hu,
                main,
            });
        }
        routes.push(NetworkRoute {
            points,
            width_hu,
            main,
        });
    }
    RouteNetwork { spots, routes }
}

/// Pulls the heights of connected spots together until no route is steeper than planned.
fn limit_grades(
    spots: &mut [NetworkSpot],
    links: &[(usize, usize, bool)],
    index: &[(usize, usize)],
) {
    let partner = |i: usize| {
        index
            .iter()
            .find_map(|&(own, other)| match i {
                _ if i == own => Some(other),
                _ if i == other => Some(own),
                _ => None,
            })
            .unwrap_or(i)
    };
    for _ in 0..24 {
        for &(a, b, _) in links {
            let (sa, sb) = (&spots[a], &spots[b]);
            let run = (sa.center.distance(sb.center) - (sa.radius_hu + sb.radius_hu) * 0.8)
                .max(sa.radius_hu * 0.5);
            let allowed = (run * PLANNED_GRADE / PAD_GRID_HU).floor() * PAD_GRID_HU;
            let dz = sb.z - sa.z;
            let excess = dz.abs() - allowed;
            if excess <= 0.0 {
                continue;
            }
            let step = (excess * 0.5 / PAD_GRID_HU).ceil() * PAD_GRID_HU * dz.signum();
            let (za, zb) = (spots[a].z + step, spots[b].z - step);
            for (i, z) in [(a, za), (b, zb)] {
                spots[i].z = z;
                spots[partner(i)].z = z;
            }
        }
    }
}

/// Curves a route between two spots; the pads themselves stay level.
fn trace(
    a: &NetworkSpot,
    b: &NetworkSpot,
    bend1: f64,
    bend2: f64,
    clamp: impl Fn(DVec2) -> DVec2,
) -> Vec<(DVec2, f64)> {
    let along = b.center - a.center;
    let across = DVec2::new(-along.y, along.x);
    let control = [
        a.center,
        clamp(a.center + along * 0.34 + across * bend1),
        clamp(a.center + along * 0.68 + across * bend2),
        b.center,
    ];
    let line = sample_catmull_rom(&control, 6);
    let mut travelled = Vec::with_capacity(line.len());
    let mut total = 0.0;
    for (i, p) in line.iter().enumerate() {
        if i > 0 {
            total += p.distance(line[i - 1]);
        }
        travelled.push(total);
    }
    let from = (a.radius_hu * 0.9).min(total * 0.4);
    let to = (total - b.radius_hu * 0.9).max(total * 0.6);
    line.into_iter()
        .zip(travelled)
        .map(|(p, s)| (p, lerp(a.z, b.z, ease(from, to, s))))
        .collect()
}

/// Mostly even climb with short rounded ends, so the middle is hardly steeper than the average.
fn ease(from: f64, to: f64, s: f64) -> f64 {
    let t = ((s - from) / (to - from).max(1.0)).clamp(0.0, 1.0);
    lerp(t, smooth(0.0, 1.0, t), 0.35)
}

impl RouteNetwork {
    /// Straight ramp pieces for [`crate::LandscapeConfig::corridors`].
    pub fn corridors(&self) -> Vec<RampCorridorSpec> {
        self.routes
            .iter()
            .flat_map(|r| {
                r.points.windows(2).map(|w| RampCorridorSpec {
                    start: w[0].0.to_array(),
                    end: w[1].0.to_array(),
                    width_hu: r.width_hu,
                    start_z: Some(w[0].1),
                    end_z: Some(w[1].1),
                    bank_blend_hu: r.width_hu * 0.5,
                })
            })
            .collect()
    }

    /// Level pads for [`crate::LandscapeConfig::pockets`].
    pub fn pockets(&self) -> Vec<PrefabPocketSpec> {
        let mut resources = 0;
        self.spots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind != SpotKind::Junction)
            .map(|(i, s)| PrefabPocketSpec {
                id: match i {
                    0 => "pocket_be_base".to_owned(),
                    1 => "pocket_nf_base".to_owned(),
                    _ => {
                        resources += 1;
                        format!("pocket_node_{resources}")
                    }
                },
                center: s.center.to_array(),
                radius_hu: s.radius_hu,
                blend_hu: (s.radius_hu * 0.6).min(420.0),
                target_z: Some(s.z),
                yaw_deg: match i {
                    0 => 45.0,
                    1 => -135.0,
                    _ => 0.0,
                },
            })
            .collect()
    }
}
