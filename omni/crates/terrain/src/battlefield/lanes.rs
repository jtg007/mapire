//! Shapes of the route network. Each shape has one form that is recognised at a glance on the
//! minimap: a river-like S, a spiral, a Z, a zigzag, an hourglass, a horseshoe at the sea.
//!
//! No shape runs straight from base to base, and none closes a ring along the map border: both
//! made every generated map look the same. Corner resource points hang on a spur instead.

use glam::DVec2;

use super::network::SpotKind;
use crate::archetypes::LandscapeArchetype;
use crate::noise::SeededRng;

pub(super) struct Draft {
    pub kind: SpotKind,
    /// `u` runs from base to base, `v` across it (positive to the north-west corner).
    pub uv: DVec2,
    pub lift: f64,
}

pub(super) struct Plan {
    pub spots: Vec<Draft>,
    /// Two spots and whether it is a main route; [`other`] names the spot of the other half.
    pub links: Vec<(usize, usize, bool)>,
}

/// The matching spot on the other team's side.
pub(super) const fn other(spot: usize) -> usize {
    usize::MAX - spot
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

    /// Wide route through all `stops`.
    fn main(&mut self, stops: &[usize]) {
        self.links
            .extend(stops.windows(2).map(|w| (w[0], w[1], true)));
    }

    /// Narrow route through all `stops`.
    fn side(&mut self, stops: &[usize]) {
        self.links
            .extend(stops.windows(2).map(|w| (w[0], w[1], false)));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// One big S through the middle, with a terrace on each side.
    River,
    /// Two arms wind around each other into the middle.
    Spiral,
    /// Along one side, across the whole map, back along the other side.
    Zed,
    /// Hairpins from side to side.
    Zigzag,
    /// Two wide bowls and one narrow passage between them.
    Hourglass,
    /// Three bent valleys with cross links.
    Valleys,
    /// Ring around a central massif.
    Massif,
    /// Roads climb the central massif from two sides only.
    Rampart,
}

fn shapes(archetype: LandscapeArchetype) -> &'static [Shape] {
    use Shape::{Hourglass, Massif, Rampart, River, Spiral, Valleys, Zed, Zigzag};
    match archetype {
        LandscapeArchetype::MountainFortress => &[Massif, Rampart],
        LandscapeArchetype::Canyon => &[River, Zigzag, Spiral, Hourglass, Zed],
        LandscapeArchetype::Mesa => &[Zed, Valleys, Hourglass, Massif, Zigzag],
        LandscapeArchetype::Islands => &[Spiral, Hourglass, Valleys, River, Zed],
        LandscapeArchetype::Highlands | LandscapeArchetype::Coast => {
            &[Spiral, River, Zigzag, Zed, Hourglass, Valleys]
        }
    }
}

fn pick(rng: &mut SeededRng, count: usize) -> usize {
    ((rng.next_f64_unit() * count as f64) as usize).min(count - 1)
}

/// Lays out one half of the network; the other half follows from symmetry.
pub(super) fn draft(archetype: LandscapeArchetype, rng: &mut SeededRng, citadel_z: f64) -> Plan {
    let plan = Plan {
        spots: Vec::new(),
        links: Vec::new(),
    };
    if archetype == LandscapeArchetype::Coast {
        return coast(plan, rng);
    }
    let options = shapes(archetype);
    let shape = options[pick(rng, options.len())];
    let mut plan = inland(plan, shape, rng);
    if archetype == LandscapeArchetype::MountainFortress {
        let citadel = plan.spots.len() - 1;
        plan.spots[citadel].lift = citadel_z;
    }
    // Every shape also exists the other way round.
    if rng.next_f64_unit() < 0.5 {
        for spot in &mut plan.spots {
            spot.uv.y = -spot.uv.y;
        }
    }
    plan
}

/// The middle is always the last spot of the plan.
fn inland(mut plan: Plan, shape: Shape, rng: &mut SeededRng) -> Plan {
    use SpotKind::{Base, Junction, Resource};
    let mut j = |spread: f64| rng.next_range(-spread, spread);
    let base = plan.spot(Base, -1.0, 0.0);
    match shape {
        Shape::River => {
            let bank = plan.spot(Junction, -0.58 + j(0.04), -0.34 + j(0.04));
            let bend = plan.spot(Resource, -0.12 + j(0.05), -0.58 + j(0.04));
            let terrace = plan.spot(Resource, -0.52 + j(0.04), 0.42 + j(0.04));
            let corner = plan.spot(Resource, j(0.03), -0.98 + j(0.02));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, bank, bend, middle]);
            plan.side(&[base, terrace, other(bend)]);
            plan.side(&[bend, corner]);
        }
        Shape::Spiral => {
            let start = plan.spot(Junction, -0.60 + j(0.04), 0.38 + j(0.03));
            let top = plan.spot(Resource, -0.04 + j(0.05), 0.60 + j(0.04));
            let turn = plan.spot(Junction, 0.33 + j(0.03), 0.24 + j(0.03));
            let yard = plan.spot(Resource, -0.46 + j(0.03), -0.47 + j(0.03));
            let corner = plan.spot(Resource, -0.05 + j(0.03), 0.97 + j(0.02));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, start, top, turn, middle]);
            plan.side(&[base, other(turn)]);
            plan.side(&[base, yard, other(top)]);
            plan.side(&[top, corner]);
        }
        Shape::Zed => {
            let shoulder = plan.spot(Resource, -0.38 + j(0.05), -0.48 + j(0.04));
            let elbow = plan.spot(Junction, 0.30 + j(0.04), -0.62 + j(0.03));
            let flank = plan.spot(Resource, -0.64 + j(0.03), 0.34 + j(0.03));
            let corner = plan.spot(Resource, 0.02 + j(0.03), 0.98 + j(0.02));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, shoulder, elbow, middle]);
            plan.side(&[base, flank, other(elbow)]);
            plan.side(&[other(elbow), corner]);
        }
        Shape::Zigzag => {
            let first = plan.spot(Junction, -0.64 + j(0.03), 0.34 + j(0.04));
            let second = plan.spot(Resource, -0.32 + j(0.04), -0.30 + j(0.04));
            let outer = plan.spot(Resource, -0.12 + j(0.05), 0.72 + j(0.04));
            let yard = plan.spot(Resource, -0.52 + j(0.03), -0.48 + j(0.03));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, first, second, middle]);
            plan.side(&[first, outer, other(second)]);
            plan.side(&[base, yard, other(outer)]);
        }
        Shape::Hourglass => {
            let upper = plan.spot(Resource, -0.56 + j(0.04), 0.42 + j(0.04));
            let lower = plan.spot(Resource, -0.48 + j(0.04), -0.46 + j(0.04));
            let neck = plan.spot(Junction, -0.24 + j(0.03), 0.04 + j(0.05));
            let gorge = plan.spot(Resource, 0.06 + j(0.05), -0.84 + j(0.04));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, upper, neck, middle]);
            plan.main(&[base, lower, neck]);
            plan.side(&[lower, gorge, other(upper)]);
        }
        Shape::Valleys => {
            let gate = plan.spot(Junction, -0.52 + j(0.04), -0.24 + j(0.04));
            let hill = plan.spot(Resource, -0.50 + j(0.05), 0.46 + j(0.03));
            let flank = plan.spot(Resource, 0.10 + j(0.05), 0.50 + j(0.05));
            let corner = plan.spot(Resource, -0.10 + j(0.03), 0.96 + j(0.02));
            let middle = plan.spot(Junction, 0.0, 0.0);
            plan.main(&[base, gate, middle]);
            plan.main(&[base, hill, flank]);
            plan.side(&[flank, other(gate)]);
            plan.side(&[flank, middle]);
            plan.side(&[hill, corner]);
        }
        Shape::Massif => {
            let west = plan.spot(Junction, -0.48 + j(0.03), -0.10 + j(0.08));
            let north = plan.spot(Resource, j(0.06), 0.47 + j(0.03));
            let hill = plan.spot(Resource, -0.50 + j(0.05), 0.50 + j(0.03));
            let corner = plan.spot(Resource, j(0.03), 0.98 + j(0.02));
            let citadel = plan.spot(Resource, 0.0, 0.0);
            plan.main(&[base, west, north]);
            plan.main(&[west, other(north)]);
            plan.side(&[base, hill]);
            plan.side(&[north, corner]);
            plan.side(&[north, citadel]);
        }
        Shape::Rampart => {
            let west = plan.spot(Junction, -0.54 + j(0.03), -0.28 + j(0.04));
            let north = plan.spot(Resource, -0.08 + j(0.04), 0.50 + j(0.03));
            let hill = plan.spot(Resource, -0.54 + j(0.04), 0.46 + j(0.03));
            let corner = plan.spot(Resource, 0.04 + j(0.03), 0.97 + j(0.02));
            let citadel = plan.spot(Resource, 0.0, 0.0);
            plan.main(&[base, west, other(north)]);
            plan.main(&[base, hill, north]);
            plan.side(&[north, corner]);
            plan.side(&[north, citadel]);
        }
    }
    plan
}

/// The sea takes the south-east corner; both teams share corner, valley and beach.
fn coast(mut plan: Plan, rng: &mut SeededRng) -> Plan {
    use SpotKind::{Base, Junction, Resource};
    let shape = pick(rng, 3);
    let mut j = |spread: f64| rng.next_range(-spread, spread);
    let base = plan.spot(Base, -1.0, 0.0);
    match shape {
        // Horseshoe: the armies swing around a headland, the beach is the short cut.
        0 => {
            let foot = plan.spot(Resource, -0.60 + j(0.03), 0.36 + j(0.03));
            let shoulder = plan.spot(Junction, -0.30 + j(0.03), 0.66 + j(0.02));
            let top = plan.spot(Resource, 0.0, 0.88 + j(0.03));
            let bay = plan.spot(Resource, 0.0, 0.26 + j(0.05));
            let beach = plan.spot(Resource, 0.0, -0.44 + j(0.03));
            plan.main(&[base, foot, shoulder, top]);
            plan.side(&[shoulder, bay]);
            plan.side(&[base, beach]);
        }
        // Two valleys that meet at the beach and in the mountains.
        1 => {
            let gate = plan.spot(Junction, -0.46 + j(0.03), -0.14 + j(0.03));
            let hill = plan.spot(Resource, -0.56 + j(0.03), 0.46 + j(0.03));
            let pass = plan.spot(Junction, 0.0, 0.42 + j(0.05));
            let corner = plan.spot(Resource, 0.0, 0.95 + j(0.03));
            let beach = plan.spot(Resource, 0.0, -0.42 + j(0.03));
            plan.main(&[base, gate, beach]);
            plan.main(&[base, hill, pass]);
            plan.side(&[pass, corner]);
            plan.side(&[gate, pass]);
        }
        // Fan: three ways from the mountains to the sea.
        _ => {
            let corner = plan.spot(Resource, 0.0, 0.98 + j(0.03));
            let valley = plan.spot(Junction, 0.0, 0.46 + j(0.06));
            let middle = plan.spot(Resource, 0.0, -0.02 + j(0.06));
            let beach = plan.spot(Resource, 0.0, -0.46 + j(0.03));
            let gate = plan.spot(Junction, -0.50 + j(0.04), 0.16 + j(0.05));
            let hill = plan.spot(Resource, -0.50 + j(0.03), 0.50 + j(0.03));
            plan.main(&[base, hill, corner]);
            plan.main(&[base, gate, middle]);
            plan.side(&[gate, valley, corner]);
            plan.side(&[valley, middle, beach]);
            plan.main(&[base, beach]);
        }
    }
    plan
}
