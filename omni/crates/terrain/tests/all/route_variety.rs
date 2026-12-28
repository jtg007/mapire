//! New maps must not all share one ground plan: many shapes, no straight line, no outer ring.

use std::collections::BTreeSet;

use glam::DVec2;
use omni_terrain::{
    LandscapeArchetype, NetworkRequest, RouteNetwork, SpotKind, plan_route_network,
};

const HALF: f64 = 8192.0;
const SEEDS: u64 = 40;

fn network(archetype: LandscapeArchetype, seed: u64) -> RouteNetwork {
    plan_route_network(&NetworkRequest {
        archetype,
        world_min: DVec2::splat(-HALF),
        world_max: DVec2::splat(HALF),
        base_z: 0.0,
        amplitude_hu: 1200.0,
        seed,
        base_radius_hu: 2000.0,
        resource_radius_hu: 480.0,
    })
}

fn distance_to_routes(net: &RouteNetwork, p: DVec2) -> f64 {
    net.routes
        .iter()
        .flat_map(|r| r.points.windows(2))
        .map(|w| {
            let (a, d) = (w[0].0, w[1].0 - w[0].0);
            let t = ((p - a).dot(d) / d.length_squared().max(1.0)).clamp(0.0, 1.0);
            p.distance(a + d * t)
        })
        .fold(f64::MAX, f64::min)
}

/// Cells of a coarse map picture that a route runs through.
fn footprint(net: &RouteNetwork) -> BTreeSet<(i32, i32)> {
    let cells = 14;
    let size = HALF * 2.0 / f64::from(cells);
    (0..cells)
        .flat_map(|x| (0..cells).map(move |y| (x, y)))
        .filter(|&(x, y)| {
            let p = DVec2::new(f64::from(x) + 0.5, f64::from(y) + 0.5) * size - DVec2::splat(HALF);
            distance_to_routes(net, p) < size * 0.6
        })
        .collect()
}

#[test]
fn seeds_give_clearly_different_ground_plans() {
    for archetype in LandscapeArchetype::ALL {
        let wanted = match archetype {
            LandscapeArchetype::MountainFortress => 2,
            LandscapeArchetype::Coast => 3,
            _ => 5,
        };
        let mut kinds: Vec<BTreeSet<(i32, i32)>> = Vec::new();
        for seed in 0..SEEDS {
            let cells = footprint(&network(archetype, seed));
            let alike = |other: &BTreeSet<(i32, i32)>| {
                let both = cells.intersection(other).count() as f64;
                both / cells.union(other).count() as f64 > 0.62
            };
            if !kinds.iter().any(alike) {
                kinds.push(cells);
            }
        }
        assert!(
            kinds.len() >= wanted,
            "{archetype:?}: only {} different ground plans in {SEEDS} seeds",
            kinds.len()
        );
    }
}

#[test]
fn no_straight_road_between_the_bases_and_no_ring_along_the_border() {
    for archetype in LandscapeArchetype::ALL {
        for seed in 0..SEEDS {
            let net = network(archetype, seed);
            let (a, b) = (&net.spots[0], &net.spots[1]);
            let line = b.center - a.center;
            let free = a.radius_hu / line.length();
            let on_road = (0..=60)
                .map(|i| free + (1.0 - 2.0 * free) * f64::from(i) / 60.0)
                .filter(|&t| distance_to_routes(&net, a.center + line * t) < 260.0)
                .count();
            assert!(
                on_road < 40,
                "{archetype:?} seed {seed}: {on_road} of 61 spots on the straight line are road"
            );

            if archetype == LandscapeArchetype::Coast {
                continue; // Its land side may close behind the mountains; the sea keeps it open.
            }
            // A corner resource point hangs on one road, so nobody can circle the map.
            for spot in net.spots.iter().filter(|s| s.kind == SpotKind::Resource) {
                let across = line.perp_dot(spot.center).abs() / line.length();
                if across < HALF * 0.95 {
                    continue;
                }
                let ends = net.routes.iter().filter(|r| {
                    [r.points.first(), r.points.last()]
                        .into_iter()
                        .flatten()
                        .any(|(p, _)| p.distance(spot.center) < 1.0)
                });
                assert_eq!(
                    ends.count(),
                    1,
                    "{archetype:?} seed {seed}: ring at the corner"
                );
            }
        }
    }
}
