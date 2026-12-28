//! Sets up a large open map of another game for commanders: a base with room for buildings in two
//! far corners, tanks that get through, and the same number of resource points for both teams.

use glam::{DVec2, DVec3};

use crate::empires_base_room::find_base_room;
use crate::empires_build_grid::eval_site_in_scene;
use crate::empires_build_scene::BuildScene;
use crate::empires_build_specs::{EmpBuildingKind, EmpFaction};
use crate::empires_rules::CheckContext;
use crate::model::{Entity, IoConnection, Map, format_origin};
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::walk_area::{WalkArea, headroom};

/// Bases closer than this would shoot at each other from their own walls.
const LEAST_WAY_HU: f64 = 6000.0;
/// Free width on both sides of the middle of a tank.
const TANK_HALF_HU: f64 = 150.0;
const TANK_HEIGHT_HU: f64 = 190.0;
const BUILDING_HEIGHT_HU: f64 = 900.0;
const DIRECTIONS: usize = 8;
const MOST_TRIES: usize = 3;
const NODE_SPACING_HU: f64 = 1400.0;
const MOST_NODES_PER_TEAM: usize = 4;
const MOST_NODE_PLACES: usize = 600;

/// Both bases and everything that belongs to them.
pub(crate) struct Field {
    /// Places in the walked area for the Northern Faction and the Brenodi Empire.
    pub(crate) bases: [usize; 2],
    pub(crate) entities: Vec<Entity>,
    pub(crate) nodes_per_team: usize,
}

/// `None` if the map is too small, too narrow or too crowded for a commander.
pub(crate) fn find_field(
    map: &Map,
    world: &PlaytestWorld,
    area: &WalkArea,
    ctx: &CheckContext,
) -> Option<Field> {
    let (mut low, mut high) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for p in &area.places {
        low = low.min(p.truncate());
        high = high.max(p.truncate());
    }
    if (high - low).length() < LEAST_WAY_HU {
        return None;
    }
    let wide: Vec<bool> = area.places.iter().map(|p| tank_fits(world, *p)).collect();
    let scene = BuildScene::from_map(map, ctx);
    let can_build = |i: usize, kind| {
        let p = area.places[i];
        let site = eval_site_in_scene(&scene, EmpFaction::Nf, kind, p.x, p.y);
        site.fits && (site.ground_z - p.z).abs() < 48.0
    };
    // A base is where the largest building fits and nothing hangs above it.
    let every = area.places.len().div_ceil(4000).max(1);
    let yards = (0..area.places.len()).step_by(every).filter(|&i| {
        wide[i]
            && headroom(world, area.places[i], BUILDING_HEIGHT_HU) >= BUILDING_HEIGHT_HU
            && can_build(i, EmpBuildingKind::VehicleFactory)
    });
    let mut yards: Vec<usize> = yards.collect();
    for _ in 0..MOST_TRIES {
        let bases = farthest_apart(area, &yards)?;
        let ways = bases.map(|base| area.distances_where(base, |i| wide[i]));
        if ways[0][bases[1]].is_finite() && ways[1][bases[0]].is_finite() {
            let entities = bases_of(area, bases, &ways, &can_build);
            if let Some(mut entities) = entities {
                let mut trial = map.clone();
                trial.entities.extend(entities.iter().cloned());
                let rooms = find_base_room(&trial, ctx);
                let is_enough = |r: &crate::empires_base_room::BaseRoom| {
                    r.factory.is_some() && r.radar.is_some() && !r.few_factory_places()
                };
                if rooms.len() == 2 && rooms.iter().all(is_enough) {
                    let nodes = nodes(area, &ways, &entities, &can_build);
                    let nodes_per_team = nodes.len() / 2 + 1;
                    for (i, place) in nodes.iter().enumerate() {
                        let team = ["nf", "be"][i % 2];
                        let name = format!("tg_{team}_resource_{:02}", i / 2 + 2);
                        entities.extend(resource_point(&name, *place, true));
                    }
                    return Some(Field {
                        bases,
                        entities,
                        nodes_per_team,
                    });
                }
            }
        }
        // The same corner once more would end the same way.
        yards.retain(|&i| {
            let far = |b: usize| area.places[b].distance(area.places[i]) > 1200.0;
            far(bases[0]) && far(bases[1])
        });
    }
    None
}

fn tank_fits(world: &PlaytestWorld, place: DVec3) -> bool {
    let free = |i: usize| {
        let angle = i as f64 * std::f64::consts::TAU / DIRECTIONS as f64;
        let way = DVec2::from_angle(angle);
        let from = (place + DVec3::Z * 72.0).to_array();
        let hit = world.raycast(
            from,
            [way.x, way.y, 0.0],
            TANK_HALF_HU,
            CollisionMask::Infantry,
        );
        hit.is_none()
    };
    headroom(world, place, TANK_HEIGHT_HU) >= TANK_HEIGHT_HU && (0..DIRECTIONS).all(free)
}

/// The two places with the longest straight line between them.
fn farthest_apart(area: &WalkArea, yards: &[usize]) -> Option<[usize; 2]> {
    let first = *yards.first()?;
    let farthest = |from: usize| {
        let far = |i: &usize| area.places[*i].distance_squared(area.places[from]);
        yards
            .iter()
            .copied()
            .max_by(|a, b| far(a).total_cmp(&far(b)))
    };
    let a = farthest(first)?;
    let b = farthest(a)?;
    let far = area.places[a].distance(area.places[b]);
    (far >= LEAST_WAY_HU * 0.8).then_some([a, b])
}

/// Barracks, command vehicle and first refinery of both teams.
fn bases_of(
    area: &WalkArea,
    bases: [usize; 2],
    ways: &[Vec<f64>; 2],
    can_build: &impl Fn(usize, EmpBuildingKind) -> bool,
) -> Option<Vec<Entity>> {
    let mut out = Vec::new();
    for (side, (tag, class, folder)) in [("nf", "nf", "NF"), ("be", "imp", "Imperial")]
        .into_iter()
        .enumerate()
    {
        let (own, enemy) = (&ways[side], &ways[1 - side]);
        let yard = area.places[bases[side]];
        let near = |least: f64, most: f64| -> Vec<usize> {
            let fitting = (0..area.places.len()).filter(|&i| {
                let far = area.places[i].truncate().distance(yard.truncate());
                (least..most).contains(&far) && own[i] < most * 1.6 && area.even[i]
            });
            fitting.collect()
        };
        // The vehicle stands on the side of the enemy, the refinery behind.
        let mut places = near(620.0, 1100.0);
        places.sort_by(|&a, &b| enemy[a].total_cmp(&enemy[b]));
        let vehicle = places
            .into_iter()
            .find(|&i| can_build(i, EmpBuildingKind::Barracks))?;
        let vehicle = area.places[vehicle];
        let mut places = near(800.0, 2000.0);
        places.retain(|&i| area.places[i].distance(vehicle) > 800.0);
        places.sort_by(|&a, &b| enemy[b].total_cmp(&enemy[a]));
        let refinery = places
            .into_iter()
            .find(|&i| can_build(i, EmpBuildingKind::Barracks))?;
        let refinery = area.places[refinery];
        let goal = area.places[bases[1 - side]];
        let yaw = (goal - yard).truncate().to_angle().to_degrees().round();
        // Command vehicles look along +Y without a turn.
        let commander = format!("tg_{tag}_commander");
        let lift = if side == 0 { 90.0 } else { 16.0 };
        out.push(
            named(&commander, &format!("emp_{class}_commander"))
                .with_property("origin", format_origin(vehicle + DVec3::Z * lift))
                .with_property("angles", format!("0 {} 0", (yaw - 90.0).rem_euclid(360.0))),
        );
        let node = format!("tg_{tag}_resource_01");
        for (kind, dir, place) in [
            ("barracks", "Barracks", yard),
            ("refinery", "Refinery", refinery),
        ] {
            let name = format!("tg_{tag}_{kind}");
            let mut building = named(&name, &format!("emp_building_{class}_{kind}"))
                .with_property("origin", format_origin(place))
                .with_property("angles", format!("0 {} 0", yaw.rem_euclid(360.0)))
                .with_property(
                    "model",
                    format!("models/{folder}/Buildings/{dir}/{class}_{kind}.mdl"),
                )
                .with_property("startBuilt", "1");
            if kind == "refinery" {
                building = building.with_property("target", &node);
            }
            out.push(building);
        }
        out.extend(resource_point(&node, refinery, false));
    }
    Some(out)
}

/// Places for refineries, one for each team in turn, both as far from their base.
fn nodes(
    area: &WalkArea,
    ways: &[Vec<f64>; 2],
    bases: &[Entity],
    can_build: &impl Fn(usize, EmpBuildingKind) -> bool,
) -> Vec<DVec3> {
    let total = |i: usize| ways[0][i] + ways[1][i];
    let fitting: Vec<usize> = (0..area.places.len())
        .filter(|&i| area.even[i] && total(i).is_finite())
        .collect();
    let every = fitting.len().div_ceil(MOST_NODE_PLACES).max(1);
    let fitting: Vec<usize> = fitting
        .into_iter()
        .step_by(every)
        .filter(|&i| can_build(i, EmpBuildingKind::Barracks))
        .collect();
    let mut taken: Vec<DVec3> = bases.iter().filter_map(Entity::origin).collect();
    let mut out = Vec::new();
    // The middle stays free, or whoever is there first wins.
    for share in [0.2, 0.32, 0.42, 0.26, 0.38] {
        if out.len() / 2 + 1 >= MOST_NODES_PER_TEAM {
            break;
        }
        let mut pair = Vec::new();
        for side in 0..2 {
            let mut known = taken.clone();
            known.extend(&pair);
            let gap = |i: usize| {
                let ways = known.iter().map(|p| p.distance(area.places[i]));
                ways.fold(f64::INFINITY, f64::min)
            };
            let near = |i: &usize| (ways[side][*i] / total(*i) - share).abs() < 0.06;
            let best = fitting
                .iter()
                .copied()
                .filter(near)
                .map(|i| (gap(i), i))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((gap, i)) = best
                && gap >= NODE_SPACING_HU
            {
                pair.push(area.places[i]);
            }
        }
        if pair.len() == 2 {
            taken.extend(&pair);
            out.extend(pair);
        }
    }
    out
}

fn named(name: &str, class: &str) -> Entity {
    Entity::point(name, class)
        .with_name(name)
        .with_property("targetname", name)
}

/// A resource point and the rock that shows it; the rock hides while a refinery stands there.
fn resource_point(name: &str, place: DVec3, open: bool) -> [Entity; 2] {
    let rock = format!("{name}_prop");
    let origin = format_origin(place + DVec3::Z * 10.0);
    let mut point = named(name, "emp_resource_point")
        .with_property("origin", &origin)
        .with_property("angles", "0 0 0")
        .with_property("Enabled", "1")
        .with_property("ResourcesSecond", "1");
    for (output, input) in [("OnDisable", "InputDisable"), ("OnEnable", "InputEnable")] {
        point.connections.push(IoConnection {
            output: output.to_owned(),
            target: rock.clone(),
            input: input.to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        });
    }
    let rock = named(&rock, "emp_resource_point_prop")
        .with_property("origin", &origin)
        .with_property("angles", "0 0 0")
        .with_property("Enabled", if open { "1" } else { "0" })
        .with_property("fademindist", "-1")
        .with_property("disableshadows", "1")
        .with_property("skin", "0")
        .with_property("model", "models/props_wasteland/rockgranite02b.mdl");
    [point, rock]
}
