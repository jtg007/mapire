//! Finds out whether a commander can fit the buildings every round needs next to the main base:
//! a vehicle factory, a radar and one more building.

use glam::DVec2;

use crate::empires_build_grid::{BuildBlockReason, eval_site_in_scene, footprint};
use crate::empires_build_scene::BuildScene;
use crate::empires_build_specs::{EmpBuildingKind, EmpFaction, emp_building_spec};
use crate::empires_rules::CheckContext;
use crate::model::Map;

/// How far from the first building a commander still thinks of as "the base".
pub const BASE_ROOM_REACH_HU: f64 = 3000.0;
/// The factory has to stand closer, otherwise it is in the next valley.
const FACTORY_REACH_HU: f64 = 2000.0;
/// Half the size of a command vehicle, with a little air. Its commander cannot drive while building.
const COMMAND_VEHICLE_HALF_HU: f64 = 170.0;
pub(crate) const STEP_HU: f64 = 160.0;
/// Room for soldiers and tanks between two buildings.
pub(crate) const LANE_HU: f64 = 96.0;
const EXIT_SAMPLES_HU: [f64; 4] = [200.0, 400.0, 600.0, 800.0];
const EXIT_MAX_STEP_HU: f64 = 110.0;
const MAX_SPARE_TRIES: usize = 4000;
/// A commander who has to search for the one good spot reports that there is none. Players could
/// not place their factory in a base with 11 places.
pub(crate) const MIN_FACTORY_PLACES: usize = 20;

/// What still fits into one team's base.
#[derive(Debug, Clone, PartialEq)]
pub struct BaseRoom {
    pub faction: EmpFaction,
    pub center: [f64; 2],
    pub factory: Option<[f64; 2]>,
    /// How many places on the search grid would take the factory. `None` if it stands already.
    pub factory_places: Option<usize>,
    pub radar: Option<[f64; 2]>,
    pub spare: Option<[f64; 2]>,
    /// Objects that take the last good place, if the ground alone would be good enough.
    pub in_the_way: Vec<String>,
}

impl BaseRoom {
    /// The factory fits, but only in a few spots that are hard to find.
    pub fn few_factory_places(&self) -> bool {
        self.factory_places.is_some_and(|n| n < MIN_FACTORY_PLACES)
    }
}

/// Looks for the best arrangement in the base of every team that has a command vehicle.
pub fn find_base_room(map: &Map, ctx: &CheckContext) -> Vec<BaseRoom> {
    let bases: Vec<_> = [EmpFaction::Nf, EmpFaction::Be]
        .into_iter()
        .filter_map(|faction| Base::of(map, faction))
        .collect();
    if bases.is_empty() {
        return Vec::new();
    }
    let scene = BuildScene::from_map(map, ctx);
    if scene.playable_bounds_xy().is_none() {
        return Vec::new();
    }
    bases
        .into_iter()
        .map(|base| room_around(&scene, &base))
        .collect()
}

/// What the map itself puts into one team's base.
pub(crate) struct Base {
    pub faction: EmpFaction,
    pub center: DVec2,
    pub vehicle: DVec2,
    pub factory: Option<DVec2>,
    pub radar: Option<DVec2>,
}

impl Base {
    /// Without a command vehicle nobody can place buildings, so such a team has no base to check.
    pub(crate) fn of(map: &Map, faction: EmpFaction) -> Option<Self> {
        let team = team_name(faction);
        let building = |kind| find_class(map, &format!("emp_building_{team}_{kind}"));
        let vehicle = find_class(map, &format!("emp_{team}_commander"))?;
        Some(Self {
            faction,
            center: building("barracks").unwrap_or(vehicle),
            vehicle,
            factory: building("vehiclefactory"),
            radar: building("radar"),
        })
    }

    pub(crate) fn vehicle_blocks(&self, at: DVec2, radius: f64) -> bool {
        (at - self.vehicle).abs().max_element() < radius + COMMAND_VEHICLE_HALF_HU
    }

    /// Places on a fixed grid around the first building, nearest first.
    pub(crate) fn spots(&self) -> Vec<DVec2> {
        let mut spots = Vec::new();
        let cells = (BASE_ROOM_REACH_HU / STEP_HU) as i32;
        for iy in -cells..=cells {
            for ix in -cells..=cells {
                let off = DVec2::new(f64::from(ix), f64::from(iy)) * STEP_HU;
                if off.length() <= BASE_ROOM_REACH_HU {
                    spots.push(off);
                }
            }
        }
        spots.sort_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
        spots.into_iter().map(|off| self.center + off).collect()
    }

    pub(crate) fn in_factory_reach(&self, at: DVec2) -> bool {
        at.distance(self.center) <= FACTORY_REACH_HU
    }
}

fn team_name(faction: EmpFaction) -> &'static str {
    match faction {
        EmpFaction::Nf => "nf",
        EmpFaction::Be => "imp",
    }
}

fn find_class(map: &Map, class: &str) -> Option<DVec2> {
    map.entities
        .iter()
        .filter(|e| e.classname.trim().eq_ignore_ascii_case(class))
        .find_map(|e| e.origin())
        .map(|origin| origin.truncate())
}

fn room_around(scene: &BuildScene, base: &Base) -> BaseRoom {
    let faction = base.faction;
    let radius = |kind| emp_building_spec(faction, kind).collision_radius_hu;
    let (rf, rr, rs) = (
        radius(EmpBuildingKind::VehicleFactory),
        radius(EmpBuildingKind::Radar),
        radius(EmpBuildingKind::Barracks),
    );
    let spots = base.spots();
    let mut factories: Vec<DVec2> = base.factory.into_iter().collect();
    let mut least_blocked: Option<Vec<String>> = None;
    if factories.is_empty() {
        for &at in spots
            .iter()
            .filter(|&&at| base.in_factory_reach(at) && !base.vehicle_blocks(at, rf))
        {
            let kind = EmpBuildingKind::VehicleFactory;
            let eval = eval_site_in_scene(scene, faction, kind, at.x, at.y);
            if eval.fits {
                if has_way_out(scene, faction, at, eval.ground_z) {
                    factories.push(at);
                }
            } else if eval.reason == BuildBlockReason::ObstacleBlocked && factories.is_empty() {
                let blockers = scene.movable_blockers(footprint(faction, kind, at, eval.ground_z));
                if let Some(blockers) = blockers
                    && least_blocked
                        .as_ref()
                        .is_none_or(|best| blockers.len() < best.len())
                {
                    least_blocked = Some(blockers);
                }
            }
        }
    }

    let mut room = BaseRoom {
        faction,
        center: base.center.to_array(),
        factory: factories.first().map(|p| p.to_array()),
        factory_places: base.factory.is_none().then_some(factories.len()),
        radar: None,
        spare: None,
        in_the_way: Vec::new(),
    };
    if factories.is_empty() {
        room.in_the_way = least_blocked.unwrap_or_default();
        return room;
    }
    let fitting = |kind| -> Vec<DVec2> {
        spots
            .iter()
            .copied()
            .filter(|&at| {
                !base.vehicle_blocks(at, radius(kind))
                    && eval_site_in_scene(scene, faction, kind, at.x, at.y).fits
            })
            .collect()
    };
    let radars = match base.radar {
        Some(at) => vec![at],
        None => fitting(EmpBuildingKind::Radar),
    };
    let spares = fitting(EmpBuildingKind::Barracks);
    let both_built = base.factory.is_some() && base.radar.is_some();
    let mut tries = 0;
    for &factory in &factories {
        for &radar in radars
            .iter()
            .filter(|&&r| both_built || apart(factory, rf, r, rr))
        {
            if room.radar.is_none() {
                room.factory = Some(factory.to_array());
                room.radar = Some(radar.to_array());
            }
            let spare = spares
                .iter()
                .find(|&&s| apart(factory, rf, s, rs) && apart(radar, rr, s, rs));
            if let Some(spare) = spare {
                room.factory = Some(factory.to_array());
                room.radar = Some(radar.to_array());
                room.spare = Some(spare.to_array());
                return room;
            }
            tries += 1;
            if tries >= MAX_SPARE_TRIES {
                return room;
            }
        }
    }
    room
}

/// The game tests upright boxes, so two buildings only need to be apart along one axis.
pub(crate) fn apart(a: DVec2, ra: f64, b: DVec2, rb: f64) -> bool {
    let gap = (a - b).abs() - DVec2::splat(ra + rb + LANE_HU);
    gap.x >= 0.0 || gap.y >= 0.0
}

/// A factory is useless if its tanks cannot leave: one of eight directions must stay drivable.
pub(crate) fn has_way_out(
    scene: &BuildScene,
    faction: EmpFaction,
    at: DVec2,
    ground_z: f64,
) -> bool {
    let radius = emp_building_spec(faction, EmpBuildingKind::VehicleFactory).collision_radius_hu;
    (0..8).any(|i| {
        let dir = DVec2::from_angle(f64::from(i) * std::f64::consts::FRAC_PI_4);
        let mut last_z = ground_z;
        EXIT_SAMPLES_HU.iter().all(|&extra| {
            let p = at + dir * (radius + extra);
            let Some((z, _, _)) = scene.sample_surface(p.x, p.y, None) else {
                return false;
            };
            let step = (z - last_z).abs();
            last_z = z;
            step <= EXIT_MAX_STEP_HU && !scene.building_at(p)
        })
    })
}
