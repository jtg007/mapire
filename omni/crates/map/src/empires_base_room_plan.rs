//! Makes room in a base that is too tight: levels ground for the buildings that do not fit and moves
//! loose objects out of the way.

use std::f64::consts::SQRT_2;

use glam::{DVec2, DVec3};

use crate::disp_sculpt::{SculptBrushKind, SculptStrokeSpec};
use crate::empires_base_room::{Base, LANE_HU, apart, find_base_room, has_way_out};
use crate::empires_build_grid::footprint;
use crate::empires_build_scene::BuildScene;
use crate::empires_build_specs::{EmpBuildingKind, EmpFaction, emp_building_spec};
use crate::empires_rules::CheckContext;
use crate::geometry::Aabb;
use crate::model::Map;

/// Level ground beyond the box itself, so the commander does not have to hit the exact spot.
const PAD_MARGIN_HU: f64 = 64.0;
/// The factory gets much more, which is what turns one place into the many that a commander finds.
const FACTORY_MARGIN_HU: f64 = 330.0;
const SLOPE_FALLOFF: f64 = 0.3;
const GRID: i32 = 4;
/// Deeper cuts would take a mountain apart.
const MAX_CUT_HU: f64 = 400.0;
const PROP_COST: f64 = 250.0;
const DISTANCE_COST: f64 = 0.06;
/// How much the ground below a standing building may differ from the new level next to it.
const NEIGHBOR_LEVEL_HU: f64 = 12.0;

/// Edits that give every base room for a vehicle factory, a radar and one more building.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BaseRoomPlan {
    /// New origins of objects, to be set before the ground changes.
    pub moves: Vec<(String, DVec3)>,
    pub strokes: Vec<SculptStrokeSpec>,
}

impl BaseRoomPlan {
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty() && self.strokes.is_empty()
    }
}

/// Plans the edits for all bases that are too tight. A base without a good place adds nothing.
pub fn plan_base_room(map: &Map, ctx: &CheckContext) -> BaseRoomPlan {
    let tight: Vec<EmpFaction> = find_base_room(map, ctx)
        .into_iter()
        .filter(|room| room.spare.is_none() || room.few_factory_places())
        .map(|room| room.faction)
        .collect();
    let mut plan = BaseRoomPlan::default();
    if tight.is_empty() {
        return plan;
    }
    let scene = BuildScene::from_map(map, ctx);
    for faction in tight {
        if let Some(base) = Base::of(map, faction) {
            plan_one(map, &scene, &base, &mut plan);
        }
    }
    plan
}

struct Site {
    at: DVec2,
    radius: f64,
    /// Radius of the circle that has to be level.
    level_radius: f64,
    uneven: bool,
}

fn plan_one(map: &Map, scene: &BuildScene, base: &Base, plan: &mut BaseRoomPlan) {
    let Some((level, _, _)) = scene.sample_surface(base.center.x, base.center.y, None) else {
        return;
    };
    let radius = |kind| emp_building_spec(base.faction, kind).collision_radius_hu;
    let mut placed: Vec<(DVec2, f64)> = Vec::new();
    let mut sites = Vec::new();
    for (kind, built) in [
        (EmpBuildingKind::VehicleFactory, base.factory),
        (EmpBuildingKind::Radar, base.radar),
        (EmpBuildingKind::Barracks, None),
    ] {
        if let Some(at) = built {
            placed.push((at, radius(kind)));
            continue;
        }
        let margins: &[f64] = if kind == EmpBuildingKind::VehicleFactory {
            &[FACTORY_MARGIN_HU, PAD_MARGIN_HU]
        } else {
            &[PAD_MARGIN_HU]
        };
        let site = margins
            .iter()
            .find_map(|&margin| best_site(scene, base, kind, level, &placed, margin));
        let Some(site) = site else {
            return;
        };
        placed.push((site.at, site.radius));
        sites.push(site);
    }
    for site in &sites {
        let (low, high) = (level - PAD_MARGIN_HU, level + 512.0);
        let area = square(site.at, site.radius, low, high);
        for prop in scene.solid_props.iter().filter(|p| p.hits(area)) {
            if let Some(to) = moved_out(map, scene, &prop.entity_id, prop.bounds, &placed) {
                plan.moves.push((prop.entity_id.clone(), to));
            }
        }
        if site.uneven {
            // Each pass closes nine tenths of the gap to the new level.
            plan.strokes.push(SculptStrokeSpec {
                brush: SculptBrushKind::Flatten,
                samples: vec![site.at.extend(level).to_array(); 3],
                radius_hu: site.level_radius / (1.0 - SLOPE_FALLOFF),
                strength_hu: 48.0,
                falloff: SLOPE_FALLOFF,
                target_z: Some(level),
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            });
        }
    }
}

fn square(at: DVec2, radius: f64, low: f64, high: f64) -> Aabb {
    let half = DVec2::splat(radius);
    Aabb {
        min: (at - half).extend(low),
        max: (at + half).extend(high),
    }
}

/// The place that needs the least digging and moving.
fn best_site(
    scene: &BuildScene,
    base: &Base,
    kind: EmpBuildingKind,
    level: f64,
    placed: &[(DVec2, f64)],
    margin: f64,
) -> Option<Site> {
    let radius = emp_building_spec(base.faction, kind).collision_radius_hu;
    let level_radius = radius * SQRT_2 + margin * 1.2;
    let slope_end = level_radius / (1.0 - SLOPE_FALLOFF);
    let mut best: Option<(f64, Site)> = None;
    for at in base.spots() {
        let is_factory = kind == EmpBuildingKind::VehicleFactory;
        if base.vehicle_blocks(at, radius)
            || (is_factory && !base.in_factory_reach(at))
            || !placed.iter().all(|&(p, r)| apart(p, r, at, radius))
        {
            continue;
        }
        let area = footprint(base.faction, kind, at, level);
        if scene.any_building_hits(area)
            || BuildScene::any_brush_hits(&scene.clip_blockers, area, None)
            || BuildScene::any_brush_hits(&scene.comm_restricts, area, None)
            || BuildScene::any_brush_hits(&scene.solid_brushes, area, None)
            || scene
                .resource_nodes
                .iter()
                .any(|node| (at - *node).abs().max_element() < radius + LANE_HU)
            || !neighbors_keep_level(scene, at, slope_end, level)
        {
            continue;
        }
        let Some((digging, uneven)) = digging(scene, at, radius + margin, level) else {
            continue;
        };
        if is_factory && !has_way_out(scene, base.faction, at, level) {
            continue;
        }
        let around = square(at, radius, level - PAD_MARGIN_HU, level + 512.0);
        let props = scene.solid_props.iter().filter(|p| p.hits(around)).count();
        let cost = digging + props as f64 * PROP_COST + at.distance(base.center) * DISTANCE_COST;
        if best.as_ref().is_none_or(|(least, _)| cost < *least) {
            best = Some((
                cost,
                Site {
                    at,
                    radius,
                    level_radius,
                    uneven,
                },
            ));
        }
    }
    best.map(|(_, site)| site)
}

/// Average height to dig or fill, and whether that is needed at all. `None` without terrain there.
fn digging(scene: &BuildScene, at: DVec2, radius: f64, level: f64) -> Option<(f64, bool)> {
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    for iy in -GRID..=GRID {
        for ix in -GRID..=GRID {
            let p = at + DVec2::new(f64::from(ix), f64::from(iy)) * (radius / f64::from(GRID));
            let (z, _, brush) = scene.sample_surface(p.x, p.y, None)?;
            let gap = (z - level).abs();
            if gap > 0.5 && brush.is_some() {
                return None;
            }
            if scene.water_surface_at(p.x, p.y).is_some_and(|w| w > level) {
                return None;
            }
            sum += gap;
            worst = worst.max(gap);
        }
    }
    let count = f64::from((2 * GRID + 1) * (2 * GRID + 1));
    (worst <= MAX_CUT_HU).then_some((sum / count, worst > 6.0))
}

fn neighbors_keep_level(scene: &BuildScene, at: DVec2, reach: f64, level: f64) -> bool {
    scene.buildings.iter().all(|building| {
        let center = building.bounds.center().truncate();
        let half = building.bounds.size().truncate() * 0.5;
        let gap = ((center - at).abs() - half).max(DVec2::ZERO).length();
        gap >= reach
            || scene
                .sample_surface(center.x, center.y, None)
                .is_some_and(|(z, _, _)| (z - level).abs() <= NEIGHBOR_LEVEL_HU)
    })
}

/// Shifts an object the shortest way out of all planned building places.
fn moved_out(
    map: &Map,
    scene: &BuildScene,
    id: &str,
    bounds: Aabb,
    placed: &[(DVec2, f64)],
) -> Option<DVec3> {
    let origin = map.entities.iter().find(|e| e.id == id)?.origin()?;
    let (lo, hi) = (bounds.min.truncate(), bounds.max.truncate());
    let keep = LANE_HU * 0.5;
    let mut ways: Vec<DVec2> = placed
        .iter()
        .flat_map(|&(at, r)| {
            let (a, b) = (at - DVec2::splat(r + keep), at + DVec2::splat(r + keep));
            [
                DVec2::new(a.x - hi.x, 0.0),
                DVec2::new(b.x - lo.x, 0.0),
                DVec2::new(0.0, a.y - hi.y),
                DVec2::new(0.0, b.y - lo.y),
            ]
        })
        .collect();
    ways.sort_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
    let old_z = scene.sample_surface(origin.x, origin.y, None)?.0;
    ways.into_iter().find_map(|way| {
        let (lo, hi) = (lo + way, hi + way);
        let free = placed.iter().all(|&(at, r)| {
            let (a, b) = (at - DVec2::splat(r), at + DVec2::splat(r));
            hi.x <= a.x || lo.x >= b.x || hi.y <= a.y || lo.y >= b.y
        });
        let moved = Aabb {
            min: bounds.min + way.extend(0.0),
            max: bounds.max + way.extend(0.0),
        };
        if !free || scene.any_building_hits(moved) {
            return None;
        }
        let to = origin.truncate() + way;
        let new_z = scene.sample_surface(to.x, to.y, None)?.0;
        Some(to.extend(origin.z + new_z - old_z))
    })
}
