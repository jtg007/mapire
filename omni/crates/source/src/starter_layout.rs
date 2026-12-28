//! Automatic base, resource and spawn placement for Empires starting maps.
//!
//! Both teams always start in opposite corners (Brenodi Empire south-west, Northern Faction
//! north-east, mirrored through the map center) so the whole map between them is playfield.

use glam::{DVec2, DVec3};
use omni_map::{Entity, IoConnection, Map};

/// Distance from both outer walls to the Command Vehicle of a corner base.
///
/// Leaves 380 HU between the widest building (`imp_barracks`, 1119 × 757 HU) and the walls.
pub const BASE_WALL_DISTANCE_HU: f64 = 1360.0;
/// Radius around the Command Vehicle that has to be flat, so that the commander finds many places
/// for a vehicle factory and a radar next to the first buildings.
pub const BASE_PAD_RADIUS_HU: f64 = 2000.0;
/// Clear radius around a free resource point (refinery footprint plus a vehicle lane).
pub const NODE_PAD_RADIUS_HU: f64 = 448.0;

/// Playable team of a starting map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarterTeam {
    Imp,
    Nf,
}

/// Free resource point on a starting map; `owner` is the team it lies closer to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarterNode {
    pub origin: DVec3,
    pub owner: Option<StarterTeam>,
}

/// Where the automatic bases and resource points of one starting map go.
#[derive(Debug, Clone, PartialEq)]
pub struct StarterLayout {
    pub half_extent_hu: f64,
    /// Command Vehicle positions: Brenodi Empire, Northern Faction.
    pub bases: [DVec2; 2],
    /// Ground height below both bases (equal for both teams).
    pub base_z_hu: f64,
    pub nodes: Vec<StarterNode>,
}

impl StarterLayout {
    /// Flat square arena: bases right in the corners and the default resource points.
    pub fn flat_arena(half_extent_hu: f64) -> Self {
        Self {
            half_extent_hu,
            bases: [StarterTeam::Imp, StarterTeam::Nf]
                .map(|t| Self::base_center(half_extent_hu, t)),
            base_z_hu: 0.0,
            nodes: Self::default_nodes(half_extent_hu),
        }
    }

    /// Center of a corner base for a square map with the given half extent.
    pub fn base_center(half_extent_hu: f64, team: StarterTeam) -> DVec2 {
        let c = (half_extent_hu - BASE_WALL_DISTANCE_HU).max(0.0);
        match team {
            StarterTeam::Imp => DVec2::splat(-c),
            StarterTeam::Nf => DVec2::splat(c),
        }
    }

    /// Default free resource points: the two corners without a base and, on larger maps, one natural
    /// expansion per team. Few Empires maps have one in the exact center, so that stays empty.
    pub fn default_nodes(half_extent_hu: f64) -> Vec<StarterNode> {
        let c = (half_extent_hu - BASE_WALL_DISTANCE_HU).max(0.0);
        let node = |x: f64, y: f64, owner| StarterNode {
            origin: DVec3::new(x, y, 0.0),
            owner,
        };
        let mut nodes = vec![node(-c, c, None), node(c, -c, None)];
        if half_extent_hu >= 8000.0 {
            let (near, far) = (c * 0.18, c * 0.92);
            nodes.push(node(-far, near, Some(StarterTeam::Imp)));
            nodes.push(node(far, -near, Some(StarterTeam::Nf)));
        }
        nodes
    }
}

struct BaseSide {
    center: DVec3,
    /// `1` for the Brenodi Empire, `-1` for the Northern Faction (180° point mirror).
    sign: f64,
    yaw_offset: i32,
}

impl BaseSide {
    fn at(&self, dx: f64, dy: f64, dz: f64) -> String {
        let p = self.center + DVec3::new(dx * self.sign, dy * self.sign, dz);
        format!("{} {} {}", p.x.round(), p.y.round(), p.z.round())
    }

    fn yaw(&self, yaw: i32) -> String {
        format!("0 {} 0", (yaw + self.yaw_offset).rem_euclid(360))
    }
}

/// Adds both corner bases (Command Vehicle, built barracks, built refinery on its own resource
/// point) and all free resource points.
///
/// Players spawn at the barracks, so like the official maps these have no `emp_info_player_*`.
///
/// Offsets are true to Empires 2.39 model sizes, so no building overlaps and the diagonal in front
/// of each Command Vehicle stays free: `emp_imp_commander` +16 HU, `emp_nf_commander` +90 HU,
/// buildings flush on the floor (they carry their own 128 HU foundation skirts).
pub fn push_bases_and_resources(map: &mut Map, layout: &StarterLayout) {
    let mut nodes: Vec<(String, String, bool)> = Vec::new();
    for team in [StarterTeam::Imp, StarterTeam::Nf] {
        let imp = team == StarterTeam::Imp;
        let c = layout.bases[usize::from(!imp)];
        let side = BaseSide {
            center: c.extend(layout.base_z_hu),
            sign: if imp { 1.0 } else { -1.0 },
            yaw_offset: if imp { 0 } else { 180 },
        };
        let tag = if imp { "be" } else { "nf" };
        let class = if imp { "imp" } else { "nf" };

        // Command Vehicle models face +Y at yaw 0, so yaw 315 looks north-east across the map.
        let commander = format!("tg_{tag}_commander");
        map.entities.push(
            Entity::point(&commander, format!("emp_{class}_commander"))
                .with_name(&commander)
                .with_property("targetname", &commander)
                .with_property("origin", side.at(0.0, 0.0, if imp { 16.0 } else { 90.0 }))
                .with_property("angles", side.yaw(315)),
        );

        let folder = if imp { "Imperial" } else { "NF" };
        let base_node = format!("tg_{tag}_resource_01");
        for (kind, dir, dx, dy) in [
            ("barracks", "Barracks", -420.0, 880.0),
            ("refinery", "Refinery", 920.0, -480.0),
        ] {
            let name = format!("tg_{tag}_{kind}");
            let mut building = Entity::point(&name, format!("emp_building_{class}_{kind}"))
                .with_name(&name)
                .with_property("targetname", &name)
                .with_property("origin", side.at(dx, dy, 0.0))
                .with_property("angles", side.yaw(0))
                .with_property(
                    "model",
                    format!("models/{folder}/Buildings/{dir}/{class}_{kind}.mdl"),
                )
                .with_property("startBuilt", "1");
            if kind == "refinery" {
                // Pre-built refineries sit on their own resource point through `target`.
                building = building.with_property("target", &base_node);
                nodes.push((base_node.clone(), side.at(dx, dy, 10.0), false));
            }
            map.entities.push(building);
        }
    }

    let (mut imp, mut nf, mut free) = (1, 1, 0);
    for node in &layout.nodes {
        let (tag, n) = match node.owner {
            Some(StarterTeam::Imp) => ("be_", &mut imp),
            Some(StarterTeam::Nf) => ("nf_", &mut nf),
            None => ("", &mut free),
        };
        *n += 1;
        let p = node.origin;
        nodes.push((
            format!("tg_{tag}resource_{n:02}"),
            format!("{} {} {}", p.x.round(), p.y.round(), (p.z + 10.0).round()),
            true,
        ));
    }
    for (name, origin, open) in nodes {
        push_resource_node(map, &name, &origin, open);
    }
}

/// Resource point plus its rock model. Outputs show and hide the rock like the official template;
/// the rock below a pre-built refinery starts hidden (`Enabled 0`).
fn push_resource_node(map: &mut Map, name: &str, origin: &str, open: bool) {
    let prop_name = format!("{name}_prop");
    let mut node = Entity::point(name, "emp_resource_point")
        .with_name(name)
        .with_property("targetname", name)
        .with_property("origin", origin)
        .with_property("angles", "0 0 0")
        .with_property("Enabled", "1")
        .with_property("ResourcesSecond", "1");
    node.connections = [("OnDisable", "InputDisable"), ("OnEnable", "InputEnable")]
        .map(|(output, input)| IoConnection {
            output: output.to_owned(),
            target: prop_name.clone(),
            input: input.to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        })
        .to_vec();
    map.entities.push(node);
    map.entities.push(
        Entity::point(&prop_name, "emp_resource_point_prop")
            .with_name(&prop_name)
            .with_property("targetname", &prop_name)
            .with_property("origin", origin)
            .with_property("angles", "0 0 0")
            .with_property("Enabled", if open { "1" } else { "0" })
            .with_property("fademindist", "-1")
            .with_property("disableshadows", "1")
            .with_property("skin", "0")
            .with_property("model", "models/props_wasteland/rockgranite02b.mdl"),
    );
}
